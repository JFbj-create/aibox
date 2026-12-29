// src/core/elastic_array.cpp - see elastic_array.hpp.
#include "basalt/core/elastic_array.hpp"

#include "basalt/core/device.hpp"
#include "basalt/core/on_device.hpp"
#include "basalt/core/vmm.hpp"
#include "basalt/platform/memory.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <limits>
#include <mutex>
#include <unordered_set>

namespace basalt::core {

namespace {
std::mutex host_maps_mutex;
std::unordered_set<const uint8_t*> host_maps;
bool host_mapping(const uint8_t* address) {
    const std::lock_guard<std::mutex> lock(host_maps_mutex);
    return host_maps.find(address) != host_maps.end();
}
void forget_host_mapping(const uint8_t* address) {
    const std::lock_guard<std::mutex> lock(host_maps_mutex);
    host_maps.erase(address);
}
// The new bytes are zero before any other stream can read them.
cudaError_t clear_extent(void* data, uint64_t bytes, bool& idle, cudaStream_t stream = nullptr) {
    const cudaError_t clear = cudaMemsetAsync(data, 0, bytes, stream);
    const cudaError_t sync = cudaStreamSynchronize(stream);
    idle = sync == cudaSuccess;
    return clear != cudaSuccess ? clear : sync;
}
}  // namespace

ElasticArray::~ElasticArray() {
    if (!base_) return;
    const OnDevice on_device(device_);
    if (plain_) {
        cudaFree(base_);
        return;
    }
    if (cudaDeviceSynchronize() != cudaSuccess) return;
    for (const Extent& e : extents_) {
        if (reservoir_ && !host_mapping(base_ + e.off)) {
            if (vmm::unmap_only(base_ + e.off, e.bytes)) reservoir_->give(e.handle);
        } else {
            if (vmm::unmap(base_ + e.off, e.bytes, e.handle)) forget_host_mapping(base_ + e.off);
        }
    }
    if (!borrowed_) vmm::release_range(base_, reserved_);
}

bool ElasticArray::open(uint64_t bytes, std::string& err, uint32_t step_granules) {
    if (bytes == 0) bytes = 1;
    int dev = -1;
    if (cudaGetDevice(&dev) != cudaSuccess) {
        (void) cudaGetLastError();
        dev = -1;
    }
    if (vmm::supported()) {
        constexpr uint64_t kMax = std::numeric_limits<uint64_t>::max();
        const uint64_t g = vmm::granularity();
        if (g > 0 && bytes <= kMax - (g - 1)) {
            const uint64_t mult = step_granules > 0 ? (uint64_t) step_granules : 1;
            const uint64_t step = g <= kMax / mult ? g * mult : g;
            const uint64_t res = (bytes + g - 1) / g * g;
            if (uint8_t* va = vmm::reserve(res, g); va != nullptr) {   // on a granule, so a segment can be another array's
                device_ = dev;
                gran_ = g;
                step_ = step;
                reserved_ = res;
                base_ = va;
                return true;
            }
        }
    }
    void* p = nullptr;
    if (cudaMalloc(&p, (size_t) bytes) != cudaSuccess) {
        (void) cudaGetLastError();
        err = "out of device memory for the array";
        return false;
    }
    bool idle = false;
    if (clear_extent(p, bytes, idle) != cudaSuccess) {
        if (idle) cudaFree(p);
        (void) cudaGetLastError();
        err = "cannot initialize the array";
        return false;
    }
    device_ = dev;
    base_ = (uint8_t*) p;
    reserved_ = backed_ = bytes;
    plain_ = true;
    return true;
}

bool ElasticArray::open_at(uint8_t* base, uint64_t bytes, std::string& err, uint32_t step_granules) {
    const uint64_t g = vmm::supported() ? vmm::granularity() : 0;
    if (base_ != nullptr || g == 0 || base == nullptr || (uint64_t) (uintptr_t) base % g != 0 || bytes == 0 || bytes % g != 0) {
        err = "a borrowed range takes virtual memory management and whole granules from a granule";
        return false;
    }
    int dev = -1;
    if (cudaGetDevice(&dev) != cudaSuccess) {
        (void) cudaGetLastError();
        dev = -1;
    }
    const uint64_t mult = step_granules > 0 ? (uint64_t) step_granules : 1;
    device_ = dev;
    gran_ = g;
    step_ = g <= std::numeric_limits<uint64_t>::max() / mult ? g * mult : g;
    reserved_ = bytes;
    base_ = base;
    borrowed_ = true;
    return true;
}

uint64_t ElasticArray::span(uint64_t bytes) const {
    if (!base_ || plain_ || gran_ == 0 || step_ == 0 || bytes == 0 || bytes > reserved_) return 0;
    constexpr uint64_t kMax = std::numeric_limits<uint64_t>::max();
    const uint64_t rounded = bytes <= kMax - (step_ - 1) ? (bytes + step_ - 1) / step_ * step_ : reserved_;
    return std::min(reserved_, rounded);
}

uint64_t ElasticArray::growth(uint64_t bytes) const {
    if (bytes <= backed_) return 0;
    const uint64_t target = span(bytes);
    return target > backed_ ? target - backed_ : 0;
}

bool ElasticArray::ensure(uint64_t bytes, uint64_t keep_free, std::string& err, void* stream, KvReservoir* reservoir) {
    out_of_memory_ = false;
    if (unusable_) {
        err = "the array's backing is uncertain";
        return false;
    }
    if (bytes <= backed_) return true;
    if (bytes > reserved_) {
        err = "the array is full";
        return false;
    }
    const uint64_t n = growth(bytes);
    if (n == 0) return true;
    const OnDevice on_device(device_);
    const uint64_t want = backed_ + n;
    // the first extent decides where the array's pages come from until it holds none again: its extents are all the
    // reservoir's one-granule pages or all its own mappings
    if (extents_.empty()) reservoir_ = reservoir != nullptr && reservoir->active() && reservoir->granule() == gran_ ? reservoir : nullptr;
    if (reservoir_) return ensure_paged(n, keep_free, err, stream, *reservoir_);
    if (keep_free > 0) {
        uint64_t free_b = 0, total_b = 0;
        std::string why;
        if (!device_memory(-1, free_b, total_b, why)) {
            err = "cannot read the free device memory: " + why;
            return false;
        }
        if (keep_free > free_b || n > free_b - keep_free) {
            err = "the VRAM reserve of " + std::to_string(keep_free >> 20) + " MiB stays free";
            return false;
        }
    }
    // Cap each VMM extent so trim() can always reclaim unused tail VRAM even after a large single-shot grow.
    constexpr uint64_t kMaxExtentBytes = 8ull << 20;
    const uint64_t max_chunk = step_ >= kMaxExtentBytes ? step_ : ((kMaxExtentBytes + step_ - 1) / step_) * step_;
    const uint64_t start = backed_;
    const size_t first = extents_.size();
    const auto undo = [&] {
        while (extents_.size() > first) {
            const Extent& e = extents_.back();
            if (!vmm::unmap(base_ + e.off, e.bytes, e.handle)) {
                unusable_ = true;
                return;
            }
            extents_.pop_back();
        }
    };
    uint64_t done = 0;
    while (done < n) {
        const uint64_t chunk = std::min(n - done, max_chunk);
        const unsigned long long h = vmm::map(base_ + start + done, chunk, &out_of_memory_);
        if (!h) {   // any failure but a clean out-of-memory may leave the range mapped untracked
            undo();
            if (!unusable_) unusable_ = !out_of_memory_;
            err = out_of_memory_ ? "out of device memory for the array" : "the array's new backing could not be mapped";
            return false;
        }
        extents_.push_back({start + done, chunk, h});
        done += chunk;
    }
    bool idle = false;
    const cudaError_t cleared = clear_extent(base_ + start, n, idle, (cudaStream_t) stream);
    if (cleared != cudaSuccess) {
        if (!idle) unusable_ = true;
        else undo();
        out_of_memory_ = idle && cleared == cudaErrorMemoryAllocation;
        err = std::string("cannot initialize the array's new backing: ") + cudaGetErrorString(cleared);
        return false;
    }
    backed_ = want;
    return true;
}

uint64_t ElasticArray::host_bytes() const {
    uint64_t n = 0;
    const std::lock_guard<std::mutex> lock(host_maps_mutex);
    for (const Extent& e : extents_) if (host_maps.find(base_ + e.off) != host_maps.end()) n += e.bytes;
    return n;
}

uint64_t ElasticArray::device_reclaimable(uint64_t bytes) const {
    if (unusable_ || plain_ || !base_) return 0;
    uint64_t n = 0;
    const std::lock_guard<std::mutex> lock(host_maps_mutex);
    for (auto it = extents_.rbegin(); it != extents_.rend() && it->off >= bytes; ++it)
        if (host_maps.find(base_ + it->off) == host_maps.end()) n += it->bytes;
    return n;
}

bool ElasticArray::ensure_host(uint64_t bytes, uint64_t keep_free, std::string& err) {
    out_of_memory_ = false;
    if (unusable_ || !base_ || plain_ || bytes > reserved_) {
        err = "the array cannot extend into host memory";
        return false;
    }
    if (bytes <= backed_) return true;
    const OnDevice on(device_);
    const uint64_t hg = vmm::host_granularity();
    const uint64_t n = growth(bytes);
    if (!hg || gran_ % hg || backed_ % hg || n % hg) {
        err = "host VMM is unavailable for the array's granularity";
        return false;
    }
    const uint64_t available = basalt::platform::available_memory();
    if (keep_free > available || n > available - keep_free) {
        out_of_memory_ = true;
        err = "not enough physical RAM for new KV pages above the system reserve";
        return false;
    }
    const uint64_t start = backed_;
    const size_t first = extents_.size();
    const auto undo = [&] {
        while (extents_.size() > first) {
            const Extent& e = extents_.back();
            if (!vmm::unmap(base_ + e.off, e.bytes, e.handle)) { unusable_ = true; return; }
            forget_host_mapping(base_ + e.off);
            extents_.pop_back();
        }
    };
    const uint64_t chunk_max = reservoir_ ? gran_ : std::max<uint64_t>(step_, 8ull << 20);
    for (uint64_t done = 0; done < n;) {
        const uint64_t chunk = std::min(n - done, chunk_max);
        const auto h = vmm::map_host(base_ + start + done, chunk, &out_of_memory_);
        if (!h) { undo(); err = out_of_memory_ ? "not enough host-mappable RAM for new KV pages" : "cannot map new KV pages in physical RAM"; return false; }
        extents_.push_back({start + done, chunk, h});
        {
            const std::lock_guard<std::mutex> lock(host_maps_mutex);
            host_maps.insert(base_ + start + done);
        }
        done += chunk;
    }
    bool idle = false;
    const cudaError_t cleared = clear_extent(base_ + start, n, idle);
    if (cleared != cudaSuccess) {
        if (!idle) unusable_ = true;
        else undo();
        out_of_memory_ = idle && cleared == cudaErrorMemoryAllocation;
        err = std::string("cannot initialize the array's host backing: ") + cudaGetErrorString(cleared);
        return false;
    }
    backed_ = start + n;
    return true;
}

uint64_t ElasticArray::promote(uint64_t budget, std::string& err) {
    if (unusable_ || plain_ || !base_ || budget < gran_) return 0;
    const OnDevice on(device_);
    struct Move {
        Extent* extent;
        uint8_t* temporary;
        unsigned long long device;
    };
    std::vector<Move> pending;
    uint64_t planned = 0;
    cudaError_t copy_error = cudaSuccess;
    const auto give = [&](unsigned long long h) { if (reservoir_) reservoir_->give(h); else vmm::release(h); };
    for (auto it = extents_.rbegin(); it != extents_.rend(); ++it) {
        Extent& e = *it;
        if (e.bytes > budget - planned || !host_mapping(base_ + e.off)) continue;
        if (reservoir_ && e.bytes != reservoir_->granule()) continue;
        uint8_t* const temp = vmm::reserve(e.bytes, gran_);
        if (!temp) break;
        bool oom = false;
        const auto h = reservoir_ ? reservoir_->take(&oom) : vmm::create(e.bytes, &oom);
        if (!h) { vmm::release_range(temp, e.bytes); break; }
        if (!vmm::map_handle(temp, e.bytes, h)) { give(h); vmm::release_range(temp, e.bytes); break; }
        pending.push_back({&e, temp, h});
        planned += e.bytes;
        copy_error = cudaMemcpyAsync(temp, base_ + e.off, e.bytes, cudaMemcpyDeviceToDevice);
        if (copy_error != cudaSuccess || planned == budget) break;
    }
    if (pending.empty()) return 0;
    // All copies finish together before any original address changes its backing.
    const auto idle = cudaDeviceSynchronize();
    if (idle != cudaSuccess) {
        unusable_ = true;
        err = "waiting for host KV promotion failed";
        return 0;
    }
    const auto cleanup = [&] {
        for (Move& m : pending) {
            if (m.temporary) {
                if (!vmm::unmap_only(m.temporary, m.extent->bytes)) { unusable_ = true; continue; }
                vmm::release_range(m.temporary, m.extent->bytes);
                m.temporary = nullptr;
            }
            if (m.device) { give(m.device); m.device = 0; }
        }
    };
    if (copy_error != cudaSuccess) {
        err = "copying host KV pages to GPU failed";
        cleanup();
        return 0;
    }
    uint64_t moved = 0;
    for (Move& m : pending) {
        Extent& e = *m.extent;
        if (!vmm::unmap_only(m.temporary, e.bytes)) {
            unusable_ = true; err = "the promotion's temporary mapping stayed mapped"; break;
        }
        vmm::release_range(m.temporary, e.bytes);
        m.temporary = nullptr;
        if (!vmm::unmap_only(base_ + e.off, e.bytes)) { err = "the original host KV pages stayed mapped"; break; }
        if (!vmm::map_handle(base_ + e.off, e.bytes, m.device)) {
            if (!vmm::map_handle(base_ + e.off, e.bytes, e.handle)) {
                unusable_ = true;
                err = "the original KV mapping could not be restored";
            }
            break;
        }
        vmm::release(e.handle);
        e.handle = m.device;
        m.device = 0;
        forget_host_mapping(base_ + e.off);
        moved += e.bytes;
    }
    cleanup();
    return moved;
}

uint64_t ElasticArray::demote(uint64_t budget, uint64_t host_reserve, std::string& err) {
    if (unusable_ || plain_ || !base_ || budget == 0) return 0;
    const OnDevice on(device_);
    const cudaError_t ready = cudaDeviceSynchronize();
    if (ready != cudaSuccess) {
        err = std::string("waiting to move GPU KV pages failed: ") + cudaGetErrorString(ready);
        return 0;
    }
    uint64_t moved = 0;
    // Keep the recent, still-growing end resident for the next decode window.
    for (Extent& e : extents_) {
        if (host_mapping(base_ + e.off)) continue;
        if (reservoir_ && reservoir_->owned_pages() <= reservoir_->floor_pages()) break;
        const uint64_t available = basalt::platform::available_memory();
        if (host_reserve > available || e.bytes > available - host_reserve) break;
        uint8_t* const temp = vmm::reserve(e.bytes, gran_);
        if (!temp) break;
        bool oom = false;
        const auto h = vmm::map_host(temp, e.bytes, &oom);
        if (!h) { vmm::release_range(temp, e.bytes); break; }
        const auto copy = cudaMemcpyAsync(temp, base_ + e.off, e.bytes, cudaMemcpyDeviceToDevice);
        const auto idle = cudaDeviceSynchronize();
        if (copy != cudaSuccess || idle != cudaSuccess) {
            if (idle == cudaSuccess && vmm::unmap(temp, e.bytes, h)) vmm::release_range(temp, e.bytes);
            else unusable_ = true;
            err = std::string("copying GPU KV pages to RAM failed: ") + cudaGetErrorString(copy != cudaSuccess ? copy : idle);
            return moved;
        }
        if (!vmm::unmap_only(temp, e.bytes)) { unusable_ = true; err = "the demotion's temporary mapping stayed mapped"; return moved; }
        vmm::release_range(temp, e.bytes);
        if (!vmm::unmap_only(base_ + e.off, e.bytes)) { vmm::release(h); err = "the original GPU KV pages stayed mapped"; return moved; }
        if (!vmm::map_handle(base_ + e.off, e.bytes, h)) {
            if (!vmm::map_handle(base_ + e.off, e.bytes, e.handle)) {
                unusable_ = true; err = "the original GPU KV mapping could not be restored"; return moved;
            }
            vmm::release(h);
            break;
        }
        if (reservoir_) reservoir_->give(e.handle); else vmm::release(e.handle);
        e.handle = h;
        { const std::lock_guard<std::mutex> lock(host_maps_mutex); host_maps.insert(base_ + e.off); }
        moved += e.bytes;
        if (moved >= budget) break;
    }
    return moved;
}

bool ElasticArray::ensure_paged(uint64_t n, uint64_t keep_free, std::string& err, void* stream, KvReservoir& res) {
    const uint64_t pages = n / gran_;
    if (keep_free > 0) {   // only the pages the floor cannot give are new device memory
        const uint64_t fresh = pages > res.free_pages() ? (pages - res.free_pages()) * gran_ : 0;
        uint64_t free_b = 0, total_b = 0;
        std::string why;
        if (fresh > 0) {
            if (!device_memory(-1, free_b, total_b, why)) {
                err = "cannot read the free device memory: " + why;
                return false;
            }
            if (keep_free > free_b || fresh > free_b - keep_free) {
                err = "the VRAM reserve of " + std::to_string(keep_free >> 20) + " MiB stays free";
                return false;
            }
        }
    }
    const uint64_t start = backed_;
    const size_t first = extents_.size();
    const auto undo = [&] {   // the pages mapped so far go back; the extents past `first` are this call's
        while (extents_.size() > first) {
            const Extent& e = extents_.back();
            if (!vmm::unmap_only(base_ + e.off, e.bytes)) {   // still mapped: its record stays and its page is not given back
                unusable_ = true;
                return;
            }
            res.give(e.handle);
            extents_.pop_back();
        }
    };
    for (uint64_t i = 0; i < pages; ++i) {
        const unsigned long long h = res.take(&out_of_memory_);
        if (!h) {
            undo();
            err = out_of_memory_ ? "out of device memory for the array" : "the array's new backing could not be created";
            return false;
        }
        if (!vmm::map_handle(base_ + start + i * gran_, gran_, h)) {
            res.give(h);
            undo();
            unusable_ = true;   // a failed map may leave the range in an unknown state
            err = "the array's new backing could not be mapped";
            return false;
        }
        extents_.push_back({start + i * gran_, gran_, h});
    }
    bool idle = false;
    const cudaError_t cleared = clear_extent(base_ + start, n, idle, (cudaStream_t) stream);
    if (cleared != cudaSuccess) {
        if (!idle) unusable_ = true;   // work may still touch the pages: they stay mapped and recorded
        else undo();
        out_of_memory_ = idle && cleared == cudaErrorMemoryAllocation;
        err = std::string("cannot initialize the array's new backing: ") + cudaGetErrorString(cleared);
        return false;
    }
    backed_ = start + n;
    return true;
}

uint64_t ElasticArray::reclaimable(uint64_t bytes) const {
    if (unusable_ || plain_ || !base_) return 0;
    uint64_t freed = 0;
    for (auto it = extents_.rbegin(); it != extents_.rend() && it->off >= bytes; ++it) freed += it->bytes;
    return freed;
}

void ElasticArray::trim(uint64_t bytes, KvReservoir*) {
    if (unusable_ || plain_ || !base_ || extents_.empty() || extents_.back().off < bytes) return;
    const OnDevice on_device(device_);
    if (cudaDeviceSynchronize() != cudaSuccess) {   // a reader may still use what would go
        unusable_ = true;
        return;
    }
    while (!extents_.empty() && extents_.back().off >= bytes) {
        const Extent& e = extents_.back();
        const bool host = host_mapping(base_ + e.off);
        if (reservoir_ && !host ? !vmm::unmap_only(base_ + e.off, e.bytes) : !vmm::unmap(base_ + e.off, e.bytes, e.handle)) {   // its record stays: the range is not reused
            unusable_ = true;
            break;
        }
        if (reservoir_ && !host) reservoir_->give(e.handle);
        if (host) forget_host_mapping(base_ + e.off);
        extents_.pop_back();
    }
    backed_ = std::min(backed_, extents_.empty() ? 0 : extents_.back().off + extents_.back().bytes);
}

}  // namespace basalt::core
