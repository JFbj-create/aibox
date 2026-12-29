// src/models/qwen4exp/decode/kv_arena.cpp - the elastic KV pools.  Read the header first.
#include "basalt/core/device_copy.hpp"
#include "basalt/core/gpu_mem_info.hpp"
#include "basalt/core/kv_placement.hpp"
#include "basalt/models/qwen4exp/decode/kv_arena.hpp"
#include "basalt/core/vmm.hpp"   // only what the layout rounds to: the ranges are core::ElasticArray

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <utility>
#include <unordered_set>
#include <mutex>

namespace basalt::core {

namespace {
std::mutex device_arrays_mutex;
std::unordered_set<const ElasticArray*> device_arrays;
bool device_only(const ElasticArray* p) {
    const std::lock_guard<std::mutex> lock(device_arrays_mutex);
    return device_arrays.find(p) != device_arrays.end();
}
// the cards' reservoirs by device (set while a start makes its sessions, on its one thread)
std::vector<KvReservoir*>& card_reservoirs() {
    static std::vector<KvReservoir*> by_device;
    return by_device;
}
}  // namespace

void KvArena::set_card_reservoir(int device, KvReservoir* reservoir) {
    if (device < 0) return;
    std::vector<KvReservoir*>& r = card_reservoirs();
    if ((size_t) device >= r.size()) r.resize((size_t) device + 1, nullptr);
    r[(size_t) device] = reservoir;
}

namespace {
// the current device's reservoir, as set_card_reservoir left it (null: none)
KvReservoir* current_card_reservoir() {
    int dev = -1;
    if (cudaGetDevice(&dev) != cudaSuccess) {
        (void) cudaGetLastError();
        dev = -1;
    }
    return dev >= 0 && (size_t) dev < card_reservoirs().size() ? card_reservoirs()[(size_t) dev] : nullptr;
}
}  // namespace

KvArena::~KvArena() { close(); }

bool KvArena::open(const std::vector<uint64_t>& page_bytes, int64_t pages, int64_t page_cells, std::string& err,
                   const std::vector<uint64_t>& tail_bytes) {
    close();
    if (pages <= 0 || page_cells <= 0 || page_bytes.empty()) {
        err = "KvArena: empty layout";
        return false;
    }
    flat_ = !vmm::supported() || vmm::granularity() == 0;
    gran_ = map_granularity();
    reservoir_ = current_card_reservoir();
    pages_ = pages;
    page_cells_ = page_cells;
    for (size_t i = 0; i < page_bytes.size(); ++i) {
        const uint64_t pb = page_bytes[i];
        Array a;
        a.page_bytes = pb;
        a.tail_bytes = i < tail_bytes.size() ? tail_bytes[i] : 0;
        a.reserved = (pb * (uint64_t) pages + a.tail_bytes + gran_ - 1) / gran_ * gran_;
        a.range = std::make_unique<ElasticArray>();
        std::string why;
        // a range the driver would not reserve is not allocated whole instead: the arena is elastic or it is not
        if (!a.range->open(a.reserved, why, 1) || a.range->plain() != flat_) {
            err = flat_ ? std::string(kKvNoVram) + " (no virtual memory management: a KV pool is allocated whole, " +
                              std::to_string(a.reserved >> 20) + " MiB)"
                        : "KvArena: cannot reserve the address range of a KV pool";
            close();
            return false;
        }
        arrays_.push_back(std::move(a));
    }
    return true;
}

bool KvArena::open_at(const std::vector<uint8_t*>& bases, const std::vector<uint64_t>& page_bytes, int64_t pages,
                      int64_t page_cells, std::string& err) {
    close();
    if (pages <= 0 || page_cells <= 0 || page_bytes.empty() || bases.size() != page_bytes.size() ||
        std::find(page_bytes.begin(), page_bytes.end(), 0ull) != page_bytes.end()) {
        err = "KvArena: empty layout";
        return false;
    }
    flat_ = false;
    gran_ = vmm::supported() ? vmm::granularity() : 0;
    if (gran_ == 0) { err = "KvArena: a borrowed range needs virtual memory management"; return false; }
    reservoir_ = current_card_reservoir();
    pages_ = pages;
    page_cells_ = page_cells;
    for (size_t i = 0; i < page_bytes.size(); ++i) {
        Array a;
        a.page_bytes = page_bytes[i];
        a.reserved = (page_bytes[i] * (uint64_t) pages + gran_ - 1) / gran_ * gran_;
        if (bases[i] == nullptr || (uint64_t) (uintptr_t) bases[i] % gran_ != 0) {
            err = "KvArena: a borrowed range does not start on a granule";
            close();
            return false;
        }
        a.range = std::make_unique<ElasticArray>();
        std::string why;
        if (!a.range->open_at(bases[i], a.reserved, why, 1)) {
            err = "KvArena: " + why;
            close();
            return false;
        }
        arrays_.push_back(std::move(a));
    }
    return true;
}

void KvArena::set_contents(size_t i, std::vector<uint8_t> bytes) {
    if (i < arrays_.size()) arrays_[i].contents = std::move(bytes);
    set_device_only(i);
}

void KvArena::set_device_only(size_t i) {
    if (i >= arrays_.size()) return;
    const std::lock_guard<std::mutex> lock(device_arrays_mutex);
    device_arrays.insert(arrays_[i].range.get());
}

uint64_t KvArena::device_growth(int64_t cells) const {
    uint64_t bytes = 0;
    for (const Array& a : arrays_) if (device_only(a.range.get())) bytes += a.range->growth(need(a, cells));
    return bytes;
}

void KvArena::close() {
    if (!arrays_.empty()) cudaDeviceSynchronize();
    {
        const std::lock_guard<std::mutex> lock(device_arrays_mutex);
        for (const Array& a : arrays_) device_arrays.erase(a.range.get());
    }
    arrays_.clear();   // each range gives its backing back (to the reservoir, the pages it took from it)
    cells_ = 0;
    pages_ = 0;
}

uint64_t KvArena::map_granularity() {
    const uint64_t g = vmm::supported() ? vmm::granularity() : 0;
    return g != 0 ? g : 2ull << 20;   // a flat arena: the same rounding as a typical VMM granularity
}

uint64_t KvArena::array_bytes(uint64_t page_bytes, uint64_t tail_bytes, int64_t pages, int64_t page_cells, int64_t margin_cells,
                              uint64_t gran, int64_t cells) {
    const auto whole = [gran](uint64_t b) { return (b + gran - 1) / gran * gran; };
    const int64_t want = cells > 0 ? cells + margin_cells : 0;
    const int64_t n = std::min<int64_t>(pages, (want + page_cells - 1) / page_cells);
    if (n == 0) return 0;
    return std::min(whole(page_bytes * (uint64_t) pages + tail_bytes), whole((uint64_t) n * page_bytes + tail_bytes));
}

uint64_t KvArena::need(const Array& a, int64_t cells) const {
    return array_bytes(a.page_bytes, a.tail_bytes, pages_, page_cells_, margin_, gran_, cells);
}

void KvArena::recount() {
    int64_t pages = pages_;
    for (const Array& a : arrays_)
        pages = std::min<int64_t>(pages, (int64_t) ((a.mapped() > a.tail_bytes ? a.mapped() - a.tail_bytes : 0) / a.page_bytes));
    cells_ = ring_ && pages >= pages_ ? INT64_MAX / 4 : std::max<int64_t>(pages * page_cells_ - margin_, 0);
}

uint64_t KvArena::mapped_bytes() const {
    uint64_t b = 0;
    for (const Array& a : arrays_) b += a.mapped();
    return b;
}

uint64_t KvArena::bytes_for(int64_t cells) const {
    uint64_t b = 0;
    for (const Array& a : arrays_) b += need(a, cells);
    return b;
}

uint64_t KvArena::host_bytes() const {
    uint64_t b = 0;
    for (const Array& a : arrays_) b += a.range->host_bytes();
    return b;
}

uint64_t KvArena::promote(uint64_t budget, std::string& err) {
    uint64_t moved = 0;
    for (Array& a : arrays_) {
        moved += a.range->promote(budget - moved, err);
        if (!err.empty() || moved == budget) break;
    }
    return moved;
}

uint64_t KvArena::grow_bytes(int64_t cells) const {
    if (flat_) return 0;   // already backed
    uint64_t b = 0;
    for (const Array& a : arrays_) b += std::max(need(a, cells), a.mapped()) - a.mapped();
    return b;
}

uint64_t KvArena::demote(uint64_t budget, uint64_t host_reserve, std::string& err) {
    uint64_t moved = 0;
    for (Array& a : arrays_) {
        if (device_only(a.range.get())) continue;
        moved += a.range->demote(budget - moved, host_reserve, err);
        if (!err.empty() || moved >= budget) break;
    }
    return moved;
}

bool KvArena::map(int64_t cells, std::string& err) { return map_impl(cells, err, nullptr, 0); }

bool KvArena::map_tiered(int64_t cells, std::string& err, uint64_t& gpu_budget, uint64_t host_reserve) {
    return map_impl(cells, err, &gpu_budget, host_reserve);
}

bool KvArena::map_impl(int64_t cells, std::string& err, uint64_t* gpu_budget, uint64_t host_reserve) {
    bool any = false;
    std::vector<Array*> ordered;
    for (Array& a : arrays_) if (!gpu_budget || device_only(a.range.get())) ordered.push_back(&a);
    if (gpu_budget) for (Array& a : arrays_) if (!device_only(a.range.get())) ordered.push_back(&a);
    uint64_t flexible = 0;
    if (gpu_budget) for (const Array& a : arrays_) if (!device_only(a.range.get())) flexible += a.range->growth(need(a, cells));
    for (Array* array : ordered) {
        Array& a = *array;
        const uint64_t want = need(a, cells);
        const uint64_t own_flexible = !device_only(a.range.get()) ? a.range->growth(want) : 0;
        uint64_t array_budget = gpu_budget && own_flexible ? kv_device_share(*gpu_budget, 0, 0, own_flexible, flexible, gran_) :
                                gpu_budget ? *gpu_budget : 0;
        for (uint64_t at = a.mapped(); at < want; at = a.mapped()) {
            // this mapping ends at the first grid line past `at`; lines finer than a page are a page apart
            uint64_t end = want;
            const int64_t step = extent_cells_ > 0 ? std::max(extent_cells_, page_cells_) : 0;
            if (step > 0 && step < max_cells()) {
                // Each successive extent starts farther along the same monotone, page-rounded grid.
                int64_t lo = 1, hi = (max_cells() - 1) / step;
                while (lo <= hi) {
                    const int64_t mid = lo + (hi - lo) / 2;
                    const uint64_t boundary = need(a, mid * step);
                    if (boundary > at) { end = std::min(end, boundary); hi = mid - 1; }
                    else lo = mid + 1;
                }
            }
            uint8_t* const base = a.range->data();
            // the range backs [at, end) and zeroes it (a flat range is backed already: it is zeroed here)
            std::string why;
            bool backed = flat_;
            if (!flat_) {
                if (!gpu_budget) backed = a.range->ensure(end, 0, why, nullptr, reservoir_);
                else {
                    if (device_only(a.range.get()) && end - at > *gpu_budget) {
                        recount(); err = "not enough GPU backing for the KV indexer tables"; return false;
                    }
                    const uint64_t device_end = std::min(end, at + std::min(*gpu_budget, array_budget) / gran_ * gran_);
                    const uint64_t before = a.range->backed();
                    if (device_end > at && !a.range->ensure(device_end, 0, why, nullptr, reservoir_)) {
                        if (!a.range->out_of_memory()) { recount(); err = why; return false; }
                    }
                    const uint64_t used = a.range->backed() - before;
                    *gpu_budget -= std::min(*gpu_budget, used);
                    array_budget -= std::min(array_budget, used);
                    if (device_only(a.range.get()) && a.range->backed() < end) {
                        recount(); err = "not enough GPU backing for the KV indexer tables"; return false;
                    }
                    backed = a.range->backed() >= end || a.range->ensure_host(end, host_reserve, why);
                }
            }
            if (!backed) {
                if (gpu_budget && a.range->usable()) a.range->trim(at, reservoir_);
                (void) cudaGetLastError();
                recount();
                if (!a.range->out_of_memory()) {
                    err = "backing new KV pages failed: " + why;
                    return false;
                }
                size_t fb = 0, tb = 0;
                (void) basalt::core::gpu_mem_info(&fb, &tb);
                err = gpu_budget ? why : std::string(kKvNoVram) + " (" + std::to_string(fb >> 20) + " MiB free, " +
                      std::to_string((end - at) >> 20) + " MiB wanted)";
                return false;
            }
            a.extents.push_back({at, end - at});
            const uint64_t have = at < a.contents.size() ? std::min<uint64_t>(end - at, a.contents.size() - at) : 0;
            if ((flat_ && cudaMemset(base + at, 0, (size_t) (end - at)) != cudaSuccess) ||
                (have > 0 && basalt::core::device_copy(base + at, a.contents.data() + at, (size_t) have, cudaMemcpyHostToDevice) != cudaSuccess)) {
                recount();
                err = std::string("zeroing new KV pages failed: ") + cudaGetErrorString(cudaGetLastError());
                return false;
            }
            any = true;
        }
        if (gpu_budget) flexible -= own_flexible;
    }
    recount();
    // the zeroing is ordered before work on any stream that follows
    if (any && cudaDeviceSynchronize() != cudaSuccess) {
        err = std::string("zeroing new KV pages failed: ") + cudaGetErrorString(cudaGetLastError());
        return false;
    }
    return true;
}

bool KvArena::unmap(int64_t cells, std::string& err) {
    for (Array& a : arrays_) {
        const uint64_t want = need(a, cells);
        // the cut: the start of the first mapping at or above `want`
        size_t keep = a.extents.size();
        while (keep > 0 && a.extents[keep - 1].off >= want) --keep;
        if (keep == a.extents.size()) continue;
        const uint64_t cut = a.extents[keep].off;
        if (!flat_) {
            a.range->trim(cut, reservoir_);   // waits for the device first
            if (const uint64_t left = a.range->backed(); left > cut) {
                // the device failed or the driver kept a mapping: the mappings still backed stay counted, the last one cut
                // to what is left of it
                while (!a.extents.empty() && a.extents.back().off >= left) a.extents.pop_back();
                if (!a.extents.empty()) a.extents.back().bytes = left - a.extents.back().off;
                recount();
                err = "the KV pools did not shrink: the device failed, or the driver refused to release a mapping";
                return false;
            }
        }
        a.extents.resize(keep);
    }
    recount();
    return true;
}

uint64_t KvArena::unmap_bytes(int64_t cells) const {
    uint64_t b = 0;
    for (const Array& a : arrays_) {
        const uint64_t want = need(a, cells);
        // the same walk as `unmap`: from the back, while a mapping starts at or above the cut
        size_t keep = a.extents.size();
        while (keep > 0 && a.extents[keep - 1].off >= want) --keep;
        if (keep < a.extents.size()) b += a.range->device_reclaimable(a.extents[keep].off);
    }
    return b;
}

}  // namespace basalt::core
