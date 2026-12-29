// core::ElasticArray: growing by steps keeps every byte already backed at its address, zeroes the new bytes, and `growth`
// names exactly what a grow maps; a trim followed by a grow zeroes again; a grow or a session's back that fails part way
// gives back what it mapped. Needs a CUDA device; skips (77) without one.
#include "basalt/core/elastic_array.hpp"
#include "basalt/core/kv_reservoir.hpp"
#include "basalt/core/kv_placement.hpp"
#include "basalt/core/pooled_kv.hpp"
#include "basalt/core/vmm.hpp"
#include "basalt/platform/system.hpp"

#include <cuda_runtime.h>

#include <cstdint>
#include <cstdlib>
#include <cstdio>
#include <string>
#include <vector>

namespace {
int fails = 0;
void check(bool ok, const char* what) {
    if (!ok) {
        std::printf("FAIL %s\n", what);
        ++fails;
    }
}

// the bytes [from, to) of the array, read back
std::vector<uint8_t> read(const basalt::core::ElasticArray& a, uint64_t from, uint64_t to) {
    std::vector<uint8_t> h(to - from);
    if (cudaMemcpy(h.data(), a.data() + from, h.size(), cudaMemcpyDeviceToHost) != cudaSuccess) h.clear();
    return h;
}

uint8_t pattern(uint64_t i) { return (uint8_t) (i * 131u + 7u); }
}  // namespace

int main() {
    using basalt::core::kv_device_share;
    check(kv_device_share(24, 8, 4, 32, 64, 2) == 12, "KV gets its fair device share after all tables are reserved");
    check(kv_device_share(8, 8, 4, 32, 64, 2) == 4, "no optional KV consumes another layer's table reservation");
    check(kv_device_share(7, 8, 4, 32, 64, 2) == 0, "an insufficient table budget is rejected");
    check(kv_device_share(14, 4, 4, 64, 64, 4) == 12, "the last layer takes remaining whole GPU granules");
    check(kv_device_share(UINT64_MAX, 0, 0, UINT64_MAX / 4, UINT64_MAX, 4096) <= UINT64_MAX / 4,
          "large KV shares do not overflow integer multiplication");
    int n = 0;
    if (cudaGetDeviceCount(&n) != cudaSuccess || n == 0 || !basalt::core::vmm::supported()) {
        cudaGetLastError();
        std::puts("no CUDA device with virtual memory management: skipped");
        return 77;
    }
    using basalt::core::ElasticArray;
    const uint64_t gran = basalt::core::vmm::granularity();
    const uint64_t step = gran * 4;
    ElasticArray a;
    std::string err;
    check(a.open(step * 12 + 12345, err), "open reserves the range");
    check(a.backed() == 0 && a.capacity() >= step * 12 + 12345, "nothing is backed after open");
    check(a.growth(1) == step && a.growth(step) == step && a.growth(step + 1) == 2 * step, "growth rounds up to whole steps");
    check(a.growth(a.capacity() + 1) == 0, "growth of more than the range is 0 (ensure refuses it)");
    check(a.ensure(step / 3, 0, err) && a.backed() == step, "the first ensure backs one step");
    check(a.growth(step / 3) == 0, "growth of what is backed is 0");
    uint8_t* const base = a.data();
    std::vector<uint8_t> want(step);
    for (uint64_t i = 0; i < step; ++i) want[i] = pattern(i);
    check(cudaMemcpy(base, want.data(), step, cudaMemcpyHostToDevice) == cudaSuccess, "write a pattern into the backed bytes");
    // grow past each step boundary: the old bytes stay where they were, the new ones are zero, the address does not move
    for (int k = 2; k <= 9; ++k) {
        const uint64_t ask = step * (uint64_t) (k - 1) + 1;
        const uint64_t g = a.growth(ask), before = a.backed();
        check(a.ensure(ask, 0, err), "ensure past a step boundary");
        check(a.backed() == before + g && a.backed() == step * (uint64_t) k, "growth named what the ensure mapped");
        check(a.data() == base, "the address does not move");
        check(read(a, 0, before) == want, "the bytes backed before the grow are unchanged");
        const std::vector<uint8_t> fresh = read(a, before, a.backed());
        bool zero = !fresh.empty();
        for (uint8_t b : fresh) zero = zero && b == 0;
        check(zero, "the bytes a grow adds are zero");
        want.resize(a.backed(), (uint8_t) k);
        check(cudaMemcpy(base + before, want.data() + before, step, cudaMemcpyHostToDevice) == cudaSuccess, "write the new step");
    }
    check(a.span(step + 1) == 2 * step && a.growth(step + 1) == 0 && a.span(0) == 0, "span counts from nothing, growth from what is backed");
    // trim: whole steps past `bytes` go, the range stays; a grow again gives zeroed bytes at the same addresses
    a.trim(step * 3);
    want.resize(step * 3);
    check(a.backed() == step * 3 && a.data() == base, "trim keeps the steps up to the bytes asked");
    check(read(a, 0, step * 3) == want, "trim leaves the kept steps as they were");
    check(a.ensure(step * 6, 0, err) && a.backed() == step * 6, "a grow after a trim backs the range again");
    check(read(a, 0, step * 3) == want, "regrowth leaves the retained steps unchanged");
    const std::vector<uint8_t> again = read(a, step * 3, step * 6);
    bool zero = !again.empty();
    for (uint8_t b : again) zero = zero && b == 0;
    check(zero, "bytes backed again after a trim are zero");
    check(!a.ensure(a.capacity() + 1, 0, err), "an ensure past the range is refused");
    {   // a large single-shot grow (e.g. a slot's first prompt of 150k+ tokens) must still trim cleanly when a shorter
        // prompt arrives, both with default step_granules and with PooledKv's step_granules=1
        ElasticArray big;
        check(big.open(gran * 32, err, 1), "open single-granule array for single-shot grow + partial trim");
        check(big.ensure(gran * 24, 0, err) && big.backed() == gran * 24, "single-shot grow backs 24 granules");
        std::vector<uint8_t> keep(gran * 4);
        for (uint64_t i = 0; i < keep.size(); ++i) keep[i] = pattern(i + 19);
        check(cudaMemcpy(big.data(), keep.data(), keep.size(), cudaMemcpyHostToDevice) == cudaSuccess, "write retained prefix");
        big.trim(gran * 4);
        check(big.backed() == gran * 4, "partial trim after single-shot grow releases tail extents");
        check(read(big, 0, gran * 4) == keep, "partial trim preserves retained prefix bytes");
        check(big.ensure(gran * 12, 0, err) && big.backed() == gran * 12, "regrow after single-shot partial trim succeeds");
        const std::vector<uint8_t> regrown = read(big, gran * 4, gran * 12);
        bool regrown_zero = !regrown.empty();
        for (uint8_t b : regrown) regrown_zero = regrown_zero && b == 0;
        check(regrown_zero, "regrown bytes after single-shot partial trim are zero");
    }
    // with a KV floor held: the pages come from the reservoir (free VRAM does not move below the floor), are zeroed again on
    // reuse, and a trim gives them back to the floor first
    {
        ElasticArray coarse;
        check(coarse.open(gran * 4, err, 1) && coarse.ensure(gran * 3, 0, err), "open indivisible GPU extent");
        check(cudaMemset(coarse.data(), 0x6b, gran * 3) == cudaSuccess, "write indivisible GPU extent");
        check(coarse.demote(gran, 1ull << 30, err) == gran * 3 && coarse.host_bytes() == gran * 3,
              "a workspace target smaller than one allocation still releases its indivisible GPU extent");
        check(read(coarse, 0, gran * 3) == std::vector<uint8_t>(gran * 3, 0x6b), "coarse demotion preserves every byte");
        using basalt::core::KvReservoir;
        const auto free_mib = [] { size_t f = 0, t = 0; cudaMemGetInfo(&f, &t); return (int64_t) (f >> 20); };
        uint64_t created = 0, released = 0;
        const basalt::core::PageSource pages{
            [&](uint64_t bytes, bool* oom) {
                const auto handle = basalt::core::vmm::create(bytes, oom);
                if (handle) ++created;
                return handle;
            },
            [&](unsigned long long handle) {
                basalt::core::vmm::release(handle);
                ++released;
            },
        };
        // A paging driver can move its global free-memory reading when an already-held page is mapped.
        const bool check_free_vram = !basalt::platform::gpu_memory_pages();
        KvReservoir res;
        ElasticArray b, c;
        check(res.hold(8 * gran, gran, pages, err) && created == 8, "the floor holds eight device pages");
        check(b.open(gran * 20, err, 1) && c.open(gran * 20, err, 1), "open two arrays");
        const int64_t f0 = check_free_vram ? free_mib() : 0;
        check(b.ensure(gran * 6, 0, err, nullptr, &res) && b.backed() == gran * 6 && res.free_pages() == 2, "an ensure takes the floor's pages");
        check(created == 8 && released == 0, "an ensure inside the floor does not allocate or release a device page");
        if (check_free_vram) check(std::llabs(free_mib() - f0) <= 8, "free VRAM does not move inside the floor");
        std::vector<uint8_t> ones(gran * 6, 0x5a);
        check(cudaMemcpy(b.data(), ones.data(), ones.size(), cudaMemcpyHostToDevice) == cudaSuccess, "write the pages");
        check(c.ensure(gran * 5, 0, err, nullptr, &res) && c.backed() == gran * 5 && res.owned_pages() == 11 && created == 11, "past the floor pages are created");
        b.trim(0, &res);
        check(b.backed() == 0 && res.owned_pages() == 8 && res.free_pages() == 3 && released == 3, "a trim releases the pages above the floor and keeps the rest");
        c.trim(0, &res);
        check(res.owned_pages() == 8 && res.free_pages() == 8 && released == 3, "the floor is whole again and never shrinks");
        check(b.ensure(gran * 6, 0, err, nullptr, &res) && created == 11 && released == 3, "regrow from the reused pages");
        const std::vector<uint8_t> z = read(b, 0, gran * 6);
        bool zeroed = !z.empty();
        for (uint8_t x : z) zeroed = zeroed && x == 0;
        check(zeroed, "reused pages are zeroed again");
    }
    // a page source that creates `left` pages, then fails as a card out of memory does
    int left = 0;
    basalt::core::PageSource scarce;
    scarce.create = [&left](uint64_t bytes, bool* oom) -> unsigned long long {
        if (left <= 0) {
            if (oom) *oom = true;
            return 0;
        }
        --left;
        return basalt::core::vmm::create(bytes, oom);
    };
    scarce.release = [](unsigned long long h) { basalt::core::vmm::release(h); };
    {   // a grow the reservoir cannot finish gives back every page it took and backs nothing
        basalt::core::KvReservoir res;
        ElasticArray d;
        check(res.open(gran, scarce) && d.open(gran * 8, err, 1), "open a reservoir that runs out and an array");
        left = 3;
        check(!d.ensure(gran * 5, 0, err, nullptr, &res) && d.out_of_memory(), "a grow past the pages the card gives fails");
        check(d.backed() == 0 && d.usable() && res.owned_pages() == 0, "the pages it took went back and were released");
        left = 8;
        check(d.ensure(gran * 5, 0, err, nullptr, &res) && d.backed() == gran * 5, "the grow succeeds once the pages come");
        d.trim(0, &res);
        check(res.owned_pages() == 0, "a trim releases them");
    }
    {   // a session's back that maps its first cache and fails on its second gives the first one's pages back, so nothing
        // stays pinned that a trim could not reach; pages_growth counts from nothing, growth from what is backed
        basalt::core::SharedKvPool shared;
        constexpr uint64_t kBudget = 1ull << 40;
        shared.pool.set_budget(kBudget);
        check(shared.reservoir.open(gran, scarce), "open the pool's reservoir");
        basalt::core::PooledKv pk;
        check(pk.add(gran, 64, err) != nullptr && pk.add(gran, 64, err) != nullptr, "two caches of a granule a position");
        left = 4;
        bool refused = false;
        check(!pk.back(4, shared, nullptr, refused, err) && refused, "the second cache cannot be mapped");
        check(pk.backed() == 0 && pk.backing() == 0, "the first cache gave its pages back");
        check(shared.pool.free() == kBudget && shared.reservoir.owned_pages() == 0, "the pool and the reservoir count nothing");
        left = 1 << 20;
        check(pk.back(4, shared, nullptr, refused, err) && pk.backing() == 8 * gran, "the back succeeds once the pages come");
        check(pk.pages_growth(4) == 8 * gran && pk.pages_growth(6) == 12 * gran, "pages_growth counts from nothing");
        check(pk.growth(6) == 4 * gran, "growth counts from what is backed");
        pk.trim(0, shared);
        check(pk.backing() == 0 && shared.pool.free() == kBudget && shared.reservoir.owned_pages() == 0, "trim(0) gives everything back");
    }
    {   // PooledKv::fits_after: two sessions over one pool (fixed state + unmapped reservation + cells)
        basalt::core::SharedKvPool shared;
        shared.pool.set_budget(10 * gran);
        basalt::core::PooledKv a, b;
        check(a.add(gran, 16, err) != nullptr && a.add_fixed(gran, err) != nullptr, "session a");
        check(b.add(gran, 16, err) != nullptr && b.add_fixed(gran, err) != nullptr, "session b");
        a.set_unmapped(gran);
        b.set_unmapped(gran);
        bool refused = false;
        // a holds 4 cells + 1 fixed + 1 unmapped = 6 granules (4 free)
        check(a.back(4, shared, nullptr, refused, err) && a.pool_held() == 6 * gran, "a backs 6 granules");
        check(b.pool_held() == 0 && shared.pool.free() == 4 * gran, "b holds nothing, 4 granules free");
        // b needs 2 cells + 1 fixed + 1 unmapped = 4 granules: fits now (-1, not pool-limited)
        check(b.fits_after(2, shared, a) == -1, "b already fits in free room");
        // b needs 5 cells + 1 fixed + 1 unmapped = 7 granules: refused beside a, fits once a leaves (4 + 6 = 10 >= 7)
        check(!b.back(5, shared, nullptr, refused, err) && refused, "b refused beside a");
        check(b.fits_after(5, shared, a) == 1, "b fits once a leaves");
        // b needs 9 cells + 1 fixed + 1 unmapped = 11 granules: still short even once a leaves (10 < 11)
        check(b.fits_after(9, shared, a) == 0, "b still short even after a leaves");
        a.trim(0, shared);
        check(a.pool_held() == 0 && shared.pool.free() == 10 * gran, "a leaves pool");
        check(b.back(5, shared, nullptr, refused, err), "b backs after a leaves");
        b.trim(0, shared);
    }
    {   // ElasticArray::reclaimable(keep) matches what trim(keep) actually releases
        ElasticArray e;
        check(e.open(gran * 8, err, 1) && e.ensure(gran * 2, 0, err) && e.ensure(gran * 5, 0, err) && e.backed() == 5 * gran,
              "open two extents totaling 5 granules");
        check(e.reclaimable(0) == 5 * gran, "reclaimable(0) is full backing");
        check(e.reclaimable(2 * gran) == 3 * gran, "reclaimable(2 granules) leaves the first extent");
        check(e.reclaimable(5 * gran) == 0, "reclaimable(backed) is 0");
        const uint64_t before = e.backed();
        e.trim(2 * gran);
        check(before - e.backed() == 3 * gran && e.reclaimable(2 * gran) == 0, "trim(2 granules) matches reclaimable");
        e.trim(0);
        check(e.reclaimable(0) == 0, "empty array has 0 reclaimable");
    }
    if (const uint64_t hg = basalt::core::vmm::host_granularity(); hg && gran % hg == 0) {
        ElasticArray mixed;
        check(mixed.open(gran * 8, err, 1), "open mixed backing range");
        check(mixed.ensure(gran, 0, err), "GPU first extent");
        std::vector<uint8_t> prefix(gran, 0x5a);
        check(cudaMemcpy(mixed.data(), prefix.data(), gran, cudaMemcpyHostToDevice) == cudaSuccess, "write GPU prefix");
        uint8_t* const addr = mixed.data();
        check(mixed.ensure_host(gran * 3, 1ull << 30, err), "extend only new pages into RAM");
        check(mixed.data() == addr && mixed.backed() == gran * 3 && mixed.host_bytes() == gran * 2,
              "mixed backing retains addresses and counts RAM separately");
        check(read(mixed, 0, gran) == prefix, "host growth preserves GPU prefix");
        check(read(mixed, gran, gran * 3) == std::vector<uint8_t>(gran * 2, 0), "new host pages are zero");
        check(!mixed.ensure_host(gran * 4, UINT64_MAX, err) && mixed.host_bytes() == gran * 2,
              "RAM reserve refuses growth without changing existing backing");
        check(cudaMemset(mixed.data() + gran, 0x33, gran * 2) == cudaSuccess, "write host KV contents before promotion");
        err.clear();
        check(mixed.promote(0, err) == 0 && mixed.host_bytes() == gran * 2, "promotion needs actual GPU budget");
        check(mixed.promote(gran * 2, err) == gran * 2 && mixed.host_bytes() == 0 && mixed.data() == addr,
              "free GPU memory takes RAM pages back at the same addresses");
        check(read(mixed, gran, gran * 3) == std::vector<uint8_t>(gran * 2, 0x33), "promotion preserves every host byte");
        check(mixed.ensure(gran * 4, 0, err), "available GPU backs subsequent growth");
        check(mixed.device_reclaimable() == gran * 4, "promoted GPU pages count as reclaimable VRAM");
        check(mixed.demote(gran * 2, UINT64_MAX, err) == 0 && mixed.host_bytes() == 0,
              "a RAM reserve prevents demotion without touching GPU pages");
        err.clear();
        const auto before_demote = read(mixed, 0, gran * 4);
        const uint64_t demoted = mixed.demote(gran * 2, 1ull << 30, err);
        check(demoted >= gran * 2 && err.empty() && mixed.host_bytes() == demoted,
              "live GPU extents move to RAM toward the byte target");
        check(mixed.data() == addr && mixed.backed() == gran * 4 && read(mixed, 0, gran * 4) == before_demote,
              "demotion preserves addresses, capacity and every live byte");
        check(mixed.promote(demoted, err) == demoted && read(mixed, 0, gran * 4) == before_demote,
              "demoted pages promote again without corrupting their contents");
        ElasticArray batch_promote;
        check(batch_promote.open(gran * 16, err, 1) && batch_promote.ensure_host(gran * 12, 1ull << 30, err),
              "open several host extents for a batched promotion");
        check(cudaMemset(batch_promote.data(), 0x4c, gran * 12) == cudaSuccess, "write host extents before batched promotion");
        const auto batch_addr = batch_promote.data();
        check(batch_promote.promote(gran * 8, err) == gran * 8 && batch_promote.host_bytes() == gran * 4 &&
              batch_promote.data() == batch_addr && read(batch_promote, 0, gran * 12) == std::vector<uint8_t>(gran * 12, 0x4c),
              "batched copies preserve all extents and obey the GPU byte budget");
        check(batch_promote.promote(gran * 4, err) == gran * 4 && batch_promote.host_bytes() == 0 &&
              read(batch_promote, 0, gran * 12) == std::vector<uint8_t>(gran * 12, 0x4c),
              "the remaining host extents promote without changing earlier copies");
        mixed.trim(gran);
        check(mixed.host_bytes() == 0 && mixed.backed() == gran && read(mixed, 0, gran) == prefix,
              "trim releases host tail and preserves GPU prefix");
        using basalt::core::KvReservoir;
        KvReservoir res;
        const basalt::core::PageSource pages{
            [](uint64_t bytes, bool* oom) { return basalt::core::vmm::create(bytes, oom); },
            [](unsigned long long h) { basalt::core::vmm::release(h); }};
        ElasticArray pooled;
        check(res.hold(gran * 2, gran, pages, err) && pooled.open(gran * 4, err, 1), "open mixed reservoir range");
        check(pooled.ensure(gran, 0, err, nullptr, &res) && pooled.ensure_host(gran * 3, 1ull << 30, err),
              "reservoir GPU pages can precede RAM pages");
        err.clear();
        check(pooled.promote(gran, err) == gran && pooled.host_bytes() == gran && res.free_pages() == 0,
              "promotion reuses free GPU floor pages without mixing host handles into the reservoir");
        pooled.trim(0, &res);
        check(res.free_pages() == 2 && pooled.host_bytes() == 0 && pooled.backed() == 0,
              "host handles never enter GPU reservoir on trim");
    }
    check(cudaGetLastError() == cudaSuccess, "no sticky error");
    std::printf(fails == 0 ? "elastic_array_test: ok\n" : "elastic_array_test: %d failures\n", fails);
    return fails == 0 ? 0 : 1;
}
