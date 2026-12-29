// include/basalt/core/kv_placement.hpp - share device backing across KV arrays after reserving device-only tables.
#pragma once

#include <algorithm>
#include <cstdint>

namespace basalt::core {
inline uint64_t kv_device_share(uint64_t budget, uint64_t required, uint64_t own_required,
                                uint64_t flexible, uint64_t total_flexible, uint64_t granule) {
    if (budget < required || own_required > required) return 0;
    const uint64_t room = budget - required;
    if (!flexible || !total_flexible || !granule) return own_required;
    const uint64_t share = flexible >= total_flexible ? room :
        (uint64_t) ((long double) room * flexible / total_flexible);
    return own_required + std::min(flexible, share / granule * granule);
}
}  // namespace basalt::core
