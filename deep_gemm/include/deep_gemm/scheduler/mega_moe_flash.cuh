#pragma once

#include <cstdint>

namespace deep_gemm::sched {

// A full wave is issued directly to the CTAs that do not own a copy.
// All CTAs can pop the remaining tickets after finishing their other work.
struct FlashGemm1Tail {
    uint32_t workers, reserved, prefix, end;

    __host__ __device__ static constexpr FlashGemm1Tail plan(
            uint32_t blocks, uint32_t columns, uint32_t grid, uint32_t copies) {
        if (!blocks || grid <= copies || grid < 2 * columns)
            return {};
        const uint32_t workers = grid - copies;
        const uint32_t prefix = blocks - columns;
        const uint32_t leftover = prefix % workers;
        // Split only the final M block, and only if both halves and any
        // remaining wide tiles still fit in a single wave.
        if (leftover + 2 * columns > grid)
            return {};
        return {workers, prefix - leftover, prefix, prefix + 2 * columns};
    }

    __host__ __device__ constexpr uint32_t first(
            uint32_t cta, uint32_t pairs, uint32_t helper_start) const {
        if (cta < pairs || (cta >= helper_start && cta < helper_start + pairs))
            return reserved;
        return cta - pairs - (cta >= helper_start + pairs ? pairs : 0u);
    }
};

// With 16 warps per CTA, four 4-warp groups own complete waves. Three
// 5-warp groups can retire a short final wave in fewer column iterations.
__host__ __device__ constexpr int flash_reduce_prefix(int tokens, int grid) {
    const int tail = tokens % (4 * grid);
    return tail <= 3 * grid ? tokens - tail : tokens;
}

}  // namespace deep_gemm::sched
