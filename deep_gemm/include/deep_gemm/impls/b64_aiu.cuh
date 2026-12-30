#pragma once

#include <cstdint>
#include <cutlass/cutlass.h>

namespace deep_gemm {

// Each warp issues a complete swizzled K128 strip. Keep reused activations
// cacheable and use the AIU .rt policy for single-pass FP8 weights.
template <int Rows, int Pitch, bool Weight>
CUTLASS_DEVICE void b64_load_strip(void* dst, const void* src, int col, int row = 0,
                                  int height = Rows) {
    static_assert(Rows % 16 == 0 && Pitch % 128 == 0);
    const uint64_t pitch = Pitch;
    const uint64_t stride = pitch * height;
    if constexpr (Weight) {
        asm volatile(
            "ppu.cp.async.aiu.bulk.tensor.shared.global.2d.tile.rt.LLC::128B.padz.swzl.b8"
            "[%0], [%1], {%2, %3, %4}, {%5, %6, %7}, {%8, %9}, {%10, %11, %12}, %13;\n"
            :: "r"(dst), "l"(src), "r"(Pitch), "r"(height), "r"(1),
               "r"(128), "r"(Rows), "r"(1), "l"(pitch), "l"(stride),
               "r"(col), "r"(row), "r"(0), "r"(0));
    } else {
        asm volatile(
            "ppu.cp.async.aiu.bulk.tensor.shared.global.2d.tile.LLC::128B.padz.swzl.b8"
            "[%0], [%1], {%2, %3, %4}, {%5, %6, %7}, {%8, %9}, {%10, %11, %12}, %13;\n"
            :: "r"(dst), "l"(src), "r"(Pitch), "r"(height), "r"(1),
               "r"(128), "r"(Rows), "r"(1), "l"(pitch), "l"(stride),
               "r"(col), "r"(row), "r"(0), "r"(0));
    }
}

} // namespace deep_gemm
