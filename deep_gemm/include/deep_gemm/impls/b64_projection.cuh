#pragma once

#include <deep_gemm/impls/b64_tile.cuh>

namespace deep_gemm::decode_projection {

// A and D can have an extra group dimension interleaved between consecutive rows.
template <class Config, int BlockM, int BlockN, int K, int N, int ARow, int DRow, bool Grouped>
CUTLASS_DEVICE void gemm_tile(int m, int tile_m, int tile_n,
        const cutlass::float_e4m3_t* a, const float* sa,
        const cutlass::float_e4m3_t* b, const float* sb,
        cutlass::bfloat16_t* d, char* smem) {
    using Pipeline = ProjectionPipeline<Config, K, N, ARow, DRow, Grouped ? 8 : 1>;
    const typename Pipeline::Tile tile{a, b, sa, sb, d, tile_m * BlockM, tile_n * BlockN};
    Pipeline pipeline(m, smem);
    const auto operands = pipeline.operands(tile, m);
    auto accum = pipeline.multiply(operands, tile, m, 0);
    if constexpr (!Config::Standalone) {
        cute::cp_async_wait<0>();
        Config::barrier();
    }
    pipeline.store(accum, tile, m, Pipeline::scale_stage(0));
}

// One CTA per tile, with all 256 rows resident. Scales and outputs for
// the grouped projection are interleaved in [token, group, channel] order.
template <int K, bool Packed>
CUTLASS_DEVICE void b64_projection(const ProjectionFp8* a, const float* sa,
        const ProjectionFp8* b, const float* sb, ProjectionBf16* y, char* smem) {
    // Issue the wider tiles first to shorten the last wave.
    const int tile = K == 8192 ? 38 - int(blockIdx.x) :
                     K == 2304 && Packed ? 77 - int(blockIdx.x) : int(blockIdx.x);
    if constexpr (K == 4096) {
        using Tile = B64Tile<ProjectionTile<256, 256, 128, 64, 64, 4, false, true>, 1, true, Packed>;
        const int group = tile / 4;
        gemm_tile<Tile, 256, 256, K, 1024, 8 * K, 8192, true>(
            256, 0, tile % 4, a + group * K, sa + group,
            b + group * 1024 * K, sb + group * 1024, y + group * 1024, smem);
    } else if constexpr (K == 5120) {
        // Keep the ordinary shared-expert paths on their original schedules.
        using Tile = B64Tile<ProjectionTile<256, 128, 128, 32, 64, 4, false, true>, 1, Packed, Packed>;
        gemm_tile<Tile, 256, 128, K, 4608, K, 4608, false>(
            256, 0, tile, a, sa, b, sb, y, smem);
    } else if constexpr (K == 2304) {
        // Two resident CTAs per CU hide the short reduction's startup cost.
        // 70 * 64 + 8 * 80 covers the output without padding.
        using Narrow = B64Tile<ProjectionTile<256, 64, 128, 64, 32, 3, false, true>, Packed ? 1 : 2, Packed, Packed>;
        using Wide = B64Tile<ProjectionTile<256, 80, 128, 32, 80, 3, false, true>, Packed ? 1 : 2, Packed, Packed>;
        static_assert(Narrow::ThreadNum == 256 && Wide::ThreadNum == 256);
        const int column = tile * 64 + max(tile - 70, 0) * 16;
        const auto project = [&](auto config) {
            using Tile = decltype(config);
            gemm_tile<Tile, 256, Tile::N, K, Tile::N, K, 5120, false>(
                256, 0, 0, a, sa, b + column * (Packed ? 128 : K), sb + column, y + column, smem);
        };
        if (tile < 70)
            project(Narrow{});
        else
            project(Wide{});
    } else if constexpr (K == 8192 && Packed) {
        using Pipe = ProjectionPipeline<PackedOBTile, K, 128, K, 5120, 1>;
        const int col = int(blockIdx.x) * 128;
        const typename Pipe::Tile work{a, b + col * 128, sa, sb + col, y + col, 0, 0};
        Pipe pipe(256, smem);
        const auto operands = pipe.operands(work, 256);
        const auto finish = [&](auto partition) {
            constexpr auto part = decltype(partition)::value;
            const auto accum = pipe.template multiply<part>(operands, work, 256, 0);
            pipe.template store<part>(accum, work, 256, Pipe::scale_stage(0));
        };
        if (PackedOBTile::has_tail() && threadIdx.x >= 12 * 32)
            finish(cute::C<OColumnPartition::WithTail>{});
        else
            finish(cute::C<OColumnPartition::Full>{});
    } else {
        static_assert(K == 8192 && !Packed);
        // 31 * 128 + 8 * 144 = 5120. Avoid a second wave for the 40th tile.
        using Narrow = B64Tile<ProjectionTile<256, 128, 128, 64, 32, 4, false, true>, 4, true, false>;
        using Wide = B64Tile<ProjectionTile<256, 144, 128, 48, 48, 4, false, true, true, false, false, true>, 4, true, false>;
        static_assert(Narrow::ThreadNum == 512 && Wide::ThreadNum == 512);
        const int column = tile * 128 + max(tile - 31, 0) * 16;
        const auto project = [&](auto config) {
            using Tile = decltype(config);
            using Pipe = ProjectionPipeline<Tile, K, Tile::N, K, 5120, 1>;
            const typename Pipe::Tile work{a, b + column * K, sa, sb + column, y + column, 0, 0};
            Pipe pipe(256, smem);
            const auto operands = pipe.operands(work, 256);
            const auto finish = [&](auto partition) {
                constexpr auto part = decltype(partition)::value;
                const auto accum = pipe.template multiply<part>(operands, work, 256, 0);
                pipe.template store<part>(accum, work, 256, Pipe::scale_stage(0));
            };
            if constexpr (Tile::MainM == Tile::M)
                finish(cute::C<OColumnPartition::Full>{});
            else if (threadIdx.x < Tile::MainThreads)
                finish(cute::C<OColumnPartition::MainRows>{});
            else
                finish(cute::C<OColumnPartition::LastRows>{});
        };
        if (tile < 31)
            project(Narrow{});
        else
            project(Wide{});
    }
}

// Reuse the exact static B64 weight layout. WO-A and W13 require four
// and two warp columns respectively to undo their channel permutations.
template <int M, int K, int WM, int WN>
CUTLASS_DEVICE void short_projection(const ProjectionFp8* a, const float* sa,
        const ProjectionFp8* b, const float* sb, ProjectionBf16* y, char* smem) {
    static_assert(M == 24 || M == 32 || M == 48 || M == 64 || M == 96 || M == 128 || M == 192);
    static_assert((M != 24 && M != 48) || K == 5120 || K == 2304);
    constexpr int TileM = M == 24 ? 32 : M;
    constexpr int N = K == 4096 ? 256 : 128;
    using T = B64Tile<ProjectionTile<TileM, N, 128, WM, WN, K == 2304 ? 3 : 4, false, true>,
                      1, true, true, M>;
    const int tile = blockIdx.x;
    if constexpr (K == 4096) {
        static_assert(WN == 64);
        const int group = tile / 4;
        gemm_tile<T, M, N, K, 1024, 8 * K, 8192, true>(
            M, 0, tile % 4, a + group * K, sa + group,
            b + group * 1024 * K, sb + group * 1024, y + group * 1024, smem);
    } else if constexpr (K == 5120) {
        static_assert(WN == 64);
        gemm_tile<T, M, N, K, 4608, K, 4608, false>(
            M, 0, tile, a, sa, b, sb, y, smem);
    } else {
        static_assert(K == 2304 || K == 8192);
        const int col = tile * N;
        gemm_tile<T, M, N, K, N, K, 5120, false>(
            M, 0, 0, a, sa, b + col * 128, sb + col, y + col, smem);
    }
}

} // namespace deep_gemm::decode_projection
