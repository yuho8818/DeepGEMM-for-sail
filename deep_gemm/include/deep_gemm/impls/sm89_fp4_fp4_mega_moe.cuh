#pragma once

// Include this first to select the Actlize epilogue parameter layout.
#include <accutlass.hpp>
#include <cstdint>
#include <hggc.h>
#include <hggc_bf16.h>
#include <hggc_runtime.h>

#include <deep_gemm/common/types.cuh>
#include <deep_gemm/layout/dispatch_layout.cuh>
#include <deep_gemm/layout/mega_moe.cuh>
#include <deep_gemm/scheduler/sm89_mega_moe.cuh>
#include <deep_gemm/scheduler/mega_moe_flash.cuh>

#include <cutlass/gemm/config/gemm_configs.hpp>
#include <cutlass/gemm/config/gemm_operands.hpp>
#include <deep_gemm/mma/fp4_mma.cuh>
#include <deep_gemm/mma/fp4_mma_overlap_prologue.cuh>
#include <deep_gemm/epilogue/fp4_epilogue_silu_and_mul_post_quant.cuh>
#include <deep_gemm/epilogue/mega_moe_l2_epilogue.cuh>
#include <deep_gemm/impls/fp4_mega_moe_dispatch.cuh>
#include <deep_gemm/impls/mega_moe_dispatch.cuh>
#include <deep_gemm/comm/barrier.cuh>

namespace deep_gemm {
using namespace cute;

template <int N, int K, int BM, int BN, int BK, int WM, int WN,
          int Groups, int Stages, int Ranks, int NumSms, MegaMoEPhaseKind Stage,
          int CopyBlocks = 0, int KTilesPerFlag = 0,
          int TopK = 1,
          bool ApplyClamp = false, bool WideScatterOffset = false,
          bool WarpPipeline = false,
          GatedActivation Activation = GatedActivation::SwiGLU,
          bool kHasLinearBeta = true, bool FastMath = true, bool HasReplicas = false,
          Stage1RoutePolicy Routes = Stage1RoutePolicy::PerToken,
          bool L2OverlapPrologue = false,
          int L2PipelineSlots = 0, bool RegisterPipeline = false, bool OverlapScatter = false>
struct MegaMoEMxfp4Kernel {
    static_assert(Stage == MegaMoEPhaseKind::Linear1 || Stage == MegaMoEPhaseKind::Linear2,
                  "unsupported MegaMoE stage");
    static constexpr bool kIsLinear1 = Stage == MegaMoEPhaseKind::Linear1;
    static constexpr bool kRegisterActivation = RegisterPipeline && kIsLinear1;
    static_assert(!OverlapScatter || (WarpPipeline && !L2OverlapPrologue));
    static constexpr bool kFlashL1 = kIsLinear1 && N == 4608 && K == 2560 && TopK == 6;
    // On long register-pipeline queues, keep the original full-row
    // copies. Splitting them delays the next expert without freeing a CTA.
    static constexpr bool kShortQueue = !kRegisterActivation || Groups + CopyBlocks <= NumSms;
    // Scale rows and payload rows must use the same permutation. With only
    // one remote peer, rotating its rows cannot spread traffic.
    static constexpr bool kStagger = kFlashL1 && kShortQueue && Ranks > 2;
    // Two halves require two ready flags and halve the number of distinct
    // experts in flight. Reserve a pair per slot in the wave estimate.
    // Large shared-memory tiles also use pairing for the narrow tail.
    static constexpr bool kPairBudget = 2 * Groups + CopyBlocks <= NumSms ||
        (!kRegisterActivation && BM == 256 && BK == 128);
    static constexpr bool kPairedCopy = kFlashL1 && kShortQueue && kPairBudget && BM >= 128 && BM % 64 == 0 &&
        (BK == 64 || BK == 128) && CopyBlocks >= 2 && !DG_MEGAMOE_SPLIT_SYNC;
    static constexpr bool kPackRows = kFlashL1 && !kRegisterActivation && (BN == 128 || BN == 256);
    static constexpr bool kRotate = kFlashL1 && kShortQueue && BK == 128 && Stages == 3;
    // The narrow tile has a different warp layout. Only the shared-memory
    // activation path can switch widths, and it uses direct expert weights.
    static constexpr bool kNarrowTail = kPairedCopy && kPackRows && kRotate && !HasReplicas &&
        BM == 256 && BN == 256 && WM == 64 && WN == 64;

    static constexpr int kWarpPipelineSlots = L2PipelineSlots > 0 ? L2PipelineSlots :
        ((BM == 64 && WM == 32) ? 2 : 3);
    // Three slots hold 96 rows. The four-slot pipeline already overlaps
    // a whole tile and has its own handoff protocol.
    static constexpr bool kPartialScatter = !kIsLinear1 && N == 5120 && K == 1152 &&
        WarpPipeline && !L2OverlapPrologue && !OverlapScatter && BM == 128 && kWarpPipelineSlots == 3;
    static constexpr bool kDeferEpilogue = kRegisterActivation || OverlapScatter || kPartialScatter;
    static constexpr bool kBalanceScatterTail = RegisterPipeline && WarpPipeline && !OverlapScatter;
    static_assert(!WarpPipeline || (!kIsLinear1 && BN == 256 && WN == 64 && N % BN == 0 &&
                  ((BM == 64 && BK == 64 && WM == 32 && (Stages == 3 || Stages == 4)) ||
                   (BM == 128 && BK == 128 && WM == 64 && Stages == 3))),
                  "unsupported scatter warp pipeline geometry");
    static_assert(!L2OverlapPrologue || (!kIsLinear1 && WarpPipeline && math::ceil_div(K, BK) > Stages),
                  "unsupported L2 overlap-prologue geometry");
    using WarpOnM = Int<BM / WM>;
    using WarpOnN = Int<BN / WN>;
    using Arch = cutlass::arch::PPU0015;
    using StrideCD = cutlass::detail::TagToStrideC_t<cutlass::layout::RowMajor>;
    using ElementD = std::conditional_t<kIsLinear1, uint8_t, cutlass::bfloat16_t>;
    static constexpr auto kGemmType = GemmType::MegaMoE;
    static constexpr auto kEpilogue = kIsLinear1 ? EpilogueType::SiluAndMulPostQuantFp4 : EpilogueType::Default;

    using OperandA = cutlass::gemm::config::DefaultGemm_AIU_Operand<
        Arch, cutlass::float4_t, false, Int<BM>, Int<BK>, false>;
    using OperandB = cutlass::gemm::config::DefaultGemm_AIU_Operand<
        Arch, cutlass::float4_t, false, Int<BN>, Int<BK>, true>;
    using OperandSFA = cutlass::gemm::config::DefaultGemm_AIU_Operand<
        Arch, uint16_t, true, Int<(BM == 288 ? 32 : BM)>, Int<BK / 32>, true, 0, false>;
    using OperandSFB = cutlass::gemm::config::DefaultGemm_AIU_Operand<
        Arch, uint16_t, true, Int<(BN < 16 ? 16 : BN)>, Int<BK / 32>, true, 0, false>;
    using Mma = TiledMMA<MMA_Atom<PPU0015_16x16x64_F32F4F4F32_TN>,
                         Layout<Shape<WarpOnM, WarpOnN, _1>>>;
    using BaseMainloop = cutlass::gemm::collective::CollectiveMmaScaleFp4<
        cutlass::gemm::MainloopWithScalePPU0015Aiu<Stages>, Shape<Int<BM>, Int<BN>, Int<BK>>,
        cutlass::float4_t, cutlass::detail::TagToStrideA_t<cutlass::layout::RowMajor>,
        cutlass::float4_t, cutlass::detail::TagToStrideB_t<cutlass::layout::ColumnMajor>, Mma,
        typename OperandA::GmemTiledCopy, typename OperandA::SmemLayoutAtom,
        typename OperandA::SmemCopyAtom, identity,
        typename OperandB::GmemTiledCopy, typename OperandB::SmemLayoutAtom,
        typename OperandB::SmemCopyAtom, identity,
        uint16_t, cutlass::detail::TagToStrideA_t<cutlass::layout::ColumnMajor>,
        typename OperandSFA::GmemTiledCopy, typename OperandSFA::SmemLayoutAtom,
        uint16_t, cutlass::detail::TagToStrideB_t<cutlass::layout::RowMajor>,
        typename OperandSFB::GmemTiledCopy, typename OperandSFB::SmemLayoutAtom,
        FP4DynamicTileId::Disabled,
        kIsLinear1 ? math::ceil_div(K * 2, 64) : 0,
        WarpPipeline, kRegisterActivation, RegisterPipeline && WarpPipeline,
        kRotate, kPartialScatter ? 0 : 1>;
    using Mainloop = std::conditional_t<
        L2OverlapPrologue,
        cutlass::gemm::collective::CollectiveMmaScaleFp4OverlapPrologue<BaseMainloop>,
        BaseMainloop>;
    using ActivationEpilogue = cutlass::epilogue::collective::EpilogueSiluAndMulPostQuant<
        StrideCD, StrideCD,
        cutlass::epilogue::thread::LinearCombination<
            ElementD, 2, float, float, cutlass::epilogue::thread::ScaleType::Nothing,
            cutlass::FloatRoundStyle::round_to_nearest, float>,
        cutlass::gemm::EpilogueDefault, N % BN == 0, ApplyClamp, kEpilogue,
        GatedActivationOp<Activation, ApplyClamp, kHasLinearBeta, FastMath>, kRegisterActivation, kPackRows>;
    // All ranks of this shape agree on the physical scratch order, even
    // with unequal token counts, tile widths or separate reduce launches.
    static constexpr bool kNatural = !kIsLinear1 && N == 5120 && K == 1152;
    using ScatterEpilogue = epilogue::MegaMoEScatterEpilogue<
        StrideCD, StrideCD, Layout<Shape<Int<(BM / WM) * 16>, Int<BN>>, cute::Stride<Int<BN>, _1>>,
        Copy_Atom<AutoVectorizingCopyWithAssumedAlignment<128>, float>, float, ElementD,
        cutlass::epilogue::thread::LinearCombination<ElementD, 16, float, float>,
        Ranks, WideScatterOffset, WarpPipeline, 0, kWarpPipelineSlots, kNatural>;
    using Epilogue = std::conditional_t<kIsLinear1, ActivationEpilogue, ScatterEpilogue>;
    using Scheduler = sched::SM89MegaMoEScheduler<
        N, K, BM, BN, Groups, Stage,
        Ranks, CopyBlocks, KTilesPerFlag, TopK,
        RegisterPipeline && !kIsLinear1 ? 8 : 2, kRegisterActivation, kBalanceScatterTail>;
    struct Kernel {
        static constexpr int kNumSms = NumSms;
        static constexpr bool kNaturalScratch = kNatural;
        using ProblemShape = Shape<int, int, int, int>;
        using TileShape = typename Mainloop::TileShape;
        using MainloopArguments = typename Mainloop::ArgumentsBase;
        using EpilogueParams = typename Epilogue::Params;
        using SchedulerParams = typename Scheduler::Params;
        static constexpr uint32_t MaxThreadsPerBlock =
            WarpPipeline ? scatter_pipeline::kCtaThreads : CUTE_STATIC_V(size(Mma{}));
        static constexpr uint32_t MinBlocksPerMultiprocessor = 1;
        // Reuse the copy pool when it divides evenly. For an odd pool,
        // extra CTAs can join only after the last scale partition.
        static constexpr uint32_t kPairs = (CopyBlocks + 1) / 2;
        static constexpr uint32_t kHelperStart = CopyBlocks % 2 == 0 ? kPairs :
            CopyBlocks + Groups * FusedSfaPartitionLayout::kNumPartitions;
        // Preserve shorter stripes selected by the register pipeline.
        static constexpr uint32_t kHalfStripe = ((K + 1023) / 1024) * (512 / BK);
        static constexpr uint32_t kPairStripe = KTilesPerFlag < kHalfStripe ? KTilesPerFlag : kHalfStripe;

        union OverlaidStorage {
            typename Mainloop::SharedStorage mainloop;
            typename Epilogue::SharedStorage epilogue;
        };
        struct PipelineStorage {
            typename Mainloop::SharedStorage mainloop;
            typename Epilogue::SharedStorage epilogue;
        };
        using SharedStorage = std::conditional_t<WarpPipeline, PipelineStorage, OverlaidStorage>;
        static constexpr int SharedStorageSize = cute::max(static_cast<int>(sizeof(SharedStorage)),
            kIsLinear1 ? expert_metadata_smem_bytes(Groups, Ranks) : 0);

        CUTLASS_DEVICE void operator()(MainloopArguments mainloop, const EpilogueParams& epilogue_params,
                                      const SchedulerParams& scheduler_params, layout::MegaMoESignals* signals,
                                      char* smem_buf, const MegaMoEReplicaWeights& replicas, uint32_t generation,
                                      const layout::SymBuffer<Ranks>* scatter_buffer = nullptr) {
            const bool paired = kPairedCopy && gridDim.x >= kHelperStart + kPairs;
            if constexpr (kIsLinear1) {
                static_assert(expert_metadata_smem_bytes(Groups, Ranks) <= SharedStorageSize,
                              "dispatch preprocess must fit the GEMM shared allocation");
                static_assert(sizeof(CopyRankMetadataShared<BM, Ranks>) <= SharedStorageSize,
                              "copy rank metadata must fit the GEMM shared allocation");
                const uint32_t capacity = scheduler_params.shape_m / Ranks;
                if constexpr (!DG_MEGAMOE_SPLIT_SYNC)
                    publish_stage1_routes<Scheduler, MaxThreadsPerBlock, SharedStorageSize, Routes, true>(
                        scheduler_params, smem_buf, generation, capacity);
                prepare_expert_layout_and_reshape_sfa<Scheduler, BM, MaxThreadsPerBlock, kStagger>(
                    scheduler_params, signals, smem_buf, generation, capacity);

                if constexpr (kPairedCopy) {
                    if (paired && (blockIdx.x < kPairs ||
                        (blockIdx.x >= kHelperStart && blockIdx.x < kHelperStart + kPairs)))
                        mega_moe_common::run_copy_block<BM / 2, Ranks, BK, kPairStripe, K,
                            MaxThreadsPerBlock, TopK, 2, kHelperStart, kPairs, kStagger>(
                            scheduler_params, scheduler_params.copy_grouped_layout[0], smem_buf, generation, capacity,
                            [](uint32_t, bool) {});
                }
                if (!paired && blockIdx.x < CopyBlocks) {
                    mega_moe_common::run_copy_block<BM, Ranks, BK, KTilesPerFlag, K,
                        MaxThreadsPerBlock, TopK, 1, 0, 0, kStagger>(
                        scheduler_params, scheduler_params.copy_grouped_layout[0], smem_buf, generation, capacity,
                        [](uint32_t, bool) {});
                }
                __ppu_prefetch_KSD((void*)scheduler_params.copy_grouped_layout);
            } else {
                int warp = cutlass::canonical_warp_idx_sync();
                if (warp < cute::ceil_div(Groups, 32))
                    __ppu_prefetch_KSD((void*)(scheduler_params.grouped_layout + (warp << 5)));
            }

            auto& shared = *reinterpret_cast<SharedStorage*>(smem_buf);
            auto* epilogue_smem = reinterpret_cast<char*>(&shared.epilogue);
            const int n = kIsLinear1 ? get<1>(mainloop.problem_shape) : N;
            const int k = kIsLinear1 ? get<2>(mainloop.problem_shape) : K;
            Scheduler scheduler{scheduler_params};
            const int tid = threadIdx.x;
            uint32_t sequence = 0, m_block, n_block;

            // Hoist L1 staging pointers out of the LICM-disabled tile loop.
            const uint8_t* fp4 = nullptr;
            const uint16_t* sfa = nullptr;
            volatile uint32_t* ready = nullptr;
            if constexpr (kIsLinear1) {
                fp4 = scheduler_params.local_data_buf;
                sfa = scheduler_params.local_sfa_buf;
                ready = scheduler_params.copy_ready_flags;
            }
            if constexpr (!kIsLinear1) {
                get<0>(mainloop.dA) = K;
                get<0>(mainloop.dB) = K;
                get<1>(mainloop.dSFB) = N;
            }

            if (WarpPipeline && tid >= scatter_pipeline::kComputeThreads) {
                if constexpr (WarpPipeline) {
                    static_assert(CUTE_STATIC_V(size(Mma{})) == scatter_pipeline::kComputeThreads);
                    CUTLASS_PRAGMA_UNROLL
                    for (int slot = 0; slot < Epilogue::kPipelineSlots; ++slot)
                        __ppu_barrier_arrive(Epilogue::kFreeBarrier + slot, scatter_pipeline::kCtaThreads, 0);

                    Epilogue consumer{epilogue_params, shared.epilogue};
                    while (scheduler.fetch_next_work(m_block, n_block)) {
                        auto shape = ProblemShape{scheduler.curr_problem_m(), n, k, 1};
                        consumer.consume(shape, TileShape{}, make_coord(m_block, n_block, _, 0),
                            tid - scatter_pipeline::kComputeThreads, epilogue_smem,
                            static_cast<uint32_t>(scheduler.curr_offset_m()), *scatter_buffer, sequence);
                    }
                }
            } else if constexpr (L2OverlapPrologue) {
                auto make_l2_tile = [&](uint32_t tile_m, uint32_t tile_m_block) __attribute__((always_inline)) {
                    typename Mainloop::Params t{};
                    t.problem_shape = {tile_m, n, k};
                    t.dA = mainloop.dA;
                    t.dB = mainloop.dB;
                    t.dSFA = mainloop.dSFA;
                    t.dSFB = mainloop.dSFB;
                    t.ptr_A = mainloop.ptr_A + scheduler.curr_offset_a();
                    t.ptr_scale_A = mainloop.ptr_scale_A + scheduler.curr_offset_mxfp4_scalea();
                    if constexpr (HasReplicas) {
                        int expert = scheduler.problem_index();
                        const bool is_replica = expert >= replicas.num_master_experts;
                        if (is_replica) expert -= replicas.num_master_experts;
                        const auto* weights = is_replica
                            ? reinterpret_cast<const typename BaseMainloop::ElementB*>(replicas.weights) : mainloop.ptr_B;
                        const auto* scales = is_replica ? replicas.scales : mainloop.ptr_scale_B;
                        t.ptr_B = weights + static_cast<int64_t>(expert) * N * K;
                        t.ptr_scale_B = scales + static_cast<int64_t>(expert) * N * math::ceil_div(K, 32);
                    } else {
                        t.ptr_B = mainloop.ptr_B + scheduler.curr_offset_b(tile_m_block);
                        t.ptr_scale_B = mainloop.ptr_scale_B + scheduler.curr_offset_mxfp4_scaleb(tile_m_block);
                    }
                    return t;
                };

                typename Mainloop::PipelineState pipeline{};
                bool has_work = scheduler.fetch_next_work(m_block, n_block);
                #pragma clang loop licm(disable)
                while (has_work) {
                    const uint32_t cur_m_block = m_block;
                    const uint32_t cur_n_block = n_block;
                    const uint32_t m = scheduler.curr_problem_m();
                    const auto shape = ProblemShape{m, n, k, 1};
                    const auto coord = make_coord(cur_m_block, cur_n_block, _, 0);
                    typename Mainloop::Params tile = make_l2_tile(m, cur_m_block);

                    Mma tiled_mma;
                    Tensor accum = partition_fragment_C(tiled_mma, take<0,2>(TileShape{}));
                    auto residue = [&]() __attribute__((always_inline)) {
                        has_work = scheduler.fetch_next_work(m_block, n_block);
                        auto next_tile = [&]() __attribute__((always_inline)) {
                            if (!has_work) {
                                return make_tuple(tile, shape, coord);
                            }
                            const uint32_t next_m = scheduler.curr_problem_m();
                            return make_tuple(make_l2_tile(next_m, m_block),
                                              ProblemShape{next_m, n, k, 1},
                                              make_coord(m_block, n_block, _, 0));
                        };
                        return Mainloop::compute_tile(tile, shape, coord, accum, tid, smem_buf,
                                                      &pipeline, next_tile, has_work);
                    }();
                    (void)residue;
                    Epilogue epilogue{epilogue_params, shared.epilogue};
                    epilogue.produce(TileShape{}, cur_m_block, accum, tiled_mma, tid, epilogue_smem, m, sequence);
                }

                CUTLASS_PRAGMA_UNROLL
                for (int slot = 0; slot < Epilogue::kPipelineSlots; ++slot)
                    __ppu_barrier_sync(Epilogue::kFreeBarrier + slot, scatter_pipeline::kCtaThreads);
            } else {
                Mma tiled_mma;
                Tensor accum = partition_fragment_C(tiled_mma, take<0,2>(TileShape{}));
                // The next tile can reuse shared memory while the previous
                // accumulator is still live. Drain the last tile after the loop.
                uint32_t prev_rows = 0, prev_m = 0, prev_n = 0;
                auto prev_output = epilogue_params;
                auto finish_epilogue = [&]() {
                    if (prev_rows == 0) return;
                    if constexpr (kPartialScatter) {
                        Epilogue producer{epilogue_params, shared.epilogue};
                        producer.template produce<3, 4>(TileShape{}, prev_m, accum, tiled_mma, tid,
                                                        epilogue_smem, prev_rows, sequence);
                    } else if constexpr (OverlapScatter) {
                        Epilogue producer{epilogue_params, shared.epilogue};
                        producer.produce(TileShape{}, prev_m, accum, tiled_mma, tid, epilogue_smem, prev_rows, sequence);
                    } else if constexpr (kRegisterActivation) {
                        Epilogue epilogue{prev_output, shared.epilogue};
                        epilogue(ProblemShape{prev_rows, n, k, 1}, TileShape{}, make_coord(prev_m, prev_n, _, 0),
                                 accum, tiled_mma, make_tuple(prev_rows - prev_m * BM, n - prev_n * BN, 0),
                                 tid, epilogue_smem);
                    }
                };
                sched::FlashGemm1Tail tail{};
                if constexpr (kNarrowTail) {
                    // This wide tile normally occupies one CTA per SM. Fold
                    // the wave division at JIT time for that occupancy.
                    if (paired && gridDim.x == NumSms)
                        tail = sched::FlashGemm1Tail::plan(scheduler.num_blocks, N / BN, NumSms, 2 * kPairs);
                }
                uint32_t tail_ticket = tail.end;
                uint32_t cursor = tail.first(blockIdx.x, kPairs, kHelperStart);
                auto take_ticket = [&]() __attribute__((always_inline)) {
                    if constexpr (kNarrowTail) {
                        auto* slot = reinterpret_cast<uint32_t*>(smem_buf);
                        __syncthreads();
                        if (cursor < tail.reserved) {
                            const uint32_t work = cursor;
                            cursor += tail.workers;
                            return work;
                        }
                        sched::MegaMoEWorkQueue queue{
                            reinterpret_cast<uint32_t*>(scheduler_params.copy_grouped_layout + 1), slot};
                        queue.prime(tid);
                        const uint32_t ticket = *reinterpret_cast<volatile uint32_t*>(slot);
                        __syncthreads();
                        return ticket + tail.reserved;
                    } else {
                        return 0u;
                    }
                };
                #pragma clang loop licm(disable)
                while (true) {
                    if constexpr (kNarrowTail) {
                        const uint32_t work = take_ticket();
                        if (tail.end && work >= tail.prefix) {
                            tail_ticket = work;
                            break;
                        }
                        sched::IndexedMegaMoEBlocks metadata{
                            scheduler_params.copy_grouped_layout, scheduler.num_aligned_m_blocks};
                        if (!scheduler.template select_work<BM, N / BN>(work, m_block, n_block, metadata))
                            break;
                    } else if constexpr (kIsLinear1) {
                        if (!scheduler.fetch_next_work(m_block, n_block, reinterpret_cast<uint32_t*>(smem_buf)))
                            break;
                    } else if (!scheduler.fetch_next_work(m_block, n_block)) {
                        break;
                    }
                    const uint32_t m = scheduler.curr_problem_m();
                    const auto shape = ProblemShape{m, n, k, 1};
                    const auto coord = make_coord(m_block, n_block, _, 0);
                    typename Mainloop::Params tile{};
                    tile.problem_shape = {m, n, k};
                    tile.dA = mainloop.dA;
                    tile.dB = mainloop.dB;
                    tile.dSFA = mainloop.dSFA;
                    tile.dSFB = mainloop.dSFB;
                    if constexpr (kIsLinear1) {
                        const uint64_t base_m = scheduler.curr_cumsum_m;
                        tile.ptr_A = reinterpret_cast<const typename Mainloop::ElementA*>(fp4 + base_m * K);
                        const auto sfa_base_m = FusedSfaPartitionLayout::row_offset(base_m, scheduler.problem_index());
                        tile.ptr_scale_A = sfa + sfa_base_m * ((K + 31u) / 32u);
                        get<1>(tile.dSFA) = FusedSfaPartitionLayout::align_rows(m);
                        tile.copy_ready_flags = ready + (paired ? 2 : 1) * scheduler.curr_global_block_m_idx;
                        if (paired) tile.copy_helper = tile.copy_ready_flags + 1;
                        tile.generation = generation;
                        tile.copy_k_tiles_per_flag = paired ? kPairStripe : KTilesPerFlag;
                        tile.sfa_ready_flags = signals->preprocess_ready + 1 +
                            static_cast<uint32_t>(scheduler.problem_index()) * FusedSfaPartitionLayout::kNumPartitions;
                    } else {
                        tile.ptr_A = mainloop.ptr_A + scheduler.curr_offset_a();
                        tile.ptr_scale_A = mainloop.ptr_scale_A + scheduler.curr_offset_mxfp4_scalea();
                    }
                    if constexpr (HasReplicas) {
                        int expert = scheduler.problem_index();
                        const bool is_replica = expert >= replicas.num_master_experts;
                        if (is_replica) expert -= replicas.num_master_experts;
                        const auto* weights = is_replica
                            ? reinterpret_cast<const typename Mainloop::ElementB*>(replicas.weights) : mainloop.ptr_B;
                        const auto* scales = is_replica ? replicas.scales : mainloop.ptr_scale_B;
                        tile.ptr_B = weights + static_cast<int64_t>(expert) * N * K;
                        tile.ptr_scale_B = scales + static_cast<int64_t>(expert) * N * math::ceil_div(K, 32);
                    } else {
                        tile.ptr_B = mainloop.ptr_B + scheduler.curr_offset_b(m_block);
                        tile.ptr_scale_B = mainloop.ptr_scale_B + scheduler.curr_offset_mxfp4_scaleb(m_block);
                    }

                    if constexpr (kDeferEpilogue) {
                        Mainloop::compute_tile(tile, shape, coord, accum, tid, smem_buf, finish_epilogue);
                        if constexpr (kPartialScatter) {
                            // Give scatter up to 96 rows now. Retire the remaining 32 after
                            // issuing the next tile's first load, or on the final drain.
                            static_assert(kWarpPipelineSlots == 3 && BM == 128);
                            Epilogue producer{epilogue_params, shared.epilogue};
                            producer.template produce<0, 3>(TileShape{}, m_block, accum, tiled_mma, tid,
                                                            epilogue_smem, m, sequence);
                        }
                        prev_rows = m;
                        prev_m = m_block;
                        if constexpr (kIsLinear1) {
                            prev_n = n_block;
                            prev_output = epilogue_params;
                            prev_output.ptr_D += scheduler.curr_offset_c();
                            prev_output.ptr_SFD += scheduler.curr_offset_c_scales();
                        }
                    } else {
                        auto residue = Mainloop::compute_tile(tile, shape, coord, accum, tid, smem_buf);
                        auto output = epilogue_params;
                        if constexpr (kIsLinear1) {
                            output.ptr_D += scheduler.curr_offset_c();
                            output.ptr_SFD += scheduler.curr_offset_c_scales();
                        }
                        Epilogue epilogue{output, shared.epilogue};
                        if constexpr (kIsLinear1) {
                            epilogue(shape, TileShape{}, coord, accum, tiled_mma, residue, tid, epilogue_smem);
                        } else if constexpr (WarpPipeline) {
                            epilogue.produce(TileShape{}, m_block, accum, tiled_mma, tid, epilogue_smem, m, sequence);
                        } else {
                            epilogue(shape, TileShape{}, coord, accum, tiled_mma, residue, tid, epilogue_smem,
                                static_cast<uint32_t>(scheduler.problem_index()),
                                static_cast<uint32_t>(scheduler.curr_offset_m()), *scatter_buffer);
                        }
                    }
                }

                if constexpr (kDeferEpilogue) finish_epilogue();

                if constexpr (kNarrowTail) {
                    if (tail_ticket < tail.end) {
                        // All narrow tiles refer to the same row block.
                        // Materialize its metadata once, after leaving the wide loop.
                        using Tail = MegaMoEMxfp4Kernel<N, K, BM, 128, BK, WM, 32,
                            Groups, Stages, Ranks, NumSms, Stage, CopyBlocks, KTilesPerFlag,
                            TopK, ApplyClamp, WideScatterOffset, WarpPipeline,
                            Activation, kHasLinearBeta, FastMath, HasReplicas, Routes>;
                        using TM = typename Tail::Mainloop;
                        using TS = typename TM::TileShape;
                        static_assert(Tail::Kernel::MaxThreadsPerBlock == MaxThreadsPerBlock);
                        static_assert(Tail::Kernel::SharedStorageSize <= SharedStorageSize);
                        sched::IndexedMegaMoEBlocks metadata{
                            scheduler_params.copy_grouped_layout, scheduler.num_aligned_m_blocks};
                        scheduler.template select_work<BM, N / BN>(tail.prefix, m_block, n_block, metadata);
                        const uint32_t m = scheduler.curr_problem_m();
                        const auto shape = ProblemShape{m, n, k, 1};
                        typename TM::Params tile{};
                        tile.problem_shape = {m, n, k};
                        tile.dA = mainloop.dA;
                        tile.dB = mainloop.dB;
                        tile.dSFA = mainloop.dSFA;
                        tile.dSFB = mainloop.dSFB;
                        const uint64_t base_m = scheduler.curr_cumsum_m;
                        tile.ptr_A = reinterpret_cast<const typename TM::ElementA*>(fp4 + base_m * K);
                        const auto sfa_base_m = FusedSfaPartitionLayout::row_offset(base_m, scheduler.problem_index());
                        tile.ptr_scale_A = sfa + sfa_base_m * ((K + 31u) / 32u);
                        get<1>(tile.dSFA) = FusedSfaPartitionLayout::align_rows(m);
                        tile.copy_ready_flags = ready + (paired ? 2 : 1) * scheduler.curr_global_block_m_idx;
                        if (paired) tile.copy_helper = tile.copy_ready_flags + 1;
                        tile.generation = generation;
                        tile.copy_k_tiles_per_flag = paired ? kPairStripe : KTilesPerFlag;
                        tile.sfa_ready_flags = signals->preprocess_ready + 1 +
                            static_cast<uint32_t>(scheduler.problem_index()) * FusedSfaPartitionLayout::kNumPartitions;
                        tile.ptr_B = mainloop.ptr_B + scheduler.curr_offset_b(m_block);
                        tile.ptr_scale_B = mainloop.ptr_scale_B + scheduler.curr_offset_mxfp4_scaleb(m_block);
                        auto output = epilogue_params;
                        output.ptr_D += scheduler.curr_offset_c();
                        output.ptr_SFD += scheduler.curr_offset_c_scales();
                        do {
                            const auto coord = make_coord(m_block, tail_ticket - tail.prefix, _, 0);
                            typename Tail::Mma mma;
                            auto acc = partition_fragment_C(mma, take<0,2>(TS{}));
                            auto residue = TM::compute_tile(tile, shape, coord, acc, tid, smem_buf);
                            Epilogue epilogue{output, shared.epilogue};
                            epilogue(shape, TS{}, coord, acc, mma, residue, tid, epilogue_smem);
                            tail_ticket = take_ticket();
                        } while (tail_ticket < tail.end);
                    }
                }
                // Only producers drain, including initially-free slots on CTAs without work.
                if constexpr (WarpPipeline) {
                    CUTLASS_PRAGMA_UNROLL
                    for (int slot = 0; slot < Epilogue::kPipelineSlots; ++slot)
                        __ppu_barrier_sync(Epilogue::kFreeBarrier + slot, scatter_pipeline::kCtaThreads);
                }
            }

            if constexpr (WarpPipeline) __syncthreads();
            if constexpr (!kIsLinear1) {
                comm::scatter_release<Ranks>(*signals, *scatter_buffer,
                    gridDim.x, blockIdx.x, threadIdx.x, generation, BN == 256);
            }
        }
    };

    static_assert(is_supported_megamoe_rank_count(Ranks), "unsupported MegaMoE rank count");
    static_assert(BM == 16 || BM == 32 || BM == 64 || BM == 128 || BM == 256 ||
                  (kRegisterActivation && (BM == 192 || BM == 288)),
                  "unsupported MegaMoE block M");
    static_assert(!kIsLinear1 ||
                  (K > 0 && N > 0 && Groups > 0 && N % 64 == 0 &&
                   Kernel::MaxThreadsPerBlock >= 64 &&
                   CopyBlocks > 0 && KTilesPerFlag > 0 && TopK > 0 &&
                   math::ceil_div(K / BK, KTilesPerFlag) <= 7 &&
                   ActivationEpilogue::get_shared_storage_size(BM, BN) <= Kernel::SharedStorageSize),
                  "invalid fused dispatch resources");
};

template <typename Kernel>
__global__ __launch_bounds__(Kernel::MaxThreadsPerBlock, Kernel::MinBlocksPerMultiprocessor)
void sm89_fp4_fp4_mega_moe_l1(typename Kernel::MainloopArguments mainloop, typename Kernel::EpilogueParams epilogue,
                              typename Kernel::SchedulerParams scheduler, layout::MegaMoESignals* signals,
                              MegaMoEReplicaWeights replicas) {
    extern __shared__ char smem[];
    Kernel op;
    op(mainloop, epilogue, scheduler, signals, smem, replicas, comm::next_dispatch_generation(scheduler.sym_buffer));
}

template <typename Kernel, int Ranks, int TopK, int Hidden, int Groups,
          int kColumnSplits, int kReduceGroupThreads, bool kOutputAligned>
__device__ __forceinline__ void mega_moe_reduce(
        const layout::SymBuffer<Ranks>& scatter_buffer, uint32_t token_capacity,
        const MegaMoEReduceParams& reduce, uint64_t writer_mask) {
    // The release protocol and the arrival width bits are unchanged. For this
    // model both 128- and 256-column writers now produce identical row order.
    if constexpr (Kernel::kNaturalScratch)
        writer_mask = UINT64_MAX;
    int prefix = reduce.tokens;
    if constexpr (Kernel::kNaturalScratch && Kernel::MaxThreadsPerBlock == 512 &&
                  kColumnSplits == 1 && kReduceGroupThreads == 128 && Hidden == 5120) {
        if (gridDim.x == Kernel::kNumSms)
            prefix = sched::flash_reduce_prefix(reduce.tokens, Kernel::kNumSms);
        // Five complete warps cover all 20 column fragments in four steps.
        if (prefix != reduce.tokens && threadIdx.x < 480) {
            const int group = __ppu_read_firstlane(threadIdx.x / 160);
            const int token = prefix + blockIdx.x * 3 + group;
            if (token < reduce.tokens)
                moe_reduce_impl<kOutputAligned, TopK, Hidden, false, 160, 1, Kernel::kNaturalScratch>(
                    scatter_buffer.template get_base_ptr<const __ppu_bfloat16*>(),
                    reduce.ids, reduce.weights, static_cast<__ppu_bfloat16*>(reduce.output),
                    static_cast<int>(token_capacity), Groups, token, 0, writer_mask,
                    threadIdx.x - 160 * group);
        }
    }
    moe_reduce_dispatch<kOutputAligned, TopK, Hidden, Ranks, Kernel::MaxThreadsPerBlock,
                        kColumnSplits, kReduceGroupThreads, Kernel::kNaturalScratch>(
        scatter_buffer.template get_base_ptr<const __ppu_bfloat16*>(),
        reduce.ids, reduce.weights, static_cast<__ppu_bfloat16*>(reduce.output),
        static_cast<int>(token_capacity), Groups, prefix, writer_mask);
}

template <typename Kernel, int Ranks, int TopK, int Hidden, int Groups,
          int kColumnSplits, int kReduceGroupThreads, bool kOutputAligned>
__global__ __launch_bounds__(Kernel::MaxThreadsPerBlock, Kernel::MinBlocksPerMultiprocessor)
void sm89_fp4_fp4_mega_moe_l2(typename Kernel::MainloopArguments mainloop, typename Kernel::EpilogueParams epilogue,
                              typename Kernel::SchedulerParams scheduler, layout::MegaMoESignals* signals,
                              layout::SymBuffer<Ranks> scatter_buffer, MegaMoEReduceParams reduce,
                              MegaMoEReplicaWeights replicas) {
    extern __shared__ char smem[];
    const uint32_t generation = __ldbl(signals->preprocess_ready) & ~kPreprocessMetadataReadyBit;
    Kernel op;
    op(mainloop, epilogue, scheduler, signals, smem, replicas, generation, &scatter_buffer);
    if constexpr (!DG_MEGAMOE_SPLIT_SYNC) {
        comm::rank_barrier<Ranks, true>(signals->scatter_arrivals, generation,
                                        reinterpret_cast<uint32_t*>(smem));
        mega_moe_reduce<Kernel, Ranks, TopK, Hidden, Groups, kColumnSplits, kReduceGroupThreads, kOutputAligned>(
            scatter_buffer, epilogue.token_capacity, reduce, *reinterpret_cast<const uint64_t*>(smem));
    }
}

template <typename Kernel, int Ranks, int TopK, int Hidden, int Groups,
          int kColumnSplits, int kReduceGroupThreads, bool kOutputAligned>
__global__ __launch_bounds__(Kernel::MaxThreadsPerBlock, Kernel::MinBlocksPerMultiprocessor)
void sm89_fp4_fp4_mega_moe_reduce(layout::SymBuffer<Ranks> scatter_buffer, uint32_t token_capacity,
                                  const layout::MegaMoESignals* signals, MegaMoEReduceParams reduce) {
    mega_moe_reduce<Kernel, Ranks, TopK, Hidden, Groups, kColumnSplits, kReduceGroupThreads, kOutputAligned>(
        scatter_buffer, token_capacity, reduce, signals->scatter_writer_mask);
}

}  // namespace deep_gemm
