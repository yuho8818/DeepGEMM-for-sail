#pragma once

// Include this first to select the Actlize epilogue parameter layout.
#include <accutlass.hpp>
#include <cstdint>
#include <hggc.h>
#include <hggc_bf16.h>
#include <hggc_runtime.h>

#include <deep_gemm/common/types.cuh>
#include <deep_gemm/layout/ppu0010_dispatch_layout.cuh>
#include <deep_gemm/layout/mega_moe.cuh>
#include <deep_gemm/scheduler/ppu0015_mega_moe.cuh>

#include <cutlass/gemm/config/gemm_configs.hpp>
#include <cutlass/gemm/config/gemm_operands.hpp>
#include <deep_gemm/mma/ppu0015_fp4_mma.cuh>
#include <deep_gemm/epilogue/ppu0015_fp4_epilogue_silu_and_mul_post_quant.cuh>
#include <deep_gemm/epilogue/ppu0010_mega_moe_l2_epilogue.cuh>
#include <deep_gemm/impls/ppu0015_fp4_mega_moe_dispatch.cuh>
#include <deep_gemm/impls/mega_moe_dispatch.cuh>
#include <deep_gemm/comm/barrier.cuh>

namespace deep_gemm {
using namespace cute;

template <int N, int K, int BM, int BN, int BK, int WM, int WN,
          int Groups, int Stages, int Ranks, MegaMoEPhaseKind Stage,
          int CopyBlocks = 0, int KTilesPerFlag = 0,
          int TopK = 1,
          bool ApplyClamp = false, bool WideScatterOffset = false,
          bool WarpPipeline = false,
          GatedActivation Activation = GatedActivation::SwiGLU,
          bool kHasLinearBeta = true, bool FastMath = true, bool HasReplicas = false,
          Stage1RoutePolicy Routes = Stage1RoutePolicy::PerToken, int CopyWorkers = 1, int WeightGroupM = 1,
          bool AllowMerge = false, bool AdaptiveRows = false, int CopyLoadBudget = 16>
struct MegaMoEMxfp4Kernel {
    static_assert(Stage == MegaMoEPhaseKind::Linear1 || Stage == MegaMoEPhaseKind::Linear2,
                  "unsupported MegaMoE stage");
    static constexpr bool kIsLinear1 = Stage == MegaMoEPhaseKind::Linear1;
    static_assert(CopyWorkers > 0 && CopyWorkers <= 32 && CopyBlocks % CopyWorkers == 0);
    static_assert(!WarpPipeline || (!kIsLinear1 && BM == 128 && BN == 256 &&
                  WM == 64 && WN == 64 && N % BN == 0 &&
                  ((BK == 128 && Stages == 3) || (BK == 64 && Stages == 4))),
                  "unsupported scatter warp pipeline geometry");
    using WarpOnM = Int<BM / WM>;
    using WarpOnN = Int<BN / WN>;
    using Arch = cutlass::arch::PPU0015;
    using StrideCD = cutlass::detail::TagToStrideC_t<cutlass::layout::RowMajor>;
    using ElementD = std::conditional_t<kIsLinear1, uint8_t, cutlass::bfloat16_t>;
    static constexpr auto kGemmType = GemmType::MegaMoE;
    static constexpr auto kEpilogue = kIsLinear1 ? EpilogueType::SiluAndMulPostQuantFp4 : EpilogueType::Default;

    template <int Rows>
    using OperandA = cutlass::gemm::config::DefaultGemm_AIU_Operand<
        Arch, cutlass::float4_t, false, Int<Rows>, Int<BK>, false>;
    using OperandB = cutlass::gemm::config::DefaultGemm_AIU_Operand<
        Arch, cutlass::float4_t, false, Int<BN>, Int<BK>, true>;
    // The three-stage tile can use an extra prefetch stage on 32-row tails.
    static constexpr bool kDeepTail = kIsLinear1 && CopyWorkers > 1 && BM == 96 && Stages == 3;
    static constexpr int kCopyTeams = CopyBlocks / CopyWorkers;
    static constexpr bool kCanUse192 = BN == 256 && N % 192 == 0 && CopyWorkers == 4 && Groups <= 32;
    static constexpr bool kFillTwoWaves = kDeepTail && kCanUse192 && kCopyTeams < Groups;
    static constexpr int kTailRows = kDeepTail ? 16 * WarpOnM::value : WM;

    static constexpr int kScaleCols = BK / 32;
    template <int Rows>
    using PanelScale = cutlass::gemm::config::DefaultGemm_AIU_Operand<
        Arch, uint16_t, true, Int<cute::max(Rows, 16)>, Int<kScaleCols>, true, 0, false>;

    template <int Rows>
    struct LinearScale {
        using Load = PPU0015_AIU_LOAD<Int<Rows * kScaleCols * 16>, uint16_t, true, kScaleCols, Rows, false>;
        using SmemLayoutAtom = Layout<Shape<Int<Rows>, Int<kScaleCols>>>;
        using GmemTiledCopy = decltype(make_tiled_copy(
            Copy_Atom<Load, uint16_t>{}, Layout<Shape<_1, _1>, cute::Stride<_1, _1>>{}, SmemLayoutAtom{}));
    };

    // With 48-row warps, budget one padded SFA panel per warp row for dispatch.
    // The MMA reads SFA in one linear load, including on split tiles.
    template <int Rows>
    struct WarpPanels : LinearScale<WM> {
        static constexpr int InstNum = Rows / WM;
    };
    template <int Rows>
    using PanelSFA = std::conditional_t<kIsLinear1 && WM == 48 && Rows >= WM, WarpPanels<Rows>, PanelScale<Rows>>;

    // Merge when the busier scale warp saves at least one AIU load per MMA K step.
    template <int Rows>
    static constexpr bool kUseLinearScales = kIsLinear1 &&
        cute::max(PanelSFA<Rows>::InstNum, PanelScale<BN>::InstNum) > kScaleCols;

    using Atom = MMA_Atom<PPU0015_16x16x64_F32F4F4F32_TN>;
    using WarpLayout = Layout<Shape<WarpOnM, WarpOnN, _1>>;
#if DG_MEGAMOE_L1_REGISTER_QUANT
    // Each warp owns 64 consecutive gate/up columns (32 activated values).
    using ContiguousN = Layout<Shape<_16, WarpOnN, _4>, Stride<_1, _64, _16>>;
    // Fused decode instantiates both projections in this translation unit.
    using Mma = std::conditional_t<!kIsLinear1 || WarpOnN::value == 1, TiledMMA<Atom, WarpLayout>,
        TiledMMA<Atom, WarpLayout, Tile<Int<16 * WarpOnM::value>, ContiguousN, _32>>>;
#else
    using Mma = TiledMMA<Atom, WarpLayout>;
#endif
    // Keep the default FP4 producer policy for specialized L2 paths.
    static constexpr bool kSplitL2Loads = (WarpPipeline || HasReplicas || DG_MEGAMOE_SPLIT_SYNC)
        ? cutlass::gemm::collective::default_fp4_split_loads(BM, BN) : true;
    // The epilogue may defer stores even when the mainloop cannot reserve a scatter slab.
    static constexpr bool kDeferScatterStores = !kIsLinear1 && !WarpPipeline;
#if defined(DG_MEGAMOE_FP4_DECODE)
    // The fused consumer reuses the full operand storage for shortened panels.
    static constexpr bool kDirectScatter = false;
#else
    static constexpr bool kDirectScatter = kDeferScatterStores;
#endif
#if DG_MEGAMOE_DECODE_GROUP_M > 1
    static constexpr int kDecodeGroupM = DG_MEGAMOE_DECODE_GROUP_M;
#else
    static constexpr int kDecodeGroupM = 1;
#endif
    template <int Rows,
              class OperandSFA = std::conditional_t<kUseLinearScales<Rows> || (kIsLinear1 && WM == 48),
                                                    LinearScale<Rows>, PanelScale<Rows>>,
              class OperandSFB = std::conditional_t<kUseLinearScales<Rows>, LinearScale<BN>, PanelScale<BN>>>
    using MainloopFor = cutlass::gemm::collective::CollectiveMmaScaleFp4<
        cutlass::gemm::MainloopWithScalePPU0015Aiu<Stages + (kDeepTail && Rows == kTailRows)>,
        Shape<Int<Rows>, Int<BN>, Int<BK>>,
        cutlass::float4_t, cutlass::detail::TagToStrideA_t<cutlass::layout::RowMajor>,
        cutlass::float4_t, cutlass::detail::TagToStrideB_t<cutlass::layout::ColumnMajor>, Mma,
        typename OperandA<Rows>::GmemTiledCopy, typename OperandA<Rows>::SmemLayoutAtom,
        typename OperandA<Rows>::SmemCopyAtom, identity,
        typename OperandB::GmemTiledCopy, typename OperandB::SmemLayoutAtom,
        typename OperandB::SmemCopyAtom, identity,
        uint16_t, cutlass::detail::TagToStrideA_t<cutlass::layout::ColumnMajor>,
        typename OperandSFA::GmemTiledCopy, typename OperandSFA::SmemLayoutAtom,
        uint16_t, cutlass::detail::TagToStrideB_t<cutlass::layout::RowMajor>,
        typename OperandSFB::GmemTiledCopy, typename OperandSFB::SmemLayoutAtom,
        FP4DynamicTileId::Disabled,
        kIsLinear1 ? math::ceil_div(K * 2, 64) : 0,
        WarpPipeline, AdaptiveRows, kIsLinear1 || kSplitL2Loads, kDirectScatter || (kDecodeGroupM > 1 && kDeferScatterStores),
        // Each merged tile consumes two adjacent sets of copy-ready flags per stripe.
        (Rows > BM ? 2 : 1) * CopyWorkers>;
    using Mainloop = MainloopFor<BM>;
    // The fused projections share a panel index. Only shorten it to a
    // divisor of BM so its origin is still representable in tile units.
    template <class Run>
    CUTLASS_DEVICE static void decode_panel(uint32_t live, const Run& run) {
        constexpr int atom_rows = 16 * WarpOnM::value;
        if constexpr (BM > atom_rows && BM % atom_rows == 0) {
            if (live <= atom_rows) return run(Int<atom_rows>{});
        }
        if constexpr (BM > 2 * atom_rows && BM % (2 * atom_rows) == 0) {
            if (live <= 2 * atom_rows) return run(Int<2 * atom_rows>{});
        }
        run(Int<BM>{});
    }

    // Prime the next up tile during register quantization. Each copy
    // worker must publish the first stripe before the corresponding A load.
    static constexpr bool kPrefetchL1 = kIsLinear1 && DG_MEGAMOE_L1_REGISTER_QUANT &&
        WeightGroupM == 1 && KTilesPerFlag > 0 && K > BK &&
        ((Stages == 4 && CopyWorkers == 2 && BM >= 128) ||
         (Stages == 3 && CopyWorkers == 1 && BM == 64));
    // Dense fan-out benefits from a single completion signal beyond the first
    // down wave, even when panels are consumed in their original order.
    static constexpr bool kJoinAfterUp = kPrefetchL1 && CopyWorkers > 1 && (kDecodeGroupM > 1 || TopK >= Ranks);
    // Only preload K tiles covered by the first published stripe.
    static constexpr int kPrefetchUpStages = KTilesPerFlag >= 2 && K >= 2 * BK ? 2 : 1;

    // Publish a down wave individually. Up K counts packed bytes, so down N is 2*K.
    CUTLASS_DEVICE static bool publish_panel(uint32_t panel) {
        if constexpr (kJoinAfterUp) {
            constexpr uint32_t columns = 2 * K / BN;
            return panel < (gridDim.x + columns - 1) / columns;
        }
        return true;
    }

    using ActivationEpilogue = cutlass::epilogue::collective::EpilogueSiluAndMulPostQuant<
        StrideCD, StrideCD,
        cutlass::epilogue::thread::LinearCombination<
            ElementD, 2, float, float, cutlass::epilogue::thread::ScaleType::Nothing,
            cutlass::FloatRoundStyle::round_to_nearest, float>,
        cutlass::gemm::EpilogueDefault, N % BN == 0, ApplyClamp, kEpilogue,
        GatedActivationOp<Activation, ApplyClamp, kHasLinearBeta, FastMath>, N>;
    // Reserve one BF16 scatter slab in each operand's unused pipeline suffix.
    using MainStorage = typename Mainloop::SharedStorage;
    static constexpr int kSlabBytes = (BM / WM) * 16 * BN * sizeof(ElementD);
    static constexpr int kABytes = sizeof(MainStorage::smem_a) / Stages;
    static constexpr int kBBytes = sizeof(MainStorage::smem_b) / Stages;
    static constexpr int kFreeStages = Stages - math::ceil_div(kSlabBytes, cute::min(kABytes, kBBytes));
    static constexpr int kPrefetchStages =
        kDirectScatter && !HasReplicas && !DG_MEGAMOE_SPLIT_SYNC && BN == 256 && kFreeStages > 0 && K > Stages * BK
            ? cute::min(2, kFreeStages) : 0;
    static constexpr int kSlabA = offsetof(MainStorage, smem_a) + kPrefetchStages * kABytes;
    static constexpr int kSlabB = offsetof(MainStorage, smem_b) + kPrefetchStages * kBBytes;
    static_assert(!kPrefetchStages || (kSlabA + kSlabBytes <= offsetof(MainStorage, smem_b) &&
                                      kSlabB + kSlabBytes <= offsetof(MainStorage, smem_sfa)));
    // The same warp must load the route and later scatter its row.
    static constexpr bool kEarlyRoute = !kIsLinear1 && !WarpPipeline && BM <= CUTE_STATIC_V(size(Mma{}));

    CUTLASS_DEVICE static layout::TokenSrcMetadata load_scatter_route(
            const layout::TokenSrcMetadata* src, int64_t offset, uint32_t block, uint32_t rows, int tid) {
        // Warp w scatters rows w, w + num_warps, ... . The final expert has no padding.
        constexpr int warps = CUTE_STATIC_V(size(Mma{})) / 32;
        const unsigned lane_row = tid / 32 + (tid % 32) * warps;
        const unsigned row = block * BM + lane_row;
        if (lane_row < BM && row < rows)
            return src[offset + row];
        return {};
    }

    using ScatterTile = Layout<Shape<Int<(BM / WM) * 16>, Int<BN>>, cute::Stride<Int<BN>, _1>>;
    // The 32-byte swizzle preserves each lane's contiguous eight BF16 elements.
    using ScatterLayout = std::conditional_t<(kPrefetchStages > 0) && BM == 256,
        decltype(composition(Swizzle<3, 4, 4>{}, ScatterTile{})), ScatterTile>;
    using ScatterEpilogue = epilogue::MegaMoEScatterEpilogue<
        StrideCD, StrideCD, ScatterLayout,
        Copy_Atom<AutoVectorizingCopyWithAssumedAlignment<128>, float>, float, ElementD,
        cutlass::epilogue::thread::LinearCombination<ElementD, 16, float, float>,
        Ranks, WideScatterOffset, WarpPipeline, 0, epilogue::kTokenPanelMask<N>,
        kPrefetchStages ? kSlabB - kSlabA : 0, kEarlyRoute, TopK, kDeferScatterStores>;
    using Epilogue = std::conditional_t<kIsLinear1, ActivationEpilogue, ScatterEpilogue>;
    using Scheduler = sched::PPU0015_MegaMoEScheduler<
        N, K, BM, BN, Groups, Stage,
        Ranks, CopyBlocks, KTilesPerFlag, TopK>;
    struct Kernel {
        static constexpr bool kWaitByRank = Ranks <= 32 && !HasReplicas;
        using ProblemShape = Shape<int, int, int, int>;
        using TileShape = typename Mainloop::TileShape;
        using MainloopArguments = typename Mainloop::ArgumentsBase;
        using EpilogueParams = typename Epilogue::Params;
        using SchedulerParams = typename Scheduler::Params;
        static constexpr uint32_t MaxThreadsPerBlock =
            WarpPipeline ? scatter_pipeline::kCtaThreads : CUTE_STATIC_V(size(Mma{}));
        static constexpr uint32_t MinBlocksPerMultiprocessor = kDeepTail ? 3 : 1;

        static constexpr int kDispatchRows = kDeepTail ? kTailRows : BM;
        union OverlaidStorage {
            typename Mainloop::SharedStorage mainloop;
            typename Epilogue::SharedStorage epilogue;
            // Fused dispatch uses the host's padded budget, including the deeper tail.
            typename MainloopFor<kDispatchRows, PanelSFA<kDispatchRows>, PanelScale<BN>>::SharedStorage dispatch;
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
            static_assert(kIsLinear1 && BM == 128 && kPrefetchL1 && !kJoinAfterUp);
            if constexpr (kIsLinear1) {
                static_assert(expert_metadata_smem_bytes(Groups, Ranks) <= SharedStorageSize,
                              "dispatch preprocess must fit the GEMM shared allocation");
                static_assert(sizeof(CopyRankMetadataShared<BM, Ranks>) <= SharedStorageSize,
                              "copy rank metadata must fit the GEMM shared allocation");
                const uint32_t capacity = scheduler_params.shape_m / Ranks;
                if constexpr (!DG_MEGAMOE_SPLIT_SYNC)
                    publish_stage1_routes<Scheduler, MaxThreadsPerBlock, SharedStorageSize, Routes, true>(
                        scheduler_params, smem_buf, generation, capacity);
                prepare_expert_layout_and_reshape_sfa<Scheduler, BM, MaxThreadsPerBlock,
                    0, 0>(
                    scheduler_params, signals, smem_buf, generation, capacity);

                if (blockIdx.x < CopyBlocks + (CopyWorkers == 1 ? 2 : 0)) {
                    const uint32_t blocks = scheduler_params.copy_grouped_layout[MegaMoEBlockTable::kBlockCount];
                    uint32_t active = scheduler_params.num_copy_blocks;
                    if (blockIdx.x < active) {
                        mega_moe_common::run_copy_block<BM, Ranks, BK, KTilesPerFlag, K,
                                                        MaxThreadsPerBlock, TopK, CopyWorkers, CopyLoadBudget>(
                            scheduler_params, blocks, smem_buf, generation, capacity,
                            [](uint32_t, bool) {}, active);
                    }
                }
                __ppu_prefetch_KSD((void*)scheduler_params.copy_grouped_layout);
            }

            auto& shared = *reinterpret_cast<SharedStorage*>(smem_buf);
            auto* epilogue_smem = reinterpret_cast<char*>(&shared.epilogue);
            const int n = kIsLinear1 ? get<1>(mainloop.problem_shape) : N;
            const int k = kIsLinear1 ? get<2>(mainloop.problem_shape) : K;
            Scheduler scheduler{scheduler_params};
            const int tid = threadIdx.x;
                BK == 128 && Stages == 3 && K >= Stages * BK && K % BK == 0 ? Stages - 1 : 0;
            uint32_t m_block, n_block;
            typename Mainloop::PipelineState pipeline{};
            bool more = true;
            // Both tickets must survive the next prologue, outside operand storage.
            __shared__ uint32_t tickets[2];
            uint32_t turn = 0;
            auto next_l1 = [&]() __attribute__((always_inline)) {
                if constexpr (kPrefetchL1) {
                    const uint32_t work = __ppu_read_firstlane(tickets[turn]);
                    sched::IndexedMegaMoEBlocks blocks{scheduler_params.copy_grouped_layout,
                                                       scheduler.num_aligned_m_blocks};
                    if (!scheduler.template select_work<BM, Scheduler::kNumNBlocks, kDecodeGroupM>(work, m_block, n_block, blocks))
                        return false;
                    // All warps decode the same tile. Keep the AIU descriptors scalar.
                    scheduler.curr_group_idx = __ppu_read_firstlane(scheduler.curr_group_idx);
                    scheduler.curr_group_m = __ppu_read_firstlane(scheduler.curr_group_m);
                    scheduler.curr_cumsum_m = __ppu_read_firstlane(scheduler.curr_cumsum_m);
                    m_block = __ppu_read_firstlane(m_block);
                    n_block = __ppu_read_firstlane(n_block);
                    // GEMM1 barriers publish the next ticket before it is consumed.
                    turn ^= 1;
                    auto* counter = reinterpret_cast<uint32_t*>(scheduler_params.copy_grouped_layout + MegaMoEBlockTable::kUpQueue);
                    // Let the last non-producer warp claim while warp 0 waits for A.
                    constexpr int claimant = kPrefetchUpStages > 1 && MaxThreadsPerBlock > 4 * 32
                        ? MaxThreadsPerBlock - 32 : 0;
                    if (tid == claimant) {
                        sched::MegaMoEWorkQueue{counter, tickets + turn}.claim(0);
                        if constexpr (kPrefetchUpStages > 1 || kJoinAfterUp) {
                            const uint32_t panel = __ppu_read_firstlane(tickets[turn]) / Scheduler::kNumNBlocks;
                            if (panel < scheduler.num_aligned_m_blocks)
                                __ppu_prefetch_KSD(scheduler_params.copy_grouped_layout +
                                    MegaMoEBlockTable::kHeaderWords + panel * MegaMoEBlockTable::kEntryWords);
                        }
                    }
                    return true;
                }
                return false;
            };
            if constexpr (kPrefetchL1) {
                auto* counter = reinterpret_cast<uint32_t*>(scheduler_params.copy_grouped_layout + MegaMoEBlockTable::kUpQueue);
                // Compute CTAs own their first ticket. Returning copy CTAs join the queue.
                if (blockIdx.x >= CopyBlocks) {
                    if (tid == 0) tickets[0] = blockIdx.x - CopyBlocks;
                } else {
                    sched::MegaMoEWorkQueue{counter, tickets}.claim(tid);
                }
                __syncthreads();
                more = next_l1();
            }
            // Hoist L1 staging pointers out of the LICM-disabled tile loop.
            const uint8_t* fp4 = nullptr;
            const uint16_t* sfa = nullptr;
            volatile uint32_t* ready = nullptr;
            if constexpr (kIsLinear1) {
                fp4 = scheduler_params.local_data_buf;
                sfa = scheduler_params.local_sfa_buf;
                ready = scheduler_params.copy_ready_flags;
            }
            auto set_l1_inputs = [&](auto& tile, uint32_t rows) {
                if constexpr (kIsLinear1) {
                    const uint64_t base_m = scheduler.curr_cumsum_m;
                    tile.ptr_A = reinterpret_cast<const typename Mainloop::ElementA*>(fp4 + base_m * K);
                    const auto sfa_base_m = FusedSfaPartitionLayout::row_offset(base_m, scheduler.problem_index());
                    tile.ptr_scale_A = sfa + sfa_base_m * ((K + 31u) / 32u);
                    get<1>(tile.dSFA) = FusedSfaPartitionLayout::align_rows(rows);
                    tile.copy_ready_flags = ready + scheduler.curr_global_block_m_idx * CopyWorkers;
                    tile.generation = generation;
                    tile.copy_k_tiles_per_flag = KTilesPerFlag;
                    tile.sfa_ready_flags = signals->preprocess_ready + 1 +
                        static_cast<uint32_t>(scheduler.problem_index()) * FusedSfaPartitionLayout::kNumPartitions;
                }
            };

            {
                auto init_tile = [&](auto& tile, uint32_t m) {
                    tile.problem_shape = {m, n, k};
                    tile.dA = mainloop.dA;
                    tile.dB = mainloop.dB;
                    tile.dSFA = mainloop.dSFA;
                    tile.dSFB = mainloop.dSFB;
                    if constexpr (kIsLinear1) {
                        set_l1_inputs(tile, m);
                    }
                        tile.ptr_B = mainloop.ptr_B + scheduler.curr_offset_b(m_block);
                        tile.ptr_scale_B = mainloop.ptr_scale_B + scheduler.curr_offset_mxfp4_scaleb(m_block);
                };
                auto prefetch_l1 = [&](int previous_expert) {
                    if constexpr (kPrefetchL1) {
                        const uint32_t rows = scheduler.curr_problem_m();
                        decode_panel(rows - m_block * BM, [&](auto height) {
                            constexpr int h = decltype(height)::value;
                            using Ahead = MainloopFor<h>;
                            typename Ahead::Params data{};
                            init_tile(data, rows);
                            if (tid / 32 == 0) {
                                if (tid % 32 < CopyWorkers)
                                    comm::wait_copy_stripe(data.copy_ready_flags + tid % 32, generation, 1);
                                __syncwarp();
                            }
                            if (scheduler.problem_index() != previous_expert)
                                Ahead::wait_sfa(data, tid / 32, tid % 32);
                            auto unused = partition_fragment_C(Mma{}, take<0,2>(typename Ahead::TileShape{}));
                            Ahead::template compute_tile<kPrefetchUpStages>(data, ProblemShape{rows, n, k, 1},
                                make_coord(m_block * (BM / h), n_block, _, 0), unused, tid, smem_buf);
                        });
                    }
                };
                if constexpr (kPrefetchL1) {
                    if (more) prefetch_l1(-1);
                    pipeline.preloaded_stages = kPrefetchUpStages;
                }
                auto compute = [&](auto height) {
                    const uint32_t m = scheduler.curr_problem_m();
                    constexpr int rows = decltype(height)::value;
                    using Loop = MainloopFor<rows>;
                    const auto shape = ProblemShape{m, n, k, 1};
                    using ComputeShape = typename Loop::TileShape;
                    static_assert(sizeof(typename Loop::SharedStorage) <= SharedStorageSize);
                    const auto coord = make_coord(m_block * (BM / rows), n_block, _, 0);
                    typename Loop::Params tile{};
                    init_tile(tile, m);
                    Mma tiled_mma;
                    Tensor accum = partition_fragment_C(tiled_mma, take<0,2>(ComputeShape{}));
                    constexpr bool whole_row = kDecodeGroupM > 1 && KTilesPerFlag * BK >= K;
                    constexpr int stripe = kPrefetchL1 && (CopyWorkers == 1 || whole_row) ? KTilesPerFlag : 0;
                    auto residue = Loop::template compute_tile<0, stripe>(
                        tile, shape, coord, accum, tid, smem_buf, typename Loop::PipelineState{pipeline.preloaded_stages});
                    auto output = epilogue_params;
                    // The next ticket can advance the scheduler before this panel is published.
                    const auto completed_panel = scheduler.curr_global_block_m_idx;
                    if constexpr (kIsLinear1) {
                        output.ptr_D += scheduler.curr_offset_c();
                        output.ptr_SFD += scheduler.curr_offset_c_scales();
                        if constexpr (kPrefetchL1) {
                            // The current coordinates and output offsets are already captured.
                            const int previous_expert = scheduler.problem_index();
                            more = next_l1();
                            if (more) prefetch_l1(previous_expert);
                        }
                    }
                    Epilogue epilogue{output, shared.epilogue};
                    epilogue(shape, ComputeShape{}, coord, accum, tiled_mma, residue, tid, epilogue_smem);
                    if (publish_panel(completed_panel)) {
                        __syncthreads();
                        if (tid == 0) {
                            auto* done = scheduler_params.decode_completion(completed_panel);
                            tix::atomic_add_rel(done, 1);
                        }
                    }
                };
                #pragma clang loop licm(disable)
                while (more) {
                    auto m = scheduler.curr_problem_m();
                    decode_panel(m - m_block * BM, compute);
                }
            }
        }
    };
    static_assert(is_supported_megamoe_rank_count(Ranks), "unsupported MegaMoE rank count");
    static_assert(BM == 16 || BM == 32 || BM == 64 || BM == 128 || BM == 256 ||
                  (kIsLinear1 && (BM == 96 || BM == 144) && WM == 48 &&
                   (BN == 128 || BN == 256 || (BM == 144 && BN == 192)) && WN == BN / 4 &&
                   N % BN == 0 && BK == 64),
                  "unsupported MegaMoE block M");
    static_assert(!kIsLinear1 ||
                  (K > 0 && N > 0 && Groups > 0 && N % 64 == 0 &&
                   Kernel::MaxThreadsPerBlock >= 64 &&
                   CopyBlocks > 0 && KTilesPerFlag > 0 && TopK > 0 &&
                   math::ceil_div(K / BK, KTilesPerFlag) <= 7 &&
                   ActivationEpilogue::get_shared_storage_size(BM, BN) <= Kernel::SharedStorageSize),
                  "invalid fused dispatch resources");
};
template <typename Kernel, int Ranks, int TopK, int Hidden, int Groups,
          int kColumnSplits, int kReduceGroupThreads, bool kOutputAligned>
__device__ __forceinline__ void mega_moe_reduce(
        const layout::SymBuffer<Ranks>& scatter_buffer, uint32_t token_capacity,
        const MegaMoEReduceParams& reduce, uint64_t writer_mask) {
    moe_reduce_dispatch<kOutputAligned, TopK, Hidden, Ranks, Kernel::MaxThreadsPerBlock,
                        kColumnSplits, kReduceGroupThreads, epilogue::kTokenPanelMask<Hidden>>(
        scatter_buffer.template get_base_ptr<const __ppu_bfloat16*>(),
        reduce.ids, reduce.weights, static_cast<__ppu_bfloat16*>(reduce.output),
        static_cast<int>(token_capacity), Groups, reduce.tokens, writer_mask);
}

// The projections share an expert layout. Grouped queues can start down tiles
// from the published prefix while the remaining up CTAs drain.
template <int UpN, int UpK, int DownN, int DownK, int Groups, int Ranks, int TopK,
          int BM, int BN, int BK, int WM, int WN, int Stages, int Copies, int Stripe,
          int Smem, int Parts, int Reducers, int DownBN, int DownWN, int DownStages, Stage1RoutePolicy Routes,
          GatedActivation Activation, bool ApplyClamp, bool HasLinearBeta, int Workers = 1,
          class Up = MegaMoEMxfp4Kernel<UpN, UpK, BM, BN, BK, WM, WN, Groups, Stages, Ranks,
                                       MegaMoEPhaseKind::Linear1, Copies, Stripe, TopK, ApplyClamp, false, false,
                                       Activation, HasLinearBeta, true, false, Routes, Workers, 1, false, (Workers > 1)>,
          class Down = MegaMoEMxfp4Kernel<DownN, DownK, BM, DownBN, BK, WM,
                                         DownWN, Groups, DownStages, Ranks,
                                         MegaMoEPhaseKind::Linear2, 0, 0, TopK>>
__global__ __launch_bounds__((BM / WM) * (BN / WN) * 32, 1)
void ppu0015_fp4_mega_moe_decode(
        typename Up::Kernel::MainloopArguments up, typename Up::Kernel::EpilogueParams quant,
        sched::MegaMoESchedulerArguments scheduler, typename Down::Kernel::MainloopArguments down,
        typename Down::Kernel::EpilogueParams scatter, layout::MegaMoESignals* signals,
        layout::SymBuffer<Ranks> peers, MegaMoEReduceParams reduce) {
    // Both K dimensions count packed FP4 bytes. Gated activation halves UpN.
    static_assert(UpK * 2 == DownN && UpN == 4 * DownK);
    static_assert(UpK > BK && DownK > BK);
    static_assert(BM >= 32 && BN == 256 && BK == 64);
    static_assert(Up::Kernel::SharedStorageSize <= Smem && Down::Kernel::SharedStorageSize <= Smem);
    extern __shared__ char scratch[];
    const auto generation = comm::next_dispatch_generation(scheduler.sym_buffer);
    typename Up::Kernel{}(up, quant, scheduler, signals, scratch, {}, generation);

    const int tid = threadIdx.x;
    uint32_t phase = 0;
    uint32_t pending = (tid == 0);
    if constexpr (Up::kJoinAfterUp) {
        static_assert(BN == DownBN);
        __syncthreads();
        if (tid == 0)
            phase = comm::grid_arrive(*signals, gridDim.x, blockIdx.x);
    }
    static_assert(Up::Kernel::MaxThreadsPerBlock == Down::Kernel::MaxThreadsPerBlock);
    using Scheduler = typename Down::Scheduler;
    const TileSchedulerArguments params{scheduler.shape_m, scheduler.grouped_layout};
    Scheduler state{params};
    sched::IndexedMegaMoEBlocks metadata{scheduler.copy_grouped_layout,
                                         static_cast<uint32_t>(scheduler.copy_grouped_layout[MegaMoEBlockTable::kBlockCount])};
    // The previous epilogue has already joined the CTA. Keep the next
    // ticket separate so it cannot alias the scatter or operand storage.
    __shared__ uint32_t down_ticket;
    const sched::MegaMoEWorkQueue queue{scheduler.decode_queue(), &down_ticket};
    // Avoid holding a down ticket across MMA on short, single-worker queues.
    constexpr bool claim_ahead = (Workers > 1 && Up::kPrefetchL1) || Up::kDecodeGroupM > 1;
    if constexpr (claim_ahead) queue.prime(tid);
    #pragma clang loop licm(disable)
    while (true) {
        if constexpr (!claim_ahead) queue.prime(tid);
        uint32_t m_block, n_block;
        if (!state.template select_work<BM, Scheduler::kNumNBlocks, Up::kDecodeGroupM>(queue.current(), m_block, n_block, metadata))
            break;
        const int rows = state.curr_problem_m();
        typename Down::Mainloop::Params tile = down;
        tile.problem_shape = {rows, DownN, DownK};
        tile.ptr_A += state.curr_offset_a();
        tile.ptr_scale_A += state.curr_offset_mxfp4_scalea();
        tile.ptr_B += state.curr_offset_b();
        tile.ptr_scale_B += state.curr_offset_mxfp4_scaleb();
        get<0>(tile.dA) = DownK;
        get<0>(tile.dB) = DownK;
        get<1>(tile.dSFB) = DownN;

        // Grouped tickets need not follow M order. Use the actual panel index.
        if (pending) {
            if (Up::publish_panel(state.curr_global_block_m_idx)) {
                auto* done = scheduler.decode_completion(state.curr_global_block_m_idx);
                while (tix::ld_acq(done) != Up::Scheduler::kNumNBlocks) {}
            } else {
                comm::grid_wait(*signals, phase);
                pending = 0;
            }
        }
        __syncthreads();
        // The CTA retired its ticket. MMA barriers publish the next claim.
        // Leave the operand producers free to issue the first loads.
        if constexpr (claim_ahead) {
            constexpr int threads = Down::Kernel::MaxThreadsPerBlock;
            constexpr int claimant = threads > 4 * 32 ? threads - 32 : 0;
            if (tid == claimant) queue.claim(0);
        }
        // Fetch the route after publication but before the down projection.
        layout::TokenSrcMetadata route{};
        if constexpr (Down::kEarlyRoute)
            route = Down::load_scatter_route(scatter.src_info, state.curr_offset_m(), m_block, rows, tid);

        // Keep one completion counter per original panel. Only the local
        // MMA shape changes, so the shortened tile must retain its row origin.
        auto compute = [&](auto height) {
            constexpr int h = decltype(height)::value;
            using Loop = typename Down::template MainloopFor<h>;
            using Tile = typename Loop::TileShape;
            static_assert(BM % h == 0 && sizeof(typename Loop::SharedStorage) <= Smem);
            typename Loop::Params params{tile.problem_shape, tile.ptr_A, tile.dA, tile.ptr_B, tile.dB,
                                         tile.ptr_scale_A, tile.dSFA, tile.ptr_scale_B, tile.dSFB};
            typename Down::Mma mma;
            auto acc = partition_fragment_C(mma, take<0, 2>(Tile{}));
            auto coord = make_coord(m_block * (BM / h), n_block, _, 0);
            auto shape = make_shape(rows, DownN, DownK, 1);
            auto residue = Loop::compute_tile(params, shape, coord, acc, tid, scratch);
            typename Down::Epilogue ep{scatter, *reinterpret_cast<typename Down::Epilogue::SharedStorage*>(scratch)};
            ep(shape, Tile{}, coord, acc, mma, residue, tid, scratch, state.problem_index(), state.curr_offset_m(), peers, route);
        };
        Up::decode_panel(rows - m_block * BM, compute);
    }
    // Even a CTA with no down work must drain the phase before scatter_release.
    if constexpr (Up::kJoinAfterUp) {
        if (pending) comm::grid_wait(*signals, phase);
    }
    comm::scatter_release<Ranks>(*signals, peers, gridDim.x, blockIdx.x, tid, generation, DownBN == 256);
    constexpr bool wait_by_rank = Up::kDecodeGroupM > 1 || Up::kJoinAfterUp;
    if constexpr (wait_by_rank) {
        static_assert(Down::Kernel::kWaitByRank);
        moe_reduce_dispatch<true, TopK, DownN, Ranks, Down::Kernel::MaxThreadsPerBlock,
                            Parts, Reducers, epilogue::kTokenPanelMask<DownN>, true>(
            peers.template get_base_ptr<const __ppu_bfloat16*>(), reduce.ids, reduce.weights,
            static_cast<__ppu_bfloat16*>(reduce.output), scatter.token_capacity, Groups, reduce.tokens,
            0, signals->scatter_arrivals, generation);
    }
    // Drain unused ranks before the next dispatch reuses the same workspace.
    comm::rank_barrier<Ranks, true>(signals->scatter_arrivals, generation, reinterpret_cast<uint32_t*>(scratch));
    if constexpr (!wait_by_rank)
        mega_moe_reduce<typename Down::Kernel, Ranks, TopK, DownN, Groups, Parts, Reducers, true>(
            peers, scheduler.shape_m / Ranks, reduce, *reinterpret_cast<const uint64_t*>(scratch));
}

}  // namespace deep_gemm
