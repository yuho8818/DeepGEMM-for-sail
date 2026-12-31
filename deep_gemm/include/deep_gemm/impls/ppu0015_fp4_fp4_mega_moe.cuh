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
#include <deep_gemm/mma/ppu0015_fp4_mma_overlap_prologue.cuh>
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
          Stage1RoutePolicy Routes = Stage1RoutePolicy::PerToken, bool AdaptiveRows = false,
          int CopyLoadBudget = 16,
          bool L2OverlapPrologue = false,
          int L2PipelineSlots = 0,
          bool RegisterPipeline = false, bool OverlapScatter = false, int NumSms = 0,
          bool ReduceOnArrival = false>
struct MegaMoEMxfp4Kernel {
    static_assert(Stage == MegaMoEPhaseKind::Linear1 || Stage == MegaMoEPhaseKind::Linear2,
                  "unsupported MegaMoE stage");
    static constexpr bool kIsLinear1 = Stage == MegaMoEPhaseKind::Linear1;
    static constexpr bool kRegisterActivation = RegisterPipeline && kIsLinear1;
    static constexpr bool kStagger = kRegisterActivation && Groups + CopyBlocks <= NumSms && Ranks > 2;
    static constexpr bool kRotate = kStagger && BK == 128 && Stages == 3;
    static constexpr bool kPartialScatter = RegisterPipeline && WarpPipeline && !OverlapScatter && BM == 128;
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

    static constexpr int kScaleCols = BK / 32;
    // BM288 uses a linear scale load. Only instantiate a legal panel for the unused fallback.
    template <int Rows>
    using PanelScale = cutlass::gemm::config::DefaultGemm_AIU_Operand<
        Arch, uint16_t, true, Int<Rows == 288 ? 32 : cute::max(Rows, 16)>, Int<kScaleCols>, true, 0, false>;

    // Merge when the busier scale warp saves at least one AIU load per MMA K step.
    static constexpr int kMaxPanelLoads = cute::max(PanelScale<BM>::InstNum, PanelScale<BN>::InstNum);
    static constexpr bool kUseLinearScales = kIsLinear1 && !RegisterPipeline && kMaxPanelLoads > kScaleCols;

    template <int Rows>
    struct LinearScale {
        using Load = PPU0015_AIU_LOAD<Int<Rows * kScaleCols * 16>, uint16_t, true, kScaleCols, Rows, false>;
        using SmemLayoutAtom = Layout<Shape<Int<Rows>, Int<kScaleCols>>>;
        using GmemTiledCopy = decltype(make_tiled_copy(
            Copy_Atom<Load, uint16_t>{}, Layout<Shape<_1, _1>, cute::Stride<_1, _1>>{}, SmemLayoutAtom{}));
    };

    using Atom = MMA_Atom<PPU0015_16x16x64_F32F4F4F32_TN>;
    using WarpLayout = Layout<Shape<WarpOnM, WarpOnN, _1>>;
#if DG_MEGAMOE_L1_REGISTER_QUANT
    // Each warp owns 64 consecutive gate/up columns (32 activated values).
    using ContiguousN = Layout<Shape<_16, WarpOnN, _4>, Stride<_1, _64, _16>>;
    // A single warp along N already owns contiguous columns.
    using Mma = std::conditional_t<WarpOnN::value == 1, TiledMMA<Atom, WarpLayout>,
        TiledMMA<Atom, WarpLayout, Tile<Int<16 * WarpOnM::value>, ContiguousN, _32>>>;
#else
    using Mma = TiledMMA<Atom, WarpLayout>;
#endif
    // Keep the default FP4 producer policy for specialized L2 paths.
    static constexpr bool kSplitL2Loads = (WarpPipeline || HasReplicas || DG_MEGAMOE_SPLIT_SYNC)
        ? cutlass::gemm::collective::default_fp4_split_loads(BM, BN) : true;
    // Direct scatter defers store waits until scatter_release, including replica and split-sync runs.
    static constexpr bool kDirectScatter = !kIsLinear1 && !WarpPipeline;
    template <class OperandSFA, class OperandSFB>
    using MainloopFor = cutlass::gemm::collective::CollectiveMmaScaleFp4<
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
        WarpPipeline, AdaptiveRows, kIsLinear1 || kSplitL2Loads,
        kDirectScatter, RegisterPipeline, RegisterPipeline && WarpPipeline, kRotate, kPartialScatter ? 0 : 1>;

    template <int Rows>
    using ScaleOperand = std::conditional_t<kUseLinearScales, LinearScale<Rows>, PanelScale<Rows>>;
    using BaseMainloop = MainloopFor<
        std::conditional_t<RegisterPipeline, LinearScale<BM>, ScaleOperand<BM>>,
        std::conditional_t<RegisterPipeline && WarpPipeline, LinearScale<BN>, ScaleOperand<BN>>>;
    using Mainloop = std::conditional_t<
        L2OverlapPrologue,
        cutlass::gemm::collective::CollectiveMmaScaleFp4OverlapPrologue<BaseMainloop>,
        BaseMainloop>;

    // The register pipeline already owns next-tile scheduling and slot rotation.
    static constexpr bool kPrefetchL1 = DG_MEGAMOE_L1_PREFETCH_ONE && !RegisterPipeline;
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
    static constexpr bool kEarlyRoute = kDirectScatter && BM <= CUTE_STATIC_V(size(Mma{}));
    using ScatterTile = Layout<Shape<Int<(BM / WM) * 16>, Int<BN>>, cute::Stride<Int<BN>, _1>>;
    // The 32-byte swizzle preserves each lane's contiguous eight BF16 elements.
    using ScatterLayout = std::conditional_t<(kPrefetchStages > 0) && BM == 256,
        decltype(composition(Swizzle<3, 4, 4>{}, ScatterTile{})), ScatterTile>;
    static constexpr int kWarpPipelineSlots = L2PipelineSlots > 0 ? L2PipelineSlots :
        ((BM == 64 && WM == 32) ? 2 : 3);
    using ScatterEpilogue = epilogue::MegaMoEScatterEpilogue<
        StrideCD, StrideCD, ScatterLayout,
        Copy_Atom<AutoVectorizingCopyWithAssumedAlignment<128>, float>, float, ElementD,
        cutlass::epilogue::thread::LinearCombination<ElementD, 16, float, float>,
        Ranks, WideScatterOffset, WarpPipeline, 0, epilogue::kTokenPanelMask<N>,
        kPrefetchStages ? kSlabB - kSlabA : 0, kEarlyRoute, TopK, kDirectScatter, kWarpPipelineSlots>;
    using Epilogue = std::conditional_t<kIsLinear1, ActivationEpilogue, ScatterEpilogue>;
    using Scheduler = sched::PPU0015_MegaMoEScheduler<
        N, K, BM, BN, Groups, Stage,
        Ranks, CopyBlocks, KTilesPerFlag, TopK,
        RegisterPipeline && !kIsLinear1 ? 8 : 2, kRegisterActivation, kBalanceScatterTail>;
    struct Kernel {
        static constexpr bool kWaitByRank =
            Ranks <= 32 && !HasReplicas &&
            (ReduceOnArrival || !(WarpPipeline && (RegisterPipeline || OverlapScatter)));
        using ProblemShape = Shape<int, int, int, int>;
        using TileShape = typename Mainloop::TileShape;
        using MainloopArguments = typename Mainloop::ArgumentsBase;
        using EpilogueParams = typename Epilogue::Params;
        using SchedulerParams = typename Scheduler::Params;
        static constexpr bool kWideWriter = BN == 256;
        // Retain the original ABI when specializing the long-queue L2 dispatch.
        static constexpr bool kLongQueueL2 = !DG_MEGAMOE_SPLIT_SYNC && !kIsLinear1 &&
            !HasReplicas && !WideScatterOffset && WarpPipeline && OverlapScatter &&
            !RegisterPipeline && !ReduceOnArrival && !L2OverlapPrologue && kWarpPipelineSlots == 4 &&
            Ranks == 8 && Groups == 52 && TopK == 6 && N == 5120 && K == 1152 &&
            BM == 128 && BN == 256 && BK == 128 && WM == 64 && WN == 64 && Stages == 3;
        using ThreeSlotL2 = MegaMoEMxfp4Kernel<N, K, BM, BN, BK, WM, WN, Groups, Stages, Ranks,
            Stage, CopyBlocks, KTilesPerFlag, TopK, ApplyClamp, WideScatterOffset, WarpPipeline,
            Activation, kHasLinearBeta, FastMath, HasReplicas, Routes, AdaptiveRows, CopyLoadBudget,
            true, 3, false, false, NumSms, ReduceOnArrival>;
        static constexpr bool kSliceGeometry = !kIsLinear1 && !HasReplicas && !WideScatterOffset &&
            N == 5120 && K == 1152 && BM == 128 && BN == 256 && BK == 128 && WM == 64 && WN == 64 &&
            Stages == 3 && WarpPipeline && ScatterEpilogue::kPipelineSlots == 3;

        // Only narrow the per-expert ticket range. B, SFB and output strides
        // remain those of the unsliced problem. Both warp roles use this order.
        struct SliceScheduler : Scheduler {
            static constexpr uint32_t kNumNBlocks = 4;
            uint32_t first_n;
            CUTLASS_DEVICE SliceScheduler(const SchedulerParams& params, int part)
                : Scheduler(params), first_n(part * kNumNBlocks) {}
            CUTLASS_DEVICE bool fetch_next_work(uint32_t& m, uint32_t& n) {
                const auto work = this->current_iter++ * gridDim.x + blockIdx.x;
                if (!sched::fetch_scatter_work<2>(*this, work, m, n)) return false;
                n += first_n;
                return true;
            }
        };

        static constexpr uint32_t MaxThreadsPerBlock =
            WarpPipeline ? scatter_pipeline::kCtaThreads : CUTE_STATIC_V(size(Mma{}));
        static constexpr uint32_t MinBlocksPerMultiprocessor = 1;

        union OverlaidStorage {
            typename Mainloop::SharedStorage mainloop;
            typename Epilogue::SharedStorage epilogue;
            // Fused dispatch still uses the host's padded shared memory budget.
            typename std::conditional_t<RegisterPipeline, BaseMainloop,
                MainloopFor<PanelScale<BM>, PanelScale<BN>>>::SharedStorage dispatch;
        };
        struct PipelineStorage {
            typename Mainloop::SharedStorage mainloop;
            typename Epilogue::SharedStorage epilogue;
        };
        using SharedStorage = std::conditional_t<WarpPipeline, PipelineStorage, OverlaidStorage>;
        static constexpr int SharedStorageSize = cute::max(static_cast<int>(sizeof(SharedStorage)),
            kIsLinear1 ? expert_metadata_smem_bytes(Groups, Ranks) : 0);

        template <bool Sliced = false>
        CUTLASS_DEVICE void operator()(MainloopArguments mainloop, const EpilogueParams& epilogue_params,
                                      const SchedulerParams& scheduler_params, layout::MegaMoESignals* signals,
                                      char* smem_buf, const MegaMoEReplicaWeights& replicas, uint32_t generation,
                                      const layout::SymBuffer<Ranks>* scatter_buffer = nullptr,
                                      int part = 0) {
            constexpr int kWriterThreads = Sliced ? scatter_pipeline::kSliceWriters : scatter_pipeline::kCtaThreads;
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

                // Keep the original SFA assignments. Borrow compute CTAs after SFA
                // when the copy passes outnumber the ideal GEMM waves.
                if (blockIdx.x < CopyBlocks + 2) {
                    const uint32_t blocks = scheduler_params.copy_grouped_layout[0];
                    uint32_t extra = 0;
                    if (!kStagger && blocks > CopyBlocks &&
                        uint64_t((blocks - 1) / CopyBlocks) * gridDim.x >= uint64_t(blocks) * Scheduler::kNumNBlocks) {
                        // The second helper must remove another pass.
                        extra = 1 + (gridDim.x > CopyBlocks + 1 &&
                            (blocks - 1) / (CopyBlocks + 2) < (blocks - 1) / (CopyBlocks + 1));
                    }
                    if (blockIdx.x < CopyBlocks + extra) {
                        mega_moe_common::run_copy_block<BM, Ranks, BK, KTilesPerFlag, K, MaxThreadsPerBlock, TopK, CopyLoadBudget, kStagger>(
                            scheduler_params, blocks, smem_buf, generation, capacity,
                            [](uint32_t, bool) {}, extra);
                    }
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
            auto scheduler = [&]() __attribute__((always_inline)) {
                if constexpr (Sliced) return SliceScheduler(scheduler_params, part);
                else return Scheduler(scheduler_params);
            }();
            const int tid = threadIdx.x;
            uint32_t sequence = 0, m_block, n_block;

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
                    if (!scheduler.template select_work<BM, Scheduler::kNumNBlocks>(work, m_block, n_block, blocks))
                        return false;
                    // All warps decode the same tile. Keep the AIU descriptors scalar.
                    scheduler.curr_group_idx = __ppu_read_firstlane(scheduler.curr_group_idx);
                    scheduler.curr_group_m = __ppu_read_firstlane(scheduler.curr_group_m);
                    scheduler.curr_cumsum_m = __ppu_read_firstlane(scheduler.curr_cumsum_m);
                    m_block = __ppu_read_firstlane(m_block);
                    n_block = __ppu_read_firstlane(n_block);
                    // GEMM1 barriers publish the next ticket before it is consumed.
                    turn ^= 1;
                    auto* counter = reinterpret_cast<uint32_t*>(scheduler_params.copy_grouped_layout + 1);
                    sched::MegaMoEWorkQueue{counter, tickets + turn}.claim(tid);
                    return true;
                }
                return false;
            };
            if constexpr (kPrefetchL1) {
                auto* counter = reinterpret_cast<uint32_t*>(scheduler_params.copy_grouped_layout + 1);
                sched::MegaMoEWorkQueue{counter, tickets}.prime(tid);
                more = next_l1();
            } else if constexpr (kPrefetchStages > 0) {
                epilogue_smem = smem_buf + kSlabA;
                more = scheduler.fetch_next_work(m_block, n_block);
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
            if constexpr (!kIsLinear1) {
                get<0>(mainloop.dA) = K;
                get<0>(mainloop.dB) = K;
                get<1>(mainloop.dSFB) = N;
            }

            auto set_l1_inputs = [&](typename Mainloop::Params& tile, uint32_t rows) {
                if constexpr (kIsLinear1) {
                    const uint64_t base_m = scheduler.curr_cumsum_m;
                    tile.ptr_A = reinterpret_cast<const typename Mainloop::ElementA*>(fp4 + base_m * K);
                    const auto sfa_base_m = FusedSfaPartitionLayout::row_offset(base_m, scheduler.problem_index());
                    tile.ptr_scale_A = sfa + sfa_base_m * ((K + 31u) / 32u);
                    get<1>(tile.dSFA) = FusedSfaPartitionLayout::align_rows(rows);
                    tile.copy_ready_flags = ready + scheduler.curr_global_block_m_idx;
                    tile.generation = generation;
                    tile.copy_k_tiles_per_flag = KTilesPerFlag;
                    tile.sfa_ready_flags = signals->preprocess_ready + 1 +
                        static_cast<uint32_t>(scheduler.problem_index()) * FusedSfaPartitionLayout::kNumPartitions;
                }
            };

            if (WarpPipeline && tid >= scatter_pipeline::kComputeThreads) {
                if constexpr (WarpPipeline) {
                    static_assert(CUTE_STATIC_V(size(Mma{})) == scatter_pipeline::kComputeThreads);
                    CUTLASS_PRAGMA_UNROLL
                    for (int slot = 0; slot < Epilogue::kPipelineSlots; ++slot)
                        __ppu_barrier_arrive(Epilogue::kFreeBarrier + slot, kWriterThreads, 0);

                    Epilogue consumer{epilogue_params, shared.epilogue};
                    while (scheduler.fetch_next_work(m_block, n_block)) {
                        auto shape = ProblemShape{scheduler.curr_problem_m(), n, k, 1};
                        consumer.template consume<Sliced>(shape, TileShape{}, make_coord(m_block, n_block, _, 0),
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
                    epilogue.template produce<Sliced>(TileShape{}, cur_m_block, accum, tiled_mma, tid, epilogue_smem, m, sequence);
                }

                CUTLASS_PRAGMA_UNROLL
                for (int slot = 0; slot < Epilogue::kPipelineSlots; ++slot)
                    __ppu_barrier_sync(Epilogue::kFreeBarrier + slot, kWriterThreads);
            } else if constexpr (kDeferEpilogue) {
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
                        producer.template produce<Sliced, 3, 4>(TileShape{}, prev_m, accum, tiled_mma, tid,
                                                        epilogue_smem, prev_rows, sequence);
                    } else if constexpr (OverlapScatter) {
                        Epilogue producer{epilogue_params, shared.epilogue};
                        producer.template produce<Sliced>(TileShape{}, prev_m, accum, tiled_mma, tid, epilogue_smem, prev_rows, sequence);
                    } else if constexpr (kRegisterActivation) {
                        Epilogue epilogue{prev_output, shared.epilogue};
                        epilogue(ProblemShape{prev_rows, n, k, 1}, TileShape{}, make_coord(prev_m, prev_n, _, 0),
                                 accum, tiled_mma, make_tuple(prev_rows - prev_m * BM, n - prev_n * BN, 0),
                                 tid, epilogue_smem);
                    }
                };
                #pragma clang loop licm(disable)
                while (true) {
                    if constexpr (kIsLinear1) {
                        if (!scheduler.fetch_next_work(m_block, n_block, reinterpret_cast<uint32_t*>(smem_buf)))
                            break;
                    } else if constexpr (kPrefetchStages > 0) {
                        if (!more) break;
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
                        set_l1_inputs(tile, m);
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
                        BaseMainloop::compute_tile(tile, shape, coord, accum, tid, smem_buf, {}, finish_epilogue);
                        if constexpr (kPartialScatter) {
                            // Give scatter up to 96 rows now. Retire the remaining 32 after
                            // issuing the next tile's first load, or on the final drain.
                            static_assert(kWarpPipelineSlots == 3 && BM == 128);
                            Epilogue producer{epilogue_params, shared.epilogue};
                            producer.template produce<Sliced, 0, 3>(TileShape{}, m_block, accum, tiled_mma, tid,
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
                        layout::TokenSrcMetadata route{};
                        if constexpr (kEarlyRoute) {
                            // Each warp scatters rows warp_id, warp_id + num_warps, ...
                            const unsigned row = tid / 32 + (tid % 32) * (MaxThreadsPerBlock / 32);
                            const unsigned mr = m_block * BM + row;
                            if (row < BM && mr < m)
                                route = epilogue_params.src_info[scheduler.curr_offset_m() + mr];
                        }
                        auto residue = BaseMainloop::compute_tile(tile, shape, coord, accum, tid, smem_buf, pipeline);
                        auto output = epilogue_params;
                        if constexpr (kIsLinear1) {
                            output.ptr_D += scheduler.curr_offset_c();
                            output.ptr_SFD += scheduler.curr_offset_c_scales();
                        }
                        Epilogue epilogue{output, shared.epilogue};
                        if constexpr (kIsLinear1) {
                            epilogue(shape, TileShape{}, coord, accum, tiled_mma, residue, tid, epilogue_smem);
                        } else if constexpr (WarpPipeline) {
                            epilogue.template produce<Sliced>(TileShape{}, m_block, accum, tiled_mma, tid, epilogue_smem, m, sequence);
                        } else {
                            const uint32_t expert = scheduler.problem_index();
                            const uint32_t offset = scheduler.curr_offset_m();
                            if constexpr (kPrefetchStages > 0) {
                                more = scheduler.fetch_next_work(m_block, n_block);
                                if (more) {
                                    const uint32_t rows = scheduler.curr_problem_m();
                                    tile.problem_shape = {rows, n, k};
                                    tile.ptr_A = mainloop.ptr_A + scheduler.curr_offset_a();
                                    tile.ptr_scale_A = mainloop.ptr_scale_A + scheduler.curr_offset_mxfp4_scalea();
                                    tile.ptr_B = mainloop.ptr_B + scheduler.curr_offset_b(m_block);
                                    tile.ptr_scale_B = mainloop.ptr_scale_B + scheduler.curr_offset_mxfp4_scaleb(m_block);
                                    BaseMainloop::template compute_tile<kPrefetchStages>(tile, ProblemShape{rows, n, k, 1},
                                        make_coord(m_block, n_block, _, 0), accum, tid, smem_buf);
                                    pipeline.preloaded_stages = kPrefetchStages;
                                }
                            }
                            epilogue(shape, TileShape{}, coord, accum, tiled_mma, residue, tid, epilogue_smem,
                                expert, offset, *scatter_buffer, route);
                        }
                    }
                }

                if constexpr (kDeferEpilogue) finish_epilogue();

                // Only producers drain, including initially-free slots on CTAs without work.
                if constexpr (WarpPipeline) {
                    CUTLASS_PRAGMA_UNROLL
                    for (int slot = 0; slot < Epilogue::kPipelineSlots; ++slot)
                        __ppu_barrier_sync(Epilogue::kFreeBarrier + slot, kWriterThreads);
                }
            } else {
                auto make_tile = [&](uint32_t m) {
                    typename Mainloop::Params tile{};
                    tile.problem_shape = {m, n, k};
                    tile.dA = mainloop.dA;
                    tile.dB = mainloop.dB;
                    tile.dSFA = mainloop.dSFA;
                    tile.dSFB = mainloop.dSFB;
                    if constexpr (kIsLinear1) {
                        set_l1_inputs(tile, m);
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
                    return tile;
                };
                // Warm slot zero once before the loop, then before each register epilogue.
                auto prefetch_l1 = [&](int previous_expert) {
                    if constexpr (kPrefetchL1) {
                        const uint32_t rows = scheduler.curr_problem_m();
                        auto ahead = make_tile(rows);
                        // The same expert keeps its SFA for this generation. A is per M block.
                        if (tid / 32 == 0)
                            comm::wait_copy_stripe(ahead.copy_ready_flags, generation, 1);
                        if (scheduler.problem_index() != previous_expert)
                            Mainloop::wait_sfa(ahead, tid / 32, tid % 32);
                        Tensor unused = partition_fragment_C(Mma{}, take<0,2>(TileShape{}));
                        Mainloop::template compute_tile<1>(ahead, ProblemShape{rows, n, k, 1},
                            make_coord(m_block, n_block, _, 0), unused, tid, smem_buf);
                    }
                };
                if constexpr (kPrefetchL1) {
                    if (more) prefetch_l1(-1);
                    pipeline.preloaded_stages = 1;
                }
                #pragma clang loop licm(disable)
                while (true) {
                    if constexpr (kPrefetchL1 || kPrefetchStages > 0) {
                        if (!more) break;
                    } else if constexpr (kIsLinear1) {
                        if (!scheduler.fetch_next_work(m_block, n_block, reinterpret_cast<uint32_t*>(smem_buf)))
                            break;
                    } else if (!scheduler.fetch_next_work(m_block, n_block)) {
                        break;
                    }
                    const uint32_t m = scheduler.curr_problem_m();
                    const auto shape = ProblemShape{m, n, k, 1};
                    const auto coord = make_coord(m_block, n_block, _, 0);
                    auto tile = make_tile(m);
                    layout::TokenSrcMetadata route{};
                    if constexpr (kEarlyRoute) {
                        // Each warp scatters rows warp_id, warp_id + num_warps, ...
                        const unsigned row = tid / 32 + (tid % 32) * (MaxThreadsPerBlock / 32);
                        const unsigned mr = m_block * BM + row;
                        if (row < BM && mr < m)
                            route = epilogue_params.src_info[scheduler.curr_offset_m() + mr];
                    }
                    Mma tiled_mma;
                    Tensor accum = partition_fragment_C(tiled_mma, take<0,2>(TileShape{}));
                    auto residue = Mainloop::template compute_tile<0, kPrefetchL1 ? KTilesPerFlag : 0>(
                        tile, shape, coord, accum, tid, smem_buf, pipeline);
                    auto output = epilogue_params;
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
                    if constexpr (kIsLinear1) {
                        epilogue(shape, TileShape{}, coord, accum, tiled_mma, residue, tid, epilogue_smem);
                    } else if constexpr (WarpPipeline) {
                        epilogue.template produce<Sliced>(TileShape{}, m_block, accum, tiled_mma, tid, epilogue_smem, m, sequence);
                    } else {
                        const uint32_t expert = scheduler.problem_index();
                        const uint32_t offset = scheduler.curr_offset_m();
                        if constexpr (kPrefetchStages > 0) {
                            more = scheduler.fetch_next_work(m_block, n_block);
                            if (more) {
                                const uint32_t rows = scheduler.curr_problem_m();
                                tile.problem_shape = {rows, n, k};
                                tile.ptr_A = mainloop.ptr_A + scheduler.curr_offset_a();
                                tile.ptr_scale_A = mainloop.ptr_scale_A + scheduler.curr_offset_mxfp4_scalea();
                                tile.ptr_B = mainloop.ptr_B + scheduler.curr_offset_b(m_block);
                                tile.ptr_scale_B = mainloop.ptr_scale_B + scheduler.curr_offset_mxfp4_scaleb(m_block);
                                Mainloop::template compute_tile<kPrefetchStages>(tile, ProblemShape{rows, n, k, 1},
                                    make_coord(m_block, n_block, _, 0), accum, tid, smem_buf);
                                pipeline.preloaded_stages = kPrefetchStages;
                            }
                        }
                        epilogue(shape, TileShape{}, coord, accum, tiled_mma, residue, tid, epilogue_smem,
                            expert, offset, *scatter_buffer, route);
                    }
                }

                // Only producers drain, including initially-free slots on CTAs without work.
                if constexpr (WarpPipeline) {
                    CUTLASS_PRAGMA_UNROLL
                    for (int slot = 0; slot < Epilogue::kPipelineSlots; ++slot)
                        __ppu_barrier_sync(Epilogue::kFreeBarrier + slot, kWriterThreads);
                }
            }

            if constexpr (WarpPipeline && !Sliced) __syncthreads();
            if constexpr (!kIsLinear1 && !Sliced) {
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
void ppu0015_fp4_fp4_mega_moe_l1(typename Kernel::MainloopArguments mainloop, typename Kernel::EpilogueParams epilogue,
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
    moe_reduce_dispatch<kOutputAligned, TopK, Hidden, Ranks, Kernel::MaxThreadsPerBlock,
                        kColumnSplits, kReduceGroupThreads, epilogue::kTokenPanelMask<Hidden>>(
        scatter_buffer.template get_base_ptr<const __ppu_bfloat16*>(),
        reduce.ids, reduce.weights, static_cast<__ppu_bfloat16*>(reduce.output),
        static_cast<int>(token_capacity), Groups, reduce.tokens, writer_mask);
}

template <typename Kernel, int Ranks, int TopK, int Hidden, int Groups,
          int kColumnSplits, int kReduceGroupThreads, bool kOutputAligned, bool ForceSlices>
__device__ __forceinline__ void mega_moe_l2_body(typename Kernel::MainloopArguments mainloop, typename Kernel::EpilogueParams epilogue,
                              typename Kernel::SchedulerParams scheduler, layout::MegaMoESignals* signals,
                              const layout::SymBuffer<Ranks>& scatter_buffer, MegaMoEReduceParams reduce,
                              MegaMoEReplicaWeights replicas, char* smem) {
    const uint32_t generation = __ldbl(signals->preprocess_ready) & ~kPreprocessMetadataReadyBit;
    Kernel op;
    // The JIT passes the actual TopK to this entry point. Individual ranks
    // may choose different tile shapes and must agree on the signal banks.
    constexpr int kSlices = 5;
    constexpr bool kSliceGroup = !DG_MEGAMOE_SPLIT_SYNC && Ranks == 8 && Hidden == 5120 &&
                                 Groups == 52 && TopK == 6;
    auto run_unsliced = [&]() __attribute__((always_inline)) {
        op(mainloop, epilogue, scheduler, signals, smem, replicas, generation, &scatter_buffer);
        if constexpr (kSliceGroup) {
            // Our complete output was released by scatter_release. Other ranks
            // can be sliced even when this rank has a small or empty batch.
            if (blockIdx.x == 0) {
                CUTLASS_PRAGMA_UNROLL
                for (int bank = 1; bank < kSlices; ++bank)
                    comm::rank_arrive<Ranks>(scatter_buffer, signals->scatter_arrivals + bank * Ranks,
                                             (generation << 1) | uint32_t(Kernel::kWideWriter));
            }
        }
        if constexpr (Ranks == 8 && !kSliceGroup) {
            // A different workspace view can leave slice banks untouched for
            // an entire generation cycle. Retire those tags before wrap. No
            // rank reads or publishes slice banks on this group-wide path.
            if (generation == kFusedRoundGenerationLimit && blockIdx.x == 0 &&
                threadIdx.x < (kSlices - 1) * Ranks)
                __stbl(signals->scatter_arrivals + Ranks + threadIdx.x, 0u);
        }
        if constexpr (!DG_MEGAMOE_SPLIT_SYNC) {
            // The slice protocol shares bank zero with unsliced peers. Use the
            // upstream per-rank direct reduction only outside that protocol.
            constexpr bool kDirectRead = Kernel::kWaitByRank && !kSliceGroup;
            if constexpr (kDirectRead) {
                moe_reduce_dispatch<kOutputAligned, TopK, Hidden, Ranks, Kernel::MaxThreadsPerBlock,
                                    kColumnSplits, kReduceGroupThreads, epilogue::kTokenPanelMask<Hidden>, true>(
                    scatter_buffer.template get_base_ptr<const __ppu_bfloat16*>(), reduce.ids, reduce.weights,
                    static_cast<__ppu_bfloat16*>(reduce.output), epilogue.token_capacity, Groups, reduce.tokens,
                    0, signals->scatter_arrivals, generation);
            }
            comm::rank_barrier<Ranks, true>(signals->scatter_arrivals, generation,
                                            reinterpret_cast<uint32_t*>(smem));
            if constexpr (!kDirectRead) {
                mega_moe_reduce<Kernel, Ranks, TopK, Hidden, Groups, kColumnSplits, kReduceGroupThreads, kOutputAligned>(
                    scatter_buffer, epilogue.token_capacity, reduce, *reinterpret_cast<const uint64_t*>(smem));
            }
        }
    };

    if constexpr (kSliceGroup && Kernel::kSliceGeometry) {
        // Full 64K prefill can also amortize the five scatter/reduce barriers.
        // Each warp reads the same immutable histogram for all 52 local experts.
        // Use the normal full-bank publication path even if peers choose slicing.
        auto should_slice = [&]() __attribute__((always_inline)) {
            if (reduce.tokens < 32768) return false;
            if (reduce.tokens == 65536) return true;
            const int lane = threadIdx.x % 32;
            const uint32_t a = __ldg(scheduler.grouped_layout + lane);
            const uint32_t b = __ldg(scheduler.grouped_layout + (Groups - 32) + lane);
            const uint32_t lo = __reduce_min_sync(0xffffffffu, a < b ? a : b);
            const uint32_t hi = __reduce_max_sync(0xffffffffu, a > b ? a : b);
            return hi - lo > lo / 2;
        };
        const bool use_slices = ForceSlices || should_slice();
        if (!use_slices) {
            run_unsliced();
            return;
        }
        constexpr int kWriters = scatter_pipeline::kSliceWriters;
        constexpr int kReaders = scatter_pipeline::kSliceReaders;
        constexpr int kThreads = 64;
        static_assert(Kernel::MaxThreadsPerBlock == 512 && kWriters == 384 && kReaders == 128);
        static_assert(kSlices * Ranks <= layout::kNumMaxRanks);
        static_assert(Hidden == kSlices * 4 * 256);

        // The four reader warps wait in registers. The current GEMM owns
        // shared memory until the final slice, when the full CTA can join.
        auto reduce_slice = [&](int part, int bank) __attribute__((always_inline)) {
            uint64_t mask;
            const bool last = bank == 0;
            if (!last) {
                if (threadIdx.x < kWriters) return;
                const uint32_t lane = threadIdx.x % 32;
                const auto* flags = signals->scatter_arrivals + bank * Ranks;
                uint32_t observed = 0;
                if (lane < Ranks && generation != 0) {
                    do {
                        observed = tix::ld_ready_flag_uncached(flags + lane);
                    } while ((observed >> 1) != generation);
                }
                const uint32_t low = __ballot_sync(0xffffffffu, lane >= Ranks || (observed & 1u));
                mask = (uint64_t(0xffffffffu) << 32) | low;
                // 3 is the mainloop barrier, 4..6 are Ready and 7..9 are Free.
                __ppu_barrier_sync(10, kReaders);
                asm volatile("" ::: "memory");
            } else {
                comm::rank_barrier<Ranks, true>(signals->scatter_arrivals, generation,
                                                reinterpret_cast<uint32_t*>(smem));
                mask = *reinterpret_cast<const uint64_t*>(smem);
                __syncthreads();
            }

            const int group = __ppu_read_firstlane((int(threadIdx.x) - (last ? 0 : kWriters)) / kThreads);
            const int groups = (last ? Kernel::MaxThreadsPerBlock : kReaders) / kThreads;
            const int start = int(blockIdx.x) * groups + group;
            const int step = int(gridDim.x) * groups;
            auto read = [&](auto paired) __attribute__((always_inline)) {
                for (int token = start; token < reduce.tokens; token += step) {
                    using Reduce = MegaMoEReduce<kOutputAligned, TopK, Hidden, kThreads, kSlices,
                                                 epilogue::kTokenPanelMask<Hidden>>;
                    Reduce::template reduce_impl<decltype(paired)::value>(
                        scatter_buffer.template get_base_ptr<const __ppu_bfloat16*>(),
                        reduce.ids, reduce.weights, static_cast<__ppu_bfloat16*>(reduce.output),
                        epilogue.token_capacity, Groups, Ranks * Groups, token, part, mask, threadIdx.x % kThreads);
                }
            };
            if (mask == UINT64_MAX) {
                read(std::false_type{});
            } else {
                mask &= (uint64_t(1) << Ranks) - 1;
                read(std::true_type{});
            }
        };

        #pragma unroll 1
        for (int part = 0; part < kSlices; ++part) {
            if (part) reduce_slice(part - 1, part);
            if (threadIdx.x < kWriters)
                op.template operator()<true>(mainloop, epilogue, scheduler, signals, smem, replicas,
                                             generation, &scatter_buffer, part);
            __syncthreads();
            // Publish bank zero last so unsliced peers can keep their original wait.
            __syncwarp();
            if (threadIdx.x % 32 == 0) __ppu_threadfence_system_uncache();
            comm::grid_sync(*signals, gridDim.x, blockIdx.x, threadIdx.x);
            const int bank = part + 1 == kSlices ? 0 : part + 1;
            if (blockIdx.x == 0)
                comm::rank_arrive<Ranks>(scatter_buffer, signals->scatter_arrivals + bank * Ranks,
                                         (generation << 1) | 1u);
        }
        reduce_slice(kSlices - 1, 0);
    } else {
        run_unsliced();
    }
}

template <typename Kernel, int Ranks, int TopK, int Hidden, int Groups,
          int kColumnSplits, int kReduceGroupThreads, bool kOutputAligned>
__global__ __launch_bounds__(Kernel::MaxThreadsPerBlock, Kernel::MinBlocksPerMultiprocessor)
void ppu0015_fp4_fp4_mega_moe_l2(typename Kernel::MainloopArguments mainloop, typename Kernel::EpilogueParams epilogue,
                              typename Kernel::SchedulerParams scheduler, layout::MegaMoESignals* signals,
                              layout::SymBuffer<Ranks> scatter_buffer, MegaMoEReduceParams reduce,
                              MegaMoEReplicaWeights replicas) {
    extern __shared__ char smem[];
    if constexpr (Kernel::kLongQueueL2 && Ranks == 8 && Hidden == 5120 && Groups == 52 && TopK == 6) {
        if (reduce.tokens == 32768) {
            using Three = typename Kernel::ThreeSlotL2::Kernel;
            static_assert(Three::kSliceGeometry && !Kernel::kSliceGeometry);
            static_assert(Three::SharedStorageSize <= Kernel::SharedStorageSize);
            static_assert(Three::MaxThreadsPerBlock == Kernel::MaxThreadsPerBlock);
            static_assert(Three::MinBlocksPerMultiprocessor == Kernel::MinBlocksPerMultiprocessor);
            static_assert(std::is_same_v<typename Three::MainloopArguments, typename Kernel::MainloopArguments>);
            static_assert(std::is_same_v<typename Three::SchedulerParams, typename Kernel::SchedulerParams>);
            static_assert(sizeof(typename Three::EpilogueParams) == sizeof(typename Kernel::EpilogueParams));
            // Distinct Params types. Copy all fields by value, never reinterpret the argument.
            typename Three::EpilogueParams args{epilogue.thread, epilogue.src_info,
                                                epilogue.masked_m, epilogue.token_capacity};
            mega_moe_l2_body<Three, Ranks, TopK, Hidden, Groups, kColumnSplits, kReduceGroupThreads,
                        kOutputAligned, true>(mainloop, args, scheduler, signals, scatter_buffer,
                                              reduce, replicas, smem);
            return;
        }
    }
    mega_moe_l2_body<Kernel, Ranks, TopK, Hidden, Groups, kColumnSplits, kReduceGroupThreads,
                kOutputAligned, false>(mainloop, epilogue, scheduler, signals, scatter_buffer,
                                       reduce, replicas, smem);
}

template <typename Kernel, int Ranks, int TopK, int Hidden, int Groups,
          int kColumnSplits, int kReduceGroupThreads, bool kOutputAligned>
__global__ __launch_bounds__(Kernel::MaxThreadsPerBlock, Kernel::MinBlocksPerMultiprocessor)
void ppu0015_fp4_fp4_mega_moe_reduce(layout::SymBuffer<Ranks> scatter_buffer, uint32_t token_capacity,
                                  const layout::MegaMoESignals* signals, MegaMoEReduceParams reduce) {
    mega_moe_reduce<Kernel, Ranks, TopK, Hidden, Groups, kColumnSplits, kReduceGroupThreads, kOutputAligned>(
        scatter_buffer, token_capacity, reduce, signals->scatter_writer_mask);
}

}  // namespace deep_gemm
