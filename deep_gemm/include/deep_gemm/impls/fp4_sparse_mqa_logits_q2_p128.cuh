#pragma once
#include <deep_gemm/tix/ld_st.cuh>
#include <deep_gemm/tix/utils.cuh>
#include <deep_gemm/impls/sparse_mqa_logits_layout.cuh>
#include <deep_gemm/impls/mqa_logits_utils.cuh>

namespace deep_gemm::sparse_mqa_logits::paged_q2 {

// H32 TC02 reduction: keep the weighted head sum in FP32 until BF16 writeback.
// Pack 2*kWords BF16 weights into uint32_t words without alignment or strict-aliasing UB.
template <int kWords>
__forceinline__ __device__ void pack_bf16_weights_u32(
        const __ppu_bfloat16* weights, uint32_t* out) {
    #pragma unroll
    for (int i = 0; i < kWords; ++i)
        __builtin_memcpy(out + i, weights + 2 * i, sizeof(uint32_t));
}

// Single-query H=32 TC02 reduction.
__forceinline__ __device__ __ppu_bfloat162 tc02_reduce_single_h32(
        const uint32_t (&cvt)[8], const uint32_t (&tc_w)[4]) {
#if defined(__HGGC_ARCH__) && __HGGC_ARCH__ >= 150
    const float z = 0.0f;
    float fa[4];
    cute::PPU0015_16x8x16_F32BF16BF16F32_TN::fma(
        fa[0], fa[1], fa[2], fa[3], cvt[0], cvt[1], cvt[2], cvt[3], tc_w[0], tc_w[1], z, z, z, z);
    cute::PPU0015_16x8x16_F32BF16BF16F32_TN::fma(
        fa[0], fa[1], fa[2], fa[3], cvt[4], cvt[5], cvt[6], cvt[7], tc_w[2], tc_w[3],
        fa[0], fa[1], fa[2], fa[3]);
    const uint32_t word = tix::cvt_rte_bf16x2_f32(fa[2], fa[0]);
    __ppu_bfloat162 packed;
    __builtin_memcpy(&packed, &word, sizeof(packed));
    return packed;
#else
    (void)cvt; (void)tc_w;
    return __ppu_bfloat162{0, 0};
#endif
}

} // namespace deep_gemm::sparse_mqa_logits::paged_q2

namespace cutlass::gemm::kernel {

namespace SML = deep_gemm::sparse_mqa_logits;

// Page128/H32 Q2 scorer from t-head/DeepGEMM-for-sail#341 (3bdc433).
// Keep the 16-byte Q2 split header and 16-bit slot offsets used by the existing metadata ABI.
// This specialization does not change the existing paged Grouped or physical-union scorer.
template <typename ElementQK, typename ElementAcc, typename ElementLogits, typename ElementWeights,
          int BLOCK_QH, int BLOCK_KV, int WARP_QH, int WARP_KV, int kNumQStages, int kNumKVStages,
          uint32_t SPARSE_BLOCK_KV, uint32_t kNumSlots, bool kIsPaged = false, uint32_t PAGE_KV = 0,
          bool kVecSf = kIsPaged>
class PPUPagedSparseMqaLogitsFP4Q2 {
public:
    static_assert(cute::is_same_v<ElementQK, uint8_t>, "FP4 sparse MQA logits requires uint8_t ElementQK");
    static_assert(BLOCK_KV == deep_gemm::sparse_mqa_logits::kSplitKV, "BLOCK_KV must equal one split");
    // The public paged API enforces 16-byte base and 128-byte page-stride alignment.
    static_assert(kIsPaged && PAGE_KV == 128 && SPARSE_BLOCK_KV == 8 && kVecSf,
                  "Expected aligned Page128/block8 paged Q2");

    static constexpr int kNumHeads = SML::kNumHeads;            // 32
    static constexpr int kHeadDim = 64;                          // packed (128 / 2)
    static constexpr int kNumKVBlocksPerSplit = SML::kSplitKV / SPARSE_BLOCK_KV;

    static constexpr int BLOCK_M = BLOCK_KV;
    static constexpr int BLOCK_N = BLOCK_QH;
    static constexpr int BLOCK_K = kHeadDim;                     // 64 (packed)
    static constexpr int WARP_M = WARP_KV;
    static constexpr int WARP_N = WARP_QH;
    static constexpr int BLOCK_Q = BLOCK_QH / kNumHeads;         // 2
    static_assert(BLOCK_Q == 2, "Expected Q2");
    static_assert(WARP_QH == kNumHeads, "Each warp owns 1 query (32 heads)");

    using TileShape = Shape<Int<BLOCK_M>, Int<BLOCK_N>, Int<BLOCK_K>>;
    static constexpr int WarpOnM = BLOCK_M / WARP_M;
    static constexpr int WarpOnN = BLOCK_N / WARP_N;

    // MMA: F32F4F4F32 (16x16x64)
    using MmaInst = PPU0015_16x16x64_F32F4F4F32_TN;
    using MmaK_type = _32;

    static constexpr int InstM = 16;
    static constexpr int InstN = 16;
    static constexpr int MmaIterM = WARP_M / InstM;
    static constexpr int MmaIterN = WARP_N / InstN;
    using PermutationMNK =
        Tile<Layout<Shape<Int<InstM>, Int<WarpOnM>, Int<MmaIterM>>, Stride<_1, Int<WARP_M>, Int<InstM>>>,
             Layout<Shape<Int<InstN>, Int<WarpOnN>, Int<MmaIterN>>, Stride<_1, Int<WARP_N>, Int<InstN>>>, MmaK_type>;
    using TiledMma = TiledMMA<MMA_Atom<MmaInst>, Layout<Shape<Int<WarpOnM>, Int<WarpOnN>, _1>>, PermutationMNK>;

    static constexpr int NumThreadsPerCTA = size(TiledMma{});
    static constexpr int MaxThreadsPerBlock = CUTE_STATIC_V(size(TiledMma{}));
    // 3-stage flat KV pipeline (overlaps Q and initial KV stages in the wave prologue).
    static_assert(kNumKVStages >= 3, "KV pipeline requires at least 3 stages");
    static_assert(NumThreadsPerCTA == 256 && 32 + BLOCK_M <= 256,
                  "Sparse FP4 kernel uses 256 threads (8 warps)");

    // AIU operands for Q (B operand; KV uses per-block / half-split / full-split AIU copy)
    using DefaultOperandB =
        cutlass::gemm::config::DefaultGemm_AIU_Operand<cutlass::arch::PPU0015, ElementQK, false, Int<BLOCK_N>, Int<BLOCK_K>, true>;
    using SmemLayoutAtomB = typename DefaultOperandB::SmemLayoutAtom;
    using SmemCopyAtomB = typename DefaultOperandB::SmemCopyAtom;
    using GmemTiledCopyB = typename DefaultOperandB::GmemTiledCopy;
    using SmemLayoutB =
        decltype(tile_to_shape(SmemLayoutAtomB{}, Shape<Int<BLOCK_N>, Int<BLOCK_K>, Int<kNumQStages>>{}));

    // Use the dense KV layout and hardware swizzle.
    using DefaultOperandA =
        cutlass::gemm::config::DefaultGemm_AIU_Operand<cutlass::arch::PPU0015, ElementQK, false, Int<BLOCK_M>, Int<BLOCK_K>, false>;
    using SmemLayoutAtomA = typename DefaultOperandA::SmemLayoutAtom;
    using SmemCopyAtomA = typename DefaultOperandA::SmemCopyAtom;
    using SmemLayoutA =
        decltype(tile_to_shape(SmemLayoutAtomA{}, Shape<Int<BLOCK_M>, Int<BLOCK_K>, Int<kNumKVStages>>{}));

    // AIU gathers preserve the hardware swizzle; sparse block offsets are swizzle-aligned.
    using DefaultOperandAGather =
        cutlass::gemm::config::DefaultGemm_AIU_Operand<cutlass::arch::PPU0015, ElementQK, false, Int<SPARSE_BLOCK_KV>, Int<BLOCK_K>, false>;
    using GatherAiuCopy = typename DefaultOperandAGather::CopyInst;
    using ContiguousAiuCopy = typename DefaultOperandA::CopyInst;

    // SFA / SFB / Weight AIU operands
    using DefaultOperandSFA =
        cutlass::gemm::config::DefaultGemm_AIU_Operand<cutlass::arch::PPU0015, uint32_t, false, _1, Int<BLOCK_M>, false, 0, false>;
    using SmemLayoutAtomSFA = typename DefaultOperandSFA::SmemLayoutAtom;
    using SmemLayoutSFA =
        decltype(tile_to_shape(SmemLayoutAtomSFA{}, make_shape(_1{}, Int<BLOCK_M>{}, Int<kNumKVStages>{})));

    using DefaultOperandSFB =
        cutlass::gemm::config::DefaultGemm_AIU_Operand<cutlass::arch::PPU0015, uint32_t, false, _1, Int<BLOCK_N>, false, 0, false>;
    using SmemLayoutAtomSFB = typename DefaultOperandSFB::SmemLayoutAtom;
    using GmemTiledCopySFB = typename DefaultOperandSFB::GmemTiledCopy;
    using SmemLayoutSFB =
        decltype(tile_to_shape(SmemLayoutAtomSFB{}, make_shape(_1{}, Int<BLOCK_N>{}, Int<kNumQStages>{})));

    using DefaultOperandWeight =
        cutlass::gemm::config::DefaultGemm_AIU_Operand<cutlass::arch::PPU0015, ElementWeights, false, _1, Int<BLOCK_N>, false, 0, false>;
    using SmemLayoutAtomWeight = typename DefaultOperandWeight::SmemLayoutAtom;
    using GmemTiledCopyWeight = typename DefaultOperandWeight::GmemTiledCopy;
    using SmemLayoutWeight =
        decltype(tile_to_shape(SmemLayoutAtomWeight{}, make_shape(_1{}, Int<BLOCK_N>{}, Int<kNumQStages>{})));

    MQA_DEFINE_FP4_S2R_LAYOUTS(WarpOnM, MmaIterM, kNumKVStages, BLOCK_M,
                               WarpOnN, MmaIterN, kNumQStages, BLOCK_N)
    using WeightCopyAtomType = cute::conditional_t<cute::is_same_v<ElementWeights, __ppu_bfloat16>, uint32_t, uint64_t>;
    using SmemTiledCopyWeights = decltype(make_tiled_copy(
        Copy_Atom<UniversalCopy<WeightCopyAtomType>, ElementWeights>{},
        Layout<Shape<Shape<_4, Int<WarpOnN>>, _1>, Stride<Stride<_1, _4>, _1>>{}, Layout<Shape<_2, _1>>{}));

    // Flat 30 KiB SMEM layout, scheduled for seven CTAs per CU.
    struct SharedStorage {
        cute::array_aligned<ElementQK, cute::cosize_v<SmemLayoutA>> smem_k;       // gathered KV (packed FP4)
        cute::array_aligned<ElementQK, cute::cosize_v<SmemLayoutB>> smem_q;       // Q packed FP4
        cute::array_aligned<uint32_t, cute::cosize_v<SmemLayoutSFA>> smem_k_sf;   // KV e8m0 scales
        cute::array_aligned<uint32_t, cute::cosize_v<SmemLayoutSFB>> smem_q_sf;   // Q e8m0 scales
        cute::array_aligned<ElementWeights, cute::cosize_v<SmemLayoutWeight>> smem_weight;
    };
    static constexpr int SharedStorageSize = sizeof(SharedStorage);

    struct Arguments {
        const ElementQK* ptr_q;
        const uint32_t* q_sf;
        const ElementQK* ptr_k;
        const uint32_t* k_sf;
        const uint8_t* kv_cache;
        uint32_t kv_page_stride_bytes;
        const ElementWeights* weights;
        const uint8_t* metadata;
        ElementLogits* logits;
        const uint32_t logits_stride;
    };

    using Params = Arguments;

    CUTLASS_DEVICE void operator()(Params const& params, char* smem_buf) {
        int warp_idx = canonical_warp_idx_sync();
        int thread_idx = int(threadIdx.x);
        int warp_m_idx = warp_idx % WarpOnM;
        int warp_n_idx = warp_idx / WarpOnM;
        int lane_idx = deep_gemm::tix::get_lane_idx();
        uint32_t warp_q_idx = warp_idx / WarpOnM;

        SharedStorage& shared_storage = *reinterpret_cast<SharedStorage*>(smem_buf);

        GmemTiledCopyB gmem_tiled_copy_B;
        GmemTiledCopySFB gmem_tiled_copy_SFB;
        GmemTiledCopyWeight gmem_tiled_copy_weight;
        using TilerB = typename GmemTiledCopyB::Tiler_MN;
        using TilerSFB = typename GmemTiledCopySFB::Tiler_MN;
        using TilerWeight = typename GmemTiledCopyWeight::Tiler_MN;
        using StrideAB = Stride<Int<BLOCK_K>, _1>;
        using StrideSFB = Stride<Int<BLOCK_N>, _1>;
        gmem_tiled_copy_B.desc_.template init<ElementQK, false, get<0>(TilerB{}), get<1>(TilerB{})>(
            nullptr, BLOCK_N, BLOCK_K, StrideAB{});
        gmem_tiled_copy_SFB.desc_.template init<uint32_t, false, get<0>(TilerSFB{}), get<1>(TilerSFB{})>(
            nullptr, 1, BLOCK_N, StrideSFB{});
        gmem_tiled_copy_weight.desc_.template init<ElementWeights, false, get<0>(TilerWeight{}), get<1>(TilerWeight{})>(
            nullptr, 1, BLOCK_N, StrideSFB{});

        Tensor mB_nk = make_tensor(make_gmem_ptr(params.ptr_q), Shape<Int<BLOCK_N>, Int<BLOCK_K>>{}, StrideAB{});
        Tensor mB_nk_mix = make_mix_tensor_like(mB_nk);
        Tensor gB = local_tile(mB_nk_mix, TileShape{}, make_coord(0, _, 0), Step<X, _1, _1>{});
        Tensor mSFB_n = make_tensor(make_gmem_ptr(params.q_sf), Shape<_1, Int<BLOCK_N>>{}, StrideSFB{});
        Tensor mSFB_n_mix = make_mix_tensor_like(mSFB_n);
        Tensor gSFB = local_tile(mSFB_n_mix, Shape<_1, Int<BLOCK_N>>{}, make_coord(0, _));
        Tensor mW_n = make_tensor(make_gmem_ptr(params.weights), Shape<_1, Int<BLOCK_N>>{}, StrideSFB{});
        Tensor mW_n_mix = make_mix_tensor_like(mW_n);
        Tensor gW = local_tile(mW_n_mix, Shape<_1, Int<BLOCK_N>>{}, make_coord(0, _));

        auto& smem_k_arr = shared_storage.smem_k;
        auto& smem_q_arr = shared_storage.smem_q;
        auto& smem_k_sf_arr = shared_storage.smem_k_sf;
        auto& smem_q_sf_arr = shared_storage.smem_q_sf;
        auto& smem_weight_arr = shared_storage.smem_weight;

        Tensor sA = make_tensor(make_smem_ptr(smem_k_arr.data()), SmemLayoutA{});
        Tensor sB = make_tensor(make_smem_ptr(smem_q_arr.data()), SmemLayoutB{});

        auto gmem_thr_copy_B = gmem_tiled_copy_B.get_slice(thread_idx);
        Tensor tBgB = gmem_thr_copy_B.partition_S(gB);
        Tensor tBsB = gmem_thr_copy_B.partition_D(sB);

        Tensor sSFA = make_tensor(make_smem_ptr(smem_k_sf_arr.data()), SmemLayoutSFA{});
        Tensor sSFB = make_tensor(make_smem_ptr(smem_q_sf_arr.data()), SmemLayoutSFB{});
        Tensor sW = make_tensor(make_smem_ptr(smem_weight_arr.data()), SmemLayoutWeight{});

        auto gmem_thr_copy_SFB = gmem_tiled_copy_SFB.get_thread_slice(thread_idx);
        auto gmem_thr_copy_weight = gmem_tiled_copy_weight.get_thread_slice(thread_idx);
        Tensor tSFBgSFB = gmem_thr_copy_SFB.partition_S(gSFB);
        Tensor tSFBsSFB = gmem_thr_copy_SFB.partition_D(sSFB);
        Tensor tWgW = gmem_thr_copy_weight.partition_S(gW);
        Tensor tWsW = gmem_thr_copy_weight.partition_D(sW);

        // MMA setup
        TiledMma tiled_mma;
        auto full_accum = partition_fragment_C(tiled_mma, take<0, 2>(TileShape{}));
        // Compact 1-M-block accumulator (16 FP32 regs) keeps Q2 within 72 VRegs (7 CTAs/CU).
        auto accum = make_tensor<ElementAcc>(make_shape(size<0>(full_accum), Int<1>{}, size<2>(full_accum)));
        auto thr_mma = tiled_mma.get_thread_slice(thread_idx);
        using FragAType = decltype(make_fragment_like(thr_mma.partition_fragment_A(sA(_, _, 0))(_, Int<0>{}, Int<0>{})));
        Tensor tCrB = thr_mma.partition_fragment_B(sB(_, _, 0));

        auto smem_tiled_copy_B = make_tiled_copy_B(SmemCopyAtomB{}, tiled_mma);
        auto smem_thr_copy_B = smem_tiled_copy_B.get_thread_slice(warp_idx * 32);
        Tensor tCsB = smem_thr_copy_B.partition_S(make_mix_tensor_like(sB));
        Tensor tCrB_copy_view = smem_thr_copy_B.retile_D(tCrB);

        // SFA s2r setup
        Tensor sSFAUint16 = recast<uint16_t>(sSFA);
        Tensor sSFATrans = make_tensor(sSFAUint16.data(), sSFATransLayout{});
        SmemTiledCopySFA smem_tiled_copy_SFA;
        auto smem_thr_copy_SFA = smem_tiled_copy_SFA.get_slice(warp_m_idx * 32 + lane_idx);
        Tensor tCsSFA = smem_thr_copy_SFA.partition_S(sSFATrans);
        Tensor tCrSFA_stage = smem_thr_copy_SFA.partition_D(sSFATrans(_, _, 0));
        using SFARegType = decltype(make_fragment_like(tCrSFA_stage));
        SFARegType tCrSFA_copy_view;
        Tensor tCrSFA = recast<uint32_t>(tCrSFA_copy_view);

        // SFB s2r setup
        Tensor sSFBUint16 = recast<uint16_t>(sSFB);
        Tensor sSFBTrans = make_tensor(sSFBUint16.data(), sSFBTransLayout{});
        SmemTiledCopySFB smem_tiled_copy_SFB;
        auto smem_thr_copy_SFB = smem_tiled_copy_SFB.get_slice(warp_n_idx * 32 + lane_idx);
        Tensor tCsSFB = smem_thr_copy_SFB.partition_S(sSFBTrans);
        Tensor tCrSFB_stage = smem_thr_copy_SFB.partition_D(sSFBTrans(_, _, 0));
        using SFBRegType = decltype(make_fragment_like(tCrSFB_stage));
        SFBRegType tCrSFB_copy_view;
        Tensor tCrSFB = recast<uint32_t>(tCrSFB_copy_view);

        // Weights s2r setup (pre-packed once per wave entry into tc_w[])
        constexpr int elem_weights = WARP_N / 4;
        constexpr int kTcWeightWords = elem_weights / 2;  // 4 for 1Q/w, 8 for 2Q/w
        Tensor sW_copy = make_tensor(sW.data(), sWCopyLayout{});
        SmemTiledCopyWeights smem_tiled_copy_weights;
        auto smem_thr_copy_weights = smem_tiled_copy_weights.get_slice(warp_n_idx * 4 + lane_idx % 4);
        Tensor tCsW = smem_thr_copy_weights.partition_S(sW_copy);
        Tensor tCrW_copy_view = make_tensor_like(tCsW(_, _, _, 0));
        uint32_t tc_w[kTcWeightWords];

        // Metadata handles
        using SplitType = SML::KVSplit<kNumKVBlocksPerSplit>;
        using SplitHeaderType = SML::KVSplitHeader;
        const auto header = reinterpret_cast<const SML::MetadataHeader*>(params.metadata);
        const auto kv_splits = reinterpret_cast<const SplitType*>(
            params.metadata + sizeof(SML::MetadataHeader));
        const auto schedule_entries = reinterpret_cast<const SML::ScheduleEntry*>(
            kv_splits + header->num_kv_splits);

        cute::AiuDesc gather_desc;
        gather_desc.template init<ElementQK, false, SPARSE_BLOCK_KV, BLOCK_K>(
            nullptr, SPARSE_BLOCK_KV, BLOCK_K, StrideAB{});
        cute::AiuDesc contiguous_desc;
        if constexpr ((not kIsPaged) || (PAGE_KV >= BLOCK_M))
            contiguous_desc.template init<ElementQK, false, BLOCK_M, BLOCK_K>(
                nullptr, BLOCK_M, BLOCK_K, StrideAB{});
        constexpr int kStageBytes = BLOCK_M * BLOCK_K;
        constexpr int kGatherChunkBytes = SPARSE_BLOCK_KV * BLOCK_K;

        auto tQgQ = tBgB;
        auto tSFQgSFQ = tSFBgSFB;
        auto tWgW_base = tWgW;
        auto load_q_g2s = [&](const SML::ScheduleEntry& entry) {
            const uint32_t q_offset = entry.q_token_base * kNumHeads;
            gmem_tiled_copy_B.desc_.dim_h = entry.num_q_tokens * kNumHeads;
            gmem_tiled_copy_SFB.desc_.dim_w = entry.num_q_tokens * kNumHeads;
            gmem_tiled_copy_weight.desc_.dim_w = entry.num_q_tokens * kNumHeads;
            tBgB.data() = tQgQ.data() + q_offset * BLOCK_K;
            tSFBgSFB.data() = tSFQgSFQ.data() + q_offset;
            tWgW.data() = tWgW_base.data() + q_offset;
            copy_aiu(gmem_tiled_copy_B, tBgB(_, _, _, 0), tBsB(_, _, _, 0), warp_idx);
            copy_aiu<true>(gmem_tiled_copy_SFB, tSFBgSFB(_, _, _, 0), tSFBsSFB(_, _, _, 0), gmem_tiled_copy_weight,
                           tWgW(_, _, _, 0), tWsW(_, _, _, 0), warp_idx);
        };

        auto load_q_s2r = [&]() {
            copy(smem_tiled_copy_B, tCsB(_, _, _, 0), tCrB_copy_view);
            copy(smem_tiled_copy_SFB, tCsSFB(_, _, _, 0), tCrSFB_copy_view);
            copy(smem_tiled_copy_weights, tCsW(_, _, _, 0), tCrW_copy_view);
            alignas(4) ElementLogits weights_tmp[elem_weights];
            deep_gemm::load_weights_from_copy_view<ElementWeights, ElementLogits>(
                tCrW_copy_view, weights_tmp, elem_weights);
            SML::paged_q2::pack_bf16_weights_u32<kTcWeightWords>(weights_tmp, tc_w);
        };

        const auto resolve_kv_ptr = [&](const uint32_t physical) -> const ElementQK* {
            if constexpr (kIsPaged) {
                constexpr uint32_t kNumKVBlocksPerPage = PAGE_KV / SPARSE_BLOCK_KV;
                const uint32_t page_idx = physical / kNumKVBlocksPerPage;
                const uint32_t block_in_page = physical % kNumKVBlocksPerPage;
                const uint8_t* page = params.kv_cache +
                                      static_cast<uint64_t>(page_idx) * params.kv_page_stride_bytes;
                return reinterpret_cast<const ElementQK*>(page + block_in_page * (SPARSE_BLOCK_KV * BLOCK_K));
            } else {
                return params.ptr_k + static_cast<uint64_t>(physical) * BLOCK_K;
            }
        };

        constexpr int kNumGatherWarps = 8;
        constexpr int kBlocksPerGatherWarp = kNumKVBlocksPerSplit / kNumGatherWarps;
        static_assert(kNumKVBlocksPerSplit % kNumGatherWarps == 0);
        auto load_kv_gather = [&](uint32_t kv_split_idx, uint32_t kv_stage_idx,
                                  bool prefetched = false, uint32_t prefetched_physical = 0) {
            const auto& split = kv_splits[kv_split_idx];
            if (lane_idx == 0) {
                const uint32_t packed_nb = __ldg(&split.header.packed_num_kv_blocks);
                bool is_contiguous = false;
                if constexpr (not kIsPaged) {
                    is_contiguous = SplitHeaderType::is_contiguous(packed_nb);
                } else if constexpr (PAGE_KV >= BLOCK_M) {
                    is_contiguous = SplitHeaderType::is_contiguous(packed_nb) &&
                                    SplitHeaderType::get_num_kv_blocks(packed_nb) == kNumKVBlocksPerSplit;
                }
                if (is_contiguous) {
                    if (warp_idx == 0) {
                        const uint32_t physical = __ldg(&split.kv_block_infos[0].physical_kv_block_idx);
                        ContiguousAiuCopy::copy(smem_k_arr.data() + kv_stage_idx * kStageBytes,
                                               resolve_kv_ptr(physical),
                                               contiguous_desc, 0, 0, 0);
                    }
                } else {
                    CUTE_UNROLL
                    for (int j = 0; j < kBlocksPerGatherWarp; ++j) {
                        const int b = warp_idx * kBlocksPerGatherWarp + j;
                        const uint32_t physical = __ldg(&split.kv_block_infos[b].physical_kv_block_idx);
                        GatherAiuCopy::copy(
                            smem_k_arr.data() + kv_stage_idx * kStageBytes + b * kGatherChunkBytes,
                            resolve_kv_ptr(physical), gather_desc, 0, 0, 0);
                    }
                }
            }
            if constexpr (kVecSf) {
                constexpr uint32_t kNumSfVecs = BLOCK_M / 4;
                if (thread_idx >= 32 && thread_idx < 32 + kNumSfVecs) {
                    const uint32_t row = (thread_idx - 32) * 4;
                    const uint32_t physical = prefetched ? prefetched_physical : __ldg(
                        &split.kv_block_infos[row / SPARSE_BLOCK_KV].physical_kv_block_idx);
                    const uint4* src;
                    if constexpr (kIsPaged) {
                        constexpr uint32_t kBlocksPerPage = PAGE_KV / SPARSE_BLOCK_KV;
                        const uint8_t* page = params.kv_cache +
                            static_cast<uint64_t>(physical / kBlocksPerPage) * params.kv_page_stride_bytes;
                        src = reinterpret_cast<const uint4*>(
                            reinterpret_cast<const uint32_t*>(page + PAGE_KV * BLOCK_K) +
                            (physical % kBlocksPerPage) * SPARSE_BLOCK_KV + row % SPARSE_BLOCK_KV);
                    } else {
                        src = reinterpret_cast<const uint4*>(
                            params.k_sf + static_cast<uint64_t>(physical) + row % SPARSE_BLOCK_KV);
                    }
                    uint4* dst = reinterpret_cast<uint4*>(
                        smem_k_sf_arr.data() + SmemLayoutSFA{}(0, row, kv_stage_idx));
                    PPU_CP_ASYNC_CACHEALWAYS<uint4>::copy(*src, *dst);
                }
            } else {
                if (thread_idx >= 32 && thread_idx < 32 + BLOCK_M) {
                    const uint32_t row = thread_idx - 32;
                    const uint32_t physical = prefetched ? prefetched_physical : __ldg(
                        &split.kv_block_infos[row / SPARSE_BLOCK_KV].physical_kv_block_idx);
                    const uint32_t* src = params.k_sf + static_cast<uint64_t>(physical) + row % SPARSE_BLOCK_KV;
                    uint32_t* dst = smem_k_sf_arr.data() +
                                    SmemLayoutSFA{}(0, row, kv_stage_idx);
                    PPU_CP_ASYNC_CACHEALWAYS<uint32_t>::copy(*src, *dst);
                }
            }
        };

        // Epilogue geometry: each lane owns 1 unique KV row per 2-M-block pair (32 tokens/warp).
        const auto& warp_offset = warp_m_idx * WARP_M;
        const auto& v_0_offset = lane_idx / 4 + 0;
        const auto& v_1_offset = lane_idx / 4 + 8;
        const uint32_t r_mine = lane_idx & 1u;
        const uint32_t m_mine = (lane_idx >> 1) & 1u;
        const uint32_t row_mine_p0 = warp_offset + m_mine * InstM + (r_mine ? v_1_offset : v_0_offset);
        const uint32_t token_in_block = row_mine_p0 % SPARSE_BLOCK_KV;
        const uint32_t block_p0 = row_mine_p0 / SPARSE_BLOCK_KV;

        // Persistent wave loop
        const uint32_t num_waves = header->num_waves;
        for (uint32_t wave_idx = 0; wave_idx < num_waves; ++wave_idx) {
            const auto entry = schedule_entries[wave_idx * kNumSlots + blockIdx.x];
            if (entry.kv_split_begin == entry.kv_split_end)
                continue;

            const uint32_t num_splits = entry.kv_split_end - entry.kv_split_begin;
            load_q_g2s(entry);
            for (uint32_t pipe = 0; pipe < kNumKVStages - 1; ++pipe) {
                if (pipe < num_splits)
                    load_kv_gather(entry.kv_split_begin + pipe, pipe);
                cp_async_fence();
            }
            cp_async_wait<kNumKVStages - 2>();
            __syncthreads();
            const uint32_t eff_q_idx = warp_q_idx;
            load_q_s2r();

            constexpr uint32_t kSfThreads = kVecSf ? (BLOCK_M / 4) : BLOCK_M;
            constexpr uint32_t kSfRowScale = kVecSf ? 4u : 1u;
            uint32_t next_sf_physical = 0;
            {
                const uint32_t next = kNumKVStages - 1;
                if (next < num_splits && thread_idx >= 32 && thread_idx < 32 + kSfThreads)
                    next_sf_physical = __ldg(&kv_splits[entry.kv_split_begin + next]
                        .kv_block_infos[((thread_idx - 32) * kSfRowScale) / SPARSE_BLOCK_KV].physical_kv_block_idx);
            }

            const uint64_t output_row_offset = static_cast<uint64_t>(entry.q_token_base + eff_q_idx) * params.logits_stride;
            const bool lane_q_valid = eff_q_idx < entry.num_q_tokens;
            const uint32_t q_shift_bits = eff_q_idx * SML::kNumSparseSlotBits;
            ElementLogits* const q_row_ptr = params.logits + output_row_offset + token_in_block;
            uint32_t kv_stage_idx = 0;
            for (uint32_t split_in_entry = 0; split_in_entry < num_splits; ++split_in_entry) {
                const uint32_t kv_split_idx = entry.kv_split_begin + split_in_entry;
                const uint32_t q_slot_base = eff_q_idx == 0u
                    ? __ldg(&kv_splits[kv_split_idx].header.q0_slot_base)
                    : __ldg(&kv_splits[kv_split_idx].header.q1_slot_base);

                {
                    const uint32_t next = split_in_entry + kNumKVStages - 1;
                    if (next < num_splits)
                        load_kv_gather(entry.kv_split_begin + next,
                                       kv_stage_idx == 0 ? kNumKVStages - 1 : kv_stage_idx - 1,
                                       true, next_sf_physical);
                    cp_async_fence();
                }
                next_sf_physical = 0;
                {
                    const uint32_t next = split_in_entry + kNumKVStages;
                    if (next < num_splits && thread_idx >= 32 && thread_idx < 32 + kSfThreads)
                        next_sf_physical = __ldg(&kv_splits[entry.kv_split_begin + next]
                            .kv_block_infos[((thread_idx - 32) * kSfRowScale) / SPARSE_BLOCK_KV].physical_kv_block_idx);
                }
                constexpr int M_BLOCK = MmaIterM;
                constexpr int N_BLOCK = size<2>(accum);
                constexpr int K_BLOCK = size<2>(tCrB);
                constexpr int m_group = M_BLOCK / size<1>(tCrSFA);
                constexpr int n_group = N_BLOCK / size<1>(tCrSFB);

                deep_gemm::load_fp4_kv_scale_group<InstM / 2>(tCsSFA, tCrSFA, 0, kv_stage_idx);
                ElementLogits* const split_out_ptr = q_row_ptr + q_slot_base * SPARSE_BLOCK_KV;

                auto compute_mblock_cvt = [&](auto m_abs_ic, uint32_t (&cvt_buf)[8]) {
                    constexpr int m_abs = decltype(m_abs_ic)::value;
                    clear(accum);
                    for_each(make_int_sequence<K_BLOCK>{}, [&](auto k_block) {
                        FragAType frag_a;
                        DefaultOperandA::SmemCopyOp::copy(
                            cute::raw_pointer_cast(frag_a.data()), smem_k_arr.data(),
                            int(k_block) * 32, warp_offset + m_abs * InstM,
                            0, kv_stage_idx);
                        for_each(make_int_sequence<N_BLOCK>{}, [&](auto n_block) {
                            Tensor s = make_tensor<uint32_t>(Int<4>{});
                            MMA_Atom<MmaInst> mma_atom;
                            Tensor d = accum(_, Int<0>{}, n_block);
                            Tensor b = tCrB(_, n_block, k_block);
                            Tensor c = accum(_, Int<0>{}, n_block);
                            s[0] = tCrSFA(_, _, k_block)[m_abs / m_group];
                            s[1] = tCrSFB(_, _, k_block)[n_block / n_group];
                            s[2] = m_abs % m_group;
                            s[3] = n_block % n_group;
                            cute::mma_unpack(mma_atom, d, frag_a, b, c, s);
                        });
                    });
                    __ppu_sched_bound();
                    deep_gemm::cvt_accum_to_bf16x2_buf<8>(accum, 0, cvt_buf);
                };

                auto run_pair = [&](auto m_base, uint32_t slot_word) {
                    __ppu_bfloat162 p0, p1;
                    // Reuse a single cvt_buf[8] to keep Q2 within 72 VRegs (7 CTAs/CU = 273 CTAs, 1 wave).
                    uint32_t cvt_buf[8];
                    compute_mblock_cvt(Int<decltype(m_base)::value + 0>{}, cvt_buf);
                    __ppu_sched_bound();
                    p0 = SML::paged_q2::tc02_reduce_single_h32(cvt_buf, tc_w);
                    compute_mblock_cvt(Int<decltype(m_base)::value + 1>{}, cvt_buf);
                    __ppu_sched_bound();
                    p1 = SML::paged_q2::tc02_reduce_single_h32(cvt_buf, tc_w);
                    constexpr uint32_t kInvalidSlot = SML::kInvalidSparseSlot;
                    const uint32_t off = (slot_word >> q_shift_bits) & kInvalidSlot;
                    if (off != kInvalidSlot) {
                        const __ppu_bfloat162 packed = m_mine ? p1 : p0;
                        split_out_ptr[off * SPARSE_BLOCK_KV] =
                            r_mine ? __high2bfloat16(packed) : __low2bfloat16(packed);
                    }
                };

                if (lane_q_valid) {
                    const uint32_t slot_offsets_p0 = __ldg(
                        &kv_splits[kv_split_idx].kv_block_infos[block_p0].packed_slot_offsets);
                    run_pair(Int<0>{}, slot_offsets_p0);
                }
                cp_async_wait<kNumKVStages - 2>();
                __syncthreads();
                kv_stage_idx = kv_stage_idx + 1 == kNumKVStages ? 0 : kv_stage_idx + 1;
            }

            cp_async_wait<0>();
            __syncthreads();
        }
    }
};

} // namespace cutlass::gemm::kernel
