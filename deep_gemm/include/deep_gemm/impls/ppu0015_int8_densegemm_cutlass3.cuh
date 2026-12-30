#pragma once
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wunknown-attributes"

/// \file int8_densegemm_cutlass3.cuh
/// \brief Standalone INT8 DenseGemm kernel — SHAPE_N/SHAPE_K are runtime arguments.
/// Extracted from int8_gemm_cutlass3.cuh, removing MoeDynamicTile, GroupedMasked,
/// and all non-DenseGemm paths.

// Self-contained INT8 DenseGemm header: the MainloopPPUAiuA8W8 dispatch policy
// and its CollectiveMma specialization are copied verbatim below (from
// int8_gemm_cutlass3.cuh) so this header no longer depends on the group-GEMM
// header. The direct underlying includes below mirror int8_gemm_cutlass3.cuh.
#include <cutlass/cutlass.h>
#include <deep_gemm/impls/b64_aiu.cuh>
#include <cutlass/arch/arch.h>
#include <cutlass/arch/mma.h>
#include <cutlass/gemm/dispatch_policy.hpp>

#include <cute/algorithm/functional.hpp>
#include <cute/atom/mma_atom.hpp>
#include <cute/algorithm/gemm.hpp>
#include <cute/tensor_predicate.hpp>
#include <cute/numeric/arithmetic_tuple.hpp>

#include <cutlass/gemm/collective/collective_mma.hpp>
#include <cutlass/detail/layout.hpp>

#include <cute/ppu_util.hpp>

#include <hggc_bf16.h>
#include <ppu_include.hpp>
#include <deep_gemm/common/api_builtin.cuh>
#include <deep_gemm/common/utils_cutlass3.cuh>
#include <deep_gemm/common/types.cuh>
#include <deep_gemm/common/batch_gemm_args.cuh>
#include <deep_gemm/common/math.cuh>
#include <deep_gemm/epilogue/warp_on_k_reduction.cuh>

#include <deep_gemm/scheduler/densegemm_scheduler_cutlass3.cuh>
#include <type_traits>

using namespace cute;

////////////////////////////////////////////////////////////////////////////////
// MainloopPPUAiuA8W8 dispatch policy + CollectiveMma specialization
// Group GEMM keeps its own specialization in int8_gemm_cutlass3.cuh.
////////////////////////////////////////////////////////////////////////////////

namespace cutlass::gemm {

// Ordinary dense tiles have no cross-tile state. A dispatch policy can
// specialize the drain schedule without changing the load/MMA primitives.
struct DensePipeline {
  template<int Rows>
  struct Tile {
    static constexpr bool WeightFirst = false, Drain = false, DirectLoad = false;
    static constexpr bool ReuseBarrier = false, FixedEntry = false;
    static constexpr int FixedK = 0;
    static constexpr int InitialStages = 2;
    CUTLASS_DEVICE static bool first_refill(int) { return true; }
    CUTLASS_DEVICE static bool filled(int) { return false; }
    static constexpr bool PeelK = false, UnrollK = false, RefillAfterScale = false;
  };
};

template<int Stages_, typename Schedule_ = KernelAiuMultistage, bool DenseS2Opt_ = false,
         class Pipeline_ = DensePipeline>
struct MainloopPPUAiuA8W8 {
  constexpr static int Stages = Stages_;
  using ArchTag = arch::PPU0015;
  using Schedule = Schedule_;
  using ClusterShape = Shape<_1,_1,_1>;
  static constexpr bool DenseS2Opt = DenseS2Opt_;
};

} // namespace cutlass::gemm

namespace cutlass::gemm::collective {

struct NoDenseNextTilePrefetch {
  CUTLASS_DEVICE void operator()(int = -1) const {}
};

/////////////////////////////////////////////////////////////////////////////////////////////////

template <
  typename Arch_,
  int Stages,
  class KernelSchedule,
  bool DenseS2Opt,
  class Pipeline_,
  class TileShape_,
  class ElementA_,
  class StrideA_,
  class ElementB_,
  class StrideB_,
  class TiledMma_,
  class GmemTiledCopyA_,
  class SmemLayoutAtomA_,
  class SmemCopyAtomA_,
  class TransformA_,
  class GmemTiledCopyB_,
  class SmemLayoutAtomB_,
  class SmemCopyAtomB_,
  class TransformB_>
struct CollectiveMma<
    Arch_,
    MainloopPPUAiuA8W8<Stages, KernelSchedule, DenseS2Opt, Pipeline_>,
    TileShape_,
    ElementA_,
    StrideA_,
    ElementB_,
    StrideB_,
    TiledMma_,
    GmemTiledCopyA_,
    SmemLayoutAtomA_,
    SmemCopyAtomA_,
    TransformA_,
    GmemTiledCopyB_,
    SmemLayoutAtomB_,
    SmemCopyAtomB_,
    TransformB_> {
  //
  // Type Aliases
  //
  using DispatchPolicy = MainloopPPUAiuA8W8<Stages, KernelSchedule, DenseS2Opt, Pipeline_>;
  using TileShape = TileShape_;
  using ElementA = ElementA_;
  using StrideA = StrideA_;
  using ElementB = ElementB_;
  using StrideB = StrideB_;
  using TiledMma = TiledMma_;
  using ElementAccumulator = typename TiledMma::ValTypeC;
  using GmemTiledCopyA = GmemTiledCopyA_;
  using GmemTiledCopyB = GmemTiledCopyB_;
  using SmemLayoutAtomA = SmemLayoutAtomA_;
  using SmemLayoutAtomB = SmemLayoutAtomB_;
  using SmemCopyAtomA = SmemCopyAtomA_;
  using SmemCopyAtomB = SmemCopyAtomB_;
  using TransformA = TransformA_;
  using TransformB = TransformB_;
  using ArchTag = typename DispatchPolicy::ArchTag;

  using ElementScale = float;

  static_assert(rank(SmemLayoutAtomA{}) == 2, "SmemLayoutAtom must be rank 2 (M/N, K)");
  static_assert((size<0>(TileShape{}) % size<0>(SmemLayoutAtomA{})) == 0, "SmemLayoutAtom must evenly divide tile shape.");
  static_assert((size<2>(TileShape{}) % size<1>(SmemLayoutAtomA{})) == 0, "SmemLayoutAtom must evenly divide tile shape.");

  static_assert(rank(SmemLayoutAtomB{}) == 2, "SmemLayoutAtom must be rank 2 (M/N, K)");
  static_assert((size<1>(TileShape{}) % size<0>(SmemLayoutAtomB{})) == 0, "SmemLayoutAtom must evenly divide tile shape.");
  static_assert((size<2>(TileShape{}) % size<1>(SmemLayoutAtomB{})) == 0, "SmemLayoutAtom must evenly divide tile shape.");

  using SmemLayoutA = decltype(tile_to_shape(
      SmemLayoutAtomA{},
      make_shape(shape<0>(TileShape{}), shape<2>(TileShape{}), Int<DispatchPolicy::Stages>{})));
  using SmemLayoutB = decltype(tile_to_shape(
      SmemLayoutAtomB{},
      make_shape(shape<1>(TileShape{}), shape<2>(TileShape{}), Int<DispatchPolicy::Stages>{})));

  // tile256x256 && !NT trans, use sigle warp to issue AIU LOAD
  static constexpr int WARP_NUM = cute::size(TiledMma{}) / 32;
  static constexpr bool SplitAIU = (size<0>(TileShape{}) != 256 || size<1>(TileShape{}) != 256
              || (is_same_v<StrideA, cutlass::detail::TagToStrideA_t<layout::ColumnMajor>>
                  && is_same_v<StrideB, cutlass::detail::TagToStrideB_t<layout::RowMajor>>)) &&
              WARP_NUM >= 2;

  constexpr static uint32_t CTA_M = shape<0>(TileShape{});
  constexpr static uint32_t CTA_N = shape<1>(TileShape{});
  constexpr static uint32_t CTA_K = shape<2>(TileShape{});

  // AIU N-consolidation: merge K-direction AIU loads into one instruction
  static constexpr int AIU_CUBE_W = 128;           // 128 int8 elements = 128 bytes per AIU slab
  static constexpr int AIU_CUBE_N = CTA_K / AIU_CUBE_W;  // Number of K-slabs to consolidate

  // b32x4 is not avaliable for nopad interface, as the scale is not 16 byte alinged
  // maybe b32x4 has better perf for the other interface
  using ScaleCopyAtomWidth = cute::uint32_t;
  static constexpr uint32_t MaxThreadsPerBlock = CUTE_STATIC_V(size(TiledMma{}));
  constexpr static uint32_t ScaleGranularity = sizeof(ScaleCopyAtomWidth) / sizeof(float);
  static constexpr int ScaleMsPerThread = cute::ceil_div(size<0>(TileShape{}), Int<MaxThreadsPerBlock * ScaleGranularity>{});
  static constexpr int ScaleNsPerThread = cute::ceil_div(size<1>(TileShape{}), Int<MaxThreadsPerBlock * ScaleGranularity>{});

  static constexpr int MmaTileM = TiledMma().template tile_size_mnk<0>();
  static constexpr int MmaTileN = TiledMma().template tile_size_mnk<1>();

  // ScaleA
  using GmemTiledCopyScaleA = decltype(
    make_tiled_copy(Copy_Atom<PPU_CP_ASYNC_CACHEREADONLY<ScaleCopyAtomWidth>, ElementScale>{},
                    Layout<Shape <Int<CTA_M / ScaleMsPerThread>, _1>>{},
                    Layout<Shape <Int<ScaleMsPerThread>,_1>>{}));

  // ScaleB
  using GmemTiledCopyScaleB = decltype(
    make_tiled_copy(Copy_Atom<PPU_CP_ASYNC_CACHEREADONLY<ScaleCopyAtomWidth>, ElementScale>{},
                    Layout<Shape <Int<CTA_N / ScaleNsPerThread>, _1>>{},
                    Layout<Shape <Int<ScaleNsPerThread>,_1>>{}));

  using SmemLayoutAtomScale = Layout<Shape<Int<ScaleGranularity>, _1>>;
  using SmemLayoutScaleA = decltype(tile_to_shape(
      SmemLayoutAtomScale{},
      make_shape(Int<CTA_M>{}, Int<1>{}, Int<1>{})));   // assert CTA_SCALE_K = 1, gs >= cta_k
  using SmemLayoutScaleB = decltype(tile_to_shape(
      SmemLayoutAtomScale{},
      make_shape(Int<CTA_N>{}, Int<1>{}, Int<1>{})));   // assert CTA_SCALE_K = 1, gs >= cta_k

  using StrideScale = cute::Stride<_1, int64_t, int64_t>;

  static_assert(DispatchPolicy::Stages >= 2, "CpAsync mainloop must have at least 2 stages in the pipeline.");

  struct SharedStorage {
#ifdef DG_B64_QB
    // Keep B at the same address for M256 and M128. The previous full
    // tile's activation slots 2/3 are still live when the tail is issued.
    static_assert(DispatchPolicy::Stages == 4 && CTA_K == 128 && CTA_N == 256);
    cute::array_aligned<ElementA, 4 * 256 * 128> smem_a;
#else
    cute::array_aligned<ElementA, cute::cosize_v<SmemLayoutA>> smem_a;
#endif
    cute::array_aligned<ElementB, cute::cosize_v<SmemLayoutB>> smem_b;
  };

  // Host side kernel arguments
  struct Arguments {
    ElementA const* ptr_A;
    StrideA dA;
    ElementB const* ptr_B;
    StrideB dB;
    ElementScale const* ptr_scale_A;
    ElementScale const* ptr_scale_B;
  };

  // Device side kernel params
  using Params = Arguments;

  // Copy descriptors are initialized on device rather than passed through Params.
  // put gmem_tiled_copy here and copy desc in kernel to simplify rtc usage
  GmemTiledCopyA gmem_tiled_copy_A;
  GmemTiledCopyB gmem_tiled_copy_B;

  GmemTiledCopyScaleA gmem_tiled_copy_scaleA;
  GmemTiledCopyScaleB gmem_tiled_copy_scaleB;
  //
  // Methods
  //

  template <class ProblemShape>
  CUTLASS_DEVICE
  CollectiveMma(Params params, ProblemShape problem_shape_MNK) {
    static constexpr bool TransA = is_static<decltype(get<1>(params.dA))>::value ? false : true;
    static constexpr bool TransB = is_static<decltype(get<1>(params.dB))>::value ? false : true;

    auto M = get<0>(problem_shape_MNK);
    auto N = get<1>(problem_shape_MNK);
    auto K = get<2>(problem_shape_MNK);

    using TilerA = typename GmemTiledCopyA::Tiler_MN;
    using TilerB = typename GmemTiledCopyB::Tiler_MN;

    gmem_tiled_copy_A.desc_.template init<ElementA, TransA, get<0>(TilerA{}), get<1>(TilerA{})>(nullptr, M, K, params.dA);
    gmem_tiled_copy_B.desc_.template init<ElementB, TransB, get<0>(TilerB{}), get<1>(TilerB{})>(nullptr, N, K, params.dB);

    gmem_tiled_copy_scaleA = make_tiled_copy(Copy_Atom<PPU_CP_ASYNC_CACHEREADONLY<ScaleCopyAtomWidth>, ElementScale>{},
                    Layout<Shape <Int<CTA_M / ScaleMsPerThread>, _1>>{},
                    Layout<Shape < Int<ScaleMsPerThread>,_1>>{});

    gmem_tiled_copy_scaleB = make_tiled_copy(Copy_Atom<PPU_CP_ASYNC_CACHEREADONLY<ScaleCopyAtomWidth>, ElementScale>{},
                    Layout<Shape <Int<CTA_N / ScaleNsPerThread>, _1>>{},
                    Layout<Shape < Int<ScaleNsPerThread>,_1>>{});
  };

  template <class ProblemShape_MNKL, class BlockCoord_MNKL>
  CUTLASS_DEVICE auto
  load_init(ProblemShape_MNKL const& problem_shape_MNKL, BlockCoord_MNKL const& blk_coord_mnkl, Params const& params,
            int M, int offset_m, int64_t offset_b, ElementA const* ptr_A, ElementB const* ptr_B) {
    auto [_M,N,K,L] = problem_shape_MNKL;
    auto [m_coord, n_coord, _, l_coord] = blk_coord_mnkl;
    // load init A
    Tensor mA_mkl = make_tensor(make_gmem_ptr(ptr_A), make_shape(M,K,L), params.dA);   // (m,k,l)
    Tensor mA_mk = make_mix_tensor_like(mA_mkl(_,_,l_coord));                                 // (m,k)
    Tensor gA = local_tile(mA_mk, TileShape{}, take<0,3>(blk_coord_mnkl), Step<_1, X,_1>{});  // (BLK_M,BLK_K,k)

    // load init B
    Tensor mB_nkl = make_tensor(make_gmem_ptr(ptr_B), make_shape(N,K,L), params.dB);   //(n,k,l)
    Tensor mB_nk = make_mix_tensor_like(mB_nkl(_,_,l_coord));                                 // (n,k)
    Tensor gB = local_tile(mB_nk, TileShape{}, take<0,3>(blk_coord_mnkl), Step< X,_1,_1>{});  // (BLK_N,BLK_K,k)

    // // load init scale A/B
    Tensor mSFA_mk = make_tensor(make_gmem_ptr(params.ptr_scale_A + offset_m), make_shape(M,1));      // (n,scale_k,l)
    auto sfa_shape = make_shape(Int<CTA_M>{}, Int<1>{});
    Tensor gSFA = local_tile(mSFA_mk, sfa_shape, make_coord(m_coord, _));    // (BLK_N, 1, scale_k)
    Tensor iSFA_mk = make_identity_tensor(sfa_shape);
    Tensor cSFA = local_tile(iSFA_mk, sfa_shape, make_coord(m_coord, _));

    Tensor mSFB_nk = make_tensor(make_gmem_ptr(params.ptr_scale_B + offset_b / K), make_shape(N,1));           // (n,scale_k,l)
    auto sfb_shape = make_shape(Int<CTA_N>{}, Int<1>{});
    Tensor gSFB = local_tile(mSFB_nk, sfb_shape, make_coord(n_coord, _));    // (BLK_N, 1, scale_k)
    Tensor iSFB_nk = make_identity_tensor(sfb_shape);
    Tensor cSFB = local_tile(iSFB_nk, sfb_shape, make_coord(n_coord, _));

    // if (thread0()) {
    //   int expert_id = offset_b / K / N;
    //   printf("M = %d, m_coord = %d, n_coord = %d, l_coord = %d, offset_m = %d, expert_id = %d, ptr_A = %p, ptr_B = %p, scale_a = %p, scale_b = %p\n",
    //           M, m_coord, n_coord, l_coord, offset_m, expert_id, ptr_A, ptr_B, params.ptr_scale_A + offset_m, params.ptr_scale_B + expert_id * N);
    // }

    return cute::make_tuple(gA, gB, cute::make_tuple(gSFA, cSFA), cute::make_tuple(gSFB, cSFB));
  }

  template <class ProblemShape>
  static constexpr Params
  to_underlying_arguments(ProblemShape const& _, Arguments const& args, void* workspace) {
    (void) workspace;
    return args;
  }

  template <class ProblemShape>
  static size_t
  get_workspace_size(ProblemShape const& problem_shape, Arguments const& args) {
    return 0;
  }

  template <class ProblemShape>
  static cutlass::Status
  initialize_workspace(ProblemShape const& problem_shape, Arguments const& args, void* workspace, hggcStream_t stream, HostAdapter* host_adapter = nullptr) {
    return cutlass::Status::kSuccess;
  }

  using Pipeline = typename Pipeline_::template Tile<CTA_M>;

  // The B64 Q-B JIT unit contains only K1280 FP8 full and half-M tiles.
  template <class A, class AG, class AS, class B, class BG, class BS>
  static CUTLASS_DEVICE void load_pair(A const& a, AG const& ag, AS as,
                                      B const& b, BG const& bg, BS bs, int warp) {
#ifdef DG_B64_QB
    static_assert((CTA_M == 128 || CTA_M == 256) && CTA_K == 128 && sizeof(ElementB) == 1);
    if (warp == 0)
      copy(a, ag, as);
    // Split the two issue streams on the short terminal tile.
    if (warp == (CTA_M == 128 ? 1 : 0)) {
      const auto coord = bg.data().coord_;
      deep_gemm::b64_load_strip<CTA_N, 1280, true>(
          cute::raw_pointer_cast(bs.data()), bg.data().ptr_.get(),
          int(get<0>(coord)), int(get<1>(coord)), 32768);
    }
#else
    copy_aiu<SplitAIU>(a, ag, static_cast<AS&&>(as), b, bg, static_cast<BS&&>(bs), warp);
#endif
  }

  template<class... Ts>
  CUTLASS_DEVICE void prefetch_initial_stages(cute::tuple<Ts...> const& inputs,
                                            int thread_idx, char* smem_buf, int stage = -1) {
    using namespace cute;
    SharedStorage& storage = *reinterpret_cast<SharedStorage*>(smem_buf);
    Tensor sA = make_tensor(make_smem_ptr(storage.smem_a.data()), SmemLayoutA{});
    Tensor sB = make_tensor(make_smem_ptr(storage.smem_b.data()), SmemLayoutB{});
    Tensor gA = get<0>(inputs);
    Tensor gB = get<1>(inputs);
    auto a = gmem_tiled_copy_A.get_slice(thread_idx);
    auto b = gmem_tiled_copy_B.get_slice(thread_idx);
    auto ag = a.partition_S(gA);
    auto as = a.partition_D(sA);
    auto bg = b.partition_S(gB);
    auto bs = b.partition_D(sB);
    auto iter = make_coord_iterator(shape<2>(gA));
    int count = size<2>(gA);
    int warp_idx = Pipeline::ReuseBarrier ? thread_idx / 32 : canonical_warp_idx_sync();
    CUTLASS_PRAGMA_UNROLL
    for (int pipe = 0; pipe < Pipeline::InitialStages; ++pipe) {
      if (count > 0 && (stage < 0 || pipe == stage)) {
        copy_aiu<SplitAIU>(gmem_tiled_copy_A, ag(_,_,_,*iter), as(_,_,_,pipe),
                           gmem_tiled_copy_B, bg(_,_,_,*iter), bs(_,_,_,pipe), warp_idx);
      }
      // A single stage issued in the K loop uses that iteration's fence.
      if (stage < 0) cp_async_fence();
      --count; ++iter;
    }
  }

  /// Perform a collective-scoped matrix multiply-accumulate
  template <
    class... Ts,
    class FrgTensorD,
    class FrgTensorC,
    class KTileIterator,
    class ResidueMNK,
    class PrefetchCallback = NoDenseNextTilePrefetch
  >
  CUTLASS_DEVICE void
  operator() (
      FrgTensorD &accum,
      cute::tuple<Ts...> const& load_inputs,
      FrgTensorC const &src_accum,
      KTileIterator k_tile_iter, int k_tile_count,
      ResidueMNK residue_mnk,
      int thread_idx,
      char *smem_buf, bool initialized = false,
      PrefetchCallback const& prefetch_callback = {}) {
    using namespace cute;

    static_assert(is_rmem<FrgTensorD>::value, "D tensor must be rmem resident.");
    static_assert(is_rmem<FrgTensorC>::value, "C tensor must be rmem resident.");
    static_assert(rank(SmemLayoutA{}) == 3,
      "MainloopPPUCpAsync must have a pipeline mode in the smem layout.");
    static_assert(rank(SmemLayoutB{}) == 3,
      "MainloopPPUCpAsync must have a pipeline mode in the smem layout.");

    int warp_idx = canonical_warp_idx_sync();

    Tensor gA = get<0>(load_inputs);
    Tensor gB = get<1>(load_inputs);

    // Construct shared memory tiles
    SharedStorage& storage = *reinterpret_cast<SharedStorage*>(smem_buf);
    Tensor sA = make_tensor(make_smem_ptr(storage.smem_a.data()), SmemLayoutA{}); // (BLK_M,BLK_K,PIPE)
    Tensor sB = make_tensor(make_smem_ptr(storage.smem_b.data()), SmemLayoutB{}); // (BLK_N,BLK_K,PIPE)

    // if (thread0()) {
    //   printf("smem total size = %d, smem_a = %d, smem_b = %d, smem_scale_a = %d, smem_scale_b = %d\n",
    //     sizeof(storage), sizeof(storage.smem_a), sizeof(storage.smem_b), sizeof(storage.smem_scale_a), sizeof(storage.smem_scale_b));
    // }

    CUTE_STATIC_ASSERT_V(size<0>(gA) == size<0>(sA));                          // BLK_M
    CUTE_STATIC_ASSERT_V(size<1>(gA) == size<1>(sA));                          // BLK_K
    CUTE_STATIC_ASSERT_V(size<0>(gB) == size<0>(sB));                          // BLK_N
    CUTE_STATIC_ASSERT_V(size<1>(gB) == size<1>(sB));                          // BLK_K
    CUTE_STATIC_ASSERT_V(size<1>(sA) == size<1>(sB));                          // BLK_K
    CUTE_STATIC_ASSERT_V(Int<DispatchPolicy::Stages>{} == size<2>(sA));        // PIPE
    CUTE_STATIC_ASSERT_V(Int<DispatchPolicy::Stages>{} == size<2>(sB));        // PIPE

    // Partition the copying of A and B tiles across the threads
    auto gmem_thr_copy_A = gmem_tiled_copy_A.get_slice(thread_idx);
    auto gmem_thr_copy_B = gmem_tiled_copy_B.get_slice(thread_idx);

    Tensor tAgA = gmem_thr_copy_A.partition_S(gA);                             // (ACPY,ACPY_M,ACPY_K,k)
    Tensor tAsA = gmem_thr_copy_A.partition_D(sA);                             // (ACPY,ACPY_M,ACPY_K,PIPE)
    Tensor tBgB = gmem_thr_copy_B.partition_S(gB);                             // (BCPY,BCPY_N,BCPY_K,k)
    Tensor tBsB = gmem_thr_copy_B.partition_D(sB);                             // (BCPY,BCPY_N,BCPY_K,PIPE)

    Tensor gSFA = get<2, 0>(load_inputs);
    Tensor gSFB = get<3, 0>(load_inputs);
    Tensor cSFA = get<2, 1>(load_inputs);
    Tensor cSFB = get<3, 1>(load_inputs);

    // Keep the runtime count on masked tiles where it benchmarks faster.
    if constexpr (Pipeline::FixedK) k_tile_count = Pipeline::FixedK / CTA_K;
    int last_stage = k_tile_count % DispatchPolicy::Stages;
    ElementScale * scale_a_smem_ptr = reinterpret_cast<ElementScale*>(tAsA(_,_,_,last_stage).data().get());
    ElementScale * scale_b_smem_ptr = reinterpret_cast<ElementScale*>(tBsB(_,_,_,last_stage).data().get());
    Tensor sSA = make_tensor(make_smem_ptr(scale_a_smem_ptr), SmemLayoutScaleA{});
    Tensor sSB = make_tensor(make_smem_ptr(scale_b_smem_ptr), SmemLayoutScaleB{});

    auto gmem_thr_copy_scaleA = gmem_tiled_copy_scaleA.get_slice(thread_idx);
    auto gmem_thr_copy_scaleB = gmem_tiled_copy_scaleB.get_slice(thread_idx);

    Tensor tSgSA = gmem_thr_copy_scaleA.partition_S(gSFA);
    Tensor tSsSA = gmem_thr_copy_scaleA.partition_D(sSA);
    Tensor tSFAcSFA = gmem_thr_copy_scaleA.partition_S(cSFA);

    Tensor tSgSB = gmem_thr_copy_scaleB.partition_S(gSFB);
    Tensor tSsSB = gmem_thr_copy_scaleB.partition_D(sSB);
    Tensor tSFBcSFB = gmem_thr_copy_scaleB.partition_S(cSFB);

    Tensor tSpSA = make_tensor<bool>(shape(tSsSA));
    Tensor tSpSB = make_tensor<bool>(shape(tSsSB));
    for (int i = 0; i < size(tSpSA); ++i) {
      tSpSA(i) = get<0>(tSFAcSFA(i)) < get<0>(residue_mnk);
    }
    for (int i = 0; i < size(tSpSB); ++i) {
      tSpSB(i) = get<0>(tSFBcSFB(i)) < get<1>(residue_mnk);
    }
    bool scaleCopySendDone = false;

    // Start async loads for all pipes not already prefetched (pipes 0/1)
    CUTLASS_PRAGMA_UNROLL
    for (int k_pipe = 0; k_pipe < DispatchPolicy::Stages; ++k_pipe) {
#ifdef DG_B64_QB
      if (k_pipe >= 2) {
#else
      if (!initialized || k_pipe >= 2) {
#endif
        // Preserve the commit order even for stages filled by the previous tile.
        if (k_tile_count > 0 && !(initialized && Pipeline::filled(k_pipe))) {
          load_pair(
            gmem_tiled_copy_A, tAgA(_,_,_,*k_tile_iter), tAsA(_,_,_,k_pipe),
            gmem_tiled_copy_B, tBgB(_,_,_,*k_tile_iter), tBsB(_,_,_,k_pipe),
            warp_idx
          );
        }
        cp_async_fence();
      }
      --k_tile_count;
      ++k_tile_iter;
    }

    //
    // MMA Atom partitioning
    //

    // Tile MMA compute thread partitions and allocate accumulators
    TiledMma tiled_mma;
    auto thr_mma = tiled_mma.get_thread_slice(thread_idx);
    Tensor tCrA = thr_mma.partition_fragment_A(sA(_,_,0));                     // (MMA,MMA_M,MMA_K)
    Tensor tCrB = thr_mma.partition_fragment_B(sB(_,_,0));                     // (MMA,MMA_N,MMA_K)


    CUTE_STATIC_ASSERT_V(size<1>(tCrA) == size<1>(accum));                     // MMA_M
    CUTE_STATIC_ASSERT_V(size<1>(tCrA) == size<1>(src_accum));                 // MMA_M
    CUTE_STATIC_ASSERT_V(size<1>(tCrB) == size<2>(accum));                     // MMA_N
    CUTE_STATIC_ASSERT_V(size<1>(tCrB) == size<2>(src_accum));                 // MMA_N
    CUTE_STATIC_ASSERT_V(size<2>(tCrA) == size<2>(tCrB));                      // MMA_K

    //
    // Copy Atom retiling
    //

    auto smem_tiled_copy_A = make_tiled_copy_A(SmemCopyAtomA{}, tiled_mma);
    auto smem_thr_copy_A   = smem_tiled_copy_A.get_thread_slice(warp_idx * 32);
    Tensor tCsA            = smem_thr_copy_A.partition_S(make_mix_tensor_like(sA));                  // (CPY,CPY_M,CPY_K,PIPE)
    Tensor tCrA_copy_view  = smem_thr_copy_A.retile_D(tCrA);                   // (CPY,CPY_M,CPY_K)
    CUTE_STATIC_ASSERT_V(size<1>(tCsA) == size<1>(tCrA_copy_view));            // CPY_M
    CUTE_STATIC_ASSERT_V(size<2>(tCsA) == size<2>(tCrA_copy_view));            // CPY_K

    auto smem_tiled_copy_B = make_tiled_copy_B(SmemCopyAtomB{}, tiled_mma);
    auto smem_thr_copy_B   = smem_tiled_copy_B.get_thread_slice(warp_idx * 32);
    Tensor tCsB            = smem_thr_copy_B.partition_S(make_mix_tensor_like(sB));                  // (CPY,CPY_N,CPY_K,PIPE)
    Tensor tCrB_copy_view  = smem_thr_copy_B.retile_D(tCrB);                   // (CPY,CPY_N,CPY_K)
    CUTE_STATIC_ASSERT_V(size<1>(tCsB) == size<1>(tCrB_copy_view));            // CPY_N
    CUTE_STATIC_ASSERT_V(size<2>(tCsB) == size<2>(tCrB_copy_view));            // CPY_K

    Tensor mma_acc = make_fragment_like<ElementAccumulator>(accum);
    clear(mma_acc);

    // scale A/B
    using SmemCopyLayoutScaleB = decltype(tile_to_shape(Layout<Shape<_1, Int<ScaleNsPerThread>>>{},
            make_shape(Int<1>{}, Int<CTA_N>{}, Int<DispatchPolicy::Stages>{})));
    Tensor sSB_copy = make_tensor(sSB.data(), SmemCopyLayoutScaleB{});
    Tensor tCrSA = make_fragment_like<ElementScale>(thr_mma.partition_fragment_C(sSA(_,_,Int<0>{})));
    Tensor tCrSB = make_fragment_like<ElementScale>(thr_mma.partition_fragment_C(sSB_copy(_,_,Int<0>{})));

    using SmemCopyAtomScale = Copy_Atom<cute::AutoVectorizingCopyWithAssumedAlignment<cutlass::sizeof_bits<ElementScale>::value>, ElementScale>;
    auto smem_tiled_copy_ScaleA   = make_tiled_copy_C(SmemCopyAtomScale{}, tiled_mma);
    // When WarpOnK > 1, K>0 warps must read the same scale factor positions as K=0 warps
    // because scale factors only have MN dimensions (no K dimension).
    // The tiled_copy_C thread layout includes WarpOnK, causing K>0 threads to map to
    // out-of-range SMEM positions. Remap thread_idx to strip the K-warp contribution.
    constexpr int kThreadsPerMN_scale = CUTE_STATIC_V(size(TiledMma{})) / CUTE_STATIC_V(size<3>(typename TiledMma::ThrLayoutVMNK{}));
    int thread_idx_for_scale = thread_idx % kThreadsPerMN_scale;
    auto smem_thr_copy_ScaleA     = smem_tiled_copy_ScaleA.get_thread_slice(thread_idx_for_scale);
    Tensor tCsSA                  = smem_thr_copy_ScaleA.partition_S(sSA);
    Tensor tCrSA_copy_view        = smem_thr_copy_ScaleA.retile_D(tCrSA);

    auto smem_tiled_copy_ScaleB   = make_tiled_copy_C(SmemCopyAtomScale{}, tiled_mma);
    auto smem_thr_copy_ScaleB     = smem_tiled_copy_ScaleB.get_thread_slice(thread_idx_for_scale);
    Tensor tCsSB                  = smem_thr_copy_ScaleB.partition_S(sSB_copy);
    Tensor tCrSB_copy_view        = smem_thr_copy_ScaleB.retile_D(tCrSB);

    //
    // PIPELINED MAIN LOOP
    //

    // Current pipe index in smem to read from
    int smem_pipe_read  = 0;
    // Current pipe index in smem to write to
    int smem_pipe_write = 0;

    Tensor tCsA_p = tCsA(_,_,_,smem_pipe_read);
    Tensor tCsB_p = tCsB(_,_,_,smem_pipe_read);
    Tensor tCsSA_p = tCsSA(_,_,_,smem_pipe_read);
    Tensor tCsSB_p = tCsSB(_,_,_,smem_pipe_read);

    // Size of the register pipeline
    auto K_BLOCK_MAX = size<2>(tCrA_copy_view);
    auto K_ATOM_PER_COPY = size<2>(tCrA) / size<2>(tCrA_copy_view);

    // PREFETCH register pipeline
    if (K_BLOCK_MAX > 1) {
      // For steady-state prefill, the preceding tile already waited for stage 0.
#if defined(DG_B64_QB)
      if (!initialized) {
#else
      if (!Pipeline::ReuseBarrier || !initialized) {
#endif
        cp_async_wait<DispatchPolicy::Stages-1>();
        __syncthreads();
      }

      // Prefetch the first rmem from the first k-tile
      if constexpr (Pipeline::WeightFirst) {
        copy(smem_tiled_copy_B, tCsB_p(_,_,Int<0>{}), tCrB_copy_view(_,_,Int<0>{}));
        copy(smem_tiled_copy_A, tCsA_p(_,_,Int<0>{}), tCrA_copy_view(_,_,Int<0>{}));
      } else {
        copy(smem_tiled_copy_A, tCsA_p(_,_,Int<0>{}), tCrA_copy_view(_,_,Int<0>{}));
        copy(smem_tiled_copy_B, tCsB_p(_,_,Int<0>{}), tCrB_copy_view(_,_,Int<0>{}));
      }
    }

    auto process_kblock_iterations = [&](int k_block) {
      if (k_block == K_BLOCK_MAX - 1) {
        if constexpr (DenseS2Opt && DispatchPolicy::Stages == 2) {
          cp_async_wait<1>();
          __syncthreads();
        }
        // Slice the smem_pipe_read smem
        tCsA_p = tCsA(_,_,_,smem_pipe_read);
        tCsB_p = tCsB(_,_,_,smem_pipe_read);
      }

      // Load A, B shmem->regs for k_block+1
      auto k_block_next = (k_block + Int<1>{}) % K_BLOCK_MAX;  // static
      if constexpr (Pipeline::DirectLoad) {
        static_assert(CTA_M == 256 && CTA_N == 256 && CTA_K == 128);
        static_assert(sizeof(ElementA) == 1 && sizeof(ElementB) == 1);
        CUTE_STATIC_ASSERT_V(size<1>(tCrA_copy_view) == Int<4>{});
        CUTE_STATIC_ASSERT_V(size<1>(tCrB_copy_view) == Int<4>{});
        CUTE_STATIC_ASSERT_V(size<2>(tCrA_copy_view) == Int<4>{});
        // This copy primitive stays inline to preserve HGGC issue order.
        // TSM addresses use 16-byte units. In this 4x4 warp grid, warps
        // start 16 rows apart, each fragment advances 64 rows and a
        // K32 step advances two units. B uses the transposed swizzle.
        constexpr uint32_t stage_stride = CTA_M * CTA_K / 16;
        constexpr uint32_t fragment_stride = 64 * CTA_K / 16;
        // Load the upper A fragments first to stagger their reads with B.
        // The odd schedule computes the signed warp offset independently
        // of the base. Combining these expressions changes the HGGC schedule.
        CUTLASS_PRAGMA_UNROLL
        for (int i = 0; i < 4; ++i) {
          const int tile = i ^ (Pipeline::PairedLoads ? 2 : 3);
          const uint32_t start = static_cast<uint32_t>(reinterpret_cast<uintptr_t>(storage.smem_a.data()) / 16);
          const uint32_t addr = Pipeline::PairedLoads
              ? start + (warp_idx & 3) * CTA_K + smem_pipe_read * stage_stride + k_block_next * 2
              : start + ((warp_idx & 3) * int(CTA_K) + smem_pipe_read * stage_stride + k_block_next * 2);
          auto* dst = reinterpret_cast<int*>(tCrA_copy_view(_, tile, k_block_next).data());
          cute::PPU0015_TSM_LD_SWZL_IMPL<ElementA, false, false>{}(dst, addr + tile * fragment_stride, 1, 64, 0);
        }
        CUTLASS_PRAGMA_UNROLL
        for (int tile = 0; tile < 4; ++tile) {
          const uint32_t start = static_cast<uint32_t>(reinterpret_cast<uintptr_t>(storage.smem_b.data()) / 16);
          const uint32_t addr = Pipeline::PairedLoads
              ? start + (warp_idx >> 2) * CTA_K + smem_pipe_read * stage_stride + k_block_next * 2
              : start + ((warp_idx >> 2) * int(CTA_K) + smem_pipe_read * stage_stride + k_block_next * 2);
          auto* dst = reinterpret_cast<int*>(tCrB_copy_view(_, tile, k_block_next).data());
          cute::PPU0015_TSM_LD_SWZL_IMPL<ElementB, false, false>{}(dst, addr + tile * fragment_stride, 64, 1, 0);
        }
      } else {
        copy(smem_tiled_copy_A, tCsA_p(_,_,k_block_next), tCrA_copy_view(_,_,k_block_next));
        copy(smem_tiled_copy_B, tCsB_p(_,_,k_block_next), tCrB_copy_view(_,_,k_block_next));
      }

CUTLASS_PRAGMA_UNROLL
      for (int k_loop = 0; k_loop < K_ATOM_PER_COPY; k_loop++) {
        auto atom_idx = k_block * K_ATOM_PER_COPY + k_loop;
        // Transform before compute
        cute::transform(tCrA(_,_,atom_idx), TransformA{});
        cute::transform(tCrB(_,_,atom_idx), TransformB{});
        // gemm for one tiled_mma atom on K
        cute::gemm(tiled_mma, mma_acc, tCrA(_,_,atom_idx), tCrB(_,_,atom_idx), mma_acc);
      }

      // Copy gmem to smem after computing gemm on each k-pipe
      if (k_block == K_BLOCK_MAX - 2) {

        // Commit the smem for smem_pipe_read
        if constexpr (DenseS2Opt) {
          if constexpr (DispatchPolicy::Stages > 2) {
            cp_async_wait<DispatchPolicy::Stages-2>();
            __syncthreads();
          } else {
            __syncthreads();
          }
        } else {
          cp_async_wait<DispatchPolicy::Stages-2>();
          __syncthreads();
        }

        if (k_tile_count > 0) {
          load_pair(
            gmem_tiled_copy_A, tAgA(_,_,_,*k_tile_iter), tAsA(_,_,_,smem_pipe_write),
            gmem_tiled_copy_B, tBgB(_,_,_,*k_tile_iter), tBsB(_,_,_,smem_pipe_write),
            warp_idx
          );
        } else if (scaleCopySendDone == false) {
          copy_if(gmem_tiled_copy_scaleA, tSpSA, tSgSA(_,_,_,0), tSsSA(_,_,_,0));
          copy_if(gmem_tiled_copy_scaleB, tSpSB, tSgSB(_,_,_,0), tSsSB(_,_,_,0));
          scaleCopySendDone = true;
        }
        if constexpr (Pipeline::Drain) Pipeline::refill(k_tile_count, prefetch_callback);
        cp_async_fence();

        --k_tile_count;
        ++k_tile_iter;
        // Advance the pipe -- Doing it here accounts for K_BLOCK_MAX = 1 (no rmem pipe)
        ++smem_pipe_read;
        smem_pipe_read = (smem_pipe_read == DispatchPolicy::Stages) ? 0 : smem_pipe_read;
        smem_pipe_write = smem_pipe_read;
      }
    };

    const auto step_k = [&]() {
      for_each(make_int_sequence<K_BLOCK_MAX>{}, [&](auto k_block) {
        process_kblock_iterations(k_block);
      });
    };
    // Keep issue sites inline: factoring the step loop into a helper
    // changes HGGC scheduling even when the helper is force-inlined.
    static_assert(!Pipeline::Drain || (CTA_K == 128 && DispatchPolicy::Stages == 4));
    step_k();
    if constexpr (Pipeline::PeelK) {
      #pragma unroll 2
      for (int k = 1; k < Pipeline::DrainBegin; ++k) step_k();
      #pragma unroll
      for (int k = Pipeline::DrainBegin; k < Pipeline::Steps; ++k) step_k();
    } else if constexpr (Pipeline::FixedEntry) {
      if constexpr (CTA_M == 128) {
        #pragma unroll
        for (int k = 1; k < Pipeline::Steps; ++k) step_k();
      } else {
        #pragma unroll 2
        for (int k = 1; k < Pipeline::Steps; ++k) step_k();
      }
    } else if constexpr (Pipeline::UnrollK) {
      #pragma unroll 3
      while (k_tile_count > -DispatchPolicy::Stages) step_k();
    } else {
      CUTLASS_PRAGMA_NO_UNROLL
      while (k_tile_count > -DispatchPolicy::Stages) step_k();
    }
    if constexpr (!Pipeline::Drain) {
      cp_async_wait<0>();
      __syncthreads();
      // Q-B can refill here. Dense tiles still need their shared scales.
      if constexpr (!std::is_same_v<Pipeline_, DensePipeline>) prefetch_callback();
    }

    // if (thread0()) {
    //   print("    gSFA="); print(gSFA); print('\n');
    //   print("    tSgSA="); print(tSgSA); print('\n');
    //   print_tensor(tSgSA);
    //   print("    tSsSA="); print(tSsSA); print('\n');
    //   print_tensor(tSsSA);
    // }
    copy(smem_tiled_copy_ScaleA, tCsSA_p(_,_,Int<0>{}), tCrSA_copy_view(_,_,Int<0>{}));
    copy(smem_tiled_copy_ScaleB, tCsSB_p(_,Int<0>{},_), tCrSB_copy_view(_,Int<0>{},_));
    if constexpr (std::is_same_v<Pipeline_, DensePipeline> &&
                  !std::is_same_v<PrefetchCallback, NoDenseNextTilePrefetch>) {
      // Finish all scale reads before reusing stages 0 and 1.
      __syncthreads();
      prefetch_callback();
    }

    // dequantize
    if constexpr (Pipeline::WeightFirst) {
      CUTLASS_PRAGMA_UNROLL
      for (int i = 0; i < cute::size<0>(accum); ++i) {
        CUTLASS_PRAGMA_UNROLL
        for (int n = 0; n < cute::size<2>(accum); ++n) {
          CUTLASS_PRAGMA_UNROLL
          for (int m = 0; m < cute::size<1>(accum); ++m)
            accum(i,m,n) = mma_acc(i,m,n) * tCrSA(i,m,Int<0>{}) * tCrSB(i,Int<0>{},n);
        }
      }
    } else {
      CUTLASS_PRAGMA_UNROLL
      for (int n = 0; n < cute::size<2>(accum); ++n) {
        CUTLASS_PRAGMA_UNROLL
        for (int m = 0; m < cute::size<1>(accum); ++m) {
          CUTLASS_PRAGMA_UNROLL
          for (int i = 0; i < cute::size<0>(accum); ++i) {
            accum(i,m,n) = mma_acc(i,m,n) * tCrSA(i,m,Int<0>{}) * tCrSB(i,Int<0>{},n);
          }
        }
      }
    }

    // K8 and K9 committed the next tile's stages 0 and 1. Wait for 0
    // before the scale-read barrier, leaving 1 in flight. Stage 2 can now
    // overlap the FP8 epilogue. Its commit stays in the next prologue.
#if defined(DG_B64_QB)
    // The next tile's stage 0 must be visible before consuming its first
    // fragment. Stage 1 remains in flight across the current packet stores.
    if constexpr (CTA_M == 256) cp_async_wait<1>();
#else
    if constexpr (Pipeline::ReuseBarrier) cp_async_wait<1>();
#endif
    __syncthreads();
    if constexpr (Pipeline::RefillAfterScale) prefetch_callback(2);
    // if(thread0()) {
    //   printf("    mainloop with a8w8, mma_acc[0] = %.4f, tCrSA[0] = %.8f, accum[0] = %.8f\n",
    //     (float)mma_acc[0], tCrSA(0,0,0), accum[0]);
    // }

  }

  template <class... Ts>
  CUTLASS_DEVICE auto
  partition_g2s(cute::tuple<Ts...> const& load_inputs, int thread_idx, char* smem_buf) {
    SharedStorage& storage = *reinterpret_cast<SharedStorage*>(smem_buf);
    Tensor sA = make_tensor(make_smem_ptr(storage.smem_a.data()), SmemLayoutA{});
    Tensor sB = make_tensor(make_smem_ptr(storage.smem_b.data()), SmemLayoutB{});
    auto thr_A = gmem_tiled_copy_A.get_slice(thread_idx);
    auto thr_B = gmem_tiled_copy_B.get_slice(thread_idx);
    return cute::make_tuple(sA, sB, thr_A.partition_S(get<0>(load_inputs)), thr_A.partition_D(sA),
                            thr_B.partition_S(get<1>(load_inputs)), thr_B.partition_D(sB));
  }

  /// Issue stage 0..kPreloadStages-1 AIU G2S loads starting at k_tile_begin to overlap with epilogue.
  template <int kPreloadStages = 1, class... Ts>
  CUTLASS_DEVICE void
  issue_prologue_stages(cute::tuple<Ts...> const& load_inputs, int k_tile_count,
                        int thread_idx, char* smem_buf, int k_tile_begin = 0) {
    static_assert(kPreloadStages >= 1 && kPreloadStages <= DispatchPolicy::Stages);
    int warp_idx = canonical_warp_idx_sync();
    auto [sA, sB, tAgA, tAsA, tBgB, tBsB] = partition_g2s(load_inputs, thread_idx, smem_buf);
    (void)sA; (void)sB;
    CUTLASS_PRAGMA_UNROLL
    for (int p = 0; p < kPreloadStages; ++p) {
      if (p < k_tile_count) {
        copy_aiu<SplitAIU>(gmem_tiled_copy_A, tAgA(_,_,_,k_tile_begin + p), tAsA(_,_,_,p),
                           gmem_tiled_copy_B, tBgB(_,_,_,k_tile_begin + p), tBsB(_,_,_,p), warp_idx);
      }
      cp_async_fence();
    }
  }

  /// Overlap mainloop for FP8 (in-place float accumulator, stages 0..kPreloadStages-1 preloaded).
  /// Kept separate from operator() so baseline ov:0 / INT8 kernels preserve 0-diff ISA.
  template <int kPreloadStages, class... Ts, class FrgTensorD, class KTileIterator>
  CUTLASS_DEVICE void
  run_overlap(FrgTensorD& accum, cute::tuple<Ts...> const& load_inputs,
              KTileIterator k_tile_iter, int k_tile_count, int thread_idx, char* smem_buf) {
    static_assert(cute::is_same_v<ElementAccumulator, typename FrgTensorD::value_type>,
                  "Overlap mainloop expects in-place float accumulator (FP8)");
    int warp_idx = canonical_warp_idx_sync();
    auto [sA, sB, tAgA, tAsA, tBgB, tBsB] = partition_g2s(load_inputs, thread_idx, smem_buf);
    CUTLASS_PRAGMA_UNROLL
    for (int p = 0; p < kPreloadStages; ++p) { --k_tile_count; ++k_tile_iter; }
    CUTLASS_PRAGMA_UNROLL
    for (int k_pipe = kPreloadStages; k_pipe < DispatchPolicy::Stages; ++k_pipe) {
      if (k_tile_count > 0) {
        copy_aiu<SplitAIU>(gmem_tiled_copy_A, tAgA(_,_,_,*k_tile_iter), tAsA(_,_,_,k_pipe),
                           gmem_tiled_copy_B, tBgB(_,_,_,*k_tile_iter), tBsB(_,_,_,k_pipe), warp_idx);
      }
      cp_async_fence(); --k_tile_count; ++k_tile_iter;
    }

    TiledMma tiled_mma;
    auto thr_mma = tiled_mma.get_thread_slice(thread_idx);
    Tensor tCrA = thr_mma.partition_fragment_A(sA(_,_,0));
    Tensor tCrB = thr_mma.partition_fragment_B(sB(_,_,0));
    auto smem_copy_A = make_tiled_copy_A(SmemCopyAtomA{}, tiled_mma);
    auto smem_copy_B = make_tiled_copy_B(SmemCopyAtomB{}, tiled_mma);
    Tensor tCsA = smem_copy_A.get_thread_slice(warp_idx * 32).partition_S(make_mix_tensor_like(sA));
    Tensor tCsB = smem_copy_B.get_thread_slice(warp_idx * 32).partition_S(make_mix_tensor_like(sB));
    Tensor tCrA_view = smem_copy_A.get_thread_slice(warp_idx * 32).retile_D(tCrA);
    Tensor tCrB_view = smem_copy_B.get_thread_slice(warp_idx * 32).retile_D(tCrB);

    int pipe = 0;
    Tensor tCsA_p = tCsA(_,_,_,0);
    Tensor tCsB_p = tCsB(_,_,_,0);
    auto K_BLOCK_MAX = size<2>(tCrA_view);
    auto K_ATOM_PER_COPY = size<2>(tCrA) / K_BLOCK_MAX;
    if (K_BLOCK_MAX > 1) {
      cp_async_wait<DispatchPolicy::Stages - 1>();
      __syncthreads();
      copy(smem_copy_A, tCsA_p(_,_,Int<0>{}), tCrA_view(_,_,Int<0>{}));
      copy(smem_copy_B, tCsB_p(_,_,Int<0>{}), tCrB_view(_,_,Int<0>{}));
    }

    auto step_kblock = [&](int k_block) {
      if (k_block == K_BLOCK_MAX - 1) {
        if constexpr (DenseS2Opt && DispatchPolicy::Stages == 2) { cp_async_wait<1>(); __syncthreads(); }
        tCsA_p = tCsA(_,_,_,pipe);
        tCsB_p = tCsB(_,_,_,pipe);
      }
      auto k_next = (k_block + Int<1>{}) % K_BLOCK_MAX;
      copy(smem_copy_A, tCsA_p(_,_,k_next), tCrA_view(_,_,k_next));
      copy(smem_copy_B, tCsB_p(_,_,k_next), tCrB_view(_,_,k_next));
      CUTLASS_PRAGMA_UNROLL
      for (int k_loop = 0; k_loop < K_ATOM_PER_COPY; ++k_loop) {
        auto atom_idx = k_block * K_ATOM_PER_COPY + k_loop;
        cute::transform(tCrA(_,_,atom_idx), TransformA{});
        cute::transform(tCrB(_,_,atom_idx), TransformB{});
        cute::gemm(tiled_mma, accum, tCrA(_,_,atom_idx), tCrB(_,_,atom_idx), accum);
      }
      if (k_block == K_BLOCK_MAX - 2) {
        if constexpr (!DenseS2Opt || DispatchPolicy::Stages > 2) cp_async_wait<DispatchPolicy::Stages - 2>();
        __syncthreads();
        if (k_tile_count > 0) {
          copy_aiu<SplitAIU>(gmem_tiled_copy_A, tAgA(_,_,_,*k_tile_iter), tAsA(_,_,_,pipe),
                             gmem_tiled_copy_B, tBgB(_,_,_,*k_tile_iter), tBsB(_,_,_,pipe), warp_idx);
        }
        cp_async_fence(); --k_tile_count; ++k_tile_iter;
        pipe = (pipe + 1 == DispatchPolicy::Stages) ? 0 : (pipe + 1);
      }
    };

    for_each(make_int_sequence<K_BLOCK_MAX>{}, step_kblock);
    CUTLASS_PRAGMA_NO_UNROLL
    while (k_tile_count > -DispatchPolicy::Stages) for_each(make_int_sequence<K_BLOCK_MAX>{}, step_kblock);
    cp_async_wait<0>();
    __syncthreads();
  }
};
/////////////////////////////////////////////////////////////////////////////////////////////////

} // namespace cutlass::gemm::collective

////////////////////////////////////////////////////////////////////////////////
// DenseGemm-specific kernel class — reads N, K from scheduler params at runtime
////////////////////////////////////////////////////////////////////////////////

namespace cutlass::gemm::kernel {

/// Simplified DeepGemmUniversal for DenseGemm only.
/// N and K are read at runtime from TileSchedulerParams (no compile-time SHAPE_N/K).
template <
  class ProblemShape_,
  class CollectiveMainloop_,
  class CollectiveEpilogue_,
  class TileScheduler_,
  bool PrefetchNext_ = false,
  bool kOverlapPrologue = false,
  bool kStreamK = false
>
class DenseGemmKernel {
public:
  using ProblemShape = ProblemShape_;
  static_assert(cute::rank(ProblemShape{}) == 3 or cute::rank(ProblemShape{}) == 4,
    "ProblemShape{} should be <M,N,K> or <M,N,K,L>");

  // Mainloop derived types
  using CollectiveMainloop = CollectiveMainloop_;
  using TileShape = typename CollectiveMainloop::TileShape;
  using TiledMma  = typename CollectiveMainloop::TiledMma;
  using ArchTag   = typename CollectiveMainloop::ArchTag;
  using ElementA  = typename CollectiveMainloop::ElementA;
  using StrideA   = typename CollectiveMainloop::StrideA;
  using ElementB  = typename CollectiveMainloop::ElementB;
  using StrideB   = typename CollectiveMainloop::StrideB;
  using DispatchPolicy = typename CollectiveMainloop::DispatchPolicy;
  using ElementAccumulator = typename CollectiveMainloop::ElementAccumulator;
  using ClusterShape = typename DispatchPolicy::ClusterShape;
  using MainloopArguments = typename CollectiveMainloop::Arguments;
  using MainloopParams = cute::conditional_t<
      TileScheduler_::GEMM_TYPE == deep_gemm::GemmType::Batched,
      deep_gemm::BatchGemmMainloopArguments<typename CollectiveMainloop::Params>,
      typename CollectiveMainloop::Params>;

  // Epilogue derived types
  using CollectiveEpilogue = CollectiveEpilogue_;
  using ElementC = typename CollectiveEpilogue::ElementC;
  using StrideC  = typename CollectiveEpilogue::StrideC;
  using ElementD = typename CollectiveEpilogue::ElementD;
  using StrideD  = typename CollectiveEpilogue::StrideD;
  using ElementCompute = typename CollectiveEpilogue::ElementCompute;
  using EpilogueArguments = typename CollectiveEpilogue::Arguments;
  using EpilogueParams = typename CollectiveEpilogue::Params;

  static constexpr int WarpOnM = CUTE_STATIC_V(size<1>(typename TiledMma::ThrLayoutVMNK{}));
  static constexpr int WarpOnN = CUTE_STATIC_V(size<2>(typename TiledMma::ThrLayoutVMNK{}));
  static constexpr int WarpOnK = CUTE_STATIC_V(size<3>(typename TiledMma::ThrLayoutVMNK{}));

  static constexpr uint32_t MaxThreadsPerBlock = CUTE_STATIC_V(size(TiledMma{}));
  static constexpr uint32_t MinBlocksPerMultiprocessor = 1;
  static constexpr uint32_t NumMmaWarpGroups = 1;

  using TileScheduler = TileScheduler_;
  using TileSchedulerArguments = typename TileScheduler::Arguments;
  using TileSchedulerParams = typename TileScheduler::Params;

  // Kernel level shared memory storage
  struct SharedStorage {
    union SharedTensorStorage {
      using MainloopSharedStorage = typename CollectiveMainloop::SharedStorage;
      using EpilogueSharedStorage = typename CollectiveEpilogue::SharedStorage;
      MainloopSharedStorage mainloop;
      EpilogueSharedStorage epilogue;
    } tensors;
  };
  static constexpr int SharedStorageSize = sizeof(SharedStorage);

  // Device side arguments
  struct Arguments {
    GemmUniversalMode mode{};
    ProblemShape problem_shape{};
    MainloopArguments mainloop{};
    EpilogueArguments epilogue{};
    KernelHardwareInfo hw_info{};
    TileSchedulerArguments scheduler{};
  };

  // Kernel entry point API
  struct Params {
    GemmUniversalMode mode{};
    ProblemShape problem_shape{};
    MainloopParams mainloop{};
    EpilogueParams epilogue{};
    KernelHardwareInfo hw_info{};
    TileSchedulerArguments scheduler{};
    void* workspace{nullptr};
  };

  // Convert to underlying arguments
  static Params
  to_underlying_arguments(Arguments const& args, void* workspace) {
    CUTLASS_TRACE_HOST("to_underlying_arguments():");

    auto problem_shape = args.problem_shape;
    if constexpr (detail::Has_SwapAB_v<CollectiveMainloop>) {
      get<0>(problem_shape) = get<1>(args.problem_shape);
      get<1>(problem_shape) = get<0>(args.problem_shape);
    }
    auto problem_shape_MNKL = append<4>(problem_shape, 1);

    int sm_count = args.hw_info.cu_count;
    if (sm_count <= 0) {
      sm_count = KernelHardwareInfo::query_device_multiprocessor_count(args.hw_info.device_id);
    }
    KernelHardwareInfo hw_info{args.hw_info.device_id, sm_count};

    uint8_t* workspace_ptr = reinterpret_cast<uint8_t*>(workspace);
    size_t workspace_offset = 0;
    void* epilogue_workspace = workspace_ptr + workspace_offset;
    workspace_offset += CollectiveEpilogue::get_workspace_size(args.problem_shape, args.epilogue);
    workspace_offset = round_nearest(workspace_offset, MinWorkspaceAlignment);
    void* mainloop_workspace = nullptr;

    return {
      args.mode,
      problem_shape,
      CollectiveMainloop::to_underlying_arguments(args.problem_shape, args.mainloop, mainloop_workspace),
      CollectiveEpilogue::to_underlying_arguments(args.problem_shape, args.epilogue, epilogue_workspace),
      hw_info,
      args.scheduler,
      workspace
    };
  }

  static bool can_implement(Arguments const& args) {
    return (args.mode == GemmUniversalMode::kGemm);
  }

  static size_t get_workspace_size(Arguments const& args) { return 0; }

  static cutlass::Status
  initialize_workspace(Arguments const& args, void* workspace = nullptr, hggcStream_t stream = nullptr,
    HostAdapter* host_adapter = nullptr) {
    return Status::kSuccess;
  }

  static dim3 get_grid_shape(Params const& params) {
    return dim3(params.hw_info.cu_count, 1, 1);
  }

  static dim3 get_block_shape() {
    return dim3(MaxThreadsPerBlock, 1, 1);
  }

  template<class OnLast = cutlass::gemm::collective::NoDenseNextTilePrefetch>
  CUTLASS_DEVICE
  void operator()(Params const& params, char* smem_buf, OnLast on_last = {}) {
    using X = Underscore;
    CUTE_STATIC_ASSERT(is_static<TileShape>::value);

    // Runtime N and K from scheduler params
    const uint32_t N = params.scheduler.shape_n;
    const uint32_t K = params.scheduler.shape_k;

    // Kernel level shared memory storage
    SharedStorage& shared_storage = *reinterpret_cast<SharedStorage*>(smem_buf);

    // Preconditions
    static_assert(cute::rank(StrideA{}) == 3, "StrideA must be rank-3: [M, K, L].");
    static_assert(cute::rank(StrideB{}) == 3, "StrideB must be rank-3: [N, K, L].");
    static_assert(cute::rank(StrideC{}) == 3, "StrideC must be rank-3: [M, N, L].");
    static_assert(cute::rank(StrideD{}) == 3, "StrideD must be rank-3: [M, N, L].");

    int thread_idx = int(threadIdx.x);
    auto blk_shape = TileShape{};

    TileScheduler deep_scheduler(params.scheduler);

    uint32_t m_block_idx, n_block_idx;
    constexpr uint32_t L = 1;
    constexpr bool kIsBatched = (TileScheduler::GEMM_TYPE == deep_gemm::GemmType::Batched);
    constexpr bool kCanOverlapNoTsmEpilogue =
        kOverlapPrologue && (WarpOnK == 1) && (sizeof(typename CollectiveEpilogue::SharedStorage) <= 16);
    static_assert(!kStreamK || kCanOverlapNoTsmEpilogue,
                  "TailSplitK requires kOverlapPrologue, WarpOnK == 1, and NoTsm epilogue");
    static_assert(!kIsBatched || kCanOverlapNoTsmEpilogue,
                  "Batched DenseGemmKernel requires kOverlapPrologue, WarpOnK == 1, and NoTsm epilogue");

    if constexpr (kCanOverlapNoTsmEpilogue) {
      const uint32_t M = deep_scheduler.curr_problem_m();
      auto problem_shape_MNKL = ProblemShape{M, N, K, L};
      CollectiveMainloop collective_mma(params.mainloop, take<0, 3>(problem_shape_MNKL));
      TiledMma tiled_mma;
      auto thr_mma = tiled_mma.get_thread_slice(thread_idx);
      constexpr int kPreloadStages = (DispatchPolicy::Stages >= 3) ? 2 : 1;
      constexpr int kBlkM = CUTE_STATIC_V(get<0>(TileShape{}));
      constexpr int kBlkN = CUTE_STATIC_V(get<1>(TileShape{}));
      constexpr uint32_t kBlkK = CUTE_STATIC_V(get<2>(TileShape{}));
      Tensor tCcD = thr_mma.partition_C(make_identity_tensor(make_shape(Int<kBlkM>{}, Int<kBlkN>{})));

      struct TileMeta { uint32_t mb = 0, nb = 0; int32_t batch = 0; };
      auto decode_tile = [&](uint32_t linear_idx) {
        TileMeta t;
        t.batch = deep_scheduler.decode_tile_idx(linear_idx, t.mb, t.nb);
        return t;
      };
      auto make_tile_load_inputs = [&](TileMeta const& t) {
        const ElementA* ptr_A = reinterpret_cast<const ElementA*>(params.mainloop.ptr_A) +
            (kIsBatched ? int64_t(t.batch) * get<2>(params.mainloop.dA) : 0);
        const ElementB* ptr_B = reinterpret_cast<const ElementB*>(params.mainloop.ptr_B) +
            (kIsBatched ? int64_t(t.batch) * get<2>(params.mainloop.dB) : 0);
        auto blk_coord = make_coord(t.mb, t.nb, _, 0);
        Tensor gA = local_tile(make_mix_tensor_like(make_tensor(make_gmem_ptr(ptr_A), make_shape(M, K, L), params.mainloop.dA)(_, _, 0)),
                               TileShape{}, take<0, 3>(blk_coord), Step<_1, X, _1>{});
        Tensor gB = local_tile(make_mix_tensor_like(make_tensor(make_gmem_ptr(ptr_B), make_shape(N, K, L), params.mainloop.dB)(_, _, 0)),
                               TileShape{}, take<0, 3>(blk_coord), Step<X, _1, _1>{});
        return cute::make_tuple(gA, gB);
      };
      auto compute_tile_mma = [&](auto const& tile_inputs, int k_begin, int k_count) {
        Tensor acc = make_fragment_like<ElementCompute>(partition_fragment_C(tiled_mma, take<0, 2>(blk_shape)));
        clear(acc);
        collective_mma.template run_overlap<kPreloadStages>(
            acc, tile_inputs, cute::make_coord_iterator(k_begin, shape<2>(get<0>(tile_inputs))),
            k_count, thread_idx, smem_buf);
        return acc;
      };
      auto dequant_and_epilogue = [&](auto& accumulators, TileMeta const& t, auto const& tile_inputs) {
        static_assert(CUTE_STATIC_V(size<0>(shape<0>(tCcD))) == 2,
                      "Overlap epilogue requires 2-element MMA N vector");
        constexpr int kMmaM = CUTE_STATIC_V(size<1>(shape<0>(tCcD))), kMmaN = CUTE_STATIC_V(size<2>(shape<0>(tCcD)));
        constexpr int kWM = CUTE_STATIC_V(size<1>(accumulators)), kWN = CUTE_STATIC_V(size<2>(accumulators));
        const int base_m = int(t.mb) * kBlkM, base_n = int(t.nb) * kBlkN;
        const float* sfa_base = params.mainloop.ptr_scale_A;
        const float* sfb_base = params.mainloop.ptr_scale_B;
        int64_t sfa_row_stride = 1, sfb_row_stride = 1;
        if constexpr (kIsBatched) {
          sfa_row_stride = get<0>(params.mainloop.stride_scale_A);
          sfb_row_stride = get<0>(params.mainloop.stride_scale_B);
          sfa_base += int64_t(t.batch) * get<1>(params.mainloop.stride_scale_A);
          sfb_base += int64_t(t.batch) * get<1>(params.mainloop.stride_scale_B);
        }

        float sb_cache[kWN][kMmaN][2];
        CUTLASS_PRAGMA_UNROLL
        for (int wn = 0; wn < kWN; ++wn)
          CUTLASS_PRAGMA_UNROLL
          for (int mma_n = 0; mma_n < kMmaN; ++mma_n)
            for_each(make_int_sequence<2>{}, [&](auto v) {
              int gn = base_n + int(get<1>(tCcD(make_coord(v, Int<0>{}, mma_n), Int<0>{}, wn)));
              sb_cache[wn][mma_n][v] = (gn < int(N)) ? __ldg(sfb_base + int64_t(gn) * sfb_row_stride) : 0.0f;
            });
        CUTLASS_PRAGMA_UNROLL
        for (int wm = 0; wm < kWM; ++wm)
          CUTLASS_PRAGMA_UNROLL
          for (int mma_m = 0; mma_m < kMmaM; ++mma_m) {
            int gm = base_m + int(get<0>(tCcD(make_coord(Int<0>{}, mma_m, Int<0>{}), wm, Int<0>{})));
            float sa = (gm < int(M)) ? __ldg(sfa_base + int64_t(gm) * sfa_row_stride) : 0.0f;
            CUTLASS_PRAGMA_UNROLL
            for (int wn = 0; wn < kWN; ++wn)
              CUTLASS_PRAGMA_UNROLL
              for (int mma_n = 0; mma_n < kMmaN; ++mma_n)
                for_each(make_int_sequence<2>{}, [&](auto v) {
                  auto& acc_v = accumulators(make_coord(v, mma_m, mma_n), wm, wn);
                  acc_v = (acc_v * sa) * sb_cache[wn][mma_n][v];
                });
          }

        Tensor gA = get<0>(tile_inputs);
        Tensor gB = get<1>(tile_inputs);
        auto residue_mnk = make_tuple(M - size<0>(gA) * t.mb, N - size<0>(gB) * t.nb, K - size<1>(gA) * size<2>(gA));
        auto epi_params = params.epilogue;
        if constexpr (kIsBatched) {
          if (epi_params.ptr_C) epi_params.ptr_C += int64_t(t.batch) * cute::get<2>(epi_params.dC);
          epi_params.ptr_D += int64_t(t.batch) * cute::get<2>(epi_params.dD);
        }
        CollectiveEpilogue{epi_params, shared_storage.tensors.epilogue}(
            problem_shape_MNKL, blk_shape, make_coord(t.mb, t.nb, _, 0), accumulators,
            tiled_mma, residue_mnk, thread_idx, (char*)&shared_storage.tensors.epilogue);
      };

      const uint32_t num_ctas = gridDim.x, total_tiles = deep_scheduler.total_blocks;
      uint32_t full_tiles = total_tiles, tail_r_idx = 0u, tail_k_begin = 0u;
      bool has_tail = false;
      int tail_k_count = 0;
      if constexpr (kStreamK) {
        const uint32_t k_tiles_sk = K / kBlkK;
        full_tiles = (total_tiles / num_ctas) * num_ctas;
        const uint32_t tail_tiles = total_tiles - full_tiles;
        const uint32_t split_k = deep_gemm::tail_splitk_factor(
            tail_tiles, num_ctas, k_tiles_sk, uint32_t(DispatchPolicy::Stages));
        has_tail = (split_k >= 2u && blockIdx.x < tail_tiles * split_k);
        if (has_tail) {
          tail_r_idx = blockIdx.x / split_k;
          const uint32_t s_idx = blockIdx.x - tail_r_idx * split_k;
          tail_k_begin = (s_idx * k_tiles_sk) / split_k;
          tail_k_count = int(((s_idx + 1u) * k_tiles_sk) / split_k - tail_k_begin);
        }
      }

      // Tail-Only Split-K guarantees full_waves >= 1 (full_tiles >= num_ctas).
      uint32_t tile_idx = blockIdx.x;
      if (tile_idx < full_tiles) {
        TileMeta curr = decode_tile(tile_idx);
        auto load_inputs = make_tile_load_inputs(curr);
        const int full_k_tiles = int(size<2>(get<0>(load_inputs)));
        collective_mma.template issue_prologue_stages<kPreloadStages>(
            load_inputs, full_k_tiles, thread_idx, smem_buf, 0);

        while (tile_idx < full_tiles) {
          auto acc = compute_tile_mma(load_inputs, 0, full_k_tiles);
          const uint32_t next_tile = tile_idx + num_ctas;
          TileMeta next = curr;
          auto next_inputs = load_inputs;
          if (next_tile < full_tiles) {
            next = decode_tile(next_tile);
            next_inputs = make_tile_load_inputs(next);
            collective_mma.template issue_prologue_stages<kPreloadStages>(
                next_inputs, full_k_tiles, thread_idx, smem_buf, 0);
          } else if constexpr (kStreamK) {
            if (has_tail) {
              next = decode_tile(full_tiles + tail_r_idx);
              next_inputs = make_tile_load_inputs(next);
              collective_mma.template issue_prologue_stages<kPreloadStages>(
                  next_inputs, tail_k_count, thread_idx, smem_buf, int(tail_k_begin));
            }
          }
          dequant_and_epilogue(acc, curr, load_inputs);
          tile_idx = next_tile; curr = next; load_inputs = next_inputs;
        }

        if constexpr (kStreamK) {
          if (has_tail) {
            auto acc = compute_tile_mma(load_inputs, int(tail_k_begin), tail_k_count);
            float* dst_ptr = reinterpret_cast<float*>(params.workspace) + int64_t(blockIdx.x) * int64_t(kBlkM * kBlkN);
            Tensor tCgP = thr_mma.partition_C(make_tensor(
                make_gmem_ptr(dst_ptr), make_shape(Int<kBlkM>{}, Int<kBlkN>{}), make_stride(Int<kBlkN>{}, Int<1>{})));
            CUTLASS_PRAGMA_UNROLL
            for (int i = 0; i < cute::size(acc); i += 2) {
              *reinterpret_cast<float2*>(&tCgP(i)) = make_float2(acc(i), acc(i + 1));
            }
          }
        }
      }
      return;
    }

    // Ordinary dense calls retain the single-tile schedule.
    constexpr bool overlap_next = PrefetchNext_;
    bool prefetched = false;
    bool work_valid = true;
    uint32_t next_m, next_n;
    if (overlap_next) work_valid = deep_scheduler.fetch_next_work(m_block_idx, n_block_idx);
    while (overlap_next ? work_valid : deep_scheduler.fetch_next_work(m_block_idx, n_block_idx)) {

      auto m_coord = m_block_idx;
      auto n_coord = n_block_idx;
      auto l_coord = 0;

      uint32_t M = deep_scheduler.curr_problem_m();
      auto problem_shape_MNKL = ProblemShape{M, N, K, L};

      auto offset_m = deep_scheduler.curr_offset_m();
      auto offset_a = deep_scheduler.curr_offset_a();
      auto offset_b = deep_scheduler.curr_offset_b(m_block_idx);

      const ElementA* ptr_A = reinterpret_cast<const ElementA*>(params.mainloop.ptr_A) + offset_a;
      const ElementB* ptr_B = reinterpret_cast<const ElementB*>(params.mainloop.ptr_B) + offset_b;

      auto blk_coord_mnkl = make_coord(m_coord, n_coord, _, l_coord);
      CollectiveMainloop collective_mma(params.mainloop, take<0, 3>(problem_shape_MNKL));

      auto load_inputs = collective_mma.load_init(problem_shape_MNKL, blk_coord_mnkl, params.mainloop,
                                                  M, offset_m, offset_b, ptr_A, ptr_B);
      // Extract out partitioned A and B.
      Tensor gA = get<0>(load_inputs);
      Tensor gB = get<1>(load_inputs);

      // Compute tile residues for predication
      auto m_max_coord = M - size<0>(gA) * get<0>(blk_coord_mnkl);
      auto n_max_coord = N - size<0>(gB) * get<1>(blk_coord_mnkl);
      auto k_residue   = K - size<1>(gA) * size<2>(gA);
      auto residue_mnk = make_tuple(m_max_coord, n_max_coord, k_residue);

      // Allocate the tiled_mma and accumulators
      TiledMma tiled_mma;
      Tensor accumulators = make_fragment_like<ElementCompute>(partition_fragment_C(tiled_mma, take<0,2>(blk_shape)));
      clear(accumulators);

      auto k_tile_iter  = cute::make_coord_iterator(shape<2>(gA));
      int  k_tile_count = size<2>(gA);

      auto prefetch_callback = [&](int stage = -1) {
        if constexpr (PrefetchNext_) {
          static_assert(WarpOnK == 1 && CollectiveMainloop::CTA_K == 128 && DispatchPolicy::Stages == 4,
                        "Next-tile prefetch requires the measured non-split BK128/S4 geometry");
          static_assert(std::is_empty_v<typename CollectiveEpilogue::SharedStorage>,
                        "Next-tile prefetch requires an epilogue without shared storage");
          if (overlap_next) {
            if (CollectiveMainloop::Pipeline::first_refill(stage))
              prefetched = deep_scheduler.fetch_next_work(next_m, next_n);
            work_valid = prefetched;
            if (prefetched) {
              auto next_coord = make_coord(next_m, next_n, _, l_coord);
              auto next_inputs = collective_mma.load_init(problem_shape_MNKL, next_coord,
                  params.mainloop, M, offset_m, offset_b, ptr_A, ptr_B);
              collective_mma.prefetch_initial_stages(next_inputs, thread_idx, smem_buf, stage);
            } else if (stage != 0) {
              on_last();
            }
          }
        }
      };

      // Perform the collective scoped MMA
      if constexpr (PrefetchNext_) {
        collective_mma(accumulators, load_inputs, accumulators, k_tile_iter, k_tile_count,
                       residue_mnk, thread_idx, smem_buf, prefetched, prefetch_callback);
      } else {
        collective_mma(accumulators, load_inputs, accumulators, k_tile_iter, k_tile_count,
                       residue_mnk, thread_idx, smem_buf);
      }

      int warp_idx = canonical_warp_idx_sync();
      constexpr int WarpsPerK = WarpOnM * WarpOnN;
      const int warp_k_idx = (WarpOnK > 1) ? (warp_idx / WarpsPerK) : 0;
      if constexpr (WarpOnK > 1) {
        using ReductionPolicy_ = cutlass::gemm::kernel::WarpOnKReductionPolicy<
            CUTE_STATIC_V(get<0>(TileShape{})), CUTE_STATIC_V(get<1>(TileShape{})), CUTE_STATIC_V(get<2>(TileShape{})),
            CUTE_STATIC_V(get<0>(TileShape{})) / WarpOnM,
            CUTE_STATIC_V(get<1>(TileShape{})) / WarpOnN,
            CUTE_STATIC_V(get<2>(TileShape{})) / WarpOnK,
            DispatchPolicy::Stages,
            int(sizeof(ElementA))>;
        int lane_idx = threadIdx.x % 32;
        cutlass::gemm::kernel::warp_on_k_reduce<ReductionPolicy_>(
            accumulators, reinterpret_cast<float*>(smem_buf), warp_idx, lane_idx);
      }

      if (warp_k_idx == 0) {
        // update params.epilogue for ptrC and ptrD
        auto params_epilogue_local = params.epilogue;
        params_epilogue_local.ptr_C += deep_scheduler.curr_offset_c();
        params_epilogue_local.ptr_D += deep_scheduler.curr_offset_c();

        // Epilogue and write to gD
        CollectiveEpilogue epilogue{params_epilogue_local, shared_storage.tensors.epilogue};
        epilogue(
          problem_shape_MNKL,
          blk_shape,
          blk_coord_mnkl,
          accumulators,
          tiled_mma,
          residue_mnk,
          thread_idx,
          (char*)&shared_storage.tensors.epilogue
        );
      }
      if (overlap_next) {
        m_block_idx = next_m;
        n_block_idx = next_n;
      }
    } // Scheduler work fetch loop
  }
};

template<class Scheduler, int Factor>
struct DenseFullRoundsScheduler : Scheduler {
  using Params = typename Scheduler::Params;
  uint32_t full_limit;

  CUTLASS_DEVICE explicit DenseFullRoundsScheduler(Params const& params) : Scheduler(params) {
    const uint32_t remaining = this->num_blocks % gridDim.x;
    full_limit = this->num_blocks -
        ((Factor > 1 && remaining && remaining * Factor <= gridDim.x) ? remaining : 0);
  }

  CUTLASS_DEVICE bool fetch_next_work(uint32_t& m, uint32_t& n) {
    if (this->current_iter * gridDim.x + blockIdx.x >= full_limit) {
      m = this->num_aligned_m_blocks;
      n = this->num_n_blocks;
      return false;
    }
    return Scheduler::fetch_next_work(m, n);
  }
};

template<class ProblemShape, class Mainloop, class Output, class Scheduler, int TailFactor>
class DenseTailKernel : public DenseGemmKernel<
    ProblemShape, Mainloop, Output,
    std::conditional_t<TailFactor == 1, Scheduler, DenseFullRoundsScheduler<Scheduler, TailFactor>>,
    true> {
  static_assert(TailFactor == 1 || TailFactor == 2 || TailFactor == 4,
                "Dense tail splitting requires Factor 1, 2, or 4");
  using ActiveScheduler = std::conditional_t<
      TailFactor == 1, Scheduler, DenseFullRoundsScheduler<Scheduler, TailFactor>>;
  using Base = DenseGemmKernel<ProblemShape, Mainloop, Output, ActiveScheduler, true>;
  static constexpr int BM = Mainloop::CTA_M;
  static constexpr int BN = Mainloop::CTA_N;
  static constexpr int BK = Mainloop::CTA_K;
  static constexpr int TM = BM / TailFactor;
  using ElementA = typename Mainloop::ElementA;
  using ElementB = typename Mainloop::ElementB;
  using TiledMma = typename Mainloop::TiledMma;
  using TailShape = cute::Shape<cute::Int<TM>, cute::Int<BN>, cute::Int<BK>>;
  using TailA = cutlass::gemm::config::DefaultGemm_AIU_Operand<typename Mainloop::ArchTag,
      ElementA, false, cute::Int<TM>, cute::Int<BK>, false, TM * BK>;
  using TailMainloop = cutlass::gemm::collective::CollectiveMma<
      typename Mainloop::ArchTag, typename Mainloop::DispatchPolicy, TailShape,
      ElementA, typename Mainloop::StrideA, ElementB, typename Mainloop::StrideB,
      TiledMma, typename TailA::GmemTiledCopy, typename TailA::SmemLayoutAtom,
      typename TailA::SmemCopyAtom, cute::identity,
      typename Mainloop::GmemTiledCopyB, typename Mainloop::SmemLayoutAtomB,
      typename Mainloop::SmemCopyAtomB, cute::identity>;

public:
  using Params = typename Base::Params;

  CUTLASS_DEVICE void operator()(Params const& params, char* smem) {
    static_assert(BM == 256 && BN == 256 && BK == 128,
                  "Dense tail kernel requires canonical 256x256x128 geometry");
    static_assert(sizeof(typename TailMainloop::SharedStorage) <= Base::SharedStorageSize);
    Base::operator()(params, smem);
    if constexpr (TailFactor > 1) {
      using namespace cute;
      Scheduler mapping(params.scheduler);
      const uint32_t remaining = mapping.num_blocks % gridDim.x;
      if (!remaining || remaining * TailFactor > gridDim.x || blockIdx.x >= remaining * TailFactor)
        return;
      uint32_t original_m, n;
      mapping.get_swizzled_block_idx(mapping.num_aligned_m_blocks,
          mapping.num_blocks - remaining + blockIdx.x / TailFactor, original_m, n);
      const uint32_t m = original_m * TailFactor + (blockIdx.x & (TailFactor - 1));
      const uint32_t M = params.scheduler.shape_m;
      const uint32_t N = params.scheduler.shape_n;
      const uint32_t K = params.scheduler.shape_k;
      if (m * TM >= M) return;

      typename TailMainloop::Params args{params.mainloop.ptr_A, params.mainloop.dA,
          params.mainloop.ptr_B, params.mainloop.dB,
          params.mainloop.ptr_scale_A, params.mainloop.ptr_scale_B};
      const auto problem = make_shape(M, N, K, uint32_t(1));
      const auto coord = make_coord(m, n, _, 0);
      TailMainloop mainloop(args, take<0, 3>(problem));
      auto loads = mainloop.load_init(problem, coord, args, M, 0, 0, args.ptr_A, args.ptr_B);
      auto gA = get<0>(loads);
      auto gB = get<1>(loads);
      const auto residue = make_tuple(int(M) - int(m) * TM, int(N) - int(n) * BN,
                                      int(K) - size<1>(gA) * size<2>(gA));
      TiledMma mma;
      auto accum = make_fragment_like<typename Output::ElementCompute>(
          partition_fragment_C(mma, take<0, 2>(TailShape{})));
      clear(accum);
      mainloop(accum, loads, accum, make_coord_iterator(shape<2>(gA)), size<2>(gA),
               residue, int(threadIdx.x), smem);
      auto& shared_storage = *reinterpret_cast<typename Base::SharedStorage*>(smem);
      Output epilogue{params.epilogue, shared_storage.tensors.epilogue};
      epilogue(problem, TailShape{}, coord, accum, mma, residue, int(threadIdx.x),
               reinterpret_cast<char*>(&shared_storage.tensors.epilogue));
    }
  }
};

template<class P, class M, class O, class S> using DenseTailKernel1 = DenseTailKernel<P, M, O, S, 1>;
template<class P, class M, class O, class S> using DenseTailKernel2 = DenseTailKernel<P, M, O, S, 2>;
template<class P, class M, class O, class S> using DenseTailKernel4 = DenseTailKernel<P, M, O, S, 4>;

} // namespace cutlass::gemm::kernel

namespace deep_gemm {

// Deterministic Tail-Split-K fixup: reduces `split_k` FP32 partials in ascending K order,
// applies PTPC scale_A * scale_B, and writes vectorized BF16 output D.
template <int BLOCK_M, int BLOCK_N, bool kIsBatched, bool kGridStride = false, uint32_t kSwizzleGroup = 2u>
__device__ void streamk_fixup_device(
    const float* __restrict__ partials, const float* __restrict__ scale_a, const float* __restrict__ scale_b,
    cutlass::bfloat16_t* __restrict__ out_d, uint32_t M, uint32_t N,
    uint32_t num_groups, uint32_t num_ctas, uint32_t split_k,
    int64_t stride_d_m, int64_t stride_d_b,
    int64_t stride_sa_m, int64_t stride_sa_b,
    int64_t stride_sb_n, int64_t stride_sb_b) {
    static_assert(BLOCK_M % 8 == 0 && BLOCK_N % 8 == 0 && kSwizzleGroup > 0u);
    constexpr uint32_t kRowsPerCta = 8u, kRowChunks = uint32_t(BLOCK_M) / kRowsPerCta;
    constexpr int kTileElems = BLOCK_M * BLOCK_N, kVec8PerRow = BLOCK_N / 8, kTotalVec8 = int(kRowsPerCta) * kVec8PerRow;

    DenseGemmScheduler<BLOCK_M, BLOCK_N, kSwizzleGroup, 0, kIsBatched> sched({M, N, 0u, nullptr, num_groups});
    const uint32_t total_tiles = sched.total_blocks;
    const uint32_t full_tiles = (total_tiles / num_ctas) * num_ctas;
    const uint32_t total_chunks = (total_tiles - full_tiles) * kRowChunks;
    if (split_k < 2u || total_chunks == 0u) return;

    __shared__ float s_sa[kRowsPerCta];
    __shared__ float s_sb[BLOCK_N];
    const bool aligned16 = ((stride_d_m & 7) == 0) && ((stride_d_b & 7) == 0) &&
                           ((reinterpret_cast<uintptr_t>(out_d) & 15u) == 0u);

    for (uint32_t chunk_idx = blockIdx.x; chunk_idx < total_chunks; chunk_idx += gridDim.x) {
        if constexpr (kGridStride) {
            if (chunk_idx != blockIdx.x) __syncthreads();
        }
        const uint32_t r_idx = chunk_idx / kRowChunks;
        const uint32_t row_base = (chunk_idx - r_idx * kRowChunks) * kRowsPerCta;
        uint32_t m_blk = 0u, n_blk = 0u;
        const uint32_t g_idx = uint32_t(sched.decode_tile_idx(full_tiles + r_idx, m_blk, n_blk));
        const uint32_t m_base = m_blk * uint32_t(BLOCK_M) + row_base, n_base = n_blk * uint32_t(BLOCK_N);

        const float* sa_g = scale_a + (kIsBatched ? int64_t(g_idx) * stride_sa_b : 0);
        const float* sb_g = scale_b + (kIsBatched ? int64_t(g_idx) * stride_sb_b : 0);
        if (threadIdx.x < kRowsPerCta) {
            const uint32_t gm = m_base + threadIdx.x;
            s_sa[threadIdx.x] = (gm < M) ? sa_g[int64_t(gm) * stride_sa_m] : 0.0f;
        }
        for (int j = int(threadIdx.x); j < BLOCK_N; j += int(blockDim.x)) {
            const uint32_t gn = n_base + uint32_t(j);
            s_sb[j] = (gn < N) ? sb_g[int64_t(gn) * stride_sb_n] : 0.0f;
        }
        __syncthreads();

        const float* base_part = partials + int64_t(r_idx * split_k) * kTileElems + int64_t(row_base) * BLOCK_N;
        cutlass::bfloat16_t* d_g = out_d + (kIsBatched ? int64_t(g_idx) * stride_d_b : 0);
        const bool full_in_bounds = aligned16 && (m_base + kRowsPerCta <= M) && (n_base + uint32_t(BLOCK_N) <= N);

        for (int v = int(threadIdx.x); v < kTotalVec8; v += int(blockDim.x)) {
            const int lr = v / kVec8PerRow, rn = (v - lr * kVec8PerRow) * 8;
            const uint32_t gm = m_base + uint32_t(lr), gn = n_base + uint32_t(rn);
            if (!full_in_bounds && (gm >= M || gn >= N)) continue;

            const float* p_row = base_part + lr * BLOCK_N + rn;
            float4 s0 = *reinterpret_cast<const float4*>(p_row), s1 = *reinterpret_cast<const float4*>(p_row + 4);
            for (uint32_t k = 1u; k < split_k; ++k) {
                const float4* ps = reinterpret_cast<const float4*>(p_row + int64_t(k) * kTileElems);
                s0.x += ps[0].x; s0.y += ps[0].y; s0.z += ps[0].z; s0.w += ps[0].w;
                s1.x += ps[1].x; s1.y += ps[1].y; s1.z += ps[1].z; s1.w += ps[1].w;
            }
            const float sa = s_sa[lr];
            const float4 sb0 = *reinterpret_cast<const float4*>(s_sb + rn);
            const float4 sb1 = *reinterpret_cast<const float4*>(s_sb + rn + 4);
            const float vals[8] = {
                (s0.x * sa) * sb0.x, (s0.y * sa) * sb0.y, (s0.z * sa) * sb0.z, (s0.w * sa) * sb0.w,
                (s1.x * sa) * sb1.x, (s1.y * sa) * sb1.y, (s1.z * sa) * sb1.z, (s1.w * sa) * sb1.w};
            cutlass::bfloat16_t* dst = d_g + int64_t(gm) * stride_d_m + int64_t(gn);
            if (full_in_bounds || (aligned16 && gn + 8u <= N)) {
                uint4 packed;
                auto* bf2 = reinterpret_cast<__ppu_bfloat162*>(&packed);
                CUTLASS_PRAGMA_UNROLL
                for (int j = 0; j < 4; ++j) bf2[j] = DG_FLOATS2BF162_RN(vals[2 * j], vals[2 * j + 1]);
                *reinterpret_cast<uint4*>(dst) = packed;
            } else {
                for (uint32_t j = 0; j < 8u && gn + j < N; ++j) dst[j] = cutlass::bfloat16_t(vals[j]);
            }
        }
        if constexpr (!kGridStride) break;
    }
}

} // namespace deep_gemm

#pragma clang diagnostic pop
