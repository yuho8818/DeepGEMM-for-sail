#pragma once

#include <cstring>
#include <torch/extension.h>
#include <deep_gemm/common/profiling_interface.cuh>
#include "../../../jit/compiler.hpp"
#include "../../../jit/kernel_runtime.hpp"

namespace deep_gemm {

inline bool supports_decode_projection(int64_t m, int k) {
    if (m == 32 || m == 64 || m == 96 || m == 128 || m == 256)
        return true;
    if (m == 24 || m == 48 || m == 192)
        return k == 5120 || k == 2304;
    return k == 2304 && (m == 512 || m == 768 || m == 1024);
}

class B64ProjectionRuntime final : public LaunchRuntime<B64ProjectionRuntime> {
public:
    struct Args {
        LaunchArgs launch_args;
        int k;
        const void *a, *b;
        const float *sa, *sb;
        void* out;
        bool packed;
        int m, wm, wn;
    };

    static auto compile_key(const Args& args) { return std::make_tuple(args.k, args.packed, args.m, args.wm, args.wn); }

    static const char* kernel_name(bool packed) {
        return packed ? "fp8_dense_gemm_wi_b64_packed" : "fp8_dense_gemm_wi_b64";
    }

    static std::string generate_impl(const Args& args) {
        if (args.m != 256) {
            const auto body = args.m < 256
                ? fmt::format("short_projection<{}, {}, {}, {}>(a, sa, b, sb, d, smem);",
                              args.m, args.k, args.wm, args.wn)
                : R"(
    const int row = blockIdx.y * 256;
    b64_projection<2304, true>(a + row * 2304, sa + row, b, sb, d + row * 5120, smem);)";
            return fmt::format(R"(
#include <deep_gemm/impls/b64_projection.cuh>
using namespace deep_gemm::decode_projection;
extern "C" __global__ __launch_bounds__({}{})
void {}(const ProjectionFp8* a, const float* sa,
        const ProjectionFp8* b, const float* sb, ProjectionBf16* d) {{
    extern __shared__ __align__(128) char smem[];
    {}
}}
)", args.launch_args.block_dim.x, args.m > 256 && args.k == 2304 ? ", 2" : "",
                kernel_name(true), body);
        }
        return fmt::format(R"(
#include <deep_gemm/impls/b64_projection.cuh>
using namespace deep_gemm::decode_projection;
extern "C" __global__ __launch_bounds__({1})
void {3}(const ProjectionFp8* a, const float* sa,
        const ProjectionFp8* b, const float* sb, ProjectionBf16* d) {{
    extern __shared__ __align__(128) char smem[];
    b64_projection<{0}, {2}>(a, sa, b, sb, d, smem);
}}
)", args.k, args.k == 2304 ? "256, 2" : "512", args.packed ? "true" : "false", kernel_name(args.packed));
    }

    static void launch_impl(const KernelHandle& kernel, LaunchConfigHandle config, const Args& args) {
        DG_HGGC_UNIFIED_CHECK(launch_kernel(kernel, config, args.a, args.sa, args.b, args.sb, args.out));
    }
};

// K uniquely identifies each of these exact shapes. Keep explicit configs,
// external tuning tables and all other layouts on the general dispatcher.
inline bool try_b64_projection(const torch::Tensor& a, const torch::Tensor& sa,
        const torch::Tensor& b, const torch::Tensor& sb, const torch::Tensor& d,
        int groups, int m, int n, int k, int sms, const std::string& expr = "", bool packed = false) {
    if (m != 256 && (!packed || !supports_decode_projection(m, k)))
        return false;
    if (sms != 39 || a.scalar_type() != torch::kFloat8_e4m3fn ||
        b.scalar_type() != torch::kFloat8_e4m3fn || d.scalar_type() != torch::kBFloat16 ||
        !b.is_contiguous() || !sb.is_contiguous())
        return false;
    const bool grouped = groups == 8 && n == 1024 && k == 4096 && expr == "bhr,hdr->bhd";
    if (grouped) {
        if (!a.transpose(0, 1).is_contiguous() || !sa.transpose(0, 1).is_contiguous() ||
            !d.transpose(0, 1).is_contiguous())
            return false;
    } else if (groups != 1 || !expr.empty() || !a.is_contiguous() ||
               !sa.is_contiguous() || !d.is_contiguous() ||
               !((n == 4608 && k == 5120) || (n == 5120 && (k == 8192 || k == 2304)))) {
        return false;
    }
    const auto prop = device_runtime->get_prop();
    if (prop->multiProcessorCount != 39 || std::strcmp(prop->name, "ZW-M890P") != 0 ||
        (reinterpret_cast<uintptr_t>(a.data_ptr()) | reinterpret_cast<uintptr_t>(b.data_ptr()) |
         reinterpret_cast<uintptr_t>(d.data_ptr())) % 16 != 0)
        return false;

    int wm = 0, wn = 0;
    const auto launch = [&]() -> LaunchArgs {
        if (m < 256) {
            const int bn = k == 4096 ? 256 : 128;
            if (k == 4096 || k == 5120) {
                wm = (m >= 128 || (k == 4096 && m == 96)) ? 32 : 16;
                wn = 64;
            } else if (k == 8192) {
                wm = m == 96 ? 32 : m / 2;
                wn = m == 96 ? 64 : 32;
            } else {
                wm = (m == 48 || m == 64) ? 16 : m == 128 ? 64 : 32;
                wn = m == 64 ? 64 : 32;
            }
            const int tile_m = m == 24 ? 32 : m;
            return {dim3(k == 4096 ? 32 : k == 5120 ? 36 : 40),
                    dim3(32 * (tile_m / wm) * (bn / wn)), (tile_m + bn) * 128 * (k == 2304 ? 3 : 4)};
        }
        switch (k) {
            case 4096: return {dim3(32), dim3(512), (256 + 256) * 128 * 4};
            case 5120: return {dim3(36), dim3(512), (256 + 128) * 128 * 4};
            case 2304: return {dim3(78, m / 256), dim3(256), (256 + 80) * 128 * 3};
            default:   return {dim3(39), dim3(512), (256 + 144) * 128 * 4};
        }
    }();
    using Runtime = B64ProjectionRuntime;
    Runtime::Args args{launch, k,
                       a.data_ptr(), b.data_ptr(), sa.data_ptr<float>(), sb.data_ptr<float>(), d.data_ptr(), packed, m, wm, wn};
    auto kernel = compiler->build_cached<Runtime>(Runtime::kernel_name(packed), args);
    DgProfParam profile;
    if (profiling_enabled()) {
        profile.set_params(grouped ? GemmType::Batched : GemmType::Normal, false,
                           "fp8", groups, m, n, k, 0, nullptr, current_stream());
        profile.add_params("quant_type", "channel");
        if (grouped) profile.add_params("expr", expr);
    }
    auto guard = show_gemm_ut(profile);
    Runtime::launch(kernel, args);
    return true;
}

} // namespace deep_gemm
