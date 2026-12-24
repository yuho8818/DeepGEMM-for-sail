#pragma once

#include <c10/core/DeviceGuard.h>
#include "../jit_kernels/impls/ppu0015/b64_projection.hpp"
#include "../utils/compatibility.hpp"
#include "../utils/layout.hpp"
#include <torch/extension.h>
#include "../jit_kernels/impls/ppu0010/einsum.hpp"
#include "gemm.hpp"

namespace deep_gemm::einsum {
using ConfigTuple = std::tuple<int, int, int, int, int, int, int, std::tuple<int, int, int>>;

extern "C" {

void int8_bmm(const torch::Tensor& a, const torch::Tensor& sfa,
              const torch::Tensor& b, const torch::Tensor& sfb,
              const torch::Tensor& d,
              const std::optional<torch::Tensor>& c,
              std::optional<std::tuple<int, int, int>> recipe,
              const std::string& compiled_dims = "",
              std::optional<ConfigTuple> configs = std::nullopt,
              const std::string& expr = "") {
    // Shape must be `[B, M, K] @ [B, N, K].T`
    DG_HOST_ASSERT(a.stride(-1) == 1 or a.stride(-2) == 1);
    DG_HOST_ASSERT(b.stride(-1) == 1 or b.stride(-2) == 1);
    DG_HOST_ASSERT(d.stride(-1) == 1);
    const auto& [batch_size, m, k] = get_shape<3>(a);
    const auto& [batch_size_, n, k_] = get_shape<3>(b);
    const auto& [batch_size__, m_, n_] = get_shape<3>(d);

    // Type and shape checks
    DG_HOST_ASSERT(batch_size == batch_size_ && batch_size_ == batch_size__);
    DG_HOST_ASSERT(m == m_ && n == n_ && k == k_);
    DG_HOST_ASSERT(a.scalar_type() == torch::kInt8 || a.scalar_type() == torch::kFloat8_e4m3fn);
    DG_HOST_ASSERT(b.scalar_type() == torch::kInt8 || b.scalar_type() == torch::kFloat8_e4m3fn);
    DG_HOST_ASSERT(a.scalar_type() == b.scalar_type());
    DG_HOST_ASSERT(d.scalar_type() == torch::kBFloat16 or d.scalar_type() == torch::kFloat);

    DG_HOST_ASSERT(not c.has_value());
    // Early return for trivial cases
    if (batch_size == 0 or gemm::early_return(m, n, k, d, c))
        return;
    // Channelwise scales cover the full K dimension.
    check_sf_layout(sfa, m, k, 1, k, batch_size, false, false, torch::kFloat32);
    check_sf_layout(sfb, n, k, 1, k, batch_size, false, false, torch::kFloat32);

    int8_bmm_impl(a, sfa, b, sfb, d, c, configs, expr);
}

void fp8_bmm(const torch::Tensor& a, const torch::Tensor& sfa,
             const torch::Tensor& b, const torch::Tensor& sfb,
             const torch::Tensor& d,
             const std::optional<torch::Tensor>& c,
             std::optional<std::tuple<int, int, int>> recipe,
             const std::string& compiled_dims = "",
             std::optional<ConfigTuple> configs = std::nullopt,
             const std::string& expr = "") {
    // Shape must be `[B, M, K] @ [B, N, K].T`
    DG_HOST_ASSERT(a.stride(-1) == 1 or a.stride(-2) == 1);
    DG_HOST_ASSERT(b.stride(-1) == 1 or b.stride(-2) == 1);
    DG_HOST_ASSERT(d.stride(-1) == 1);
    const auto& [batch_size, m, k] = get_shape<3>(a);
    const auto& [batch_size_, n, k_] = get_shape<3>(b);
    DG_HOST_ASSERT(a.scalar_type() == torch::kFloat8_e4m3fn);
    DG_HOST_ASSERT(b.scalar_type() == torch::kFloat8_e4m3fn);

    // Per-channel scale fallback
    if (sfa.sizes() == std::vector<int64_t>{batch_size, m, 1} &&
        sfb.sizes() == std::vector<int64_t>{batch_size_, n, 1}) {
        return int8_bmm(a, sfa, b, sfb, d, c, recipe, compiled_dims, configs, expr);
    }

    const auto& [batch_size__, m_, n_] = get_shape<3>(d);
    DG_HOST_ASSERT(batch_size == batch_size_ && batch_size_ == batch_size__);
    DG_HOST_ASSERT(m == m_ && n == n_ && k == k_);
    DG_HOST_ASSERT(sfa.scalar_type() == torch::kFloat32);
    DG_HOST_ASSERT(sfb.scalar_type() == torch::kFloat32);
    DG_HOST_ASSERT(d.scalar_type() == torch::kBFloat16 or d.scalar_type() == torch::kFloat);

    DG_HOST_ASSERT(not c.has_value());
    // Early return for trivial cases
    if (batch_size == 0 or gemm::early_return(m, n, k, d, c))
        return;

    // The PPU blockwise kernel uses a fixed (1, 128, 128) scale recipe.
    DG_HOST_ASSERT(recipe == std::make_tuple(1, 128, 128));
    const auto [gran_m, gran_n, gran_k] = recipe.value();
    check_sf_layout(sfa, m, k, gran_m, gran_k, batch_size, false, false, torch::kFloat32);
    check_sf_layout(sfb, n, k, gran_n, gran_k, batch_size, false, false, torch::kFloat32);
    fp8_bmm_impl(a, sfa, b, sfb, d, c, configs, expr);
}

void int8_einsum(const std::string& expr,
                 const std::pair<torch::Tensor, torch::Tensor>& a,
                 const std::pair<torch::Tensor, torch::Tensor>& b,
                 const torch::Tensor& d,
                 const std::optional<torch::Tensor>& c,
                 const std::tuple<int, int, int>& recipe) {
    // Some hardcoded Einstein sum kernels
    // const auto arch_major = device_runtime->get_arch_major();
    if (expr == "bhr,hdr->bhd") {
        // Permute dims to satisfy the order of (batch_size, m, n, k)
        // (batch_size, m, n, k): (h, b, d, r)
        const auto perm_a = a.first.permute({1, 0, 2});
        const auto perm_sfa = a.second.permute({1, 0, 2});
        const auto perm_d = d.permute({1, 0, 2});
        const auto perm_c = c.has_value() ? std::make_optional(c.value().permute({1, 0, 2})) : std::nullopt;
        int8_bmm(perm_a, perm_sfa, b.first, b.second, perm_d, perm_c, recipe, "nk", std::nullopt, expr);
    } else if (expr == "bhr,hdr->hbd") {
        const auto perm_a = a.first.permute({1, 0, 2});
        const auto perm_sfa = a.second.permute({1, 0, 2});
        int8_bmm(perm_a, perm_sfa, b.first, b.second, d, c, recipe, "nk", std::nullopt, expr);
    } else if (expr == "bhd,hdr->bhr") {
        throw std::runtime_error("bhd,hdr->bhr is not yet supported in PPU int8_einsum.");
    } else if (expr == "bhd,bhr->hdr") {
        throw std::runtime_error("bhd,bhr->hdr is not yet supported in PPU int8_einsum.");
    } else {
        throw std::runtime_error("unsupported expr expression: " + expr);
    }
}

void fp8_einsum(const std::string& expr,
                const std::pair<torch::Tensor, torch::Tensor>& a,
                const std::pair<torch::Tensor, torch::Tensor>& b,
                const torch::Tensor& d,
                const std::optional<torch::Tensor>& c,
                const std::tuple<int, int, int>& recipe) {
    // Some hardcoded Einstein sum kernels
    // const auto arch_major = device_runtime->get_arch_major();
    if (expr == "bhr,hdr->bhd") {
        // Permute dims to satisfy the order of (batch_size, m, n, k)
        // (batch_size, m, n, k): (h, b, d, r)
        const auto perm_a = a.first.permute({1, 0, 2});
        const auto perm_sfa = a.second.permute({1, 0, 2});
        const auto perm_d = d.permute({1, 0, 2});
        const auto perm_c = c.has_value() ? std::make_optional(c.value().permute({1, 0, 2})) : std::nullopt;
        fp8_bmm(perm_a, perm_sfa, b.first, b.second, perm_d, perm_c, recipe, "nk", std::nullopt, expr);
    } else if (expr == "bhr,hdr->hbd") {
        const auto perm_a = a.first.permute({1, 0, 2});
        const auto perm_sfa = a.second.permute({1, 0, 2});
        fp8_bmm(perm_a, perm_sfa, b.first, b.second, d, c, recipe, "nk", std::nullopt, expr);
    } else if (expr == "bhd,hdr->bhr") {
        throw std::runtime_error("bhd,hdr->bhr is not yet supported in PPU fp8_einsum.");
    } else if (expr == "bhd,bhr->hdr") {
        throw std::runtime_error("bhd,bhr->hdr is not yet supported in PPU fp8_einsum.");
    } else {
        throw std::runtime_error("unsupported expr expression: " + expr);
    }
}

}

// This opt-in interface takes the blocked weights produced by
// prepare_b64_projection_weights. Ordinary NK weights keep the existing API.
inline void fp8_decode_projection(const std::pair<torch::Tensor, torch::Tensor>& a,
                                  const std::pair<torch::Tensor, torch::Tensor>& b,
                                  const torch::Tensor& out) {
    const auto& [x, sx] = a;
    const auto& [w, sw] = b;
    for (const auto* t : {&x, &sx, &w, &sw, &out}) {
        TORCH_CHECK(t->is_cuda() && t->device() == x.device() && t->is_contiguous(),
                    "B64 projection requires contiguous tensors on one PPU");
        if (t != &out)
            TORCH_CHECK(!out.is_alias_of(*t), "B64 projection output must have separate storage");
    }
    const c10::DeviceGuard guard(x.device());
    TORCH_CHECK(sx.scalar_type() == torch::kFloat && sw.scalar_type() == torch::kFloat,
                "B64 projection requires FP32 row and channel scales");
    using Shape = std::vector<int64_t>;
    const bool grouped = w.sizes() == Shape({8, 4, 32, 256, 128});
    const bool w13 = w.sizes() == Shape({36, 40, 128, 128});
    TORCH_CHECK(grouped || w13 || w.sizes() == Shape({18, 5120, 128}) ||
                w.sizes() == Shape({64, 5120, 128}), "Invalid packed B64 projection weight shape");
    const int n = grouped ? 1024 : w13 ? 4608 : 5120;
    const int k = grouped ? 4096 : w13 ? 5120 : int(w.size(0)) * 128;
    TORCH_CHECK(x.dim() >= 1, "Expected a row dimension");
    const int64_t m = x.size(0);
    TORCH_CHECK(supports_decode_projection(m, k),
                "Unsupported packed projection row count");
    TORCH_CHECK(x.sizes() == (grouped ? Shape{m, 8, k} : Shape{m, k}) &&
                sx.sizes() == (grouped ? Shape{m, 8, 1} : Shape{m, 1}) &&
                sw.sizes() == (grouped ? Shape{8, n, 1} : Shape{n, 1}) &&
                out.sizes() == (grouped ? Shape{m, 8, n} : Shape{m, n}),
                "B64 projection input, scales or output do not match the weight");
    auto layout = [grouped](const torch::Tensor& t) { return grouped ? t.transpose(0, 1) : t; };
    TORCH_CHECK(try_b64_projection(layout(x), layout(sx), w, sw, layout(out), grouped ? 8 : 1,
                                  int(m), n, k, device_runtime->get_num_sms(),
                                  grouped ? "bhr,hdr->bhd" : "", true),
                "B64 projection needs a 39-CU ZW-M890P, aligned FP8 E4M3FN inputs and BF16 output");
}

inline void fp8_b64_projection(const std::pair<torch::Tensor, torch::Tensor>& a,
                              const std::pair<torch::Tensor, torch::Tensor>& b,
                              const torch::Tensor& out) {
    TORCH_CHECK(a.first.dim() && a.first.size(0) == 256, "Expected 256 rows");
    fp8_decode_projection(a, b, out);
}

static void register_apis(pybind11::module_& m) {
    m.def("fp8_decode_projection", &fp8_decode_projection, py::arg("a"), py::arg("b"), py::arg("out"));
    m.def("fp8_b64_projection", &fp8_b64_projection, py::arg("a"), py::arg("b"), py::arg("out"));
    m.def("fp8_einsum", &fp8_einsum, py::arg("expr"), py::arg("a"), py::arg("b"),
          py::arg("d"), py::arg("c") = std::nullopt, py::arg("recipe") = std::make_tuple(1, 128, 128));
    m.def("int8_einsum", &int8_einsum, py::arg("expr"), py::arg("a"), py::arg("b"),
          py::arg("d"), py::arg("c") = std::nullopt, py::arg("recipe") = std::make_tuple(1, 1, 128));
}

} // namespace deep_gemm::einsum
