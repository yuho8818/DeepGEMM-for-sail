"""Regression tests for Cutlass3 FP8 PTPC large-M optimizations on PPU 1.5 (SM89)."""

from contextlib import contextmanager
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile

try:
    import pytest
except ImportError:
    pytest = None
import torch

import deep_gemm
from deep_gemm.testing import calc_diff
from deep_gemm.utils.math import per_custom_dims_cast_to_fp8


def _is_ppu1v5() -> bool:
    return torch.cuda.is_available() and torch.cuda.get_device_capability(0) == (8, 9)


def _skip_non_ppu1v5(fn):
    return pytest.mark.skipif(not _is_ppu1v5(), reason="PPU 1.5 (SM89) only")(fn) if pytest else fn


@contextmanager
def _restore_num_sms(sms=None):
    orig = deep_gemm.get_num_sms()
    try:
        if sms is not None:
            deep_gemm.set_num_sms(sms)
        yield torch.cuda.get_device_properties(0).multi_processor_count
    finally:
        deep_gemm.set_num_sms(orig)


def _make_case(spec, seed: int):
    gen = torch.Generator(device="cuda").manual_seed(seed)
    kind = spec[0]
    if kind in ("dense", "int8_dense"):
        _, m, n, k = spec
        if kind == "dense":
            aq, sa = per_custom_dims_cast_to_fp8(torch.randn((m, k), device="cuda", dtype=torch.bfloat16, generator=gen) * 0.25, (0,), keep_scale_dim=True)
            bq, sb = per_custom_dims_cast_to_fp8(torch.randn((n, k), device="cuda", dtype=torch.bfloat16, generator=gen) * 0.25, (0,), keep_scale_dim=True)
        else:
            aq = torch.randint(-64, 64, (m, k), device="cuda", dtype=torch.int8, generator=gen)
            bq = torch.randint(-64, 64, (n, k), device="cuda", dtype=torch.int8, generator=gen)
            sa = (torch.rand((m, 1), device="cuda", dtype=torch.float32, generator=gen) + 0.5) * 0.01
            sb = (torch.rand((n, 1), device="cuda", dtype=torch.float32, generator=gen) + 0.5) * 0.01
        ref = ((aq.float() * sa) @ (bq.float() * sb).T).to(torch.bfloat16)
        return (aq, sa), (bq, sb), ref, (m, n)

    _, h, b, d, r, expr = spec
    if kind == "einsum":
        aq, sa = per_custom_dims_cast_to_fp8(torch.randn((b, h, r), device="cuda", dtype=torch.bfloat16, generator=gen) * 0.25, (0, 1), keep_scale_dim=True)
        wq, sw = per_custom_dims_cast_to_fp8(torch.randn((h, d, r), device="cuda", dtype=torch.bfloat16, generator=gen) * 0.25, (0, 1), keep_scale_dim=True)
    else:
        aq = torch.randint(-64, 64, (b, h, r), device="cuda", dtype=torch.int8, generator=gen)
        wq = torch.randint(-64, 64, (h, d, r), device="cuda", dtype=torch.int8, generator=gen)
        sa = (torch.rand((b, h, 1), device="cuda", dtype=torch.float32, generator=gen) + 0.5) * 0.01
        sw = (torch.rand((h, d, 1), device="cuda", dtype=torch.float32, generator=gen) + 0.5) * 0.01
    ref = torch.einsum(expr, aq.float() * sa, wq.float() * sw).to(torch.bfloat16)
    return (aq, sa), (wq, sw), ref, ((b, h, d) if expr.endswith("->bhd") else (h, b, d))


def _run_case(spec, p0, p1, out):
    if spec[0] == "dense":
        deep_gemm.fp8_gemm_nt(p0, p1, out)
    elif spec[0] == "einsum":
        deep_gemm.fp8_einsum(spec[5], p0, p1, out)
    elif spec[0] == "int8_dense":
        deep_gemm.int8_gemm_nt(p0, p1, out)
    else:
        deep_gemm.int8_einsum(spec[5], p0, p1, out)


def _assert_accuracy(specs, base_seed: int, tol: float = 1e-4, guard_row: bool = False):
    sentinel = torch.tensor(7.0, device="cuda", dtype=torch.bfloat16)
    for idx, spec in enumerate(specs):
        p0, p1, ref, shape = _make_case(spec, base_seed + idx)
        if guard_row:
            buf = torch.full((shape[0] + 1, shape[1]), 7.0, device="cuda", dtype=torch.bfloat16)
            out = buf[:shape[0]]
        else:
            out = torch.full(shape, float("nan"), device="cuda", dtype=torch.bfloat16)
        _run_case(spec, p0, p1, out)
        torch.cuda.synchronize()
        assert torch.isfinite(out).all() and calc_diff(out, ref) <= tol, f"Accuracy fail for {spec}"
        if guard_row:
            assert torch.all(buf[shape[0]] == sentinel), f"Guard row clobbered for {spec}"


_SHOW_LOG_PAT = re.compile(
    r"\[(DenseGemm_INT8|BatchDenseGemm_INT8):\]\s*"
    r"group:(\d+), problem:\[(\d+), (\d+), (\d+)\]\s*"
    r"num_sms:(\d+), max_active_tb_num:(\d+), threadblock_count:(\d+)\s*"
    r"ThreadblockShape\[(\d+), (\d+), (\d+)\], WarpShape\[(\d+), (\d+), (\d+)\], "
    r"num_stages:(\d+), s2:(\d+), ov:(\d+), streamk:(\d+)", re.MULTILINE)

# 39-SM fixtures covering every Tail-Only Split-K factor split_k = 2..8
_SPLITK_FACTOR_CASES = [
    ((512, 7168, 16384), 2),
    ((512, 6656, 8192), 3),
    ((512, 6144, 8192), 4),
    ((512, 5888, 8192), 5),
    ((513, 3840, 8192), 6),
    ((769, 2568, 8192), 7),
    ((512, 5120, 8192), 8),
]


def _parse_show_log(out: str):
    return {
        (m[1], int(m[2]), int(m[3]), int(m[4]), int(m[5])): dict(
            grid=int(m[8]), bm=int(m[9]), bn=int(m[10]), bk=int(m[11]),
            wk=int(m[14]), stages=int(m[15]), s2=int(m[16]), ov=int(m[17]), streamk=int(m[18]))
        for m in _SHOW_LOG_PAT.finditer(out)
    }


def _expected_splitk(m: int, n: int, k: int, r: dict) -> int:
    tiles = ((m + r["bm"] - 1) // r["bm"]) * ((n + r["bn"] - 1) // r["bn"])
    tail = tiles % r["grid"]
    k_tiles = k // r["bk"]
    if tail == 0 or k_tiles < 2 * r["stages"]:
        return 1
    s = min(8, r["grid"] // tail, k_tiles // r["stages"])
    return s if s >= 2 else 1


@_skip_non_ppu1v5
def test_tail_splitk_dense_accuracy():
    with _restore_num_sms() as phys_sms:
        deep_gemm.set_num_sms(phys_sms)
        if phys_sms == 39:
            env = {**os.environ, "show_log": "1"}
            env.pop("HGGC_WARM_UP", None)
            out = subprocess.run([sys.executable, "-u", str(Path(__file__).resolve()), "--probe-splitk-factors"],
                                 env=env, capture_output=True, text=True, check=True).stdout
            recs = _parse_show_log(out)
            for (m, n, k), exp_sk in _SPLITK_FACTOR_CASES:
                r = recs[("DenseGemm_INT8", 1, m, n, k)]
                assert (r["bm"], r["bn"], r["bk"], r["grid"], r["ov"], r["streamk"]) == (256, 256, 128, 39, 1, 1), r
                assert _expected_splitk(m, n, k, r) == exp_sk, f"Expected split_k={exp_sk} for {(m, n, k)}, got {r}"

        shapes = [s for s, _ in _SPLITK_FACTOR_CASES] + [
            (512, 5120, 15360), (1024, 5120, 15360), (768, 5120, 8192),
            # Additional odd-M and unaligned-even-N boundaries inside Tail-Only Split-K + fixup
            (513, 3336, 8192), (512, 5128, 8192),
        ]
        _assert_accuracy([("dense", *s) for s in shapes], 100, guard_row=True)

        # Sequential scaling (acc * sa) * sb: zero accumulator with finite 1e20 scales must stay 0, never NaN
        for spec in (("dense", 256, 32768, 1280), ("dense", 512, 5120, 8192),
                     ("einsum", 8, 1024, 1024, 4096, "bhr,hdr->bhd")):
            if spec[0] == "dense":
                _, m, n, k = spec
                p0 = (torch.zeros((m, k), device="cuda", dtype=torch.float8_e4m3fn),
                      torch.full((m, 1), 1e20, device="cuda", dtype=torch.float32))
                p1 = (torch.zeros((n, k), device="cuda", dtype=torch.float8_e4m3fn),
                      torch.full((n, 1), 1e20, device="cuda", dtype=torch.float32))
                out = torch.full((m, n), float("nan"), device="cuda", dtype=torch.bfloat16)
            else:
                _, h, b, d, r_dim, _ = spec
                p0 = (torch.zeros((b, h, r_dim), device="cuda", dtype=torch.float8_e4m3fn),
                      torch.full((b, h, 1), 1e20, device="cuda", dtype=torch.float32))
                p1 = (torch.zeros((h, d, r_dim), device="cuda", dtype=torch.float8_e4m3fn),
                      torch.full((h, d, 1), 1e20, device="cuda", dtype=torch.float32))
                out = torch.full((b, h, d), float("nan"), device="cuda", dtype=torch.bfloat16)
            _run_case(spec, p0, p1, out)
            torch.cuda.synchronize()
            assert torch.isfinite(out).all() and (out == 0).all(), f"Overflow/NaN on zero-acc 1e20 scale for {spec}"


@_skip_non_ppu1v5
def test_large_m_lut_s2_and_warp_on_k_accuracy():
    with _restore_num_sms() as phys_sms:
        deep_gemm.set_num_sms(phys_sms)
        shapes = [
            # DenseS2Opt & non-power-of-2 39-SM LUT tiles
            (192, 32768, 1280), (192, 5120, 8192), (256, 5120, 2304), (256, 5120, 8192),
            (256, 32768, 1280), (512, 4608, 5120), (512, 5120, 2304), (1024, 5120, 8192),
            # WarpOnK=2
            (384, 64, 5120), (768, 64, 5120), (1024, 64, 5120),
            # Single-wave general shapes (ov:0 gate)
            (128, 4096, 1280), (256, 1792, 5120), (512, 2112, 7168), (257, 4104, 4096),
        ]
        _assert_accuracy([("dense", *s) for s in shapes], 200)


@_skip_non_ppu1v5
def test_batch_dense_and_tail_splitk_einsum_accuracy():
    with _restore_num_sms() as phys_sms:
        deep_gemm.set_num_sms(phys_sms)
        cases = [(8, 512, 1024, 4096), (8, 768, 1024, 4096), (8, 1024, 1024, 4096),
                 (8, 513, 1032, 4096), (8, 1024, 1032, 4096)]
        specs = [("einsum", *c, expr) for expr in ("bhr,hdr->bhd", "bhr,hdr->hbd") for c in cases]
        _assert_accuracy(specs, 300)


@_skip_non_ppu1v5
def test_cuda_graph_replay_updated_inputs():
    with _restore_num_sms() as phys_sms:
        deep_gemm.set_num_sms(phys_sms)
        specs = [
            ("dense", 512, 5120, 8192), ("dense", 256, 32768, 1280),
            ("einsum", 8, 1024, 1024, 4096, "bhr,hdr->bhd"),
            ("einsum", 8, 1024, 1024, 4096, "bhr,hdr->hbd"),
        ]
        slots = []
        for idx, spec in enumerate(specs):
            p0, p1, _, shape = _make_case(spec, 400 + idx)
            slots.append((spec, p0, p1, torch.empty(shape, device="cuda", dtype=torch.bfloat16)))
        launch = lambda: [_run_case(*slot) for slot in slots]
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            launch()
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            launch()
        torch.cuda.synchronize()

        for seed in (410, 411, 412):
            refs = []
            for idx, (spec, (a, sa), (b, sb), out) in enumerate(slots):
                (na, nsa), (nb, nsb), ref, _ = _make_case(spec, seed + idx * 20)
                a.copy_(na); sa.copy_(nsa); b.copy_(nb); sb.copy_(nsb); out.fill_(float("nan"))
                refs.append(ref)
            graph.replay()
            torch.cuda.synchronize()
            g_outs = [out.clone() for *_, out in slots]
            for (spec, _, _, out), g_out, ref in zip(slots, g_outs, refs):
                assert torch.isfinite(g_out).all() and calc_diff(g_out, ref) <= 1e-4, f"Graph acc fail: {spec}"
                out.fill_(float("nan"))
            launch()
            torch.cuda.synchronize()
            for (spec, _, _, out), g_out in zip(slots, g_outs):
                assert torch.equal(g_out, out), f"Graph/eager mismatch for {spec}"


@_skip_non_ppu1v5
def test_cold_graph_capture_tail_splitk():
    worker = r'''
import json, os, sys
from pathlib import Path
import torch, deep_gemm as dg
from deep_gemm.utils.math import per_custom_dims_cast_to_fp8

phase, cache = sys.argv[1], Path(os.environ["DG_JIT_CACHE_DIR"])
manifest = cache / "target.json"
bins = lambda: {str(p.relative_to(cache)) for p in cache.rglob("kernel.hgbin")}

def make_in(seed):
    g = torch.Generator().manual_seed(seed)
    aq, sa = per_custom_dims_cast_to_fp8(torch.randn((512, 8192), generator=g).bfloat16() * 0.25, (0,), keep_scale_dim=True)
    bq, sb = per_custom_dims_cast_to_fp8(torch.randn((5120, 8192), generator=g).bfloat16() * 0.25, (0,), keep_scale_dim=True)
    return (aq, sa, bq, sb), (aq.float() * sa) @ (bq.float() * sb).T

def check(act, ref):
    assert torch.isfinite(act).all()
    a, r = act.double(), ref.double()
    diff = ((a - r).square().sum() / (a.square() + r.square()).sum()).item()
    assert diff < 1e-4, diff
    return diff

cpu_in, ref = make_in(185)
dev_in = [t.to("cuda") for t in cpu_in]
out = torch.empty((512, 5120), dtype=torch.bfloat16, device="cuda")

if phase == "seed":
    assert not bins()
    dg.fp8_gemm_nt((dev_in[0], dev_in[1]), (dev_in[2], dev_in[3]), out)
    torch.cuda.synchronize()
    check(out.cpu(), ref)
    b = bins()
    assert len(b) >= 2, f"Expected main GEMM + fixup kernels, got {b}"
    manifest.write_text(json.dumps(sorted(b)))
    sys.exit(0)

seeded = set(json.loads(manifest.read_text())) if phase == "disk" else set()
assert bins() == seeded
stream = torch.cuda.Stream()
stream.wait_stream(torch.cuda.current_stream())
with torch.cuda.stream(stream):
    dg.bf16_gemm_nt(torch.ones((64, 128), dtype=torch.bfloat16, device="cuda"),
                    torch.ones((128, 128), dtype=torch.bfloat16, device="cuda"),
                    torch.empty((64, 128), dtype=torch.bfloat16, device="cuda"))
torch.cuda.synchronize()
before = bins()
assert before - seeded

g = torch.cuda.CUDAGraph()
with torch.cuda.graph(g, stream=stream):
    dg.fp8_gemm_nt((dev_in[0], dev_in[1]), (dev_in[2], dev_in[3]), out)
after = bins()
assert (len(after - before) >= 2) if phase == "empty" else (after == before)

for seed in (185, 186, 901):
    ci, r = make_in(seed)
    for dst, src in zip(dev_in, ci):
        dst.copy_(src)
    out.fill_(float("nan")); torch.cuda.synchronize()
    g.replay(); torch.cuda.synchronize()
    act = out.cpu(); diff = check(act, r)
    out.fill_(float("nan"))
    dg.fp8_gemm_nt((dev_in[0], dev_in[1]), (dev_in[2], dev_in[3]), out)
    torch.cuda.synchronize()
    assert torch.equal(act, out.cpu()), "Graph/eager mismatch"
    print(json.dumps(dict(kind="fp8-tail-splitk-512x5120x8192", cache_state=phase, seed=seed, diff=diff, exact=True)), flush=True)
'''
    with tempfile.TemporaryDirectory(prefix="cold_graph_splitk_") as td:
        for state in ("empty", "disk"):
            env = {k: v for k, v in os.environ.items()
                   if (not k.startswith("DG_") or k in ("DG_JIT_HGCC_COMPILER", "DG_HGCC_COMPILER")) and k != "HGGC_WARM_UP"}
            env.update(DG_JIT_CACHE_DIR=str(Path(td) / state), DG_JIT_USE_HGRTC="0", OMP_NUM_THREADS="1")
            if state == "disk":
                subprocess.run([sys.executable, "-c", worker, "seed"], env=env, check=True)
            subprocess.run([sys.executable, "-c", worker, state], env=env, check=True)


@_skip_non_ppu1v5
def test_restricted_sm_and_two_stream_coresidency():
    with _restore_num_sms() as phys_sms:
        sms_list = sorted({6, 15, min(33, phys_sms), phys_sms})
        specs = [
            ("dense", 512, 5120, 8192), ("dense", 256, 5120, 2304), ("dense", 384, 64, 5120),
            ("einsum", 8, 1024, 1024, 4096, "bhr,hdr->bhd"),
            ("einsum", 8, 1024, 1024, 4096, "bhr,hdr->hbd"),
        ]
        for idx, spec in enumerate(specs):
            p0, p1, ref, shape = _make_case(spec, 500 + idx)
            out = torch.empty(shape, device="cuda", dtype=torch.bfloat16)
            for sms in sms_list:
                deep_gemm.set_num_sms(sms); out.fill_(float("nan"))
                _run_case(spec, p0, p1, out); torch.cuda.synchronize()
                assert torch.isfinite(out).all() and calc_diff(out, ref) <= 1e-4, f"Fail {spec} sms={sms}"

        # Two-stream co-residency in both directions
        a1, b1, ref1, s1 = _make_case(("dense", 512, 5120, 8192), 550)
        a2, b2, ref2, s2 = _make_case(("dense", 256, 5120, 2304), 551)
        o1, o2 = torch.empty(s1, device="cuda", dtype=torch.bfloat16), torch.empty(s2, device="cuda", dtype=torch.bfloat16)
        s_a, s_b = torch.cuda.Stream(), torch.cuda.Stream()
        s_a.wait_stream(torch.cuda.current_stream()); s_b.wait_stream(torch.cuda.current_stream())
        for sms_pair in ((6, phys_sms - 6), (phys_sms - 6, 6)):
            for _ in range(10):
                with torch.cuda.stream(s_a):
                    deep_gemm.set_num_sms(sms_pair[0]); deep_gemm.fp8_gemm_nt(a2, b2, o2)
                with torch.cuda.stream(s_b):
                    deep_gemm.set_num_sms(sms_pair[1]); deep_gemm.fp8_gemm_nt(a1, b1, o1)
            torch.cuda.synchronize()
            assert calc_diff(o1, ref1) <= 1e-4 and calc_diff(o2, ref2) <= 1e-4


@_skip_non_ppu1v5
def test_target_path_dispatch_show_log_and_compile_only():
    script = str(Path(__file__).resolve())
    env = {**os.environ, "show_log": "1", "PPU_LIB_SHOW_PARAMS": "1"}
    env.pop("HGGC_WARM_UP", None)
    out = subprocess.run([sys.executable, "-u", script, "--probe-show-log"],
                         env=env, capture_output=True, text=True, check=True).stdout
    recs = _parse_show_log(out)
    if torch.cuda.get_device_properties(0).multi_processor_count == 39:
        r = recs[("DenseGemm_INT8", 1, 512, 5120, 8192)]
        assert (r["bm"], r["bn"], r["bk"], r["ov"], r["streamk"], r["grid"]) == (256, 256, 128, 1, 1, 39), r
        r = recs[("DenseGemm_INT8", 1, 512, 7168, 16384)]
        assert (r["ov"], r["streamk"], r["grid"]) == (1, 1, 39), r
        r = recs[("DenseGemm_INT8", 1, 256, 32768, 1280)]
        assert r["s2"] == 1 and r["streamk"] == 0, r
        r = recs[("DenseGemm_INT8", 1, 384, 64, 5120)]
        assert (r["wk"], r["bk"], r["s2"], r["ov"], r["streamk"]) == (256, 512, 1, 0, 0), r
        r = recs[("DenseGemm_INT8", 1, 256, 1792, 5120)]
        assert (r["ov"], r["streamk"]) == (0, 0), f"Single-wave shape must not enable overlap: {r}"
        r = recs[("BatchDenseGemm_INT8", 8, 1024, 1024, 4096)]
        assert (r["ov"], r["streamk"], r["grid"]) == (1, 1, 39), r

    assert "DenseGemm,data_type:fp8," in out and "quant_type:channel" in out
    assert "BatchGemm,data_type:fp8," in out and "expr:bhr,hdr->bhd" in out
    env_wu = {**env, "HGGC_WARM_UP": "1"}; env_wu.pop("PPU_LIB_SHOW_PARAMS", None)
    subprocess.run([sys.executable, "-u", script, "--probe-show-log"], env=env_wu, capture_output=True, text=True, check=True)


@_skip_non_ppu1v5
def test_int8_isolation_and_fallback_contracts():
    from deep_gemm.utils import SMEM_CONFIG_UNUSED

    # 1. M=0 no-op
    deep_gemm.fp8_gemm_nt(
        (torch.empty((0, 256), device="cuda", dtype=torch.float8_e4m3fn), torch.empty((0, 1), device="cuda", dtype=torch.float32)),
        (torch.empty((128, 256), device="cuda", dtype=torch.float8_e4m3fn), torch.empty((128, 1), device="cuda", dtype=torch.float32)),
        torch.empty((0, 128), device="cuda", dtype=torch.bfloat16))

    # 2. Explicit configs bypasses LUT and Tail-Only Split-K; 3. INT8 accuracy & strict isolation
    with _restore_num_sms() as phys_sms:
        ap, bp, ref, shape = _make_case(("dense", 512, 5120, 8192), 601)
        out = torch.empty(shape, device="cuda", dtype=torch.bfloat16)
        deep_gemm.fp8_gemm_nt(ap, bp, out, configs=(phys_sms, 128, 128, 128, 32, 64, 3, SMEM_CONFIG_UNUSED))
        torch.cuda.synchronize()
        assert torch.isfinite(out).all() and calc_diff(out, ref) <= 1e-4
        _assert_accuracy([("int8_dense", 512, 5120, 8192), ("int8_dense", 256, 5120, 2304),
                          ("int8_einsum", 8, 512, 1024, 4096, "bhr,hdr->bhd")], 610, tol=1e-3)

    env = {**os.environ, "show_log": "1"}; env.pop("HGGC_WARM_UP", None)
    out_log = subprocess.run([sys.executable, "-u", str(Path(__file__).resolve()), "--probe-int8-isolation"],
                             env=env, capture_output=True, text=True, check=True).stdout
    assert "streamk:1" not in out_log and "ov:1" not in out_log, f"INT8 or explicit configs leaked into overlap/splitk:\n{out_log}"
    assert "[BatchDenseGemm_INT8:]" not in out_log and "[BatchGemm_INT8:]" in out_log, f"INT8 einsum leaked:\n{out_log}"


def _run_probe(specs, seed: int):
    with _restore_num_sms() as phys_sms:
        deep_gemm.set_num_sms(phys_sms)
        for spec in specs:
            p0, p1, _, shape = _make_case(spec, seed)
            _run_case(spec, p0, p1, torch.empty(shape, device="cuda", dtype=torch.bfloat16))
        torch.cuda.synchronize()


if __name__ == "__main__":
    if "--probe-splitk-factors" in sys.argv:
        _run_probe([("dense", *s) for s, _ in _SPLITK_FACTOR_CASES], 705)
    elif "--probe-show-log" in sys.argv:
        _run_probe([
            ("dense", 512, 5120, 8192), ("dense", 512, 7168, 16384), ("dense", 256, 32768, 1280),
            ("dense", 384, 64, 5120), ("dense", 256, 1792, 5120), ("einsum", 8, 1024, 1024, 4096, "bhr,hdr->bhd"),
        ], 700)
    elif "--probe-int8-isolation" in sys.argv:
        from deep_gemm.utils import SMEM_CONFIG_UNUSED
        with _restore_num_sms() as phys_sms:
            deep_gemm.set_num_sms(phys_sms)
            ap, bp, _, shape = _make_case(("dense", 512, 5120, 8192), 711)
            deep_gemm.fp8_gemm_nt(ap, bp, torch.empty(shape, device="cuda", dtype=torch.bfloat16),
                                  configs=(phys_sms, 128, 128, 128, 32, 64, 3, SMEM_CONFIG_UNUSED))
        _run_probe([
            ("int8_dense", 512, 5120, 8192), ("int8_dense", 256, 5120, 2304),
            ("int8_einsum", 8, 512, 1024, 4096, "bhr,hdr->bhd"),
        ], 710)
    elif pytest is not None:
        raise SystemExit(pytest.main([__file__, "-v", "-s"]))
    elif _is_ppu1v5():
        for name, fn in list(globals().items()):
            if name.startswith("test_") and callable(fn):
                print(f"RUN  {name} ...", flush=True)
                fn()
                print(f"PASS {name}", flush=True)
