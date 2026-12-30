"""Short packed shared-expert projections and partial row tiles."""

import unittest

import torch

import deep_gemm as dg


def _operand(rows, cols):
    values = torch.randn(rows, cols, device="cuda").to(torch.float8_e4m3fn)
    scales = torch.rand(rows, 1, device="cuda")
    return values, scales


class TestDraftPackedProjection(unittest.TestCase):
    @torch.inference_mode()
    def test_short_tiles(self):
        if not torch.cuda.is_available():
            self.skipTest("requires PPU")
        prop = torch.cuda.get_device_properties(0)
        if prop.multi_processor_count != 39 or torch.cuda.get_device_capability(0) != (
            8,
            9,
        ):
            self.skipTest("requires a supported 39-CU device")
        with torch.cuda.stream(torch.cuda.Stream()):
            for n, k in ((4608, 5120), (5120, 2304)):
                weight = _operand(n, k)
                packed = dg.prepare_b64_projection_weights(*weight)
                for m in (24, 48):
                    with self.subTest(m=m, k=k):
                        x, sx = _operand(m, k)
                        storage = torch.full(
                            (m + 16, n), 7, device="cuda", dtype=torch.bfloat16
                        )
                        out = storage[8:-8]
                        ref = torch.empty_like(out)
                        dg.fp8_decode_projection((x, sx), packed, out)
                        graph = torch.cuda.CUDAGraph()
                        with torch.cuda.graph(graph):
                            dg.fp8_decode_projection((x, sx), packed, out)
                        for _ in range(2):
                            sx.uniform_()
                            sx[-1] = 1
                            out.fill_(float("nan"))
                            graph.replay()
                            dg.fp8_gemm_nt((x, sx), weight, ref)
                            self.assertTrue(torch.equal(out, ref))
                            self.assertTrue((storage[:8] == 7).all().item())
                            self.assertTrue((storage[-8:] == 7).all().item())


if __name__ == "__main__":
    unittest.main()
