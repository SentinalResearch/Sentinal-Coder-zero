import pytest
import torch

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="kernels need a GPU")


def test_gemv_matches_torch():
    from sentinal.kernels.gemv import gemv

    for M, K in ((100, 300), (1280, 1120), (8960, 1280)):  # odd sizes test the masks
        W = torch.randn(M, K, device="cuda", dtype=torch.bfloat16)
        x = torch.randn(K, device="cuda", dtype=torch.bfloat16)
        ref = (W.float() @ x.float()).to(torch.bfloat16)
        torch.testing.assert_close(gemv(W, x), ref, atol=0.1, rtol=0.02)


def test_moe_decode_matches_gather():
    import torch.nn.functional as F

    from sentinal.kernels.moe_decode import moe_decode

    E, H, D = 16, 1120, 1280  # Coder-0 expert shapes
    g = torch.randn(E, H, D, device="cuda", dtype=torch.bfloat16) * 0.02
    u = torch.randn(E, H, D, device="cuda", dtype=torch.bfloat16) * 0.02
    dn = torch.randn(E, D, H, device="cuda", dtype=torch.bfloat16) * 0.02
    x = torch.randn(D, device="cuda", dtype=torch.bfloat16)
    for k in (8, 2):
        idx = torch.randperm(E, device="cuda")[:k]
        w = torch.softmax(torch.randn(k, device="cuda"), 0)
        ref = sum(
            w[i] * (dn[e].float() @ (F.silu(g[e].float() @ x.float()) * (u[e].float() @ x.float())))
            for i, e in enumerate(idx.tolist())
        )
        torch.testing.assert_close(
            moe_decode(x, g, u, dn, idx, w).float(), ref, atol=2e-2, rtol=2e-2
        )
