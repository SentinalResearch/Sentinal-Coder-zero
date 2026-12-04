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


def test_attn_decode_matches_reference():
    import math

    from sentinal.kernels.attn_decode import attn_decode

    H, KV, hd, L = 12, 2, 128, 600
    K = torch.randn(KV, L, hd, device="cuda", dtype=torch.bfloat16)
    V = torch.randn(KV, L, hd, device="cuda", dtype=torch.bfloat16)
    q = torch.randn(H, hd, device="cuda", dtype=torch.bfloat16)
    for pos, win in ((0, 0), (299, 0), (599, 0), (450, 100)):
        out = attn_decode(q, K, V, torch.tensor([pos], device="cuda"), window=win)
        lo = max(0, pos + 1 - win) if win else 0
        Kr = K.float().repeat_interleave(H // KV, 0)[:, lo : pos + 1]
        Vr = V.float().repeat_interleave(H // KV, 0)[:, lo : pos + 1]
        att = torch.softmax((q.float()[:, None] * Kr).sum(-1) / math.sqrt(hd), -1)
        ref = (att[:, :, None] * Vr).sum(1)
        torch.testing.assert_close(out.float(), ref, atol=2e-2, rtol=2e-2)


def test_norm_gemv_matches_reference():
    import torch.nn.functional as F

    from sentinal.kernels.norm_gemv import norm_gemv

    x = torch.randn(1280, device="cuda", dtype=torch.bfloat16)
    wn = (torch.rand(1280, device="cuda") + 0.5).to(torch.bfloat16)
    W = (torch.randn(2060, 1280, device="cuda") * 0.02).to(torch.bfloat16)
    b = torch.randn(2060, device="cuda", dtype=torch.bfloat16)
    xn = x.float() * torch.rsqrt(x.float().pow(2).mean() + 1e-6) * wn.float()
    ref = F.linear(xn, W.float(), b.float())
    torch.testing.assert_close(norm_gemv(x, wn, 1e-6, W, b).float(), ref, atol=3e-2, rtol=2e-2)
