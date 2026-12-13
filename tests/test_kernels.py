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


# ---------------------------------------------------------------- TEAL sparse decode kernels
def _teal_ref(x, W, thr):
    """what Sparsifier does: zero |x| < thr, then the plain matvec (W is (M, K))."""
    xs = torch.where(x.abs() < thr, torch.zeros_like(x), x)
    return W.float() @ xs.float()


def test_teal_gemv_plain_matches_masked_reference():
    from sentinal.kernels.teal_gemv import teal_gemv

    for M, K in ((100, 300), (2060, 1280), (1280, 8960)):  # odd sizes test the masks + split-K
        W = (torch.randn(M, K, device="cuda") * 0.02).to(torch.bfloat16)
        x = torch.randn(K, device="cuda", dtype=torch.bfloat16)
        for thr in (0.0, 0.5, 1.5):
            got = teal_gemv(x, W.t().contiguous(), torch.tensor([thr], device="cuda"))
            torch.testing.assert_close(got, _teal_ref(x, W, thr), atol=3e-2, rtol=2e-2)


def test_teal_gemv_rmsnorm_bias_matches_reference():
    from sentinal.kernels.teal_gemv import RMSNORM, teal_gemv

    K, M = 1280, 2060
    x = torch.randn(K, device="cuda", dtype=torch.bfloat16)
    wn = (torch.rand(K, device="cuda") + 0.5).to(torch.bfloat16)
    W = (torch.randn(M, K, device="cuda") * 0.02).to(torch.bfloat16)
    b = torch.randn(M, device="cuda", dtype=torch.bfloat16)
    xn = x.float() * torch.rsqrt(x.float().pow(2).mean() + 1e-6) * wn.float()
    thr = 0.4
    ref = _teal_ref(xn, W, thr) + b.float()
    got = teal_gemv(
        x, W.t().contiguous(), torch.tensor([thr], device="cuda"),
        mode=RMSNORM, norm_w=wn, eps=1e-6, bias=b,
    )  # fmt: skip
    torch.testing.assert_close(got, ref, atol=5e-2, rtol=2e-2)


def test_moe_teal_matches_masked_reference():
    import torch.nn.functional as F

    from sentinal.kernels.teal_gemv import moe_teal

    E, H, D = 16, 1120, 1280
    g = torch.randn(E, H, D, device="cuda", dtype=torch.bfloat16) * 0.02
    u = torch.randn(E, H, D, device="cuda", dtype=torch.bfloat16) * 0.02
    dn = torch.randn(E, D, H, device="cuda", dtype=torch.bfloat16) * 0.02
    x = torch.randn(D, device="cuda", dtype=torch.bfloat16)
    Wgu_t = torch.cat([g, u], 1).transpose(1, 2).contiguous()
    Wd_t = dn.transpose(1, 2).contiguous()
    thr_gu = torch.rand(E, device="cuda") * 0.8  # a different threshold per expert
    thr_dn = torch.rand(E, device="cuda") * 0.02
    for k in (8, 2, 1):
        idx = torch.randperm(E, device="cuda")[:k]
        w = torch.softmax(torch.randn(k, device="cuda"), 0)
        ref = torch.zeros(D, device="cuda")
        for i, e in enumerate(idx.tolist()):
            gg = _teal_ref(x, g[e], thr_gu[e])
            uu = _teal_ref(x, u[e], thr_gu[e])
            h = F.silu(gg) * uu
            ref += w[i] * _teal_ref(h, dn[e], thr_dn[e])
        got = moe_teal(x, Wgu_t, Wd_t, thr_gu, thr_dn, idx, w)
        torch.testing.assert_close(got, ref, atol=3e-2, rtol=3e-2)


def test_teal_kernel_skips_traffic_when_sparse():
    """With ~70% of the inputs dropped the kernel must be clearly faster than with none dropped.
    Several weight copies in rotation, so nothing stays in L2 (that would hide the traffic)."""
    from triton.testing import do_bench

    from sentinal.kernels.teal_gemv import teal_gemv

    K, M = 8960, 1280
    sets = [torch.randn(K, M, device="cuda", dtype=torch.bfloat16) for _ in range(6)]
    x = torch.randn(K, device="cuda", dtype=torch.bfloat16)
    zero, thr70 = torch.zeros(1, device="cuda"), torch.tensor([1.04], device="cuda")
    dense = do_bench(lambda: [teal_gemv(x, w, zero) for w in sets])
    sparse = do_bench(lambda: [teal_gemv(x, w, thr70) for w in sets])
    assert sparse < 0.8 * dense, f"no speed-up: dense {dense:.3f} ms vs sparse {sparse:.3f} ms"
