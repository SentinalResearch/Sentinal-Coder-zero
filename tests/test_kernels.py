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
