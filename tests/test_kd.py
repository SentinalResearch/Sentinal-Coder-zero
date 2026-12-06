import torch
import torch.nn.functional as F

from sentinal.train.kd import k_at, kd_loss, parse_k_schedule


def test_kd_loss_matches_torch_and_its_gradients():
    torch.manual_seed(0)
    N, D, V = 1300, 32, 500
    h = torch.randn(N, D, requires_grad=True)
    W = torch.randn(V, D, requires_grad=True)
    t, y = torch.randn(N, V), torch.randint(0, V, (N,))
    kl, ce = kd_loss(h, W, t, y, chunk=256)
    (kl + 0.1 * ce).backward()
    gh, gW = h.grad.clone(), W.grad.clone()
    h.grad = W.grad = None
    s = F.linear(h, W)
    ref = F.kl_div(
        s.log_softmax(-1), t.log_softmax(-1), log_target=True, reduction="batchmean"
    ) + 0.1 * F.cross_entropy(s, y)
    ref.backward()
    torch.testing.assert_close(kl + 0.1 * ce, ref, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(gh, h.grad, atol=1e-6, rtol=1e-5)
    torch.testing.assert_close(gW, W.grad, atol=1e-6, rtol=1e-5)


def test_k_schedule():
    s = parse_k_schedule("8:0,4:0.3")
    assert [k_at(s, i, 100) for i in (0, 29, 30, 99)] == [8, 8, 4, 4]
    assert k_at(parse_k_schedule("2:0"), 50, 100) == 2


def test_sparse_kd_equals_full_kd_when_all_tokens_kept():
    from sentinal.train.kd import sparse_kd_loss

    torch.manual_seed(0)
    N, D, V = 300, 16, 120
    h, W, t, y = (
        torch.randn(N, D),
        torch.randn(V, D),
        torch.randn(N, V) * 3,
        torch.randint(0, V, (N,)),
    )
    v, i = t.log_softmax(-1).topk(V, -1)
    kl_s, ce_s = sparse_kd_loss(h, W, v, i, y, chunk=64)
    kl_f, ce_f = kd_loss(h, W, t, y, chunk=64)
    torch.testing.assert_close(kl_s, kl_f, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(ce_s, ce_f)
