"""Switch a TEAL-calibrated model to the sparse decode kernels (kernels/teal_gemv.py).

The kernels need weights stored transposed, so a skipped input is one contiguous row to skip.
install() re-lays-out each sparsified weight ONCE and points the modules' weights at views of the
new copy: nothing is stored twice, and the plain PyTorch path (prefill, training, the hook-based
simulation in sparse/teal.py) keeps working unchanged.

A site is only switched when its sparsity level is > 0, so unsparsified parts keep the existing
(already fast) kernels. Thresholds come from the calibrated Sparsifier and live on the GPU.
"""

from __future__ import annotations

from types import SimpleNamespace

import torch


def _T(values, dev) -> torch.Tensor:
    return torch.tensor(values, dtype=torch.float32, device=dev)


@torch.no_grad()
def _install_qkv(attn, thr: float) -> None:
    lins = [attn.q_proj, attn.k_proj, attn.v_proj] + (
        [attn.gate_proj] if attn.gate_proj is not None else []
    )
    assert attn.lora is None, "TEAL kernels do not support LoRA"
    dev = lins[0].weight.device
    Wt = torch.cat([l.weight for l in lins]).t().contiguous()  # (K, q + k + v + gate)
    b = None
    if attn.q_proj.bias is not None:
        b = torch.cat(
            [
                l.bias
                if l.bias is not None
                else torch.zeros(l.out_features, device=dev, dtype=Wt.dtype)
                for l in lins
            ]
        ).contiguous()
    start = 0
    for l in lins:
        n = l.out_features
        l.weight.data = Wt[:, start : start + n].t()  # view of the new copy
        if l.bias is not None:
            l.bias.data = b[start : start + n]
        start += n
    attn._teal = SimpleNamespace(
        Wt=Wt, bias=b, thr=_T([thr], dev), splits=[l.out_features for l in lins]
    )


@torch.no_grad()
def _install_dense_mlp(block, thr_gu: float, thr_dn: float) -> None:
    mlp = block.mlp
    dev, F_ = mlp.gate_proj.weight.device, mlp.gate_proj.out_features
    Wgu_t = torch.cat([mlp.gate_proj.weight, mlp.up_proj.weight]).t().contiguous()  # (D, 2F)
    Wd_t = mlp.down_proj.weight.t().contiguous()  # (F, D)
    mlp.gate_proj.weight.data = Wgu_t[:, :F_].t()
    mlp.up_proj.weight.data = Wgu_t[:, F_:].t()
    mlp.down_proj.weight.data = Wd_t.t()
    mlp._teal = SimpleNamespace(Wgu_t=Wgu_t, Wd_t=Wd_t, thr_gu=_T([thr_gu], dev), thr_dn=_T([thr_dn], dev))


@torch.no_grad()
def _install_moe(moe, name: str, thr) -> None:
    ex = moe.experts
    dev, H = ex.gate.device, ex.gate.shape[1]
    loop_of = moe.loop_bias.argmax(0).tolist()  # which loop owns each expert (as teal.attach)
    Wgu_t = torch.cat([ex.gate, ex.up], 1).transpose(1, 2).contiguous()  # (E, D, 2H)
    Wd_t = ex.down.transpose(1, 2).contiguous()  # (E, H, D)
    ex.gate.data = Wgu_t[:, :, :H].transpose(1, 2)
    ex.up.data = Wgu_t[:, :, H:].transpose(1, 2)
    ex.down.data = Wd_t.transpose(1, 2)
    per = lambda site: _T([thr(site, f"{name}.loop{loop_of[e]}") for e in range(len(loop_of))], dev)
    moe._teal = SimpleNamespace(Wgu_t=Wgu_t, Wd_t=Wd_t, thr_gu=per("gu"), thr_dn=per("down"))


def install(model, sp) -> list[str]:
    """Idempotent. Returns what was switched, e.g. ['qkv', 'gu/down'] (empty = nothing to do)."""
    on = lambda s: sp.levels.get(s, 0) > 0
    thr = lambda site, name: sp.thr.get((site, name), 0.0)
    done: set[str] = set()
    dense = [(f"prelude.{i}", b) for i, b in enumerate(model.prelude)] + [
        (f"coda.{i}", b) for i, b in enumerate(model.coda)
    ]
    for name, b in dense:
        if on("qkv") and not hasattr(b.self_attn, "_teal"):
            _install_qkv(b.self_attn, thr("qkv", name))
            done.add("qkv")
        if (on("gu") or on("down")) and not hasattr(b.mlp, "_teal"):
            _install_dense_mlp(b, thr("gu", name), thr("down", name))
            done.add("gu/down")
    for i, c in enumerate(model.core.layers):
        name = f"core.{i}"
        if on("qkv"):
            for l, at in enumerate([c.self_attn] + list(c.self_attn_extra or [])):
                if not hasattr(at, "_teal"):
                    _install_qkv(at, thr("qkv", f"{name}.loop{l}"))
                    done.add("qkv")
        if (on("gu") or on("down")) and not hasattr(c.moe, "_teal"):
            _install_moe(c.moe, name, thr)
            done.add("gu/down")
    return sorted(done)
