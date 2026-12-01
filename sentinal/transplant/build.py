"""Assemble a Sentinal initialization from a Qwen2 donor and calibration stats (transplant v1)."""

from __future__ import annotations

from dataclasses import asdict, dataclass

import torch

from sentinal.config import QwenDonorConfig, SentinalConfig
from sentinal.model.sentinal import SentinalModel
from sentinal.transplant.calibrate import CalibStats
from sentinal.transplant.experts import fit_router, importance, select_top, spectral_groups
from sentinal.transplant.heads import fold_and_project_in, map_attention, project_out
from sentinal.transplant.width_pca import combined_cov, norm_scale, pca_basis

ALLOWED_MISSING = (
    "mtp.",
    "core.loop_emb",
    "core.exit_gate.",
    "self_attn.gate_proj",
    "moe.balance_bias",
    "moe.mem_proj",
    "moe.loop_bias",
    "moe.mem_alpha",
    "q_norm",
    "k_norm",
)


@dataclass
class LayerPlan:
    prelude: list[int]
    core_attn: list[int]  # donor layer giving each core layer its attention (loop 1)
    core_experts: list[list[int]]  # donor layers giving each core layer its experts (one per loop)
    coda: list[int]


def default_plan(n_donor: int, tc: SentinalConfig) -> LayerPlan:
    prelude = list(range(tc.n_prelude))
    coda = list(range(n_donor - tc.n_coda, n_donor))
    middle = list(range(tc.n_prelude, n_donor - tc.n_coda))
    per = len(middle) // tc.max_loops
    assert per >= tc.n_core, "not enough donor layers for the core"
    slices = [middle[k * per : (k + 1) * per] for k in range(tc.max_loops)]
    spread = lambda s: [
        s[round(i * (len(s) - 1) / max(1, tc.n_core - 1))] for i in range(tc.n_core)
    ]
    picks = [spread(s) for s in slices]
    return LayerPlan(prelude, picks[0], [[p[j] for p in picks] for j in range(tc.n_core)], coda)


def donor_layer(sd: dict, l: int) -> dict:
    p = f"model.layers.{l}."
    get = lambda n: sd[p + n].float()
    opt = lambda n: sd[p + n].float() if p + n in sd else None
    return {
        "in_norm": get("input_layernorm.weight"),
        "mid_norm": get("post_attention_layernorm.weight"),
        "q_w": get("self_attn.q_proj.weight"),
        "q_b": opt("self_attn.q_proj.bias"),
        "k_w": get("self_attn.k_proj.weight"),
        "k_b": opt("self_attn.k_proj.bias"),
        "v_w": get("self_attn.v_proj.weight"),
        "v_b": opt("self_attn.v_proj.bias"),
        "o_w": get("self_attn.o_proj.weight"),
        "gate": get("mlp.gate_proj.weight"),
        "up": get("mlp.up_proj.weight"),
        "down": get("mlp.down_proj.weight"),
    }


def moe_inputs(mid_samples: torch.Tensor, Q: torch.Tensor, scale: float) -> torch.Tensor:
    """What the new MoE will see for these residual samples: scale * RMSNorm(Q^T x)."""
    x = mid_samples.float() @ Q
    return scale * x / x.pow(2).mean(-1, keepdim=True).add(1e-6).sqrt()


def build_from_qwen(
    sd: dict,
    dc: QwenDonorConfig,
    stats: CalibStats,
    kept_ids: list[int],
    tc: SentinalConfig,
    plan: LayerPlan | None = None,
    seed: int = 0,
):
    assert len(kept_ids) == tc.vocab_size, "vocab trim size must equal the target vocab_size"
    gen = torch.Generator().manual_seed(seed)
    L, d2 = dc.num_hidden_layers, tc.d_model
    plan = plan or default_plan(L, tc)
    Q, retained = pca_basis(combined_cov(stats), d2)
    s_in = [norm_scale(stats.cov_in[l], Q) for l in range(L)]
    s_mid = [norm_scale(stats.cov_mid[l], Q) for l in range(L)]
    heads = (
        dc.num_attention_heads,
        dc.num_key_value_heads,
        dc.head_dim,
        tc.n_heads,
        tc.n_kv_heads,
        tc.head_dim,
    )
    out: dict[str, torch.Tensor] = {}

    out["embed_tokens.weight"] = sd["model.embed_tokens.weight"].float()[torch.tensor(kept_ids)] @ Q
    out["norm.weight"] = norm_scale(stats.cov_final, Q) * (
        (Q**2).T @ sd["model.norm.weight"].float()
    )

    def put_attention(prefix: str, l: int) -> dict:
        src = donor_layer(sd, l)
        a = map_attention(src, src["in_norm"], Q, *heads)
        out[prefix + "input_layernorm.weight"] = torch.full((d2,), s_in[l])
        out[prefix + "post_attention_layernorm.weight"] = torch.full((d2,), s_mid[l])
        for name, key in (("q_proj", "q"), ("k_proj", "k"), ("v_proj", "v")):
            out[f"{prefix}self_attn.{name}.weight"] = a[key + "_w"]
            if a[key + "_b"] is not None:
                out[f"{prefix}self_attn.{name}.bias"] = a[key + "_b"]
            out[prefix + "self_attn.o_proj.weight"] = a["o_w"]
        return src

    def ffn_weights(src: dict, ids: torch.Tensor, scale: float = 1.0):
        return (
            fold_and_project_in(src["gate"][ids], src["mid_norm"], Q),
            fold_and_project_in(src["up"][ids], src["mid_norm"], Q),
            project_out(src["down"][:, ids], Q) * scale,
        )

    for prefix, layers in (("prelude", plan.prelude), ("coda", plan.coda)):
        for i, l in enumerate(layers):
            p = f"{prefix}.{i}."
            src = put_attention(p, l)
            ids = select_top(
                importance(stats.act_abs[l], stats.n_tokens, src["down"]), tc.dense_ffn_hidden
            )
            g, u, dn = ffn_weights(src, ids)
            (
                out[p + "mlp.gate_proj.weight"],
                out[p + "mlp.up_proj.weight"],
                out[p + "mlp.down_proj.weight"],
            ) = g, u, dn

    h, groups_per_layer = tc.expert_hidden, []
    for j in range(tc.n_core):
        la, p = plan.core_attn[j], f"core.layers.{j}."
        src_a = put_attention(p, la)

        imp_a = importance(stats.act_abs[la], stats.n_tokens, src_a["down"])
        shared_ids = select_top(imp_a, h * tc.n_shared_experts)

        for k in range(tc.n_shared_experts):
            g, u, dn = ffn_weights(src_a, shared_ids[k * h : (k + 1) * h])
            q = f"{p}moe.shared.{k}."
            out[q + "gate_proj.weight"], out[q + "up_proj.weight"], out[q + "down_proj.weight"] = (
                g,
                u,
                dn,
            )

        groups = []  # (importance, layer, neuron ids, src)
        for l in plan.core_experts[j]:
            src = src_a if l == la else donor_layer(sd, l)
            imp = importance(stats.act_abs[l], stats.n_tokens, src["down"]).clone()
            if l == la:
                imp[shared_ids] = float("-inf")  # shared neurons aren't reused
            n_groups = int(torch.isfinite(imp).sum()) // h
            ids = imp.topk(n_groups * h).indices
            for gids in spectral_groups(stats.act_samples[l], ids, h):
                groups.append((imp[gids].sum().item(), l, gids, src))
        groups.sort(key=lambda t: -t[0])
        slots = [
            groups[e % len(groups)] for e in range(tc.n_experts)
        ]  # most important groups first
        groups_per_layer.append(len(groups))

        router = torch.zeros(tc.n_experts, d2)
        for l in set(plan.core_experts[j]):  # fit on each source layer's own inputs
            idx = [e for e, s in enumerate(slots) if s[1] == l]
            if not idx:
                continue
            X = moe_inputs(stats.mid_samples[l], Q, s_mid[la])
            Y = torch.stack(
                [stats.act_samples[l][:, slots[e][2]].float().abs().mean(1) for e in idx], 1
            )
            router[idx] = fit_router(X, Y)

        router += 0.01 * router.std() * torch.randn(router.shape, generator=gen)  # split duplicates
        out[p + "moe.router.weight"] = router

        gate = torch.empty(tc.n_experts, h, d2)
        up = torch.empty(tc.n_experts, h, d2)
        down = torch.empty(tc.n_experts, d2, h)
        for e, (_, l, gids, src) in enumerate(slots):
            # mixing weights over top_k sum to 1, so scale by top_k to keep the donor's output size
            gate[e], up[e], down[e] = ffn_weights(src, gids, scale=float(tc.top_k))
        out[p + "moe.experts.gate"], out[p + "moe.experts.up"], out[p + "moe.experts.down"] = (
            gate,
            up,
            down,
        )

    report = {
        "pca_energy_retained": round(retained, 4),
        "plan": asdict(plan),
        "norm_scale_in": [round(x, 3) for x in s_in],
        "groups_per_core_layer": groups_per_layer,
    }
    return out, report


def init_model(tc: SentinalConfig, sd: dict) -> SentinalModel:
    model = SentinalModel(tc)
    missing, unexpected = model.load_state_dict(sd, strict=False)
    bad = [k for k in missing if not any(a in k for a in ALLOWED_MISSING)]
    if unexpected or bad:
        raise KeyError(f"unexpected={unexpected[:5]} missing={bad[:5]}")
    return model
