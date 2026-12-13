"""TEAL-style activation sparsity + predicted neuron skipping.

    SENTINAL_SPARSITY="qkv=0.3,neurons=0.5" SENTINAL_PRED_MODE=asvd SENTINAL_PRED_RANK=256 \
        python scripts/eval_bpb.py ...

Sites:
  qkv     = input to q/k/v/gate of attention        (skip small inputs, TEAL)
  gu      = input to gate/up of the FFN             (skip small inputs, TEAL)
  down    = SwiGLU output going into down           (skip small inputs, TEAL)
  neurons = skip whole FFN neurons a predictor expects to be quiet
Predictor modes (SENTINAL_PRED_MODE):
  oracle  true neuron values (best possible)
  gate    exact silu(gate . x), skip up row + down column        (CATS-style)
  svd     rank-r copy of gate/up                                 (SENTINAL_PRED_RANK)
  asvd    rank-r copy fitted where x actually lives (input covariance)
Router, o_proj, embeddings, lm_head stay dense.
"""

import atexit
import os
from collections import Counter, defaultdict

import numpy as np
import torch
import torch.nn.functional as F

SITES = ("qkv", "gu", "down", "neurons")
CORPUS = os.environ.get("SENTINAL_SPARSITY_CORPUS", "/data/fit/corpus_v0_student.bin")
MODE = os.environ.get("SENTINAL_PRED_MODE", "asvd")
RANK = int(os.environ.get("SENTINAL_PRED_RANK", "256"))
assert MODE in ("oracle", "gate", "svd", "asvd"), f"unknown SENTINAL_PRED_MODE {MODE!r}"


def parse_spec(spec: str) -> dict[str, float]:
    levels = {}
    for part in spec.split(","):
        site, value = (s.strip() for s in part.split("="))
        assert site in SITES, f"unknown site {site!r}, use {SITES}"
        levels[site] = float(value)
    return levels


def load_tokens(path, need, vocab):
    for dt in (np.uint32, np.uint16):
        data = np.memmap(path, dtype=dt, mode="r")
        ids = torch.from_numpy(np.asarray(data[-need:]).astype(np.int64))
        if ids.max() < vocab:
            return ids
    raise ValueError("token ids out of range for both uint32 and uint16")


@torch.no_grad()
def _lowrank(W, r, C=None):
    """W [H, D] ~= B @ A.T, A [D, r], B [H, r].
    C = input covariance: if given, the error is measured on real inputs (activation-aware)."""
    Wf = W.float()
    if C is None:
        U, S, Vh = torch.linalg.svd(Wf, full_matrices=False)
        A = Vh[:r].T
    else:
        D = C.shape[0]
        C = C / C.diagonal().mean()
        L = torch.linalg.cholesky(C + 1e-4 * torch.eye(D, device=C.device))
        U, S, Vh = torch.linalg.svd(Wf @ L, full_matrices=False)
        A = torch.linalg.solve_triangular(L.T, Vh[:r].T, upper=True)  # L^-T Vh_r^T
    B = U[:, :r] * S[:r]
    return A.contiguous().to(W.dtype), B.contiguous().to(W.dtype)


class Predictor:
    """Guesses the size of each SwiGLU neuron from the FFN input x."""

    def __init__(self, get_Wg, get_Wu, mode=MODE, r=RANK):
        self.mode, self.r = mode, r
        self.get_Wg, self.get_Wu = get_Wg, get_Wu  # callables: no weight copies kept
        self.cov = None
        self.ready = mode in ("oracle", "gate")
        if mode == "svd":
            self.fit()

    def observe(self, x):  # asvd: accumulate input covariance
        x = x.reshape(-1, x.shape[-1]).float()
        c = x.T @ x
        self.cov = c if self.cov is None else self.cov + c

    @torch.no_grad()
    def fit(self):
        if self.ready:
            return
        C = self.cov if self.mode == "asvd" else None
        self.Ag, self.Bg = _lowrank(self.get_Wg(), self.r, C)
        self.Au, self.Bu = _lowrank(self.get_Wu(), self.r, C)
        self.cov, self.ready = None, True

    def score(self, x, h, g, rows=slice(None)):
        if self.mode == "oracle":
            return h
        if self.mode == "gate":
            return F.silu(g)
        gg = (x @ self.Ag) @ self.Bg[rows].T
        uu = (x @ self.Au) @ self.Bu[rows].T
        return F.silu(gg) * uu


class Sparsifier:
    def __init__(self, levels):
        self.levels = levels
        self.thr = {}  # (site, name) -> threshold
        self.samples = None  # (site, name) -> [|x| samples] while calibrating
        self.cov_mode = False  # True during the asvd covariance pass
        self.preds = []
        self.calls = Counter()
        self.zeroed = defaultdict(float)
        self.total = defaultdict(float)
        self.recall_hit = 0.0
        self.recall_n = 0.0

    def _record(self, key, t):
        flat = t.detach().abs().flatten()
        n = min(flat.numel(), 100_000)
        pick = torch.randint(0, flat.numel(), (n,), device=flat.device)
        self.samples[key].append(flat[pick].float().cpu())

    def _count(self, site, drop):
        self.zeroed[site] = self.zeroed[site] + drop.sum()  # stays on GPU, no sync
        self.total[site] += drop.numel()

    def __call__(self, x, key, path):
        """TEAL: zero inputs smaller than this layer's threshold."""
        if self.levels.get(key[0], 0) <= 0 or self.cov_mode:
            return x
        self.calls[path] += 1
        if self.samples is not None:
            self._record(key, x)
            return x
        drop = x.abs() < self.thr[key]
        self._count(key[0], drop)
        return x.masked_fill(drop, 0)

    def neurons(self, h, x, g, pred, rows, name, path):
        """Skip whole neurons whose *predicted* size is small."""
        if self.cov_mode:
            pred.observe(x)
            return h
        self.calls[path] += 1
        ks, kt = ("neurons", name), ("ntrue", name)
        if self.samples is not None:
            if pred.ready:
                self._record(ks, pred.score(x, h, g, rows))
                self._record(kt, h)
            return h
        drop = pred.score(x, h, g, rows).abs() < self.thr[ks]
        should_keep = h.abs() >= self.thr[kt]  # what the oracle would keep
        self.recall_hit = self.recall_hit + (should_keep & ~drop).sum()
        self.recall_n = self.recall_n + should_keep.sum()
        self._count("neurons", drop)
        return h.masked_fill(drop, 0)

    def report(self):
        got = {s: float(self.zeroed[s]) / self.total[s] for s in self.total}
        print(f"[sparsity] target {self.levels}")
        print("[sparsity] achieved " + ", ".join(f"{s}={v:.3f}" for s, v in got.items()))
        if float(self.recall_n) > 0:
            rec = float(self.recall_hit) / float(self.recall_n)
            print(f"[sparsity] neuron recall {rec:.3f} (mode {MODE}, rank {RANK})")
        print(f"[sparsity] hook calls {dict(self.calls)}")


def _linear_hook(sp, key, path):
    def hook(module, args):
        return (sp(args[0], key, path),) + tuple(args[1:])

    return hook


def _expert_predictors(sp, ex, loop_of):
    """One predictor per loop over that loop's 8 experts (= one donor FFN)."""
    H, D = ex.gate.shape[1], ex.gate.shape[2]
    preds = {}
    for l in sorted(set(loop_of)):
        E = [e for e, le in enumerate(loop_of) if le == l]
        p = Predictor(lambda E=E: ex.gate[E].reshape(-1, D), lambda E=E: ex.up[E].reshape(-1, D))
        sp.preds.append(p)
        for j, e in enumerate(E):
            preds[e] = (p, slice(j * H, (j + 1) * H))
    return preds


def _patch_experts(sp, experts, name, loop_of, preds=None):
    """Replace Experts.forward_one with the same math plus sparsity."""
    orig = experts.forward_one

    def forward_one(e, x):
        key = f"{name}.loop{loop_of[e]}"
        x = sp(x, ("gu", key), "moe")
        g = x @ experts.gate[e].T
        h = F.silu(g) * (x @ experts.up[e].T)
        if preds is not None:
            p, rows = preds[e]
            h = sp.neurons(h, x, g, p, rows, key, "moe")
        h = sp(h, ("down", key), "moe")
        return h @ experts.down[e].T

    # the patched math must equal the original before we trust it
    with torch.no_grad():
        x = torch.randn(
            4, experts.gate.shape[-1], device=experts.gate.device, dtype=experts.gate.dtype
        )
        saved, sp.samples = sp.samples, defaultdict(list)  # pass-through mode
        a, b = orig(0, x).float(), forward_one(0, x).float()
        sp.samples = saved
        err = ((a - b).norm() / a.norm()).item()
        assert err < 1e-2, f"patched expert differs from original (rel err {err:.2e})"
    experts.forward_one = forward_one
    experts._sparsified = True  # engines: the gather fast path would silently skip TEAL


def attach(model, sp):
    on = lambda site: sp.levels.get(site, 0) > 0
    dense = [(f"prelude.{i}", b) for i, b in enumerate(model.prelude)] + [
        (f"coda.{i}", b) for i, b in enumerate(model.coda)
    ]
    for name, b in dense:
        if on("qkv"):
            for lin in (
                b.self_attn.q_proj,
                b.self_attn.k_proj,
                b.self_attn.v_proj,
                b.self_attn.gate_proj,
            ):
                lin.register_forward_pre_hook(_linear_hook(sp, ("qkv", name), "attn"))
        if on("gu"):
            for lin in (b.mlp.gate_proj, b.mlp.up_proj):
                lin.register_forward_pre_hook(_linear_hook(sp, ("gu", name), "mlp"))
        if on("neurons"):
            mlp = b.mlp
            pred = Predictor(
                lambda mlp=mlp: mlp.gate_proj.weight, lambda mlp=mlp: mlp.up_proj.weight
            )
            sp.preds.append(pred)
            stash = {}

            def keep_x(m, args, stash=stash):
                stash["x"] = args[0]

            def keep_g(m, args, out, stash=stash):
                stash["g"] = out

            def mask_h(m, args, stash=stash, pred=pred, name=name):
                h = sp.neurons(
                    args[0], stash.pop("x"), stash.pop("g"), pred, slice(None), name, "mlp"
                )
                return (h,)

            mlp.gate_proj.register_forward_pre_hook(keep_x)
            mlp.gate_proj.register_forward_hook(keep_g)
            mlp.down_proj.register_forward_pre_hook(mask_h)
        if on("down"):
            b.mlp.down_proj.register_forward_pre_hook(_linear_hook(sp, ("down", name), "mlp"))

    for i, c in enumerate(model.core.layers):
        name = f"core.{i}"
        if on("qkv"):
            attns = [c.self_attn] + list(c.self_attn_extra or [])
            for l, at in enumerate(attns):
                for lin in (at.q_proj, at.k_proj, at.v_proj, at.gate_proj):
                    lin.register_forward_pre_hook(
                        _linear_hook(sp, ("qkv", f"{name}.loop{l}"), "attn")
                    )
        if on("gu") or on("down") or on("neurons"):
            loop_of = c.moe.loop_bias.argmax(0).tolist()  # which loop owns each expert
            preds = _expert_predictors(sp, c.moe.experts, loop_of) if on("neurons") else None
            _patch_experts(sp, c.moe.experts, name, loop_of, preds)


@torch.no_grad()
def calibrate(model, sp, seqs=8, seq_len=1024, batch=2):
    vocab = model.embed_tokens.num_embeddings
    ids = load_tokens(CORPUS, seqs * seq_len, vocab).view(seqs, seq_len)
    dev = model.embed_tokens.weight.device

    if any(not p.ready for p in sp.preds):  # asvd: learn where x lives first
        sp.cov_mode = True
        for b in range(0, seqs, batch):
            model(ids[b : b + batch].to(dev))
        sp.cov_mode = False
        for p in sp.preds:
            p.fit()

    sp.samples = defaultdict(list)
    for b in range(0, seqs, batch):
        model(ids[b : b + batch].to(dev))
    for key, chunks in sp.samples.items():
        site = "neurons" if key[0] == "ntrue" else key[0]
        level = sp.levels.get(site, 0)
        if level > 0:
            sp.thr[key] = torch.quantile(torch.cat(chunks), level).item()
    sp.samples = None
    sp.calls.clear()
    for p in sp.preds:  # the fitted predictors don't need the weights any more;
        p.get_Wg = p.get_Wu = None  # dropping them lets the model be freed after eval
    sp.preds = []


def maybe_apply(model):
    spec = os.environ.get("SENTINAL_SPARSITY")
    if not spec:
        return model
    sp = Sparsifier(parse_spec(spec))
    attach(model, sp)
    calibrate(model, sp)
    atexit.register(sp.report)
    model._sparsifier = sp
    msg = f"[sparsity] on: {sp.levels}, {len(sp.thr)} thresholds calibrated on {CORPUS}"
    if "neurons" in sp.levels:
        H, D = model.prelude[0].mlp.gate_proj.weight.shape
        if MODE in ("svd", "asvd"):
            msg += f"; predictor {MODE} rank {RANK} ({2 * RANK * (D + H) / (3 * D * H):.1%} of FFN weights)"
        else:
            msg += f"; predictor {MODE}" + (
                " (always reads gate; skips up + down)" if MODE == "gate" else ""
            )
    print(msg)
    return model
