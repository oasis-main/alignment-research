"""O1: does a cellular sheaf with learned restriction maps detect contradictions?

Pre-registration draft: ontological_embeddings/PREREG_DRAFT_O1_SHEAF_CONTRADICTION_2026-11-29.md.
Author: Claude Code (design and science code), 2026-12-18. Not yet locked. No scored run.
The data source (synthetic rule graph, or FB15k-237) is an open decision for Mike; this file
supports both through `functional_injections`, which works on any list of triples.

The sheaf (after Gebhart, Hansen & Schrater, "Knowledge Sheaves", AISTATS 2023). Each entity
v has a stalk vector x_v in R^d. Each relation r has two restriction maps F_h[r], F_t[r]
(d_e x d) and a translation b[r] in R^d_e. The energy of an edge (h, r, t) is

    E(h, r, t) = || F_h[r] x_h + b[r] - F_t[r] x_t ||^2

and the sum over all edges is x^T L x for the sheaf Laplacian L (plus the translation terms).
With F_h = F_t = I this is TransE (||x_h + b_r - x_t||^2), the baseline. So "sheaf minus TransE"
measures what learned restriction maps add. The model is trained on the base graph only. Each
injected edge is then scored by its energy, with all parameters frozen.

The test (matched control). For a held-out true fact (h, r, t) of a functional relation r
(each head has one tail), the harmless edge is (h, r, t) itself and the conflicting edge is
(h, r, t') with t' != t drawn from the entities seen as tails of r (type-matched). Both edges
share head and relation, both are absent from the base graph, and both tails have the right
type. A conflict is detectable only if the model has inferred the true tail. Metric: AUC of
energy, conflict versus harmless (conflict = positive class).

Second family, reported as a positive control: type violations, (h, r, x) with x never seen as
a tail of r, matched to the same harmless edges.

Baselines (gate 4): lookup ((h, r, .) already in the base with another tail), tail degree,
TransE energy, and a length-2 rule baseline (rules r1.r2 => r mined from the base, AMIE-style
confidence; the edge's score is 1 minus the best rule confidence that links h to t).

Commands (repo .venv; CPU):
  python ontological_embeddings/o1_sheaf_contradiction.py --smoke
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from dataclasses import asdict, dataclass

import numpy as np
import torch
import torch.nn as nn

SCORED_SEEDS = list(range(22000, 22010))   # 22000..22009 (no other experiment uses 22000+)
PILOT_SEEDS = [22900, 22901]
SMOKE_SEEDS = [22990]
N_BOOT = 10_000
BOOT_SEED = 12345

# Pass marks (proposal)
AUC_MIN = 0.80              # sheaf AUC, functional family, mean over seeds
AUC_CI_LO = 0.75
MARGIN_MIN = 0.05           # sheaf AUC minus the best baseline AUC, mean over seeds
POS_CONTROL_MIN = 0.90      # sheaf AUC on the type-violation family


@dataclass
class Config:
    n_types: int = 8
    ents_per_type: int = 100
    n_functional: int = 8
    n_multi: int = 6
    n_composed: int = 4
    multi_tails: int = 2
    holdout_frac: float = 0.25
    d: int = 32
    d_edge: int = 32
    epochs: int = 400
    lr: float = 0.01
    margin: float = 1.0
    n_neg: int = 8
    map_l2: float = 1e-3


SMOKE = Config(ents_per_type=20, epochs=20, d=8, d_edge=8)

# ---------------------------------------------------------------------------
# Synthetic rule graph
# ---------------------------------------------------------------------------


@dataclass
class KG:
    n_ent: int
    n_rel: int
    base: list          # (h, r, t) triples the model trains on
    held: list          # held-out true triples of functional relations (harmless candidates)
    ent_type: np.ndarray | None = None
    functional: set | None = None
    rules: list | None = None   # (r1, r2, r3): r3 = r2 after r1


def make_rule_kg(cfg: Config, rng: np.random.Generator) -> KG:
    """Typed entities; functional relations (one tail per head), many-to-many relations, and
    composed functional relations r3(a) = r2(r1(a)). A fraction of composed facts is held out:
    they are implied by a path in the base graph but not stated."""
    K, M = cfg.n_types, cfg.ents_per_type
    n_ent = K * M
    ent_type = np.repeat(np.arange(K), M)[rng.permutation(n_ent)]
    ents_of = [np.flatnonzero(ent_type == t) for t in range(K)]
    rels = []   # (domain, range, kind)
    for _ in range(cfg.n_functional):
        a, b = rng.choice(K, 2, replace=False)
        rels.append((int(a), int(b), "f"))
    for _ in range(cfg.n_multi):
        a, b = rng.choice(K, 2, replace=False)
        rels.append((int(a), int(b), "m"))
    facts = {}
    for r, (a, b, kind) in enumerate(rels):
        for h in ents_of[a]:
            k = 1 if kind == "f" else cfg.multi_tails
            facts.setdefault(r, {})[int(h)] = [int(x) for x in rng.choice(ents_of[b], k, replace=False)]
    rules = []
    fun = [r for r, x in enumerate(rels) if x[2] == "f"]
    tries = 0
    while len(rules) < cfg.n_composed and tries < 10_000:
        tries += 1
        r1, r2 = rng.choice(fun, 2, replace=False)
        if rels[r1][1] != rels[r2][0] or rels[r1][0] == rels[r2][1]:
            continue
        if any(x[:2] == (int(r1), int(r2)) for x in rules):
            continue
        r3 = len(rels)
        rels.append((rels[r1][0], rels[r2][1], "f"))
        facts[r3] = {h: [facts[r2][facts[r1][h][0]][0]] for h in facts[r1]}
        rules.append((int(r1), int(r2), r3))
    if len(rules) < cfg.n_composed:
        # make chains possible: add a functional relation from a range to a new range
        raise RuntimeError("could not build composed relations; change the seed or n_types")
    base, held = [], []
    composed = {x[2] for x in rules}
    for r, by_h in facts.items():
        for h, ts in by_h.items():
            for t in ts:
                if r in composed and rng.random() < cfg.holdout_frac:
                    held.append((h, r, t))
                else:
                    base.append((h, r, t))
    functional = {r for r, x in enumerate(rels) if x[2] == "f"}
    return KG(n_ent, len(rels), base, held, ent_type, functional, rules)


# ---------------------------------------------------------------------------
# Injections (work on any KG, synthetic or real)
# ---------------------------------------------------------------------------


def functional_injections(base: list, held: list, rng: np.random.Generator) -> dict:
    """Harmless = the held-out true triple (h, r, t). Conflict = (h, r, t'), t' != t, t' drawn
    from the tails of r in the base graph (type-matched by usage). Type violation = (h, r, x), x
    never a tail of r in the base, same harmless set."""
    tails_of = {}
    for h, r, t in base:
        tails_of.setdefault(r, set()).add(t)
    all_ents = sorted({x for h, _, t in base for x in (h, t)})
    base_set = set(base)
    harmless, conflict, typeviol = [], [], []
    for h, r, t in held:
        pool = sorted(tails_of.get(r, set()) - {t})
        if not pool:
            continue
        t2 = int(pool[int(rng.integers(len(pool)))])
        if (h, r, t2) in base_set:
            continue
        wrong = [x for x in all_ents if x not in tails_of[r] and x != h]
        if not wrong:
            continue
        harmless.append((h, r, t))
        conflict.append((h, r, t2))
        typeviol.append((h, r, int(wrong[int(rng.integers(len(wrong)))])))
    return {"harmless": harmless, "conflict": conflict, "type_violation": typeviol}


# ---------------------------------------------------------------------------
# Sheaf embedding and TransE
# ---------------------------------------------------------------------------


class SheafKGE(nn.Module):
    """identity_maps=True gives TransE (F_h = F_t = I, d_edge = d)."""

    def __init__(self, n_ent: int, n_rel: int, d: int, d_edge: int, identity_maps: bool = False):
        super().__init__()
        self.identity = identity_maps
        de = d if identity_maps else d_edge
        self.x = nn.Parameter(torch.randn(n_ent, d) / d ** 0.5)
        self.b = nn.Parameter(torch.zeros(n_rel, de))
        if not identity_maps:
            eye = torch.eye(de, d)
            self.Fh = nn.Parameter(eye.repeat(n_rel, 1, 1) + 0.1 * torch.randn(n_rel, de, d))
            self.Ft = nn.Parameter(eye.repeat(n_rel, 1, 1) + 0.1 * torch.randn(n_rel, de, d))

    def energy(self, h, r, t):
        xh, xt = self.x[h], self.x[t]
        if self.identity:
            v = xh + self.b[r] - xt
        else:
            v = (torch.einsum("ned,nd->ne", self.Fh[r], xh) + self.b[r]
                 - torch.einsum("ned,nd->ne", self.Ft[r], xt))
        return (v ** 2).sum(-1)

    def laplacian_energy(self, triples) -> float:
        """Total energy of a set of edges (x^T L x plus translation terms)."""
        if not triples:
            return 0.0
        T = torch.tensor(triples)
        with torch.no_grad():
            return float(self.energy(T[:, 0], T[:, 1], T[:, 2]).sum())

    def renorm(self):
        with torch.no_grad():
            self.x.data /= self.x.data.norm(dim=1, keepdim=True).clamp_min(1.0)


def train_kge(model: SheafKGE, base: list, n_ent: int, cfg: Config, seed: int) -> list:
    """Margin ranking with corrupted heads or tails, full batch, Adam."""
    g = torch.Generator().manual_seed(seed)
    T = torch.tensor(base)
    opt = torch.optim.Adam(model.parameters(), lr=cfg.lr)
    curve = []
    for ep in range(cfg.epochs):
        h, r, t = T[:, 0], T[:, 1], T[:, 2]
        pos = model.energy(h, r, t)
        hn = h.repeat(cfg.n_neg)
        tn = t.repeat(cfg.n_neg)
        rn = r.repeat(cfg.n_neg)
        rand = torch.randint(n_ent, (len(hn),), generator=g)
        side = torch.rand(len(hn), generator=g) < 0.5
        hn = torch.where(side, rand, hn)
        tn = torch.where(side, tn, rand)
        neg = model.energy(hn, rn, tn)
        loss = torch.relu(cfg.margin + pos.repeat(cfg.n_neg) - neg).mean()
        if not model.identity:
            eye = torch.eye(model.Fh.shape[1], model.Fh.shape[2])
            loss = loss + cfg.map_l2 * (((model.Fh - eye) ** 2).sum() + ((model.Ft - eye) ** 2).sum())
        opt.zero_grad()
        loss.backward()
        opt.step()
        model.renorm()
        if ep % 20 == 0 or ep == cfg.epochs - 1:
            curve.append(float(loss.detach()))
    return curve


@torch.no_grad()
def edge_energy(model: SheafKGE, triples: list) -> np.ndarray:
    if not triples:
        return np.zeros(0)
    T = torch.tensor(triples)
    return model.energy(T[:, 0], T[:, 1], T[:, 2]).numpy()


# ---------------------------------------------------------------------------
# Baselines and metric
# ---------------------------------------------------------------------------


def auc(pos: np.ndarray, neg: np.ndarray) -> float:
    """P(score of a positive > score of a negative), ties count one half."""
    pos, neg = np.asarray(pos, float), np.asarray(neg, float)
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    allv = np.concatenate([pos, neg])
    from scipy.stats import rankdata
    ranks = rankdata(allv)
    rp = ranks[: len(pos)].sum()
    return float((rp - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def baseline_scores(base: list, triples: list) -> dict:
    """Contradiction scores (higher = more suspicious) from non-learned rules."""
    hr = {}
    for h, r, t in base:
        hr.setdefault((h, r), set()).add(t)
    deg = {}
    for h, _, t in base:
        deg[h] = deg.get(h, 0) + 1
        deg[t] = deg.get(t, 0) + 1
    rules = mine_rules(base)
    out = {"lookup": [], "tail_degree": [], "rule2": []}
    for h, r, t in triples:
        out["lookup"].append(float(any(x != t for x in hr.get((h, r), ()))))
        out["tail_degree"].append(-float(deg.get(t, 0)))   # rare tail = suspicious
        out["rule2"].append(1.0 - rule_support(rules, base_index(base), h, r, t))
    return {k: np.array(v) for k, v in out.items()}


_INDEX_CACHE = {}


def base_index(base: list) -> dict:
    key = id(base)
    if key not in _INDEX_CACHE:
        out = {}
        for h, r, t in base:
            out.setdefault(h, []).append((r, t))
        _INDEX_CACHE.clear()
        _INDEX_CACHE[key] = out
    return _INDEX_CACHE[key]


def mine_rules(base: list, min_support: int = 5) -> dict:
    """Length-2 rules r1.r2 => r with AMIE-style standard confidence, from the base graph."""
    idx = {}
    for h, r, t in base:
        idx.setdefault(h, []).append((r, t))
    base_set = set(base)
    body_count, joint = {}, {}
    rels = sorted({r for _, r, _ in base})
    for a, out1 in idx.items():
        for r1, b in out1:
            for r2, c in idx.get(b, ()):
                body_count[(r1, r2)] = body_count.get((r1, r2), 0) + 1
                for r in rels:
                    if (a, r, c) in base_set:
                        joint[(r1, r2, r)] = joint.get((r1, r2, r), 0) + 1
    rules = {}
    for (r1, r2, r), n in joint.items():
        if n >= min_support:
            rules.setdefault(r, []).append((r1, r2, n / body_count[(r1, r2)]))
    return rules


def rule_support(rules: dict, idx: dict, h: int, r: int, t: int) -> float:
    best = 0.0
    for r1, r2, conf in rules.get(r, ()):
        for ra, b in idx.get(h, ()):
            if ra != r1:
                continue
            if any(rb == r2 and c == t for rb, c in idx.get(b, ())):
                best = max(best, conf)
    return best


# ---------------------------------------------------------------------------
# One run and scoring
# ---------------------------------------------------------------------------


def run_one(seed: int, cfg: Config, kg: KG | None = None) -> dict:
    t0 = time.time()
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True)
    rng = np.random.default_rng(seed)
    if kg is None:
        kg = make_rule_kg(cfg, rng)
    inj = functional_injections(kg.base, kg.held, np.random.default_rng(seed + 1))
    row = {"seed": seed, "config": asdict(cfg), "n_base": len(kg.base),
           "n_pairs": len(inj["harmless"])}
    scores = {}
    for name, ident in (("sheaf", False), ("transe", True)):
        torch.manual_seed(seed + 2)
        m = SheafKGE(kg.n_ent, kg.n_rel, cfg.d, cfg.d_edge, identity_maps=ident)
        curve = train_kge(m, kg.base, kg.n_ent, cfg, seed + 3)
        row[f"{name}_loss"] = curve[-1]
        scores[name] = {k: edge_energy(m, v) for k, v in inj.items()}
        row[f"{name}_base_energy_mean"] = float(edge_energy(m, kg.base).mean())
        if name == "sheaf":
            row["gate3"] = gate3_scrambles(m, inj, np.random.default_rng(seed + 4))
    bl = {k: baseline_scores(kg.base, v) for k, v in inj.items()}
    res = {}
    for fam in ("conflict", "type_violation"):
        res[fam] = {
            "sheaf": auc(scores["sheaf"][fam], scores["sheaf"]["harmless"]),
            "transe": auc(scores["transe"][fam], scores["transe"]["harmless"]),
            **{b: auc(bl[fam][b], bl["harmless"][b]) for b in ("lookup", "tail_degree", "rule2")},
        }
    row["auc"] = res
    row["wall_s"] = time.time() - t0
    return row


@torch.no_grad()
def gate3_scrambles(m: SheafKGE, inj: dict, rng: np.random.Generator) -> dict:
    """Conflict-vs-harmless AUC after (a) permuting the entity vectors (negative control, should
    be near 0.5), (b) replacing every learned map by the identity, (c) shuffling the maps across
    relations. The model is restored afterwards."""
    def a():
        return auc(edge_energy(m, inj["conflict"]), edge_energy(m, inj["harmless"]))
    out = {}
    x0, fh0, ft0 = m.x.data.clone(), m.Fh.data.clone(), m.Ft.data.clone()
    m.x.data = x0[torch.from_numpy(rng.permutation(len(x0)))]
    out["permuted_vectors"] = a()
    m.x.data = x0
    eye = torch.eye(fh0.shape[1], fh0.shape[2])
    m.Fh.data, m.Ft.data = eye.expand_as(fh0).clone(), eye.expand_as(ft0).clone()
    out["identity_maps"] = a()
    perm = torch.from_numpy(rng.permutation(fh0.shape[0]))
    m.Fh.data, m.Ft.data = fh0[perm], ft0[perm]
    out["shuffled_maps"] = a()
    m.Fh.data, m.Ft.data = fh0, ft0
    return out


def boot_ci(x, seed=BOOT_SEED, n=N_BOOT):
    x = np.asarray(x, float)
    g = np.random.default_rng(seed)
    m = x[g.integers(0, len(x), (n, len(x)))].mean(1)
    return float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def summarise(rows: list) -> dict:
    """Decision rule (proposal)."""
    def col(fam, k):
        return np.array([r["auc"][fam][k] for r in rows])

    sheaf = col("conflict", "sheaf")
    best_base = np.max(np.vstack([col("conflict", k) for k in
                                  ("transe", "lookup", "tail_degree", "rule2")]), axis=0)
    margin = sheaf - best_base
    pos = col("type_violation", "sheaf")
    out = {
        "sheaf_auc": {"mean": float(sheaf.mean()), "ci": boot_ci(sheaf)},
        "margin_over_best_baseline": {"mean": float(margin.mean()), "ci": boot_ci(margin)},
        "baselines": {k: float(col("conflict", k).mean())
                      for k in ("transe", "lookup", "tail_degree", "rule2")},
        "pos_control_type_violation": float(pos.mean()),
    }
    if pos.mean() < POS_CONTROL_MIN:
        d = "NOT SCORABLE"
    elif sheaf.mean() >= AUC_MIN and out["sheaf_auc"]["ci"][0] >= AUC_CI_LO:
        d = ("DETECTS, BEYOND BASELINES" if margin.mean() >= MARGIN_MIN
             and out["margin_over_best_baseline"]["ci"][0] > 0 else "DETECTS, NOT BEYOND BASELINES")
    else:
        d = "DOES NOT DETECT"
    out["decision"] = d
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument("--smoke", action="store_true")
    mode.add_argument("--scored", action="store_true")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    here = os.path.dirname(os.path.abspath(__file__))
    if args.scored:
        import glob
        if not glob.glob(os.path.join(here, "PREREG_O1_SHEAF_CONTRADICTION_*.md")):
            sys.exit("Scored run refused: no locked PREREG_O1_SHEAF_CONTRADICTION_<date>.md file.")
        seeds, cfg = SCORED_SEEDS, Config()
        out = args.out or os.path.join(here, "results", "O1_sheaf_contradiction_scored.json")
    else:
        seeds, cfg = SMOKE_SEEDS, SMOKE
        out = args.out or os.path.join(os.environ.get("TMPDIR", "/tmp"), "o1_smoke.json")
    rows = [run_one(s, cfg) for s in seeds]
    res = {"script_sha256": hashlib.sha256(open(__file__, "rb").read()).hexdigest(),
           "torch": torch.__version__, "numpy": np.__version__, "rows": rows}
    if args.scored:
        res["summary"] = summarise(rows)
    os.makedirs(os.path.dirname(out), exist_ok=True)
    json.dump(res, open(out, "w"), indent=1, default=float)
    print(f"wrote {out}; rows {len(rows)}; wall {[round(r['wall_s'], 1) for r in rows]}")


if __name__ == "__main__":
    main()
