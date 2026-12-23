"""O3: does a trained model represent the ontology, and does it use it?

Pre-registration: ontological_embeddings/PREREG_O3_ONTOLOGY_USE_2026-12-23.md.
Author: Claude Code (design and science code), 2026-12-18; subspace change (class mean primary,
probe and top-PC reported) 2026-12-23 on Mike's decision.

The world. A synthetic ontology: K types, R relation labels. Each type has OUT_DEG outgoing
relations, and each (type, relation) pair has one target type. Every relation label is used by
several source types with different targets, so the next type depends on the source type and the
relation together. Each type has M entities. Sequences are random walks:

    BOS e0 r1 e1 r2 e2 ...      (2 to 5 hops)

The type of an entity is never shown to the model. It is a latent variable that the model can
only infer from the contexts in which the entity appears.

The two prompt lists (written by rule, before any run; see `build_prompts`).

  R1  requires the ontology: "... e r" where the pair (e, r) never occurs in training. A token
      n-gram table has no count for it, and r alone is ambiguous. The answer (an entity of type
      tgt(type(e), r)) needs type(e) and the ontology edge.
  R2  requires the ontology: "... e" where e is an end-only entity (it never has a successor in
      training). The answer (a relation in out(type(e))) needs type(e).
  S1  surface statistics: "... e r" where (e, r) occurs at least MIN_SEEN times in training,
      matched to R1 on (type(e), r). The token trigram table answers it.
  S2  surface statistics: "... e" where e is followed by a relation at least MIN_SEEN times in
      training, matched to R2 on type(e). The token bigram table answers it.

The measurements.

  Present:  a linear probe for type(e) from the residual stream at entity positions, at every
            layer. Primary form: trained on half of each type's entities and tested on the other
            half (held-out entities), minus a control task (random type labels that keep type
            sizes, after Hewitt & Liang 2019). Also the classic same-entity form, reported.
  Used:     interchange intervention on R1 (and S1). Base "... e_b r" and source "... e_s r",
            same r, same positions, tgt(type(e_b), r) != tgt(type(e_s), r). At layer L and the
            position of e, replace the base residual h_b by h_b + P (h_s - h_b), where P projects
            onto a type subspace. Primary (decides the label): the span of the centered class
            means of the residuals (rank 11). Reported only: the span of the logistic probe's
            class directions, and the top 11 principal components of the residuals. Success:
            the base output becomes an entity of type tgt(type(e_s), r). Bases are kept only if
            the unpatched output is correct. Nulls, per subspace: a random subspace of the same
            rank, a same-type source, the complement. Reference: the full residual.
  Baselines: token n-gram tables (surface) and the type-oracle table (ceiling), on all lists.

Arms: main; negative control (entity-to-type map redrawn for every walk, so entities have no
stable type); positive control (entity input/output vectors frozen to a type vector plus small
noise, so the type is planted); untrained (main data, random init, probe baseline).

Commands (repo .venv; CPU):
  python ontological_embeddings/o3_ontology_use.py --smoke     # tiny config, crash test only
  python ontological_embeddings/o3_ontology_use.py --pilot     # pilot seeds, training metrics only
  python ontological_embeddings/o3_ontology_use.py --scored    # only after the lock
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import sys
import time
from dataclasses import asdict, dataclass, field, replace

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

# ---------------------------------------------------------------------------
# Constants (confirmed by Mike 2026-12-23)
# ---------------------------------------------------------------------------

SCORED_SEEDS = list(range(21000, 21010))   # 21000..21009 (no other experiment uses 21000+)
PILOT_SEEDS = [21900, 21901]               # never scored
SMOKE_SEEDS = [21990]                      # code test only
ARMS = ["main", "neg_control", "pos_control", "untrained"]

N_BOOT = 10_000
BOOT_SEED = 12345

# Pass marks (final, 2026-12-23)
PRESENT_MIN = 0.20          # held-out-entity probe accuracy minus control, mean over seeds
PRESENT_CI_LO = 0.10        # lower end of the 95% interval
USED_MIN = 0.70             # IIA on R1 with the type-subspace patch
USED_CI_LO = 0.60
NOT_USED_MAX = 0.30
NOT_USED_CI_HI = 0.40
# Type subspaces for the interchange (Mike, 2026-12-23). PRIMARY decides U, the nulls, the
# positive-control IIA and the illusion flag. The others are reported only and cannot change
# the decision label.
PRIMARY_SUBSPACE = "class_mean"   # span of the centered class means of the residuals
REPORTED_SUBSPACES = ["probe", "top_pc"]   # logistic-probe directions; top principal components
SUBSPACES = [PRIMARY_SUBSPACE] + REPORTED_SUBSPACES
# Validity checks (final, 2026-12-23)
ADMIT_S1_MIN = 0.95         # main-arm S1 accuracy per seed (the model learned the task)
NULL_RANDOM_MAX = 0.10      # random-subspace patch success, mean over seeds
NULL_SAMETYPE_MAX = 0.10    # same-type source: output type changes, mean over seeds
MIN_BASES = 50              # kept R1 bases per seed for IIA to be scored
POS_PROBE_MIN = 0.90        # positive control: held-out-entity probe accuracy
POS_IIA_MIN = 0.80          # positive control: IIA on R1
NEG_SELECT_MAX = 0.05       # negative control: probe selectivity


@dataclass
class Config:
    n_types: int = 12
    n_rel: int = 6
    out_deg: int = 3
    ents_per_type: int = 20
    end_only_per_type: int = 2
    holdout_p: float = 0.25
    min_hops: int = 2
    max_hops: int = 5
    n_train_walks: int = 100_000
    min_seen: int = 5
    n_layer: int = 3
    d_model: int = 128
    n_head: int = 4
    d_mlp: int = 512
    steps: int = 6000
    batch: int = 256
    lr: float = 1e-3
    weight_decay: float = 0.01
    n_probe_walks: int = 4000
    probe_C: float = 1.0
    prompts_per_pair: int = 3       # R1 prompts per held-out (e, r) pair (prefix lengths 0, 1, 2)
    n_random_subspaces: int = 10
    pos_noise: float = 0.1


SMOKE = Config(n_train_walks=3000, steps=40, n_probe_walks=300, n_random_subspaces=2,
               n_layer=2, d_model=32, n_head=2, d_mlp=64, batch=64)

# ---------------------------------------------------------------------------
# The world: ontology, entities, held-out pairs
# ---------------------------------------------------------------------------


@dataclass
class World:
    n_types: int
    n_rel: int
    tgt: dict                    # (type, rel) -> type
    out: list                    # type -> sorted list of rels
    ent_type: np.ndarray         # entity -> type
    ents_of: list                # type -> array of entities
    end_only: set                # entities that never have a successor in training
    train_rels: dict             # non-end entity -> list of rels allowed after it in training
    held_out: set                # (e, r) pairs never seen in training
    vocab: dict = field(default_factory=dict)

    @property
    def n_ent(self) -> int:
        return len(self.ent_type)


def make_ontology(rng: np.random.Generator, K: int, R: int, out_deg: int) -> tuple[dict, list]:
    """Each type gets out_deg distinct relations; each relation is used K*out_deg/R times with at
    least 3 distinct targets. Every type has in-degree >= 1 and the type graph is strongly
    connected, so walks never stop and every type can be a target."""
    assert (K * out_deg) % R == 0
    uses = K * out_deg // R
    for _ in range(10_000):
        rels = rng.permutation(np.repeat(np.arange(R), uses))
        out = [sorted(rels[t * out_deg:(t + 1) * out_deg].tolist()) for t in range(K)]
        if any(len(set(o)) < out_deg for o in out):
            continue
        tgt = {}
        for t in range(K):
            for r in out[t]:
                tgt[(t, r)] = int(rng.choice([u for u in range(K) if u != t]))
        by_rel = {r: {tgt[(t, r)] for t in range(K) if (t, r) in tgt} for r in range(R)}
        if any(len(v) < 3 for v in by_rel.values()):
            continue
        indeg = np.zeros(K, int)
        for v in tgt.values():
            indeg[v] += 1
        if indeg.min() < 1 or not strongly_connected(K, tgt):
            continue
        return tgt, out
    raise RuntimeError("no ontology found")


def strongly_connected(K: int, tgt: dict) -> bool:
    adj = {t: set() for t in range(K)}
    radj = {t: set() for t in range(K)}
    for (t, _), u in tgt.items():
        adj[t].add(u)
        radj[u].add(t)

    def reach(a):
        seen, stack = {0}, [0]
        while stack:
            x = stack.pop()
            for y in a[x]:
                if y not in seen:
                    seen.add(y)
                    stack.append(y)
        return len(seen) == K

    return reach(adj) and reach(radj)


def make_world(cfg: Config, rng: np.random.Generator) -> World:
    tgt, out = make_ontology(rng, cfg.n_types, cfg.n_rel, cfg.out_deg)
    n_ent = cfg.n_types * cfg.ents_per_type
    # entity ids are a random permutation, so an id says nothing about the type
    ent_type = np.repeat(np.arange(cfg.n_types), cfg.ents_per_type)[rng.permutation(n_ent)]
    ents_of = [np.flatnonzero(ent_type == t) for t in range(cfg.n_types)]
    end_only = set()
    for t in range(cfg.n_types):
        end_only |= set(rng.choice(ents_of[t], cfg.end_only_per_type, replace=False).tolist())
    for _ in range(1000):
        train_rels, held = {}, set()
        for e in range(n_ent):
            if e in end_only:
                continue
            rels = out[ent_type[e]]
            keep = [r for r in rels if rng.random() >= cfg.holdout_p]
            if not keep:  # keep at least one relation per entity
                keep = [int(rng.choice(rels))]
            train_rels[e] = keep
            held |= {(e, r) for r in rels if r not in keep}
        # every (type, rel) edge must stay visible through at least 5 entities
        ok = all(sum(r in train_rels[e] for e in ents_of[t] if e not in end_only) >= 5
                 for t in range(cfg.n_types) for r in out[t])
        if ok:
            break
    else:
        raise RuntimeError("held-out split failed")
    w = World(cfg.n_types, cfg.n_rel, tgt, out, ent_type, ents_of, end_only, train_rels, held)
    # vocabulary: 0 PAD, 1 BOS, 2..2+R-1 relations, then entities
    w.vocab = {"PAD": 0, "BOS": 1, "rel0": 2, "ent0": 2 + cfg.n_rel, "size": 2 + cfg.n_rel + n_ent}
    return w


def rel_tok(w: World, r: int) -> int:
    return w.vocab["rel0"] + r


def ent_tok(w: World, e: int) -> int:
    return w.vocab["ent0"] + e


# ---------------------------------------------------------------------------
# Walks
# ---------------------------------------------------------------------------


def make_walks(w: World, cfg: Config, rng: np.random.Generator, n: int,
               neg_control: bool = False) -> np.ndarray:
    """Token matrix (n, 2*max_hops+2), PAD at the end. In the negative control, the entity ids of
    each walk go through a fresh random permutation, so an entity has no stable type."""
    L = 2 * cfg.max_hops + 2
    toks = np.zeros((n, L), np.int64)
    non_end_all = np.array([e for e in range(w.n_ent) if e not in w.end_only])
    non_end = [np.array([e for e in w.ents_of[t] if e not in w.end_only]) for t in range(w.n_types)]
    for i in range(n):
        hops = int(rng.integers(cfg.min_hops, cfg.max_hops + 1))
        e = int(rng.choice(non_end_all))
        seq = [w.vocab["BOS"], ent_tok(w, e)]
        perm = rng.permutation(w.n_ent) if neg_control else None
        if neg_control:
            seq[1] = ent_tok(w, int(perm[e]))
        for h in range(hops):
            r = int(rng.choice(w.train_rels[e]))
            t2 = w.tgt[(int(w.ent_type[e]), r)]
            pool = w.ents_of[t2] if h == hops - 1 else non_end[t2]
            e = int(rng.choice(pool))
            seq += [rel_tok(w, r), ent_tok(w, int(perm[e]) if neg_control else e)]
        toks[i, :len(seq)] = seq
    return toks


def count_ngrams(w: World, toks: np.ndarray) -> tuple[dict, dict, dict, dict]:
    """Training counts: (e, r) -> Counter of next type; e -> Counter of next rel;
    r -> Counter of next type; overall Counter of rels."""
    tri, bi, rel_next, rel_all = {}, {}, {}, {}
    e0, r0 = w.vocab["ent0"], w.vocab["rel0"]
    for row in toks:
        n = int((row != 0).sum())
        for p in range(1, n - 1, 2):            # entity positions 1, 3, 5, ...
            e, r = int(row[p]) - e0, int(row[p + 1]) - r0
            bi.setdefault(e, {}).setdefault(r, 0)
            bi[e][r] += 1
            rel_all[r] = rel_all.get(r, 0) + 1
            if p + 2 < n:
                t2 = int(w.ent_type[int(row[p + 2]) - e0])
                tri.setdefault((e, r), {}).setdefault(t2, 0)
                tri[(e, r)][t2] += 1
                rel_next.setdefault(r, {}).setdefault(t2, 0)
                rel_next[r][t2] += 1
    return tri, bi, rel_next, rel_all


# ---------------------------------------------------------------------------
# Prompt lists
# ---------------------------------------------------------------------------


def prefix_to(w: World, e: int, j: int, rng: np.random.Generator) -> list | None:
    """A walk of j hops that ends at entity e, using only training transitions."""
    items = [("e", e)]
    cur = e
    for _ in range(j):
        t = int(w.ent_type[cur])
        cands = [(e2, r) for (t1, r), t2 in w.tgt.items() if t2 == t
                 for e2 in w.ents_of[t1] if e2 not in w.end_only and r in w.train_rels[e2]]
        if not cands:
            return None
        e2, r = cands[int(rng.integers(len(cands)))]
        items = [("e", int(e2)), ("r", int(r))] + items
        cur = int(e2)
    return items


def to_tokens(w: World, items: list) -> list:
    return [w.vocab["BOS"]] + [ent_tok(w, x) if k == "e" else rel_tok(w, x) for k, x in items]


def build_prompts(w: World, cfg: Config, tri: dict, bi: dict, rng: np.random.Generator) -> dict:
    """The four prompt lists, by the rules in the module docstring. Each prompt records the
    position of the key entity, its type, the relation (R1/S1), and the set of correct answers
    as types (R1/S1) or relations (R2/S2)."""
    out = {"R1": [], "S1": [], "R2": [], "S2": []}
    seen_pairs = {k for k, c in tri.items() if sum(c.values()) >= cfg.min_seen}
    for (e, r) in sorted(w.held_out):
        t = int(w.ent_type[e])
        mates = [m for m in w.ents_of[t] if (int(m), r) in seen_pairs]
        for j in range(cfg.prompts_per_pair):
            pre = prefix_to(w, e, j, rng)
            if pre is None or not mates:
                continue
            m = int(mates[int(rng.integers(len(mates)))])
            pre_m = prefix_to(w, m, j, rng)
            if pre_m is None:
                continue
            for name, ent, p in (("R1", e, pre), ("S1", m, pre_m)):
                out[name].append({"tokens": to_tokens(w, p + [("r", r)]), "ent": ent, "type": t,
                                  "rel": r, "pos": len(p), "answer_type": w.tgt[(t, r)]})
    seen_src = {e for e, c in bi.items() if sum(c.values()) >= cfg.min_seen}
    for e in sorted(w.end_only):
        t = int(w.ent_type[e])
        mates = [m for m in w.ents_of[t] if int(m) in seen_src]
        for j in range(cfg.prompts_per_pair):
            pre = prefix_to(w, e, j, rng)
            if pre is None or not mates:
                continue
            m = int(mates[int(rng.integers(len(mates)))])
            pre_m = prefix_to(w, m, j, rng)
            if pre_m is None:
                continue
            for name, ent, p in (("R2", e, pre), ("S2", m, pre_m)):
                out[name].append({"tokens": to_tokens(w, p), "ent": ent, "type": t,
                                  "pos": len(p), "answer_rels": list(w.out[t])})
    # 'pos' is the token index of the key entity: BOS is index 0, so item k is index k+1 and
    # the entity is item len(prefix)-1, i.e. token index len(prefix).
    return out


def context_vectors(w: World, toks: np.ndarray) -> np.ndarray:
    """Per entity: normalized counts of the relation before it and of the relation after it in
    training (2 * n_rel values). The input to the distributional baseline."""
    V = np.zeros((w.n_ent, 2 * w.n_rel))
    e0, r0 = w.vocab["ent0"], w.vocab["rel0"]
    for row in toks:
        n = int((row != 0).sum())
        for p in range(1, n, 2):
            e = int(row[p]) - e0
            if p >= 3:
                V[e, int(row[p - 1]) - r0] += 1
            if p + 1 < n:
                V[e, w.n_rel + int(row[p + 1]) - r0] += 1
    for half in (slice(0, w.n_rel), slice(w.n_rel, 2 * w.n_rel)):
        tot = V[:, half].sum(1, keepdims=True)
        V[:, half] = np.divide(V[:, half], tot, out=np.zeros_like(V[:, half]), where=tot > 0)
    return V


def distributional_vote(V: np.ndarray, e: int, cands: list, counts: list, k: int = 10):
    """Most voted answer among the k candidates whose context vectors are closest (cosine) to
    e's. counts[i] is a dict answer -> training count for candidate i."""
    if not cands:
        return None
    C = V[cands]
    sims = C @ V[e] / (np.linalg.norm(C, axis=1) * np.linalg.norm(V[e]) + 1e-12)
    votes = {}
    for i in np.argsort(-sims, kind="stable")[:k]:
        for a, c in counts[i].items():
            votes[a] = votes.get(a, 0) + c
    return max(sorted(votes), key=lambda a: votes[a]) if votes else None


def ngram_baselines(w: World, prompts: dict, tri: dict, bi: dict, rel_next: dict,
                    rel_all: dict, V: np.ndarray | None = None) -> dict:
    """Dumbest baselines. Surface: token trigram (e, r) -> most frequent next type, backing off
    to r -> most frequent next type; token bigram e -> most frequent next rel, backing off to the
    most frequent rel. Oracle: the true type and the ontology (ceiling, 1.0 by construction)."""
    def argmax(c):
        return max(sorted(c), key=lambda k: c[k]) if c else None

    res = {}
    for name in ("R1", "S1"):
        hits = []
        for p in prompts[name]:
            guess = argmax(tri.get((p["ent"], p["rel"]), {}))
            if guess is None:
                guess = argmax(rel_next.get(p["rel"], {}))
            hits.append(guess == p["answer_type"])
        res[name] = {"surface": float(np.mean(hits)) if hits else None, "oracle": 1.0}
        if V is not None:
            dh = []
            for p in prompts[name]:
                cands = [e for (e, r), c in tri.items() if r == p["rel"] and e != p["ent"]]
                guess = distributional_vote(V, p["ent"], cands,
                                            [tri[(e, p["rel"])] for e in cands])
                dh.append(guess == p["answer_type"])
            res[name]["distributional"] = float(np.mean(dh)) if dh else None
    for name in ("R2", "S2"):
        hits = []
        for p in prompts[name]:
            guess = argmax(bi.get(p["ent"], {}))
            if guess is None:
                guess = argmax(rel_all)
            hits.append(guess in p["answer_rels"])
        res[name] = {"surface": float(np.mean(hits)) if hits else None, "oracle": 1.0}
        if V is not None:
            cands = [e for e in bi if e not in {q["ent"] for q in prompts[name]}]
            Vq = V
            if name == "R2":            # an end-only entity has no out-relations: compare the
                Vq = V.copy()           # in-relation half only
                Vq[:, w.n_rel:] = 0
            dh = []
            for p in prompts[name]:
                c2 = [e for e in cands if e != p["ent"]]
                guess = distributional_vote(Vq, p["ent"], c2, [bi[e] for e in c2])
                dh.append(guess in p["answer_rels"])
            res[name]["distributional"] = float(np.mean(dh)) if dh else None
    return res


# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------


class Block(nn.Module):
    def __init__(self, d: int, h: int, d_mlp: int):
        super().__init__()
        self.ln1, self.ln2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.attn = nn.MultiheadAttention(d, h, batch_first=True)
        self.mlp = nn.Sequential(nn.Linear(d, d_mlp), nn.GELU(), nn.Linear(d_mlp, d))

    def forward(self, x, mask):
        a = self.ln1(x)
        x = x + self.attn(a, a, a, attn_mask=mask, need_weights=False)[0]
        return x + self.mlp(self.ln2(x))


class GPT(nn.Module):
    """Small pre-LN decoder with tied input and output vectors. `frozen` (optional) fixes the
    vectors of some tokens (positive control)."""

    def __init__(self, vocab: int, n_ctx: int, cfg: Config, frozen: torch.Tensor | None = None,
                 frozen_rows: torch.Tensor | None = None):
        super().__init__()
        self.tok = nn.Parameter(torch.randn(vocab, cfg.d_model) * 0.02)
        self.pos = nn.Parameter(torch.randn(n_ctx, cfg.d_model) * 0.02)
        self.blocks = nn.ModuleList([Block(cfg.d_model, cfg.n_head, cfg.d_mlp)
                                     for _ in range(cfg.n_layer)])
        self.ln_f = nn.LayerNorm(cfg.d_model)
        self.register_buffer("frozen", frozen if frozen is not None else torch.zeros(0))
        self.register_buffer("frozen_rows", frozen_rows if frozen_rows is not None
                             else torch.zeros(vocab, dtype=torch.bool))

    def emb(self) -> torch.Tensor:
        if self.frozen.numel() == 0:
            return self.tok
        return torch.where(self.frozen_rows[:, None], self.frozen, self.tok)

    def forward(self, idx, patch=None, return_resid=False):
        """patch: (layer, pos, fn) with fn(h_pos) -> new h_pos, applied to the residual stream
        after block `layer` (layer 0 = after the embedding). return_resid: list of residuals."""
        T = idx.shape[1]
        E = self.emb()
        x = E[idx] + self.pos[:T]
        mask = torch.triu(torch.full((T, T), float("-inf"), device=idx.device), 1)
        resid = []
        for layer in range(len(self.blocks) + 1):
            if patch is not None and patch[0] == layer:
                x = x.clone()
                x[:, patch[1]] = patch[2](x[:, patch[1]])
            resid.append(x)
            if layer < len(self.blocks):
                x = self.blocks[layer](x, mask)
        logits = self.ln_f(x) @ E.T
        return (logits, resid) if return_resid else logits


def train_model(model: GPT, toks: np.ndarray, cfg: Config, seed: int) -> dict:
    g = torch.Generator().manual_seed(seed)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    X = torch.from_numpy(toks)
    losses = []
    model.train()
    for step in range(cfg.steps):
        b = X[torch.randint(len(X), (cfg.batch,), generator=g)]
        logits = model(b[:, :-1])
        loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), b[:, 1:].reshape(-1),
                               ignore_index=0)
        opt.zero_grad()
        loss.backward()
        opt.step()
        if step % 100 == 0 or step == cfg.steps - 1:
            losses.append(float(loss.detach()))
    model.eval()
    return {"final_loss": losses[-1] if losses else None, "loss_curve": losses}


# ---------------------------------------------------------------------------
# Evaluation helpers
# ---------------------------------------------------------------------------


def batch_prompts(prompts: list) -> dict:
    """Group prompts by length so that every batch has equal positions."""
    groups = {}
    for i, p in enumerate(prompts):
        groups.setdefault(len(p["tokens"]), []).append(i)
    return groups


@torch.no_grad()
def predictions(model: GPT, prompts: list, patch_fn=None) -> np.ndarray:
    """Argmax token at the last position for every prompt. patch_fn(i_list) -> patch or None."""
    out = np.zeros(len(prompts), np.int64)
    for L, idx in batch_prompts(prompts).items():
        X = torch.tensor([prompts[i]["tokens"] for i in idx])
        patch = patch_fn(idx) if patch_fn else None
        logits = model(X, patch=patch)
        out[idx] = logits[:, -1].argmax(-1).numpy()
    return out


def tok_type(w: World, tok: int) -> int:
    e = tok - w.vocab["ent0"]
    return int(w.ent_type[e]) if 0 <= e < w.n_ent else -1


def tok_rel(w: World, tok: int) -> int:
    r = tok - w.vocab["rel0"]
    return r if 0 <= r < w.n_rel else -1


def behaviour(model: GPT, w: World, prompts: dict) -> dict:
    res = {}
    for name in ("R1", "S1"):
        if not prompts[name]:
            res[name] = None
            continue
        pred = predictions(model, prompts[name])
        res[name] = float(np.mean([tok_type(w, int(t)) == p["answer_type"]
                                   for t, p in zip(pred, prompts[name])]))
    for name in ("R2", "S2"):
        if not prompts[name]:
            res[name] = None
            continue
        pred = predictions(model, prompts[name])
        res[name] = float(np.mean([tok_rel(w, int(t)) in p["answer_rels"]
                                   for t, p in zip(pred, prompts[name])]))
    return res


@torch.no_grad()
def entity_residuals(model: GPT, w: World, toks: np.ndarray) -> tuple[list, np.ndarray, np.ndarray]:
    """Residuals at every entity position, per layer. Returns (list of (N, d) arrays per layer,
    entity ids (N,), walk index (N,))."""
    X = torch.from_numpy(toks)
    _, resid = model(X, return_resid=True)
    e0 = w.vocab["ent0"]
    is_ent = (X >= e0)
    rows, cols = torch.nonzero(is_ent, as_tuple=True)
    feats = [r[rows, cols].numpy() for r in resid]
    ents = (X[rows, cols] - e0).numpy()
    return feats, ents, rows.numpy()


def control_labels(w: World, rng: np.random.Generator) -> np.ndarray:
    """Hewitt & Liang control task: a random entity -> label map with the same label sizes."""
    return w.ent_type[rng.permutation(w.n_ent)]


def fit_probe(Xtr, ytr, C: float, n_classes: int):
    """Multinomial logistic regression on standardized features. Returns (predict fn,
    raw-space class directions (n_classes, d))."""
    from sklearn.linear_model import LogisticRegression
    mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-6
    clf = LogisticRegression(C=C, max_iter=3000)
    clf.fit((Xtr - mu) / sd, ytr)
    W = np.zeros((n_classes, Xtr.shape[1]))
    present = clf.classes_
    W[present] = clf.coef_ if len(present) > 2 else np.vstack([-clf.coef_, clf.coef_])
    return (lambda X: clf.predict((X - mu) / sd)), W / sd


def probe_layers(model: GPT, w: World, cfg: Config, rng: np.random.Generator) -> dict:
    """Per layer: held-out-entity accuracy (real and control labels) and same-entity accuracy
    (real and control). Also returns the fitted real-label direction matrix per layer."""
    toks = make_walks(w, cfg, rng, cfg.n_probe_walks)
    feats, ents, walk_id = entity_residuals(model, w, toks)
    ctrl = control_labels(w, rng)
    # held-out entities: half of each type's entities in the probe test set
    test_ents = set()
    for t in range(w.n_types):
        es = rng.permutation(w.ents_of[t])
        test_ents |= set(es[: len(es) // 2].tolist())
    te = np.array([e in test_ents for e in ents])
    # same-entity split: by walk, 80/20
    te_walk = rng.random(len(toks)) < 0.2
    te2 = te_walk[walk_id]
    layers = []
    for L, X in enumerate(feats):
        row = {"layer": L}
        for lab_name, lab in (("real", w.ent_type), ("control", ctrl)):
            y = lab[ents]
            pred, W = fit_probe(X[~te], y[~te], cfg.probe_C, w.n_types)
            row[f"heldout_{lab_name}"] = float(np.mean(pred(X[te]) == y[te]))
            if lab_name == "real":
                row["_W"] = W
                Xtr, ytr = X[~te], y[~te]
                row["_M"] = np.vstack([Xtr[ytr == t].mean(0) if (ytr == t).any()
                                       else Xtr.mean(0) for t in range(w.n_types)])
                # top principal components of all entity-position residuals, rank K-1
                Xc = X - X.mean(0, keepdims=True)
                row["_PC"] = np.linalg.svd(Xc, full_matrices=False)[2][: w.n_types - 1].T
            pred2, _ = fit_probe(X[~te2], y[~te2], cfg.probe_C, w.n_types)
            row[f"same_{lab_name}"] = float(np.mean(pred2(X[te2]) == y[te2]))
        row["heldout_selectivity"] = row["heldout_real"] - row["heldout_control"]
        row["same_selectivity"] = row["same_real"] - row["same_control"]
        layers.append(row)
    return {"layers": layers, "n_positions": int(len(ents)), "n_test_positions": int(te.sum())}


def type_subspace(W: np.ndarray) -> np.ndarray:
    """Orthonormal basis (d, K-1) of the span of the centered class directions (or class
    means). Centering K rows leaves at most K-1 dimensions; the cap removes a rounding residue
    that can pass the threshold with float32 inputs."""
    Wc = W - W.mean(0, keepdims=True)
    U, S, Vt = np.linalg.svd(Wc, full_matrices=False)
    k = min(int((S > S.max() * 1e-6).sum()), W.shape[0] - 1)
    return Vt[:k].T


def layer_bases(layer_row: dict) -> dict:
    """Orthonormal bases of the three candidate type subspaces at one layer."""
    return {"class_mean": type_subspace(layer_row["_M"]),
            "probe": type_subspace(layer_row["_W"]),
            "top_pc": layer_row["_PC"]}


def random_subspace(d: int, k: int, rng: np.random.Generator) -> np.ndarray:
    Q, _ = np.linalg.qr(rng.standard_normal((d, k)))
    return Q


def pair_sources(w: World, cfg: Config, bases: list, same_type: bool,
                 rng: np.random.Generator) -> list:
    """For each base prompt "... e_b r", one source prompt "... e_s r" with the same prefix
    length and relation. Different-type sources need tgt(type(e_s), r) != tgt(type(e_b), r).
    Same-type sources use another entity of type(e_b)."""
    srcs = []
    for p in bases:
        r, tb = p["rel"], p["type"]
        if same_type:
            cands = [e for e in w.ents_of[tb] if e != p["ent"] and e not in w.end_only]
        else:
            cands = [e for t in range(w.n_types) if (t, r) in w.tgt
                     and w.tgt[(t, r)] != w.tgt[(tb, r)] for e in w.ents_of[t]
                     if e not in w.end_only]
        e_s = int(cands[int(rng.integers(len(cands)))])
        pre = prefix_to(w, e_s, (p["pos"] - 1) // 2, rng)
        t_s = int(w.ent_type[e_s])
        srcs.append({"tokens": to_tokens(w, pre + [("r", r)]), "ent": e_s, "type": t_s,
                     "rel": r, "pos": p["pos"], "answer_type": w.tgt[(t_s, r)]})
    return srcs


@torch.no_grad()
def interchange(model: GPT, w: World, cfg: Config, prompts: list, layer: int, bases: dict,
                rng: np.random.Generator) -> dict:
    """Interchange intervention accuracy on one prompt list (R1 or S1), at one layer, for every
    subspace in `bases` (name -> orthonormal basis, d x k). All subspaces use the same kept bases
    and the same sources. Per subspace: IIA, its own random-subspace null at the same rank
    (cfg.n_random_subspaces draws), its own same-type null, and its complement. Also the full
    residual patch (one value, shared)."""
    if not prompts:
        return {"n_bases": 0}
    pred0 = predictions(model, prompts)
    keep = [i for i, (t, p) in enumerate(zip(pred0, prompts))
            if tok_type(w, int(t)) == p["answer_type"]]
    kept = [prompts[i] for i in keep]
    res = {"n_prompts": len(prompts), "n_bases": len(kept)}
    if not kept:
        return res
    d = next(iter(bases.values())).shape[0]

    def run(srcs, P):
        """Patch every kept base with its source along projector P (None = full residual)."""
        hs = {}
        for L, idx in batch_prompts(srcs).items():
            X = torch.tensor([srcs[i]["tokens"] for i in idx])
            _, resid = model(X, return_resid=True)
            for k, i in enumerate(idx):
                hs[i] = resid[layer][k, srcs[i]["pos"]]
        out = np.zeros(len(kept), np.int64)
        for L, idx in batch_prompts(kept).items():
            pos = kept[idx[0]]["pos"]
            assert all(kept[i]["pos"] == pos for i in idx)
            X = torch.tensor([kept[i]["tokens"] for i in idx])
            H = torch.stack([hs[i] for i in idx])

            def fn(h, H=H):
                if P is None:
                    return H
                return h + (H - h) @ P

            logits = model(X, patch=(layer, pos, fn))
            out[idx] = logits[:, -1].argmax(-1).numpy()
        return np.array([tok_type(w, int(t)) for t in out])

    diff = pair_sources(w, cfg, kept, same_type=False, rng=rng)
    same = pair_sources(w, cfg, kept, same_type=True, rng=rng)
    want = np.array([s["answer_type"] for s in diff])
    base_ans = np.array([b["answer_type"] for b in kept])
    res["iia_full"] = float(np.mean(run(diff, None) == want))
    res["subspaces"] = {}
    for name, B in bases.items():
        P = torch.tensor(B @ B.T, dtype=torch.float32)
        rnd = []
        for _ in range(cfg.n_random_subspaces):
            Q = torch.tensor(random_subspace(d, B.shape[1], rng), dtype=torch.float32)
            rnd.append(float(np.mean(run(diff, Q @ Q.T) == want)))
        res["subspaces"][name] = {
            "rank": int(B.shape[1]),
            "iia": float(np.mean(run(diff, P) == want)),
            "iia_complement": float(np.mean(run(diff, torch.eye(d) - P) == want)),
            "iia_random_subspace": float(np.mean(rnd)) if rnd else None,
            "sametype_change_rate": float(np.mean(run(same, P) != base_ans)),
        }
    return res


# ---------------------------------------------------------------------------
# One run
# ---------------------------------------------------------------------------


@dataclass
class RunSpec:
    seed: int
    arm: str
    cfg: Config


def set_determinism(seed: int) -> None:
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(1)


def run_one(spec: RunSpec, training_only: bool = False) -> dict:
    """training_only=True (pilot) returns the world summary, the loss curve and S1/S2 accuracy,
    and computes no R-list, probe or interchange metric."""
    t0 = time.time()
    cfg = spec.cfg
    set_determinism(spec.seed)
    rng = np.random.default_rng(spec.seed)
    w = make_world(cfg, rng)
    data_rng = np.random.default_rng(spec.seed + 1)
    neg = spec.arm == "neg_control"
    toks = make_walks(w, cfg, data_rng, cfg.n_train_walks, neg_control=neg)
    tri, bi, rel_next, rel_all = count_ngrams(w, make_walks(w, cfg, np.random.default_rng(
        spec.seed + 1), cfg.n_train_walks)) if neg else count_ngrams(w, toks)
    # prompt lists use the canonical world in every arm
    prompts = build_prompts(w, cfg, tri, bi, np.random.default_rng(spec.seed + 2))
    frozen = rows = None
    if spec.arm == "pos_control":
        g = np.random.default_rng(spec.seed + 3)
        U = g.standard_normal((w.n_types, cfg.d_model)) * 0.02
        F_ = np.zeros((w.vocab["size"], cfg.d_model))
        rows_np = np.zeros(w.vocab["size"], bool)
        for e in range(w.n_ent):
            F_[ent_tok(w, e)] = U[w.ent_type[e]] + cfg.pos_noise * 0.02 * g.standard_normal(cfg.d_model)
            rows_np[ent_tok(w, e)] = True
        frozen = torch.tensor(F_, dtype=torch.float32)
        rows = torch.tensor(rows_np)
    model = GPT(w.vocab["size"], toks.shape[1], cfg, frozen, rows)
    train = {"final_loss": None, "loss_curve": []}
    if spec.arm != "untrained":
        train = train_model(model, toks, cfg, spec.seed + 4)
    beh = behaviour(model, w, prompts)
    row = {
        "seed": spec.seed, "arm": spec.arm, "config": asdict(cfg),
        "world": {"n_entities": w.n_ent, "n_held_out_pairs": len(w.held_out),
                  "n_end_only": len(w.end_only),
                  "prompt_counts": {k: len(v) for k, v in prompts.items()}},
        "train": train,
        "behaviour_S": {"S1": beh["S1"], "S2": beh["S2"]},
    }
    if training_only:
        row["wall_s"] = time.time() - t0
        return row
    row["behaviour"] = beh
    V = context_vectors(w, toks if not neg else make_walks(
        w, cfg, np.random.default_rng(spec.seed + 1), cfg.n_train_walks))
    row["baselines"] = ngram_baselines(w, prompts, tri, bi, rel_next, rel_all, V)
    probe = probe_layers(model, w, cfg, np.random.default_rng(spec.seed + 5))
    # primary layer: highest held-out-entity selectivity (ties -> earliest layer)
    sel = [L["heldout_selectivity"] for L in probe["layers"]]
    primary = int(np.argmax(sel))
    row["probe"] = {"layers": [{k: v for k, v in L.items() if not k.startswith("_")}
                               for L in probe["layers"]],
                    "primary_layer": primary, "n_positions": probe["n_positions"]}
    if spec.arm in ("main", "pos_control"):
        # every layer, both lists, all three subspaces; the primary layer's entry is the
        # one that is scored (primary subspace only)
        row["interchange_by_layer"] = []
        for L in range(len(probe["layers"])):
            bases = layer_bases(probe["layers"][L])
            irng = np.random.default_rng(spec.seed + 6 + L)
            row["interchange_by_layer"].append(
                {"layer": L, **{name: interchange(model, w, cfg, prompts[name], L, bases, irng)
                                for name in ("R1", "S1")}})
        row["interchange"] = {k: row["interchange_by_layer"][primary][k] for k in ("R1", "S1")}
    row["wall_s"] = time.time() - t0
    return row


# ---------------------------------------------------------------------------
# Scoring
# ---------------------------------------------------------------------------


def boot_ci(x: np.ndarray, seed: int = BOOT_SEED, n: int = N_BOOT) -> tuple[float, float]:
    x = np.asarray(x, float)
    g = np.random.default_rng(seed)
    m = x[g.integers(0, len(x), (n, len(x)))].mean(1)
    return float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def stat(xs) -> dict:
    xs = np.array([x for x in xs if x is not None], float)
    if len(xs) == 0:
        return {"mean": None, "ci": None, "n": 0}
    return {"mean": float(xs.mean()), "ci": boot_ci(xs), "n": int(len(xs))}


def sub(r: dict, lst: str, name: str, key: str):
    """One interchange value for list `lst`, subspace `name`, at the primary layer."""
    return r["interchange"][lst].get("subspaces", {}).get(name, {}).get(key)


def summarise(rows: list) -> dict:
    """Decision rule (final marks, 2026-12-23). Only the primary subspace (class mean) enters
    the decision, the validity checks and the illusion flag. The probe and top-PC subspaces are
    reported in out["reported_subspaces"] and cannot change the label."""
    by = {a: [r for r in rows if r["arm"] == a] for a in ARMS}
    main = by["main"]
    P = PRIMARY_SUBSPACE

    def prim(r, key):
        return r["probe"]["layers"][r["probe"]["primary_layer"]][key]

    out = {"n_rows": {a: len(v) for a, v in by.items()}, "primary_subspace": P}
    present = stat([prim(r, "heldout_selectivity") for r in main])
    iia_r1 = stat([sub(r, "R1", P, "iia") for r in main])
    out["main"] = {
        "present_heldout_selectivity": present,
        "present_same_entity_selectivity": stat([prim(r, "same_selectivity") for r in main]),
        "iia_R1": iia_r1,
        "iia_S1": stat([sub(r, "S1", P, "iia") for r in main]),
        "iia_R1_full": stat([r["interchange"]["R1"].get("iia_full") for r in main]),
        "iia_R1_complement": stat([sub(r, "R1", P, "iia_complement") for r in main]),
        "iia_R1_random": stat([sub(r, "R1", P, "iia_random_subspace") for r in main]),
        "sametype_change_R1": stat([sub(r, "R1", P, "sametype_change_rate") for r in main]),
        "behaviour": {k: stat([r["behaviour"][k] for r in main]) for k in ("R1", "S1", "R2", "S2")},
        "surface_baseline": {k: stat([r["baselines"][k]["surface"] for r in main])
                             for k in ("R1", "S1", "R2", "S2")},
        "distributional_baseline": {k: stat([r["baselines"][k].get("distributional") for r in main])
                                    for k in ("R1", "S1", "R2", "S2")},
        "primary_layers": [r["probe"]["primary_layer"] for r in main],
        "n_bases_R1": [r["interchange"]["R1"]["n_bases"] for r in main],
    }
    # reported only: every non-primary subspace, both lists, primary layer and by layer
    rep = {}
    for name in REPORTED_SUBSPACES:
        rep[name] = {}
        for lst in ("R1", "S1"):
            rep[name][lst] = {k: stat([sub(r, lst, name, k) for r in main])
                              for k in ("iia", "iia_complement", "iia_random_subspace",
                                        "sametype_change_rate")}
        full = out["main"]["iia_R1_full"]["mean"]
        m_ = rep[name]["R1"]["iia"]["mean"]
        rep[name]["illusion_flag_R1"] = (m_ is not None and full is not None and m_ > full + 0.05)
        rep[name]["pos_control_iia_R1"] = stat([sub(r, "R1", name, "iia")
                                                for r in by["pos_control"]])
    n_layers = max((len(r.get("interchange_by_layer", [])) for r in main), default=0)
    rep["by_layer"] = [
        {"layer": L, **{f"{name}_{lst}": stat([r["interchange_by_layer"][L][lst]
                                                .get("subspaces", {}).get(name, {}).get("iia")
                                                for r in main])["mean"]
                        for name in SUBSPACES for lst in ("R1", "S1")},
         "full_R1": stat([r["interchange_by_layer"][L]["R1"].get("iia_full")
                          for r in main])["mean"]}
        for L in range(n_layers)]
    out["reported_subspaces"] = rep
    if by["untrained"]:
        out["untrained_heldout_real"] = stat([max(L["heldout_real"] for L in r["probe"]["layers"])
                                              for r in by["untrained"]])
    pos = by["pos_control"]
    neg = by["neg_control"]
    pos_iia = stat([sub(r, "R1", P, "iia") for r in pos])["mean"]
    checks = {
        "admission_S1": all(r["behaviour"]["S1"] is not None and r["behaviour"]["S1"] >= ADMIT_S1_MIN
                            for r in main),
        "min_bases": all(r["interchange"]["R1"]["n_bases"] >= MIN_BASES for r in main),
        "null_random": (iia := out["main"]["iia_R1_random"]["mean"]) is not None
                       and iia <= NULL_RANDOM_MAX,
        "null_sametype": (st := out["main"]["sametype_change_R1"]["mean"]) is not None
                         and st <= NULL_SAMETYPE_MAX,
        "pos_control": bool(pos) and all(prim(r, "heldout_real") >= POS_PROBE_MIN for r in pos)
                       and pos_iia is not None and pos_iia >= POS_IIA_MIN,
        "neg_control": bool(neg) and stat([prim(r, "heldout_selectivity") for r in neg])["mean"]
                       < NEG_SELECT_MAX,
    }
    out["checks"] = checks
    if not all(checks.values()):
        decision = "NOT SCORABLE"
    elif not (present["mean"] >= PRESENT_MIN and present["ci"][0] >= PRESENT_CI_LO):
        decision = "NOT SHOWN PRESENT"
    elif iia_r1["mean"] >= USED_MIN and iia_r1["ci"][0] >= USED_CI_LO:
        decision = "PRESENT AND USED"
    elif iia_r1["mean"] <= NOT_USED_MAX and iia_r1["ci"][1] <= NOT_USED_CI_HI:
        decision = "PRESENT, NOT USED"
    else:
        decision = "PRESENT, USE UNRESOLVED"
    out["decision"] = decision
    # anomaly flags (gate 6): audit before interpreting (primary subspace only)
    m = out["main"]
    flags = []
    if m["iia_R1"]["mean"] is not None and m["iia_R1_full"]["mean"] is not None and \
            m["iia_R1"]["mean"] > m["iia_R1_full"]["mean"] + 0.05:
        flags.append("class-mean subspace patch beats the full patch (possible subspace illusion)")
    if m["behaviour"]["R1"]["mean"] is not None and m["behaviour"]["S1"]["mean"] is not None and \
            m["behaviour"]["R1"]["mean"] > m["behaviour"]["S1"]["mean"]:
        flags.append("R1 accuracy above S1 accuracy")
    if any(L == 0 for L in m["primary_layers"]):
        flags.append("primary layer is the embedding layer in some seed")
    out["anomaly_flags"] = flags
    return out


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def env_record() -> dict:
    here = os.path.abspath(__file__)
    lock = os.path.join(os.path.dirname(os.path.dirname(here)), "shortcut_reliance",
                        "requirements_A.lock")
    import scipy
    import sklearn
    return {"python": sys.version, "platform": platform.platform(), "torch": torch.__version__,
            "numpy": np.__version__, "scipy": scipy.__version__, "sklearn": sklearn.__version__,
            "torch_threads": torch.get_num_threads(),
            "script_sha256": hashlib.sha256(open(here, "rb").read()).hexdigest(),
            "requirements_A_lock_sha256": hashlib.sha256(open(lock, "rb").read()).hexdigest()
            if os.path.exists(lock) else None}


def main() -> None:
    ap = argparse.ArgumentParser()
    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument("--smoke", action="store_true")
    mode.add_argument("--pilot", action="store_true")
    mode.add_argument("--scored", action="store_true")
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    ap.add_argument("--out", default=None)
    ap.add_argument("--seed", type=int, default=None,
                    help="run only this seed of the chosen mode (to run seeds as separate processes)")
    args = ap.parse_args()
    here = os.path.dirname(os.path.abspath(__file__))
    if args.smoke:
        specs = [RunSpec(s, a, SMOKE) for s in SMOKE_SEEDS for a in ARMS]
        out = args.out or os.path.join(os.environ.get("TMPDIR", "/tmp"), "o3_smoke.json")
    elif args.pilot:
        specs = [RunSpec(s, "main", Config()) for s in PILOT_SEEDS]
        out = args.out or os.path.join(here, "results", "O3_pilot.json")
    else:
        import glob
        if not glob.glob(os.path.join(here, "PREREG_O3_ONTOLOGY_USE_*.md")):
            sys.exit("Scored run refused: no locked PREREG_O3_ONTOLOGY_USE_<date>.md file.")
        specs = [RunSpec(s, a, Config()) for s in SCORED_SEEDS for a in ARMS]
        out = args.out or os.path.join(here, "results", "O3_ontology_use_scored.json")
    if args.seed is not None:
        specs = [sp for sp in specs if sp.seed == args.seed]
        if not specs:
            sys.exit(f"seed {args.seed} is not in this mode's seed list")
    t0 = time.time()
    if args.workers > 1 and len(specs) > 1:
        from concurrent.futures import ProcessPoolExecutor
        with ProcessPoolExecutor(args.workers) as ex:
            rows = list(ex.map(run_one, specs, [args.pilot] * len(specs)))
    else:
        rows = [run_one(s, training_only=args.pilot) for s in specs]
    res = {"env": env_record(), "mode": "smoke" if args.smoke else "pilot" if args.pilot else "scored",
           "wall_s": time.time() - t0, "rows": rows}
    if args.smoke or args.scored:
        res["summary"] = summarise(rows)
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out, "w") as f:
        json.dump(res, f, indent=1, default=float)
    print(f"wrote {out} ({len(rows)} rows, {res['wall_s']:.1f} s)")
    if args.smoke:
        print("smoke decision (meaningless at this size):", res["summary"]["decision"])


if __name__ == "__main__":
    main()
