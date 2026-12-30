"""EXPLORATORY diagnostic for the two failed validity checks of the O3 scored run.

Written after the scored result was known. It imports the locked science code without a change and
cannot change the O3 label. It retrains single runs of the scored seeds (the CPU run is
deterministic, so each run is compared with its scored row) and asks:

1. Negative control: does the probe find the type only where earlier relations in the walk show
   it? Selectivity is split by hop (hop 0 = first entity, no relation before it). A Bayes filter
   that sees only the earlier relations, never an entity, gives the reference accuracy.
2. Positive control: when a patch at the entity position has no effect after block 1, has the
   type information already moved to the last position? The full residual at the LAST position is
   patched, layer by layer, next to the full patch at the entity position.

Usage: python o3_check_failure_diagnostic.py <arm> <seed> <out.json>
"""

import json
import sys

import numpy as np
import torch

import o3_ontology_use as o3


def bayes_filter(w, toks):
    """Predicted type at each entity position from the earlier relations only."""
    K, R = w.n_types, w.n_rel
    like = np.zeros((K, R))
    for t in range(K):
        es = [e for e in w.ents_of[t] if e not in w.end_only]
        for e in es:
            for r in w.train_rels[e]:
                like[t, r] += 1 / len(w.train_rels[e]) / len(es)
    r0, e0 = w.vocab["rel0"], w.vocab["ent0"]
    out = []
    for row in toks:
        p = np.full(K, 1 / K)
        for tok in row:
            if tok >= e0:
                out.append(int(np.argmax(p)))
            elif tok >= r0:
                q = np.zeros(K)
                for t in range(K):
                    if (t, tok - r0) in w.tgt:
                        q[w.tgt[(t, tok - r0)]] += p[t] * like[t, tok - r0]
                p = q / q.sum()
    return np.array(out)


def probe_by_hop(model, w, cfg, seed):
    """Same draws and same probe as probe_layers, with the test accuracy split by hop."""
    rng = np.random.default_rng(seed + 5)
    toks = o3.make_walks(w, cfg, rng, cfg.n_probe_walks)
    feats, ents, _ = o3.entity_residuals(model, w, toks)
    hop = (np.nonzero(toks >= w.vocab["ent0"])[1] - 1) // 2
    ctrl = o3.control_labels(w, rng)
    test = set()
    for t in range(w.n_types):
        es = rng.permutation(w.ents_of[t])
        test |= set(es[: len(es) // 2].tolist())
    te = np.array([e in test for e in ents])
    filt = bayes_filter(w, toks) == w.ent_type[ents]
    hops = sorted(set(hop.tolist()))
    res = {"n_by_hop": [int((te & (hop == h)).sum()) for h in hops],
           "filter_all": float(filt[te].mean()),
           "filter_by_hop": [float(filt[te & (hop == h)].mean()) for h in hops], "layers": []}
    for L, X in enumerate(feats):
        row = {"layer": L}
        for name, lab in (("real", w.ent_type), ("control", ctrl)):
            y = lab[ents]
            ok = o3.fit_probe(X[~te], y[~te], cfg.probe_C, w.n_types)[0](X) == y
            row[name] = float(ok[te].mean())
            row[f"{name}_by_hop"] = [float(ok[te & (hop == h)].mean()) for h in hops]
        res["layers"].append(row)
    return res


@torch.no_grad()
def full_patch_two_positions(model, w, cfg, prompts, seed):
    """Full-residual interchange on R1 at the entity position and at the last position."""
    pred0 = o3.predictions(model, prompts)
    kept = [p for t, p in zip(pred0, prompts) if o3.tok_type(w, int(t)) == p["answer_type"]]
    srcs = o3.pair_sources(w, cfg, kept, same_type=False, rng=np.random.default_rng(seed + 50))
    out = []
    for layer in range(cfg.n_layer + 1):
        row = {"layer": layer}
        for where in ("entity", "last"):
            hit = 0
            for _, idx in o3.batch_prompts(kept).items():
                Xb = torch.tensor([kept[i]["tokens"] for i in idx])
                Xs = torch.tensor([srcs[i]["tokens"] for i in idx])
                pos = kept[idx[0]]["pos"] if where == "entity" else Xb.shape[1] - 1
                H = model(Xs, return_resid=True)[1][layer][:, pos]
                pred = model(Xb, patch=(layer, pos, lambda h, H=H: H))[:, -1].argmax(-1).numpy()
                hit += sum(o3.tok_type(w, int(t)) == srcs[i]["answer_type"]
                           for t, i in zip(pred, idx))
            row[where] = hit / len(kept)
        out.append(row)
    return out


def main():
    arm, seed, path = sys.argv[1], int(sys.argv[2]), sys.argv[3]
    cfg = o3.Config()
    grabbed = {}
    # run_one builds the model and the world; keep references to both without changing the code
    orig_behaviour = o3.behaviour

    def grab(model, w, prompts):
        grabbed.update(model=model, w=w, prompts=prompts)
        return orig_behaviour(model, w, prompts)

    o3.behaviour = grab
    row = o3.run_one(o3.RunSpec(seed, arm, cfg), training_only=True)
    model, w, prompts = grabbed["model"], grabbed["w"], grabbed["prompts"]
    res = {"arm": arm, "seed": seed, "final_loss": row["train"]["final_loss"],
           "probe": probe_by_hop(model, w, cfg, seed)}
    if arm != "neg_control":
        res["full_patch"] = full_patch_two_positions(model, w, cfg, prompts["R1"], seed)
    with open(path, "w") as f:
        json.dump(res, f, indent=1)


if __name__ == "__main__":
    main()
