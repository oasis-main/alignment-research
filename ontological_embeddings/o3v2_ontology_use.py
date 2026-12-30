"""O3 version 2: does a trained model represent the ontology in its entity vectors, and does its
answer depend on that part of the vectors?

Pre-registration: ontological_embeddings/PREREG_O3V2_ONTOLOGY_USE_<date>.md.
Author: Claude Code (design and science code).

Version 1 (o3_ontology_use.py, lock a64c7ad) scored NOT SCORABLE on 2026-12-23 because its positive
and negative controls failed. See RESULTS_O3_ONTOLOGY_USE_2026-12-23.md. This file imports the
version 1 code without a change. The world, the model, the training, the prompt lists, the probe,
the interchange, the pass marks and the decision function are the version 1 code. The differences
are all in this file:

  1. The scored layer is fixed at layer 0 (token vector + position vector), for the probe and for
     the interchange. Version 1 chose the layer with the highest probe selectivity.
  2. The probe, the class means and the principal components are fitted and tested only on the first
     entity of each walk (position 1). Version 1 used every entity position. At position 1 there is
     no earlier relation, and the types are close to uniform, so neither the walk nor the position
     shows the type, at any layer.
  3. New seeds, 100 apart, so that the derived seeds (run seed + 1 ... + 9, + 50 ... + 53) of two
     runs never coincide.
  4. The pilot runs all four arms. The three arms that are not `main` get every metric; `main` gets
     training metrics only, so no value of the claim is seen before the lock.
  5. Reported only: the full patch at the entity position and at the last position, by layer; the
     probe accuracy by the number of earlier relations, with a filter that sees only relations; a
     classifier that sees only the position; class-mean IIA by prefix length; the kind of token that
     the model answers on R2.
  6. The anomaly flags fit the fixed layer (see `summarise_v2`).

Commands (repo .venv; CPU):
  python ontological_embeddings/o3v2_ontology_use.py --smoke
  python ontological_embeddings/o3v2_ontology_use.py --pilot  [--seed S --arm A]
  python ontological_embeddings/o3v2_ontology_use.py --scored --workers 5   # only after the lock
  python ontological_embeddings/o3v2_ontology_use.py --merge a.json b.json ... --out all.json
"""
from __future__ import annotations

import argparse
import glob
import hashlib
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import o3_check_failure_diagnostic as diag  # noqa: E402
import o3_ontology_use as o3  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
SCORED_LAYER = 0
PROBE_POSITION = 1                              # the first entity of a walk (0 is BOS)
SCORED_SEEDS = list(range(22000, 23000, 100))   # 22000, 22100, ..., 22900
PILOT_SEEDS = [23200, 23300]                    # never scored
SMOKE_SEEDS = [23990]                           # code test only
KEPT_MIN = 0.5                                  # audit trigger: kept fraction of R1 bases
CODE_FILES = ["o3v2_ontology_use.py", "o3_ontology_use.py", "o3_check_failure_diagnostic.py"]


def code_hashes() -> dict:
    return {f: hashlib.sha256(open(os.path.join(HERE, f), "rb").read()).hexdigest()
            for f in CODE_FILES}


def fix_layer(row: dict) -> dict:
    """Move the scored layer to SCORED_LAYER. The version 1 choice is kept as a reported value."""
    row["probe"]["layer_version1_rule"] = row["probe"]["primary_layer"]
    row["probe"]["primary_layer"] = SCORED_LAYER
    if "interchange_by_layer" in row:
        at = row["interchange_by_layer"][SCORED_LAYER]
        assert at["layer"] == SCORED_LAYER
        row["interchange"] = {k: at[k] for k in ("R1", "S1")}
    return row


def position_only(w: o3.World, cfg: o3.Config, seed: int) -> dict:
    """Selectivity of a classifier that sees only the position, on the probe walks and the probe
    split: at every entity position (version 1) and at position 1 (version 2)."""
    rng = np.random.default_rng(seed + 5)
    toks = o3.make_walks(w, cfg, rng, cfg.n_probe_walks)
    rows, cols = np.nonzero(toks >= w.vocab["ent0"])
    ents = toks[rows, cols] - w.vocab["ent0"]
    ctrl = o3.control_labels(w, rng)
    test = set()
    for t in range(w.n_types):
        es = rng.permutation(w.ents_of[t])
        test |= set(es[: len(es) // 2].tolist())
    te = np.isin(ents, list(test))
    acc = {}
    for name, lab in (("real", w.ent_type), ("control", ctrl)):
        y = lab[ents]
        best = {p: np.bincount(y[~te & (cols == p)], minlength=w.n_types).argmax()
                for p in np.unique(cols)}
        ok = np.array([best[p] for p in cols]) == y
        acc[name] = (float(ok[te].mean()), float(ok[te & (cols == PROBE_POSITION)].mean()))
    return {"all_positions": acc["real"][0] - acc["control"][0],
            "position_1": acc["real"][1] - acc["control"][1]}


def iia_by_prefix(model, w, cfg, prompts: list, basis: np.ndarray, seed: int) -> list:
    """Class-mean IIA at the scored layer, by the number of hops before the key entity. With a
    prefix, the earlier relations still point to the base type, so token and context disagree."""
    out = []
    for hops in range(3):
        part = [p for p in prompts if (p["pos"] - 1) // 2 == hops]
        res = o3.interchange(model, w, cfg, part, SCORED_LAYER, {o3.PRIMARY_SUBSPACE: basis},
                             np.random.default_rng(seed + 51 + hops))
        out.append({"hops": hops, "n_bases": res["n_bases"], "iia_full": res.get("iia_full"),
                    **res.get("subspaces", {}).get(o3.PRIMARY_SUBSPACE, {})})
    return out


def r2_answers(model, w, prompts: list) -> dict:
    """What kind of token the model answers on R2."""
    kinds = {"allowed_relation": 0, "other_relation": 0, "entity": 0, "pad_or_bos": 0}
    for tok, p in zip(o3.predictions(model, prompts), prompts):
        r = int(tok) - w.vocab["rel0"]
        if r < 0:
            kinds["pad_or_bos"] += 1
        elif r >= w.n_rel:
            kinds["entity"] += 1
        else:
            kinds["allowed_relation" if (p["type"], r) in w.tgt else "other_relation"] += 1
    return {k: v / len(prompts) for k, v in kinds.items()}


def run_one_v2(spec: o3.RunSpec, training_only: bool = False) -> dict:
    """One version 1 run with the scored layer and the probe position fixed, plus the reported-only
    measurements."""
    held = {}
    original, original_residuals, original_probe = o3.behaviour, o3.entity_residuals, o3.probe_layers

    def first_entity_residuals(model, w, toks):
        """entity_residuals, restricted to position 1. Same row order as the version 1 code."""
        feats, ents, walk = original_residuals(model, w, toks)
        keep = np.nonzero(toks >= w.vocab["ent0"])[1] == PROBE_POSITION
        return [f[keep] for f in feats], ents[keep], walk[keep]

    def keep_probe(*args):
        held["probe"] = original_probe(*args)
        return held["probe"]

    def keep_model(model, w, prompts):
        held.update(model=model, w=w, prompts=prompts)
        return original(model, w, prompts)

    # run_one looks these three names up at call time; the version 1 file itself is unchanged
    o3.behaviour, o3.entity_residuals, o3.probe_layers = \
        keep_model, first_entity_residuals, keep_probe
    try:
        row = o3.run_one(spec, training_only=training_only)
    finally:
        o3.behaviour, o3.entity_residuals, o3.probe_layers = \
            original, original_residuals, original_probe
    if training_only:
        return row
    row = fix_layer(row)
    row["probe"]["position"] = PROBE_POSITION
    row["probe_by_hop"] = diag.probe_by_hop(held["model"], held["w"], spec.cfg, spec.seed)
    row["position_only"] = position_only(held["w"], spec.cfg, spec.seed)
    row["r2_answers"] = r2_answers(held["model"], held["w"], held["prompts"]["R2"])
    if spec.arm in ("main", "pos_control") and row["interchange"]["R1"]["n_bases"] > 0:
        row["full_patch_by_position"] = diag.full_patch_two_positions(
            held["model"], held["w"], spec.cfg, held["prompts"]["R1"], spec.seed)
        basis = o3.layer_bases(held["probe"]["layers"][SCORED_LAYER])[o3.PRIMARY_SUBSPACE]
        row["iia_by_prefix_R1"] = iia_by_prefix(held["model"], held["w"], spec.cfg,
                                                held["prompts"]["R1"], basis, spec.seed)
    return row


def summarise_v2(rows: list) -> dict:
    """The version 1 decision function on the fixed layer, with flags that fit version 2."""
    for r in rows:
        if r["probe"]["primary_layer"] != SCORED_LAYER:
            raise ValueError("a row does not use the fixed layer")
    out = o3.summarise(rows)
    out["scored_layer"] = SCORED_LAYER
    main = [r for r in rows if r["arm"] == "main"]
    # the version 1 flag "primary layer is the embedding layer" is always true here
    flags = [f for f in out["anomaly_flags"] if "embedding layer" not in f]
    if any(r["interchange"]["R1"]["n_bases"] < KEPT_MIN * r["interchange"]["R1"]["n_prompts"]
           for r in main):
        flags.append("kept fraction of R1 bases below 0.5 in some seed")
    low = [r["seed"] for r in main if r["behaviour"]["R2"] < r["baselines"]["R2"]["surface"]]
    if low:
        flags.append(f"R2 accuracy below the token-table baseline in seeds {low}")
    out["anomaly_flags"] = flags
    out["untrained_layer0_selectivity"] = o3.stat(
        [r["probe"]["layers"][SCORED_LAYER]["heldout_selectivity"]
         for r in rows if r["arm"] == "untrained"])
    return out


def pilot_checks(rows: list) -> dict:
    """The version 1 marks for admission and for the two controls, on the pilot seeds. A failed
    check stops the lock. No probe, R-list or interchange value of `main` exists here."""
    by = {a: [r for r in rows if r["arm"] == a] for a in o3.ARMS}
    lay = [r["probe"]["layers"][SCORED_LAYER] for r in by["pos_control"]]
    pos_iia = [r["interchange"]["R1"]["subspaces"][o3.PRIMARY_SUBSPACE]["iia"]
               for r in by["pos_control"]]
    neg = [r["probe"]["layers"][SCORED_LAYER]["heldout_selectivity"] for r in by["neg_control"]]
    n = len(PILOT_SEEDS)
    complete = all(len(v) == n for v in by.values())
    checks = {
        "complete": complete,
        "admission_S1": all(r["behaviour_S"]["S1"] >= o3.ADMIT_S1_MIN for r in by["main"]),
        "pos_control": all(x["heldout_real"] >= o3.POS_PROBE_MIN for x in lay)
                       and bool(pos_iia) and sum(pos_iia) / len(pos_iia) >= o3.POS_IIA_MIN,
        "neg_control": bool(neg) and sum(neg) / len(neg) < o3.NEG_SELECT_MAX,
    }
    return {"checks": checks, "may_lock": all(checks.values()), "pos_control_iia": pos_iia,
            "pos_control_probe": [x["heldout_real"] for x in lay], "neg_control_selectivity": neg}


def locked_prereg() -> str:
    """The locked file must exist and must contain the hash of every code file."""
    found = glob.glob(os.path.join(HERE, "PREREG_O3V2_ONTOLOGY_USE_*.md"))
    if len(found) != 1:
        sys.exit("Scored run refused: need exactly one PREREG_O3V2_ONTOLOGY_USE_<date>.md file.")
    text = open(found[0]).read()
    for name, h in code_hashes().items():
        if h not in text:
            sys.exit(f"Scored run refused: the locked file does not contain the SHA-256 of {name}.")
    return found[0]


def write(out: str, mode: str, rows: list, wall: float) -> dict:
    env = o3.env_record()
    env["script_sha256"] = code_hashes()
    res = {"env": env, "mode": mode, "wall_s": wall, "rows": rows}
    if mode == "pilot":
        if len(rows) == len(PILOT_SEEDS) * len(o3.ARMS):
            res["pilot_checks"] = pilot_checks(rows)
    else:
        if len(rows) >= len(o3.ARMS):
            res["summary"] = summarise_v2(rows)
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    with open(out, "w") as f:
        json.dump(res, f, indent=1, default=float)
    print(f"wrote {out} ({len(rows)} rows, {wall:.1f} s)")
    return res


def main() -> None:
    ap = argparse.ArgumentParser()
    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument("--smoke", action="store_true")
    mode.add_argument("--pilot", action="store_true")
    mode.add_argument("--scored", action="store_true")
    mode.add_argument("--merge", nargs="+", metavar="FILE")
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--out", default=None)
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--arm", choices=o3.ARMS, default=None)
    args = ap.parse_args()

    if args.merge:
        parts = [json.load(open(p)) for p in args.merge]
        modes = {p["mode"] for p in parts}
        if len(modes) != 1 or any(p["env"]["script_sha256"] != code_hashes() for p in parts):
            sys.exit("Merge refused: the parts differ in mode or in code hash.")
        rows = [r for p in parts for r in p["rows"]]
        keys = [(r["seed"], r["arm"]) for r in rows]
        if len(set(keys)) != len(keys):
            sys.exit("Merge refused: a (seed, arm) pair occurs twice.")
        rows.sort(key=lambda r: (r["seed"], o3.ARMS.index(r["arm"])))
        name = modes.pop()
        out = args.out or os.path.join(HERE, "results", f"O3V2_{name}.json")
        res = write(out, name, rows, max(p["wall_s"] for p in parts))
        print(json.dumps(res.get("pilot_checks", {}), indent=1))
        return

    if args.smoke:
        name, seeds, cfg = "smoke", SMOKE_SEEDS, o3.SMOKE
        out = args.out or os.path.join(os.environ.get("TMPDIR", "/tmp"), "o3v2_smoke.json")
    elif args.pilot:
        name, seeds, cfg = "pilot", PILOT_SEEDS, o3.Config()
        out = args.out or os.path.join(HERE, "results", "O3V2_pilot.json")
    else:
        print("locked pre-registration:", locked_prereg())
        name, seeds, cfg = "scored", SCORED_SEEDS, o3.Config()
        out = args.out or os.path.join(HERE, "results", "O3V2_ontology_use_scored.json")
    specs = [o3.RunSpec(s, a, cfg) for s in seeds for a in o3.ARMS
             if args.seed in (None, s) and args.arm in (None, a)]
    if not specs:
        sys.exit("no run matches --seed / --arm")
    only = [args.pilot and sp.arm == "main" for sp in specs]
    t0 = time.time()
    if args.workers > 1 and len(specs) > 1:
        from concurrent.futures import ProcessPoolExecutor
        with ProcessPoolExecutor(args.workers) as ex:
            rows = list(ex.map(run_one_v2, specs, only))
    else:
        rows = [run_one_v2(s, t) for s, t in zip(specs, only)]
    write(out, name, rows, time.time() - t0)


if __name__ == "__main__":
    main()
