"""O1 design check: can a lookup rule already separate the 2026-10-23 conflicts from the
matched harmless edges? (Claude Code, 2026-12-18. Not a scored run: no sheaf is trained.)

Why. The O1 draft reuses the matched control of `h1_benign_edge_control.py`: 76 conflicts from
`SyntheticConflictGenerator(seed=42)` on the first 500 Text2KG triples, and 76 harmless edges
with the same endpoints and fresh relation names (`benign_<i>`). Gate 4 of
RESEARCH_STANDARD.md says: run the dumbest baseline first, and if it is near perfect, the
dataset cannot test the method. This script computes three dumb scores per added edge and
their AUC (conflict = positive class):

  relation_unseen   1 if the edge's relation name does not occur in the 500 base triples
  generator_lookup  1 if the edge matches one of the generator's own rules against the base:
                    (h, not_r, t) with (h, r, t) in base; (h, r, t) with (t, r, h) in base;
                    (h, r, t) with some (h, r, t') in base, t' != t; or the 3-cycle rule
  name_prefix       1 if the relation name starts with "not_"   (reported for reference)

It also reports facts about the base graph that limit any learned embedding: number of
nodes, connected components, and how many relation names occur exactly once.

Run (repo .venv, CPU, < 1 s):
  .venv/bin/python ontological_embeddings/checks/o1_lookup_baseline_check.py \
      --data <path to olog_training.jsonl>
The data file is in the private ai_research repo
(topics/structure_of_clear_thinking/training_data/olog_training.jsonl), not in git.
SHA-256 of the copy used on 2026-12-18:
  b1e7187585cf0ae4cff1515f88e95ff0c5af5a0cb08b1c687748a672f818b8a1
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from benchmark_datasets import KGTriple, SyntheticConflictGenerator  # noqa: E402


def load_triples(path: Path) -> list[KGTriple]:
    """Same parsing as h1_benign_edge_control.load_triples."""
    out = []
    for line in open(path):
        sample = json.loads(line)
        for msg in sample.get("messages", []):
            if msg.get("role") == "assistant":
                try:
                    olog = json.loads(msg["content"])
                except json.JSONDecodeError:
                    continue
                for a in olog.get("aspects", []):
                    out.append(KGTriple(head=a["source"], relation=a["label"], tail=a["target"]))
    return out


def auc(pos: list[float], neg: list[float]) -> float:
    """Mann-Whitney AUC with ties counted as one half."""
    wins = 0.0
    for p in pos:
        for n in neg:
            wins += 1.0 if p > n else 0.5 if p == n else 0.0
    return wins / (len(pos) * len(neg))


def components(triples: list[KGTriple]) -> int:
    parent: dict[str, str] = {}

    def find(x: str) -> str:
        parent.setdefault(x, x)
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for t in triples:
        a, b = find(t.head), find(t.tail)
        if a != b:
            parent[a] = b
    return len({find(x) for x in parent})


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--out", type=Path, default=HERE / "o1_lookup_baseline_check.json")
    args = ap.parse_args()

    sha = hashlib.sha256(args.data.read_bytes()).hexdigest()
    triples = load_triples(args.data)
    base = triples[:500]
    base_set = {t.as_tuple() for t in base}
    base_rel = {t.relation for t in base}
    hr = Counter((t.head, t.relation) for t in base)

    conf = SyntheticConflictGenerator(seed=42).generate_conflicts(base, conflict_ratio=0.2)
    conflicts = conf.conflicting_triples
    benign = [KGTriple(head=c.head, relation=f"benign_{i}", tail=c.tail)
              for i, c in enumerate(conflicts)]

    def generator_lookup(t: KGTriple) -> float:
        if t.relation.startswith("not_") and (t.head, t.relation[4:], t.tail) in base_set:
            return 1.0
        if (t.tail, t.relation, t.head) in base_set:
            return 1.0
        if hr.get((t.head, t.relation), 0) > 0 and t.as_tuple() not in base_set:
            return 1.0
        # 3-cycle rule: (c, r, a) with (a, r, b) and (b, r, c) in base
        for b in base:
            if b.head == t.tail and b.relation == t.relation:
                if (b.tail, t.relation, t.head) in base_set:
                    return 1.0
        return 0.0

    scores = {
        "relation_unseen": lambda t: float(t.relation not in base_rel),
        "generator_lookup": generator_lookup,
        "name_prefix_not": lambda t: float(t.relation.startswith("not_")),
    }
    res = {}
    for name, f in scores.items():
        res[name] = {
            "auc_conflict_vs_benign": auc([f(t) for t in conflicts], [f(t) for t in benign]),
            "mean_on_conflicts": sum(f(t) for t in conflicts) / len(conflicts),
            "mean_on_benign": sum(f(t) for t in benign) / len(benign),
        }

    rel_counts = Counter(t.relation for t in base)
    nodes = {t.head for t in base} | {t.tail for t in base}
    kinds = Counter()
    for c in conflicts:
        if c.relation.startswith("not_"):
            kinds["negate"] += 1
        elif (c.tail, c.relation, c.head) in base_set:
            kinds["swap"] += 1
        elif hr.get((c.head, c.relation), 0) > 0:
            kinds["contradictory_value"] += 1
        else:
            kinds["other"] += 1
    graph = {
        "n_base_triples": len(base),
        "n_nodes": len(nodes),
        "n_components": components(base),
        "n_relation_names": len(rel_counts),
        "n_relation_names_used_once": sum(1 for v in rel_counts.values() if v == 1),
        "n_conflicts": len(conflicts),
        "conflict_kinds": dict(kinds),
        "conflicts_with_relation_seen_in_base": sum(c.relation in base_rel for c in conflicts),
    }
    out = {"data_sha256": sha, "graph": graph, "baselines": res}
    print(json.dumps(out, indent=2))
    args.out.write_text(json.dumps(out, indent=2) + "\n")


if __name__ == "__main__":
    main()
