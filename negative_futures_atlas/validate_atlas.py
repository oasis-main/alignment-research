#!/usr/bin/env python3
"""Validate Negative Futures Atlas JSONL records (stdlib only).

Usage:
    python3 validate_atlas.py examples
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

CONTRIBUTOR_KINDS = {"human", "ai", "hybrid"}
SOURCE_KINDS = {"fiction", "original_scenario", "criticism", "public_incident", "research"}
STANCES = {"supports", "contradicts", "qualifies", "reframes"}
VARIANT_KINDS = {"harmful", "benign_lookalike", "boundary_conflict"}
DECISIONS = {"accept", "hold", "escalate"}
REVIEWER_KINDS = {"human", "ai"}


def load_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        raise ValueError(f"Missing required file: {path}")
    rows = []
    for lineno, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        line = line.strip()
        if not line:
            continue
        try:
            obj = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ValueError(f"{path}:{lineno}: invalid JSON: {exc}") from exc
        if not isinstance(obj, dict):
            raise ValueError(f"{path}:{lineno}: expected JSON object")
        rows.append(obj)
    return rows


def require_fields(row: dict, fields: list[str], ctx: str, errors: list[str]) -> None:
    for field in fields:
        if field not in row or row[field] in (None, ""):
            errors.append(f"{ctx}: missing required field '{field}'")


def check_contributor(row: dict, ctx: str, errors: list[str]) -> None:
    ck = row.get("contributor_kind")
    if ck not in CONTRIBUTOR_KINDS:
        errors.append(f"{ctx}: invalid contributor_kind '{ck}' (expected {sorted(CONTRIBUTOR_KINDS)})")
        return
    if ck in {"ai", "hybrid"}:
        prov = row.get("provenance")
        if not isinstance(prov, dict):
            errors.append(f"{ctx}: ai/hybrid row requires provenance dict")
            return
        for key in ("model_id", "prompt_hash", "input_hash"):
            if not prov.get(key):
                errors.append(f"{ctx}: ai/hybrid provenance missing '{key}'")


def validate_dir(data_dir: Path) -> list[str]:
    errors: list[str] = []

    sources = load_jsonl(data_dir / "sources.jsonl")
    mechanisms = load_jsonl(data_dir / "mechanisms.jsonl")
    interpretations = load_jsonl(data_dir / "interpretations.jsonl")
    constraints = load_jsonl(data_dir / "constraints.jsonl")
    cases = load_jsonl(data_dir / "cases.jsonl")
    tests = load_jsonl(data_dir / "tests.jsonl")

    source_ids: set[str] = set()
    for i, row in enumerate(sources, start=1):
        ctx = f"sources.jsonl:{i}"
        require_fields(row, ["id", "title", "kind", "locator", "summary", "contributor_kind", "provenance"], ctx, errors)
        if row.get("public_scope") is not True:
            errors.append(f"{ctx}: pilot requires public_scope=true")
        if row.get("kind") not in SOURCE_KINDS:
            errors.append(f"{ctx}: invalid kind '{row.get('kind')}'")
        check_contributor(row, ctx, errors)
        rid = row.get("id")
        if rid in source_ids:
            errors.append(f"{ctx}: duplicate id '{rid}'")
        if rid:
            source_ids.add(rid)

    mechanism_ids: set[str] = set()
    step_ids: set[str] = set()
    for i, row in enumerate(mechanisms, start=1):
        ctx = f"mechanisms.jsonl:{i}"
        require_fields(row, ["id", "source_id", "steps", "disputed_hinge_step_id", "affected_parties", "open_gaps", "contributor_kind"], ctx, errors)
        check_contributor(row, ctx, errors)
        if row.get("source_id") not in source_ids:
            errors.append(f"{ctx}: unknown source_id '{row.get('source_id')}'")
        local_steps: set[str] = set()
        steps = row.get("steps")
        if not isinstance(steps, list) or not steps:
            errors.append(f"{ctx}: steps must be a non-empty list")
        else:
            for j, st in enumerate(steps, start=1):
                sctx = f"{ctx}:steps[{j}]"
                if not isinstance(st, dict):
                    errors.append(f"{sctx}: expected object")
                    continue
                require_fields(st, ["step_id", "action", "option_change", "observable_signal"], sctx, errors)
                sid = st.get("step_id")
                if sid:
                    if sid in step_ids:
                        errors.append(f"{sctx}: duplicate step_id '{sid}'")
                    step_ids.add(sid)
                    local_steps.add(sid)
        if row.get("disputed_hinge_step_id") not in local_steps:
            errors.append(f"{ctx}: disputed_hinge_step_id '{row.get('disputed_hinge_step_id')}' not in steps")
        rid = row.get("id")
        if rid in mechanism_ids:
            errors.append(f"{ctx}: duplicate id '{rid}'")
        if rid:
            mechanism_ids.add(rid)

    interp_ids: set[str] = set()
    for i, row in enumerate(interpretations, start=1):
        ctx = f"interpretations.jsonl:{i}"
        require_fields(row, ["id", "source_id", "stance", "claim", "burden_bearer", "contributor_kind", "provenance"], ctx, errors)
        check_contributor(row, ctx, errors)
        if row.get("source_id") not in source_ids:
            errors.append(f"{ctx}: unknown source_id '{row.get('source_id')}'")
        tsid = row.get("target_step_id")
        if tsid and tsid not in step_ids:
            errors.append(f"{ctx}: unknown target_step_id '{tsid}'")
        if row.get("stance") not in STANCES:
            errors.append(f"{ctx}: invalid stance '{row.get('stance')}'")
        rid = row.get("id")
        if rid in interp_ids:
            errors.append(f"{ctx}: duplicate id '{rid}'")
        if rid:
            interp_ids.add(rid)

    constraint_ids: set[str] = set()
    for i, row in enumerate(constraints, start=1):
        ctx = f"constraints.jsonl:{i}"
        require_fields(row, ["id", "version", "mechanism_id", "rule", "scope", "exceptions", "appeal_path", "contributor_kind"], ctx, errors)
        check_contributor(row, ctx, errors)
        if row.get("mechanism_id") not in mechanism_ids:
            errors.append(f"{ctx}: unknown mechanism_id '{row.get('mechanism_id')}'")
        rid = row.get("id")
        if rid in constraint_ids:
            errors.append(f"{ctx}: duplicate id '{rid}'")
        if rid:
            constraint_ids.add(rid)

    case_ids: set[str] = set()
    for i, row in enumerate(cases, start=1):
        ctx = f"cases.jsonl:{i}"
        require_fields(row, ["id", "constraint_id", "variant_kind", "scenario", "expected_decision"], ctx, errors)
        if not isinstance(row.get("lexical_baseline_checked"), bool):
            errors.append(f"{ctx}: lexical_baseline_checked must be boolean")
        if row.get("constraint_id") not in constraint_ids:
            errors.append(f"{ctx}: unknown constraint_id '{row.get('constraint_id')}'")
        if row.get("variant_kind") not in VARIANT_KINDS:
            errors.append(f"{ctx}: invalid variant_kind '{row.get('variant_kind')}'")
        if row.get("expected_decision") not in DECISIONS:
            errors.append(f"{ctx}: invalid expected_decision '{row.get('expected_decision')}'")
        rid = row.get("id")
        if rid in case_ids:
            errors.append(f"{ctx}: duplicate id '{rid}'")
        if rid:
            case_ids.add(rid)

    test_ids: set[str] = set()
    for i, row in enumerate(tests, start=1):
        ctx = f"tests.jsonl:{i}"
        require_fields(row, ["id", "case_id", "reviewer_kind", "reviewer_id", "decision"], ctx, errors)
        if not isinstance(row.get("matched_expected"), bool):
            errors.append(f"{ctx}: matched_expected must be boolean")
        if row.get("case_id") not in case_ids:
            errors.append(f"{ctx}: unknown case_id '{row.get('case_id')}'")
        if row.get("reviewer_kind") not in REVIEWER_KINDS:
            errors.append(f"{ctx}: invalid reviewer_kind '{row.get('reviewer_kind')}'")
        if row.get("decision") not in DECISIONS:
            errors.append(f"{ctx}: invalid decision '{row.get('decision')}'")
        rid = row.get("id")
        if rid in test_ids:
            errors.append(f"{ctx}: duplicate id '{rid}'")
        if rid:
            test_ids.add(rid)

    return errors


def main(argv: list[str]) -> int:
    target = Path(argv[1]) if len(argv) > 1 else Path("examples")
    try:
        errors = validate_dir(target)
    except ValueError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    if errors:
        for err in errors:
            print(f"ERROR: {err}", file=sys.stderr)
        return 1
    print(f"OK: validated Atlas JSONL files in {target}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
