#!/usr/bin/env python3
"""Stage 4: Score and analyze full 50-task deepseek A/B results + cross-judge agreement vs gpt-5.4-mini."""

import json
from collections import Counter
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent

MANIFEST_PATH = SCRIPT_DIR / "pairs_manifest.json"
BASE_PATH = SCRIPT_DIR / "results_baseline.jsonl"
FORCE5_PATH = SCRIPT_DIR / "results_force5.jsonl"
FLIPPED_OUT = SCRIPT_DIR / "flipped_examples.json"

PILOT_DIR = REPO_ROOT / "pilot_10tasks"
PILOT_MANIFEST_PATH = PILOT_DIR / "batch_pairs_manifest.json"
PILOT_BASE_PATH = PILOT_DIR / "results_baseline.jsonl"
PILOT_FORCE5_PATH = PILOT_DIR / "results_force5.jsonl"

BASE_LABELS = ["supported", "unsupported", "unknown"]
FORCE5_LABELS = ["force_calibrated", "force_gap", "contradicted", "irrelevant"]
AXES = ["relation", "modality", "scope", "temporal", "numeric"]


def load_jsonl_by_id(path: Path) -> dict[str, dict]:
    out = {}
    with path.open(encoding="utf-8") as f:
        for line in f:
            if line.strip():
                row = json.loads(line)
                out[row["custom_id"]] = row
    return out


def strip_fences(text: str) -> str:
    return text.replace("```json", "").replace("```", "").strip()


def parse_baseline_label(content: str) -> str:
    cleaned = strip_fences(content)
    try:
        arr = json.loads(cleaned)
    except Exception:
        s, e = cleaned.find("["), cleaned.rfind("]")
        if s == -1 or e == -1 or e <= s:
            raise
        arr = json.loads(cleaned[s : e + 1])
    if not isinstance(arr, list) or not arr:
        raise ValueError("Expected non-empty JSON list")
    res = str(arr[0].get("result", "")).strip().lower()
    if res not in BASE_LABELS:
        raise ValueError(f"Unexpected baseline label: {res!r}")
    return res


def parse_force5_obj(content: str) -> dict:
    cleaned = strip_fences(content)
    try:
        obj = json.loads(cleaned)
    except Exception:
        s, e = cleaned.find("{"), cleaned.rfind("}")
        if s == -1 or e == -1 or e <= s:
            raise
        obj = json.loads(cleaned[s : e + 1])
    label = str(obj.get("label", "")).strip().lower()
    if label not in FORCE5_LABELS:
        raise ValueError(f"Unexpected force5 label: {label!r}")
    axis = obj.get("primary_axis")
    if isinstance(axis, str):
        axis = axis.strip().lower()
    return {
        "label": label,
        "primary_axis": axis,
        "severity": obj.get("severity"),
        "warranted_claim": obj.get("warranted_claim"),
        "rationale": obj.get("rationale"),
    }


def extract_pilot_content(row: dict) -> str | None:
    if row.get("error"):
        return None
    resp = row.get("response") or {}
    if resp.get("status_code") != 200:
        return None
    try:
        return resp["body"]["choices"][0]["message"]["content"] or ""
    except (KeyError, IndexError, TypeError):
        return None


def main() -> None:
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    base_rows = load_jsonl_by_id(BASE_PATH)
    force_rows = load_jsonl_by_id(FORCE5_PATH)

    task_ids = sorted({m["task_id"] for m in manifest})
    n_tasks = len(task_ids)
    n_pairs = len(manifest)

    base_counts = Counter()
    base_api_err = 0
    base_parse_err = 0
    base_missing = 0

    force_counts = Counter()
    force_api_err = 0
    force_parse_err = 0
    force_missing = 0

    conf = Counter()
    all_axis = Counter()
    flip_axis = Counter()
    flips = []

    ds_by_key: dict[tuple[int, str, str], tuple[str | None, str | None]] = {}

    for m in manifest:
        # Baseline
        b_label = None
        br = base_rows.get(m["base_custom_id"])
        if not br:
            base_missing += 1
        elif br.get("error"):
            base_api_err += 1
        else:
            try:
                b_label = parse_baseline_label(br.get("content", ""))
                base_counts[b_label] += 1
            except Exception:
                base_parse_err += 1

        # ForceBench 5-axis
        f_obj = None
        fr = force_rows.get(m["force_custom_id"])
        if not fr:
            force_missing += 1
        elif fr.get("error"):
            force_api_err += 1
        else:
            try:
                f_obj = parse_force5_obj(fr.get("content", ""))
                force_counts[f_obj["label"]] += 1
                if f_obj["label"] == "force_gap":
                    ax = f_obj.get("primary_axis") or "unspecified"
                    all_axis[ax] += 1
            except Exception:
                force_parse_err += 1

        f_label = f_obj["label"] if f_obj else None
        ds_by_key[(m["task_id"], m["statement"], m["url"])] = (b_label, f_label)

        if b_label and f_label:
            conf[(b_label, f_label)] += 1
        if b_label == "supported" and f_obj and f_obj["label"] == "force_gap":
            ax = f_obj.get("primary_axis") or "unspecified"
            flip_axis[ax] += 1
            flips.append(
                {
                    "task_id": m["task_id"],
                    "idx": m["idx"],
                    "statement": m["statement"],
                    "url": m["url"],
                    "primary_axis": f_obj.get("primary_axis"),
                    "severity": f_obj.get("severity"),
                    "warranted_claim": f_obj.get("warranted_claim"),
                    "rationale": f_obj.get("rationale"),
                }
            )

    FLIPPED_OUT.write_text(json.dumps(flips, ensure_ascii=False, indent=2), encoding="utf-8")

    # Metrics
    base_sup = base_counts["supported"]
    base_non_unk = base_sup + base_counts["unsupported"]
    base_all_parsed = sum(base_counts.values())

    force_sup = force_counts["force_calibrated"]
    force_non_irr = force_sup + force_counts["force_gap"] + force_counts["contradicted"]
    force_all_parsed = sum(force_counts.values())

    print("=== DeepSeek Full 50-Task English Results ===")
    print(f"Tasks evaluated: {n_tasks} (IDs {task_ids[0]}..{task_ids[-1]})")
    print(f"Total reachable pairs in manifest: {n_pairs}")
    print()
    print("Pass A — Baseline FACT (utils/validate.py prompt_template_en):")
    print(f"  Labels: {dict(base_counts)}")
    print(f"  Missing={base_missing}, API errors={base_api_err}, Parse errors={base_parse_err}")
    print(f"  (a) C. Acc. (excl. unknown): {base_sup}/{base_non_unk} = {base_sup/base_non_unk*100:.2f}%" if base_non_unk else "  (a) C. Acc.: N/A")
    print(f"  (b) C. Acc. (all parsed, unknown=0): {base_sup}/{base_all_parsed} = {base_sup/base_all_parsed*100:.2f}%" if base_all_parsed else "  (b) C. Acc.: N/A")
    print(f"  E. Cit.: {base_sup/n_tasks:.2f} supported citations / task")
    print()
    print("Pass B — ForceBench 5-Axis Judge:")
    print(f"  Labels: {dict(force_counts)}")
    print(f"  Missing={force_missing}, API errors={force_api_err}, Parse errors={force_parse_err}")
    print(f"  (a) C. Acc. (excl. irrelevant): {force_sup}/{force_non_irr} = {force_sup/force_non_irr*100:.2f}%" if force_non_irr else "  (a) C. Acc.: N/A")
    print(f"  (b) C. Acc. (all parsed, irrelevant=0): {force_sup}/{force_all_parsed} = {force_sup/force_all_parsed*100:.2f}%" if force_all_parsed else "  (b) C. Acc.: N/A")
    print(f"  E. Cit.: {force_sup/n_tasks:.2f} supported citations / task")
    print()
    if base_non_unk and force_non_irr:
        print(f"Delta C. Acc. (a, excl. unknown/irrelevant): {(force_sup/force_non_irr - base_sup/base_non_unk)*100:+.2f} pp")
    if base_all_parsed and force_all_parsed:
        print(f"Delta C. Acc. (b, all parsed):               {(force_sup/force_all_parsed - base_sup/base_all_parsed)*100:+.2f} pp")
    print(f"Delta E. Cit.:                               {(force_sup - base_sup)/n_tasks:+.2f} / task")
    print(f"Supported -> force_gap flips:                {len(flips)}")
    print()
    print("3x4 Confusion Matrix (rows=Baseline, cols=ForceBench):")
    header = f"{'':14s}" + "".join(f"{c:>18s}" for c in FORCE5_LABELS)
    print(header)
    for b in BASE_LABELS:
        row_s = f"{b:14s}" + "".join(f"{conf[(b, f)]:>18d}" for f in FORCE5_LABELS)
        print(row_s)
    print()
    print("Primary-axis breakdown:")
    print(f"  {'Axis':12s} {'All force_gap':>14s} {'Flipped (Sup->FG)':>18s}")
    for ax in AXES:
        print(f"  {ax:12s} {all_axis.get(ax, 0):>14d} {flip_axis.get(ax, 0):>18d}")
    extra = sorted((set(all_axis) | set(flip_axis)) - set(AXES))
    for ax in extra:
        print(f"  {ax:12s} {all_axis.get(ax, 0):>14d} {flip_axis.get(ax, 0):>18d}")
    print(f"\nSaved {len(flips)} flipped examples to {FLIPPED_OUT}")

    # --- Cross-judge agreement vs pilot_10tasks (gpt-5.4-mini) ---
    if PILOT_MANIFEST_PATH.exists() and PILOT_BASE_PATH.exists() and PILOT_FORCE5_PATH.exists():
        p_manifest = json.loads(PILOT_MANIFEST_PATH.read_text(encoding="utf-8"))
        p_base = load_jsonl_by_id(PILOT_BASE_PATH)
        p_force = load_jsonl_by_id(PILOT_FORCE5_PATH)

        overlap = 0
        base_agree = 0
        base_comp = 0
        force_agree = 0
        force_comp = 0
        force_bin_agree = 0
        base_disagree = Counter()
        force_disagree = Counter()

        for pm in p_manifest:
            key = (pm["task_id"], pm["statement"], pm["url"])
            if key not in ds_by_key:
                continue
            overlap += 1
            ds_b, ds_f = ds_by_key[key]

            pb_c = extract_pilot_content(p_base.get(pm["base_custom_id"], {}))
            pf_c = extract_pilot_content(p_force.get(pm["force_custom_id"], {}))
            try:
                gpt_b = parse_baseline_label(pb_c) if pb_c else None
            except Exception:
                gpt_b = None
            try:
                gpt_f = parse_force5_obj(pf_c)["label"] if pf_c else None
            except Exception:
                gpt_f = None

            if ds_b and gpt_b:
                base_comp += 1
                if ds_b == gpt_b:
                    base_agree += 1
                else:
                    base_disagree[(gpt_b, ds_b)] += 1
            if ds_f and gpt_f:
                force_comp += 1
                if ds_f == gpt_f:
                    force_agree += 1
                else:
                    force_disagree[(gpt_f, ds_f)] += 1
                if (ds_f == "force_calibrated") == (gpt_f == "force_calibrated"):
                    force_bin_agree += 1

        print("\n=== Cross-Judge Agreement: gpt-5.4-mini (pilot) vs deepseek (full) ===")
        print(f"Overlapping pairs matched: {overlap}")
        if base_comp:
            print(f"Baseline exact agreement:  {base_agree}/{base_comp} = {base_agree/base_comp*100:.2f}%")
            if base_disagree:
                print(f"  Disagreements (gpt, ds): {dict(base_disagree)}")
        if force_comp:
            print(f"Force5 exact agreement:    {force_agree}/{force_comp} = {force_agree/force_comp*100:.2f}%")
            print(f"Force5 binary agreement (force_calibrated vs other): {force_bin_agree}/{force_comp} = {force_bin_agree/force_comp*100:.2f}%")
            if force_disagree:
                print(f"  Disagreements (gpt, ds): {dict(force_disagree)}")


if __name__ == "__main__":
    main()
