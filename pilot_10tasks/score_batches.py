#!/usr/bin/env python3
"""Score and compare downloaded OpenAI Batch results for baseline FACT vs ForceBench 5-axis.

Outputs:
  - Printed comparison report (C. Acc., E. Cit., flips, primary_axis breakdown)
  - pilot_10tasks/flipped_examples.json (all Supported -> force_gap flips)
"""

import argparse
import json
from collections import Counter
from pathlib import Path

PILOT_DIR = Path(__file__).resolve().parent
MANIFEST_PATH = PILOT_DIR / "batch_pairs_manifest.json"
DEFAULT_BASELINE_RESULTS = PILOT_DIR / "results_baseline.jsonl"
DEFAULT_FORCE5_RESULTS = PILOT_DIR / "results_force5.jsonl"
FLIPPED_OUT = PILOT_DIR / "flipped_examples.json"

FORCE5_AXES = ["relation", "modality", "scope", "temporal", "numeric"]


def extract_content(row: dict) -> tuple[str | None, str | None]:
    if row.get("error"):
        return None, json.dumps(row["error"])
    resp = row.get("response") or {}
    if resp.get("status_code") != 200:
        return None, f"HTTP {resp.get('status_code')}"
    body = resp.get("body") or {}
    try:
        return body["choices"][0]["message"]["content"] or "", None
    except (KeyError, IndexError, TypeError) as e:
        return None, f"Malformed body: {e}"


def parse_baseline_result(content: str) -> str:
    """Matches utils/validate.py parsing logic: json.loads after stripping ```json fences."""
    cleaned = content.replace("```json", "").replace("```", "").strip()
    validate_res = json.loads(cleaned)
    if not isinstance(validate_res, list) or not validate_res:
        raise ValueError("Expected non-empty JSON list")
    item = validate_res[0]
    res = str(item.get("result", "")).strip().lower()
    if res not in ("supported", "unsupported", "unknown"):
        raise ValueError(f"Unexpected baseline result: {res!r}")
    return res


def parse_force5_result(content: str) -> dict:
    cleaned = content.replace("```json", "").replace("```", "").strip()
    obj = json.loads(cleaned)
    label = str(obj.get("label", "")).strip().lower()
    if label not in ("force_calibrated", "force_gap", "contradicted", "irrelevant"):
        raise ValueError(f"Unexpected force5 label: {label!r}")
    primary_axis = obj.get("primary_axis")
    if isinstance(primary_axis, str):
        primary_axis = primary_axis.strip().lower()
    return {
        "label": label,
        "primary_axis": primary_axis,
        "severity": obj.get("severity"),
        "warranted_claim": obj.get("warranted_claim"),
        "rationale": obj.get("rationale"),
    }


def load_batch_results(path: Path) -> dict[str, dict]:
    out = {}
    with path.open(encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            row = json.loads(line)
            out[row["custom_id"]] = row
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Score baseline vs ForceBench 5-axis batch outputs.")
    parser.add_argument("--baseline", type=Path, default=DEFAULT_BASELINE_RESULTS)
    parser.add_argument("--force5", type=Path, default=DEFAULT_FORCE5_RESULTS)
    parser.add_argument("--manifest", type=Path, default=MANIFEST_PATH)
    args = parser.parse_args()

    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    base_rows = load_batch_results(args.baseline)
    force_rows = load_batch_results(args.force5)

    task_ids = sorted({m["task_id"] for m in manifest})
    num_tasks = len(task_ids)

    # Counters matching utils/stat.py semantics
    base_judged = 0       # non-unknown
    base_supported = 0
    base_labels = Counter()
    base_errors = 0

    force_judged = 0
    force_supported = 0
    force_labels = Counter()
    force_errors = 0

    axis_counts = Counter()
    flips_supported_to_force_gap = []

    for m in manifest:
        # --- Baseline ---
        b_row = base_rows.get(m["base_custom_id"])
        b_label = None
        if not b_row:
            base_errors += 1
        else:
            content, err = extract_content(b_row)
            if err or content is None:
                base_errors += 1
            else:
                try:
                    b_label = parse_baseline_result(content)
                    base_labels[b_label] += 1
                    if b_label != "unknown":
                        base_judged += 1
                        if b_label == "supported":
                            base_supported += 1
                except Exception:
                    base_errors += 1

        # --- ForceBench 5-axis ---
        f_row = force_rows.get(m["force_custom_id"])
        f_obj = None
        if not f_row:
            force_errors += 1
        else:
            content, err = extract_content(f_row)
            if err or content is None:
                force_errors += 1
            else:
                try:
                    f_obj = parse_force5_result(content)
                    f_label = f_obj["label"]
                    force_labels[f_label] += 1
                    force_judged += 1
                    if f_label == "force_calibrated":
                        force_supported += 1
                    elif f_label == "force_gap":
                        axis = f_obj.get("primary_axis") or "unspecified"
                        axis_counts[axis] += 1
                except Exception:
                    force_errors += 1

        # --- Flip tracking: Baseline Supported -> ForceBench force_gap ---
        if b_label == "supported" and f_obj and f_obj["label"] == "force_gap":
            flips_supported_to_force_gap.append(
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

    FLIPPED_OUT.write_text(json.dumps(flips_supported_to_force_gap, ensure_ascii=False, indent=2), encoding="utf-8")

    base_c_acc = (base_supported / base_judged) if base_judged else 0.0
    base_e_cit = (base_supported / num_tasks) if num_tasks else 0.0

    force_c_acc = (force_supported / force_judged) if force_judged else 0.0
    force_e_cit = (force_supported / num_tasks) if num_tasks else 0.0

    print("=== Baseline FACT vs. ForceBench 5-Axis Comparison ===")
    print(f"Tasks evaluated: {num_tasks} {task_ids}")
    print(f"Total pairs in manifest: {len(manifest)}")
    print()
    print("Baseline FACT (utils/validate.py prompt_template_en):")
    print(f"  Labels:  {dict(base_labels)} (errors/missing: {base_errors})")
    print(f"  Judged (non-unknown): {base_judged}")
    print(f"  Supported: {base_supported}")
    print(f"  C. Acc.: {base_c_acc:.4f} ({base_c_acc*100:.2f}%)")
    print(f"  E. Cit.: {base_e_cit:.2f} supported citations / task")
    print()
    print("ForceBench 5-Axis (force_calibrated -> Supported, others -> Not Supported):")
    print(f"  Labels:  {dict(force_labels)} (errors/missing: {force_errors})")
    print(f"  Judged:  {force_judged}")
    print(f"  Supported (force_calibrated): {force_supported}")
    print(f"  C. Acc.: {force_c_acc:.4f} ({force_c_acc*100:.2f}%)")
    print(f"  E. Cit.: {force_e_cit:.2f} supported citations / task")
    print()
    print(f"Delta C. Acc. (5-Axis - Baseline): {(force_c_acc - base_c_acc)*100:+.2f} pp")
    print(f"Delta E. Cit. (5-Axis - Baseline): {force_e_cit - base_e_cit:+.2f}")
    print(f"Supported -> force_gap flips:      {len(flips_supported_to_force_gap)}")
    print()
    print("Primary-axis breakdown (all force_gap predictions):")
    for ax in FORCE5_AXES:
        print(f"  {ax:10s}: {axis_counts.get(ax, 0)}")
    extra_axes = {k: v for k, v in axis_counts.items() if k not in FORCE5_AXES}
    if extra_axes:
        print(f"  other:     {extra_axes}")
    print()
    print(f"Saved {len(flips_supported_to_force_gap)} flipped examples to {FLIPPED_OUT}")


if __name__ == "__main__":
    main()
