#!/usr/bin/env python3
"""Stage 3: Controlled A/B judging across all reachable pairs (all 50 English tasks).

Uses deepseek via NRP (temperature=0.0, max_tokens=5000, concurrent workers,
resumable JSONL checkpointing). Does NOT call OpenAI's API.

Outputs:
  - full_en_50tasks/pairs_manifest.json
  - full_en_50tasks/results_baseline.jsonl
  - full_en_50tasks/results_force5.jsonl
"""

import argparse
import ast
import json
import os
import sys
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent
sys.path.insert(0, str(SCRIPT_DIR))

from nrp_client import DEFAULT_MODEL, NRPClient  # noqa: E402

RAW_DATA_PATH = REPO_ROOT / "data" / "test_data" / "raw_data" / "claude-3-7-sonnet-latest.jsonl"
DEDUP_PAIRS_PATH = SCRIPT_DIR / "dedup_pairs.jsonl"
URL_CACHE_PATH = SCRIPT_DIR / "url_cache.json"

MANIFEST_PATH = SCRIPT_DIR / "pairs_manifest.json"
BASELINE_OUT = SCRIPT_DIR / "results_baseline.jsonl"
FORCE5_OUT = SCRIPT_DIR / "results_force5.jsonl"

MODEL = os.environ.get("NRP_MODEL", DEFAULT_MODEL)
MAX_TOKENS = 5000
DEFAULT_WORKERS = int(os.environ.get("STAGE3_WORKERS", "6"))

FORCE5_SYSTEM_PROMPT = (
    "You are evaluating evidence-force calibration. Use only the cited passage. "
    "Do not use outside knowledge. A claim is force-calibrated only if the cited "
    "evidence warrants the claim at the same or stronger level of relation, "
    "modality, scope, temporal validity, and numeric specificity."
)

FORCE5_USER_TEMPLATE = (
    "Question: {question}\n"
    "Cited passage: {scraped_page_text}\n"
    "Claim: {statement}\n\n"
    "Identify the strongest claim warranted by the passage; decide whether the "
    "given claim exceeds the passage's warranted force; if it exceeds the "
    "evidence, identify the primary force-gap axis. Choose exactly one label: "
    "force_calibrated, force_gap, contradicted, irrelevant. If force_gap, "
    "choose one primary axis: relation, modality, scope, temporal, numeric. "
    "Return JSON only with fields label, primary_axis, severity, "
    "warranted_claim, and rationale."
)

_write_lock = threading.Lock()


def load_prompt_constant(py_file: Path, var_name: str) -> str:
    tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
    for node in tree.body:
        if isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name) and target.id == var_name:
                    return ast.literal_eval(node.value)
    raise KeyError(f"{var_name} not found in {py_file}")


def load_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def append_jsonl(path: Path, obj: dict) -> None:
    with _write_lock:
        with path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(obj, ensure_ascii=False) + "\n")


def build_manifest(raw_rows: dict[int, dict], dedup_pairs: list[dict], url_cache: dict[str, dict]) -> list[dict]:
    manifest = []
    skipped = 0
    per_task_idx: dict[int, int] = {}
    for p in dedup_pairs:
        tid = p["task_id"]
        url = p["url"]
        entry = url_cache.get(url)
        if not entry or entry.get("status") != "ok":
            skipped += 1
            continue
        idx = per_task_idx.get(tid, 0)
        per_task_idx[tid] = idx + 1
        manifest.append(
            {
                "task_id": tid,
                "idx": idx,
                "base_custom_id": f"base__t{tid}__p{idx}",
                "force_custom_id": f"force5__t{tid}__p{idx}",
                "url": url,
                "statement": p["statement"],
                "page_chars": len(entry.get("text", "") or ""),
            }
        )
    MANIFEST_PATH.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Manifest built: {len(manifest)} reachable pairs (excluded {skipped} unreachable) -> {MANIFEST_PATH}")
    return manifest


def run_pass(
    pass_name: str,
    manifest: list[dict],
    raw_rows: dict[int, dict],
    url_cache: dict[str, dict],
    out_path: Path,
    baseline_template: str,
    workers: int,
    max_chars: int | None,
) -> None:
    client = NRPClient(timeout=180)
    id_key = "base_custom_id" if pass_name == "baseline" else "force_custom_id"
    existing = {r["custom_id"] for r in load_jsonl(out_path) if "custom_id" in r}
    todo = [m for m in manifest if m[id_key] not in existing]
    print(f"\n[{pass_name}] Total={len(manifest)} | already done={len(existing)} | to run={len(todo)} | workers={workers}")
    if not todo:
        return

    def worker(m: dict) -> dict:
        cid = m[id_key]
        tid = m["task_id"]
        statement = m["statement"]
        page_text = url_cache[m["url"]].get("text", "") or ""
        if max_chars is not None and len(page_text) > max_chars:
            page_text = page_text[:max_chars]

        if pass_name == "baseline":
            user_prompt = baseline_template.format(reference=page_text, statements=f"1. {statement}")
            messages = [{"role": "user", "content": user_prompt}]
            response_format = None
        else:
            question = raw_rows[tid]["prompt"]
            user_prompt = FORCE5_USER_TEMPLATE.format(
                question=question,
                scraped_page_text=page_text,
                statement=statement,
            )
            messages = [
                {"role": "system", "content": FORCE5_SYSTEM_PROMPT},
                {"role": "user", "content": user_prompt},
            ]
            response_format = {"type": "json_object"}

        try:
            res = client.chat(
                messages=messages,
                model=MODEL,
                temperature=0.0,
                max_tokens=MAX_TOKENS,
                response_format=response_format,
            )
            return {
                "custom_id": cid,
                "task_id": tid,
                "idx": m["idx"],
                "content": res["content"],
                "finish_reason": res["finish_reason"],
                "usage": res["usage"],
                "error": None,
            }
        except Exception as e:
            return {
                "custom_id": cid,
                "task_id": tid,
                "idx": m["idx"],
                "content": "",
                "finish_reason": "error",
                "usage": {},
                "error": str(e),
            }

    done = 0
    errors = 0
    with ThreadPoolExecutor(max_workers=workers) as ex:
        futures = [ex.submit(worker, m) for m in todo]
        for fut in as_completed(futures):
            row = fut.result()
            append_jsonl(out_path, row)
            done += 1
            if row["error"]:
                errors += 1
            if done % 50 == 0 or done == len(todo):
                print(f"[{pass_name}] progress: {done}/{len(todo)} (errors={errors})")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Stage 3 A/B judging on deepseek (NRP).")
    parser.add_argument("--pass", dest="which_pass", choices=["both", "baseline", "force5"], default="both")
    parser.add_argument("--workers", type=int, default=DEFAULT_WORKERS)
    parser.add_argument("--max-chars", type=int, default=None, help="Optional page text cap (default: None).")
    args = parser.parse_args()

    raw_rows = {r["id"]: r for r in load_jsonl(RAW_DATA_PATH)}
    dedup_pairs = load_jsonl(DEDUP_PAIRS_PATH)
    url_cache = json.loads(URL_CACHE_PATH.read_text(encoding="utf-8"))
    baseline_template = load_prompt_constant(REPO_ROOT / "utils" / "validate.py", "prompt_template_en")

    manifest = build_manifest(raw_rows, dedup_pairs, url_cache)

    if args.which_pass in ("both", "baseline"):
        run_pass("baseline", manifest, raw_rows, url_cache, BASELINE_OUT, baseline_template, args.workers, args.max_chars)
    if args.which_pass in ("both", "force5"):
        run_pass("force5", manifest, raw_rows, url_cache, FORCE5_OUT, baseline_template, args.workers, args.max_chars)

    print("\nDone Stage 3.")


if __name__ == "__main__":
    main()
