#!/usr/bin/env python3
"""Build OpenAI Batch API (.jsonl) files comparing:
  1) Original FACT support-judgment prompt (utils/validate.py prompt_template_en)
  2) ForceBench 5-axis Force-Aware Judge prompt

Also prints token-count (char/4 estimate if tiktoken is unavailable) and
Batch API cost estimates WITHOUT submitting anything to OpenAI.
"""

import argparse
import ast
import json
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
PILOT_DIR = Path(__file__).resolve().parent
RAW_PATH = PILOT_DIR / "raw_10_en.jsonl"
DEDUP_PAIRS_PATH = PILOT_DIR / "dedup_pairs.jsonl"
URL_CACHE_PATH = PILOT_DIR / "url_cache.json"

BASELINE_OUT = PILOT_DIR / "batch_baseline.jsonl"
FORCE5_OUT = PILOT_DIR / "batch_force5.jsonl"
MANIFEST_OUT = PILOT_DIR / "batch_pairs_manifest.json"

MODEL = "gpt-5.4-mini"
REASONING_EFFORT = "low"
MAX_COMPLETION_TOKENS = 64000

INPUT_COST_PER_1M = 0.375
OUTPUT_COST_PER_1M = 2.25
EST_OUTPUT_TOKENS_PER_REQ = 250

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


def load_prompt_constant(py_file: Path, var_name: str) -> str:
    tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
    for node in tree.body:
        if isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name) and target.id == var_name:
                    return ast.literal_eval(node.value)
    raise KeyError(f"{var_name} not found in {py_file}")


def load_jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def make_token_counter():
    try:
        import tiktoken  # type: ignore
        enc = tiktoken.get_encoding("o200k_base")
        return (lambda s: len(enc.encode(s))), "tiktoken (o200k_base)"
    except Exception:
        return (lambda s: (len(s) + 3) // 4), "char/4 estimate (tiktoken not installed)"


def main() -> None:
    parser = argparse.ArgumentParser(description="Build OpenAI Batch JSONL files for baseline vs ForceBench 5-axis.")
    parser.add_argument(
        "--tasks",
        type=int,
        nargs="+",
        default=[51, 55, 56, 57, 58],
        help="Task IDs to include (default: 51 55 56 57 58).",
    )
    parser.add_argument(
        "--max-chars",
        type=int,
        default=None,
        help="Optional truncation limit for scraped page text (default: None, matching utils/validate.py which does not truncate).",
    )
    parser.add_argument(
        "--model",
        type=str,
        default=MODEL,
        help=f"Model name for batch requests (default: {MODEL}).",
    )
    parser.add_argument(
        "--est-output-tokens",
        type=int,
        default=EST_OUTPUT_TOKENS_PER_REQ,
        help=f"Assumed output tokens per request for cost estimate (default: {EST_OUTPUT_TOKENS_PER_REQ}).",
    )
    args = parser.parse_args()

    selected_tasks = set(args.tasks)
    baseline_template = load_prompt_constant(REPO_ROOT / "utils" / "validate.py", "prompt_template_en")

    raw_rows = {row["id"]: row for row in load_jsonl(RAW_PATH)}
    dedup_pairs = load_jsonl(DEDUP_PAIRS_PATH)
    url_cache = json.loads(URL_CACHE_PATH.read_text(encoding="utf-8"))

    # Filter to selected tasks and reachable URLs (status == "ok").
    filtered_pairs = []
    skipped_unreachable = 0
    per_task_idx: dict[int, int] = {}
    for pair in dedup_pairs:
        task_id = pair["task_id"]
        if task_id not in selected_tasks:
            continue
        url = pair["url"]
        entry = url_cache.get(url)
        if not entry or entry.get("status") != "ok":
            skipped_unreachable += 1
            continue
        idx = per_task_idx.get(task_id, 0)
        per_task_idx[task_id] = idx + 1
        filtered_pairs.append(
            {
                "idx": idx,
                "task_id": task_id,
                "statement": pair["statement"],
                "url": url,
                "question": raw_rows[task_id]["prompt"],
                "page_text": entry.get("text", "") or "",
            }
        )

    count_tokens, counter_name = make_token_counter()

    base_input_tokens = 0
    force5_input_tokens = 0
    page_char_lens = []
    manifest = []

    with BASELINE_OUT.open("w", encoding="utf-8") as fb, FORCE5_OUT.open("w", encoding="utf-8") as ff:
        for p in filtered_pairs:
            task_id = p["task_id"]
            idx = p["idx"]
            statement = p["statement"]
            question = p["question"]
            page_text = p["page_text"]
            if args.max_chars is not None and len(page_text) > args.max_chars:
                page_text = page_text[: args.max_chars]
            page_char_lens.append(len(page_text))

            base_custom_id = f"base__t{task_id}__p{idx}"
            force_custom_id = f"force5__t{task_id}__p{idx}"

            # Baseline: exact prompt_template_en & decoding settings from utils/validate.py + utils/api.py
            facts_str = f"1. {statement}"
            base_user_prompt = baseline_template.format(reference=page_text, statements=facts_str)
            base_req = {
                "custom_id": base_custom_id,
                "method": "POST",
                "url": "/v1/chat/completions",
                "body": {
                    "model": args.model,
                    "messages": [{"role": "user", "content": base_user_prompt}],
                    "max_completion_tokens": MAX_COMPLETION_TOKENS,
                    "reasoning_effort": REASONING_EFFORT,
                },
            }
            fb.write(json.dumps(base_req, ensure_ascii=False) + "\n")
            base_input_tokens += count_tokens(base_user_prompt)

            # ForceBench 5-axis Force-Aware Judge prompt
            force_user_prompt = FORCE5_USER_TEMPLATE.format(
                question=question,
                scraped_page_text=page_text,
                statement=statement,
            )
            force_req = {
                "custom_id": force_custom_id,
                "method": "POST",
                "url": "/v1/chat/completions",
                "body": {
                    "model": args.model,
                    "messages": [
                        {"role": "system", "content": FORCE5_SYSTEM_PROMPT},
                        {"role": "user", "content": force_user_prompt},
                    ],
                    "response_format": {"type": "json_object"},
                    "max_completion_tokens": MAX_COMPLETION_TOKENS,
                    "reasoning_effort": REASONING_EFFORT,
                },
            }
            ff.write(json.dumps(force_req, ensure_ascii=False) + "\n")
            force5_input_tokens += count_tokens(FORCE5_SYSTEM_PROMPT) + count_tokens(force_user_prompt)

            manifest.append(
                {
                    "task_id": task_id,
                    "idx": idx,
                    "base_custom_id": base_custom_id,
                    "force_custom_id": force_custom_id,
                    "url": p["url"],
                    "statement": statement,
                    "page_chars": len(page_text),
                }
            )

    MANIFEST_OUT.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")

    n = len(filtered_pairs)
    est_output_tokens_each = n * args.est_output_tokens

    base_in_cost = (base_input_tokens / 1_000_000) * INPUT_COST_PER_1M
    base_out_cost = (est_output_tokens_each / 1_000_000) * OUTPUT_COST_PER_1M
    base_total = base_in_cost + base_out_cost

    force_in_cost = (force5_input_tokens / 1_000_000) * INPUT_COST_PER_1M
    force_out_cost = (est_output_tokens_each / 1_000_000) * OUTPUT_COST_PER_1M
    force_total = force_in_cost + force_out_cost

    grand_total = base_total + force_total

    page_char_lens_sorted = sorted(page_char_lens)
    median_chars = page_char_lens_sorted[len(page_char_lens_sorted) // 2] if page_char_lens_sorted else 0
    p95_chars = page_char_lens_sorted[int(len(page_char_lens_sorted) * 0.95)] if page_char_lens_sorted else 0
    max_chars = page_char_lens_sorted[-1] if page_char_lens_sorted else 0
    over_50k = sum(1 for c in page_char_lens if c > 50_000)
    over_100k = sum(1 for c in page_char_lens if c > 100_000)

    per_task_counts = {t: sum(1 for p in filtered_pairs if p["task_id"] == t) for t in sorted(selected_tasks)}
    print("=== Batch Build Dry-Run Summary ===")
    print(f"Tasks selected:         {sorted(selected_tasks)}")
    print(f"Per-task reachable:     {per_task_counts}")
    print(f"Total reachable pairs:  {n} (skipped unreachable: {skipped_unreachable})")
    print(f"Truncation (--max-chars): {args.max_chars if args.max_chars is not None else 'None (matches utils/validate.py)'}")
    print(f"Page text chars:        median={median_chars:,}, p95={p95_chars:,}, max={max_chars:,}, >50k={over_50k}, >100k={over_100k}")
    print(f"Tokenizer:              {counter_name}")
    print(f"Model:                  {args.model}")
    print()
    print(f"batch_baseline.jsonl:   {BASELINE_OUT}")
    print(f"  File size:            {BASELINE_OUT.stat().st_size / (1024*1024):.2f} MB")
    print(f"  Est. input tokens:    {base_input_tokens:,}  (${base_in_cost:.4f})")
    print(f"  Est. output tokens:   {est_output_tokens_each:,} ({args.est_output_tokens}/req)  (${base_out_cost:.4f})")
    print(f"  Est. subtotal:        ${base_total:.4f}")
    print()
    print(f"batch_force5.jsonl:     {FORCE5_OUT}")
    print(f"  File size:            {FORCE5_OUT.stat().st_size / (1024*1024):.2f} MB")
    print(f"  Est. input tokens:    {force5_input_tokens:,}  (${force_in_cost:.4f})")
    print(f"  Est. output tokens:   {est_output_tokens_each:,} ({args.est_output_tokens}/req)  (${force_out_cost:.4f})")
    print(f"  Est. subtotal:        ${force_total:.4f}")
    print()
    print(f"TOTAL EST. BATCH COST:  ${grand_total:.4f} (at ${INPUT_COST_PER_1M}/1M in, ${OUTPUT_COST_PER_1M}/1M out)")
    print(f"Manifest written to:    {MANIFEST_OUT}")


if __name__ == "__main__":
    main()
