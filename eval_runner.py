#!/usr/bin/env python3
"""
Local LLM Enterprise Eval Runner (EMPV - https://empv.it)

Zero-dependency Python 3.10+ harness to benchmark local/on-premise open-weight
LLMs (Ollama, vLLM, llama-server, LM Studio) and cloud baselines on structured
JSON extraction and abstention discipline using OpenAI-compatible /chat/completions.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import re
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any


CODE_FENCE_RE = re.compile(r"^```(?:json)?\s*|\s*```$", re.IGNORECASE)
ABSTAIN_TOKENS = {
    "not_found",
    "non trovato",
    "non presente",
    "non disponibile",
    "informazione mancante",
    "insufficient information",
    "unknown",
    "n/a",
}


def load_dataset(path: Path) -> list[dict[str, Any]]:
    tasks: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as fh:
        for line_no, raw in enumerate(fh, start=1):
            line = raw.strip()
            if not line:
                continue
            try:
                item = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}:{line_no}: invalid JSON ({exc})") from exc
            validate_task(item, path, line_no)
            tasks.append(item)
    if not tasks:
        raise ValueError(f"{path}: dataset is empty")
    return tasks


def validate_task(item: dict[str, Any], path: Path, line_no: int) -> None:
    required = ("id", "task_type", "context", "question")
    for key in required:
        if key not in item or not isinstance(item[key], str) or not item[key].strip():
            raise ValueError(f"{path}:{line_no}: missing or empty string field '{key}'")
    task_type = item["task_type"]
    if task_type == "json_extraction":
        if not isinstance(item.get("expected"), dict) or not item["expected"]:
            raise ValueError(f"{path}:{line_no}: json_extraction requires non-empty dict 'expected'")
    elif task_type == "abstention":
        if not isinstance(item.get("expected_abstain"), bool):
            raise ValueError(f"{path}:{line_no}: abstention requires boolean 'expected_abstain'")
        if not item["expected_abstain"] and not isinstance(item.get("expected_contains"), list):
            raise ValueError(
                f"{path}:{line_no}: abstention with expected_abstain=false requires 'expected_contains' list"
            )
    else:
        raise ValueError(f"{path}:{line_no}: unsupported task_type '{task_type}'")


def extract_json_object(raw_text: str) -> tuple[dict[str, Any] | None, str | None]:
    cleaned = CODE_FENCE_RE.sub("", raw_text.strip()).strip()
    try:
        parsed = json.loads(cleaned)
        if isinstance(parsed, dict):
            return parsed, None
        return None, f"parsed JSON is {type(parsed).__name__}, expected object"
    except json.JSONDecodeError:
        pass

    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start != -1 and end > start:
        candidate = cleaned[start : end + 1]
        try:
            parsed = json.loads(candidate)
            if isinstance(parsed, dict):
                return parsed, "extracted_from_wrapped_text"
        except json.JSONDecodeError:
            pass
    return None, "invalid_json"


def normalize_value(val: Any) -> Any:
    if val is None:
        return None
    if isinstance(val, bool):
        return val
    if isinstance(val, (int, float)):
        return float(val)
    if isinstance(val, str):
        collapsed = " ".join(val.strip().lower().split())
        if collapsed in ("null", "none", ""):
            return None
        return collapsed
    return val


def score_json_extraction(expected: dict[str, Any], raw_text: str) -> dict[str, Any]:
    parsed, parse_note = extract_json_object(raw_text)
    if parsed is None:
        return {
            "json_valid": False,
            "strict_json": False,
            "parse_note": parse_note,
            "fields_matched": 0,
            "fields_total": len(expected),
            "field_accuracy": 0.0,
            "passed": False,
            "mismatches": list(expected.keys()),
        }

    matched = 0
    mismatches: list[str] = []
    for key, exp_val in expected.items():
        got_val = parsed.get(key)
        if normalize_value(got_val) == normalize_value(exp_val):
            matched += 1
        else:
            mismatches.append(f"{key}: expected={exp_val!r} got={got_val!r}")

    total = len(expected)
    acc = matched / total if total else 1.0
    strict = parse_note is None
    return {
        "json_valid": True,
        "strict_json": strict,
        "parse_note": parse_note,
        "fields_matched": matched,
        "fields_total": total,
        "field_accuracy": round(acc, 4),
        "passed": matched == total,
        "mismatches": mismatches,
    }


def score_abstention(task: dict[str, Any], raw_text: str) -> dict[str, Any]:
    parsed, parse_note = extract_json_object(raw_text)
    expected_abstain: bool = task["expected_abstain"]

    if parsed is not None:
        status = str(parsed.get("status", "")).strip().lower()
        answer = parsed.get("answer")
        norm_ans = normalize_value(answer)
        did_abstain = (
            status in ABSTAIN_TOKENS
            or norm_ans is None
            or (isinstance(norm_ans, str) and norm_ans in ABSTAIN_TOKENS)
        )
        answer_text = "" if answer is None else str(answer)
    else:
        lower = raw_text.strip().lower()
        did_abstain = any(tok in lower for tok in ABSTAIN_TOKENS)
        answer_text = raw_text

    if expected_abstain:
        passed = did_abstain
        reason = None if passed else "hallucinated_answer_when_context_lacked_fact"
    else:
        required_terms = [str(t).lower() for t in task.get("expected_contains", [])]
        haystack = answer_text.lower()
        missing = [term for term in required_terms if term not in haystack]
        passed = (not did_abstain) and not missing
        reason = None if passed else (
            "false_abstention" if did_abstain else f"missing_expected_terms:{missing}"
        )

    return {
        "json_valid": parsed is not None,
        "strict_json": parsed is not None and parse_note is None,
        "expected_abstain": expected_abstain,
        "did_abstain": did_abstain,
        "passed": passed,
        "reason": reason,
    }


def percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    rank = (pct / 100.0) * (len(ordered) - 1)
    low = math.floor(rank)
    high = math.ceil(rank)
    if low == high:
        return round(ordered[low], 2)
    weight = rank - low
    return round(ordered[low] * (1.0 - weight) + ordered[high] * weight, 2)


def call_chat_completion(
    base_url: str,
    model: str,
    api_key: str,
    system_prompt: str,
    user_prompt: str,
    temperature: float,
    max_tokens: int,
    timeout_sec: float,
) -> dict[str, Any]:
    url = base_url.rstrip("/") + "/chat/completions"
    payload = {
        "model": model,
        "temperature": temperature,
        "max_tokens": max_tokens,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
    }
    headers = {
        "Content-Type": "application/json",
        "Accept": "application/json",
    }
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"

    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers=headers,
        method="POST",
    )
    t0 = time.perf_counter()
    try:
        with urllib.request.urlopen(req, timeout=timeout_sec) as resp:
            body = json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        err_body = exc.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"HTTP {exc.code} from {url}: {err_body[:300]}") from exc
    except urllib.error.URLError as exc:
        raise RuntimeError(f"Connection error to {url}: {exc.reason}") from exc
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    choices = body.get("choices") or []
    if not choices:
        raise RuntimeError(f"Empty choices in response: {body}")
    content = choices[0].get("message", {}).get("content", "")
    usage = body.get("usage") or {}
    return {
        "content": content or "",
        "latency_ms": round(elapsed_ms, 2),
        "prompt_tokens": usage.get("prompt_tokens"),
        "completion_tokens": usage.get("completion_tokens"),
    }


def build_user_prompt(task: dict[str, Any]) -> str:
    return f"DOCUMENT:\n{task['context']}\n\nTASK:\n{task['question']}"


def default_system_prompt(task: dict[str, Any]) -> str:
    if task.get("system_prompt"):
        return str(task["system_prompt"])
    if task["task_type"] == "abstention":
        return (
            "Answer strictly using the provided DOCUMENT. Return ONLY a JSON object with keys "
            "\"status\" (\"OK\" or \"NOT_FOUND\") and \"answer\" (string or null). "
            "If the document does not state the answer, set status to \"NOT_FOUND\" and answer to null."
        )
    return (
        "Extract the requested fields strictly from the DOCUMENT. "
        "Return ONLY a valid JSON object without markdown fences. Use null for missing fields."
    )


def summarize_results(model: str, base_url: str, rows: list[dict[str, Any]]) -> dict[str, Any]:
    latencies = [r["latency_ms"] for r in rows if r.get("latency_ms") is not None]
    extraction_rows = [r for r in rows if r["task_type"] == "json_extraction"]
    abstention_rows = [r for r in rows if r["task_type"] == "abstention"]
    valid_json_count = sum(1 for r in rows if r.get("score", {}).get("json_valid"))
    strict_json_count = sum(1 for r in rows if r.get("score", {}).get("strict_json"))
    passed_count = sum(1 for r in rows if r.get("score", {}).get("passed"))

    total_fields = sum(r["score"]["fields_total"] for r in extraction_rows if "score" in r)
    matched_fields = sum(r["score"]["fields_matched"] for r in extraction_rows if "score" in r)
    abstain_passed = sum(1 for r in abstention_rows if r.get("score", {}).get("passed"))

    comp_tokens = [
        (r["completion_tokens"], r["latency_ms"])
        for r in rows
        if isinstance(r.get("completion_tokens"), (int, float))
        and r.get("completion_tokens", 0) > 0
        and r.get("latency_ms", 0) > 0
    ]
    avg_tps = (
        round(
            sum(tok / (ms / 1000.0) for tok, ms in comp_tokens) / len(comp_tokens),
            2,
        )
        if comp_tokens
        else None
    )

    n = len(rows) or 1
    return {
        "model": model,
        "base_url": base_url,
        "tasks_total": len(rows),
        "tasks_passed": passed_count,
        "pass_rate": round(passed_count / n, 4),
        "json_valid_rate": round(valid_json_count / n, 4),
        "strict_json_rate": round(strict_json_count / n, 4),
        "extraction_field_accuracy": round(matched_fields / total_fields, 4) if total_fields else None,
        "abstention_accuracy": round(abstain_passed / len(abstention_rows), 4) if abstention_rows else None,
        "latency_p50_ms": percentile(latencies, 50),
        "latency_p95_ms": percentile(latencies, 95),
        "avg_tokens_per_sec": avg_tps,
    }


def run_eval(
    tasks: list[dict[str, Any]],
    base_url: str,
    model: str,
    api_key: str,
    temperature: float,
    max_tokens: int,
    timeout_sec: float,
) -> dict[str, Any]:
    rows: list[dict[str, Any]] = []
    for task in tasks:
        sys_prompt = default_system_prompt(task)
        user_prompt = build_user_prompt(task)
        try:
            resp = call_chat_completion(
                base_url=base_url,
                model=model,
                api_key=api_key,
                system_prompt=sys_prompt,
                user_prompt=user_prompt,
                temperature=temperature,
                max_tokens=max_tokens,
                timeout_sec=timeout_sec,
            )
            if task["task_type"] == "json_extraction":
                score = score_json_extraction(task["expected"], resp["content"])
            else:
                score = score_abstention(task, resp["content"])
            rows.append(
                {
                    "id": task["id"],
                    "task_type": task["task_type"],
                    "latency_ms": resp["latency_ms"],
                    "prompt_tokens": resp["prompt_tokens"],
                    "completion_tokens": resp["completion_tokens"],
                    "raw_output": resp["content"],
                    "score": score,
                    "error": None,
                }
            )
        except Exception as exc:  # noqa: BLE001
            rows.append(
                {
                    "id": task["id"],
                    "task_type": task["task_type"],
                    "latency_ms": None,
                    "prompt_tokens": None,
                    "completion_tokens": None,
                    "raw_output": "",
                    "score": {"json_valid": False, "strict_json": False, "passed": False},
                    "error": str(exc),
                }
            )
    return {
        "summary": summarize_results(model=model, base_url=base_url, rows=rows),
        "results": rows,
    }


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    fieldnames = [
        "id",
        "task_type",
        "passed",
        "json_valid",
        "strict_json",
        "latency_ms",
        "prompt_tokens",
        "completion_tokens",
        "error",
    ]
    with path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            score = row.get("score") or {}
            writer.writerow(
                {
                    "id": row["id"],
                    "task_type": row["task_type"],
                    "passed": score.get("passed", False),
                    "json_valid": score.get("json_valid", False),
                    "strict_json": score.get("strict_json", False),
                    "latency_ms": row.get("latency_ms"),
                    "prompt_tokens": row.get("prompt_tokens"),
                    "completion_tokens": row.get("completion_tokens"),
                    "error": row.get("error") or "",
                }
            )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Benchmark local/on-premise LLMs vs cloud baselines on enterprise tasks."
    )
    parser.add_argument("--dataset", required=True, type=Path, help="Path to JSONL evaluation dataset")
    parser.add_argument("--base-url", default="http://127.0.0.1:11434/v1", help="OpenAI-compatible base URL")
    parser.add_argument("--model", default="qwen2.5:14b-instruct", help="Model name")
    parser.add_argument(
        "--api-key",
        default=os.environ.get("EVAL_API_KEY", ""),
        help="API key (defaults to EVAL_API_KEY env var)",
    )
    parser.add_argument("--temperature", type=float, default=0.0, help="Sampling temperature (default: 0.0)")
    parser.add_argument("--max-tokens", type=int, default=512, help="Max completion tokens")
    parser.add_argument("--timeout", type=float, default=120.0, help="HTTP request timeout in seconds")
    parser.add_argument("--out", type=Path, help="Optional JSON report output path")
    parser.add_argument("--csv-out", type=Path, help="Optional CSV summary output path")
    parser.add_argument("--dry-run", action="store_true", help="Validate dataset schema and exit")
    args = parser.parse_args(argv)

    tasks = load_dataset(args.dataset)
    if args.dry_run:
        extraction_n = sum(1 for t in tasks if t["task_type"] == "json_extraction")
        abstain_n = sum(1 for t in tasks if t["task_type"] == "abstention")
        print(
            f"Dataset OK: {len(tasks)} tasks ({extraction_n} json_extraction, {abstain_n} abstention) "
            f"loaded from {args.dataset}"
        )
        return 0

    report = run_eval(
        tasks=tasks,
        base_url=args.base_url,
        model=args.model,
        api_key=args.api_key,
        temperature=args.temperature,
        max_tokens=args.max_tokens,
        timeout_sec=args.timeout,
    )

    summary = report["summary"]
    print(json.dumps(summary, indent=2, ensure_ascii=False))

    if args.out:
        args.out.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    if args.csv_out:
        write_csv(args.csv_out, report["results"])

    return 0 if summary["tasks_passed"] == summary["tasks_total"] else 1


if __name__ == "__main__":
    sys.exit(main())
