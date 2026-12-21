# Local LLM Enterprise Eval

Lightweight, dependency-free evaluation harness and decision framework for testing **local/on-premise open-weight LLMs** against cloud models on real enterprise documents before buying GPUs or committing to production.

Maintained by **[EMPV](https://empv.it/en/local-ai-for-businesses/)** (Bergamo, Italy).

---

## Why public leaderboards are not enough

General English benchmarks rarely predict how a quantised 7B–70B model behaves on Italian purchase orders, ERP field extraction, or technical manuals. Before recommending hardware or an on-premise server, four signals matter far more than MMLU scores:

1. **Strict JSON validity:** does the model return clean, schema-compliant JSON every time without markdown wrappers or hallucinated keys?
2. **Field accuracy on domain language:** does it extract SKUs, dates, VAT numbers, and quantities accurately from messy real emails?
3. **Abstention discipline:** when a document does *not* contain the answer, does the model return `null` / `NOT_FOUND` instead of inventing a plausible number?
4. **End-to-end latency under realistic prompts:** p50 and p95 response times on your actual context length, not synthetic 20-token prompts.

---

## Repository structure

| Path | Description |
|---|---|
| `eval_runner.py` | Zero-dependency Python 3.10+ harness for any OpenAI-compatible API (`Ollama`, `vLLM`, `llama-server`, `LM Studio`, or cloud APIs for A/B comparison) |
| `examples/sample_tasks_it.jsonl` | Six Italian B2B test cases (quote extraction, technical manual Q&A, abstention checks) |
| `examples/sample_tasks_en.jsonl` | Four English B2B test cases covering extraction and abstention |
| `docs/on-premise-vs-cloud-matrix.md` | Engineering decision checklist: local vs EU cloud vs hybrid routing, VRAM & KV-cache sizing, hidden ops costs |
| `tests/test_eval_runner.py` | Automated unit and loopback HTTP integration tests (`python -m unittest`) |

---

## Quick start

Requires Python 3.10+ (standard library only, no `pip install` needed).

### 1. Validate your dataset (dry run)

```bash
python eval_runner.py --dataset examples/sample_tasks_it.jsonl --dry-run
```

### 2. Run against a local Ollama, vLLM, or llama.cpp server

```bash
# Example: local Ollama OpenAI-compatible endpoint
python eval_runner.py \
  --base-url http://127.0.0.1:11434/v1 \
  --model qwen2.5:14b-instruct \
  --dataset examples/sample_tasks_it.jsonl \
  --out results_qwen14b.json \
  --csv-out results_qwen14b.csv
```

### 3. Run the exact same dataset against a cloud baseline for comparison

```bash
export EVAL_API_KEY="your-api-key"
python eval_runner.py \
  --base-url https://api.openai.com/v1 \
  --model gpt-4.1-mini \
  --dataset examples/sample_tasks_it.jsonl \
  --out results_cloud.json
```

### 4. Run the included test suite

```bash
python -m unittest discover -s tests -v
```

---

## Dataset format (`.jsonl`)

Each line is one JSON object representing either a `json_extraction` task or an `abstention` task:

```json
{
  "id": "it-order-01",
  "task_type": "json_extraction",
  "system_prompt": "Estrai i campi richiesti dal testo. Rispondi solo con un oggetto JSON valido. Se un campo manca usa null.",
  "context": "Buongiorno, confermiamo ordine #ORD-2026-418 per 12 pezzi codice VALV-90B. Consegna richiesta 2026-05-14.",
  "question": "Estrai order_id, quantity (intero), sku, delivery_date (YYYY-MM-DD), discount_code.",
  "expected": {
    "order_id": "ORD-2026-418",
    "quantity": 12,
    "sku": "VALV-90B",
    "delivery_date": "2026-05-14",
    "discount_code": null
  }
}
```

For `abstention` tasks, pass `"expected_abstain": true` and verify the model sets `"status": "NOT_FOUND"` (or `null` for the answer field) rather than fabricating information absent from `context`.

---

## Further reading

- **Italiano:** [AI locale per aziende](https://empv.it/it/intelligenza-artificiale-locale-aziende/) · [Come valutare un LLM locale prima della produzione](https://empv.it/it/research-notes/valutare-llm-locale-prima-produzione/) · [AI on-premise vs cloud: quando conviene](https://empv.it/it/research-notes/ai-on-premise-vs-cloud-quando-conviene/)
- **English:** [Local AI for businesses](https://empv.it/en/local-ai-for-businesses/) · [Evaluating local LLMs before production](https://empv.it/en/research-notes/evaluating-local-llms-before-production/) · [On-premise vs cloud AI: when it makes sense](https://empv.it/en/research-notes/ai-on-premise-vs-cloud-when-it-makes-sense/)
- **AI Lab:** [Local AI Capability Lab](https://empv.it/en/lab/local-ai/)
