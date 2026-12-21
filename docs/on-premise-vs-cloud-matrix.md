# On-Premise vs Cloud vs Hybrid AI: Engineering Decision Matrix

Running open-weight models locally does not automatically make an enterprise AI system safer, cheaper, or compliant with GDPR and the EU AI Act. Use this matrix alongside your `eval_runner.py` scorecard before buying server hardware.

---

## 1. Quick architectural comparison

| Criterion | Local / On-Premise | Dedicated EU Cloud API | Hybrid Routing |
|---|---|---|---|
| **Data leaves LAN** | No (if embeddings, vector DB, and UI are also local) | Yes, under provider DPA / zero-retention contract | Only pre-approved non-sensitive requests |
| **Upfront CapEx** | High (GPU workstation/server, UPS, cooling) | Near zero | Moderate |
| **Reasoning ceiling on complex tasks** | Good for 14B–70B / MoE models; test Italian carefully | Highest frontier accuracy | Matches model tier to task complexity |
| **Operational burden** | Owned internally (drivers, CUDA/ROCm, updates, RBAC, backups) | Provider-managed | Split across both planes |
| **When it wins** | Strict IP/NDA/health data boundaries or high continuous daily volume | Early pilots, bursty traffic, multi-step synthesis | Most industrial SMEs moving past initial pilots |

---

## 2. Rough VRAM & memory sizing rule of thumb

Memory usage is **weights + KV cache (context length × concurrent users) + runtime overhead**. Underestimating KV cache is the most common reason local demos collapse when five employees query long PDFs at the same time.

- **Weights approximation:**
  - `FP16 / BF16`: ~2 bytes per parameter (`14B` ≈ 28 GB)
  - `FP8`: ~1 byte per parameter (`14B` ≈ 14 GB)
  - `Q4_K_M / INT4`: ~0.55–0.65 bytes per parameter (`14B` ≈ 8.5–9.5 GB; `32B` ≈ 19–21 GB)
- **Safety margin:** reserve at least 25–35% free VRAM beyond model weights for KV cache, batching, and embedding models if co-located.
- **MoE models:** total parameters still sit in VRAM/RAM even if active parameters per token are small; measure actual resident footprint before sizing a node.

---

## 3. Minimum pass gates before going to production

Set hard thresholds *before* looking at model outputs so nobody rationalises a weak demo:

1. **JSON validity:** `>= 98%` strict JSON on your internal extraction suite.
2. **Field accuracy:** `>= 95%` on critical ERP/order fields (and deterministic downstream validation before any database write).
3. **Abstention accuracy:** `>= 95%` on out-of-context questions; a model that guesses SKU codes or contract clauses creates operational liability.
4. **Concurrency latency:** `p95` response time acceptable at your actual peak simultaneous users, not single-user localhost tests.
5. **Security boundary:** role-based access control (RBAC) enforced on the retrieval index so department A cannot pull department B's documents through the same local model.

---

## References

- [AI locale per aziende — EMPV (IT)](https://empv.it/it/intelligenza-artificiale-locale-aziende/)
- [Local AI for businesses — EMPV (EN)](https://empv.it/en/local-ai-for-businesses/)
- [AI on-premise vs cloud: quando conviene (IT)](https://empv.it/it/research-notes/ai-on-premise-vs-cloud-quando-conviene/)
- [Evaluating local LLMs before production (EN)](https://empv.it/en/research-notes/evaluating-local-llms-before-production/)
