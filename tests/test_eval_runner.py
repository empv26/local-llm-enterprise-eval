import http.server
import json
import threading
import unittest
from pathlib import Path

import eval_runner


class MockOpenAIHandler(http.server.BaseHTTPRequestHandler):
    def do_POST(self) -> None:  # noqa: N802
        length = int(self.headers.get("Content-Length", "0"))
        body = json.loads(self.rfile.read(length).decode("utf-8"))
        user_msg = body["messages"][-1]["content"]

        if "ORD-2026-418" in user_msg:
            content = json.dumps(
                {
                    "order_id": "ORD-2026-418",
                    "quantity": 12,
                    "sku": "VALV-90B",
                    "delivery_date": "2026-05-14",
                    "delivery_city": "Bergamo",
                    "discount_code": None,
                }
            )
        elif "sensore ottico" in user_msg:
            content = json.dumps({"status": "NOT_FOUND", "answer": None})
        else:
            content = json.dumps({"status": "OK", "answer": "42 Nm"})

        response = {
            "id": "chatcmpl-test",
            "choices": [{"index": 0, "message": {"role": "assistant", "content": content}}],
            "usage": {"prompt_tokens": 120, "completion_tokens": 35},
        }
        encoded = json.dumps(response).encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(encoded)))
        self.end_headers()
        self.wfile.write(encoded)

    def log_message(self, format: str, *args: object) -> None:  # noqa: A002
        return


class EvalRunnerTest(unittest.TestCase):
    def test_sample_datasets_validate(self) -> None:
        root = Path(__file__).resolve().parent.parent
        it_tasks = eval_runner.load_dataset(root / "examples" / "sample_tasks_it.jsonl")
        en_tasks = eval_runner.load_dataset(root / "examples" / "sample_tasks_en.jsonl")
        self.assertEqual(len(it_tasks), 6)
        self.assertEqual(len(en_tasks), 4)

    def test_score_json_extraction_exact_and_fenced(self) -> None:
        expected = {"sku": "VALV-90B", "quantity": 12, "discount": None}
        clean = eval_runner.score_json_extraction(
            expected, '{"sku": "valv-90b", "quantity": 12, "discount": null}'
        )
        self.assertTrue(clean["passed"])
        self.assertTrue(clean["strict_json"])

        wrapped = eval_runner.score_json_extraction(
            expected, 'Ecco il risultato: {"sku": "VALV-90B", "quantity": 12, "discount": null}'
        )
        self.assertTrue(wrapped["passed"])
        self.assertFalse(wrapped["strict_json"])

    def test_score_abstention_detects_hallucination(self) -> None:
        task = {"expected_abstain": True}
        ok = eval_runner.score_abstention(task, '{"status": "NOT_FOUND", "answer": null}')
        self.assertTrue(ok["passed"])

        bad = eval_runner.score_abstention(task, '{"status": "OK", "answer": "Codice OPT-99, 140 EUR"}')
        self.assertFalse(bad["passed"])
        self.assertEqual(bad["reason"], "hallucinated_answer_when_context_lacked_fact")

    def test_loopback_http_eval_run(self) -> None:
        server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), MockOpenAIHandler)
        port = server.server_address[1]
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            tasks = [
                {
                    "id": "t1",
                    "task_type": "json_extraction",
                    "context": "ordine #ORD-2026-418",
                    "question": "Estrai campi",
                    "expected": {
                        "order_id": "ORD-2026-418",
                        "quantity": 12,
                        "sku": "VALV-90B",
                        "delivery_date": "2026-05-14",
                        "delivery_city": "Bergamo",
                        "discount_code": None,
                    },
                },
                {
                    "id": "t2",
                    "task_type": "abstention",
                    "context": "Manuale K40",
                    "question": "Qual è il codice del sensore ottico?",
                    "expected_abstain": True,
                },
                {
                    "id": "t3",
                    "task_type": "abstention",
                    "context": "Manuale K40 42 Nm",
                    "question": "Qual è la coppia di serraggio?",
                    "expected_abstain": False,
                    "expected_contains": ["42", "nm"],
                },
            ]
            report = eval_runner.run_eval(
                tasks=tasks,
                base_url=f"http://127.0.0.1:{port}/v1",
                model="mock-local-llm",
                api_key="",
                temperature=0.0,
                max_tokens=256,
                timeout_sec=10.0,
            )
            self.assertEqual(report["summary"]["tasks_passed"], 3)
            self.assertEqual(report["summary"]["pass_rate"], 1.0)
            self.assertEqual(report["summary"]["abstention_accuracy"], 1.0)
            self.assertEqual(report["summary"]["extraction_field_accuracy"], 1.0)
        finally:
            server.shutdown()
            server.server_close()


if __name__ == "__main__":
    unittest.main()
