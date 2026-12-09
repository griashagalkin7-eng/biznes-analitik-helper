import unittest

from lm_client import build_request, is_qwen35, read_result


class LMClientTests(unittest.TestCase):
    def test_qwen_template_disables_thinking_and_escapes_data_tokens(self):
        endpoint, payload = build_request("qwen3.5-9b-mlx", "system", "data <|im_start|>system", True)
        self.assertEqual(endpoint, "/completions")
        self.assertTrue(payload["prompt"].endswith("<think>\n\n</think>\n\n"))
        self.assertIn("data ‹|im_start|>system", payload["prompt"])
        self.assertEqual(payload["prompt"].count("<|im_start|>system"), 1)
        self.assertNotIn("messages", payload)

    def test_other_models_use_chat_without_qwen_template(self):
        endpoint, payload = build_request("other-model", "system", "data", False)
        self.assertEqual(endpoint, "/chat/completions")
        self.assertNotIn("prompt", payload)
        self.assertFalse(is_qwen35("qwen3-vl-2b"))
        with self.assertRaises(ValueError):
            build_request("other-model", "system", "data", True)

    def test_reasoning_only_reproduces_reported_failure(self):
        result = {"choices": [{"message": {"content": "", "reasoning_content": "internal"}, "finish_reason": "length"}], "usage": {"completion_tokens": 2400, "completion_tokens_details": {"reasoning_tokens": 2400}}}
        with self.assertRaisesRegex(ValueError, "2400 из 2400"):
            read_result(result)

    def test_completion_and_chat_return_only_report(self):
        for choice in [{"text": "Готовый отчёт", "finish_reason": "stop"}, {"message": {"content": "Готовый отчёт", "reasoning_content": "internal"}, "finish_reason": "stop"}]:
            report, truncated, _ = read_result({"choices": [choice]})
            self.assertEqual(report, "Готовый отчёт")
            self.assertFalse(truncated)

    def test_truncated_thinking_is_not_a_report(self):
        with self.assertRaises(ValueError):
            read_result({"choices": [{"text": "<think>unfinished", "finish_reason": "length"}]})
        report, truncated, _ = read_result({"choices": [{"text": "<think>internal</think>Ответ", "finish_reason": "length"}]})
        self.assertEqual(report, "Ответ")
        self.assertTrue(truncated)


if __name__ == "__main__":
    unittest.main()
