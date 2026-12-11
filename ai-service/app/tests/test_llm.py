"""Unit tests for LLMService client injection, retries, and error preservation."""

import types
import unittest
from unittest.mock import Mock, patch

from app.generation.llm import LLMService
from app.models.document import Prompt


class TestLLMService(unittest.TestCase):
    def test_client_injection_skips_env_lookup_and_retries_transient_timeout(self) -> None:
        client = Mock()
        client.chat.completions.create.side_effect = [
            TimeoutError("upstream timeout"),
            types.SimpleNamespace(
                choices=[types.SimpleNamespace(message=types.SimpleNamespace(content="Recovered answer"))],
                usage=types.SimpleNamespace(prompt_tokens=10, completion_tokens=5, total_tokens=15),
            ),
        ]

        service = LLMService(model_name="test-model", client=client)
        with patch("app.generation.llm.time.sleep") as mock_sleep:
            answer = service.generate(Prompt(system_prompt="sys", user_prompt="hi"))

        self.assertEqual(answer, "Recovered answer")
        self.assertEqual(client.chat.completions.create.call_count, 2)
        mock_sleep.assert_called_once_with(2)

    def test_json_fallback_preserves_original_error_on_final_attempt(self) -> None:
        client = Mock()
        client.chat.completions.create.side_effect = [
            TimeoutError("timeout #1"),
            TimeoutError("timeout #2"),
            RuntimeError("json_validate_failed final"),
        ]

        service = LLMService(model_name="test-model", client=client)
        with patch("app.generation.llm.time.sleep"):
            with self.assertRaises(RuntimeError) as ctx:
                service.generate(
                    Prompt(system_prompt="sys", user_prompt="hi"),
                    response_format={"type": "json_object"},
                )

        self.assertIn("json_validate_failed final", str(ctx.exception))

    def test_empty_choices_or_empty_content_raises_clear_error(self) -> None:
        client = Mock()
        client.chat.completions.create.return_value = types.SimpleNamespace(choices=[], usage=None)

        service = LLMService(model_name="test-model", client=client)
        with self.assertRaises(RuntimeError) as ctx:
            service.generate(Prompt(system_prompt="sys", user_prompt="hi"))
        self.assertIn("no completion choices", str(ctx.exception))

        client.chat.completions.create.return_value = types.SimpleNamespace(
            choices=[types.SimpleNamespace(message=types.SimpleNamespace(content="<think>only thinking</think>"))],
            usage=None,
        )
        with self.assertRaises(RuntimeError) as empty_ctx:
            service.generate(Prompt(system_prompt="sys", user_prompt="hi"))
        self.assertIn("empty content", str(empty_ctx.exception))


if __name__ == "__main__":
    unittest.main()
