"""Unit tests for the Groq structured output client."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import pytest
from pydantic import BaseModel

from app.agents.llm_client import LLMCallError, LLMOutputError, generate_structured_output
from app.core.rules import LLM_MAX_OUTPUT_TOKENS, LLM_TEMPERATURE, LLM_TIMEOUT_SECONDS


class _SampleOutput(BaseModel):
    answer: int


class _FakeCompletions:
    def __init__(self, responses: list[str | Exception]) -> None:
        self._responses = list(responses)
        self.calls: list[dict[str, Any]] = []

    async def create(self, **kwargs: Any) -> Any:
        self.calls.append(kwargs)
        item = self._responses.pop(0)
        if isinstance(item, Exception):
            raise item
        return SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content=item))]
        )


class _FakeGroqClient:
    def __init__(self, responses: list[str | Exception]) -> None:
        self.completions = _FakeCompletions(responses)
        self.chat = SimpleNamespace(completions=self.completions)


async def test_generate_structured_output_succeeds_first_try() -> None:
    fake_client = _FakeGroqClient(['{"answer": 42}'])

    result = await generate_structured_output(
        system_prompt="Return a number.",
        user_payload={"prompt": "meaning of life"},
        output_model=_SampleOutput,
        client=fake_client,  # type: ignore[arg-type]
        model="test-model",
    )

    assert result == _SampleOutput(answer=42)
    assert len(fake_client.completions.calls) == 1
    call = fake_client.completions.calls[0]
    assert call["response_format"] == {"type": "json_object"}
    assert call["temperature"] == LLM_TEMPERATURE == 0.2
    assert call["max_tokens"] == LLM_MAX_OUTPUT_TOKENS == 4096
    assert call["timeout"] == LLM_TIMEOUT_SECONDS == 60
    assert "JSON" in call["messages"][0]["content"]


async def test_generate_structured_output_retries_with_validation_error_text() -> None:
    fake_client = _FakeGroqClient(
        [
            '{"answer": "not-an-int"}',
            '{"wrong_key": 1}',
            '{"answer": 7}',
        ]
    )

    result = await generate_structured_output(
        system_prompt="Return an integer.",
        user_payload={"x": 1},
        output_model=_SampleOutput,
        client=fake_client,  # type: ignore[arg-type]
        model="test-model",
    )

    assert result == _SampleOutput(answer=7)
    assert len(fake_client.completions.calls) == 3
    retry_messages = fake_client.completions.calls[1]["messages"]
    assert "validation" in retry_messages[-1]["content"].lower()
    assert "answer" in retry_messages[-1]["content"]


async def test_generate_structured_output_raises_llm_output_error_after_retries() -> None:
    fake_client = _FakeGroqClient(
        [
            '{"answer": "bad1"}',
            '{"answer": "bad2"}',
            '{"answer": "bad3"}',
        ]
    )

    with pytest.raises(LLMOutputError):
        await generate_structured_output(
            system_prompt="Return an integer.",
            user_payload={"x": 1},
            output_model=_SampleOutput,
            client=fake_client,  # type: ignore[arg-type]
            model="test-model",
        )

    assert len(fake_client.completions.calls) == 3


async def test_generate_structured_output_raises_llm_call_error_without_retrying() -> None:
    fake_client = _FakeGroqClient([TimeoutError("request timed out")])

    with pytest.raises(LLMCallError):
        await generate_structured_output(
            system_prompt="Return an integer.",
            user_payload={"x": 1},
            output_model=_SampleOutput,
            client=fake_client,  # type: ignore[arg-type]
            model="test-model",
        )

    assert len(fake_client.completions.calls) == 1
