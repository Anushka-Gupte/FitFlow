"""Groq LLM client wrapper with strict Pydantic JSON validation and retries."""

from __future__ import annotations

import json
from typing import Any, TypeVar

import groq
from groq import AsyncGroq
from pydantic import BaseModel, ValidationError

from app.config import get_settings
from app.core.rules import (
    LLM_MAX_OUTPUT_TOKENS,
    LLM_TEMPERATURE,
    LLM_TIMEOUT_SECONDS,
)

T = TypeVar("T", bound=BaseModel)


class LLMOutputError(Exception):
    """Raised when the LLM fails to return valid structured output after retries."""


class LLMCallError(Exception):
    """Raised when a Groq API, network, or timeout error occurs."""


def _serialize_payload(user_payload: dict[str, Any] | BaseModel) -> str:
    if isinstance(user_payload, BaseModel):
        return user_payload.model_dump_json()
    return json.dumps(user_payload, default=str)


async def generate_structured_output(
    *,
    system_prompt: str,
    user_payload: dict[str, Any] | BaseModel,
    output_model: type[T],
    client: AsyncGroq | None = None,
    model: str | None = None,
    max_validation_retries: int = 2,
) -> T:
    """Call Groq in JSON mode, validate against output_model, and retry on validation failure."""
    groq_client = client
    resolved_model = model
    if groq_client is None or resolved_model is None:
        settings = get_settings()
        if groq_client is None:
            groq_client = AsyncGroq(
                api_key=settings.GROQ_API_KEY,
                timeout=LLM_TIMEOUT_SECONDS,
            )
        if resolved_model is None:
            resolved_model = settings.GROQ_MODEL

    schema_json = json.dumps(output_model.model_json_schema())
    full_system_prompt = (
        f"{system_prompt}\n\n"
        "You must respond with a single valid JSON object matching this JSON schema:\n"
        f"{schema_json}"
    )

    messages: list[dict[str, str]] = [
        {"role": "system", "content": full_system_prompt},
        {"role": "user", "content": _serialize_payload(user_payload)},
    ]

    last_error: Exception | None = None
    total_attempts = 1 + max_validation_retries
    for attempt in range(total_attempts):
        try:
            response = await groq_client.chat.completions.create(
                model=resolved_model,
                messages=messages,
                response_format={"type": "json_object"},
                temperature=LLM_TEMPERATURE,
                max_tokens=LLM_MAX_OUTPUT_TOKENS,
                timeout=LLM_TIMEOUT_SECONDS,
            )
        except (
            groq.APIError,
            groq.APIConnectionError,
            groq.APITimeoutError,
            groq.RateLimitError,
            TimeoutError,
            OSError,
        ) as exc:
            raise LLMCallError(f"Groq API call failed: {exc}") from exc

        content = response.choices[0].message.content if response.choices else None
        if not content or not content.strip():
            last_error = ValueError("LLM returned empty response content")
            if attempt < total_attempts - 1:
                messages.append(
                    {
                        "role": "user",
                        "content": (
                            "Your previous response was empty. "
                            "Return a valid JSON object matching the schema."
                        ),
                    }
                )
            continue

        try:
            return output_model.model_validate_json(content)
        except ValidationError as exc:
            last_error = exc
            if attempt < total_attempts - 1:
                messages.append({"role": "assistant", "content": content})
                messages.append(
                    {
                        "role": "user",
                        "content": (
                            "Your previous JSON failed schema validation with these errors:\n"
                            f"{exc}\n\n"
                            "Fix the errors and return only a valid JSON object."
                        ),
                    }
                )

    raise LLMOutputError(
        f"LLM failed to produce valid {output_model.__name__} after "
        f"{total_attempts} attempt(s): {last_error}"
    )
