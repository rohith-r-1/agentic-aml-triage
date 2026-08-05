"""Provider-agnostic LLM client. Every LLM call in this project goes through
here (DESIGN.md's constraint) — no provider SDK is called directly anywhere
else. Backends: Groq and Gemini via the openai SDK with a custom base_url
(both offer OpenAI-compatible endpoints); Anthropic via its own SDK.
"""

import json
import logging
import os
import re
import time
from datetime import datetime, timezone
from pathlib import Path

import anthropic
import openai
from pydantic import BaseModel, ValidationError
from tenacity import retry, retry_if_exception_type, stop_after_attempt

from src.config import (
    DAILY_TOKEN_BUDGET,
    LLM_MAX_OUTPUT_TOKENS,
    LLM_MAX_RETRY_ATTEMPTS,
    LLM_MODEL,
    LLM_PROVIDER,
    LLM_RETRY_BACKOFF_CAP_SECONDS,
    PRICING,
    TOKEN_WARNING_FRACTION,
)

logger = logging.getLogger(__name__)

USAGE_LOG_PATH = "logs/token_usage.json"

_BASE_URLS = {
    "groq": "https://api.groq.com/openai/v1",
    "gemini": "https://generativelanguage.googleapis.com/v1beta/openai/",
}


class LLMResponse(BaseModel):
    text: str
    tool_calls: list[dict] = []
    input_tokens: int
    output_tokens: int
    latency_ms: float
    provider: str
    model: str
    est_cost: float | None


class StructuredOutputError(Exception):
    """Structured output was still invalid JSON after one repair attempt."""


# --- token/repair usage persistence -----------------------------------
#
# Persisted to disk, not a module-level counter: this pipeline runs as many
# separate short-lived processes (one per script invocation), so an
# in-memory counter would reset every time and the 80%-of-budget warning
# would never fire. Keyed by UTC date so it resets naturally day to day.
# Read-modify-write with no file lock — fine for today's sequential usage;
# would race under genuine concurrent processes.


def _today_key() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%d")


def _load_usage() -> dict:
    if not Path(USAGE_LOG_PATH).exists():
        return {}
    with open(USAGE_LOG_PATH) as f:
        return json.load(f)


def _save_usage(usage: dict) -> None:
    Path(USAGE_LOG_PATH).parent.mkdir(parents=True, exist_ok=True)
    with open(USAGE_LOG_PATH, "w") as f:
        json.dump(usage, f, indent=2)


def _today_entry(usage: dict) -> dict:
    return usage.setdefault(
        _today_key(),
        {"input_tokens": 0, "output_tokens": 0, "repair_count": 0, "fence_strip_count": 0, "warned": False},
    )


def _record_usage(input_tokens: int, output_tokens: int, repair: bool = False) -> None:
    usage = _load_usage()
    entry = _today_entry(usage)
    entry["input_tokens"] += input_tokens
    entry["output_tokens"] += output_tokens
    if repair:
        entry["repair_count"] += 1

    total = entry["input_tokens"] + entry["output_tokens"]
    if not entry["warned"] and total >= TOKEN_WARNING_FRACTION * DAILY_TOKEN_BUDGET:
        logger.warning(
            "token usage at %d/%d (%.0f%%+ of daily budget) for %s",
            total,
            DAILY_TOKEN_BUDGET,
            TOKEN_WARNING_FRACTION * 100,
            _today_key(),
        )
        entry["warned"] = True

    _save_usage(usage)


def _record_fence_strip() -> None:
    """Counted separately from repair_count: a markdown-fenced response
    that parses fine once the fence is stripped was never actually a
    schema failure, so folding it into repair_count would overstate how
    often the model produced genuinely invalid structured output."""
    usage = _load_usage()
    entry = _today_entry(usage)
    entry["fence_strip_count"] = entry.get("fence_strip_count", 0) + 1
    _save_usage(usage)


def get_repair_count(date_key: str | None = None) -> int:
    """Repair-retry count for a given UTC date (today by default)."""
    usage = _load_usage()
    return usage.get(date_key or _today_key(), {}).get("repair_count", 0)


def get_fence_strip_count(date_key: str | None = None) -> int:
    """Markdown-fence-strip count for a given UTC date (today by default)."""
    usage = _load_usage()
    return usage.get(date_key or _today_key(), {}).get("fence_strip_count", 0)


# --- cost estimation -----------------------------------------------------


def _estimate_cost(model: str, input_tokens: int, output_tokens: int) -> float | None:
    """Computed from PRICING regardless of what's actually being billed, so
    free-tier runs still produce real cost figures. Never raises: a model
    missing from PRICING logs a warning and yields None rather than crashing
    a call over an incomplete cost figure."""
    rates = PRICING.get(model)
    if rates is None:
        logger.warning("no PRICING entry for model %r; est_cost will be None", model)
        return None
    return (input_tokens / 1_000_000) * rates["input_per_1m"] + (
        output_tokens / 1_000_000
    ) * rates["output_per_1m"]


# --- retry-after handling -------------------------------------------------


def _extract_retry_after(exc: BaseException | None) -> float | None:
    response = getattr(exc, "response", None)
    headers = getattr(response, "headers", None)
    if not headers:
        return None
    value = headers.get("retry-after")
    if value is None:
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _wait_for_rate_limit(retry_state) -> float:
    """Reads the Retry-After header on a 429 rather than blind exponential
    backoff. Falls back to capped exponential only when no header is present
    (a RateLimitError without one) — the header is the primary strategy,
    the backoff is just a floor under it."""
    exc = retry_state.outcome.exception() if retry_state.outcome else None
    retry_after = _extract_retry_after(exc)
    if retry_after is not None:
        return retry_after
    return min(2**retry_state.attempt_number, LLM_RETRY_BACKOFF_CAP_SECONDS)


def _split_system_message(messages: list[dict]) -> tuple[str | None, list[dict]]:
    """Splits system messages out (Anthropic takes `system` as a top-level
    request param, never a message with role="system") and converts every
    remaining message from this project's OpenAI-shaped format into
    Anthropic's:

    - role="tool" has no Anthropic equivalent. It becomes a role="user"
      message carrying a {"type": "tool_result", "tool_use_id", "content"}
      block. Anthropic expects one turn's tool results bundled into a
      single user message, not one message per call, so consecutive
      role="tool" messages are merged into one user message's content list
      rather than emitted as separate messages.
    - an assistant message carrying OpenAI-style `tool_calls` becomes one
      whose content is a list of blocks: a leading {"type": "text"} block
      if the assistant said anything alongside the calls, then one
      {"type": "tool_use", "id", "name", "input"} block per call.

    Every other message (plain system-free user/assistant text) passes
    through unchanged.
    """
    system_parts = [m["content"] for m in messages if m.get("role") == "system"]
    system = "\n\n".join(system_parts) if system_parts else None

    converted: list[dict] = []
    for m in messages:
        role = m.get("role")
        if role == "system":
            continue
        if role == "tool":
            block = {"type": "tool_result", "tool_use_id": m["tool_call_id"], "content": m["content"]}
            if converted and converted[-1]["role"] == "user" and isinstance(converted[-1]["content"], list):
                converted[-1]["content"].append(block)
            else:
                converted.append({"role": "user", "content": [block]})
        elif role == "assistant" and m.get("tool_calls"):
            content = []
            if m.get("content"):
                content.append({"type": "text", "text": m["content"]})
            for tc in m["tool_calls"]:
                content.append(
                    {
                        "type": "tool_use",
                        "id": tc["id"],
                        "name": tc["function"]["name"],
                        "input": json.loads(tc["function"]["arguments"]),
                    }
                )
            converted.append({"role": "assistant", "content": content})
        else:
            converted.append(m)
    return system, converted


_MARKDOWN_FENCE_RE = re.compile(r"^```(?:json)?\s*\n?(.*?)\n?```$", re.DOTALL)


def _strip_markdown_fences(text: str) -> tuple[str, bool]:
    """Anthropic has no response_format to enforce raw JSON output the way
    json_mode does for OpenAI-compatible providers, so it's prompting-only
    there — and Haiku sometimes wraps its structured-output response in a
    ```json ... ``` fence anyway, which fails pydantic validation outright.
    Strips a single fence wrapping the whole response; returns the text
    unchanged (and False) if it isn't fenced, so a genuine validation
    failure still surfaces as one rather than being masked here."""
    match = _MARKDOWN_FENCE_RE.match(text.strip())
    if match:
        return match.group(1).strip(), True
    return text, False


def _translate_tools_to_anthropic(tools: list[dict]) -> list[dict]:
    """`tools` is always OpenAI function-schema shape regardless of backend
    — callers never branch on provider. Translated to Anthropic's shape
    only here."""
    translated = []
    for t in tools:
        fn = t.get("function", t)
        translated.append(
            {
                "name": fn["name"],
                "description": fn.get("description", ""),
                "input_schema": fn.get("parameters", {}),
            }
        )
    return translated


class LLMClient:
    def __init__(self, provider: str | None = None, model: str | None = None):
        self.provider = provider or LLM_PROVIDER
        self.model = model or LLM_MODEL
        self._client = self._build_client()

    def _build_client(self):
        if self.provider in ("groq", "gemini"):
            env_var = f"{self.provider.upper()}_API_KEY"
            api_key = os.environ.get(env_var)
            if not api_key:
                raise ValueError(f"{env_var} not set — required for provider={self.provider!r}")
            # max_retries=0: the SDK's own default retry is blind exponential
            # backoff, exactly what this project isn't supposed to do. All
            # retry logic is centralized in this file's tenacity wrapper.
            return openai.OpenAI(api_key=api_key, base_url=_BASE_URLS[self.provider], max_retries=0)
        if self.provider == "anthropic":
            api_key = os.environ.get("ANTHROPIC_API_KEY")
            if not api_key:
                raise ValueError("ANTHROPIC_API_KEY not set — required for provider='anthropic'")
            return anthropic.Anthropic(api_key=api_key, max_retries=0)
        raise ValueError(f"unknown provider: {self.provider!r}")

    @retry(
        retry=retry_if_exception_type(openai.RateLimitError),
        wait=_wait_for_rate_limit,
        stop=stop_after_attempt(LLM_MAX_RETRY_ATTEMPTS),
        reraise=True,
    )
    def _call_openai_compatible(self, messages: list[dict], tools: list[dict] | None, json_mode: bool = False):
        kwargs = {"model": self.model, "messages": messages, "max_tokens": LLM_MAX_OUTPUT_TOKENS}
        if tools:
            kwargs["tools"] = tools
        if json_mode:
            # Enforces syntactically valid JSON at the API level — relying on
            # prompting alone (the schema-repair retry's instructions) was
            # letting free-tier models return prose or JSON missing required
            # fields far more often than necessary.
            kwargs["response_format"] = {"type": "json_object"}
        response = self._client.chat.completions.create(**kwargs)

        choice = response.choices[0].message
        text = choice.content or ""
        tool_calls = [
            {"id": tc.id, "name": tc.function.name, "arguments": json.loads(tc.function.arguments)}
            for tc in (choice.tool_calls or [])
        ]
        usage = response.usage
        input_tokens = usage.prompt_tokens if usage else 0
        output_tokens = usage.completion_tokens if usage else 0
        return text, tool_calls, input_tokens, output_tokens

    @retry(
        retry=retry_if_exception_type(anthropic.RateLimitError),
        wait=_wait_for_rate_limit,
        stop=stop_after_attempt(LLM_MAX_RETRY_ATTEMPTS),
        reraise=True,
    )
    def _call_anthropic(self, messages: list[dict], tools: list[dict] | None, json_mode: bool = False):
        # json_mode accepted for signature parity with _call_openai_compatible
        # (_send dispatches to either uniformly) but unused: Anthropic has no
        # response_format equivalent — structured output there is prompting-
        # only, same as before this fix.
        system, converted = _split_system_message(messages)
        kwargs = {"model": self.model, "max_tokens": LLM_MAX_OUTPUT_TOKENS, "messages": converted}
        if system:
            kwargs["system"] = system
        if tools:
            kwargs["tools"] = _translate_tools_to_anthropic(tools)
        response = self._client.messages.create(**kwargs)

        text_parts = []
        tool_calls = []
        for block in response.content:
            if block.type == "text":
                text_parts.append(block.text)
            elif block.type == "tool_use":
                tool_calls.append({"id": block.id, "name": block.name, "arguments": block.input})
        text = "".join(text_parts)
        input_tokens = response.usage.input_tokens
        output_tokens = response.usage.output_tokens
        return text, tool_calls, input_tokens, output_tokens

    def _send(self, messages: list[dict], tools: list[dict] | None, json_mode: bool = False):
        if self.provider == "anthropic":
            return self._call_anthropic(messages, tools, json_mode)
        return self._call_openai_compatible(messages, tools, json_mode)

    def _ensure_structured(
        self, text: str, schema: type[BaseModel], messages: list[dict], tools: list[dict] | None
    ) -> tuple[str, int, int]:
        """Validates `text` against `schema`; on failure, ONE repair call
        that feeds the model its own bad output plus the validation error
        and asks for a corrected version. Returns (valid_text, extra_input,
        extra_output) — the extra token counts from the repair call, zero if
        no repair was needed.

        A markdown fence around the whole response is stripped before every
        validate attempt (first and repaired) — not treated as a schema
        failure requiring a repair round-trip, since it isn't one: the JSON
        underneath is usually fine, only the fence around it isn't."""
        text, fence_stripped = _strip_markdown_fences(text)
        if fence_stripped:
            _record_fence_strip()

        try:
            schema.model_validate_json(text)
            return text, 0, 0
        except (json.JSONDecodeError, ValidationError) as exc:
            repair_messages = messages + [
                {"role": "assistant", "content": text},
                {
                    "role": "user",
                    "content": (
                        "That response was not valid JSON matching the required schema.\n"
                        f"Validation error: {exc}\n"
                        "Reply with ONLY corrected JSON matching the schema — no other text."
                    ),
                },
            ]
            repaired_text, _, repair_input, repair_output = self._send(repair_messages, tools, json_mode=True)
            _record_usage(repair_input, repair_output, repair=True)

            repaired_text, repair_fence_stripped = _strip_markdown_fences(repaired_text)
            if repair_fence_stripped:
                _record_fence_strip()

            try:
                schema.model_validate_json(repaired_text)
            except (json.JSONDecodeError, ValidationError) as exc2:
                raise StructuredOutputError(
                    f"structured output still invalid after one repair attempt: {exc2}"
                ) from exc2
            return repaired_text, repair_input, repair_output

    def complete(
        self,
        messages: list[dict],
        tools: list[dict] | None = None,
        schema: type[BaseModel] | None = None,
    ) -> LLMResponse:
        """`schema`, if given, is a pydantic BaseModel subclass. On return,
        `response.text` is guaranteed valid JSON matching it (after at most
        one repair attempt) — call `schema.model_validate_json(response.text)`
        yourself for the typed object; LLMResponse carries only the fields
        listed in its own definition, not a parsed copy."""
        start = time.monotonic()
        text, tool_calls, input_tokens, output_tokens = self._send(messages, tools, json_mode=schema is not None)
        _record_usage(input_tokens, output_tokens)
        total_input, total_output = input_tokens, output_tokens

        if schema is not None:
            text, extra_input, extra_output = self._ensure_structured(text, schema, messages, tools)
            total_input += extra_input
            total_output += extra_output

        latency_ms = (time.monotonic() - start) * 1000
        est_cost = _estimate_cost(self.model, total_input, total_output)

        return LLMResponse(
            text=text,
            tool_calls=tool_calls,
            input_tokens=total_input,
            output_tokens=total_output,
            latency_ms=latency_ms,
            provider=self.provider,
            model=self.model,
            est_cost=est_cost,
        )
