"""LLM clients. The agent talks to any of them through the same `chat()` method.

Conversation history uses a simple, provider-neutral format:
    {"role": "user", "content": "..."}
    {"role": "assistant", "text": "...", "tool_calls": [ToolCall...], "raw": <provider object>}
    {"role": "tool", "results": [{"id": ..., "name": ..., "output": {...}}]}
"""

from __future__ import annotations

import json
import re
import time
from typing import Protocol

from .models import LLMResponse, ToolCall


class LLMClient(Protocol):
    name: str

    def chat(self, system: str, messages: list[dict], tools: list[dict]) -> LLMResponse: ...


# ---------------------------------------------------------------------------
# 1) MockLLM — offline, rule-based baseline. No API key needed.
# ---------------------------------------------------------------------------
class MockLLM:
    """Follows the same tool-calling protocol as a real LLM, using fixed rules.

    Useful for tests, for demos without internet, and as a *baseline*: it cannot
    read meaning in the customer's description (e.g. "I had a few drinks"),
    which is exactly where the real LLM adds value. The eval report shows this.
    """

    name = "mock"

    def chat(self, system: str, messages: list[dict], tools: list[dict]) -> LLMResponse:
        claim = self._claim_from(messages)
        results: dict[str, dict] = {}
        for msg in messages:
            if msg["role"] == "tool":
                for r in msg["results"]:
                    results[r["name"]] = r["output"]

        if "lookup_policy" not in results:
            return LLMResponse(text="Checking the policy and running fraud checks.", tool_calls=[
                ToolCall("lookup_policy", {"policy_id": claim["policy_id"]}),
                ToolCall("check_fraud_signals", {"claim_id": claim["claim_id"]}),
            ])

        policy = results["lookup_policy"]
        if policy.get("found") and "search_policy_docs" not in results:
            query = claim["claim_type"].replace("_", " ") + " cover period of insurance"
            return LLMResponse(text="Reading the policy wording and calculating payout.", tool_calls=[
                ToolCall("search_policy_docs", {"query": query, "product": policy["product"]}),
                ToolCall("calculate_payout", {"claim_id": claim["claim_id"]}),
            ])

        return LLMResponse(tool_calls=[ToolCall("submit_decision", self._decide(policy, results))])

    @staticmethod
    def _claim_from(messages: list[dict]) -> dict:
        first = next(m for m in messages if m["role"] == "user")
        match = re.search(r"<claim_data>(.*?)</claim_data>", first["content"], re.DOTALL)
        return json.loads(match.group(1))

    @staticmethod
    def _decide(policy: dict, results: dict) -> dict:
        flags = results.get("check_fraud_signals", {}).get("flags", [])
        eligibility = [f for f in flags if f["category"] == "eligibility"]
        retrieved = [r["clause_id"] for r in results.get("search_policy_docs", {}).get("results", [])]
        calc = results.get("calculate_payout", {})

        if not policy.get("found") or eligibility:
            period_clause = f"{policy.get('product', '').upper()}-2.1"
            return {"decision": "REJECT", "payout": 0, "confidence": 0.95,
                    "reasons": [f["detail"] for f in eligibility] or ["Policy not found"],
                    "cited_clause_ids": [period_clause] if period_clause in retrieved else []}

        cite = [calc["clause_id"]] if calc.get("clause_id") in retrieved else retrieved[:1]
        if not calc.get("covered") or calc.get("payout", 0) == 0:
            return {"decision": "REJECT", "payout": 0, "confidence": 0.9,
                    "reasons": [calc.get("explanation", "Not payable")], "cited_clause_ids": cite}
        return {"decision": "APPROVE", "payout": calc["payout"], "confidence": 0.9,
                "reasons": [calc["explanation"]], "cited_clause_ids": cite}


# ---------------------------------------------------------------------------
# 2) GeminiLLM — Google Gemini API (free tier) with function calling
# ---------------------------------------------------------------------------
def _to_gemini_schema(schema: dict) -> dict:
    """Gemini's Schema type wants upper-case type names (OBJECT, STRING, ...)."""
    out = {}
    for key, value in schema.items():
        if key == "type":
            out[key] = value.upper()
        elif key == "properties":
            out[key] = {k: _to_gemini_schema(v) for k, v in value.items()}
        elif key == "items":
            out[key] = _to_gemini_schema(value)
        else:
            out[key] = value
    return out


class GeminiLLM:
    name = "gemini"

    def __init__(self, api_key: str, model: str, max_retries: int = 4):
        if not api_key:
            raise ValueError("GEMINI_API_KEY is missing. Put it in the .env file (see README).")
        from google import genai            # imported here so mock mode works without the package
        from google.genai import types
        self._types = types
        self.client = genai.Client(api_key=api_key)
        self.model = model
        self.max_retries = max_retries

    def _to_contents(self, messages: list[dict]) -> list:
        types = self._types
        contents = []
        for msg in messages:
            if msg["role"] == "user":
                contents.append(types.Content(role="user", parts=[types.Part(text=msg["content"])]))
            elif msg["role"] == "assistant":
                # Send the model's own message back unchanged. This keeps Gemini's
                # "thought signatures", which newer models require for tool calling.
                if msg.get("raw") is not None:
                    contents.append(msg["raw"])
                else:
                    contents.append(types.Content(role="model", parts=[types.Part(text=msg.get("text") or "...")]))
            elif msg["role"] == "tool":
                parts = [
                    types.Part(function_response=types.FunctionResponse(
                        id=r.get("id"), name=r["name"], response={"output": r["output"]}))
                    for r in msg["results"]
                ]
                contents.append(types.Content(role="user", parts=parts))
        return contents

    def chat(self, system: str, messages: list[dict], tools: list[dict]) -> LLMResponse:
        types = self._types
        declarations = [
            types.FunctionDeclaration(name=t["name"], description=t["description"],
                                      parameters=_to_gemini_schema(t["parameters"]))
            for t in tools
        ]
        config = types.GenerateContentConfig(
            system_instruction=system,
            tools=[types.Tool(function_declarations=declarations)],
            # We run the tools ourselves (so we can log and check them), so turn off auto-calling.
            automatic_function_calling=types.AutomaticFunctionCallingConfig(disable=True),
            temperature=0.0,
        )
        response = self._call_with_retry(self._to_contents(messages), config)

        if not response.candidates or response.candidates[0].content is None:
            return LLMResponse(text="(model returned an empty response)")
        content = response.candidates[0].content
        calls, texts = [], []
        for part in content.parts or []:
            if part.function_call:
                fc = part.function_call
                calls.append(ToolCall(name=fc.name, args=dict(fc.args or {}), id=fc.id))
            elif part.text and not getattr(part, "thought", False):
                texts.append(part.text)
        return LLMResponse(text="\n".join(texts), tool_calls=calls, raw=content)

    def _call_with_retry(self, contents, config):
        """Free tier has per-minute limits; wait and retry on 429/503 errors."""
        delay = 10
        for attempt in range(self.max_retries + 1):
            try:
                return self.client.models.generate_content(model=self.model, contents=contents, config=config)
            except Exception as exc:          # SDK raises google.genai.errors.APIError
                code = getattr(exc, "code", None)
                if code in (429, 500, 503) and attempt < self.max_retries:
                    print(f"  [gemini] error {code}, retrying in {delay}s ...")
                    time.sleep(delay)
                    delay *= 2
                    continue
                raise


def make_llm(provider: str | None = None) -> LLMClient:
    from . import config
    provider = (provider or config.LLM_PROVIDER).lower()
    if provider == "mock":
        return MockLLM()
    if provider == "gemini":
        return GeminiLLM(config.GEMINI_API_KEY, config.GEMINI_MODEL)
    raise ValueError(f"Unknown LLM provider '{provider}'. Use 'mock' or 'gemini'.")
