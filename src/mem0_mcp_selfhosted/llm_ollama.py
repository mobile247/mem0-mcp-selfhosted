"""Custom Ollama LLM provider with tool-calling and defense-in-depth.

Restores tool-call support removed in mem0ai PR #3241 and adds six
defensive layers to prevent silent data loss when Ollama returns empty
or malformed JSON (caused by the documented <think> + format:"json"
incompatibility — Ollama issues #10538, #10929, #10976).

Defense layers (applied in order):
  1. /no_think injection + think=false API flag — suppresses thinking tokens
     (qwen3.5 and newer ignore /no_think alone)
  2. temperature=0, repeat_penalty=1.0 — deterministic structured output
  3. keep_alive — prevents model unload between sequential graph pipeline calls
  4. Think-tag stripping — removes leaked <think> blocks from response content
  5. extract_json() — strips code fences / text prefixes from JSON responses
  6. Single retry — retries once on empty or invalid JSON
  7. Update-step fallback — if mem0's memory-update step still returns
     unusable JSON, the facts it was given are stored as ADD events
     instead of being silently dropped (see patch_update_step_capture)
"""

from __future__ import annotations

import json
import logging
import re
import threading
from typing import Dict, List

from mem0_mcp_selfhosted.env import env

from mem0.llms.ollama import OllamaLLM

logger = logging.getLogger(__name__)

# Per-thread record of the last prompt mem0 built for its memory-update step.
# mem0 builds the prompt and calls the LLM in the same worker thread.
_update_step = threading.local()


def patch_update_step_capture() -> None:
    """Record the facts mem0ai sends to its memory-update step.

    After extracting facts, mem0 asks the LLM to return every related existing
    memory plus the new facts as JSON with ADD/UPDATE/DELETE/NONE events. Local
    models can fail to escape a double quote while copying an old memory back;
    with ``format: "json"`` Ollama then only allows whitespace until
    ``num_predict`` runs out. mem0 catches the JSON error and stores nothing,
    so ``add_memory`` returns ``[]`` even for brand-new facts.

    Capturing the facts lets ``OllamaToolLLM`` fall back to adding them as new
    memories. Must be called before ``Memory.from_config()``.
    """
    try:
        import mem0.memory.main as mem0_main
    except ImportError:
        logger.debug("mem0.memory.main not available — skipping update-step capture")
        return

    original = getattr(mem0_main, "get_update_memory_messages", None)
    if original is None:
        logger.debug("get_update_memory_messages not found — skipping update-step capture")
        return
    if getattr(original, "_mem0_mcp_capture", False):
        return  # already patched

    def capturing(retrieved_old_memory_dict, response_content, custom_update_memory_prompt=None):
        # The model must copy old memories back inside JSON strings, and an
        # unescaped double quote is the usual way it breaks. mem0 ignores the
        # copied text for NONE/DELETE; for UPDATE only the quote style changes.
        old_memories = [
            {**m, "text": m["text"].replace('"', "'")}
            if isinstance(m, dict) and isinstance(m.get("text"), str)
            else m
            for m in (retrieved_old_memory_dict or [])
        ]
        prompt = original(old_memories, response_content, custom_update_memory_prompt)
        _update_step.prompt = prompt
        _update_step.facts = [str(f) for f in (response_content or []) if str(f).strip()]
        return prompt

    capturing._mem0_mcp_capture = True
    mem0_main.get_update_memory_messages = capturing
    logger.info("Patched mem0 get_update_memory_messages for update-step fallback")


def _take_update_step_facts(messages: List[Dict[str, str]]) -> List[str] | None:
    """Return (and clear) captured facts if ``messages`` is mem0's update-step call."""
    prompt = getattr(_update_step, "prompt", None)
    if prompt is None or len(messages) != 1 or messages[0].get("content") != prompt:
        return None
    facts = getattr(_update_step, "facts", None)
    _update_step.prompt = None
    _update_step.facts = None
    return facts or None


def _get(response, key: str):
    """Read a field from an Ollama response (dict or SDK object)."""
    if isinstance(response, dict):
        return response.get(key)
    return getattr(response, key, None)


def _facts_as_add_events(facts: List[str]) -> str:
    return json.dumps(
        {"memory": [{"id": str(i), "text": f, "event": "ADD"} for i, f in enumerate(facts)]}
    )


def extract_json(text: str) -> str:
    """Extract JSON from potentially wrapped text.

    Handles code-fenced JSON, text-prefixed JSON, and clean JSON.
    Identical to llm_anthropic.py's version — kept as a peer copy to
    avoid cross-module coupling between providers.
    """
    text = text.strip()
    if not text:
        return text

    # Try code-fenced JSON (closed fence)
    match = re.search(r"```(?:json)?\s*([\s\S]*?)\s*```", text)
    if match:
        return match.group(1)

    # Try unclosed code fence
    match = re.search(r"```(?:json)?\s*([\s\S]*)", text)
    if match:
        return match.group(1).strip()

    # Try text-prefixed JSON
    if text[0] not in ("{", "["):
        obj_idx = text.find("{")
        arr_idx = text.find("[")
        candidates = [i for i in (obj_idx, arr_idx) if i >= 0]
        if candidates:
            return text[min(candidates):]

    return text


def _strip_think_tags(text: str) -> str:
    """Remove <think>...</think> blocks and unclosed <think> tags."""
    # Strip closed think blocks
    text = re.sub(r"<think>[\s\S]*?</think>", "", text)
    # Strip unclosed think tag (everything from <think> to end)
    text = re.sub(r"<think>[\s\S]*$", "", text)
    return text.strip()


class OllamaToolLLM(OllamaLLM):
    """Ollama LLM with tool-calling support and defense-in-depth layers."""

    def _parse_response(self, response, tools):
        """Parse response with think-tag stripping and tool_calls extraction.

        Handles both modern Ollama SDK ToolCall objects and legacy dict format.
        Think tags are stripped from content for ALL response types.
        """
        # Extract content from response (handles both dict and object)
        if isinstance(response, dict):
            content = response["message"]["content"]
        else:
            content = response.message.content

        # Layer 4: Strip think tags from content (applies to all responses)
        if content:
            content = _strip_think_tags(content)

        if tools:
            processed_response: Dict = {
                "content": content,
                "tool_calls": [],
            }

            # Extract tool_calls from response
            tool_calls_data = None
            if isinstance(response, dict):
                tool_calls_data = response.get("message", {}).get("tool_calls")
            elif hasattr(response, "message") and hasattr(response.message, "tool_calls"):
                tool_calls_data = response.message.tool_calls

            if tool_calls_data:
                for tc in tool_calls_data:
                    if isinstance(tc, dict):
                        processed_response["tool_calls"].append({
                            "name": tc["function"]["name"],
                            "arguments": tc["function"]["arguments"],
                        })
                    else:
                        processed_response["tool_calls"].append({
                            "name": tc.function.name,
                            "arguments": tc.function.arguments,
                        })

            return processed_response
        else:
            return content

    def _is_json_valid(self, text: str) -> bool:
        """Check if text is non-empty, parseable JSON, and not just {}."""
        if not text or not text.strip():
            return False
        try:
            parsed = json.loads(text)
            if parsed == {}:
                return False
            return True
        except (json.JSONDecodeError, ValueError):
            return False

    def generate_response(
        self,
        messages: List[Dict[str, str]],
        response_format=None,
        tools: List[Dict] | None = None,
        tool_choice: str = "auto",  # Accepted for API compat; Ollama has no equivalent
        **kwargs,
    ):
        """Generate a response with defense-in-depth layers.

        Layers applied:
          1. /no_think injection (before API call)
          2. temperature=0, repeat_penalty=1.0 for structured requests (in options)
          3. keep_alive parameter (in API call)
          4. Think-tag stripping (in _parse_response)
          5. extract_json() (after _parse_response, JSON-mode only)
          6. Single retry on empty/invalid JSON (wraps the pipeline)
          7. Update-step fallback: facts stored as ADD instead of dropped
        """
        # Must run before messages are copied and modified below
        update_step_facts = _take_update_step_facts(messages)

        # Copy messages to avoid mutating the caller's list
        messages = [dict(m) for m in messages]

        is_json = bool(
            response_format and response_format.get("type") == "json_object"
        )
        has_tools = bool(tools)

        # Layer 1: /no_think injection
        think_enabled = env("MEM0_OLLAMA_THINK").lower() in (
            "true", "1", "yes",
        )
        if not think_enabled:
            # Find last user message and inject /no_think
            for msg in reversed(messages):
                if msg.get("role") == "user":
                    content = msg.get("content", "")
                    if not re.search(r"/(no_)?think\b", content):
                        msg["content"] = content + " /no_think"
                    break

        params = {
            "model": self.config.model,
            "messages": messages,
        }
        # Newer thinking models (e.g. qwen3.5) ignore the /no_think text switch and
        # can spend the whole num_predict budget thinking, leaving content empty.
        # Ollama's API-level flag is honoured; non-thinking models accept False too.
        if not think_enabled:
            params["think"] = False

        # Handle JSON response format
        if is_json:
            params["format"] = "json"
            if messages and messages[-1]["role"] == "user":
                messages[-1]["content"] += "\n\nPlease respond with valid JSON only."
            else:
                messages.append({"role": "user", "content": "Please respond with valid JSON only."})

        # Layer 2: Deterministic options for structured requests
        options = {
            "num_predict": self.config.max_tokens,
            "top_p": self.config.top_p,
        }
        if is_json or has_tools:
            options["temperature"] = 0
            options["repeat_penalty"] = 1.0
        else:
            options["temperature"] = self.config.temperature
        params["options"] = options

        # Layer 3: keep_alive
        keep_alive: str | int = env("MEM0_OLLAMA_KEEP_ALIVE", "30m")
        # Env vars are strings, but Ollama's duration parser rejects unitless
        # strings ("-1", "300": "missing unit in duration"). Bare numbers are
        # seconds (-1 = keep loaded forever) and must be sent as ints.
        try:
            keep_alive = int(keep_alive)
        except ValueError:
            pass
        params["keep_alive"] = keep_alive

        # Pass tools to Ollama (restored from upstream PR #3241)
        if has_tools:
            params["tools"] = tools

        # Execute API call
        response = self.client.chat(**params)
        result = self._parse_response(response, tools)

        # Layer 5: extract_json() for JSON-mode (not tool-calling)
        if is_json and not has_tools and isinstance(result, str):
            result = extract_json(result)

        # Layer 7: mem0 update step returned unusable JSON. Retrying is pointless
        # (temperature 0 reproduces the same output), so store the facts as new
        # memories rather than let mem0 drop them. Worst case is a duplicate.
        if (
            update_step_facts
            and is_json
            and not has_tools
            and isinstance(result, str)
            and not self._is_json_valid(result)
        ):
            logger.warning(
                "Ollama returned invalid JSON for mem0's update step "
                "(done_reason=%s); adding %d extracted fact(s) as new memories",
                _get(response, "done_reason"),
                len(update_step_facts),
            )
            return _facts_as_add_events(update_step_facts)

        # Layer 6: Single retry for JSON-mode (not tool-calling)
        if is_json and not has_tools and isinstance(result, str):
            if not self._is_json_valid(result):
                logger.warning("Empty or invalid JSON from Ollama, retrying once")
                response = self.client.chat(**params)
                result = self._parse_response(response, tools)
                if isinstance(result, str):
                    result = extract_json(result)
                if isinstance(result, str) and not self._is_json_valid(result):
                    logger.error(
                        "Retry also returned empty/invalid JSON — returning as-is"
                    )

        return result
