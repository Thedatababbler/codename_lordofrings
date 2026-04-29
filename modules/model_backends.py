"""
Unified model backends supporting both local and API inference for VLM / LLM.

Usage:
    vlm = create_vlm_backend(config["vlm"])
    result = vlm.generate(text_prompt, images=[pil_img1, pil_img2])

    llm = create_llm_backend(config["llm"])
    result = llm.generate(messages=[...], json_mode=True)
"""

from __future__ import annotations

import abc
import base64
import io
import json
import logging
import os
import re
from typing import Any, Dict, List, Optional

from PIL import Image

logger = logging.getLogger(__name__)


def _normalize_max_memory(raw: dict) -> dict:
    """YAML parses int-keyed dicts as {0: "75GiB"} but may give str keys.
    HF accelerate expects int keys for GPU indices."""
    out = {}
    for k, v in raw.items():
        try:
            out[int(k)] = v
        except (ValueError, TypeError):
            out[k] = v
    return out


# ---------------------------------------------------------------------------
# Abstract Bases
# ---------------------------------------------------------------------------

class VLMBackend(abc.ABC):
    """Vision-Language Model backend (supports text + images)."""

    @abc.abstractmethod
    def generate(
        self,
        text_prompt: str,
        images: Optional[List[Image.Image]] = None,
        max_new_tokens: int = 4096,
        temperature: float = 0.1,
    ) -> str:
        ...


class LLMBackend(abc.ABC):
    """Text-only Large Language Model backend."""

    @abc.abstractmethod
    def generate(
        self,
        messages: List[Dict[str, Any]],
        max_tokens: int = 4096,
        temperature: float = 0.2,
        json_mode: bool = False,
    ) -> str:
        ...


# ---------------------------------------------------------------------------
# Local Backends (transformers)
# ---------------------------------------------------------------------------

class LocalVLMBackend(VLMBackend):
    """Local VLM via HuggingFace transformers (Qwen2.5-VL / Qwen3-VL / generic)."""

    def __init__(self, cfg: dict):
        import torch
        from transformers import AutoProcessor

        dtype_map = {"bfloat16": torch.bfloat16, "float16": torch.float16, "float32": torch.float32}
        torch_dtype = dtype_map.get(cfg.get("torch_dtype", "bfloat16"), torch.bfloat16)

        model_name = cfg["model_name"]
        logger.info("Loading local VLM: %s", model_name)

        load_kwargs: dict = dict(
            torch_dtype=torch_dtype,
            device_map=cfg.get("device_map", "auto"),
            attn_implementation=cfg.get("attn_implementation", "flash_attention_2"),
        )
        if cfg.get("max_memory"):
            load_kwargs["max_memory"] = _normalize_max_memory(cfg["max_memory"])

        model_cls = self._resolve_model_class(model_name)
        self.model = model_cls.from_pretrained(model_name, **load_kwargs)
        self.processor = AutoProcessor.from_pretrained(model_name)
        self._default_max_tokens = cfg.get("max_new_tokens", 4096)
        self._default_temp = cfg.get("temperature", 0.1)

    @staticmethod
    def _resolve_model_class(model_name: str):
        name_lower = model_name.lower()
        if "qwen3-vl" in name_lower:
            from transformers import Qwen3VLForConditionalGeneration
            return Qwen3VLForConditionalGeneration
        elif "qwen2.5-vl" in name_lower or "qwen2-vl" in name_lower:
            from transformers import Qwen2VLForConditionalGeneration
            return Qwen2VLForConditionalGeneration
        else:
            try:
                from transformers import AutoModelForImageTextToText
                return AutoModelForImageTextToText
            except ImportError:
                from transformers import AutoModelForVision2Seq
                return AutoModelForVision2Seq

    def generate(
        self,
        text_prompt: str,
        images: Optional[List[Image.Image]] = None,
        max_new_tokens: int = 4096,
        temperature: float = 0.1,
    ) -> str:
        import torch

        content: list = [{"type": "text", "text": text_prompt}]
        if images:
            for img in images:
                content.append({"type": "image", "image": img})

        messages = [{"role": "user", "content": content}]
        text = self.processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = self.processor(
            text=[text],
            images=images or None,
            return_tensors="pt",
        ).to(self.model.device)

        with torch.no_grad():
            output_ids = self.model.generate(
                **inputs,
                max_new_tokens=max_new_tokens or self._default_max_tokens,
                temperature=temperature or self._default_temp,
                do_sample=temperature > 0,
            )
        prompt_len = inputs["input_ids"].shape[1]
        return self.processor.decode(output_ids[0][prompt_len:], skip_special_tokens=True)


class LocalLLMBackend(LLMBackend):
    """Local LLM via HuggingFace transformers."""

    def __init__(self, cfg: dict):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        dtype_map = {"bfloat16": torch.bfloat16, "float16": torch.float16, "float32": torch.float32}
        torch_dtype = dtype_map.get(cfg.get("torch_dtype", "bfloat16"), torch.bfloat16)

        model_name = cfg["model_name"]
        logger.info("Loading local LLM: %s", model_name)

        load_kwargs: dict = dict(
            torch_dtype=torch_dtype,
            device_map=cfg.get("device_map", "auto"),
            attn_implementation=cfg.get("attn_implementation", "flash_attention_2"),
        )
        if cfg.get("max_memory"):
            load_kwargs["max_memory"] = _normalize_max_memory(cfg["max_memory"])

        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForCausalLM.from_pretrained(model_name, **load_kwargs)
        self._default_max_tokens = cfg.get("max_new_tokens", 8192)
        self._default_temp = cfg.get("temperature", 0.2)

    def generate(
        self,
        messages: List[Dict[str, Any]],
        max_tokens: int = 8192,
        temperature: float = 0.2,
        json_mode: bool = False,
    ) -> str:
        import torch

        text = self.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = self.tokenizer(text, return_tensors="pt").to(self.model.device)

        with torch.no_grad():
            output_ids = self.model.generate(
                **inputs,
                max_new_tokens=max_tokens or self._default_max_tokens,
                temperature=temperature or self._default_temp,
                do_sample=temperature > 0,
            )
        prompt_len = inputs["input_ids"].shape[1]
        return self.tokenizer.decode(output_ids[0][prompt_len:], skip_special_tokens=True)


# ---------------------------------------------------------------------------
# API Backends (OpenAI-compatible)
# ---------------------------------------------------------------------------

def _pil_to_base64(img: Image.Image, fmt: str = "PNG") -> str:
    buf = io.BytesIO()
    img.save(buf, format=fmt)
    return base64.b64encode(buf.getvalue()).decode("utf-8")


class APIVLM(VLMBackend):
    """VLM via OpenAI-compatible API (supports image inputs)."""

    def __init__(self, cfg: dict):
        from openai import OpenAI

        api_key = os.environ.get(cfg.get("api_key_env", "VLM_API_KEY"), "")
        base_url = cfg.get("base_url")
        self.client = OpenAI(api_key=api_key, base_url=base_url)
        self.model = cfg["model_name"]
        self._default_max_tokens = cfg.get("max_tokens", 4096)
        self._default_temp = cfg.get("temperature", 0.1)
        logger.info("Using API VLM: %s (base_url=%s)", self.model, base_url)

    def generate(
        self,
        text_prompt: str,
        images: Optional[List[Image.Image]] = None,
        max_new_tokens: int = 4096,
        temperature: float = 0.1,
    ) -> str:
        content: list = []
        if images:
            for img in images:
                b64 = _pil_to_base64(img)
                content.append({
                    "type": "image_url",
                    "image_url": {"url": f"data:image/png;base64,{b64}"},
                })
        content.append({"type": "text", "text": text_prompt})

        resp = self.client.chat.completions.create(
            model=self.model,
            messages=[{"role": "user", "content": content}],
            max_tokens=max_new_tokens or self._default_max_tokens,
            temperature=temperature or self._default_temp,
        )
        return resp.choices[0].message.content


class APILLM(LLMBackend):
    """LLM via OpenAI-compatible API (text only)."""

    def __init__(self, cfg: dict):
        from openai import OpenAI

        api_key = os.environ.get(cfg.get("api_key_env", "LLM_API_KEY"), "")
        base_url = cfg.get("base_url")
        self.client = OpenAI(api_key=api_key, base_url=base_url)
        self.model = cfg["model_name"]
        self._default_max_tokens = cfg.get("max_tokens", 4096)
        self._default_temp = cfg.get("temperature", 0.2)
        logger.info("Using API LLM: %s (base_url=%s)", self.model, base_url)

    def generate(
        self,
        messages: List[Dict[str, Any]],
        max_tokens: int = 4096,
        temperature: float = 0.2,
        json_mode: bool = False,
    ) -> str:
        kwargs: dict = dict(
            model=self.model,
            messages=messages,
            max_tokens=max_tokens or self._default_max_tokens,
            temperature=temperature or self._default_temp,
        )
        if json_mode:
            kwargs["response_format"] = {"type": "json_object"}

        resp = self.client.chat.completions.create(**kwargs)
        return resp.choices[0].message.content


# ---------------------------------------------------------------------------
# Factory helpers
# ---------------------------------------------------------------------------

def create_vlm_backend(vlm_cfg: dict) -> VLMBackend:
    mode = vlm_cfg.get("mode", "local")
    if mode == "local":
        return LocalVLMBackend(vlm_cfg["local"])
    elif mode == "api":
        return APIVLM(vlm_cfg["api"])
    else:
        raise ValueError(f"Unknown VLM mode: {mode}")


def create_llm_backend(llm_cfg: dict) -> LLMBackend:
    mode = llm_cfg.get("mode", "api")
    if mode == "local":
        return LocalLLMBackend(llm_cfg["local"])
    elif mode == "api":
        return APILLM(llm_cfg["api"])
    else:
        raise ValueError(f"Unknown LLM mode: {mode}")


# ---------------------------------------------------------------------------
# JSON extraction utility
# ---------------------------------------------------------------------------

_REDACTED_OPEN = "<think>"
_REDACTED_CLOSE = "</think>"


def _strip_redacted_thinking_all(raw: str) -> str:
    """Remove Qwen3 redacted_thinking blocks; handle unclosed openings (no closing tag / truncated)."""
    # Well-formed blocks (possibly repeated)
    raw = re.sub(
        re.escape(_REDACTED_OPEN) + r".*?" + re.escape(_REDACTED_CLOSE),
        "",
        raw,
        flags=re.DOTALL,
    )
    # Remaining unclosed: drop from opening tag to first JSON brace, or strip entirely
    while _REDACTED_OPEN in raw:
        i = raw.find(_REDACTED_OPEN)
        j = raw.find(_REDACTED_CLOSE, i + len(_REDACTED_OPEN))
        if j != -1:
            raw = raw[:i] + raw[j + len(_REDACTED_CLOSE) :]
            continue
        tail = raw[i + len(_REDACTED_OPEN) :]
        brace = tail.find("{")
        raw = raw[:i] + tail[brace:] if brace != -1 else raw[:i]
        break
    return raw.strip()


def _try_parse_json_in_code_fences(raw: str) -> dict | None:
    """Parse JSON inside ``` / ```json fences (handles large nested objects, unclosed fences)."""
    pos = 0
    while pos < len(raw):
        m = re.search(r"```(?:json)?\s*", raw[pos:], re.IGNORECASE)
        if not m:
            break
        start = pos + m.end()
        fence_close = raw.find("```", start)
        body = raw[start:] if fence_close == -1 else raw[start:fence_close]
        body = body.strip()
        if body.startswith("{"):
            blob = _extract_outermost_braces(body) or body
            for cand in filter(None, (blob, _repair_truncated(blob))):
                obj = _try_parse(cand)
                if obj is not None:
                    return obj
        if fence_close == -1:
            break
        pos = fence_close + 3
    return None


def _recover_next_scene_graph_value(raw: str) -> dict | None:
    """If the root object is broken but next_scene_graph subtree is parseable, return a minimal root dict."""
    for marker in ('"next_scene_graph"', "'next_scene_graph'"):
        idx = raw.find(marker)
        if idx == -1:
            continue
        sub = raw[idx:]
        colon = sub.find(":")
        if colon == -1:
            continue
        rest = sub[colon + 1 :].lstrip()
        if not rest.startswith("{"):
            continue
        blob = _extract_outermost_braces(rest)
        if not blob:
            blob = rest[rest.find("{") :]
        for cand in filter(None, (blob, _repair_truncated(blob))):
            inner = _try_parse(cand)
            if inner is None:
                continue
            nodes = inner.get("nodes")
            if isinstance(nodes, list) and len(nodes) > 0:
                return {"next_scene_graph": inner, "reasoning": {}}
    return None


def _salvage_outer_json_with_repair(raw: str) -> dict | None:
    """Last resort: outermost brace blob + aggressive truncation repair."""
    json_str = _extract_outermost_braces(raw)
    if not json_str:
        return None
    for cand in filter(None, (json_str, _repair_truncated(json_str))):
        obj = _try_parse(cand)
        if obj is not None:
            return obj
    return None


def extract_json(text: str) -> dict:
    """Best-effort extraction of a JSON object from LLM output.

    Handles common LLM quirks: code fences, trailing commas, single quotes,
    truncated output, markdown artefacts, and thinking blocks.
    """
    if not text or not text.strip():
        logger.warning("extract_json: empty input")
        return {}

    raw = _strip_redacted_thinking_all(text.strip())

    # ── Attempt 1: code-fenced JSON (full fence body, not non-greedy inner brace) ──
    result = _try_parse_json_in_code_fences(raw)
    if result is not None:
        return result

    # ── Attempt 2: raw JSON parse of full text ──
    result = _try_parse(raw)
    if result is not None:
        return result

    # ── Attempt 3: outermost { ... } with brace matching ──
    json_str = _extract_outermost_braces(raw)
    if json_str:
        result = _try_parse(json_str)
        if result is not None:
            return result

    # ── Attempt 4: greedy regex fallback (last resort before repair-only paths) ──
    brace_match = re.search(r"\{.*\}", raw, re.DOTALL)
    if brace_match:
        result = _try_parse(brace_match.group())
        if result is not None:
            return result

    # ── Attempt 5: truncated outer JSON — close open braces/brackets/strings ──
    if json_str:
        repaired = _repair_truncated(json_str)
        if repaired:
            result = _try_parse(repaired)
            if result is not None:
                logger.info("extract_json: recovered truncated JSON (outer)")
                return result

    # ── Attempt 6: salvage next_scene_graph subtree only ──
    result = _recover_next_scene_graph_value(raw)
    if result is not None:
        logger.info("extract_json: recovered via next_scene_graph subtree")
        return result

    # ── Attempt 7: outer blob + repair (covers some unbalanced cases missed above) ──
    result = _salvage_outer_json_with_repair(raw)
    if result is not None:
        logger.info("extract_json: recovered via outer brace repair")
        return result

    logger.warning(
        "extract_json: all attempts failed. First 300 chars: %s",
        raw[:300].replace("\n", "\\n"),
    )
    return {}


def _try_parse(s: str) -> dict | None:
    """Try json.loads with progressive cleanup."""
    # Direct parse
    try:
        obj = json.loads(s)
        if isinstance(obj, dict):
            return obj
    except (json.JSONDecodeError, ValueError):
        pass

    # Cleanup: trailing commas before } or ]
    cleaned = re.sub(r",\s*([}\]])", r"\1", s)
    # Cleanup: single quotes → double quotes (simple cases)
    if "'" in cleaned and '"' not in cleaned:
        cleaned = cleaned.replace("'", '"')
    # Cleanup: remove inline comments //...
    cleaned = re.sub(r"//[^\n]*", "", cleaned)
    # Cleanup: remove {copy from input} placeholder
    cleaned = re.sub(r"\{copy from input\}", '{}', cleaned)

    try:
        obj = json.loads(cleaned)
        if isinstance(obj, dict):
            return obj
    except (json.JSONDecodeError, ValueError):
        pass

    return None


def _extract_outermost_braces(text: str) -> str | None:
    """Find the outermost balanced { ... } block via brace counting."""
    start = text.find("{")
    if start == -1:
        return None
    depth = 0
    in_str = False
    escape = False
    for i in range(start, len(text)):
        c = text[i]
        if escape:
            escape = False
            continue
        if c == "\\":
            escape = True
            continue
        if c == '"':
            in_str = not in_str
            continue
        if in_str:
            continue
        if c == "{":
            depth += 1
        elif c == "}":
            depth -= 1
            if depth == 0:
                return text[start:i + 1]
    # Unbalanced — return from start to end (will be repaired later)
    return text[start:]


def _repair_truncated(s: str) -> str | None:
    """Attempt to close a truncated JSON string by appending missing } and ]."""
    open_braces = 0
    open_brackets = 0
    in_str = False
    escape = False
    for c in s:
        if escape:
            escape = False
            continue
        if c == "\\":
            escape = True
            continue
        if c == '"':
            in_str = not in_str
            continue
        if in_str:
            continue
        if c == "{":
            open_braces += 1
        elif c == "}":
            open_braces -= 1
        elif c == "[":
            open_brackets += 1
        elif c == "]":
            open_brackets -= 1

    if open_braces <= 0 and open_brackets <= 0:
        return None

    # Strip trailing comma/whitespace
    repaired = s.rstrip().rstrip(",").rstrip()

    # If we're inside a string, close it
    in_str_check = False
    esc = False
    for c in repaired:
        if esc:
            esc = False
            continue
        if c == "\\":
            esc = True
            continue
        if c == '"':
            in_str_check = not in_str_check
    if in_str_check:
        repaired += '"'

    repaired += "]" * max(0, open_brackets)
    repaired += "}" * max(0, open_braces)
    return repaired
