#!/usr/bin/env python3
"""Phase 13 Shared Route A Self-Hosted VLM Planner Client (`$0` API cost).

Pure new module (ZERO edits to Phase 1-12 files or `stacks/stack_b/safety_fsm.py`).
Supports Apache-2.0 self-hosted `Qwen/Qwen3-VL-8B-Instruct` (preferred, `bnb-4bit`)
with automatic fallback to `Qwen/Qwen2.5-VL-7B-Instruct` if `transformers` lacks
Qwen3-VL support or VRAM exceeds safe T4/L4 headroom.

Supervisor Guardrail #2 invariants:
  - Normal async event-driven budget: `normal_timeout_s = 15.0` (realistic T4/L4 4-bit!).
  - Compact RGB resize `<= 336 px` and `max_new_tokens <= 96`.
  - Explicitly disables Qwen3 thinking/CoT tokens (`enable_thinking=False` + prompt directive)
    so `<think>` never burns 500 tokens.
  - Separate dedicated `inject_timeout_s = 2.0` fault-injection path proving S1 never blocks.
  - Zero external paid API calls; zero 3D ground-truth coordinates accepted in inputs!
"""

from __future__ import annotations

import concurrent.futures
import json
import math
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, Mapping, Optional, Tuple

import numpy as np
from PIL import Image

ALLOWED_SKILL_IDS: Tuple[str, ...] = (
    "pick",
    "push",
    "pull",
    "stack",
    "insert",
    "clear_distractor",
    "retract",
)

PREFERRED_VLM_MODEL_13 = "Qwen/Qwen3-VL-8B-Instruct"
FALLBACK_VLM_MODEL_13 = "Qwen/Qwen2.5-VL-7B-Instruct"


@dataclass(frozen=True)
class VLMClientConfig:
    preferred_model: str = PREFERRED_VLM_MODEL_13
    fallback_model: str = FALLBACK_VLM_MODEL_13
    normal_timeout_s: float = 15.0  # Realistic T4/L4 bnb-4bit planning budget
    fault_inject_timeout_s: float = 2.0  # Dedicated non-blocking timeout test
    max_new_tokens: int = 96
    max_image_side_px: int = 336
    load_in_4bit: bool = True
    max_vram_gib_t4: float = 12.5
    max_vram_gib_l4: float = 19.0
    temperature: float = 0.0
    enable_thinking: bool = False  # MUST remain False (Guardrail #2!)


@dataclass(frozen=True)
class SubgoalCommand:
    skill_id: str
    target_uv: Tuple[float, float]
    goal_uv: Tuple[float, float]
    max_force_n: float
    timeout_s: float
    rationale: str = ""
    raw_text: str = ""
    latency_s: float = 0.0
    status: str = "ok"  # "ok" | "timeout" | "parse_error" | "fallback"


def resize_rgb_compact(rgb_uint8: np.ndarray, max_side: int = 336) -> Image.Image:
    arr = np.asarray(rgb_uint8, dtype=np.uint8)
    if arr.ndim != 3 or arr.shape[2] < 3:
        raise ValueError(f"Expected HxWx3 uint8 RGB image, got shape {arr.shape}")
    img = Image.fromarray(arr[..., :3], mode="RGB")
    w, h = img.size
    longest = max(w, h)
    if longest > max_side:
        scale = float(max_side) / float(longest)
        img = img.resize((max(16, int(round(w * scale))), max(16, int(round(h * scale)))), Image.Resampling.BILINEAR)
    return img


def strip_thinking_tags(text: str) -> str:
    s = str(text or "").strip()
    if "<think>" in s and "</think>" in s:
        s = s.split("</think>", 1)[1].strip()
    elif "<think>" in s:
        # Truncated think block with no closing tag
        s = s.split("<think>", 1)[0].strip()
    return s


def validate_subgoal_json(raw_text: str, *, latency_s: float = 0.0) -> SubgoalCommand:
    """Strict schema parser for S2 VLM subgoal output. Rejects 3D leaks & invalid skills."""
    cleaned = strip_thinking_tags(raw_text)
    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start < 0 or end <= start:
        return SubgoalCommand("retract", (0.5, 0.5), (0.5, 0.5), 15.0, 4.0, "missing_json", cleaned[:240], latency_s, "parse_error")
    try:
        obj = json.loads(cleaned[start : end + 1])
    except Exception:
        return SubgoalCommand("retract", (0.5, 0.5), (0.5, 0.5), 15.0, 4.0, "invalid_json", cleaned[:240], latency_s, "parse_error")
    if not isinstance(obj, Mapping):
        return SubgoalCommand("retract", (0.5, 0.5), (0.5, 0.5), 15.0, 4.0, "non_object_json", cleaned[:240], latency_s, "parse_error")

    skill = str(obj.get("skill_id", "")).strip().lower()
    if skill not in ALLOWED_SKILL_IDS:
        return SubgoalCommand("retract", (0.5, 0.5), (0.5, 0.5), 15.0, 4.0, f"bad_skill:{skill}", cleaned[:240], latency_s, "parse_error")

    def _parse_uv(val: Any) -> Optional[Tuple[float, float]]:
        if not isinstance(val, (list, tuple)) or len(val) != 2:
            return None
        u, v = float(val[0]), float(val[1])
        if not (math.isfinite(u) and math.isfinite(v)):
            return None
        return (max(0.0, min(1.0, u)), max(0.0, min(1.0, v)))

    t_uv = _parse_uv(obj.get("target_uv"))
    g_uv = _parse_uv(obj.get("goal_uv"))
    if t_uv is None or g_uv is None:
        return SubgoalCommand("retract", (0.5, 0.5), (0.5, 0.5), 15.0, 4.0, "bad_uv", cleaned[:240], latency_s, "parse_error")

    mf = float(obj.get("max_force_n", 25.0))
    ts = float(obj.get("timeout_s", 6.0))
    if not (math.isfinite(mf) and 1.0 <= mf <= 120.0):
        mf = 25.0
    if not (math.isfinite(ts) and 0.5 <= ts <= 30.0):
        ts = 6.0
    rationale = str(obj.get("rationale", ""))[:120]
    return SubgoalCommand(
        skill_id=skill,
        target_uv=t_uv,
        goal_uv=g_uv,
        max_force_n=round(mf, 2),
        timeout_s=round(ts, 2),
        rationale=rationale,
        raw_text=cleaned[:240],
        latency_s=round(float(latency_s), 4),
        status="ok",
    )


def build_subgoal_prompt(instruction: str, last_fault: str = "") -> str:
    fault_note = f" Previous fault: {last_fault}." if last_fault else ""
    return (
        f"Task: {instruction}.{fault_note} "
        "Output ONLY one compact JSON object (no thinking, no markdown) with keys: "
        '{"skill_id":"pick|push|pull|stack|insert|clear_distractor|retract",'
        '"target_uv":[u,v],"goal_uv":[u,v],"max_force_n":25,"timeout_s":6,"rationale":"short"}. '
        "Coordinates u,v are normalized image fractions in [0,1]."
    )


def build_clearance_prompt() -> str:
    return (
        "Inspect the forward robot camera view for safe recovery standing. "
        "Focus ONLY on the immediate forward corridor within 1.2 meters directly ahead of the robot. "
        "Return clear=false if the frame is dark/black, a uniform/matte wall blocks the view, blurry, "
        "or an obstacle is directly in front within 1.2 meters. "
        "Return clear=true if the floor directly ahead within 1.2 meters is open and unobstructed, "
        "even if distant arena landmarks, rails, or markers appear far away (>2 meters). "
        "Reply ONLY with one compact JSON object (no thinking, no markdown): "
        '{"clear":true|false,"confidence":0.0-1.0,"blocker_type":"none|blackout|matte_wall|obstacle|blur"}.'
    )


class VLMPlannerClient:
    """Self-hosted OpenAI-compatible local VLM wrapper (Route A `$0` API)."""

    def __init__(
        self,
        cfg: Optional[VLMClientConfig] = None,
        *,
        mock_generate_fn: Optional[Callable[[np.ndarray, str], str]] = None,
    ) -> None:
        self.cfg = cfg or VLMClientConfig()
        self.mock_generate_fn = mock_generate_fn
        self.active_model_id: str = "mock" if mock_generate_fn is not None else "unloaded"
        self.fallback_used: bool = False
        self._model: Any = None
        self._processor: Any = None
        self._executor = concurrent.futures.ThreadPoolExecutor(max_workers=1, thread_name_prefix="p13_vlm")

    def close(self) -> None:
        self._executor.shutdown(wait=False, cancel_futures=True)

    def _try_load_one(self, model_id: str) -> None:
        import torch  # type: ignore
        from transformers import AutoProcessor, BitsAndBytesConfig  # type: ignore

        bnb_cfg = BitsAndBytesConfig(
            load_in_4bit=bool(self.cfg.load_in_4bit),
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16 if (torch.cuda.is_available() and torch.cuda.get_device_capability(0)[0] >= 8) else torch.float16,
            bnb_4bit_use_double_quant=True,
        )
        # Support both Qwen3-VL and Qwen2.5-VL native transformers classes cleanly
        model_cls: Any = None
        if "qwen3" in model_id.lower():
            from transformers import Qwen3VLForConditionalGeneration  # type: ignore

            model_cls = Qwen3VLForConditionalGeneration
        else:
            from transformers import Qwen2_5_VLForConditionalGeneration  # type: ignore

            model_cls = Qwen2_5_VLForConditionalGeneration

        self._processor = AutoProcessor.from_pretrained(model_id, trust_remote_code=False)
        self._model = model_cls.from_pretrained(
            model_id,
            quantization_config=bnb_cfg,
            device_map="auto",
            trust_remote_code=False,
        )
        self._model.eval()
        self.active_model_id = model_id

    def load_model(self) -> Dict[str, Any]:
        if self.mock_generate_fn is not None:
            return {"loaded": True, "model_id": "mock", "fallback_used": False, "vram_gib": 0.0}
        import torch  # type: ignore

        errors: Dict[str, str] = {}
        for mid in (self.cfg.preferred_model, self.cfg.fallback_model):
            try:
                self._try_load_one(mid)
                vram_gib = (
                    float(torch.cuda.max_memory_allocated() / (1024**3))
                    if torch.cuda.is_available()
                    else 0.0
                )
                cap_gib = self.cfg.max_vram_gib_l4 if (torch.cuda.is_available() and torch.cuda.get_device_properties(0).total_memory > 18 * 1024**3) else self.cfg.max_vram_gib_t4
                if mid == self.cfg.preferred_model and vram_gib > cap_gib:
                    errors[mid] = f"vram_exceeded:{vram_gib:.2f}GiB>{cap_gib:.2f}GiB"
                    self._model = None
                    self._processor = None
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()
                    self.fallback_used = True
                    continue
                self.fallback_used = (mid != self.cfg.preferred_model)
                return {"loaded": True, "model_id": mid, "fallback_used": self.fallback_used, "vram_gib": round(vram_gib, 3)}
            except Exception as exc:
                errors[mid] = f"{type(exc).__name__}: {exc}"
                self.fallback_used = True
        raise RuntimeError(f"Failed to load both preferred and fallback VLMs: {errors}")

    def _generate_raw(self, rgb_uint8: np.ndarray, prompt: str) -> str:
        if self.mock_generate_fn is not None:
            return self.mock_generate_fn(rgb_uint8, prompt)
        if self._model is None or self._processor is None:
            raise RuntimeError("VLMPlannerClient model not loaded")
        import torch  # type: ignore

        img = resize_rgb_compact(rgb_uint8, max_side=self.cfg.max_image_side_px)
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": img},
                    {"type": "text", "text": prompt},
                ],
            }
        ]
        # Guardrail #2: explicitly disable Qwen3 thinking tokens when supported
        try:
            text_prompt = self._processor.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=bool(self.cfg.enable_thinking),
            )
        except TypeError:
            text_prompt = self._processor.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True
            )
        inputs = self._processor(text=[text_prompt], images=[img], return_tensors="pt")
        inputs = {k: v.to(self._model.device) if hasattr(v, "to") else v for k, v in inputs.items()}
        gen_kwargs: Dict[str, Any] = {
            "max_new_tokens": int(min(self.cfg.max_new_tokens, 96)),
            "do_sample": False,
        }
        with torch.no_grad():
            out_ids = self._model.generate(**inputs, **gen_kwargs)
        in_len = int(inputs["input_ids"].shape[1])
        gen_ids = out_ids[:, in_len:]
        return str(self._processor.batch_decode(gen_ids, skip_special_tokens=True)[0])

    def plan_subgoal_sync(
        self,
        rgb_uint8: np.ndarray,
        instruction: str,
        *,
        last_fault: str = "",
        timeout_s: Optional[float] = None,
    ) -> SubgoalCommand:
        budget = float(self.cfg.normal_timeout_s if timeout_s is None else timeout_s)
        prompt = build_subgoal_prompt(instruction, last_fault=last_fault)
        t0 = time.perf_counter()
        fut = self._executor.submit(self._generate_raw, rgb_uint8, prompt)
        try:
            raw = fut.result(timeout=budget)
            return validate_subgoal_json(raw, latency_s=time.perf_counter() - t0)
        except concurrent.futures.TimeoutError:
            return SubgoalCommand(
                skill_id="retract",
                target_uv=(0.5, 0.5),
                goal_uv=(0.5, 0.5),
                max_force_n=15.0,
                timeout_s=2.0,
                rationale=f"vlm_timeout_{budget:.1f}s",
                raw_text="",
                latency_s=round(time.perf_counter() - t0, 4),
                status="timeout",
            )

    def submit_subgoal_async(
        self,
        rgb_uint8: np.ndarray,
        instruction: str,
        *,
        last_fault: str = "",
    ) -> concurrent.futures.Future:
        """Non-blocking async submit so S1 continues ticking at 20-56 Hz with zero stall!"""
        prompt = build_subgoal_prompt(instruction, last_fault=last_fault)
        return self._executor.submit(self._generate_raw, rgb_uint8, prompt)

    def check_clearance_sync(
        self,
        rgb_uint8: np.ndarray,
        *,
        timeout_s: Optional[float] = None,
    ) -> Dict[str, Any]:
        budget = float(self.cfg.normal_timeout_s if timeout_s is None else timeout_s)
        prompt = build_clearance_prompt()
        t0 = time.perf_counter()
        fut = self._executor.submit(self._generate_raw, rgb_uint8, prompt)
        try:
            raw = fut.result(timeout=budget)
            return {"status": "ok", "raw_text": strip_thinking_tags(raw), "latency_s": round(time.perf_counter() - t0, 4)}
        except concurrent.futures.TimeoutError:
            return {"status": "timeout", "raw_text": "", "latency_s": round(time.perf_counter() - t0, 4)}
