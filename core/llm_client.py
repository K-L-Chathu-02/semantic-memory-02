"""Single LLM wrapper: retries, JSON helper, token + cost logging per call."""
import json
import logging
import re
import threading
import time
from dataclasses import dataclass

from core.config import cfg

log = logging.getLogger("llm")


@dataclass
class CallRecord:
    stage: str
    model: str
    in_tokens: int
    out_tokens: int
    cost: float
    latency_s: float


class LLMClient:
    def __init__(self):
        self.provider = cfg.llm_provider.lower()
        self.model = cfg.llm_model
        self.calls: list[CallRecord] = []
        self._lock = threading.Lock()
        if self.provider == "anthropic":
            import anthropic
            self._c = anthropic.Anthropic(api_key=cfg.llm_api_key or None)
        else:
            from openai import OpenAI
            self._c = OpenAI(api_key=cfg.llm_api_key or None, base_url=cfg.llm_base_url or None)

    def chat(self, system: str, user: str, *, stage: str, temperature: float = 0.0,
             max_tokens: int = 800, json_mode: bool = False) -> str:
        last = None
        for attempt in range(cfg.llm_retries):
            t0 = time.time()
            try:
                if self.provider == "anthropic":
                    r = self._c.messages.create(model=self.model, system=system, max_tokens=max_tokens,
                                                temperature=temperature,
                                                messages=[{"role": "user", "content": user}])
                    text = "".join(b.text for b in r.content if getattr(b, "type", "") == "text")
                    tin, tout = r.usage.input_tokens, r.usage.output_tokens
                else:
                    kw = dict(model=self.model, temperature=temperature, max_tokens=max_tokens,
                              messages=[{"role": "system", "content": system}, {"role": "user", "content": user}])
                    if json_mode and cfg.llm_json_mode:
                        kw["response_format"] = {"type": "json_object"}
                    r = self._c.chat.completions.create(**kw)
                    text = r.choices[0].message.content or ""
                    u = getattr(r, "usage", None)
                    tin = getattr(u, "prompt_tokens", None) or (len(system) + len(user)) // 4
                    tout = getattr(u, "completion_tokens", None) or len(text) // 4
                cost = tin / 1e6 * cfg.llm_price_in + tout / 1e6 * cfg.llm_price_out
                rec = CallRecord(stage, self.model, tin, tout, cost, time.time() - t0)
                with self._lock:
                    self.calls.append(rec)
                log.info("LLM[%s] in=%d out=%d cost=$%.5f %.2fs", stage, tin, tout, cost, rec.latency_s)
                return text
            except Exception as e:  # noqa: BLE001
                last = e
                log.warning("LLM[%s] attempt %d failed: %s", stage, attempt + 1, e)
                time.sleep(2 ** attempt)
        raise RuntimeError(f"LLM call failed after {cfg.llm_retries} attempts") from last

    def chat_json(self, system: str, user: str, **kw) -> dict:
        raw = self.chat(system, user, json_mode=True, **kw)
        m = re.search(r"\{.*\}", raw, re.S)
        try:
            return json.loads(m.group(0)) if m else {}
        except json.JSONDecodeError:
            return {}

    # --- usage accounting -------------------------------------------------
    def mark(self) -> int:
        with self._lock:
            return len(self.calls)

    def usage_since(self, mark: int) -> dict:
        with self._lock:
            calls = self.calls[mark:]
        by_stage: dict = {}
        for c in calls:
            s = by_stage.setdefault(c.stage, {"calls": 0, "in": 0, "out": 0, "cost": 0.0})
            s["calls"] += 1; s["in"] += c.in_tokens; s["out"] += c.out_tokens; s["cost"] += c.cost
        return {"calls": len(calls), "in_tokens": sum(c.in_tokens for c in calls),
                "out_tokens": sum(c.out_tokens for c in calls),
                "cost": round(sum(c.cost for c in calls), 6), "by_stage": by_stage}


_llm: LLMClient | None = None


def get_llm() -> LLMClient:
    global _llm
    if _llm is None:
        _llm = LLMClient()
    return _llm