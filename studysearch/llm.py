"""
LLM provider layer for StudySearch.

  * ``AnthropicProvider``  - the real thing (Messages API over httpx, streaming + non-streaming)
  * ``FixtureProvider``    - deterministic extractive stand-in used by tests and by ``STUDYSEARCH_LLM=fixture``
                             (browser end-to-end runs without an API key). NOT a real model: it never
                             produces anything that is not a sentence copied from the supplied passages.
  * ``get_provider``       - picks one from the environment; returns None when AI is not configured

Errors are normalised to ``LLMError`` with a student-safe message and a ``retryable`` flag.
"""
import asyncio
import json
import logging
import os
import re
from typing import AsyncIterator, Dict, List, Optional

import httpx

ANTHROPIC_URL = "https://api.anthropic.com/v1/messages"
DEFAULT_MODEL = "claude-sonnet-5-5"
DEFAULT_FAST_MODEL = "claude-haiku-5-5"


class LLMError(Exception):
    def __init__(self, code: str, message: str, retryable: bool = False):
        super().__init__(message)
        self.code, self.message, self.retryable = code, message, retryable


log = logging.getLogger("studysearch")

# Configuration-level problems (retired/unknown model, no credit, bad key) are not the student's fault and will not fix
# themselves, so they are logged loudly, remembered here, and shown by /api/health. The app never quietly switches model.
_PROBLEMS: Dict[str, dict] = {}


def record_problem(kind: str, model: Optional[str], message: str) -> None:
    key = f"{kind}:{model or ''}"
    if key not in _PROBLEMS:
        log.error(f"[AI] {message}")
    _PROBLEMS[key] = {"kind": kind, "model": model, "message": message}


def clear_problems(model: Optional[str] = None) -> None:
    """A successful call proves the key, the credit and that model are fine."""
    for k in [k for k, v in _PROBLEMS.items() if v["kind"] in ("auth", "billing") or v["model"] == model]:
        _PROBLEMS.pop(k, None)


def problems() -> List[dict]:
    return list(_PROBLEMS.values())


def _error_info(body: str) -> tuple:
    try:
        e = json.loads(body or "{}").get("error") or {}
        return str(e.get("type") or ""), str(e.get("message") or "")
    except Exception:
        return "", (body or "")[:300]


def _map_http_error(status: int, body: str, model: Optional[str] = None) -> LLMError:
    etype, emsg = _error_info(body)
    low = emsg.lower()
    # "Your credit balance is too low" arrives as a 400 invalid_request_error: it is an account problem, not a bad request.
    if "credit balance" in low or etype == "billing_error":
        record_problem("billing", None, "The Anthropic account behind ANTHROPIC_API_KEY has no usable credit. Add credit in the Anthropic Console (Plans & Billing).")
        return LLMError("billing", "The AI service is out of credit on the server's account. The site owner needs to add credit; searching your notes still works.", False)
    if status in (401, 403) or etype in ("authentication_error", "permission_error"):
        record_problem("auth", None, f"Anthropic rejected ANTHROPIC_API_KEY ({status}). Check the key and its workspace permissions.")
        return LLMError("auth", "The AI service rejected the server's API key. The site owner needs to check ANTHROPIC_API_KEY.", False)
    if status == 404 or etype == "not_found_error":
        record_problem("model_not_found", model, f"Model '{model}' is not available to this API key (retired, misspelled or no access): {emsg[:200]}. "
                       "Set ANTHROPIC_MODEL / ANTHROPIC_FAST_MODEL to a current model id.")
        return LLMError("model_not_found", f"The configured AI model ('{model}') is retired or unavailable. The site owner needs to update ANTHROPIC_MODEL (or ANTHROPIC_FAST_MODEL).", False)
    if status == 429:
        return LLMError("rate_limited", "The AI service is busy right now. Please try again in a moment.", True)
    if status >= 500 or status == 529:
        return LLMError("provider_down", "The AI service had a problem. Please try again.", True)
    log.error(f"[AI] provider rejected the request ({status}, model {model}): {emsg[:300]}")
    return LLMError("bad_request", f"The AI service could not process this request ({status}). The site owner can see the reason in the server log.", False)


class AnthropicProvider:
    name = "anthropic"

    def __init__(self, api_key: str, model: str = DEFAULT_MODEL, fast_model: str = DEFAULT_FAST_MODEL,
                 timeout: float = 60.0):
        self.api_key, self.model, self.fast_model, self.timeout = api_key, model, fast_model, timeout

    def _headers(self):
        return {"x-api-key": self.api_key, "anthropic-version": "2023-06-01", "content-type": "application/json"}

    def _payload(self, system, messages, max_tokens, model, stream=False, temperature=None):
        # `temperature` is rejected ("deprecated for this model") by the current Claude 5 models, so it is only sent when a
        # caller explicitly asks for it. Found by the live-model check; the deterministic tests could not catch it.
        p = {"model": model or self.model, "max_tokens": max_tokens, "system": system, "messages": messages}
        if temperature is not None:
            p["temperature"] = temperature
        if stream:
            p["stream"] = True
        return p

    async def check_models(self) -> List[dict]:
        """Ask the (free, token-less) models endpoint whether the configured ids exist for this key. Records a problem for a
        retired/unknown model, a bad key or an unusable account; a network failure is NOT a configuration problem and is ignored."""
        base = ANTHROPIC_URL.rsplit("/messages", 1)[0]
        try:
            async with httpx.AsyncClient(timeout=10.0) as client:
                for m in dict.fromkeys([self.model, self.fast_model]):
                    r = await client.get(f"{base}/models/{m}", headers=self._headers())
                    if r.status_code == 200:
                        clear_problems(m)
                    elif r.status_code in (401, 403, 404):
                        _map_http_error(r.status_code, r.text, m)
        except httpx.HTTPError as e:
            log.warning(f"[AI] could not check the configured models ({type(e).__name__}); will find out on first use")
        return problems()

    async def complete(self, system: str, messages: List[dict], max_tokens: int = 1024, model: str = None,
                       timeout: float = None, temperature: Optional[float] = None) -> str:
        try:
            async with httpx.AsyncClient(timeout=timeout or self.timeout) as client:
                r = await client.post(ANTHROPIC_URL, headers=self._headers(),
                                      json=self._payload(system, messages, max_tokens, model, temperature=temperature))
        except httpx.TimeoutException:
            raise LLMError("timeout", "The AI service took too long to respond. Please try again.", True)
        except httpx.HTTPError:
            raise LLMError("network", "Could not reach the AI service. Check your connection and try again.", True)
        if r.status_code != 200:
            raise _map_http_error(r.status_code, r.text, model or self.model)
        clear_problems(model or self.model)
        try:
            return "".join(b.get("text", "") for b in r.json()["content"] if b.get("type") == "text")
        except Exception:
            raise LLMError("bad_response", "The AI service returned an unexpected response. Please try again.", True)

    async def stream(self, system: str, messages: List[dict], max_tokens: int = 1024, model: str = None,
                     timeout: float = None, temperature: Optional[float] = None) -> AsyncIterator[str]:
        t = httpx.Timeout(timeout or self.timeout, connect=10.0)
        try:
            async with httpx.AsyncClient(timeout=t) as client:
                async with client.stream("POST", ANTHROPIC_URL, headers=self._headers(),
                                         json=self._payload(system, messages, max_tokens, model, True, temperature)) as r:
                    if r.status_code != 200:
                        body = (await r.aread()).decode("utf-8", "ignore")
                        raise _map_http_error(r.status_code, body, model or self.model)
                    got_stop = False
                    async for line in r.aiter_lines():
                        if not line.startswith("data: "):
                            continue
                        raw = line[6:].strip()
                        if raw == "[DONE]":
                            break
                        try:
                            ev = json.loads(raw)
                        except json.JSONDecodeError:
                            continue
                        typ = ev.get("type")
                        if typ == "content_block_delta" and ev.get("delta", {}).get("type") == "text_delta":
                            yield ev["delta"].get("text", "")
                        elif typ == "error":
                            raise LLMError("provider_down", "The AI service reported an error mid-answer. Please try again.", True)
                        elif typ == "message_stop":
                            got_stop = True
                            break
                    if got_stop:
                        clear_problems(model or self.model)
                    if not got_stop:
                        raise LLMError("interrupted", "The answer was cut off before it finished. Please try again.", True)
        except LLMError:
            raise
        except httpx.TimeoutException:
            raise LLMError("timeout", "The AI service took too long to respond. Please try again.", True)
        except httpx.HTTPError:
            raise LLMError("network", "The connection to the AI service dropped. Please try again.", True)


# ───────────────────────────── fixture provider ─────────────────────────────
_PASSAGE_RE = re.compile(r'<passage id="(S\d+)"[^>]*>\n?(.*?)\n?</passage>', re.S)


class FixtureProvider:
    """
    Deterministic, extractive. For answer prompts it copies the best-matching sentence(s) from the supplied
    passages and cites them; if nothing overlaps enough it abstains with NOT_IN_NOTES. For quiz / flashcard /
    rewrite prompts it produces simple structured output. Used by tests and ``STUDYSEARCH_LLM=fixture``.
    """
    name = "fixture"

    def __init__(self, fail_with: Optional[LLMError] = None, delay: float = 0.0, scripted: Optional[str] = None,
                 fail_after_words: Optional[int] = None, answer_fn=None):
        self.fail_with, self.delay, self.scripted = fail_with, delay, scripted
        self.answer_fn = answer_fn                 # optional callable(system, messages) -> str, e.g. a 'competent model' stand-in
        self.fail_after_words = fail_after_words   # stream this many words, THEN raise ``fail_with`` (interrupted stream)
        self.calls: List[dict] = []          # every request, for assertions about what reached the "model"

    # -- helpers ------------------------------------------------------------------
    @staticmethod
    def _terms(text: str):
        from .retrieval import tokenize
        return set(tokenize(text, query=True))

    def _answer(self, user_text: str) -> str:
        qm = re.search(r"Question:\s*(.*)\s*$", user_text, re.S)
        q = qm.group(1).strip() if qm else ""
        passages = _PASSAGE_RE.findall(user_text)
        qt = self._terms(q)
        best = []
        for pid, body in passages:
            for sent in re.split(r"(?<=[.!?])\s+|\n+", body):
                st = self._terms(sent)
                if not st or not qt:
                    continue
                ov = len(qt & st)
                if ov:
                    best.append((ov / (len(qt) ** 0.5), pid, sent.strip()))
        best.sort(key=lambda x: x[0], reverse=True)
        if not best or best[0][0] < 1.0:
            return "NOT_IN_NOTES\nThe notes don't address that question."
        picked, seen = [], set()
        for sc, pid, sent in best[:2]:
            if sent not in seen:
                picked.append(f"{sent} [{pid}]")
                seen.add(sent)
        return " ".join(picked)

    def _quiz(self, user_text: str) -> str:
        sents = [(pid, s.strip()) for pid, body in _PASSAGE_RE.findall(user_text)
                 for s in re.split(r"(?<=[.!?])\s+|\n+", body) if len(s.split()) >= 6]
        qs = []
        for i, (pid, s) in enumerate(sents[:12]):
            words = s.rstrip(".").split()
            ans = words[-1]
            others = [x[1].rstrip(".").split()[-1] for x in sents if x[1] != s][:3]
            while len(others) < 3:
                others.append(f"option{len(others)}")
            opts = [ans] + others[:3]
            qs.append({"question": " ".join(words[:-1]) + " ____ ?", "options": opts, "correct": 0,
                       "explanation": s, "source": pid})
        return json.dumps(qs)

    def _cards(self, user_text: str) -> str:
        cards = []
        for pid, body in _PASSAGE_RE.findall(user_text):
            for s in re.split(r"(?<=[.!?])\s+|\n+", body):
                if len(s.split()) >= 6:
                    cards.append({"front": f"Complete: {' '.join(s.split()[:4])} …", "back": s.strip(), "source": pid})
        return json.dumps(cards[:20])

    def _respond(self, system: str, messages: List[dict]) -> str:
        self.calls.append({"system": system, "messages": messages})
        if self.scripted is not None:
            return self.scripted
        if self.answer_fn is not None:
            return self.answer_fn(system, messages)
        user_text = messages[-1]["content"]
        if "REWRITE_QUERY" in system:
            return "standalone: " + user_text[-200:]
        if "GENERATE_QUIZ" in system:
            return self._quiz(user_text)
        if "GENERATE_FLASHCARDS" in system:
            return self._cards(user_text)
        return self._answer(user_text)

    # -- provider interface ---------------------------------------------------------
    async def complete(self, system, messages, max_tokens=1024, model=None, timeout=None, temperature=0.0):
        if self.delay:
            await asyncio.sleep(self.delay)
        if self.fail_with:
            raise self.fail_with
        return self._respond(system, messages)

    async def stream(self, system, messages, max_tokens=1024, model=None, timeout=None, temperature=0.0):
        text = self._respond(system, messages)
        if self.fail_with and self.fail_after_words is None:
            raise self.fail_with
        for n, w in enumerate(re.findall(r"\S+\s*", text)):
            if self.fail_with and n >= self.fail_after_words:
                raise self.fail_with
            if self.delay:
                await asyncio.sleep(self.delay)
            yield w
        if self.fail_with and self.fail_after_words is not None:
            raise self.fail_with


# ───────────────────────────── selection ────────────────────────────────────
_OVERRIDE = {"provider": None, "set": False}


def set_provider(p) -> None:
    """Force a provider (tests). ``set_provider(None)`` simulates 'AI not configured'; ``reset_provider`` undoes it."""
    _OVERRIDE["provider"], _OVERRIDE["set"] = p, True


def reset_provider() -> None:
    _OVERRIDE["provider"], _OVERRIDE["set"] = None, False


def get_provider(api_key: str = "", model: str = None, fast_model: str = None):
    if _OVERRIDE["set"]:
        return _OVERRIDE["provider"]
    if os.getenv("STUDYSEARCH_LLM", "").lower() == "fixture":
        return FixtureProvider()
    if api_key:
        return AnthropicProvider(api_key, model or os.getenv("ANTHROPIC_MODEL") or DEFAULT_MODEL,
                                 fast_model or os.getenv("ANTHROPIC_FAST_MODEL") or DEFAULT_FAST_MODEL)
    return None
