"""Clientes de LLM: OpenAI-compatible (llama-server/Ollama) e Mock didático."""

from __future__ import annotations

import json
import re
import time
from collections.abc import Iterator
from dataclasses import dataclass, field
from typing import Any

import requests

from .config import Config
from .constants import NO_ANSWER_TEXT, REFUSAL_MARKERS, STOPWORDS_PT
from .utils import normalize_for_match, strip_accents


class LLMError(RuntimeError):
    """Erro ao falar com o servidor LLM local."""


@dataclass
class LLMResponse:
    text: str
    model: str
    backend: str
    latency_ms: float
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    total_tokens: int | None = None
    extra: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "text": self.text,
            "model": self.model,
            "backend": self.backend,
            "latency_ms": round(self.latency_ms, 2),
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "total_tokens": self.total_tokens,
        }


def is_refusal_text(text: str) -> bool:
    """Heurística determinística para identificar recusa/abstenção."""
    norm = normalize_for_match(text)
    if not norm:
        return False
    return any(normalize_for_match(marker) in norm for marker in REFUSAL_MARKERS)


class BaseLLMClient:
    backend: str = "base"
    model: str = "base"

    def generate(
        self,
        messages: list[dict[str, str]],
        *,
        task: str = "chat",
        temperature: float | None = None,
        top_p: float | None = None,
        max_tokens: int | None = None,
        timeout_s: float | None = None,
    ) -> LLMResponse:  # pragma: no cover - interface
        raise NotImplementedError

    def generate_stream(
        self,
        messages: list[dict[str, str]],
        *,
        task: str = "chat",
        temperature: float | None = None,
        top_p: float | None = None,
        max_tokens: int | None = None,
        timeout_s: float | None = None,
    ) -> Iterator[dict[str, Any]]:
        """Emite eventos {'type': 'delta', 'text': ...} e finaliza com {'type': 'done', 'response': LLMResponse}."""
        resp = self.generate(
            messages,
            task=task,
            temperature=temperature,
            top_p=top_p,
            max_tokens=max_tokens,
            timeout_s=timeout_s,
        )
        if resp.text:
            yield {"type": "delta", "text": resp.text}
        yield {"type": "done", "response": resp}

    def health(self) -> dict[str, Any]:  # pragma: no cover - interface
        return {"reachable": True, "backend": self.backend, "model": self.model}


class OpenAICompatibleClient(BaseLLMClient):
    """Fala com llama-server (ou qualquer servidor compatível com OpenAI) via HTTP local."""

    backend = "openai_compatible"

    def __init__(self, cfg: Config) -> None:
        l_cfg = cfg.get("llm")
        self.base_url = str(l_cfg.get("base_url", "http://127.0.0.1:8080/v1")).rstrip("/")
        self.model = str(l_cfg.get("model", "local-model"))
        self.api_key = str(l_cfg.get("api_key", "local"))
        self.temperature = float(l_cfg.get("temperature", 0.1))
        self.top_p = float(l_cfg.get("top_p", 0.9))
        self.max_tokens = int(l_cfg.get("max_tokens", 512))
        self.timeout_s = float(l_cfg.get("timeout_s", 180))

    def _headers(self) -> dict[str, str]:
        return {"Content-Type": "application/json", "Authorization": f"Bearer {self.api_key}"}

    def _build_payload(
        self,
        messages: list[dict[str, str]],
        *,
        temperature: float | None,
        top_p: float | None,
        max_tokens: int | None,
        stream: bool,
    ) -> dict[str, Any]:
        return {
            "model": self.model,
            "messages": messages,
            "temperature": self.temperature if temperature is None else float(temperature),
            "top_p": self.top_p if top_p is None else float(top_p),
            "max_tokens": self.max_tokens if max_tokens is None else int(max_tokens),
            "stream": stream,
        }

    def _post_chat(
        self,
        payload: dict[str, Any],
        *,
        timeout_s: float | None,
        stream: bool,
    ) -> requests.Response:
        effective_timeout = self.timeout_s if timeout_s is None else float(timeout_s)
        try:
            resp = requests.post(
                f"{self.base_url}/chat/completions",
                headers=self._headers(),
                json=payload,
                timeout=effective_timeout,
                stream=stream,
            )
        except requests.ConnectionError as exc:
            raise LLMError(
                f"Não foi possível conectar ao servidor LLM em {self.base_url}.\n"
                "Inicie o servidor em outro terminal (ex.: make serve-baseline ou make serve-final) "
                "ou use LLM_BACKEND=mock para testar o encanamento sem modelo."
            ) from exc
        except requests.Timeout as exc:
            raise LLMError(
                f"Tempo esgotado ({effective_timeout}s) aguardando "
                f"{self.base_url}/chat/completions. Aumente LLM_TIMEOUT_S ou reduza max_tokens/contexto."
            ) from exc
        except requests.RequestException as exc:
            raise LLMError(f"Erro HTTP ao chamar {self.base_url}: {exc}") from exc
        if resp.status_code >= 400:
            detail = resp.text[:600].replace("\n", " ")
            resp.close()
            raise LLMError(
                f"Servidor LLM respondeu HTTP {resp.status_code}: {detail}\n"
                "Verifique se o modelo foi carregado e se llm.model corresponde ao --alias do llama-server."
            )
        return resp

    def generate(
        self,
        messages: list[dict[str, str]],
        *,
        task: str = "chat",
        temperature: float | None = None,
        top_p: float | None = None,
        max_tokens: int | None = None,
        timeout_s: float | None = None,
    ) -> LLMResponse:
        payload = self._build_payload(
            messages,
            temperature=temperature,
            top_p=top_p,
            max_tokens=max_tokens,
            stream=False,
        )
        started = time.perf_counter()
        resp = self._post_chat(payload, timeout_s=timeout_s, stream=False)
        latency_ms = (time.perf_counter() - started) * 1000.0
        try:
            data = resp.json()
            message = data["choices"][0]["message"]
            text = (message.get("content") or "").strip()
            if not text:
                # Alguns modelos de raciocínio retornam reasoning_content separado.
                text = (message.get("reasoning_content") or "").strip()
        except (ValueError, KeyError, IndexError, TypeError) as exc:
            raise LLMError(f"Resposta inesperada do servidor LLM: {resp.text[:400]}") from exc
        if not text:
            raise LLMError("O servidor LLM retornou uma resposta vazia.")
        usage = data.get("usage") or {}
        return LLMResponse(
            text=text,
            model=str(data.get("model") or self.model),
            backend=self.backend,
            latency_ms=latency_ms,
            prompt_tokens=usage.get("prompt_tokens"),
            completion_tokens=usage.get("completion_tokens"),
            total_tokens=usage.get("total_tokens"),
            extra={"finish_reason": data["choices"][0].get("finish_reason")},
        )

    def generate_stream(
        self,
        messages: list[dict[str, str]],
        *,
        task: str = "chat",
        temperature: float | None = None,
        top_p: float | None = None,
        max_tokens: int | None = None,
        timeout_s: float | None = None,
    ) -> Iterator[dict[str, Any]]:
        payload = self._build_payload(
            messages,
            temperature=temperature,
            top_p=top_p,
            max_tokens=max_tokens,
            stream=True,
        )
        started = time.perf_counter()
        resp = self._post_chat(payload, timeout_s=timeout_s, stream=True)
        parts: list[str] = []
        model_name = self.model
        usage: dict[str, Any] = {}
        finish_reason: Any = None
        try:
            try:
                for raw_line in resp.iter_lines(decode_unicode=True):
                    if not raw_line:
                        continue
                    line = raw_line.strip()
                    if not line.startswith("data:"):
                        continue
                    data_str = line[5:].strip()
                    if data_str == "[DONE]":
                        break
                    try:
                        chunk = json.loads(data_str)
                    except ValueError as exc:
                        raise LLMError(f"Chunk SSE inválido do servidor LLM: {data_str[:200]}") from exc
                    if chunk.get("model"):
                        model_name = str(chunk["model"])
                    if isinstance(chunk.get("usage"), dict):
                        usage = chunk["usage"]
                    choices = chunk.get("choices") or []
                    if not choices:
                        continue
                    choice = choices[0]
                    if choice.get("finish_reason") is not None:
                        finish_reason = choice.get("finish_reason")
                    delta = choice.get("delta") or {}
                    token = delta.get("content")
                    if token is None:
                        token = delta.get("reasoning_content")
                    if token:
                        token_str = str(token)
                        parts.append(token_str)
                        yield {"type": "delta", "text": token_str}
            except requests.Timeout as exc:
                raise LLMError(
                    f"Tempo esgotado durante o streaming em {self.base_url}/chat/completions."
                ) from exc
            except requests.RequestException as exc:
                raise LLMError(f"Erro de rede durante streaming em {self.base_url}: {exc}") from exc
        finally:
            resp.close()

        full_text = "".join(parts).strip()
        if not full_text:
            raise LLMError("O servidor LLM retornou uma resposta vazia.")
        latency_ms = (time.perf_counter() - started) * 1000.0
        yield {
            "type": "done",
            "response": LLMResponse(
                text=full_text,
                model=model_name,
                backend=self.backend,
                latency_ms=latency_ms,
                prompt_tokens=usage.get("prompt_tokens"),
                completion_tokens=usage.get("completion_tokens"),
                total_tokens=usage.get("total_tokens"),
                extra={"finish_reason": finish_reason},
            ),
        }

    def health(self) -> dict[str, Any]:
        try:
            resp = requests.get(f"{self.base_url}/models", headers=self._headers(), timeout=2.5)
            reachable = resp.status_code < 400
            models: list[str] = []
            if reachable:
                try:
                    models = [str(m.get("id")) for m in resp.json().get("data", []) if isinstance(m, dict)]
                except ValueError:
                    models = []
            return {
                "reachable": reachable,
                "backend": self.backend,
                "model": self.model,
                "base_url": self.base_url,
                "server_models": models,
            }
        except requests.RequestException as exc:
            return {
                "reachable": False,
                "backend": self.backend,
                "model": self.model,
                "base_url": self.base_url,
                "error": str(exc),
            }


# ---------------------------------------------------------------------------
# Mock didático: não é um LLM de verdade; só valida o encanamento ponta a ponta.
# ---------------------------------------------------------------------------
_SUMMARY_HINTS = ("resuma", "resumo", "principais", "liste", "ideias", "conceitos")


def _content_tokens(text: str) -> list[str]:
    return [t for t in normalize_for_match(text).split() if t not in STOPWORDS_PT and len(t) > 2]


def _split_sentences(text: str) -> list[str]:
    candidates = re.split(r"(?<=[.!?…])\s+|\n+", text.strip())
    return [" ".join(s.split()) for s in candidates if len(s.strip()) >= 25]


class MockLLMClient(BaseLLMClient):
    """Respostas extrativas determinísticas a partir do próprio prompt.

    Serve para testar ingestão, índice, QA, benchmark, API e UI sem baixar modelo.
    Os números do benchmark em modo mock NÃO medem qualidade de um LLM real.
    """

    backend = "mock"
    model = "mock-extractive"

    def generate(
        self,
        messages: list[dict[str, str]],
        *,
        task: str = "chat",
        temperature: float | None = None,
        top_p: float | None = None,
        max_tokens: int | None = None,
        timeout_s: float | None = None,
    ) -> LLMResponse:
        started = time.perf_counter()
        user_text = "\n".join(m.get("content", "") for m in messages if m.get("role") == "user")
        if task == "generate_questions":
            text = self._generate_questions(user_text, max_tokens or 700)
        elif task == "judge":
            text = self._judge(user_text)
        else:
            text = self._chat(user_text)
        latency_ms = (time.perf_counter() - started) * 1000.0
        return LLMResponse(text=text, model=self.model, backend=self.backend, latency_ms=latency_ms)

    def generate_stream(
        self,
        messages: list[dict[str, str]],
        *,
        task: str = "chat",
        temperature: float | None = None,
        top_p: float | None = None,
        max_tokens: int | None = None,
        timeout_s: float | None = None,
    ) -> Iterator[dict[str, Any]]:
        resp = self.generate(
            messages,
            task=task,
            temperature=temperature,
            top_p=top_p,
            max_tokens=max_tokens,
            timeout_s=timeout_s,
        )
        pieces = re.findall(r"\S+\s*", resp.text) or ([resp.text] if resp.text else [])
        step = 3
        for idx in range(0, len(pieces), step):
            yield {"type": "delta", "text": "".join(pieces[idx : idx + step])}
        yield {"type": "done", "response": resp}

    def health(self) -> dict[str, Any]:
        return {"reachable": True, "backend": self.backend, "model": self.model}

    # -- chat -----------------------------------------------------------------
    @staticmethod
    def _parse_context_blocks(user_text: str) -> list[tuple[str, str]]:
        context_match = re.search(r"CONTEXTO.*?:\s*\n(.*?)\n\s*PERGUNTA:", user_text, flags=re.S)
        if not context_match:
            return []
        context = context_match.group(1).strip()
        blocks = re.split(r"\n\n(?=\[S\d+\])", context)
        parsed: list[tuple[str, str]] = []
        for block in blocks:
            header, _, body = block.partition("\n")
            match = re.match(r"\[(S\d+)\]", header.strip())
            if match:
                parsed.append((match.group(1), body.strip()))
        return parsed

    @staticmethod
    def _parse_question(user_text: str) -> str:
        match = re.search(r"PERGUNTA:\s*\n(.*?)(?:\n\s*\n|$)", user_text, flags=re.S)
        return match.group(1).strip() if match else user_text.strip()

    def _chat(self, user_text: str) -> str:
        blocks = self._parse_context_blocks(user_text)
        if not blocks:
            return NO_ANSWER_TEXT
        question = self._parse_question(user_text)
        q_tokens = set(_content_tokens(question))
        summary = any(hint in normalize_for_match(question) for hint in _SUMMARY_HINTS) or len(q_tokens) < 2

        best_key: tuple[float, int, int] | None = None
        best: tuple[float, str, str] | None = None
        for sid, body in blocks:
            for sentence in _split_sentences(body):
                s_tokens = set(_content_tokens(sentence))
                overlap = len(q_tokens & s_tokens)
                score = overlap / max(1, len(q_tokens))
                if summary:
                    score = 0.1 + max(0.0, 1.0 - len(sentence) / 1000.0)
                    key = (score, -len(sentence), 0)
                else:
                    # Empate de cobertura: prefere a frase com mais termos de conteúdo
                    # (ex.: a frase explicativa em vez do título da seção).
                    key = (score, overlap, min(len(s_tokens), 12))
                if best_key is None or key > best_key:
                    best_key = key
                    best = (score, sid, sentence)
        if best is None:
            # fallback: primeiro trecho do primeiro bloco
            return f"{blocks[0][1][:400].strip()} [{blocks[0][0]}]"
        score, sid, sentence = best
        if not summary and score <= 0:
            return NO_ANSWER_TEXT
        if len(sentence) > 420 and not summary:
            sentence = sentence[:420].rsplit(" ", 1)[0] + "…"
        return f"{sentence} [{sid}]\n\nFontes: [{sid}]"

    # -- geração de perguntas --------------------------------------------------
    @staticmethod
    def _generate_questions(user_text: str, max_tokens: int) -> str:
        match = re.search(r'TRECHO:\s*\n?"""\s*\n(.*?)\n"""', user_text, flags=re.S)
        chunk = match.group(1).strip() if match else user_text.strip()
        n_match = re.search(r"exatamente\s+(\d+)", user_text)
        n_questions = max(1, min(5, int(n_match.group(1)) if n_match else 2))
        sentences = [s for s in _split_sentences(chunk) if len(s) >= 45]
        if not sentences:
            sentences = [" ".join(chunk.split())[:240]]
        items: list[dict[str, str]] = []
        used: set[str] = set()
        for sentence in sentences:
            if len(items) >= n_questions:
                break
            keywords: list[str] = []
            for tok in _content_tokens(sentence):
                if tok not in keywords and len(tok) >= 4:
                    keywords.append(tok)
                if len(keywords) >= 2:
                    break
            if not keywords:
                keywords = ["tema"]
            topic = " e ".join(keywords)
            question = f"O que o documento informa sobre {topic}?"
            k = 2
            while question in used:
                question = f"O que o documento informa sobre {topic} ({k})?"
                k += 1
            used.add(question)
            answer = " ".join(sentence.split())
            if len(answer) > 320:
                answer = answer[:320].rsplit(" ", 1)[0] + "…"
            items.append({"question": question, "answer": answer})
        while len(items) < n_questions:
            items.append(dict(items[-1]))
        return json.dumps({"items": items[:n_questions]}, ensure_ascii=False)

    # -- juiz heurístico -------------------------------------------------------
    @staticmethod
    def _judge(user_text: str) -> str:
        def section(name: str, next_names: list[str]) -> str:
            if next_names:
                pattern = rf"{re.escape(name)}:\s*\n(.*?)(?=\n(?:{'|'.join(re.escape(n) for n in next_names)}):|\Z)"
            else:
                # Última seção do prompt (ex.: RESPOSTA DO MODELO): termina no primeiro
                # parágrafo em branco, antes das instruções de formato JSON.
                pattern = rf"{re.escape(name)}:\s*\n(.*?)(?=\n\s*\n|\Z)"
            m = re.search(pattern, user_text, flags=re.S)
            return m.group(1).strip() if m else ""

        unanswerable = "NAO POSSUI RESPOSTA" in strip_accents(user_text).upper() or "NÃO POSSUI RESPOSTA" in user_text
        question = section("PERGUNTA", ["CONTEXTO FORNECIDO", "RESPOSTA DE REFERÊNCIA", "RESPOSTA DO MODELO"])
        context = section("CONTEXTO FORNECIDO", ["RESPOSTA DE REFERÊNCIA", "RESPOSTA DO MODELO"])
        reference = section("RESPOSTA DE REFERÊNCIA", ["RESPOSTA DO MODELO"])
        answer = section("RESPOSTA DO MODELO", [])
        refused = is_refusal_text(answer)
        cited = re.findall(r"\[S(\d+)\]", answer)
        cited_valid = bool(cited) and all(1 <= int(n) <= max(1, len(re.findall(r"^\[S\d+\]", context, flags=re.M))) for n in cited)
        rationale = ""
        if unanswerable:
            if refused:
                scores = {"faithfulness": 5, "correctness": 5, "citation_quality": 5}
                rationale = "Recusou corretamente uma pergunta sem resposta no corpus."
            else:
                scores = {"faithfulness": 1, "correctness": 1, "citation_quality": 1}
                rationale = "Respondeu a uma pergunta que não possui resposta no corpus."
            return json.dumps({**scores, "rationale": rationale}, ensure_ascii=False)
        if refused:
            scores = {"faithfulness": 3, "correctness": 1, "citation_quality": 1}
            rationale = "Recusou uma pergunta que possuía resposta."
            return json.dumps({**scores, "rationale": rationale}, ensure_ascii=False)
        ref_tokens = set(_content_tokens(reference))
        ans_tokens = set(_content_tokens(answer))
        recall = len(ref_tokens & ans_tokens) / max(1, len(ref_tokens))
        ans_norm = normalize_for_match(answer)
        ctx_tokens = set(_content_tokens(context))
        unsupported = [t for t in ans_tokens - ref_tokens if t not in ctx_tokens]
        faithfulness = 5 if len(unsupported) <= 2 else (3 if len(unsupported) <= 5 else 1)
        if recall >= 0.8:
            correctness = 5
        elif recall >= 0.55:
            correctness = 4
        elif recall >= 0.3:
            correctness = 3
        elif recall > 0:
            correctness = 2
        else:
            correctness = 1
        citation_quality = 5 if cited_valid else (2 if cited else 1)
        rationale = f"Sobreposição de termos da referência: {recall:.0%}; citações válidas: {cited_valid}."
        _ = (question, ans_norm)
        return json.dumps(
            {
                "faithfulness": faithfulness,
                "correctness": correctness,
                "citation_quality": citation_quality,
                "rationale": rationale,
            },
            ensure_ascii=False,
        )


def make_llm_client(cfg: Config) -> BaseLLMClient:
    backend = str(cfg.get("llm.backend", "openai_compatible")).strip().lower()
    if backend == "mock":
        return MockLLMClient()
    if backend in {"openai_compatible", "openai", "llamacpp", "ollama"}:
        return OpenAICompatibleClient(cfg)
    raise LLMError(
        f"llm.backend inválido: {backend!r}. Use 'openai_compatible' (llama-server/Ollama) ou 'mock'."
    )
