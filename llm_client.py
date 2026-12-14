"""Клиент OpenAI-совместимого Chat Completions API."""

import logging
import os
import time
from typing import Protocol

import httpx

logger = logging.getLogger(__name__)


class ModelClient(Protocol):
    def complete(self, system: str, user: str) -> str: ...


class APIError(Exception):
    """Безопасное для вывода сообщение без заголовков и тела запроса."""


class LLMClient:
    def __init__(self, http: httpx.Client, model: str):
        self.http = http
        self.model = model

    @classmethod
    def from_env(cls) -> "LLMClient":
        key = os.getenv("OPENAI_API_KEY", "").strip()
        model = os.getenv("OPENAI_MODEL", "gpt-4o-mini").strip()
        base = os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1").strip()
        try:
            url = httpx.URL(base)
        except httpx.InvalidURL as exc:
            raise APIError("Некорректный OPENAI_BASE_URL") from exc
        if url.scheme not in {"https", "http"} or not url.host or url.query or url.fragment:
            raise APIError("Проверьте OPENAI_BASE_URL, например https://api.openai.com/v1")
        if not model:
            raise APIError("Укажите OPENAI_MODEL в .env")
        if not key and url.host not in {"localhost", "127.0.0.1", "::1"}:
            raise APIError("Укажите OPENAI_API_KEY в .env или переменных окружения")
        if key and (not key.isascii() or not key.isprintable()):
            raise APIError("Проверьте формат OPENAI_API_KEY")
        headers = {"Authorization": f"Bearer {key}"} if key else {}
        return cls(httpx.Client(base_url=url, headers=headers, timeout=60), model)

    def complete(self, system: str, user: str) -> str:
        payload = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            "temperature": 0,
            "max_tokens": 1024,
            "response_format": {"type": "json_object"},
        }
        for attempt in range(1, 4):
            try:
                response = self.http.post("chat/completions", json=payload)
                response.raise_for_status()
                break
            except httpx.HTTPStatusError as exc:
                status = exc.response.status_code
                reason = f"HTTP {status}"
                if status not in {408, 409, 429} and status < 500:
                    raise APIError(f"Ошибка API ({reason})") from exc
            except httpx.RequestError as exc:
                reason = type(exc).__name__

            if attempt == 3:
                raise APIError(f"API недоступно после 3 попыток ({reason})")
            logger.warning("Сбой API (%s), повтор %d/3", reason, attempt + 1)
            time.sleep(2 ** (attempt - 1))

        try:
            content = response.json()["choices"][0]["message"]["content"]
        except (ValueError, IndexError, KeyError, TypeError, RecursionError) as exc:
            raise APIError("Некорректный формат ответа Chat Completions API") from exc
        return content if isinstance(content, str) else ""

    def __enter__(self) -> "LLMClient":
        return self

    def __exit__(self, *args):
        self.http.close()
