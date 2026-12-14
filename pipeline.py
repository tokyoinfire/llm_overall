"""Многошаговая обработка одного обращения."""

import json
import logging
import re
from decimal import Decimal
from typing import TypeVar

from pydantic import ValidationError

import prompts
from llm_client import APIError, ModelClient
from schemas import Analysis, Answer, Classification, Meaning, Result, Review, StrictModel

logger = logging.getLogger(__name__)
T = TypeVar("T", bound=StrictModel)

# Дополнительная проверка сумм и сроков для русскоязычных жалоб.
AMOUNT_OR_DURATION = re.compile(
    r"(?<!\w)(\d+(?:[ \u00a0\u202f]\d{3})*(?:[.,]\d+)?)\s*"
    r"(₽|руб|дн|день|сут|час|недел|месяц)", re.IGNORECASE,
)


def complaint_values(text: str) -> set[tuple[Decimal, str]]:
    units = {"₽": "руб", "день": "дн", "сут": "дн"}
    values = set()
    for number, unit in AMOUNT_OR_DURATION.findall(text.casefold()):
        amount = Decimal("".join(number.split()).replace(",", "."))
        values.add((amount, units.get(unit, unit)))
    return values


class PipelineError(Exception):
    def __init__(self, stage: str, message: str):
        super().__init__(message)
        self.stage = stage


class _DuplicateField(ValueError):
    pass


def _unique_fields(pairs: list[tuple[str, object]]) -> dict[str, object]:
    # Стандартный декодер оставляет только последнее значение повторяющегося ключа.
    fields = dict(pairs)
    if len(fields) != len(pairs):
        raise _DuplicateField("Повторяющиеся поля JSON")
    return fields


def parse_output(raw: str, schema: type[T]) -> T:
    if not raw.strip():
        raise ValueError("Пустой ответ модели")
    if len(raw) > 8192:
        raise ValueError("Слишком длинный ответ модели")
    try:
        data = json.loads(raw, object_pairs_hook=_unique_fields)
    except _DuplicateField:
        raise
    except (ValueError, RecursionError) as exc:
        raise ValueError("Невалидный JSON") from exc
    try:
        return schema.model_validate(data)
    except ValidationError as exc:
        # Не передаём непроверенные данные модели в system-сообщение или лог.
        issues = []
        for error in exc.errors(include_input=False):
            field = error["loc"][0] if error["loc"] else None
            name = field if field in schema.model_fields else "JSON"
            issues.append(f"{name} ({error['type']})")
        raise ValueError("Нарушена схема: " + ", ".join(issues[:5])) from exc


class Pipeline:
    def __init__(self, client: ModelClient):
        self.client = client

    def _request(self, stage: str, instruction: str, user: str, schema: type[T]) -> T:
        system = prompts.SYSTEM + "\n" + instruction
        for attempt in (1, 2):
            try:
                raw = self.client.complete(system, user)
            except APIError as exc:
                logger.error("%s: %s", stage, exc)
                raise PipelineError(stage, str(exc)) from exc
            try:
                return parse_output(raw, schema)
            except ValueError as exc:
                logger.warning("%s, попытка %d/2: %s", stage, attempt, exc)
                if attempt == 2:
                    raise PipelineError(stage, str(exc)) from exc
                system += prompts.FALLBACK.format(error=exc)

    def extract(self, text: str, variant: str = prompts.DEFAULT_VARIANT) -> Meaning:
        logger.info("1/5 extract: вариант=%s", variant)
        return self._request(
            "extract", prompts.EXTRACTION[variant] + prompts.MEANING_FORMAT,
            prompts.user_message(text), Meaning,
        )

    def run(self, text: str) -> Result:
        if not isinstance(text, str) or not text.strip():
            raise PipelineError("input", "Введите непустой текст")
        text = text.strip()
        meaning = self.extract(text)

        logger.info("2/5 classify: определение категории и намерения")
        classification = self._request(
            "classify", prompts.CLASSIFY,
            prompts.user_message(text, meaning=meaning.model_dump()), Classification,
        )
        analysis = Analysis(**meaning.model_dump(), **classification.model_dump())
        logger.info("3/5 structure: категория=%s, тон=%s", analysis.category, analysis.sentiment)

        instruction = prompts.ANSWER + prompts.ROUTES[analysis.category]
        context: dict[str, object] = {"analysis": analysis.model_dump()}
        for attempt in (1, 2):
            logger.info("4/5 answer: маршрут=%s, версия=%d", analysis.category, attempt)
            answer = self._request(
                "answer", instruction, prompts.user_message(text, **context), Answer,
            )
            result = Result(**analysis.model_dump(), **answer.model_dump())
            logger.info("5/5 self_check: проверка ответа по исходному тексту")
            review = self._request(
                "self_check", prompts.REVIEW,
                prompts.user_message(text, result=result.model_dump()), Review,
            )
            if result.category == "complaint" and (
                complaint_values(answer.final_answer) - complaint_values(text)
            ):
                review = Review(
                    contradiction=True, missing_details=review.missing_details,
                    comment=prompts.UNSUPPORTED_NUMBER,
                )
            if review.passed:
                logger.info("Проверка пройдена")
                return result
            logger.warning(
                "Проверка не пройдена: противоречие=%s, пропуск=%s",
                review.contradiction, review.missing_details,
            )
            context.update(draft=answer.final_answer, review=review.model_dump())
        raise PipelineError("self_check", "Исправленный ответ не прошёл повторную проверку")
