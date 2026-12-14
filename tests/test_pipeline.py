import json
import unittest
from unittest.mock import Mock

import prompts
from examples import load_examples
from llm_client import APIError, ModelClient
from main import process
from pipeline import Pipeline, PipelineError, complaint_values
from schemas import Result

TEXT = "В Chrome не работает экспорт CSV, код E42. Что делать?"
MEANING = {"summary": "Ошибка экспорта", "key_points": ["Chrome", "CSV", "E42"]}
CLASSIFICATION = {"category": "support", "intent": "Исправить экспорт", "sentiment": "neutral"}
ANSWER = {"final_answer": "1. Откройте Chrome без расширений. 2. Повторите экспорт CSV."}
OK = {"contradiction": False, "missing_details": False, "comment": "OK"}


def scripted(*items):
    client = Mock(spec=ModelClient)
    client.complete.side_effect = [
        json.dumps(item) if isinstance(item, dict) else item for item in items
    ]
    return Pipeline(client)


class PipelineTests(unittest.TestCase):
    def test_chain_and_routes(self):
        examples = load_examples()
        self.assertEqual(len(examples), 10)
        self.assertEqual({case["category"] for case in examples}, set(prompts.ROUTES))
        self.assertEqual(len(set(prompts.ROUTES.values())), 5)
        for case in examples:
            with self.subTest(case=case["id"]):
                category = case["category"]
                classification = dict(CLASSIFICATION, category=category)
                pipeline = scripted(MEANING, classification, ANSWER, OK)
                result = pipeline.run(case["text"])
                self.assertIsInstance(result, Result)
                extract, classify, answer, check = pipeline.client.complete.call_args_list
                for call in (extract, classify, answer, check):
                    self.assertEqual(json.loads(call.args[1])["text"], case["text"])
                self.assertEqual(json.loads(classify.args[1])["meaning"], MEANING)
                self.assertEqual(json.loads(answer.args[1])["analysis"], MEANING | classification)
                self.assertIn(prompts.ROUTES[category], answer.args[0])
                self.assertEqual(json.loads(check.args[1])["result"], result.model_dump())

    def test_invalid_outputs_retried_at_current_stage_only(self):
        for bad in ["  ", "не JSON", "x" * 8193, "[]", {},
                    {"final_answer": 12}, {"final_answer": " "},
                    {"final_answer": "я" * 501}, dict(ANSWER, extra=True)]:
            with self.subTest(bad=str(bad)[:30]):
                pipeline = scripted(MEANING, CLASSIFICATION, bad, ANSWER, OK)
                with self.assertLogs("pipeline", "WARNING"):
                    result = pipeline.run(TEXT)
                self.assertEqual(result.final_answer, ANSWER["final_answer"])
                calls = pipeline.client.complete.call_args_list
                self.assertEqual(len(calls), 5)
                self.assertIn("Предыдущая попытка", calls[3].args[0])
                self.assertEqual(calls[2].args[1], calls[3].args[1])

    def test_schema_rejects_bad_meaning(self):
        for bad in [dict(MEANING, summary="a" * 241),
                    dict(MEANING, key_points=["a", "b"]),
                    dict(MEANING, key_points=["a", "b", " A "]),
                    dict(MEANING, key_points=["a", "b", " "])]:
            with self.subTest(bad=bad), self.assertLogs("pipeline", "WARNING"):
                error = process(scripted(bad, bad), TEXT)["error"]
                self.assertEqual(error["stage"], "extract")
                self.assertIn("схема", error["message"])

    def test_errors_do_not_leak_raw_text(self):
        secret = "private@example.org"
        pipeline = scripted({secret: "message"}, "сломанный JSON")
        with self.assertLogs("pipeline", "WARNING") as logs:
            error = process(pipeline, secret)["error"]
        self.assertEqual(error, {"stage": "extract", "message": "Невалидный JSON"})
        self.assertNotIn(secret, str(logs.output))
        self.assertNotIn(secret, pipeline.client.complete.call_args.args[0])

    def test_bad_category_and_sentiment(self):
        for bad in [dict(CLASSIFICATION, category="other"), dict(CLASSIFICATION, sentiment=1)]:
            with self.assertLogs("pipeline", "WARNING"):
                error = process(scripted(MEANING, bad, bad), TEXT)["error"]
                self.assertEqual(error["stage"], "classify")

    def test_self_check_repairs_and_rechecks(self):
        for flag in ("contradiction", "missing_details"):
            review = OK | {flag: True, "comment": "Учтите E42"}
            fixed = {"final_answer": "При E42 попробуйте открыть Chrome без расширений."}
            pipeline = scripted(MEANING, CLASSIFICATION, ANSWER, review, fixed, OK)
            with self.assertLogs("pipeline", "WARNING"):
                result = pipeline.run(TEXT)
            self.assertEqual(result.final_answer, fixed["final_answer"])
            calls = pipeline.client.complete.call_args_list
            retry = json.loads(calls[4].args[1])
            self.assertEqual(retry["draft"], ANSWER["final_answer"])
            self.assertEqual(retry["review"], review)
            self.assertEqual(json.loads(calls[5].args[1])["result"], result.model_dump())

    def test_complaint_values_match_units_and_normalize_amounts(self):
        self.assertEqual(complaint_values("2 500,00 руб. за 1 день"),
                         complaint_values("2500 ₽ за 1 сутки"))
        self.assertNotEqual(complaint_values("3 часа"), complaint_values("3 дня"))

    def test_complaint_rejects_invented_deadline_even_when_model_approves(self):
        category = dict(CLASSIFICATION, category="complaint")
        draft = {"final_answer": "Возврат 990 рублей в течение 3 дней."}
        fixed = {"final_answer": "Попросите вернуть 990 рублей и уточнить срок."}
        pipeline = scripted(MEANING, category, draft, OK, fixed, OK)
        with self.assertLogs("pipeline", "WARNING"):
            result = pipeline.run("Прошу вернуть 990 рублей.")
        self.assertEqual(result.final_answer, fixed["final_answer"])

    def test_ambiguous_self_check_requires_new_review(self):
        duplicate = (
            '{"contradiction":true,"contradiction":false,'
            '"missing_details":false,"comment":"OK"}'
        )
        pipeline = scripted(MEANING, CLASSIFICATION, ANSWER, duplicate, OK)
        with self.assertLogs("pipeline", "WARNING") as logs:
            result = pipeline.run(TEXT)
        self.assertIn("Повторяющиеся поля JSON", str(logs.output))
        self.assertEqual(pipeline.client.complete.call_count, 5)
        self.assertEqual(result.final_answer, ANSWER["final_answer"])

    def test_no_unverified_answer(self):
        bad = dict(OK, contradiction=True)
        for checks in [(bad, ANSWER, bad), (dict(OK, contradiction="false"), {})]:
            with self.assertLogs("pipeline", "WARNING"):
                out = process(scripted(MEANING, CLASSIFICATION, ANSWER, *checks), TEXT)
            self.assertEqual(out["error"]["stage"], "self_check")
            self.assertNotIn("final_answer", out)

    def test_empty_input_no_request(self):
        pipeline = scripted()
        with self.assertRaisesRegex(PipelineError, "непустой"):
            pipeline.run("  \n")
        pipeline.client.complete.assert_not_called()

    def test_api_failure_stops_at_current_stage(self):
        pipeline = scripted(MEANING, APIError("Сбой API"))
        with self.assertLogs("pipeline", "ERROR"):
            error = process(pipeline, TEXT)["error"]
        self.assertEqual(error, {"stage": "classify", "message": "Сбой API"})
