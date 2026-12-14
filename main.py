"""Консольный запуск. JSON идёт в stdout, журнал — в stderr."""

import argparse
import json
import logging
import sys
from pathlib import Path

from dotenv import load_dotenv

from compare_prompts import compare
from examples import load_examples
from llm_client import APIError, LLMClient
from local_server import local_client
from pipeline import Pipeline, PipelineError


def process(pipeline: Pipeline, text: str) -> dict:
    try:
        return pipeline.run(text).model_dump()
    except PipelineError as exc:
        return {"error": {"stage": exc.stage, "message": str(exc)}}


def read_text(args: argparse.Namespace) -> str:
    if args.file:
        text = args.file.read_text(encoding="utf-8-sig")
    elif args.text is not None:
        text = args.text
    elif sys.stdin.isatty():
        print("Введите обращение и нажмите Enter", file=sys.stderr)
        text = sys.stdin.readline()
    else:
        text = sys.stdin.read()
    if not text.strip():
        raise PipelineError("input", "Введите непустой текст")
    return text


def main() -> int:
    parser = argparse.ArgumentParser(description="Анализ обращения и проверка ответа")
    source = parser.add_mutually_exclusive_group()
    source.add_argument("text", nargs="?", help="текст обращения (по умолчанию stdin)")
    source.add_argument("--file", type=Path, help="файл с текстом в UTF-8")
    source.add_argument("--demo", action="store_true", help="запустить 10 примеров")
    source.add_argument("--compare", action="store_true", help="сравнить три промпта")
    parser.add_argument("--local", action="store_true", help="запустить временный llama-server")
    parser.add_argument("--quiet", action="store_true", help="только предупреждения и ошибки")
    args = parser.parse_args()
    logging.basicConfig(
        level=logging.WARNING if args.quiet else logging.INFO,
        format="%(levelname)s %(message)s",
    )
    logging.getLogger("httpx").setLevel(logging.WARNING)
    load_dotenv(Path(__file__).with_name(".env"))
    try:
        text = "" if args.demo or args.compare else read_text(args)

        with (local_client() if args.local else LLMClient.from_env()) as client:
            pipeline = Pipeline(client)
            if args.demo:
                output = []
                for case in load_examples():
                    logging.info("Пример %s", case["id"])
                    result = process(pipeline, case["text"])
                    if "error" not in result and result["category"] != case["category"]:
                        logging.warning(
                            "Пример %s: ожидалась категория %s, получена %s",
                            case["id"], case["category"], result["category"],
                        )
                    output.append({"id": case["id"], "expected": case["category"], **result})
                correct = sum(row.get("category") == row["expected"] for row in output)
                logging.info("Совпадений с эталоном: %d/%d", correct, len(output))
                failed = correct != len(output)
            elif args.compare:
                scores = compare(pipeline)
                output = {"model": client.model, "variants": scores}
                failed = any(v["valid"] < v["cases"] for v in scores.values())
            else:
                output = process(pipeline, text)
                failed = "error" in output
    except (APIError, PipelineError, OSError, UnicodeError) as exc:
        stage = getattr(exc, "stage", "config" if isinstance(exc, APIError) else "input")
        output = {"error": {"stage": stage, "message": str(exc)}}
        failed = True
    print(json.dumps(output, ensure_ascii=False, indent=2))
    return int(failed)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")
    if not sys.stdin.isatty():
        sys.stdin.reconfigure(encoding="utf-8-sig")
    sys.exit(main())
