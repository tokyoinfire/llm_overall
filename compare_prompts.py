"""Сравнить только извлечение смысла при одинаковых модели, входах и схеме."""

import prompts
from examples import load_examples
from pipeline import Pipeline, PipelineError


def compare(pipeline: Pipeline) -> dict:
    samples = [case for case in load_examples() if "markers" in case]
    results = {}
    for variant in prompts.EXTRACTION:
        valid = hits = total = 0
        rows = []
        for case in samples:
            anchors = case["markers"]
            total += len(anchors)
            try:
                meaning = pipeline.extract(case["text"], variant)
            except PipelineError as exc:
                rows.append({"id": case["id"], "error": str(exc)})
                continue
            valid += 1
            content = " ".join([meaning.summary, *meaning.key_points]).casefold()
            missing = [a for a in anchors if a.casefold() not in content]
            hits += len(anchors) - len(missing)
            rows.append({"id": case["id"], "missing": missing, **meaning.model_dump()})
        results[variant] = {
            "valid": valid, "cases": len(samples),
            "found": hits, "markers": total, "outputs": rows,
        }
    return results
