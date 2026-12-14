import json
from pathlib import Path


def load_examples() -> list[dict]:
    return json.loads(Path(__file__).with_name("requests.json").read_text(encoding="utf-8"))
