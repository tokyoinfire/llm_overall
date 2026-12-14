import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

import main
from llm_client import APIError
from tests.test_pipeline import ANSWER, CLASSIFICATION, MEANING, OK, TEXT, scripted


class CliTests(unittest.TestCase):
    def run_cli(self, *args, replies=(), stdin=""):
        output = io.StringIO()
        client = scripted(*replies).client
        with (
            patch("sys.argv", ["main.py", "--quiet", *args]),
            patch("sys.stdin", io.StringIO(stdin)),
            patch("main.load_dotenv"),
            patch("main.LLMClient.from_env") as factory,
            patch("logging.basicConfig"),
            redirect_stdout(output),
        ):
            factory.return_value.__enter__.return_value = client
            status = main.main()
        return status, json.loads(output.getvalue()), client

    def test_file_stdin_and_text(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "input.txt"
            path.write_text(TEXT, encoding="utf-8-sig")
            for args in [(TEXT,), ("--file", str(path)), ()]:
                with self.subTest(args=args):
                    status, output, client = self.run_cli(
                        *args, replies=[MEANING, CLASSIFICATION, ANSWER, OK], stdin=TEXT,
                    )
                    self.assertEqual(status, 0)
                    self.assertEqual(output, MEANING | CLASSIFICATION | ANSWER)
                    first = client.complete.call_args_list[0]
                    self.assertEqual(json.loads(first.args[1]), {"text": TEXT})

    def test_empty_input(self):
        status, output, client = self.run_cli("  ")
        self.assertEqual(status, 1)
        self.assertEqual(output["error"]["stage"], "input")
        client.complete.assert_not_called()

    def test_demo_continues_after_failed_request(self):
        replies = [APIError("HTTP 503")]
        for case in main.load_examples()[1:]:
            classification = dict(CLASSIFICATION, category=case["category"])
            replies.extend([MEANING, classification, ANSWER, OK])
        with self.assertLogs("pipeline", "ERROR"):
            status, output, _ = self.run_cli("--demo", replies=replies)
        self.assertEqual(status, 1)
        self.assertEqual(len(output), 10)
        self.assertEqual(output[0]["error"]["stage"], "extract")
        self.assertEqual(output[-1]["final_answer"], ANSWER["final_answer"])

    def test_demo_detects_wrong_category_without_discarding_result(self):
        case = {"id": "wrong", "text": TEXT, "category": "sales"}
        with patch("main.load_examples", return_value=[case]), self.assertLogs(level="WARNING"):
            status, output, _ = self.run_cli("--demo", replies=[MEANING, CLASSIFICATION, ANSWER, OK])
        self.assertEqual(status, 1)
        self.assertEqual(output[0]["expected"], "sales")
        self.assertEqual(output[0]["category"], "support")
