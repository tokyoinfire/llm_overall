import json
import os
import unittest
from unittest.mock import patch

import httpx

from llm_client import APIError, LLMClient


class ClientTests(unittest.TestCase):
    def client(self, *replies):
        self.requests = []
        queue = iter(replies)

        def handle(request):
            self.requests.append(request)
            response = next(queue)
            if isinstance(response, Exception):
                raise response
            return response

        http = httpx.Client(
            base_url="https://test.invalid/v1", transport=httpx.MockTransport(handle),
        )
        self.addCleanup(http.close)
        return LLMClient(http, "mock-model")

    def test_request_format(self):
        body = {"choices": [{"message": {"content": '{"test":1}'}}]}
        client = self.client(httpx.Response(200, json=body))
        self.assertEqual(client.complete("system", "text"), '{"test":1}')
        request, = self.requests
        self.assertEqual(request.method, "POST")
        self.assertEqual(request.url.path, "/v1/chat/completions")
        payload = json.loads(request.content)
        self.assertEqual(payload["model"], "mock-model")
        self.assertEqual(payload["response_format"], {"type": "json_object"})
        self.assertEqual(payload["messages"], [
            {"role": "system", "content": "system"},
            {"role": "user", "content": "text"},
        ])

    @patch("llm_client.time.sleep")
    def test_transient_recovery(self, sleep):
        client = self.client(
            httpx.ReadTimeout("timed out"), httpx.Response(429),
            httpx.Response(200, json={"choices": [{"message": {"content": "{}"}}]}),
        )
        with self.assertLogs("llm_client", "WARNING"):
            self.assertEqual(client.complete("a", "b"), "{}")
        self.assertEqual([call.args[0] for call in sleep.call_args_list], [1, 2])
        self.assertEqual(len(self.requests), 3)

    @patch("llm_client.time.sleep")
    def test_retry_exhaustion(self, sleep):
        client = self.client(*(httpx.Response(503) for _ in range(3)))
        with self.assertLogs("llm_client", "WARNING"), self.assertRaisesRegex(APIError, "503"):
            client.complete("a", "b")
        self.assertEqual(sleep.call_count, 2)

    def test_unauthorized_is_not_retried(self):
        client = self.client(httpx.Response(401, text="sensitive"))
        with self.assertRaisesRegex(APIError, "401") as raised:
            client.complete("a", "b")
        self.assertNotIn("sensitive", str(raised.exception))
        self.assertEqual(len(self.requests), 1)

    def test_malformed_api_envelope(self):
        for body in ["oops", "null", '{"choices":[]}']:
            client = self.client(httpx.Response(200, text=body))
            with self.assertRaisesRegex(APIError, "формат ответа"):
                client.complete("a", "b")

    @patch.dict(os.environ, OPENAI_API_KEY="", OPENAI_MODEL="mock-model",
                OPENAI_BASE_URL="https://test.invalid/v1")
    def test_configuration(self):
        with self.assertRaisesRegex(APIError, "OPENAI_API_KEY"):
            LLMClient.from_env()
        os.environ["OPENAI_BASE_URL"] = "http://localhost:8080/v1"
        with LLMClient.from_env() as client:
            self.assertNotIn("Authorization", client.http.headers)
        os.environ["OPENAI_BASE_URL"] = "https://test.invalid/v1"
        os.environ["OPENAI_API_KEY"] = "test-key"
        with LLMClient.from_env() as client:
            self.assertEqual(client.http.headers["Authorization"], "Bearer test-key")
