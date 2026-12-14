import os
import subprocess
import unittest
from unittest.mock import patch

from llm_client import APIError
from local_server import local_client


class LocalServerTests(unittest.TestCase):
    def setUp(self):
        # Файл нужен только для проверки пути. Процесс и HTTP-клиент подменены.
        self.enterContext(patch.dict(os.environ, LLAMA_MODEL=__file__, LLAMA_SERVER="llama-server"))
        self.start = self.enterContext(patch("local_server.subprocess.Popen"))
        self.server = self.start.return_value
        self.server.pid = 4321
        self.server.poll.return_value = None
        http = self.enterContext(patch("local_server.httpx.Client"))
        self.http = http.return_value.__enter__.return_value
        self.http.get.return_value.is_success = True

    def test_normal_exit_stops_only_the_spawned_process(self):
        with local_client() as client:
            self.assertIs(client.http, self.http)
            self.server.terminate.assert_not_called()
        command = self.start.call_args.args[0]
        self.assertEqual(command[0], "llama-server")
        self.assertEqual(command[command.index("--host") + 1], "127.0.0.1")
        self.assertIn("--offline", command)
        self.server.terminate.assert_called_once_with()
        self.server.wait.assert_called_once_with(timeout=5)
        self.server.kill.assert_not_called()

    def test_error_and_interrupt_release_server(self):
        for exception in (APIError("Ошибка API"), KeyboardInterrupt()):
            with self.subTest(exception=type(exception).__name__):
                self.server.reset_mock()
                with self.assertRaises(type(exception)), local_client():
                    raise exception
                self.server.terminate.assert_called_once_with()
                self.server.wait.assert_called_once_with(timeout=5)

    def test_timeout_loading_model_stops_process(self):
        with patch("local_server.time.monotonic", side_effect=[0, 91]):
            with self.assertRaisesRegex(APIError, "не загрузилась"), local_client():
                self.fail("Модель не готова")
        self.server.terminate.assert_called_once_with()
        self.server.wait.assert_called_once_with(timeout=5)

    def test_shutdown_timeout_forces_exit_and_waits(self):
        self.server.wait.side_effect = [subprocess.TimeoutExpired("llama-server", 5), 0]
        with local_client():
            pass
        self.server.kill.assert_called_once_with()
        self.server.wait.assert_called_with()
        self.assertEqual(self.server.wait.call_count, 2)
