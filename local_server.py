"""Временный llama-server на loopback для запуска без внешнего API."""

import logging
import os
import secrets
import shutil
import socket
import subprocess
import time
from contextlib import contextmanager
from pathlib import Path

import httpx

from llm_client import APIError, LLMClient

logger = logging.getLogger(__name__)
NVIDIA_MODEL = Path(
    r"C:\ProgramData\NVIDIA Corporation\nvtopps\rise\Qwen3-4B-Instruct-2507-Q4_K_S.gguf"
)


def find_server() -> str:
    server = os.getenv("LLAMA_SERVER") or shutil.which("llama-server")
    if server:
        return server
    packages = Path.home() / "AppData/Local/Microsoft/WinGet/Packages"
    installed = next(packages.glob("ggml.llamacpp_*/llama-server.exe"), None)
    if installed:
        return str(installed)
    raise APIError("Не найден llama-server. Укажите путь в переменной LLAMA_SERVER.")


@contextmanager
def local_client():
    model = Path(os.getenv("LLAMA_MODEL") or NVIDIA_MODEL)
    if not model.is_file():
        raise APIError("Не найден файл GGUF. Укажите путь в переменной LLAMA_MODEL.")
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    key = secrets.token_hex(16)
    command = [
        find_server(), "-m", str(model), "-a", model.stem,
        "--host", "127.0.0.1", "--port", str(port), "--api-key", key,
        "--offline", "--no-webui", "-np", "1", "-c", "8192",
    ]
    logger.info("Запуск локальной модели %s", model.name)
    try:
        process = subprocess.Popen(
            command,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
    except OSError as exc:
        raise APIError("Не удалось запустить llama-server. Проверьте LLAMA_SERVER.") from exc
    try:
        logger.info("Запущен llama-server (PID %d, 127.0.0.1:%d)", process.pid, port)
        with httpx.Client(
            base_url=f"http://127.0.0.1:{port}/v1/",
            headers={"Authorization": f"Bearer {key}"},
            timeout=90,
            trust_env=False,
        ) as http:
            deadline = time.monotonic() + 90
            while time.monotonic() < deadline:
                if process.poll() is not None:
                    raise APIError(f"llama-server завершился с кодом {process.returncode}")
                try:
                    if http.get("models", timeout=1).is_success:
                        break
                except httpx.RequestError:
                    pass
                time.sleep(0.3)
            else:
                raise APIError("Локальная модель не загрузилась за 90 секунд")
            yield LLMClient(http, model.stem)
    finally:
        if process.poll() is None:
            process.terminate()
            try:
                process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()
        logger.info("Процесс llama-server завершён (PID %d)", process.pid)
