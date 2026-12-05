"""Own one authenticated llama-server child for a local demo or acceptance run."""

import secrets
import socket
import subprocess
import time
from contextlib import contextmanager
from os import environ
from pathlib import Path

from aegisrag.adapters.resident import ResidentChat


@contextmanager
def local_model_server(executable: Path, model: Path, device: str):
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    token = secrets.token_urlsafe(32)
    base = f"http://127.0.0.1:{port}"
    alias = model.stem
    process = subprocess.Popen([
        str(executable.resolve(strict=True)), "-m", str(model.resolve(strict=True)),
        "--device", device, "-ngl", "99", "-c", "8192", "--parallel", "1",
        "--host", "127.0.0.1", "--port", str(port), "--alias", alias,
    ], env={**environ, "LLAMA_API_KEY": token})
    try:
        deadline = time.monotonic() + 120
        while time.monotonic() < deadline:
            if process.poll() is not None:
                raise RuntimeError("local model server exited during startup")
            try:
                ResidentChat(base, alias, token)
                break
            except ConnectionError:
                time.sleep(.25)
        else:
            raise TimeoutError("local model server did not become ready")
        yield base, alias, token
    finally:
        if process.poll() is None:
            process.terminate()
            try:
                process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()
