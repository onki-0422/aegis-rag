"""Minimal caller-bound integration example and separately served local frontend."""

import argparse
import json
import os
import secrets
from pathlib import Path
from threading import Lock
from typing import Annotated, Literal
from urllib.error import HTTPError, URLError
from urllib.request import Request as URLRequest
from urllib.request import urlopen

import uvicorn
from fastapi import Depends, FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.security import HTTPBasic, HTTPBasicCredentials
from pydantic import BaseModel, ConfigDict, Field

from aegisrag.api import NonemptyText


class Question(BaseModel):
    model_config = ConfigDict(extra="forbid")
    question: NonemptyText = Field(max_length=4000)


class Empty(BaseModel):
    model_config = ConfigDict(extra="forbid")


class TaskAction(BaseModel):
    model_config = ConfigDict(extra="forbid")
    action: Literal["resolved", "continue", "new_topic"]


def backend_transport(base, token=None):
    def send(route, payload=None):
        headers = {"Content-Type": "application/json"}
        if token:
            headers["Authorization"] = "Bearer " + token
        request = URLRequest(base.rstrip("/") + route, headers=headers,
                             data=json.dumps(payload).encode() if payload is not None else None)
        try:
            # Cited conversation can perform two local completions of up to 120s each.
            with urlopen(request, timeout=260 if route == "/debug/turn" else 130) as response:
                return json.load(response)
        except (HTTPError, URLError, TimeoutError) as exc:
            raise HTTPException(502, "Backend unavailable; check operator configuration") from exc
    return send


def _presentation(value):
    if value is None:
        return {"description": "当前知识库由操作员提供；回答仅依据已加载资料。",
                "placeholder": "输入与当前资料相关的问题", "examples": []}
    if not isinstance(value, dict) or set(value) != {"description", "placeholder", "examples"}:
        raise ValueError("presentation requires description, placeholder and examples")
    for field in ("description", "placeholder"):
        text = value[field]
        if not isinstance(text, str) or not text.strip() or len(text) > 400:
            raise ValueError(f"invalid presentation {field}")
    examples = value["examples"]
    if not isinstance(examples, list) or len(examples) > 6:
        raise ValueError("presentation permits at most six examples")
    for example in examples:
        if not isinstance(example, dict) or set(example) != {"label", "question"}:
            raise ValueError("presentation example requires label and question")
        for field, limit in (("label", 80), ("question", 4000)):
            text = example[field]
            if not isinstance(text, str) or not text.strip() or len(text) > limit:
                raise ValueError(f"invalid presentation example {field}")
    return value


def create_gateway(send, accounts, *, expected_snapshot=None, presentation=None):
    if not accounts or any(not isinstance(k, str) or not k or not isinstance(v, str) or not v
                           for k, v in accounts.items()):
        raise ValueError("provide nonempty operator-owned accounts")
    presentation = _presentation(presentation)
    security = HTTPBasic()
    sessions = {}
    lock = Lock()

    def caller(credentials: Annotated[HTTPBasicCredentials, Depends(security)]):
        expected = accounts.get(credentials.username)
        valid = secrets.compare_digest(credentials.password.encode(),
                                       (expected or secrets.token_hex(32)).encode())
        if expected is None or not valid:
            raise HTTPException(401, "Authentication required", headers={"WWW-Authenticate": "Basic"})
        with lock:
            return sessions.setdefault(credentials.username, secrets.token_hex(32))

    app = FastAPI(title="AegisRAG integration example", dependencies=[Depends(caller)])
    assets = Path(__file__).parent / "web"

    def checked_manifest():
        result = send("/debug/manifest")
        if expected_snapshot and result.get("snapshot") != expected_snapshot:
            raise HTTPException(409, "知识库不一致：后端仍加载其他快照，请停止旧后端并用当前配置重新启动。")
        return result

    @app.get("/")
    def home():
        return FileResponse(assets / "index.html")

    @app.get("/assets/{name}")
    def asset(name: str):
        if name not in ("app.js", "style.css"):
            raise HTTPException(404)
        return FileResponse(assets / name)

    @app.get("/manifest")
    def metadata():
        return {**checked_manifest(), "presentation": presentation}

    @app.post("/chat")
    def chat(body: Question, session: Annotated[str, Depends(caller)]):
        if expected_snapshot:
            checked_manifest()
        return send("/debug/turn", {"schema_version": 1, "session_id": session,
                                    "question": body.question})

    @app.post("/reset")
    def reset(body: Empty, session: Annotated[str, Depends(caller)]):
        if expected_snapshot:
            checked_manifest()
        send("/v1/chat/reset", {"schema_version": 1, "session_id": session})
        return {"reset": True}

    @app.post("/task")
    def task(body: TaskAction, session: Annotated[str, Depends(caller)]):
        if expected_snapshot:
            checked_manifest()
        result = send("/v1/chat/task", {"schema_version": 1, "session_id": session,
                                       "action": body.action})
        return {"dialogue": result["dialogue"]}

    return app


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", default="http://127.0.0.1:8000")
    parser.add_argument("--port", type=int, default=8080)
    parser.add_argument("--snapshot", type=Path, help="require this imported snapshot on the backend")
    args = parser.parse_args()
    accounts = json.loads(os.environ.get("AEGISRAG_DEMO_ACCOUNTS", "{}"))
    expected = json.loads(args.snapshot.read_text(encoding="utf-8"))["snapshot"] if args.snapshot else None
    configured_presentation = os.environ.get("AEGISRAG_DEMO_PRESENTATION")
    app = create_gateway(backend_transport(args.backend, os.environ.get("AEGISRAG_ACCESS_TOKEN")),
                         accounts, expected_snapshot=expected,
                         presentation=json.loads(configured_presentation) if configured_presentation else None)
    uvicorn.run(app, host="127.0.0.1", port=args.port)


if __name__ == "__main__":
    main()
