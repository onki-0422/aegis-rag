"""Independent HTTP client for an existing customer platform's chat bridge."""

import argparse
import json
from urllib.error import HTTPError
from urllib.request import Request, urlopen


class PlatformClient:
    def __init__(self, base_url: str, *, timeout: float = 130.0):
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout

    def _post(self, route: str, payload: dict) -> dict:
        request = Request(
            self.base_url + route,
            data=json.dumps({"schema_version": 1, **payload}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urlopen(request, timeout=self.timeout) as response:
                return json.load(response)
        except HTTPError as exc:
            raise ValueError(f"chat API returned HTTP {exc.code}") from exc

    def ask(self, session_id: str, question: str) -> dict:
        """Return the server's customer message and evidence without manual review."""
        return self._post(
            "/v1/chat/turn", {"session_id": session_id, "question": question}
        )

    def reset(self, session_id: str) -> dict:
        return self._post("/v1/chat/reset", {"session_id": session_id})


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("question", nargs="?")
    parser.add_argument("--base-url", default="http://127.0.0.1:8000")
    parser.add_argument("--session", required=True)
    parser.add_argument("--reset", action="store_true")
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args(argv)
    if not args.reset and not args.question:
        parser.error("supply a question or --reset")
    client = PlatformClient(args.base_url)
    result = client.reset(args.session) if args.reset else client.ask(args.session, args.question)
    if args.json:
        print(json.dumps(result, ensure_ascii=False))
    elif not args.reset:
        print(result["message"])


if __name__ == "__main__":
    main()
