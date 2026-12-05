"""Measure server-reported KV reuse for an identical long evidence verification."""
import argparse
from pathlib import Path
from time import perf_counter

from aegisrag.adapters.resident import ResidentChat
from aegisrag.model_io import SUPPORT_GRAMMAR, ChatPrompt
from scripts.local_model_server import local_model_server
from scripts.run_dialogues import _write


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("model", "server", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(exist_ok=False, parents=True)
    evidence = [f"At station {i} the drawer has a numbered violet seal marked {i + 17}." for i in range(120)]
    prompt = ChatPrompt.from_data("Judge whether the evidence supports the answer. Return SUPPORTED or UNSUPPORTED.",
                                  {"question": "What mark is on station 30?", "answer": "47", "evidence": evidence})
    rows = []
    with local_model_server(args.server, args.model, "Vulkan1") as (origin, alias, token):
        client = ResidentChat(origin, alias, token)
        for i, reuse in enumerate([False, True, False, True, True, False, False, True]):
            start = perf_counter()
            result = client._request("/v1/chat/completions", {
                "model": alias, "messages": prompt.messages(), "grammar": SUPPORT_GRAMMAR, "max_tokens": 16,
                "temperature": 0, "seed": 0, "cache_prompt": reuse, "chat_template_kwargs": {"enable_thinking": False}})
            choice = result["choices"][0]
            rows.append({"warmup": i < 2, "cache_prompt": reuse, "elapsed_s": perf_counter() - start,
                         "answer": choice["message"]["content"], "finish": choice["finish_reason"],
                         "timings": result["timings"], "usage": result["usage"]})
            _write(args.out / "results.json", rows)


if __name__ == "__main__":
    main()
