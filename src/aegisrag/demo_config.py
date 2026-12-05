"""Validate optional backend retrieval flags from local operator config."""

from collections.abc import Callable, Mapping
from pathlib import Path


def retrieval_args(config: Mapping, resolve: Callable[[str], Path]) -> list[str]:
    strategy = config.get("retrieval_strategy", "lexical")
    if strategy not in {"lexical", "hybrid", "hybrid-rerank"}:
        raise ValueError("retrieval_strategy must be lexical, hybrid or hybrid-rerank")
    source_context = config.get("source_context", False)
    fallback = config.get("rerank_fallback", False)
    if type(source_context) is not bool or type(fallback) is not bool:
        raise ValueError("source_context and rerank_fallback must be booleans")
    if strategy != "lexical" and not config.get("embedding_model"):
        raise ValueError("hybrid retrieval requires embedding_model")
    if strategy == "hybrid-rerank" and not config.get("cross_encoder_model"):
        raise ValueError("hybrid-rerank requires cross_encoder_model")
    if strategy != "hybrid-rerank" and (config.get("cross_encoder_model") or fallback):
        raise ValueError("cross_encoder_model and rerank_fallback require hybrid-rerank")
    if strategy == "lexical" and config.get("embedding_model"):
        raise ValueError("embedding_model requires hybrid retrieval")
    args = []
    if strategy != "lexical":
        args += ["--retrieval-strategy", strategy,
                 "--embedding-model-dir", str(resolve("embedding_model"))]
    if strategy == "hybrid-rerank":
        args += ["--cross-encoder-model-dir", str(resolve("cross_encoder_model"))]
    if source_context:
        args.append("--source-context")
    if fallback:
        args.append("--rerank-fallback")
    return args
