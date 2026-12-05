"""Typed retrieval and evidence preparation errors."""


class ContextBudgetError(ValueError):
    """Prepared original evidence cannot fit the configured context budget."""
