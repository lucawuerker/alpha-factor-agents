"""Strategy primitives — only the ``BaseStrategy`` interface is used here
(the backtesting layer types positions/metrics against it)."""

from quant_fund_agent.strategies.base import BaseStrategy

__all__ = ["BaseStrategy"]
