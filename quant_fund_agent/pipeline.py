"""Research-session orchestration.

This module is the single, importable place where a *factor research
session* is driven, so the entrypoints (``run_factor_research.py``, the
evolutionary loop's seeding path) and the notebooks all call the researcher
identically: resolve the data scope, probe the feed's bar size for the
prompts, and invoke the Factor Researcher graph.
"""

from __future__ import annotations

import logging
from datetime import date
from pathlib import Path
from typing import Any

from quant_fund_agent.data.frequency import DEFAULT_BARS_PER_YEAR

log = logging.getLogger("pipeline")


# ---------------------------------------------------------------------------
# Canonical on-disk locations (single source of truth for every caller)
# ---------------------------------------------------------------------------

FACTOR_DB_PATH = Path("data/factors/factor_db.json")

# Legacy covariance annualisation factor (10-second bars: 6.5h × 360 bars/h ×
# 252 trading days), kept as the module-level fallback constant.
BARS_PER_YEAR = DEFAULT_BARS_PER_YEAR


def _infer_seconds_per_bar(data_dir: str) -> float | None:
    """Cheap probe of the feed's bar size (seconds per bar) for the prompts.

    Loads a *single* ticker's ``close`` column only, then takes the median
    spacing of its index (see :func:`data.frequency._median_bar_seconds`).  Used
    purely to tell the researcher how long a bar is so it can reason about
    prediction horizons in wall-clock time.  Best-effort: any failure (no local
    panel, API-only provider, …) returns ``None`` → feed-agnostic prompt wording.
    """
    try:
        # The ACTIVE CONFIG wins: probing ``data_dir`` on a non-LOBSTER run
        # reads whatever LOBSTER CSVs happen to sit in ticker_data/ and told a
        # daily FMP run it was on 10-SECOND bars — poisoning every horizon /
        # mechanism prompt. API providers declare their frequency directly.
        import pandas as pd

        from quant_fund_agent.config import get_settings

        settings = get_settings()
        if settings.data.provider != "lobster":
            sec = pd.Timedelta(settings.data.frequency).total_seconds()
            if sec > 0:
                return float(sec)
    except Exception as e:  # noqa: BLE001 — fall through to the local probe
        log.warning("could not read configured bar size (%s)", e)
    try:
        from quant_fund_agent.backtesting.data_loader import load_panel
        from quant_fund_agent.data.frequency import _median_bar_seconds

        panel = load_panel(data_dir, n_tickers=1, fields=["close"])
        close = panel.get("close")
        if close is None or close.empty:
            return None
        return _median_bar_seconds(close.index)
    except Exception as e:  # noqa: BLE001 — never block research on a bar-size probe
        log.warning("could not infer bar size (%s) — prompts feed-agnostic", e)
        return None


def run_research_session(
    session_id: str | None = None,
    cutoff_date: date | None = None,
    n_papers: int = 2,
    n_ideas: int = 3,
    horizon: int = 6,
    n_tickers: int | None = 15,
    reset: bool = False,
    paper_sample_strategy: str = "unread_first",
    data_dir: str = "ticker_data",
    dedup_scope: str = "package",
    allowed_fields: list[str] | None = None,
    force_prediction_horizon: bool = False,
) -> dict[str, Any]:
    """Run one Factor Researcher session and persist any kept factors.

    ``paper_sample_strategy`` (``"unread_first"`` | ``"random"``) controls how the
    session's papers are picked.  Combined with the scenario-scoped read-log
    (``PAPER_READ_LOG``), ``"unread_first"`` advances deterministically through the
    library across sessions; ``"random"`` samples it.

    ``dedup_scope`` (``"package"`` | ``"prerun"``) controls what new factor ids are
    de-duped against during brainstorm: every registered class ∪ the active DB, or
    only the active prerun's own factors (so a prerun is not anchored by others').

    Returns the raw graph output (``selected_papers``, ``factor_ideas``,
    ``candidates``, ``kept_factor_ids``, ``rejected_factor_ids``).
    """
    from quant_fund_agent.agents.factor_research.graph import (
        factor_research_graph,
        reset_researcher_state,
    )
    from quant_fund_agent.agents.factor_research.state import FactorResearcherState
    from quant_fund_agent.factors import discover_factors

    discover_factors()
    if reset:
        reset_researcher_state()

    # Restrict the researcher to the fields the configured feed can actually
    # supply (LOBSTER order-book level + the fundamentals opt-out), so it only
    # invents factors this run can serve.  Computed once from the active config
    # unless the caller passes an explicit set; falls back to un-gated (None) if
    # the provider/config can't be resolved.
    if allowed_fields is None:
        try:
            from quant_fund_agent.data import usable_fields

            allowed_fields = sorted(usable_fields())
        except Exception as e:  # noqa: BLE001 — never block research on field resolution
            log.warning("could not resolve usable fields (%s) — research un-gated", e)
            allowed_fields = None

    state = FactorResearcherState(
        session_id=session_id or date.today().isoformat(),
        cutoff_date=cutoff_date,
        n_papers=n_papers,
        n_factor_ideas=n_ideas,
        ic_target_horizon=horizon,
        force_prediction_horizon=force_prediction_horizon,
        seconds_per_bar=_infer_seconds_per_bar(data_dir),
        n_tickers=n_tickers,
        paper_sample_strategy=paper_sample_strategy,
        data_dir=data_dir,
        dedup_scope=dedup_scope,
        allowed_fields=allowed_fields,
    )
    log.info("Factor research session '%s' (papers=%d, ideas=%d, IC@%d recorded, "
             "not gated; prediction horizon %s; %s data fields in scope)",
             state.session_id, n_papers, n_ideas, horizon,
             f"fixed at {horizon}" if force_prediction_horizon else "free",
             len(allowed_fields) if allowed_fields is not None else "all")
    return factor_research_graph.invoke(state)
