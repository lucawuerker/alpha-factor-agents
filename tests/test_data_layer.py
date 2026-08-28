"""Tests for the pluggable data layer (Phase 0/2).

Covers:
- byte-identical parity between the routed ``data.load_panel`` and the legacy
  LOBSTER loader (the Phase 0 behaviour-preservation guarantee);
- settings precedence (env overrides config defaults);
- capability-tier helpers (gating + required-tier labelling).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest


def _write_lobster_dir(root: Path, symbols=("AAA", "BBB"), n: int = 24) -> Path:
    """Write a tiny LOBSTER-schema CSV tree under ``root``."""
    rng = np.random.RandomState(0)
    for sym in symbols:
        d = root / sym
        d.mkdir(parents=True)
        df = pd.DataFrame(
            {
                "date": ["2020-01-02"] * n,
                "time": [f"09:{30 + i // 60:02d}:{i % 60:02d}" for i in range(n)],
                "stock": [sym] * n,
                "trade": np.arange(n, dtype=float),
                "mid": 100 + np.arange(n, dtype=float) * 0.1,
                "midEnd": 100 + np.arange(n, dtype=float) * 0.1 + 0.05,
                "effSpread": np.full(n, 0.02),
                "orderFlow": rng.randn(n),
                "lobImb": rng.randn(n),
            }
        )
        df.to_csv(d / "data.csv", index=False)
    return root


def _isolate_ambient_config(monkeypatch, tmp_path):
    """Point QF_CONFIG_FILE at a nonexistent file so the repo-root
    ``quant.config.yaml`` (written by the setup wizard; e.g. provider=yfinance)
    cannot leak into tests that assert the pristine lobster defaults."""
    monkeypatch.setenv("QF_CONFIG_FILE", str(tmp_path / "no-such-config.yaml"))


def test_routed_load_panel_matches_legacy(tmp_path, monkeypatch):
    from quant_fund_agent.backtesting.data_loader import load_panel as legacy
    from quant_fund_agent.data import load_panel as routed
    from quant_fund_agent.data.panel import SYNTH_DEPS

    _isolate_ambient_config(monkeypatch, tmp_path)

    root = _write_lobster_dir(tmp_path / "ticker_data")
    a = legacy(str(root))
    b = routed(str(root))
    # routed adds synthesised derived fields on top of the provider's raw fields;
    # every raw field must still be byte-identical to the legacy loader.
    assert set(b) == set(a) | set(SYNTH_DEPS)
    for field in a:
        pd.testing.assert_frame_equal(a[field], b[field])
    pd.testing.assert_frame_equal(b["vwap"], (a["high"] + a["low"] + a["close"]) / 3.0)
    pd.testing.assert_frame_equal(b["returns"], a["close"].pct_change())


def test_targeted_load_synthesises_and_trims(tmp_path, monkeypatch):
    """Requesting vwap/returns loads their OHLC deps, derives them, trims output."""
    from quant_fund_agent.data import load_panel as routed

    _isolate_ambient_config(monkeypatch, tmp_path)
    root = _write_lobster_dir(tmp_path / "ticker_data")
    panel = routed(str(root), fields=["vwap", "returns", "close"])
    assert set(panel) == {"vwap", "returns", "close"}  # high/low loaded as deps, trimmed out
    pd.testing.assert_frame_equal(panel["returns"], panel["close"].pct_change())


def test_settings_env_override(monkeypatch, tmp_path):
    from quant_fund_agent.config import get_settings

    _isolate_ambient_config(monkeypatch, tmp_path)
    monkeypatch.setenv("DATA_DIR", "/some/where")
    monkeypatch.setenv("ARCHITECT_N_TICKERS", "7")
    s = get_settings()
    assert s.data.provider == "lobster"
    assert s.data.data_dir == "/some/where"
    assert s.data.n_tickers == 7


def test_with_data_overrides_keeps_none_untouched():
    from quant_fund_agent.config import Settings

    s = Settings()
    s.data.n_tickers = 5
    s2 = s.with_data_overrides(data_dir="X", n_tickers=None)
    assert s2.data.data_dir == "X"
    assert s2.data.n_tickers == 5  # None override does not clobber


def test_lobster_provider_capabilities():
    from quant_fund_agent.config import Settings
    from quant_fund_agent.data.providers.lobster import LobsterProvider

    fields = LobsterProvider(Settings()).available_fields()
    assert {"close", "volume", "effSpread", "orderFlow"} <= fields
    assert "sector" not in fields  # LOBSTER has no fundamental classification data


@pytest.mark.parametrize(
    "inputs,expected",
    [
        (["close", "high", "low"], "standard"),
        (["close", "vwap"], "standard"),
        (["close", "cap"], "fundamental"),
        (["orderFlow", "close"], "microstructure"),
    ],
)
def test_required_tier(inputs, expected):
    from quant_fund_agent.data.tiers import required_tier

    assert required_tier(inputs) == expected


def test_is_compatible_synthesizes_vwap_and_returns():
    from quant_fund_agent.data.tiers import TIERS, is_compatible

    std = TIERS["standard"]
    assert is_compatible(["close", "vwap", "returns"], std)
    assert is_compatible(["open", "high", "low", "close", "volume"], std)
    assert not is_compatible(["orderFlow"], std)
    assert not is_compatible(["sector"], std)


# ── frequency-aware annualisation (Phase 1) ─────────────────────────────────

def test_frequency_inference_reproduces_lobster_defaults():
    """10-sec bars must infer the exact legacy 2340/day, 589680/yr values."""
    from quant_fund_agent.data.frequency import (
        DEFAULT_BARS_PER_DAY,
        DEFAULT_BARS_PER_YEAR,
        bars_per_day_from_index,
        periods_per_year_from_index,
    )

    idx = pd.date_range("2020-01-01", periods=5000, freq="10s")
    assert bars_per_day_from_index(idx) == DEFAULT_BARS_PER_DAY == 2340
    assert periods_per_year_from_index(idx) == DEFAULT_BARS_PER_YEAR


def test_frequency_inference_daily_and_minute():
    from quant_fund_agent.data.frequency import (
        bars_per_day_from_index,
        periods_per_year_from_index,
    )

    daily = pd.bdate_range("2020-01-01", periods=300)
    assert bars_per_day_from_index(daily) == 1
    assert periods_per_year_from_index(daily) == 252
    assert periods_per_year_from_index(daily, "crypto") == 365

    minute = pd.date_range("2020-01-01 09:30", periods=2000, freq="1min")
    assert bars_per_day_from_index(minute) == 390


def test_frequency_inference_short_series_falls_back():
    from quant_fund_agent.data.frequency import (
        DEFAULT_BARS_PER_DAY,
        bars_per_day_from_index,
    )

    assert bars_per_day_from_index(pd.DatetimeIndex(["2020-01-01"])) == DEFAULT_BARS_PER_DAY


# ── capability gating (Phase 2) ─────────────────────────────────────────────

def test_compatible_factors_filters_by_provider_fields():
    from quant_fund_agent.data.tiers import TIERS, compatible_factors

    records = [
        {"id": "f_ohlcv", "required_inputs": ["close", "high", "low", "volume"]},
        {"id": "f_micro", "required_inputs": ["orderFlow", "volume"]},
        {"id": "f_vwap", "required_inputs": ["vwap", "close"]},  # synthesised → ok
    ]
    std = TIERS["standard"]
    keep = {r["id"] for r in compatible_factors(records, std)}
    assert keep == {"f_ohlcv", "f_vwap"}  # micro gated out on a standard provider

    full = TIERS["standard"] | TIERS["microstructure"]
    keep_full = {r["id"] for r in compatible_factors(records, full)}
    assert keep_full == {"f_ohlcv", "f_micro", "f_vwap"}  # LOBSTER-like: nothing gated


def _write_factor_db(path, records):
    import json
    path.write_text(json.dumps({"factors": records}))


def test_resolve_required_inputs_fallback_to_registry(monkeypatch):
    """A record without stored inputs resolves from the live factor class."""
    from quant_fund_agent.data.tiers import resolve_required_inputs
    from quant_fund_agent.factors import discover_factors
    from quant_fund_agent.factors.registry import get_all_factor_classes

    discover_factors()
    fid, cls = next(iter(get_all_factor_classes().items()))
    expected = list(getattr(cls, "inputs", ["close"]))
    assert resolve_required_inputs({"id": fid}) == expected


# ── Phase 3: universe / cache / yfinance provider (all offline) ─────────────

def _synthetic_ohlcv(symbol: str, n: int = 60) -> pd.DataFrame:
    idx = pd.bdate_range("2023-01-02", periods=n)
    base = 100 + np.arange(n, dtype=float)
    return pd.DataFrame(
        {"open": base, "high": base + 1, "low": base - 1,
         "close": base + 0.5, "volume": np.full(n, 1e6)},
        index=idx,
    )


def test_universe_resolution_preset_custom_and_cap():
    from quant_fund_agent.config import DataSettings
    from quant_fund_agent.data.universe import available_presets, resolve_universe

    assert {"demo", "sp100"} <= set(available_presets())
    demo = resolve_universe(DataSettings(universe_preset="demo"))
    assert "AAPL" in demo and len(demo) >= 5

    custom = resolve_universe(DataSettings(tickers=["aapl", "msft"]))
    assert custom == ["AAPL", "MSFT"]  # explicit list wins, uppercased

    capped = resolve_universe(DataSettings(universe_preset="sp100", n_tickers=4))
    assert len(capped) == 4


def test_cache_round_trip_second_call_hits_cache(tmp_path):
    from quant_fund_agent.data.cache import cached_fetch

    calls = []

    def fake_fetch(syms):
        calls.append(list(syms))
        return {s: _synthetic_ohlcv(s) for s in syms}

    kw = dict(provider="yfinance", symbols=["AAA", "BBB"],
              start="2023-01-02", end="2023-03-01", freq="1d",
              asset_class="equity", cache_dir=str(tmp_path), fetch_fn=fake_fetch)

    panel1 = cached_fetch(**kw)
    assert set(panel1) == {"open", "high", "low", "close", "volume"}
    assert list(panel1["close"].columns) == ["AAA", "BBB"]
    assert calls == [["AAA", "BBB"]]  # fetched once

    panel2 = cached_fetch(**kw)          # same range → cache hit, no fetch
    assert calls == [["AAA", "BBB"]]     # still only one fetch
    # values identical; parquet round-trip drops the index `freq` attr (harmless —
    # downstream infers frequency from spacing, not the attribute).
    pd.testing.assert_frame_equal(panel1["close"], panel2["close"], check_freq=False)


def test_yfinance_reshape_multiindex_and_single():
    from quant_fund_agent.data.providers.yfinance import _reshape

    idx = pd.bdate_range("2023-01-02", periods=5)
    # multi-ticker (yfinance group_by="ticker" shape)
    multi = pd.concat(
        {sym: _synthetic_ohlcv(sym, 5).rename(columns=str.capitalize) for sym in ["AAA", "BBB"]},
        axis=1,
    )
    out = _reshape(multi, ["AAA", "BBB"])
    assert set(out) == {"AAA", "BBB"}
    assert list(out["AAA"].columns) == ["open", "high", "low", "close", "volume"]

    # single ticker (flat columns)
    flat = _synthetic_ohlcv("AAA", 5).rename(columns=str.capitalize)
    flat.index = idx
    out1 = _reshape(flat, ["AAA"])
    assert set(out1) == {"AAA"}


def test_yfinance_provider_offline(monkeypatch, tmp_path):
    """Full panel via the yfinance provider with an injected fetch (no network)."""
    from quant_fund_agent.config import DataSettings, Settings
    from quant_fund_agent.data import load_panel
    from quant_fund_agent.data.frequency import periods_per_year_from_index
    from quant_fund_agent.data.providers.yfinance import YFinanceProvider

    monkeypatch.setattr(
        YFinanceProvider, "_fetch",
        lambda self, syms: {s: _synthetic_ohlcv(s) for s in syms},
    )
    settings = Settings(data=DataSettings(
        provider="yfinance", tickers=["AAA", "BBB"],
        start="2023-01-02", end="2023-04-01", frequency="1d",
        cache_dir=str(tmp_path),
    ))
    panel = load_panel(settings=settings)  # full load → OHLCV + synthesised
    assert {"open", "high", "low", "close", "volume", "vwap", "returns"} <= set(panel)
    assert list(panel["close"].columns) == ["AAA", "BBB"]
    pd.testing.assert_frame_equal(
        panel["vwap"], (panel["high"] + panel["low"] + panel["close"]) / 3.0)
    # daily data → 252 periods/year (frequency-aware annualisation)
    assert periods_per_year_from_index(panel["close"].index) == 252


# ── Phase 4: FMP + AlphaVantage (offline) ───────────────────────────────────

def test_all_providers_registered():
    from quant_fund_agent.data.providers import PROVIDERS

    assert {"lobster", "yfinance", "fmp", "alphavantage"} <= set(PROVIDERS)


def test_fmp_reshape_adjusted_array():
    from quant_fund_agent.data.providers.fmp import _reshape

    # FMP stable dividend-adjusted endpoint: flat array, DESC order, adj* fields.
    payload = [
        {"symbol": "AAA", "date": "2023-01-04", "adjOpen": 5, "adjHigh": 6,
         "adjLow": 4, "adjClose": 5, "volume": 100},
        {"symbol": "AAA", "date": "2023-01-03", "adjOpen": 10, "adjHigh": 11,
         "adjLow": 9, "adjClose": 10, "volume": 200},
    ]
    df = _reshape(payload)
    assert list(df.columns) == ["open", "high", "low", "close", "volume"]
    assert df.index.is_monotonic_increasing                      # sorted ascending
    assert df.loc["2023-01-04", "close"] == 5.0                  # adjClose → close
    assert df.loc["2023-01-03", "open"] == 10.0                  # adjOpen → open


def test_alphavantage_reshape_and_limit_detection():
    from quant_fund_agent.data.providers._http import RateLimited
    from quant_fund_agent.data.providers.alphavantage import _check_limits, _reshape

    payload = {"Time Series (Daily)": {
        "2023-01-03": {"1. open": "20", "2. high": "22", "3. low": "18",
                       "4. close": "20", "5. volume": "200"},
        "2023-01-04": {"1. open": "10", "2. high": "11", "3. low": "9",
                       "4. close": "10", "5. volume": "100"},
    }}
    df = _reshape(payload)
    assert list(df.columns) == ["open", "high", "low", "close", "volume"]
    assert df.index.is_monotonic_increasing
    assert df.loc["2023-01-04", "close"] == 10.0 and df.dtypes["close"] == float

    import pytest
    with pytest.raises(RateLimited):
        _check_limits({"Note": "call frequency is 5 per minute"})
    with pytest.raises(RateLimited):
        _check_limits({"Information": "25 requests per day"})
    with pytest.raises(RuntimeError):
        _check_limits({"Error Message": "Invalid API call"})


def test_fmp_provider_offline(monkeypatch, tmp_path):
    """FMP provider drives the shared ApiProvider.load flow (injected fetch)."""
    from quant_fund_agent.config import DataSettings, Settings
    from quant_fund_agent.data import load_panel
    from quant_fund_agent.data.providers.fmp import FMPProvider

    monkeypatch.setattr(
        FMPProvider, "_fetch",
        lambda self, syms: {s: _synthetic_ohlcv(s) for s in syms})
    settings = Settings(data=DataSettings(
        provider="fmp", tickers=["AAA", "BBB"],
        start="2023-01-02", end="2023-04-01", frequency="1d", cache_dir=str(tmp_path)))
    panel = load_panel(settings=settings)
    assert {"open", "high", "low", "close", "volume", "vwap", "returns"} <= set(panel)
    assert list(panel["close"].columns) == ["AAA", "BBB"]


# ── Phase 6: multi-asset (crypto / FX) ──────────────────────────────────────

def _synthetic_crypto(symbol: str, n: int = 30) -> pd.DataFrame:
    """Daily crypto OHLCV on a CONTINUOUS calendar (weekends present)."""
    idx = pd.date_range("2023-01-01", periods=n, freq="D")  # incl Sat/Sun
    base = 100 + np.arange(n, dtype=float)
    return pd.DataFrame(
        {"open": base, "high": base + 1, "low": base - 1,
         "close": base + 0.5, "volume": np.full(n, 1e6)},
        index=idx,
    )


def test_weekend_calendar_inference():
    """365 for weekend-trading (crypto) data, 252 otherwise — no asset_class needed."""
    from quant_fund_agent.data.frequency import (
        periods_per_year_from_index,
        trading_days_per_year_from_index,
    )

    crypto = pd.date_range("2023-01-01", periods=60, freq="D")     # has weekends
    equity = pd.bdate_range("2023-01-01", periods=60)              # weekdays only
    assert trading_days_per_year_from_index(crypto) == 365
    assert trading_days_per_year_from_index(equity) == 252
    # daily → 1 bar/day, so periods/year is just the trading-days
    assert periods_per_year_from_index(crypto) == 365
    assert periods_per_year_from_index(equity) == 252
    # explicit asset_class still overrides (back-compat)
    assert periods_per_year_from_index(equity, "crypto") == 365


def test_symbol_translation_per_vendor():
    from quant_fund_agent.data import symbols as s

    assert s.split_pair("BTC-USD") == ("BTC", "USD")
    with pytest.raises(ValueError):
        s.split_pair("AAPL")
    assert s.to_yfinance("BTC-USD", "crypto") == "BTC-USD"
    assert s.to_yfinance("EUR-USD", "fx") == "EURUSD=X"
    assert s.to_yfinance("AAPL", "equity") == "AAPL"
    assert s.to_fmp("BTC-USD", "crypto") == "BTCUSD"
    assert s.to_fmp("EUR-USD", "fx") == "EURUSD"
    assert s.to_alphavantage("BTC-USD", "crypto") == {"symbol": "BTC", "market": "USD"}
    assert s.to_alphavantage("EUR-USD", "fx") == {"from_symbol": "EUR", "to_symbol": "USD"}


def test_alphavantage_crypto_and_fx_reshape():
    from quant_fund_agent.data.providers.alphavantage import _reshape_crypto, _reshape_fx

    crypto = {"Time Series (Digital Currency Daily)": {
        "2024-01-02": {"1. open": "42000", "2. high": "43000", "3. low": "41000",
                       "4. close": "42500", "5. volume": "1234"},
        "2024-01-01": {"1. open": "41000", "2. high": "42000", "3. low": "40000",
                       "4. close": "41500", "5. volume": "1000"}}}
    cdf = _reshape_crypto(crypto)
    assert list(cdf.columns) == ["open", "high", "low", "close", "volume"]
    assert cdf.index.is_monotonic_increasing and float(cdf["close"].iloc[-1]) == 42500.0

    # legacy "(USD)" digital-currency format must also parse (substring matcher)
    crypto_old = {"Time Series (Digital Currency Daily)": {
        "2024-01-02": {"1a. open (USD)": "42000", "2a. high (USD)": "43000",
                       "3a. low (USD)": "41000", "4a. close (USD)": "42500",
                       "5. volume": "1234", "6. market cap (USD)": "9"}}}
    assert float(_reshape_crypto(crypto_old)["close"].iloc[0]) == 42500.0

    fx = {"Time Series FX (Daily)": {
        "2024-01-02": {"1. open": "1.10", "2. high": "1.12", "3. low": "1.09",
                       "4. close": "1.11"}}}
    fdf = _reshape_fx(fx)
    assert "volume" in fdf.columns and fdf["volume"].isna().all()  # FX has no volume


def test_fmp_raw_reshape():
    from quant_fund_agent.data.providers.fmp import _reshape_raw

    payload = [
        {"symbol": "BTCUSD", "date": "2024-01-02", "open": 42000, "high": 43000,
         "low": 41000, "close": 42500, "volume": 10},
        {"symbol": "BTCUSD", "date": "2024-01-01", "open": 41000, "high": 42000,
         "low": 40000, "close": 41500, "volume": 9},
    ]
    df = _reshape_raw(payload)
    assert list(df.columns) == ["open", "high", "low", "close", "volume"]
    assert df.index.is_monotonic_increasing and float(df["close"].iloc[0]) == 41500.0


def test_provider_asset_class_validation():
    from quant_fund_agent.config import DataSettings, Settings
    from quant_fund_agent.data.panel import get_provider

    # lobster is equity-only → asking it for crypto fails fast with a clear error
    with pytest.raises(ValueError, match="does not serve asset_class"):
        get_provider(Settings(data=DataSettings(provider="lobster", asset_class="crypto")))
    # yfinance serves crypto → instantiates fine
    prov = get_provider(Settings(data=DataSettings(provider="yfinance", asset_class="crypto")))
    assert prov.name == "yfinance"


def test_yfinance_crypto_panel_offline_annualises_365(monkeypatch, tmp_path):
    """Crypto panel (weekend bars) loads through the seam and annualises at 365."""
    from quant_fund_agent.config import DataSettings, Settings
    from quant_fund_agent.data import load_panel
    from quant_fund_agent.data.frequency import periods_per_year_from_index
    from quant_fund_agent.data.providers.yfinance import YFinanceProvider

    monkeypatch.setattr(
        YFinanceProvider, "_fetch",
        lambda self, syms: {s: _synthetic_crypto(s) for s in syms})
    settings = Settings(data=DataSettings(
        provider="yfinance", asset_class="crypto", tickers=["BTC-USD", "ETH-USD"],
        start="2023-01-01", end="2023-01-31", frequency="1d", cache_dir=str(tmp_path)))
    panel = load_panel(settings=settings)
    assert list(panel["close"].columns) == ["BTC-USD", "ETH-USD"]
    # weekend bars present → 365-day annualisation, no asset_class plumbing needed
    assert (panel["close"].index.dayofweek >= 5).any()
    assert periods_per_year_from_index(panel["close"].index) == 365


# ── research-service panel cache keyed on the full data config ───────────────

def test_research_panel_cache_keys_on_full_config(monkeypatch):
    """The IC-backtest panel cache must key on the whole effective data config.

    Keying on ``(fields, n_tickers)`` alone would hand back a stale panel after a
    provider/config switch; an identical repeated call must still hit the cache.
    """
    from quant_fund_agent.mcp import research_service as rs

    rs._PANEL_CACHE.clear()
    calls: list[str] = []

    def fake_load_panel(data_dir, fields=None, n_tickers=None, **kw):
        # The panel content depends on the *ambient* config, not just the args —
        # tag the returned panel with the active provider so callers can tell
        # two panels apart and we can assert the cache didn't serve a stale one.
        from quant_fund_agent.config import get_settings

        provider = get_settings().data.provider
        calls.append(provider)
        df = pd.DataFrame({provider: [1.0, 2.0]})
        return {"close": df}

    monkeypatch.setattr("quant_fund_agent.data.load_panel", fake_load_panel)

    monkeypatch.setenv("QF_DATA_PROVIDER", "yfinance")
    p1 = rs._load_panel_cached("ticker_data", ["close"], 5)
    p1_again = rs._load_panel_cached("ticker_data", ["close"], 5)  # identical → hit
    assert calls == ["yfinance"]            # fetched exactly once
    assert p1 is p1_again                   # same cached object reused

    # Same (fields, n_tickers) but a DIFFERENT provider → must NOT reuse the panel.
    monkeypatch.setenv("QF_DATA_PROVIDER", "fmp")
    p2 = rs._load_panel_cached("ticker_data", ["close"], 5)
    assert calls == ["yfinance", "fmp"]     # refetched on the config switch
    assert list(p2["close"].columns) == ["fmp"]  # got the new provider's panel
    assert p2 is not p1

    rs._PANEL_CACHE.clear()


# ── AlphaVantage _fetch: per-symbol resilience (mirror FMP) ──────────────────

def _av_daily_payload() -> dict:
    return {"Time Series (Daily)": {
        "2023-01-03": {"1. open": "20", "2. high": "22", "3. low": "18",
                       "4. close": "20", "5. volume": "200"},
        "2023-01-04": {"1. open": "10", "2. high": "11", "3. low": "9",
                       "4. close": "10", "5. volume": "100"}}}


def test_alphavantage_fetch_resilient_per_symbol(monkeypatch):
    """One failing symbol must not abort the whole AlphaVantage load."""
    from quant_fund_agent.config import DataSettings, Settings
    from quant_fund_agent.data.providers import alphavantage as av

    monkeypatch.setenv("ALPHAVANTAGE_API_KEY", "test-key")

    def fake_request_json(url, params, **kw):
        if params.get("symbol") == "BBB":
            raise RuntimeError("boom: bad symbol BBB")
        return _av_daily_payload()

    monkeypatch.setattr(av, "request_json", fake_request_json)

    prov = av.AlphaVantageProvider(Settings(data=DataSettings(
        provider="alphavantage", asset_class="equity")))
    out = prov._fetch(["AAA", "BBB", "CCC"])
    assert set(out) == {"AAA", "CCC"}       # BBB skipped, the others survive
    assert list(out["AAA"].columns) == ["open", "high", "low", "close", "volume"]


def test_alphavantage_fetch_rate_limit_is_fatal(monkeypatch):
    """An explicit rate-limit aborts the load (not silently skipped per symbol)."""
    from quant_fund_agent.config import DataSettings, Settings
    from quant_fund_agent.data.providers import alphavantage as av
    from quant_fund_agent.data.providers._http import RateLimited

    monkeypatch.setenv("ALPHAVANTAGE_API_KEY", "test-key")
    # AV signals throttling with a "Note" payload → _check_limits raises RateLimited.
    monkeypatch.setattr(av, "request_json",
                        lambda url, params, **kw: {"Note": "5 calls per minute"})

    prov = av.AlphaVantageProvider(Settings(data=DataSettings(
        provider="alphavantage", asset_class="equity")))
    with pytest.raises(RateLimited):
        prov._fetch(["AAA", "BBB"])
