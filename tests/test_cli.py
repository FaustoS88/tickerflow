"""Tests for the CLI — tickerflow fetch command."""

from __future__ import annotations

import json
from dataclasses import asdict
from unittest.mock import AsyncMock, patch

import click
import pytest
from click.testing import CliRunner

from tickerflow import cli
from tickerflow.cli import main
from tickerflow.errors import NoDataError
from tickerflow.models import Candle
from tickerflow.registry import _FACTORIES, INTERVALS


def _candles(n: int = 3) -> list[Candle]:
    return [
        Candle(
            time=1_700_000_000 + i * 86_400,
            open=30_000.0 + i,
            high=30_500.0 + i,
            low=29_800.0 + i,
            close=30_200.0 + i,
            volume=100.5 + i,
        )
        for i in range(n)
    ]


@pytest.fixture()
def runner() -> CliRunner:
    return CliRunner()


# ---------------------------------------------------------------------------
# Table output (default)
# ---------------------------------------------------------------------------

def test_fetch_table_output(runner: CliRunner) -> None:
    with patch("tickerflow.cli._registry_fetch", new_callable=AsyncMock, return_value=_candles(3)):
        result = runner.invoke(main, ["fetch", "BTCUSDT", "1d", "3"])
    assert result.exit_code == 0, result.output
    assert "time (UTC)" in result.output
    assert "open" in result.output
    assert "30000" in result.output


def test_fetch_table_shows_bar_open_times_as_utc_dates(runner: CliRunner) -> None:
    with patch("tickerflow.cli._registry_fetch", new_callable=AsyncMock, return_value=_candles(2)):
        result = runner.invoke(main, ["fetch", "BTCUSDT", "1d", "2"])
    assert result.exit_code == 0, result.output
    lines = result.output.strip().splitlines()
    assert len(lines[0]) == len(lines[1])
    assert lines[1].startswith("2023-11-14 22:13  ")
    assert lines[2].startswith("2023-11-15 22:13  ")
    assert "1700000000" not in result.output


def test_fetch_table_shows_seconds_for_second_bars(runner: CliRunner) -> None:
    with patch("tickerflow.cli._registry_fetch", new_callable=AsyncMock, return_value=_candles(1)):
        result = runner.invoke(main, ["fetch", "BTCUSDT", "5s", "1"])
    assert result.exit_code == 0, result.output
    assert result.output.strip().splitlines()[1].startswith("2023-11-14 22:13:20  ")


def test_fetch_csv_output(runner: CliRunner) -> None:
    with patch("tickerflow.cli._registry_fetch", new_callable=AsyncMock, return_value=_candles(2)):
        result = runner.invoke(main, ["fetch", "BTCUSDT", "1d", "2", "--csv"])
    assert result.exit_code == 0, result.output
    lines = [line for line in result.output.strip().splitlines() if line]
    assert lines[0] == "time,open,high,low,close,volume"
    assert len(lines) == 3  # header + 2 rows


def test_fetch_json_output(runner: CliRunner) -> None:
    with patch("tickerflow.cli._registry_fetch", new_callable=AsyncMock, return_value=_candles(2)):
        result = runner.invoke(main, ["fetch", "BTCUSDT", "1d", "2", "--json"])
    assert result.exit_code == 0, result.output
    assert json.loads(result.stdout)[1] == {
        "time": 1_700_086_400,
        "open": 30_001.0,
        "high": 30_501.0,
        "low": 29_801.0,
        "close": 30_201.0,
        "volume": 101.5,
    }


# ---------------------------------------------------------------------------
# --provider flag
# ---------------------------------------------------------------------------

def test_fetch_with_valid_provider(runner: CliRunner) -> None:
    with patch(
        "tickerflow.cli._registry_fetch", new_callable=AsyncMock, return_value=_candles(2)
    ) as fetch:
        result = runner.invoke(main, ["fetch", "BTCUSDT", "1d", "2", "--provider", "Kraken"])
    assert result.exit_code == 0, result.output
    assert "30000" in result.output
    assert fetch.call_args.kwargs["providers"] == ["kraken"]


def test_provider_help_lists_every_provider() -> None:
    help_text = next(p.help for p in cli.fetch.params if p.name == "provider_name")
    for name in _FACTORIES:
        assert name in help_text, name


@pytest.mark.parametrize("command", [cli.fetch, cli.chart], ids=["fetch", "chart"])
def test_help_lists_every_interval(command: click.Command) -> None:
    assert set(INTERVALS) <= set(command.help.split())


def test_fetch_with_invalid_provider(runner: CliRunner) -> None:
    with patch("tickerflow.cli.pick", return_value=["binance"]):
        result = runner.invoke(main, ["fetch", "BTCUSDT", "1d", "2", "--provider", "nonexistent"])
    assert result.exit_code != 0
    assert "not in chain" in result.output


# ---------------------------------------------------------------------------
# Error cases
# ---------------------------------------------------------------------------

def test_fetch_no_data_shows_each_reason(runner: CliRunner) -> None:
    error = NoDataError("BTCUSDT", "1d", {"binance": "HTTP 451", "kraken": "HTTP 500"})
    with patch("tickerflow.cli._registry_fetch", new_callable=AsyncMock, side_effect=error):
        result = runner.invoke(main, ["fetch", "BTCUSDT", "1d", "10"])
    assert result.exit_code != 0
    assert "no data for BTCUSDT 1d: binance: HTTP 451; kraken: HTTP 500" in result.output


def test_fetch_rejects_an_unknown_interval(runner: CliRunner) -> None:
    result = runner.invoke(main, ["fetch", "BTCUSDT", "1D", "10"])
    assert result.exit_code != 0
    assert "interval '1D' is not one of" in result.output


def test_serve_listens_on_this_machine_by_default(runner: CliRunner) -> None:
    with patch("uvicorn.run") as run:
        result = runner.invoke(main, ["serve"])
    assert result.exit_code == 0, result.output
    assert run.call_args.kwargs["host"] == "127.0.0.1"


# ---------------------------------------------------------------------------
# tickerflow stream
# ---------------------------------------------------------------------------

def _stream_of(*items: object) -> tuple[object, dict[str, object]]:
    """A stand-in for registry.stream that yields *items*, raising any exception among them."""
    called: dict[str, object] = {}

    async def fake(symbol: str, interval: str, *, providers: list[str] | None = None):  # type: ignore[no-untyped-def]
        called.update(symbol=symbol, interval=interval, providers=providers)
        for item in items:
            if isinstance(item, BaseException):
                raise item
            yield item

    return fake, called


def test_stream_prints_a_table_row_per_closed_bar(runner: CliRunner) -> None:
    fake, called = _stream_of(*_candles(2))
    with patch("tickerflow.cli._registry_stream", fake):
        result = runner.invoke(main, ["stream", "btcusdt", "1s", "--provider", "OKX"])
    assert result.exit_code == 0, result.output
    lines = result.output.splitlines()
    assert lines[1].split() == ["time", "(UTC)", "open", "high", "low", "close", "volume"]
    assert lines[2].startswith("2023-11-14 22:13:20  30000.0000  30500.0000")
    assert lines[3].startswith("2023-11-15 22:13:20  30001.0000")
    assert called == {"symbol": "BTCUSDT", "interval": "1s", "providers": ["okx"]}


def test_stream_json_prints_one_object_per_line(runner: CliRunner) -> None:
    fake, called = _stream_of(*_candles(2))
    with patch("tickerflow.cli._registry_stream", fake):
        result = runner.invoke(main, ["stream", "ETHUSDT", "--json"])
    assert result.exit_code == 0, result.output
    assert [json.loads(line) for line in result.output.splitlines()] == [
        asdict(c) for c in _candles(2)
    ]
    assert called["interval"] == "1m"


def test_stream_ctrl_c_exits_cleanly(runner: CliRunner) -> None:
    fake, _ = _stream_of(_candles(1)[0], KeyboardInterrupt())
    with patch("tickerflow.cli._registry_stream", fake):
        result = runner.invoke(main, ["stream", "BTCUSDT", "1s"])
    assert result.exit_code == 0, result.output
    assert "30000.0000" in result.output


def test_stream_reports_why_no_exchange_streams(runner: CliRunner) -> None:
    fake, _ = _stream_of(NoDataError("BTCUSDT", "1s", {"binance": "HTTP 451", "okx": "HTTP 403"}))
    with patch("tickerflow.cli._registry_stream", fake):
        result = runner.invoke(main, ["stream", "BTCUSDT", "1s"])
    assert result.exit_code == 1
    assert "binance: HTTP 451; okx: HTTP 403" in result.output


def test_stream_rejects_an_unknown_interval(runner: CliRunner) -> None:
    result = runner.invoke(main, ["stream", "BTCUSDT", "7s"])
    assert result.exit_code == 2
    assert "'7s' is not one of" in result.output
