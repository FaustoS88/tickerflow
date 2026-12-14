"""Shared fixtures: the exchange providers talk to a local server instead of the network."""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

import pytest

from tests.upstream import Upstream
from tickerflow.providers import binance, coingecko, kraken, kucoin, okx


@pytest.fixture(scope="session")
def _server() -> Iterator[Upstream]:
    server = Upstream()
    server.start()
    yield server
    server.stop()


@pytest.fixture(autouse=True)
def _cache_folder(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Downloaded files go to a folder of the test's own, never to the user's cache."""
    monkeypatch.setenv("TICKERFLOW_CACHE_DIR", str(tmp_path / "cache"))


@pytest.fixture()
def upstream(_server: Upstream, monkeypatch: pytest.MonkeyPatch) -> Upstream:
    """The local server with no replies set, and the exchange URLs pointed at it."""
    _server.reset()
    monkeypatch.setattr(binance, "_KLINES_URL", f"{_server.url}/binance/klines")
    monkeypatch.setattr(binance, "_DAILY_URL", f"{_server.url}/binance-files")
    monkeypatch.setattr(kraken, "_BASE_URL", f"{_server.url}/kraken/OHLC")
    monkeypatch.setattr(kucoin, "_BASE_URL", f"{_server.url}/kucoin/candles")
    monkeypatch.setattr(okx, "_BASE_URL", f"{_server.url}/okx/history-candles")
    monkeypatch.setattr(coingecko, "_BASE_URL", f"{_server.url}/coingecko")
    return _server
