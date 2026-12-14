"""Tests for stream() — websockets answered by a local server, the providers' APIs stubbed."""

from __future__ import annotations

import asyncio
import contextlib
import gc
import json
import logging
from collections.abc import AsyncIterator

import aiohttp
import pytest
from aiohttp import WSMsgType, web

from tickerflow import NoDataError, stream
from tickerflow.errors import ProviderError
from tickerflow.models import Candle
from tickerflow.providers import binance, okx
from tickerflow.providers.binance import BinanceProvider
from tickerflow.providers.okx import OKXProvider

HOLD = "hold"  # keep the connection open until the client leaves
REFUSE = "refuse"  # answer the handshake with HTTP 503


class Exchange:
    """A websocket path on the local server; each connection plays the next script, then closes."""

    def __init__(self, *, answers: bool = False) -> None:
        self.answers = answers  # wait for the client's first message, as OKX waits for a subscribe
        self.scripts: list[list[object] | str] = []
        self.received: list[str] = []
        self.connections = 0

    async def handle(self, request: web.Request) -> web.StreamResponse:
        self.connections += 1
        script = self.scripts.pop(0) if self.scripts else [HOLD]
        if script == REFUSE:
            return web.Response(status=503)
        ws = web.WebSocketResponse()
        await ws.prepare(request)
        if self.answers:
            self.received.append((await ws.receive()).data)

        async def read() -> None:
            async for msg in ws:
                if msg.type is WSMsgType.TEXT:
                    self.received.append(msg.data)

        reader = asyncio.create_task(read())
        for item in script:
            if item == HOLD:
                await reader
            elif isinstance(item, float):
                await asyncio.sleep(item)
            else:
                await ws.send_str(json.dumps(item))
        reader.cancel()
        await ws.close()
        return ws


@pytest.fixture()
async def exchanges(monkeypatch: pytest.MonkeyPatch) -> AsyncIterator[dict[str, Exchange]]:
    """Binance and OKX websockets on a local server, the stream's retries without waiting."""
    found = {"binance": Exchange(), "okx": Exchange(answers=True)}
    app = web.Application()
    app.router.add_get("/binance/{stream}", found["binance"].handle)
    app.router.add_get("/okx", found["okx"].handle)
    runner = web.AppRunner(app)
    await runner.setup()
    site = web.TCPSite(runner, "127.0.0.1", 0)
    await site.start()
    port = site._server.sockets[0].getsockname()[1]  # type: ignore[union-attr]
    monkeypatch.setattr(binance, "_STREAM_URL", f"ws://127.0.0.1:{port}/binance")
    monkeypatch.setattr(okx, "_STREAM_URL", f"ws://127.0.0.1:{port}/okx")
    monkeypatch.setattr("tickerflow.registry._RETRY", (0.0, 0.0))
    yield found
    await runner.cleanup()


def _candle(t: int) -> Candle:
    return Candle(t, 1.0, 2.0, 0.5, 1.5, 3.0)


def _kline(
    t: int,
    *,
    closed: bool = True,
    o: float = 1.0,
    h: float = 2.0,
    low: float = 0.5,
    c: float = 1.5,
    v: float = 3.0,
) -> dict[str, object]:
    k = {
        "t": t * 1000,
        "o": str(o),
        "h": str(h),
        "l": str(low),
        "c": str(c),
        "v": str(v),
        "x": closed,
    }
    return {"e": "kline", "s": "BTCUSDT", "k": k}


def _okx_row(t: int, confirm: str = "1", close: str = "1.5") -> dict[str, object]:
    return {"arg": {}, "data": [[str(t * 1000), "1", "2", "0.5", close, "3", "3", "3", confirm]]}


def _api(
    monkeypatch: pytest.MonkeyPatch,
    cls: type,
    newest: int,
    step: int = 1,
    missed: list[Candle] | Exception | None = None,
) -> list[tuple[object, ...]]:
    """Stub *cls*'s API: its newest bar opens at *newest* and is still open; date ranges answer
    *missed* (or raise it). Returns the date ranges asked for."""
    asked: list[tuple[object, ...]] = []

    async def fetch(self: object, symbol: str, interval: str, limit: int) -> list[Candle]:
        return [_candle(newest - step), _candle(newest)]

    async def fetch_range(
        self: object, symbol: str, interval: str, start: int, end: int
    ) -> list[Candle]:
        asked.append((symbol, interval, start, end))
        if isinstance(missed, Exception):
            raise missed
        return list(missed or [])

    monkeypatch.setattr(cls, "fetch", fetch)
    monkeypatch.setattr(cls, "fetch_range", fetch_range)
    return asked


async def _take(n: int, *args: object, **kwargs: object) -> list[Candle]:
    out: list[Candle] = []
    async with asyncio.timeout(5), contextlib.aclosing(stream(*args, **kwargs)) as bars:  # type: ignore[arg-type]
        async for c in bars:
            out.append(c)
            if len(out) == n:
                break
    return out


def test_stream_urls_are_the_exchanges() -> None:
    assert binance._STREAM_URL == "wss://stream.binance.com:9443/ws"
    assert okx._STREAM_URL == "wss://ws.okx.com/ws/v5/business"


async def test_binance_yields_each_bar_once_it_is_closed(
    exchanges: dict[str, Exchange], monkeypatch: pytest.MonkeyPatch
) -> None:
    asked = _api(monkeypatch, BinanceProvider, newest=101)
    exchanges["binance"].scripts = [
        [_kline(101, closed=False), _kline(101, o=10, h=12, low=9, c=11, v=4), _kline(102), HOLD]
    ]
    bars = await _take(2, "BTCUSDT", "1s")
    assert bars == [Candle(101, 10.0, 12.0, 9.0, 11.0, 4.0), _candle(102)]
    assert asked == []


async def test_leaving_the_stream_closes_its_websocket_at_once(
    exchanges: dict[str, Exchange], monkeypatch: pytest.MonkeyPatch
) -> None:
    _api(monkeypatch, BinanceProvider, newest=101)
    exchanges["binance"].scripts = [[_kline(102), HOLD]]
    await _take(1, "BTCUSDT", "1s")
    still_open = [
        o
        for o in gc.get_objects()
        if isinstance(o, aiohttp.ClientWebSocketResponse) and not o.closed
    ]
    assert still_open == []


async def test_bars_that_close_before_the_first_websocket_bar_come_from_the_api(
    exchanges: dict[str, Exchange], monkeypatch: pytest.MonkeyPatch
) -> None:
    asked = _api(monkeypatch, BinanceProvider, newest=101, missed=[_candle(101), _candle(102)])
    exchanges["binance"].scripts = [[_kline(103), HOLD]]
    bars = await _take(3, "BTCUSDT", "1s")
    assert [c.time for c in bars] == [101, 102, 103]
    assert asked == [("BTCUSDT", "1s", 101, 103)]


async def test_after_a_drop_it_reconnects_to_the_same_exchange_and_fills_the_gap(
    exchanges: dict[str, Exchange], monkeypatch: pytest.MonkeyPatch
) -> None:
    # The API's answer reaches past the gap on both sides: only the missed bars are yielded
    missed = [_candle(t) for t in range(102, 108)]
    asked = _api(monkeypatch, BinanceProvider, newest=101, missed=missed)
    _api(monkeypatch, OKXProvider, newest=101)
    exchanges["binance"].scripts = [[_kline(101), _kline(102)], REFUSE, [_kline(106), HOLD]]
    bars = await _take(6, "BTCUSDT", "1s")
    assert [c.time for c in bars] == [101, 102, 103, 104, 105, 106]
    assert asked == [("BTCUSDT", "1s", 103, 106)]
    assert exchanges["binance"].connections == 3
    assert exchanges["okx"].connections == 0


async def test_a_broken_message_mid_stream_raises_instead_of_switching_exchanges(
    exchanges: dict[str, Exchange], monkeypatch: pytest.MonkeyPatch
) -> None:
    _api(monkeypatch, BinanceProvider, newest=101)
    _api(monkeypatch, OKXProvider, newest=101)
    exchanges["binance"].scripts = [[_kline(102), {"e": "kline"}, HOLD]]
    bars: list[Candle] = []
    with pytest.raises(KeyError):
        async with asyncio.timeout(5), contextlib.aclosing(stream("BTCUSDT", "1s")) as feed:
            async for c in feed:
                bars.append(c)
    assert [c.time for c in bars] == [102]
    assert exchanges["okx"].connections == 0


async def test_a_gap_the_api_cannot_fill_is_logged_and_skipped(
    exchanges: dict[str, Exchange],
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    _api(monkeypatch, BinanceProvider, newest=101, missed=ProviderError("HTTP 451"))
    exchanges["binance"].scripts = [[_kline(101)], [_kline(104), HOLD]]
    with caplog.at_level(logging.WARNING, logger="tickerflow.registry"):
        bars = await _take(2, "BTCUSDT", "1s")
    assert [c.time for c in bars] == [101, 104]
    assert (
        "binance BTCUSDT 1s bars that open after 101 and before 104 are missing: HTTP 451"
        in caplog.text
    )


async def test_bars_the_api_does_not_have_are_logged(
    exchanges: dict[str, Exchange],
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    _api(monkeypatch, BinanceProvider, newest=101, missed=[_candle(103)])
    exchanges["binance"].scripts = [[_kline(101)], [_kline(105), HOLD]]
    with caplog.at_level(logging.WARNING, logger="tickerflow.registry"):
        bars = await _take(3, "BTCUSDT", "1s")
    assert [c.time for c in bars] == [101, 103, 105]
    assert "bars that open after 101 and before 105 are missing: the API has fewer" in caplog.text


async def test_5s_bars_are_built_from_all_their_seconds(
    exchanges: dict[str, Exchange], monkeypatch: pytest.MonkeyPatch
) -> None:
    # 100 is open when the stream starts and 110 misses a second: both come from the API
    asked = _api(
        monkeypatch, BinanceProvider, newest=100, step=5, missed=[_candle(100), _candle(110)]
    )
    seconds = [_kline(t, o=t, h=t + 0.5, low=t - 0.5, c=t + 0.25, v=1) for t in range(103, 120)]
    del seconds[112 - 103]
    exchanges["binance"].scripts = [[*seconds, HOLD]]
    bars = await _take(4, "BTCUSDT", "5s")
    assert [c.time for c in bars] == [100, 105, 110, 115]
    assert bars[1] == Candle(105, 105.0, 109.5, 104.5, 109.25, 5.0)
    assert asked == [("BTCUSDT", "5s", 96, 105), ("BTCUSDT", "5s", 106, 115)]


async def test_okx_takes_over_when_binance_does_not_connect(
    exchanges: dict[str, Exchange],
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    _api(monkeypatch, OKXProvider, newest=101)
    exchanges["binance"].scripts = [REFUSE]
    exchanges["okx"].scripts = [
        [{"event": "subscribe"}, _okx_row(101, "0", "1.9"), _okx_row(101), _okx_row(102), HOLD]
    ]
    with caplog.at_level(logging.WARNING, logger="tickerflow.registry"):
        bars = await _take(2, "BTCUSDT", "1s")
    assert bars == [_candle(101), _candle(102)]
    assert "provider binance cannot stream BTCUSDT 1s: 503" in caplog.text
    assert json.loads(exchanges["okx"].received[0]) == {
        "op": "subscribe",
        "args": [{"channel": "candle1s", "instId": "BTC-USDT"}],
    }


async def test_okx_is_pinged_when_it_is_quiet(
    exchanges: dict[str, Exchange], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(okx, "_PING", 0.05)
    _api(monkeypatch, OKXProvider, newest=101)
    exchanges["okx"].scripts = [[{"event": "subscribe"}, 0.3, _okx_row(102), HOLD]]
    await _take(1, "BTCUSDT", "1s", providers=["okx"])
    assert "ping" in exchanges["okx"].received


async def test_no_exchange_that_streams_raises_with_their_reasons(
    exchanges: dict[str, Exchange], monkeypatch: pytest.MonkeyPatch
) -> None:
    async def unknown(self: object, symbol: str, interval: str, limit: int) -> None:
        raise ProviderError("HTTP 400")

    monkeypatch.setattr(BinanceProvider, "fetch", unknown)
    exchanges["binance"].scripts = [[HOLD]]
    exchanges["okx"].scripts = [[{"event": "error", "code": "60018", "msg": "doesn't exist"}, HOLD]]
    with pytest.raises(NoDataError) as e:
        await _take(1, "XYZUSDT", "1s")
    assert e.value.reasons == {"binance": "HTTP 400", "okx": "API error 60018: doesn't exist"}


async def test_providers_without_a_websocket_do_not_stream() -> None:
    with pytest.raises(NoDataError) as e:
        await _take(1, "BTCUSDT", "1m", providers=["kraken"])
    assert e.value.reasons == {"kraken": "does not stream"}


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"interval": "7s"}, "interval '7s' is not one of"),
        ({"providers": "binance"}, "providers takes a non-empty list"),
        ({"providers": ["nope"]}, "unknown provider 'nope'"),
    ],
)
async def test_invalid_arguments_raise_value_error(kwargs: dict[str, object], message: str) -> None:
    with pytest.raises(ValueError, match=message):
        await _take(1, "BTCUSDT", **kwargs)
