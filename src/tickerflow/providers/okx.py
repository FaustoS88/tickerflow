"""OKX OHLCV provider — crypto candles via the public OKX REST API.

No API key required.
Endpoint: GET https://www.okx.com/api/v5/market/history-candles
Stream:   wss://ws.okx.com/ws/v5/business, candle channels
"""

from __future__ import annotations

import json
import re
from collections.abc import AsyncIterator

import aiohttp

from tickerflow.errors import ProviderError
from tickerflow.models import Candle
from tickerflow.providers.base import HTTP_TIMEOUT, OHLCVProvider, paginate

#: Most bars OKX returns per request
_PAGE = 300

_BASE_URL = "https://www.okx.com/api/v5/market/history-candles"
_STREAM_URL = "wss://ws.okx.com/ws/v5/business"

#: Seconds of silence before the stream pings OKX, which closes a connection after 30 s of it
_PING = 20

#: Intervals OKX's candle channels lack, built from 1s bars by the registry
_NOT_STREAMED = ("5s", "15s", "30s")

# From 6h up, the plain OKX bars open on UTC+8 boundaries; the "utc" ones on UTC
_INTERVAL_MAP: dict[str, str] = {
    "1s":  "1s",
    "5s":  "5s",
    "15s": "15s",
    "30s": "30s",
    "1m":  "1m",
    "3m":  "3m",
    "5m":  "5m",
    "15m": "15m",
    "30m": "30m",
    "1h":  "1H",
    "2h":  "2H",
    "4h":  "4H",
    "6h":  "6Hutc",
    "12h": "12Hutc",
    "1d":  "1Dutc",
    "3d":  "3Dutc",
    "1w":  "1Wutc",
    "1M":  "1Mutc",
}

_CRYPTO_RE = re.compile(r"^([A-Z]{2,})(USDT|USDC|BTC|ETH)$")


def _match(symbol: str) -> re.Match[str] | None:
    return _CRYPTO_RE.match(symbol.upper().replace("/", "").replace("-", "").strip())


def _normalise(symbol: str) -> str:
    """Convert a symbol like ``BTCUSDT`` to OKX's ``BTC-USDT`` format."""
    m = _match(symbol)
    return f"{m[1]}-{m[2]}" if m else symbol.upper()


class OKXProvider(OHLCVProvider):
    """Fetches OHLCV candles from the OKX public REST API.

    No API key required. Covers pairs quoted in USDT, USDC, BTC or ETH, and every
    interval but 8h. Requests past 300 bars (OKX's cap per call) and date ranges
    are paged back from the newest bar. Daily and longer bars open at midnight UTC.
    Closed bars stream from OKX's candle channels.

    OKX candle row format (index order):
        [ts_ms, open, high, low, close, vol, volCcy, volCcyQuote, confirm]
    """

    name = "okx"

    def supports(self, symbol: str) -> bool:
        return _match(symbol) is not None

    async def fetch(
        self,
        symbol: str,
        interval: str,
        limit: int,
    ) -> list[Candle] | None:
        candles = await self._walk(symbol, interval, limit=limit)
        return candles[-limit:] or None

    async def fetch_range(
        self,
        symbol: str,
        interval: str,
        start: int,
        end: int,
    ) -> list[Candle] | None:
        candles = await self._walk(symbol, interval, end=end - 1, start=start)
        return [c for c in candles if c.time >= start] or None

    async def stream(self, symbol: str, interval: str) -> AsyncIterator[Candle | None]:
        bar = _INTERVAL_MAP.get(interval)
        if bar is None or interval in _NOT_STREAMED:
            raise ProviderError(f"no {interval} stream")
        args = [{"channel": f"candle{bar}", "instId": _normalise(symbol)}]
        async with (
            aiohttp.ClientSession(timeout=HTTP_TIMEOUT) as session,
            session.ws_connect(_STREAM_URL, heartbeat=30) as ws,
        ):
            await ws.send_json({"op": "subscribe", "args": args})
            while True:
                try:
                    msg = await ws.receive(timeout=_PING)
                except TimeoutError:
                    await ws.send_str("ping")
                    continue
                if msg.type is not aiohttp.WSMsgType.TEXT:
                    return
                if msg.data == "pong":
                    continue
                body = json.loads(msg.data)
                if body.get("event") == "error":
                    raise ProviderError(f"API error {body.get('code')}: {body.get('msg', '')}")
                if body.get("event") == "subscribe":
                    yield None
                for row in body.get("data") or []:
                    if row[8] == "1":  # confirm: the bar is closed
                        yield Candle(
                            time=int(row[0]) // 1000,
                            open=float(row[1]),
                            high=float(row[2]),
                            low=float(row[3]),
                            close=float(row[4]),
                            volume=float(row[5]),
                        )

    async def _walk(
        self,
        symbol: str,
        interval: str,
        *,
        end: int | None = None,
        limit: int | None = None,
        start: int | None = None,
    ) -> list[Candle]:
        bar = _INTERVAL_MAP.get(interval)
        if bar is None:
            raise ProviderError(f"no {interval} bars")
        inst_id = _normalise(symbol)
        size = min(limit, _PAGE) if limit else _PAGE

        async with aiohttp.ClientSession(timeout=HTTP_TIMEOUT) as session:

            async def page(before: int | None) -> list[Candle]:
                params: dict[str, str | int] = {"instId": inst_id, "bar": bar, "limit": size}
                if before is not None:
                    # OKX returns the bars that open strictly before `after`
                    params["after"] = before * 1000 + 1
                async with session.get(_BASE_URL, params=params) as resp:
                    if resp.status != 200:
                        raise ProviderError(f"HTTP {resp.status}")
                    data = await resp.json(content_type=None)
                # OKX reports errors, a bad symbol or interval among them, with HTTP 200
                if data.get("code") != "0":
                    raise ProviderError(f"API error {data.get('code')}: {data.get('msg', '')}")
                # Newest first: reverse to oldest first
                return [
                    Candle(
                        time=int(row[0]) // 1000,  # milliseconds → seconds
                        open=float(row[1]),
                        high=float(row[2]),
                        low=float(row[3]),
                        close=float(row[4]),
                        volume=float(row[5]),
                    )
                    for row in reversed(data.get("data") or [])
                ]

            return await paginate(page, end=end, limit=limit, start=start)
