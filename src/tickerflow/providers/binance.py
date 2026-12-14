"""Binance OHLCV provider — fetches klines from the Binance public REST API."""

from __future__ import annotations

import asyncio
import contextlib
import csv
import datetime
import hashlib
import io
import json
import os
import tempfile
import time
import zipfile
from collections.abc import AsyncIterator
from pathlib import Path

import aiohttp

from tickerflow import cache
from tickerflow.errors import ProviderError
from tickerflow.models import Candle
from tickerflow.providers.base import (
    BAR_SECONDS,
    CRYPTO_RE,
    HTTP_TIMEOUT,
    OHLCVProvider,
    aggregate,
    paginate,
)

_KLINES_URL = "https://api.binance.com/api/v3/klines"
_DAILY_URL = "https://data.binance.vision/data/spot/daily/klines"
_STREAM_URL = "wss://stream.binance.com:9443/ws"

#: Most bars Binance returns per request
_PAGE = 1000

#: Intervals Binance does not serve, built from its 1s bars
_FROM_1S = ("5s", "15s", "30s")

_DAY = 86_400

#: A past day's file takes about as long as four pages of the klines API, so shorter
#: stretches of a day come from the API unless the file is already in the cache folder
_FILE_FROM = 4 * _PAGE

#: Days fetched at once, from their files or from the API
_DOWNLOADS = 4

#: A download ends on a silent connection, not on a slow one
_FILE_TIMEOUT = aiohttp.ClientTimeout(sock_connect=10, sock_read=10)


def _day_file(ticker: str, day: int) -> str:
    """Binance's name for the 1s file of *day*, counted in days since 1970-01-01 UTC."""
    return f"{ticker}-1s-{datetime.date(1970, 1, 1) + datetime.timedelta(days=day)}.zip"


def _kept(ticker: str, day: int) -> Path | None:
    """Where the cache folder keeps the file of *day*, or None with the cache disabled."""
    folder = cache.folder()
    return folder / "binance" / _day_file(ticker, day) if folder else None


def _read_day(body: bytes) -> list[Candle]:
    """The rows of a daily kline file, whose open times are milliseconds up to 2024 and microseconds from 2025."""
    with zipfile.ZipFile(io.BytesIO(body)) as z:
        text = z.read(z.namelist()[0]).decode()
    return [
        Candle(
            time=int(r[0]) // (1000 if len(r[0]) <= 13 else 1_000_000),
            open=float(r[1]),
            high=float(r[2]),
            low=float(r[3]),
            close=float(r[4]),
            volume=float(r[5]),
        )
        for r in csv.reader(io.StringIO(text))
        if r and r[0].isdigit()  # a header row, if Binance ever adds one
    ]


async def _get(session: aiohttp.ClientSession, url: str) -> bytes | None:
    """The body at *url*, or None on 404."""
    async with session.get(url) as resp:
        if resp.status == 404:
            return None
        if resp.status != 200:
            raise ProviderError(f"HTTP {resp.status}")
        return await resp.read()


async def _daily(ticker: str, day: int) -> list[Candle] | None:
    """One UTC day of 1s bars from Binance's daily file, or None if it is not published.

    A file is checked against its ``.CHECKSUM`` and kept in the cache folder; a kept file is read
    from there.
    """
    name = _day_file(ticker, day)
    kept = _kept(ticker, day)
    if kept and kept.exists():
        try:
            return await asyncio.to_thread(_read_day, kept.read_bytes())
        except (OSError, ValueError, IndexError, zipfile.BadZipFile):
            # A damaged kept file is downloaded again
            with contextlib.suppress(OSError):
                kept.unlink()
    url = f"{_DAILY_URL}/{ticker}/1s/{name}"
    async with aiohttp.ClientSession(timeout=_FILE_TIMEOUT) as session:
        body = await _get(session, url)
        if body is None:
            return None
        checksum = await _get(session, f"{url}.CHECKSUM")
    if not checksum or hashlib.sha256(body).hexdigest() != checksum.split()[0].decode():
        raise ProviderError(f"{name} does not match its checksum")
    # Keeping the file only saves a later download, so a folder that cannot be written is skipped
    if kept:
        with contextlib.suppress(OSError):
            _keep(kept, body)
    return await asyncio.to_thread(_read_day, body)


def _keep(path: Path, body: bytes) -> None:
    """Write *body* to *path* in one step, so the day's name never holds half a file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as f:
        part = Path(f.name)
    try:
        part.write_bytes(body)
        os.replace(part, path)
    finally:
        part.unlink(missing_ok=True)


def _normalise(symbol: str) -> str:
    """Return a Binance-compatible symbol string.

    Strips slashes, hyphens, and whitespace then uppercases.
    Examples: ``BTC/USDT`` → ``BTCUSDT``, ``btc-usdt`` → ``BTCUSDT``.
    """
    return symbol.upper().replace("/", "").replace("-", "").strip()


class BinanceProvider(OHLCVProvider):
    """Fetches OHLCV klines from the Binance public REST API.

    No API key required. Covers any pair quoted in USDT, USDC, BTC, ETH,
    BNB, BUSD, or FDUSD. Requests past 1 000 bars (Binance's cap per call)
    and date ranges are paged back from the newest bar. 5s, 15s and 30s bars
    are built from 1s bars, and date ranges of them read past days from
    Binance's daily files. Closed bars stream from Binance's kline websocket.
    """

    name = "binance"

    def supports(self, symbol: str) -> bool:
        return bool(CRYPTO_RE.match(_normalise(symbol)))

    async def fetch(
        self,
        symbol: str,
        interval: str,
        limit: int,
    ) -> list[Candle] | None:
        if interval in _FROM_1S:
            n = BAR_SECONDS[interval]
            candles = aggregate(await self._walk(symbol, "1s", limit=limit * n), n)
        else:
            candles = await self._walk(symbol, interval, limit=limit)
        return candles[-limit:] or None

    async def fetch_range(
        self,
        symbol: str,
        interval: str,
        start: int,
        end: int,
    ) -> list[Candle] | None:
        if interval == "1s" or interval in _FROM_1S:
            # Whole bars, from the first opening at or after start to the last opening before end
            n = BAR_SECONDS[interval]
            first, stop = -(-start // n) * n, -(-end // n) * n
            seconds = await self._seconds(symbol, first, stop)
            candles = aggregate(seconds, n) if n > 1 else seconds
        else:
            candles = await self._walk(symbol, interval, end=end - 1, start=start)
        return [c for c in candles if c.time >= start] or None

    async def stream(self, symbol: str, interval: str) -> AsyncIterator[Candle | None]:
        if interval in _FROM_1S:
            raise ProviderError(f"no {interval} stream")
        url = f"{_STREAM_URL}/{_normalise(symbol).lower()}@kline_{interval}"
        async with (
            aiohttp.ClientSession(timeout=HTTP_TIMEOUT) as session,
            session.ws_connect(url, heartbeat=30) as ws,
        ):
            yield None
            async for msg in ws:
                if msg.type is not aiohttp.WSMsgType.TEXT:
                    return
                k = json.loads(msg.data)["k"]
                if k["x"]:  # the bar is closed and its values final
                    yield Candle(
                        time=k["t"] // 1000,
                        open=float(k["o"]),
                        high=float(k["h"]),
                        low=float(k["l"]),
                        close=float(k["c"]),
                        volume=float(k["v"]),
                    )

    async def _seconds(self, symbol: str, first: int, stop: int) -> list[Candle]:
        """The 1s bars that open in ``[first, stop)``, one UTC day at a time.

        A past day comes from its daily file when the range covers at least ``_FILE_FROM``
        seconds of it or the file is in the cache folder. The current UTC day, shorter stretches
        and days whose file is missing or fails come from the klines API.
        """
        ticker = _normalise(symbol)
        now = time.time()
        gate = asyncio.Semaphore(_DOWNLOADS)

        async def day(d: int) -> list[Candle]:
            lo, hi = max(first, d * _DAY), min(stop, (d + 1) * _DAY)
            kept = _kept(ticker, d)
            async with gate:
                if (d + 1) * _DAY <= now and (hi - lo >= _FILE_FROM or (kept and kept.exists())):
                    try:
                        bars = await _daily(ticker, d)
                    except (ProviderError, aiohttp.ClientError, TimeoutError):
                        bars = None
                    if bars is not None:
                        return [c for c in bars if lo <= c.time < hi]
                return [c for c in await self._walk(ticker, "1s", end=hi - 1, start=lo) if c.time >= lo]

        days = await asyncio.gather(*(day(d) for d in range(first // _DAY, (stop - 1) // _DAY + 1)))
        return [c for bars in days for c in bars]

    async def _walk(
        self,
        symbol: str,
        interval: str,
        *,
        end: int | None = None,
        limit: int | None = None,
        start: int | None = None,
    ) -> list[Candle]:
        if interval not in BAR_SECONDS:
            raise ProviderError(f"no {interval} bars")
        ticker = _normalise(symbol)
        size = min(limit, _PAGE) if limit else _PAGE

        # One session per call, like the other providers: nothing stays bound to a closed event loop
        async with aiohttp.ClientSession(timeout=HTTP_TIMEOUT) as session:

            async def page(before: int | None) -> list[Candle]:
                params: dict[str, str | int] = {"symbol": ticker, "interval": interval, "limit": size}
                if before is not None:
                    params["endTime"] = before * 1000 + 999
                async with session.get(_KLINES_URL, params=params) as resp:
                    if resp.status != 200:
                        raise ProviderError(f"HTTP {resp.status}")
                    data = await resp.json(content_type=None)
                # Binance kline row layout (positions 0-5):
                # [open_time_ms, open, high, low, close, volume, close_time_ms, ...]
                return [
                    Candle(
                        time=int(row[0]) // 1000,  # milliseconds → seconds
                        open=float(row[1]),
                        high=float(row[2]),
                        low=float(row[3]),
                        close=float(row[4]),
                        volume=float(row[5]),
                    )
                    for row in data or []
                ]

            return await paginate(page, end=end, limit=limit, start=start)
