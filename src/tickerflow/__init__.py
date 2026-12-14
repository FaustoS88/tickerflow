"""tickerflow: async OHLCV market data from multiple free providers."""

from .errors import NoDataError, ProviderError
from .models import Candle, Candles
from .registry import INTERVALS, fetch, fetch_df, stream

__all__ = [
    "INTERVALS",
    "Candle",
    "Candles",
    "NoDataError",
    "ProviderError",
    "fetch",
    "fetch_df",
    "stream",
]
__version__ = "0.6.0"
