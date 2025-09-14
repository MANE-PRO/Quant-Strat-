import datetime
import os
from pathlib import Path

import pandas as pd
from dotenv import load_dotenv
from kiteconnect import KiteConnect, KiteTicker

from .models import PriceDailyOHLC

# Load environment variables from .env file
# This will always resolve to the project root .env
env_path = (Path(__file__).parent.parent.parent / ".env").resolve()
load_dotenv(env_path)


class ZerodhaOHLCFetcher:
    def __init__(self, api_key: str = os.getenv("ZERODHA_CONNECT_API_KEY"), api_secret: str = os.getenv("ZERODHA_CONNECT_API_SECRET"), access_token: str = None):  # type: ignore
        self.api_key = api_key
        self.api_secret = api_secret
        self.access_token = access_token
        self.kite = KiteConnect(api_key=self.api_key)

        if access_token:
            self.kite.set_access_token(access_token)

    def generate_session(self, request_token: str) -> dict:
        """
        Generates access token using request token.
        """
        data = self.kite.generate_session(request_token, api_secret=self.api_secret)
        self.access_token = data["access_token"]  # type: ignore
        self.kite.set_access_token(self.access_token)
        return data  # type: ignore

    def get_instrument_token(self, trading_symbol: str, exchange: str = "NSE") -> int:
        """
        Returns instrument token for a given trading symbol.
        """
        instruments = self.kite.instruments(exchange)
        for instrument in instruments:
            if instrument["tradingsymbol"] == trading_symbol:
                return instrument["instrument_token"]
        raise ValueError(f"Instrument {trading_symbol} not found on {exchange}")

    def fetch_ohlc(
        self,
        instrument_token: int,
        from_date: datetime.datetime,
        to_date: datetime.datetime,
        interval: str = "day",
    ) -> list:
        """
        Fetches OHLC data for the given instrument.
        """
        return self.kite.historical_data(instrument_token, from_date, to_date, interval)

    def get_ohlc_by_symbol(
        self,
        trading_symbol: str,
        from_date: datetime.datetime,
        to_date: datetime.datetime,
        interval: str = "day",
        exchange: str = "NSE",
    ) -> list:
        """
        A wrapper to get OHLC using symbol name.
        """
        token = self.get_instrument_token(trading_symbol, exchange)
        return self.fetch_ohlc(token, from_date, to_date, interval)


def get_price_data_for_ticker(
    ticker: str, start_date: str, end_date: str
) -> pd.DataFrame:
    """
    Fetch OHLCV data for a given ticker and date range from PriceDailyOHLC.

    Args:
        ticker (str): Stock ticker symbol.
        start_date (str): Start date in 'YYYY-MM-DD' format.
        end_date (str): End date in 'YYYY-MM-DD' format.

    Returns:
        pd.DataFrame: DataFrame with columns [date, open, high, low, close, volume].
    """
    qs = PriceDailyOHLC.objects.filter(
        ticker=ticker, date__gte=start_date, date__lte=end_date
    ).order_by("date")
    df = pd.DataFrame.from_records(
        qs.values("date", "open", "high", "low", "close", "volume")
    )
    return df
