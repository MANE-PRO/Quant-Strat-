import time
from datetime import datetime, timedelta

from django.core.cache import cache
from dotenv import load_dotenv

from data.data_fetch_utils import ZerodhaOHLCFetcher
from data.models import PriceDailyOHLC


def fetch_and_store_ohlc(kite, from_date, to_date):

    # Step 1: Get all NSE EQ instruments
    nse_eq = [
        i
        for i in kite.kite.instruments("NSE")
        if i["segment"] == "NSE" and i["instrument_type"] == "EQ"
    ]

    for stock in nse_eq:
        token = stock["instrument_token"]
        symbol = stock["tradingsymbol"]
        print("Data fetching for", symbol)
        try:
            data = kite.fetch_ohlc(
                instrument_token=token,
                from_date=from_date,
                to_date=to_date,
                interval="day",
            )

            for candle in data:
                # candle format: [timestamp, open, high, low, close, volume]
                ohlc_obj, created = PriceDailyOHLC.objects.update_or_create(
                    ticker=symbol,
                    date=candle["date"].date(),
                    defaults={
                        "open": candle["open"],
                        "high": candle["high"],
                        "low": candle["low"],
                        "close": candle["close"],
                        "volume": candle["volume"],
                    },
                )
        except Exception as e:
            print(f"Error fetching {symbol}: {e}")
        time.sleep(0.5)


def fetch_test_data_from_zerodha():
    """
    Only to test correct working of ZerodhaOHLCFetcher and Zerodha Connect
    """
    access_token = cache.get("zerodha_access_token")
    print(access_token)
    kite_api = ZerodhaOHLCFetcher(access_token=access_token)  # type:ignore
    print(kite_api)
    print(kite_api.access_token, kite_api.api_key)
    from_dt = datetime.now() - timedelta(days=30)
    to_dt = datetime.now()
    ohlc = kite_api.get_ohlc_by_symbol("INFY", from_dt, to_dt, interval="day")
    for candle in ohlc:
        print(candle)


def fetch_all_daily_ohlc(start_date: str, end_date: str):
    start = datetime.strptime(start_date, "%Y-%m-%d")
    end = datetime.strptime(end_date, "%Y-%m-%d")
    access_token = cache.get("zerodha_access_token")
    kite_api = ZerodhaOHLCFetcher(access_token=access_token)  # type:ignore
    fetch_and_store_ohlc(kite_api, start, end)
