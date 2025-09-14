import logging
import os
from datetime import datetime

import pandas as pd
import requests
from ta.momentum import rsi
from ta.trend import ema_indicator, macd_diff, sma_indicator
from ta.volatility import BollingerBands

from stocks.models import PriceData, StockFundamentals

logger = logging.getLogger(__name__)
import time

from stocks.constants import STOCK_TO_RUN

ALPHA_VANTAGE_API_KEY = "RLTS0FTM9CHD4YE5"


def populate_stock_fundamentals_for_file(df, sector):
    for _, row in df.iterrows():
        try:
            stock, created = StockFundamentals.objects.update_or_create(
                ticker=row["Ticker"],
                defaults={
                    "company_name": row["Name"],
                    "sector": sector,
                    "industry": row["Sub-Sector"],
                    "shares_outstanding_in_millions": row["Common Shares Outstanding"],
                    "latest_net_earnings_in_crores": row["Net Income"],
                    "market_cap_in_crores": row["Market Cap"],
                    "total_debt_in_crores": row["Total Debt"],
                    "debt_to_equity_static": row["Debt to Equity"],
                    "roe_static": row["Return on Equity"],
                    "promoter_holding_pct": row["Promoter Holding"],
                    "dividend_yield_pct": row["Dividend Yield"] * 100,
                    "beta_static": row["Beta"],
                },
            )
            print(f"{'Created' if created else 'Updated'}: {stock}")
        except Exception as e:
            print(f"Failed for {row['ticker']}: {e}")


def populate_stock_fundamentals_for_communication_service():
    df = pd.read_csv("./files/stock-fundamentals/communication_service.csv")
    populate_stock_fundamentals_for_file(df, "Communication Service")


def populate_stock_fundamentals_for_consumer_discretionary():
    df = pd.read_csv(
        "./files/stock-fundamentals/consumer_discretionary.csv", on_bad_lines="skip"
    )
    populate_stock_fundamentals_for_file(df, "Consumer Discretionary")


def populate_stock_fundamentals_for_consumer_staples():
    df = pd.read_csv(
        "./files/stock-fundamentals/consumer_staples.csv", on_bad_lines="skip"
    )
    populate_stock_fundamentals_for_file(df, "Consumer Staples")


def populate_stock_fundamentals_for_energy():
    df = pd.read_csv("./files/stock-fundamentals/energy.csv")
    populate_stock_fundamentals_for_file(df, "Energy")


def populate_stock_fundamentals_for_financials():
    df = pd.read_csv("./files/stock-fundamentals/financials.csv")
    populate_stock_fundamentals_for_file(df, "Financials")


def populate_stock_fundamentals_for_health_care():
    df = pd.read_csv("./files/stock-fundamentals/health_care.csv")
    populate_stock_fundamentals_for_file(df, "Health Care")


def populate_stock_fundamentals_for_industrials():
    df = pd.read_csv("./files/stock-fundamentals/industrials.csv")
    populate_stock_fundamentals_for_file(df, "Industrials")


def populate_stock_fundamentals_for_information_technology():
    df = pd.read_csv("./files/stock-fundamentals/information_technology.csv")
    populate_stock_fundamentals_for_file(df, "Information Technology")


def populate_stock_fundamentals_for_materials():
    df = pd.read_csv("./files/stock-fundamentals/materials.csv")
    populate_stock_fundamentals_for_file(df, "Materials")


def populate_stock_fundamentals_for_real_estate():
    df = pd.read_csv("./files/stock-fundamentals/real_estate.csv")
    populate_stock_fundamentals_for_file(df, "Real Estate")


def populate_stock_fundamentals_for_utilities():
    df = pd.read_csv("./files/stock-fundamentals/utilities.csv")
    populate_stock_fundamentals_for_file(df, "Utilities")


def populate_stock_fundamentals_for_all_stocks():
    populate_stock_fundamentals_for_communication_service()
    populate_stock_fundamentals_for_consumer_discretionary()
    populate_stock_fundamentals_for_consumer_staples()
    populate_stock_fundamentals_for_energy()
    populate_stock_fundamentals_for_financials()
    populate_stock_fundamentals_for_health_care()
    populate_stock_fundamentals_for_industrials()
    populate_stock_fundamentals_for_information_technology()
    populate_stock_fundamentals_for_materials()
    populate_stock_fundamentals_for_real_estate()
    populate_stock_fundamentals_for_utilities()


AV_BASE_URL = "https://www.alphavantage.co/query"


def get_av_ohlcv(ticker: str, start_date: str, end_date: str):
    url = f"{AV_BASE_URL}?function=TIME_SERIES_DAILY&symbol={ticker}.BSE&outputsize=full&apikey={ALPHA_VANTAGE_API_KEY}"
    try:
        response = requests.get(url)
        raw_data = response.json()

        if "Time Series (Daily)" not in raw_data:
            print(
                f"❌ Error fetching {ticker}: {raw_data.get('Note', raw_data.get('Error Message', 'Unknown error'))}"
            )
            return pd.DataFrame()

        data = pd.DataFrame.from_dict(
            raw_data["Time Series (Daily)"], orient="index", dtype="float"
        )
        data.index = pd.to_datetime(data.index)

        # Alpha Vantage TIME_SERIES_DAILY returns: 1. open, 2. high, 3. low, 4. close, 5. volume
        # The column names are the actual keys from the API response
        expected_columns = ["1. open", "2. high", "3. low", "4. close", "5. volume"]

        # Check if we have the expected columns
        if not all(col in data.columns for col in expected_columns):
            print(
                f"❌ Missing expected columns for {ticker}. Available: {list(data.columns)}"
            )
            return pd.DataFrame()

        # Rename columns to our standard format
        column_mapping = {
            "1. open": "OPEN",
            "2. high": "HIGH",
            "3. low": "LOW",
            "4. close": "CLOSE",
            "5. volume": "VOLUME",
        }
        data = data.rename(columns=column_mapping)
        data = data[["OPEN", "HIGH", "LOW", "CLOSE", "VOLUME"]]
        data = data.sort_index()
        data["DATE"] = data.index
        data = data[
            (data["DATE"] >= pd.to_datetime(start_date))
            & (data["DATE"] <= pd.to_datetime(end_date))
        ]

        return data.reset_index(drop=True)

    except Exception as e:
        print(f"❌ Failed to fetch Alpha Vantage data for {ticker}: {e}")
        return pd.DataFrame()


def fetch_and_store_price_data_av(
    ticker: str, stock_obj, start_date="2000-01-01", end_date=None
):
    if end_date is None:
        end_date = datetime.today().strftime("%Y-%m-%d")

    print(f"📦 Fetching data for: {ticker} from {start_date} to {end_date}")

    df = get_av_ohlcv(ticker, start_date, end_date)
    if df.empty:
        print(f"No data found for {ticker}")
        return

    # Technical indicators
    df["sma_20"] = sma_indicator(df["CLOSE"], window=20)
    df["ema_20"] = ema_indicator(df["CLOSE"], window=20)
    df["rsi_14"] = rsi(df["CLOSE"], window=14)
    df["macd"] = macd_diff(df["CLOSE"])

    bb = BollingerBands(close=df["CLOSE"], window=20, window_dev=2)
    df["bollinger_upper"] = bb.bollinger_hband()
    df["bollinger_lower"] = bb.bollinger_lband()

    for _, row in df.iterrows():
        date = row["DATE"].date() if isinstance(row["DATE"], datetime) else row["DATE"]

        if PriceData.objects.filter(stock=stock_obj, date=date).exists():
            continue

        price_obj = PriceData(
            stock=stock_obj,
            date=date,
            open=row["OPEN"],
            high=row["HIGH"],
            low=row["LOW"],
            close=row["CLOSE"],
            volume=int(row["VOLUME"]),
            sma_20=row.get("sma_20"),
            ema_20=row.get("ema_20"),
            rsi_14=row.get("rsi_14"),
            macd=row.get("macd"),
            bollinger_upper=row.get("bollinger_upper"),
            bollinger_lower=row.get("bollinger_lower"),
        )

        price_obj.save()


def populate_all_price_data(start_date="2000-01-01", end_date=None):
    if end_date is None:
        end_date = datetime.today().strftime("%Y-%m-%d")

    stocks = StockFundamentals.objects.filter(ticker__in=STOCK_TO_RUN)
    ticker_to_stock = {stock.ticker: stock for stock in stocks}

    tickers = sorted(ticker_to_stock.keys())
    print(f"✅ Starting price data download for {len(tickers)} tickers...")

    for i, ticker in enumerate(tickers, start=1):
        print(f"[{i}/{len(tickers)}] {ticker}")
        fetch_and_store_price_data_av(
            ticker, ticker_to_stock[ticker], start_date, end_date
        )
        print("finished fetching data for ", ticker)
        print("sleeping for 12 seconds")
        if i != len(tickers):  # avoid sleeping after last one
            time.sleep(12)
