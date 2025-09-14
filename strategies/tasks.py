from datetime import date
from typing import Dict, List

import pandas as pd

from data.models import PriceDailyOHLC
from stocks.constants import STOCK_TO_RUN  # List of tickers
from stocks.models import PriceData
from stocks.telegram_bot import TelegramBot

from .strategy import (
    BreakoutWithVolumeStrategy,
    MACDTrendStrategy,
    MeanReversionStrategy,
    MomentumStrategy,
    SMA_EMA_ADX_Strategy,
    SMACrossoverStrategy,
    Strategy,
    SupportReversalStrategy,
    VolumeSpikeStrategy,
)

# Initialize all strategies
ALL_STRATEGIES = [
    SMACrossoverStrategy(),
    SMA_EMA_ADX_Strategy(),
    MeanReversionStrategy(),
    MomentumStrategy(),
    VolumeSpikeStrategy(),
    BreakoutWithVolumeStrategy(),
    MACDTrendStrategy(),
    SupportReversalStrategy(),
]


def apply_strategies(stock_obj) -> List[Dict]:
    """
    Fetch price data for a stock from the PriceData model and apply strategies.
    """
    qs = PriceData.objects.filter(stock=stock_obj).order_by("date")
    if not qs.exists():
        return []

    df = pd.DataFrame.from_records(
        qs.values(
            "date",
            "open",
            "high",
            "low",
            "close",
            "volume",
            "sma_20",
            "ema_20",
            "rsi_14",
            "macd",
            "bollinger_upper",
            "bollinger_lower",
        )
    )

    results = []
    results += MomentumStrategy().generate_signals(df)
    results += MeanReversionStrategy().generate_signals(df)
    results += VolumeSpikeStrategy().generate_signals(df)
    return sorted(results, key=lambda x: x["date"])


def run_all_strategies_and_notify():
    notifier = TelegramBot()
    for stock in STOCK_TO_RUN:
        strategy_results = apply_strategies(stock)
        if strategy_results:
            latest_date = strategy_results[-1]["date"]
            relevant_signals = [s for s in strategy_results if s["date"] == latest_date]

            if relevant_signals:
                msg_lines = [f"\n📊 Strategy Signals for {stock.ticker} ({latest_date}):"]  # type: ignore
                for signal in relevant_signals:
                    line = f"- {signal['strategy']}: {signal['signal']} (Confidence: {signal['confidence']})"
                    msg_lines.append(line)
                full_message = "\n".join(msg_lines)
                notifier.send_message(full_message)


def run_all_strategy_backtests(start_date: date, end_date: date):
    """
    Runs backtest for each strategy on each ticker in STOCK_TO_RUN.
    Sends a summary message for each backtest.
    """
    for strategy in ALL_STRATEGIES:
        print(f"Running backtest for strategy: {strategy.name}")
        strategy.backtest(
            start_date=start_date,
            end_date=end_date,
            tickers=STOCK_TO_RUN,
        )


def run_all_strategy_backtests_with_threshold(start_date: date, end_date: date):
    """
    Runs backtest for each strategy on each ticker in STOCK_TO_RUN.
    Sends a summary message for each backtest.
    """
    for strategy in ALL_STRATEGIES:
        print(f"Running backtest for strategy: {strategy.name}")
        strategy.backtest_with_thresholds(
            start_date=start_date,
            end_date=end_date,
            tickers=STOCK_TO_RUN,
        )


def run_all_strategy_backtests_with_next_day_execution_and_threshold(
    start_date: date, end_date: date
):
    """
    Runs backtest for each strategy on each ticker in STOCK_TO_RUN.
    Sends a summary message for each backtest.
    """
    tickers = list(PriceDailyOHLC.objects.values_list("ticker", flat=True).distinct())
    for strategy in ALL_STRATEGIES:
        print(f"Running backtest for strategy: {strategy.name}")
        strategy.backtest_with_nextday_execution_and_thresholds(
            start_date=start_date,
            end_date=end_date,
            tickers=tickers,
        )


def generate_training_data_for_target_price(start_date: str, end_date: str):
    # Get all unique tickers from PriceDailyOHLC
    tickers = list(PriceDailyOHLC.objects.values_list("ticker", flat=True).distinct())
    Strategy.generate_all_strategy_training_data(
        start_date=start_date, end_date=end_date, tickers=tickers
    )
