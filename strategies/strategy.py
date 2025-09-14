import os
from typing import List

import numpy as np
import pandas as pd

from data.data_fetch_utils import (  # , get_price_and_technical_data_for_ticker
    get_price_data_for_ticker,
)
from data.models import PriceDailyOHLC
from portfolio.models import PortfolioStrategyBackTest
from stocks.telegram_bot import TelegramBot


class Strategy:
    def __init__(self, name: str):
        self.name = name

    def generate_signals(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Should be implemented in child strategy classes.
        Must return DataFrame with 'signal' column having values: 'buy','sell', or 'hold'
        """
        raise NotImplementedError

    def backtest(self, start_date: str, end_date: str, tickers: List[str]):
        """
        Simple Backtest
        - Buys when buy signal by strategy
        - Sells when sell signal by strategy
        """
        portfolio = PortfolioStrategyBackTest()
        final_prices = {}
        for ticker in tickers:
            df = get_price_data_for_ticker(ticker, start_date, end_date)
            if df is None or df.empty:
                continue
            df = self.generate_signals(df)
            final_prices[ticker] = df.iloc[-1]["close"]
            for i in range(1, len(df)):
                prev_signal = df.iloc[i - 1]["signal"]
                today_open = df.iloc[i]["open"]
                today_date = df.iloc[i]["date"]

                if prev_signal == "buy":
                    portfolio.buy(ticker, today_open)
                elif prev_signal == "sell":
                    portfolio.sell(ticker, today_open)

        # Liquidate remaining positions
        portfolio.liquidate_all(final_prices)
        returns = portfolio.calculate_returns()

        summary = f"\nStrategy: {self.name}\nPeriod: {start_date} to {end_date}\nFinal Returns:\n"
        for ticker, ret in returns.items():
            summary += f"{ticker}: {ret:.2f}%\n"

        TelegramBot().send_message(summary)

    def backtest_with_nextday_execution_and_thresholds(
        self, start_date: str, end_date: str, tickers: List[str]
    ):
        """
        Backtest a strategy with next-day execution, 10% upper limit, and a trailing stoploss 3% below the highest price since entry.

        - Signals are generated on the close price of each day.
        - If signal is 'buy' at close and not in position, buy at next day's open.
        - If signal is 'sell' at close and in position, sell at next day's open.
        - If next day's open is >=10% above buy price, sell at next day's open (take profit).
        - If next day's open is <= 3% below the highest price since entry, sell at next day's open (trailing stoploss).
        - At the end, liquidate any open positions at the last available close price.
        - Uses PortfolioStrategyBackTest for all portfolio and return calculations.
        - Writes results to a CSV file in the strategy_results folder.

        Args:
            start_date (str): Start date for backtest (YYYY-MM-DD)
            end_date (str): End date for backtest (YYYY-MM-DD)
            tickers (List[str]): List of stock tickers to backtest
        """
        portfolio = PortfolioStrategyBackTest()
        for ticker in tickers:
            df = get_price_data_for_ticker(ticker, start_date, end_date)
            if df is None or df.empty or len(df) < 2:
                continue
            df = self.generate_signals(df)
            in_position = False
            buy_price = None
            highest_price = None

            for i in range(1, len(df)):
                prev_signal = df.iloc[i - 1][
                    "signal"
                ]  # signal generated on previous day's close
                today_open = float(df.iloc[i]["open"])
                today_date = df.iloc[i]["date"]

                # If in position, update highest price
                if in_position:
                    if today_open > highest_price:  # type: ignore
                        highest_price = today_open
                    stoploss_price = highest_price * 0.97  # type: ignore
                    gain_pct = (today_open - buy_price) / buy_price * 100  # type: ignore

                    # Trailing stoploss: sell if today's open <= stoploss price
                    if today_open <= stoploss_price:
                        portfolio.sell(ticker, today_open)
                        in_position = False
                        buy_price = None
                        highest_price = None
                        continue

                    # Take profit: if today's open is >= 10% above buy price, sell
                    if gain_pct >= 10:
                        portfolio.sell(ticker, today_open)
                        in_position = False
                        buy_price = None
                        highest_price = None
                        continue

                # Execute sell at today's open if previous day's signal was 'sell' and in position
                if in_position and prev_signal == "sell":
                    portfolio.sell(ticker, today_open)
                    in_position = False
                    buy_price = None
                    highest_price = None
                    continue

                # Execute buy at today's open if previous day's signal was 'buy' and not in position
                if not in_position and prev_signal == "buy":
                    portfolio.buy(ticker, today_open)
                    in_position = True
                    buy_price = today_open
                    highest_price = today_open
                    continue

            # Liquidate at last close if still in position
            if in_position:
                last_close = float(df.iloc[-1]["close"])
                last_date = df.iloc[-1]["date"]
                portfolio.sell(ticker, last_close)

        returns = portfolio.calculate_returns()
        # Write results to CSV
        results_dir = os.path.join(os.path.dirname(__file__), "strategy_results")
        os.makedirs(results_dir, exist_ok=True)
        csv_path = os.path.join(
            results_dir, f"{self.name.replace(' ', '_').lower()}_returns.csv"
        )
        df_out = pd.DataFrame([{"ticker": t, "return": r} for t, r in returns.items()])
        df_out.to_csv(csv_path, index=False)

    @staticmethod
    def generate_target_price_training_data(
        strategy_cls, start_date: str, end_date: str, tickers: List[str]
    ):
        """
        Generate training data for target price prediction based on a trading strategy.

        For each ticker and for each signal generated by the strategy:
        - For a 'buy' signal, finds the best (highest) open price after the signal before a stop condition is met.
        - For a 'sell' signal, finds the best (lowest) open price after the signal before a stop condition is met.
        - The stop condition for a 'buy' is triggered if the price falls below the entry price or drops more than 3% from the best price seen so far.
        - The stop condition for a 'sell' is triggered if the price rises above the entry price or rises more than 3% from the best price seen so far.
        - Records the entry/exit date, price, best achievable price, holding/ignore period, and all technical features for each valid signal.

        The resulting rows are saved to a CSV file in the 'training_data' directory within the strategies module.

        Args:
            strategy_cls: The strategy class to instantiate and use for signal generation.
            start_date (str): Start date for data (YYYY-MM-DD).
            end_date (str): End date for data (YYYY-MM-DD).
            tickers (List[str]): List of stock tickers to process.

        Returns:
            None. Writes the training data to a CSV file.
        """
        rows = []
        strategy = strategy_cls()
        for ticker in tickers:
            df = get_price_data_for_ticker(ticker, start_date, end_date)
            if df is None or df.empty:
                continue
            df = strategy.generate_signals(df)
            df.reset_index(drop=True, inplace=True)

            for i in range(1, len(df)):
                signal = df.iloc[i - 1]["signal"]
                current_row = df.iloc[i]
                current_date = current_row["date"]
                current_price = current_row["open"]

                best_price = current_price
                period = 0

                for j in range(i + 1, len(df)):
                    future_price = df.iloc[j]["open"]
                    if signal == "buy":
                        if future_price > best_price:
                            best_price = future_price
                            period = j - i
                        elif (
                            future_price < current_price
                            or future_price < 0.97 * best_price
                        ):
                            break
                    elif signal == "sell":
                        if future_price < best_price:
                            best_price = future_price
                            period = j - i
                        elif (
                            future_price > current_price
                            or future_price > 1.03 * best_price
                        ):
                            break

                # If valid signal with better price found
                if signal == "buy" and best_price > current_price:
                    row = {
                        "ticker": ticker,
                        "signal": "buy",
                        "date": current_date,
                        "price": current_price,
                        "target_price": best_price,
                        "period": period,
                        "strategy_name": strategy.name,
                    }
                    # Add all technical/derived features
                    row.update(
                        {
                            k: current_row[k]
                            for k in df.columns
                            if k not in ["signal", "date", "open"]
                        }
                    )
                    rows.append(row)

                elif signal == "sell" and best_price < current_price:
                    row = {
                        "ticker": ticker,
                        "signal": "sell",
                        "date": current_date,
                        "price": current_price,
                        "target_price": best_price,
                        "period": period,
                        "strategy_name": strategy.name,
                    }
                    row.update(
                        {
                            k: current_row[k]
                            for k in df.columns
                            if k not in ["signal", "date", "open"]
                        }
                    )
                    rows.append(row)

        if not rows:
            print(f"No training data generated for {strategy.name}.")
            return

        # Ensure directory exists
        training_data_dir = os.path.join(os.path.dirname(__file__), "training_data")
        os.makedirs(training_data_dir, exist_ok=True)

        # Write to CSV in unified format (append if exists, else create)
        file_path = os.path.join(training_data_dir, "target_price_for_strategy.csv")
        df_out = pd.DataFrame(rows)

        if os.path.exists(file_path):
            df_out.to_csv(file_path, mode="a", header=False, index=False)
        else:
            df_out.to_csv(file_path, index=False)

        print(f"✅ Training data written for {strategy.name}: {len(rows)} rows.")

    @staticmethod
    def generate_all_strategy_training_data(
        start_date: str, end_date: str, tickers: list
    ):
        for subclass in Strategy.__subclasses__():
            Strategy.generate_target_price_training_data(
                subclass, start_date, end_date, tickers
            )


class SMACrossoverStrategy(Strategy):
    def __init__(self):
        super().__init__("SMA Crossover")

    def generate_signals(self, df):
        """
        Generate buy/sell signals based on SMA crossover:
        - Buy: 20-SMA crosses above 200-SMA (bullish)
        - Sell: 20-SMA crosses below 200-SMA (bearish)
        """
        df["sma_20"] = df["close"].rolling(window=20).mean()
        df["sma_200"] = df["close"].rolling(window=200).mean()
        df["signal"] = "hold"

        buy_signal = (df["sma_20"].shift(1) < df["sma_200"].shift(1)) & (
            df["sma_20"] > df["sma_200"]
        )
        sell_signal = (df["sma_20"].shift(1) > df["sma_200"].shift(1)) & (
            df["sma_20"] < df["sma_200"]
        )

        df.loc[buy_signal, "signal"] = "buy"
        df.loc[sell_signal, "signal"] = "sell"
        return df


class SMA_EMA_ADX_Strategy(Strategy):
    def __init__(self):
        super().__init__("SMA-EMA-ADX")

    def generate_signals(self, df):
        """
        SMA-EMA crossover with ADX confirmation:
        - Buy: EMA crosses above SMA and ADX > 20
        - Sell: EMA crosses below SMA and ADX > 20
        """
        df["sma_50"] = df["close"].rolling(window=50).mean()
        df["ema_20"] = df["close"].ewm(span=20, adjust=False).mean()

        up_move = df["high"].diff()
        down_move = -df["low"].diff()

        df["plus_dm"] = up_move.where((up_move > down_move) & (up_move > 0), 0.0)
        df["minus_dm"] = down_move.where((down_move > up_move) & (down_move > 0), 0.0)

        tr1 = df["high"] - df["low"]
        tr2 = (df["high"] - df["close"].shift()).abs()
        tr3 = (df["low"] - df["close"].shift()).abs()
        df["tr"] = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
        df["atr"] = df["tr"].rolling(14).mean()

        df["plus_di"] = 100 * (df["plus_dm"].rolling(14).mean() / df["atr"])
        df["minus_di"] = 100 * (df["minus_dm"].rolling(14).mean() / df["atr"])
        df["adx"] = (
            abs(df["plus_di"] - df["minus_di"]) / (df["plus_di"] + df["minus_di"])
        ).rolling(14).mean() * 100

        df["signal"] = "hold"
        buy_condition = (
            (df["ema_20"].shift(1) < df["sma_50"].shift(1))
            & (df["ema_20"] > df["sma_50"])
            & (df["adx"] > 20)
        )
        sell_condition = (
            (df["ema_20"].shift(1) > df["sma_50"].shift(1))
            & (df["ema_20"] < df["sma_50"])
            & (df["adx"] > 20)
        )

        df.loc[buy_condition, "signal"] = "buy"
        df.loc[sell_condition, "signal"] = "sell"
        return df


class BreakoutWithVolumeStrategy(Strategy):
    def __init__(self):
        super().__init__("Breakout with Volume")

    def generate_signals(self, df):
        df["20_high"] = df["high"].rolling(window=20).max()
        df["20_low"] = df["low"].rolling(window=20).min()
        df["avg_volume"] = df["volume"].rolling(window=20).mean()
        df["signal"] = "hold"

        breakout_up = (df["close"] > df["20_high"].shift(1)) & (
            df["volume"] > 1.5 * df["avg_volume"]
        )
        breakout_down = (df["close"] < df["20_low"].shift(1)) & (
            df["volume"] > 1.5 * df["avg_volume"]
        )

        df.loc[breakout_up, "signal"] = "buy"
        df.loc[breakout_down, "signal"] = "sell"
        return df


class SupportReversalStrategy(Strategy):
    def __init__(self):
        super().__init__("Support Reversal")

    def generate_signals(self, df):
        df["rolling_min"] = df["low"].rolling(window=5).min()
        df["rolling_max"] = df["high"].rolling(window=5).max()
        df["signal"] = "hold"

        support_bounce = (df["low"] <= df["rolling_min"].shift(1)) & (
            df["close"] > df["open"]
        )
        resistance_drop = (df["high"] >= df["rolling_max"].shift(1)) & (
            df["close"] < df["open"]
        )

        df.loc[support_bounce, "signal"] = "buy"
        df.loc[resistance_drop, "signal"] = "sell"
        return df


class MACDTrendStrategy(Strategy):
    def __init__(self):
        super().__init__("MACD Trend")

    def generate_signals(self, df):
        df["ema_12"] = df["close"].ewm(span=12, adjust=False).mean()
        df["ema_26"] = df["close"].ewm(span=26, adjust=False).mean()
        df["macd"] = df["ema_12"] - df["ema_26"]
        df["signal_line"] = df["macd"].ewm(span=9, adjust=False).mean()
        df["signal"] = "hold"

        buy = (df["macd"].shift(1) < df["signal_line"].shift(1)) & (
            df["macd"] > df["signal_line"]
        )
        sell = (df["macd"].shift(1) > df["signal_line"].shift(1)) & (
            df["macd"] < df["signal_line"]
        )

        df.loc[buy, "signal"] = "buy"
        df.loc[sell, "signal"] = "sell"
        return df


class MeanReversionStrategy(Strategy):
    def __init__(self):
        super().__init__("Mean Reversion")

    def generate_signals(self, df):
        """
        Generate signals using mean reversion logic:
        - Buy: Price is 2 standard deviations below 20-SMA
        - Sell: Price is 2 standard deviations above 20-SMA
        """
        df["mean"] = df["close"].rolling(window=20).mean()
        df["std"] = df["close"].rolling(window=20).std()
        df["upper"] = df["mean"] + 2 * df["std"]
        df["lower"] = df["mean"] - 2 * df["std"]
        df["signal"] = "hold"

        df.loc[df["close"] < df["lower"], "signal"] = "buy"
        df.loc[df["close"] > df["upper"], "signal"] = "sell"
        return df


class MomentumStrategy(Strategy):
    def __init__(self):
        super().__init__("Momentum")

    def generate_signals(self, df):
        """
        Generate signals based on momentum:
        - Buy: 3 consecutive positive returns
        - Sell: 3 consecutive negative returns
        """
        df["signal"] = "hold"
        df["return_1"] = df["close"].pct_change(1)
        df["return_2"] = df["close"].pct_change(2)
        df["return_3"] = df["close"].pct_change(3)

        df["positive_momentum"] = (
            (df["return_1"] > 0) & (df["return_2"] > 0) & (df["return_3"] > 0)
        )
        df["negative_momentum"] = (
            (df["return_1"] < 0) & (df["return_2"] < 0) & (df["return_3"] < 0)
        )

        df.loc[df["positive_momentum"], "signal"] = "buy"
        df.loc[df["negative_momentum"], "signal"] = "sell"
        return df


class VolumeSpikeStrategy(Strategy):
    def __init__(self):
        super().__init__("Volume Spike")

    def generate_signals(self, df):
        """
        Signal generation based on volume spikes:
        - Buy: Volume > 2x 20-day avg and bullish candle
        - Sell: Volume > 2x 20-day avg and bearish candle
        """
        df["avg_volume"] = df["volume"].rolling(window=20).mean()
        df["signal"] = "hold"

        bullish = df["close"] > df["open"]
        bearish = df["close"] < df["open"]
        spike = df["volume"] > 2 * df["avg_volume"]

        df.loc[spike & bullish, "signal"] = "buy"
        df.loc[spike & bearish, "signal"] = "sell"
        return df
