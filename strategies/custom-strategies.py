from data.data_fetch_utils import (
    get_price_and_technical_data_for_ticker,
    get_price_data_for_ticker,
)

from .strategy import MomentumStrategy


class CustomMomentumStrategy(MomentumStrategy):
    def signals_with_thresholds_for_date(self, tickers: list, date: str):
        """
        Generate trading signals for a list of tickers for a specific date using the momentum strategy and threshold logic.
        - For each ticker, fetches price data up to and including the given date.
        - If the signal is 'buy' and not in position, returns 'buy'.
        - If in position, returns 'sell' if:
            - The signal is 'sell',
            - The price is up 10% from buy price,
            - The price is down 3% from buy price.
        - Otherwise, returns 'hold'.

        Args:
            tickers (list): List of stock ticker symbols.
            date (str): Date for which to generate the signal (YYYY-MM-DD).

        Returns:
            dict: {ticker: 'buy'/'sell'/'hold'}
        """
        results = {}
        for ticker in tickers:
            df = get_price_data_for_ticker(ticker, end_date=date)
            if df is None or df.empty:
                results[ticker] = "hold"
                continue
            df = self.generate_signals(df)
            in_position = False
            buy_price = None
            signal_for_date = "hold"
            for i in range(1, len(df)):
                signal = df.iloc[i]["signal"]
                today_open = df.iloc[i]["open"]
                today_date = str(df.iloc[i]["date"])
                if today_date > date:
                    break
                # Buy if signal is 'buy' and not already in position
                if not in_position and signal == "buy":
                    in_position = True
                    buy_price = today_open
                    if today_date == date:
                        signal_for_date = "buy"
                    continue
                # If in position, check for sell conditions
                if in_position:
                    change_pct = (today_open - buy_price) / buy_price * 100
                    should_sell = (
                        signal == "sell" or change_pct >= 10 or change_pct <= -3
                    )
                    if should_sell:
                        if today_date == date:
                            signal_for_date = "sell"
                        in_position = False
                        buy_price = None
            results[ticker] = signal_for_date
        return results
