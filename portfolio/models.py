# Create your models here.
from datetime import datetime, timedelta
from typing import Dict, List

import pandas as pd
from django.db import models


class PortfolioStrategyBackTest:
    def __init__(self):
        self.holdings = {}  # ticker -> {'quantity': float, 'buy_price': float}
        self.cash = {}  # ticker -> remaining cash (we assume 1 crore initially)
        self.total_returns = {}
        self.stoploss = (
            {}
        )  # ticker -> current stoploss (as a percentage, negative value)
        self.upper_limit = {}  # ticker -> upper limit (as a percentage, positive value)

    def initialize_ticker(self, ticker):
        self.cash[ticker] = 1_00_00_000  # 1 crore
        self.total_returns[ticker] = 0
        self.stoploss[ticker] = -3  # initial stoploss at -3%
        self.upper_limit[ticker] = 10  # upper limit fixed at 10%

    def buy(self, ticker, price):
        if ticker not in self.cash:
            self.initialize_ticker(ticker)

        if ticker in self.holdings:
            return  # Already bought, skip

        quantity = self.cash[ticker] // price
        investment = quantity * price
        self.holdings[ticker] = {"quantity": quantity, "buy_price": price}
        self.cash[ticker] -= investment

    def sell(self, ticker, price):
        if ticker not in self.holdings:
            return  # Nothing to sell

        quantity = self.holdings[ticker]["quantity"]
        proceeds = quantity * price
        self.cash[ticker] += proceeds
        del self.holdings[ticker]
        # Optionally reset stoploss and upper_limit if you want to re-initialize on next buy
        # self.stoploss[ticker] = -3
        # self.upper_limit[ticker] = 10

    def update_stoploss(self, ticker, new_stoploss):
        """Update stoploss only if new_stoploss is greater (less negative) than previous."""
        if ticker not in self.stoploss or new_stoploss > self.stoploss[ticker]:
            self.stoploss[ticker] = new_stoploss

    def liquidate_all(self, ticker_prices: Dict[str, float]):
        for ticker, data in self.holdings.items():
            price = ticker_prices.get(ticker)
            if price:
                quantity = data["quantity"]
                proceeds = quantity * price
                self.cash[ticker] += proceeds
        self.holdings = {}

    def calculate_returns(self):
        for ticker, cash in self.cash.items():
            self.total_returns[ticker] = ((cash - 1_00_00_000) / 1_00_00_000) * 100
        return self.total_returns
