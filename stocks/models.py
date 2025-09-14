from datetime import date

from django.db import models

from stocks.constants import (
    BSE_BANKEX_TICKERS,
    FINNIFTY_TICKERS,
    MIDCPNIFTY_TICKERS,
    NIFTY_50_TICKERS,
    NIFTY_BANK_TICKERS,
    NIFTY_NEXT_50_TICKERS,
    SENSEX_TICKERS,
)


# Create your models here.
class StockFundamentals(models.Model):
    REPORT_CHOICES = [
        ("ANNUAL", "Annual"),
        ("Q1", "Quarter 1"),
        ("Q2", "Quarter 2"),
        ("Q3", "Quarter 3"),
        ("Q4", "Quarter 4"),
    ]

    ticker = models.CharField(max_length=20)
    company_name = models.CharField(max_length=128)
    sector = models.CharField(max_length=64)
    industry = models.CharField(max_length=128)
    is_nifty_50 = models.BooleanField(default=False)
    is_bank_nifty = models.BooleanField(default=False)
    is_fin_nifty = models.BooleanField(default=False)
    is_midcp_nifty = models.BooleanField(default=False)
    is_nifty_next_50 = models.BooleanField(default=False)
    is_sensex_30 = models.BooleanField(default=False)
    is_bankex_bse = models.BooleanField(default=False)

    # Static financial metrics
    shares_outstanding_in_millions = models.FloatField()
    latest_net_earnings_in_crores = models.FloatField()
    total_debt_in_crores = models.FloatField()
    debt_to_equity_static = models.FloatField()
    roe_static = models.FloatField()
    promoter_holding_pct = models.FloatField()
    dividend_yield_pct = models.FloatField()
    beta_static = models.FloatField()

    # Inferred automatically
    market_cap_in_crores = models.FloatField(default=0)
    market_cap_class = models.CharField(max_length=16, default="UNKNOWN")

    # Reporting info
    report_type = models.CharField(
        max_length=8, choices=REPORT_CHOICES, default="ANNUAL"
    )
    report_date = models.DateField(default=date.today)

    class Meta:
        unique_together = ("ticker", "report_type", "report_date")

    def save(self, *args, **kwargs):
        try:
            if self.market_cap_in_crores >= 40000:
                self.market_cap_class = "Large Cap"
            elif self.market_cap_in_crores >= 10000:
                self.market_cap_class = "Mid Cap"
            else:
                self.market_cap_class = "Small Cap"
            if self.ticker in NIFTY_50_TICKERS:
                self.is_nifty_50 = True
            if self.ticker in NIFTY_BANK_TICKERS:
                self.is_bank_nifty = True
            if self.ticker in FINNIFTY_TICKERS:
                self.is_fin_nifty = True
            if self.ticker in MIDCPNIFTY_TICKERS:
                self.is_midcp_nifty = True
            if self.ticker in NIFTY_NEXT_50_TICKERS:
                self.is_nifty_next_50 = True
            if self.ticker in SENSEX_TICKERS:
                self.is_sensex_30 = True
            if self.ticker in BSE_BANKEX_TICKERS:
                self.is_bankex_bse = True
        except Exception as e:
            print(e)

        super().save(*args, **kwargs)

    def __str__(self):
        return f"{self.ticker} - {self.report_type} ({self.report_date})"


class PriceData(models.Model):
    stock = models.ForeignKey(StockFundamentals, on_delete=models.CASCADE)
    date = models.DateField()

    # OHLCV
    open = models.FloatField()
    high = models.FloatField()
    low = models.FloatField()
    close = models.FloatField()
    volume = models.BigIntegerField()

    # Derived info
    pe_ratio_current = models.FloatField(null=True, blank=True)
    weekday = models.IntegerField(null=True, blank=True)  # 0=Mon
    day_of_month = models.IntegerField(null=True, blank=True)  # 1-31
    month = models.IntegerField(null=True, blank=True)  # 1-12
    volatility_5d = models.FloatField(null=True, blank=True)  # 5-day std of close

    # Technical indicators
    sma_20 = models.FloatField(null=True, blank=True)
    ema_20 = models.FloatField(null=True, blank=True)
    rsi_14 = models.FloatField(null=True, blank=True)
    macd = models.FloatField(null=True, blank=True)
    bollinger_upper = models.FloatField(null=True, blank=True)
    bollinger_lower = models.FloatField(null=True, blank=True)

    class Meta:
        unique_together = ("stock", "date")

    def save(self, *args, **kwargs):
        # Fill PE ratio, weekday/month, volatility
        self.weekday = self.date.weekday()
        self.day_of_month = self.date.day
        self.month = self.date.month

        # PE Ratio: close price / EPS
        try:
            latest_annual_fundamentals = (
                StockFundamentals.objects.filter(
                    ticker=self.stock.ticker, report_type="ANNUAL"
                )
                .order_by("-report_date")
                .first()
            )

            if (
                latest_annual_fundamentals
                and latest_annual_fundamentals.latest_net_earnings_in_crores > 0
            ):
                earnings_per_share = (
                    latest_annual_fundamentals.latest_net_earnings_in_crores
                    * 10**7
                    / (self.stock.shares_outstanding_in_millions * 10**6)
                )
                self.pe_ratio_current = self.close / earnings_per_share
        except Exception:
            self.pe_ratio_current = None

        # Volatility (last 5 days close std)
        try:
            past_5 = PriceData.objects.filter(
                stock=self.stock, date__lt=self.date
            ).order_by("-date")[
                :4
            ]  # Last 4 days before today

            closes = [p.close for p in past_5]
            if len(closes) == 4:
                closes.append(self.close)  # Include today
                mean = sum(closes) / 5
                self.volatility_5d = (sum([(x - mean) ** 2 for x in closes]) / 5) ** 0.5
        except Exception:
            self.volatility_5d = None

        super().save(*args, **kwargs)


class Prediction(models.Model):
    stock = models.ForeignKey(StockFundamentals, on_delete=models.CASCADE)
    prediction_date = models.DateField()  # When model made the prediction
    target_date = models.DateField()  # For which date

    q10 = models.FloatField()
    q50 = models.FloatField()
    q90 = models.FloatField()

    # Risk management
    risk_score = models.FloatField()
    downside_risk = models.FloatField()
    recommendation = models.CharField(max_length=10)  # BUY / HOLD / AVOID
    model_version = models.CharField(max_length=32, default="v1")

    class Meta:
        unique_together = ("stock", "prediction_date", "target_date", "model_version")


class TradeExecuted(models.Model):
    prediction = models.ForeignKey(Prediction, on_delete=models.CASCADE)
    trade_date = models.DateField()
    price_trade_executed = models.FloatField()
    quantity = models.IntegerField()
    trade_type = models.CharField(
        max_length=4, choices=[("BUY", "BUY"), ("SELL", "SELL")]
    )

    # Optional P&L tracking
    pnl = models.FloatField(null=True, blank=True)

    def __str__(self):
        return f"{self.trade_type} {self.quantity} on {self.trade_date}"
