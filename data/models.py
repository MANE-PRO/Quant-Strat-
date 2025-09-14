from django.db import models


class BaseOHLC(models.Model):
    """
    Base model for OHLC data.
    """

    ticker = models.CharField(max_length=40)
    open = models.DecimalField(max_digits=10, decimal_places=2)
    high = models.DecimalField(max_digits=10, decimal_places=2)
    low = models.DecimalField(max_digits=10, decimal_places=2)
    close = models.DecimalField(max_digits=10, decimal_places=2)
    volume = models.BigIntegerField()

    class Meta:
        abstract = True  # This makes it a superclass, not a database table


class PriceDailyOHLC(BaseOHLC):
    """
    Daily OHLC data.
    """

    date = models.DateField()

    class Meta:
        unique_together = ("ticker", "date")
        ordering = ["-date"]


class PriceIntradayOHLC(BaseOHLC):
    """
    Intraday OHLC data.
    """

    timestamp = models.DateTimeField()
    interval = models.CharField(max_length=10)  # e.g. "1m", "5m", etc.

    class Meta:
        unique_together = ("ticker", "timestamp", "interval")
        ordering = ["-timestamp"]


class PriceTick(models.Model):
    """
    Tick data for high frequency if required.
    """

    ticker = models.CharField(max_length=10)
    timestamp = models.DateTimeField()
    price = models.DecimalField(max_digits=10, decimal_places=2)
    volume = models.BigIntegerField(null=True, blank=True)

    class Meta:
        indexes = [models.Index(fields=["ticker", "timestamp"])]
        ordering = ["-timestamp"]
