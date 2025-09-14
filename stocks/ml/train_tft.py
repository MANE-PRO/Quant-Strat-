import os
import sys
from datetime import datetime

import django
import numpy as np
import pandas as pd

# Set up Django environment
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
os.environ.setdefault(
    "DJANGO_SETTINGS_MODULE", "backend.settings"
)  # ✅ Correct project name
django.setup()

import pathlib

import torch
from lightning import LightningModule, Trainer
from pytorch_forecasting import TemporalFusionTransformer, TimeSeriesDataSet
from pytorch_forecasting.data import GroupNormalizer, MultiNormalizer
from pytorch_forecasting.metrics import QuantileLoss
from pytorch_forecasting.models.temporal_fusion_transformer.tuning import (
    optimize_hyperparameters,
)
from sklearn.preprocessing import StandardScaler

from stocks.constants import STOCK_TO_RUN
from stocks.models import PriceData, StockFundamentals


# --------------------------------------------
# 1. Load data from the database
# --------------------------------------------
def load_tft_data(tickers):
    df_list = []
    print("Loading data for tickers: ", tickers)
    for ticker in tickers:
        prices = (
            PriceData.objects.filter(stock__ticker=ticker)
            .order_by("date")
            .values(
                "stock__ticker",
                "stock__sector",
                "stock__industry",
                "stock__market_cap_class",
                "stock__is_nifty_50",
                "stock__is_bank_nifty",
                "stock__is_fin_nifty",
                "stock__is_midcp_nifty",
                "stock__is_nifty_next_50",
                "stock__is_sensex_30",
                "stock__is_bankex_bse",
                "stock__roe_static",
                "stock__promoter_holding_pct",
                "stock__beta_static",
                "date",
                "pe_ratio_current",
                "weekday",
                "month",
                "day_of_month",
                "open",
                "high",
                "low",
                "close",
                "volume",
                "macd",
                "rsi_14",
                "volatility_5d",
            )
        )

        df = pd.DataFrame.from_records(prices)
        df = df.rename(
            columns={
                "stock__ticker": "ticker",
                "stock__sector": "sector",
                "stock__industry": "industry",
                "stock__market_cap_class": "market_cap_class",
                "stock__roe_static": "roe_static",
                "stock__promoter_holding_pct": "promoter_holding_pct",
                "stock__beta_static": "beta_static",
                "stock__is_nifty_50": "is_nifty_50",
                "stock__is_bank_nifty": "is_bank_nifty",
                "stock__is_fin_nifty": "is_fin_nifty",
                "stock__is_midcp_nifty": "is_midcp_nifty",
                "stock__is_nifty_next_50": "is_nifty_next_50",
                "stock__is_sensex_30": "is_sensex_30",
                "stock__is_bankex_bse": "is_bankex_bse",
            }
        )
        bool_cols = [
            "is_nifty_50",
            "is_bank_nifty",
            "is_fin_nifty",
            "is_midcp_nifty",
            "is_nifty_next_50",
            "is_sensex_30",
            "is_bankex_bse",
        ]
        for col in bool_cols:
            df[col] = df[col].astype(str)
        df["date"] = pd.to_datetime(df["date"])
        df = df.sort_values("date")
        df["time_idx"] = df.groupby("ticker")["date"].rank(method="first").astype(int)
        df["log_close"] = np.log(df["close"])
        df["log_open"] = np.log(df["open"])
        df["log_high"] = np.log(df["high"])
        df["log_low"] = np.log(df["low"])

        # Calculate returns for all OHLC prices
        df["returns_close_1d"] = df["close"].pct_change().fillna(0)
        df["returns_open_1d"] = df["open"].pct_change().fillna(0)
        df["returns_high_1d"] = df["high"].pct_change().fillna(0)
        df["returns_low_1d"] = df["low"].pct_change().fillna(0)

        # Calculate intraday ranges and spreads
        df["high_low_spread"] = (df["high"] - df["low"]) / df["close"]
        df["open_close_spread"] = (df["close"] - df["open"]) / df["open"]
        df["body_size"] = abs(df["close"] - df["open"]) / df["open"]
        df["weekday"] = df["weekday"].astype(str)
        df["month"] = df["month"].astype(str)
        df["day_of_month"] = df["day_of_month"].astype(str)
        scaler = StandardScaler()
        df["volume_scaled"] = scaler.fit_transform(df[["volume"]])
        df_list.append(df)

    return pd.concat(df_list).dropna().reset_index(drop=True)


# Example usage
tickers = STOCK_TO_RUN
raw_df = load_tft_data(tickers)

# --------------------------------------------
# 2. Prepare data for TFT
# --------------------------------------------
print("Preparing data for TFT")
# Define dataset parameters
max_encoder_length = 60
max_prediction_length = 7

training = TimeSeriesDataSet(
    raw_df,
    time_idx="time_idx",
    target=["log_open", "log_high", "log_low", "log_close"],  # Multi-target
    group_ids=["ticker"],
    max_encoder_length=max_encoder_length,
    max_prediction_length=max_prediction_length,
    static_categoricals=[
        "ticker",
        "sector",
        "industry",
        "market_cap_class",
        "is_nifty_50",
        "is_bank_nifty",
        "is_fin_nifty",
        "is_midcp_nifty",
        "is_nifty_next_50",
        "is_sensex_30",
        "is_bankex_bse",
    ],
    static_reals=["roe_static", "promoter_holding_pct", "beta_static"],
    time_varying_known_categoricals=["weekday", "month", "day_of_month"],
    time_varying_known_reals=["pe_ratio_current"],
    time_varying_unknown_reals=[
        "log_close",
        "log_open",
        "log_high",
        "log_low",
        "volume_scaled",
        "returns_close_1d",
        "returns_open_1d",
        "returns_high_1d",
        "returns_low_1d",
        "high_low_spread",
        "open_close_spread",
        "body_size",
        "volatility_5d",
        "macd",
        "rsi_14",
    ],
    target_normalizer=MultiNormalizer(
        [GroupNormalizer(groups=["ticker"]) for _ in range(4)]
    ),
    add_relative_time_idx=True,
    add_target_scales=True,
    add_encoder_length=True,
)

# Create dataloaders
train_dataloader = training.to_dataloader(train=True, batch_size=64, num_workers=0)

# --------------------------------------------
# 3. Train the TFT model
# --------------------------------------------
print("Training TFT model")

# Create the TFT model for multi-target quantile regression
model = TemporalFusionTransformer.from_dataset(
    training,
    learning_rate=0.03,
    hidden_size=32,  # Increased for multiple targets
    attention_head_size=2,
    dropout=0.1,
    hidden_continuous_size=16,
    output_size=[7, 7, 7, 7],  # 7 quantiles for each of 4 targets
    loss=QuantileLoss(),
    log_interval=10,
    reduce_on_plateau_patience=4,
)

# Verify the model has LightningModule methods
if not hasattr(model, "training_step") or not hasattr(model, "configure_optimizers"):
    print("Error: Model does not have required LightningModule methods")
    print(f"Model type: {type(model)}")
    print(f"Model has training_step: {hasattr(model, 'training_step')}")
    print(f"Model has configure_optimizers: {hasattr(model, 'configure_optimizers')}")
    raise TypeError("TemporalFusionTransformer must have LightningModule methods")

print("Model created successfully")

trainer = Trainer(max_epochs=30, gradient_clip_val=0.1)
print("Trainer created")
# Ensure model is a LightningModule
if not hasattr(model, "training_step"):
    print("Warning: Model may not be a proper LightningModule")
trainer.fit(model, train_dataloaders=train_dataloader)
print("Model trained")
# Save model
print("Saving TFT model")
torch.save(model.state_dict(), "tft_model.pth")
