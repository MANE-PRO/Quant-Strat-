import os
import sys
from datetime import datetime, timedelta

import django
import numpy as np
import pandas as pd
import torch
from dotenv import load_dotenv
from pytorch_forecasting import TemporalFusionTransformer, TimeSeriesDataSet
from pytorch_forecasting.data import GroupNormalizer, MultiNormalizer
from pytorch_forecasting.metrics import QuantileLoss
from sklearn.preprocessing import StandardScaler

# Load environment variables from .env file
load_dotenv(os.path.join(os.path.dirname(__file__), "..", "..", ".env"))

# Set up Django environment
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
os.environ.setdefault("DJANGO_SETTINGS_MODULE", "backend.settings")
django.setup()

# Django imports after setup
from telegram_bot import TelegramBot

from stocks.constants import STOCK_TO_RUN
from stocks.models import PriceData


# --------------------------------------------
# 1. Load data from the database (same as training)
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

        # Log transformations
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


# Load data
tickers = STOCK_TO_RUN
raw_df = load_tft_data(tickers)

# --------------------------------------------
# 2. Create training dataset (same as training)
# --------------------------------------------
print("Preparing data for prediction")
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

# --------------------------------------------------
# Load model with same parameters as training
# --------------------------------------------------
trained_model = TemporalFusionTransformer.from_dataset(
    training,
    learning_rate=0.03,
    hidden_size=32,
    attention_head_size=2,
    dropout=0.1,
    hidden_continuous_size=16,
    output_size=[7, 7, 7, 7],  # 7 quantiles for each of 4 targets
    loss=QuantileLoss(),
    log_interval=10,
    reduce_on_plateau_patience=4,
)
trained_model.load_state_dict(torch.load("tft_model.pth"))
trained_model.eval()

# --------------------------------------------------
# Prepare prediction data for Monday
# --------------------------------------------------
print("Preparing prediction data for Monday")
raw_df["date"] = pd.to_datetime(raw_df["date"])

latest_date = raw_df.groupby("ticker")["date"].max().reset_index()
next_day_records = []

for _, row in latest_date.iterrows():
    ticker = row["ticker"]
    last_date = row["date"]
    last_row = (
        raw_df[(raw_df["ticker"] == ticker) & (raw_df["date"] == last_date)]
        .iloc[0]
        .copy()
    )

    # Create new row for Monday (next trading day)
    next_day = last_date + timedelta(days=1)

    # If next day is weekend, move to Monday
    while next_day.weekday() >= 5:  # Saturday = 5, Sunday = 6
        next_day += timedelta(days=1)

    new_row = last_row.copy()
    new_row["date"] = next_day
    new_row["log_close"] = last_row[
        "log_close"
    ]  # Use last known value for prediction row
    new_row["log_open"] = last_row["log_open"]
    new_row["log_high"] = last_row["log_high"]
    new_row["log_low"] = last_row["log_low"]

    # Set unknown values to 0
    new_row["returns_close_1d"] = 0
    new_row["returns_open_1d"] = 0
    new_row["returns_high_1d"] = 0
    new_row["returns_low_1d"] = 0
    new_row["volume_scaled"] = 0
    new_row["macd"] = 0
    new_row["rsi_14"] = 0
    new_row["volatility_5d"] = 0
    new_row["high_low_spread"] = 0
    new_row["open_close_spread"] = 0
    new_row["body_size"] = 0

    new_row["weekday"] = str(next_day.weekday())
    new_row["day_of_month"] = str(next_day.day)
    new_row["month"] = str(next_day.month)
    new_row["time_idx"] = last_row["time_idx"] + 1

    next_day_records.append(new_row)

future_df = pd.concat([raw_df, pd.DataFrame(next_day_records)], ignore_index=True)
future_df = future_df.dropna(subset=["ticker", "date"])
print(f"Added prediction data for {len(next_day_records)} tickers")

# --------------------------------------------------
# Create prediction dataset
# --------------------------------------------------
future_dataset = TimeSeriesDataSet.from_dataset(
    training, future_df, predict=True, stop_randomization=True
)
future_dataloader = future_dataset.to_dataloader(
    train=False, batch_size=64, num_workers=0
)

# --------------------------------------------------
# Generate predictions
# --------------------------------------------------
print("Generating predictions...")
result = trained_model.predict(future_dataloader, return_index=True)  # type: ignore

if hasattr(result, "output") and hasattr(result, "index"):
    pred_output = (
        result.output
    )  # shape: (n_samples, decoder_length, n_targets, n_quantiles)
    pred_index = result.index

    # Get the last decoder step (next day prediction)
    if isinstance(pred_output, list):
        # Each element is (n_samples, decoder_length, n_quantiles) for a target
        pred_output = [
            t.cpu().numpy() if hasattr(t, "cpu") else np.array(t) for t in pred_output
        ]
        print(
            "DEBUG: pred_output (list) shapes:", [t.shape for t in pred_output]
        )  # Debug print
        try:
            pred_np = np.stack(
                pred_output, axis=1
            )  # (n_samples, n_targets, n_quantiles)
            print("DEBUG: pred_np shape after stack:", pred_np.shape)  # Debug print
            # No transpose needed, shape is (n_samples, n_targets, n_quantiles)
        except Exception as e:
            print("ERROR during stack/transpose:", e)
            raise
    else:
        if hasattr(pred_output, "detach"):
            pred_np = pred_output.detach().cpu().numpy()
        else:
            try:
                pred_np = pred_output.cpu().numpy()
            except AttributeError:
                pred_np = np.array(pred_output)
        print("DEBUG: pred_np shape (non-list):", pred_np.shape)  # Debug print

    # pred_np shape: (n_samples, n_targets, n_quantiles)
    # We'll use this directly for next day prediction
    if pred_np.ndim == 3:
        # (n_samples, n_targets, n_quantiles)
        next_day_pred = pred_np  # shape: (n_samples, n_targets, n_quantiles)
        print("DEBUG: next_day_pred shape:", next_day_pred.shape)  # Debug print
    elif pred_np.ndim == 4:
        # (n_samples, decoder_length, n_targets, n_quantiles)
        next_day_pred = pred_np[
            :, -1, :, :
        ]  # shape: (n_samples, n_targets, n_quantiles)
        print(
            "DEBUG: next_day_pred shape (from 4D):", next_day_pred.shape
        )  # Debug print
    else:
        raise ValueError("Unexpected prediction output shape for quantile multi-target")

    # Quantile indices: 0.1, 0.5, 0.9 (assuming default quantiles)
    quantiles = [0.1, 0.5, 0.9]
    quantile_indices = [
        1,
        3,
        5,
    ]  # default for 7 quantiles: [0.1, 0.2, 0.3, 0.4, 0.5, 0.8, 0.9]
    quantile_labels = ["p10", "p50", "p90"]
    target_labels = ["open", "high", "low", "close"]

    # Build DataFrame for predictions
    pred_index = pred_index.reset_index(drop=True)
    pred_df = pred_index.copy()
    for t, t_label in enumerate(target_labels):
        for q_idx, q_label in zip(quantile_indices, quantile_labels):
            pred_df[f"pred_{t_label}_{q_label}"] = np.exp(next_day_pred[:, t, q_idx])

    # Get current prices for comparison
    current_prices = (
        raw_df.groupby("ticker")[["open", "high", "low", "close"]].last().reset_index()
    )
    current_prices = current_prices.rename(
        columns={
            "open": "current_open",
            "high": "current_high",
            "low": "current_low",
            "close": "current_close",
        }
    )

    # Merge predictions with current prices
    final_predictions = pred_df.merge(current_prices, on="ticker")
    final_predictions["predicted_change_pct"] = (
        (final_predictions["pred_close_p50"] - final_predictions["current_close"])
        / final_predictions["current_close"]
        * 100
    ).round(2)

    # Display results
    print("\n" + "=" * 120)
    print("📈 OHLC PREDICTIONS FOR NEXT TRADING DAY (MONDAY) WITH UNCERTAINTY")
    print("=" * 120)
    print(f"Prediction Date: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    target_date = (
        pd.to_datetime(next_day_records[0]["date"])
        if next_day_records
        else datetime.now()
    )
    print(f"Target Date: {target_date.strftime('%Y-%m-%d')} (Monday)")
    print("=" * 120)
    print(
        f"{'Ticker':<12} {'Open (p50)':<13} {'High (p50)':<13} {'Low (p50)':<13} {'Close (p50)':<13} {'Change %':<10} {'Direction':<10}"
    )
    print("-" * 120)
    for _, row in final_predictions.iterrows():

        def get_direction(change_pct):
            if change_pct > 0:
                return "🟢 UP"
            elif change_pct < 0:
                return "🔴 DOWN"
            else:
                return "➡️ FLAT"

        direction = get_direction(row["predicted_change_pct"])
        print(
            f"{row['ticker']:<12} ₹{row['pred_open_p50']:<12.2f} ₹{row['pred_high_p50']:<12.2f} "
            f"₹{row['pred_low_p50']:<12.2f} ₹{row['pred_close_p50']:<12.2f} {row['predicted_change_pct']:<10.2f} {direction}"
        )
    print("=" * 120)
    print(f"Total stocks analyzed: {len(final_predictions)}")
    print(
        f"Stocks predicted UP: {len(final_predictions[final_predictions['predicted_change_pct'] > 0])}"
    )
    print(
        f"Stocks predicted DOWN: {len(final_predictions[final_predictions['predicted_change_pct'] < 0])}"
    )
    print("=" * 120)

    # Send to Telegram
    try:
        bot = TelegramBot()
        target_date_str = target_date.strftime("%Y-%m-%d")
        # Format message for OHLC with uncertainty
        message = f"📈 <b>OHLC PREDICTIONS FOR {target_date_str}</b>\n"
        message += f"🕐 Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n"
        message += f"📊 Total Stocks: {len(final_predictions)}\n\n"
        for _, row in final_predictions.iterrows():
            ticker = row["ticker"]
            open_p50 = row["pred_open_p50"]
            open_p10 = row["pred_open_p10"]
            open_p90 = row["pred_open_p90"]
            high_p50 = row["pred_high_p50"]
            high_p10 = row["pred_high_p10"]
            high_p90 = row["pred_high_p90"]
            low_p50 = row["pred_low_p50"]
            low_p10 = row["pred_low_p10"]
            low_p90 = row["pred_low_p90"]
            close_p50 = row["pred_close_p50"]
            close_p10 = row["pred_close_p10"]
            close_p90 = row["pred_close_p90"]
            change_pct = row["predicted_change_pct"]

            message += (
                f"<b>{ticker}</b>\n"
                f"Open: <b>₹{open_p50:.2f}</b> "
                f"(p10: {open_p10:.2f}, p90: {open_p90:.2f})\n"
                f"High: <b>₹{high_p50:.2f}</b> "
                f"(p10: {high_p10:.2f}, p90: {high_p90:.2f})\n"
                f"Low: <b>₹{low_p50:.2f}</b> "
                f"(p10: {low_p10:.2f}, p90: {low_p90:.2f})\n"
                f"Close: <b>₹{close_p50:.2f}</b> "
                f"(p10: {close_p10:.2f}, p90: {close_p90:.2f})\n"
                f"Change: <b>{change_pct:.2f}%</b>\n\n"
            )
        message += "🤖 <i>Predictions generated by Finex AI</i>"
        result = bot.send_message(message)
        if result:
            print("✅ Predictions sent to Telegram successfully!")
        else:
            print("❌ Failed to send predictions to Telegram")
    except Exception as e:
        print(f"⚠️ Telegram error: {e}")
        print("💡 To enable Telegram notifications, set environment variables:")
        print("   - TELEGRAM_BOT_TOKEN: Your bot token from @BotFather")
        print("   - TELEGRAM_CHAT_ID: Your chat ID")
else:
    print("Predictions (log_close):", result)
    print("Note: Could not map predictions to tickers.")
