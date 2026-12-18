# TLKM Stock Price Prediction: Integrating Twitter Sentiment (IndoBERT) and RSI with LSTM

**Author:** Muhammad Ridwan Arrayyan — Telkom University

## Summary

This repository contains the modeling notebooks and experimental results for a final thesis predicting the next-day closing price (*Close* $t+1$) of **PT Telkom Indonesia (Persero) Tbk (`TLKM`)** by integrating:

1. **Historical stock prices (OHLCV)** for TLKM.
2. **RSI-14 technical indicator** (causal 14-day Relative Strength Index).
3. **Twitter sentiment** (*Bearish*, *Bullish*, *Neutral*) classified using **IndoBERT** (fine-tuned from `indobenchmark/indobert-base-p1`).

Time-series forecasting is performed with **LSTM** using walk-forward validation (30 random-search hyperparameter combinations during tuning) and final evaluation across 10 random seeds (`42`–`51`). The dataset covers 460 trading days (`2024-09-03` to `2026-08-12`), split chronologically into 391 train+validation days and 69 test days (`2026-04-29` to `2026-08-12`).

## Repository Structure

- `Model/model-indobert.ipynb` — Fine-tuning IndoBERT for stock-tweet sentiment classification (*Bearish*, *Bullish*, *Neutral*) and running inference on unlabeled tweet data.
- `Model/model-LSTM.ipynb` — Data preprocessing, RSI-14 computation, hyperparameter tuning, training and evaluation of all LSTM scenarios (*tuned* and *fixed*), and statistical tests (Diebold–Mariano and binomial Directional Accuracy).
- `results/` — Experiment artifacts: metric summaries (`summary_tuned.csv`, `summary_fixed.csv`, `baselines_naive.csv`), statistical tests (`dm_tests_*.csv`, `da_binomial_*.csv`), test-set predictions, daily derived features (`daily_derived_features.csv`), reproducibility metadata (`reproducibility_info.json`), and evaluation plots (`*.png`).
- `saham_2tahun.csv` — Historical daily OHLCV stock price data for TLKM from Investing.com (475 trading days, `2024-08-14` to `2026-08-13`), used as input in `Model/model-LSTM.ipynb`.
- `predicted_sentiment_data_2tahun.xlsx` — Twitter dataset with IndoBERT-predicted sentiment probabilities and labels (1,166 tweets, `2024-08-14` to `2026-08-13`; `bearish`, `bullish`, `neutral`, `predicted_sentiment`, `prediction_confidence`), used as input in `Model/model-LSTM.ipynb`.
- `Dataset/` — Placeholder directory for additional raw datasets (daily derived features `RSI_14`, aggregated sentiment probabilities, and `tweet_count` are also exported in `results/daily_derived_features.csv`).

## Key Results

### 1. Sentiment Classification (IndoBERT — Test Set, $n = 326$)

| Metric | Value |
|---|---|
| Accuracy | 80.98% |
| F1-macro | 0.7946 |
| Precision-macro | 0.7858 |
| Recall-macro | 0.8121 |

Per-class F1-score: **Bullish** `0.8545`, **Bearish** `0.7898`, **Neutral** `0.7394`.

### 2. Stock Price Forecasting (Tuned LSTM — Test Set, $n = 69$)

| Model | Features | MAE (Mean / Ens.) | RMSE (Mean / Ens.) | MAPE (%) (Mean / Ens.) | DA (%) (Mean / Ens.) |
|---|---|---|---|---|---|
| `persistence` *(naive)* | $\hat{y}_{t+1} = y_t$ | 62.61 | 92.30 | 2.33 | — |
| `baseline` | OHLCV | 70.09 / 68.16 | 99.12 / 96.75 | 2.61 / 2.54 | 44.20 / 43.48 |
| `model1_rsi` | OHLCV + RSI-14 | **67.33 / 66.86** | **94.86 / 94.43** | **2.51 / 2.49** | 41.45 / 37.68 |
| `model2_sentiment` | OHLCV + Sentiment | 82.30 / 81.80 | 111.37 / 110.57 | 3.06 / 3.04 | 42.75 / 42.03 |
| `model3_full` | OHLCV + RSI-14 + Sentiment | 74.27 / 73.26 | 102.69 / 101.79 | 2.76 / 2.73 | 42.46 / 40.58 |
| `model3c_full_count` | OHLCV + RSI-14 + Sentiment + `tweet_count_log` | 68.95 / 67.21 | 97.82 / 96.75 | 2.57 / 2.51 | 44.64 / 46.38 |

**Key takeaway:** Among the four main LSTM scenarios, adding the RSI-14 technical indicator (`model1_rsi`) achieves the lowest prediction error, whereas adding raw sentiment probabilities alone (`model2_sentiment`, `model3_full`) tends to increase error. Including tweet volume (`model3c_full_count`) improves performance over `model3_full`, though statistically (Diebold–Mariano test) none of the LSTM models outperform the naive persistence baseline.

## Reproducibility

Experiments were run with Python 3.14, PyTorch (CUDA), `transformers`, `scikit-learn`, `scipy`, and `pandas`. Full seed, hyperparameter, and package version details are recorded in [`results/reproducibility_info.json`](results/reproducibility_info.json).
