# Prediksi Harga Saham TLKM: Integrasi Sentimen Twitter (IndoBERT) dan RSI menggunakan LSTM

**Penulis:** Muhammad Ridwan Arrayyan — Universitas Telkom

## Ringkasan

Repositori ini berisi kode pemodelan dan hasil eksperimen Tugas Akhir untuk memprediksi harga penutupan (*Close* $t+1$) saham **PT Telkom Indonesia (Persero) Tbk (`TLKM`)** dengan mengintegrasikan:

1. **Data harga historis (OHLCV)** saham TLKM.
2. **Indikator teknikal RSI-14** (*Relative Strength Index*, kausal 14 hari).
3. **Sentimen Twitter** (*Bearish*, *Bullish*, *Neutral*) yang diklasifikasikan menggunakan **IndoBERT** (*fine-tuned* dari `indobenchmark/indobert-base-p1`).

Pemodelan deret waktu dilakukan menggunakan **LSTM** dengan evaluasi *walk-forward* (30 kombinasi *random search* pada tahap tuning) serta pengujian akhir pada 10 *random seed* (`42`–`51`). Data mencakup 460 hari perdagangan (`2024-09-03` s.d. `2026-08-12`), dibagi menjadi 391 hari *train+validation* dan 69 hari *test* (`2026-04-29` s.d. `2026-08-12`).

## Struktur Repositori

- `Model/model-indobert.ipynb` — *Fine-tuning* IndoBERT untuk klasifikasi sentimen tweet saham (*Bearish*, *Bullish*, *Neutral*) beserta inferensi pada dataset tweet tanpa label.
- `Model/model-LSTM.ipynb` — Praproses data, perhitungan RSI-14, *hyperparameter tuning*, pelatihan dan evaluasi seluruh skenario LSTM (*tuned* & *fixed*), serta uji statistik (Diebold-Mariano dan binomial *Directional Accuracy*).
- `results/` — Artefak hasil eksperimen: ringkasan metrik (`summary_tuned.csv`, `summary_fixed.csv`, `baselines_naive.csv`), uji statistik (`dm_tests_*.csv`, `da_binomial_*.csv`), prediksi *test set*, fitur turunan harian (`daily_derived_features.csv`), info reproduksibilitas (`reproducibility_info.json`), dan grafik evaluasi (`*.png`).
- `Dataset/` — Direktori untuk data mentah. Teks tweet dan data OHLCV mentah dari Investing.com tidak disertakan dalam repositori karena batasan lisensi; fitur turunan harian (`RSI_14`, probabilitas sentimen, dan `tweet_count`) tersedia di `results/daily_derived_features.csv`.

## Ringkasan Hasil Utama

### 1. Klasifikasi Sentimen (IndoBERT — Test Set, $n = 326$)

| Metrik | Nilai |
|---|---|
| Accuracy | 80.98% |
| F1-macro | 0.7946 |
| Precision-macro | 0.7858 |
| Recall-macro | 0.8121 |

F1-score per kelas: **Bullish** `0.8545`, **Bearish** `0.7898`, **Neutral** `0.7394`.

### 2. Prediksi Harga Saham (LSTM Tuned — Test Set, $n = 69$)

| Model | Fitur | MAE (Mean / Ens.) | RMSE (Mean / Ens.) | MAPE (%) (Mean / Ens.) | DA (%) (Mean / Ens.) |
|---|---|---|---|---|---|
| `persistence` *(naive)* | $\hat{y}_{t+1} = y_t$ | 62.61 | 92.30 | 2.33 | — |
| `baseline` | OHLCV | 70.09 / 68.16 | 99.12 / 96.75 | 2.61 / 2.54 | 44.20 / 43.48 |
| `model1_rsi` | OHLCV + RSI-14 | **67.33 / 66.86** | **94.86 / 94.43** | **2.51 / 2.49** | 41.45 / 37.68 |
| `model2_sentiment` | OHLCV + Sentimen | 82.30 / 81.80 | 111.37 / 110.57 | 3.06 / 3.04 | 42.75 / 42.03 |
| `model3_full` | OHLCV + RSI-14 + Sentimen | 74.27 / 73.26 | 102.69 / 101.79 | 2.76 / 2.73 | 42.46 / 40.58 |
| `model3c_full_count` | OHLCV + RSI-14 + Sentimen + `tweet_count_log` | 68.95 / 67.21 | 97.82 / 96.75 | 2.57 / 2.51 | 44.64 / 46.38 |

**Temuan singkat:** Di antara empat skenario utama LSTM, penambahan indikator teknikal RSI-14 (`model1_rsi`) menghasilkan galat prediksi terendah, sedangkan penambahan probabilitas sentimen saja (`model2_sentiment` dan `model3_full`) cenderung meningkatkan galat. Menambahkan fitur volume tweet (`model3c_full_count`) memperbaiki performa dibanding `model3_full`, namun secara statistik (uji Diebold-Mariano) belum ada model LSTM yang mengungguli *naive persistence baseline*.

## Reproduksibilitas

Eksperimen dijalankan menggunakan Python 3.14, PyTorch (CUDA), `transformers`, `scikit-learn`, `scipy`, dan `pandas`. Detail lengkap *seed*, *hyperparameter*, dan versi pustaka tercatat di [`results/reproducibility_info.json`](results/reproducibility_info.json).
