# mlops-model-monitoring

Production-grade MLOps pipeline for fraud detection model training, tracking, and drift monitoring — built with MLflow, Weights & Biases, XGBoost, LightGBM, and Evidently AI.

## What This Covers

This repo mirrors the end-to-end MLOps lifecycle I built at Capgemini for a Tier-1 FSI client processing 1M+ financial transactions daily.

## Architecture

```
Raw Transaction Data
        ↓
  Feature Engineering
        ↓
  Model Training ──────────── MLflow (experiment tracking)
  XGBoost / LightGBM ─────── W&B (real-time metrics, hyperparams)
        ↓
  Model Registry (MLflow)
        ↓
  Production Serving
        ↓
  Drift Detection ─────────── Evidently AI
  (daily batch)               Alert if >20% features drift
        ↓
  Retrain Trigger
```

## Performance Results

| Model | AUC-ROC | False Positive Reduction |
|-------|---------|------------------------|
| XGBoost | 0.89 | 30% |
| LightGBM | 0.87 | 27% |

AUC improved from 0.81 (baseline) to 0.89 after feature engineering.

## Key Files

```
src/
  training/train.py     # Model training with MLflow + W&B tracking
  drift/detect.py       # Drift detection with Evidently AI
  monitoring/           # Production monitoring dashboard
notebooks/
  model_comparison.ipynb
tests/
  test_training.py
```

## Setup

```bash
pip install -r requirements.txt
cp .env.example .env   # Add your MLflow + W&B keys

# Train models
python src/training/train.py

# Run drift detection
python src/drift/detect.py
```

## Tech Stack

`MLflow` `Weights & Biases` `XGBoost` `LightGBM` `Evidently AI` `Scikit-learn` `Python`
