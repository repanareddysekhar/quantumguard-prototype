# QuantumGuard Prototype

Hybrid fraud detection prototype for hackathon demo:

- LightGBM-based classical scoring layer
- SHAP explainability artifacts
- uncertain-zone routing
- quantum-inspired fallback classifier + precomputed assets
- Streamlit dashboard for live demo flow

## Quick Start

1. Create env and install deps:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

2. Generate artifacts:

```bash
python scripts/train_pipeline.py
```

3. Run dashboard:

```bash
streamlit run app.py
```

## Demo-safe mode

The app loads precomputed models and images from `artifacts/` so demo-time training is not required.
