# QuantumGuard Prototype

Hybrid fraud detection prototype for hackathon demo:

- LightGBM-based classical scoring layer
- SHAP explainability artifacts
- uncertain-zone routing
- quantum-inspired fallback classifier + precomputed assets
- Streamlit dashboard for live demo flow
- FastAPI live scoring backend + persistent decision logs
- lightweight browser UI for real-time transaction submission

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

4. Run backend + live demo UI:

```bash
uvicorn backend.main:app --host 0.0.0.0 --port 8008 --reload
```

Open `http://localhost:8008`

## Demo-safe mode

The app loads precomputed models and images from `artifacts/` so demo-time training is not required.

## Logging

Scoring decisions are written to:

`data/quantumguard_logs.db` (SQLite)

Each log includes:
- transaction payload
- classical score
- quantum-assisted score (if uncertain-zone routed)
- final decision
- route path
- reasons explaining the decision
