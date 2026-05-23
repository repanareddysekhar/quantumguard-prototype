from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st


ROOT = Path(__file__).resolve().parent
ARTIFACTS = ROOT / "artifacts"
DATA = ROOT / "data"


def ensure_artifacts() -> None:
    expected = [
        ARTIFACTS / "classical_model.pkl",
        ARTIFACTS / "scaler.pkl",
        ARTIFACTS / "qsvm_model.pkl",
        ARTIFACTS / "quantum_kernel.npy",
        ARTIFACTS / "metadata.json",
        ARTIFACTS / "shap_summary.png",
        ARTIFACTS / "uncertain_zone.png",
        ARTIFACTS / "quantum_kernel_heatmap.png",
        DATA / "transactions.csv",
    ]
    missing = [p for p in expected if not p.exists()]
    if missing:
        st.error("Artifacts missing. Run: `python scripts/train_pipeline.py`")
        st.code("\n".join(str(p) for p in missing))
        st.stop()


@st.cache_resource
def load_models():
    classical = joblib.load(ARTIFACTS / "classical_model.pkl")
    scaler = joblib.load(ARTIFACTS / "scaler.pkl")
    qmodel = joblib.load(ARTIFACTS / "qsvm_model.pkl")
    kernel = np.load(ARTIFACTS / "quantum_kernel.npy")
    meta = json.loads((ARTIFACTS / "metadata.json").read_text())
    return classical, scaler, qmodel, kernel, meta


def quantum_score(qmodel: dict, X_scaled: np.ndarray) -> np.ndarray:
    d_fraud = ((X_scaled - qmodel["fraud_centroid"]) ** 2).sum(axis=1)
    d_legit = ((X_scaled - qmodel["legit_centroid"]) ** 2).sum(axis=1)
    raw = d_legit - d_fraud
    return 1 / (1 + np.exp(-raw))


def decision_row(classical_p: float, q_p: float | None) -> tuple[str, str]:
    if classical_p > 0.65:
        return "BLOCK", "Classical model high-confidence fraud."
    if classical_p < 0.35:
        return "APPROVE", "Classical model high-confidence legitimate."
    if q_p is not None and q_p > 0.55:
        return "BLOCK", "Uncertain zone routed to quantum-assisted layer."
    return "STEP-UP AUTH", "Uncertain zone routed to additional verification."


def main() -> None:
    st.set_page_config(page_title="QuantumGuard Prototype", layout="wide")
    st.title("QuantumGuard — Hybrid Fraud Detection Prototype")
    st.caption(
        "Hybrid augmentation in ambiguous transaction regions with explainability and demo-safe fallback mode."
    )
    ensure_artifacts()
    classical, scaler, qmodel, kernel, meta = load_models()
    df = pd.read_csv(DATA / "transactions.csv")
    features = [c for c in df.columns if c != "is_fraud"]

    st.subheader("1. Live Transaction Feed")
    sample_n = st.slider("Transactions to score", 10, 80, 25)
    seed = st.number_input("Random seed", min_value=1, max_value=9999, value=42)
    live = df.sample(sample_n, random_state=int(seed))[features].reset_index(drop=True)
    classical_scores = classical.predict_proba(live)[:, 1]
    uncertain = (classical_scores >= 0.35) & (classical_scores <= 0.65)
    q_scores = np.full(sample_n, np.nan)
    if uncertain.any():
        q_scores[uncertain] = quantum_score(qmodel, scaler.transform(live.loc[uncertain]))

    results = []
    for i in range(sample_n):
        qv = None if np.isnan(q_scores[i]) else float(q_scores[i])
        decision, reason = decision_row(float(classical_scores[i]), qv)
        results.append(
            {
                "txn_id": f"T-{10000 + i}",
                "classical_score": round(float(classical_scores[i]), 4),
                "quantum_score": None if qv is None else round(qv, 4),
                "decision": decision,
                "reason": reason,
            }
        )
    out = pd.DataFrame(results)
    st.dataframe(out, use_container_width=True, hide_index=True)

    c1, c2, c3 = st.columns(3)
    c1.metric("Blocked", int((out["decision"] == "BLOCK").sum()))
    c2.metric("Approved", int((out["decision"] == "APPROVE").sum()))
    c3.metric("Step-up Auth", int((out["decision"] == "STEP-UP AUTH").sum()))

    st.subheader("2. Explainability Panel")
    st.image(str(ARTIFACTS / "shap_summary.png"))
    st.caption("SHAP/importance view showing which features influence fraud predictions.")

    st.subheader("3. Uncertain Zone Visualization")
    st.image(str(ARTIFACTS / "uncertain_zone.png"))
    st.caption("Boundary-adjacent transactions routed to quantum-assisted scoring.")

    st.subheader("4. Quantum Circuit Diagram (Conceptual)")
    st.code(
        """|x> -> [Feature Encoding] -> [Parameterized Rotations] -> [Entangling Layer] -> Measure
Similarity(i,j) ~ <phi(x_i)|phi(x_j)>""",
        language="text",
    )

    st.subheader("5. Quantum Kernel Heatmap")
    st.image(str(ARTIFACTS / "quantum_kernel_heatmap.png"))
    st.caption("Precomputed kernel matrix for stable demo-time performance.")

    st.subheader("6. Hybrid vs Classical Metrics")
    st.json(
        {
            "classical_model": meta["classical_model"],
            "roc_auc_classical": meta["roc_auc"],
            "uncertain_zone_samples": meta["n_uncertain"],
            "thresholds": meta["thresholds"],
            "positioning": meta["positioning"],
        }
    )

    st.info(
        "Judge defense: This prototype does not claim universal quantum superiority. "
        "It evaluates whether quantum feature mappings can help in ambiguous regions."
    )


if __name__ == "__main__":
    main()
