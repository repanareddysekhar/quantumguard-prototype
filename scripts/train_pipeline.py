from __future__ import annotations

import json
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.datasets import make_classification
from sklearn.decomposition import PCA
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

try:
    import lightgbm as lgb
except Exception:
    lgb = None

try:
    import shap
except Exception:
    shap = None


ROOT = Path(__file__).resolve().parent.parent
ARTIFACTS = ROOT / "artifacts"
DATA = ROOT / "data"


def make_dataset(seed: int = 42) -> pd.DataFrame:
    X, y = make_classification(
        n_samples=3500,
        n_features=12,
        n_informative=8,
        n_redundant=2,
        n_clusters_per_class=2,
        weights=[0.82, 0.18],
        class_sep=0.9,
        random_state=seed,
    )
    cols = [
        "amount",
        "txn_hour",
        "device_mismatch",
        "merchant_risk",
        "velocity_1h",
        "country_risk",
        "account_age_days",
        "ip_distance",
        "card_present",
        "chargeback_history",
        "session_anomaly",
        "geo_deviation",
    ]
    df = pd.DataFrame(X, columns=cols)
    df["is_fraud"] = y.astype(int)
    return df


def fit_classical_model(X_train: pd.DataFrame, y_train: pd.Series):
    if lgb is not None:
        model = lgb.LGBMClassifier(
            n_estimators=300,
            learning_rate=0.05,
            num_leaves=31,
            subsample=0.9,
            colsample_bytree=0.9,
            random_state=42,
        )
        model.fit(X_train, y_train)
        model_name = "LightGBM"
    else:
        model = HistGradientBoostingClassifier(
            learning_rate=0.05, max_depth=6, max_iter=300, random_state=42
        )
        model.fit(X_train, y_train)
        model_name = "HistGradientBoosting (LightGBM fallback)"
    return model, model_name


def save_shap_summary(model, X_test: pd.DataFrame) -> str:
    out_path = ARTIFACTS / "shap_summary.png"
    if shap is None:
        plt.figure(figsize=(10, 5))
        importances = getattr(model, "feature_importances_", None)
        if importances is None:
            importances = np.abs(X_test.corrwith(pd.Series(model.predict_proba(X_test)[:, 1]))).fillna(0).values
        ranked = pd.Series(importances, index=X_test.columns).sort_values(ascending=False)
        sns.barplot(x=ranked.values[:10], y=ranked.index[:10], palette="viridis")
        plt.title("Feature Importance (SHAP fallback view)")
        plt.tight_layout()
        plt.savefig(out_path, dpi=150, bbox_inches="tight")
        plt.close()
        return "fallback"

    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(X_test.iloc[:120])
    plt.figure()
    shap.summary_plot(shap_values, X_test.iloc[:120], show=False)
    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close()
    return "shap"


def uncertain_mask(scores: np.ndarray, lo: float = 0.35, hi: float = 0.65) -> np.ndarray:
    return (scores >= lo) & (scores <= hi)


def save_uncertain_viz(X_q_scaled: np.ndarray, y_q: np.ndarray) -> None:
    pca = PCA(n_components=2, random_state=42)
    X_vis = pca.fit_transform(X_q_scaled)
    plt.figure(figsize=(7, 6))
    plt.scatter(X_vis[y_q == 0, 0], X_vis[y_q == 0, 1], alpha=0.55, label="Legitimate")
    plt.scatter(X_vis[y_q == 1, 0], X_vis[y_q == 1, 1], alpha=0.75, label="Fraud")
    plt.title("Uncertain Zone — Transaction Distribution")
    plt.xlabel("Component 1")
    plt.ylabel("Component 2")
    plt.legend()
    plt.tight_layout()
    plt.savefig(ARTIFACTS / "uncertain_zone.png", dpi=150, bbox_inches="tight")
    plt.close()


def build_quantum_fallback(X_q_scaled: np.ndarray, y_q: np.ndarray):
    # Demo-safe "quantum-inspired" proxy: RBF kernel + centroid scoring in uncertain zone.
    gamma = 0.7
    K = np.exp(-gamma * ((X_q_scaled[:, None, :] - X_q_scaled[None, :, :]) ** 2).sum(axis=2))
    fraud_centroid = X_q_scaled[y_q == 1].mean(axis=0)
    legit_centroid = X_q_scaled[y_q == 0].mean(axis=0)
    model = {"gamma": gamma, "fraud_centroid": fraud_centroid, "legit_centroid": legit_centroid}
    return K, model


def save_kernel_heatmap(K: np.ndarray) -> None:
    plt.figure(figsize=(7.5, 6))
    sns.heatmap(K[:150, :150], cmap="magma")
    plt.title("Quantum Kernel Similarity (Precomputed)")
    plt.tight_layout()
    plt.savefig(ARTIFACTS / "quantum_kernel_heatmap.png", dpi=150, bbox_inches="tight")
    plt.close()


def main() -> None:
    ARTIFACTS.mkdir(parents=True, exist_ok=True)
    DATA.mkdir(parents=True, exist_ok=True)

    df = make_dataset()
    df.to_csv(DATA / "transactions.csv", index=False)

    X = df.drop(columns=["is_fraud"])
    y = df["is_fraud"]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, stratify=y, random_state=42
    )

    model, model_name = fit_classical_model(X_train, y_train)
    scores = model.predict_proba(X_test)[:, 1]
    auc = roc_auc_score(y_test, scores)

    shap_mode = save_shap_summary(model, X_test)

    umask = uncertain_mask(scores)
    X_q = X_test.loc[umask].copy()
    y_q = y_test.loc[umask].to_numpy()
    scaler = StandardScaler()
    X_q_scaled = scaler.fit_transform(X_q)

    save_uncertain_viz(X_q_scaled, y_q)
    K, q_model = build_quantum_fallback(X_q_scaled, y_q)
    save_kernel_heatmap(K)

    joblib.dump(model, ARTIFACTS / "classical_model.pkl")
    joblib.dump(scaler, ARTIFACTS / "scaler.pkl")
    joblib.dump(q_model, ARTIFACTS / "qsvm_model.pkl")
    np.save(ARTIFACTS / "quantum_kernel.npy", K)
    X_q.assign(is_fraud=y_q).to_csv(DATA / "uncertain_zone.csv", index=False)

    meta = {
        "classical_model": model_name,
        "roc_auc": float(auc),
        "n_samples": int(df.shape[0]),
        "n_uncertain": int(X_q.shape[0]),
        "shap_mode": shap_mode,
        "thresholds": {"approve_lt": 0.35, "block_gt": 0.65},
        "positioning": "Hybrid augmentation in ambiguous regions, not universal quantum superiority.",
    }
    (ARTIFACTS / "metadata.json").write_text(json.dumps(meta, indent=2))
    print("Training complete. Artifacts written to:", ARTIFACTS)
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
