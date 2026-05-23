from __future__ import annotations

import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

ROOT = Path(__file__).resolve().parent.parent
ARTIFACTS = ROOT / "artifacts"
DATA = ROOT / "data"
DB_PATH = DATA / "quantumguard_logs.db"


FEATURES = [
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


class TransactionIn(BaseModel):
    amount: float = Field(..., description="Transaction amount feature")
    txn_hour: float
    device_mismatch: float
    merchant_risk: float
    velocity_1h: float
    country_risk: float
    account_age_days: float
    ip_distance: float
    card_present: float
    chargeback_history: float
    session_anomaly: float
    geo_deviation: float
    external_id: str | None = Field(default=None, description="Caller-provided transaction id")

class SimpleTransactionIn(BaseModel):
    amount: float
    merchant_type: str
    payment_mode: str
    is_international: bool
    device_changed: bool
    txn_time_band: str
    external_id: str | None = Field(default=None, description="Caller-provided transaction id")


app = FastAPI(title="QuantumGuard Live API", version="1.0.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)
app.mount("/static", StaticFiles(directory=str(Path(__file__).resolve().parent / "static")), name="static")


def db_conn() -> sqlite3.Connection:
    con = sqlite3.connect(DB_PATH)
    con.row_factory = sqlite3.Row
    return con


def init_db() -> None:
    DATA.mkdir(parents=True, exist_ok=True)
    con = db_conn()
    con.execute(
        """
        CREATE TABLE IF NOT EXISTS transaction_logs (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            created_at TEXT NOT NULL,
            external_id TEXT,
            payload_json TEXT NOT NULL,
            classical_score REAL NOT NULL,
            quantum_score REAL,
            decision TEXT NOT NULL,
            route TEXT NOT NULL,
            reasons_json TEXT NOT NULL
        )
        """
    )
    con.commit()
    con.close()


def quantum_score(qmodel: dict[str, Any], X_scaled: np.ndarray) -> np.ndarray:
    d_fraud = ((X_scaled - qmodel["fraud_centroid"]) ** 2).sum(axis=1)
    d_legit = ((X_scaled - qmodel["legit_centroid"]) ** 2).sum(axis=1)
    raw = d_legit - d_fraud
    return 1 / (1 + np.exp(-raw))


def reason_engine(row: dict[str, float], profile: dict[str, float]) -> list[str]:
    reasons: list[str] = []
    if row["amount"] > profile["amount_q80"]:
        reasons.append("unusually high transaction amount")
    if row["txn_hour"] < 6 or row["txn_hour"] > 22:
        reasons.append("atypical transaction time")
    if row["device_mismatch"] > profile["device_mismatch_q75"]:
        reasons.append("device mismatch")
    if row["merchant_risk"] > profile["merchant_risk_q75"]:
        reasons.append("abnormal merchant pattern")
    if row["velocity_1h"] > profile["velocity_1h_q75"]:
        reasons.append("high short-term transaction velocity")
    if row["session_anomaly"] > profile["session_anomaly_q75"]:
        reasons.append("session anomaly detected")
    if not reasons:
        reasons.append("combined multifeature pattern risk")
    return reasons


def map_simple_to_features(txn: SimpleTransactionIn) -> dict[str, float]:
    merchant_risk_map = {
        "grocery": 0.15,
        "fuel": 0.2,
        "electronics": 0.55,
        "travel": 0.62,
        "gaming": 0.72,
        "crypto_exchange": 0.85,
        "p2p_transfer": 0.78,
    }
    payment_mode_map = {
        "card": {"card_present": 0.2, "session_anomaly": 0.15, "device_mismatch": 0.25},
        "upi": {"card_present": -0.4, "session_anomaly": 0.2, "device_mismatch": 0.3},
        "wallet": {"card_present": -0.3, "session_anomaly": 0.3, "device_mismatch": 0.35},
        "bank_transfer": {"card_present": -0.1, "session_anomaly": 0.25, "device_mismatch": 0.2},
        "crypto": {"card_present": -0.5, "session_anomaly": 0.85, "device_mismatch": 0.7},
    }
    time_map = {"morning": 10.0, "afternoon": 14.0, "night": 23.0}
    velocity_map = {"card": 0.35, "upi": 0.55, "wallet": 0.65, "bank_transfer": 0.45, "crypto": 1.05}
    chargeback_base = {"grocery": 0.2, "fuel": 0.15, "electronics": 0.6, "travel": 0.7, "gaming": 0.8, "crypto_exchange": 1.0, "p2p_transfer": 0.9}

    merchant_risk = merchant_risk_map.get(txn.merchant_type, 0.5)
    pmap = payment_mode_map.get(txn.payment_mode, payment_mode_map["card"])
    txn_hour = time_map.get(txn.txn_time_band, 14.0)
    intl = 1.0 if txn.is_international else 0.0
    changed = 1.0 if txn.device_changed else 0.0

    amount_scaled = max(-2.0, min(2.8, (np.log1p(max(txn.amount, 1.0)) - 5.5) / 1.6))

    return {
        "amount": float(amount_scaled),
        "txn_hour": float(txn_hour),
        "device_mismatch": float(pmap["device_mismatch"] + 0.7 * changed),
        "merchant_risk": float(merchant_risk + 0.2 * intl),
        "velocity_1h": float(velocity_map.get(txn.payment_mode, 0.5) + (0.35 if txn.payment_mode == "crypto" else 0.0)),
        "country_risk": float(0.95 if txn.is_international else 0.25),
        "account_age_days": float(-0.6 if changed else 0.25),
        "ip_distance": float(1.1 if txn.is_international else 0.35),
        "card_present": float(pmap["card_present"]),
        "chargeback_history": float(chargeback_base.get(txn.merchant_type, 0.5) + (0.2 if txn.payment_mode == "crypto" else 0.0)),
        "session_anomaly": float(pmap["session_anomaly"] + (0.35 if changed else 0.0)),
        "geo_deviation": float(0.95 if txn.is_international else 0.3),
    }


def reason_engine_simple(txn: SimpleTransactionIn, decision: str, route: str) -> list[str]:
    reasons: list[str] = []
    if txn.amount > 100000:
        reasons.append("high transaction amount")
    if txn.payment_mode == "crypto":
        reasons.append("crypto payment requires enhanced risk checks")
    if txn.merchant_type in {"crypto_exchange", "gaming", "p2p_transfer"}:
        reasons.append("merchant category has elevated fraud pattern exposure")
    if txn.is_international:
        reasons.append("international transaction risk")
    if txn.device_changed:
        reasons.append("device change detected")
    if txn.txn_time_band == "night":
        reasons.append("night-time transaction pattern")
    if route == "quantum_assisted_uncertain_zone":
        reasons.append("classical model uncertain, routed to quantum-assisted layer")
    if not reasons:
        reasons.append("approved based on low combined behavior risk")
    if decision == "STEP-UP AUTH":
        reasons.append("additional identity verification recommended")
    return reasons


def simple_risk_score(txn: SimpleTransactionIn) -> float:
    score = 0.05
    if txn.amount >= 100000:
        score += 0.26
    elif txn.amount >= 40000:
        score += 0.14
    if txn.payment_mode == "crypto":
        score += 0.24
    elif txn.payment_mode in {"wallet", "upi"}:
        score += 0.08
    if txn.merchant_type in {"crypto_exchange", "p2p_transfer", "gaming"}:
        score += 0.2
    elif txn.merchant_type in {"travel", "electronics"}:
        score += 0.1
    if txn.is_international:
        score += 0.18
    if txn.device_changed:
        score += 0.14
    if txn.txn_time_band == "night":
        score += 0.12
    return float(max(0.01, min(0.99, score)))


def load_assets() -> None:
    app.state.classical = joblib.load(ARTIFACTS / "classical_model.pkl")
    app.state.scaler = joblib.load(ARTIFACTS / "scaler.pkl")
    app.state.qmodel = joblib.load(ARTIFACTS / "qsvm_model.pkl")
    app.state.meta = json.loads((ARTIFACTS / "metadata.json").read_text())
    df = pd.read_csv(DATA / "transactions.csv")
    app.state.profile = {
        "amount_q80": float(df["amount"].quantile(0.80)),
        "device_mismatch_q75": float(df["device_mismatch"].quantile(0.75)),
        "merchant_risk_q75": float(df["merchant_risk"].quantile(0.75)),
        "velocity_1h_q75": float(df["velocity_1h"].quantile(0.75)),
        "session_anomaly_q75": float(df["session_anomaly"].quantile(0.75)),
    }


@app.on_event("startup")
def startup_event() -> None:
    init_db()
    load_assets()


def decide(classical_p: float, q_p: float | None) -> tuple[str, str]:
    if classical_p > 0.65:
        return "BLOCK", "classical_high_confidence"
    if classical_p < 0.35:
        return "APPROVE", "classical_high_confidence"
    if q_p is not None and q_p > 0.55:
        return "BLOCK", "quantum_assisted_uncertain_zone"
    return "STEP-UP AUTH", "quantum_assisted_uncertain_zone"


@app.get("/")
def root() -> FileResponse:
    return FileResponse(Path(__file__).resolve().parent / "static" / "index.html")

@app.get("/flow")
def flow_page() -> FileResponse:
    return FileResponse(Path(__file__).resolve().parent / "static" / "flow.html")


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok", "service": "quantumguard-live-api", "version": "v2-simple-risk-fusion"}


@app.post("/score")
def score(txn: TransactionIn) -> dict[str, Any]:
    row = txn.model_dump()
    external_id = row.pop("external_id", None)
    x = pd.DataFrame([row], columns=FEATURES)
    classical_score = float(app.state.classical.predict_proba(x)[:, 1][0])

    quantum_p: float | None = None
    if 0.35 <= classical_score <= 0.65:
        x_scaled = app.state.scaler.transform(x)
        quantum_p = float(quantum_score(app.state.qmodel, x_scaled)[0])

    decision, route = decide(classical_score, quantum_p)
    reasons = reason_engine(row, app.state.profile)

    created_at = datetime.now(timezone.utc).isoformat()
    payload_json = json.dumps(row)
    reasons_json = json.dumps(reasons)

    con = db_conn()
    cur = con.execute(
        """
        INSERT INTO transaction_logs
        (created_at, external_id, payload_json, classical_score, quantum_score, decision, route, reasons_json)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (created_at, external_id, payload_json, classical_score, quantum_p, decision, route, reasons_json),
    )
    log_id = cur.lastrowid
    con.commit()
    con.close()

    return {
        "log_id": log_id,
        "created_at": created_at,
        "external_id": external_id,
        "decision": decision,
        "route": route,
        "classical_score": round(classical_score, 4),
        "quantum_score": None if quantum_p is None else round(quantum_p, 4),
        "reasons": reasons,
    }


@app.post("/score-simple")
def score_simple(txn: SimpleTransactionIn) -> dict[str, Any]:
    mapped = map_simple_to_features(txn)
    x = pd.DataFrame([mapped], columns=FEATURES)
    classical_score = float(app.state.classical.predict_proba(x)[:, 1][0])
    business_risk = simple_risk_score(txn)
    # Demo-friendly fusion: keeps ML signal but avoids all-approve behavior on business-risky cases.
    fused_score = float(max(classical_score, 0.82 * business_risk))
    quantum_p: float | None = None
    if 0.35 <= fused_score <= 0.65:
        x_scaled = app.state.scaler.transform(x)
        quantum_p = float(quantum_score(app.state.qmodel, x_scaled)[0])
    decision, route = decide(fused_score, quantum_p)
    reasons = reason_engine_simple(txn, decision, route)
    created_at = datetime.now(timezone.utc).isoformat()
    external_id = txn.external_id
    payload_json = json.dumps(txn.model_dump())
    reasons_json = json.dumps(reasons)
    con = db_conn()
    cur = con.execute(
        """
        INSERT INTO transaction_logs
        (created_at, external_id, payload_json, classical_score, quantum_score, decision, route, reasons_json)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (created_at, external_id, payload_json, classical_score, quantum_p, decision, route, reasons_json),
    )
    log_id = cur.lastrowid
    con.commit()
    con.close()
    return {
        "log_id": log_id,
        "created_at": created_at,
        "external_id": external_id,
        "decision": decision,
        "route": route,
        "classical_score": round(classical_score, 4),
        "business_risk_score": round(business_risk, 4),
        "fused_score": round(fused_score, 4),
        "quantum_score": None if quantum_p is None else round(quantum_p, 4),
        "reasons": reasons,
        "input_view": txn.model_dump(),
    }


@app.get("/logs")
def logs(limit: int = 50) -> dict[str, Any]:
    con = db_conn()
    rows = con.execute(
        """
        SELECT id, created_at, external_id, classical_score, quantum_score, decision, route, reasons_json
        FROM transaction_logs
        ORDER BY id DESC
        LIMIT ?
        """,
        (min(max(limit, 1), 500),),
    ).fetchall()
    con.close()

    out = []
    for r in rows:
        out.append(
            {
                "id": r["id"],
                "created_at": r["created_at"],
                "external_id": r["external_id"],
                "classical_score": r["classical_score"],
                "quantum_score": r["quantum_score"],
                "decision": r["decision"],
                "route": r["route"],
                "reasons": json.loads(r["reasons_json"]),
            }
        )
    return {"count": len(out), "items": out}


@app.get("/metrics")
def metrics() -> dict[str, Any]:
    con = db_conn()
    rows = con.execute(
        """
        SELECT decision, COUNT(*) AS n
        FROM transaction_logs
        GROUP BY decision
        """
    ).fetchall()
    con.close()
    by_decision = {r["decision"]: r["n"] for r in rows}
    return {
        "by_decision": by_decision,
        "model_info": app.state.meta,
    }
