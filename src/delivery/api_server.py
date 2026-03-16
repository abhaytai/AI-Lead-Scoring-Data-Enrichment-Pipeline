"""Flask API server for lead scoring pipeline."""

from __future__ import annotations

import hashlib
import hmac
import uuid
from datetime import datetime
from functools import wraps
from typing import Any, Callable

from flask import Flask, Response, jsonify, request
from flask_limiter import Limiter
from flask_limiter.util import get_remote_address

from config.settings import API_HOST, API_KEY, API_PORT, MODEL_VERSION, WEBHOOK_SECRET
from src.enrichment.feature_engine import FEATURE_COLUMNS, enrich_record, extract_feature_matrix
from src.scoring.predictor import predict_batch, predict_single
from src.utils.db import (
    LeadScore,
    PipelineRun,
    SessionLocal,
    init_db,
)
from src.utils.logger import get_logger

logger = get_logger(__name__)

app = Flask(__name__)
limiter = Limiter(
    app=app,
    key_func=get_remote_address,
    default_limits=["100 per minute"],
)


def require_api_key(f: Callable) -> Callable:
    """Decorator to enforce API key authentication."""
    @wraps(f)
    def decorated(*args: Any, **kwargs: Any) -> Any:
        auth_header = request.headers.get("Authorization", "")
        if not auth_header.startswith("Bearer "):
            return jsonify({"error": "Missing Bearer token"}), 401
        token = auth_header[7:]
        if token != API_KEY:
            return jsonify({"error": "Invalid API key"}), 403
        return f(*args, **kwargs)
    return decorated


@app.route("/api/v1/health", methods=["GET"])
def health_check() -> Response:
    """Health check endpoint."""
    return jsonify({
        "status": "healthy",
        "model_version": MODEL_VERSION,
        "timestamp": datetime.utcnow().isoformat(),
    })


@app.route("/api/v1/score", methods=["POST"])
@require_api_key
@limiter.limit("100 per minute")
def score_single() -> Response:
    """Score a single lead."""
    data = request.get_json()
    if not data:
        return jsonify({"error": "No JSON body provided"}), 400

    try:
        enriched = enrich_record(data)
        features = {col: enriched.get(col, 0.0) for col in FEATURE_COLUMNS}
        result = predict_single(features)
        result["contact_id"] = data.get("contact_id", "")
        result["institution_route"] = enriched.get("institution_match", "")

        # Store in DB
        _store_score(result)

        return jsonify(result)
    except Exception as e:
        logger.error(f"Scoring error: {e}")
        return jsonify({"error": str(e)}), 500


@app.route("/api/v1/score/batch", methods=["POST"])
@require_api_key
@limiter.limit("20 per minute")
def score_batch() -> Response:
    """Score a batch of up to 500 leads."""
    data = request.get_json()
    if not data or "leads" not in data:
        return jsonify({"error": "Expected JSON with 'leads' array"}), 400

    leads = data["leads"]
    if len(leads) > 500:
        return jsonify({"error": "Maximum 500 leads per batch"}), 400

    try:
        from src.scoring.ensemble import score_leads
        scored_df = score_leads(leads)

        results = []
        for _, row in scored_df.iterrows():
            result = {
                "contact_id": row.get("contact_id", ""),
                "score": row.get("score", 0),
                "tier": row.get("tier", "COLD"),
                "recommended_action": row.get("recommended_action", ""),
                "institution_route": row.get("institution_route", ""),
                "model_version": row.get("model_version", MODEL_VERSION),
            }
            results.append(result)
            _store_score(result)

        return jsonify({
            "scored": len(results),
            "results": results,
        })
    except Exception as e:
        logger.error(f"Batch scoring error: {e}")
        return jsonify({"error": str(e)}), 500


@app.route("/api/v1/scores/<contact_id>", methods=["GET"])
@require_api_key
def get_score(contact_id: str) -> Response:
    """Retrieve stored score for a contact."""
    session = SessionLocal()
    try:
        score = (
            session.query(LeadScore)
            .filter(LeadScore.contact_id == contact_id)
            .order_by(LeadScore.scored_at.desc())
            .first()
        )
        if not score:
            return jsonify({"error": "Score not found"}), 404

        return jsonify({
            "contact_id": score.contact_id,
            "score": score.score,
            "tier": score.tier,
            "explanation": score.explanation,
            "recommended_action": score.recommended_action,
            "institution_route": score.institution_route,
            "model_version": score.model_version,
            "scored_at": score.scored_at.isoformat() if score.scored_at else None,
        })
    finally:
        session.close()


@app.route("/api/v1/pipeline/run", methods=["POST"])
@require_api_key
def trigger_pipeline() -> Response:
    """Trigger a full pipeline run."""
    run_id = str(uuid.uuid4())
    session = SessionLocal()
    try:
        pipeline_run = PipelineRun(
            run_id=run_id,
            status="running",
            started_at=datetime.utcnow(),
        )
        session.add(pipeline_run)
        session.commit()

        # In production, this would be async (Celery/RQ)
        # For now, return the run_id immediately
        return jsonify({
            "run_id": run_id,
            "status": "running",
            "message": "Pipeline triggered",
        }), 202
    except Exception as e:
        session.rollback()
        logger.error(f"Pipeline trigger error: {e}")
        return jsonify({"error": str(e)}), 500
    finally:
        session.close()


@app.route("/api/v1/pipeline/status/<run_id>", methods=["GET"])
@require_api_key
def pipeline_status(run_id: str) -> Response:
    """Check pipeline run status."""
    session = SessionLocal()
    try:
        run = session.query(PipelineRun).filter(PipelineRun.run_id == run_id).first()
        if not run:
            return jsonify({"error": "Run not found"}), 404

        return jsonify({
            "run_id": run.run_id,
            "status": run.status,
            "started_at": run.started_at.isoformat() if run.started_at else None,
            "completed_at": run.completed_at.isoformat() if run.completed_at else None,
            "records_ingested": run.records_ingested,
            "records_scored": run.records_scored,
            "error_message": run.error_message,
        })
    finally:
        session.close()


@app.route("/api/v1/model/metrics", methods=["GET"])
@require_api_key
def model_metrics() -> Response:
    """Return current model performance metrics."""
    from src.utils.db import ModelRegistry

    session = SessionLocal()
    try:
        model = (
            session.query(ModelRegistry)
            .filter(ModelRegistry.is_active == True)
            .order_by(ModelRegistry.trained_at.desc())
            .first()
        )
        if not model:
            return jsonify({"message": "No model metrics available", "model_version": MODEL_VERSION})

        return jsonify({
            "version": model.version,
            "auc_roc": model.auc_roc,
            "precision_at_20": model.precision_at_20,
            "recall_at_40": model.recall_at_40,
            "brier_score": model.brier_score,
            "trained_at": model.trained_at.isoformat() if model.trained_at else None,
        })
    finally:
        session.close()


@app.route("/api/v1/webhook/ingest", methods=["POST"])
@limiter.limit("50 per minute")
def webhook_ingest() -> Response:
    """Receive leads from Meta/website with HMAC verification."""
    signature = request.headers.get("X-Signature-256", "")
    payload = request.get_data()

    expected = hmac.new(
        WEBHOOK_SECRET.encode(),
        payload,
        hashlib.sha256,
    ).hexdigest()

    if not hmac.compare_digest(f"sha256={expected}", signature):
        logger.warning("Webhook HMAC verification failed")
        return jsonify({"error": "Invalid signature"}), 401

    data = request.get_json()
    if not data:
        return jsonify({"error": "No JSON body"}), 400

    try:
        from src.ingestion.webhook_receiver import process_webhook_payload
        result = process_webhook_payload(data)

        return jsonify({
            "received": True,
            "valid_records": len(result.valid_records),
            "invalid_records": len(result.invalid_records),
        }), 200
    except Exception as e:
        logger.error(f"Webhook processing error: {e}")
        return jsonify({"error": str(e)}), 500


def _store_score(result: dict) -> None:
    """Store a score result in the database."""
    session = SessionLocal()
    try:
        score = LeadScore(
            contact_id=result.get("contact_id", ""),
            score=result.get("score", 0),
            tier=result.get("tier", "COLD"),
            xgb_score=result.get("xgb_score"),
            rf_score=result.get("rf_score"),
            lr_score=result.get("lr_score"),
            explanation=result.get("explanation_text", ""),
            recommended_action=result.get("recommended_action", ""),
            institution_route=result.get("institution_route", ""),
            model_version=result.get("model_version", MODEL_VERSION),
            scored_at=datetime.utcnow(),
        )
        session.add(score)
        session.commit()
    except Exception as e:
        session.rollback()
        logger.error(f"Error storing score: {e}")
    finally:
        session.close()


def create_app() -> Flask:
    """Application factory."""
    init_db()
    return app


if __name__ == "__main__":
    create_app()
    app.run(host=API_HOST, port=API_PORT, debug=True)
