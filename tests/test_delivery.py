"""Tests for the delivery layer."""

from __future__ import annotations

import hashlib
import hmac
import json

import pytest


class TestHealthEndpoint:
    def test_health_check(self, api_client):
        response = api_client.get("/api/v1/health")
        assert response.status_code == 200
        data = response.get_json()
        assert data["status"] == "healthy"


class TestAuth:
    def test_missing_auth(self, api_client):
        response = api_client.post("/api/v1/score", json={})
        assert response.status_code == 401

    def test_invalid_auth(self, api_client):
        response = api_client.post(
            "/api/v1/score",
            json={},
            headers={"Authorization": "Bearer wrong-key"},
        )
        assert response.status_code == 403

    def test_valid_auth(self, api_client):
        response = api_client.post(
            "/api/v1/score",
            json={"contact_id": "test"},
            headers={"Authorization": "Bearer test-api-key"},
        )
        # May fail for other reasons but auth should pass
        assert response.status_code != 401
        assert response.status_code != 403


class TestWebhookHMAC:
    def test_valid_hmac(self, api_client):
        payload = json.dumps({"contact_id": "test", "full_name": "Test", "phone": "+919876543210", "source_channel": "meta_ads", "course_interest": "BMS", "inquiry_date": "2025-12-15T10:30:00"}).encode()
        secret = "test-webhook-secret"
        sig = f"sha256={hmac.new(secret.encode(), payload, hashlib.sha256).hexdigest()}"
        response = api_client.post(
            "/api/v1/webhook/ingest",
            data=payload,
            content_type="application/json",
            headers={"X-Signature-256": sig},
        )
        assert response.status_code == 200

    def test_invalid_hmac(self, api_client):
        response = api_client.post(
            "/api/v1/webhook/ingest",
            json={"test": True},
            headers={"X-Signature-256": "sha256=invalid"},
        )
        assert response.status_code == 401


class TestPipelineEndpoints:
    def test_pipeline_status_not_found(self, api_client):
        response = api_client.get(
            "/api/v1/pipeline/status/nonexistent-id",
            headers={"Authorization": "Bearer test-api-key"},
        )
        assert response.status_code == 404

    def test_score_not_found(self, api_client):
        response = api_client.get(
            "/api/v1/scores/nonexistent-id",
            headers={"Authorization": "Bearer test-api-key"},
        )
        assert response.status_code == 404
