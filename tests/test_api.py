"""
Unit tests for FastAPI endpoints.
"""

from fastapi.testclient import TestClient
from api import app

client = TestClient(app)


def test_health_check():
    res = client.get("/health")
    assert res.status_code == 200
    data = res.json()
    assert data["status"] == "healthy"
    assert "device" in data


def test_get_classes():
    res = client.get("/classes")
    assert res.status_code == 200
    data = res.json()
    assert "classes" in data
    assert len(data["classes"]) == 5
