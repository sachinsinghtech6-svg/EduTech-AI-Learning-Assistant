"""Smoke test for the public health-check endpoint."""

from sqlalchemy import text

from app.extensions import db


def test_health_check_returns_ok(client):
    response = client.get("/health")

    assert response.status_code == 200
    assert response.get_json() == {"status": "ok"}
    assert response.headers["X-Content-Type-Options"] == "nosniff"
    assert response.headers["X-Frame-Options"] == "DENY"
    assert "nonce-" in response.headers["Content-Security-Policy"]


def test_readiness_check_confirms_database_connectivity(client):
    response = client.get("/health/ready")

    assert response.status_code == 200
    assert response.get_json() == {"status": "ready"}


def test_readiness_fails_while_a_known_migration_is_pending(client, app):
    with app.app_context():
        db.session.execute(
            text("DELETE FROM schema_migrations WHERE version = '0002_chat_request_usage'")
        )
        db.session.commit()

    response = client.get("/health/ready")
    assert response.status_code == 503
    assert response.get_json() == {"status": "unavailable"}
