"""Production-mode guardrails and response security headers."""

import pytest

from app import create_app


def test_production_rejects_placeholder_secret_and_insecure_cookie():
    with pytest.raises(RuntimeError, match="private SECRET_KEY"):
        create_app({
            "APP_ENV": "production",
            "SECRET_KEY": "replace-with-a-long-random-value",
            "DEBUG": False,
            "SESSION_COOKIE_SECURE": True,
        })

    with pytest.raises(RuntimeError, match="SESSION_COOKIE_SECURE=true"):
        create_app({
            "APP_ENV": "production",
            "SECRET_KEY": "s" * 48,
            "DEBUG": False,
            "SESSION_COOKIE_SECURE": False,
        })


def test_production_accepts_private_key_secure_cookie_and_disables_debug(tmp_path):
    app = create_app({
        "APP_ENV": "production",
        "SECRET_KEY": "s" * 48,
        "DEBUG": False,
        "SESSION_COOKIE_SECURE": True,
        "SQLALCHEMY_DATABASE_URI": f"sqlite:///{tmp_path / 'prod.sqlite3'}",
    })

    assert app.config["DEBUG"] is False
    assert app.config["SESSION_COOKIE_SECURE"] is True
    response = app.test_client().get("/health")
    assert response.headers["Strict-Transport-Security"] == "max-age=31536000"
