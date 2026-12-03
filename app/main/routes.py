"""Home and health-check routes."""

from flask import Blueprint, jsonify, redirect, render_template, url_for
from flask_login import current_user
from sqlalchemy import text
from sqlalchemy.exc import SQLAlchemyError

from app.extensions import db
from app.migrations import MIGRATIONS

main_bp = Blueprint("main", __name__)


@main_bp.get("/")
def index():
    """Render the project landing page."""
    if current_user.is_authenticated:
        return redirect(url_for("dashboard.index"))
    return render_template("index.html")


@main_bp.get("/health")
def health():
    """Expose a lightweight liveness check."""
    return jsonify(status="ok"), 200


@main_bp.get("/health/ready")
def readiness():
    """Check database connectivity for deployment readiness probes."""
    try:
        versions = set(db.session.execute(
            text("SELECT version FROM schema_migrations")
        ).scalars())
    except SQLAlchemyError:
        db.session.rollback()
        return jsonify(status="unavailable"), 503
    if not {version for version, _upgrade in MIGRATIONS}.issubset(versions):
        return jsonify(status="unavailable"), 503
    return jsonify(status="ready"), 200
