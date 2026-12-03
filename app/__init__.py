"""Application factory for EduTech."""

from collections.abc import Mapping
from pathlib import Path
import secrets
from typing import Any

import click
from flask import Flask, g, render_template
from flask_login import current_user
from flask_wtf.csrf import CSRFError
from sqlalchemy import event

from app.config import Config
from app.extensions import csrf, db, login_manager


def create_app(test_config: Mapping[str, Any] | None = None) -> Flask:
    """Create and configure a Flask application instance."""
    app = Flask(__name__, instance_relative_config=True)
    app.config.from_object(Config)
    if test_config is not None:
        app.config.from_mapping(test_config)
    _validate_production_config(app)

    db.init_app(app)
    login_manager.init_app(app)
    csrf.init_app(app)
    login_manager.login_view = "auth.login"
    login_manager.login_message = "Please sign in to continue."
    login_manager.login_message_category = "warning"
    login_manager.session_protection = "strong"

    with app.app_context():
        engine = db.engine
        if engine.dialect.name == "sqlite":
            @event.listens_for(engine, "connect")
            def enable_sqlite_foreign_keys(connection, _record) -> None:
                cursor = connection.cursor()
                cursor.execute("PRAGMA foreign_keys=ON")
                cursor.close()

    # Import models before database commands run so SQLAlchemy knows the tables.
    from app import models  # noqa: F401
    from app.auth.users import load_user

    login_manager.user_loader(load_user)

    from app.auth.routes import auth_bp
    from app.chat.api import chat_api_bp
    from app.chat.routes import chat_bp
    from app.dashboard.routes import dashboard_bp
    from app.documents.routes import documents_bp
    from app.evaluation.access import is_evaluation_admin
    from app.evaluation.routes import research_bp
    from app.main.routes import main_bp
    from app.rag.routes import rag_bp
    from app.database import initialize_database

    app.register_blueprint(main_bp)
    app.register_blueprint(auth_bp)
    app.register_blueprint(dashboard_bp)
    app.register_blueprint(documents_bp)
    app.register_blueprint(chat_bp)
    app.register_blueprint(chat_api_bp)
    app.register_blueprint(rag_bp)
    app.register_blueprint(research_bp)

    @app.context_processor
    def inject_research_access():
        return {
            "can_manage_research": is_evaluation_admin(current_user),
            "csp_nonce": getattr(g, "csp_nonce", ""),
        }

    @app.before_request
    def make_csp_nonce() -> None:
        g.csp_nonce = secrets.token_urlsafe(18)

    @app.after_request
    def add_security_headers(response):
        nonce = getattr(g, "csp_nonce", "")
        response.headers.setdefault("X-Content-Type-Options", "nosniff")
        response.headers.setdefault("X-Frame-Options", "DENY")
        response.headers.setdefault("Referrer-Policy", "same-origin")
        response.headers.setdefault(
            "Permissions-Policy", "camera=(), geolocation=(), microphone=()"
        )
        response.headers.setdefault(
            "Content-Security-Policy",
            "default-src 'self'; base-uri 'self'; object-src 'none'; "
            "frame-ancestors 'none'; form-action 'self'; "
            f"script-src 'self' https://cdn.jsdelivr.net 'nonce-{nonce}'; "
            "style-src 'self' https://cdn.jsdelivr.net 'unsafe-inline'; "
            "style-src-attr 'unsafe-inline'; img-src 'self' data:; "
            "font-src 'self' https://cdn.jsdelivr.net data:; connect-src 'self'",
        )
        if current_user.is_authenticated:
            response.headers["Cache-Control"] = "private, no-store"
        if app.config.get("SESSION_COOKIE_SECURE"):
            response.headers.setdefault("Strict-Transport-Security", "max-age=31536000")
        return response

    @app.cli.command("init-db")
    def init_db() -> None:
        """Create tables and apply pending versioned schema migrations."""
        applied = initialize_database()
        click.echo(
            "Database schema is current."
            if not applied else f"Applied migrations: {', '.join(applied)}"
        )

    @app.cli.command("db-upgrade")
    def db_upgrade() -> None:
        """Apply pending versioned schema migrations without deleting records."""
        applied = initialize_database()
        click.echo(
            "Database schema is current."
            if not applied else f"Applied migrations: {', '.join(applied)}"
        )

    @app.cli.command("index-documents")
    @click.option("--user-id", type=click.IntRange(min=1), default=None, help="Limit indexing to one user.")
    def index_documents(user_id: int | None) -> None:
        """Synchronize processed chunks into their users' FAISS indexes."""
        from sqlalchemy import select

        from app.models import User
        from app.vectorstore.indexing import IndexingError, index_user_documents

        if user_id is None:
            user_ids = db.session.scalars(select(User.id).order_by(User.id)).all()
        else:
            user_ids = [user_id]
        failed = 0
        for selected_user_id in user_ids:
            try:
                summary = index_user_documents(selected_user_id)
            except IndexingError as exc:
                click.echo(f"User {selected_user_id}: {exc}", err=True)
                failed += 1
                continue
            click.echo(
                f"User {selected_user_id}: indexed {summary.indexed_chunks}, "
                f"unchanged {summary.unchanged_chunks}, removed {summary.removed_vectors}."
            )
        if failed:
            raise click.ClickException(f"Indexing failed for {failed} user(s).")

    @app.cli.command("rebuild-faiss-index")
    @click.option("--user-id", type=click.IntRange(min=1), default=None, help="Limit rebuilding to one user.")
    def rebuild_faiss_index(user_id: int | None) -> None:
        """Rebuild one or all per-user FAISS indexes from database chunks."""
        from sqlalchemy import select

        from app.models import User
        from app.vectorstore.indexing import IndexingError, rebuild_user_index

        if user_id is None:
            user_ids = db.session.scalars(select(User.id).order_by(User.id)).all()
        else:
            user_ids = [user_id]
        failed = 0
        for selected_user_id in user_ids:
            try:
                summary = rebuild_user_index(selected_user_id)
            except IndexingError as exc:
                click.echo(f"User {selected_user_id}: {exc}", err=True)
                failed += 1
                continue
            click.echo(f"User {selected_user_id}: rebuilt {summary.indexed_chunks} chunk vector(s).")
        if failed:
            raise click.ClickException(f"Index rebuild failed for {failed} user(s).")

    @app.cli.command("check-groq-model")
    def check_groq_model() -> None:
        """Check configured model access for the local Groq API account."""
        from app.rag.llm import GroqServiceError, groq_service_from_config

        try:
            details = groq_service_from_config().verify_model()
        except GroqServiceError as exc:
            raise click.ClickException(str(exc)) from exc
        click.echo(f"Groq model {details.model_identifier} is available to this API key.")
        if details.context_window is not None:
            click.echo(f"Context window: {details.context_window} tokens.")
        if details.max_completion_tokens is not None:
            click.echo(f"Maximum completion: {details.max_completion_tokens} tokens.")

    @app.cli.command("validate-evaluation-dataset")
    @click.option(
        "--dataset",
        type=click.Path(exists=True, dir_okay=False, path_type=Path),
        default=None,
        help="Path to a versioned evaluation JSON file.",
    )
    def validate_evaluation_dataset(dataset) -> None:
        """Validate a research dataset and its verified reference fields."""
        from app.evaluation.dataset import DEFAULT_DATASET_PATH, DatasetValidationError, load_dataset
        from app.evaluation.runner import EvaluationRunError, verify_dataset_corpus

        path = dataset or DEFAULT_DATASET_PATH
        try:
            loaded = load_dataset(
                path,
                max_questions=int(app.config.get("EVALUATION_MAX_QUESTIONS", 30)),
                require_validated=True,
            )
        except DatasetValidationError as exc:
            raise click.ClickException(str(exc)) from exc
        corpus_user_id = app.config.get("EVALUATION_CORPUS_USER_ID")
        if corpus_user_id:
            try:
                verify_dataset_corpus(loaded, int(corpus_user_id))
            except EvaluationRunError as exc:
                raise click.ClickException(str(exc)) from exc
        click.echo(
            f"Validated dataset {loaded.version}: {len(loaded.questions)} questions "
            f"({loaded.sha256})."
        )

    @app.cli.command("evaluate")
    @click.option(
        "--dataset",
        type=click.Path(exists=True, dir_okay=False, path_type=Path),
        default=None,
        help="Path to a versioned, validated evaluation JSON file.",
    )
    @click.option("--resume-run", type=click.IntRange(min=1), default=None)
    @click.option("--delay-seconds", type=click.FloatRange(min=0, max=60), default=None)
    def evaluate(dataset, resume_run, delay_seconds) -> None:
        """Run or resume the explicit paired baseline/RAG experiment."""
        from app.evaluation.dataset import DEFAULT_DATASET_PATH, DatasetValidationError, load_dataset
        from app.evaluation.runner import EvaluationRunError, run_experiment

        path = dataset or DEFAULT_DATASET_PATH
        try:
            loaded = load_dataset(
                path,
                max_questions=int(app.config.get("EVALUATION_MAX_QUESTIONS", 30)),
                require_validated=True,
            )
            run = run_experiment(
                loaded,
                delay_seconds=delay_seconds,
                resume_run_id=resume_run,
            )
        except (DatasetValidationError, EvaluationRunError) as exc:
            raise click.ClickException(str(exc)) from exc
        click.echo(
            f"Evaluation run {run.id}: {run.status}; "
            f"{run.completed_questions}/{run.total_questions} paired questions completed."
        )
        if run.status != "completed":
            raise click.ClickException(
                f"Some model requests failed. Results are saved; resume with --resume-run {run.id}."
            )

    @app.errorhandler(CSRFError)
    def handle_csrf_error(_error):
        return render_template("csrf_error.html"), 400

    return app


def _validate_production_config(app: Flask) -> None:
    """Reject the most dangerous production misconfiguration at startup."""
    if app.testing or str(app.config.get("APP_ENV", "")).lower() not in {"prod", "production"}:
        return
    secret = app.config.get("SECRET_KEY")
    if (
        not isinstance(secret, str)
        or len(secret) < 32
        or secret.startswith("replace-with-")
    ):
        raise RuntimeError(
            "Production requires a private SECRET_KEY of at least 32 characters."
        )
    if app.config.get("DEBUG"):
        raise RuntimeError("Flask debug mode must be disabled in production.")
    if not app.config.get("SESSION_COOKIE_SECURE"):
        raise RuntimeError(
            "Production requires SESSION_COOKIE_SECURE=true behind HTTPS."
        )
