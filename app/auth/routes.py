"""Student registration, sign-in, and sign-out routes."""

import re
from urllib.parse import urlsplit

from flask import Blueprint, session
from flask import flash, redirect, render_template, request, url_for
from flask_login import current_user, login_required, login_user, logout_user
from sqlalchemy import func, select
from sqlalchemy.exc import IntegrityError
from werkzeug.security import check_password_hash, generate_password_hash

from app.extensions import db
from app.models import User

auth_bp = Blueprint("auth", __name__, url_prefix="/auth")
EMAIL_PATTERN = re.compile(r"^[^\s@]+@[^\s@]+\.[^\s@]+$")


def _safe_local_path(target: str | None) -> str | None:
    """Accept only a local absolute path, never an external redirect target."""
    if not target or "\\" in target or any(ord(char) < 32 for char in target):
        return None
    parsed = urlsplit(target)
    if parsed.scheme or parsed.netloc or not target.startswith("/") or target.startswith("//"):
        return None
    return target


def _next_or_dashboard(target: str | None) -> str:
    return _safe_local_path(target) or url_for("dashboard.index")


@auth_bp.route("/register", methods=["GET", "POST"])
def register():
    """Register a student with a normalized email and hashed password."""
    next_target = _safe_local_path(request.values.get("next"))
    if current_user.is_authenticated:
        return redirect(_next_or_dashboard(next_target))

    form_values = {
        "full_name": request.form.get("full_name", "").strip(),
        "email": request.form.get("email", "").strip().lower(),
    }
    if request.method == "POST":
        password = request.form.get("password", "")
        confirm_password = request.form.get("confirm_password", "")

        if not form_values["full_name"] or not form_values["email"] or not password or not confirm_password:
            flash("Please complete all required fields.", "danger")
        elif len(form_values["full_name"]) > 120:
            flash("Full name must be 120 characters or fewer.", "danger")
        elif len(form_values["email"]) > 255 or not EMAIL_PATTERN.fullmatch(form_values["email"]):
            flash("Enter a valid email address.", "danger")
        elif len(password) < 8:
            flash("Password must be at least 8 characters long.", "danger")
        elif len(password) > 128:
            flash("Password must be 128 characters or fewer.", "danger")
        elif password != confirm_password:
            flash("Passwords do not match.", "danger")
        else:
            existing_user = db.session.execute(
                select(User.id).where(func.lower(User.email) == form_values["email"])
            ).scalar_one_or_none()
            if existing_user is not None:
                flash("An account with that email address already exists.", "danger")
            else:
                user = User(
                    full_name=form_values["full_name"],
                    email=form_values["email"],
                    password_hash=generate_password_hash(password),
                )
                db.session.add(user)
                try:
                    db.session.commit()
                except IntegrityError:
                    db.session.rollback()
                    flash("An account with that email address already exists.", "danger")
                else:
                    session.permanent = True
                    login_user(user, fresh=True)
                    flash("Your account is ready. Welcome to EduTech!", "success")
                    return redirect(_next_or_dashboard(next_target))

    return render_template(
        "register.html", form_values=form_values, next_target=next_target
    )


@auth_bp.route("/login", methods=["GET", "POST"])
def login():
    """Authenticate a student with a generic failure message."""
    next_target = _safe_local_path(request.values.get("next"))
    if current_user.is_authenticated:
        return redirect(_next_or_dashboard(next_target))

    email = request.form.get("email", "").strip().lower()
    if request.method == "POST":
        password = request.form.get("password", "")
        user = None
        if email and len(email) <= 255 and password:
            user = db.session.execute(
                select(User).where(func.lower(User.email) == email)
            ).scalar_one_or_none()

        if user is None or not check_password_hash(user.password_hash, password):
            flash("Invalid email or password.", "danger")
        else:
            session.permanent = True
            login_user(user, fresh=True)
            flash("You are signed in.", "success")
            return redirect(_next_or_dashboard(next_target))

    return render_template("login.html", email=email, next_target=next_target)


@auth_bp.post("/logout")
@login_required
def logout():
    """End the authenticated session."""
    logout_user()
    flash("You have been signed out.", "info")
    return redirect(url_for("auth.login"))
