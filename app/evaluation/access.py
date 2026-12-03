"""Allowlist-based access to research records and review actions."""

from __future__ import annotations

from functools import wraps

from flask import abort, current_app
from flask_login import current_user


def is_evaluation_admin(user=None) -> bool:
    """Return true only for an explicitly configured research-admin email."""
    user = current_user if user is None else user
    if not getattr(user, "is_authenticated", False) or not getattr(user, "email", None):
        return False
    configured = current_app.config.get("EVALUATION_ADMIN_EMAILS", ())
    if isinstance(configured, str):
        addresses = configured.split(",")
    else:
        addresses = configured or ()
    allowed = {str(email).strip().casefold() for email in addresses if str(email).strip()}
    return user.email.strip().casefold() in allowed


def evaluation_admin_required(view):
    """Deny evaluation inspection and review unless the user is allowlisted."""
    @wraps(view)
    def wrapped(*args, **kwargs):
        if not is_evaluation_admin():
            abort(403)
        return view(*args, **kwargs)

    return wrapped
