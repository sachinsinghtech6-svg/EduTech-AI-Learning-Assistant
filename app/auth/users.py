"""User lookup helpers used by Flask-Login."""

from app.extensions import db
from app.models import User


def load_user(user_id: str) -> User | None:
    """Load a user by its integer primary key, returning None for invalid IDs."""
    try:
        numeric_id = int(user_id)
    except (TypeError, ValueError):
        return None
    return db.session.get(User, numeric_id)
