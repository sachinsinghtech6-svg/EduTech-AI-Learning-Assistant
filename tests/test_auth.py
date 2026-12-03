"""Registration, login, logout, validation, and CSRF coverage."""

import pytest
from werkzeug.security import check_password_hash

from app.extensions import db
from app.models import User
from tests.conftest import add_user, csrf_token, post_form


def register_data(**updates):
    data = {
        "full_name": "Avery Student",
        "email": "avery@example.edu",
        "password": "correct-horse-123",
        "confirm_password": "correct-horse-123",
    }
    data.update(updates)
    return data


def test_registration_creates_hashed_user_and_signs_in(client, app):
    response = post_form(client, "/auth/register", register_data())

    assert response.status_code == 302
    assert response.headers["Location"].endswith("/dashboard/")
    with client.session_transaction() as session:
        assert session.permanent is True
    with app.app_context():
        user = db.session.execute(
            db.select(User).where(User.email == "avery@example.edu")
        ).scalar_one()
        assert user.full_name == "Avery Student"
        assert user.password_hash != "correct-horse-123"
        assert check_password_hash(user.password_hash, "correct-horse-123")

    assert client.get("/dashboard/").status_code == 200


def test_duplicate_email_is_rejected_case_insensitively(client, app):
    with app.app_context():
        add_user("Existing Student", "Avery@Example.edu")

    response = post_form(
        client,
        "/auth/register",
        register_data(email="Avery@Example.edu"),
    )

    assert response.status_code == 200
    assert b"already exists" in response.data
    with app.app_context():
        assert db.session.scalar(db.select(db.func.count(User.id))) == 1


@pytest.mark.parametrize(
    ("updates", "expected_message"),
    [
        ({"full_name": ""}, b"complete all required fields"),
        ({"email": "not-an-email"}, b"valid email address"),
        ({"password": "short", "confirm_password": "short"}, b"at least 8 characters"),
        ({"confirm_password": "different-password"}, b"do not match"),
    ],
)
def test_invalid_registration_is_rejected(client, app, updates, expected_message):
    response = post_form(client, "/auth/register", register_data(**updates))

    assert response.status_code == 200
    assert expected_message in response.data
    with app.app_context():
        assert db.session.scalar(db.select(db.func.count(User.id))) == 0


def test_login_accepts_valid_credentials(client, app):
    with app.app_context():
        add_user("Avery Student", "avery@example.edu")

    response = post_form(
        client,
        "/auth/login",
        {"email": "AVERY@example.edu", "password": "secure-password-123"},
    )

    assert response.status_code == 302
    assert response.headers["Location"].endswith("/dashboard/")
    assert client.get("/dashboard/").status_code == 200


def test_login_failure_message_does_not_reveal_account_existence(client, app):
    with app.app_context():
        add_user("Avery Student", "avery@example.edu")

    known_email = post_form(
        client,
        "/auth/login",
        {"email": "avery@example.edu", "password": "wrong-password"},
    )
    unknown_email = post_form(
        client,
        "/auth/login",
        {"email": "unknown@example.edu", "password": "wrong-password"},
    )

    assert known_email.status_code == 200
    assert unknown_email.status_code == 200
    assert b"Invalid email or password." in known_email.data
    assert b"Invalid email or password." in unknown_email.data


def test_login_rejects_external_next_url(client, app):
    with app.app_context():
        add_user("Avery Student", "avery@example.edu")

    response = post_form(
        client,
        "/auth/login?next=https://attacker.example/",
        {"email": "avery@example.edu", "password": "secure-password-123"},
    )

    assert response.status_code == 302
    assert response.headers["Location"].endswith("/dashboard/")
    assert "attacker.example" not in response.headers["Location"]


def test_logout_ends_authenticated_session(client, app):
    with app.app_context():
        add_user("Avery Student", "avery@example.edu")
    post_form(client, "/auth/login", {"email": "avery@example.edu", "password": "secure-password-123"})

    token = csrf_token(client, "/dashboard/")
    response = client.post("/auth/logout", data={"csrf_token": token})

    assert response.status_code == 302
    protected_response = client.get("/dashboard/")
    assert protected_response.status_code == 302
    assert "/auth/login" in protected_response.headers["Location"]


def test_missing_csrf_token_is_rejected(client):
    response = client.post("/auth/register", data=register_data())

    assert response.status_code == 400
    assert b"form has expired or could not be verified" in response.data


def test_authenticated_user_is_redirected_away_from_login(client):
    post_form(client, "/auth/register", register_data())

    response = client.get("/auth/login")

    assert response.status_code == 302
    assert response.headers["Location"].endswith("/dashboard/")


def test_registration_rejects_missing_confirmation(client):
    response = post_form(
        client,
        "/auth/register",
        register_data(confirm_password=""),
    )

    assert response.status_code == 200
    assert b"complete all required fields" in response.data
