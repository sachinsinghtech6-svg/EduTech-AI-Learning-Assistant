"""Server-rendered chat workspace and frontend integration contracts."""

from app.extensions import db
from app.models import Conversation, User
from tests.conftest import add_user, post_form


def sign_in(client, app, email: str = "chat-ui@example.edu"):
    with app.app_context():
        if db.session.scalar(db.select(User).where(User.email == email)) is None:
            add_user("Avery Student", email)
    return post_form(
        client,
        "/auth/login",
        {"email": email, "password": "secure-password-123"},
    )


def test_chat_page_uses_authenticated_api_contract_and_shared_navigation(client, app):
    sign_in(client, app)

    response = client.get("/chat/")
    html = response.get_data(as_text=True)

    assert response.status_code == 200
    assert 'data-chat-root' in html
    assert 'data-create-url="/api/chat/"' in html
    assert 'data-conversations-url="/api/chat/conversations"' in html
    assert 'data-csrf-url="/api/chat/csrf-token"' in html
    assert 'id="chat-question"' in html
    assert 'name="csrf_token"' in html  # The shared shell protects the browser session.
    assert 'aria-current="page">AI Chat' in html
    assert "No processed PDFs yet" in html

    script = client.get("/static/js/chat.js")
    assert script.status_code == 200
    assert "innerHTML" not in script.get_data(as_text=True)


def test_chat_page_reopens_only_owned_conversation(client, app):
    with app.app_context():
        owner = add_user("Conversation Owner", "owner-chat-ui@example.edu")
        other = add_user("Different Student", "other-chat-ui@example.edu")
        own_conversation = Conversation(user_id=owner.id, title="Cell revision")
        private_conversation = Conversation(user_id=other.id, title="Private study notes")
        db.session.add_all([own_conversation, private_conversation])
        db.session.commit()
        own_id = own_conversation.id
        private_id = private_conversation.id

    sign_in(client, app, "owner-chat-ui@example.edu")
    own_page = client.get(f"/chat/?conversation_id={own_id}")
    private_page = client.get(f"/chat/?conversation_id={private_id}")

    assert own_page.status_code == 200
    assert f'data-active-conversation="{own_id}"' in own_page.get_data(as_text=True)
    assert private_page.status_code == 404
