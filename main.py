"""Streamlit launcher for the Flask student portal."""

import os
from threading import Thread

import streamlit as st
from werkzeug.serving import make_server

from app import create_app
from app.database import initialize_database

st.set_page_config(
    page_title="EduTech | AI Learning Assistant",
    page_icon="📚",
    layout="centered",
)

PORTAL_PORT = int(os.environ.get("EDUTECH_PORTAL_PORT", "5050"))
PORTAL_HOST = "127.0.0.1"
PORTAL_URL = f"http://{PORTAL_HOST}:{PORTAL_PORT}"


@st.cache_resource(show_spinner=False)
def start_flask_portal():
    """Start one local Flask server for this Streamlit process."""
    flask_app = create_app()
    with flask_app.app_context():
        initialize_database()

    server = make_server(PORTAL_HOST, PORTAL_PORT, flask_app, threaded=True)
    Thread(target=server.serve_forever, name="edutech-flask", daemon=True).start()
    return server

st.title("EduTech — Student Portal")
st.write("Your personal space for organized, focused learning.")

if not os.environ.get("SECRET_KEY"):
    st.error("Set SECRET_KEY in your local .env file before opening the student portal.")
    st.stop()

try:
    start_flask_portal()
except OSError:
    st.error(
        f"The student portal could not start on port {PORTAL_PORT}. "
        "Stop the other service using that port, then rerun this app."
    )
    st.stop()

st.success("Your student portal is ready.")
st.link_button("Open EduTech", PORTAL_URL, type="primary")
st.caption("The portal opens in a new tab and runs locally on this computer.")
