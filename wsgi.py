"""Production WSGI entry point for Gunicorn and other WSGI servers."""

from werkzeug.middleware.proxy_fix import ProxyFix

from app import create_app


app = create_app()

if app.config.get("TRUST_PROXY_HEADERS"):
    # Set this only when one trusted reverse proxy sits directly in front of
    # the app. Host headers are intentionally not trusted from forwarded data.
    app.wsgi_app = ProxyFix(app.wsgi_app, x_for=1, x_proto=1)
