"""Development entry point for the EduTech Flask application."""

from app import create_app

app = create_app()


if __name__ == "__main__":
    app.run()
