FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    HOME=/home/edutech \
    HF_HOME=/data/model_cache

WORKDIR /app

RUN groupadd --system --gid 10001 edutech \
    && useradd --system --uid 10001 --gid edutech --create-home edutech \
    && mkdir -p /data \
    && chown -R edutech:edutech /data /home/edutech

COPY requirements.txt ./requirements.txt
RUN python -m pip install --no-cache-dir -r requirements.txt

COPY --chown=edutech:edutech . .

USER 10001:10001
EXPOSE 8000

CMD ["sh", "-c", "exec gunicorn --bind 0.0.0.0:${PORT:-8000} --workers ${GUNICORN_WORKERS:-1} --threads ${GUNICORN_THREADS:-4} --timeout ${GUNICORN_TIMEOUT:-120} --access-logfile - --error-logfile - wsgi:app"]
