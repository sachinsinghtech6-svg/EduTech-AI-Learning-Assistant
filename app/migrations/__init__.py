"""Small, explicit schema migration registry for EduTech."""

from app.migrations.v0001_phase0_to_phase6 import upgrade as upgrade_phase0_to_phase6
from app.migrations.v0002_chat_request_usage import upgrade as upgrade_chat_request_usage


MIGRATIONS = (
    ("0001_phase0_to_phase6", upgrade_phase0_to_phase6),
    ("0002_chat_request_usage", upgrade_chat_request_usage),
)
