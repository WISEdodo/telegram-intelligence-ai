"""
src/jobs/celery_app.py
----------------------
Celery instance configuration.
Uses Redis as both the message Broker (queue) and the Result Backend.
"""

import os
from celery import Celery

REDIS_URL = os.getenv("REDIS_URL", "redis://localhost:6379/0")

celery_app = Celery(
    "telegram_intelligence",
    broker=REDIS_URL,
    backend=REDIS_URL,
    include=["src.jobs.tasks"],
)

# Optional configurations
celery_app.conf.update(
    task_serializer="json",
    accept_content=["json"],
    result_serializer="json",
    timezone="UTC",
    enable_utc=True,
    task_track_started=True,
)