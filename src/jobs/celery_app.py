"""
src/jobs/celery_app.py
----------------------
Celery instance configuration.
Uses Redis as both the message Broker (queue) and the Result Backend.
"""

import os
from celery import Celery
from celery.schedules import crontab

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
    timezone="Asia/Kolkata",  # Match your local time for 8:00 AM digests
    enable_utc=False,
    task_track_started=True,
    beat_schedule={
        "hourly-telegram-sync": {
            "task": "tasks.sync_and_process",
            "schedule": crontab(minute=0),  # Every hour at :00
        },
        "daily-morning-digest": {
            "task": "tasks.compile_and_send_digest",
            "schedule": crontab(hour=8, minute=0),  # Every day at 8:00 AM
        },
    },
)