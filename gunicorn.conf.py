"""
Gunicorn configuration for production deployment.

Usage:
    gunicorn -c gunicorn.conf.py server.main:app
"""

import multiprocessing
import os

# --- Server Socket ---
bind = f"{os.getenv('APP_HOST', '0.0.0.0')}:{os.getenv('APP_PORT', '8000')}"

# --- Worker Processes ---
# Default: 2× CPU cores + 1  (capped at env override)
workers = int(os.getenv("APP_WORKERS", min(multiprocessing.cpu_count() * 2 + 1, 4)))
worker_class = "uvicorn.workers.UvicornWorker"

# --- Timeouts ---
timeout = 120          # seconds before a worker is killed (SBERT encoding is slow)
graceful_timeout = 30  # seconds to finish serving after SIGTERM
keepalive = 5          # seconds to wait for the next request on Keep-Alive

# --- Logging ---
accesslog = "-"        # stdout
errorlog = "-"         # stdout
loglevel = os.getenv("LOG_LEVEL", "info").lower()

# --- Process Naming ---
proc_name = "ag_news_mlops"

# --- Lifecycle Hooks ---
def on_starting(server):
    """Called just before the master process is initialized."""
    server.log.info("AG News MLOps — Gunicorn master starting")


def post_fork(server, worker):
    """Called just after a worker has been forked."""
    server.log.info(f"Worker spawned (pid: {worker.pid})")
