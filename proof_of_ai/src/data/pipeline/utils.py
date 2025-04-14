"""Sound Patrol, 2025

Helper functions for the data pipeline.
"""

import os
import logging
import sys

# Add project root to Python path
project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "../.."))
sys.path.append(project_root)
import glob
from lib.snowcrash.logging.sclogger_v2 import SnowcrashLoggerBuilder
import time

logger = (
    SnowcrashLoggerBuilder()
    .with_level(logging.INFO)
    .with_datadog()
    .with_file_by_size()
    .with_stdout()
    .build("ai_detect_service.experiments." + __name__)
)


def log_progress(
    completed: int, total: int, start_time: float, task_name: str = "files"
):
    """Helper function to log progress with ETA"""
    elapsed = time.time() - start_time
    avg_time = elapsed / completed
    remaining = total - completed
    eta_seconds = remaining * avg_time
    eta_hours = int(eta_seconds // 3600)
    eta_minutes = int((eta_seconds % 3600) // 60)
    logger.info(
        f"Processed {completed}/{total} {task_name}. "
        f"Avg time per file: {avg_time:.2f}s. "
        f"ETA: {eta_hours}h {eta_minutes}m remaining"
    )


def count_files(pattern: str) -> int:
    """Helper function to count files matching a pattern"""
    return len(glob.glob(pattern))
