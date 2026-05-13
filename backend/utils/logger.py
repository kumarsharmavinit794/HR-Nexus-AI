import logging
from logging.handlers import RotatingFileHandler
from pathlib import Path

from ..config import settings


def setup_logger() -> logging.Logger:
    Path(settings.log_dir).mkdir(parents=True, exist_ok=True)

    logger = logging.getLogger("hrbot")
    if logger.handlers:
        return logger

    logger.setLevel(getattr(logging, settings.log_level))
    logger.propagate = False

    file_handler = RotatingFileHandler(
        Path(settings.log_dir) / "app.log",
        maxBytes=10 * 1024 * 1024,
        backupCount=5,
        encoding="utf-8",
    )
    console_handler = logging.StreamHandler()

    formatter = logging.Formatter("%(asctime)s - %(name)s - %(levelname)s - %(message)s")
    file_handler.setFormatter(formatter)
    console_handler.setFormatter(formatter)

    logger.addHandler(file_handler)
    logger.addHandler(console_handler)

    return logger


logger = setup_logger()
