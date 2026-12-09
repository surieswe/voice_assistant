import logging
from pathlib import Path

from config.settings import settings


def setup_logging() -> None:
    """Configure application-wide logging."""

    log_path = settings.get_path(settings.log_file)

    Path(log_path).parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    logging.basicConfig(
        level=getattr(
            logging,
            settings.log_level.upper(),
            logging.INFO,
        ),
        format=("%(asctime)s | %(levelname)s | %(name)s | %(message)s"),
        handlers=[
            logging.StreamHandler(),
            logging.FileHandler(
                log_path,
                encoding="utf-8",
            ),
        ],
        force=True,
    )
