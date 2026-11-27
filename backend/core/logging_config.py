
import logging
from pathlib import Path


def configure_logging(
    log_level: str = "INFO",
) -> None:

    log_directory = Path("logs")

    log_directory.mkdir(
        parents=True,
        exist_ok=True,
    )

    logging.basicConfig(
        level=getattr(
            logging,
            log_level.upper(),
            logging.INFO,
        ),

        format=(
            "%(asctime)s | "
            "%(levelname)s | "
            "%(name)s | "
            "%(message)s"
        ),

        handlers=[
            logging.FileHandler(
                log_directory / "application.log",
                encoding="utf-8",
            ),

            logging.StreamHandler(),
        ],
        force=True,
    )