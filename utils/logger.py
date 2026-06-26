import logging
from logging import Logger
from logging.handlers import RotatingFileHandler
import os, sys
from PyQt6.QtCore import QThread


class QtAwareFormatter(logging.Formatter):
    def format(self, record):
        # Get thread name from Qt if available
        current_qt_thread = QThread.currentThread()
        if isinstance(current_qt_thread, QThread):
            qt_thread_name = current_qt_thread.objectName()
            if qt_thread_name:
                record.threadName = qt_thread_name
        return super().format(record)


def get_logger(
    name: str = "AppLogger",
    log_file: str = "logs/app.log",
    level: int = logging.DEBUG
) -> Logger:
    """
    Returns a configured logger instance with both file and console handlers.

    Args:
        name (str): The name of the logger.
        log_file (str): Path to the log file.
        level (int): Logging level (e.g., logging.DEBUG, logging.INFO).

    Returns:
        logging.Logger: Configured logger.
    """
    # Ensure log directory exists
    
    log_dir = os.path.dirname(log_file)
    print(log_dir)
    os.makedirs(log_dir, exist_ok=True)

    logger = logging.getLogger(name)
    logger.setLevel(level)

    # Avoid duplicate handlers
    if not logger.handlers:
        formatter = QtAwareFormatter(
            fmt="%(asctime)s [%(levelname)s] [%(threadName)s] %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S"
        )

        # File handler with rotation
        file_handler = RotatingFileHandler(
            filename=log_file,
            maxBytes=5 * 1024 * 1024,  # 5 MB
            backupCount=5,
            encoding="utf-8"
        )
        file_handler.setFormatter(formatter)

        # Console handler
        console_handler = logging.StreamHandler()
        console_handler.setFormatter(formatter)

        logger.addHandler(file_handler)
        logger.addHandler(console_handler)

    # Prevent log propagation to root logger
    logger.propagate = False

    return logger


# Global default logger for system-wide usage
logger: Logger = get_logger()
