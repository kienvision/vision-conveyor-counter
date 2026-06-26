from PyQt6.QtCore import QObject, pyqtSignal
from datetime import datetime
from utils.logger import logger


class LogViewModel(QObject):
    """
    ViewModel to handle logging events and signal new logs to the View.
    """
    new_log = pyqtSignal(str)

    def __init__(self) -> None:
        super().__init__()
        # Define which log levels should be processed
        self._enabled_levels = {"INFO", "DEBUG", "WARNING", "ERROR"}

    def add_log(self, level: str, message: str) -> None:
        """
        Emits a formatted log message to the UI and logs it to the system logger.

        Args:
            level (str): Logging level (INFO, DEBUG, WARNING, ERROR).
            message (str): The message to be logged.
        """
        level = level.upper()
        if level not in self._enabled_levels:
            return

        timestamp = datetime.now().strftime("%Y-%m-%d / %H:%M:%S")
        log_entry = f"{timestamp} [{level}] {message}"
        self.new_log.emit(log_entry)
        self._log_to_system(level, message)

    def _log_to_system(self, level: str, message: str) -> None:
        """
        Routes the message to the appropriate logger method.

        Args:
            level (str): Logging level.
            message (str): The log message.
        """
        log_method = {
            "INFO": logger.info,
            "DEBUG": logger.debug,
            "WARNING": logger.warning,
            "ERROR": logger.error
        }.get(level)

        if log_method:
            log_method(message)
