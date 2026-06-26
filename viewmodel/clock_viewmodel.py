from PyQt6.QtCore import QTimer, QTime, QDate, QObject, pyqtSignal
from dataclasses import dataclass


@dataclass
class Clock:
    date: str = ""
    time: str = ""

class ClockViewModel(QObject):
    """
    ViewModel to manage a real-time clock using PyQt6, following MVVM architecture.

    Emits:
        time_updated (Clock): Signal emitted every second with the updated time and date.
    """
    time_updated = pyqtSignal(Clock)

    def __init__(self) -> None:
        super().__init__()

        self._timer = QTimer(self)
        self._timer.timeout.connect(self._update_time)

        self._clock_data = Clock()
        self.start()

    def start(self) -> None:
        """Start the clock with 1-second interval updates."""
        self._timer.start(1000)


    def stop(self) -> None:
        """Stop the clock timer."""
        self._timer.stop()

    def _update_time(self) -> None:
        """Update internal Clock data and emit it to the View."""
        self._clock_data.time = QTime.currentTime().toString("HH:mm:ss")
        self._clock_data.date = QDate.currentDate().toString("dd MMM yyyy")
        self.time_updated.emit(self._clock_data)

    @property
    def current_clock(self) -> Clock:
        """Return the current Clock data."""
        return self._clock_data
