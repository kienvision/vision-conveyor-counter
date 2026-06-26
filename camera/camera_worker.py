from PyQt6.QtCore import QObject, QTimer, pyqtSignal, pyqtSlot

import numpy as np
from utils.image_processing import convert_frame_to_pixmap
from utils.logger import logger
from utils.c_ext_lock import c_ext_lock
from camera.camera_model import Camera
from camera.camera_types import CameraConnectionDetails
from config.config_manager import ConfigManager

class CameraWorker(QObject):
    """
    A worker class that captures frames from a camera in a separate thread.
    Uses a QTimer to periodically retrieve frames and emits signals accordingly.

    Signals:
        frame_captured (CameraConnectionDetails): Emitted every time a frame is captured.
        camera_status (bool): Emitted with True if a frame is successfully retrieved, else False.
        finished (): Emitted when the worker is stopped.
    """

    frame_captured = pyqtSignal(CameraConnectionDetails)
    finished = pyqtSignal()

    def __init__(self, camera_id: str):
        super().__init__()
        self.camera = Camera(camera_id)
        self._timer = QTimer(self)
        # Capture cadence is config-driven; default 150ms (~6 FPS) suits CPU-only YOLO.
        try:
            interval = int(ConfigManager().get("camera.capture_interval_ms", 150) or 150)
        except Exception:
            interval = 150
        self._timer.setInterval(max(10, interval))
        self._timer.timeout.connect(self._capture_frame)
        self._is_running = False
        self._retry_timer = QTimer(self)
        self._retry_timer.setSingleShot(True)
        self._retry_timer.timeout.connect(self._do_reinit)
        self._waiting_retry = False
        self._paused = False

    @pyqtSlot()
    def start(self):
        """
        Start the internal timer to begin capturing frames.
        """
        if not self._is_running:
            self._is_running = True
            self._timer.start()
    
        else:
            logger.warning("CameraWorker already running.")

    @pyqtSlot()
    def _capture_frame(self):
        details = CameraConnectionDetails()
        if not self.camera.is_connected:
            self.frame_captured.emit(details)
            if not self._waiting_retry:
                self._waiting_retry = True
                self._timer.stop()
                self._retry_timer.start(10000)
            return
        try:
            with c_ext_lock:
                frame = self.camera.get_frame()
            if isinstance(frame, np.ndarray) and frame.size > 0:
                details.camera_status = True
                details.frame = frame
                details.framePixmap = convert_frame_to_pixmap(frame)
            self.frame_captured.emit(details)
        except Exception as e:
            logger.error(f"Frame grab failed: {e}")
            self.frame_captured.emit(details)
            if not self._waiting_retry:
                self._waiting_retry = True
                self._timer.stop()
                self._retry_timer.start(10000)

    @pyqtSlot()
    def _do_reinit(self):
        self._waiting_retry = False
        logger.info("CameraWorker: retrying reinitialise...")
        with c_ext_lock:
            self.camera.reinitialise()
        if not self._paused:
            self._timer.start()

    @pyqtSlot()
    def pause_capture(self):
        self._paused = True
        self._timer.stop()

    @pyqtSlot()
    def resume_capture(self):
        self._paused = False
        if not self._waiting_retry:
            self._timer.start()

    @pyqtSlot()
    def stop(self):
        """
        Stop the timer and emit the `finished` signal.
        """
        if self._timer.isActive():
            self._timer.stop()
        self._is_running = False
        self.camera.close()
        logger.info("Camera Worker stopped.")
        self.finished.emit()