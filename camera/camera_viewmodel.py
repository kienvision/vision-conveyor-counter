from PyQt6.QtCore import QObject, pyqtSignal, pyqtSlot, QMetaObject, Qt, QThread
from utils.logger import logger
from camera.camera_worker import CameraWorker
from camera.camera_types import CameraConnectionDetails
import numpy as np

class CameraViewModel(QObject):
    """
    ViewModel responsible for managing the camera logic in a MVVM architecture.
    It handles the worker thread and emits signals to update the View with new frame data.
    """

    ui_camera_event = pyqtSignal(CameraConnectionDetails)
    on_frame_ready = pyqtSignal(np.ndarray, str)
    _pauseRequest = pyqtSignal()
    _resumeRequest = pyqtSignal()

    def __init__(self, camera_id: str):
        super().__init__()
        self.camera_worker: CameraWorker | None = None
        self.camera_thread: QThread | None = None
        self.camera_id = camera_id

        self._buffer_a = None
        self._buffer_b = None
        self._use_buffer_a = True
        self._initialized = False
        self._new_frame_ready = False
        
        self._last_detail_emitted = CameraConnectionDetails()

    @pyqtSlot()
    def start(self):
        """
        Starts the camera worker in a separate thread.
        """
        if self.camera_thread is not None:
            logger.warning("Camera thread is already running.")
            return

        # 🧵 Create and start the worker thread
        self.camera_thread = QThread()
        self.camera_thread.setObjectName("CameraWorkerThread")
        self.camera_worker = CameraWorker(self.camera_id)
        self.camera_worker.moveToThread(self.camera_thread)

        # 🔗 Connect signals
        self.camera_worker.finished.connect(self._on_worker_finished)
        self.camera_worker.frame_captured.connect(self._on_camera_status)
        self.camera_thread.started.connect(self.camera_worker.start)
        self._pauseRequest.connect(self.camera_worker.pause_capture)
        self._resumeRequest.connect(self.camera_worker.resume_capture)
        
        self.camera_thread.start()

    def pause(self):
        self._pauseRequest.emit()

    def resume(self):
        self._resumeRequest.emit()

    def _allocate_buffers(self, shape, dtype):
        logger.info(f"Allocating double buffers with shape: {shape}, dtype: {dtype}")
        self._buffer_a = np.zeros(shape, dtype=dtype)
        self._buffer_b = np.zeros(shape, dtype=dtype)
        self._initialized = True

    def _on_camera_status(self, detail: CameraConnectionDetails):
        # Worker luôn ghi vào buffer A
        frame = detail.frame

        if not self._initialized and frame is not None:
            self._allocate_buffers(frame.shape, frame.dtype)

        if frame is not None:
            # Zero-lock double buffering
            target_buffer = self._buffer_a if self._use_buffer_a else self._buffer_b
            np.copyto(target_buffer, frame, casting='unsafe')
            self._new_frame_ready = True
            self._use_buffer_a = not self._use_buffer_a  # Flip buffer
        
        self.ui_camera_event.emit(detail)

    @pyqtSlot()
    def get_latest_frame(self, vision_model: str =''):
        if not self._initialized or not self._new_frame_ready:
            logger.warning("No frame available yet.")
            return
        source_buffer = self._buffer_b if self._use_buffer_a else self._buffer_a
        self.on_frame_ready.emit(source_buffer.copy(), vision_model)

        self._new_frame_ready = False  # Reset after serving


    @pyqtSlot()
    def stop(self):
        """
        Stops the camera worker and cleans up the thread.
        """
        if not self.camera_worker or not self.camera_thread:
            logger.warning("No active camera worker to stop.")
            return

        # 🛑 Stop the worker thread gracefully using queued connection
        QMetaObject.invokeMethod(
            self.camera_worker,
            "stop",
            Qt.ConnectionType.QueuedConnection
        )

    @pyqtSlot()
    def _on_worker_finished(self):
        """
        Slot called when the worker signals it's finished.
        Cleans up the thread and closes camera resources.
        """

        if self.camera_thread:
            self.camera_thread.quit()
            self.camera_thread.wait()
            self.camera_thread = None

        self.camera_worker = None

