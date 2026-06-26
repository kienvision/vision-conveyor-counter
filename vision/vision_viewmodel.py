from PyQt6.QtCore import QObject, pyqtSignal, pyqtSlot, QThread
from PyQt6.QtGui import QPixmap
from utils.logger import logger
from utils.image_processing import convert_frame_to_pixmap
import multiprocessing as mp
import queue as _queue
import numpy as np


class _ResultReader(QThread):
    """Pumps results from the inference child process. Emits RAW arrays only —
    QPixmap conversion is done on the GUI thread (see VisionViewModel._on_raw_frame)."""
    frameReady = pyqtSignal(object, list, float, int)  # rgb ndarray, counts, fps, tracks
    modelLoaded = pyqtSignal(bool)

    def __init__(self, out_q):
        super().__init__()
        self._out_q = out_q
        self._running = True

    def run(self):
        while self._running:
            try:
                msg = self._out_q.get(timeout=0.2)
            except _queue.Empty:
                continue
            except (EOFError, OSError, ValueError):
                break
            kind = msg[0]
            if kind == "frame":
                _, rgb, counts, fps, tracks = msg
                self.frameReady.emit(rgb, list(counts), float(fps), int(tracks))
            elif kind == "model":
                self.modelLoaded.emit(bool(msg[1]))

    def stop(self):
        self._running = False


class VisionViewModel(QObject):
    """
    Drives YOLO inference in a SEPARATE PROCESS (see vision/vision_process.py).

    PyTorch and the HIK MVS camera SDK corrupt memory when sharing one process
    (Windows access violation / 0xc0000374). Running inference out-of-process is
    the definitive fix. The external interface (signals + methods) is unchanged,
    so main.py and the factory keep working as before.
    """
    visionResultReady = pyqtSignal(bool)
    frameOutputReady = pyqtSignal(QPixmap)
    countUpdated = pyqtSignal(list, float, int)
    modelLoaded = pyqtSignal(bool)

    def __init__(self, parameter=None):
        super().__init__()
        self.parameter = parameter
        self._proc = None
        self._frame_q = None
        self._ctrl_q = None
        self._out_q = None
        self._reader: _ResultReader | None = None

    def start(self):
        if self._proc is not None:
            logger.warning("Vision process already running.")
            return

        ctx = mp.get_context("spawn")
        self._frame_q = ctx.Queue(maxsize=1)   # drop-frame: only the latest frame
        self._ctrl_q = ctx.Queue()
        self._out_q = ctx.Queue()

        # Imported lazily so a re-import of main.py (in the child) stays cheap.
        from vision.vision_process import inference_loop
        self._proc = ctx.Process(
            target=inference_loop,
            args=(self._frame_q, self._ctrl_q, self._out_q),
            daemon=True,
            name="VisionInferenceProcess",
        )
        self._proc.start()

        self._reader = _ResultReader(self._out_q)
        # Queued delivery to this VM (lives on the GUI thread) → slot runs on GUI thread.
        self._reader.frameReady.connect(self._on_raw_frame)
        self._reader.modelLoaded.connect(self.modelLoaded)
        self._reader.start()
        logger.info("Vision inference process started.")

    @pyqtSlot(object, list, float, int)
    def _on_raw_frame(self, rgb: np.ndarray, counts: list, fps: float, tracks: int):
        # Runs on the GUI thread: safe to build a QPixmap here.
        self.frameOutputReady.emit(convert_frame_to_pixmap(rgb))
        self.countUpdated.emit(counts, fps, tracks)
        self.visionResultReady.emit(True)

    def process(self, frame: np.ndarray, vision_model: str = ""):
        if frame is None or frame.size == 0 or self._frame_q is None:
            return
        # Keep only the newest frame in the queue (drop-frame backpressure).
        try:
            self._frame_q.put_nowait(frame)
        except _queue.Full:
            try:
                self._frame_q.get_nowait()
            except _queue.Empty:
                pass
            try:
                self._frame_q.put_nowait(frame)
            except _queue.Full:
                pass

    def load_model(self, model_path: str):
        if self._ctrl_q is None:
            return
        params = {}
        p = self.parameter
        if p is not None:
            params = {
                "confidence": p.load_value("vision.confidence"),
                "imgsz": p.load_value("vision.imgsz"),
                "line_pos": int(p.load_value("vision.line_position") or 50) / 100.0,
                "direction": p.load_value("vision.direction"),
                "roi_y1": float(p.load_value("vision.roi_y1") or 0) / 100.0,
                "roi_y2": float(p.load_value("vision.roi_y2") or 100) / 100.0,
                "cpu_threads": p.load_value("vision.cpu_threads"),
            }
        self._ctrl_q.put(("load", model_path, params))

    def reset_counts(self):
        if self._ctrl_q is not None:
            self._ctrl_q.put(("reset",))

    def set_direction(self, direction: str):
        if self._ctrl_q is not None:
            self._ctrl_q.put(("direction", direction))

    def stop(self):
        try:
            if self._ctrl_q is not None:
                self._ctrl_q.put(("stop",))
        except Exception:
            pass
        if self._reader is not None:
            self._reader.stop()
            self._reader.wait(1500)
            self._reader = None
        if self._proc is not None:
            self._proc.join(timeout=3)
            if self._proc.is_alive():
                self._proc.terminate()
            self._proc = None
        logger.info("Vision process stopped.")
