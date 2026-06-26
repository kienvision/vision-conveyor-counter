from PyQt6.QtCore import QObject, pyqtSignal, pyqtSlot
from PyQt6.QtGui import QPixmap
import numpy as np
import cv2
import time
from utils.image_processing import convert_frame_to_pixmap
from utils.c_ext_lock import c_ext_lock


class VisionWorker(QObject):
    frameOutputReady = pyqtSignal(QPixmap)
    countUpdated = pyqtSignal(list, float, int)
    visionResultReady = pyqtSignal(bool)
    modelLoaded = pyqtSignal(bool)
    frameDone = pyqtSignal()  # emitted after EVERY process() call (drop-frame handshake)

    def __init__(self, parameter):
        super().__init__()
        self.parameter = parameter
        self.model = None
        self.confidence = float(parameter.load_value("vision.confidence") or 0.5)
        self.line_pos = int(parameter.load_value("vision.line_position") or 50) / 100.0
        self.direction = parameter.load_value("vision.direction") or "Top→Bottom"
        # CPU-only inference tuning
        self.device = "cpu"
        self.imgsz = int(parameter.load_value("vision.imgsz") or 640)
        # ROI band (% of frame height); roi_y2<=roi_y1 means "full frame"
        self.roi_y1 = float(parameter.load_value("vision.roi_y1") or 0) / 100.0
        self.roi_y2 = float(parameter.load_value("vision.roi_y2") or 100) / 100.0
        self._cpu_threads = int(parameter.load_value("vision.cpu_threads") or 0)
        self.counts = [0] * 10
        self.track_prev_y = {}
        self._fps_count = 0
        self._fps_time = time.time()
        self.fps = 0.0

    def _apply_cpu_threads(self):
        """Limit native thread pools so camera/PLC/UI threads keep cores. Best-effort."""
        try:
            cv2.setNumThreads(0)  # let YOLO own the CPU; avoids OpenCV/torch oversubscription
        except Exception:
            pass
        try:
            import torch
            import os
            n = self._cpu_threads
            if n <= 0:
                try:
                    import psutil
                    n = psutil.cpu_count(logical=False) or os.cpu_count() or 4
                except Exception:
                    n = os.cpu_count() or 4
            torch.set_num_threads(max(1, int(n)))
        except Exception:
            pass

    @pyqtSlot(object)
    def load_model(self, model_path: str):
        try:
            import os
            os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
            from ultralytics import YOLO
            # Kill the background telemetry/network thread (seen in the crash dump)
            try:
                from ultralytics.utils import SETTINGS
                SETTINGS.update({"sync": False})
            except Exception:
                pass
            self._apply_cpu_threads()
            # YOLO() loads .pt, .onnx, or an OpenVINO export folder (*_openvino_model/)
            model = YOLO(model_path)
            # Warmup: trigger fuse_conv_and_bn NOW (camera is paused)
            dummy = np.zeros((480, 640, 3), dtype=np.uint8)
            with c_ext_lock:
                model.track(
                    dummy, persist=False, verbose=False, tracker='bytetrack.yaml',
                    imgsz=self.imgsz, device=self.device,
                )
            self.model = model
            self.track_prev_y = {}
            self.modelLoaded.emit(True)
        except Exception as e:
            self.model = None
            self.modelLoaded.emit(False)

    @pyqtSlot()
    def reset_counts(self):
        self.counts = [0] * 10
        self.track_prev_y = {}

    @pyqtSlot(str)
    def set_direction(self, direction: str):
        self.direction = direction

    def _crop_roi(self, frame_bgr: np.ndarray) -> np.ndarray:
        """Crop to the configured conveyor band; identity if ROI is full-frame/invalid."""
        if self.roi_y2 <= self.roi_y1:
            return frame_bgr
        h = frame_bgr.shape[0]
        y1 = max(0, min(h - 1, int(self.roi_y1 * h)))
        y2 = max(y1 + 1, min(h, int(self.roi_y2 * h)))
        return frame_bgr[y1:y2, :]

    @pyqtSlot(object)
    def process(self, frame: np.ndarray):
        # frameDone MUST fire on every path so the drop-frame handshake never stalls.
        try:
            if self.model is None:
                self.frameOutputReady.emit(convert_frame_to_pixmap(frame))
                return

            # YOLO requires 3-channel input; MV-CS050-20GM outputs Mono8 (H, W)
            frame_bgr = cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR) if frame.ndim == 2 else frame
            # Crop to conveyor band before inference (less CPU, better on small objects)
            frame_bgr = self._crop_roi(frame_bgr)

            try:
                with c_ext_lock:
                    results = self.model.track(
                        frame_bgr,
                        persist=True,
                        conf=self.confidence,
                        tracker="bytetrack.yaml",
                        imgsz=self.imgsz,
                        device=self.device,
                        verbose=False,
                    )
            except Exception:
                self.frameOutputReady.emit(convert_frame_to_pixmap(frame_bgr))
                return

            frame_h, frame_w = frame_bgr.shape[:2]
            line_y = int(self.line_pos * frame_h)
            active_tracks = 0

            if results[0].boxes is not None and results[0].boxes.id is not None:
                boxes = results[0].boxes.xyxy.cpu().numpy()
                class_ids = results[0].boxes.cls.cpu().numpy().astype(int)
                track_ids = results[0].boxes.id.cpu().numpy().astype(int)
                active_tracks = len(track_ids)

                for box, cls_id, tid in zip(boxes, class_ids, track_ids):
                    cy_norm = ((box[1] + box[3]) / 2.0) / frame_h
                    prev = self.track_prev_y.get(int(tid))

                    if prev is not None and 0 <= cls_id < 10:
                        if self.direction == "Top→Bottom":
                            if prev < self.line_pos <= cy_norm:
                                self.counts[cls_id] += 1
                        else:
                            if prev > self.line_pos >= cy_norm:
                                self.counts[cls_id] += 1

                    self.track_prev_y[int(tid)] = cy_norm

            # FPS tracking
            self._fps_count += 1
            elapsed = time.time() - self._fps_time
            if elapsed >= 1.0:
                self.fps = self._fps_count / elapsed
                self._fps_count = 0
                self._fps_time = time.time()

            # results[0].plot() returns BGR → convert to RGB for QPixmap
            annotated = results[0].plot()
            cv2.line(annotated, (0, line_y), (frame_w, line_y), (0, 255, 255), 2)
            annotated_rgb = cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB)

            self.frameOutputReady.emit(convert_frame_to_pixmap(annotated_rgb))
            self.countUpdated.emit(list(self.counts), self.fps, active_tracks)
            self.visionResultReady.emit(True)
        finally:
            self.frameDone.emit()
