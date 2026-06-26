"""Out-of-process YOLO inference server.

Runs in a SEPARATE OS process so PyTorch/ultralytics never share an address
space with the HIK MVS camera SDK. In-process coexistence of the two corrupts
memory (Windows access violation / heap corruption 0xc0000374) once the camera
SDK's native acquisition threads run alongside torch — proven by "no camera =
no crash". Separate processes = separate address spaces = no possible conflict.

IMPORTANT: keep this module import-safe and lightweight.
  - NO PyQt imports.
  - NO camera SDK (MvImport) imports.
  - torch/ultralytics are imported lazily inside _load (only in the child).

IPC (all queues are multiprocessing queues created with the 'spawn' context):
  frame_q : main -> child   latest mono/BGR frame (drop-frame, maxsize=1)
  ctrl_q  : main -> child   ('load', model_path, params) | ('reset',) |
                            ('direction', str) | ('stop',)
  out_q   : child -> main   ('model', bool) |
                            ('frame', rgb_ndarray, counts:list, fps:float, tracks:int)
"""
import time
import queue as _queue
import numpy as np
import cv2


def _disp_resize(img, max_w=960):
    """Downscale the annotated frame before shipping it back (less IPC traffic)."""
    h, w = img.shape[:2]
    if w <= max_w:
        return np.ascontiguousarray(img)
    s = max_w / float(w)
    out = cv2.resize(img, (int(w * s), int(h * s)), interpolation=cv2.INTER_AREA)
    return np.ascontiguousarray(out)


class _State:
    def __init__(self):
        self.model = None
        self.confidence = 0.5
        self.imgsz = 640
        self.line_pos = 0.5
        self.direction = "Top→Bottom"
        self.roi_y1 = 0.0
        self.roi_y2 = 1.0
        self.cpu_threads = 0
        self.counts = [0] * 10
        self.track_prev_y = {}
        self._fps_count = 0
        self._fps_time = time.time()
        self.fps = 0.0


def _apply_threads(st):
    try:
        cv2.setNumThreads(0)
    except Exception:
        pass
    try:
        import os
        import torch
        n = st.cpu_threads
        if n <= 0:
            try:
                import psutil
                n = psutil.cpu_count(logical=False) or os.cpu_count() or 4
            except Exception:
                n = os.cpu_count() or 4
        torch.set_num_threads(max(1, int(n)))
    except Exception:
        pass


def _load(st, model_path, params, out_q):
    st.confidence = float(params.get("confidence", 0.5) or 0.5)
    st.imgsz = int(params.get("imgsz", 640) or 640)
    st.line_pos = float(params.get("line_pos", 0.5))
    st.direction = params.get("direction") or "Top→Bottom"
    st.roi_y1 = float(params.get("roi_y1", 0.0) or 0.0)
    st.roi_y2 = float(params.get("roi_y2", 1.0) or 1.0)
    st.cpu_threads = int(params.get("cpu_threads", 0) or 0)
    try:
        import os
        os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
        from ultralytics import YOLO
        try:
            from ultralytics.utils import SETTINGS
            SETTINGS.update({"sync": False})
        except Exception:
            pass
        _apply_threads(st)
        model = YOLO(model_path)  # .pt, .onnx, or OpenVINO export folder
        dummy = np.zeros((480, 640, 3), dtype=np.uint8)
        model.track(dummy, persist=False, verbose=False, tracker="bytetrack.yaml",
                    imgsz=st.imgsz, device="cpu")
        st.model = model
        st.track_prev_y = {}
        out_q.put(("model", True))
    except Exception:
        st.model = None
        out_q.put(("model", False))


def _crop_roi(st, frame_bgr):
    if st.roi_y2 <= st.roi_y1:
        return frame_bgr
    h = frame_bgr.shape[0]
    y1 = max(0, min(h - 1, int(st.roi_y1 * h)))
    y2 = max(y1 + 1, min(h, int(st.roi_y2 * h)))
    return frame_bgr[y1:y2, :]


def _process(st, frame, out_q):
    if st.model is None:
        rgb = frame if frame.ndim == 3 else cv2.cvtColor(frame, cv2.COLOR_GRAY2RGB)
        out_q.put(("frame", _disp_resize(rgb), list(st.counts), st.fps, 0))
        return

    frame_bgr = cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR) if frame.ndim == 2 else frame
    frame_bgr = _crop_roi(st, frame_bgr)

    try:
        results = st.model.track(
            frame_bgr, persist=True, conf=st.confidence, tracker="bytetrack.yaml",
            imgsz=st.imgsz, device="cpu", verbose=False,
        )
    except Exception:
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        out_q.put(("frame", _disp_resize(rgb), list(st.counts), st.fps, 0))
        return

    frame_h, frame_w = frame_bgr.shape[:2]
    line_y = int(st.line_pos * frame_h)
    active = 0

    if results[0].boxes is not None and results[0].boxes.id is not None:
        boxes = results[0].boxes.xyxy.cpu().numpy()
        cls_ids = results[0].boxes.cls.cpu().numpy().astype(int)
        tids = results[0].boxes.id.cpu().numpy().astype(int)
        active = len(tids)
        for box, cls_id, tid in zip(boxes, cls_ids, tids):
            cy = ((box[1] + box[3]) / 2.0) / frame_h
            prev = st.track_prev_y.get(int(tid))
            if prev is not None and 0 <= cls_id < 10:
                if st.direction == "Top→Bottom":
                    if prev < st.line_pos <= cy:
                        st.counts[cls_id] += 1
                else:
                    if prev > st.line_pos >= cy:
                        st.counts[cls_id] += 1
            st.track_prev_y[int(tid)] = cy

    st._fps_count += 1
    el = time.time() - st._fps_time
    if el >= 1.0:
        st.fps = st._fps_count / el
        st._fps_count = 0
        st._fps_time = time.time()

    annotated = results[0].plot()
    cv2.line(annotated, (0, line_y), (frame_w, line_y), (0, 255, 255), 2)
    rgb = cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB)
    out_q.put(("frame", _disp_resize(rgb), list(st.counts), st.fps, active))


def inference_loop(frame_q, ctrl_q, out_q):
    """Child-process entry point. Pulls control msgs + latest frame, runs YOLO."""
    st = _State()
    running = True
    while running:
        # Handle all pending control messages first.
        try:
            while True:
                msg = ctrl_q.get_nowait()
                kind = msg[0]
                if kind == "load":
                    _load(st, msg[1], msg[2], out_q)
                elif kind == "reset":
                    st.counts = [0] * 10
                    st.track_prev_y = {}
                elif kind == "direction":
                    st.direction = msg[1]
                elif kind == "stop":
                    running = False
                    break
        except _queue.Empty:
            pass
        if not running:
            break

        # Process the latest frame (drop-frame is enforced on the producer side).
        try:
            frame = frame_q.get(timeout=0.1)
        except _queue.Empty:
            continue
        try:
            _process(st, frame, out_q)
        except Exception:
            # Never let one bad frame kill the inference process.
            pass
