import sys
import time
import numpy as np
from ctypes import c_ubyte, cast, POINTER
from utils.logger import logger
from config.config_manager import ConfigManager

# MvImport must be in project root:
#   Copy from: C:\Program Files (x86)\MVS\Development\Samples\Python\MvImport\
#              → <project_root>\MvImport\
#
# The SDK is imported LAZILY (only when a Camera is actually constructed). This is
# critical for the out-of-process inference design: the vision child process
# re-imports main.py (Windows 'spawn'), and we must NOT load the MVS DLL there —
# the whole point is to keep the camera SDK and PyTorch in separate processes.
_MVS_AVAILABLE = False


def _ensure_mvs() -> bool:
    """Load the HIK MVS SDK on first use and publish its symbols as module globals."""
    global _MVS_AVAILABLE, MvCamera, MV_CC_DEVICE_INFO_LIST, MV_CC_DEVICE_INFO
    global MV_FRAME_OUT_INFO_EX, MVCC_INTVALUE_EX
    global MV_GIGE_DEVICE, MV_USB_DEVICE, MV_ACCESS_Exclusive
    if _MVS_AVAILABLE:
        return True
    try:
        sys.path.insert(0, ".")
        from MvImport.MvCameraControl_class import MvCamera  # type: ignore[import]
        from MvImport.CameraParams_header import (           # type: ignore[import]
            MV_CC_DEVICE_INFO_LIST,
            MV_CC_DEVICE_INFO,
            MV_FRAME_OUT_INFO_EX,
            MVCC_INTVALUE_EX,
        )
        from MvImport.CameraParams_const import (            # type: ignore[import]
            MV_GIGE_DEVICE,
            MV_USB_DEVICE,
            MV_ACCESS_Exclusive,
        )
        _MVS_AVAILABLE = True
        return True
    except ImportError as e:
        logger.error(
            f"HIK MVS SDK not found ({e}). "
            "Copy MvImport/ from C:\\Program Files (x86)\\MVS\\Development\\Samples\\Python\\"
        )
        return False


class Camera:
    """
    HIK MV-CS050-20GM monochrome GigE camera via MVS SDK.
    Output: numpy ndarray shape (H, W) dtype uint8 — Mono8 grayscale.
    """

    total_camera_connected = 0

    def __init__(
        self,
        camera_id: str = "",
        max_attempts: int = 3,
        retry_delay: float = 0.2,
    ):
        if not _ensure_mvs():
            raise RuntimeError(
                "HIK MVS SDK not available. Install MVS and copy MvImport/ to project root."
            )
        self.camera_id = camera_id
        self.max_attempts = max_attempts
        self.retry_delay = retry_delay
        self._cam = None
        self._payload_size: int = 0
        self._initialize_camera()
        Camera.total_camera_connected += 1

    def _initialize_camera(self):
        for attempt in range(self.max_attempts):
            try:
                device_list = MV_CC_DEVICE_INFO_LIST()
                ret = MvCamera.MV_CC_EnumDevices(MV_GIGE_DEVICE | MV_USB_DEVICE, device_list)
                if ret != 0 or device_list.nDeviceNum == 0:
                    raise RuntimeError("No HIK cameras found")

                # Select by index (camera_id = "0", "1", ...) or use first if empty
                try:
                    idx = int(self.camera_id) if self.camera_id else 0
                except ValueError:
                    idx = 0
                if idx >= device_list.nDeviceNum:
                    raise RuntimeError(
                        f"Camera index {idx} out of range "
                        f"({device_list.nDeviceNum} device(s) found)"
                    )

                # pDeviceInfo[idx] is a raw pointer — must dereference to struct before CreateHandle
                dev_info = cast(device_list.pDeviceInfo[idx], POINTER(MV_CC_DEVICE_INFO)).contents
                cam = MvCamera()
                if cam.MV_CC_CreateHandle(dev_info) != 0:
                    raise RuntimeError(f"MV_CC_CreateHandle failed for index {idx}")

                if cam.MV_CC_OpenDevice(MV_ACCESS_Exclusive) != 0:
                    cam.MV_CC_DestroyHandle()
                    raise RuntimeError("MV_CC_OpenDevice failed")

                # Free-run (no hardware trigger)
                cam.MV_CC_SetEnumValue("TriggerMode", 0)

                # Fixed exposure/gain to freeze motion on the moving conveyor
                self._apply_exposure(cam)

                # Get payload size for the frame buffer
                st_param = MVCC_INTVALUE_EX()
                cam.MV_CC_GetIntValueEx("PayloadSize", st_param)
                self._payload_size = st_param.nCurValue

                if cam.MV_CC_StartGrabbing() != 0:
                    cam.MV_CC_CloseDevice()
                    cam.MV_CC_DestroyHandle()
                    raise RuntimeError("MV_CC_StartGrabbing failed")

                self._cam = cam
                logger.info(
                    f"HIK camera index={idx} connected "
                    f"(payload={self._payload_size} bytes)"
                )
                return

            except Exception as e:
                logger.warning(f"HIK camera init attempt {attempt + 1}/{self.max_attempts}: {e}")
                if attempt < self.max_attempts - 1:
                    time.sleep(self.retry_delay)

        logger.error("HIK camera failed to connect after all attempts — will retry on next frame")

    def _apply_exposure(self, cam):
        """
        Set fixed exposure + gain from config so fast-moving products don't blur.
        At 200 mm/s an exposure of ~1000-1600 us keeps blur < 1 px.
        Values <= 0 are skipped (camera keeps its current/auto setting).
        """
        try:
            cfg = ConfigManager()
            exposure_us = float(cfg.get("camera.exposure_us", 0) or 0)
            gain_db = float(cfg.get("camera.gain", 0) or 0)
        except Exception as e:
            logger.warning(f"Camera exposure config read failed: {e}")
            return

        if exposure_us > 0:
            cam.MV_CC_SetEnumValue("ExposureAuto", 0)  # Off
            ret = cam.MV_CC_SetFloatValue("ExposureTime", exposure_us)
            if ret != 0:
                logger.warning(f"Set ExposureTime={exposure_us}us failed: 0x{ret:08X}")
            else:
                logger.info(f"Camera ExposureTime set to {exposure_us} us")
        if gain_db > 0:
            cam.MV_CC_SetEnumValue("GainAuto", 0)  # Off
            ret = cam.MV_CC_SetFloatValue("Gain", gain_db)
            if ret != 0:
                logger.warning(f"Set Gain={gain_db}dB failed: 0x{ret:08X}")
            else:
                logger.info(f"Camera Gain set to {gain_db} dB")

    @property
    def is_connected(self) -> bool:
        return self._cam is not None and self._payload_size > 0

    def get_frame(self) -> np.ndarray:
        if self._cam is None or self._payload_size == 0:
            raise RuntimeError("Camera not initialized")

        st_frame_info = MV_FRAME_OUT_INFO_EX()
        data_buf = (c_ubyte * self._payload_size)()

        ret = self._cam.MV_CC_GetOneFrameTimeout(
            data_buf, self._payload_size, st_frame_info, 1000
        )
        if ret != 0:
            raise RuntimeError(f"MV_CC_GetOneFrameTimeout failed: 0x{ret:08X}")

        w = st_frame_info.nWidth
        h = st_frame_info.nHeight
        return np.frombuffer(data_buf, count=w * h, dtype=np.uint8).reshape(h, w)

    def close(self):
        if self._cam is not None:
            try:
                self._cam.MV_CC_StopGrabbing()
                self._cam.MV_CC_CloseDevice()
                self._cam.MV_CC_DestroyHandle()
                Camera.total_camera_connected -= 1
            except Exception as e:
                logger.error(f"Error closing HIK camera: {e}")
            finally:
                self._cam = None
                self._payload_size = 0

    def reinitialise(self):
        logger.info("Reinitializing HIK camera...")
        self.close()
        self._initialize_camera()

    def __del__(self):
        self.close()
