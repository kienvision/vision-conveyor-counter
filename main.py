import os
# MUST run before torch/ultralytics (and the HIK MVS SDK) pull in their OpenMP runtimes.
# The HIK MVS SDK and PyTorch each ship a libiomp; two OpenMP runtimes loaded at once
# cause heap corruption (Windows 0xc0000374) once both are active under load.
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("YOLO_OFFLINE", "1")  # disable ultralytics network/telemetry thread

import sys
import faulthandler
faulthandler.enable()

def _exception_hook(exc_type, exc_value, exc_tb):
    import traceback
    traceback.print_exception(exc_type, exc_value, exc_tb)
    sys.__excepthook__(exc_type, exc_value, exc_tb)
sys.excepthook = _exception_hook

from PyQt6.QtWidgets import QApplication, QMainWindow, QLineEdit, QFileDialog, QInputDialog, QMessageBox
from view.view import Ui_MainWindow
from viewmodel.clock_viewmodel import ClockViewModel, Clock
from viewmodel.log_viewmodel import LogViewModel
from viewmodel.settings_viewmodel import SettingsViewModel
from camera.camera_types import CameraConnectionDetails
from PyQt6.QtGui import QPixmap

from camera.camera_vm_factory import CameraVMFactory
from plc.plc_vm_factory import PLCVMFactory
from vision.vision_vm_factory import VisionVMFactory
from plc.plc_types import PLCDetails
from light.light_viewmodel import LightViewModel


class MainWindow(QMainWindow, Ui_MainWindow):
    def __init__(self):
        super().__init__()
        self.setupUi(self)
        self.showFullScreen()

        # ------------ Logging -----------
        self.log_vm = LogViewModel()
        self.log_vm.new_log.connect(self.logLabel.appendPlainText)
        self.log_vm.add_log("INFO", "Log started")

        # ------------ Clock -----------
        self.clock_vm = ClockViewModel()
        self.clock_vm.time_updated.connect(self._clock_display)
        self.log_vm.add_log("INFO", "Clock started")

        # ------------ Camera -----------
        self.camera_vm = CameraVMFactory.create("Camera")
        self.camera_vm.ui_camera_event.connect(self._on_camera_event_changed)
        self.log_vm.add_log("INFO", "Camera started")

        # ------------ Setting -----------
        self.settings_vm = SettingsViewModel()
        self.load_setting()

        # ------------ PLC -----------
        # PLC tạm tắt: đang timeout liên tục và chưa cần cho vision. Đặt True để bật lại.
        self.ENABLE_PLC = False
        self.plc_vm = None
        if self.ENABLE_PLC:
            self.plc_vm = PLCVMFactory.create(self.settings_vm)
            self.plc_vm.ui_plc_event.connect(self._on_plc_event_changed)
            self.log_vm.add_log("INFO", "PLC started")
        else:
            self.log_vm.add_log("INFO", "PLC disabled")

        # ------------ Vision -----------
        self.vision_vm = VisionVMFactory.create(self.settings_vm)
        self.vision_vm.frameOutputReady.connect(self._live_display)
        self.vision_vm.countUpdated.connect(self._count_display)
        if self.plc_vm is not None:
            self.vision_vm.visionResultReady.connect(self.plc_vm.send_result_to_plc)
        self.log_vm.add_log("INFO", "Vision started")

        # ---------------Light-----------
        self.light_vm = LightViewModel(self.settings_vm)
        self.log_vm.add_log("INFO", "Light started")

        # ------------ Buttons -----------
        self.triggerButton.clicked.connect(self.virtual_test)
        self.resetButton.clicked.connect(self.reset_counters)
        self.loadModelButton.clicked.connect(self._load_model)
        self.browseModelButton.clicked.connect(self._browse_model)
        self.vision_vm.modelLoaded.connect(self._on_model_loaded)

        # ------------ Slider realtime label -----------
        self.linePositionSlider.valueChanged.connect(
            lambda v: self.linePositionValueLabel.setText(f"{v}%")
        )

        # ------------ Populate class name labels from config -----------
        self._refresh_class_labels()

        # ------------ Password lock for Config/Model tabs -----------
        self._protected_tabs = {1, 2}  # 1=Config, 2=Model (0=Main is open)
        self._tab_guard = False        # prevents re-entrancy when reverting
        self._prev_tab_index = self.tabWidget.currentIndex()
        self.tabWidget.currentChanged.connect(self._on_tab_changed)

    def load_setting(self):
        def bind_setting(widget: QLineEdit, key: str):
            widget.setText(str(self.settings_vm.load_value(key)))
            widget.textChanged.connect(lambda value: self.settings_vm.save_value(key, value))

        # PLC
        for widget, key in {
            self.plcAddress: "plc.ip",
            self.mTrigger: "plc.Trigger",
            self.mOK: "plc.OK",
            self.mNG: "plc.NG",
            self.mInProgress: "plc.inProgress",
            self.mFinish: "plc.Finish",
            self.dAngle: "plc.Angle",
            self.dModel: "plc.Model",
            self.dX: "plc.X",
            self.dY: "plc.Y",
        }.items():
            bind_setting(widget, key)

        # Counting config
        bind_setting(self.confidenceInput, "vision.confidence")
        bind_setting(self.modelPathInput, "vision.model_path")

        # Direction combo — load saved value, save + push to worker on change
        saved_direction = self.settings_vm.load_value("vision.direction") or "Top→Bottom"
        self.countDirectionCombo.setCurrentText(saved_direction)
        self.countDirectionCombo.currentTextChanged.connect(
            lambda text: (
                self.settings_vm.save_value("vision.direction", text),
                self.vision_vm.set_direction(text),
            )
        )

        self.linePositionSlider.setValue(
            int(self.settings_vm.load_value("vision.line_position") or 50)
        )
        self.linePositionSlider.valueChanged.connect(
            lambda v: self.settings_vm.save_value("vision.line_position", v)
        )

        # Class names (Model tab)
        for i in range(10):
            bind_setting(getattr(self, f"className_{i}"), f"vision.class_{i}")

        # Light
        bind_setting(self.lightIntensity, "light.intensity")

    def _refresh_class_labels(self):
        for i in range(10):
            name = self.settings_vm.load_value(f"vision.class_{i}") or f"Class {i}"
            getattr(self, f"classNameLabel_{i}").setText(name)

    def virtual_test(self):
        self.camera_vm.get_latest_frame()

    def reset_counters(self):
        self.vision_vm.reset_counts()
        for i in range(10):
            getattr(self, f"countValueLabel_{i}").setText("0")
        self.totalCountLabel.setText("0")
        self.log_vm.add_log("INFO", "Counters reset")

    def _browse_model(self):
        path, _ = QFileDialog.getOpenFileName(
            self,
            "Select YOLO Model",
            self.modelPathInput.text() or ".",
            "Model files (*.pt *.onnx *.xml);;All files (*)",
        )
        if path:
            self.modelPathInput.setText(path)

    def _load_model(self):
        path = self.modelPathInput.text().strip()
        if not path:
            self.log_vm.add_log("WARN", "Model path is empty")
            return
        self.log_vm.add_log("INFO", f"Loading model: {path}")
        self.camera_vm.pause()          # stop camera → no more MV_CC_GetOneFrameTimeout
        self.vision_vm.load_model(path) # includes warmup (fuse_conv_and_bn runs here safely)

    def _on_model_loaded(self, success: bool):
        self.camera_vm.resume()         # camera restart after PyTorch setup is complete
        if success:
            self.log_vm.add_log("INFO", "Model loaded OK")
            self._refresh_class_labels()
        else:
            self.log_vm.add_log("ERROR", "Model load failed — check path and file")

    # ---- Camera ----

    def _on_camera_event_changed(self, detail: CameraConnectionDetails):
        online = detail.camera_status
        dot_color = "#22c55e" if online else "#ef4444"
        self.camDot.setStyleSheet(f"background-color: {dot_color}; border-radius: 6px;")
        self.camStatus.setStyleSheet(f"color: {dot_color};")
        # Forward every frame to vision for continuous processing
        if detail.frame is not None and detail.frame.size > 0:
            self.vision_vm.process(detail.frame.copy())

    # ---- PLC ----

    def _on_plc_event_changed(self, detail: PLCDetails):
        self.light_vm.lightUp(detail.light_trigger)

        plc_on = detail.plc_status
        trig_on = detail.vision_trigger
        use_on = detail.light_trigger

        self.plcDot.setStyleSheet(f"background-color: {'#22c55e' if plc_on else '#ef4444'}; border-radius: 6px;")
        self.plcStatus.setStyleSheet(f"color: {'#22c55e' if plc_on else '#ef4444'};")
        self.trigDot.setStyleSheet(f"background-color: {'#22c55e' if trig_on else '#ef4444'}; border-radius: 6px;")
        self.triggerStatus.setStyleSheet(f"color: {'#22c55e' if trig_on else '#ef4444'};")
        self.useDot.setStyleSheet(f"background-color: {'#22c55e' if use_on else '#ef4444'}; border-radius: 6px;")
        self.useStatus.setStyleSheet(f"color: {'#22c55e' if use_on else '#ef4444'};")

    # ---- Vision display ----

    def _live_display(self, pixmap: QPixmap):
        self.liveFrame.setPixmap(pixmap)

    def _count_display(self, counts: list, fps: float, total_tracks: int):
        for i, count in enumerate(counts):
            getattr(self, f"countValueLabel_{i}").setText(str(count))
        self.totalCountLabel.setText(str(sum(counts)))
        self.fpsLabel.setText(f"{fps:.1f}")
        self.trackedLabel.setText(str(total_tracks))

    # ---- Clock ----

    def _clock_display(self, clock: Clock):
        self.currentTime.display(clock.time)
        self.currentDate.setText(clock.date)

    # ---- Tab password lock ----

    def _on_tab_changed(self, index: int):
        if self._tab_guard:
            return
        entering_protected = index in self._protected_tabs
        was_protected = self._prev_tab_index in self._protected_tabs
        # Only prompt when entering the protected zone (Main -> Config/Model).
        # Moving between Config and Model once unlocked does not re-prompt.
        if entering_protected and not was_protected:
            if self._ask_tab_password():
                self._prev_tab_index = index
            else:
                self._tab_guard = True
                self.tabWidget.setCurrentIndex(self._prev_tab_index)
                self._tab_guard = False
        else:
            self._prev_tab_index = index

    def _ask_tab_password(self) -> bool:
        expected = str(self.settings_vm.load_value("app.password") or "000000")
        text, ok = QInputDialog.getText(
            self,
            "Yêu cầu mật khẩu",
            "Nhập mật khẩu để mở tab cấu hình:",
            QLineEdit.EchoMode.Password,
        )
        if not ok:
            return False
        if text == expected:
            return True
        QMessageBox.warning(self, "Sai mật khẩu", "Mật khẩu không đúng.")
        return False

    def closeEvent(self, event):
        self.clock_vm.stop()
        self.camera_vm.stop()
        if self.plc_vm is not None:
            self.plc_vm.stop()
        self.vision_vm.stop()
        self.light_vm.stop()
        super().closeEvent(event)


if __name__ == "__main__":
    import multiprocessing
    multiprocessing.freeze_support()  # required for 'spawn' child processes (and frozen builds)
    app = QApplication(sys.argv)
    window = MainWindow()
    window.show()
    sys.exit(app.exec())
