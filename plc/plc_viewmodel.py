from PyQt6.QtCore import QThread, pyqtSignal, pyqtSlot, QObject, QMetaObject, Qt
from plc.plc_worker import PLCWorker
from plc.plc_worker import TriggerEvent
from utils.logger import logger
from plc.plc_types import PLCDetails

# ViewModel cho PLC
class PLCViewModel(QObject):
    ui_plc_event = pyqtSignal(PLCDetails)
    vision_trigger = pyqtSignal()
    light_trigger = pyqtSignal()
    plcSendRequest = pyqtSignal(bool)

    def __init__(self, parameter: dict = {}):
        super().__init__()
        self.plc_thread: QThread | None = None
        self.plc_worker: PLCWorker | None = None
        
        self.parameter = parameter 
        self._last_vision = False
        self._last_vision_model = ''
        self._last_light = False
        self._plc_status = False
        self._last_detail_emitted = None

    @pyqtSlot()
    def start(self):
        """
        Starts the PLC worker in a separate thread.
        """
        if self.plc_thread is not None:
            logger.warning("PLC thread is already running.")
            return

        self.plc_thread = QThread()
        self.plc_thread.setObjectName("PLCWorkerThread")
        self.plc_worker = PLCWorker(self.parameter)
        self.plc_worker.moveToThread(self.plc_thread)

        # ----------- Worker -> Viewmodel ----------
        self.plc_worker.finished.connect(self._on_worker_finished)
        self.plc_worker.plc_status.connect(self._on_plc_status)
        self.plc_worker.plc_trigger.connect(self._on_plc_trigger)
        self.plc_thread.started.connect(self.plc_worker.start)

        # ----------- Viewmodel -> Worker ----------
        self.plcSendRequest.connect(self.plc_worker.send_result)
        self.plc_thread.start()

    @pyqtSlot(bool)
    def send_result_to_plc(self, result: bool):
        self.plcSendRequest.emit(result)
    
    @pyqtSlot(TriggerEvent)
    def _on_plc_trigger(self, event: TriggerEvent):
        self._last_vision = event.vision_trigger
        self._last_vision_model = event.vision_model 
        self._last_light = event.light_trigger
        if self._last_vision: self.vision_trigger.emit()
        if self._last_light: self.light_trigger.emit()
        self._emit_combined_event()

    @pyqtSlot(bool)
    def _on_plc_status(self, status: bool):
        self._plc_status = status
        self._emit_combined_event()

    def _emit_combined_event(self):
        if not self._plc_status: 
            self._last_vision = False
            self._last_light = False

        detail = PLCDetails(
            vision_trigger=self._last_vision,
            vision_model=self._last_vision_model,
            light_trigger=self._last_light,
            plc_status=self._plc_status
        )
        if detail != self._last_detail_emitted:
            self.ui_plc_event.emit(detail)
            self._last_detail_emitted = detail
    
    @pyqtSlot()
    def stop(self):
        """
        Stops the PLC worker and cleans up the thread.
        """
        if not self.plc_worker or not self.plc_thread:
            logger.warning("No active PLC worker to stop.")
            return

        # 🛑 Stop the worker thread gracefully using queued connection
        QMetaObject.invokeMethod(
            self.plc_worker,
            "stop",
            Qt.ConnectionType.QueuedConnection
        )

    @pyqtSlot()
    def _on_worker_finished(self):
        """
        Slot called when the worker signals it's finished.
        Cleans up the thread and closes camera resources.
        """

        if self.plc_thread:
            self.plc_thread.quit()
            self.plc_thread.wait()
            self.plc_thread = None

        self.plc_worker = None
