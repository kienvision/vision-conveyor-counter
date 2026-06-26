from PyQt6.QtCore import QObject, pyqtSignal, QTimer, QEventLoop, pyqtSlot
from plc.plc_model import PLC
from plc.plc_types import TriggerEvent, PLCState
from utils.logger import logger
from time import monotonic


class PLCWorker(QObject):
    plc_trigger = pyqtSignal(TriggerEvent)
    plc_status = pyqtSignal(bool)
    finished = pyqtSignal()
    time_processing = pyqtSignal(float)

    def __init__(self, parameter):
        super().__init__()
        self.parameter = parameter
        self.plc: PLC | None = None
        ip_port = parameter.load_value("plc.ip") or "127.0.0.1:2500"
        parts = ip_port.split(":")
        self._plc_ip = parts[0]
        self._plc_port = int(parts[1]) if len(parts) > 1 else 2500

        self.state = PLCState.WAIT_FOR_TRIGGER
        self._is_running = False
        self.previous_trigger = 0
        self._processing_time = 0.0
        self._trigger_time = 0.0

        self._timer = QTimer(self)
        self._timer.timeout.connect(self._capture_trigger)
        self._timer.setInterval(10)

        # Watchdog timer để rollback nếu vision không phản hồi
        self._processing_timer = QTimer(self)
        self._processing_timer.setSingleShot(True)
        self._processing_timer.timeout.connect(self._reset_state_due_to_timeout)

    def _try_reconnect(self):
        """Attempt one reconnect; emit status based on result."""
        if self.plc is None:
            return
        self.plc.reinitialise()
        self.plc_status.emit(self.plc.pymc3e._is_connected)

    @pyqtSlot()
    def _capture_trigger(self):
        if not self._is_running or self.state != PLCState.WAIT_FOR_TRIGGER:
            return

        if self.plc is None or not self.plc.pymc3e._is_connected:
            self.plc_status.emit(False)
            if self.plc is not None:
                self._try_reconnect()
            return

        event = TriggerEvent()
        try:
            trigger_address = self.parameter.load_value("plc.Trigger")
            trigger, light_trigger = self.plc.pymc3e.batchread_bitunits(headdevice=trigger_address, readsize=2)
            
            isTriggered = (self.previous_trigger == 0 and trigger == 1)
            if isTriggered:
                logger.info("📡 Trigger nhận được từ PLC")
                model_wordbits = self.plc.pymc3e.batchread_wordunits(headdevice="D640", readsize=10)
                event.vision_model = self._convert_vision_model(model_wordbits)
                self._trigger_time = monotonic()
                self.plc.pymc3e.randomwrite_bitunits([self.parameter.load_value("plc.inProgress")], [1])
                self._processing_timer.start(2000)  # 2s timeout nếu vision không phản hồi

            self.previous_trigger = trigger
            
            event.vision_trigger = isTriggered
            event.light_trigger = light_trigger
            self.plc_trigger.emit(event)
            
        except (TimeoutError, ConnectionResetError):
            self.plc_status.emit(False)
            self._try_reconnect()

        except Exception as e:
            logger.error(f"❌ Lỗi khi đọc trigger: {e}")

    @pyqtSlot(bool)
    def send_result(self, ok: bool):
        if self._processing_timer.isActive():
            self._processing_timer.stop()

        if self.plc is None or not self.plc.pymc3e._is_connected:
            return

        try:
            logger.info("📤 Đang gửi kết quả xuống PLC...")
            ok_bit = self.parameter.load_value("plc.OK")
            ng_bit = self.parameter.load_value("plc.NG")
            
            self.plc.pymc3e.randomwrite_bitunits([ok_bit, ng_bit], [int(ok), int(not ok)])
            self.state = PLCState.WAIT_FOR_ACK
            self._wait_for_ack()
            self._reset_bits()
            processing_time = round(monotonic() - self._trigger_time, 2)
            self.time_processing.emit(processing_time)
            self.state = PLCState.WAIT_FOR_TRIGGER 
            
        except Exception as e:
            logger.error(f"❌ Lỗi khi gửi kết quả: {e}")        

    def _wait_for_ack(self, timeout_ms=1000):
        try:
            logger.info("⏳ Đợi ACK từ PLC...")
            loop = QEventLoop()
            def check_ack():
                try:
                    ack_bit = self.parameter.load_value("plc.Finish")
                    ack = self.plc.pymc3e.batchread_bitunits(headdevice=ack_bit, readsize=1)[0]
                    if ack == 1:
                        timer.stop()
                        loop.quit()
                except Exception as e:
                    logger.error(f"❌ Lỗi khi nhận ACK bit: {e}")

            timer = QTimer()
            timer.timeout.connect(check_ack)
            timer.start(10)

            # Timeout để tránh kẹt
            QTimer.singleShot(timeout_ms, lambda: (timer.stop(), loop.quit()))

            loop.exec()
            logger.info("✅ ACK nhận được, reset trạng thái")

        except Exception as e:
            logger.error(f"❌ Lỗi khi đợi ACK: {e}")

    def _reset_bits(self):
        try:
            if self._is_running:
                self.plc.pymc3e.randomwrite_bitunits([
                        self.parameter.load_value("plc.OK"),
                        self.parameter.load_value("plc.NG"),
                        self.parameter.load_value("plc.inProgress")
                    ], [0, 0, 0])
        except Exception as e:
            logger.error(f"❌ Lỗi khi reset bit: {e}")

    @pyqtSlot()
    def _reset_state_due_to_timeout(self):
        logger.warning("⏱️ Vision không phản hồi kịp – Reset trạng thái PLCWorker.")
        self._reset_bits()
        self.state = PLCState.WAIT_FOR_TRIGGER

    
    def _convert_vision_model(self, model):
        result = ''
        for num in model:
            high = (num >> 8) & 0xFF  # byte cao
            low = num & 0xFF          # byte thấp
            result += chr(low) + chr(high)  # đảo lại thành little-endian → ASCII

        # Xoá các ký tự null '\x00' nếu có
        result = result.replace('\x00', '')
        return result 
        
    
    @pyqtSlot()
    def start(self):
        """
        Start the internal timer to begin capturing frames.
        """
        if not self._is_running:
            # Create PLC here (inside worker thread) to avoid blocking main thread
            self.plc = PLC(plc_ip=self._plc_ip, plc_port=self._plc_port)
            self._is_running = True
            self._timer.start()
            connected = self.plc.pymc3e._is_connected
            self.plc_status.emit(connected)
        else:
            logger.warning("PLCWorker already running.")

    @pyqtSlot()
    def stop(self):
        """
        Stop the timer and emit the `finished` signal.
        """
        if self._timer.isActive():
            self._timer.stop()
        self._is_running = False
        if self.plc is not None:
            self.plc.close()
        logger.info("PLC Worker stopped.")
        self.finished.emit()
