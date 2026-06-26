from PyQt6.QtCore import QObject, QRunnable, QThreadPool, pyqtSlot
from utils.logger import logger
import serial

class LightTask(QRunnable):
    def __init__(self, serial_port, channel, intensity):
        super().__init__()
        self.serial_port = serial_port
        self.channel = channel
        self.intensity = int(intensity)

    def run(self):
        try:
            command = f"L{self.channel-1}{self.intensity:03d}\r\n"
            self.serial_port.write(command.encode('ascii'))
        except Exception as e:
            logger.error(f"Error in LightTask: {e}")

# ViewModel cho PLC
class LightViewModel(QObject):
    def __init__(self, parameter: dict = {}):
        super().__init__()
        self.parameter = parameter 
        self._lastValue = False
        self.thread_pool = QThreadPool()
        self.start()
    
    def start(self):
        """
        Starts the Light Viewmodel.
        """
        self.serial = None
        com = self.parameter.load_value("light.COM")
        try:
            self.serial = serial.Serial(
                com,
                baudrate=9600,
                bytesize=serial.EIGHTBITS,
                parity=serial.PARITY_NONE,
                stopbits=serial.STOPBITS_ONE,
                timeout=1,
            )
        except Exception as e:
            logger.error(f"Light serial open failed ({com}): {e}")
        
    def lightUp(self, on: bool):
        if self.serial is None:
            return
        try:
            if on != self._lastValue:
                channel = self.parameter.load_value("light.channel")
                intensity = self.parameter.load_value("light.intensity") if on else 0

                task = LightTask(self.serial, channel, intensity)
                self.thread_pool.start(task)
                self._lastValue = on

        except Exception as e:
            logger.error(e)


    @pyqtSlot()
    def reinitialize(self):
        if self.serial is not None and self.serial.is_open:
            self.serial.close()
        self.start()

    @pyqtSlot()
    def stop(self):
        if self.serial is not None and self.serial.is_open:
            self.serial.close()

if __name__ == "__main__":
    serial = serial.Serial(
            "COM3",
            baudrate=9600,
            bytesize=serial.EIGHTBITS,
            parity=serial.PARITY_NONE,
            stopbits=serial.STOPBITS_ONE,
            timeout=1
        )
    channel = 0
    intensity = 20
    command = f"L{channel}{intensity:03d}\r\n"
    serial.write(command.encode('ascii'))
    
