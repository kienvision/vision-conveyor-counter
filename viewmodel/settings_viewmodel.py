from PyQt6.QtCore import QObject, pyqtSlot
from config.config_manager import ConfigManager

class SettingsViewModel(QObject):
    def __init__(self):
        super().__init__()
        self.config = ConfigManager()

    @pyqtSlot(str, result=str)
    def load_value(self, key: str) -> str:
        return self.config.get(key)

    @pyqtSlot(str, str)
    def save_value(self, key: str, value: str):
        self.config.set(key, value)
