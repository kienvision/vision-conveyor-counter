import json
import os
from utils.utils import resource_path

CONFIG_FILE = resource_path("config/config.json")

class ConfigManager:
    def __init__(self, filepath=CONFIG_FILE):
            self.filepath = filepath
            self._config = self._load()

    def _load(self):
        if not os.path.exists(self.filepath):
            return {}
        with open(self.filepath, 'r') as f:
            return json.load(f)

    def save(self):
        with open(self.filepath, 'w') as f:
            json.dump(self._config, f, indent=4)

    def get(self, key, default=""):
        keys = key.split(".")
        value = self._config
        try:
            for k in keys:
                value = value[k]
            return value
        except (KeyError, TypeError):
            return default

    def set(self, key, value):
        keys = key.split(".")
        d = self._config
        for k in keys[:-1]:
            d = d.setdefault(k, {})
        d[keys[-1]] = value
        self.save()