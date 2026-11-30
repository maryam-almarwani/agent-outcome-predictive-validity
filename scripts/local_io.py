"""Local file interface for archived notebook workflows."""
import os
from pathlib import Path
class files:
    @staticmethod
    def upload():
        raise FileNotFoundError("Required input missing from working directory; see README.md.")
    @staticmethod
    def download(path):
        print(Path(path).resolve())
class userdata:
    @staticmethod
    def get(name):
        return os.environ.get(name)
