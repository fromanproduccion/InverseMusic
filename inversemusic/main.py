"""Punto de entrada de la aplicación de escritorio InverseMusic (macOS & Windows)."""

from __future__ import annotations

import sys

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QApplication

from inversemusic import __app_name__, __version__
from inversemusic.ui.main_window import MainWindow
from inversemusic.ui.theme import STUDIO_STYLESHEET


def main() -> int:
    QApplication.setHighDpiScaleFactorRoundingPolicy(Qt.HighDpiScaleFactorRoundingPolicy.PassThrough)
    app = QApplication(sys.argv)
    app.setApplicationName(__app_name__)
    app.setApplicationVersion(__version__)
    app.setStyleSheet(STUDIO_STYLESHEET)

    window = MainWindow()
    window.show()
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
