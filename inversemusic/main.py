"""Punto de entrada de la aplicación de escritorio InverseMusic (macOS & Windows)."""

from __future__ import annotations

import sys

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QApplication

from inversemusic import __app_name__, __version__
from inversemusic.ui.main_window import MainWindow
from inversemusic.ui.theme import STUDIO_STYLESHEET


def _maybe_run_worker() -> int | None:
    """Permite que el binario PyInstaller (.exe/.app) ejecute workers aislados con --worker-task."""
    if "--worker-task" not in sys.argv:
        return None
    idx = sys.argv.index("--worker-task")
    # Reconstruye argv estándar de process_worker: ["--task", <task>, "--payload-file", <path>]
    forwarded = ["--task", sys.argv[idx + 1]] if idx + 1 < len(sys.argv) else []
    if "--payload-file" in sys.argv:
        p_idx = sys.argv.index("--payload-file")
        if p_idx + 1 < len(sys.argv):
            forwarded.extend(["--payload-file", sys.argv[p_idx + 1]])
    from inversemusic.workers.process_worker import main as worker_main

    return worker_main(forwarded)


def main() -> int:
    worker_rc = _maybe_run_worker()
    if worker_rc is not None:
        return worker_rc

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
