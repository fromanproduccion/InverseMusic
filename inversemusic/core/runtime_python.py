"""Detección de intérprete Python y despacho seguro de subprocesos worker (desarrollo + .exe/.app PyInstaller)."""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple


def get_app_base_dir() -> Path:
    """Devuelve la carpeta junto al ejecutable (PyInstaller) o la raíz del repositorio."""
    if getattr(sys, "frozen", False):
        exe = Path(sys.executable).resolve()
        # En macOS .app/Contents/MacOS/InverseMusic, la carpeta junto al .app es exe.parents[3]
        if sys.platform == "darwin" and len(exe.parents) >= 4 and exe.parents[2].name == "Contents":
            return exe.parents[3]
        return exe.parent
    return Path(__file__).resolve().parents[2]


def _probe_python_ai(py_exe: str) -> bool:
    """Verifica rápido si un intérprete Python externo tiene torch + diffusers/acestep y deps base del worker."""
    try:
        res = subprocess.run(
            [
                py_exe,
                "-c",
                "import importlib.util as u; "
                "ok = all(u.find_spec(m) is not None for m in ('torch', 'numpy', 'scipy', 'soundfile')) "
                "and (u.find_spec('diffusers') is not None or u.find_spec('acestep') is not None); "
                "raise SystemExit(0 if ok else 1)",
            ],
            capture_output=True,
            timeout=6,
        )
        return res.returncode == 0
    except Exception:
        return False


def find_ai_python(preferred_path: str = "") -> Optional[str]:
    """Busca un Python con PyTorch + Diffusers/ACE-Step instalado (útil cuando se corre desde .exe/.app)."""
    candidates: List[str] = []
    if preferred_path and Path(preferred_path).exists():
        candidates.append(preferred_path)

    app_dir = get_app_base_dir()
    home_venv = Path.home() / ".inversemusic" / "venv"
    for base in (app_dir / ".venv", app_dir / "venv", home_venv):
        for rel in ("Scripts/python.exe", "bin/python3", "bin/python"):
            p = base / rel
            if p.exists():
                candidates.append(str(p))

    for cmd in ("python3", "python"):
        found = shutil.which(cmd)
        if found:
            candidates.append(found)

    seen = set()
    for c in candidates:
        norm = str(Path(c).resolve()) if Path(c).exists() else c
        if norm in seen:
            continue
        seen.add(norm)
        if _probe_python_ai(c):
            return c
    return None


def build_worker_command(
    task: str,
    payload_file: str | Path,
    prefer_ai_python: bool = False,
    preferred_python: str = "",
) -> Tuple[str, List[str], Dict[str, str]]:
    """Construye (ejecutable, argumentos, env_extra) para lanzar el subproceso worker de forma segura."""
    payload_str = str(payload_file)
    env_extra: Dict[str, str] = {}

    if prefer_ai_python:
        ai_py = find_ai_python(preferred_python)
        if ai_py:
            # Asegura que el Python externo pueda importar el paquete `inversemusic` aunque corra desde PyInstaller
            pkg_root = str(Path(__file__).resolve().parents[2])
            existing_pp = os.environ.get("PYTHONPATH", "")
            env_extra["PYTHONPATH"] = f"{pkg_root}{os.pathsep}{existing_pp}" if existing_pp else pkg_root
            return ai_py, ["-m", "inversemusic.workers.process_worker", "--task", task, "--payload-file", payload_str], env_extra

    if getattr(sys, "frozen", False):
        # En binario PyInstaller (.exe / .app), invocamos el propio ejecutable con --worker-task
        return sys.executable, ["--worker-task", task, "--payload-file", payload_str], env_extra

    return sys.executable, ["-m", "inversemusic.workers.process_worker", "--task", task, "--payload-file", payload_str], env_extra
