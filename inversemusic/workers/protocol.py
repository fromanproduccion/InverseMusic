"""Protocolo JSON-Lines para comunicación segura entre subprocesos worker y la UI PySide6."""

from __future__ import annotations

import json
import sys
from typing import Any, Dict


def emit_event(event_type: str, **payload: Any) -> None:
    """Escribe un evento JSON ASCII-safe en una línea por stdout con flush inmediato."""
    if sys.stdout is None:
        return
    msg: Dict[str, Any] = {"type": event_type, **payload}
    line = json.dumps(msg, ensure_ascii=True) + "\n"
    try:
        sys.stdout.write(line)
        sys.stdout.flush()
    except Exception:
        pass


def parse_event(line: str) -> Dict[str, Any] | None:
    text = line.strip()
    if not text or not text.startswith("{"):
        return None
    try:
        obj = json.loads(text)
        return obj if isinstance(obj, dict) else None
    except json.JSONDecodeError:
        return None
