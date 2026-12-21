"""Protocolo JSON-Lines para comunicación segura entre subprocesos worker y la UI PySide6."""

from __future__ import annotations

import json
import sys
from typing import Any, Dict


def emit_event(event_type: str, **payload: Any) -> None:
    """Escribe un evento JSON en una línea por stdout con flush inmediato."""
    msg: Dict[str, Any] = {"type": event_type, **payload}
    sys.stdout.write(json.dumps(msg, ensure_ascii=False) + "\n")
    sys.stdout.flush()


def parse_event(line: str) -> Dict[str, Any] | None:
    text = line.strip()
    if not text or not text.startswith("{"):
        return None
    try:
        obj = json.loads(text)
        return obj if isinstance(obj, dict) else None
    except json.JSONDecodeError:
        return None
