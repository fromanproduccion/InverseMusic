"""Reproductor de audio sincronizado A (Original) / B (Inverse Master) / G (Guía Invertida)."""

from __future__ import annotations

from pathlib import Path
from typing import Optional

from PySide6.QtCore import QObject, QUrl, Signal


class AudioABPlayer(QObject):
    """Gestiona reproducción A/B sincronizada sin bloquear la UI y con degradación limpia en entornos sin audio."""

    positionChanged = Signal(float)  # posición normalizada [0, 1]
    playbackStateChanged = Signal(bool)  # True si está reproduciendo
    channelChanged = Signal(str)  # "A", "B", "G"

    def __init__(self, parent: QObject | None = None) -> None:
        super().__init__(parent)
        self._paths: dict[str, Optional[Path]] = {"A": None, "B": None, "G": None}
        self._channel: str = "B"
        self._playing: bool = False
        self._duration_ms: int = 0
        self._media_available: bool = False
        self._player = None
        self._audio_out = None

        try:
            from PySide6.QtMultimedia import QAudioOutput, QMediaPlayer

            self._audio_out = QAudioOutput(self)
            self._audio_out.setVolume(0.85)
            self._player = QMediaPlayer(self)
            self._player.setAudioOutput(self._audio_out)
            self._player.positionChanged.connect(self._on_pos)
            self._player.durationChanged.connect(self._on_dur)
            self._player.playbackStateChanged.connect(self._on_state)
            self._media_available = True
        except Exception:
            self._media_available = False

    def set_track(self, channel: str, path: str | Path | None) -> None:
        self._paths[channel] = Path(path) if path else None
        if channel == self._channel and self._paths[channel] is not None:
            self._load_current(preserve_ratio=False)

    def set_volume(self, value_0_100: int) -> None:
        if self._audio_out is not None:
            self._audio_out.setVolume(max(0.0, min(1.0, value_0_100 / 100.0)))

    def select_channel(self, channel: str) -> None:
        if channel not in self._paths:
            return
        was_playing = self._playing
        ratio = self.current_ratio()
        self._channel = channel
        self.channelChanged.emit(channel)
        self._load_current(preserve_ratio=True, ratio=ratio, auto_play=was_playing)

    def current_ratio(self) -> float:
        if not self._media_available or self._player is None or self._duration_ms <= 0:
            return 0.0
        return max(0.0, min(1.0, self._player.position() / float(self._duration_ms)))

    def _load_current(self, preserve_ratio: bool = False, ratio: float = 0.0, auto_play: bool = False) -> None:
        if not self._media_available or self._player is None:
            return
        path = self._paths.get(self._channel)
        if not path or not path.exists():
            self._player.stop()
            return
        self._player.setSource(QUrl.fromLocalFile(str(path.resolve())))
        if preserve_ratio and self._duration_ms > 0:
            self._player.setPosition(int(ratio * self._duration_ms))
        if auto_play:
            self._player.play()

    def play_pause(self) -> None:
        if not self._media_available or self._player is None:
            return
        if self._playing:
            self._player.pause()
        else:
            if not self._player.source().isValid():
                self._load_current(preserve_ratio=False, auto_play=True)
            else:
                self._player.play()

    def stop(self) -> None:
        if self._player is not None:
            self._player.stop()
            self.positionChanged.emit(0.0)

    def seek_normalized(self, norm: float) -> None:
        if self._player is not None and self._duration_ms > 0:
            ms = int(max(0.0, min(1.0, norm)) * self._duration_ms)
            self._player.setPosition(ms)

    def _on_dur(self, dur_ms: int) -> None:
        self._duration_ms = max(0, dur_ms)

    def _on_pos(self, pos_ms: int) -> None:
        if self._duration_ms > 0:
            self.positionChanged.emit(max(0.0, min(1.0, pos_ms / float(self._duration_ms))))

    def _on_state(self, state) -> None:
        from PySide6.QtMultimedia import QMediaPlayer

        self._playing = state == QMediaPlayer.PlaybackState.PlayingState
        self.playbackStateChanged.emit(self._playing)
