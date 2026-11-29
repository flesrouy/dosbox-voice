from __future__ import annotations

import threading
from dataclasses import dataclass
from typing import Any

from dosbox_voice.configuration import AudioConfig


class AudioError(RuntimeError):
    """Raised when microphone capture fails."""


@dataclass(frozen=True)
class AudioClip:
    samples: Any
    sample_rate: int
    duration_seconds: float


class AudioRecorder:
    def __init__(self, config: AudioConfig) -> None:
        self._config = config
        self._stream: Any = None
        self._chunks: list[Any] = []
        self._status_messages: list[str] = []
        self._lock = threading.Lock()

    @property
    def recording(self) -> bool:
        return self._stream is not None

    def start(self) -> None:
        if self.recording:
            raise AudioError("Microphone recording is already active")
        try:
            import sounddevice as sd
        except ImportError as exc:
            raise AudioError(
                "sounddevice is not installed; install the project dependencies first"
            ) from exc

        self._chunks = []
        self._status_messages = []

        def callback(indata: Any, frames: int, time_info: Any, status: Any) -> None:
            del frames, time_info
            if status:
                with self._lock:
                    self._status_messages.append(str(status))
            with self._lock:
                self._chunks.append(indata[:, 0].copy())

        try:
            stream = sd.InputStream(
                samplerate=self._config.sample_rate,
                channels=1,
                dtype="float32",
                device=self._config.device,
                callback=callback,
                blocksize=0,
                latency="low",
            )
            stream.start()
        except Exception as exc:
            if "stream" in locals():
                try:
                    stream.close()
                except Exception:
                    pass
            raise AudioError(f"Could not start microphone capture: {exc}") from exc
        self._stream = stream

    def stop(self) -> AudioClip:
        stream = self._stream
        if stream is None:
            raise AudioError("Microphone recording is not active")
        self._stream = None
        try:
            stream.stop()
            stream.close()
        except Exception as exc:
            raise AudioError(f"Could not stop microphone capture cleanly: {exc}") from exc

        try:
            import numpy as np
        except ImportError as exc:
            raise AudioError("numpy is not installed; install the project dependencies first") from exc

        with self._lock:
            chunks = self._chunks
            statuses = self._status_messages
            self._chunks = []
            self._status_messages = []
        if statuses:
            raise AudioError(f"Audio capture reported: {'; '.join(statuses)}")
        if not chunks:
            raise AudioError("No microphone samples were captured")

        samples = np.concatenate(chunks).astype(np.float32, copy=False)
        duration = len(samples) / self._config.sample_rate
        return AudioClip(samples, self._config.sample_rate, duration)

    def snapshot(self) -> Any:
        import numpy as np

        with self._lock:
            if self._status_messages:
                raise AudioError(f"Audio capture reported: {'; '.join(self._status_messages)}")
            chunks = list(self._chunks)
        return np.concatenate(chunks) if chunks else np.empty(0, dtype=np.float32)

    def cancel(self) -> None:
        stream = self._stream
        self._stream = None
        error: Exception | None = None
        if stream is not None:
            try:
                stream.abort()
            except Exception as exc:
                error = exc
            finally:
                try:
                    stream.close()
                except Exception as exc:
                    error = error or exc
        with self._lock:
            self._chunks = []
            self._status_messages = []
        if error is not None:
            raise AudioError(f"Could not cancel microphone capture cleanly: {error}") from error
