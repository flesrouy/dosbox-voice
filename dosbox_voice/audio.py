from __future__ import annotations

import ctypes
import sys
import threading
from collections import deque
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any, Iterator

from dosbox_voice.configuration import AudioConfig, validate_audio_config


class AudioError(RuntimeError):
    """Raised when microphone capture fails."""


@contextmanager
def audio_thread() -> Iterator[None]:
    """Keep WASAPI's COM apartment alive on each restarted capture thread."""
    if sys.platform != "win32":
        yield
        return
    ole32 = ctypes.WinDLL("ole32")
    ole32.CoInitializeEx.argtypes = [ctypes.c_void_p, ctypes.c_ulong]
    ole32.CoInitializeEx.restype = ctypes.c_long
    ole32.CoUninitialize.argtypes = []
    ole32.CoUninitialize.restype = None
    result = ole32.CoInitializeEx(None, 0)
    if result < 0 and result != -2147417850:  # RPC_E_CHANGED_MODE: already initialized.
        raise AudioError(f"Could not initialize Windows audio thread: HRESULT 0x{result & 0xFFFFFFFF:08X}")
    try:
        yield
    finally:
        if result >= 0:
            ole32.CoUninitialize()


@dataclass(frozen=True)
class AudioClip:
    samples: Any
    sample_rate: int
    duration_seconds: float


class AudioRecorder:
    def __init__(self, config: AudioConfig) -> None:
        validate_audio_config(config)
        self._config = config
        self._stream: Any = None
        self._recording = False
        self._buffering = False
        self._chunks: list[Any] = []
        self._pre_chunks: deque[Any] = deque()
        self._pre_frames = 0
        self._pre_limit = config.sample_rate * config.pre_record_ms // 1000
        self._status_messages: list[str] = []
        self._lock = threading.Lock()

    @property
    def recording(self) -> bool:
        return self._recording

    @property
    def buffering(self) -> bool:
        return self._buffering and self._stream is not None

    def set_buffering(self, enabled: bool) -> None:
        if not enabled:
            if self._buffering:
                self.cancel()
            return
        if not self._config.pre_record_enabled:
            raise AudioError("Pre-recording is disabled in the saved settings.")
        with self._lock:
            if self._status_messages:
                raise AudioError(f"Audio capture reported: {'; '.join(self._status_messages)}")
        if self.buffering:
            return
        if self.recording:
            raise AudioError("Finish the current recording before enabling pre-recording.")
        self._buffering = True
        try:
            self._stream = self._open_stream()
        except AudioError:
            self._buffering = False
            raise

    def start(self) -> None:
        if self.recording:
            raise AudioError("Microphone recording is already active")
        with self._lock:
            if self._status_messages:
                raise AudioError(f"Audio capture reported: {'; '.join(self._status_messages)}")
            self._chunks = list(self._pre_chunks) if self.buffering else []
            self._pre_chunks.clear()
            self._pre_frames = 0
            self._recording = True
        if self.buffering:
            return
        try:
            self._stream = self._open_stream()
        except AudioError:
            self._recording = False
            raise

    def _shared_input_device(self, sd: Any) -> int:
        if sys.platform != "win32":
            raise AudioError("Pre-recording requires Windows WASAPI shared mode.")
        hostapis = sd.query_hostapis()
        api_index = next((i for i, api in enumerate(hostapis) if api["name"] == "Windows WASAPI"), None)
        if api_index is None:
            raise AudioError("Windows WASAPI is unavailable; pre-recording cannot start in shared mode.")
        devices = sd.query_devices()
        requested = self._config.device
        if requested is None:
            device = hostapis[api_index]["default_input_device"]
        elif isinstance(requested, int):
            device = requested
        else:
            matches = [
                i for i, info in enumerate(devices)
                if info["hostapi"] == api_index and info["max_input_channels"] > 0
                and requested.casefold() in f"{info['name']}, Windows WASAPI".casefold()
            ]
            if len(matches) != 1:
                raise AudioError("Input device must match exactly one WASAPI microphone; use its device number or leave blank.")
            device = matches[0]
        if not 0 <= device < len(devices) or (
            devices[device]["hostapi"] != api_index or devices[device]["max_input_channels"] < 1
        ):
            raise AudioError("Pre-recording needs a WASAPI input device. Choose its name/number or leave Input device blank.")
        return device

    def _open_stream(self) -> Any:
        try:
            import sounddevice as sd
        except ImportError as exc:
            raise AudioError(
                "sounddevice is not installed; install the project dependencies first"
            ) from exc

        def callback(indata: Any, frames: int, time_info: Any, status: Any) -> None:
            del frames, time_info
            if status:
                with self._lock:
                    self._status_messages.append(str(status))
            with self._lock:
                if self._recording:
                    self._chunks.append(indata[:, 0].copy())
                elif self._buffering:
                    chunk = indata[:, 0].copy()
                    self._pre_chunks.append(chunk)
                    self._pre_frames += len(chunk)
                    while self._pre_frames > self._pre_limit:
                        excess = self._pre_frames - self._pre_limit
                        first = self._pre_chunks.popleft()
                        removed = min(excess, len(first))
                        self._pre_frames -= removed
                        if removed < len(first):
                            self._pre_chunks.appendleft(first[removed:].copy())

        try:
            options = {"device": self._config.device}
            if self._buffering:
                options = {
                    "device": self._shared_input_device(sd),
                    "extra_settings": sd.WasapiSettings(exclusive=False, auto_convert=True),
                }
            stream = sd.InputStream(
                samplerate=self._config.sample_rate,
                channels=1,
                dtype="float32",
                callback=callback,
                blocksize=0,
                latency="low",
                **options,
            )
            stream.start()
        except Exception as exc:
            cleanup = ""
            if "stream" in locals():
                try:
                    stream.close()
                except Exception as close_error:
                    cleanup = f"; could not close microphone: {close_error}"
            raise AudioError(f"Could not start microphone capture: {exc}{cleanup}") from exc
        return stream

    def stop(self) -> AudioClip:
        stream = self._stream
        if stream is None or not self.recording:
            raise AudioError("Microphone recording is not active")
        if not self.buffering:
            self._stream = None
            try:
                stream.stop()
            except Exception as exc:
                raise AudioError(f"Could not stop microphone capture cleanly: {exc}") from exc
            finally:
                self._recording = False
                try:
                    stream.close()
                except Exception as exc:
                    raise AudioError(f"Could not close microphone capture cleanly: {exc}") from exc

        with self._lock:
            self._recording = False
            chunks = self._chunks
            statuses = self._status_messages
            self._chunks = []
            self._status_messages = []
        if statuses:
            raise AudioError(f"Audio capture reported: {'; '.join(statuses)}")
        if not chunks:
            raise AudioError("No microphone samples were captured")

        try:
            import numpy as np
        except ImportError as exc:
            raise AudioError("numpy is not installed; install the project dependencies first") from exc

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
        self._buffering = False
        self._recording = False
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
            self._pre_chunks.clear()
            self._pre_frames = 0
        if error is not None:
            raise AudioError(f"Could not cancel microphone capture cleanly: {error}") from error
