"""Keep normal tray recognition and its native runtimes out of the UI process."""

from __future__ import annotations

import base64
import json
import logging
import os
import secrets
import socket
import subprocess
import sys
from dataclasses import asdict
from pathlib import Path
from typing import TYPE_CHECKING, Any, BinaryIO, Callable

from dosbox_voice.configuration import AppConfig, TranscriptionConfig
from dosbox_voice.transcription import PreparedModel, TranscriptionError

if TYPE_CHECKING:
    from dosbox_voice.app import VoiceApp

MAX_MESSAGE = 96 * 1024**2


def _send(stream: BinaryIO, message: dict[str, Any]) -> None:
    data = json.dumps(message).encode("utf-8") + b"\n"
    if len(data) > MAX_MESSAGE:
        raise TranscriptionError("Speech worker recording exceeds the supported message size.")
    stream.write(data)
    stream.flush()


def _receive(stream: BinaryIO) -> dict[str, Any]:
    data = stream.readline(MAX_MESSAGE + 1)
    if not data or len(data) > MAX_MESSAGE or not data.endswith(b"\n"):
        raise TranscriptionError("Speech worker disconnected or returned an oversized response.")
    result = json.loads(data)
    if not isinstance(result, dict):
        raise TranscriptionError("Speech worker returned an invalid response.")
    if "error" in result:
        raise TranscriptionError(str(result["error"]))
    return result


class SpeechWorker:
    def __init__(self, config: TranscriptionConfig, *, sample_rate: int = 16000) -> None:
        self.config = config
        self.sample_rate = sample_rate
        self.process: subprocess.Popen | None = None
        self.connection: socket.socket | None = None
        self.stream: BinaryIO | None = None
        self.warnings: tuple[str, ...] = ()
        self.raw_transcript = ""
        self.loaded = False

    def _start(self) -> None:
        token = secrets.token_hex(32)
        with socket.socket() as listener:
            listener.bind(("127.0.0.1", 0))
            listener.listen(1)
            listener.settimeout(1)
            command = (
                [sys.executable] if getattr(sys, "frozen", False)
                else [sys.executable, "-m", "dosbox_voice.desktop"]
            )
            self.process = subprocess.Popen(
                [*command, "--speech-worker", str(listener.getsockname()[1])],
                env=dict(os.environ, DOSBOX_VOICE_SPEECH_TOKEN=token),
                stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            )
            for _ in range(120):
                try:
                    self.connection, _ = listener.accept()
                    break
                except socket.timeout:
                    if self.process.poll() is not None:
                        raise TranscriptionError(
                            f"Speech worker exited during startup (code {self.process.returncode})."
                        )
            if self.connection is None:
                raise TranscriptionError("Speech worker did not connect within 120 seconds.")
            self.connection.settimeout(300)
            self.stream = self.connection.makefile("rwb")
            hello = _receive(self.stream)
            if not isinstance(hello.get("token"), str) or not secrets.compare_digest(hello["token"], token):
                raise TranscriptionError("Speech worker authentication failed.")

    def _request(
        self, operation: str, *, output: Callable[[str], None] | None = None, **values: Any,
    ) -> dict[str, Any]:
        try:
            if self.stream is None:
                self._start()
            if self.stream is None:
                raise TranscriptionError("Speech worker is not connected.")
            _send(self.stream, {"operation": operation, **values})
            result = _receive(self.stream)
            while "log" in result:
                if output is not None:
                    output(result["log"])
                else:
                    logging.getLogger(__name__).info(result["log"])
                result = _receive(self.stream)
            self.warnings = tuple(result.get("warnings", ()))
            return result
        except (OSError, ValueError, TranscriptionError) as exc:
            self.close(failed=True)
            raise TranscriptionError(f"Local speech worker failed: {exc}") from exc

    def load(self) -> None:
        if not self.loaded:
            self._request("load", config=asdict(self.config), sample_rate=self.sample_rate)
            self.loaded = True

    def warm(self) -> None:
        self.load()
        self._request("warm")

    def check_alive(self) -> None:
        if self.process is not None and self.process.poll() is not None:
            code = self.process.returncode
            self.close(failed=True)
            raise TranscriptionError(f"Speech worker exited unexpectedly (code {code}).")

    def transcribe(self, samples: Any, *, sample_rate: int | None = None) -> str:
        import numpy as np

        audio = np.asarray(samples, dtype=np.float32)
        if audio.ndim != 1 or not np.isfinite(audio).all():
            raise TranscriptionError("Speech audio must contain finite mono samples.")
        self.load()
        result = self._request(
            "transcribe", audio=base64.b64encode(audio.tobytes()).decode("ascii"),
            sample_rate=self.sample_rate if sample_rate is None else sample_rate,
        )
        self.raw_transcript = result["raw_text"]
        return result["text"]

    def reload_corrections(self) -> None:
        self.load()
        self._request("refresh")

    def prepare(self, output: Callable[[str], None]) -> PreparedModel:
        try:
            result = self._request("prepare", output=output, config=asdict(self.config))
            prepared = result["prepared"]
            return PreparedModel(
                prepared["model"], Path(prepared["model_path"]),
                Path(prepared["cache_root"]), prepared["downloaded_or_repaired"],
            )
        finally:
            self.close()

    def close(self, *, failed: bool = False) -> None:
        process, connection, stream = self.process, self.connection, self.stream
        self.process = self.connection = self.stream = None
        self.loaded = False
        self.warnings = ()
        try:
            if stream is not None:
                try:
                    _send(stream, {"operation": "close"})
                except OSError:
                    logging.getLogger(__name__).debug("Speech worker already disconnected.", exc_info=True)
            if connection is not None:
                try:
                    connection.shutdown(socket.SHUT_RDWR)
                except OSError:
                    logging.getLogger(__name__).debug("Speech worker connection already closed.", exc_info=True)
            if stream is not None:
                try:
                    stream.close()
                except OSError as exc:
                    if not failed:
                        raise TranscriptionError(f"Could not close the speech worker stream: {exc}") from exc
                    logging.getLogger(__name__).debug("Failed speech worker stream already closed.", exc_info=True)
        finally:
            if connection is not None:
                connection.close()
            if process is not None:
                try:
                    process.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    process.terminate()
                    process.wait(timeout=10)
                    if not failed:
                        raise TranscriptionError("Speech worker did not exit within 10 seconds and was terminated.")
                    logging.getLogger(__name__).error("Failed speech worker required forced termination.")
                if not failed and process.returncode:
                    raise TranscriptionError(
                        f"Speech worker failed during cleanup (exit code {process.returncode})."
                    )


def serve(stream: BinaryIO, factory: Callable[..., Any] | None = None) -> int:
    from dosbox_voice.transcription import create_transcriber, prepare_configured_model

    transcriber = None
    try:
        while True:
            request = _receive(stream)
            operation = request["operation"]
            if operation == "close":
                return 0
            if operation == "prepare":
                prepared = prepare_configured_model(
                    TranscriptionConfig(**request["config"]),
                    output=lambda text: _send(stream, {"log": text}),
                )
                payload = asdict(prepared)
                payload["model_path"] = str(prepared.model_path)
                payload["cache_root"] = str(prepared.cache_root)
                _send(stream, {"prepared": payload})
                continue
            if operation == "load":
                if transcriber is not None:
                    raise TranscriptionError("Speech worker model is already loaded.")
                transcriber = (factory or create_transcriber)(
                    TranscriptionConfig(**request["config"]), sample_rate=request["sample_rate"],
                )
                transcriber.load()
            elif transcriber is None:
                raise TranscriptionError("Speech worker model has not been loaded.")
            elif operation == "warm":
                transcriber.warm()
            elif operation == "refresh":
                refresh = getattr(transcriber, "reload_corrections", None)
                if refresh is not None:
                    refresh()
            elif operation == "transcribe":
                import numpy as np

                audio = np.frombuffer(
                    base64.b64decode(request["audio"], validate=True), dtype=np.float32,
                ).copy()
                text = transcriber.transcribe(audio, sample_rate=request["sample_rate"])
                _send(stream, {
                    "text": text, "raw_text": getattr(transcriber, "raw_transcript", text),
                    "warnings": transcriber.warnings,
                })
                continue
            else:
                raise TranscriptionError(f"Invalid speech worker operation: {operation!r}")
            _send(stream, {"warnings": transcriber.warnings})
    except Exception as exc:
        # Native/import/model failures must cross the process boundary, not vanish.
        try:
            _send(stream, {"error": str(exc)})
        except OSError:
            return 1
        return 1
    finally:
        if transcriber is not None:
            transcriber.close()


def run_worker(port: int) -> int:
    token = os.environ.pop("DOSBOX_VOICE_SPEECH_TOKEN")
    with socket.create_connection(("127.0.0.1", port), timeout=120) as connection:
        connection.settimeout(None)
        with connection.makefile("rwb") as stream:
            _send(stream, {"token": token})
            return serve(stream)


def create_tray_app(config: AppConfig, **kwargs: Any) -> VoiceApp:
    from dosbox_voice.app import VoiceApp

    return VoiceApp(
        config, transcriber=SpeechWorker(config.transcription, sample_rate=config.audio.sample_rate),
        **kwargs,
    )


def prepare_tray_model(config: TranscriptionConfig, *, output: Callable[[str], None]) -> PreparedModel:
    return SpeechWorker(config).prepare(output)
