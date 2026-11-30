from __future__ import annotations

import ctypes
import logging
import os
import sys
import traceback
from contextlib import ExitStack, redirect_stderr, redirect_stdout
from pathlib import Path
from typing import TextIO

from dosbox_voice import cli


class LoggedConsole:
    def __init__(self, console: TextIO, log: TextIO) -> None:
        self.console, self.log = console, log

    def __getattr__(self, name):
        return getattr(self.console, name)

    def write(self, text: str) -> int:
        self.log.write(text)
        return self.console.write(text)

    def flush(self) -> None:
        self.log.flush()
        self.console.flush()


def desktop_log_path() -> Path:
    root = Path(os.environ.get("LOCALAPPDATA", Path.home() / "AppData" / "Local"))
    return root / "dosbox-voice" / "application.log"


def show_message(text: str, *, error: bool) -> None:
    ctypes.windll.user32.MessageBoxW(
        None, text, "DOSBox Voice", 0x10 if error else 0x40,
    )


def open_console(stack: ExitStack) -> tuple[TextIO, TextIO]:
    kernel = ctypes.windll.kernel32
    if not kernel.AttachConsole(ctypes.c_ulong(-1)):
        if not kernel.AllocConsole():
            raise OSError(ctypes.get_last_error(), "Could not open a console")
    output = stack.enter_context(open("CONOUT$", "w", encoding="utf-8", buffering=1))
    errors = stack.enter_context(open("CONOUT$", "w", encoding="utf-8", buffering=1))
    return output, errors


def run_desktop(argv: list[str] | None = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    if args[:1] == ["--speech-worker"]:
        from dosbox_voice.speech_worker import run_worker

        return run_worker(int(args[1]))
    if args[:1] == ["--gpu-worker"]:
        from dosbox_voice.gpu_worker import run_worker

        return run_worker(int(args[1]))
    if "--training-worker" in args:
        return cli.main(args)
    path = desktop_log_path()
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        with ExitStack() as stack:
            stream = stack.enter_context(path.open("a", encoding="utf-8", buffering=1))
            output, errors = open_console(stack) if "--console" in args else (stream, stream)
            if "--console" in args:
                output, errors = LoggedConsole(output, stream), LoggedConsole(errors, stream)
            stack.enter_context(redirect_stdout(output))
            stack.enter_context(redirect_stderr(errors))
            handler = logging.StreamHandler(stream)
            handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s"))
            logger = logging.getLogger("dosbox_voice")
            old_level = logger.level
            logger.setLevel(logging.INFO)
            logger.addHandler(handler)
            stack.callback(logger.setLevel, old_level)
            stack.callback(logger.removeHandler, handler)
            stack.callback(handler.close)
            logger.info("Starting DOSBox Voice desktop application")
            try:
                result = cli.main(args)
            except SystemExit as exc:
                result = exc.code if isinstance(exc.code, int) else 1
            except Exception:
                traceback.print_exc(file=stream)
                result = 1
            logger.info("Desktop application exited with code %s", result)
    except OSError as exc:
        show_message(f"Could not start DOSBox Voice:\n{exc}\n\nLog location: {path}", error=True)
        return 1

    if result and "--console" not in args:
        show_message(
            f"DOSBox Voice exited with code {result}.\n\n"
            f"Open this log for the startup error:\n{path}", error=True,
        )
    elif "--console" not in args and any(
        flag in args for flag in (
            "--check-config", "--prepare-model", "--check-benchmark-runtimes",
            "--version", "--help", "-h",
            "--install-gpu-runtime",
        )
    ):
        show_message(path.read_text(encoding="utf-8")[-1800:], error=False)
    return result


if __name__ == "__main__":
    raise SystemExit(run_desktop())
