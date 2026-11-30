from __future__ import annotations

import argparse
import sys
from dataclasses import replace
from pathlib import Path

from dosbox_voice import __version__
from dosbox_voice.app import VoiceApp, validate_configured_mappings
from dosbox_voice.audio import AudioError
from dosbox_voice.configuration import ConfigError, load_config
from dosbox_voice.hotkey import HotkeyError
from dosbox_voice.injection import InjectionError
from dosbox_voice.mapping import SequenceParseError
from dosbox_voice.transcription import TranscriptionError, prepare_configured_model


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="dosbox-voice",
        description="Local push-to-talk voice input for DOSBox-family emulators.",
    )
    parser.add_argument("--config", type=Path, help="Path to a TOML configuration file")
    parser.add_argument(
        "--console",
        action="store_true",
        help="Run in the console instead of the default system tray UI",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Transcribe and display actions without injecting keyboard input",
    )
    parser.add_argument(
        "--check-config",
        action="store_true",
        help="Create/load/validate the configuration, then exit",
    )
    parser.add_argument(
        "--prepare-model",
        action="store_true",
        help="Download/repair and verify the configured model, then exit",
    )
    parser.add_argument(
        "--check-benchmark-runtimes", action="store_true",
        help="Verify native benchmark runtimes locally without downloading models or starting voice input",
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    parser.add_argument(
        "--install-gpu-runtime", action="store_true",
        help="Explicitly download and verify optional NVIDIA runtimes (about 3.5 GiB; no model weights)",
    )
    parser.add_argument("--training-worker", type=Path, help=argparse.SUPPRESS)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.install_gpu_runtime:
        from dosbox_voice.gpu_runtime import GpuError, install

        try:
            install()
        except (GpuError, OSError) as exc:
            print(f"ERROR: {exc}", file=sys.stderr)
            return 1
        return 0
    if args.training_worker is not None:
        from dosbox_voice.rumble_training import run_worker
        return run_worker(args.training_worker)
    if args.check_benchmark_runtimes:
        from dosbox_voice.benchmark import BenchmarkError
        from dosbox_voice.benchmark_models import verify_runtimes

        try:
            verify_runtimes(["tiny.en-beam1", "rumble", "moonshine-small"])
        except BenchmarkError as exc:
            print(f"ERROR: {exc}", file=sys.stderr)
            return 1
        print("Whisper, Rumble and Moonshine native runtimes verified locally. No model weights downloaded.")
        return 0
    try:
        loaded = load_config(args.config)
        config = loaded.config
        if args.dry_run:
            config = replace(
                config,
                injection=replace(config.injection, dry_run=True),
            )
        validate_configured_mappings(config)
    except (ConfigError, SequenceParseError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2

    if loaded.created:
        print(f"Created default configuration: {loaded.path}")
    else:
        print(f"Using configuration: {loaded.path}")

    if args.check_config:
        print(
            f"Configuration valid: hotkey={config.hotkey.combination!r}, "
            f"suppress={config.hotkey.suppress}, "
            f"model={config.transcription.model!r}, "
            f"beam_size={config.transcription.beam_size}, "
            f"vad_filter={config.transcription.vad_filter}, "
            f"phrases={len(config.phrases)}, "
            f"dry_run={config.injection.dry_run}"
        )
        return 0

    if sys.platform != "win32":
        print("ERROR: DOSBox Voice currently supports Windows 10/11 only.", file=sys.stderr)
        return 2

    if args.prepare_model:
        print("Starting model cache preparation and verification...")
        try:
            prepared = prepare_configured_model(config.transcription)
        except TranscriptionError as exc:
            print(f"ERROR: {exc}", file=sys.stderr)
            return 1
        status = (
            "downloaded/repaired and verified"
            if prepared.downloaded_or_repaired
            else "already cached and verified"
        )
        print(
            f"Model preparation successful: {prepared.model!r} is {status}. "
            f"Cache: {prepared.cache_root}"
        )
        return 0

    from dosbox_voice.tray import TrayError, run_tray

    try:
        if args.console:
            VoiceApp(config).run()
        else:
            run_tray(config, loaded.path, force_dry_run=args.dry_run)
    except (AudioError, HotkeyError, InjectionError, TranscriptionError, TrayError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
