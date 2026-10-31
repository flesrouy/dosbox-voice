# dosbox-voice

`dosbox-voice` is a Windows 10/11 command-line companion that turns a global
push-to-talk hotkey into local speech-to-text input for DOSBox-family emulators.
It is not an emulator fork and uses no cloud API or API key.

## Setup

Install 64-bit Python 3.11 or 3.12. The recommended launcher is:

```text
start-dosbox-voice.cmd
```

Double-click it for live use, or run it from Command Prompt or PowerShell. It
creates/reuses `.venv`, installs or refreshes the editable project and runtime
dependencies, downloads or verifies the configured Whisper model, warms it,
then starts the app. Arguments are passed through:

```powershell
.\start-dosbox-voice.cmd --dry-run
.\start-dosbox-voice.cmd --check-config
.\start-dosbox-voice.cmd --prepare-model
```

The launcher prefers Python 3.12 and supports 3.11 through the Windows `py`
launcher or the standard per-user Python install locations. Setup and runtime
failures remain visible with an actionable error and pause; a normal `Ctrl+C`
shutdown exits without requiring another keypress.

For manual setup, run in PowerShell:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -e .
python -m dosbox_voice --prepare-model
```

Start safely in dry-run mode:

```powershell
.\start-dosbox-voice.cmd --dry-run
```

Hold the dedicated G1 key, which Windows exposes as `F1` on the target
keyboard, speak, and release it. The console reports recording, transcription,
recognized text, phrase mapping, foreground process, and the input it would
send. Press `Ctrl+C` for a clean shutdown.

Setup downloads the public `faster-whisper` model from Hugging Face without an
HF token, verifies that it can initialize, and records a preparation marker.
The default fast profile is English `tiny.en`, CPU `int8`, greedy decoding,
and no VAD because push-to-talk already bounds each clip. Runtime opens cached
files with offline-only behavior, warms the model before installing the global
hotkey, and never surprises the first push-to-talk with a download.

Typical successful setup includes:

```text
Configured model: 'tiny.en'
Model prepared and verified: 'tiny.en' at ...
Model preparation successful: 'tiny.en' is downloaded/repaired and verified.
```

The default Hugging Face cache is
`%USERPROFILE%\.cache\huggingface\hub` (or `HF_HUB_CACHE` when set). The
preparation marker is
`%LOCALAPPDATA%\dosbox-voice\model-prepared.json`. A changed model, device, or
compute type invalidates the marker and triggers preparation for that profile.

For live use, focus a DOSBox window and run:

```powershell
.\start-dosbox-voice.cmd
```

Immediately before input, the app verifies that the foreground executable is
allowlisted. Input is sent character by character with native Windows
`SendInput`; the clipboard is never used.

## Configuration

The first run safely creates:

```text
%APPDATA%\dosbox-voice\config.toml
```

Use another file with
`.\start-dosbox-voice.cmd --config .\my-config.toml`. Validate a configuration
without loading the microphone, speech model, hotkey, or keyboard injector:

```powershell
.\start-dosbox-voice.cmd --config .\my-config.toml --check-config
```

Example:

```toml
[hotkey]
combination = "f1"
suppress = true

[audio]
sample_rate = 16000
device = ""
minimum_seconds = 0.15

[transcription]
model = "tiny.en"
device = "cpu"
compute_type = "int8"
language = "en"
beam_size = 1
vad_filter = false

[target]
allowed_executables = [
  "dosbox.exe",
  "dosbox-x.exe",
  "dosbox-x-sdl2.exe",
  "dosbox-x-sdl1.exe",
  "dosbox-staging.exe",
  "dosbox_staging.exe",
  "notepad.exe",
]

[injection]
press_enter = true
character_delay_ms = 12
dry_run = false

[phrases]
inventory = "i<ENTER>"
"look around" = "look<ENTER>"
"quick save" = "<CTRL+s>"
```

Phrase names are matched after case, whitespace, and trailing speech
punctuation normalization. Unmatched speech is typed as free-form dictation.
Sequences support literal text and:

- Named keys: `ENTER`, `ESC`, `TAB`, `BACKSPACE`, `DELETE`, `INSERT`, `HOME`,
  `END`, `PAGEUP`, `PAGEDOWN`, arrow keys, `SPACE`, and `F1` through `F12`.
- Chords such as `<CTRL+s>`, `<ALT+F4>`, and `<CTRL+SHIFT+x>`.
- Literal angle brackets and backslashes escaped in a parsed sequence as `\<`,
  `\>`, and `\\`. Because TOML also interprets backslashes, write these inside
  basic TOML strings as `"\\<"`, `"\\>"`, and `"\\\\"`.

When `press_enter = true`, Enter is appended unless the mapped sequence already
ends with `<ENTER>`.

With `hotkey.suppress = true`, the app installs a selective hook for only the
configured single key, so the `F1` event does not also reach DOSBox or another
foreground application. Unrelated keyboard events are never suppressed.
Selective suppression intentionally rejects combinations and key sequences
rather than installing a global suppressing hook. To use a configurable
combination such as `ctrl+alt+space`, set `suppress = false`.

`allowed_executables` is an exact, case-insensitive filename allowlist.
`notepad.exe` is included for safe dictation testing: open Notepad, focus its
editing area, and use dry-run first if desired. Other foreground applications
can be enabled by adding their exact executable filename. Wildcards and partial
matches are not supported.

## Troubleshooting

- **Wrong application / nothing typed:** the DOSBox window must be foreground
  at injection time and its exact executable filename must appear in
  `allowed_executables`. Common DOSBox, DOSBox-X, and DOSBox Staging names are
  included by default, along with `notepad.exe` for testing.
- **Elevated DOSBox:** Windows blocks lower-integrity processes from injecting
  into an elevated process. Run both applications at the same privilege level.
- **Hotkey unavailable:** choose a different `keyboard`-style key in the
  config. Some security tools or accessibility utilities reserve global
  shortcuts. Suppression supports a single key only; combinations remain
  available when `suppress = false`.
- **Microphone errors:** confirm Windows microphone privacy access for desktop
  apps. Set `audio.device` to a device number or exact device name if the
  default input is wrong.
- **Typing errors:** text is translated through the active Windows keyboard
  layout. This MVP targets ordinary US-English DOS-game input; use a US layout
  for predictable punctuation.
- **Model missing or incomplete:** run
  `.\start-dosbox-voice.cmd --prepare-model` while online. Normal setup resumes
  or repairs partial public-model downloads. If the cache itself is genuinely
  corrupt, close the app and remove only the matching model directory (for the
  default, `models--Systran--faster-whisper-tiny.en`) beneath the displayed
  Hugging Face cache, then rerun preparation. Do not delete the whole cache.
- **Model changed:** rerun `--prepare-model`. Startup intentionally refuses to
  download during gameplay.
- **Slow transcription:** keep the fast defaults `model = "tiny.en"`,
  `device = "cpu"`, `compute_type = "int8"`, `beam_size = 1`, and
  `vad_filter = false`. Larger models improve accuracy but cost latency.
- **DOSBox does not receive keys:** disable conflicting DOSBox hotkeys, keep the
  emulator focused, and increase `character_delay_ms`.

The app reports capture, model, foreground-process, mapping, and `SendInput`
failures explicitly. It never silently falls back to clipboard or cloud input.
