# dosbox-voice

`dosbox-voice` is a Windows 10/11 system tray companion that turns a global
push-to-talk hotkey into local speech-to-text input for DOSBox-family emulators.
It is not an emulator fork and uses no cloud API or API key.

## Setup

### Portable Windows app

Open **DOSBox Voice.exe** inside the portable **DOSBox Voice** folder. No Python
installation, command prompt, or `.cmd` launcher is needed. Keep the adjacent
`_internal` folder with the executable; copying only the `.exe` will not work.
The app starts in the Windows notification area. Open **Settings...** from its
microphone icon to configure it.

The speech model is not bundled. On a new machine, use **Speech model > Prepare
saved model** to explicitly download and verify it. Existing prepared models
are reused, and normal voice recognition remains offline. Configuration stays
in `%APPDATA%\dosbox-voice\config.toml`; startup and runtime diagnostics are
logged to `%LOCALAPPDATA%\dosbox-voice\application.log`. Startup errors also
display a Windows dialog instead of disappearing with a console window.

For command-line use, the executable accepts the same options:

```powershell
& ".\DOSBox Voice.exe" --dry-run
& ".\DOSBox Voice.exe" --console
& ".\DOSBox Voice.exe" --prepare-model
```

`--console` opens or attaches a console. Configuration checks, preparation,
help, and version commands without `--console` display their results in a
dialog. This is an unsigned portable build; Windows may display a reputation
warning. No installer, startup registration, or administrator access is needed.

### Run from source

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
.\start-dosbox-voice.cmd --console
.\start-dosbox-voice.cmd --check-config
.\start-dosbox-voice.cmd --prepare-model
```

The launcher prefers Python 3.12 and supports 3.11 through the Windows `py`
launcher or the standard per-user Python install locations. Setup and runtime
failures remain visible with an actionable error and pause; a normal `Ctrl+C`
shutdown in console mode exits without requiring another keypress.

## System tray UI

Normal launch starts a microphone icon in the Windows notification area (it
may be under the hidden-icons arrow). Double-click it, or right-click and choose
**Settings...**. The menu also offers **Pause/Resume**, **Restart voice input**,
and **Quit**. Closing the settings window only hides it back to the tray.

The settings window uses sidebar navigation for push to talk, microphone,
speech model, allowed applications, typing options, phrase shortcuts, and
activity. Each option includes contextual help; editable model/device choices
offer suggestions without restricting custom values. Status and live/dry-run
indicators remain visible, and **Pause/Resume** is available in the window.
Form fields, dropdowns, checkboxes, secondary buttons, and scrollbars use
Windows-themed controls; the sidebar and primary actions retain the app's
accent colors. Keyboard focus and disabled states remain visible. Read-only
Activity/Test output has a muted background distinct from the editable phrase
editor, and unsaved changes, errors, and preview/live modes have separate
visual cues alongside their text labels.
On **Applications**, enter one executable filename per line in the scrollable
allowlist editor. Blank lines and surrounding whitespace are ignored when saving;
at least one executable is required.

**Activity** shows runtime messages and errors. **Save changes** (or `Ctrl+S`) validates
the options and mappings, saves to the same configuration file, stops the
existing runtime, and starts a new one with the saved options. Model
profiles without a matching preparation marker are saved but not started:
the app offers to **Prepare saved model** first. Accepting explicitly permits
downloading/verifying that profile, then restarts voice input only on success.
Declining leaves the new settings saved and voice input stopped until you
prepare the model. The previous model and executable allowlist do not remain active.
Startup and **Restart voice input** offer the same explicit preparation step
when the saved model profile has no matching marker, rather than attempting
to start an unprepared model.
Existing comments and unrelated TOML tables are preserved; if the file was edited
externally, reload it before saving. Unsaved edits are indicated in the footer;
reloading asks before discarding them. Long settings pages scroll at smaller
window sizes. The default window is 820 x 560 pixels, with a narrower sidebar
and compact spacing. It is capped and centered within the monitor's usable
desktop area (excluding the taskbar); settings stack vertically when the
window is narrow so labels and controls remain accessible.

### Tune your setup

Open **Test** and use **Record test / Stop**, or hold and release your configured
push-to-talk hotkey. While this page is open, speech is previewed rather than
automatically typed. The screen shows the saved microphone/model profile,
recognized text, recording length, transcription time, matched phrase, and
proposed keystrokes. Save settings changes before trying another recording;
tests reuse the same local model and microphone runtime, not a separate instance.

For an explicit typing test, open Notepad, then choose **Send to Notepad** after
a non-empty preview. Confirm the displayed sequence, including any mapped
shortcuts, and focus Notepad's editing area during the three-second countdown.
The app rechecks that the foreground executable is exactly `notepad.exe` and
is in the saved allowlist before using native keyboard injection. The countdown
can be cancelled; pausing, switching away from Test, hiding the window,
restarting, or quitting cancels pending sends. Input already being injected
finishes normally.

Notepad sending is unavailable when **Preview without typing** is enabled or
the app was launched with `--dry-run`; a test never overrides that safety lock.
Leaving Test cancels its recording and resumes normal push-to-talk behavior.

**Pause** discards an active recording and prevents new voice input. A
transcription already running is allowed to finish, but its input is discarded
if paused or stopping. Keyboard injection already in progress finishes before
restart or exit; workers never overlap.

After changing the model, device, or compute type, save first and accept the
preparation prompt, or choose **Prepare saved model** on the Speech model page
later. This explicitly downloads/verifies the saved profile,
then restarts voice input. The tray remains responsive while loading or
preparing a model. Quit waits for in-progress model work to finish and for
runtime resources to close. Startup/model failures appear in the settings
window; you can correct the settings and restart without relaunching.

`--dry-run` remains enforced for the entire launch, including after settings
changes. To use the original console interface instead of the tray, pass
`--console`. Configuration checks and model preparation remain non-GUI commands.
The console used by the setup launcher remains open while tray mode runs.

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
keyboard, speak, and release it. The Activity tab reports recording, transcription,
recognized text, phrase mapping, foreground process, and the input it would
send. Choose **Quit** from the tray menu for a clean shutdown (or press `Ctrl+C`
when running with `--console`).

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

## Development

New repository sessions must fetch and fast-forward to the latest `origin/main`
in their assigned clean worktree before starting work; see `AGENTS.md`.

Install development dependencies with `python -m pip install -e ".[dev]"`,
then run `python -m pytest`. The opt-in desktop smoke test uses the real Windows
tray and settings window, but substitutes the voice runtime to avoid microphone
capture, downloads, and keyboard injection:

```powershell
$env:DOSBOX_VOICE_UI_TEST = "1"
python -m pytest tests\test_tray_ui.py
Remove-Item Env:\DOSBOX_VOICE_UI_TEST
```

### Build the Windows executable

Build on 64-bit Windows with Python 3.11 or 3.12:

```powershell
python -m pip install -e ".[build]"
python -m PyInstaller --noconfirm --clean dosbox-voice.spec
```

Output: `dist\DOSBox Voice\DOSBox Voice.exe`. Distribute the entire
`dist\DOSBox Voice` folder, including `_internal`. PyInstaller bundles Python,
the desktop UI, audio capture libraries, and the native speech runtime, but
not downloaded Whisper models. A folder build avoids unpacking these large
libraries into a temporary directory on every launch. Model files and user
settings remain outside the application folder.
