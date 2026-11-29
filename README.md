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
dependencies, downloads or verifies the configured speech model, warms it,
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

Open **Speech model → Test** and use **Record test / Stop**, or hold and release your configured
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

### Compare speech models

**Benchmark** provides a guided, local comparison using 24 original
adventure-game prompts: directions, inventory, objects, dialogue, numbers,
uncommon vocabulary, and longer sentences. It does not change your saved
gameplay model, send keyboard input, or use a cloud API. ZONOS3-Mini is a
text-to-speech model, not a recognition alternative; the recent
[Rumble-2-Flash](https://huggingface.co/Reson8/Rumble-2-Flash) is speech-to-text.

The **Recordings** tab handles reading, playback, and corrections; the
**Comparison** tab handles saved recording sets and model results. Switching
between these tabs preserves progress and does not stop an active benchmark.
The compact tab bar marks selection with blue text and a thin underline; hover and keyboard focus
remain visible, and arrow keys switch tabs when the tab bar has focus.
Neither tab scrolls as a whole: result tables and transcript details scroll
within their own panels. **Models...** opens the model selection and explicit
preparation window; **Show details** reveals transcripts only when requested.

On **Recordings**, choose **Read prompts automatically** for the wizard. Gameplay voice input stops and releases its
microphone/model before benchmarking can start. **New recordings** creates a
set beneath `%LOCALAPPDATA%\dosbox-voice\benchmarks`; the page displays its
exact location and explains retention before recording. On restart, the most
recently saved nonempty recording set reopens automatically; empty new sets
do not hide earlier recordings. **Open recordings** is available without
starting a session and lets you choose another saved set. Opening recordings
does not stop gameplay or access the microphone. No audio is uploaded.

Recording-set, navigation, and capture actions are grouped in a compact icon
toolbar. Hover over an icon or focus it with the keyboard to see its action
label; unavailable actions are greyed out. Automatic reading and comparison
remain labeled primary actions, with pause and cancellation beside the wizard.

The wizard creates a new recording set, shows a three-second countdown,
and starts recording automatically. Read the displayed prompt when
**Recording** appears, then pause for about 1.5 seconds. The bundled local
speech detector ends capture, saves the recording with the displayed prompt
as its reference, and counts down to the next prompt. All 24 prompts run
consecutively: no per-prompt Record, Stop, Accept, or Next clicks are needed.
It does not load a recognition model or download a separate detector.
Read the prompt exactly; you can review and correct exceptional recordings
afterward without rereading the whole set.

**Pause reading** discards an unfinished clip and keeps accepted recordings.
**Resume automatic reading** rereads the current prompt after a countdown.
If speech never starts, does not end, or detection/capture fails, the wizard
pauses rather than blindly accepting a clip. Capture has a 30-second limit
per prompt; a timed-out clip remains available for review/rerecording but
is not accepted automatically. Leaving/hiding the page cancels the wizard
and releases resources; saved sets remain available through Open recordings.

For individual corrections or fully manual recording, choose
**Start session** on **Recordings**. On **Comparison**, use the automatically
reopened set or **Open recordings**, choose models and the comparison mode,
then **Compare recordings**. Model selection does not require starting a
session. Comparison and explicitly confirmed model preparation stop gameplay
input automatically and wait for its workers to release resources before
starting; no separate Start session click is needed. Models must still be
prepared before comparison, and model downloads still require confirmation.
Select Rumble and/or Moonshine in **Models...**, then use the labeled
**Prepare selected models** button at the bottom of that window. When selected
models need weights, **Prepare models** also appears directly on Comparison.
Both actions open the download confirmation without a separate Start session.
For each manual prompt, choose **Record / rerecord**, start speaking after recording
begins, and stop after the last word. **Listen** plays back either the new
recording or the accepted recording for that prompt. Correct the reference
only if you actually read different words, then **Accept & next**. References
are never copied from a model's output. Previous/next controls let you revisit
a prompt. Replacing accepted audio or its reference invalidates the current
results. Every prompt must be accepted before comparison.

The shortlist includes CPU `int8` Whisper `tiny.en`, `base.en`, and `small.en`,
plus beam-5 base/small profiles, Rumble-2-Flash, and Moonshine English Small
Streaming. The alternative runtimes are optional: for source use, install
`python -m pip install -e ".[benchmark]"`. Whisper gameplay/console use
does not require those packages; Rumble/Moonshine gameplay does. The verified Windows x64/Python 3.12
runtime versions are Transformers 5.24.1, Torch 2.15.0, and
moonshine-voice 0.1.6; these are compatibility pins, not claims about minimum
versions. Rumble needs the native Qwen3-ASR APIs and uses CPU float32.
Moonshine requires its x64 Windows native library.
**Check model availability** explains
missing dependencies, missing files, and preparation status.
**Prepare selected models** separately confirms downloads/verification.
Benchmark preparation never overwrites the gameplay preparation marker.
Rumble and Moonshine gameplay reuse these same prepared files; choosing them
on **Speech model** does not require downloading a second copy.
Ordinary comparisons load only local model files; a missing or incompatible
selected candidate blocks comparison before replay. Missing packaged runtimes
require a runtime-enabled build; preparing weights cannot install executable
dependencies. Unexpected inference failures appear as failed, not a fallback
to another model. Available beam-1 profiles are selected initially; beam-5 and
unprepared alternatives are opt-in.

**Compare recordings** replays the same accepted audio for each selected
profile. The default **Quick: 1 pass** compares up to two profiles concurrently,
with one replay per prompt and no extra warm-up. Each profile owns its adapter;
audio is copied for every replay. Whisper and Rumble share a bounded CPU thread
budget. This mode compares accuracy, not isolated latency: the result table hides
timing columns, ranking excludes speed, and diagnostic durations in exports are explicitly
marked unsuitable for latency comparisons. Parallel replay is not guaranteed to
be faster on every CPU; contention and loading can dominate.

Choose **Full: 3 passes** for the original isolated timing benchmark: one model
at a time, loading and warm-up measured separately, and three warm passes per
prompt. Results show:

- Word error rate (WER), with per-prompt substitutions, missing words,
  extra words, references, and raw recognized text. Corpus WER weights
  reference words, rather than averaging short and long prompts equally.
- Exact normalized command accuracy on the 20 short-command prompts.
- Median/p95 replay processing time and the fraction of short-command passes
  within the two-second target. Timing includes completed decoding/final
  streaming flush, but excludes UI polling and keyboard typing.

Scoring ignores case, spacing, and punctuation and treats number words
**zero through twenty** as their digit equivalents. Other words, spelling,
and meaningful number differences remain errors. Variable outputs across
repeated passes are shown in details; WER uses the first scored pass.
Moonshine receives a fixed replay schedule, so these are replay timings, not
measurements of the latency reduction a future live-streaming integration
might provide. Published vendor benchmark throughput on large GPUs should
not be interpreted as latency on your CPU or as accuracy on these recordings.

Complete results are ordered by command accuracy, then WER and median latency;
failed candidates are explicitly marked and listed last. Select a result to see details.
**Word errors** is WER (lower is better). **Commands matched** shows exact
matches as a count and percentage, such as `19/20 (95%)` (higher is better).
The comparison window reserves room for all seven profiles at its normal
benchmark size, subject to the available desktop area. Its wider benchmark
view fits the Full score columns; the model column adjusts to the remaining
width when resizing or switching result modes. Quick results cannot
establish whether an accuracy leader also meets the two-second processing target;
use Full mode before choosing a gameplay model on speed as well as accuracy.
**Export JSON / CSV** saves scores, raw outputs, corpus identity,
model/decoding settings, timings, and available runtime versions without
copying audio. Recordings remain until **Delete recordings** is confirmed;
deletion is restricted to the opened app-owned recording set and does not
remove shared model caches or reports exported elsewhere.

Leaving/hiding the page or **Cancel & release resources** cancels capture or
playback and discards unfinished results. Native model work may have to
finish before resources can be released; the UI shows this rather than
starting overlapping workers. The unchanged gameplay profile and prior
pause state are restored after cleanup. Settings changes, preparation,
and restart are unavailable while the benchmark owns runtime resources.
Quit waits for cleanup. Console mode remains independent of this page.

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
Whisper preparation marker is
`%LOCALAPPDATA%\dosbox-voice\model-prepared.json`. A changed model, device, or
compute type invalidates the marker and triggers preparation for that profile.

**Speech model** also offers `rumble` (Rumble-2-Flash) and `moonshine-small`
(Moonshine English Small Streaming) for both gameplay and **Test**. Choose one
and **Save changes**; already-prepared benchmark weights are reused offline.
If weights are missing, preparation requires confirmation. **Prepare saved
model** and `--prepare-model` also prepare the selected backend explicitly.
Selecting a model does not download anything or silently change your saved
profile before Save.

The initial alternative profiles are CPU/English only: Rumble uses `float32`,
Moonshine uses native quantized `int8`. The UI sets their compatible options
and disables device, precision, language, beam and VAD editing. Returning to
Whisper restores the options you had before switching in that window. Hand-edited
alternative configurations must use `device = "cpu"`, `language = "en"`,
`beam_size = 1`, `vad_filter = false` and the backend's precision; incompatible
settings are rejected before saving or startup. Non-16-kHz microphone audio is
resampled locally for alternatives. Recognition still completes after releasing
push to talk; this is not continuous live-streaming dictation. The default
saved model remains Whisper unless you change it.

For live use, focus a DOSBox window and run:

```powershell
.\start-dosbox-voice.cmd
```

Immediately before input, the app verifies that the foreground executable is
allowlisted. Input is sent character by character with native Windows
`SendInput`; the clipboard is never used.

## Configuration

### Failure review and game-command calibration

In **Speech model → Test**, **Review failures...** opens a compact local example library.
The latest gameplay/Test audio is retained in memory, including failed ASR,
but nothing is saved automatically during ordinary gameplay. Enter what you
actually said and choose **Save correction** to keep a PCM16 WAV, original raw
transcript, model profile and corrected reference. Editing a reference never
changes the saved WAV. Recordings are hash-verified before loading. **Listen**,
**Replay selected**, and **Replay saved set** let you compare the same audio
after changing settings. Replays never inject keys; the existing explicitly
confirmed Notepad send remains separate. A replay batch is limited to 500
examples/64 MB. Examples are bounded to 60 seconds each.

The review includes level, clipping and clip-boundary indicators. These can
suggest checking microphone gain, distance or push-to-talk timing; they do
not prove the cause of an ASR error or modify/denoise your audio. Expected
text is used only for scoring, never passed to the model as an answer.

**Speech model → Calibration** is a guided practice/correction wizard for the saved model,
not model-weight training. It offers 12 original, more complex commands each
for Space Quest, Leisure Suit Larry and King's Quest, or all 36 together.
These are practice commands, not quoted scripts or verified walkthrough steps.
Choose the model on **Speech model → Model**, save, then open its **Calibration**
tab. Model settings, quick tests and calibration share compact tabs rather than
separate navigation entries or a calibration popup. Starting explicitly confirms
local recording storage. Test and Calibration suspend gameplay keyboard injection;
leaving either tab cancels pending test work, and leaving Calibration stops its wizard.
Minimizing or hiding settings also pauses the wizard. Restoring settings re-enables
safe testing for the selected Test/Calibration tab, but does not restart recording.
Choose **Start** to resume saved progress or explicitly begin a new session.

After each countdown, wait for **Recording**: that message appears only after
the microphone starts. Read the prompt and pause for 1.5 seconds. Recording,
stopping, transcription and advancement are automatic; misses pause to
confirm/edit what you actually said or rerecord. Retakes count as extra
attempts, and editing a correction does not rewrite the validation score.
The hotkey is disabled during automatic capture and no game keys are sent.
Each new round captures fresh audio rather than rescoring memorized clips.
The first round is the full chosen baseline. Later rounds have at most 12 new
prompts: up to eight variations around confirmed recognition misses, plus up to
four coverage checks in new contexts. Local templates retain troublesome words
from the most recent round, rather than continuing to prioritize resolved misses.
All three games therefore need at most 84 planned prompts across five rounds,
not 180 repeated prompts (retakes add attempts). Local variations keep those words
and change surrounding instructions; no online prompt generation is used and no
expected answer is passed to the recognizer. The displayed focus explains why a
prompt was chosen. If you confirm that you said something different from the
prompt, that attempt remains a validation miss but is not treated as a model
weakness. Identical prompt text is not reused within a session.

Progress saves after each result, correction and retake, not just at round end.
With the same saved speech profile, game set and goal selected, **Start** offers
to resume the exact prompt queue and scores, or start a new baseline. Changing
models, vocabulary hints or correction settings creates a separate session.
An interrupted microphone capture restarts that prompt with fresh audio; a
pending correction resumes in review with its saved clip. Unconfirmed clips are
available through **Listen** before you confirm what you actually said. They are
kept separately and cannot become learned corrections until you confirm them.
Existing older completed reports/recordings remain available, but unfinished
rounds from versions that did not checkpoint cannot be reconstructed.

The default goal is **strictly greater than 99% exact normalized commands**
on a fresh round. Calibration treats known compound spellings such as
`bridge keeper`/`bridgekeeper`, `match book`/`matchbook`,
`story teller`/`storyteller` and `foot prints`/`footprints` as equivalent.
It does not ignore all spaces or use fuzzy matching: missing words, changed
endings and substitutions still fail. Benchmark word-error-rate scoring remains
strict and unchanged. An older pending spacing-only miss is rechecked on resume;
older completed round scores are retained rather than rewritten.
Raw ASR and assisted command scores remain separate. With
36 prompts this requires all 36 to match; a shorter round likewise requires
every attempt to match. Focused practice scores are biased toward selected
weaknesses, not an independent estimate of 99% accuracy in arbitrary gameplay.
They measure recognition, not whether Notepad/DOSBox received every typed key.
The wizard stops at its chosen target,
on cancellation, or after five unsuccessful rounds rather than recording
forever. Repeating recordings does not acoustically retrain Whisper, Rumble
or Moonshine.

For Rumble, **Vocabulary hints** accepts up to 1000 characters of optional
game-specific names/words. Hints can bias results incorrectly; avoid copying
complete expected answers. Save and replay the same examples to check them.
Other models do not support this context option.

**Use learned command corrections** is an optional, default-off layer for all
models. It rewrites only exact normalized, previously confirmed
misrecognitions for the same model/language. Ambiguous corrections are
skipped with visible warnings; there is no fuzzy guessing. It can affect
free-form dictation and is not model-weight training. Raw recognition remains
visible and separately scored. Choose **Assisted commands** as the wizard goal
only after explicitly enabling this option and saving. Corrections refresh
between rounds; ordinary runtime restarts also reload them.

Saved examples and their recent replay history live under
`%LOCALAPPDATA%\dosbox-voice\failure-recordings`; **Delete** removes a selected
example, its correction and history. Last completed per-model round reports
live under `%LOCALAPPDATA%\dosbox-voice\calibration-progress`. Model caches and
the existing 24-prompt benchmark recordings remain separate and unchanged.
Resumable sessions share that progress folder, while pending unconfirmed audio
lives under `%LOCALAPPDATA%\dosbox-voice\calibration-pending`.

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
character_delay_ms = 25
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

Stop the running portable app before rebuilding. Keep using the same
`dist\DOSBox Voice` output folder rather than creating another drop location
to work around locked files.

```powershell
python -m pip install -e ".[benchmark,build]"
python -m PyInstaller --noconfirm --clean dosbox-voice.spec
```

The default portable build includes Whisper, Rumble and Moonshine runtimes, but
no model weights. Missing runtime dependencies fail the build instead of
producing an executable that offers unusable profiles. For an isolated build
environment:

```powershell
python -m venv --system-site-packages .venv-benchmark
.\.venv-benchmark\Scripts\python.exe -m pip install -e ".[benchmark,build]"
.\.venv-benchmark\Scripts\python.exe -m PyInstaller --noconfirm --clean dosbox-voice.spec
```

Set `DOSBOX_VOICE_BENCHMARK_RUNTIMES` to `rumble` or `moonshine` to include just
one alternative, or to an empty string for a lean Whisper-only build.
Invalid selections or missing
requested dependencies fail the build explicitly. Optional runtime bundles
include their native libraries/assets and metadata, but still do not include
model weights. A lean build reports the omitted runtimes as unavailable
instead of silently substituting Whisper. Real model accuracy and optional
frozen inference still require explicit preparation and accepted recordings;
import/native-library checks alone do not establish inference performance.
Verify packaged native libraries without downloading any model weights:
`"DOSBox Voice.exe" --console --check-benchmark-runtimes`.

Output: `dist\DOSBox Voice\DOSBox Voice.exe`. Distribute the entire
`dist\DOSBox Voice` folder, including `_internal`. PyInstaller bundles Python,
the desktop UI, audio capture libraries, and the native speech runtime, but
not downloaded Whisper models. A folder build avoids unpacking these large
libraries into a temporary directory on every launch. Model files and user
settings remain outside the application folder.
