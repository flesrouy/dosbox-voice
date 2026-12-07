# dosbox-voice

`dosbox-voice` is a Windows 10/11 system tray companion that turns a global
push-to-talk hotkey into local speech-to-text input for DOSBox-family emulators.
It is not an emulator fork and uses no cloud API or API key.

## Setup

### Installed Windows app (recommended)

Download **DOSBox-Voice-\<version\>-windows-x64-setup.exe** from
[GitHub Releases](https://github.com/flesrouy/dosbox-voice/releases) and run it.
No administrator access or Python installation is required. Setup installs to
`%LOCALAPPDATA%\Programs\DOSBox Voice`, adds Start menu shortcuts, and offers
a desktop shortcut (selected by default). Launch **DOSBox Voice** from either
shortcut. It does not register automatic startup or download models.

Run a newer setup executable to upgrade in the same location; close the app
when prompted. Uninstall through Windows **Installed apps** or the Start menu
shortcut. Upgrades and uninstall preserve user data:

| Data | Stable location |
| --- | --- |
| Settings | `%APPDATA%\dosbox-voice\config.toml` |
| Calibration and gameplay recordings/corrections | `%LOCALAPPDATA%\dosbox-voice\failure-recordings` |
| Benchmark recordings/reports | `%LOCALAPPDATA%\dosbox-voice\benchmarks` |
| Logs, prepared-model state, GPU support and trained adapters | `%LOCALAPPDATA%\dosbox-voice` |
| Downloaded models (default Hugging Face cache) | `%USERPROFILE%\.cache\huggingface\hub` |

The Start menu **DOSBox Voice data** shortcut opens the local data folder.
Installed and portable copies reuse these same defaults regardless of their
working directory; no recording migration is needed. Explicitly selected
recording folders and Hugging Face cache overrides are still respected.
Avoid running both copies at once, as they share hotkeys and user data.
The installer is unsigned; Windows may display a reputation warning.

### Portable Windows app

Open **DOSBox Voice.exe** inside the portable **DOSBox Voice** folder. No Python
installation, command prompt, or `.cmd` launcher is needed. Keep the adjacent
`_internal` folder with the executable; copying only the `.exe` will not work.
The app starts in the Windows notification area. Open **Settings...** from its
microphone icon to configure it.

Download the portable ZIP from [GitHub Releases](https://github.com/flesrouy/dosbox-voice/releases).
Release downloads include CPU runtimes for Whisper, Rumble and Moonshine, not
model weights or NVIDIA libraries. Extract the entire ZIP before starting it.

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

### Optional NVIDIA GPU setup

CPU operation remains the default; GPU setup is optional. In **Speech model >
Model**, choose **Download GPU support...**, read the confirmation, and accept
the approximately **3.5 GiB** download. Allow at least **12 GiB free disk space**
for downloading/extraction. You can cancel using the same button. Downloads come
directly from official PyTorch/PyPI servers, are checked against pinned SHA-256
hashes before extraction, and are activated only after the complete setup succeeds.
No model weights or audio leave or enter the app as part of this operation.
Files and their licenses are stored under `%LOCALAPPDATA%\dosbox-voice\gpu`,
outside the portable app; a failed setup does not replace a previous installation.

The supplied runtime combination needs **Windows x64, NVIDIA Turing or newer
(compute capability 7.5+), and a compatible NVIDIA driver**. Install/update your
driver from [NVIDIA driver downloads](https://www.nvidia.com/Download/index.aspx).
Older GPUs, including Pascal/Quadro P-series cards, are not supported by this
optional runtime combination. Source-mode automatic setup needs Python 3.12;
the portable executable already includes the correct interpreter.

After setup, select **Processing device = auto** and **Compute precision = auto**
for **Whisper or Rumble**, then **Save changes** and **Prepare saved model**.
Saved explicit CPU choices are never changed by downloading libraries.
`auto` chooses CPU when the required runtime/hardware is unavailable or
unsupported: Whisper uses CPU int8/GPU int8_float16; Rumble uses CPU float32/GPU
BF16 where supported, otherwise FP16. Activity/startup diagnostics and benchmark
runtime details identify the effective device/precision. Explicit `cuda` requests
fail visibly when unavailable. Once CUDA loading/inference starts, errors such as
insufficient VRAM are reported rather than silently retried on CPU.

Model weights are still prepared separately through **Prepare saved model** and
reused offline. **Moonshine remains CPU-only**: its pinned native runtime ships
CPU-optimized models, not a Windows CUDA provider. Rumble CUDA runs in a separate
local process so its CUDA 13 libraries cannot conflict with Whisper's CUDA 12
libraries. Comparisons honor the saved processing device (`cpu`, `auto`, or
`cuda`; Moonshine stays CPU-only) and run sequentially for GPU-enabled settings
to avoid contention; otherwise CPU
quick comparisons retain their existing parallel behavior. Rumble training keeps
its existing runtime/device policy; the inference add-on does not change it.

For console setup (this command explicitly authorizes runtime downloads):

```powershell
& ".\DOSBox Voice.exe" --console --install-gpu-runtime
```

For manual/source setups, see [faster-whisper GPU requirements and download
options](https://github.com/SYSTRAN/faster-whisper#gpu),
[NVIDIA CUDA downloads](https://developer.nvidia.com/cuda-downloads),
[NVIDIA cuDNN downloads](https://developer.nvidia.com/cudnn-downloads), and the
[PyTorch installation selector](https://pytorch.org/get-started/locally/).
Whisper needs CUDA **12** cuBLAS and cuDNN **9**; installing a CUDA-enabled Torch
wheel alone does not satisfy this. System Python `pip install` commands do not
modify the frozen executable. Keep manually managed libraries separate from
`_internal`; use the in-app installer for the portable build instead of replacing
its DLLs or copying incompatible CUDA families together.

GPU acceleration is not guaranteed to beat CPU for short recordings. Actual
latency, accuracy and VRAM use depend on the GPU and model; compare accepted
recordings on the target machine before changing your normal setup.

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

### Automatic model loading and unloading

The tray starts in **Waiting for DOSBox (model unloaded)** when no DOSBox-family
process is running. It checks all running processes about every **2 seconds**,
not just the foreground window, for the standard DOSBox, DOSBox-X and DOSBox
Staging executable names listed in the default configuration. Minimized and
background emulators count; Notepad and other non-DOSBox allowlist entries do
not keep the model loaded automatically. Foreground typing still requires the
saved executable allowlist.

Starting DOSBox loads and warms the saved, already-prepared speech model in a
separate local worker process. Wait for **Ready** before using push-to-talk.
After the last DOSBox process exits, a **30-second** grace period avoids repeated
reloads during quick restarts. The app then stops voice input and the microphone
buffer, closes the speech worker, and returns its model/native-runtime memory to
Windows. An active recording or transcription is allowed to finish first.
The lightweight tray/settings process stays open. Model loading is always offline;
downloads still require explicit preparation.

Opening **Speech model > Test/Calibration** also loads the model and keeps it
available while that page is active. For live Notepad dictation, custom-renamed
emulators, or other explicitly allowlisted applications, check **Keep voice input
loaded** in the tray menu. This override lasts until unchecked or the app exits.
Leaving these explicit modes starts the same grace period if DOSBox is absent.
Pause remains in effect across unloading/reloading. Process-monitoring failures
are reported visibly and keep the runtime loaded rather than treating an unknown
process list as an absent emulator.

Explicit benchmark/training operations retain their own lifecycle; automatic
unloading does not interrupt them. **Console mode** remains an explicitly started,
continuously available runtime and does not depend on the tray or process monitor.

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
existing runtime, and starts a new one with the saved options when DOSBox or an
explicit test/override needs it. Model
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

### End-of-recording output

In **Typing**, **Keep final period** and **Submit after typing** are independent
options. Defaults omit the final period and submit after typing, with a **30 ms**
character delay. Enable the first to retain a single final recognizer-supplied
`.` in free-form typing; disable the second to stop the automatic Enter/newline
after each recording. **Save changes** to apply.
Internal periods, ellipses, question/exclamation marks and raw recognition
remain unchanged. Explicit punctuation and `<ENTER>` in phrase shortcuts still
run because those are intentional commands, not automatic output.

### Spoken punctuation

Enable **Typing → Spoken punctuation**, then **Save changes**, to convert
English punctuation names inside a recording. It is **on by default**.

| Say | Type |
| --- | --- |
| question mark | `?` |
| forward slash / slash | `/` |
| backslash / back slash | `\` |
| open parenthesis / open parentheses | `(` |
| close parenthesis / close parentheses | `)` |

For example, **"Why do you come here, question mark?"** types
**"Why do you come here?"**, and **"games forward slash saves"** types
**"games/saves"**. Slashes join adjacent path components; parentheses have no
inner padding. Commands match whole words regardless of case. Repeated spoken
commands remain repeated, allowing nested parentheses and double backslashes.
Recognizer-added duplicate symbols and separator commas are cleaned up locally;
sentence punctuation immediately after a final command is omitted so the
recording ends with the requested symbol. Other punctuation is left unchanged.

Whole-recording **Phrase shortcuts** take precedence. Enabled mode also converts
literal mentions of these command names; turn it off when discussing the names
instead of typing their symbols. This changes proposed/injected keyboard input
only: raw recognition, saved correction audio and recognition scores are
unchanged. Use **Speech model → Test** to compare **Heard (raw)** with
**Proposed keyboard input** before sending. Disable **Typing → Submit after
typing** when assembling text across several recordings.

The miss-confirmation dialog and **Review misses** correction field show these
commands as symbols while this option is enabled. Saving unchanged text confirms
the original spoken words, not a false recognition error for "question mark".
Word edits preserve the known spoken commands for scoring and training labels.
Enable **Show spoken words** before changing/removing a punctuation command;
the underlying raw recognition remains available in review details.

### Tune your setup

If the first syllable is missing when you speak immediately after pressing the
shortcut, open **Microphone** and enable **Pre-recording buffer**. Set
**Pre-recording duration (ms)** between **50 and 2000** (default **300**), then
**Save changes** to restart voice input with the new settings. It is off by
default; turning it off preserves press-to-open, release-to-close capture.

When enabled, the microphone captures while push-to-talk is armed, keeping only
the most recent configured duration in a rolling RAM buffer. Pressing the
shortcut prepends that audio to the utterance; older background audio is
discarded, never transcribed or saved. **Windows shows the microphone as in use**
while buffering, and the app header/tray tooltip identifies the active buffer.
Background capture is stopped and its buffer discarded during pause, miss
confirmation, transcription/replay, automated calibration, benchmark/model
preparation and shutdown. Calibration and benchmark recordings still open the
microphone for their own captures, but do not use pre-recording.

Pre-recording explicitly uses **Windows WASAPI shared mode**, not exclusive
capture, so other applications such as Teams can normally use the same
microphone. Device/driver limitations can still affect sharing. Leave **Input
device** blank to use the WASAPI default microphone; an explicit name/number must
identify a WASAPI input. Unsupported devices fail visibly rather than silently
opening an exclusive stream. Freshly armed capture cannot recover audio from
before the microphone was opened, so allow the buffer to fill after resuming.

While dictating into Notepad or another allowed application, press **F8** after
a miss to flag the **last completed utterance**. Its audio, raw recognition and
speech profile are saved locally; a tray notification confirms the save.
In the desktop app, a confirmation dialog opens when recording/typing has finished.
It comes to the foreground and focuses the correction text box once on opening,
but does not stay above other windows. It is prefilled with the recognized
text (known spoken punctuation is displayed as symbols when enabled):
correct it to what you actually said
and choose **Save correction**, or **Review later** to keep the clip unlabeled.
Voice input is temporarily suspended while the dialog is open. Console mode
keeps flagging usable without opening any UI.
Repeated flags of the same utterance do not create copies. Flag before recording
another utterance; only the latest clip is kept in memory unless saved.
Flagged clips retain the existing 60-second storage limit.
Configure **Push to talk → Flag last utterance as a miss** to use a different
single key, or leave it blank to disable. The flag key is suppressed, must not
overlap the recording shortcut, and cannot flag during pause or guided calibration.

Later, open **Speech model → Test → Review misses**, select a **FLAGGED**
clip, listen, enter **What you actually said**, and choose **Save correction**.
Unreviewed flags have no assumed reference text and are excluded from accuracy
scores, adaptive prompts and training. Flagging does not train or activate a model,
record continuously, or read Notepad's document.

Open **Speech model → Test** and use **Record test / Stop**, or hold and release your configured
push-to-talk hotkey. While this page is open, speech is previewed rather than
automatically typed. Capture and manual sending have separate, spaced action
groups. Raw recognition, corrected output when different, proposed keystrokes,
and timing appear first; **Show details** reveals the saved microphone/model
profile, phrase mapping, and decoding settings. The displayed sequence is not
a readback of Notepad's document. Save settings changes before trying another recording;
tests reuse the same local model and microphone runtime, not a separate instance.
Model, Test and Calibration use the same page header, panel and action spacing.
The live/preview indicator stays visible across these tabs. Opening a page does
not reinstall UI styles; status changes update only the status badge.
Compact calibration keeps actions visible with smaller summary metrics; full
explanations and recording progress remain in **Show details**. During recording,
Pause and review actions stay together beneath the recognition preview.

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
Local model-availability checks run in the background rather than blocking the
settings window. Comparison and preparation remain unavailable until checking
finishes; checking does not load a model or download weights.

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
versions. Rumble needs the native Qwen3-ASR APIs and defaults to CPU float32;
optional GPU setup enables automatic CUDA inference with backend-appropriate precision.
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

Alternative profiles use English: Rumble defaults to CPU `float32` but permits
`auto`/`cuda` and supported precision choices after optional GPU setup. Moonshine
uses CPU native quantized `int8`. The UI disables unsupported controls; Rumble's
device and precision remain editable. Returning to Whisper restores the options
you had before switching in that window. Alternative configurations must use
`language = "en"`, `beam_size = 1`, `vad_filter = false` and a compatible
device/precision (Moonshine requires `device = "cpu"`); incompatible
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

In **Speech model → Test**, **Review misses** opens a compact local example library.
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

**Speech model → Calibration** collects and analyzes speech examples for the saved
model, then offers explicit local Rumble fine-tuning in the same tab.
Collection alone does not update model weights. It offers 12 original, more complex commands each
for Space Quest, Leisure Suit Larry and King's Quest, or all 36 together.
These are practice commands, not quoted scripts or verified walkthrough steps.
Choose the model on **Speech model → Model**, save, then open its **Calibration**
tab. Model settings, quick tests and calibration share compact tabs rather than
separate navigation entries or a calibration popup. Starting explicitly confirms
local recording storage. Test and Calibration suspend gameplay keyboard injection;
leaving either tab cancels pending test work, and leaving Calibration stops its wizard.
Minimizing or hiding settings also pauses the wizard. Restoring settings re-enables
safe testing for the selected Test/Calibration tab, but does not restart recording.
Choose **Resume recordings** to restore saved progress, or **New recordings** for a new baseline.
These are separate controls; starting over confirms replacement of progress,
not deletion of recordings. Calibration does not automatically enlarge the
settings window.

If you already have recordings, choose **Analyze recordings** first.
The guided dashboard audits saved audio and raw transcripts locally,
without loading a model, retranscribing clips, downloading anything, or changing
recordings, progress, corrections or weights. It separates known compound
spacing and repeated-letter spelling artifacts from recognition mismatches,
shows recent successes and exposure/context counts, checks audio indicators,
and reports gaps in coverage. Other raw speech profiles, known prompt deviations,
runtime failures and invalid clips are excluded visibly. Correction on/off flags
do not separate otherwise identical raw profiles. Duplicate audio cannot inflate
patterns; conflicting labels block conclusions.
The dashboard shows one next-step recommendation, compact clip/match/context
counts and a prominent action. Outlined buttons distinguish other actions from
the primary next step, and compact cards keep their controls beside the summary.
**Show details** expands the full evidence; there are no internal analysis or instruction tabs.
**Back to round** retains access to an existing round's continuation and optional
training controls without starting either action.

**Check speaking tempo** explicitly prepares nine diagnostic recordings: three
genuinely new phrases, each read at a natural, faster steady, and varied pace.
The same phrase repeats intentionally to control vocabulary, not to count as new
coverage. Condition order is balanced across the three phrases. Follow the pace
cue above the prompt, speak comfortably and keep pauses brief; the existing
1.5-second end-of-speech behavior is unchanged. Progress, intended pace and
confirmed audio/text survive pause/resume. No baseline restart or weight updates
occur.

Audit again afterward to compare the first verified attempt per phrase/condition,
non-spelling word errors, omissions, ending losses and possible recording cutoffs.
Energy-based active spans and internal pauses are estimates, not measured word
timings or proof of a tempo/pronunciation cause. Old recordings without pace
labels are not retrospectively assigned conditions. Incomplete comparisons and
capture warnings do not justify training; three paired phrases remain a small pilot.

Recommendations can be no further calibration, vocabulary/spelling review,
capture-quality review, a bounded diagnostic round, or an optional Rumble
fine-tuning experiment. Training-data readiness alone does not justify training.
Word-pattern suggestions remain hypotheses, not a pronunciation diagnosis.
The audit reads at most 5,000 saved recordings; capacity/read failures are visible.
It runs off the UI thread and can be canceled with **Pause** or by leaving Calibration.

**Record 6 prompts** (with the recommended count) appears only when recordings would answer an
unresolved question. Ending-loss hypotheses use new-word contrasts such as
`change/changed`, `arrange/arranged` and `polish/polished`, rather than more
variations of one troublesome command. Read naturally, without emphasizing
endings; successful clips are saved too. Starting requires confirmation and
preserves completed scores and recordings. Only an unstarted follow-up queue
may be replaced; attempted rounds and pending corrections must be resumed first.
Diagnostic rounds checkpoint/resume normally, but stop after their proposed
prompts regardless of score. Audit again before collecting more or deciding
about tuning. Changed recordings or settings invalidate an old recommendation.
**Prepare fine-tuning** opens the matching guided evaluation/training
flow; it never starts weight updates automatically.

After each countdown, wait for **RECORDING** above the prompt: that cue appears only after
the microphone starts. Read the prompt and pause for 1.5 seconds. Recording,
stopping, transcription and advancement are automatic; misses pause to
confirm/edit what you actually said or rerecord. Retakes count as extra
attempts, and editing a correction does not rewrite the validation score.
The hotkey is disabled during automatic capture and no game keys are sent.
Each new round captures fresh audio rather than rescoring memorized clips.
The first round is the full chosen baseline. Between rounds, the microphone
stays off while local analysis shows confirmed substitutions, omissions,
insertions, exposure counts, and recent misses. Curated pronunciation families
suggest contrasts, endings, clusters, and word boundaries; these are hypotheses,
not a diagnosis of the sound you produced. Clip-quality warnings remain visible.
The round summary opens automatically between rounds, showing the new-word
count and upcoming targets. **Show details** explains exactly which words differed
and why prompts were selected. Choose **Next prompts** after reviewing it.
**More recordings** prepares an explicit
extension after a completed collection. Countdown and microphone state remain
beside the reading prompt. Raw recognition is shown briefly; **Recording details**
expands the scoring, pattern and capture diagnostics. Correction controls appear
only when a recording needs review.

Later rounds have at most 12 prompts: normally 10-12 genuinely new content-word
probes and at most two troublesome-command retests. One missed command produces
11 new-word prompts and one retest, not repeated variations of that command.
New prompts use varied sentence structures and mix targeted families with broader
vocabulary. For example, a missed `switch` can introduce `shield`, `chain`,
or `chisel`, rather than only repeating `switch` in another sentence. A word
must be absent from earlier prompt vocabulary to count as new. Exhausted local
families are broadened or clearly reported, never relabeled as new words. A
limited inventory produces a shorter round; exhaustion stops collection rather
than padding it with recycled-only practice.
All three games need at most 84 planned prompts in the initial five rounds
(retakes add attempts). No online analysis is used and no expected answer
is passed to the recognizer. The displayed focus explains why a
prompt was chosen. If you confirm that you said something different from the
prompt, that attempt remains a validation miss but is not treated as a model
weakness. Identical prompt text is not reused within a session except for the
explicit matched-phrase tempo comparison.

Progress saves after each result, correction and retake, not just at round end.
With the same saved speech profile, game set and goal selected, **Resume recordings** restores
the prompt queue and scores; **New recordings** explicitly replaces progress. Changing
models, trained Rumble versions, vocabulary hints or correction settings creates a separate session.
An interrupted microphone capture restarts that prompt with fresh audio; a
pending correction resumes in review with its saved clip. Unconfirmed clips are
available through **Listen** before you confirm what you actually said. They are
kept separately and cannot become learned corrections until you confirm them.
Older resumes retain completed scores and pending corrections, but replace
only unattempted prompts in legacy follow-up queues with the new word-pattern
logic. The baseline and already-attempted prompts are preserved. Verified
same-profile recordings whose references match previously shown prompts are
imported for analysis and training; their actual reference/transcript pairs
are used without inventing round tags. Review the refreshed analysis before
continuing. Queues from the earlier six-new-word strategy also refresh only
unattempted prompts. Current queues resume unchanged. Reports/recordings remain
available, but unfinished rounds from versions that did not checkpoint
cannot be reconstructed.

The default goal is **strictly greater than 99% exact normalized commands**
on a fresh round. Calibration treats known compound spellings such as
`bridge keeper`/`bridgekeeper`, `match book`/`matchbook`,
`story teller`/`storyteller` and `foot prints`/`footprints` as equivalent.
It does not ignore all spaces or use fuzzy matching: missing words, changed
endings and substitutions still fail. Benchmark word-error-rate scoring remains
strict and unchanged. A repeated-letter mismatch such as `Laffer`/`Lafer` is
explained as a possible spelling ambiguity, not proof of a pronunciation problem;
the raw transcript is not silently corrected and the miss still counts.
An older pending spacing-only miss is rechecked on resume;
older completed round scores are retained rather than rewritten.
Raw ASR and assisted command scores remain separate. With
36 prompts this requires all 36 to match; a shorter round likewise requires
every attempt to match. Focused practice scores are biased toward selected
weaknesses, not an independent estimate of 99% accuracy in arbitrary gameplay.
They measure recognition, not whether Notepad/DOSBox received every typed key.
The wizard stops at its chosen target,
on cancellation, or after five unsuccessful rounds rather than recording
forever. **More recordings** adds exactly one explicit round, including after
meeting the practice target. Collections are bounded to 100 rounds and a
2 MB checkpoint; capacity errors require a new collection. Repeating recordings
alone does not acoustically retrain a model.

#### Optional local Rumble weight training

Confirmed gameplay corrections can feed real voice adaptation, not just text
replacements. Save what you actually said after flagging a miss; the original
audio and confirmed text stay together locally. The app checks saved Rumble
recordings in the background without loading a model or pausing gameplay.
**Learn my voice automatically** is on by default for Rumble in
**Speech model > Model**. Saving the corrected words is the only required
interaction. When the audit finds enough independent data and evidence
supporting tuning, local fine-tuning is queued automatically. It waits until
DOSBox is closed, the inference worker has unloaded and settings are hidden.
It pauses for gameplay or settings use and can retry later. No new recordings,
training wizard, confirmation, uploads or model downloads are needed.

The app automatically applies only a validated improvement, reports the outcome
in **Activity** and a tray notification, and retains the current model otherwise.
Long notifications are shortened to fit Windows; **Activity** keeps the full result.
Automatic learning notifies when training actually starts or finishes, not merely
when saved recordings are eligible. Previously evaluated, unchanged batches stay
quiet on restart.
Training temporarily uses model memory in an owned subprocess that exits afterward.
This is batched adaptation, not an immediate weight update after every correction.
Unchanged datasets with a completed evaluation are not repeatedly trained,
including after restart. Failed runs can retry the same recordings on a new
launch; no new corrections are required. Progress reads and writes tolerate brief Windows
file-sharing locks, while persistent access failures remain visible.
Disable the checkbox for manual-only training; the equivalent setting is
`[learning] automatic_fine_tuning = false`. Console mode does not start automatic
training. Disable automatic learning and clear **Trained Rumble version** to
roll back to original Rumble.

Open **Speech model > Test > Review misses > Fine-tune from my corrections**
to analyze the saved pairs and view readiness, exclusions and the recommended
next step. When supported, choose **Prepare fine-tuning** to continue with
saved-data evaluation, actual weight updates and optional manual activation.
There is no need to restart a calibration baseline merely to use saved
corrections. If there are too few independent clips, unresolved labels or
capture problems, the audit explains what is missing instead of training anyway.

The **How learning works** tab explains collecting examples, independent
evaluation, fine-tuning and activation.
**Resume recordings** resumes collection, not a training job.
**Prepare fine-tuning** is available between completed Rumble rounds and
opens the remaining stages inside Calibration, not a second window.
This offers real rank-4 LoRA adaptation of audio/decoder attention weights, separate
from hints and exact command corrections. Whisper and Moonshine still support
analysis/practice, but not weight training through this feature.

Training requires at least 20 verified training, eight development and eight
saved evaluation clips, with duplicate audio and related command contexts kept
out of other splits. Entire related groups are withheld even when only some
of their recordings are selected for evaluation. Clips must
be at most 12 seconds. Changed labels, runtime failures, and confirmed prompt
deviations are excluded. Continue collecting if the split is too small. At most
100 training clips are selected for a bounded personal run.

The guided training card shows the current step, train/development/evaluation
counts and the one available primary action. **Show details** reveals readiness,
verified labels and each dataset's role. Preparing manual training reuses saved
audio too; it does not require microphone capture.
When the collection includes tempo examples, eligible pace clips are prioritized
within the 100-clip training cap, while related variants remain in one split.
The saved independent check includes four broad-coverage clips and, when pace
examples exist, two faster and two varied clips plus available labelled natural
speech. Older unlabelled recordings are never relabelled as natural; their raw
scores still count toward overall/broad evaluation. Activity reports the actual
pace counts. A passing candidate must not regress in word-error
rate or exact recognition in any pace condition, in addition to the existing
overall/broad gates. Opening preparation still does not train or activate a model.
Opening this introduction does not record audio or start training.
Evaluation recordings never enter weight updates or checkpoint selection.
These previously reviewed recordings are independent of this training run,
not fresh evidence of general gameplay accuracy.

In manual mode, **Fine-tune & evaluate** explicitly authorizes weight updates
using the selected training clips; the eight saved clips remain evaluation-only.
With automatic learning enabled, no such confirmation is needed. Nothing is uploaded
or downloaded. The app stops gameplay and releases its inference worker before
starting an owned training subprocess. Training uses at most two epochs,
small batches, and development loss to select a checkpoint. It prefers CUDA
with at least 4 GB free GPU memory, otherwise visibly falls back to CPU; it
also requires 3 GB available system memory and 1 GB output space. CPU training
can be slow. GPU/runtime errors are reported, not silently retried on CPU.
Closing, hiding settings, or leaving Calibration cancels the owned work.

Candidate/base/current recognition is compared on identical reserved audio
without hints or learned corrections. Activation requires lower raw WER,
no exact-command regression, and no broader-coverage regression. Failed
candidates do not replace the current model. A passed candidate exposes
**Use improved model**, which still requires activation confirmation and validated settings.
Small personal datasets can overfit; neither successful training nor a focused
test establishes general gameplay accuracy. A new training attempt collects
a fresh final set instead of tuning against old final results.

Runs and their dataset/result manifests live under
`%LOCALAPPDATA%\dosbox-voice\training-runs`; validated adapters live under
`%LOCALAPPDATA%\dosbox-voice\rumble-adapters`. Original cached weights are never
overwritten. **Trained Rumble version** on Model selects a validated local
identifier; leave it blank and save to restore original Rumble, or select a
prior validated identifier. Missing/corrupt/incompatible adapters fail visibly.
Calibration and exact corrections are isolated by adapter identity.
Run verification also checks its original dataset recordings; changing or
deleting those recordings invalidates verification of that trained version.

Source installations explicitly prepare training dependencies with
`python -m pip install -e ".[training]"`. The default portable Rumble bundle
includes the CPU training/adapter runtime, not weights. CUDA training requires
an explicitly installed compatible CUDA Torch runtime; a CPU-only bundle uses
CPU fallback. The native Rumble optimizer/update/reload test and bounded worker
integration can be run with `DOSBOX_VOICE_REAL_TRAINING_TEST=1` and
`DOSBOX_VOICE_REAL_WORKER_TEST=1`, respectively, after local model preparation.
The worker integration uses original, locally synthesized Windows test speech,
not user recordings.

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
pre_record_enabled = false
pre_record_ms = 300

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
character_delay_ms = 30
dry_run = false
spoken_punctuation = true
keep_final_period = false

[phrases]
inventory = "i<ENTER>"
"look around" = "look<ENTER>"
"open parenthesis" = "("
"close parenthesis" = ")"
"question mark" = "?"
"forward slash" = "/"
backslash = "\\\\"
```

Phrase names are matched after case, whitespace, and trailing speech
punctuation normalization. Unmatched speech is typed as free-form dictation.
Newly created configuration files include the seven shortcuts above. Existing
files and explicit saved typing values are not overwritten; omitted typing
fields use the current defaults. An existing empty/custom phrase table stays
empty/custom.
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
  default input is wrong. WASAPI capture initializes Windows COM on each voice
  runtime thread so microphone capture can restart after automatic model unloading.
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
  emulator focused, and increase `character_delay_ms`. Check **Activity** after
  holding and releasing the configured push-to-talk key (default **F1**):
  `Recording...`, `Result:`, `Target allowed: dosbox.exe`, and `Injected:`
  identify how far the attempt progressed. `dosbox.exe` is already allowed by
  default. `Injected:` means Windows accepted the input, not that the emulator
  consumed it. Native input includes hardware scan codes for SDL-based emulators
  such as DOSBox Staging; older builds sent virtual-key-only events that Windows
  could accept while SDL ignored the typing.
- **High memory use:** the selected local speech model remains loaded and warmed
  while voice input is needed. Normal tray recognition runs in a separate worker
  that exits after the DOSBox-absent grace period, unless Test/Calibration or
  **Keep voice input loaded** is active. Rumble on CPU uses float32 weights plus the
  PyTorch/Transformers runtime, so gigabyte-scale RAM use is possible even when
  idle. For a lighter option, select Whisper `tiny.en`, CPU, and `int8` precision;
  save and explicitly prepare that model if needed. This trades recognition
  characteristics for a smaller runtime/model footprint; it is not evidence
  that any particular amount of memory use is leak-free.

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
python -m pip install -e ".[benchmark,training,build]"
python -m PyInstaller --noconfirm --clean dosbox-voice.spec
```

The default portable build includes Whisper, Rumble and Moonshine runtimes, but
no model weights. Missing runtime dependencies fail the build instead of
producing an executable that offers unusable profiles. For an isolated build
environment:

```powershell
python -m venv --system-site-packages .venv-benchmark
.\.venv-benchmark\Scripts\python.exe -m pip install -e ".[benchmark,training,build]"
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

### Reproducible releases

The **Windows release** GitHub Actions workflow builds on Windows Server 2022
with Python **3.12.10 x64**. It installs `requirements-release.lock` with hash
verification, including the official CPU-only Torch wheel, and keeps the normal
`dist\DOSBox Voice` folder build. No UPX or single-file extraction is used:
the native inference engines retain their optimizations without unpacking large
libraries on every startup.

For an equivalent local release build:

Install **Inno Setup 6** (including its `ISCC.exe` compiler) first. The build
helper finds its standard installation folder, or accepts
`-InnoSetup "C:\path\to\ISCC.exe"`.

```powershell
py -3.12 -m venv .venv-benchmark
.\.venv-benchmark\Scripts\python.exe -m pip install --require-hashes -r requirements-release.lock
.\.venv-benchmark\Scripts\python.exe -m pip install --no-deps --no-build-isolation -e .
.\scripts\build-release.ps1
```

The helper stops only verified exact-path instances of the existing portable
executable before rebuilding it, runs tests, creates a ZIP and per-user setup
executable, and runs offline
version/configuration/native-runtime checks on an extracted copy. It does not
access the microphone, initialize the tray, inject keyboard input, or download
model weights during those checks. Native-runtime checks establish packaging,
not real inference accuracy or speed. The ZIP must be smaller than GitHub's
2 GiB per-file limit, as must the setup executable; an oversized build fails instead of silently omitting
runtimes or creating split archives.
Both packages contain the same complete app and runtimes. On its disposable
hosted runner, the workflow also checks installation at the default path,
shortcut targets, reinstall/upgrade, installed offline smoke checks, and
uninstall without deleting AppData settings or recordings.
Installer verification reports each phase and logs a heartbeat every 15 seconds
while waiting for setup or uninstall. It launches executables directly without
Windows ShellExecute to avoid blocking in the shell before entering the timed
wait, and reports the PID as soon as the process starts. Each installer process
has a five-minute timeout, and the lifecycle step has a 25-minute limit. On failure, the
`build-diagnostics` artifact includes Inno Setup installation/uninstallation logs
from `build\installer-test`; the failing process's log tail also appears in the
workflow output.

Run **Actions > Windows release > Run workflow**, select the source branch,
and enter a **Version** without the `v` prefix (for example `0.1.1`). Leave
**Publish release** unchecked for a downloadable `windows-x64` artifact
containing the ZIP, setup executable, `SHA256SUMS.txt` and `build-info.json`. An artifact-only run
can also leave Version blank to use the source version.

To publish directly from that screen, enter a new, unused version and check
**Publish release**. After a successful build, the workflow creates the version
tag on the exact source commit and publishes the release. You do not need to
edit `pyproject.toml` or `dosbox_voice\__init__.py`: both are stamped in the
temporary build checkout before dependency installation and packaging, without
committing generated changes. The executable, package metadata, ZIP filename
and release tag therefore share the supplied version. Source checkouts keep
their development version; the tag identifies the source, while the workflow
applies its release version.

Alternatively, pushing a `v<version>` tag (for example `v0.1.1`) triggers the
same build and stamps its version automatically. Optional `aN`, `bN` and `rcN`
suffixes produce prereleases. The workflow checks uploaded checksums and creates
a draft before publishing; existing tags and releases are never overwritten.
A failed publish may leave a tag or draft for manual inspection; a new manual
publish cannot reuse an existing tag.

Local release files are in `dist\release`. Verify a downloaded ZIP with
`Get-FileHash -Algorithm SHA256` against `SHA256SUMS.txt`. Builds remain unsigned.
Build provenance records dependency versions, the source commit and lock-file
hash. Dependency-lock updates should be resolved and tested on Windows x64
Python 3.12; keep the existing tested Transformers/Torch/Moonshine API pins.
