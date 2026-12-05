<p align="center">
  <img src="docs/assets/banner.png" alt="LocalFlow: push-to-talk dictation that runs on your own GPU" width="800">
</p>

<p align="center">
  <a href="https://github.com/AverWasTaken/localflow/releases/latest"><img src="https://img.shields.io/github/v/release/AverWasTaken/localflow?label=release" alt="Latest release"></a>
  <a href="LICENSE"><img src="https://img.shields.io/github/license/AverWasTaken/localflow" alt="MIT license"></a>
  <img src="https://img.shields.io/badge/platform-Windows%2010%20%7C%2011-0078D6" alt="Windows 10 and 11">
  <img src="https://img.shields.io/badge/GPU-NVIDIA%20CUDA-76B900" alt="NVIDIA CUDA">
  <img src="https://img.shields.io/badge/audio%20and%20text-stay%20on%20your%20PC-2f72e0" alt="Audio and text stay on your PC">
</p>

# LocalFlow

**Local push-to-talk dictation for Windows.** Hold Ctrl+Alt, talk, release: clean, punctuated text appears wherever
your cursor is. Speech is transcribed on your own PC with Voz (Desert Ant Labs' build of NVIDIA Parakeet TDT 0.6B v3,
on the GPU through DirectML or on the CPU), tidied up by a small local LLM running in llama.cpp, and pasted into the
app you are using. Whisper (faster-whisper) is still available as a second speech engine. No cloud, no account, no
subscription.

Inspired by Wispr Flow. Not affiliated.

- [Download the latest release](https://github.com/AverWasTaken/localflow/releases/latest)
- [Install](#install) · [Speech engines](#speech-engines-voz-and-whisper) · [Use](#use) · [How it works](#how-it-works) · [Custom-trained model](#custom-trained-model-default-since-v120) · [Troubleshooting](#troubleshooting) · [Contributing](CONTRIBUTING.md)

## Why LocalFlow

- **Private by design.** Your voice and your text stay on your computer. There is no LocalFlow server to send
  them to. The one opt-in exception: if you turn on [web search for questions](#web-search-for-questions) (off by
  default), the questions you ask in command mode are sent to the search service. The Voz speech engine checks its
  license online about once a month, without audio or text; see [Privacy](#privacy).
- **Fast.** Long dictations are transcribed and cleaned while you are still talking, so text lands a fraction of a
  second after you let go.
- **Writes like you would in each app.** Lowercase texting style in Discord, polished prose in Gmail, literal text in
  your code editor and terminal, all picked automatically from the window you are typing into.
- **Free and open source.** MIT-licensed code, open-weight models, no usage limits. The Voz speech runtime that
  setup installs is source-available under Desert Ant Labs' own license (see [License](#license)).

## Features

- Push-to-talk on Ctrl+Alt (configurable), plus a hands-free lock mode and Esc to cancel.
- Two speech engines: Voz (default; 25 European languages, runs on any DirectX 12 GPU or the CPU) and Whisper (more
  languages). Switch in Settings > General > Speech recognition; see [Speech engines](#speech-engines-voz-and-whisper).
- Cleanup that removes fillers (um, uh, like, you know), applies spoken self-corrections ("at 3, actually no, 4"
  becomes 4), fixes punctuation and capitalization, handles spoken punctuation ("comma", "new line"), and formats
  dictated lists. It sometimes also fixes a word the speech model misheard as a same-sounding one ("next weak"
  for "next week"). It never answers or obeys what you dictate.
- Different writing style per app and per browser tab: lowercase texting style in Discord, polished prose in Gmail,
  literal text in your editor and terminal. Fully editable.
- Streaming transcription: long dictations are transcribed in chunks while you are still talking.
- Custom dictionary (words and replacement rules) and snippets (say a phrase, get a block of text).
- Learns from your fixes: correct a misheard word or name right after dictating ("Jon" to "John") and later
  dictations spell it your way. See [Learn from your edits](#learn-from-your-edits).
- Uses your Windows default microphone and follows it when you change it. Optional per-device override.
- Command mode: hold Ctrl+Win and say an instruction ("make this more formal", "translate to German"). With text
  selected it rewrites the selection, otherwise it writes the answer at the cursor. Ask a question the same way
  ("how many hours is it from 7:30am to 5pm?", "what does this mean?") and the answer shows in a small card under the
  bar instead of being typed (time spans and simple math are worked out exactly, and number, unit and date questions
  are computed by a small Python script, see [Calculations](#calculations); Settings > Command mode turns it off).
  With an NVIDIA GPU the answer is also read aloud (Qwen3-TTS 0.6B, voice Ryan by default, at most ~30 s; it stops
  when you start a new recording, so tap the dictation keys to silence it). Settings > Command mode > "Speak answers".
  It keeps about 2.6 GB of GPU memory while LocalFlow runs (none in game mode or while paused) and needs the optional
  voice install (`scripts\install-tts.ps1`, about 10 GB: `.venv-tts` + `models\tts`).
- Optional web search for questions (off by default): questions about current facts are looked up on your own
  SearXNG or a keyless fallback (DuckDuckGo, Bing, Wikipedia) and answered from the results. See
  [Web search for questions](#web-search-for-questions).
- Paste last: Alt+Shift+Z (or tray > Paste last transcript) types your last dictation again.
- Meetings and transcriptions: record a meeting (your mic plus the computer's audio) or transcribe an audio/video
  file, then get a local AI summary, bullet points and action items, or ask questions about it.
- Switch the cleanup model from the tray or Settings: any `.gguf` file you drop into the `models` folder shows up.
- Game mode: frees the GPU while a configured game runs and reloads the models when it closes.
- Home window with your dictation history and stats, plus a tray icon with pause, mic picker and Settings.
- If the LLM is unavailable or produces something off, a deterministic regex cleaner takes over.

## Custom-trained model (default since v1.2.0)

Since v1.2.0 LocalFlow cleans up text with a model trained specifically for it: **Liquid AI's LFM3-1.7B, fine-tuned
with LoRA** on LocalFlow's cleanup styles and command mode (`LFM3-1.7B-LocalFlow-r1e3-Q6_K.gguf`, about 1.4 GB). It is
the default cleanup model and is downloaded automatically: setup fetches it from this repository's GitHub release,
and if it is missing (setup skipped it, or the download failed) LocalFlow downloads it on its first start, checks its
SHA-256 and loads it. Dictation works meanwhile with the basic regex cleanup, and the tray tooltip shows the progress.
Earlier releases used Qwen3.5-4B; it is still available (install with `-WithQwen`, or drop any `.gguf` into `models`)
and can be picked from the tray or Settings. Existing installs keep the model they had selected.

The shipped file is the Q6_K quantization of the fine-tune (since v1.7.5; v1.2.0 to v1.7.4 shipped the Q8_0 file,
`LFM3-1.7B-LocalFlow-r1e3-Q8_0.gguf`, about 1.8 GB). On the author's benchmark both scored nearly the same (Q6_K
passed 494 of 639 checks, Q8_0 495; 193 of 219 real dictations each), while Q6_K uses about 400 MB less GPU memory and
cleans up about 9% faster. Existing installs with the Q8_0 file keep using it. To switch, pick
**LFM3-1.7B-LocalFlow-r1e3-Q6_K** under **Cleanup model** in the tray menu or Settings: LocalFlow downloads it (about
1.4 GB) while keeping Q8_0 active until the download finishes and its checksum matches, then switches and asks whether
to delete the old file.

The training data is a mix of synthetic examples and a curated set of the author's own dictations. That data is not
published.

On an internal benchmark (test set built by the author, both models quantized to Q8_0, scored as the share of
automated checks passed):

- **Real dictations:** the fine-tuned 1.7B model passed 90% of checks, Qwen3.5-4B 67%. This is the strongest
  evidence, but it is a small sample (61 dictations).
- **Full held-out test** (261 items covering every style plus command mode): 80% vs 60%.
- **Speed:** about 2x faster, roughly 0.3 s vs 0.6 s per cleanup on average, measured on the author's RTX 5060 Ti.
- **Where it is better:** spoken code, short self-corrections ("at 3, no, 4"), leaving dictated questions as
  questions instead of answering them, and long streamed dictations.
- **Where it is still weaker:** command mode (70% vs 82%, mostly code indentation and translations) and a few edge
  cases, such as dictated text that itself contains instructions. A second training round for command mode is in
  progress.

The synthetic test items were written in the same style as the training data, which can flatter the fine-tuned model;
the real-dictation result points the same way. The model's weights are covered by the
[LFM Open License v1.0](https://www.liquid.ai/lfm-license), not by LocalFlow's MIT license.

## Install

1. Download `LocalFlow-Setup-x.y.z.exe` from the [Releases page](https://github.com/AverWasTaken/localflow/releases).
2. Run it. Windows SmartScreen may warn you because the installer isn't code-signed: click **More info**, then
   **Run anyway**.
3. Click through the setup. After copying its files it opens a PowerShell window and downloads everything LocalFlow
   needs: Python, the Python packages, the Voz runtime and llama.cpp (about 1.1 GB), plus the AI cleanup model (about
   1.4 GB) unless you untick it (LocalFlow then downloads it when it first starts). Windows asks for admin permission
   once, to add the startup task.
4. When it's done, LocalFlow starts in the system tray. On its first start it downloads the Voz speech model (about
   385 MB); the loading pill and the tray show "Downloading Voz model (first start only, about 385 MB)...". Once it has
   loaded, hold **Ctrl+Alt** and talk.

It installs into `%LOCALAPPDATA%\Programs\LocalFlow` and adds LocalFlow to the Start Menu. If something fails
halfway (no internet, for example), the window shows the error and the full log is in `install.log` in that folder.
Run the setup again and it continues where it stopped. Running a newer setup over an old one upgrades it.

LocalFlow checks for new releases by itself: about 15 seconds after it starts, then every 4 hours while it runs (a
failed check, for example while offline, is tried again after 30 minutes). When it finds one, Windows shows a
notification, the tray menu entry reads **Update to x.y.z...**, and after your next dictation the pill says "Update
x.y.z available - click to view" for a few seconds (at most once every 4 hours). Click the pill, the notification or the
tray entry, then **Download and install**: it downloads the new setup, closes, installs the update and starts again.
**Skip this version** stops the reminders for that version. You can also check by hand from the tray (**Check for
updates...**) or Settings > About. In `config.json`, `updates.check_interval_hours` (default 4, at least 1) sets how
often it checks, and `updates.check_on_launch: false` turns the automatic checks and the reminders off.

The first launch on a new NVIDIA GPU can take about 30 seconds while CUDA compiles its kernels (cached afterwards).

> [!NOTE]
> The startup task runs LocalFlow with your highest rights at login (as administrator if your Windows account is an
> administrator; a standard account stays standard), so it can type into apps that run as administrator. It runs the
> files in your user folder (`%LOCALAPPDATA%\Programs\LocalFlow`), so anything that can change files in your user
> account could change what runs elevated. If that matters to you, turn off Settings > "Start at login" and start
> LocalFlow from the Start Menu instead.

### Requirements

- Windows 10 or 11, 64-bit.
- An NVIDIA GPU (RTX 20-series or newer) with 8 GB of VRAM or more is recommended for the AI cleanup model, which runs
  on CUDA. The Voz speech engine runs on any DirectX 12 GPU through DirectML (NVIDIA, AMD or Intel) and falls back to
  the CPU. With Whisper, both the speech and cleanup models run on the NVIDIA GPU: measured on one PC (RTX 5060 Ti
  16 GB, each model measured on its own with peaks added up), they use about 4.1 GB at peak on a card with 10 GB or
  more, and about 3.1 GB on a smaller card, where LocalFlow runs Whisper in a memory-saving mode (see
  [GPU memory](#gpu-memory)). Voz's GPU memory use has not been measured. Windows and other programs need GPU memory
  too (2.4 to 2.9 GB on the author's PC with a browser, Discord and more open). No 6 GB or 8 GB card has been tested.
- NVIDIA driver 580 or newer (the bundled llama.cpp build uses CUDA 13). Get it from nvidia.com/drivers.
- About 6 GB of disk once installed (setup checks for more free space, about 9 GB, while it downloads and unpacks):
  roughly 3 GB for the Python environment, 1.4 GB for the cleanup model, 0.4 GB for the Voz
  speech model, 0.5 GB for the Voz runtime (a portable Node.js, about 99 MB, and its packages, about 368 MB), 0.6 GB
  for llama.cpp (4.5 GB more with the optional Qwen3.5-4B model; switching to Whisper adds 1.6 GB for large-v3-turbo
  or 0.5 GB for small.en).
- A microphone and an internet connection during setup and the first start (for the Voz model download). After that,
  dictation runs on your PC; see [Privacy](#privacy) for the few network calls that remain.

No NVIDIA GPU? It still runs on the CPU, slower and without the AI cleanup. See [Running without a GPU](#running-without-a-gpu).

### Advanced: install from source

```powershell
git clone https://github.com/AverWasTaken/localflow
cd localflow
powershell -ExecutionPolicy Bypass -File install.ps1
```

`install.ps1` is the same script the setup program runs. It checks your system, downloads a pinned copy of
[uv](https://docs.astral.sh/uv/) (which fetches Python 3.12 into the `python` folder), creates `.venv`, installs the
dependencies, installs a pinned portable Node.js (v22.23.5, into `node`) and the Voz npm packages (`npm ci` in
`voz`), downloads the llama.cpp CUDA build and the fine-tuned LFM3-1.7B cleanup model (from this repository's GitHub
release), then registers a Task Scheduler task called `LocalFlow` and starts it. It does not download a speech model:
LocalFlow downloads the Voz model into `models\voz` on its first start. Downloads from GitHub and nodejs.org are
checked against pinned SHA-256 hashes. Re-running it repairs a broken install. Flags:
`-SkipModel` (no cleanup model now; LocalFlow downloads it on its first start), `-WithQwen` (also download
Qwen3.5-4B Q8_0 from Hugging Face, about 4.5 GB, as a second cleanup model to pick from the tray),
`-NoTask` (no startup task, no admin prompt), `-NoStart` (don't launch at the end), `-SkipTts` (no voice for
spoken answers; it is only installed with an NVIDIA GPU of 10 GB or more anyway, and a failure there never fails the
setup). Everything is logged to
`install.log`.

There is one `LocalFlow` startup task per computer (the task name is shared by all Windows users). If it already runs
another copy of LocalFlow, the scripts leave it alone and tell you; use `scripts\register-task.ps1 -Force` to point it
at this copy.

The task runs at logon as you, with the highest run level so LocalFlow can type into elevated windows without a UAC
prompt. It restarts itself on failure. Toggle it from Settings > "Start at login". To run it by hand instead:
`.venv\Scripts\pythonw.exe -m localflow`.

To build the setup program yourself: install [Inno Setup 6.7 or newer](https://jrsoftware.org/isinfo.php)
(`winget install -e --id JRSoftware.InnoSetup`), then run `powershell -ExecutionPolicy Bypass -File installer\build.ps1`.
The result is `dist\LocalFlow-Setup-<version>.exe`. Pushing a `v<version>` tag builds it on GitHub Actions and
attaches it to the release (`.github/workflows/release.yml`).

### GPU memory

This section is about Whisper. Voz has no precision setting, and its GPU memory use has not been measured. Game mode
and engine switches unload one engine before the other loads, so both are never in GPU memory together.

LocalFlow picks Whisper's precision from the card's total memory (`stt.compute_type`, default `"auto"`). On
an NVIDIA card with less than 10 GB (under 10,240 MiB as `nvidia-smi` reports it) it runs Whisper as `int8_float16`,
which needs about 1 GB less GPU memory (1.2 GB instead of 2.3 GB loaded). On 5,559 LibriSpeech recordings it was as
accurate as `float16`; on the author's RTX 5060 Ti it transcribed 12 to 20% slower. Cards with 10 GB or more keep
`float16`, and so does a PC where the card's memory cannot be read. Settings > **Speech recognition** shows the mode
in use, and the log has a `speech model compute type` line saying why it was chosen.

Configs from before v1.7.5 have the old default `"float16"` saved; the first launch of v1.7.5 updates it to `"auto"`
once. If you want `float16` on a card under 10 GB, set `stt.compute_type` back to `"float16"` in config.json
afterward, and it will stay there. Setting `"int8_float16"` forces the memory-saving mode on any card.

### Running without a GPU

If `nvidia-smi` is missing the installer says so and carries on. Voz does not need CUDA: it runs on any DirectX 12 GPU
through DirectML, and on the CPU otherwise (about 8x realtime on the benchmark below). With Whisper, LocalFlow notices
there is no CUDA device and loads `small.en` on the CPU (int8) instead of large-v3-turbo. The installer also writes a
config with Voz as the engine and AI cleanup turned off, because the cleanup LLM is too slow on a CPU to be useful; the
regex cleaner handles fillers and punctuation instead. You can switch cleanup on from the tray menu and see how it feels
on your machine. If the llama.cpp server cannot start for any reason, dictation keeps working with the regex cleaner and
the server is retried at most once a minute.

## Speech engines: Voz and Whisper

LocalFlow has two speech engines. Pick one with **Engine** in Settings > General > Speech recognition (`stt.engine`
in config.json).

- **Voz** (default since v1.8.0): Desert Ant Labs' build of NVIDIA Parakeet TDT 0.6B v3. A small Node.js helper
  (`voz\voz_server.mjs`) runs it with the official @desert-ant-labs/voz SDK on onnxruntime-node. It runs on the GPU
  through DirectML (any DirectX 12 GPU) and falls back to the CPU (`stt.voz_ep`: `"auto"` tries DirectML, then
  WebGPU, then the CPU; `"dml"`, `"webgpu"` or `"cpu"` forces one). It supports 25 European languages: Bulgarian,
  Croatian, Czech, Danish, Dutch, English, Estonian, Finnish, French, German, Greek, Hungarian, Italian, Latvian,
  Lithuanian, Maltese, Polish, Portuguese, Romanian, Slovak, Slovenian, Spanish, Swedish, Russian and Ukrainian.
  Settings lists the most common of them; set any other with `stt.language` (its two-letter code) in config.json. The
  model (about 385 MB) is kept in `models\voz` in the install folder.
- **Whisper** (faster-whisper): large-v3-turbo on an NVIDIA GPU, small.en on the CPU (`stt.model` picks another).
  It supports more languages, including `"auto"`, and uses your dictionary words as hints. The models are kept in the
  Hugging Face cache (`%USERPROFILE%\.cache\huggingface\hub`): about 1.6 GB for large-v3-turbo, about 486 MB for
  small.en.

**Switching.** When you pick the other engine, LocalFlow downloads its model and tests it in the background while
dictation keeps using the current engine. Then it saves the new engine in the config, swaps engines, and deletes the old
engine's model only after the new engine works and the config is saved. If the download, the test or the load fails, the
current engine and its model stay as they are. If only saving the config fails, the old model is kept too. The picker is
disabled while a switch runs and shows the progress or the reason it failed. Only LocalFlow's own model folders are
deleted: for Whisper, `models--h2oai--faster-whisper-large-v3-turbo` and `models--Systran--faster-whisper-small.en` in
the Hugging Face cache (never a custom `stt.model` path or another model); for Voz, `models\voz`. Settings does not let
you pick Voz while the language is one Voz does not support.

**Updating from 1.7.x.** A config without an explicit engine starts on Whisper and moves to Voz automatically by the
same rule, if its language is one Voz supports. If the download fails or the PC is offline, LocalFlow stays on Whisper,
keeps the Whisper model, shows "Couldn't download Voz (reason). Still using Whisper. Will try again on next start." and
tries again on the next start. If you had already chosen Whisper or Voz yourself, that choice is kept.

**If Voz fails** while running, LocalFlow falls back to Whisper only if a Whisper model is already on disk. It never
downloads Whisper as a fallback. Otherwise it shows the Voz error and starts Voz again on the next dictation.

### Speech engine benchmark

15 clips, about 4 minutes of audio, on an RTX 5060 Ti. The clips are synthetic Windows text-to-speech voices, not
recordings of people talking, so treat the numbers as a relative comparison.

| Engine | Total time | Speed | Word error rate |
|---|---|---|---|
| Whisper large-v3-turbo (GPU) | 5.1 s | 47x realtime | 5.5% |
| Voz (GPU, DirectML) | 3.3 s | 72x realtime | 2.4% |
| Voz (CPU only) | 29 s | 8x realtime | 2.4% |

Long clips gain the most: a 95 s clip took Voz 0.7 s and Whisper 2.2 s. Short clips took about the same time with
both (50 to 200 ms). To run it yourself, generate clips with `tests\gen_speech.ps1` and `tests\gen_bench_corpus.py`,
then run `scripts\bench_voz.py`. Those scripts make 13 of the 15 clips (the other two, `cmd_ask_hours` and
`cmd_uppercase`, are not generated), so your numbers will differ.

## Use

| Action | Keys |
|---|---|
| Dictate (push-to-talk) | Hold **Ctrl+Alt** (either side), speak, release |
| Hands-free | While holding Ctrl+Alt, tap **Space**, let go and keep talking. The pill shows a lock and "Press Ctrl+Alt to stop". Press Ctrl+Alt again to stop |
| Cancel | **Esc** while recording |
| Command mode | Hold **Ctrl+Win** and say an instruction (rewrites selected text, or writes at the cursor) |
| Paste last transcript | **Alt+Shift+Z** |
| Normal shortcuts | Ctrl+Alt+anything else cancels the recording silently and the key goes through |

The hands-free lock plays the start sound (the speakers are unmuted for it, then muted again) and its pill says
how to stop. If you lock it by accident, turn it off in Settings > General ("Hands-free lock with Space") or set
`"handsfree_key": "none"` in the config file (`"off"` and `""` work too). With the lock off, Space while holding the
keys is ignored: the recording keeps going and no space is typed. `handsfree_key` can also be
`"tab"`, `"enter"` or `"backspace"`; any other name means Space.

Recordings under 0.3 s or silent are dropped. Utterances under 4 words skip the LLM (but still get the style's
deterministic pass). The tray icon (a blue waveform) menu has Open LocalFlow (the Home window with your history),
Settings, Start meeting recording, Transcribe audio file, Paste/Copy last transcript, Pause dictation, an AI cleanup
toggle, Game mode (auto), an **Auto style by app** toggle, a microphone picker, a cleanup model picker, Open log and
Quit.

Snippets (Settings > Snippets): say the trigger phrase, get the expansion. Dictionary (Settings > Dictionary):
replacement rules fix systematic mishearings, and custom words are passed to the cleanup LLM as preferred spellings.
With Whisper, custom words are also fed to it as hotwords. Voz has no vocabulary input, so with Voz a sound-alike pass
uses them instead (see below).

### Custom dictionary with Voz

Before cleanup, LocalFlow compares Voz's text with your custom words (`localflow/vocabfix.py`). A word, or a run of up
to 3 words, whose consonant sound and spelling are close to a dictionary entry is replaced by the entry, so "CavirNets"
becomes "Kubernetes" when Kubernetes is in your dictionary. The replacement rules run first, as before.

- Only entries made of plain letters (a to z) are used, 1 to 3 words with 5 or more letters, so in practice it suits
  English words and names; entries with accents or other scripts are skipped. Fuzzy repair needs an entry of at least
  8 letters, so short words and names are kept when Voz hears them right but are not repaired.
- Text that already matches an entry is never changed.
- It runs on dictations (including streamed ones) and in command mode, not on file and meeting transcriptions.
- A real word that sounds and is spelled close to a long dictionary entry can be replaced. Seen: "cabernets" became
  "Kubernetes" with Kubernetes in the dictionary, and "Stephane" became "Stephanie" with Stephanie in it.

Measured on the 4 benchmark clips that contain "Kubernetes": raw Voz had it right in 2 of 4 (misheard as "CavirNets"
and "KabirNet's"). With the pass it was right in 4 of 4, with both a 1-word and a 15-word dictionary, and no other word
changed on any of the 15 clips. The AI cleanup step alone repaired neither mishearing. With the 15-word dictionary, the
pass made zero replacements over 8.36 million words of English text.

Your words still reach the AI cleanup step as preferred spellings, but only when cleanup runs: it is off by default
on CPU-only installs, and it is skipped for dictations under `cleanup.min_words`, in game mode and while the model
loads.

### Microphone

By default LocalFlow records from your **Windows default recording device**, the one chosen in Sound settings
(Settings > System > Sound > Input). If you change the default, or unplug and replug a mic, LocalFlow switches over
within a few seconds without a restart. A switch never happens in the middle of a dictation; it waits until you
release the hotkey.

To use a specific mic regardless of the Windows default, pick it from the tray menu > Microphone, or in
Settings > General. For a power-user override you can set `mic.match` in `config.json` to a case-insensitive
substring of the device name (for example `"usb"`); it is used whenever a matching device is present and LocalFlow
falls back to the Windows default when it is not. `mic.device` (an exact name, set by the pickers) wins over
`mic.match`. If a configured mic is unplugged, LocalFlow falls back to the default and switches back when the mic
returns.

## Learn from your edits

After a dictation is pasted, LocalFlow reads that text box once a second for 20 seconds. If you fix a word or a short
phrase of what it just typed, and the new spelling looks or sounds like the old one ("Jon" to "John", "pie torch" to
"PyTorch", "iphone" to "iPhone"), it remembers the fix. One fix is enough. On later dictations the most used fixes (up
to 20) are shown to the cleanup model as a short list, and with Whisper the corrected words are added to its hotwords
(the Voz dictionary pass uses only your dictionary's custom words).

It learns only once you stop editing (the box reads the same twice in a row) or send the message right after the fix,
and only from the words it just typed. It does not learn:

- other changes: a different word, numbers, grammar (is/are, their/there, plurals, move/moved), very common words, or
  a rewrite of more than a few words;
- text you type after the dictation, or words you select and dictate over;
- anything after you switch to another window or text box, or start the next dictation.

It never reads password fields, single-line boxes (search, address bar), private browser windows, or the apps in
`autocomplete.exclude_apps` and `learning.exclude_apps`. Changing a learned word back later ("John" to "Jon") forgets
that fix.

Settings > Dictionary > **Learn from your edits** lists what it learned, with **Remove selected** and **Clear all**.
Its switch turns the feature off: LocalFlow then stops reading and stops using the list (the list is kept). Config
keys: `learning.enabled`, `learning.watch_s` (20), `learning.max_prompt` (20), `learning.max_read_ms` (250: a slower
read of the text box ends the watch, so a slow app is never held up) and `learning.exclude_apps`. The fixes are stored
in `learning.corrections` in config.json.

## Styles and profiles

LocalFlow looks at the window you are dictating **into** (captured the moment you start holding the hotkey, not when
you let go) and picks a writing style from the process exe name and window title. Browsers put the active tab's
title in the window title (`Inbox (3) - you@gmail.com - Gmail - Google Chrome`,
`Discord | #general | Server - Google Chrome`), so tabs are matched by title regex. The detected style is shown in the
overlay while recording (`casual · Discord`), written to the log
(`recording started: app=chrome.exe style=professional (rule: Gmail) ...`) and stored in the history. Tray >
**Auto style by app** turns the whole thing off (everything is then `neutral`).

| Style | What you get | Used for (default rules) |
|---|---|---|
| `casual` | all lowercase, no final period, minimal punctuation, slang abbreviations for phrases you actually said (idk, nvm, tbh, rn, omw, ngl, imo, btw, omg, brb, idc, ttyl, lmk, fr), apostrophes dropped in unambiguous contractions (dont, cant, im, thats, lets) | Discord (app + web), WhatsApp, Telegram, Messenger, Signal, Instagram / X DMs tabs, Google Messages / iMessage-style web apps, Snapchat web, Reddit chat, Element, Guilded, Skype |
| `professional` | proper capitalization and punctuation, full sentences, grammar fixed, no slang, contractions left as you said them; never adds a greeting, sign-off, name or fact you did not say | Google Docs tab, Word, LinkedIn tabs |
| `email` | `professional` plus email layout: a spoken greeting on its own line, then the body, then a spoken closing (thanks / have a good day) on its own line; short replies stay one line; never adds a greeting or sign-off you did not say. The whole dictation is cleaned in one pass (`whole_cleanup`), so the greeting and closing are handled together | Gmail tab, Outlook (`outlook.exe`, `olk.exe`, Outlook / Office web tabs), Proton / Yahoo mail tabs, Thunderbird |
| `code` | literal wording, first letter not capitalized, no final period on a single sentence | VS Code, Cursor, Windsurf, JetBrains IDEs, Visual Studio, Sublime, Notepad++, Windows Terminal, PowerShell/pwsh, cmd, conhost, Alacritty, WezTerm, mintty |
| `neutral` | normal cleanup (default fallback) | everything else, **Slack and Teams** (work chat) |

Slack and Teams are `neutral` on purpose. To text-chat there, change their rules' `"style"` to `"casual"` (Settings >
Styles, or edit `profiles` in `config.json`).

### Profile rules (`profiles` in config.json)

An ordered list, **first match wins**:

```json
"profiles": [
  {"name": "Discord",       "process": ["discord.exe"], "style": "casual"},
  {"name": "Discord (web)", "process": ["@browsers"], "title": "^\\W*(?:\\(\\d+\\)\\s*)?discord\\s*[|-]", "style": "casual"},
  {"name": "Gmail",         "process": ["@browsers"], "title": "(?:^|[-|]\\s*)Gmail(?:\\s*[-|]|$)", "style": "email"}
]
```

- `process`: exe file names, case-insensitive (`"@browsers"` expands the `process_groups.browsers` list: chrome, msedge,
  firefox, brave, opera, vivaldi, arc, zen, ...). `title`: a regex, case-insensitive, searched anywhere in the window
  title. When both are given **both** must match; at least one is required. A bad regex is ignored (and logged).
- **Add an app**: dictate once in it and read the log line `recording started: app=<exe> ...` (or look at
  Task Manager > Details; the window title is logged only with **Include dictated text in log** on), then add `{"name": "My app", "process": ["myapp.exe"], "style": "casual"}` near the top of
  the list. For a website, restrict by title: `{"name": "Notion", "process": ["@browsers"], "title": "\\bNotion\\b",
  "style": "professional"}`. config.json reloads live (every 2 s). **Settings > Styles** edits the same list, has a
  live "which style would this window get?" tester, and an **Add rule for last used app** button that puts a rule for
  the window you last dictated into at the top of the list.
- The old `apps.code` / `apps.chat` lists are still honoured for apps you added to them yourself.

### Styles (`styles` in config.json)

A style is a name plus LLM instructions and deterministic post-processing flags; add your own and point a rule at it:

```json
"styles": {
  "shouty": {
    "description": "ALL CAPS notes",
    "prompt": "Write everything in capital letters. Never add words that were not said.",
    "lowercase": false, "capitalize": true, "strip_trailing_period": false, "abbreviations": false,
    "examples": [["meet at four", "MEET AT 4"]]
  }
}
```

`prompt` goes to the LLM together with the style's few-shot `examples` (spoken -> written); built-in styles have
examples built in (`casual` example: "I don't know, never mind, let's just do it tomorrow." -> "idk nvm lets just do
it tomorrow"). Flags applied in code after the LLM (and also when the LLM is off or skipped for utterances under
`cleanup.min_words`): `lowercase`, `strip_trailing_period` (`true` = always, `"single"` = only a one-sentence text),
`abbreviations` (phrase -> short form using the top-level `abbreviations` map, word-boundary safe, edit it freely),
`drop_apostrophes`, `word_map` (`{"u": "you"}` whole-word fixes for words the model shortens on its own),
`paragraphs` (streamed long dictations only: a pause of `streaming.paragraph_pause_ms` after 3+ sentences starts a
new paragraph), `capitalize` (regex fallback only). The LLM drift guard understands abbreviations (idk is
compared as "I don't know") and rejects invented greetings/sign-offs, chat-style replies and answers.

## Streaming transcription (long dictations)

While you are still talking, a background worker watches the audio with the Silero VAD that ships with faster-whisper
(CPU, ~0.3 ms per 100 ms of audio). When there is a natural pause (`pause_ms`, default 500 ms) after at least
`min_segment_s` (4 s) of speech, that segment is transcribed by the speech engine immediately. It never cuts mid-word:
it only cuts in silence, and if you talk for `max_segment_s` (22 s) without a pause it cuts at the quietest point of the
last 2.5 s. With Whisper, each segment gets the tail of the previous text as Whisper's `initial_prompt` (plus your
dictionary words); Voz has no prompt input, and the [Voz dictionary pass](#custom-dictionary-with-voz) runs on each
segment instead. On release only the audio after the last cut is transcribed.

Cleanup is incremental too (`incremental_cleanup`): finished sentences are cleaned by the LLM in the background with
the previous cleaned text as read-only context; at release only the last piece is cleaned. A segment that starts with
a self-correction ("actually no, make it 4", "sorry, I mean ...") is merged into the previous piece and that piece is
re-cleaned together, so corrections across a pause still work. A segment that ends mid-sentence (no `.?!`) is held
and cleaned together with the next one. Recordings shorter than `min_record_s` (7 s) never stream, so the common short
dictation takes a single pass. If anything goes wrong the whole recording is simply processed as one pass.

Settings: `streaming.enabled`, `min_segment_s`, `min_record_s`, `pause_ms`, `max_segment_s`, `prompt_chars`,
`incremental_cleanup`, `context_chars`, `paragraph_pause_ms`. Settings > General > "Transcribe while talking" is the
on/off switch.

### Streaming benchmark

Measured on an RTX 5060 Ti with Whisper large-v3-turbo + Qwen3.5-4B, before Voz became the default. The audio is
synthetic: Windows SAPI speech with
0.45-1.1 s pauses, fed in real time. These are not recordings of a human talking, so treat them as relative numbers.

Release-to-text in ms (STT + cleanup, no paste), median of 2 runs (90 s clip: 2 runs single / stream_full, 1 run
stream_stt):

| clip | single pass | streaming STT only | streaming STT + incremental cleanup | WER vs script (single -> streaming) |
|---|---|---|---|---|
| 5 s | 410 | 361 | 386 (same single pass, nothing cut) | 0.000 -> 0.000 |
| 20 s | 940 | 822 | **459** | 0.000 -> 0.000 |
| 31 s with 3 spoken corrections across pauses | 1290 | 910 | **52** | 0.049 -> 0.066 (one Whisper name misspelling; all 3 corrections applied) |
| 48 s | 2308 | 1944 | **350** | 0.079 -> 0.024 |
| 95 s | 5214 | 3705 | **346** | 0.038 -> 0.020 |

STT after release drops from 136 / 239 / 464 / 682 / 1614 ms to about 50-100 ms (only the tail). The LLM pass is the
bigger cost for long text (790 / 1611 / 3593 ms of cleanup for 20 / 48 / 95 s single-pass), which is why streaming
without incremental cleanup barely helps and cleanup is done in the background too. Streaming is also more accurate on
anything over about 30 s, because Whisper's long-form decoding drops or garbles words at its 30 s window edges. Worst
case (continuous speech with no pause at all, 38 s): forced lowest-energy cut, 2156 -> 1277 ms, WER 0.134 -> 0.008.
Reproduce with `tests\gen_bench_corpus.py` then `tests\bench_streaming.py`.

## Game mode (free the GPU while gaming)

When a process listed in `game_mode.processes` is running (default `VALORANT-Win64-Shipping.exe`), LocalFlow unloads
the speech model, stops the cleanup llama-server and the spoken-answers voice so the VRAM goes back to the game. About 10 s after the game
exits (`exit_grace_s`) both are reloaded, and an overlay toast says so. If the GPU is slow to free up, the reload
retries (5, 10, 20, 40 s) before the usual fallback (Whisper: the CPU model; Voz: Whisper, only if it is on disk).
Only process names are read; nothing else about other processes is inspected.

While a game runs, `while_active` decides what dictation does: `"off"` (default) ignores the hotkey (error beep, no
overlay), `"cpu"` keeps dictating on the CPU with regex cleanup instead of the LLM: with Voz it runs Voz on the CPU
(no Whisper download), with Whisper the `small.en` model (4 threads; downloaded the first time if it is missing).
Tray: "Game mode (auto)" toggles `game_mode.enabled`; Settings > General > "Game mode" edits all of it. The tray icon
turns teal while game mode is on. Config: `enabled`, `processes`, `poll_s` (3), `exit_grace_s` (10), `while_active`.
Changing `stt.*` settings during a game is applied when the game closes.

## Calculations

In command mode, a question about numbers, units, dates or statistics ("what's a 20% tip on 63.50?", "how many
minutes is 3.5 hours?", "what's the average of 12, 15, 19 and 22?") is worked out by a short Python script that the
local AI writes. LocalFlow runs the script in a locked-down Python (math, date and statistics modules only, no file
or network access, 5 s limit, 256 MB memory) and shows the printed result. Plain arithmetic and time spans ("how many
hours is it from 7:30am to 5pm?") are computed exactly without the AI, and so are unit conversions: length, weight,
volume, temperature, speed, area and time.

While it works, the pill shows "Writing code…", then "Running code…" if the script takes more than 0.3 s, and
"Fixing code…" if the first script failed and the AI writes a fixed one. The pill above the card says
"Answer · Calculated" for a computed result, or "Answer · Not calculated" when the AI decided it was not a
calculation and answered from its own knowledge (check those numbers yourself). If both scripts fail, nothing is
guessed: you get "Couldn't answer: calculation failed".

- Questions that need live data (exchange rates, stock prices, the time in another city) are not calculated; with
  [web search](#web-search-for-questions) on they are looked up instead. A computed answer never searches.
- Currency conversions ("15 USD to IDR", "what is fifteen dollars in IDR") always get the card, even without a question
  word, and are never answered from the AI's memory: with web search on they are always searched, and if the search
  finds nothing you get "Couldn't answer: web search found no exchange rate". With web search off you get
  "Couldn't answer: currency conversion needs web search".
- A question asked with text selected never runs code.
- Feet and inches work in every form the speech model writes them: 9'3", 9'3', 9 foot 3, 9 ft 3 in, "nine three in
  inches". A conversion needs no "what is": "9 foot 3 in inches" gets the card too. When the words left room for doubt,
  the card says how they were read: "111 inches (9 ft 3 in)". If only half of a conversion came through ("9 foot 3
  inches"), the pill shows what was heard and asks you to say it again.
- A command that says "convert" ("convert 10 km to miles") types the computed result at the cursor and also shows it
  in the card ("Typed · Calculated"). If the AI decided it was not a calculation and typed an answer from its own knowledge, the pill
  says "Typed · Not calculated". A calculation asked without a question word ("if I split 147 dollars four ways,
  how much does each person pay") still gets the card.
- An answer or error stays on the pill while the mouse is over it, and for 3 seconds after the mouse leaves.
- A command ends with something on screen (the pill, unless you turned it off). If no text box is focused, its result is
  shown in the card and copied to the clipboard. An answer that finishes while you are already recording again is shown
  after that recording; if that takes over 5 minutes the pill says "Answer saved to history". Game mode shows nothing
  over the game.
- History entries are marked `[python]` for a script result, `[local calc]` for an exact local answer and
  `[no calc]` when the calculator was tried but the AI answered from memory.
- Config keys in `command_mode`: `run_python` (true), `python_timeout_s` (5.0), `calc_max_tokens` (400).
  `scripts\calc_eval.py` checks a set of test questions against the running local model.

## Web search for questions

Off by default. Turn it on in Settings > General > Command mode > **Search the web for questions** (or
`"web_search": true` in the `command_mode` section of config.json). Then a command-mode question that needs current
facts ("who won the game last night?", "what's the weather in Paris tomorrow?") is looked up first and the local AI
answers from the results. The pill says "Searching the web…" and then "Reading results…" while it works. For a
searched answer the pill above the card names the sites it came from ("Answer · wikipedia.org, nfl.com"), and the
history entry is marked `[answer, web: <provider>]` with those sites.

- **What is sent.** The search query (the question as you said it, and a short search wording the local AI writes
  from it) goes to the search service, and the top result pages (`search_pages`, default 2) are downloaded to read
  them. Nothing else: no audio, no dictations, no selected text, no history, not the app you are in. Questions about
  selected text ("what does this mean?") never search, and pages are only read from public addresses, never from
  localhost or your local network.
- **When it searches.** The local AI decides per question. Start with "search", "look up" or "google" to force a
  search ("look up the population of Canada"), or with "no web" to answer from the AI's own knowledge. Time spans,
  simple maths and calculations are still worked out locally without a search. Currency conversions are always
  searched.
- **Your own SearXNG.** Put your instance's address in **SearXNG address** (`command_mode.searxng_url`), for example
  `http://127.0.0.1:8888` or a machine on your network. It is tried first, and its direct answers and infoboxes are used
  before the result list. Typing an address turns automatic Tailscale discovery off. The JSON format must be enabled in
  its `settings.yml` (`search: formats: [html, json]`).
- **Automatic Tailscale server.** When web search is on, **SearXNG address** is blank and **Find SearXNG on Tailscale**
  (`command_mode.searxng_discover`, on by default) is on, LocalFlow looks in the background for a machine on your own
  Tailscale network named `hp`, `searxng` or `search` (`searxng_discover_hosts`) running SearXNG on port 8888
  (`searxng_discover_port`) with JSON output enabled. It asks the local Tailscale client (`tailscale status --json`) for
  online machines (if the client is installed but its answer can't be read, it looks the names up through MagicDNS
  instead; without Tailscale installed it does nothing), accepts only Tailscale addresses routed through Tailscale, and
  checks SearXNG's `/config` page directly (no proxy, no redirects). Settings shows the server's name when found. The address is kept in memory only, never written to `config.json`, so leaving your tailnet returns to the
  public fallbacks by itself. It checks again every 10 minutes and soon after a search fails, and a question never waits
  for discovery. When a found server is used, your question text goes to it (its operator can see your searches, just
  like with a typed address) and the history entry is marked `[answer, web: searxng '<name>' on Tailscale]`. Turn
  discovery off with **Find SearXNG on Tailscale** in Settings, `"searxng_discover": false` in `config.json`, or by
  typing your own **SearXNG address**. Discovery never runs while web search is off.
- **Keyless fallback.** Without SearXNG, or when it does not answer, LocalFlow tries DuckDuckGo, then Bing, then
  Wikipedia, with no account or API key. Weather questions use wttr.in. An unreachable SearXNG server (typed or found)
  times out after 1.5 s and is skipped for 5 minutes (30 minutes after HTTP 403, when JSON output is turned off), so the
  fallbacks still run.
- **When the search fails** (no connection, a timeout, nothing on topic), the question is answered from the AI's own
  knowledge as before. The whole question stays within `command_mode.timeout_s`: the search gives up after
  `search_timeout_s` (6 s) and slow pages are skipped (the answer then uses the search snippets).
- Config keys in `command_mode`: `web_search` (false), `searxng_url` ("", automatic), `searxng_discover` (true),
  `searxng_discover_hosts` (`["hp", "searxng", "search"]`), `searxng_discover_port` (8888), `search_pages` (2),
  `search_page_chars` (1500, text kept per page), `search_timeout_s` (6.0).

## Configuration and data

Everything lives in `%APPDATA%\LocalFlow\`:

- `config.json`: created with defaults on first run. Edits are picked up live (polled every 2 s) and the Settings
  window writes to it.
- `history.db` (SQLite), `localflow.log` (rotating), `llama-server.log`, `crash.log`, `sounds/`.
- `voz-license.json`: the Voz install ID and license (see [Privacy](#privacy)).

Key settings: `hotkey` ("ctrl+alt"; any of ctrl/alt/shift/win), `handsfree_key` ("space"; "none" turns the
hands-free lock off), `mic.match` and `mic.device` (see
[Microphone](#microphone)), `audio.keep_open` (always-open stream + 400 ms pre-roll), `audio.mute_output_while_dictating` (default on: mutes
the default speakers while you hold the keys and unmutes them on release; devices already muted are left alone; an
`output_mute.json` marker in this folder makes the next start unmute them after a crash),
`stt.engine` ("voz" or "whisper", see [Speech engines](#speech-engines-voz-and-whisper)), `stt.voz_ep` ("auto"),
`stt.language`, `stt.model/device` (Whisper),
`stt.compute_type` (Whisper; default "auto", see [GPU memory](#gpu-memory)),
`cleanup.enabled/min_words`, `cleanup.keep_words` (default true: puts back words the cleanup model swapped on its
own in `neutral`, `casual` and `code` styles), `cleanup.keep_words_sound_alike` (default true: keeps swaps that sound
the same as what was said; set to false to put them back too), `command_mode.web_search/searxng_url` (see
[Web search for questions](#web-search-for-questions)), `insert.mode` ("paste" or "type"), `insert.restore_clipboard`, `ui.sounds/overlay`,
`auto_style`, `profiles`, `process_groups`, `styles`, `abbreviations`, `streaming.*`, `dictionary`, `snippets`,
`learning.*` (see [Learn from your edits](#learn-from-your-edits)), `history.enabled`, `log.include_text` (see [Privacy](#privacy)), `updates.check_on_launch/check_interval_hours` (see [Install](#install)). The first start after an upgrade writes new sections into your config.json so they are easy to
edit; your own values are kept.

## How it works

```mermaid
flowchart LR
    A["Hold Ctrl+Alt<br/>mic audio, kept in memory"] --> B["Voz (or Whisper)<br/>speech to text on your PC"]
    B --> C["Local LLM cleanup<br/>llama.cpp on 127.0.0.1"]
    C --> D["Style pass + guards<br/>per-app style rules"]
    D --> E["Paste at your cursor"]
    C -. "LLM off or output rejected" .-> F["Regex cleaner"]
    F --> E
```

1. A low-level keyboard hook notices Ctrl+Alt and starts recording from your microphone. The window you are typing
   into is noted at that moment, which picks the writing style.
2. The speech engine turns speech into raw text: Voz (Parakeet TDT 0.6B v3 in a Node.js helper, on the GPU through
   DirectML or on the CPU) by default, or faster-whisper. Long dictations are transcribed in chunks while you talk.
   With Voz, close sound-alikes of your dictionary words are repaired at this point.
3. A small LLM served by llama.cpp on `127.0.0.1` removes fillers, applies corrections and punctuation, and formats
   the text in the chosen style. Guards reject output that drifts from what you said (answers, invented greetings),
   and a regex cleaner takes over when the LLM is off or its output is rejected. In styles that keep your wording
   (`neutral`, `casual`, `code`), a word guard also puts back words the model swapped on its own, unless the new
   words sound the same as what was said.
4. The text is pasted through the clipboard (your previous clipboard is restored) or typed key by key.

## Privacy

Speech recognition and the AI run on your machine. Dictation audio is captured into memory, transcribed locally, and
discarded; it is not written to disk. Meeting recordings and transcripts, which you start yourself, are saved locally in
`%APPDATA%\LocalFlow` (`recordings\` and `transcripts.db`). The cleanup LLM is a llama.cpp server bound to `127.0.0.1:8765`, started and stopped by LocalFlow. There is
no telemetry and no LocalFlow account. Audio and text never leave your PC. Network traffic is limited to:

- **The update check**, which only asks GitHub for the latest release (and downloads the new setup program when you
  choose to update).
- **The Voz license check.** With Voz, the Desert Ant Labs SDK checks its license with `events.desertant.com` when the
  model loads, about once a month. It sends an install ID, an app ID (`LocalFlow`), the
  model and SDK versions and the platform. It never sends audio or text. The install ID and license are kept in
  `%APPDATA%\LocalFlow\voz-license.json`. Release builds include a Desert Ant API key from the publisher's account,
  added when the setup program is built; you don't need an account. With Whisper there is no license check.
- **One-time model and program downloads:** llama.cpp and the LocalFlow cleanup model from GitHub; Node.js from
  nodejs.org and the Voz packages from the npm registry (at install time); the Voz speech model, the Whisper speech
  models, the optional Qwen3.5-4B model (`-WithQwen`) and the optional voice for spoken answers from Hugging Face
  (`huggingface.co`). Setup also fetches uv, Python and the Python packages.

The downloads happen at install time; on the first start (the Voz model, and the cleanup model if setup skipped it);
when you turn AI cleanup on while its model is missing; when you pick a cleanup model or speech engine that is not
downloaded yet; when an update moves a Whisper install to Voz (see
[Speech engines](#speech-engines-voz-and-whisper)); and, with Whisper as the engine, the first time LocalFlow needs its
CPU model (`small.en`): when the GPU fails, or in game mode set to keep dictation on the CPU. A fallback from Voz to
Whisper never downloads anything. An install with the older Q8_0 cleanup model keeps it until you choose the Q6_K
file. If you turn on
[web search for questions](#web-search-for-questions) (off by
default), the questions you ask in command mode are also sent to the search service (your own SearXNG, or
DuckDuckGo, Bing, Wikipedia and wttr.in) and the top result pages are downloaded; your dictations are never sent.
While web search is on and no **SearXNG address** is set, Tailscale discovery (on by default, optional) asks the local
Tailscale client for machine names and contacts only machines on your own tailnet to check for SearXNG; when a private
server is used, your question text goes to it and its operator can see your searches. Turn discovery off with **Find
SearXNG on Tailscale** in Settings (`command_mode.searxng_discover`).

[Learn from your edits](#learn-from-your-edits) (on by default) reads the text box you dictated into for 20 seconds
after each dictation, on your machine. It keeps only the learned word pairs (`learning.corrections` in config.json);
the text it reads is never stored or logged. Turn it off in Settings > Dictionary.

Transcripts are kept in a local SQLite history (`%APPDATA%\LocalFlow\history.db`, last 5000 entries) so you can see
and copy past dictations. Turn it off with `"history": {"enabled": false}` or clear it with **Clear all** in the Home window's history list.

By default, `%APPDATA%\LocalFlow\localflow.log` records only character counts, timings, the style, app process names
(like `notepad.exe`), and outcomes (inserted or discarded and why); it does not record dictated text, window titles,
command instructions, answers, web search queries, learned word pairs, or transcript file names. Other log files
(`crash.log`, `llama-server.log`, `tts-server.log` in the same folder, and `install.log` in the install folder) carry
no dictated text at default settings (adding `--verbose` to `cleanup.model_args` makes llama-server log its requests,
dictated text included). Turn on **Include dictated text in log** in Settings > General (`log.include_text`, off by default)
only when debugging a problem, and turn it off afterwards. Use **Clear log** in the same section to empty
`localflow.log` and delete its rotated copies (`localflow.log.1` to `.3`) if an older version wrote text to the log
(old lines also roll over after about 4 MB of new log output).

Pasting goes through the clipboard; the previous clipboard contents are restored afterwards
(`insert.restore_clipboard`).

## Troubleshooting

The log is at `%APPDATA%\LocalFlow\localflow.log` (tray > Open log). By default it omits dictated text, window
titles, and commands; if a bug needs them, turn on **Include dictated text in log** in Settings > General, reproduce
the problem, and turn it off afterwards.

- **Nothing happens on Ctrl+Alt**: check the tray icon is present and not paused, then open the log:
  "keyboard hook installed=True" must appear. Some anti-cheat games block low-level hooks.
- **Doesn't paste into an admin window**: LocalFlow must run elevated. Start it via the scheduled task, not a normal
  shell.
- **First start on a new GPU/driver takes ~30 s**: CUDA compiles its kernels once and caches them
  (`CUDA_CACHE_MAXSIZE` is raised to 4 GB so the cache isn't evicted).
- **Speech-to-text is slow with Whisper (~400 ms+)**: ctranslate2 picked up an old system CUDA 12.x cuBLAS. LocalFlow
  preloads the pip `nvidia-cublas-cu12` 12.9 by path; check the log line "preloaded ...nvidia\cublas".
- **"GPU unavailable - using CPU"**: LocalFlow fell back to small.en int8 on the CPU (Whisper). Check the log for the
  CUDA error, and that your NVIDIA driver is current.
- **"Speech engine unavailable: ..."** or Settings > General > Speech recognition says "Voz is not running": the Voz
  helper failed to start, and no Whisper model is on disk to fall back to. LocalFlow starts Voz again on the next
  dictation. On the first start this is usually the Voz model download (it needs `huggingface.co`); the log has the
  reason. The same card shows whether Voz runs on the GPU (DirectML) or the CPU; set `stt.voz_ep` to `"cpu"` if
  DirectML misbehaves on your GPU.
- **An engine switch failed**: Settings > General > Speech recognition shows the reason, and LocalFlow keeps using the
  current engine and its model (if only saving the config failed, the new engine runs and the old model is kept; see
  [Speech engines](#speech-engines-voz-and-whisper)). Pick the engine again to retry. After an update from 1.7.x the
  move to Voz is retried on each start.
- **Wrong microphone**: the log prints the chosen device at startup (`microphone: ...`). Change your default in Windows
  Sound settings, use tray > Microphone, or set `mic.match`.
- **Cleanup seems off**: tray > AI cleanup toggles it; `llama-server.log` shows server problems. Port 8765 must be free
  (change `cleanup.port` if not). If the CUDA 13 build won't load on an older driver, update the driver.
- **The recording pill stays up after you let go**: if it shows a lock, the hands-free lock was turned on (Space while
  holding the keys); press the keys again to stop, or turn the lock off (see [Use](#use)). Every recording writes
  one line when it ends, for example `recording 12 ended (key release): mode=dictate held=3.42s locked=no` (how it
  ended, seconds from key-down to stop, whether it was locked; never the dictated text). Please add those lines to
  a bug report.
- **Alt menu pops up after dictating** (Alt-only hotkeys): LocalFlow injects VK 0xE8 before the Alt key-up to prevent
  it.
- **Wrong style in an app**: dictate once and read `recording started: app=... style=...` in the log, then fix or add a
  rule (Settings > Styles). Tray > Auto style by app turns styles off.
- **Streaming misbehaves**: set `"streaming": {"enabled": false}` to go back to the single pass; the log has `stream:`
  lines for every cut.
- **Tailscale search server isn't found or used**: Settings > General > Command mode shows which search server is in
  use. Check that **Search the web for questions** and **Find SearXNG on Tailscale** are on, **SearXNG address** is
  blank, and Tailscale is connected. The machine's Tailscale name (its MagicDNS name, the first part of
  `name.your-tailnet.ts.net`) must be in `command_mode.searxng_discover_hosts` (defaults: `hp`, `searxng`, `search`),
  SearXNG must listen on `command_mode.searxng_discover_port` (default `8888`) with `json` under `search.formats` in
  its `settings.yml`, and your tailnet's access rules must allow that port.

Still stuck? [Open an issue](https://github.com/AverWasTaken/localflow/issues/new/choose) with the relevant part of
the log.

## Uninstall

Installed with the setup program: Windows Settings > Apps > Installed apps > LocalFlow > Uninstall (or Start Menu >
LocalFlow > Uninstall LocalFlow). It stops LocalFlow, removes its startup task and deletes the program, Python,
llama.cpp, the Voz runtime (`node` and `voz`), the cleanup model and the Voz speech model (`models\voz`). It then asks
whether to also delete your settings, history, meeting transcripts and recordings (`%APPDATA%\LocalFlow`, which also
holds the Voz license file) and the downloaded Whisper speech models in the Hugging Face cache.

Installed from source:

```powershell
powershell -ExecutionPolicy Bypass -File uninstall.ps1          # stop this copy and remove its startup task
powershell -ExecutionPolicy Bypass -File uninstall.ps1 -Purge   # also delete .venv, models, bin, python, node, voz\node_modules and %APPDATA%\LocalFlow
```

Then delete the folder. Both only touch the copy they belong to; another LocalFlow copy and its task are left alone.

## Project layout

```
localflow/           package: hotkey.py (WH_KEYBOARD_LL hook), audio.py (+ devwatch.py: default mic lookup),
                     stt.py (speech engines), voz.py (Voz sidecar client), engines.py (engine switching),
                     vocabfix.py (Voz dictionary pass),
                     cleanup.py (llama-server manager + guards), styles.py (profile rules, style definitions,
                     deterministic style pass), streaming.py (VAD-driven chunked transcription + incremental
                     cleanup), textproc.py, inserter.py (clipboard/SendInput), pipeline.py, overlay.py,
                     settings_ui.py, history_ui.py, app.py (tray + wiring), autostart.py, config.py,
                     winutil.py (foreground window / process detection),
                     gamemode.py (game process watcher), gate.py (live dictation beats background GPU work),
                     home_ui.py (stats + history), history.py (SQLite history), theme.py + palette.py (UI theme),
                     recorder.py (meeting recorder), jobs.py (background transcription jobs),
                     transcripts.py + transcripts_ui.py (transcript store and page), assistant.py (AI notes),
                     learn.py (learns misheard-word fixes from the user's edits after a dictation)
bin/llama/           llama.cpp b12211 CUDA 13.5 build (llama-server.exe), downloaded by install.ps1
bin/uv/              pinned uv, downloaded by install.ps1; python/ holds the Python it installs
models/              LFM3-1.7B-LocalFlow-r1e3-Q6_K.gguf (default cleanup model), downloaded by install.ps1 or by
                     the app on first start (localflow/modeldl.py); any other .gguf you add (e.g. Qwen3.5-4B, -WithQwen);
                     voz/ holds the Voz speech model, downloaded by the app on first start
voz/                 voz_server.mjs (Node.js sidecar that runs Voz), package.json + package-lock.json (npm ci)
node/                portable Node.js, downloaded by install.ps1
scripts/             register-task.ps1 (startup task), stop.ps1, launch.pyw (Start Menu entry), lfcommon.ps1
                     calc_eval.py (calculator check against the running local model), bench_voz.py (Voz vs Whisper)
installer/           LocalFlow.iss (Inno Setup script) and build.ps1 -> dist/LocalFlow-Setup-<version>.exe
tests/               test_unit_*.py (offline), test_cleanup.py, test_e2e.py, bench_streaming.py, gen_bench_corpus.py,
                     test_hotkey_integration.py (drives real keys!), gen_speech.ps1, calc_questions.py
docs/assets/         logo and README artwork
```

## Roadmap

- **Next:** a second training round of the fine-tuned cleanup model for command mode.
- Ideas and bug reports are welcome in [issues](https://github.com/AverWasTaken/localflow/issues).

See [CHANGELOG.md](CHANGELOG.md) for what changed in each release.

## Contributing

Contributions are welcome. [CONTRIBUTING.md](CONTRIBUTING.md) covers the dev setup and running the tests. Please
follow the [Code of Conduct](CODE_OF_CONDUCT.md), and report security problems privately as described in
[SECURITY.md](SECURITY.md).

## License

LocalFlow's code is released under the [MIT License](LICENSE).

The AI models are not part of this repository. They are downloaded at install time, on the first start, or when you
pick one, and keep their own licenses:

| Model | Used for | License |
|---|---|---|
| [Voz](https://desertant.com) by Desert Ant Labs, based on [NVIDIA Parakeet TDT 0.6B v3](https://huggingface.co/nvidia/parakeet-tdt-0.6b-v3), converted and compressed by Desert Ant Labs | speech-to-text (default) | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) |
| [Whisper large-v3-turbo](https://huggingface.co/openai/whisper-large-v3-turbo) ([faster-whisper conversion](https://huggingface.co/h2oai/faster-whisper-large-v3-turbo)) | speech-to-text on the GPU (Whisper engine) | MIT |
| [Whisper small.en](https://huggingface.co/Systran/faster-whisper-small.en) | speech-to-text on the CPU (Whisper engine) | MIT |
| [Qwen3.5-4B](https://huggingface.co/Qwen/Qwen3.5-4B) ([GGUF](https://huggingface.co/unsloth/Qwen3.5-4B-GGUF)) | text cleanup (optional, default before v1.2.0) | Apache 2.0 |
| [LFM3-1.7B](https://huggingface.co/LiquidAI/LFM3-1.7B), fine-tuned for LocalFlow (Q6_K file since v1.7.5, Q8_0 before) | text cleanup (default) | [LFM Open License v1.0](https://www.liquid.ai/lfm-license) |

The Voz SDK (`@desert-ant-labs/voz`), which setup installs with npm, is source-available under the Desert Ant Labs
Source-Available License 1.2, not MIT; its package files are installed as delivered. Python dependencies, Node.js, the
other npm packages and llama.cpp keep their own licenses as well.

Speech recognition: Voz by Desert Ant Labs (https://desertant.com), based on NVIDIA Parakeet TDT 0.6B v3
(https://huggingface.co/nvidia/parakeet-tdt-0.6b-v3), licensed CC BY 4.0
(https://creativecommons.org/licenses/by/4.0/). Converted and compressed by Desert Ant Labs. The same credit is in
Settings > About.

## Acknowledgements

- [Desert Ant Labs](https://desertant.com) for Voz, and NVIDIA for
  [Parakeet TDT 0.6B v3](https://huggingface.co/nvidia/parakeet-tdt-0.6b-v3), the default speech recognition.
- [faster-whisper](https://github.com/SYSTRAN/faster-whisper) by SYSTRAN and OpenAI's
  [Whisper](https://github.com/openai/whisper) (both MIT) for the Whisper engine, and the Silero VAD that ships with
  faster-whisper.
- [ONNX Runtime](https://onnxruntime.ai) and [Node.js](https://nodejs.org), which run Voz.
- [llama.cpp](https://github.com/ggml-org/llama.cpp) for running the cleanup model locally.
- [Qwen](https://huggingface.co/Qwen) and [Liquid AI](https://www.liquid.ai) for the open language models.
- [uv](https://github.com/astral-sh/uv) for the Python setup, [PySide6](https://doc.qt.io/qtforpython-6/) for the UI,
  and [Inno Setup](https://jrsoftware.org/isinfo.php) for the installer.
- Inspired by Wispr Flow. Not affiliated.
