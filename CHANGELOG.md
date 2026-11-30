# Changelog

All notable changes to LocalFlow are listed here. Versions follow [Semantic Versioning](https://semver.org).

## [Unreleased]

### Added

- **Parakeet TDT 0.6B v3 is the new default speech model.** NVIDIA's model runs in LocalFlow itself on ONNX Runtime
  (GPU through CUDA, or the CPU with the same 670 MB of files) and understands 25 European languages, picking the
  language by itself. New installs download only Parakeet. Installs updated from 1.6 or older keep Whisper and their
  settings until you switch; if your language is not one of Parakeet's 25, Whisper stays the default and Settings
  says why. See "Speech models" in the README.
- Settings > General > Speech recognition and the tray get a "Speech model" choice: Parakeet TDT 0.6B v3
  (recommended) or Whisper (with Whisper's model list under it). A dialog ("Switch to Parakeet TDT 0.6B v3?") shows
  the download size and what gets removed, with the space it frees. The new model downloads (resumable; "Downloading
  speech model… 42%" on the pill, the full progress in the tray tooltip and in Settings) and loads while dictation
  keeps using the old one; only then are the old model's files removed. Cancel from Settings (a Cancel button next to
  the progress) or tray > "Cancel switch". A failed or cancelled switch changes nothing and says so ("Speech model
  switch failed - still on Whisper"). LocalFlow keeps one speech model on disk and removes the files it downloaded
  itself (listed in `%APPDATA%\LocalFlow\speech-models.json`).
- Installs updated from 1.6 or older downloaded their Whisper model before that list existed. Switching them to
  Parakeet shows a checkbox, ticked by default: "Also remove Whisper large-v3-turbo (1.6 GB)" (with "and the small CPU
  model" when that is there too; the size is what the folders take on disk). Ticked, those Whisper folders in the
  Hugging Face cache are removed once Parakeet loaded; unticked, they stay. Nothing else in the cache is touched, and
  a failed or cancelled switch removes nothing.
- Dictionary words on Parakeet: a "sounds-like" step after transcription turns one to three words that sound like a
  dictionary word into its spelling ("cooper netties" -> "Kubernetes", "jay cub" -> "Jacob"). It is careful: it never
  changes a single everyday English word on its own. Dictionary replacements, the hints for the cleanup model and the
  keep-words guard work as before on both engines.
- `scripts/bench_stt.py` compares both speech models on your own audio files: load time, GPU memory, speed on 3 s,
  15 s and 90 s clips, transcripts, and dictionary words spelled right with and without the sounds-like step.

### Changed

- Python packages: `onnxruntime-gpu` 1.24.4 and `onnx-asr` 0.12.0 join, `ctranslate2` is pinned to 4.9.1 and the
  NVIDIA CUDA 12 / cuDNN 9 packages are pinned (plus `nvidia-cuda-runtime-cu12`, `nvidia-cufft-cu12`), so Whisper and
  Parakeet share one set of CUDA libraries. Setup removes the CPU-only `onnxruntime` that older versions installed.
- Uninstall with "delete my data" removes the Whisper models LocalFlow downloaded (from its list) instead of two fixed
  Hugging Face cache folders.

## [1.6.0] - 2026-11-29

### Added

- Web search for command-mode questions, off by default: Settings > General > Command mode > "Search the web for
  questions" (`command_mode.web_search`). When a question needs current facts, the local AI searches first and
  answers only from the results; the pill says "Searching the web…" and "Reading results…" meanwhile. For a searched
  answer the pill above the card names the sites it came from ("Answer · wikipedia.org, nfl.com"), and the history
  entry is marked `[answer, web: <provider>]` with the sites used. Your own SearXNG instance
  ("SearXNG address (optional)", `command_mode.searxng_url`) is tried first, with its direct answers and infoboxes
  ahead of the results; without one, or when it fails, DuckDuckGo, Bing and Wikipedia are used (keyless), and
  weather questions go to wttr.in. Start a question with "search", "look up" or "google" to force a search, or "no
  web" to skip it. Questions about selected text never search. Only the question is sent; result pages are only
  read from public addresses. Any search failure answers from the AI's own knowledge as before, and the whole
  question stays within `command_mode.timeout_s` (`search_timeout_s`, default 6 s; slow pages are skipped). New
  `command_mode` keys: `web_search`, `searxng_url`, `search_pages`, `search_page_chars`, `search_timeout_s`; an
  existing config.json gets them on the next start, with your other values kept.

### Changed

- README: the privacy text now says what can leave the PC (the update check, and the questions you ask when web
  search is on) instead of saying nothing ever does.

### Fixed

- Scrolling the LocalFlow window with the mouse wheel no longer changes a setting when the cursor passes over a
  dropdown, number box or slider (for example the microphone in Settings). The page scrolls instead. Closed
  dropdowns never change from the wheel; a number box or slider takes the wheel only after you click into it.

## [1.5.0] - 2026-11-29

### Changed

- LocalFlow checks for updates every 4 hours while it runs instead of once a day, and a failed check (for example
  while offline) is tried again after 30 minutes instead of the next day. A PC that was asleep checks soon after it
  wakes up. Change how often with `updates.check_interval_hours` in the config file (at least 1 hour);
  `updates.check_on_launch: false` still turns all automatic checks off.
- An update found in the background no longer opens the "Update available" window by itself. Windows shows a
  notification once per version, the tray menu entry reads "Update to x.y.z...", and after your next dictation the
  pill says "Update x.y.z available - click to view" for 5 seconds (at most once every 4 hours, never for a version
  you skipped; it stays while the mouse is on it). Click the pill, the notification or the tray entry to open the
  update window. Checking by hand from Settings > About still opens it right away.
- The hands-free lock (Space while holding the keys) is easier to notice: the locked pill says how to stop it
  ("Press Ctrl+Alt to stop", with your hotkey), and its sound is now audible. Before, it played into the
  speakers that are muted while dictating. The sound when a locked recording ends waits a little longer for the
  speakers to come back.
- The hands-free lock can be turned off: Settings > General > "Hands-free lock with Space", or
  `"handsfree_key": "none"` (also `"off"` or `""`) in the config file. With the lock off, Space while holding the
  keys is ignored: the recording keeps going and no space is typed.
- The log has one line for every recording that ends: its number, mode, how it ended (key release, watchdog resync,
  lock stop, Esc, shortcut, max duration, too short, game mode, paused), the seconds from key-down to stop and
  whether it was locked. Turning the hands-free lock on and off is logged too. No dictated text is written.

### Fixed

- A key release that Windows did not report to LocalFlow stopped the recording only after up to about a second. While
  you hold the keys, it is now noticed within about 200 ms.
- The recording pill could stay on screen with a flat waveform and nothing recording when the keys were released
  just as the pill was about to show.
- A dictation or command finishing while you had already started the next one hid or replaced the new recording's
  pill. An error or notice from the older one now waits until the new recording is done (issue #5, item 2).

## [1.4.0] - 2026-11-29

### Changed

- Startup is visible on screen, not only in the tray tooltip. While the speech model loads, the overlay shows a
  "Loading speech model…" pill with a spinner ("Downloading speech model (first start only)…" when it has to be
  fetched first). When it is done, a short "Ready - hold Ctrl+Alt to dictate" (your hotkey) replaces it. The same
  pill shows while models reload after a game, after picking another speech model and while a new cleanup model
  loads.
- Dictating before the model is ready says so: the recording pill shows "Model loading…" and the processing pill
  "Loading model…" instead of plain dots.
- Faster start: the AI cleanup model now loads at the same time as the speech model instead of after it.
- The Home page history no longer re-reads up to 200 entries every 3 seconds when nothing changed, and saving a
  dictation no longer scans the whole history table to trim old entries.

### Fixed

- A failed start is shown on screen ("LocalFlow failed to start - see log") instead of only in the tray tooltip.
- Switching the speech model in Settings: a failed load left the tray on "Reloading speech model..." and dictation
  waited two minutes before saying "not ready". It now reports the failure right away.
- Plugging in or switching a microphone, or resuming dictation, no longer sets the tray to "Ready" while the
  model is still loading or after it failed.
- Choosing the CPU for speech on purpose no longer shows the red "CPU (fallback)" tray state.
- Pill text that fit exactly lost its last letter (for example "Model loadin…").
- A microphone change from the tray and the mic watchdog could reopen the microphone at the same time, which could
  leave two streams feeding the same recording.
- With a chosen microphone unplugged, LocalFlow restarted the audio system every 4.5 seconds (clearing the
  pre-roll, so the first words of a dictation could be lost). It now checks less often while the mic stays missing.
- Streaming transcription threads were left running when a dictation was dropped before it finished (for example
  while the speech model was still loading).
- An internal error while starting a recording left the microphone capturing into memory until the next dictation.
- A setting change was not applied if `config.json` could not be saved (for example while another program had it
  open). It now applies and the failed save is logged.
- A number in the custom dictionary (hand-edited config) made every dictation fail.

## [1.3.0] - 2026-11-24

### Added

- In-app updates. About 15 seconds after it starts (and once a day while it runs), LocalFlow checks GitHub for a
  newer release. If one is out, it shows "Update available" with the release notes and three choices: Download and
  install, Later, Skip this version. Download and install fetches the new setup program (size and SHA-256 checked),
  closes LocalFlow, installs the update in the background and starts LocalFlow again. If a dictation or meeting
  recording is running, the install waits until it ends. Check by hand from the tray ("Check for updates...") or
  from Settings > About. Turn off the automatic check with `updates.check_on_launch` in the config file. A copy run
  from source opens the release page instead of installing.
- Setup switch `/RELAUNCH`, used by the in-app updater: waits for LocalFlow to quit and starts it again after
  installing.

### Fixed

- Whisper decoding is retried when it gets stuck, and repetition loops in the transcript are collapsed.

## [1.2.0] - 2026-11-16

### Added

- Custom-trained cleanup model (LFM3-1.7B fine-tuned for LocalFlow) is now the default. The app downloads it
  (about 1.8 GB, checked against a pinned SHA-256) on first start if it is missing, with progress in the tray, and
  resumes an interrupted download. `install.ps1` downloads it during setup; Qwen3.5-4B is optional (`-WithQwen`).
- The tray and Settings model pickers list the downloadable model before it is downloaded.
- Command mode answers questions in an overlay card, works out time spans and arithmetic exactly, and runs
  calculations as checked Python scripts.
- Tab autocomplete with gray ghost text next to the caret.
- Optional spoken answers (Qwen3-TTS 0.6B, NVIDIA GPU only, `scripts/install-tts.ps1`).
- Speakers are muted while dictating (`audio.mute_output_while_dictating`).
- keep_words guard that undoes word swaps the cleanup model made on its own.

### Changed

- New icon set and reworked window theme.
- LocalFlow checks that a text box is focused before it inserts a dictation.

## [1.1.1] - 2026-11-08

### Fixed

- Setup no longer fails with error 448 ("untrusted mount point") for non-admin installs. Inno Setup 6.7 turns on
  RedirectionGuard by default, which broke creating the Python environment. Setup now turns it off (it runs as the
  user), requires Inno Setup 6.7 or newer, installs Python in its own step, and repairs a leftover empty folder or
  broken link from an earlier failed run.

## [1.1.0] - 2026-11-08

### Added

- Windows setup program (`LocalFlow-Setup-x.y.z.exe`, built with Inno Setup) that downloads everything LocalFlow needs
  during install. GitHub Actions builds it for `v*` tags.
- Cleanup model switcher in the tray and Settings, with a live server restart. Any `.gguf` file in the `models`
  folder shows up. Support for LFM3-1.7B (needs llama.cpp b11960 or newer).
- Command mode (Ctrl+Win): rewrite the selected text, or write at the cursor, by voice.
- Paste last transcript (Alt+Shift+Z), usage stats and history retention.
- Meeting recorder (your mic and the computer's audio as separate speakers) and audio/video file transcription, with
  a transcript store and local AI notes (summary, bullets, key points, action items, custom questions).
- New dark theme, Home page (stats and history) and Transcriptions page.
- `email` style: spoken greeting, body and closing laid out on separate lines for mail apps (Gmail, Outlook, Proton,
  Yahoo, Thunderbird).
- Game mode: frees the GPU while a configured game runs and reloads the models afterwards, with an optional CPU
  dictation fallback.
- Named or counted lists are formatted as bullets; list examples for the casual and professional styles.

### Changed

- The default cleanup model is Qwen3.5-4B at Q8_0 (was Q4_K_M).
- Casual style handles spoken code (in backticks), self-corrections, quotes and paragraphs better.
- Live dictation always takes priority over background GPU work.
- LLM context raised to 8192 tokens so long email dictations fit.
- `install.ps1` uses a pinned uv, a pinned llama.cpp build (b12211) checked against SHA-256 hashes, and can be re-run
  to repair an install. The install, uninstall and startup-task scripts only touch their own install folder.

## [1.0.0] - 2026-10-03

- Initial public release: push-to-talk dictation with faster-whisper and local LLM cleanup, per-app writing styles,
  streaming transcription, dictionary and snippets.

[1.6.0]: https://github.com/AverWasTaken/localflow/compare/v1.5.0...v1.6.0
[1.5.0]: https://github.com/AverWasTaken/localflow/compare/v1.4.0...v1.5.0
[1.4.0]: https://github.com/AverWasTaken/localflow/compare/v1.3.0...v1.4.0
[1.3.0]: https://github.com/AverWasTaken/localflow/compare/v1.2.0...v1.3.0
[1.2.0]: https://github.com/AverWasTaken/localflow/compare/v1.1.1...v1.2.0
[1.1.1]: https://github.com/AverWasTaken/localflow/compare/v1.1.0...v1.1.1
[1.1.0]: https://github.com/AverWasTaken/localflow/releases/tag/v1.1.0
[1.0.0]: https://github.com/AverWasTaken/localflow/commit/07c075e
