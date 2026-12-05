# Changelog

All notable changes to LocalFlow are listed here. Versions follow [Semantic Versioning](https://semver.org).

## [1.8.0] - 2026-12-05

### Added

- Voz speech engine: Desert Ant Labs' build of NVIDIA Parakeet TDT 0.6B v3, run by a Node.js sidecar
  (`voz/voz_server.mjs`) through the @desert-ant-labs/voz 6.0.1 SDK on onnxruntime-node 1.31.1. It runs on the GPU
  through DirectML (any DirectX 12 GPU) and falls back to the CPU. It supports 25 European languages (bg, hr, cs, da,
  nl, en, et, fi, fr, de, el, hu, it, lv, lt, mt, pl, pt, ro, sk, sl, es, sv, ru, uk).
- Engine picker in Settings > General > Speech recognition for switching between Voz and Whisper. Switching downloads
  and tests the new engine's model in the background while dictation keeps using the current engine, and deletes the old
  model only after the new engine works and the config is saved. The picker is disabled during a switch and shows
  progress or a failure reason. Settings blocks selecting Voz for languages Voz does not support.
- Custom dictionary for Voz: because Voz has no vocabulary input, a sound-alike pass (`localflow/vocabfix.py`) runs on
  Voz output before cleanup. It replaces a word, or a run of up to 3 words, when its consonant sound and spelling are
  close to a dictionary entry. The pass uses entries made of plain a-z letters (1 to 3 words, 5 or more letters),
  requires at least 8 letters for fuzzy repair, and never changes text that already matches an entry. On the 4 benchmark
  clips containing "Kubernetes", raw Voz got 2 of 4 right and the pass got 4 of 4, with no other words changed across
  all 15 clips. With a 15-word dictionary, it made zero replacements over 8.36 million words of English text. A real
  word that sounds and is spelled close to a long dictionary entry can still be replaced (for example, "cabernets"
  became "Kubernetes" with Kubernetes in the dictionary).
- "Credits and privacy" card in Settings > About with Voz attribution and the license check notice.
- `scripts/bench_voz.py` to compare Voz and Whisper on the same clips.

### Changed

- Voz is now the default speech engine. Whisper (faster-whisper: large-v3-turbo on the GPU, small.en on the CPU) is
  still available in Settings > General > Speech recognition.
- Updating from 1.7.x: configs without an explicit engine start on Whisper and move to Voz automatically using the
  switching rule above, if the configured language is one Voz supports (others, and "auto", stay on Whisper). If the
  download fails or the PC is offline, LocalFlow stays on Whisper, keeps the Whisper model, shows "Couldn't download Voz
  (reason). Still using Whisper. Will try again on next start." and tries again on the next start. Configs that already
  set Whisper or Voz keep that choice.
- If Voz fails while running, LocalFlow falls back to Whisper only if a Whisper model is already on disk and never
  downloads Whisper as a fallback. If no Whisper model is on disk, it shows the Voz error and restarts Voz on the next
  dictation.
- When Game mode is set to keep dictating on the CPU and Voz is active, LocalFlow runs Voz on the CPU without
  downloading Whisper.
- Setup no longer downloads a Whisper model. It now installs portable Node.js v22.23.5 into `<install>\node` (about 99
  MB) and the Voz npm packages into `<install>\voz\node_modules` (about 368 MB). On first start, LocalFlow downloads the
  Voz model (about 385 MB) into `<install>\models\voz` and shows "Downloading Voz model (first start only, about 385
  MB)..." on the loading pill and in the tray. The uninstaller removes all three along with the install folder.
- With Voz, the Desert Ant SDK checks its license with events.desertant.com when the model loads (about once a month).
  It sends an install ID, an app ID ("LocalFlow"), the model and SDK versions, and the platform. It never sends audio or
  text. The install ID and license are stored in `%APPDATA%\LocalFlow\voz-license.json`, as documented in the README
  privacy section.
- Release builds include a Desert Ant API key from the publisher's account, added at build time from a GitHub secret
  (`installer\build.ps1 -RequireVozKey`). The key is not in the repository.

## [1.7.12] - 2026-12-03

### Added

- An answer, an error or a "no answer" message on the pill stays while the mouse is over it, and for 3 seconds after the
  mouse leaves. The pill still never takes focus or clicks. A mouse cursor that is hidden (typing, full screen video) and
  does not move counts as over it for at most 30 seconds.

## [1.7.11] - 2026-12-03

### Fixed

- Command mode answers no longer disappear. When the speech model lost the "what is" of a question said fast ("9'3' in
  inches"), LocalFlow took it for a command, typed the AI's guess into the focused window and hid the pill. With no text
  box there, nothing was left on screen. A unit conversion without a question word now gets the answer card.
- Feet and inches are read correctly: 9'3", 9'3' (the mark the speech model often gets wrong), 9'3, 9 foot 3, 9 ft 3 in,
  "nine three in inches" and slips like "9 for 3 inches in inches" are all 111 inches. The AI used to answer from memory,
  which is how 9'3' became "0.75 feet".
- Unit conversions that are nothing else are now worked out exactly, without the AI (length, weight, volume, temperature,
  speed, area, time). On 49 spoken unit questions with the real model, 18 were right before and 47 now. Anything that
  could be read two ways still goes to the AI.
- A command's result is checked for a focused text box like a dictation. Without one it is shown in the answer card and
  copied to the clipboard. With one, the pill says "Typed".
- An answer that finishes while a newer recording is on is shown after that recording instead of being dropped.
- If only half of a conversion was heard ("9 foot 3 inches"), nothing is typed: the pill shows what was heard and asks
  you to say it again.
- A model loading pill no longer replaces an answer card, and an error while ending a recording now shows an error
  instead of hiding the pill.

## [1.7.10] - 2026-12-01

### Fixed

- `%APPDATA%\LocalFlow\localflow.log` no longer records dictated text, window titles, command instructions, answers,
  web search queries, learned word pairs, or transcript file names by default (older versions logged text snippets and
  window titles even with history turned off). The log now keeps only character counts, timings, the style, app
  process names (such as `notepad.exe`), and outcomes (inserted or discarded and why). To include that text while
  debugging a problem, turn on **Include dictated text in log** in Settings > General (`log.include_text`, off by
  default) and turn it off afterwards.
- Settings > General now includes a **Clear log** button in the History card that empties `localflow.log` and deletes
  its rotated copies (`localflow.log.1` to `.3`) after confirmation. Use it to remove text logged by older versions
  right away instead of waiting for about 4 MB of new log lines to roll over the old files.
- A broken `config.json` (for example a trailing comma after a hand edit, an empty file after a power cut, invalid
  UTF-8 or a top-level value that is not a JSON object) is no longer overwritten with defaults at startup, which used
  to wipe hotkeys, dictionary, snippets, styles and profiles with no backup. When LocalFlow starts and finds
  `config.json` broken, it leaves the file alone, saves a backup copy next to it (named like
  `config.broken-20261201-153000.json`, reusing an identical copy instead of making duplicates) and runs on default
  settings. If the file breaks while LocalFlow is running (for example an edit in progress), LocalFlow keeps your last
  working settings without making a copy. In either case, it writes nothing to `config.json` until you fix the file or
  use **Reset to defaults** (which also keeps a copy of whatever `config.json` holds at that moment).
- When `config.json` has an error, a tray notification and a banner at the top of the LocalFlow window show the error
  with its line and column, along with **Open the file** and **Reset to defaults** buttons (resetting keeps a copy of
  the broken file). While the file is broken, changes made in the LocalFlow window or tray are temporary: they work
  right away but are never saved. Once you fix `config.json` by hand, LocalFlow notices within about 2 seconds, loads
  the file and replaces any temporary changes with what the file says.
- Changing a setting from the tray or saving from the LocalFlow window no longer overwrites a hand edit to
  `config.json`: LocalFlow now reads the file first, and Save in the window only writes the settings you changed there,
  so hand edits to other settings made while the window was open are kept.
- Saving `config.json` now writes to a temporary file, flushes it to disk and swaps it in, so a power cut cannot leave
  an empty file. If a save fails (for example when antivirus or an editor locks the file, or the disk is full), your
  change still works right away, a tray notification lets you know, and LocalFlow retries every few seconds.
- `config.json` files saved with a UTF-8 byte order mark (BOM, such as from older Notepad) now load normally instead of
  counting as broken.
- Starting LocalFlow while it is already running now opens its window instead of doing nothing. If a different copy
  (from another folder or another version) is running, LocalFlow shows its folder and version and asks whether to
  switch to this copy by stopping the running one, updating the sign-in startup task and starting this one. Older
  copies from before this version are also detected from their running processes. Setup's last page now warns when
  another copy is running or set to start at sign-in and includes a "Switch to this copy" checkbox; silent updates
  started from inside LocalFlow do not show any new prompts. `stop.ps1` now reports any other running copy and its
  folder, and Settings > About shows the folder LocalFlow is running from.

## [1.7.9] - 2026-12-01

### Added

- Learn from your edits: fix a misheard word or name right after dictating ("Jon" to "John", "pie torch" to
  "PyTorch") and LocalFlow remembers it. Later dictations show the fix to the cleanup model and add the corrected word
  to Whisper's hotwords. Only spelling and mishearing fixes are learned, after you stop editing; other words, numbers,
  grammar changes and rewrites are not. Settings > Dictionary lists what it learned and lets you remove it. On by
  default (`learning.enabled`); it never reads password fields, private windows or the autocomplete excluded apps.

## [1.7.8] - 2026-11-30

### Fixed

- Leftover "um", "uh", "er" and "hmm" are removed when the cleanup model forgets one, for example a sentence that
  starts with "Um, so ...". The comma next to the sound goes too, and the next word gets its capital back. This
  happens in the Neutral, Casual and Code styles. Words like "umbrella", acronyms like "UMKM", and "uh-oh" are left
  alone. "You know", "I mean" and "like" are also left alone because they can be real words.
- Swear words and "please" are no longer dropped. When the cleanup model leaves out a word like "fucking", "damn" or
  "please" that you said between two words it kept, LocalFlow puts the word back ("are we ready for fucking 10,000
  users" no longer becomes "are we ready for 10,000 users").
- Dictionary replacements keep a capital letter. With a rule like "kitty" -> "kiti", a sentence that starts with
  "Kitty" now gets "Kiti" instead of "kiti". A replacement that has its own capitals (like "macOS") is still typed
  as written.
- When the cleanup model is not available, the basic cleanup no longer cuts "I mean" and "you know" out of phrases
  that need them. "You get what I mean?" stays as it is instead of becoming "You get what?". "You know what",
  "do you know how" and a "you know?" at the end of a question also stay.
- Long dictations get paragraph breaks again when the speech model writes no punctuation. Sentences are now counted
  in the cleaned text when the speech model gave none. A new paragraph also no longer starts in the middle of a
  sentence: never after "...", a comma or a word like "the" or "and", and never before a piece that starts with a
  lowercase letter.
- Saying "slash" before a command name types the command: "a slash report feature" becomes "a /report feature". A
  "/" that the cleanup model added after the command ("/report/") is removed. "Slash" said as a word stays as it is:
  "the slash key", "the slash command", "and slash or", and "slash" at the end of a sentence.
- Command mode no longer guesses exchange rates. A currency question like "15 USD to IDR" or "what is fifteen dollars
  in IDR" now always goes to the answer card. With web search on, LocalFlow always searches the web for it. If the
  search finds nothing, you get a message instead of a rate from the model's memory. With web search off, you get a
  message that currency conversion needs web search, and no number is typed.

## [1.7.7] - 2026-11-30

### Fixed

- The LocalFlow window no longer freezes for a second or two when it opens. LocalFlow now builds the window ahead of
  time, a few seconds after it starts (once no model is loading and you are not dictating), so the first click on the
  tray icon only has to show it. The history list on Home shows the newest entries right away and adds the
  rest in small steps while you can already scroll and click. Measured on a Windows PC with 200 history entries: the
  first open went from about 3 s to about 0.3 s before the window showed up (about 1.1 s if you open it before
  LocalFlow has finished starting up), and opening it again went from about 0.55 s to about 0.12 s.
- Opening the window no longer waits for the list of microphones and speakers. Settings fills the device pickers in
  the background a moment later and keeps what you had selected.

## [1.7.6] - 2026-11-30

### Changed

- Web search answers are shorter. The answer card now gives only the fact you asked for, in 25 words or fewer, instead
  of repeating everything the search results mention (30-day averages, percentage changes, other amounts, which site
  said what). "What is $15 in IDR" now answers with the converted amount and the rate, not a paragraph about
  exchange-rate history.
- Questions that ask to convert or calculate an amount get the result for that exact amount, worked out from the rate
  in the search results.

## [1.7.5] - 2026-11-30

### Changed

- LocalFlow needs less GPU memory. New installs get the cleanup model as a Q6_K file
  (`LFM3-1.7B-LocalFlow-r1e3-Q6_K.gguf`, about 1.4 GB) instead of Q8_0 (about 1.8 GB). It is the same fine-tuned model:
  on the author's benchmark it passed 494 of 639 checks against 495 for Q8_0, uses about 400 MB less GPU memory and
  cleans up about 9% faster.
- Existing installs with the Q8_0 file keep using it: updating downloads nothing and deletes nothing. To switch, pick
  **LFM3-1.7B-LocalFlow-r1e3-Q6_K** under **Cleanup model** in the tray menu or Settings. LocalFlow keeps the current
  model active while the new file downloads and passes its checksum check, then switches and asks whether to delete the
  old file.
- On NVIDIA cards with under 10 GB of VRAM, the speech model now runs in a memory-saving mode (`int8_float16`), which
  uses about 1 GB less GPU memory with the same accuracy and transcribes a little slower. The new default
  `stt.compute_type: "auto"` picks it from the card's memory; cards with 10 GB or more keep `float16`. Existing configs
  with the old default `"float16"` are updated to `"auto"` once. Set `"float16"` again afterward to keep it on a card
  under 10 GB.
- Settings > **Speech recognition** shows how the speech model runs (GPU or CPU, and which mode).
- The README requirements now give the measured GPU memory: about 3.1 GB at peak for both models on a card under
  10 GB and about 4.1 GB on larger cards, measured on one PC. No 6 GB or 8 GB card has been tested.

## [1.7.4] - 2026-11-30

### Fixed

- Dictations longer than about 30 seconds no longer lose large chunks of speech (often most of the second half) when
  transcribed in one pass. This affected dictations with Settings > **Transcribe while talking** off, recordings that
  fell back to one pass (for example if the speech model was still loading when you started), and long command-mode
  instructions up to 60 seconds. With **Transcribe while talking** on, pieces stay under about 22 seconds and were
  not affected. The speech model (Whisper) works through audio 30 seconds at a time, and LocalFlow previously asked it
  for text only without timestamps, so when it stopped early at a pause (often 15 to 20 seconds in), the rest of that
  stretch was skipped with no warning. Recordings over 20 seconds now use timestamps and full 30-second windows so
  Whisper picks up where it stopped, restoring the missing speech on 32 to 94 s test recordings; recordings of 20
  seconds or less are unchanged (same speed as before).
- Long one-pass dictations can take a little longer to transcribe: a few hundred milliseconds on a GPU, about 1 to 3 s
  on the CPU model. Each long clip now also writes a log line with its duration, segment count and word count (no
  dictated text) to help diagnose future reports.

## [1.7.2] - 2026-11-30

### Fixed

- When the cleanup model fixes a word the speech model misheard as a same-sounding one ("next weak" -> "next week",
  "pie torch" -> "PyTorch"), the word guard now keeps the fix instead of putting the misheard word back (in `neutral`,
  `casual` and `code` styles; other swaps still go back). Set `cleanup.keep_words_sound_alike: false` to turn it off.

## [1.7.1] - 2026-11-30

### Added

- Calculator status on the pill: "Writing code…" while the local AI writes the script, "Running code…" if the script
  takes longer than 0.3 s, and "Fixing code…" when the first script failed and a fixed one is written.
- The pill above the answer card says "Answer · Calculated" for a result computed by a script or worked out exactly,
  and "Answer · Not calculated" when the calculator was tried but the AI answered from its own knowledge. History
  entries get `[local calc]` and `[no calc]` next to the existing `[python]`. A command typed at the cursor that the
  AI answered from its own knowledge shows "Typed · Not calculated" on the pill. A failed calculation now says
  "Couldn't answer: calculation failed".

### Fixed

- The calculator now also takes questions like "how many minutes is 3.5 hours", "what percent of 80 is 18", and
  standard deviation, variance, mode and range over a spoken list of numbers. They used to get a plain AI answer.
- Math questions without a leading question word ("if I split 147 dollars four ways how much does each person pay",
  "I ran 5 km in 27 minutes, what was my pace per mile") are answered in the card with the calculator instead of
  the AI typing a guessed number at the cursor.
- A calculator script that uses a number from LocalFlow's own examples instead of the one you said ("a dozen eggs
  at 30 cents each" came back as $25.20) is rejected and written again. `convert()` also knows kilobits, megabits
  and gigabits.

## [1.7.0] - 2026-11-30

### Added

- Automatic SearXNG discovery on your Tailscale network: when web search is on, **SearXNG address** is blank and
  Settings > General > Command mode > **Find SearXNG on Tailscale** (`command_mode.searxng_discover`, on by default) is
  on, LocalFlow looks in the background for an online machine on your own tailnet named `hp`, `searxng` or `search`
  (`command_mode.searxng_discover_hosts`) running SearXNG on port 8888 (`command_mode.searxng_discover_port`) with JSON
  output enabled. It reads machine names from `tailscale status --json` (or a MagicDNS lookup when the client's answer
  can't be read; nothing without Tailscale installed), accepts only Tailscale addresses (`100.64.0.0/10` and `fd7a:115c:a1e0::/48`) routed through Tailscale, and checks
  SearXNG's `/config` page directly (no proxy, no redirects). Settings shows the active search server (using its
  SearXNG instance name), and history entries from a discovered server are marked
  `[answer, web: searxng '<name>' on Tailscale]`. The found address stays in memory only (never saved to `config.json`),
  rechecks every 10 minutes and soon after a failed search, and never delays a question. Nothing runs while web search is
  off, and typing a **SearXNG address** turns discovery off. New `command_mode` keys (`searxng_discover`,
  `searxng_discover_hosts`, `searxng_discover_port`) are added to an existing `config.json` on the next start; an empty
  `searxng_url` now means automatic.

### Changed

- Settings > General > Command mode: renamed "SearXNG address (optional)" to **SearXNG address** (blank now means
  automatic) and added a status line under the search controls showing which server is in use.

### Fixed

- An unreachable SearXNG server (typed or discovered) no longer uses up the full 6 s search timeout and blocks the
  DuckDuckGo, Bing and Wikipedia fallbacks. Connecting to SearXNG now times out after 1.5 s, and a server that cannot be
  reached is skipped for 5 minutes (30 minutes after HTTP 403, when its JSON format is turned off).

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
