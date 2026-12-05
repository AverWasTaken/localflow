"""JSON configuration with defaults, deep-merge, live reload and change callbacks.

The file lives at %APPDATA%\\LocalFlow\\config.json. Unknown keys are preserved,
missing keys fall back to DEFAULTS. Editing the file by hand is picked up live
(the app polls the mtime); the Settings window writes through Config.update().
"""
from __future__ import annotations

import copy
import ctypes
import hashlib
import json
import logging
import os
import threading
import time
from pathlib import Path
from typing import Any, Callable, Optional

from . import styles as _styles
from .paths import CONFIG_PATH

log = logging.getLogger(__name__)

# keys whose dict values are user maps: replaced wholesale on update, not merged
_MAP_KEYS = ("replacements", "snippets", "abbreviations", "process_groups", "model_args", "model_request",
             "model_prompt", "model_reasoning")

# LFM3 is a reasoning model whose "thinking off" mode is not reliable: after the answer it often keeps going
# ("Let me clean this up...", "Wait, ...", "</think>"). Stopping at those markers keeps just the answer.
LFM3_STOPS = ["</think>", "<think>", "\n\nLet me", "\n\nLet's", "\n\nWait", "\nWait,", "\nBut wait",
              "\n\nNote:", "\n\nActually", "\n\nHmm", "\n\nOkay,", "\n\nThe transcript", "\n\nI need",
              "\n\nI should", "\n\n(", " (Note", "(Note:", " Wait —", " Wait, let me", " Wait, the transcript",
              "Let me re-read", "Let me parse", " Hmm."]

DEFAULTS: dict[str, Any] = {
    # Hold these modifiers together to dictate. Any of: ctrl, alt, shift, win
    "hotkey": "ctrl+alt",
    # While holding the hotkey, tap this key to lock hands-free recording on
    "handsfree_key": "space",
    "enabled": True,  # False == paused
    # Command mode: hold this combo and speak an instruction ("make this more formal", "translate to German").
    # With text selected it rewrites the selection, otherwise it writes the answer at the cursor. Must not overlap
    # the dictation hotkey (one may not be a subset of the other) or command mode stays off.
    "command_mode": {
        "enabled": True,
        "hotkey": "ctrl+win",
        "max_duration_s": 60,
        "timeout_s": 30.0,           # LLM request timeout
        "capture_timeout_ms": 600,   # how long to wait for the app to answer Ctrl+C
        "max_tokens_generate": 768,  # output budget when there is no selection
        # questions ("how many hours from 9 to 5?", "what does this mean?") are answered in a card under the overlay
        # pill instead of being typed; a leading "ask" forces it, a leading "write" / "type" forces typing
        "answer_questions": True,
        "answer_max_tokens": 256,    # output budget for an answer
        # read the answer card aloud (Qwen3-TTS 0.6B in its own process, ~2.6 GB of GPU memory while it runs; needs
        # the optional TTS install: .venv-tts + models/tts). Stops when you start a recording; at most ~30 s.
        "speak_answers": True,
        "tts_voice": "Ryan",         # Ryan, Aiden (English); Vivian, Serena, Uncle_Fu, Dylan, Eric, Ono_Anna, Sohee
        "tts_device": "",            # output device name ("" = Windows default output)
        "tts_volume": 1.0,           # 0.0 - 1.0
        # calculations ("convert one foot to inches", "15% tip on 84 dollars", "days until christmas"): the AI writes
        # a small Python script, LocalFlow runs it in a locked-down Python and the printed result is the answer
        "run_python": True,
        "python_timeout_s": 5,       # the script is stopped after this long
        "calc_max_tokens": 400,      # output budget for the script
        # web search for questions that need current facts ("who won the game last night"): the local AI decides
        # whether to search, then answers from the results. OFF by default: when on, the question text is sent to
        # the search service (searxng_url = your own SearXNG instance, tried first; otherwise the keyless
        # DuckDuckGo / Bing / Wikipedia fallbacks, weather from wttr.in). "search ..." / "look up ..." force a
        # search, "no web ..." forbids one; questions about selected text never search.
        "web_search": False,
        "searxng_url": "",           # e.g. "http://127.0.0.1:8888" (JSON format enabled); "" = automatic (below)
        # automatic (searxng_url empty, web_search on): ask the local Tailscale client for a machine on your own
        # tailnet whose name is one of these, with a SearXNG server on this port. Only Tailscale addresses are
        # used; the address found is kept in memory, never written here. False = no discovery.
        "searxng_discover": True,
        "searxng_discover_hosts": ["hp", "searxng", "search"],
        "searxng_discover_port": 8888,
        "search_pages": 2,           # result pages read for the answer
        "search_page_chars": 1500,   # text kept per page
        "search_timeout_s": 6.0,     # the search itself; slow pages are skipped (answered from snippets)
        # never send Ctrl+C here (terminals: Ctrl+C = interrupt; editors copy the whole line with no selection):
        # these apps are generate-only (the answer is inserted at the cursor)
        "no_capture_apps": ["windowsterminal.exe", "cmd.exe", "powershell.exe", "pwsh.exe", "conhost.exe",
                            "openconsole.exe", "wezterm-gui.exe", "alacritty.exe", "mintty.exe", "kitty.exe",
                            "hyper.exe", "tabby.exe", "warp.exe", "putty.exe", "code.exe", "code - insiders.exe",
                            "cursor.exe", "windsurf.exe", "zed.exe", "sublime_text.exe", "idea64.exe",
                            "pycharm64.exe", "webstorm64.exe", "clion64.exe", "rider64.exe", "goland64.exe",
                            "phpstorm64.exe", "rubymine64.exe", "datagrip64.exe", "studio64.exe", "fleet.exe"],
    },
    # Re-insert the last dictated / command text at the cursor (tray: "Paste last transcript")
    "paste_last": {"enabled": True, "hotkey": "alt+shift+z"},
    # Tab autocomplete: after a short typing pause in a multi-line text box (chat, email, notes), the AI model guesses
    # the next few words and shows them in gray right of the cursor. Tab types them, Backspace hides the guess for the
    # rest of that sentence, any other key just hides it. Never in password fields, single-line boxes (search,
    # address bar, forms), private browser windows or the apps in exclude_apps (exe names, * wildcards allowed).
    "autocomplete": {
        "enabled": True,
        "debounce_ms": 350,          # typing pause before a guess
        "min_chars": 3,              # text needed before the cursor
        "max_chars": 80,             # longest guess
        "max_tokens": 24,
        "temperature": 0.2,
        "before_chars": 1500,        # text box content before the cursor sent to the model
        "after_chars": 300,
        "context_chars": 2000,       # other text visible in the window sent to the model (0 = none)
        "ttl_s": 8.0,                # the guess disappears after this many seconds
        "min_visible_ms": 250,       # Tab / Backspace only act on a guess that has been visible this long
        "timeout_s": 3.0,
        "debug_log": False,          # log every guess attempt's outcome (reasons only, never text), not once a minute
        "exclude_apps": ["windowsterminal.exe", "cmd.exe", "powershell.exe", "pwsh.exe", "conhost.exe",
                         "openconsole.exe", "wezterm-gui.exe", "alacritty.exe", "mintty.exe", "kitty.exe",
                         "hyper.exe", "tabby.exe", "warp.exe", "putty.exe", "code.exe", "code - insiders.exe",
                         "cursor.exe", "windsurf.exe", "zed.exe", "sublime_text.exe", "idea64.exe",
                         "pycharm64.exe", "webstorm64.exe", "clion64.exe", "rider64.exe", "goland64.exe",
                         "phpstorm64.exe", "rubymine64.exe", "datagrip64.exe", "studio64.exe", "fleet.exe",
                         "devenv.exe", "excel.exe", "1password.exe", "keepass*.exe", "keepassxc.exe",
                         "bitwarden.exe", "mstsc.exe", "vmconnect.exe"],
    },
    "mic": {
        # Both empty = follow the Windows default recording device (Sound settings), switching live when it changes.
        "match": "",         # optional: case-insensitive substring of an input device name to prefer over the default
        "device": "",        # exact device name override (set by the tray / Settings picker); wins over match
    },
    "audio": {
        "keep_open": True,       # keep the input stream running + pre-roll ring buffer
        "preroll_ms": 400,
        "min_duration_s": 0.3,   # shorter recordings are discarded
        "silence_rms": 0.006,    # peak-window RMS below this == silence (pre-STT gate)
        "max_duration_s": 300,
        "mute_output_while_dictating": True,   # mute the default speakers while recording a dictation / command
    },
    "stt": {
        # "voz" (default since 1.8: Parakeet TDT 0.6B v3 in a Node helper, see voz.py) or "whisper". Change it in
        # Settings: the switch downloads the other engine's model first and removes the old one once the new one works
        "engine": "voz",
        "pending_engine": "",        # set by the 1.8 update for Whisper users: the switch to try at the next start
        "voz_ep": "auto",            # Voz provider: auto (DirectML, then WebGPU, then CPU) / dml / webgpu / cpu
        "model": "large-v3-turbo",   # Whisper model: or small.en / base.en / a local path
        "device": "cuda",
        # "auto": int8_float16 on an NVIDIA card with under 10 GB (stt.SMALL_GPU_MIB), float16 otherwise and when the
        # card's memory cannot be read. int8_float16 needs about 1 GB less GPU memory, same accuracy, slightly slower.
        "compute_type": "auto",
        "language": "en",            # "auto" to detect
        "beam_size": 1,
        "cpu_fallback_model": "small.en",
        "no_speech_threshold": 0.6,
        "log_prob_threshold": -1.0,
    },
    "cleanup": {
        "enabled": True,
        "min_words": 4,              # skip the LLM for utterances shorter than this
        "model_path": "models/LFM3-1.7B-LocalFlow-r1e3-Q6_K.gguf",   # downloaded on first start (modeldl.py)
        "server_exe": "bin/llama/llama-server.exe",
        "port": 8765,
        "gpu_layers": 99,
        "ctx": 8192,
        "timeout_s": 5.0,
        "max_len_ratio": 1.6,        # sanity guard on output/input length
        # neutral / casual / code: put back spoken words the model swapped for different ones on its own
        # ("unhelped technicians" -> "helpers"); swaps the user's settings ask for are kept (localflow/keepwords.py)
        "keep_words": True,
        # ...except a swap that sounds the same as what was said: the model repairing a speech-to-text mishearing
        # ("next weak" -> "next week", "pie torch" -> "PyTorch"); False puts those back too
        "keep_words_sound_alike": True,
        # Per-model extras, keyed by the model's file name (tray / Settings switch models live):
        # model_args: extra llama-server command-line args; model_request: extra fields for each chat request;
        # model_prompt: "full" (default: built-in few-shot examples) or "compact" (system prompt + the request only,
        # for models fine-tuned on cleanup); model_reasoning: {"enabled": bool, "budget": thinking tokens} lets the
        # model think before answering (llama-server --reasoning-budget; slower). New entries for shipped models
        # reach existing configs through the model_defaults_v1 migration.
        "model_args": {},
        "model_request": {"LFM3-1.7B-Q8_0.gguf": {"stop": LFM3_STOPS},
                          "LFM3-1.7B-LocalFlow-Q8_0.gguf": {"stop": ["<think>", "</think>"]}},
        "model_prompt": {"LFM3-1.7B-LocalFlow-Q8_0.gguf": "compact"},
        "model_reasoning": {},
    },
    "insert": {
        "mode": "paste",             # "paste" (clipboard + Ctrl+V) or "type" (SendInput unicode)
        "restore_clipboard": True,
        "restore_delay_ms": 300,
        "trailing_space": False,
        # no text box focused (desktop, taskbar, a web page with nothing clicked, a button / list item): the dictation
        # is copied to the clipboard (kept in Win+V history, never cloud-synced) and a toast says so. In paste mode
        # Ctrl+V is still sent unless the desktop / taskbar is focused. Unclear cases paste as before (fieldprobe.py).
        "copy_when_no_field": True,
        # per-app override of that check, exe name -> "field" (always paste as before) | "none" (always just copy,
        # no keystroke), e.g. {"somegame.exe": "field"}
        "no_field_override": {},
    },
    "ui": {
        "overlay": True,
        "sounds": True,
        "sound_volume": 0.25,
    },
    # ----- per-app / per-tab writing styles (see README "Styles and profiles") -----
    "auto_style": True,         # False == always use "neutral" (tray: "Auto style by app")
    # Ordered rules, FIRST MATCH WINS. process = exe names (case-insens.; "@browsers" expands process_groups),
    # title = regex searched in the window title (browser tab titles live there). process + title are ANDed.
    # Slack/Teams are "neutral" (work chat); set their style to "casual" if you text-chat there.
    "profiles": _styles.DEFAULT_PROFILES,
    "process_groups": _styles.DEFAULT_PROCESS_GROUPS,
    # Style definitions: prompt (LLM instructions) + deterministic flags (lowercase, strip_trailing_period
    # true/"single", abbreviations, drop_apostrophes, capitalize) + optional examples [[spoken, written], ...]
    "styles": _styles.DEFAULT_STYLES,
    "abbreviations": _styles.DEFAULT_ABBREVIATIONS,   # phrase -> short form, for styles with abbreviations=true
    # Chunked transcription while you are still talking (long dictations paste sooner after release)
    "streaming": {
        "enabled": True,
        "min_segment_s": 4.0,        # speech needed before a pause may finalize a segment
        "min_record_s": 7.0,         # recordings shorter than this never stream (single pass)
        "pause_ms": 500,             # silence that counts as a natural pause
        "max_segment_s": 22.0,       # no pause by here -> cut at the lowest-energy point of the last 2.5 s
        "prompt_chars": 220,         # tail of previous text passed to Whisper as initial_prompt
        "incremental_cleanup": True, # also clean finished sentences in the background
        "context_chars": 300,        # previous cleaned text shown to the LLM as read-only context
        "paragraph_pause_ms": 900,   # long pause after 3+ sentences -> new paragraph (neutral/professional); 0 = off
    },
    "dictionary": {
        "words": [],            # custom words/spellings -> Whisper hotwords + LLM hints
        "replacements": {},     # {"heard": "wanted"} applied after transcription (whole words, case-insens.)
    },
    # Learn from your edits: after a dictation is pasted, the text box is read for watch_s seconds. A word you then
    # fix with a similar-looking or same-sounding one ("Jon" -> "John") is added to corrections, and the max_prompt
    # most used are shown to the cleanup model and Whisper on later dictations. Never in password fields, private
    # windows, autocomplete.exclude_apps or exclude_apps here. A text read slower than max_read_ms ends the watch.
    "learning": {"enabled": True, "watch_s": 20, "max_prompt": 20, "max_read_ms": 250, "exclude_apps": [],
                 "corrections": []},     # [{"from", "to", "count", "last"}], written by LocalFlow
    "snippets": {},             # {"spoken trigger": "expansion text"}
    "history": {"enabled": True, "max_entries": 5000,
                "retention_days": 0},       # delete history older than this many days (0 = keep forever)
    # localflow.log holds lengths, timings, style and app names, never what you said. include_text (for debugging)
    # also writes dictated text, window titles, commands, answers and file names, as DEBUG lines from localflow.text
    "log": {"include_text": False},
    # Free the GPU while a game runs: unload the speech + cleanup models, reload when the game has been gone a while.
    # while_active: "off" = dictation paused, "cpu" = dictation on a small CPU model with regex cleanup (no LLM)
    "game_mode": {
        "enabled": True,
        "processes": ["VALORANT-Win64-Shipping.exe"],   # process names only (never inspected further)
        "poll_s": 3,
        "exit_grace_s": 10,
        "while_active": "off",
    },
    # Meeting recorder: your mic ("You") + what an output device plays ("Others"), transcribed after you stop.
    # mic / output_device: device names, "" = the dictation mic / the Windows default output.
    # style: "raw" or a style name (AI cleanup per speaker turn). echo_similarity: a "You" line this similar to
    # an overlapping "Others" line is speaker echo (hidden in the transcript, kept in the data).
    "meetings": {"mic": "", "output_device": "", "style": "raw", "max_hours": 4, "min_free_gb": 1.0,
                 "echo_similarity": 0.75},
    # Audio-file transcription. file_style: default style ("raw" = no AI cleanup); language: "" = stt.language.
    # auto_resume: jobs interrupted by quitting continue on the next start (they pause during game mode).
    "transcripts": {"file_style": "raw", "language": "", "max_file_hours": 4, "auto_resume": True},
    # AI notes on transcripts (summary / bullets / key points / action items / custom). wait_ready_s: longest wait
    # for the AI model to come up, for notes and for transcript cleanup (then basic cleanup is used).
    "assistant": {"max_tokens": 1024, "note_tokens": 600, "temperature": 0.3, "wait_ready_s": 900},
    # In-app updates from GitHub releases. check_on_launch: look for a new release ~15 s after start and then every
    # check_interval_hours (minimum 1) while running; false turns every automatic check off. skipped_version: "X.Y.Z"
    # the user chose to skip; automatic checks don't offer it again (a manual "Check for updates" still does).
    "updates": {"check_on_launch": True, "check_interval_hours": 4, "skipped_version": ""},
}


# one-time config migrations: marker -> function(data) -> changed?. Markers are stored in config "migrations".
EMAIL_RULES = ("Gmail", "Outlook", "Outlook / Office web", "Proton / Yahoo mail")


def _migrate_email_style(data: dict) -> bool:
    """Mail rules that still use the old default style (professional) move to the new built-in `email` style."""
    changed = False
    for rule in data.get("profiles") or []:
        if isinstance(rule, dict) and rule.get("name") in EMAIL_RULES and rule.get("style") == "professional":
            rule["style"] = "email"
            changed = True
    return changed


# the casual prompt shipped before the quote / backtick / paragraph rules (Config.save froze it into config.json)
OLD_CASUAL_PROMPT = (
    "Casual texting style, the way a person types fast in a chat app. All lowercase (including \"i\"). "
    "No period at the end and none between short sentences; keep ? or ! only when they matter. "
    "Minimal punctuation: a comma only where a sentence would be confusing without it. "
    "Drop apostrophes in common contractions (dont, cant, im, thats, lets, ive). "
    "Use texting abbreviations ONLY for phrases the speaker actually said: idk, nvm, tbh, rn, omw, ngl, "
    "imo, btw, omg, brb, idc, ttyl, lmk, fr. Still remove filler sounds (um, uh, er, hmm, \"you know\"). "
    "Do not polish the grammar, and do not shorten single words (write \"you\", not \"u\"). "
    "Never add slang, emoji or words that were not said.")


def _migrate_casual_format(data: dict) -> bool:
    """An unedited copy of the old casual prompt gets the new one (quotes, backticks, paragraphs). Edited prompts stay."""
    casual = (data.get("styles") or {}).get("casual")
    if isinstance(casual, dict) and casual.get("prompt") == OLD_CASUAL_PROMPT:
        casual["prompt"] = _styles.DEFAULT_STYLES["casual"]["prompt"]
        return True
    return False


# the casual prompt shipped with casual_format_v1 (quotes / backticks / paragraphs), before the spoken-code and
# self-correction rules
CASUAL_PROMPT_V1 = (
    "Casual texting style, the way a person types fast in a chat app. All lowercase (including \"i\"). "
    "No period at the end and none between short sentences; keep ? or ! only when they matter. "
    "Minimal punctuation: a comma only where a sentence would be confusing without it. "
    "Drop apostrophes in common contractions (dont, cant, im, thats, lets, ive). "
    "Use texting abbreviations ONLY for phrases the speaker actually said: idk, nvm, tbh, rn, omw, ngl, "
    "imo, btw, omg, brb, idc, ttyl, lmk, fr. Still remove filler sounds (um, uh, er, hmm, \"you know\"). "
    "Do not polish the grammar, and do not shorten single words (write \"you\", not \"u\"). "
    "Never add slang, emoji or words that were not said. "
    "FORMATTING, only around words that were said: when the speaker repeats someone's exact words "
    "(after tell it, tell him the problem, i told him, i said, she asked, he was like), put those exact "
    "words in double quotes; reported speech with \"that\" stays plain (tell him that its down), a "
    "description of how someone felt or acted is not a quote (he was like super confused), and "
    "\"like\" as filler or comparison never starts a quote. Wrap every command, file name with an "
    "extension (main.py, notes.txt), file path and code name in backticks, keeping their exact "
    "spelling; never backtick links or names of programs, products, languages, sites or people "
    "(linux, discord, python, ai, chatgpt). "
    "In a long message with several separate points, start a new paragraph (blank line) only where the "
    "topic changes; keep the sentences of one point together, usually 3 or more per paragraph, never "
    "one paragraph per sentence.")


def _migrate_casual_code(data: dict) -> bool:
    """An unedited copy of the v1 casual prompt gets the current one (spoken code, self-corrections). Edited prompts
    stay. (casual_format_v1 already writes the current default, so an old prompt chains straight through.)"""
    casual = (data.get("styles") or {}).get("casual")
    if isinstance(casual, dict) and casual.get("prompt") == CASUAL_PROMPT_V1:
        casual["prompt"] = _styles.DEFAULT_STYLES["casual"]["prompt"]
        return True
    return False


# the casual and code prompts shipped before the light grammar rule (SYSTEM_PROMPT rule 3 agreement / doubled word /
# a-an fixes): casual opts out of agreement fixes, code limits the fixes to prose
CASUAL_PROMPT_V2 = CASUAL_PROMPT_V1.replace(
    "file path and code name in backticks, keeping their exact "
    "spelling; never backtick",
    "file path, code name and any code the speaker reads out loud in "
    "backticks, keeping their exact spelling and the spoken words; for code read out loud add only the "
    "symbols it needs (parentheses, quotes, dots, =), e.g. print goodbye -> `print(\"goodbye\")`. "
    "Text a program prints or outputs also goes in backticks (it would output `goodbye`). Normal uses "
    "of those words are not code (print the report, log in, i like python); never backtick").replace(
    "Never add slang, emoji or words that were not said. ",
    "Never add slang, emoji or words that were not said. "
    "Self-corrections still apply: after \"wait no\", \"or wait\", \"no wait\", \"sorry\", \"actually\" "
    "or \"i mean\" fixes a mistake, keep only the corrected version and drop the wrong part, the "
    "correction words and any leftover \"or\". ")
CODE_PROMPT_V1 = ("Code/terminal context. Keep the wording literal, do not capitalize the first letter of "
                  "the text, and put no final period.")


def _migrate_grammar(data: dict) -> bool:
    """An unedited casual or code prompt gets the current one (light grammar rule). A casual prompt that is the old
    default plus text the user added at the end keeps that added text after the new default. Other edits stay."""
    st = data.get("styles")
    if not isinstance(st, dict):
        return False
    changed = False
    for name, old in (("casual", CASUAL_PROMPT_V2), ("code", CODE_PROMPT_V1)):
        sd = st.get(name)
        p = sd.get("prompt") if isinstance(sd, dict) else None
        if not isinstance(p, str):
            continue
        if p == old:
            sd["prompt"] = _styles.DEFAULT_STYLES[name]["prompt"]
            changed = True
        elif name == "casual" and p.startswith(old + " "):
            sd["prompt"] = _styles.DEFAULT_STYLES[name]["prompt"] + p[len(old):]
            changed = True
    return changed


MODEL_MAP_KEYS = ("model_prompt", "model_request", "model_reasoning", "model_args")


def _migrate_model_defaults(data: dict) -> bool:
    """Per-model maps are saved whole into config.json, so default entries for newly shipped models never reach an
    existing config. Add each missing default entry (file names compared case-insensitively); entries already in the
    config, edited or not, are never touched. A map that is not an object is left alone."""
    cleanup = data.get("cleanup")
    if not isinstance(cleanup, dict):
        return False
    changed = False
    for key in MODEL_MAP_KEYS:
        default = DEFAULTS["cleanup"].get(key) or {}
        if key not in cleanup:
            cleanup[key] = copy.deepcopy(default)
            changed = changed or bool(default)
            continue
        table = cleanup[key]
        if not isinstance(table, dict):
            log.warning("config: cleanup.%s is not an object - left unchanged", key)
            continue
        have = {str(k).lower() for k in table}
        for fname, val in default.items():
            if fname.lower() not in have:
                table[fname] = copy.deepcopy(val)
                changed = True
    return changed


def _migrate_compute_auto(data: dict) -> bool:
    """stt.compute_type "float16" was the default written into every config.json, so it cannot be told apart from a
    choice: it becomes "auto" once (float16 on 10 GB+ cards, int8_float16 below). Setting float16 again afterwards
    sticks (the marker is recorded). Any other value stays."""
    stt = data.get("stt")
    if isinstance(stt, dict) and stt.get("compute_type") == "float16":
        stt["compute_type"] = "auto"
        return True
    return False


# Languages Voz (NVIDIA Parakeet TDT 0.6B v3) transcribes: the 25 European languages on the model card. Whisper
# users with another language (or "auto") are not moved to Voz, and Settings does not offer Voz for them.
VOZ_LANGUAGES = frozenset(("bg", "hr", "cs", "da", "nl", "en", "et", "fi", "fr", "de", "el", "hu", "it", "lv", "lt",
                           "mt", "pl", "pt", "ro", "sk", "sl", "es", "sv", "ru", "uk"))
VOZ_MARKER = "voz_default_v1"


def voz_supports(language) -> bool:
    return str(language or "").strip().lower() in VOZ_LANGUAGES


def _pre_voz_config(user: dict) -> bool:
    """A config.json written before 1.8 (Voz the default): every 1.7 save has a "migrations" list, and none has an
    explicit stt.engine (the 1.8 marker is not recorded yet). Fresh installs, reset_to_defaults() and install.ps1's
    stub config have no "migrations" list; a file that names an engine keeps it."""
    done = user.get("migrations")
    if not isinstance(done, list) or VOZ_MARKER in done:
        return False
    stt = user.get("stt")
    return not (isinstance(stt, dict) and str(stt.get("engine") or "").strip())


def _keep_whisper_for_now(data: dict) -> None:
    """Update from 1.7: stay on Whisper (its model is on disk) and switch to Voz in the background once the Voz model
    downloaded and works (engines.py). Languages Voz does not know stay on Whisper for good."""
    stt = data.get("stt")
    if not isinstance(stt, dict):
        return
    stt["engine"] = "whisper"
    stt["pending_engine"] = "voz" if voz_supports(stt.get("language", "en")) else ""


MIGRATIONS = {"email_style_v1": _migrate_email_style, "casual_format_v1": _migrate_casual_format,
              "casual_format_v2": _migrate_casual_code, "model_defaults_v1": _migrate_model_defaults,
              "grammar_v1": _migrate_grammar, "compute_auto_v1": _migrate_compute_auto,
              # decided on the raw file in Config._load_locked (the defaults already say "voz" here)
              VOZ_MARKER: lambda data: False}


def apply_migrations(data: dict) -> bool:
    """Run every migration whose marker is not yet recorded; returns True if ``data`` changed."""
    done = data.get("migrations")
    if not isinstance(done, list):
        done = data["migrations"] = []
    changed = False
    for marker, fn in MIGRATIONS.items():
        if marker not in done:
            fn(data)
            done.append(marker)
            changed = True
    return changed


# top-level sections introduced after v1: written into an existing config.json the first time
PERSISTED_KEYS = {"auto_style", "profiles", "process_groups", "styles", "abbreviations", "streaming", "game_mode",
                  "command_mode", "paste_last", "meetings", "transcripts", "assistant", "autocomplete",
                  "updates", "learning"}
# keys added to an existing section after it was persisted: an existing config.json that lacks one is saved once
# (merged with the defaults, nothing else changes) so the new keys show up in the file and are easy to edit
ADDED_SECTION_KEYS = {"command_mode": ("web_search", "searxng_url", "searxng_discover", "searxng_discover_hosts",
                                       "searxng_discover_port", "search_pages", "search_page_chars",
                                       "search_timeout_s")}


def deep_merge(base: dict, over: dict) -> dict:
    out = copy.deepcopy(base)
    for k, v in over.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict) and k not in _MAP_KEYS:
            out[k] = deep_merge(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


# waits between replace attempts while something (antivirus, OneDrive, an editor) briefly holds config.json
SAVE_RETRY_WAITS = (0.05, 0.1, 0.2)
HALF_WRITTEN_WAIT_S = 0.25     # a hand edit that does not parse is read once more after this, before it counts
_MOVEFILE_REPLACE_EXISTING, _MOVEFILE_WRITE_THROUGH = 0x1, 0x8


class ConfigParseError(ValueError):
    """config.json does not parse: a short reason plus the 1-based line and column (None when not known)."""

    def __init__(self, reason: str, line: Optional[int] = None, col: Optional[int] = None):
        super().__init__(reason if line is None else f"{reason} (line {line}, column {col})")
        self.reason, self.line, self.col = reason, line, col


class ConfigNotSaved(RuntimeError):
    """save() refused: config.json does not parse (broken mode) or it changed on disk since it was last read."""


def _sha(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def _json_kind(v: Any) -> str:
    if isinstance(v, list):
        return "a list [ ]"
    if isinstance(v, str):
        return "a string"
    if isinstance(v, bool) or v is None:
        return json.dumps(v)
    return "a number"


def parse_config(raw: bytes) -> dict:
    """config.json bytes -> the user's dict. Raises ConfigParseError for an empty file, text that is not UTF-8,
    a JSON syntax error or a top level that is not an object. A UTF-8 byte order mark (older Notepad) is fine."""
    if not raw.strip():
        raise ConfigParseError("the file is empty", 1, 1)
    try:
        text = raw.decode("utf-8-sig")
    except UnicodeDecodeError as e:
        start = e.start + (3 if raw.startswith(b"\xef\xbb\xbf") else 0)
        line = raw.count(b"\n", 0, start) + 1
        col = start - (raw.rfind(b"\n", 0, start) + 1) + 1
        raise ConfigParseError("it is not valid UTF-8 text", line, col) from None
    try:
        user = json.loads(text)
    except json.JSONDecodeError as e:
        raise ConfigParseError(e.msg, e.lineno, e.colno) from None
    if not isinstance(user, dict):
        raise ConfigParseError(f"the top level must be an object {{ ... }}, not {_json_kind(user)}", 1, 1)
    return user


def _replace_once(src: Path, dst: Path) -> None:
    if os.name == "nt":
        # MoveFileExW with WRITE_THROUGH returns only once the rename is on disk: Windows has no fsync for a
        # folder (os.open cannot open one), so this is how the new directory entry is made durable there.
        k32 = ctypes.WinDLL("kernel32", use_last_error=True)
        k32.MoveFileExW.argtypes = (ctypes.c_wchar_p, ctypes.c_wchar_p, ctypes.c_uint32)
        k32.MoveFileExW.restype = ctypes.c_int
        if not k32.MoveFileExW(str(src), str(dst), _MOVEFILE_REPLACE_EXISTING | _MOVEFILE_WRITE_THROUGH):
            raise ctypes.WinError(ctypes.get_last_error())
        return
    os.replace(src, dst)
    try:
        fd = os.open(dst.parent, os.O_RDONLY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)
    except OSError:
        pass


def _replace(src: Path, dst: Path, before: Optional[Callable[[], None]] = None) -> None:
    """Atomic replace, retried a few times on PermissionError (the target is briefly open elsewhere). ``before``
    runs ahead of every attempt and may raise to stop (save() checks the file was not edited meanwhile)."""
    for wait in (*SAVE_RETRY_WAITS, None):
        if before is not None:
            before()
        try:
            _replace_once(src, dst)
            return
        except PermissionError:
            if wait is None:
                raise
            time.sleep(wait)


class Config:
    """config.json is the source of truth. A file that does not parse is never written over: it stays as it is,
    a copy goes to config.broken-<time>.json, the app runs on the defaults (or the last good values if it broke
    while running) and nothing is written until the file parses again (live reload) or reset_to_defaults() runs.
    Every write first takes over a hand edit made since the last read, so a tray toggle never loses it."""

    def __init__(self, path=CONFIG_PATH):
        self.path = Path(path)
        self._lock = threading.RLock()
        self._callbacks: list[Callable[[dict, dict], None]] = []
        self._status_callbacks: list[Callable[[dict], None]] = []
        self.data: dict[str, Any] = copy.deepcopy(DEFAULTS)
        self._user_keys: set[str] = set()
        self._missing_keys: list[str] = []
        self._synced_hash: Optional[str] = None     # bytes last loaded or written: save() only replaces these
        self._seen_hash: Optional[str] = None       # bytes last looked at, parsed or not: the poll skips them
        self._seen_sig: Optional[tuple] = None      # (mtime_ns, size) of those bytes
        self._ever_loaded = False
        self.broken: Optional[dict] = None          # set while config.json does not parse (see _set_broken)
        self.save_error: Optional[str] = None       # the last save failed: memory has changes the file lacks
        self.reset_at = 0.0                         # time.monotonic() of the last reset_to_defaults()
        with self._lock:
            if not self.path.exists():
                apply_migrations(self.data)   # fresh install: defaults are already current
                self._save_logged()
            elif self._load_locked(at_start=True):
                self._upgrade_locked()
            self._last_status = self.status()

    # ----- access -----
    def get(self, dotted: str, default: Any = None) -> Any:
        cur: Any = self.data
        for part in dotted.split("."):
            if not isinstance(cur, dict) or part not in cur:
                return default
            cur = cur[part]
        return cur

    def __getitem__(self, k):
        return self.data[k]

    def set(self, dotted: str, value: Any, save: bool = True) -> None:
        def fn(d: dict) -> dict:
            cur = d
            parts = dotted.split(".")
            for p in parts[:-1]:
                cur = cur.setdefault(p, {})
            cur[parts[-1]] = value
            return d
        self._commit(fn, save)

    def update(self, new_data: dict) -> None:
        """Deep-merge new_data (full replace for replacements/snippets) and persist."""
        self._commit(lambda d: deep_merge(d, new_data))

    def mutate(self, fn: Callable[[dict], Any]) -> Any:
        """Read-modify-write under the lock: fn edits a deep copy of the data in place, which then replaces it, is
        saved and notified (nothing happens if fn changed nothing or raised). For writers on other threads (the
        edit learner) so a change made meanwhile by Settings or a reload is never lost. Returns fn's result."""
        out: list = []

        def wrap(d: dict) -> dict:
            out.append(fn(d))
            return d
        self._commit(wrap, skip_if_same=True)
        return out[0] if out else None

    def _commit(self, fn: Callable[[dict], dict], save: bool = True, skip_if_same: bool = False) -> None:
        """Apply fn to a copy of the data, save, notify. A hand edit saved since the last read is taken over first
        (the change lands on top of it instead of writing over it). A failed save keeps the change in memory and
        listeners still hear of it; save_error is set and the 2 s poll retries until the file has it too."""
        with self._lock:
            old = copy.deepcopy(self.data)
            self._refresh_locked()
            err: Optional[BaseException] = None
            try:
                new = fn(copy.deepcopy(self.data))
            except Exception as e:                  # nothing is applied; a hand edit taken over is still told
                err, new = e, self.data
            if err is not None or (skip_if_same and new == self.data):
                changed = self.data != old          # only the hand edit came in
            else:
                self.data = new
                changed = True
                if save:
                    self._save_logged()
            snap = copy.deepcopy(self.data) if changed else None
        if changed:
            self._notify(old, snap)
        self._flush_status()
        if err is not None:
            raise err

    # ----- persistence -----
    def load(self) -> bool:
        """Read config.json now (see _load_locked). Listeners are not notified; reload_if_changed() does that."""
        with self._lock:
            ok = self._load_locked()
        self._flush_status()
        return ok

    def _read(self) -> tuple[bytes, tuple]:
        st = self.path.stat()
        return self.path.read_bytes(), (st.st_mtime_ns, st.st_size)

    def _load_locked(self, raw: Optional[bytes] = None, sig: Optional[tuple] = None, at_start: bool = False) -> bool:
        """Parse config.json and take it over; True when it loaded. Migrations run only on a file that parsed.
        A file that does not parse (or cannot be read) puts the config in broken mode instead."""
        if raw is None:
            try:
                raw, sig = self._read()
            except FileNotFoundError:
                return False
            except OSError as e:
                if at_start:            # nothing loaded yet: do not write defaults over a file we could not read
                    self._set_broken(None, f"it could not be read ({e.strerror or e})", None, None, unreadable=True)
                else:
                    log.warning("config.json could not be read (%s); trying again later", e)
                return False
        h = _sha(raw)
        self._seen_hash, self._seen_sig = h, sig
        try:
            user = parse_config(raw)
            data = deep_merge(DEFAULTS, user)
            if _pre_voz_config(user):
                _keep_whisper_for_now(data)
            migrated = apply_migrations(data)
        except ConfigParseError as e:
            self._set_broken(raw, e.reason, e.line, e.col)
            return False
        except Exception as e:      # a migration choking on an odd value: treated like a file that does not parse
            log.exception("config.json could not be applied")
            self._set_broken(raw, f"{type(e).__name__}: {e}", None, None)
            return False
        if self.save_error is not None:
            log.warning("config.json changed on disk while a save was failing; the file's values win")
        if self.broken is not None:
            log.info("config.json parses again; loaded it")
        self.data = data
        self._synced_hash = h
        self._ever_loaded = True
        self.broken = None
        self.save_error = None
        self._user_keys = set(user)
        self._missing_keys = [f"{sec}.{k}" for sec, keys in ADDED_SECTION_KEYS.items()
                              if isinstance(user.get(sec), dict) for k in keys if k not in user[sec]]
        if migrated:
            log.info("config: applied migrations %s", self.data["migrations"])
            self._save_logged()
        return True

    def _upgrade_locked(self) -> None:
        if PERSISTED_KEYS - self._user_keys:
            # upgrade: write newly introduced sections (profiles, styles, ...) into the file so they are editable
            log.info("config: adding new default sections %s", sorted(PERSISTED_KEYS - self._user_keys))
            self._save_logged()
        elif self._missing_keys:
            log.info("config: adding new default keys %s", self._missing_keys)
            self._save_logged()

    def _set_broken(self, raw: Optional[bytes], reason: str, line: Optional[int], col: Optional[int],
                    unreadable: bool = False) -> None:
        # The copy guards the file LocalFlow found at start (it runs on the defaults and a reset would replace
        # it): one per episode, reused across restarts. A file that breaks while running (an edit in progress) is
        # not copied; reset_to_defaults() copies whatever is there before it writes.
        prev = self.broken
        backup = prev.get("backup") if prev else None
        if raw is not None and backup is None and not self._ever_loaded:
            b = self._backup(raw)
            backup = str(b) if b else None
        info = {"path": str(self.path), "backup": backup, "reason": reason, "line": line, "col": col,
                "defaults": not self._ever_loaded, "unreadable": unreadable,
                "hash": _sha(raw) if raw is not None else None}
        if info != self.broken:
            where = f" at line {line}, column {col}" if line else ""
            log.error("config.json does not parse (%s%s): kept as it is, copy: %s; running on %s and not saving "
                      "until it is fixed or reset", reason, where, backup or "none",
                      "the defaults" if info["defaults"] else "the last good values")
        self.broken = info

    def _backup(self, raw: bytes) -> Optional[Path]:
        """Keep the bytes of a config.json that does not parse as <stem>.broken-<time><suffix> next to it. An
        identical copy made earlier (an earlier start) is reused instead of piling up new ones."""
        stem, suffix = self.path.stem, self.path.suffix
        try:
            for p in sorted(self.path.parent.glob(f"{stem}.broken-*{suffix}")):
                try:
                    if p.stat().st_size == len(raw) and p.read_bytes() == raw:
                        return p
                except OSError:
                    continue
            ts = time.strftime("%Y%m%d-%H%M%S")
            dest, n = self.path.with_name(f"{stem}.broken-{ts}{suffix}"), 2
            while dest.exists():
                dest, n = self.path.with_name(f"{stem}.broken-{ts}-{n}{suffix}"), n + 1
            with open(dest, "xb") as f:
                f.write(raw)
                f.flush()
                os.fsync(f.fileno())
            return dest
        except OSError:
            log.exception("could not save a copy of the config.json that does not parse")
            return None

    def _refresh_locked(self) -> bool:
        """Take over config.json if its bytes changed since we last looked. True when it loaded."""
        try:
            raw, sig = self._read()
        except FileNotFoundError:
            return False
        except OSError as e:
            if self.broken is not None and self.broken.get("unreadable"):
                return self._load_locked(at_start=True)
            log.warning("config.json could not be read (%s); trying again later", e)
            return False
        h = _sha(raw)
        if h == self._seen_hash and not (self.broken and self.broken.get("unreadable")):
            self._seen_sig = sig
            return False
        try:
            parse_config(raw)
        except ConfigParseError:
            # an editor may be halfway through writing (truncated, then filled): look again a moment later
            time.sleep(HALF_WRITTEN_WAIT_S)
            try:
                raw, sig = self._read()
            except OSError:
                pass
        was_broken = self.broken is not None
        loaded = self._load_locked(raw, sig)
        if loaded and was_broken:
            self._upgrade_locked()      # the start-up upgrade save was skipped while the file did not parse
        return loaded

    def save(self) -> None:
        """Write the data: temp file, flush + fsync, then an atomic replace (retried while the file is briefly held).
        Raises ConfigNotSaved while config.json does not parse, or when the file changed on disk since it was last
        read or written (a hand edit would be lost; set() / update() / mutate() take such an edit over first)."""
        with self._lock:
            if self.broken is not None:
                raise ConfigNotSaved("config.json does not parse; fix it or reset it to the defaults first")
            text = json.dumps(self.data, indent=2, ensure_ascii=False)
            raw = text.replace("\n", os.linesep).encode("utf-8")      # same bytes the old text-mode write gave
            tmp = self.path.with_suffix(".tmp")
            try:
                with open(tmp, "wb") as f:
                    f.write(raw)
                    f.flush()
                    os.fsync(f.fileno())
                _replace(tmp, self.path, self._check_unchanged_locked)
            except BaseException:
                try:
                    tmp.unlink()
                except OSError:
                    pass
                raise
            st = self.path.stat()
            self._synced_hash = self._seen_hash = _sha(raw)
            self._seen_sig = (st.st_mtime_ns, st.st_size)

    def _check_unchanged_locked(self) -> None:
        """Raise ConfigNotSaved when config.json holds other bytes than the ones last loaded or written."""
        try:
            cur = self.path.read_bytes()
        except FileNotFoundError:
            return                              # deleted: writing it again loses nothing
        if _sha(cur) != self._synced_hash:
            raise ConfigNotSaved("config.json changed on disk since it was last read")

    def _save_logged(self) -> bool:
        """Save, but a locked config.json (antivirus, OneDrive, an editor) must not skip applying the change: it
        stays in memory, save_error says so and reload_if_changed() retries. While the file does not parse the
        change applies in memory only. True when the file was written."""
        if self.broken is not None:
            log.info("config.json does not parse: the change applies now but is not written to the file")
            return False
        try:
            self.save()
        except Exception as e:
            if self.save_error is None:
                log.exception("saving config failed - the change applies now; retrying every few seconds")
            self.save_error = str(e) or type(e).__name__
            return False
        if self.save_error is not None:
            log.info("config saved after an earlier failure")
            self.save_error = None
        return True

    def reload_if_changed(self) -> bool:
        """The app's 2 s timer: take over a hand edit of config.json (or a fix of one that did not parse) and retry
        a save that failed. Returns True when new values were loaded and listeners told."""
        with self._lock:
            try:
                st = self.path.stat()
                sig = (st.st_mtime_ns, st.st_size)
            except OSError:
                sig = None
            unreadable = bool(self.broken and self.broken.get("unreadable"))
            old = snap = None
            if sig is not None and (sig != self._seen_sig or unreadable):
                old = copy.deepcopy(self.data)
                if self._refresh_locked() and self.data != old:
                    snap = copy.deepcopy(self.data)
            if self.save_error is not None and self.broken is None:
                self._save_logged()
        if snap is not None:
            log.info("config reloaded from disk")
            self._notify(old, snap)
        self._flush_status()
        return snap is not None

    def reset_to_defaults(self) -> str:
        """Settings > "Reset to defaults": keep a copy of what config.json holds now (unless an identical one
        exists), then write and use the defaults. Returns "saved"; "unsaved" when the defaults apply now but
        writing failed (save_error is set and the poll retries); "no_copy" when no copy could be made or the file
        could not be read (nothing changed)."""
        with self._lock:
            try:
                raw = self.path.read_bytes()
            except FileNotFoundError:
                raw = None
            except OSError:
                log.exception("reset to defaults: config.json could not be read; nothing changed")
                return "no_copy"
            if raw is not None and self._backup(raw) is None:
                return "no_copy"
            old = copy.deepcopy(self.data)
            self.data = copy.deepcopy(DEFAULTS)
            apply_migrations(self.data)
            self.broken = None
            self.reset_at = time.monotonic()
            self._ever_loaded = True
            self._user_keys, self._missing_keys = set(DEFAULTS), []
            self._synced_hash = _sha(raw) if raw is not None else None     # the bytes just copied may be replaced
            self._seen_hash = self._synced_hash     # and they are not a hand edit for the poll to take over
            try:
                st = self.path.stat()
                self._seen_sig = (st.st_mtime_ns, st.st_size)
            except OSError:
                self._seen_sig = None
            ok = self._save_logged()
            log.info("config reset to the defaults (saved: %s)", ok)
            snap = copy.deepcopy(self.data)
        self._notify(old, snap)
        self._flush_status()
        return "saved" if ok else "unsaved"

    # ----- change notification -----
    def on_change(self, cb: Callable[[dict, dict], None]) -> None:
        """cb(old_data, new_data) - called on whichever thread changed the config. Both are snapshots."""
        self._callbacks.append(cb)

    def _notify(self, old: dict, new: Optional[dict] = None) -> None:
        if new is None:
            with self._lock:
                new = copy.deepcopy(self.data)
        for cb in list(self._callbacks):
            try:
                cb(old, new)
            except Exception:
                log.exception("config callback failed")

    def status(self) -> dict:
        """{"broken": None or {path, backup, reason, line, col, defaults, unreadable, hash}, "save_error": None or
        str}. broken: config.json does not parse (or could not be read at start); "defaults" says the app runs on
        the defaults rather than the last good values. save_error: the last save failed and is being retried."""
        with self._lock:
            return {"broken": copy.deepcopy(self.broken), "save_error": self.save_error}

    def on_status(self, cb: Callable[[dict], None]) -> None:
        """cb(status()) whenever it changes - on whichever thread changed it, never with the lock held."""
        self._status_callbacks.append(cb)

    def _flush_status(self) -> None:
        with self._lock:
            st = self.status()
            if st == self._last_status:
                return
            self._last_status = st
        for cb in list(self._status_callbacks):
            try:
                cb(st)
            except Exception:
                log.exception("config status callback failed")
