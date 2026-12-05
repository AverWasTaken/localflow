# Contributing to LocalFlow

Thanks for your interest in LocalFlow. Bug reports, fixes, new styles and documentation improvements are all welcome.

By taking part you agree to follow the [Code of Conduct](CODE_OF_CONDUCT.md). Security problems go through private
reporting, not public issues: see [SECURITY.md](SECURITY.md).

## Reporting bugs and asking for features

Use the [issue templates](https://github.com/AverWasTaken/localflow/issues/new/choose). For bugs, include your Windows
version, GPU and driver version, the LocalFlow version, and the relevant part of `%APPDATA%\LocalFlow\localflow.log`
(tray > Open log). Read the log before you paste it: it can contain text you dictated.

## Development setup

LocalFlow is a Python 3.12 app for Windows 10/11. The default speech engine, Voz, runs in a small Node.js helper
(`voz/voz_server.mjs`, Node.js 20 or newer). An NVIDIA GPU is needed for the AI cleanup model, but not to run the unit
tests.

The easiest way to get a working dev copy is the same script the installer uses. It downloads a pinned uv, Python
3.12, the Python packages, a portable Node.js and the Voz npm packages, llama.cpp and the cleanup model into the repo
folder (the app downloads the Voz speech model into `models\voz` on its first start):

```powershell
git clone https://github.com/AverWasTaken/localflow
cd localflow
powershell -ExecutionPolicy Bypass -File install.ps1 -NoTask -NoStart
```

`-NoTask` skips the startup task (and the admin prompt), `-NoStart` skips launching the app at the end. Add
`-SkipModel` to skip the 1.4 GB cleanup model (the app then downloads it on first start).

If you only want to work on code and run the unit tests, a plain virtual environment is enough:

```powershell
py -3.12 -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
```

To run Voz from such a copy, install its packages with `npm ci --omit=dev` in `voz` (LocalFlow uses `node\node.exe`
if it exists, otherwise a Node.js on your PATH or in the usual install folders), or switch the engine to Whisper in
Settings > General > Speech recognition.

Run the app from source with:

```powershell
.venv\Scripts\python.exe -m localflow
```

If an installed copy of LocalFlow is running, stop it first (tray > Quit, or `scripts\stop.ps1`) so the two copies do
not both grab the hotkey. Set `LOCALFLOW_HOME` to another folder to give a dev copy its own settings, history and logs
instead of `%APPDATA%\LocalFlow` (note that `uninstall.ps1 -Purge` still deletes `%APPDATA%\LocalFlow`).

## Running the tests

```powershell
.venv\Scripts\python.exe -m unittest discover -s tests -p "test_unit_*.py"
```

The unit tests are offline and touch no real window, microphone or GPU. A few streaming tests generate speech clips
with Windows SAPI on first run and skip if the voices are missing.

Other tests in `tests/` need more setup and some of them affect your desktop:

- `tests\test_cleanup.py` and `tests\test_e2e.py` start their own llama-server on port 8799 and need the GPU build
  of llama.cpp and a model.
- `tests\test_hotkey_integration.py` sends real keystrokes to your desktop and needs LocalFlow stopped. Do not run it
  while you are working in other windows.
- `tests\test_mic.py` opens your real microphone for a few seconds.

## Pull requests

1. Fork the repo and create a branch from `main`.
2. Keep the change focused: one fix or feature per pull request.
3. Add or update unit tests for behaviour changes, and run the unit test suite before you push.
4. Update `README.md` if you change something users see (settings, hotkeys, styles), and add a line to
   `CHANGELOG.md` under a new "Unreleased" heading.
5. Never commit dictation text, history databases, logs or model files.
6. Open the pull request and fill in the template.

## Releasing

1. Set `__version__` in `localflow/__init__.py` to the new version (for example `1.3.0`) and add a `CHANGELOG.md`
   entry for it.
2. Commit, then push a matching tag: `git tag v1.3.0` and `git push origin v1.3.0`.
3. GitHub Actions (`.github/workflows/release.yml`) checks that the tag matches `__version__`, builds
   `LocalFlow-Setup-1.3.0.exe` and attaches it to the GitHub release (it creates the release if there is none). The
   build needs the `DESERT_ANT_API_KEY` repository secret: `installer\build.ps1 -RequireVozKey` writes it to
   `voz\api-key.txt` for the setup program, deletes that file afterwards, and fails when the secret is missing. Never
   commit the key (`voz/api-key.txt` is in `.gitignore`). A local `installer\build.ps1` run without
   `DESERT_ANT_API_KEY` set builds a setup program without the key, for testing only.
4. Installed copies find the new release by themselves (shortly after start and every 4 hours) and offer to update.
   They only offer a published release (not draft or prerelease) that already has its `LocalFlow-Setup-<version>.exe`
   attached.

The AI cleanup model is downloaded from the release named by `MODEL_RELEASE_TAG` in `localflow/modeldl.py` (and
`$ModelTag` in `install.ps1`). It stays on the release it was uploaded to; a new release doesn't need to carry it.

## License

By contributing, you agree that your contributions are licensed under the [MIT License](LICENSE).
