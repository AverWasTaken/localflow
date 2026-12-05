# LocalFlow dev build with the experimental Voz speech engine.
# Uses its own data folder (..\localflow-voz-data) and its own single-instance name, so it never reads or changes
# the installed LocalFlow's %APPDATA%\LocalFlow. Refuses to start while the installed LocalFlow runs (same hotkey).
$ErrorActionPreference = 'Stop'
$root = $PSScriptRoot
$data = Join-Path (Split-Path $root -Parent) 'localflow-voz-data'
$env:LOCALFLOW_HOME = $data
$env:LOCALFLOW_INSTANCE = 'VozDev'
New-Item -ItemType Directory -Force $data | Out-Null

function Say($text) {
    Add-Type -AssemblyName PresentationFramework
    [System.Windows.MessageBox]::Show($text, 'LocalFlow (Voz dev)') | Out-Null
}

$installed = Join-Path $env:LOCALAPPDATA 'Programs\LocalFlow'
$running = Get-CimInstance Win32_Process -Filter "Name='pythonw.exe' OR Name='python.exe'" |
    Where-Object { $_.ExecutablePath -and $_.ExecutablePath.StartsWith($installed, 'OrdinalIgnoreCase') -and $_.CommandLine -match '-m\s+localflow' }
# the instance pipe of a LocalFlow started without LOCALFLOW_INSTANCE (the installed copy): visible even when that copy
# runs elevated from its logon task and its command line can't be read from here
$prodPipe = [IO.Directory]::GetFiles('\\.\pipe\') -contains '\\.\pipe\LocalFlow_Instance'
if ($running -or $prodPipe) {
    Say "The installed LocalFlow is running. Quit it first (tray icon > Quit): both use the same hotkey."
    exit 1
}

$cfg = Join-Path $data 'config.json'
if (-not (Test-Path $cfg)) {
    # first run: Voz on, the rest of the speech settings like the installed copy; the cleanup model is the installed
    # copy's file (only read), on its own port so it never meets the installed llama-server on 8765
    $seed = [ordered]@{
        stt = [ordered]@{ engine = 'voz'; voz_ep = 'auto'; model = 'large-v3-turbo'; device = 'cuda'
                          compute_type = 'auto'; language = 'en'; beam_size = 1; cpu_fallback_model = 'small.en' }
        cleanup = [ordered]@{ model_path = (Join-Path $installed 'models\LFM3-1.7B-LocalFlow-r1e3-Q8_0.gguf')
                              server_exe = (Join-Path $installed 'bin\llama\llama-server.exe'); port = 8775; ctx = 8192 }
        updates = [ordered]@{ check_on_launch = $false }
    }
    [System.IO.File]::WriteAllText($cfg, ($seed | ConvertTo-Json -Depth 5), (New-Object System.Text.UTF8Encoding $false))
}

$py = Join-Path $root '.venv\Scripts\pythonw.exe'
if (-not (Test-Path $py)) { Say "Missing $py"; exit 1 }
Start-Process -FilePath $py -ArgumentList '-m', 'localflow' -WorkingDirectory $root
