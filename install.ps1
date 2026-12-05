# LocalFlow installer: Python + venv + deps + Voz runtime + llama.cpp server + cleanup model + autostart task.
# The Windows setup program (LocalFlow-Setup-x.y.z.exe) runs this script; you can also run it by hand from a
# normal PowerShell:  powershell -ExecutionPolicy Bypass -File install.ps1
# Safe to run again: it repairs whatever is missing and skips what is already in place.
# Flags:
#   -NoStart       don't launch LocalFlow at the end
#   -SkipModel     don't download the AI cleanup model (about 1.4 GB); LocalFlow then downloads it on its first start
#   -WithQwen      also download Qwen3.5-4B Q8_0 (about 4.5 GB), the previous cleanup model (pick it in the tray menu)
#   -NoTask        don't register the "LocalFlow" startup task (no admin prompt)
#   -SkipTts       don't install the voice that reads command-mode answers aloud (about 10 GB; NVIDIA GPU only)
#   -VozRuntimeOnly install only Node.js and the Voz packages
#   -PauseOnError  on failure, wait for Enter before the window closes
# Everything is logged to install.log next to this script. Exit code 0 = success.
param([switch]$NoStart, [switch]$SkipModel, [switch]$WithQwen, [switch]$NoTask, [switch]$SkipTts, [switch]$PauseOnError, [switch]$VozRuntimeOnly)

$ErrorActionPreference = 'Stop'
$ProgressPreference = 'SilentlyContinue'   # the progress bar makes Invoke-WebRequest very slow in Windows PowerShell
[Net.ServicePointManager]::SecurityProtocol = [Net.ServicePointManager]::SecurityProtocol -bor [Net.SecurityProtocolType]::Tls12
$root = $PSScriptRoot
Set-Location -LiteralPath $root
. (Join-Path $root 'scripts\lfcommon.ps1')

# ---------------------------------------------------------------- pinned downloads (sha256 from the release pages)
$UvVersion = '0.13.7'
$UvAsset   = 'uv-x86_64-pc-windows-msvc.zip'
$UvSha256  = '0cdc5b38fe5a8168ed6a25814f5ba43c21d313dd3187314fccb37b7cec46e021'
$LlamaTag  = 'b12211'
$LlamaAssets = [ordered]@{
    'llama-b12211-bin-win-cuda-13.5-x64.zip' = 'dc396a25a42729178d991d3913e6fd3619cfb446f6af0937bdec5d03e5375b56'
    'cudart-llama-bin-win-cuda-13.5-x64.zip' = 'c2bf4cc202bfbaaa7a0b75f5082457c3811326947bb216059b72839d844e9cba'
}
# default cleanup model: the LocalFlow fine-tune, a release asset of this repo (same pin as localflow/modeldl.py)
$ModelTag    = 'v1.2.0'
$ModelFile   = 'LFM3-1.7B-LocalFlow-r1e3-Q6_K.gguf'
$ModelSha256 = '556e26342e0fea2ee3ca7e123c366cab7a7d829b1f997271125568cd644da8d7'
$ModelUrl    = "https://github.com/AverWasTaken/localflow/releases/download/$ModelTag/$ModelFile"
# the default up to 1.7.4 (Q8_0 of the same model): an install that has it keeps it, setup does not fetch Q6_K next to
# it (the app's Cleanup model picker offers the switch)
$OldModelFile = 'LFM3-1.7B-LocalFlow-r1e3-Q8_0.gguf'
$QwenRepo = 'unsloth/Qwen3.5-4B-GGUF'     # optional (-WithQwen)
$QwenFile = 'Qwen3.5-4B-Q8_0.gguf'
$NodeVersion = 'v22.23.5'
$NodeAsset = "node-$NodeVersion-win-x64"
$NodeSha256 = '4a191082e9706866830379d577d2cc8a50c776fcd9436a8d061b063ed0d9a0e3'
if ($env:LOCALFLOW_TEST_BAD_SHA256 -eq '1') {   # test hook: makes every checksum check fail
    $UvSha256 = '0' * 64
    $NodeSha256 = '0' * 64
    $ModelSha256 = '0' * 64
    foreach ($k in @($LlamaAssets.Keys)) { $LlamaAssets[$k] = '0' * 64 }
}

$log = Join-Path $root 'install.log'
$binDir = Join-Path $root 'bin'
$uvCache = Join-Path $root '.uv-cache'
$npmCache = Join-Path $root '.npm-cache'
$nodeDir = Join-Path $root 'node'
$node = Join-Path $nodeDir 'node.exe'
$npm = Join-Path $nodeDir 'node_modules\npm\bin\npm-cli.js'
$vozDir = Join-Path $root 'voz'
$vozStamp = Join-Path $vozDir 'node_modules\.localflow-lock-hash'

function Step($m) { Write-Host "`n==> $m" -ForegroundColor Cyan }
function Warn($m) { Write-Host "WARNING: $m" -ForegroundColor Yellow }

# Runs a program, copies its output (stdout + stderr) into the console and the log, throws on a non-zero exit.
function Invoke-Logged([string]$Exe, [string[]]$Arguments, [string]$What) {
    $prev = $ErrorActionPreference; $ErrorActionPreference = 'Continue'
    try {
        & $Exe @Arguments 2>&1 | ForEach-Object { Write-Host "$_" }
        $code = $LASTEXITCODE
    } finally { $ErrorActionPreference = $prev }
    if ($code -ne 0) { throw "$What failed (exit code $code). See the messages above." }
}

# Same, but leaves the output alone so progress bars work (used for the big downloads).
function Invoke-Direct([string]$Exe, [string[]]$Arguments, [string]$What) {
    $prev = $ErrorActionPreference; $ErrorActionPreference = 'Continue'
    try {
        & $Exe @Arguments
        $code = $LASTEXITCODE
    } finally { $ErrorActionPreference = $prev }
    if ($code -ne 0) { throw "$What failed (exit code $code)." }
}

# Downloads to <dest>.part, checks the sha256, then renames to <dest>.
function Get-Verified([string]$Url, [string]$Dest, [string]$Sha256) {
    $part = "$Dest.part"
    $name = [IO.Path]::GetFileName($Dest)
    $curl = Join-Path $env:SystemRoot 'System32\curl.exe'
    $ok = $false
    for ($i = 1; $i -le 3 -and -not $ok; $i++) {
        if (Test-Path -LiteralPath $part) { Remove-Item -LiteralPath $part -Force }
        try {
            Write-Host "Downloading $name"
            if (Test-Path $curl) {
                Invoke-Direct $curl @('-L', '--fail', '--retry', '3', '--retry-delay', '2', '--progress-bar', '-o', $part, $Url) 'curl'
            } else {
                Invoke-WebRequest -Uri $Url -OutFile $part -UseBasicParsing
            }
            $ok = $true
        } catch {
            Warn "download attempt $i of 3 failed: $($_.Exception.Message)"
            if ($i -lt 3) { Start-Sleep -Seconds 3 }
        }
    }
    if (-not $ok) { throw "Could not download $Url. Check your internet connection and run setup again." }
    $hash = (Get-FileHash -LiteralPath $part -Algorithm SHA256).Hash.ToLowerInvariant()
    if ($hash -ne $Sha256.ToLowerInvariant()) {
        Remove-Item -LiteralPath $part -Force
        throw "Checksum mismatch for $name (expected $Sha256, got $hash). The download was damaged or changed upstream; run setup again."
    }
    Move-Item -LiteralPath $part -Destination $Dest -Force
}

function Expand-Zip([string]$Zip, [string]$Dest) {
    New-Item -ItemType Directory -Force $Dest | Out-Null
    $tar = Join-Path $env:SystemRoot 'System32\tar.exe'
    if (Test-Path $tar) { Invoke-Logged $tar @('-xf', $Zip, '-C', $Dest) "Unpacking $([IO.Path]::GetFileName($Zip))" }
    else { Expand-Archive -LiteralPath $Zip -DestinationPath $Dest -Force }
}

function Test-NodeVersion([string]$Exe) {
    if (-not (Test-Path -LiteralPath $Exe -PathType Leaf)) { return $false }
    try { $version = & $Exe --version 2>$null }
    catch { return $false }
    return $LASTEXITCODE -eq 0 -and $version -eq $NodeVersion
}

function Test-VozPackages {
    return (Test-Path -LiteralPath $vozStamp -PathType Leaf) -and
           [IO.File]::ReadAllText($vozStamp).Trim() -eq $vozLockHash
}

function Install-VozRuntime {
    if ((Test-Path -LiteralPath $npm -PathType Leaf) -and (Test-NodeVersion $node)) {
        Write-Host "Node.js $NodeVersion`: ok"
    } else {
        Step "Installing Node.js $NodeVersion for Voz"
        $stage = Join-Path $root ('node.new-' + [guid]::NewGuid().ToString('N'))
        $zip = Join-Path $stage "$NodeAsset.zip"
        $unpacked = Join-Path $stage $NodeAsset
        $previous = Join-Path $stage 'previous'
        New-Item -ItemType Directory -Path $stage | Out-Null
        $installed = $false
        try {
            Get-Verified "https://nodejs.org/dist/$NodeVersion/$NodeAsset.zip" $zip $NodeSha256
            Expand-Zip $zip $stage
            if (-not (Test-NodeVersion (Join-Path $unpacked 'node.exe')) -or
                -not (Test-Path -LiteralPath (Join-Path $unpacked 'node_modules\npm\bin\npm-cli.js') -PathType Leaf)) {
                throw 'The downloaded Node.js archive is missing the expected Node.js version or npm.'
            }
            if (Test-Path -LiteralPath $nodeDir) {
                Move-Item -LiteralPath $nodeDir -Destination $previous
            }
            try {
                Move-Item -LiteralPath $unpacked -Destination $nodeDir
                $installed = $true
            } catch {
                if (Test-Path -LiteralPath $previous) {
                    Move-Item -LiteralPath $previous -Destination $nodeDir
                }
                throw
            }
        } finally {
            if ($installed -or -not (Test-Path -LiteralPath $previous)) {
                Remove-Item -LiteralPath $stage -Recurse -Force
            }
        }
    }

    if (Test-VozPackages) {
        Write-Host 'Voz packages: ok'
        return
    }

    Step 'Installing Voz packages'
    $savedPath = $env:PATH
    Push-Location -LiteralPath $vozDir
    try {
        $env:PATH = "$nodeDir;$savedPath"
        Invoke-Logged $node @($npm, 'ci', '--omit=dev', '--no-audit', '--no-fund', '--cache', $npmCache) 'Installing Voz packages'
        [IO.File]::WriteAllText($vozStamp, $vozLockHash)
        Remove-Item -LiteralPath $npmCache -Recurse -Force -ErrorAction SilentlyContinue
    } finally {
        $env:PATH = $savedPath
        Pop-Location
    }
}

function Get-FreeGB([string]$Path) {
    try { [math]::Round((New-Object IO.DriveInfo ([IO.Path]::GetPathRoot($Path))).AvailableFreeSpace / 1GB, 1) }
    catch { return [double]::MaxValue }
}

# Build tag of an installed llama-server ("b12211"), from VERSION or from `llama-server --version`.
function Get-LlamaBuild([string]$Dir) {
    $verFile = Join-Path $Dir 'VERSION'
    $exe = Join-Path $Dir 'llama-server.exe'
    if (-not (Test-Path $exe)) { return '' }
    if (Test-Path $verFile) { return (Get-Content -LiteralPath $verFile -Raw).Trim() }
    $prev = $ErrorActionPreference; $ErrorActionPreference = 'Continue'
    try { $out = (& $exe --version 2>&1 | ForEach-Object { "$_" }) -join "`n" } catch { $out = '' }
    finally { $ErrorActionPreference = $prev }
    # newer builds print "version: 0.9.0-dev (build 12211, ...)", older ones "version: 11381 (...)"
    if ($out -match '\(build (\d+)') { return "b$($Matches[1])" }
    if ($out -match 'version:\s*(\d+)\s*\(') { return "b$($Matches[1])" }
    return ''
}

function Install-LocalFlow {
    # ------------------------------------------------------------ prerequisites
    Step 'Checking prerequisites'
    $os = [Environment]::OSVersion.Version
    if ($os.Major -lt 10 -or -not [Environment]::Is64BitOperatingSystem) {
        throw 'LocalFlow needs 64-bit Windows 10 or 11.'
    }
    Write-Host "Windows $($os.Major).$($os.Minor).$($os.Build): ok"
    Write-Host "Install folder: $root"

    $script:hasGpu = $false
    $script:gpuMb = 0
    $smi = (Get-Command nvidia-smi -ErrorAction SilentlyContinue).Source
    if (-not $smi -and (Test-Path "$env:SystemRoot\System32\nvidia-smi.exe")) { $smi = "$env:SystemRoot\System32\nvidia-smi.exe" }
    if ($smi) {
        $prev = $ErrorActionPreference; $ErrorActionPreference = 'Continue'
        $info = & $smi --query-gpu=name,driver_version,memory.total --format=csv,noheader 2>$null
        $smiExit = $LASTEXITCODE
        $ErrorActionPreference = $prev
        if ($smiExit -eq 0 -and $info) {
            $script:hasGpu = $true
            $first = ($info | Select-Object -First 1).Split(',') | ForEach-Object { $_.Trim() }
            Write-Host "GPU: $($first[0]), driver $($first[1]), $($first[2])"
            $drv = 0
            if ([int]::TryParse(($first[1].Split('.')[0]), [ref]$drv) -and $drv -lt 580) {
                Warn "driver $($first[1]) is older than 580. The CUDA 13 llama.cpp build needs driver 580 or newer; update it from nvidia.com/drivers or the cleanup model will fall back to the CPU (or fail to load)."
            }
            $mb = 0
            if ([int]::TryParse(($first[2] -replace '[^\d]', ''), [ref]$mb)) { $script:gpuMb = $mb }
            if ($mb -gt 0 -and $mb -lt 5500) {
                Warn "Only $($first[2]) of VRAM detected. The speech and AI cleanup models share it with Windows and other programs. If loading fails, check the speech engine status in Settings."
            }
        }
    }
    if (-not $script:hasGpu) {
        Warn 'No NVIDIA GPU / driver found (nvidia-smi is missing or failed).'
        Write-Host '  Voz can run on the CPU. In a fresh config, AI cleanup starts off and basic cleanup handles fillers and punctuation.'
    }

    $venvPy = Join-Path $root '.venv\Scripts\python.exe'
    $gguf = Join-Path $root "models\$ModelFile"
    $oldGguf = Join-Path $root "models\$OldModelFile"
    $haveModel = (Test-Path $gguf) -or (Test-Path $oldGguf)
    $qwenGguf = Join-Path $root "models\$QwenFile"
    $llamaDir = Join-Path $binDir 'llama'
    # rough free-space need in GB (downloads + unpacked size)
    $need = 0.5
    if (-not ((Test-Path -LiteralPath $npm -PathType Leaf) -and (Test-NodeVersion $node))) { $need += 0.2 }
    if (-not (Test-VozPackages)) { $need += 0.5 }  # unpacked packages and npm's download cache
    # Reserve space for the speech model LocalFlow downloads on first use.
    $need += 0.4
    if (-not (Test-Path $venvPy)) { $need += 4 } else { $need += 1 }
    if ((Get-LlamaBuild $llamaDir) -ne $LlamaTag) { $need += 2 }
    if (-not $SkipModel -and -not $haveModel) { $need += 1.5 }
    if ($WithQwen -and -not (Test-Path $qwenGguf)) { $need += 5 }
    $ttsReady = (Test-Path (Join-Path $root '.venv-tts\localflow-tts.txt')) -and
                (Test-Path (Join-Path $root 'models\tts\Qwen3-TTS-12Hz-0.6B-CustomVoice\model.safetensors'))
    # spoken answers are optional: too little space for them skips them instead of failing the whole setup
    # the voice keeps ~2.6 GB of VRAM on top of the speech + cleanup models: only on 10 GB+ cards
    $script:ttsSmallGpu = $script:hasGpu -and $script:gpuMb -gt 0 -and $script:gpuMb -lt 10000
    $needTts = if ($script:hasGpu -and -not $script:ttsSmallGpu -and -not $SkipTts -and -not $ttsReady) { 10 } else { 0 }
    $rootDrive = [IO.Path]::GetPathRoot($root)
    $free = Get-FreeGB $root
    Write-Host "Free space on ${rootDrive}: $free GB (need about $need GB)"
    if ($free -lt $need) { throw "Not enough free disk space on $rootDrive ($free GB free, about $need GB needed). Free up some space and run setup again." }
    $script:ttsNoSpace = $false
    if ($needTts -gt 0) {
        if ($free -lt $need + $needTts) {
            $script:ttsNoSpace = $true
            Warn "Spoken answers need about $needTts GB more ($free GB free, about $($need + $needTts) GB in total); skipping them. Free up space and run scripts\install-tts.ps1 later."
        } else { Write-Host "Spoken answers (voice for command-mode answers): about $needTts GB more" }
    }


    # ------------------------------------------------------------ uv (pinned, private copy)
    $uvDir = Join-Path $binDir 'uv'
    $uv = Join-Path $uvDir 'uv.exe'
    $uvOk = $false
    if (Test-Path $uv) {
        $prev = $ErrorActionPreference; $ErrorActionPreference = 'Continue'
        $uvVer = "$(& $uv --version 2>&1)"
        $ErrorActionPreference = $prev
        $uvOk = $uvVer -match "^uv $([regex]::Escape($UvVersion))( |$)"
    }
    if ($uvOk) { Write-Host "uv $UvVersion`: ok" }
    else {
        Step "Downloading uv $UvVersion (Python package manager)"
        New-Item -ItemType Directory -Force $binDir | Out-Null
        $zip = Join-Path $binDir $UvAsset
        Get-Verified "https://github.com/astral-sh/uv/releases/download/$UvVersion/$UvAsset" $zip $UvSha256
        $tmp = Join-Path $binDir 'uv.new'
        if (Test-Path $tmp) { Remove-Item -Recurse -Force $tmp }
        Expand-Zip $zip $tmp
        Remove-Item -LiteralPath $zip -Force
        $found = Get-ChildItem -LiteralPath $tmp -Recurse -Filter 'uv.exe' | Select-Object -First 1
        if (-not $found) { throw 'uv.exe was not found in the downloaded archive.' }
        if (Test-Path $uvDir) { Remove-Item -Recurse -Force $uvDir }
        New-Item -ItemType Directory -Force $uvDir | Out-Null
        Get-ChildItem -LiteralPath $found.DirectoryName -File | Move-Item -Destination $uvDir -Force
        Remove-Item -Recurse -Force $tmp
    }

    # keep uv's Python, cache and settings inside the install folder
    $env:UV_PYTHON_INSTALL_DIR = Join-Path $root 'python'
    $env:UV_PYTHON_PREFERENCE = 'only-managed'
    $env:UV_PYTHON_DOWNLOADS = 'automatic'
    $env:UV_PYTHON_INSTALL_BIN = '0'
    $env:UV_PYTHON_INSTALL_REGISTRY = '0'
    $env:UV_CACHE_DIR = $uvCache
    $env:UV_NO_PROGRESS = '1'

    # ------------------------------------------------------------ python env
    # uv keeps a link (junction) python\cpython-3.12-windows-x86_64-none -> cpython-3.12.<n>-windows-x86_64-none
    # and the venv's pyvenv.cfg points at it. Clear out what an interrupted run may have left in its place.
    $pyLink = Join-Path $env:UV_PYTHON_INSTALL_DIR 'cpython-3.12-windows-x86_64-none'
    $linkItem = Get-Item -LiteralPath $pyLink -Force -ErrorAction SilentlyContinue
    if ($linkItem) {
        if (-not ($linkItem.Attributes -band [IO.FileAttributes]::ReparsePoint)) {
            if (@(Get-ChildItem -LiteralPath $pyLink -Force).Count -gt 0) {
                throw "$pyLink should be a link made by uv but is a folder with files in it. Delete that folder and run setup again."
            }
            Warn "Removing the empty folder $pyLink (uv makes a link there)."
            [IO.Directory]::Delete($pyLink, $false)
        } else {
            $linkTarget = @($linkItem.Target)[0]
            if ($linkTarget -and -not [IO.Path]::IsPathRooted($linkTarget)) { $linkTarget = Join-Path $env:UV_PYTHON_INSTALL_DIR $linkTarget }
            if (-not $linkTarget -or -not [IO.Directory]::Exists($linkTarget)) {
                Warn "Removing the broken Python link $pyLink (it points to a folder that is gone)."
                [IO.Directory]::Delete($pyLink, $false)   # removes only the link, never what it points to
            }
        }
    }
    Step 'Installing Python 3.12 (private copy; skipped if already there)'
    Invoke-Logged $uv @('python', 'install', '3.12') 'Installing Python 3.12'

    if (Test-Path $venvPy) {
        $prev = $ErrorActionPreference; $ErrorActionPreference = 'Continue'
        & $venvPy -c 'import sys' 2>$null
        $venvOk = ($LASTEXITCODE -eq 0)
        $ErrorActionPreference = $prev
        if (-not $venvOk) {
            Warn 'The existing .venv is broken (its Python is gone); recreating it.'
            Remove-Item -Recurse -Force (Join-Path $root '.venv')
        }
    }
    if (-not (Test-Path $venvPy)) {
        Step 'Creating the Python 3.12 environment'
        Invoke-Logged $uv @('venv', '--python', '3.12', (Join-Path $root '.venv')) 'Creating the Python environment'
    } else { Write-Host 'Python environment: ok' }

    Step 'Installing Python packages (about 3 GB the first time)'
    Invoke-Logged $uv @('pip', 'install', '--python', $venvPy, '-r', (Join-Path $root 'requirements.txt')) 'Installing Python packages'

    Install-VozRuntime

    # ------------------------------------------------------------ llama.cpp
    $have = Get-LlamaBuild $llamaDir
    if ($have -eq $LlamaTag) {
        Write-Host "llama.cpp $LlamaTag`: ok"
        $verFile = Join-Path $llamaDir 'VERSION'
        if (-not (Test-Path $verFile)) { [IO.File]::WriteAllText($verFile, $LlamaTag) }
    } else {
        if ($have) { Step "Updating llama.cpp $have -> $LlamaTag (CUDA 13.5 build; falls back to CPU without a GPU)" }
        else { Step "Downloading llama.cpp $LlamaTag (CUDA 13.5 build, about 600 MB; falls back to CPU without a GPU)" }
        New-Item -ItemType Directory -Force $binDir | Out-Null
        $new = Join-Path $binDir 'llama.new'
        if (Test-Path $new) { Remove-Item -Recurse -Force $new }
        foreach ($name in $LlamaAssets.Keys) {
            $zip = Join-Path $binDir $name
            Get-Verified "https://github.com/ggml-org/llama.cpp/releases/download/$LlamaTag/$name" $zip $LlamaAssets[$name]
            Expand-Zip $zip $new
            Remove-Item -LiteralPath $zip -Force
        }
        if (-not (Test-Path (Join-Path $new 'llama-server.exe'))) { throw 'llama-server.exe was not found in the downloaded llama.cpp archive.' }
        [IO.File]::WriteAllText((Join-Path $new 'VERSION'), $LlamaTag)
        $old = Join-Path $binDir 'llama.old'
        if (Test-Path $old) { Remove-Item -Recurse -Force $old }
        if (Test-Path $llamaDir) {
            try { Rename-Item -LiteralPath $llamaDir -NewName 'llama.old' }
            catch { throw "Could not replace $llamaDir. Is LocalFlow still running? Quit it from the tray icon and run setup again." }
        }
        Rename-Item -LiteralPath $new -NewName 'llama'
        if (Test-Path $old) { Remove-Item -Recurse -Force $old -ErrorAction SilentlyContinue }
        Write-Host "llama.cpp $LlamaTag installed."
    }

    # ------------------------------------------------------------ models
    $modelsDir = Join-Path $root 'models'
    if ($SkipModel) {
        if (-not $haveModel) { Write-Host "`nSkipping the cleanup model (-SkipModel). LocalFlow downloads it (about 1.4 GB) the first time it starts with AI cleanup on." }
    } elseif (Test-Path $gguf) { Write-Host 'Cleanup model: ok' }
    elseif (Test-Path $oldGguf) {
        Write-Host "Cleanup model: ok ($OldModelFile, kept). To switch to the smaller $ModelFile, pick it under Cleanup model in the tray menu or Settings."
    } else {
        Step 'Downloading the cleanup model (LFM3 1.7B LocalFlow fine-tune, about 1.4 GB)'
        New-Item -ItemType Directory -Force $modelsDir | Out-Null
        # not fatal: the app downloads (and checks) the same file on its first start if this one fails
        try { Get-Verified $ModelUrl $gguf $ModelSha256 }
        catch {
            Warn "The cleanup model was not downloaded: $($_.Exception.Message)"
            Write-Host '  Setup goes on: LocalFlow downloads the model on its first start instead (dictation works meanwhile with basic cleanup).'
        }
    }
    if ($WithQwen) {
        if (-not (Test-Path $qwenGguf)) {
            Step 'Downloading Qwen3.5-4B Q8_0 (optional cleanup model, about 4.5 GB)'
            New-Item -ItemType Directory -Force $modelsDir | Out-Null
            Invoke-Direct $venvPy @('-c', 'import sys; from huggingface_hub import hf_hub_download as d; print(d(sys.argv[1], sys.argv[2], local_dir=sys.argv[3]))',
                                    $QwenRepo, $QwenFile, $modelsDir) 'Qwen model download'
            if (-not (Test-Path $qwenGguf)) { throw "Expected $qwenGguf after the download but it is not there." }
        } else { Write-Host 'Qwen3.5-4B model: ok' }
    }

    # ------------------------------------------------------------ spoken answers (optional, NVIDIA only, never fatal)
    if ($SkipTts) { Write-Host "`nSkipping the voice for spoken answers (-SkipTts)." }
    elseif (-not $script:hasGpu) { Write-Host "`nNo NVIDIA GPU: command-mode answers are shown, not spoken." }
    elseif ($script:ttsSmallGpu) { Write-Host "`nSpoken answers skipped: the GPU has $($script:gpuMb) MB; the voice needs a 10 GB card next to the other models (scripts\install-tts.ps1 installs it anyway)." }
    elseif ($script:ttsNoSpace) { Write-Host "`nSpoken answers skipped (not enough disk space)." }
    else {
        Step 'Installing the voice for spoken answers (Qwen3-TTS 0.6B, about 10 GB the first time; skipped if already there)'
        $global:LASTEXITCODE = 0
        try {
            & (Join-Path $root 'scripts\install-tts.ps1') -Uv $uv
            $ttsRc = $LASTEXITCODE
        } catch { Write-Host $_.Exception.Message; $ttsRc = 1 }
        if ($ttsRc -ne 0 -and $ttsRc -ne 3) {
            Warn 'Spoken answers could not be installed (see the [tts] lines above). LocalFlow works without them; run scripts\install-tts.ps1 later to retry.'
        }
        $global:LASTEXITCODE = 0
    }

    # no GPU and no config yet: start with AI cleanup off so dictation isn't held up by a slow CPU LLM
    if (-not $script:hasGpu) {
        $cfgDir = Join-Path $env:APPDATA 'LocalFlow'
        $cfgFile = Join-Path $cfgDir 'config.json'
        if (-not (Test-Path $cfgFile)) {
            New-Item -ItemType Directory -Force $cfgDir | Out-Null
            [IO.File]::WriteAllText($cfgFile, "{`n  `"cleanup`": {`"enabled`": false},`n  `"stt`": {`"engine`": `"voz`"}`n}`n", (New-Object Text.UTF8Encoding($false)))
            Write-Host "Wrote $cfgFile with cleanup.enabled = false (turn it back on from the tray menu if you want to try it)."
        }
    }

    # ------------------------------------------------------------ autostart
    $taskOk = $false
    if ($NoTask) { Write-Host "`nSkipping the startup task (-NoTask)." }
    else {
        Step 'Registering the startup task (asks for admin once, so LocalFlow can type into elevated windows)'
        $global:LASTEXITCODE = 0
        try {
            if ($NoStart) { & (Join-Path $root 'scripts\register-task.ps1') } else { & (Join-Path $root 'scripts\register-task.ps1') -Start }
            $rc = $LASTEXITCODE
        } catch { Write-Host $_.Exception.Message; $rc = 1 }
        if ($rc -eq 0) { $taskOk = $true }
        else {
            Warn "The startup task was not registered (code $rc), so LocalFlow won't start at login."
            Write-Host '  LocalFlow still works: start it from the Start Menu. To set up the task later run:'
            Write-Host "  powershell -ExecutionPolicy Bypass -File `"$(Join-Path $root 'scripts\register-task.ps1')`""
        }
    }
    if (-not $NoStart -and -not $taskOk) {
        Start-Process -FilePath (Join-Path $root '.venv\Scripts\pythonw.exe') -ArgumentList '-m', 'localflow' -WorkingDirectory $root
        Write-Host 'Started LocalFlow.'
    }

    # ------------------------------------------------------------ tidy up
    if (Test-Path $uvCache) {
        $prev = $ErrorActionPreference; $ErrorActionPreference = 'Continue'
        & $uv cache clean 2>&1 | Out-Null
        $ErrorActionPreference = $prev
        Remove-Item -Recurse -Force $uvCache -ErrorAction SilentlyContinue
    }
}

# Another LocalFlow copy that is running, or that the startup task starts, keeps this copy from running (only one
# LocalFlow runs at a time): say so at the end instead of only in the task step above.
function Write-OtherCopyNotice {
    try {
        $t = Get-LFTask
        $taskExe = $null
        if ($t.Exists -and $t.Exe -and -not (Test-LFUnderRoot $t.Exe $root)) { $taskExe = $t.Exe }
        $others = @(Get-LFOtherRunningCopies $root)
    } catch { return }
    if (-not $taskExe -and $others.Count -eq 0) { return }
    Write-Host ''
    Write-Host 'Another copy of LocalFlow is in use, so this copy will not start until you switch:' -ForegroundColor Yellow
    foreach ($o in $others) {
        $v = if ($o.Version) { "version $($o.Version)" } else { 'unknown version' }
        Write-Host "  Running now ($v): $($o.Root)"
    }
    if ($taskExe) { Write-Host "  Starts when you sign in: $taskExe" }
    Write-Host 'To switch to this copy (stops the other copy and sets this one to start when you sign in), run:'
    Write-Host "  powershell -ExecutionPolicy Bypass -File `"$(Join-Path $root 'scripts\switch-copy.ps1')`""
}

# ---------------------------------------------------------------- main
try { Start-Transcript -Path $log -Force | Out-Null; $transcript = $true } catch { $transcript = $false }
$exitCode = 0
try {
    Write-Host "LocalFlow setup - $(Get-Date -Format 'yyyy-MM-dd HH:mm:ss')"
    $vozLockHash = (Get-FileHash -LiteralPath (Join-Path $vozDir 'package-lock.json') -Algorithm SHA256).Hash
    if ($VozRuntimeOnly) { Install-VozRuntime }
    else {
        Install-LocalFlow
        Write-Host "`nLocalFlow installed. Hold Ctrl+Alt to dictate. Tray icon -> Settings." -ForegroundColor Green
        Write-Host 'First ever launch on a new GPU architecture can take ~30 s while CUDA JIT-compiles kernels (cached afterwards).'
        Write-OtherCopyNotice
    }
} catch {
    $exitCode = 1
    Write-Host "`nERROR: $($_.Exception.Message)" -ForegroundColor Red
    Write-Host "Setup did not finish. Nothing was rolled back; running setup again picks up where it stopped."
    Write-Host "Full log: $log"
} finally {
    if ($transcript) { try { Stop-Transcript | Out-Null } catch {} }
}
if ($exitCode -ne 0 -and $PauseOnError) { Read-Host 'Press Enter to close this window' | Out-Null }
exit $exitCode
