# Stops this copy of LocalFlow and removes the "LocalFlow" startup task if it belongs to this copy (a task that
# runs a different copy is left alone). Other LocalFlow copies keep running.
#   -KeepTask  only stop the app, leave the task registered
#   -Purge     also delete .venv, models, bin, python, the speech models LocalFlow downloaded and the user data in
#              %APPDATA%\LocalFlow
#   -RemoveSpeechModels  only delete the speech models LocalFlow downloaded into the shared Hugging Face cache (listed
#              in %APPDATA%\LocalFlow\speech-models.json; models that were there before are not listed) and exit.
#              The uninstaller runs this when you ask it to delete your data.
# Exit codes: 0 ok, 2 this copy is still running, 4 its startup task could not be removed.
param([switch]$Purge, [switch]$KeepTask, [switch]$Elevated, [switch]$RemoveSpeechModels)

$ErrorActionPreference = 'Continue'
$root = $PSScriptRoot
. (Join-Path $root 'scripts\lfcommon.ps1')

# Deletes the folders listed in speech-models.json, but only where LocalFlow downloads models: a Hugging Face cache
# folder named after the recorded repo ("models--org--name"), or a parakeet-* folder in this copy's models folder.
function Remove-LFSpeechModels {
    $list = Join-Path $env:APPDATA 'LocalFlow\speech-models.json'
    if (-not (Test-Path -LiteralPath $list)) { return }
    try { $data = Get-Content -LiteralPath $list -Raw | ConvertFrom-Json } catch { Write-Host "Could not read ${list}: $($_.Exception.Message)"; return }
    $models = Join-Path $root 'models'
    foreach ($e in @($data.models)) {
        if (-not $e -or -not $e.path) { continue }
        $p = "$($e.path)"
        $leaf = Split-Path -Leaf $p
        $ok = $false
        if ($e.kind -eq 'hf' -and $e.repo) { $ok = ($leaf -eq ('models--' + ("$($e.repo)" -replace '/', '--'))) }
        elseif ($e.kind -eq 'local') { $ok = ($leaf -like 'parakeet-*') -and ((Split-Path -Parent $p) -eq $models) }
        if (-not $ok) { Write-Host "Left alone (not a LocalFlow model folder): $p"; continue }
        if (Test-Path -LiteralPath $p) {
            Remove-Item -LiteralPath $p -Recurse -Force -ErrorAction SilentlyContinue
            if (Test-Path -LiteralPath $p) { Write-Host "Could not remove $p" } else { Write-Host "Removed speech model $p" }
        }
    }
}

if ($RemoveSpeechModels -and -not $Purge) {
    Remove-LFSpeechModels
    exit 0
}

& (Join-Path $root 'scripts\stop.ps1') -Root $root
if ($LASTEXITCODE -ne 0) {
    Write-Host "ERROR: LocalFlow from $root is still running. Quit it from its tray icon and try again." -ForegroundColor Red
    exit 2
}

if (-not $KeepTask) {
    $task = Get-LFTask
    if (($null -eq $task.Exists) -or ($task.Exists -and -not $task.Exe)) {
        # can't tell whether the task is ours: check again with admin rights, or give up
        if ($Elevated -or (Test-LFAdmin)) {
            Write-Host "ERROR: could not check the '$LFTaskName' startup task." -ForegroundColor Red
            exit 4
        }
        Write-Host "Asking for admin to check the startup task..."
        $argList = @('-NoProfile', '-ExecutionPolicy', 'Bypass', '-File', "`"$PSCommandPath`"", '-Elevated')
        if ($Purge) { $argList += '-Purge' }
        try {
            $p = Start-Process powershell -Verb RunAs -WindowStyle Hidden -ArgumentList $argList -Wait -PassThru
            exit $p.ExitCode
        } catch {
            Write-Host "ERROR: elevation was declined, so the startup task could not be checked." -ForegroundColor Red
            exit 4
        }
    }
    if ($task.Exists -and (Test-LFUnderRoot $task.Exe $root)) {
        & schtasks.exe /Delete /TN $LFTaskName /F 2>&1 | Out-Null
        if ((Get-LFTask).Exists -ne $false -and -not (Test-LFAdmin)) {
            Write-Host "Asking for admin to remove the startup task..."
            try {
                Start-Process schtasks.exe -Verb RunAs -WindowStyle Hidden -Wait `
                    -ArgumentList @('/Delete', '/TN', $LFTaskName, '/F') | Out-Null
            } catch { Write-Host "Elevation was declined: $($_.Exception.Message)" }
        }
        if ((Get-LFTask).Exists -ne $false) {
            Write-Host "ERROR: could not remove the '$LFTaskName' startup task." -ForegroundColor Red
            exit 4
        }
        Write-Host "Startup task removed."
    } elseif ($task.Exists) {
        Write-Host "The '$LFTaskName' task runs another copy ($($task.Exe)); left it alone."
    }
}
Write-Host "LocalFlow ($root) stopped."

if ($Purge) {
    Remove-LFSpeechModels
    foreach ($d in '.venv', '.venv-tts', 'models', 'bin', 'python', '.uv-cache') {
        Remove-Item -Recurse -Force (Join-Path $root $d) -ErrorAction SilentlyContinue
    }
    Remove-Item -Recurse -Force (Join-Path $env:APPDATA 'LocalFlow') -ErrorAction SilentlyContinue
    Write-Host "Purged .venv, .venv-tts, models, bin, python, downloaded speech models and %APPDATA%\LocalFlow."
}
exit 0
