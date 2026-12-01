# Makes the LocalFlow copy this script belongs to (the folder above it) the one that runs, when another copy is
# running or the "LocalFlow" startup task runs another copy. The setup program offers this on its last page.
# -Check -Out <file>: change nothing and never ask for admin; write what was found to <file> (UTF-8 with BOM), one
#   line each: "task=<folder of the copy the startup task runs (or its program)>" when that is another copy, and
#   "running=<version>|<folder>" for each other running copy. Exit 2 = something was found, 0 = nothing, 1 = error.
# Without -Check: ask each other running copy to quit (1.7.10 and newer answer on the instance pipe), stop what is
#   left of it with this copy's stop.ps1 -Root <its folder> (which also ends that copy's startup task), then point
#   the startup task at this copy (register-task.ps1 -Force) when it ran another copy. Asks for admin once when the
#   task has to move or an older copy has to be stopped. Nothing from the other folder is run.
#   Exit 0 = done, 2 = something could not be stopped or the task could not be moved, 1 = error.
# LOCALFLOW_INSTANCE (tests only, see lfcommon.ps1): the startup task is left out, and only the copy that answers on
#   the test pipe is stopped, never one found by the process scan.
# ASCII only (Windows PowerShell 5.1 reads BOM-less files as ANSI).
# -ShowErrors: when the switch does not fully work, also say so in a message box (setup runs this script hidden).
# LOCALFLOW_TEST_TASK_EXE (tests only, honoured only with LOCALFLOW_INSTANCE): pretend the startup task runs this program.
param([switch]$Check, [string]$Out, [switch]$NoElevate, [string]$TaskUser, [switch]$ShowErrors)

$ErrorActionPreference = 'Stop'
. (Join-Path $PSScriptRoot 'lfcommon.ps1')
$root = Get-LFFullPath (Split-Path -Parent $PSScriptRoot)
if (-not $TaskUser) { $TaskUser = [Security.Principal.WindowsIdentity]::GetCurrent().Name }

# The program the startup task runs when that is another copy; $null when there is no task, it runs this copy, or
# it can't be read (not elevated).
function Get-OtherTaskExe {
    if ($env:LOCALFLOW_INSTANCE) {
        $fake = $env:LOCALFLOW_TEST_TASK_EXE
        if ($fake -and -not (Test-LFUnderRoot $fake $root)) { return $fake }
        return $null
    }
    $t = Get-LFTask
    if ($t.Exists -and $t.Exe -and -not (Test-LFUnderRoot $t.Exe $root)) { return $t.Exe }
    return $null
}

# Setup runs this script hidden: a failure would only reach its log. Say it in a message box too.
function Show-Problem([string[]]$Lines) {
    if (-not $ShowErrors) { return }
    $text = "LocalFlow could not finish switching to this copy:`r`n`r`n" + ($Lines -join "`r`n") +
            "`r`n`r`nAdmin permission may have been declined. To try again, run:`r`n" +
            "powershell -ExecutionPolicy Bypass -File `"$PSCommandPath`""
    try {
        Add-Type -AssemblyName System.Windows.Forms
        [void][System.Windows.Forms.MessageBox]::Show($text, 'LocalFlow', 'OK', 'Warning')
    } catch {}
}

try {
    $taskExe = Get-OtherTaskExe
    $others = @(Get-LFOtherRunningCopies $root)

    if ($Check) {
        $lines = @()
        if ($taskExe) {
            $taskRoot = Get-LFCopyRootFromExe $taskExe
            if ($taskRoot) { $lines += "task=$taskRoot" } else { $lines += "task=$taskExe" }
        }
        foreach ($o in $others) { $lines += "running=$($o.Version)|$($o.Root)" }
        if ($Out) { [IO.File]::WriteAllLines($Out, [string[]]$lines, (New-Object Text.UTF8Encoding($true))) }
        foreach ($l in $lines) { Write-Host $l }
        if ($lines.Count -gt 0) { exit 2 }
        exit 0
    }

    if ($env:LOCALFLOW_INSTANCE) {    # a test never stops a scanned copy or touches the real startup task
        $others = @($others | Where-Object { $_.Answered })
        $taskExe = $null
    }
    $needAdmin = [bool]$taskExe -or (@($others | Where-Object { -not $_.Answered }).Count -gt 0)
    if ($needAdmin -and -not $NoElevate -and -not (Test-LFAdmin)) {
        Write-Host 'Asking for admin to switch LocalFlow to this copy...'
        $argList = @('-NoProfile', '-ExecutionPolicy', 'Bypass', '-File', "`"$PSCommandPath`"", '-NoElevate',
                     '-TaskUser', "`"$TaskUser`"")
        try {
            $p = Start-Process powershell -Verb RunAs -WindowStyle Hidden -ArgumentList $argList -Wait -PassThru
            if ($p.ExitCode -ne 0) {
                Show-Problem @('The other copy may still be running or set to start when you sign in.')
            }
            exit $p.ExitCode
        } catch {
            Write-Host "Elevation was declined: $($_.Exception.Message)"
            Show-Problem @('Nothing was changed: the other copy is still in use.')
            exit 2
        }
    }

    $failed = $false
    $problems = @()
    foreach ($o in $others) {
        if ($o.Answered) {
            Write-Host "Asking LocalFlow $($o.Version) in $($o.Root) to quit"
            [void](Invoke-LFInstance 'quit')
            for ($i = 0; $i -lt 30 -and (Get-LFRunningCopy); $i++) { Start-Sleep -Milliseconds 500 }
            if (-not (Get-LFRunningCopy)) { continue }    # it quit; nothing else in that folder is stopped
        }
        Write-Host "Stopping LocalFlow in $($o.Root)"
        $stopArgs = @{ Root = $o.Root }
        if ($NoElevate) { $stopArgs['NoElevate'] = $true }
        & (Join-Path $PSScriptRoot 'stop.ps1') @stopArgs -NoOtherCopies
        if ($LASTEXITCODE -ne 0) {
            $failed = $true; $problems += "LocalFlow in $($o.Root) could not be stopped."
            Write-Host "Could not stop LocalFlow in $($o.Root)"
        }
    }

    if ($taskExe) {
        Write-Host "Pointing the '$LFTaskName' startup task at this copy (it ran $taskExe)"
        $global:LASTEXITCODE = 0
        & (Join-Path $PSScriptRoot 'register-task.ps1') -Force -TaskUser $TaskUser
        if ($LASTEXITCODE -ne 0) {
            $failed = $true; $problems += "The other copy is still set to start when you sign in."
            Write-Host "The startup task was not moved (code $LASTEXITCODE)."
        }
    }

    if ($failed) { Show-Problem $problems; exit 2 }
    exit 0
} catch {
    Write-Host "ERROR: $($_.Exception.Message)"
    if (-not $Check) { Show-Problem @("Error: $($_.Exception.Message)") }
    exit 1
}
