# Shared helpers for the LocalFlow scripts (dot-source this file). ASCII only: Windows PowerShell 5.1 reads
# BOM-less files as ANSI.

$LFTaskName = 'LocalFlow'

function Test-LFAdmin {
    ([Security.Principal.WindowsPrincipal][Security.Principal.WindowsIdentity]::GetCurrent()
    ).IsInRole([Security.Principal.WindowsBuiltInRole]::Administrator)
}

function Get-LFFullPath([string]$Path) {
    [IO.Path]::GetFullPath($Path.Trim().Trim('"')).TrimEnd('\')
}

# True when $Path is $Root itself or lies inside it (case-insensitive, no prefix false positives).
function Test-LFUnderRoot([string]$Path, [string]$Root) {
    if (-not $Path -or -not $Root) { return $false }
    try { $p = Get-LFFullPath $Path; $r = Get-LFFullPath $Root } catch { return $false }
    return ($p -ieq $r) -or $p.StartsWith($r + '\', [StringComparison]::OrdinalIgnoreCase)
}

# Reads the task through the Task Scheduler COM API (locale independent).
# Returns @{ Exists = $true/$false/$null (null = could not tell); Exe = the first exec action's program or $null;
#            Running = $true when an instance is running }.
function Get-LFTask {
    try {
        $svc = New-Object -ComObject Schedule.Service
        $svc.Connect()
        $task = $svc.GetFolder('\').GetTask($LFTaskName)
    } catch {
        $hr = $_.Exception.HResult
        if ($_.Exception.InnerException) { $hr = $_.Exception.InnerException.HResult }
        if ($hr -eq -2147024894 -or $hr -eq -2147024893) {   # 0x80070002 / 0x80070003: no such task
            return @{ Exists = $false; Exe = $null; Running = $false }
        }
        return @{ Exists = $null; Exe = $null; Running = $null }
    }
    $exe = $null
    try {
        foreach ($a in $task.Definition.Actions) {
            if ($a.Type -eq 0 -and $a.Path) { $exe = [Environment]::ExpandEnvironmentVariables($a.Path.Trim().Trim('"')); break }
        }
    } catch {}
    $running = $null
    try { $running = ($task.State -eq 4) } catch {}
    return @{ Exists = $true; Exe = $exe; Running = $running }
}

function Test-LFSameFolder([string]$A, [string]$B) {
    if (-not $A -or -not $B) { return $false }
    try { return (Get-LFFullPath $A) -ieq (Get-LFFullPath $B) } catch { return $false }
}

# Name of the pipe a running LocalFlow (1.7.10 and newer) answers on; same rule as localflow\instance.py.
# LOCALFLOW_INSTANCE is a test-only override, so a test copy never talks to the real one.
function Get-LFPipeName {
    $s = "$env:LOCALFLOW_INSTANCE" -replace '[^A-Za-z0-9_-]', ''
    if ($s.Length -gt 40) { $s = $s.Substring(0, 40) }
    if ($s) { return "LocalFlow_${s}_Instance" }
    return 'LocalFlow_Instance'
}

# Sends one request ('who' or 'quit') to the running LocalFlow. Returns the parsed JSON reply, or $null (no LocalFlow
# with the pipe is running, or it did not answer in time).
function Invoke-LFInstance([string]$Op, [int]$TimeoutMs = 1500) {
    $c = $null
    try {
        $c = New-Object IO.Pipes.NamedPipeClientStream('.', (Get-LFPipeName), [IO.Pipes.PipeDirection]::InOut,
                                                       [IO.Pipes.PipeOptions]::Asynchronous)
        $c.Connect($TimeoutMs)
        $req = [Text.Encoding]::UTF8.GetBytes("{`"op`": `"$Op`"}`n")
        $c.Write($req, 0, $req.Length)
        $c.Flush()
        $ms = New-Object IO.MemoryStream
        $buf = New-Object byte[] 4096
        $deadline = [DateTime]::UtcNow.AddMilliseconds($TimeoutMs)
        while ($ms.Length -lt 4096) {
            $left = [int]($deadline - [DateTime]::UtcNow).TotalMilliseconds
            if ($left -le 0) { return $null }
            $t = $c.ReadAsync($buf, 0, $buf.Length)
            if (-not $t.Wait($left)) { return $null }
            if ($t.Result -le 0) { break }
            $ms.Write($buf, 0, $t.Result)
            if ([Array]::IndexOf($buf, [byte]10, 0, $t.Result) -ge 0) { break }
        }
        $text = [Text.Encoding]::UTF8.GetString($ms.ToArray()).Split("`n")[0]
        if (-not $text) { return $null }
        return (ConvertFrom-Json $text)
    } catch {
        return $null
    } finally {
        if ($c) { $c.Dispose() }
    }
}

# Which copy the running LocalFlow is: @{ Root; Version; Pid }, or $null (none running, or one from before 1.7.10).
function Get-LFRunningCopy {
    $j = Invoke-LFInstance 'who'
    if (-not $j -or $j.app -ne 'LocalFlow' -or -not $j.root) { return $null }
    return @{ Root = [string]$j.root; Version = [string]$j.version; Pid = [int]$j.pid }
}

# The LocalFlow folder a python.exe / pythonw.exe belongs to (<root>\.venv\Scripts or <root>\python\cpython-...),
# or $null when it is not inside a LocalFlow copy.
function Get-LFCopyRootFromExe([string]$Exe) {
    if (-not $Exe) { return $null }
    try { $d = [IO.Path]::GetDirectoryName((Get-LFFullPath $Exe)) } catch { return $null }
    for ($i = 0; $i -lt 5 -and $d; $i++) {
        if (Test-Path -LiteralPath (Join-Path $d 'localflow\__main__.py')) { return $d }
        $d = [IO.Path]::GetDirectoryName($d)
    }
    return $null
}

function Get-LFCopyVersion([string]$Root) {
    try {
        $text = [IO.File]::ReadAllText((Join-Path $Root 'localflow\__init__.py'))
        if ($text -match '__version__\s*=\s*["'']([^"'']{1,40})["'']') { return $Matches[1] }
    } catch {}
    return ''
}

# Program path and command line of a process, also for an elevated one when this script is not elevated (WMI leaves
# both empty then; PROCESS_QUERY_LIMITED_INFORMATION is still granted). Returns @{ Path; Cmd } with $null for what
# could not be read.
function Get-LFProcessInfo([int]$ProcessId) {
    $info = @{ Path = $null; Cmd = $null }
    try {
        if (-not ('LFProcInfo' -as [type])) {
            Add-Type -Namespace '' -Name 'LFProcInfo' -MemberDefinition @'
[DllImport("kernel32.dll", SetLastError = true)] static extern IntPtr OpenProcess(uint access, bool inherit, int pid);
[DllImport("kernel32.dll", SetLastError = true, CharSet = CharSet.Unicode)] static extern bool QueryFullProcessImageNameW(IntPtr h, uint flags, System.Text.StringBuilder name, ref uint size);
[DllImport("kernel32.dll")] static extern bool CloseHandle(IntPtr h);
[DllImport("ntdll.dll")] static extern int NtQueryInformationProcess(IntPtr h, int cls, IntPtr buf, int len, out int ret);
public static string[] Get(int pid) {
    string[] r = new string[2];
    IntPtr h = OpenProcess(0x1000, false, pid);
    if (h == IntPtr.Zero) return r;
    IntPtr buf = System.Runtime.InteropServices.Marshal.AllocHGlobal(65536);
    try {
        System.Text.StringBuilder sb = new System.Text.StringBuilder(1024); uint size = 1024;
        if (QueryFullProcessImageNameW(h, 0, sb, ref size)) r[0] = sb.ToString();
        int ret;
        if (NtQueryInformationProcess(h, 60, buf, 65536, out ret) == 0) {
            int n = (ushort)System.Runtime.InteropServices.Marshal.ReadInt16(buf, 0);
            IntPtr p = System.Runtime.InteropServices.Marshal.ReadIntPtr(buf, IntPtr.Size);
            r[1] = p == IntPtr.Zero ? "" : System.Runtime.InteropServices.Marshal.PtrToStringUni(p, n / 2);
        }
    } finally { System.Runtime.InteropServices.Marshal.FreeHGlobal(buf); CloseHandle(h); }
    return r;
}
'@
        }
        $r = [LFProcInfo]::Get($ProcessId)
        $info.Path = $r[0]; $info.Cmd = $r[1]
    } catch {}
    return $info
}

# LocalFlow copies other than the one in $Root that are running now: the copy that answers on the instance pipe, plus
# the folders of python processes running the app ("-m localflow") that belong to a LocalFlow copy (copies from
# before 1.7.10 do not answer). A process whose command line can't be read (elevated, and this script is not) still
# counts; a script, REPL or test run with a copy's Python does not.
# Returns @{ Root; Version; Answered } items (wrap the call in @(...)).
function Get-LFOtherRunningCopies([string]$Root) {
    $list = New-Object System.Collections.ArrayList
    $r = Get-LFRunningCopy
    if ($r -and -not (Test-LFSameFolder $r.Root $Root)) {
        [void]$list.Add(@{ Root = (Get-LFFullPath $r.Root); Version = $r.Version; Answered = $true })
    }
    $procs = @(Get-CimInstance Win32_Process -Filter "Name = 'python.exe' OR Name = 'pythonw.exe'" -ErrorAction SilentlyContinue |
               Where-Object { $_.ProcessId -ne $PID })
    foreach ($p in $procs) {
        $exe = $p.ExecutablePath; $cmd = $p.CommandLine
        if (-not $exe -or $null -eq $cmd) {
            $i = Get-LFProcessInfo ([int]$p.ProcessId)
            if (-not $exe) { $exe = $i.Path }
            if ($null -eq $cmd) { $cmd = $i.Cmd }
        }
        if ($null -ne $cmd -and $cmd -notmatch '(^|\s)-m\s+"?localflow"?(\s|$)') { continue }
        $cr = Get-LFCopyRootFromExe $exe
        if (-not $cr -or (Test-LFSameFolder $cr $Root)) { continue }
        if (@($list | Where-Object { Test-LFSameFolder $_.Root $cr }).Count -gt 0) { continue }
        [void]$list.Add(@{ Root = $cr; Version = (Get-LFCopyVersion $cr); Answered = $false })
    }
    return $list.ToArray()   # callers wrap the call in @(...)
}
