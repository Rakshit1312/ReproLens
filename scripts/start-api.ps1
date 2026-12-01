# Start the ReproLens API for the local dashboard.
#
#   powershell -ExecutionPolicy Bypass -File scripts\start-api.ps1
#
# You are asked for an LLM API key (input hidden; press Enter to skip). With a
# key, the dashboard's "AI explanation" option uses Google Gemini through its
# OpenAI-compatible endpoint, checked by the claims validator. You may save the
# key in .env (git-ignored and docker-ignored); then you are not asked again.
param(
    [switch]$NoLlm,
    [string]$Model = "gemini-3.5-flash-lite",
    [string]$BaseUrl = "https://generativelanguage.googleapis.com/v1beta/openai",
    [int]$Port = 8000
)
$ErrorActionPreference = "Stop"

$root = Split-Path -Parent $PSScriptRoot
Set-Location $root

$busy = Get-NetTCPConnection -LocalPort $Port -State Listen -ErrorAction SilentlyContinue | Select-Object -First 1
if ($busy) {
    # An older ReproLens API (started earlier, perhaps from another terminal)
    # still holds the port: stop it and continue. The port's reported owner can
    # be a launcher that has already exited, so match on the command line.
    $old = @(Get-CimInstance Win32_Process | Where-Object { $_.CommandLine -match 'uvicorn\s+api\.app:app' })
    if ($old.Count -gt 0) {
        Write-Host "Stopping the ReproLens API that was already running (process $(($old | ForEach-Object ProcessId) -join ', '))." -ForegroundColor Yellow
        $old | ForEach-Object { Stop-Process -Id $_.ProcessId -Force -ErrorAction SilentlyContinue }
        Start-Sleep -Seconds 2
    }
    if (Get-NetTCPConnection -LocalPort $Port -State Listen -ErrorAction SilentlyContinue) {
        Write-Host "Port $Port is used by another program, not ReproLens. Close it or start with:  -Port 8001" -ForegroundColor Yellow
        exit 1
    }
}

$python = Join-Path $root ".venv\Scripts\python.exe"
if (-not (Test-Path $python)) { $python = "python" }

function Get-CleanKey([string]$value) {
    # Keep printable ASCII only: drops spaces, line breaks and control
    # characters such as the ^V that Ctrl+V types into a hidden prompt.
    if (-not $value) { return "" }
    return (-join ($value.ToCharArray() | Where-Object { [int]$_ -ge 33 -and [int]$_ -le 126 })).Trim('"', "'")
}

# Saved settings: REPROLENS_* lines from the git-ignored .env file in the
# project root (for example REPROLENS_LLM_API_KEY=...). Other lines are ignored.
$envFile = Join-Path $root ".env"
$keyFromFile = $false
if (Test-Path $envFile) {
    foreach ($line in Get-Content $envFile) {
        if ($line -match '^\s*(REPROLENS_[A-Z0-9_]+)\s*=\s*(.*?)\s*$') {
            $name = $Matches[1]; $value = $Matches[2].Trim('"', "'")
            if ($value -and -not (Test-Path "Env:$name")) {
                Set-Item "Env:$name" $value
                if ($name -eq "REPROLENS_LLM_API_KEY") { $keyFromFile = $true }
            }
        }
    }
    if ($keyFromFile -and -not $NoLlm) { Write-Host "Using the API key saved in .env." }
}
$enteredKey = $false

if (-not $NoLlm -and -not $env:REPROLENS_LLM_API_KEY) {
    # Easiest route: copy the key, then run this script. Pasting into a hidden
    # prompt fails silently in some terminals (including VS Code's).
    $clip = ""
    try { $clip = Get-CleanKey ((Get-Clipboard -Raw) -as [string]) } catch { $clip = "" }
    if ($clip.Length -ge 20 -and $clip.Length -le 200) {
        $answer = Read-Host "Use the API key on the clipboard ($($clip.Length) characters)? [Y/n]"
        if ($answer -notmatch '^[nN]') {
            $env:REPROLENS_LLM_API_KEY = $clip
            $enteredKey = $true
            Write-Host "Key accepted from the clipboard ($($clip.Length) characters)."
        }
    }
    $clip = $null
}

if (-not $NoLlm -and -not $env:REPROLENS_LLM_API_KEY) {
    Write-Host "Tip: copy the key and re-run this script to use it from the clipboard."
    Write-Host "Otherwise paste with RIGHT-CLICK (Ctrl+V does not paste into a hidden prompt in Windows PowerShell)."
    for ($attempt = 1; $attempt -le 3; $attempt++) {
        $secure = Read-Host "LLM API key (input hidden; Enter to skip the AI explanation)" -AsSecureString
        $bstr = [Runtime.InteropServices.Marshal]::SecureStringToBSTR($secure)
        try {
            $plain = [Runtime.InteropServices.Marshal]::PtrToStringBSTR($bstr)
        } finally {
            [Runtime.InteropServices.Marshal]::ZeroFreeBSTR($bstr)
        }
        $plain = Get-CleanKey $plain
        if (-not $plain) { Write-Host "No key received (0 characters)."; break }
        if ($plain.Length -lt 20) {
            Write-Host "Only $($plain.Length) characters were received; the paste probably did not work. Try again with right-click."
            continue
        }
        $env:REPROLENS_LLM_API_KEY = $plain
        $enteredKey = $true
        if ($plain -match '^AIza[0-9A-Za-z_-]{35}$') {
            Write-Host "Key accepted ($($plain.Length) characters, Google API key format)."
        } else {
            Write-Host "Key accepted ($($plain.Length) characters). Note: not the classic AIza... format; if requests fail with HTTP 400, check the key."
        }
        break
    }
    $plain = $null
}

if ($enteredKey) {
    $save = Read-Host "Save this key in .env (git-ignored, this computer only) so you are not asked again? [Y/n]"
    if ($save -notmatch '^[nN]') {
        $kept = @()
        if (Test-Path $envFile) { $kept = @(Get-Content $envFile | Where-Object { $_ -notmatch '^\s*REPROLENS_LLM_API_KEY\s*=' }) }
        $kept += "REPROLENS_LLM_API_KEY=$env:REPROLENS_LLM_API_KEY"
        [IO.File]::WriteAllLines($envFile, [string[]]$kept)
        Write-Host "Saved to .env. To remove it later, delete that line from .env."
    }
}

if ($env:REPROLENS_LLM_API_KEY -and -not $NoLlm) {
    if (-not $env:REPROLENS_LLM_PROVIDER) { $env:REPROLENS_LLM_PROVIDER = "openai-compatible" }
    if (-not $env:REPROLENS_LLM_BASE_URL) { $env:REPROLENS_LLM_BASE_URL = $BaseUrl }
    if (-not $env:REPROLENS_LLM_MODEL) { $env:REPROLENS_LLM_MODEL = $Model }
    # Interactive use: give up on a busy model after about a minute (30 s per
    # attempt, one retry) so the dashboard never waits minutes. CI keeps the
    # library defaults (90 s, three retries).
    if (-not $env:REPROLENS_LLM_TIMEOUT) { $env:REPROLENS_LLM_TIMEOUT = "30" }
    if (-not $env:REPROLENS_LLM_RETRIES) { $env:REPROLENS_LLM_RETRIES = "1" }
    $env:REPROLENS_LLM_CONTRACT = "claims"
    $env:REPROLENS_LLM_JSON_MODE = "1"
    Write-Host "AI explanation: on ($env:REPROLENS_LLM_MODEL)"
} else {
    Remove-Item Env:REPROLENS_LLM_API_KEY -ErrorAction SilentlyContinue
    Write-Host "AI explanation: OFF (no key). Copy your key, press Ctrl+C here and run this script again." -ForegroundColor Yellow
}

Write-Host "API:       http://127.0.0.1:$Port   (docs: http://127.0.0.1:$Port/docs)"
Write-Host "Dashboard: run 'npm --prefix frontend run dev' in another terminal, then open http://localhost:5173"
& $python -m uvicorn api.app:app --host 127.0.0.1 --port $Port
