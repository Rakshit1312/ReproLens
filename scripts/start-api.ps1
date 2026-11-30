# Start the ReproLens API for the local dashboard.
#
#   powershell -ExecutionPolicy Bypass -File scripts\start-api.ps1
#
# You are asked for an LLM API key (input hidden; press Enter to skip). With a
# key, the dashboard's "AI explanation" option uses Google Gemini through its
# OpenAI-compatible endpoint, checked by the claims validator. The key lives
# only in this PowerShell process: it is never written to disk.
param(
    [switch]$NoLlm,
    [string]$Model = "gemini-3.5-flash-lite",
    [string]$BaseUrl = "https://generativelanguage.googleapis.com/v1beta/openai",
    [int]$Port = 8000
)
$ErrorActionPreference = "Stop"

$root = Split-Path -Parent $PSScriptRoot
Set-Location $root

$python = Join-Path $root ".venv\Scripts\python.exe"
if (-not (Test-Path $python)) { $python = "python" }

if (-not $NoLlm -and -not $env:REPROLENS_LLM_API_KEY) {
    Write-Host "Paste with RIGHT-CLICK (Ctrl+V does not paste into a hidden prompt in Windows PowerShell)."
    for ($attempt = 1; $attempt -le 3; $attempt++) {
        $secure = Read-Host "LLM API key (input hidden; Enter to skip the AI explanation)" -AsSecureString
        $bstr = [Runtime.InteropServices.Marshal]::SecureStringToBSTR($secure)
        try {
            $plain = [Runtime.InteropServices.Marshal]::PtrToStringBSTR($bstr)
        } finally {
            [Runtime.InteropServices.Marshal]::ZeroFreeBSTR($bstr)
        }
        # Keep printable ASCII only: drops spaces, line breaks and control
        # characters such as the ^V that Ctrl+V types into this prompt.
        $plain = (-join ($plain.ToCharArray() | Where-Object { [int]$_ -ge 33 -and [int]$_ -le 126 })).Trim('"', "'")
        if (-not $plain) { break }
        if ($plain.Length -lt 20) {
            Write-Host "Only $($plain.Length) characters were received; the paste probably did not work. Try again with right-click."
            continue
        }
        $env:REPROLENS_LLM_API_KEY = $plain
        if ($plain -match '^AIza[0-9A-Za-z_-]{35}$') {
            Write-Host "Key accepted ($($plain.Length) characters, Google API key format)."
        } else {
            Write-Host "Key accepted ($($plain.Length) characters). Note: not the classic AIza... format; if requests fail with HTTP 400, check the key."
        }
        break
    }
    $plain = $null
}

if ($env:REPROLENS_LLM_API_KEY -and -not $NoLlm) {
    if (-not $env:REPROLENS_LLM_PROVIDER) { $env:REPROLENS_LLM_PROVIDER = "openai-compatible" }
    if (-not $env:REPROLENS_LLM_BASE_URL) { $env:REPROLENS_LLM_BASE_URL = $BaseUrl }
    if (-not $env:REPROLENS_LLM_MODEL) { $env:REPROLENS_LLM_MODEL = $Model }
    if (-not $env:REPROLENS_LLM_TIMEOUT) { $env:REPROLENS_LLM_TIMEOUT = "90" }
    $env:REPROLENS_LLM_CONTRACT = "claims"
    $env:REPROLENS_LLM_JSON_MODE = "1"
    Write-Host "AI explanation: on ($env:REPROLENS_LLM_MODEL)"
} else {
    Remove-Item Env:REPROLENS_LLM_API_KEY -ErrorAction SilentlyContinue
    Write-Host "AI explanation: off"
}

Write-Host "API:       http://127.0.0.1:$Port   (docs: http://127.0.0.1:$Port/docs)"
Write-Host "Dashboard: run 'npm --prefix frontend run dev' in another terminal, then open http://localhost:5173"
& $python -m uvicorn api.app:app --host 127.0.0.1 --port $Port
