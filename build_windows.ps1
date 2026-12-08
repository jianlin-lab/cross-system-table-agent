[CmdletBinding()]
param(
    [switch]$SkipTests,
    [switch]$ReuseEnvironment
)

$ErrorActionPreference = "Stop"
$projectRoot = (Resolve-Path -LiteralPath $PSScriptRoot).Path
$buildVenv = Join-Path $projectRoot ".venv-build"
$buildPython = Join-Path $buildVenv "Scripts\python.exe"
$hadQtPlatform = Test-Path Env:QT_QPA_PLATFORM
$originalQtPlatform = $env:QT_QPA_PLATFORM
$hadPortableRoot = Test-Path Env:CROSS_SYSTEM_TABLE_AGENT_PORTABLE_ROOT
$originalPortableRoot = $env:CROSS_SYSTEM_TABLE_AGENT_PORTABLE_ROOT

function Restore-EnvironmentValue {
    param(
        [Parameter(Mandatory=$true)][string]$Name,
        [Parameter(Mandatory=$true)][bool]$WasPresent,
        [AllowNull()][string]$Value
    )
    if ($WasPresent) {
        Set-Item -LiteralPath "Env:$Name" -Value $Value
    }
    else {
        Remove-Item -LiteralPath "Env:$Name" -ErrorAction SilentlyContinue
    }
}

Push-Location $projectRoot
try {
    if (-not $ReuseEnvironment -or -not (Test-Path -LiteralPath $buildPython)) {
        $hostPython = (Get-Command python -ErrorAction Stop).Source
        $exactBuildVenv = [System.IO.Path]::GetFullPath($buildVenv)
        $expectedBuildVenv = [System.IO.Path]::GetFullPath((Join-Path $projectRoot ".venv-build"))
        if (-not $exactBuildVenv.Equals($expectedBuildVenv, [System.StringComparison]::OrdinalIgnoreCase) -or
            -not ([System.IO.Path]::GetFileName($exactBuildVenv)).Equals(".venv-build", [System.StringComparison]::Ordinal)) {
            throw "Refusing to clear an unexpected build environment: $exactBuildVenv"
        }
        & $hostPython -m venv --clear $exactBuildVenv
        if ($LASTEXITCODE -ne 0) { throw "Failed to create build virtual environment." }
    }

    & $buildPython -c "import struct,sys; ok=(3,11)<=sys.version_info[:2]<(3,14) and struct.calcsize('P')==8; print(sys.version); raise SystemExit(0 if ok else 'Build requires 64-bit Python 3.11-3.13')"
    if ($LASTEXITCODE -ne 0) { throw "Unsupported build Python; use 64-bit Python 3.11-3.13." }

    & $buildPython -m pip install --upgrade pip wheel setuptools
    if ($LASTEXITCODE -ne 0) { throw "Failed to prepare pip." }
    & $buildPython -m pip install -r requirements-dev.txt
    if ($LASTEXITCODE -ne 0) { throw "Failed to install build requirements." }

    if (-not $SkipTests) {
        try {
            $env:QT_QPA_PLATFORM = "offscreen"
            & $buildPython -m pytest
            if ($LASTEXITCODE -ne 0) { throw "Tests failed; EXE build was stopped." }
        }
        finally {
            Restore-EnvironmentValue -Name "QT_QPA_PLATFORM" -WasPresent $hadQtPlatform -Value $originalQtPlatform
        }
    }

    # Dependency scanners must not inherit unrelated native-tool runtimes from
    # the host PATH (for example another app's ICU/UCRT DLLs).  Such DLLs can
    # shadow the Windows API-set and make an otherwise valid Qt build crash.
    $originalBuildPath = $env:PATH
    try {
        $env:PATH = "$buildVenv\Scripts;$env:SystemRoot\System32;$env:SystemRoot"
        & $buildPython -m PyInstaller --clean --noconfirm cross_system_table_agent.spec
        if ($LASTEXITCODE -ne 0) { throw "PyInstaller failed." }
    }
    finally {
        $env:PATH = $originalBuildPath
    }

    $exePath = Join-Path $projectRoot "dist\CrossSystemTableAgent.exe"
    if (-not (Test-Path -LiteralPath $exePath)) {
        throw "Build completed without the expected executable: $exePath"
    }
    $exe = Get-Item -LiteralPath $exePath
    $hash = Get-FileHash -Algorithm SHA256 -LiteralPath $exePath
    $tempBase = [System.IO.Path]::GetFullPath([System.IO.Path]::GetTempPath()).TrimEnd('\')
    $smokeRoot = Join-Path $tempBase ("CrossSystemTableAgent-smoke-" + [Guid]::NewGuid().ToString("N"))
    $exactSmokeRoot = [System.IO.Path]::GetFullPath($smokeRoot)
    $expectedPrefix = $tempBase + [System.IO.Path]::DirectorySeparatorChar
    if (-not $exactSmokeRoot.StartsWith($expectedPrefix, [System.StringComparison]::OrdinalIgnoreCase) -or
        -not ([System.IO.Path]::GetFileName($exactSmokeRoot)).StartsWith("CrossSystemTableAgent-smoke-", [System.StringComparison]::Ordinal)) {
        throw "Refusing to create or clean an unsafe smoke-test directory: $exactSmokeRoot"
    }
    New-Item -ItemType Directory -Path $exactSmokeRoot -ErrorAction Stop | Out-Null
    try {
        $env:CROSS_SYSTEM_TABLE_AGENT_PORTABLE_ROOT = $exactSmokeRoot
        Remove-Item -LiteralPath Env:QT_QPA_PLATFORM -ErrorAction SilentlyContinue
        $smoke = Start-Process -FilePath $exePath -ArgumentList "--smoke-test" -WindowStyle Hidden -PassThru
        if (-not $smoke.WaitForExit(120000)) {
            $exactExePath = [System.IO.Path]::GetFullPath($exePath)
            $smokeProcesses = @(
                Get-CimInstance Win32_Process | Where-Object {
                    $_.ExecutablePath -eq $exactExePath -and
                    ($_.ProcessId -eq $smoke.Id -or $_.ParentProcessId -eq $smoke.Id)
                }
            )
            # Stop the verified one-file child before its bootloader parent.
            foreach ($process in @($smokeProcesses | Where-Object { $_.ParentProcessId -eq $smoke.Id })) {
                Stop-Process -Id $process.ProcessId -Force -ErrorAction SilentlyContinue
            }
            Stop-Process -Id $smoke.Id -Force -ErrorAction SilentlyContinue
            throw "The packaged executable startup smoke test timed out after 120 seconds."
        }
        if ($smoke.ExitCode -ne 0) {
            throw "The packaged executable failed its startup smoke test with exit code $($smoke.ExitCode)."
        }
    }
    finally {
        Restore-EnvironmentValue -Name "QT_QPA_PLATFORM" -WasPresent $hadQtPlatform -Value $originalQtPlatform
        Restore-EnvironmentValue -Name "CROSS_SYSTEM_TABLE_AGENT_PORTABLE_ROOT" -WasPresent $hadPortableRoot -Value $originalPortableRoot
        if (Test-Path -LiteralPath $exactSmokeRoot) {
            $verifiedCleanupTarget = [System.IO.Path]::GetFullPath($exactSmokeRoot)
            if ($verifiedCleanupTarget.StartsWith($expectedPrefix, [System.StringComparison]::OrdinalIgnoreCase) -and
                ([System.IO.Path]::GetFileName($verifiedCleanupTarget)).StartsWith("CrossSystemTableAgent-smoke-", [System.StringComparison]::Ordinal)) {
                Remove-Item -LiteralPath $verifiedCleanupTarget -Recurse -Force
            }
            else {
                throw "Refusing to clean an unsafe smoke-test directory: $verifiedCleanupTarget"
            }
        }
    }
    Write-Host "Build succeeded: $($exe.FullName)"
    Write-Host "Size: $($exe.Length) bytes"
    Write-Host "SHA256: $($hash.Hash)"
    Write-Host "Packaged startup smoke test: passed"
}
finally {
    Restore-EnvironmentValue -Name "QT_QPA_PLATFORM" -WasPresent $hadQtPlatform -Value $originalQtPlatform
    Restore-EnvironmentValue -Name "CROSS_SYSTEM_TABLE_AGENT_PORTABLE_ROOT" -WasPresent $hadPortableRoot -Value $originalPortableRoot
    Pop-Location
}
