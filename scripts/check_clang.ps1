# Compiles the whole app, its tests included, with clang-cl (the windows-clang
# preset, cpp/CMakePresets.json) and fails on any warning: clang's -Wall
# -Wextra -Wpedantic, which the Mac's build makes errors, so that a warning
# MSVC does not give (a brace list that leaves a field out,
# -Wmissing-field-initializers) is found on Windows before the Mac's build
# meets it. The programs it makes are not run (Qt is not put beside them):
# the tests run in the MSVC build.
#
#   ./scripts/check_clang.ps1 [-QtPath C:\Qt\6.12.0\msvc2022_64]
#
# Needs Visual Studio 2022 or its Build Tools with the C++ tools (and their
# CMake and Ninja, or others on the PATH) and LLVM's clang-cl (winget install
# LLVM.LLVM). Builds in cpp/build/windows-clang: the first time about 2
# minutes on 24 threads, then seconds for a change.
param(
    # Qt's folder, for a build folder that has not been configured with it;
    # by default the one the MSVC build (cpp/build/windows) found.
    [string]$QtPath = ''
)
$ErrorActionPreference = 'Stop'

$cppDirectory = Join-Path (Split-Path $PSScriptRoot -Parent) 'cpp'
$buildFolder = Join-Path $cppDirectory 'build/windows-clang'

# Visual Studio's environment (INCLUDE, LIB, the Windows SDK's tools), which
# clang-cl and Ninja need and a preset cannot set: vcvars64.bat's, read back
# from the cmd that ran it.
$vswhere = Join-Path ${env:ProgramFiles(x86)} 'Microsoft Visual Studio/Installer/vswhere.exe'
$visualStudio = & $vswhere -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 `
    -property installationPath
if (-not $visualStudio) { throw 'Visual Studio 2022 or its Build Tools, with the C++ tools, is needed' }
$vcvars = Join-Path $visualStudio 'VC/Auxiliary/Build/vcvars64.bat'
foreach ($line in (cmd.exe /c "`"$vcvars`" >nul 2>nul && set")) {
    if ($line -match '^([^=]+)=(.*)$') { Set-Item "Env:$($Matches[1])" $Matches[2] }
}

# clang-cl: on the PATH, or where LLVM's installers put it (the folders
# cpp/core/CMakeLists.txt looks in).
if (-not (Get-Command clang-cl.exe -ErrorAction SilentlyContinue)) {
    $llvm = @((Join-Path $env:ProgramFiles 'LLVM/bin'), (Join-Path $env:LOCALAPPDATA 'Programs/LLVM/bin')) |
        Where-Object { Test-Path (Join-Path $_ 'clang-cl.exe') } | Select-Object -First 1
    if (-not $llvm) { throw 'clang-cl was not found: install LLVM (winget install LLVM.LLVM)' }
    $env:PATH = "$llvm;$env:PATH"
}

# Runs CMake, its output (stderr too) into $Log, and returns its exit code.
# Through cmd: Windows PowerShell turns each line a program writes to stderr
# into an error.
function Invoke-CMake([string]$Log, [string[]]$Arguments) {
    $quoted = ($Arguments | ForEach-Object { "`"$_`"" }) -join ' '
    cmd.exe /c "cmake $quoted > `"$Log`" 2>&1"
    return $LASTEXITCODE
}

Push-Location $cppDirectory
try {
    if (-not (Test-Path (Join-Path $buildFolder 'CMakeCache.txt'))) {
        $configure = @('--preset', 'windows-clang')
        if (-not $QtPath) {
            # Qt6_DIR is <Qt>/lib/cmake/Qt6 (scripts/build_release.ps1).
            $msvcCache = Join-Path $cppDirectory 'build/windows/CMakeCache.txt'
            if (Test-Path $msvcCache) {
                $qtDir = Select-String -Path $msvcCache -Pattern '^Qt6_DIR:[A-Z]+=(.+)$' |
                    ForEach-Object { $_.Matches[0].Groups[1].Value } | Select-Object -First 1
                if ($qtDir -and $qtDir -notlike '*-NOTFOUND') { $configure += "-DQt6_DIR=$qtDir" }
            }
        } else {
            $configure += "-DCMAKE_PREFIX_PATH=$QtPath"
        }
        New-Item -ItemType Directory -Force $buildFolder | Out-Null
        $configureLog = Join-Path $buildFolder 'configure.log'
        if ((Invoke-CMake $configureLog $configure) -ne 0) {
            Get-Content $configureLog | Select-Object -Last 30
            throw "Configuring the windows-clang preset failed (its output: $configureLog)"
        }
    }
    # Every line that says "warning": the compiler's are errors already
    # (/WX), but not the linker's (lld-link: warning: ...).
    $log = Join-Path $buildFolder 'check_clang.log'
    $built = Invoke-CMake $log @('--build', '--preset', 'windows-clang-release', '--parallel')
    $problems = @(Select-String -Path $log -Pattern '\b(error|warning)\b' | ForEach-Object { $_.Line })
    if ($built -ne 0 -or $problems) {
        $problems | Select-Object -First 40
        throw "clang-cl found problems ($($problems.Count) lines; build exit code $built; the whole output: $log)"
    }
    Write-Host 'clang-cl: no warnings' -ForegroundColor Green
} finally {
    Pop-Location
}
