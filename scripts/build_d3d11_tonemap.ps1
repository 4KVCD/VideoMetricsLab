# Builds Video Compare's presenter, resources/native/d3d11_tonemap.dll
# (native/d3d11_tonemap.cpp), with MinGW-w64's g++. The app's build runs it
# when it is needed (cpp/native_libraries.cmake).
$ErrorActionPreference = 'Stop'
. (Join-Path $PSScriptRoot 'tools.ps1')
$projectDirectory = Split-Path $PSScriptRoot -Parent
$outputDirectory = Join-Path $projectDirectory 'resources/native'
New-Item -ItemType Directory -Path $outputDirectory -Force | Out-Null
$work = New-BuildFolder
try {
    $library = Join-Path $work 'd3d11_tonemap.dll'
    Invoke-Program 'building d3d11_tonemap.dll' {
        g++ -std=c++17 -O2 -shared -static (Join-Path $projectDirectory 'native/d3d11_tonemap.cpp') -o $library `
            -ld3d11 -ld3dcompiler -lole32 -ldxgi -luser32 -lgdi32 @reproducibleLink
    }
    Install-Library $library $outputDirectory
} finally {
    Remove-Item -LiteralPath $work -Recurse -Force
}
