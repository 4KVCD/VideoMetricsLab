# Run before configuring an existing Windows build. Without -Repair this only diagnoses.
# Ninja may repeatedly discard the suffix after a bad record, losing header dependencies.
param(
    [string]$BuildDirectory = (Join-Path $PSScriptRoot '../cpp/build/windows'),
    [switch]$Repair
)
$ErrorActionPreference = 'Stop'

function Assert-NinjaIdle {
    if (Get-Process -Name ninja -ErrorAction SilentlyContinue) {
        throw 'Wait for Ninja to finish before checking the dependency log.'
    }
}

function Find-DependencyError([byte[]]$Bytes) {
    if ($Bytes.Length -lt 16) { return 'incomplete header' }
    if ([Text.Encoding]::ASCII.GetString($Bytes, 0, 12) -cne "# ninjadeps`n" -or
        [BitConverter]::ToUInt32($Bytes, 12) -ne 4) {
        throw 'Unrecognized Ninja dependency format. Leaving the log untouched.'
    }
    $paths = 0
    for ($offset = 16; $offset -lt $Bytes.Length; $offset = $end) {
        if ($Bytes.Length - $offset -lt 4) { return "incomplete length at byte $offset" }
        # Ninja v4 stores the dependency flag in the high bit of the record size.
        $record = [BitConverter]::ToInt32($Bytes, $offset)
        $size = $record -band 0x7fffffff
        $end = $offset + 4 + $size
        if ($size % 4 -or $size -lt 8 -or $end -gt $Bytes.Length) {
            return "invalid length $size at byte $offset"
        }
        if ($record -ge 0) {
            # The last word of a path record is the bitwise complement of its sequential ID.
            $id = -bnot [BitConverter]::ToInt32($Bytes, $end - 4)
            if ($id -ne $paths) { return "expected path $paths at byte $offset, found $id" }
            ++$paths
        } else {
            # An output ID, an eight-byte timestamp and zero or more input IDs.
            if ($size -lt 12 -or [BitConverter]::ToUInt32($Bytes, $offset + 4) -ge $paths) {
                return "invalid output record at byte $offset"
            }
            for ($i = $offset + 16; $i -lt $end; $i += 4) {
                if ([BitConverter]::ToUInt32($Bytes, $i) -ge $paths) {
                    return "invalid input ID at byte $i"
                }
            }
        }
    }
}

$file = Join-Path $BuildDirectory '.ninja_deps'
if (!(Test-Path -LiteralPath $file -PathType Leaf)) { return }
Assert-NinjaIdle
$file = (Get-Item -LiteralPath $file -Force).FullName
$problem = Find-DependencyError ([IO.File]::ReadAllBytes($file))
if (!$problem) { return }
if (!$Repair) { throw "$file has $problem. Run this script with -Repair before rebuilding." }
Assert-NinjaIdle
$backup = "$file.invalid.$([guid]::NewGuid().ToString('N'))"
[IO.File]::Move($file, $backup)
Write-Warning "Ninja dependency log has $problem. Saved it as $backup. The next build will regenerate dependencies."
