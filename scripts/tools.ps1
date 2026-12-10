# Not run on its own: what the build scripts share, dot-sourced by them as
#   . (Join-Path $PSScriptRoot 'tools.ps1')
# so that its functions are defined in the caller's scope (run with &, they
# would go with the child scope). macOS's scripts have tools.sh.

# A field of pins.json: the version, commit, URL or SHA-256 of a library.
function Get-Pin([string]$Name) {
    $value = (Get-Content -Raw (Join-Path $PSScriptRoot 'pins.json') | ConvertFrom-Json).$Name
    if (-not $value) { throw "scripts/pins.json has no $Name" }
    return $value
}

# Runs a program, its output indented, and throws when it fails. Windows
# PowerShell turns each line a program writes to stderr into an error, which
# 'Stop' would make fatal, and Git, CMake, Meson and Cargo write progress and
# warnings there: only the exit code means anything.
function Invoke-Program([string]$What, [scriptblock]$Command) {
    $ErrorActionPreference = 'Continue'  # this function's, and the command's it runs
    & $Command 2>&1 | ForEach-Object { Write-Host "    $_" }
    if ($LASTEXITCODE -ne 0) { throw "$What failed with exit code $LASTEXITCODE" }
}

# Throws unless every program named is on the PATH.
function Assert-OnPath([string[]]$Programs) {
    foreach ($program in $Programs) {
        if (-not (Get-Command $program -ErrorAction SilentlyContinue)) { throw "$program is not on the PATH" }
    }
}

# The newest Visual Studio, or its Build Tools, that has the C++ tools.
function Get-VisualStudio {
    $vswhere = Join-Path ${env:ProgramFiles(x86)} 'Microsoft Visual Studio/Installer/vswhere.exe'
    $folder = & $vswhere -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 `
        -property installationPath
    if (-not $folder) { throw 'Visual Studio 2022 or its Build Tools, with the C++ tools, is needed' }
    return $folder
}

# $Folder as a clone of $Url with $Commit checked out: a clone kept from an
# earlier run where that works, else cloned anew. The callers give their
# clones different options (git clone's), and keep them: line ends and what
# `git describe` finds reach the files they build.
function Get-PinnedClone([string]$Url, [string]$Commit, [string]$Folder, [string[]]$Options = @()) {
    if (Test-Clone $Folder) {
        try {
            Set-CloneCommit $Folder $Commit
            return
        } catch {
            Write-Host "$Folder is cloned again: $_"
        }
    }
    if (Test-Path -LiteralPath $Folder) { Remove-Item -LiteralPath $Folder -Recurse -Force }
    Invoke-Program "cloning $Url" { git clone --quiet @Options $Url $Folder }
    Set-CloneCommit $Folder $Commit
}

# Whether $Folder is a clone Git can use. One in a folder for temporary files
# can have lost its old files to a clean-up, .git itself still there: Git then
# finds no repository in it, or takes one further up for it.
function Test-Clone([string]$Folder) {
    if (-not (Test-Path -LiteralPath (Join-Path $Folder '.git'))) { return $false }
    $ErrorActionPreference = 'Continue'  # Git's messages are not errors of ours
    return (git -C $Folder rev-parse --git-dir 2>$null) -eq '.git'
}

# Checks $Commit out in a clone, fetched first where a clone made for an
# earlier pin does not have it yet.
function Set-CloneCommit([string]$Folder, [string]$Commit) {
    $ErrorActionPreference = 'Continue'  # under 'Stop' Git's message about a missing commit would end the script
    git -C $Folder cat-file -e "$Commit^{commit}" 2>$null
    if ($LASTEXITCODE -ne 0) { Invoke-Program "fetching for $Folder" { git -C $Folder fetch --quiet origin } }
    Invoke-Program "checking out $Commit" {
        git -C $Folder -c advice.detachedHead=false checkout --quiet --force $Commit
    }
    $head = git -C $Folder rev-parse HEAD
    if ($head -ne $Commit) { throw "$Folder is at $head, expected $Commit" }
}

# Where the scripts keep what can be downloaded or built again: not in the
# repository, which can be in OneDrive (docs/BUILD.md), nor in the folder for
# temporary files, whose clean-ups take single files out of a clone.
$buildCache = Join-Path $env:LOCALAPPDATA 'VideoMetricsLab-build'

# A Python that has $Module: the one given, else the first that has it of a
# virtual environment kept in meson-venv in the folder above, the
# repository's .venv (a worktree has none), and the PC's. (`python` can be the
# Microsoft Store's stand-in, which only says that there is no Python.)
function Find-Python([string]$Module, [string]$Given = '') {
    $mesonEnvironment = Join-Path $buildCache 'meson-venv'
    $candidates = if ($Given) { $Given } else {
        (Join-Path $mesonEnvironment 'Scripts/python.exe'), (Join-Path $PSScriptRoot '../.venv/Scripts/python.exe'), 'py', 'python'
    }
    $ErrorActionPreference = 'Continue'  # one without the module says so on stderr
    foreach ($python in $candidates) {
        if (-not (Get-Command $python -ErrorAction SilentlyContinue)) { continue }
        $found = & $python -c "import $Module, sys; print(sys.executable)" 2>$null
        if ($LASTEXITCODE -eq 0 -and $found) { return $found }
    }
    if ($Given) { throw "$Given is no Python with $Module" }
    throw ("no Python with $Module was found: name one with -Python, or make one: py -3 -m venv $mesonEnvironment, " +
           "then $mesonEnvironment\Scripts\pip install meson ninja pkgconf")
}

# Unpacks a tar archive with Windows' own tar: started from Git Bash, the
# first on the PATH is Git's, which takes the C: of a path for a computer.
function Expand-Tar([string]$Archive, [string]$Folder) {
    Invoke-Program "unpacking $(Split-Path $Archive -Leaf)" { & "$env:SystemRoot/System32/tar.exe" -xf $Archive -C $Folder }
}

# A file's SHA-256, as the pins and sha256sum write it.
function Get-Sha256([string]$Path) {
    # (Windows PowerShell's Get-FileHash returns nothing for a file it cannot read, unless told to stop)
    return (Get-FileHash -LiteralPath $Path -Algorithm SHA256 -ErrorAction Stop).Hash.ToLowerInvariant()
}

# Says a file's name, size and SHA-256.
function Write-FileHash([string]$Path) {
    Write-Host ('  {0}  {1:N0} bytes  SHA-256 {2}' -f (Split-Path $Path -Leaf), (Get-Item -LiteralPath $Path).Length,
        (Get-Sha256 $Path))
}

# The names of the DLLs a DLL imports.
function Get-ImportedDlls([string]$File) {
    return @(& objdump -p $File | Select-String -Pattern 'DLL Name: (.+)$' |
        ForEach-Object { $_.Matches[0].Groups[1].Value.Trim() })
}

# What MinGW's ld needs to write the same DLL in any folder at any time: no
# link time, and no image base made from a hash of the output's path, which
# would move every absolute address (Windows relocates a DLL anyway).
$reproducibleLink = @('-Wl,--no-insert-timestamp', '-Wl,--disable-auto-image-base')

# A new folder for what a script builds before it is put in its place.
function New-BuildFolder {
    $folder = Join-Path ([IO.Path]::GetTempPath()) "vml-build-$([guid]::NewGuid())"
    return (New-Item -ItemType Directory -Path $folder).FullName
}

# Puts a library just built into the folder the app loads it from, unless the
# same bytes are there. A library some program has loaded cannot be written
# over, only renamed: it goes aside, and is deleted as soon as no program has
# it loaded any more, by a later call.
function Install-Library([string]$Built, [string]$Folder) {
    $target = Join-Path $Folder (Split-Path $Built -Leaf)
    $name = [IO.Path]::GetFileNameWithoutExtension($Built)
    if (-not (Test-Sha256 $target (Get-Sha256 $Built))) {
        if (Test-Path -LiteralPath $target) { Rename-Item -LiteralPath $target "$name.replaced-$([guid]::NewGuid()).dll" }
        Copy-Item -LiteralPath $Built -Destination $target
    }
    Remove-Item (Join-Path $Folder "$name.replaced-*.dll") -Force -ErrorAction SilentlyContinue
}

# Whether the file at $Path is there and has the SHA-256 $Sha256.
function Test-Sha256([string]$Path, [string]$Sha256) {
    return (Test-Path -LiteralPath $Path -PathType Leaf) -and (Get-Sha256 $Path) -eq $Sha256.ToLowerInvariant()
}

# The path of a verified copy of an archive (its SHA-256 the pinned one) in
# the downloads folder, which outlives the scripts' work folders: an archive
# downloaded once is not downloaded again, so a rebuild works while its site
# is down. -Given (the scripts' -Archive) puts a copy of one on disk there
# first. A run killed outright can leave a <name>.partial-<process id>
# there, harmless.
function Get-PinnedArchive {
    param(
        [Parameter(Mandatory)] [string]$Url,
        [Parameter(Mandatory)] [string]$Sha256,
        [string]$Given = '',  # a copy of it on disk, kept in the downloads folder instead of downloading it
        [string]$CacheDirectory = (Join-Path $buildCache 'downloads')
    )
    $name = Split-Path $Url -Leaf
    New-Item -ItemType Directory -Force -Path $CacheDirectory | Out-Null
    $target = Join-Path (Resolve-Path -LiteralPath $CacheDirectory).ProviderPath $name
    if ($Given) {
        if (-not (Test-Path -LiteralPath $Given -PathType Leaf)) { throw "no archive at $Given" }
        $Given = (Resolve-Path -LiteralPath $Given).ProviderPath
        if (-not (Test-Sha256 $Given $Sha256)) { throw "$Given is not $name of SHA-256 $Sha256" }
        if ($Given -eq $target) {
            Write-Host "using $target (SHA-256 ok)"
            return $target
        }
    } elseif (Test-Sha256 $target $Sha256) {
        Write-Host "using cached $target (SHA-256 ok)"
        return $target
    } elseif (Test-Path -LiteralPath $target) {
        Write-Host "cached $target has another SHA-256: downloading it again"
    }
    # Copied or downloaded next to the archive under another name, checked, then renamed: the archive's own name
    # only ever holds a whole, verified file
    $partial = "$target.partial-$PID"
    try {
        if ($Given) {
            Copy-Item -LiteralPath $Given -Destination $partial
        } else {
            Write-Host "downloading $Url"
            [Net.ServicePointManager]::SecurityProtocol = [Net.SecurityProtocolType]::Tls12  # (for the process)
            $ProgressPreference = 'SilentlyContinue'  # (this function's: the progress bar slows a large download)
            Invoke-WebRequest -Uri $Url -OutFile $partial -UseBasicParsing
        }
        if (-not (Test-Sha256 $partial $Sha256)) { throw "$(if ($Given) { $Given } else { $Url }) gave no $name of SHA-256 $Sha256" }
        if (Test-Path -LiteralPath $target) { Remove-Item -LiteralPath $target -Force }  # (-Force: read-only too)
        Move-Item -LiteralPath $partial -Destination $target
    } finally {
        # (what a failed transfer or a wrong download left)
        if (Test-Path -LiteralPath $partial) { Remove-Item -LiteralPath $partial -Force }
    }
    if ($Given) { Write-Host "using $Given (SHA-256 ok), kept as $target" }
    return $target
}
