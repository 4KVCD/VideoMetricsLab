# Not run on its own: what macOS's build scripts share, sourced by them as
#     . "$(dirname "$0")/tools.sh"
# after their `set -euo pipefail`. Windows' scripts have tools.ps1. For
# macOS's own bash, 3.2.

project="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
deployment_target="14.4"  # the earliest macOS the app runs on (Qt 6.12's), as cpp/CMakePresets.json's

# A field of pins.json (one per line): the version, commit, URL or SHA-256 of
# a library. Only as a variable's whole value, name="$(pin key)": a pin that
# is missing stops the script there, but not in a command's argument or
# after `local`, whose own success hides it.
pin() {  # key
    local value
    value="$(sed -n "s/^ *\"$1\": \"\(.*\)\",\{0,1\}\$/\1/p" "$project/scripts/pins.json")"
    if [[ -z "$value" ]]; then
        echo "scripts/pins.json has no $1" >&2
        exit 1
    fi
    printf '%s\n' "$value"
}

# Downloads a file and checks it.
fetch() {  # url sha256 file
    curl -sSfL -o "$3" "$1"
    local actual
    actual="$(shasum -a 256 "$3" | cut -d' ' -f1)"
    if [[ "$actual" != "$2" ]]; then
        echo "$(basename "$3") has SHA-256 $actual, expected $2" >&2
        exit 1
    fi
}

# Clones a repository into a new folder and checks a commit out.
checkout() {  # url commit folder [git clone's options]
    local url="$1" commit="$2" folder="$3" head
    shift 3
    git -c advice.detachedHead=false clone --quiet "$@" "$url" "$folder"
    git -C "$folder" -c advice.detachedHead=false checkout --quiet --force "$commit"
    head="$(git -C "$folder" rev-parse HEAD)"
    if [[ "$head" != "$commit" ]]; then
        echo "$url checked out $head, expected $commit" >&2
        exit 1
    fi
}
