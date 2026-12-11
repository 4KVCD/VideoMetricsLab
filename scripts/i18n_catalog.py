"""The window's translatable text, and what each language's catalog lacks.

    python scripts/i18n_catalog.py keys              every key, as JSON
    python scripts/i18n_catalog.py check [CODE ...]  missing and stale keys
    python scripts/i18n_catalog.py report FILE       every catalog's problems
                                                     into FILE (empty: none),
                                                     exit code 0 (the build's)

The keys are the English text of the C++ window's tr("..."), N_("...") and
ntr("...", "...") calls with literal text (cpp/app), the engine's texts
the window shows (N_("...") in cpp/core, and a running video's say("...")),
and the engine's message shapes it translates (the templates in
cpp/app/i18n.cpp). A catalog,
resources/translations/<code>.json, holds {"strings": {English:
translation}, "plurals": {English singular: [forms]}} with as many forms
as the language's plural rules have (plural_forms, as cpp/app/i18n.cpp's
plural_index gives them). Run `check` after changing the window's text;
building the window's tests writes the report, and a test of theirs fails
on any problem in it (I18n.EveryCatalogHasTheWindowsTextsAndNoOthers).
"""
from __future__ import annotations

import json
import re
import string
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
# The window's code, and the engine's, whose texts the window shows.
SOURCES = (ROOT / "cpp" / "app", ROOT / "cpp" / "core")
I18N = ROOT / "cpp" / "app" / "i18n.cpp"
TRANSLATIONS_DIR = ROOT / "resources" / "translations"


# ------------------------------------------------------------- C++ sources

#: What the scan steps over, so that no name inside it is read as a call
#: (comments, and string and character literals: a quote after a letter or
#: a digit is a digit separator, as in 10'000), and the names that may
#: translate (_translated says which do). The regex engine finds them in one
#: pass over a file: reading the sources a character at a time in Python
#: took seconds. The lookahead, the characters any of them starts with,
#: lets the engine skip every other position at once (a fourth of the time).
_SCAN = re.compile(r"""(?=[/"'uULRtNns])(?:
      //[^\n]*
    | /\*.*?(?:\*/|\Z)
    | (?<!\w)(?:u8|[uUL])?R"(?P<delimiter>[^(\s]*)\(.*?\)(?P=delimiter)"
    | (?<!\w)(?:u8|[uUL])?"(?:[^"\\]|\\.)*"
    | (?<!\w)'(?:[^'\\]|\\.)*'
    | (?<!\w)(?P<name>tr|N_|ntr|say|text)(?!\w)
    )""", re.S | re.X)
#: A file with none of these has nothing to translate (most of the engine's).
_CALL = re.compile(r"(?=[tNnsw])(?:(?<!\w)(?:tr|N_|ntr|say)\s*\(|wording\s*\.\s*text)")
#: Spaces and comments, between a call's name and its literals.
_GAP = re.compile(r"(?:\s|//[^\n]*|/\*.*?(?:\*/|\Z))*", re.S)
#: A string literal's start: a raw one whole, its text in "raw"; else up to
#: its opening quote (_literal reads the rest).
_LITERAL = re.compile(r'(?:u8|[uUL])?(?:R"(?P<delimiter>[^(\s]*)\((?P<raw>.*?)\)(?P=delimiter)"|")', re.S)


_ESCAPES = {"n": "\n", "t": "\t", "r": "\r", "\\": "\\", '"': '"', "'": "'", "a": "\a", "b": "\b",
            "f": "\f", "v": "\v", "?": "?"}


def _literal(source: str, at: int) -> tuple[str, int]:
    """The text of the string literal whose first character is at `at`, and
    where it ends. Its escapes are decoded as the compiler stores a narrow
    literal: \\x and octal escapes are bytes (the sources spell UTF-8 so,
    "\\xE2\\x80\\xA6" for an ellipsis), the rest characters in UTF-8; the
    whole is then read as UTF-8."""
    out = bytearray()
    while source[at] != '"':
        c = source[at]
        if c != "\\":
            out += c.encode("utf-8")
            at += 1
            continue
        kind = source[at + 1]
        if kind in "uU":
            digits = 4 if kind == "u" else 8
            out += chr(int(source[at + 2:at + 2 + digits], 16)).encode("utf-8")
            at += 2 + digits
        elif kind == "x":
            hex_digits = re.match(r"[0-9A-Fa-f]+", source[at + 2:]).group()
            out.append(int(hex_digits, 16))
            at += 2 + len(hex_digits)
        elif kind in "01234567":
            octal = re.match(r"[0-7]{1,3}", source[at + 1:]).group()
            out.append(int(octal, 8))
            at += 1 + len(octal)
        else:
            out += _ESCAPES[kind].encode("utf-8")
            at += 2
    # A literal of bytes that are not text (a file signature, say) is never
    # a key: its stray bytes are only replaced.
    return out.decode("utf-8", errors="replace"), at + 1


def _strings(source: str, at: int) -> tuple[str | None, int]:
    """The text of the adjacent string literals from `at` (spaces and
    comments between them), joined as the compiler joins them, and where
    they end; None if there is no literal there."""
    parts = []
    while True:
        at = _GAP.match(source, at).end()
        literal = _LITERAL.match(source, at)
        if not literal:
            return ("".join(parts) if parts else None), at
        if literal["raw"] is not None:
            parts.append(literal["raw"])
            at = literal.end()
        else:
            text, at = _literal(source, literal.end())
            parts.append(text)


def _translated(source: str, start: int, name: str) -> bool:
    """Whether the name at `start` is a call that translates its text (or
    marks it to be translated where it is shown): the window's tr, ntr and
    N_ by their bare names or as app::tr (not another class's, as
    QObject::tr, nor a member's); the engine's N_; and a running video's
    Wording (cpp/core/src/video_words.cpp: say and wording.text), which the
    window gives its translation."""
    before = source[max(0, start - 64):start].rstrip()
    if name == "text":
        return re.search(r"(?<!\w)wording\s*\.$", before) is not None
    if before.endswith((".", ">")):
        return False
    if before.endswith("::"):  # qualified
        return re.search(r"(?<!\w)app\s*::$", before) is not None
    return True


def keys(sources: tuple[Path, ...] = SOURCES) -> tuple[set[str], dict[str, str]]:
    """(the strings, {singular: plural} for the counted ones)."""
    strings: set[str] = set(templates())
    plurals: dict[str, str] = {}
    files = [path for folder in sources for pattern in ("*.cpp", "*.h") for path in folder.rglob(pattern)]
    for path in sorted(files):
        source = path.read_text(encoding="utf-8")
        if not _CALL.search(source):
            continue
        for found in _SCAN.finditer(source):
            name = found["name"]
            if name is None or not _translated(source, found.start(), name):
                continue
            at = _GAP.match(source, found.end()).end()
            if not source.startswith("(", at):
                continue
            first, after = _strings(source, at + 1)
            if first is None:
                continue  # text that is not a literal, or the declaration
            if name != "ntr":
                strings.add(first)
                continue
            after = _GAP.match(source, after).end()
            if source.startswith(",", after):
                second, _ = _strings(source, after + 1)
                if second is not None:
                    plurals[first] = second
    return strings, plurals


def templates() -> list[str]:
    """The engine's message shapes the window translates: the templates array
    in cpp/app/i18n.cpp."""
    source = I18N.read_text(encoding="utf-8")
    start = re.search(r"(?<!\w)templates\s*\[\s*\]\s*=\s*\{", source)
    if not start:
        raise RuntimeError("cpp/app/i18n.cpp has no templates array")
    shapes, at = [], start.end()
    while True:
        text, at = _strings(source, at)
        if text is not None:
            shapes.append(text)
        if source.startswith("}", at):
            return shapes
        if not source.startswith(",", at):
            raise RuntimeError(f"cpp/app/i18n.cpp's templates array holds more than text, at {source[at:at + 40]!r}")
        at += 1


def languages() -> list[str]:
    """The window's languages' codes, as cpp/app/i18n.cpp lists them."""
    text = I18N.read_text(encoding="utf-8")
    block = text[text.index("all_languages = {"):]
    block = block[:block.index("};")]
    return re.findall(r'\{"([A-Za-z_]+)",', block)


def plural_forms(code: str) -> int:
    """How many forms a counted text has in `code`, as cpp/app/i18n.cpp's
    plural_index gives them."""
    if code in {"zh_CN", "zh_TW", "ja", "ko", "th", "vi", "id"}:
        return 1
    if code in {"ru", "uk", "pl", "cs"}:
        return 3
    return 6 if code == "ar" else 2


# ---------------------------------------------------------------- catalogs

def fields(text: str) -> list[tuple[str, str]]:
    """The {placeholders} of a text, with their format specs, in a stable order."""
    if "{" not in text and "}" not in text:
        return []  # most texts, at once (it is asked for each text of each catalog)
    return sorted((name, spec) for _literal, name, spec, _conversion in string.Formatter().parse(text)
                  if name is not None)


def problems(code: str, catalog: dict, expected: tuple[set[str], dict[str, str]]) -> list[str]:
    """What is wrong with the `code` catalog: texts missing, stale, empty, or
    with other placeholders."""
    strings, plurals = expected
    found: list[str] = []
    given = catalog.get("strings", {})
    given_plurals = catalog.get("plurals", {})
    found += [f"missing: {key!r}" for key in sorted(strings - set(given))]
    found += [f"stale: {key!r}" for key in sorted(set(given) - strings)]
    found += [f"missing plural: {key!r}" for key in sorted(set(plurals) - set(given_plurals))]
    found += [f"stale plural: {key!r}" for key in sorted(set(given_plurals) - set(plurals))]
    for key, value in given.items():
        if key in strings and (not isinstance(value, str) or not value.strip()):
            found.append(f"empty: {key!r}")
        elif key in strings and fields(value) != fields(key):
            found.append(f"placeholders differ: {key!r} -> {value!r}")
    for key, forms in given_plurals.items():
        if key not in plurals:
            continue
        if not isinstance(forms, list) or len(forms) != plural_forms(code):
            found.append(f"needs {plural_forms(code)} forms: {key!r}")
            continue
        for form in forms:
            if fields(form) != fields(plurals[key]):
                found.append(f"placeholders differ: {key!r} -> {form!r}")
    return found


def catalog_problems(codes: list[str], expected: tuple[set[str], dict[str, str]]) -> dict[str, list[str]]:
    """Each catalog's problems, by its language's code."""
    found = {}
    for code in codes:
        path = TRANSLATIONS_DIR / f"{code}.json"
        found[code] = (problems(code, json.loads(path.read_text(encoding="utf-8")), expected) if path.is_file()
                       else ["no catalog"])
    return found


def main(argv: list[str]) -> int:
    """Prints the keys, checks the catalogs or writes the report; returns
    the exit code."""
    sys.stdout.reconfigure(encoding="utf-8")  # the texts, whatever the console's code page
    expected = keys()
    if argv[:1] == ["keys"]:
        strings, plurals = expected
        print(json.dumps({"strings": sorted(strings), "plurals": dict(sorted(plurals.items()))},
                         ensure_ascii=False, indent=1))
        return 0
    every_code = [code for code in languages() if code != "en"]
    if argv[:1] == ["report"] and len(argv) == 2:
        # The build's (cpp/tests/CMakeLists.txt): it goes on whatever the
        # catalogs lack, and the window's tests fail on a report not empty.
        found = catalog_problems(every_code, expected)
        Path(argv[1]).write_text("".join(f"{code}: {line}\n" for code, lines in found.items() for line in lines),
                                 encoding="utf-8")
        return 0
    status = 0
    for code, lines in catalog_problems(argv[1:] or every_code, expected).items():
        print(f"{code}: {'OK' if not lines else f'{len(lines)} problems'}")
        for line in lines:
            print("   ", line)
        status |= bool(lines)
    return status


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
