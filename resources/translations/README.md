# UI Translations (`resources/translations/`)

One JSON catalog per language (`<code>.json`), matching the language codes listed in `all_languages` (`cpp/app/i18n.cpp`):

```json
{
  "strings": { "Settings saved.": "Einstellungen gespeichert." },
  "plurals": { "{count} video failed": ["{count} Video fehlgeschlagen", "{count} Videos fehlgeschlagen"] }
}
```

## Rules

- **Exact English keys:** Keys must match the English string literals in C++ character-for-character, including `{placeholders}` and format specs (such as `{fps:.1f}`). Translations may reorder placeholders.
- **Plural forms:** `plurals` provides one string per plural category in the order returned by `plural_index` (`cpp/app/i18n.cpp`): 1 form for Chinese, Japanese, Korean, Thai, Vietnamese, and Indonesian; 3 for Russian, Ukrainian, Polish, and Czech; 6 for Arabic; 2 for all other languages.
- **Keep technical terms untranslated:** Metric names (VMAF, SSIMULACRA2, CVVDP, etc.), FFmpeg, Vship, D3D11, GPU, and CPU stay in English.
- **GUI only:** Logs, cached results, CLI output, and exported files always stay in English.

## Validation

Run `scripts/i18n_catalog.py check` after modifying any English GUI string. Building the GUI test suite runs this check automatically, and `I18n.EveryCatalogHasTheWindowsTextsAndNoOthers` fails on any missing or stale keys. If you change a string covered by `cpp/tests/reference/i18n.json`, update that reference file as well.
