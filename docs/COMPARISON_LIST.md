# Comparison Lists (`.comparison.json`)

A comparison list is a portable JSON recipe describing **what** to compare and **how** each comparison is measured. Running the same list produces identical comparisons on any machine, regardless of local GUI settings.

```powershell
# Save a comparison recipe with all options resolved
.\VideoMetricsLab-cli.exe compare ref.mkv x265\*.mkv -m vmaf,psnr,cvvdp --frames 0-999 `
    --scale-to both --cvvdp-display "65-inch 4K HDR TV, 1000 nits, living room" `
    --save-list x265.comparison.json

# Run the exact same comparisons later or on another PC
.\VideoMetricsLab-cli.exe compare --list x265.comparison.json --json x265.json
```

## What a list stores vs. what stays local

- **Stored in the list (the recipe):** Reference video, test videos, metrics, VMAF models, subsampling, scaling direction/algorithm, frame/time range, leads, black-bar/crop settings, resolution tests, film grain choice, and CVVDP display presets. Secondary variants (`--scale-to both`, `--film-grain both`, extra `--cvvdp-display` entries, and `--resolution-test`) are saved as explicit entries.
- **Controlled at runtime (not in the list):** Execution hardware and outputs—threads, GPU choice, GPU decoding, VVC decoder, CPU/GPU metric switches, Vship backend, raw-input format hints (`--color`, `--fps`, `--size`, `--pix-fmt`), output paths (`--json`, `--csv`, etc.), timeouts, cache flags, and quality gates.
- Passing recipe options (`-m`, `--model*`, `--black-bars`, `--source-crop`, `--test-crop`, `--scale-to`, `--scaler`, `--resolution-test`, `--duration`, `--range`, `--frames`, `--film-grain`, `--cvvdp-display`, `--cvvdp-fill`, `--subsample`, `--batch`, `--save-list`) alongside `--list` is rejected with exit code `2`.

`--save-list` writes the file right after media probing (before scoring starts), so canceled or failed runs still leave a valid recipe. Unreadable test videos are recorded as plain entries so `--list` rejects them consistently. Paths are stored as absolute paths; relative paths in a hand-edited list resolve from the list file's directory. `--save-list` cannot be combined with `--batch`.

## Using comparison lists in the GUI

On the **Videos** tab, click **Comparison file**:

- **Save comparison...** waits for media probing to finish (so film grain status is known), then saves the reference and all rows (ticked or unticked) in table order, preserving per-row options, film grain choices, and CVVDP displays. Rows that cannot be represented (no metrics ticked, orphaned variants, or incompatible imported run files) are skipped and listed.
- **Open comparison...** replaces the current reference and test list with the file's entries, probes the media, and restores variants and resolution tests using this PC's hardware settings.

Unreadable or unsupported lists exit the CLI with code `4` (`list_unreadable`) before starting any work.

## File schema (`comparison-list-1`)

Every field is written explicitly (including defaults) so future default changes never alter a saved list. Unknown fields are rejected. Schema: [`schemas/comparison-list.schema.json`](schemas/comparison-list.schema.json).

### Top-level keys

| Key | Meaning |
| --- | --- |
| `app`, `version`, `commit`, `format` | Standard header (`format: "comparison-list-1"`). |
| `reference` | Reference video path. |
| `reference_film_grain` | `"with"` or `"without"` (when applicable). |
| `metrics_named` | `true` if metrics were explicitly requested (`-m`): unsupported metrics fail rather than logging a note. |
| `entries` | Ordered array of comparison entries (below). |

### Entry keys

| Key | Meaning |
| --- | --- |
| `id` | Entry ID referenced by dependent variant entries. |
| `video` | Test video path (or reference path for a resolution test). |
| `other_direction` | `true` for the opposite scaling direction of the preceding entry. |
| `film_grain_twin_of` | `id` of the primary entry when scoring the opposite film grain setting. |
| `cvvdp_display_of` | `id` of the primary entry when scoring CVVDP on an additional display (`metrics: ["cvvdp"]`). |
| `metrics` | Array of CLI metric keys. |
| `model`, `model_v1`, `model_hdr` | VMAF model choices (`model` may be a custom model file path). |
| `subsample` | Every *N*-th frame. |
| `scaler`, `scale_to` | Resampling algorithm and target (`"test"` or `"reference"`). |
| `range` | `{start, end, unit}` (`seconds`, `frames`, or `milliseconds`; `end: 0` means end of video). |
| `start_offset_frames` | Optional `{source, test}` exact frame start offsets; range stays in reference frame numbers. Legacy `lead_frames` is also accepted on read. |
| `start_offset_seconds` | Optional `{source}` or `{test}` approximate time offset (seconds) for ±30 s content alignment at runtime (mutually exclusive with `start_offset_frames`, custom `range`, and `resolution_test`). Legacy `lead_seconds` is also accepted on read. |
| `black_bars`, `source_crop`, `test_crop` | Black-bar mode (`auto`, `source`, `none`, `manual`) and `top:bottom:left:right` crops. |
| `resolution_test` | `{width, scaler}` for a resolution test. |
| `cvvdp` | `{"automatic": true, "fill": ...}` or `{"preset": NAME, "settings": {...}}`. |
| `film_grain` | `"with"` or `"without"` (when applicable). |
