# Adding a Metric

Every metric is defined once in the metric registry (`cpp/core/src/metrics.cpp`), which drives its table column, graph, CLI key, cache storage, and exports. Dedicated unit tests flag any remaining touchpoints you need to wire up. All paths below are relative to `cpp/` (`vml/...` headers live in `cpp/core/include/`).

## Checklist

1. **Implement the calculation:**
   - **CPU:** Add an extractor in [libvmaf-fast](https://github.com/4KVCD/libvmaf-fast), or add a native CPU engine wired into `core/src/cpu_pair_scorer.cpp`, `core/src/perceptual_cpu.cpp` (`run_cpu_perceptual_task`, memory/thread planning), and `core/src/perceptual.cpp` (`long_cpu_run` warning).
   - **GPU:** Add a feature class and metric table entry in `libvmaf-fast`'s Vulkan engine, or add a handler in [Vship-fast](https://github.com/4KVCD/Vship-fast) and hook its two calls in `core/src/vship_lanes.h`.
   - GPU scores must match CPU scores; if they differ by design, assign separate cache identities in `vml/score_identity.h`.

2. **Add the registry entry (`core/src/metrics.cpp`):**
   - Copy an existing entry that uses the same scoring path and fill in its key, labels, unit, direction, and bands.
   - Set the routing fields carefully:
     - `.scorer` — Which engine scores it (`MetricScorer` in `vml/metrics.h`).
     - `.looks_around` — `true` if frame *N* depends on neighboring frames. **Not automatically testable:** verify manually that scoring a mid-video range matches those frames in a full-video run.
     - `.reads_chroma` — `true` if the metric reads U and V planes (use `.reads_reference = false` for no-reference metrics like CAMBI).
     - `.chosen_with` — Parent metric whose GPU/CPU choice this metric inherits for legacy settings and CLI flags when not explicitly specified (empty = none). Its UI selector, setting, and `--<key>-on` flag are derived from the registry; add the flag description to `cli/argument_texts.cpp`, and verify `device_tooltip()` (`app/options_panel.cpp`) documents how its GPU and CPU scores compare.
   - Multi-plane YUV metrics register four entries: the combined metric plus its Y, U, and V planes (`.plane_of`).
   - New metrics default to Specialized (ticked but hidden initially) unless added to `general_purpose_keys` in `core/src/metric_presentation.cpp`.

3. **Let the unit tests guide the remaining wiring:**
   Run `vml_tests --gtest_filter=AddingAMetric.*` and resolve each failure until green. It verifies:
   - Short description and tooltip text in `guides` (`core/src/metric_presentation.cpp`; only include score bands with a cited source).
   - Default toggle in settings (`default_compute_<key>`).
   - `libvmaf` extractor mapping, CPU cost, and options (`cpu_features`, `extractors_for`). Add unsupported dimensions/bit depths to `cpu_metrics_unfit` (**not automatically checked**).
   - Result ordering in `column_keys` (append to the end of its group to preserve file order).
   - Vulkan engine hookup (`gpu_cpu_metrics.cpp`).
   - **Measured GPU time and VRAM cost** in `metric_costs` (`gpu_share.cpp`, noting test GPU and method) so the GPU scheduler packs passes accurately.
   - Documentation and CLI help: update `docs/USER_GUIDE.md`, the shared comparison and BD-rate key list, and the target list in `cli/argument_texts.cpp`. The describe test checks all three against the registry.

   Append the key to `app/video_metric_columns.inc` before building. Keep the existing physical column numbers stable.
   Check the mapping with `vml_app_tests --gtest_filter=VideosTable.*`, then run the full test suite and update the ~20 exhaustive metric-list tests (verifying only the new metric changed).

4. **Update docs & translations:**
   - If the metric is GPU-only via Vship, update the GPU-only notice in `app/row_metrics.cpp`.
   - Document the metric in `docs/USER_GUIDE.md`, `docs/CLI.md`, and `docs/RESULTS_JSON.md` (if it adds JSON fields).
   - Run `scripts/i18n_catalog.py check` and update all 20 translation catalogs.

5. **Add golden test cases:** Add a real-clip case (and GPU route case) in `tests/golden/cases.json`.

6. **Manual end-to-end check:** Verify its column, graph, tooltip, Worst Frames, Weak segments, exports, cache reuse, and `vml-cli devices` output on a real video.

> **Moving an existing metric to another engine:** Update `.scorer` in step 2 and run `AddingAMetric.*`—the test will list everything the new engine requires.
