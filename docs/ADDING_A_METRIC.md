# Adding a metric

A metric is one entry in the registry. From it come its column, graph, tick, command line key, saved scores and
exports. What the entry cannot hold has a place of its own, and a test names each place a new metric still lacks.
Paths are in `cpp/`; `vml/...` is in `cpp/core/include`.

1. **The calculation.** On the CPU: an extractor in [libvmaf-fast](https://github.com/4KVCD/libvmaf-fast), or an engine
   of the app's own (`core/src/perceptual_cpu.cpp`). On the GPU: a feature class of libvmaf-fast's Vulkan engine and its
   line in the engine's table of metrics (name, planes, options), or a handler in
   [Vship-fast](https://github.com/4KVCD/Vship-fast). The GPU's scores must agree with the CPU's; where they cannot,
   they are saved apart (`vml/score_identity.h`).
2. **The entry**, in `registry` (`core/src/metrics.cpp`), with its key, texts, unit, direction and bands. Copy the
   entry of a metric that is scored the same way. The compiler refuses one that leaves out what matters. Four fields
   decide how it is scored:
   - `.scorer`: what can score it, and so where it runs (`MetricScorer` in `vml/metrics.h`).
   - `.looks_around`: whether a frame's score reads the frames around it. **No test can check this one**: score a range
     in the middle of a video and the whole video; the range's first frames must have the same scores.
   - `.reads_chroma`: whether it reads the U and V planes.
   - `.route_choice`: the GPU/CPU choice it follows, where the Vulkan engine takes it.

   A metric of three planes has four entries: itself and its Y, U and V (`.plane_of`). New metrics are Specialized,
   ticked but hidden at first, unless the maintainer agrees otherwise (`.section`).
3. **Run the test.** `vml_tests --gtest_filter=AddingAMetric.*` names the metric, the file and what belongs there, until
   nothing is missing. It asks for:
   - its few words and tooltip text (`guides`); ranges only with a source, the app's own bands or its authors' scale;
   - its tick in new settings (`default_compute_<key>`);
   - libvmaf's extractor and feature for it, and what it costs the CPU (`cpu_features`; `extractors_for` where the
     extractor takes options);
   - its place among a result's scores (`column_keys`: at the end of its group, as files keep this order);
   - where the engine takes it, its start and its scores there (`gpu_cpu_metrics.cpp`);
   - **its GPU time and memory, measured** (`metric_costs` in `gpu_share.cpp`, which says on which GPU and how). They
     decide what runs beside it;
   - its key in the user guide's list.

   `vml_app_tests --gtest_filter=VideosTable.*` asks for its column in the Videos table (`app/row_cells.h` and `.cpp`).
4. **Texts.** Add its words to the user guide, and to `docs/RESULTS_JSON.md` where its JSON has parts of its own. Then
   `scripts/i18n_catalog.py check` lists what each of the 20 translations lacks; a test fails until none does.
5. **A golden case** that scores it on a real clip (`tests/golden/cases.json`), and one for its GPU route.
6. **Look at it** in a real run: its column, graph and tooltip, Worst Frames, Weak segments, an export, a saved score
   found again, and `vml-cli devices`.

Moving a metric to another engine is the same with step 2 cut to `.scorer`: the test then asks for what the new one
needs.
