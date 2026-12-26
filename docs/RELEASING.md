# Release Checklist

End-to-end validation and publishing steps for a VideoMetricsLab release.

## 1. Freeze & Update Bundled Dependencies

1. **Select a clean commit:** Record the exact commit hash. Keep individual bug fixes in separate commits.
2. **Publish `libvmaf-fast` first:** Official releases cannot ship a local development build (`build_release.ps1` rejects `release: false` in `resources/tools/libvmaf/libvmaf-fast.json`).
   - Run `libvmaf-fast`'s own checks (`fast/scripts/package.ps1`) and publish its GitHub release.
   - Update `libvmaf_fast_release` and its SHA-256 in `scripts/pins.json`.
   - Run `scripts/fetch_libvmaf_fast.ps1` and commit the installed files.
3. **Update `splot` (AV2 decoder):** Update `splot_commit` in `scripts/pins.json` to the latest `master` commit, run `scripts/build_splot.ps1` (macOS: `scripts/build_splot_macos.sh`), commit the binaries, and verify an AV2 pair decodes cleanly.

## 2. Build & Automated Verification

4. **Build the release package:** Run `scripts/build_release.ps1` (without `-AllowLocalLibvmaf`; see [BUILD.md](BUILD.md)). Confirm `--self-test` reports zero failures and only expected platform warnings (e.g., another GPU vendor's decoder).
5. **Run unit tests, UI checks & CI:**
   - Run `ctest --preset windows-release` and `ctest --preset windows-debug` from `cpp/`.
   - Run `vml_appearance_tests` on-screen (`VML_TEST_ON_SCREEN=1`) to verify both light and dark looks.
   - Trigger GitHub Actions CI (**Actions > CI > Run workflow**) and verify it passes.
   - Run `--self-test` on each GPU vendor (NVIDIA, AMD, Intel, Apple Silicon) and record FFmpeg and GPU driver versions.
6. **Run the golden suite & cross-vendor parity:**
   - Run `golden.py` ([cpp/README.md](../cpp/README.md)) against the previous release's package, and a second time with `--seed-app` set to the previous release's `vml-cli` to verify cache backward compatibility. Every case must match unless an intentional change is documented.
   - Run on macOS, AMD, and Intel (`--without cvvdp` on Intel iGPU) and verify route parity against Windows NVIDIA using `golden.py parity`. Any unexplained difference outside `parity_exceptions.json` blocks the release.

## 3. Manual & Hardware Validation

7. **Verify all metrics & GPU/CPU parity:**
   - Test all 23 metrics, including 3-SSIM and the three PU21 metrics on PQ inputs, plus SSIMULACRA2 and Butteraugli on both Vship-fast GPU and CPU engines.
   - After updating `Vship-fast`, verify SSIMULACRA2, Butteraugli, and CVVDP against the previous build and `libjxl` on both NVIDIA and Intel GPUs.
   - Verify saved-result round-trip, backend-specific cache reuse, still comparison, and independent Bitrate Viewer runs.
   - On NVIDIA, compare a 30-minute 4K run with **Calculate metrics on** set to GPU vs. CPU: all non-VMAF metrics must be identical, and VMAF/NEG within 0.002 per frame.
8. **Test Video Compare playback (all GPU vendors):** Verify H.264, HEVC, AV1, VP9, VVC (H.274 and AFGS1 film grain), ProRes, raw `.266`, native HDR and SDR tone-mapping, audio sync, seeking, encode switching, and hold-to-compare (`S`).
9. **Test clean-machine portability:** Extract the Windows zip on a machine without Visual Studio installed. Verify it launches, passes `--self-test`, detects external FFmpeg, and prompts cleanly when FFmpeg is absent.

## 4. Licensing, Notes & Publishing

10. **Audit third-party notices:** Verify all bundled components, versions, hashes, and licenses in [THIRD_PARTY.md](THIRD_PARTY.md) (Qt 6.12.0 LGPL 3 + BSD 3-Clause translations, MSVC runtime, FFmpeg libraries + VVdeC, dav1d, splot, libvmaf-fast, Vship, nlohmann/json, miniz, libjxl/skcms).
11. **Write changelog & release notes:**
    - Choose the release version/tag (never derive versions from commit counts). Use patch numbers (`X.Y.Z`) only for important bug fixes to `X.Y`—this triggers the red **Important update** banner for users on `X.Y` (and if `X.(Y+1)` already exists, it must include the fix too).
    - Open with a concise 1-sentence summary before any headings or lists (displayed in the in-app *"What you've missed"* dialog).
    - Under bug fixes, list only bugs present in a previously released version (exclude bugs introduced and fixed during the current development cycle).
12. **Generate SHA-256 checksums:**
    - Windows: `Get-FileHash -Algorithm SHA256 VideoMetricsLab-windows.zip`
    - macOS: `shasum -a 256 VideoMetricsLab-macos-arm64.zip`
13. **Upload & publish:** Upload both archives and checksums under the exact filenames `VideoMetricsLab-windows.zip` and `VideoMetricsLab-macos-arm64.zip` (required by the in-app update checker). Mark the release as **Latest** only after both platform packages have finished uploading.

> **Note:** GitHub Actions CI checks compilation and offscreen unit tests only—not GPU correctness or binary licensing. Never include real user caches or settings in a source archive or release zip.
