# Known Limitations

Current platform, hardware, and format limitations in VideoMetricsLab. Behavior can vary across GPUs, drivers, displays, and media containers; Windows is the primary tested platform.

## Scoring & Metrics

- **Heavy concurrent GPU load:** Another program saturating the GPU can cause hardware video decoders to output corrupted frames without reporting an error (observed on RTX 5090). VideoMetricsLab's built-in decoders detect this and automatically restart on the CPU with a note, but external FFmpeg GPU decoding (used for raw bitstreams, odd resolutions, and unsupported formats) cannot detect it. Avoid scoring while another app saturates the GPU, or disable GPU decoding.
- **CVVDP is GPU-only:** CVVDP has no CPU fallback. Without a compatible GPU, CVVDP is skipped while all other selected metrics run normally.
- **>8-bit XPSNR edge cases:** Because FFmpeg's `xpsnr` filter misreads >8-bit video at certain widths, VideoMetricsLab always computes >8-bit XPSNR internally. For inputs the internal path cannot handle (VFR, >12-bit, odd dimensions above 2048×1152, or FFmpeg-route resolution tests), XPSNR fails with an explanation while other metrics succeed.
- **XPSNR subsampling:** XPSNR always scores every frame regardless of the subsampling setting.
- **Non-VMAF quality bands:** Threshold bands shown in graphs for non-VMAF metrics are calibrated heuristics, not standardized equivalents of VMAF scores.

## Auto-Alignment

- **Same-duration mismatches:** Automatic content alignment only triggers when test and reference durations differ (at the same constant frame rate). Two videos of the same duration with dropped or duplicated frames are scored frame-for-frame as-is.
- **Raw bitstreams:** Containerless streams (`.264`, `.265`, etc.) cannot be auto-aligned; mux them into MKV or MP4 first.
- **Clips deep inside long videos:** Very short clips cut from deep inside a long film may report *"Not sure how these line up"*. Enter an approximate start time in the reference's **Start offset** field (e.g., `42:00`) so alignment searches around that timestamp.

## Decoding & Playback

- **Hardware & platform differences:** Hardware decode support and real-time playback speed depend on your GPU, driver, and codec. On macOS, VVC always decodes on the CPU, and playing two 4K 8-bit 120 fps HEVC streams simultaneously may repeat frames (10-bit plays smoothly at 120 fps).
- **HDR presentation:** Video Compare outputs native HDR10/HLG on Windows (when Windows HDR is enabled) and on macOS HDR displays; on other setups it tone-maps to SDR. Visual appearance depends on stream metadata and display settings. Streams that fall back to FFmpeg playback do not support native HDR presentation.
- **Driver shutdown delay under heavy CPU load:** When other applications keep the CPU at 100% (such as an active encode or build), GPU drivers can take several seconds to release a decoder—causing brief pauses between passes or on app close. Scores are unaffected.
- **Concatenated files:** Seeking past a splice point in a stream-copied concatenation of multiple files can land a few frames off.

## Files & Distribution

- **Windows MAX_PATH (260 characters):** Saving results can fail if the cache folder path plus filename exceeds 260 characters.
- **Unsigned binaries:** Windows releases are unsigned and macOS builds are not notarized, triggering first-run OS warnings. Always verify you downloaded from the official GitHub Releases page before proceeding (see [Troubleshooting](TROUBLESHOOTING.md#windows-smartscreen-or-macos-gatekeeper-warning)).

See [Release Checklist](RELEASING.md) for what is validated before every release.
