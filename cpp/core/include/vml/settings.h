// Persistent application preferences stored in settings.json. Backward-compatible
// with older settings files.
#pragma once

#include <array>
#include <chrono>
#include <filesystem>
#include <optional>
#include <set>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "vml/metrics.h"
#include "vml/notifications.h"

namespace vml {

// Exportable item keys (Settings::export_items) in UI order: results, per-frame
// scores ("frames"), graphs, worst frames, and weak segments.
const std::vector<std::string>& export_item_keys();
// Export file format keys (Settings::export_formats) in UI order ("json", "csv").
// Graphs are always exported as PNG images regardless of format checkboxes.
const std::vector<std::string>& export_format_keys();

struct Settings;
struct VmafOptions;
// Returns active export items from `settings` (only "graphs" remains if no format is checked).
std::vector<std::string> exported_items(const Settings& settings);

// Environment variable overriding the default app data directory (~/.videometricslab)
// for both the GUI and CLI.
inline constexpr const char* app_data_variable = "VML_HOME";

// Returns the app data directory (settings.json, results_cache, logs, GPU checks):
// resolved `VML_HOME` if set and non-empty, otherwise `~/.videometricslab`.
std::filesystem::path app_data_folder();

struct Settings {
    // Directory containing ffmpeg and ffprobe; empty searches PATH.
    std::string ffmpeg_dir;
    // Saved-results cache directory; empty uses the per-user default.
    std::string cache_dir;
    // Default directory for CSV/PNG exports; empty prompts each time.
    std::string export_dir;
    // Items included in manual and post-run exports (export_item_keys());
    // per-frame scores ("frames") are off by default due to file size.
    std::vector<std::string> export_items = {"results", "graphs", "worst_frames", "weak_segments"};
    // Output formats for structured exports (export_format_keys()).
    std::vector<std::string> export_formats = {"json", "csv"};
    bool export_zip = true;
    // Output formats for card quick-save buttons (export_format_keys()); graphs always save as PNG.
    std::vector<std::string> quick_save_formats = {"json", "csv"};
    // Auto-export after each run: "beside" test video, or "folder" (`export_dir`,
    // falling back to beside the test video when `export_dir` is empty).
    bool after_run_export = false;
    std::string after_run_place = "beside";

    // Default per-video options applied to newly added videos (overridable per row).
    bool default_gpu_decode = true;
    bool default_compute_psnr = true;
    bool default_compute_ssim = true;
    bool default_compute_xpsnr = true;
    // Specialized metrics (metrics_hidden_at_first()): checked by default but
    // hidden until enabled in Add/remove metrics.
    bool default_compute_psnr_yuv = true;
    bool default_compute_psnr_yuv_mse = true;
    bool default_compute_vmaf_yuv = true;
    bool default_compute_ssim_yuv = true;
    bool default_compute_ms_ssim = true;
    bool default_compute_ms_ssim_yuv = true;
    bool default_compute_psnr_hvs = true;
    bool default_compute_cambi = true;
    bool default_compute_ciede2000 = true;
    bool default_compute_vmaf = true;
    bool default_compute_vmaf_neg = true;
    bool default_compute_vmaf_v1 = true;
    // Off by default because it only scores PQ (HDR10) videos and fails on SDR.
    bool default_compute_vmaf_hdr = false;
    bool default_compute_3ssim = true;
    bool default_compute_hdr_psnr = true;
    bool default_compute_hdr_ssim = true;
    bool default_compute_hdr_ms_ssim = true;
    bool default_compute_ssimulacra2 = true;
    bool default_compute_butteraugli = true;
    bool default_compute_cvvdp = true;
    // Run VMAF v0.6.1, NEG, and v1 on the GPU by default.
    bool default_vmaf_on_gpu = true;
    // Run CAMBI, CIEDE2000, and MS-SSIM on the GPU (older settings files inherit default_vmaf_on_gpu).
    bool default_cambi_on_gpu = true;
    bool default_ciede2000_on_gpu = true;
    bool default_ms_ssim_on_gpu = true;
    bool default_structural_on_gpu = false;
    bool default_psnr_on_gpu = true;
    bool default_ssim_on_gpu = true;
    bool default_xpsnr_on_gpu = true;
    bool default_psnr_hvs_on_gpu = true;
    // Default Vship build for SSIMULACRA2, Butteraugli, and CVVDP
    // ("vship-fast", "vship", "vship-hip", or "vship-cuda").
    std::string default_vship_build = "vship-fast";
    // Default film-grain handling for videos with optional synthesis: "with",
    // "without", or "" to prompt when starting a run.
    std::string film_grain_default;
    std::string graph_metric = "vmaf";
    // Number of worst frames listed in the Worst Frames tab (10, 25, 50, or custom up to 999).
    int graph_worst_frames = 10;
    // Keep the selected metric synchronized between Metric Graphs and Worst Frames.
    bool sync_metric_across_tabs = true;
    // Metric Graphs hover readout (GUI-only): "full" or "compact", corner
    // ("upper_left", "upper_right", "lower_left", "lower_right"), and auto-flip
    // away from the pointer.
    std::string graph_readout = "full";
    std::string graph_readout_corner = "upper_left";
    bool graph_readout_flip = false;
    // Readout text color ("default", "accent", or "custom" with "#rrggbb" in
    // `readout_text_custom`). Ignored under high-contrast themes.
    std::string readout_text = "default";
    std::string readout_text_custom;
    // Graph styling shared by the GUI and exported PNGs: palette ("standard" or
    // "colorblind"), line width ("thin", "medium", "thick"), and per-video
    // overrides as JSON array of {"path", "color", "dash"} (series_colors.h).
    std::string graph_palette = "standard";
    std::string graph_line_width = "thin";
    std::string graph_video_looks = "[]";
    // Default profile's weak-segment rules (weak_frames.h): CLI-style condition
    // strings (empty uses the shown metric's first weak band), match-all flag,
    // minimum length, and merge gap in frames.
    std::vector<std::string> weak_segment_conditions;
    bool weak_segments_all = false;
    int weak_segment_min_frames = 1;
    int weak_segment_merge_frames = 0;
    // Additional named weak-segment profiles as JSON (segment_profiles.h) and
    // active profile name ("" or unknown means Default).
    std::string weak_segment_profiles_json = "[]";
    std::string weak_segment_profile;

    // Double GPU concurrency budget (gpu_pass_capacity_doubled); helps only on
    // high-end GPUs. Replaces legacy "gpu_metrics_together".
    bool more_gpu_metrics_at_once = false;
    // Preferred scoring GPU by DirectX adapter name (with " #N" disambiguator);
    // empty selects automatically (preferring discrete). Takes effect on restart.
    std::string gpu;
    // Decode VVC on the GPU via vvdec-vulkan when GPU metrics can consume it;
    // false (default) uses CPU VVdeC. Produces identical scores.
    bool vvc_decode_on_gpu = false;
    // Hash test video bitstreams after saving so remuxed test videos hit the
    // cache (StreamFingerprinter). Off by default due to full-file read cost.
    bool recognise_test_remuxes = false;
    // Reuse saved results when available instead of recomputing.
    bool use_cache = true;
    // When a run scores fewer pairs than expected, decode-count files that lack
    // a header frame count to detect pairing mismatches (frame_pairing.h). Off by default.
    bool check_frame_counts = false;
    // Automatically align test videos whose duration differs from the reference
    // by content (pair_alignment.h / CLI `--align on`).
    bool align_by_content = true;
    // Allow full-video decode fallback during content alignment for unseekable
    // streams (CLI `--align-whole-video`).
    bool align_whole_video = true;

    bool check_for_updates = true;
    // Prompt before closing the window while a run is active.
    bool confirm_close_during_run = true;
    // Enable global GUI shortcuts (F5, Ctrl+O, Ctrl+1..8); Tab, Ctrl+Tab, and
    // Video Compare shortcuts always stay active.
    bool keyboard_shortcuts = true;
    // User-customized keyboard and Video Compare mouse bindings as JSON maps
    // (app/key_bindings.h). Omitted from settings.json when empty.
    std::string key_bindings_json = "{}";
    std::string mouse_bindings_json = "{}";
    std::string skipped_update_version;
    // Last update notice already auto-opened ("<version> <kind>"), shown once.
    std::string opened_update_notice;
    // The one-time hint at Add/remove metrics was shown, or the user has changed the shown metrics.
    bool metrics_hint_shown = false;
    std::string language;
    std::string theme;
    // Custom accent color ("#rrggbb"), or "" for system accent.
    std::string accent_colour;
    // Theme looks for light ("light", "dim", "paper", "desert") and dark
    // ("dark", "mocha", "joker", "nitrate", "phosphor"). Legacy theme="mocha"
    // loads as theme="dark", dark_look="mocha".
    std::string light_look = "light";
    std::string dark_look = "dark";
    // Test video display name shortening (video_names.h): "differs", "ends"
    // (keeping first `video_name_start` and last `video_name_end` chars), or "full".
    std::string video_names = "differs";
    int video_name_start = 10;
    int video_name_end = 16;
    // Restore window position and/or size on startup (legacy files without
    // `remember_window_position` inherit `remember_window_size`).
    bool remember_window_position = true;
    bool remember_window_size = true;
    // Saved window dimensions; defaults indicate no saved size.
    int window_width = 1280;
    int window_height = 800;
    // Base64-encoded Qt saveGeometry() state (screen, position, size, maximized).
    std::string window_geometry;
    // Exact unmaximized Windows frame rect ("left,top,width,height@dpi" in
    // physical pixels, TitleBar::place) to avoid Qt's per-launch drift with a
    // custom title bar.
    std::string window_place;
    std::string last_reference_dir;
    std::string last_test_dir;
    bool remember_videos = false;
    std::string remembered_reference;
    std::vector<std::string> remembered_tests;
    bool highlight_best_worst = false;
    std::string frame_preview_color_mode = "display_aware";
    int compare_decoded_videos = 3;
    // Video Compare playback loop toggle and pre/post-frame window (ms).
    bool compare_loop = false;
    int compare_loop_before_ms = 1000;
    int compare_loop_after_ms = 1000;
    // Exported PNG graph palette ("light", "dark", or "window") and optional
    // custom background/text hex color overrides ("#rrggbb").
    std::string export_graph_theme = "light";
    std::string export_graph_background;
    std::string export_graph_text;
    // Metric keys hidden from the Videos table (and excluded from scoring).
    std::vector<std::string> hidden_metrics = metrics_hidden_at_first();
    // Show and score individual Y/U/V planes for YUV metrics (MetricDefinition::plane_of).
    bool show_yuv_planes = false;
    // All metrics known when settings were last saved, so newly introduced
    // hidden-by-default metrics stay hidden on upgrade (load_from()).
    std::vector<std::string> listed_metrics;
    // Custom column order for non-plane metrics in the Videos table (empty = registry order).
    std::vector<std::string> metric_order;
    // User-defined CVVDP display presets JSON and default preset name ("" = Automatic).
    std::string cvvdp_presets_json = "[]";
    std::string cvvdp_default_preset;
    // Run-completion notification filters, minimum duration (minutes), and message templates.
    bool notify_finished = true;
    bool notify_with_failures = true;
    bool notify_cancelled = true;
    int notify_min_minutes = 0;
    std::string notify_title = std::string(standard_notification_title);
    std::string notify_message = std::string(standard_notification_message);
    std::string notify_video_line = std::string(standard_notification_video_line);
    // Encrypt stored notification tokens/webhooks for the current OS user (stored_secret).
    bool notify_secrets_encrypted = true;
    // Pushover credentials (stored_secret) and priority (-2..1).
    bool pushover_enabled = false;
    std::string pushover_user;
    std::string pushover_token;
    int pushover_priority = 0;
    // Discord webhook (stored_secret), mention target, mention trigger ("problems"|"always"), and silent flag.
    bool discord_enabled = false;
    std::string discord_webhook;
    std::string discord_mention;
    std::string discord_mention_when = "problems";
    bool discord_silent = false;
    // Gotify server URL, app token (stored_secret), and priority (0..10).
    bool gotify_enabled = false;
    std::string gotify_url;
    std::string gotify_token;
    int gotify_priority = 5;
    // ntfy server URL, topic and optional access token (both stored_secret), and priority (1..5).
    bool ntfy_enabled = false;
    std::string ntfy_url = "https://ntfy.sh";
    std::string ntfy_topic;
    std::string ntfy_token;
    int ntfy_priority = 3;
    // Pushbullet access token (stored_secret) and optional target device iden.
    bool pushbullet_enabled = false;
    std::string pushbullet_token;
    std::string pushbullet_device;
    // Slack incoming webhook URL (stored_secret).
    bool slack_enabled = false;
    std::string slack_webhook;
    // Telegram bot token (stored_secret), chat ID/@channel, and silent flag.
    bool telegram_enabled = false;
    std::string telegram_token;
    std::string telegram_chat;
    bool telegram_silent = false;
    // Custom JSON webhook URL and optional header (e.g. "Authorization: Bearer ...").
    bool webhook_enabled = false;
    std::string webhook_url;
    std::string webhook_header;
    // Saved Results table column widths (px) and hidden column keys ("reference", "saved", "metrics", "size").
    std::vector<int> saved_results_column_widths;
    std::vector<std::string> saved_results_hidden_columns;
    // Saved Results multi-score display: "used" (single card with count badge) or "each" (one card per score).
    std::string saved_score_versions = "used";
    // Rule for selecting among multiple saved scores per metric (pick_saved_score()):
    // "videos" | "newest" | "newest_app", with device ("any"|"gpu"|"cpu") and
    // engine ("any"|"app"|"ffmpeg") tiebreakers.
    std::string saved_score_pick = "videos";
    std::string saved_score_device = "any";
    std::string saved_score_engine = "any";
    // Columns shown in the Saved Results details panel after metric and score.
    std::vector<std::string> saved_details_columns{"min", "max", "worst_1", "saved", "device", "made", "model"};

    // Loads settings.json (creating its folder if needed). Falls back to defaults
    // if missing or corrupted (backing up corrupted files in `damaged`), or if
    // unreadable after `patience` (setting `unopened` so save_to() refuses to overwrite).
    static Settings load();
    // Loads settings from an explicit path (used by tests and load()).
    static Settings load_from(const std::filesystem::path& file,
                              std::chrono::milliseconds patience = std::chrono::seconds(1));
    // Strictly loads a user-specified settings file (CLI `--settings`), throwing
    // std::runtime_error if missing or invalid JSON. Never writes to disk.
    static Settings load_checked(const std::filesystem::path& file);
    // Parses settings.json text with the same per-field fallback behavior as load_from().
    static Settings from_object_text(const std::string& text);
    // Returns a fresh Settings instance with all default values.
    static Settings defaults();
    // Returns the default settings.json path inside app_data_folder().
    static std::filesystem::path file();

    // Merges only keys changed relative to `before` (plus `imported` keys) into
    // `file`, preserving concurrent edits from other processes and unknown keys
    // from newer versions. Retries up to ~4 s on lock contention; backs up and
    // replaces a corrupted file, but refuses to overwrite an unreadable one.
    std::optional<std::string> save_changes(const Settings& before, const std::filesystem::path& file,
                                            const std::set<std::string>& imported = {}) const;
    // Atomically writes all settings to `file` via replace_private_file()
    // (retrying up to ~3 s if locked). Returns nullopt on success or an error message.
    std::optional<std::string> save_to(const std::filesystem::path& file) const;
    // Serializes these settings to JSON text (matching save_to()).
    std::string text() const;

    // Configured directory paths, or nullopt if empty.
    std::optional<std::filesystem::path> ffmpeg_dir_path() const;
    std::optional<std::filesystem::path> cache_dir_path() const;
    // Copies default FFmpeg/libvmaf metric toggles into `options` (excluding perceptual metrics).
    void take_default_metrics(VmafOptions& options) const;
    // Copies default decode/compute routes (GPU decode, GPU VMAF/CAMBI/CIEDE2000/MS-SSIM,
    // Vship build) into `options`.
    void take_default_routes(VmafOptions& options) const;
    // Default non-FFmpeg perceptual metrics (SSIMULACRA2, Butteraugli, CVVDP) enabled for new videos.
    std::set<std::string> default_extra_metrics() const;
    // Returns a pointer to `default_compute_<key>`, or nullptr for unknown keys.
    bool* default_compute(std::string_view key);
    const bool* default_compute(std::string_view key) const;

    // Transient (not saved): non-empty when settings.json existed but could not
    // be opened; prevents save_to() from overwriting the user's file with defaults.
    std::string unopened;
    // Transient (not saved): non-empty when settings.json was corrupted and backed up.
    std::string damaged;
};

// Propagates only the default route/metric options that changed between `was`
// and `now` into `options`, preserving user overrides on unchanged fields.
void take_changed_defaults(VmafOptions& options, const VmafOptions& was, const VmafOptions& now);

// Normalizes a folder setting string by trimming whitespace and stripping
// surrounding quotes on Windows (e.g. Explorer's "Copy as path").
std::string folder_setting_text(std::string_view text);

// Canonical list of (settings.json key, Settings member pointer) pairs for
// secret notification fields stored via stored_secret and omitted from logs/exports.
const std::vector<std::pair<std::string_view, std::string Settings::*>>& secret_settings();

// Number of non-plane metrics shown in Add/remove metrics.
long long listed_metric_count();
// Returns the hidden metric set for `settings` (empty if all metrics were hidden).
std::set<std::string> hidden_metrics_of(const Settings& settings);
// True if metric `key` is visible (and scored) given `hidden` and `show_yuv_planes`.
bool metric_listed(std::string_view key, const std::set<std::string>& hidden, bool show_yuv_planes);
// Default visible and ticked metric keys for a new video, in registry order.
std::vector<std::string> default_metric_keys(const Settings& settings);
// Returns settings.json keys whose serialized values differ between `before` and `after`.
std::set<std::string> changed_settings(const Settings& before, const Settings& after);
// Sanitizes `mouse_bindings_json` by dropping a single-click "play_pause"
// binding when double-click is also bound (including its default 100% zoom,
// unless explicitly saved as ""), logging when dropped.
std::string mouse_bindings_without_clash(const std::string& json);
// True if `changed` contains any key in `keys`.
bool changed_any(const std::set<std::string>& changed, std::span<const std::string_view> keys);
// Grouped settings.json keys used to trigger UI refreshes when any member changes.
inline constexpr std::array<std::string_view, 6> weak_segment_keys{
    "weak_segment_conditions",   "weak_segments_all",     "weak_segment_min_frames",
    "weak_segment_merge_frames", "weak_segment_profiles", "weak_segment_profile"};
inline constexpr std::array<std::string_view, 3> graph_readout_keys{"graph_readout", "graph_readout_corner",
                                                                    "graph_readout_flip"};
inline constexpr std::array<std::string_view, 2> graph_line_keys{"graph_palette", "graph_line_width"};
inline constexpr std::array<std::string_view, 2> readout_text_keys{"readout_text", "readout_text_custom"};
inline constexpr std::array<std::string_view, 3> video_name_keys{"video_names", "video_name_start", "video_name_end"};
inline constexpr std::array<std::string_view, 4> saved_score_keys{"saved_score_versions", "saved_score_pick",
                                                                  "saved_score_device", "saved_score_engine"};
inline constexpr std::array<std::string_view, 4> export_choice_keys{"export_dir", "export_items", "export_formats",
                                                                    "export_zip"};
inline constexpr std::array<std::string_view, 2> cvvdp_preset_keys{"cvvdp_presets", "cvvdp_default_preset"};
// Key prefix for per-metric default toggle settings (e.g. "default_compute_vmaf").
inline constexpr std::string_view default_compute_prefix = "default_compute_";

}  // namespace vml
