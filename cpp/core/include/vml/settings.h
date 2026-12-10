// The app's preferences, saved in settings.json between sessions: the
// file the Python app (v2.0 and before) kept, read the same way, so a
// profile it left keeps working.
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

// What an export can include (Settings::export_items), in the order Settings
// shows them: results, per-frame scores ("frames"), graphs (every metric's,
// and the bitrate with the reference's), worst frames (every metric's) and
// weak segments. A new kind of export is added here.
const std::vector<std::string>& export_item_keys();
// The formats the files of an export are written in (Settings::export_formats),
// in Settings' order: "json" and "csv". Graphs are images whatever is ticked.
const std::vector<std::string>& export_format_keys();

struct Settings;
struct VmafOptions;
// What an export saves files of: Settings::export_items, less all but the
// graphs while no format is ticked.
std::vector<std::string> exported_items(const Settings& settings);

// The environment variable that names the folder of the app's own files in
// place of the user's home/.videometricslab: a profile of its own, for the
// window and the command line alike.
inline constexpr const char* app_data_variable = "VML_HOME";

// The folder of the app's own files: settings.json, the saved scores
// (results_cache), the logs and the GPU checks. VML_HOME's folder where it
// is set (not empty), made absolute; else .videometricslab in the user's home.
std::filesystem::path app_data_folder();

struct Settings {
    // The folder holding ffmpeg and ffprobe; empty means "search the PATH".
    std::string ffmpeg_dir;
    // Where finished runs are saved; empty means the per-user default.
    std::string cache_dir;
    // The folder CSV and PNG exports go to; empty means "ask each time".
    std::string export_dir;
    // What an export includes (Settings > Storage > Exports include), the
    // right-click menus' and the one after each run alike: export_items' keys,
    // in any order; and whether as a .zip file or loose files.
    // Per-frame scores are left out until asked for: a long video's are big.
    std::vector<std::string> export_items = {"results", "graphs", "worst_frames", "weak_segments"};
    // The formats results and weak segments are written in, each ticked one:
    // export_format_keys' keys.
    std::vector<std::string> export_formats = {"json", "csv"};
    bool export_zip = true;
    // The formats a card's save icon writes what it shows in (Settings >
    // Storage > Quick saves): export_format_keys' keys. Graphs are PNG
    // images whatever is ticked.
    std::vector<std::string> quick_save_formats = {"json", "csv"};
    // Whether each video is exported after its run, and where: "beside" next
    // to the test video, "folder" in export_dir (next to the test video while
    // that is empty).
    bool after_run_export = false;
    std::string after_run_place = "beside";
    // Before export_items, read only to carry their choice over (never
    // saved): after each run, results and graphs as a .zip ("" not,
    // "beside", "folder"), and weak segments as JSON and CSV, likewise.
    std::string auto_export;
    std::string auto_export_segments;

    // What a newly added video starts with (each row's own settings are
    // edited in the window's Options panel).
    bool default_gpu_decode = true;
    bool default_compute_psnr = true;
    bool default_compute_ssim = true;
    bool default_compute_xpsnr = true;
    // The Specialized metrics (metrics_hidden_at_first(): these and those
    // below) are ticked, but hidden at first: calculated once shown in
    // Add/remove metrics. Settings saved before keep their ticks.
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
    // Shown but unticked at first: it scores PQ (HDR10) videos only, and
    // ticked, every SDR video's run would fail it.
    bool default_compute_vmaf_hdr = false;
    bool default_compute_ssimulacra2 = true;
    bool default_compute_butteraugli = true;
    bool default_compute_cvvdp = true;
    // Whether VMAF v0.6.1, NEG and v1 run on the GPU.
    bool default_vmaf_on_gpu = true;
    // Whether CAMBI, CIEDE2000 and MS-SSIM run on the GPU (VmafOptions' cambi_on_gpu...). A settings file from
    // before them gives them default_vmaf_on_gpu's value, which they followed then.
    bool default_cambi_on_gpu = true;
    bool default_ciede2000_on_gpu = true;
    bool default_ms_ssim_on_gpu = true;
    // The Vship build new videos use for SSIMULACRA2, Butteraugli and CVVDP
    // (vship_build_value: "vship-fast", "vship", "vship-hip" or "vship-cuda").
    std::string default_vship_build = "vship-fast";
    // How a video with film grain it can be scored with or without is scored
    // until its own choice is made: "with", "without", or "" to ask at
    // Calculate metrics (VideoInfo::with_film_grain).
    std::string film_grain_default;
    std::string graph_metric = "vmaf";
    // How many dips the Worst Frames tab's Worst frames list shows (10, 25, 50, or Custom...'s number up to 999).
    int graph_worst_frames = 10;
    // The metric chosen on Metric Graphs or Worst Frames shown on the other
    // too, where it has scores (graph_metric holds it); off, each tab keeps
    // its own.
    bool sync_metric_across_tabs = true;
    // Metric Graphs' readout over the graph (Settings > Appearance > Readout):
    // "full" (every metric a line has) or "compact" (the metric shown only);
    // the corner of the plot it sits in, "upper_left", "upper_right",
    // "lower_left" or "lower_right"; and whether it moves to the other side
    // while the pointer is under it. The window's only: no export or command
    // line output shows the readout.
    std::string graph_readout = "full";
    std::string graph_readout_corner = "upper_left";
    bool graph_readout_flip = false;
    // Every readout's text colour (Settings > Appearance > Readout: Metric
    // Graphs' and the Bitrate Viewer's): "default" (the window's text
    // colour), "accent" (the accent in use) or "custom"; and the custom
    // colour ("#rrggbb"), kept while another is chosen. An unknown choice, or
    // "custom" without a colour, is the default. A contrast theme's own
    // colours are kept whatever is chosen.
    std::string readout_text = "default";
    std::string readout_text_custom;
    // The graphs' lines (Settings > Appearance > Graphs): the videos'
    // palette, "standard" or "colorblind"; the lines' width, "thin" (as
    // before), "medium" or "thick"; and the looks picked by hand on a
    // video's square, by its path (series_colors.h: a JSON array of
    // {"path", "color", "dash"}, the newest last). Exported graphs draw
    // their lines as these say, as the window does.
    std::string graph_palette = "standard";
    std::string graph_line_width = "thin";
    std::string graph_video_looks = "[]";
    // Metric Graphs' Weak segments, as last set there (saved_segment_rules,
    // weak_frames.h): its conditions as the command line's --segments writes
    // them ("vmaf<90"; none: the metric shown, from its first band of worse
    // frames), whether every one must hold rather than any, the shortest
    // segment and the gap joined across, in frames.
    std::vector<std::string> weak_segment_conditions;
    bool weak_segments_all = false;
    int weak_segment_min_frames = 1;
    int weak_segment_merge_frames = 0;
    // Further weak segment profiles (segment_profiles.h), as JSON text of
    // their list ([{"name", "conditions", "all", "min_frames",
    // "merge_frames"}]); the rules above are the Default profile. The one in
    // use: a name of theirs, or "" (or a name none has) for Default.
    std::string weak_segment_profiles_json = "[]";
    std::string weak_segment_profile;

    // Let twice as much GPU work share the GPU at once (gpu_pass_capacity_doubled): faster only on very
    // powerful GPUs. The old "gpu_metrics_together" (Vship's metrics in one pass) is no longer read.
    bool more_gpu_metrics_at_once = false;
    // The GPU the app scores on (gpu_choice.h), by the name DirectX gives it,
    // with its place where two GPUs have that name ("... #2"); empty for
    // automatic, a discrete GPU first. Applies from the app's next start.
    std::string gpu;
    // Decode a VVC video on the GPU (vvdec-vulkan, its pictures handed over to the GPU metrics) where the GPU
    // metrics can take them; otherwise, and by default, the app's VVdeC on the CPU. The scores are the same.
    bool vvc_decode_on_gpu = false;
    // Recognise a test video remuxed after it was scored (raw, MKV, MP4) by
    // its stream (metric_cache.h's StreamFingerprinter): each test video is
    // read once more after its scores are saved, which takes as long as
    // reading the file. Off by default.
    bool recognise_test_remuxes = false;
    // Use a saved result instead of calculating again.
    bool use_cache = true;
    // When a run of two videos scored fewer frame pairs than their lengths
    // hold, their frames are counted to tell whether they were paired out of
    // step (frame_pairing.h): the counts their files state, always; with
    // this, a file that states none is read through to count them. Off by
    // default: minutes for a film on a network drive.
    bool check_frame_counts = false;
    // A test video whose length differs from the reference's (and nothing
    // else) is lined up with it by content as it is added
    // (pair_alignment.h): lined up from the start, its common length is
    // scored. The command line's --align on (its default) does the same.
    bool align_by_content = true;
    // With align_by_content: a pair whose videos can't be read from the
    // middle (alignment_reader.h's whole_reads) is lined up by decoding
    // them from their start, minutes for a film. Off: such a pair isn't lined
    // up, and its row says why. The command line's --align-whole-video.
    bool align_whole_video = true;

    bool check_for_updates = true;
    // Whether closing the window during a run asks first (the run stops):
    // off once "Don't ask again" was ticked, back on in Settings > General.
    bool confirm_close_during_run = true;
    // The window's shortcut keys (F5, Ctrl+O, Ctrl+1 to Ctrl+8...): off, they
    // do nothing; Tab, Ctrl+Tab and Video Compare's keys work either way.
    bool keyboard_shortcuts = true;
    // Settings > Shortcuts: the keys and Video Compare's mouse gestures the
    // user changed, as JSON objects (app/key_bindings.h reads them): action
    // id to its keys, gesture id to its action. Written only when not empty.
    std::string key_bindings_json = "{}";
    std::string mouse_bindings_json = "{}";
    std::string skipped_update_version;
    std::string language;
    std::string theme;
    // The accent colour, "#rrggbb", or "" for the system's.
    std::string accent_colour;
    // VML Modern's look for light ("light", "dim", "paper" or "desert") and
    // for dark ("dark", "mocha", "joker", "nitrate" or "phosphor"); theme picks
    // which is shown, "" (the
    // system's) either. A theme of "mocha", from before there were looks, is
    // read as "dark" with the dark look "mocha".
    std::string light_look = "light";
    std::string dark_look = "dark";
    // How the window shows a test video's name (video_names.h): "differs"
    // (what tells the videos shown apart, their shared start and end left
    // out), "ends" (its first video_name_start and last video_name_end
    // characters) or "full". Tooltips, exports and file names keep the
    // whole name.
    std::string video_names = "differs";
    int video_name_start = 10;
    int video_name_end = 16;
    // Reopen the window where it was last closed (its screen and place), and
    // at the size it was (its width and height, or maximized). Settings saved
    // before the two were apart had one choice for both, remember_window_size:
    // a file without remember_window_position takes that for it.
    bool remember_window_position = true;
    bool remember_window_size = true;
    // The size the window was closed at; these defaults stand for none saved
    // (the window then opens at its default for the screen).
    int window_width = 1280;
    int window_height = 800;
    // Where and how the window was last closed (Qt's saveGeometry, as
    // base64): its screen, place, size and whether maximized. Empty until
    // first saved; the size above is then used, as it was before 2.6.
    std::string window_geometry;
    // Where the window's area was when last not maximized, as Windows has it
    // (VML Modern's own title bar, on Windows): "left,top,width,height@dpi",
    // in physical pixels (TitleBar::place). Set once the window has its own
    // bar, it keeps the place exactly, where Qt's geometry above moved the
    // window a few pixels at each start. Empty: none; the geometry alone.
    std::string window_place;
    std::string last_reference_dir;
    std::string last_test_dir;
    bool remember_videos = false;
    std::string remembered_reference;
    std::vector<std::string> remembered_tests;
    bool highlight_best_worst = false;
    std::string frame_preview_color_mode = "display_aware";
    int compare_decoded_videos = 3;
    // Video Compare's loop: whether it is on (Loop ticked), and how long it
    // plays before and after its frame (ms).
    bool compare_loop = false;
    int compare_loop_before_ms = 1000;
    int compare_loop_after_ms = 1000;
    // Exported graphs' colours (Metric Graphs' and the Bitrate tab's Export
    // PNG): the chart colours of "light", "dark" or "window" (the theme in
    // use), and a background and text colour ("#rrggbb") in place of
    // theirs, none when empty.
    std::string export_graph_theme = "light";
    std::string export_graph_background;
    std::string export_graph_text;
    // The metrics left out of the test-video table (and not calculated).
    std::vector<std::string> hidden_metrics = metrics_hidden_at_first();
    // Add/remove metrics' "Y, U and V of the YUV metrics": the planes of
    // PSNR YUV, SSIM YUV, MS-SSIM YUV, PSNR-HVS-M and VMAF YUV shown and calculated
    // with their metric (MetricDefinition::plane_of).
    bool show_yuv_planes = false;
    // Every metric the window had when the settings were saved: one added
    // since, if hidden at first, is hidden when they are read (load_from).
    std::vector<std::string> listed_metrics;
    // The metrics' order, as the user dragged the Videos table's columns
    // (ordered_metrics: keys of metrics that are not planes); empty, the
    // registry's order, Add/remove metrics' (metrics()).
    std::vector<std::string> metric_order;
    // The CVVDP presets the user saved, as JSON text of their list
    // ([{"name": ..., "settings": ...}]), and the preset new videos start
    // with: "", or a name no preset has, is Automatic (automatic_cvvdp_preset:
    // the SDR or HDR display, as the reference is).
    std::string cvvdp_presets_json = "[]";
    std::string cvvdp_default_preset;
    // Notifications when a run ends (Settings > Notifications,
    // notifications.h): for which outcomes, for runs of at least so many
    // minutes, and the message's templates (title, message, each test
    // video's line).
    bool notify_finished = true;
    bool notify_with_failures = true;
    bool notify_cancelled = true;
    int notify_min_minutes = 0;
    std::string notify_title = std::string(standard_notification_title);
    std::string notify_message = std::string(standard_notification_message);
    std::string notify_video_line = std::string(standard_notification_video_line);
    // Whether the services' keys are stored encrypted for this PC's user
    // (stored_secret), or as they are.
    bool notify_secrets_encrypted = true;
    // Pushover: its user key and application token (as stored_secret keeps
    // them), and the messages' priority (-2 to 1).
    bool pushover_enabled = false;
    std::string pushover_user;
    std::string pushover_token;
    int pushover_priority = 0;
    // Discord: a channel's webhook URL (as stored_secret keeps it); whom a
    // message mentions ("<@&role ID>", "<@user ID>", "@here", "@everyone";
    // "" no one) and when ("problems": a run with failures or cancelled;
    // "always"); and whether a message that mentions no one is sent without
    // a push or a sound.
    bool discord_enabled = false;
    std::string discord_webhook;
    std::string discord_mention;
    std::string discord_mention_when = "problems";
    bool discord_silent = false;
    // Gotify: its server's address, an application's token (as stored_secret
    // keeps it), and the messages' priority (0 to 10).
    bool gotify_enabled = false;
    std::string gotify_url;
    std::string gotify_token;
    int gotify_priority = 5;
    // ntfy: its server's address, the topic (whose name is its password, so
    // kept as a secret), an access token where the topic needs one, and the
    // messages' priority (1 to 5).
    bool ntfy_enabled = false;
    std::string ntfy_url = "https://ntfy.sh";
    std::string ntfy_topic;
    std::string ntfy_token;
    int ntfy_priority = 3;
    // Pushbullet: an access token, and a device's iden ("" every device).
    bool pushbullet_enabled = false;
    std::string pushbullet_token;
    std::string pushbullet_device;
    // Slack: an incoming webhook's URL.
    bool slack_enabled = false;
    std::string slack_webhook;
    // Telegram: a bot's token, the chat's ID (or a public channel's
    // @name), and whether messages are sent without a sound.
    bool telegram_enabled = false;
    std::string telegram_token;
    std::string telegram_chat;
    bool telegram_silent = false;
    // A webhook of the user's own (Home Assistant, n8n, a script): its URL
    // and a header sent with it ("Authorization: Bearer ...", or ""). It
    // gets the run as JSON (webhook_request).
    bool webhook_enabled = false;
    std::string webhook_url;
    std::string webhook_header;
    // The Saved Results table's columns (saved_results_panel.h): their
    // widths in pixels, one a column in its order (Test video, Reference,
    // Saved, Metrics, Size), or none for widths fitted to the tab; and the
    // columns hidden by their key ("reference", "saved", "metrics", "size";
    // the test video's is always shown).
    std::vector<int> saved_results_column_widths;
    std::vector<std::string> saved_results_hidden_columns;
    // Saved Results' scores (Settings > Saved Results): with several saved
    // scores of one metric, a card for the one used, marked with how many
    // are saved ("used"), or a card for each ("each").
    std::string saved_score_versions = "used";
    // Which of a metric's several saved scores is used, unless one is picked
    // (pick_saved_score): "videos", the one the Videos tab would use with
    // these settings; "newest"; or "newest_app", the one made by the newest
    // version of the app. With "newest" and "newest_app", those made on
    // saved_score_device ("any", "gpu" or "cpu") and by saved_score_engine
    // ("any"; "app", the app's own; "ffmpeg") come first.
    std::string saved_score_pick = "videos";
    std::string saved_score_device = "any";
    std::string saved_score_engine = "any";
    // The columns of Saved Results' details panel (its i button), after the
    // metric and its score, in saved_details_column_keys()'s order.
    std::vector<std::string> saved_details_columns{"min", "max", "worst_1", "saved", "device", "made", "model"};

    // The saved settings: defaults for a missing or damaged file (`damaged`,
    // a copy kept), and for each value of the wrong type (that setting
    // alone); unknown keys are ignored. Reading makes the settings folder if
    // it is missing, as the Python app did. A file there that can't be read
    // (held by another program without sharing, no access, a share gone on
    // the way) is tried again for `patience`, then the defaults are used with
    // `unopened` set: never saved over.
    static Settings load();
    // load() from a given file, for tests.
    static Settings load_from(const std::filesystem::path& file,
                              std::chrono::milliseconds patience = std::chrono::seconds(1));
    // load_from() for a file the user named (the command line's --settings),
    // which must be there and be JSON: throws std::runtime_error saying why
    // not, where load_from() would take the defaults. Writes nothing.
    static Settings load_checked(const std::filesystem::path& file);
    // The settings a settings.json's text holds, read as load_from reads a
    // file: defaults for what it lacks or holds of the wrong type, and for
    // text that is no JSON object.
    static Settings from_object_text(const std::string& text);
    // Every setting at its default, as a new profile has them.
    static Settings defaults();
    // Where settings.json is: in app_data_folder().
    static std::filesystem::path file();

    // Saves what `before` does not have of these settings, and those
    // `imported` (their keys), into the file, and leaves the others in it as
    // they are now: those another program (a second window, the command
    // line's import) has changed since `before` was read stay, and so does
    // what this version does not know or can't read (a newer one's settings).
    // The file is read again before each try of taking its place, where
    // another program holds it. The same setting changed by both is the last one's; a
    // list (the profiles, the hidden metrics) is one setting. A file gone or
    // damaged meanwhile is written whole from these, a copy of the damaged
    // one kept; one that can't be read is left as it is, and said. Takes up
    // to 4 s where another program holds the file. Returns as save_to does.
    std::optional<std::string> save_changes(const Settings& before, const std::filesystem::path& file,
                                            const std::set<std::string>& imported = {}) const;
    // Saves the settings as the Python app did (json.dumps(asdict(self),
    // indent=2)): every setting, in its order, through
    // replace_private_file: a crash, a full disk or a power cut leaves the old
    // file or the new one, and one held open elsewhere is waited for, about 3 s at most. Returns
    // nothing on success, or a message to show the user.
    std::optional<std::string> save_to(const std::filesystem::path& file) const;
    // The text save_to() writes.
    std::string text() const;

    // The folders, or nothing when the setting is empty.
    std::optional<std::filesystem::path> ffmpeg_dir_path() const;
    std::optional<std::filesystem::path> cache_dir_path() const;
    // The libvmaf features these defaults ask for: PSNR and SSIM.
    std::vector<std::string> default_extra_features() const;
    // These defaults' FFmpeg metrics into `options`, which new videos start
    // with: the features (default_extra_features) and each metric switched
    // on by an option of its own (switched_metrics). Not the perceptual
    // metrics, which are not VmafOptions'.
    void take_default_metrics(VmafOptions& options) const;
    // Where these defaults calculate and decode, into `options`: GPU
    // decoding, VMAF, CAMBI, CIEDE2000 and MS-SSIM on the GPU or the CPU, and
    // the Vship build. The window's new videos start with them; the command
    // line's flags override them.
    void take_default_routes(VmafOptions& options) const;
    // The metrics FFmpeg does not calculate (SSIMULACRA2, Butteraugli,
    // CVVDP) that new videos start with ticked.
    std::set<std::string> default_extra_metrics() const;
    // Whether new videos have a metric ("vmaf", "psnr", ...) ticked: its
    // default_compute_<key> setting, or nullptr for a key with none.
    bool* default_compute(std::string_view key);
    const bool* default_compute(std::string_view key) const;

    // Not a setting (not saved): set by load() when settings.json was there
    // but could not be opened, saying so. The defaults are used for the
    // session, and save_to() refuses to write them over the file, which still
    // holds the user's settings. Empty: read, or not there.
    std::string unopened;
    // Not a setting either: set by load() when settings.json was damaged (cut
    // off, empty, no settings at all), saying so and what its copy is named.
    // The defaults are used, and the next save puts them in its place.
    std::string damaged;
};

// Into `options`, each of the defaults (take_default_routes,
// take_default_metrics) that changed from `was` to `now`: the rest of
// `options` stays, what the user chose since among it.
void take_changed_defaults(VmafOptions& options, const VmafOptions& was, const VmafOptions& now);

// A folder setting's text as the folder it names: the spaces around it off
// and, on Windows, a pair of quotes around it (Explorer's "Copy as path"; no
// Windows name holds a quote). Empty: no folder named.
std::string folder_setting_text(std::string_view text);

// The settings that hold a notification service's key, or a URL or header
// with one in it: kept as stored_secret keeps them, never written to the
// log, entered in Settings > Notifications' key fields. Each one's name in
// settings.json and its member. The one list of them.
const std::vector<std::pair<std::string_view, std::string Settings::*>>& secret_settings();

// How many metrics Metrics... lists: the registry's, less the planes, which
// come with their metric.
long long listed_metric_count();
// The metrics `settings` hide (Metrics...): the listed ones its
// hidden_metrics names, or none when it names every one (a settings file
// that hides everything shows everything).
std::set<std::string> hidden_metrics_of(const Settings& settings);
// Whether metric `key` is shown, and so calculated, while `hidden`
// (hidden_metrics_of's) are hidden: a plane only with `show_yuv_planes`
// and its metric shown.
bool metric_listed(std::string_view key, const std::set<std::string>& hidden, bool show_yuv_planes);
// What `settings` calculate for a video that starts with their defaults:
// its ticks (ticked_metrics), less those not shown, in the registry's
// order.
std::vector<std::string> default_metric_keys(const Settings& settings);
// The settings.json keys whose values differ between `before` and `after`:
// what an edit changed, as it is saved (a key written on one side only, such
// as key_bindings left out when empty, counts as changed).
std::set<std::string> changed_settings(const Settings& before, const Settings& after);
// Settings::mouse_bindings_json's text (a JSON object of gesture ids to
// action ids) with a click on "play_pause" left out, logged, where the
// double-click has an action too: the two can't both be, as a click acts at
// once only with nothing on the double-click. A double-click not saved does
// its default, the 100% zoom, so it has one unless saved as "". Read
// settings (load and import) and the window's bindings pass through it.
// Other text comes back as it is.
std::string mouse_bindings_without_clash(const std::string& json);
// Whether `changed` (changed_settings') holds any of `keys`.
bool changed_any(const std::set<std::string>& changed, std::span<const std::string_view> keys);
// The settings.json keys of what views show together: an edit of any one of
// a group is shown again by the views that show the group.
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
// The prefix of each metric's "Default metrics" tick (default_compute_vmaf).
inline constexpr std::string_view default_compute_prefix = "default_compute_";

}  // namespace vml
