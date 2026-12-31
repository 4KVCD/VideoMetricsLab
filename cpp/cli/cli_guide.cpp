#include "cli_guide.h"

#include <algorithm>
#include <chrono>
#include <numeric>
#include <set>
#include <thread>

#include "rules.h"
#include "vml/metric_presentation.h"
#include "vml/metrics.h"
#include "vml/platform/console.h"
#include "vml/platform/this_process.h"

namespace vml::cli {
namespace {

using Words = std::vector<std::string>;

Words metric_names(bool lists) {
    Words names;
    for (const auto& item : metrics()) names.emplace_back(item.key);
    if (lists) {
        for (const auto& entry : metric_groups()) names.push_back(entry.first);
    }
    return names;
}

// Keep suggestions conservative. Long input is usually a filename.
std::string suggestion(std::string_view word, const Words& choices) {
    if (word.size() < 2 || word.size() > 64) return {};
    std::size_t best = word.size() < 4 ? 2 : 3;
    std::string match;
    for (const auto& candidate : choices) {
        if (candidate.size() + best <= word.size() || candidate.size() >= word.size() + best) continue;
        std::vector<std::size_t> costs(word.size() + 1);
        std::iota(costs.begin(), costs.end(), std::size_t{0});
        for (char letter : candidate) {
            auto diagonal = costs[0]++;
            for (std::size_t i = 1; i <= word.size(); ++i) {
                const auto previous = costs[i];
                costs[i] = std::min({costs[i - 1] + 1, previous + 1, diagonal + (word[i - 1] != letter)});
                diagonal = previous;
            }
        }
        if (costs.back() < best) {
            best = costs.back();
            match = candidate;
        }
    }
    return match.empty() || best == 0 ? "" : ". Did you mean " + match + "?";
}

std::string hardware(MetricScorer scorer) {
    switch (scorer) {
    case MetricScorer::libvmaf_only: return "CPU";
    case MetricScorer::vship_only: return "GPU (Vship)";
    case MetricScorer::vship_or_cpu: return "CPU or GPU (Vship)";
    case MetricScorer::hdr_vmaf: return "CPU with optional Vulkan acceleration";
    case MetricScorer::vmaf_model:
    case MetricScorer::vmaf_of_planes:
    case MetricScorer::libvmaf_or_engine:
    case MetricScorer::structural: return "CPU or GPU (Vulkan)";
    }
    return {};
}

}  // namespace

const MetricGroups& metric_groups() {
    static const MetricGroups groups = [] {
        MetricGroups result{
            {"fast", {"psnr", "ssim", "xpsnr"}},
            {"perceptual", {"vmaf", "ssimulacra2", "butteraugli"}},
            {"hdr", {"vmaf_hdr", "hdr_psnr", "hdr_ssim", "hdr_ms_ssim"}},
            {"comprehensive", {"vmaf", "vmaf_neg", "vmaf_v1", "psnr", "ssim", "xpsnr", "ssimulacra2",
                               "butteraugli", "ms_ssim", "psnr_hvs", "cambi", "ciede2000", "3ssim"}},
        };
        for (auto& group : result) group.second = in_metric_order(group.second);
        auto& all = result["all"];
        for (const auto& metric : metrics()) {
            if (!metric.is_plane() && metric.key != "vmaf_hdr") all.emplace_back(metric.key);
        }
        return result;
    }();
    return groups;
}

std::string compare_help(std::string_view topic) {
    if (topic == "all") return command_facts("compare").help;
    if (topic.empty()) return R"(vml [compare] REFERENCE TEST [TEST ...] [options]

  vml source.mkv encode.mkv -m vmaf
  vml source.mkv a.mkv b.mkv -m fast --rank
  vml compare --batch pairs.csv --scores-csv scores.csv

  -m LIST          Mix keys and presets, or use select for the picker
  --plan           Preview passes, devices and cache hits
  --duration SEC   Score a short excerpt
  --cpu            Prefer CPU scoring (CVVDP requires a GPU)
  --controls       Pause or resume with P or Space
  --benchmark      Report timing and resource measurements
  --detailed       Show detailed results
  --json -         Print JSON instead of a table

vml compare --help metrics | gpu | decoding | alignment | output | all
)";
    if (topic == "metrics") {
        std::string text = "Mix keys and presets with commas (-m fast,vmaf), or use -m select for the picker.\n"
                           "Run vml metrics KEY for details.\n\n";
        for (const auto& [name, keys] : metric_groups()) {
            const auto members = name == "all" ? "Every non-plane metric except vmaf_hdr" : join(keys, ", ");
            text += "  " + name + "    " + members + "\n";
        }
        return text + "\nUse hdr with PQ HDR10 video. --model, --model-v1 and --model-hdr choose VMAF models.\n";
    }
    if (topic == "gpu") return R"(vml devices --diagnose
vml source.mkv test.mkv -m vmaf --gpu auto --vmaf-on gpu

  --gpu NAME             Choose a GPU by name
  --cpu                  Prefer CPU scoring (CVVDP requires a GPU)
  --vmaf-on gpu|cpu      Choose the device for VMAF
  --more-gpu-at-once on|off
  --vship-pass each|one  Run Vship metrics separately or together
See --help all for every per-metric device switch.
)";
    if (topic == "decoding") return R"(vml source.mkv test.mkv --gpu-decode auto

  --gpu-decode auto|nvidia|intel|amd
  --no-gpu-decode        Decode on the CPU
  --vvc-decoder gpu|cpu  Choose the VVC decoder
  --fps RATE             Set the frame rate for raw inputs
  --size WxH --pix-fmt FORMAT  Describe raw YUV
)";
    if (topic == "alignment") return R"(vml source.mkv test.mkv --align on

  --align on|off                 Match by content
  --align-whole-video on|off     Allow reading the whole video
  --source-offset N --test-offset N
  --range START-END              Compare a time interval
  --frames FIRST-LAST            Compare zero-based frames, inclusive
  --black-bars auto              Detect bars automatically
  --source-crop T:B:L:R --test-crop T:B:L:R
  --scale-to test --scaler bicubic
)";
    if (topic == "output") return R"(vml source.mkv test.mkv --json scores.json --csv frames

  --detailed             Show distributions and counts
  --rank                 Rank successful comparisons
  --benchmark            Report timing and resource measurements
  --json FILE            Write results, or use - for stdout
  --csv FOLDER           Write frame scores
  --scores-csv FILE      Write summary scores
  --progress jsonl       Emit progress events on stderr
  --quiet                Suppress progress
  --no-save              Read cached scores without saving
)";
    throw argparse::ArgumentError{"choose a help topic: metrics, gpu, decoding, alignment, output or all"};
}

std::string concise_error(std::string error, const Words& args) {
    if (args.empty()) return error;
    if (error.find("argument COMMAND: invalid choice:") != std::string::npos) {
        return "Unknown command " + args.front() + suggestion(args.front(), command_names()) + "\nUse vml --help.";
    }
    if (const auto at = error.find("no metric has the key "); at != std::string::npos) {
        const auto option = std::ranges::find(args, "--metric");
        if (option != args.end() && option + 1 != args.end()) {
            return error.substr(0, error.find("; choose from:")) + suggestion(*(option + 1), metric_names(false)) +
                   "\nUse vml metrics.";
        }
    }
    for (std::string_view prefix : {"unknown metric ", "unrecognized arguments: "}) {
        const auto at = error.find(prefix);
        if (at == std::string::npos) continue;
        const auto start = at + prefix.size();
        const auto word = error.substr(start, error.find_first_of(", ;=", start) - start);
        if (prefix == "unknown metric ") {
            return error.substr(0, error.find("; choose from:")) + suggestion(word, metric_names(true)) +
                   "\nUse vml metrics.";
        }
        if (word.starts_with('-')) {
            Words flags;
            const auto cmd = std::ranges::find(command_names(), args.front()) != command_names().end()
                                 ? args.front() : "compare";
            for (const auto& arg : command_facts(cmd).arguments) {
                if (!arg.hidden && !arg.positional) flags.insert(flags.end(), arg.names.begin(), arg.names.end());
            }
            return error + suggestion(word, flags);
        }
    }
    return error;
}

std::string metric_directory(const std::string& key) {
    std::string out;
    for (const auto& item : metrics()) {
        if (!key.empty() && item.key != key) continue;
        const auto guide = metric_guide(item.key);
        out += item.key;
        out += "  ";
        out += item.label;
        out += item.direction == MetricDirection::higher_is_better ? "  (higher is better)\n" : "  (lower is better)\n";
        out += "  " + hardware(item.scorer);
        out += item.reads_reference ? " | reference and test" : " | test only";
        if (item.key == "vmaf_hdr" || item.key.starts_with("hdr_")) out += " | PQ HDR10 required";
        if (item.smallest_side > 0) out += " | minimum side " + std::to_string(item.smallest_side) + " px";
        out += "\n  " + std::string(guide.brief) + "\n";
        if (!key.empty()) {
            out += "\n" + std::string(guide.measures) + "\n" + std::string(guide.ranges) + "\n";
            if (item.is_plane()) out += "Plane of " + std::string(item.plane_of) + "\n";
        }
    }
    return out;
}

// Build shell-specific lookup tables from the same visible options describe publishes.
// Emit static candidates so Tab never runs probes or starts another app process.
std::string shell_completion(const std::string& shell) {
    std::map<std::string, Words> table;
    table["commands"] = command_names();
    table["commands"].insert(table["commands"].end(), {"--help", "--version"});
    for (const auto& command : command_names()) {
        auto& options = table[command];
        for (const auto& arg : command_facts(command).arguments) {
            if (arg.hidden) continue;
            if (arg.positional) {
                options.insert(options.end(), arg.choices.begin(), arg.choices.end());
                continue;
            }
            for (const auto& flag : arg.names) {
                options.push_back(flag);
                auto values = arg.choices;
                if (flag == "-m" || flag == "--metrics" || flag == "--metric") {
                    values = metric_names(flag != "--metric");
                    if (command == "compare") values.emplace_back(metric_picker.value);
                }
                if (command == "compare" && flag == "--help") {
                    values = {"metrics", "gpu", "decoding", "alignment", "output", "all"};
                }
                if (!values.empty()) table[command + ":" + flag] = std::move(values);
            }
        }
    }
    for (const auto& key : metric_names(false)) table["metrics"].push_back(key);
    // Only the interactive picker must stand alone.
    if (shell == "powershell") {
        table["metrics:tail"] = metric_names(true);
        std::string script = R"(Register-ArgumentCompleter -Native -CommandName vml,vml-cli,VideoMetricsLab-cli -ScriptBlock {
    param($wordToComplete,$commandAst,$cursorPosition)
    $choices = @{
)";
        for (const auto& [name, items] : table) {
            script += "        '" + name + "' = '" + join(items, " ") + "'\n";
        }
        return script + R"(    }
    $before = @($commandAst.CommandElements | Where-Object { $_.Extent.EndOffset -lt $cursorPosition })
    $cmd = if ($before.Count -gt 1) { $before[1].Extent.Text } else { 'commands' }
    if (!$choices.ContainsKey($cmd)) { $cmd = 'compare' }
    # PowerShell may replace only the fragment following the last comma.
    $element = $commandAst.CommandElements[-1].Extent
    $word = if ($element.EndOffset -ge $cursorPosition) {
        $element.Text.Substring(0, $cursorPosition - $element.StartOffset)
    } else { '' }
    $flag = $before[-1].Extent.Text
    if ($word -match '^(--metrics|-m)=') { $flag = $Matches[1] }
    $key = $cmd + ':' + $flag
    $prefix = ''
    if (!$choices.ContainsKey($key)) { $key = $cmd }
    elseif ($flag -in '-m','--metrics') {
        if ($word.Contains(',')) { $key = 'metrics:tail' }
        $prefix = $wordToComplete.Substring(0, 1 + [Math]::Max($wordToComplete.LastIndexOf(','), $wordToComplete.LastIndexOf('=')))
    }
    $choices[$key].Split(' ') | ForEach-Object { $prefix + $_ } | Where-Object { $_.StartsWith($wordToComplete) }
}
)";
    }
    const bool bash = shell == "bash";
    std::string script = bash ? R"(_vml_complete() {
    local cmd="$2" prev="$3" candidates word="$2" prefix= list=
    # Readline splits at '=' by default. Also handle a custom COMP_WORDBREAKS.
    if [[ $word == --metrics=* || $word == -m=* ]]; then
        prev="${word%%=*}"
        prefix="$prev="
        word="${word#*=}"
    elif [[ $word == = && ($prev == --metrics || $prev == -m) ]]; then
        word=
    elif [[ $prev == = ]] && (( COMP_CWORD >= 2 )); then
        prev="${COMP_WORDS[COMP_CWORD-2]}"
    fi
    if (( COMP_CWORD <= 1 )); then cmd=commands; else cmd="${COMP_WORDS[1]}"; fi
)"
                              : R"(_vml_complete() {
    local cmd=$words[2] prev=$words[CURRENT-1] candidates list=
    if [[ $PREFIX == --metrics=* || $PREFIX == -m=* ]]; then
        prev=${PREFIX%%=*}
        compset -p $(( ${#prev} + 1 ))
    fi
    if (( CURRENT <= 2 )); then cmd=commands; fi
)";
    script += "    case \"$cmd\" in\n        commands|" + join(command_names(), "|") +
              ") ;;\n        *) cmd=compare ;;\n    esac\n    case \"$cmd:$prev\" in\n";
    // Match exact values first, then command-specific defaults.
    for (bool values : {true, false}) {
        for (const auto& [name, items] : table) {
            if (values != (name.find(':') != std::string::npos)) continue;
            script += "        " + name + (values ? "" : ":*") + ") candidates='" + join(items, " ") + "'";
            if (name.ends_with(":--metrics") || name.ends_with(":-m")) script += " list=1";
            script += " ;;\n";
        }
    }
    script += "    esac\n";
    // Only list options can accept more than one metric.
    if (bash) script += R"(    if [[ -n $list && $word == *,* ]]; then
        prefix+="${word%,*},"
        word="${word##*,}"
)";
    else script += R"(    if [[ -n $list && $PREFIX == *,* ]]; then
        local stem=${PREFIX%,*},
        compset -p ${#stem}
)";
    script += "        candidates='" + join(metric_names(true), " ") + "'\n    fi\n";
    if (bash) return script + R"(    COMPREPLY=( $(compgen -W "$candidates" -- "$word") )
    if [[ -n $prefix ]]; then COMPREPLY=( "${COMPREPLY[@]/#/$prefix}" ); fi
}
complete -o default -F _vml_complete vml vml-cli VideoMetricsLab-cli
)";
    return script + "    compadd -- ${=candidates} || _files\n}\n" +
           "compdef _vml_complete vml vml-cli VideoMetricsLab-cli\n";
}

bool pick_metrics(CompareArguments& args) {
    using platform::Key;
    constexpr auto stream = platform::Stream::error;
    if (!platform::terminal_input() || !platform::is_terminal(stream)) {
        throw UsageError("Metric selection needs terminal input and stderr. Use -m KEY,KEY in scripts.");
    }
    platform::on_interrupt([] {
        platform::restore_terminal();
        platform::end_process_now(exit_cancelled);
    });
    platform::TerminalInput input;
    if (!input.active()) throw UsageError("Could not enable keyboard input.");
    platform::TerminalOutput output(stream);
    auto keys = metric_names(false);
    std::set<std::string> selected;
    if (args.metrics) selected.insert(args.metrics->begin(), args.metrics->end());
    std::size_t cursor = 0;
    bool redraw = true;
    bool empty = false;
    int lines = 0;
    for (;;) {
        if (redraw) {
            const auto size = platform::terminal_size(stream);
            const auto page = static_cast<std::size_t>(std::max(1, std::min(12, size.rows - 3)));
            const auto first = cursor / page * page;
            const auto end = std::min(first + page, keys.size());
            std::string text;
            if (output.active() && lines > 0) text += "\033[" + std::to_string(lines) + "A\r\033[J";
            lines = 0;
            auto line = [&](std::string value) {
                auto width = static_cast<std::size_t>(std::max(1, size.columns - 1));
                // Do not split a UTF-8 label at the right edge.
                while (width && width < value.size() && (value[width] & 0xc0) == 0x80) --width;
                text += value.substr(0, width) + "\n";
                ++lines;
            };
            line("Arrows move | Space toggles | Enter accepts | Esc cancels");
            for (auto i = first; i < end; ++i) {
                line(std::string(i == cursor ? "> " : "  ") + (selected.contains(keys[i]) ? "[x] " : "[ ] ") +
                     keys[i] + "  " + std::string(metric_definition(keys[i]).label));
            }
            line(empty ? "Select at least one metric." : std::to_string(selected.size()) + " selected");
            if (!platform::write_text(stream, text)) return false;
            redraw = false;
        }
        const auto key = input.poll();
        if (key == Key::none) {
            std::this_thread::sleep_for(std::chrono::milliseconds(20));
            continue;
        }
        redraw = true;
        empty = false;
        if (key == Key::escape || key == Key::end) return false;
        if (key == Key::up || key == Key::left) cursor = cursor ? cursor - 1 : keys.size() - 1;
        if (key == Key::down || key == Key::right) cursor = (cursor + 1) % keys.size();
        if (key == Key::space && !selected.erase(keys[cursor])) selected.insert(keys[cursor]);
        if (key == Key::enter) {
            if (!selected.empty()) {
                args.metrics = in_metric_order(Words(selected.begin(), selected.end()));
                return true;
            }
            empty = true;
        }
    }
}

}  // namespace vml::cli
