#include "vml/black_bars_rule.h"

#include <algorithm>
#include <cstdlib>
#include <stdexcept>
#include <string>
#include <string_view>

namespace vml {

namespace {

// HandBrake's numbers: luma below black (16) counts as black; a dark line's
// mean is below 32 and each of its samples within 16 of that mean.
constexpr int black = 16;
constexpr int dark_mean = 32;
constexpr int even_within = 16;

// Whether the `count` samples from `first`, `step` apart, make a dark line.
bool dark_line(const std::uint8_t* first, std::ptrdiff_t step, int count) {
    long long sum = 0;
    for (int i = 0; i < count; ++i) {
        sum += std::max<int>(first[i * step], black);
    }
    const int mean = static_cast<int>(sum / count);  // the integer mean, as HandBrake's
    if (mean >= dark_mean) {
        return false;
    }
    for (int i = 0; i < count; ++i) {
        if (std::abs(std::max<int>(first[i * step], black) - mean) > even_within) {
            return false;
        }
    }
    return true;
}

// The bar's lines from one edge: `is_dark(i)` for the i-th line in from it,
// at most `limit`, from `border` in; where no bar begins past the border,
// the lines before it decide (all dark: no bar, so that a thin dark line at
// the edge is not cut; `passed_over`, where given, gets them).
int bar_lines(const std::function<bool(int)>& is_dark, int limit, int border, int* passed_over = nullptr) {
    int lines = border;
    while (lines < limit && is_dark(lines)) {
        ++lines;
    }
    if (lines > border) {
        return lines;
    }
    lines = 0;
    while (lines < border && is_dark(lines)) {
        ++lines;
    }
    if (lines >= border && passed_over != nullptr) {
        *passed_over = lines;
    }
    return lines >= border ? 0 : lines;
}

// The luma's depth a Y4M colour token gives: 8 for "mono", 9 to 16 for
// "mono9", "mono10", "mono12" and "mono16" (the depths FFmpeg's Y4M muxer
// writes); 0 for any other, such as colour.
int mono_depth(std::string_view colour) {
    if (colour == "mono") {
        return 8;
    }
    if (colour == "mono9" || colour == "mono10" || colour == "mono12" || colour == "mono16") {
        return std::atoi(std::string(colour.substr(4)).c_str());
    }
    return 0;
}

}  // namespace

std::optional<BarEdges> picture_edges(const LumaPicture& picture, BarEdges* passed_over) {
    const int width = picture.width;
    const int height = picture.height;
    if (width <= 0 || height <= 0 || picture.luma.size() < static_cast<std::size_t>(width) * height) {
        return std::nullopt;
    }
    const std::uint8_t* luma = picture.luma.data();
    const int quarter_height = height / 4;
    const int quarter_width = width / 4;
    const int border = height / 100;
    BarEdges edges;
    BarEdges passed;
    edges.top = bar_lines([&](int row) { return dark_line(luma + static_cast<std::ptrdiff_t>(row) * width, 1, width); },
                          quarter_height, border, &passed.top);
    edges.bottom = bar_lines(
        [&](int row) { return dark_line(luma + static_cast<std::ptrdiff_t>(height - 1 - row) * width, 1, width); },
        quarter_height, border, &passed.bottom);
    // The columns between the bars found above and below
    const int rows = height - edges.top - edges.bottom;
    const std::uint8_t* first_row = luma + static_cast<std::ptrdiff_t>(edges.top) * width;
    if (rows > 0) {
        edges.left =
            bar_lines([&](int column) { return dark_line(first_row + column, width, rows); }, quarter_width, 0);
        edges.right = bar_lines([&](int column) { return dark_line(first_row + (width - 1 - column), width, rows); },
                                quarter_width, 0);
    }
    if (edges.top >= quarter_height || edges.bottom >= quarter_height || edges.left >= quarter_width ||
        edges.right >= quarter_width) {
        return std::nullopt;
    }
    if (passed_over != nullptr) {
        *passed_over = passed;
    }
    return edges;
}

CropBox handbrake_box(const std::vector<BarEdges>& counted, std::size_t decoded, int width, int height,
                      BarFindings* findings, const std::vector<BarEdges>* passed_over) {
    BarFindings found;
    found.decoded = decoded;
    found.judged = counted.size();
    const CropBox whole{width, height, 0, 0};
    if (counted.empty() || counted.size() < std::min(fewest_judged, decoded)) {
        if (findings != nullptr) {
            found.too_few = true;
            *findings = found;
        }
        return whole;
    }
    std::vector<int> top, bottom, left, right;
    for (const BarEdges& edges : counted) {
        top.push_back(edges.top);
        bottom.push_back(edges.bottom);
        left.push_back(edges.left);
        right.push_back(edges.right);
    }
    for (std::vector<int>* edge : {&top, &bottom, &left, &right}) {
        std::sort(edge->begin(), edge->end());
    }
    std::size_t index = counted.size() / 2;  // the median
    // Bars ten or more lines thinner than an edge's median: four or more,
    // and the video changes shape (HandBrake's 9-pixel threshold and switch
    // count for fewer than 30 previews): the smallest bars, cutting no
    // picture. Counted as HandBrake counts them, at the same place in the
    // four sorted edges, not picture by picture: the most such bars on any
    // one edge.
    std::size_t thinner = 0;
    for (std::size_t x = 0; x < counted.size(); ++x) {
        if (top[x] < top[index] - 9 || bottom[x] < bottom[index] - 9 || left[x] < left[index] - 9 ||
            right[x] < right[index] - 9) {
            ++thinner;
        }
    }
    found.median = {top[index], bottom[index], left[index], right[index]};
    if (passed_over != nullptr && passed_over->size() == counted.size()) {
        std::vector<int> passed[4];
        for (const BarEdges& edges : *passed_over) {
            passed[0].push_back(edges.top);
            passed[1].push_back(edges.bottom);
            passed[2].push_back(edges.left);
            passed[3].push_back(edges.right);
        }
        for (std::vector<int>& edge : passed) {
            std::nth_element(edge.begin(), edge.begin() + static_cast<std::ptrdiff_t>(index), edge.end());
        }
        found.passed_over = BarEdges{passed[0][index], passed[1][index], passed[2][index], passed[3][index]};
    }
    if (thinner >= 4) {
        index = 0;
        found.shape_changes = true;
    }
    found.taken = {top[index], bottom[index], left[index], right[index]};
    if (findings != nullptr) {
        *findings = found;
    }
    // Each edge rounded up to even, as HandBrake's EVEN() does (an odd bar's
    // last line is cut with it); the box's size rounded down, so that an
    // odd-sized frame's box stays inside it.
    const auto even_up = [](int lines) { return lines + (lines & 1); };
    const int t = even_up(top[index]);
    const int b = even_up(bottom[index]);
    const int l = even_up(left[index]);
    const int r = even_up(right[index]);
    return CropBox{(width - l - r) & ~1, (height - t - b) & ~1, l, t};
}

Y4mLumaReader::Y4mLumaReader(std::function<std::size_t(void*, std::size_t)> read) : read_(std::move(read)) {}

// A line of the stream without its "\n"; empty at the stream's end where
// `at_start` (no byte read yet), else an error.
std::string Y4mLumaReader::line(bool at_start) {
    std::string text;
    char c = 0;
    while (true) {
        if (read_(&c, 1) == 0) {
            if (at_start && text.empty()) {
                return {};
            }
            throw std::runtime_error("the Y4M stream ended inside a header");
        }
        if (c == '\n') {
            return text;
        }
        text.push_back(c);
        if (text.size() > 4096) {
            throw std::runtime_error("a Y4M header line is too long");
        }
    }
}

std::optional<LumaPicture> Y4mLumaReader::next() {
    if (!header_read_) {
        const std::string header = line(true);
        if (header.empty()) {
            return std::nullopt;
        }
        if (!header.starts_with("YUV4MPEG2 ")) {
            throw std::runtime_error("not a Y4M stream: " + header.substr(0, 80));
        }
        for (std::size_t at = header.find(' '); at != std::string::npos; at = header.find(' ', at + 1)) {
            const std::size_t end = header.find(' ', at + 1);
            const std::string_view token = std::string_view(header).substr(at + 1, end - (at + 1));
            if (token.starts_with('W')) {
                width_ = std::atoi(header.c_str() + at + 2);
            } else if (token.starts_with('H')) {
                height_ = std::atoi(header.c_str() + at + 2);
            } else if (token.starts_with('C')) {
                depth_ = mono_depth(token.substr(1));
            }
        }
        if (depth_ == 0) {
            throw std::runtime_error("not a Y4M stream of luma alone: " + header.substr(0, 80));
        }
        if (width_ <= 0 || height_ <= 0) {
            throw std::runtime_error("a Y4M header without a size: " + header.substr(0, 80));
        }
        header_read_ = true;
    }
    const std::string frame = line(true);
    if (frame.empty()) {
        return std::nullopt;
    }
    if (!frame.starts_with("FRAME")) {
        throw std::runtime_error("a Y4M frame without its FRAME header");
    }
    const std::size_t samples = static_cast<std::size_t>(width_) * height_;
    LumaPicture picture{width_, height_, std::vector<std::uint8_t>(samples)};
    if (depth_ == 8) {
        read_all(picture.luma.data(), samples);  // the samples are the luma at 8 bits
        return picture;
    }
    // Deeper luma comes in 16-bit little-endian words, read into a buffer
    // kept for the stream's next pictures and shifted down to 8 bits.
    words_.resize(samples * 2);
    read_all(words_.data(), words_.size());
    const int shift = depth_ - 8;
    for (std::size_t i = 0; i < samples; ++i) {
        const unsigned value = words_[2 * i] | (unsigned{words_[2 * i + 1]} << 8);
        picture.luma[i] = static_cast<std::uint8_t>(value >> shift);
    }
    return picture;
}

void Y4mLumaReader::read_all(std::uint8_t* into, std::size_t bytes) {
    for (std::size_t got = 0; got < bytes;) {
        const std::size_t n = read_(into + got, bytes - got);
        if (n == 0) {
            throw std::runtime_error("the Y4M stream ended inside a picture");
        }
        got += n;
    }
}

}  // namespace vml
