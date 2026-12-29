// Custom label widgets: WrappingLabel, ElidedLabel, WarningGlyph/WarningNote,
// and low-overhead opaque ReadoutLabel for live chart hover readouts.
#pragma once

#include <QColor>
#include <QLabel>
#include <QString>
#include <QWidget>

#include <optional>
#include <string>
#include <utility>

class QPalette;

namespace vml::app {

enum class MessageKind;  // app_dialog.h

// A card's, panel's or dialog's title, as plain text.
QLabel* title_label(const QString& text = QString());
// A wrapping note in the muted text color.
QLabel* muted_note(const QString& text = QString());

// Word-wrapping label that never widens its parent window and ratchets its
// height upward across rapid text updates (e.g. per-frame or progress lines)
// so controls below do not jitter. Shrinks back on resize or clear_text().
class WrappingLabel : public QLabel {
    Q_OBJECT

public:
    explicit WrappingLabel(QWidget* parent = nullptr);

    void set_text(const QString& text, const QString& tooltip = QString());
    // Replaces spaces with NBSP and inserts word joiners after hyphens so a token stays on one line.
    static QString unbroken(QString text);
    // Prevents line breaks after hyphens while still allowing breaks at spaces.
    static QString unhyphenated(QString text);
    // Returns plain text with unbroken()/unhyphenated() formatting characters stripped.
    QString full_text() const;
    // Clears text and tooltip and resets height to a single line.
    void clear_text();

protected:
    void resizeEvent(QResizeEvent* event) override;
    void showEvent(QShowEvent* event) override;
    void changeEvent(QEvent* event) override;

private:
    // Recomputes fixed height for current width; only shrinks when `may_shrink` is true.
    void fit_height(bool may_shrink);

    int fitted_width_ = -1;
};

// Single-line label that elides to available width (showing full text in its
// tooltip when clipped) and reports 0 minimum width so long text never widens the window.
class ElidedLabel : public QLabel {
    Q_OBJECT

public:
    explicit ElidedLabel(QWidget* parent = nullptr);

    void set_text(const QString& text, const QString& tooltip = QString());
    // Displays `text` if it fits, otherwise `shorter` (eliding if needed); full `text` stays in tooltip.
    void set_text_or_shorter(const QString& text, const QString& shorter);
    QString full_text() const { return full_; }
    void clear_text();
    // Elide position: ElideRight (default) or ElideMiddle (useful for filenames).
    void set_elide_mode(Qt::TextElideMode mode);

    QSize minimumSizeHint() const override;

protected:
    void resizeEvent(QResizeEvent* event) override;
    void showEvent(QShowEvent* event) override;
    void changeEvent(QEvent* event) override;

private:
    void fit();

    QString full_;
    QString shorter_;  // Optional shorter fallback; empty if none.
    QString tooltip_;
    Qt::TextElideMode mode_ = Qt::ElideRight;
};

// Theme-aware square status icon (matches dialog message_icon) sized to text height.
class WarningGlyph : public QWidget {
    Q_OBJECT

public:
    explicit WarningGlyph(QWidget* parent = nullptr);
    explicit WarningGlyph(MessageKind kind, QWidget* parent = nullptr);

protected:
    void paintEvent(QPaintEvent* event) override;

private:
    MessageKind kind_;
};

// Inline status/warning row: WarningGlyph + bold amber ElidedLabel (or muted
// plain text when `warning` is false). Stays in the layout as blank space when
// empty so neighboring controls keep their positions.
class WarningNote : public QWidget {
    Q_OBJECT

public:
    explicit WarningNote(QWidget* parent = nullptr);

    // Displays `text` with optional `tooltip`. When `warning` is false, hides the glyph and uses muted styling.
    void set_text(const QString& text, const QString& tooltip = QString(), bool warning = true);
    void clear();
    QString text() const { return text_->full_text(); }

private:
    QWidget* glyph_ = nullptr;
    ElidedLabel* text_ = nullptr;
};

// Global readout text color preference (Settings > Appearance > Readout).
// Ignored in high-contrast themes, which always use palette colors.
struct ReadoutText {
    enum class Kind { standard, accent, custom };
    Kind kind = Kind::standard;
    QColor custom{};
    bool operator==(const ReadoutText&) const = default;
};
// Parses Settings::readout_text and readout_text_custom (falls back to standard if invalid).
ReadoutText readout_text_of(const std::string& choice, const std::string& custom);
// Updates the global readout text color and repaints all visible ReadoutLabels.
void set_readout_text(const ReadoutText& text);
// Resolves the effective readout text color for `palette`.
QColor readout_text_colour(const QPalette& palette);

// Opaque, low-overhead plain-text label for live chart hover readouts.
// Unlike QLabel, avoids triggering parent relayouts and background repaints on
// every pointer move, only calling updateGeometry() when text grows beyond its
// previously measured bounds. Readings use set_readout_text() color; hints use WindowText.
class ReadoutLabel : public QWidget {
    Q_OBJECT

public:
    explicit ReadoutLabel(const QString& text = QString(), QWidget* parent = nullptr);

    // Displays a live reading in the configured readout text color.
    void set_text(const QString& text);
    // Displays an idle hint in standard WindowText color.
    void set_hint(const QString& text);
    const QString& text() const { return text_; }
    // Sets top/leading indent and trailing padding inside contents margins.
    void set_indent(int indent, int trailing = 0);
    // Reserves vertical space for at least `lines` lines so short hints do not shrink the layout.
    void reserve_lines(int lines);

    QSize sizeHint() const override;
    QSize minimumSizeHint() const override;

protected:
    void paintEvent(QPaintEvent* event) override;
    void changeEvent(QEvent* event) override;

private:
    QSize measure(const QString& text) const;
    int alignment() const;
    QRect text_rect() const;
    void remeasure();

    QString text_;
    bool hint_ = true;  // True when displaying a hint rather than a live reading.
    bool right_to_left_ = false;
    // Lazily cached sizeHint measurement and the (line_count, max_line_len) it was computed for.
    mutable std::optional<QSize> text_size_;
    mutable std::pair<int, qsizetype> sized_for_{0, 0};
    int indent_ = 0;
    int trailing_ = 0;
    int reserved_lines_ = 0;
};

}  // namespace vml::app
