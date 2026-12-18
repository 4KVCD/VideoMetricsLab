// Dialog for editing CVVDP display parameters and saving custom display presets.
#pragma once

#include <QString>

#include <map>
#include <optional>
#include <set>
#include <string>

#include "app_dialog.h"
#include "vml/cvvdp.h"

class QCheckBox;
class QDoubleSpinBox;
class QLabel;
class QLineEdit;
class QPushButton;
class QSpinBox;

namespace vml::app {

class CvvdpDisplayDialog : public AppDialog {
    Q_OBJECT

public:
    // `own_preset`: name of the user preset being edited (allows in-place save/rename), if any.
    // `new_preset`: true for "Add preset..." (only allows saving a new preset).
    // `taken_names`: existing preset names that cannot be duplicated.
    CvvdpDisplayDialog(const CvvdpDisplay& display, QWidget* parent, std::optional<std::string> own_preset,
                       bool new_preset, std::set<std::string> taken_names);

    // Returns the edited display, preserving full precision of untouched fields so spinbox display
    // rounding doesn't spuriously mark unchanged presets as "Custom".
    CvvdpDisplay display() const;
    std::string preset_name() const;
    // Validates name/parameters and accepts with `wanted` ("save", "save_new", or "apply"),
    // or displays the error inline in `problem_line`.
    void finish(const QString& wanted);

    // Action that accepted the dialog: "save", "save_new", or "apply".
    QString action;

    QLineEdit* name_edit = nullptr;
    // Inline validation error label above the button box (fixed 2-line min height).
    QLabel* problem_line = nullptr;
    QSpinBox* width_spin = nullptr;
    QSpinBox* height_spin = nullptr;
    QDoubleSpinBox* diagonal_spin = nullptr;
    QDoubleSpinBox* distance_spin = nullptr;
    QDoubleSpinBox* peak_spin = nullptr;
    QDoubleSpinBox* contrast_spin = nullptr;
    QDoubleSpinBox* ambient_spin = nullptr;
    QDoubleSpinBox* reflectivity_spin = nullptr;
    QDoubleSpinBox* exposure_spin = nullptr;
    QCheckBox* hdr_check = nullptr;
    QLabel* distance_note = nullptr;

private:
    void update_distance_note();
    std::optional<QString> name_problem(const QString& wanted) const;

    CvvdpDisplay original_;
    std::optional<std::string> own_preset_;
    std::set<std::string> taken_names_;
    // What each number box held before the user changed anything.
    std::map<const QDoubleSpinBox*, double> given_;
};

}  // namespace vml::app
