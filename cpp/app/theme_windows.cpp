// Windows OS accessibility queries: Text size scaling and high-contrast colors.
#include "theme.h"

#include <QColor>

#include <algorithm>
#include <optional>

#include <windows.h>

namespace vml::app::theme {

double system_text_scale() {
    DWORD percent = 0;
    DWORD size = sizeof(percent);
    if (RegGetValueW(HKEY_CURRENT_USER, L"Software\\Microsoft\\Accessibility", L"TextScaleFactor", RRF_RT_REG_DWORD,
                     nullptr, &percent, &size) == ERROR_SUCCESS) {
        return std::clamp(static_cast<double>(percent), 100.0, 225.0) / 100.0;  // Windows Settings range
    }
    return 1.0;  // default 100% when unset
}

std::optional<SystemColours> system_contrast() {
    HIGHCONTRASTW contrast{};
    contrast.cbSize = sizeof(contrast);
    if (!SystemParametersInfoW(SPI_GETHIGHCONTRAST, sizeof(contrast), &contrast, 0) ||
        (contrast.dwFlags & HCF_HIGHCONTRASTON) == 0) {
        return std::nullopt;
    }
    const auto system = [](int index) {
        const COLORREF value = GetSysColor(index);
        return QColor(GetRValue(value), GetGValue(value), GetBValue(value));
    };
    return SystemColours{system(COLOR_WINDOW),    system(COLOR_WINDOWTEXT),    system(COLOR_GRAYTEXT),
                         system(COLOR_HIGHLIGHT), system(COLOR_HIGHLIGHTTEXT), system(COLOR_HOTLIGHT),
                         system(COLOR_BTNFACE),   system(COLOR_BTNTEXT)};
}

}  // namespace vml::app::theme
