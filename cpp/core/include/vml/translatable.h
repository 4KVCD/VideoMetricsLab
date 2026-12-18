// Marks core English strings translated by the GUI (cpp/app/i18n.h) so
// scripts/i18n_catalog.py extracts them. Returns the string unchanged at runtime.
#pragma once

namespace vml {

constexpr const char* N_(const char* text) { return text; }

}  // namespace vml
