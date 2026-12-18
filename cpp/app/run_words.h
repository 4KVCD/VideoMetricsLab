// Localization bridge for core run-progress wording (video_words.h) and backup-method notes.
#pragma once

#include <QString>

#include <vector>

#include "vml/run_status.h"
#include "vml/wording.h"

namespace vml::app {

// Returns a Wording adapter that translates video_words.h templates via app::tr.
const Wording& window_wording();

// Formats a bulleted "Backup method used:" block for a video's row tooltip.
QString backup_lines(const std::vector<BackupUsed>& backups);

}  // namespace vml::app
