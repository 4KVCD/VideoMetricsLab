// The words the window says of a run beside its counts (window_run.h) and the progress button (run_badge.h): a running
// video's (video_words.h) in the window's language, and what was done instead where a GPU or a decoder failed.
#pragma once

#include <QString>

#include <vector>

#include "vml/run_status.h"
#include "vml/wording.h"

namespace vml::app {

// The English of video_words.h in the window's language.
const Wording& window_wording();

// What was done instead for a video, under its row's scores: "Backup method
// used:", and a line for each.
QString backup_lines(const std::vector<BackupUsed>& backups);

}  // namespace vml::app
