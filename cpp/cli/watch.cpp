#include "watch.h"

namespace vml::cli {

TimeoutAction on_run_timeout(RunStage stage, bool cancelled) {
    switch (stage) {
    case RunStage::outside:
        return TimeoutAction::end_command;
    case RunStage::running:
        return cancelled ? TimeoutAction::nothing : TimeoutAction::cancel_run;
    case RunStage::reading_bitrate:
        return cancelled ? TimeoutAction::nothing : TimeoutAction::stop_reading;
    case RunStage::results_given:
        break;
    }
    return TimeoutAction::nothing;
}

}  // namespace vml::cli
