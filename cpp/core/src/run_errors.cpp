#include "vml/run_errors.h"

#include "vml/cancel.h"
#include "vml/ffmpeg_run.h"
#include "vml/film_grain_scoring.h"
#include "vml/memory_fit.h"
#include "vml/direct_metrics.h"
#include "vml/size_changes.h"

namespace vml {

bool ends_the_run(const std::exception& error) {
    return dynamic_cast<const Cancelled*>(&error) != nullptr ||
           dynamic_cast<const VideoSizeChanged*>(&error) != nullptr ||
           dynamic_cast<const FilmGrainRefusal*>(&error) != nullptr ||
           dynamic_cast<const MemoryShort*>(&error) != nullptr ||
           dynamic_cast<const GpuDecodingWrong*>(&error) != nullptr ||
           dynamic_cast<const ComparisonCutShortError*>(&error) != nullptr;
}

FailureCause failure_cause(const std::exception_ptr& error) {
    try {
        std::rethrow_exception(error);
    } catch (const ComparisonCutShortError&) {
        return FailureCause::cut_short;
    } catch (const VmafCutShortError&) {
        return FailureCause::cut_short;
    } catch (const FilmGrainRefusal& refusal) {
        return refusal.decode_failed() ? FailureCause::decode_failed : FailureCause::other;
    } catch (...) {
        return FailureCause::other;
    }
}

}  // namespace vml
