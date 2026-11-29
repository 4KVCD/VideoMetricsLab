#include "vml/session.h"

#include "vml/crop_detect.h"
#include "vml/file_fingerprint.h"
#include "vml/hardware_decoding.h"

namespace vml {

void Session::use_saved_scores(const SavedScoresUse& use) {
    if (!use.read) {
        set_crop_store({});
        return;
    }
    // Detection asks for the store on threads of its own, so the store holds
    // the folder rather than reading the settings.
    set_crop_store(
        [folder = use.folder, save = use.save] {
            if (save) {
                std::filesystem::create_directories(folder);
            }
            return folder / black_bars_file;
        },
        use.save);
}

void Session::use_tools(const std::string& ffmpeg, const std::string& ffprobe) {
    set_video_fingerprinter(fingerprinter_using(ffmpeg, ffprobe));
    stream_reader_ = stream_fingerprinter_using(ffmpeg, ffprobe);
    install_stream_fingerprinter();
    DecodingCapabilities::forget_remembered();  // asked again of these tools, even at the same path
}

void Session::recognise_test_remuxes(bool on) {
    recognise_test_remuxes_.store(on);
    install_stream_fingerprinter();
}

void Session::install_stream_fingerprinter() {
    set_stream_fingerprinter(recognise_test_remuxes_.load() ? stream_reader_ : StreamFingerprinter());
}

}  // namespace vml
