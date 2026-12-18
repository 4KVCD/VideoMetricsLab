// Downloads and verifies the latest Windows FFmpeg build from GitHub (FFmpeg-Builds) into an
// app-managed directory with a progress dialog, SHA-256 verification, and background unpacking.
#pragma once

#include <QFile>
#include <QObject>
#include <QString>

#include <filesystem>
#include <string>

#include "app_dialog.h"
#include "vml/cancel.h"
#include "vml/ffmpeg_download.h"
#include "vml/sha256.h"

class QNetworkAccessManager;
class QNetworkReply;
class QThread;
class QWidget;

namespace vml::app {

// App-managed directory for downloaded FFmpeg binaries (beside settings.json).
std::filesystem::path downloaded_ffmpeg_folder();

class FfmpegDownload : public QObject {
    Q_OBJECT

public:
    FfmpegDownload(std::filesystem::path folder, QWidget* parent);
    ~FfmpegDownload() override;
    void start();

signals:
    void downloaded(const QString& folder);
    void failed(const QString& message);
    void cancelled();

private:
    void on_release(QNetworkReply* reply);
    void on_checksums(QNetworkReply* reply);
    void download_build();
    void on_build_data();
    void on_build_finished();
    void unpack();
    void on_unpacked();
    void cancel();
    void fail(const QString& message);
    void remove_parts() const;  // Cleans up leftover *.part files
    QNetworkReply* get(const std::string& url, int timeout_seconds);
    static QString reply_problem(QNetworkReply* reply);

    std::filesystem::path folder_;
    QWidget* parent_;
    QNetworkAccessManager* network_ = nullptr;
    ProgressDialog* progress_ = nullptr;
    QNetworkReply* reply_ = nullptr;
    FfmpegBuild build_;
    QFile zip_;
    Sha256 hash_;
    QThread* unpacker_ = nullptr;
    std::string unpack_error_;
    CancelToken cancel_;
    bool done_ = false;
};

}  // namespace vml::app
