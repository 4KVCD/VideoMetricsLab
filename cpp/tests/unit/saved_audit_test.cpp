#include "cache_fixture.h"
#include "vml/saved_audit.h"
#include "vml/speed_history.h"

namespace vml {
namespace {
using namespace cache_fixture;

TEST(MetricCache, AuditLinksDuplicateRangesButLeavesOtherPairsAlone) {
    Cache scores;
    scores.save("healthy.mp4", "ref.mp4", "healthy");
    scores.save("twice.mp4", "ref.mp4", "twice");
    scores.request.recipe.range_end = 30;
    scores.save("twice.mp4", "ref.mp4", "twice");
    const auto audit = audit_saved(scores.list(), AuditOptions{});
    ASSERT_EQ(audit.health.size(), 3U);
    ASSERT_EQ(audit.card.size(), 3U);
    const auto index = [&](const string& label, bool partial) {
        const auto row = std::ranges::find_if(audit.health, [&](const auto& item) {
            return item.label == label && !item.partial.empty() == partial;
        });
        return static_cast<std::size_t>(row - audit.health.begin());
    };
    const auto& healthy = audit.health.at(index("healthy", false));
    EXPECT_EQ(healthy.reference_file, AuditFile::here);
    EXPECT_EQ(healthy.test_file, AuditFile::here);
    EXPECT_TRUE(healthy.older_format.empty() && healthy.outdated.empty() && healthy.duplicates.empty());
    EXPECT_EQ(healthy.format_version, metric_cache_format_version);
    EXPECT_EQ(healthy.devices.size(), 1U);
    const auto& whole = audit.health.at(index("twice", false));
    const auto partial = index("twice", true);
    const auto& range = audit.health.at(partial);
    EXPECT_NE(whole.id, range.id);
    EXPECT_EQ(whole.duplicates, Strings{range.id});
    EXPECT_EQ(range.duplicates, Strings{whole.id});
    EXPECT_EQ(range.partial, "range 0-30 s");
    EXPECT_EQ(audit.card.at(partial).range, "0-30 s");
    EXPECT_EQ(audit_counts(audit).duplicates, 2);
}

TEST(MetricCache, AuditDistinguishesStaleAndLostInputsAndEstimatesMissingScores) {
    Cache scores;
    const auto changed = scores.save("stale.mp4", "stale_ref.mp4", "stale");
    const auto removed = scores.save("lost.mp4", "lost_ref.mp4", "lost");
    touch(scores.folder / "stale.mp4", "written again since, at another size");
    fs::remove(scores.folder / "lost.mp4");
    fs::remove(scores.folder / "lost_ref.mp4");
    json metadata{{"format_version", 1}, {"kind", "frame"}, {"key", "psnr"}, {"provenance", {}}};
    const auto metadata_only = [&] { return npz_bytes({{"metadata", npy_text(metadata.dump())}}); };
    test::write_verified_fixture(changed / "psnr_0123456789abcdef.npz", metadata_only());
    metadata["format_version"] = metric_cache_format_version;
    test::write_verified_fixture(removed / "psnr_0123456789abcdef.npz", metadata_only());
    test::write_verified_fixture(removed / "ssim_0123456789abcdef.npz", "PK cut short");

    MachineFacts pc;
    pc.cpu = "Ryzen 5 7500X3D";
    pc.scoring_gpu = "GeForce RTX 3060 Ti";
    SpeedHistory speeds;
    speeds.add("vmaf", SpeedSample{Device::gpu, 1920LL * 1080, 0.01, speed_machine(pc, Device::gpu)});
    AuditOptions options;
    options.machine = pc;
    options.wanted = {"vmaf", "psnr", "ssim"};
    options.speeds = &speeds;
    options.device_of = [](const string& key) { return key == "vmaf" ? Device::gpu : Device::cpu; };
    auto rows = scores.list();
    ASSERT_EQ(rows.size(), 2U);
    if (rows.front().label == "lost") std::swap(rows.front(), rows.back());
    const auto audit = audit_saved(rows, options);
    ASSERT_EQ(audit.health.size(), 2U);
    ASSERT_EQ(audit.card.size(), 2U);
    const auto& stale = audit.health.at(0);
    const auto& lost = audit.health.at(1);
    EXPECT_EQ(stale.label, "stale");
    EXPECT_EQ(lost.label, "lost");
    EXPECT_EQ(stale.test_file, AuditFile::stale);
    EXPECT_TRUE(stale.stale());
    EXPECT_FALSE(stale.lost());
    EXPECT_TRUE(lost.lost());
    EXPECT_EQ(stale.older_format, Strings{"psnr"});
    EXPECT_EQ(lost.older_format, (Strings{"psnr", "ssim"}));
    EXPECT_EQ(audit.card.at(1).missing, (Strings{"psnr", "ssim"}));
    const auto counts = audit_counts(audit);
    EXPECT_EQ(counts.stale, 1);
    EXPECT_EQ(counts.lost, 1);
    EXPECT_EQ(counts.older_format, 2);
    const auto& scored = audit.card.at(0);
    ASSERT_EQ(scored.scores.size(), 1U);
    EXPECT_EQ(scored.scores[0].key, "vmaf");
    EXPECT_TRUE(scored.scores[0].score && scored.scores[0].worst_1_percent);
    EXPECT_EQ(scored.missing, (Strings{"psnr", "ssim"}));
    EXPECT_FALSE(scored.fill.seconds);  // neither has a speed
    EXPECT_EQ(scored.fill.unknown, (Strings{"psnr", "ssim"}));
    EXPECT_EQ(estimate_text(scored.fill), "unknown");

    // A speed of PSNR's on the CPU, at a quarter of the pixels: scaled up to the reference's.
    speeds.add("psnr", SpeedSample{Device::cpu, 960LL * 540, 0.001, speed_machine(pc, Device::cpu)});
    SavedAudit again = audit;
    audit_gaps(again, options);
    const CardRow& filled = again.card.at(0);
    ASSERT_GT(filled.reference_frames, 0);
    ASSERT_TRUE(filled.fill.seconds);
    EXPECT_DOUBLE_EQ(*filled.fill.seconds, 0.004 * static_cast<double>(filled.reference_frames));
    EXPECT_EQ(filled.fill.unknown, Strings{"ssim"});
    EXPECT_NE(estimate_text(filled.fill).find(" + unknown (SSIM)"), string::npos);
    EXPECT_FALSE(stale.rescore.nothing());  // its older PSNR to score again, its speed unknown then
}

}  // namespace
}  // namespace vml
