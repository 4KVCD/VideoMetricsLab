# Security Policy

## Scope and Support

VideoMetricsLab is an actively developed desktop application with no long-term support branches or guaranteed response SLA. When reporting an issue, include the exact release or commit hash and confirm whether it reproduces on the latest build.

Media probing and decoding rely on native libraries and external tools (FFmpeg, GPU drivers). Keep VideoMetricsLab, FFmpeg, and your graphics drivers up to date. Do not treat the application as a sandbox for untrusted or hostile media files, and do not run it as an administrator for normal use.

## Reporting a Vulnerability

- Use GitHub's **Security → Report a vulnerability** feature on this repository if available.
- If private advisory reporting is unavailable, contact the maintainer through a private channel listed on their GitHub profile.
- **Do not** post exploit details, private media, or credentials in public issues or discussions.

Please include affected versions, impact, reproduction steps, and a minimal safe sample if shareable, and coordinate public disclosure with the maintainer.

## Privacy of Diagnostics

Saved results, logs, and exported JSON/CSV files may contain absolute file paths, filenames, hardware details, and media metadata. Review and redact attachments before sharing them publicly, and never upload your entire `~/.videometricslab/` cache or settings folder.
