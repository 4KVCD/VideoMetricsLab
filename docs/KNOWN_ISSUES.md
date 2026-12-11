# Known limitations

What the app does not do, or does not do well yet. Behavior can differ from one
GPU, display, driver and media format to another; Windows is the most tested
platform.

## Scores

- Another program loading the GPU very heavily can make its video decoder give
  wrong pictures without any error (seen on an RTX 5090). When the app's own
  decoder notices, the run is scored again with its decoding on the CPU, and
  the rest of the run decodes there too (a note says so). FFmpeg's GPU
  decoding does not notice: it decodes raw streams (`.264`, `.265`), videos
  of an odd size and formats the app does not decode itself. Avoid scoring
  while another program saturates the GPU, or turn GPU decoding off.
- CVVDP has no CPU version: without a GPU that can calculate it, it is left
  out and the other metrics are scored.
- XPSNR of videos of more than 8 bits is calculated by the app alone (FFmpeg's
  `xpsnr` filter reads such pictures wrongly at some widths). Where the app
  cannot (a frame rate that is not constant, more than 12 bits, an odd size
  above 2048x1152, a resolution test on FFmpeg's route), XPSNR fails with that
  reason while the other metrics are kept.
- XPSNR alone scores every frame, whatever the subsampling.
- Quality bands outside VMAF are rules of thumb, not standardized equivalents.

## Lining up videos

- By itself the app lines up by content only a test video whose length differs
  from the reference's, at the same constant frame rate. One of the same length
  whose frames don't match (one dropped, one repeated) is scored frame by frame
  as it is.
- A raw stream (`.264`, `.265`) can't be lined up: put it in an MKV or MP4
  first.
- A clip from deep inside a long video can end as "Not sure how these line
  up". Type roughly where it starts in the reference as the reference's
  **Lead**, as a time: the app then looks there.

## Decoding and playback

- What the GPU decodes, and whether playback keeps up, depends on the GPU, its
  driver and the video. On a Mac, VVC is decoded on the CPU, and a pair of 4K
  HEVC videos of 8 bits at 120 fps shows some frames twice (10 bits plays at
  120).
- Video Compare shows HDR10 and HLG in HDR on Windows with Windows HDR on, and
  on a Mac's HDR display; elsewhere they are tone-mapped to SDR. How HDR looks
  depends on the video's metadata and the display's settings. Where the app
  cannot play a video itself, FFmpeg's programs play it, without all of this.
- While other programs keep the CPU full (an encode, a build), the GPU's driver
  can take seconds to end a video's decoding: a pause between two steps of a
  run, or when the app is closed after playing. Scores are not affected.
- In a video joined from several without encoding it again, a frame sought
  after a join can be a few frames off.

## Files

- On Windows, a score can fail to be saved where the saved scores' folder makes
  its path longer than 260 characters.
- The Windows programs are not signed and the Mac app is not notarized, so the
  system warns at the first start. Check where a download comes from rather
  than going past a warning you do not trust.

See [release checks](RELEASING.md) for what is validated before shipping.
