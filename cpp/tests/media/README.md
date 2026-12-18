# Test Media (`cpp/tests/media/`)

Minimal crafted test streams read by unit tests via `VML_TEST_MEDIA_DIR`.

## `vvc_gray_afgs1_chroma.266`

- **Size:** 335 bytes
- **SHA-256:** `1663a86640f01c7180b16415f3d08113ca6c0f24a9ae589b3e7521f1d25ab54c`
- **Purpose:** Reproduces an FFmpeg 9.0.2 VVC decoder crash during `avformat_find_stream_info` (`app/native_probe_test.cpp`): a single 64×64 8-bit 4:0:0 monochrome VVC picture preceded by an AFGS1 film grain SEI message (ITU-T T.35, AOM) declaring chroma grain points with `chroma_subsampling = 0,0`, causing FFmpeg's VVC decoder to write chroma grain into non-existent planes.

**How it was generated:**
1. Encoded a 1-frame 64×64 8-bit grayscale VVC bitstream:
   ```bash
   ffmpeg -i <any 8-bit video> -frames:v 1 -vf crop=64:64:600:300 -pix_fmt gray -strict -1 tiny.y4m
   vvencFFapp -i tiny.y4m --preset faster --QP 40 --Threads 1 --InputChromaFormat 400 --ChromaFormatIDC 400 --InternalBitDepth 8 -f 1 -b tiny400.266
   ```
2. Inserted an AFGS1 prefix SEI NAL unit (type 23, payload type 4, ITU-T T.35 country `0xB5`, provider `0x5890`, AOM `0x01`, `width/height = 0`, `bit_depth = 8`, `chroma_subsampling = 0,0`, 3 luma points, 4 Cb / 3 Cr points) between PPS and slice:
   ```text
   00 00 00 01 (start code) +
   00b90476b558900180388ed154000003000407d00a8db3c9c0981b000a29a28ba83e038000d9792bfdfe15d23a0dfa020dda4d9dee09fde6
   5962ca1df6065903b780817b89837f80807e9166798281808a53c1877d7f8561e077e01fdfa220e0206061601cdd2020201f58b024605fe0
   1d3520920302010181008080
   ```
