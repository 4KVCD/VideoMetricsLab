# Vendored Third-Party Code (`cpp/third_party/`)

These libraries are vendored directly in the repository so builds require no network downloads. Each archive was verified against its upstream checksum (SHA-256 for GoogleTest, nlohmann/json, and miniz; SHA3-256 for SQLite; PGP signature by Jan Wassenberg `14D8 27B2 2124 EB2F E748 C3B6 EE0F 9065 BCB8 B678` for Highway). `libvmaf-fast` headers are copied from the pinned release commit.

| Library | Version | Purpose | License | Upstream Source | Download Checksum |
| --- | --- | --- | --- | --- | --- |
| [GoogleTest](https://github.com/google/googletest) | 1.18.0 | Unit tests (not shipped) | BSD 3-Clause (`googletest/LICENSE`) | `googletest-1.18.0.tar.gz` (v1.18.0) | SHA-256 `6e3191c1455468b3fc35a417fb565c1c5071aee1b7e7f85e30cf48a98d37d8b5` |
| [nlohmann/json](https://github.com/nlohmann/json) | 3.12.0 | JSON reading/writing | MIT (`nlohmann/LICENSE.MIT`) | `json.hpp` (v3.12.0) | SHA-256 `aaf127c04cb31c406e5b04a63f1ae89369fccde6d8fa7cdda1ed4f32dfc5de63` |
| [libvmaf-fast](https://github.com/4KVCD/libvmaf-fast) | v1.5 | C headers for bundled `libvmaf` (`resources/tools/libvmaf`) | BSD-2-Clause-Patent (`libvmaf-fast/LICENSE`) | `libvmaf/include/libvmaf/*.h` + `LICENSE` at `87c992b0` (`libvmaf-fast-v1.5`) | Per-file SHA-256 below |
| [Highway](https://github.com/google/highway) | 1.2.0 | Runtime-dispatched SIMD for CPU SSIMULACRA2 & Butteraugli (`ssimulacra2_kernels.cpp`, `butteraugli_kernels.cpp`) | Apache 2.0 / BSD 3-Clause (`highway/LICENSE`, `highway/LICENSE-BSD3`) | `highway-1.2.0.tar.gz` (2,233,645 bytes; matches `libjxl` 0.12.0) | SHA-256 `58e9d5d41d6573ad15245ad76aec53a69499ca7480c092d899c4424812ed906f` |
| [miniz](https://github.com/richgel999/miniz) | 3.1.2 | `.npz` zip archives for saved scores (`core/npz.h`) | MIT (`miniz/LICENSE`) | `miniz-3.1.2.zip` (101,958 bytes) | SHA-256 `f0446d863f9c19926ad9483c523fdc42e42b8d4a6a431d27e09d49c79a140d9a` |
| [SQLite](https://sqlite.org) | 3.54.1 | Shared cache index (`core/saved_index.h`) | Public domain (header notice in `sqlite3.c`) | `sqlite-amalgamation-3540100.zip` (2,990,966 bytes) | SHA3-256 `92281c86e2957f9b9305890f9ac04204caa7b677cc868dc326d942689df28e30` |

## Trimmed Contents

Only files required to build are kept:
- **GoogleTest:** `googletest/{CMakeLists.txt,cmake,include,src}` (no Google Mock, samples, tests, or docs).
- **nlohmann/json:** Single header + license.
- **libvmaf-fast:** Six public headers + license.
- **miniz:** `miniz.c`, `miniz.h`, and `LICENSE`. Built with `MINIZ_NO_STDIO` so the app handles Unicode Windows paths directly (~41 KB in Release).
- **Highway:** Two license files + 41 files under `hwy/` (headers + `abort.cc`, `per_target.cc`, `print.cc`, `targets.cc`).
- **SQLite:** `sqlite3.c` and `sqlite3.h` built without loadable extensions (`CMakeLists.txt`).

## File Checksums

**miniz 3.1.2:**

| File | SHA-256 |
| --- | --- |
| `miniz.c` | `e2c1aeb66eef9191d8c3feb164db2def2335a61d039bf04ed849f6b042433b30` |
| `miniz.h` | `b53b62ed122e559b8f679e3cb787a0b0035fe87a58f909da0e44931678f4e85f` |
| `LICENSE` | `0115478d567121238cf6cc1c0c361926cf07a49d9e4c9e66da97fac6a01646b3` |

**SQLite 3.54.1:**

| File | SHA-256 |
| --- | --- |
| `sqlite3.c` | `0c657666d819f261cc4007526ad57e1669de9949df7a8ea847aa284a2bf0ee52` |
| `sqlite3.h` | `d6c84557261893439b341d2e6c35187ae3ea24fbfd843ad94616f72d89242b8c` |

**libvmaf-fast (`87c992b0`):**

| File | SHA-256 |
| --- | --- |
| `include/libvmaf/feature.h` | `a259aed55f548cd29976b546da215ea8cc98a200df904b76573e434ef8f626b6` |
| `include/libvmaf/libvmaf.h` | `06e0efb556dcbb71f769e012a0db932fcff750a60f7ef1672cf3eef92cab456f` |
| `include/libvmaf/libvmaf_cuda.h` | `411c80b098e64c788f9ea703fb5d5a6eff4575dfaed186e3e47e640fafac60c2` |
| `include/libvmaf/model.h` | `4c25a226e4caefa7eca56c782167597fff1729c8caa1c145183c9479eca94180` |
| `include/libvmaf/picture.h` | `d58a37229b557a5d45a5e62904fbf7240febe8db0fab0b147a9e3d42f9921879` |
| `include/libvmaf/picture_gpu_plan.h` | `c39811141bfc385f3538500850988b65e4eb0e43c37f22ecd38e7728f7c2945a` |
| `LICENSE` | `a6fdb51d02b9dfe198e55534bb8047fe6d756eda117f4ff83de98f92c1952710` |

When updating `libvmaf-fast` for a release, copy these headers from the new release commit and update the table above (`git diff 87c992b0 HEAD -- libvmaf/include` in `libvmaf-fast` checks whether headers changed). Shipped runtime dependencies (`nlohmann/json`, `miniz`, `Highway`, `SQLite`, `libvmaf`) are also tracked in `docs/THIRD_PARTY.md`; GoogleTest is test-only.
