"""adm_versions.py: which of libvmaf's CPU versions of ADM agrees with the GPU's, frame by frame and bit by bit.

    python adm_versions.py LVFAST TOOLS REFERENCE DISTORTED [--frames 36] [--bits 12] [--json OUT]

LVFAST: a checkout of libvmaf-fast (its Python wrapper is used). TOOLS: a folder with libvmaf/libvmaf.dll and
vmaf_vulkan/vmaf_vulkan.dll (the app's resources/tools). ADM of VMAF v0.6.1 and of NEG is calculated by the version
libvmaf picks on this processor, by its AVX2 code and by its plain C code, and on every GPU Vulkan lists. Reads the
videos and writes nothing but OUT.
"""
import argparse
import ctypes
import json
import os
import subprocess
import sys
import types
from pathlib import Path

parser = argparse.ArgumentParser()
parser.add_argument('lvfast')
parser.add_argument('tools')
parser.add_argument('reference')
parser.add_argument('distorted')
parser.add_argument('--frames', type=int, default=36)
parser.add_argument('--bits', type=int, default=12)
parser.add_argument('--ffmpeg', default='ffmpeg')
parser.add_argument('--json')
parser.add_argument('--size', help='WIDTHxHEIGHT to scale both videos to')
parser.add_argument('--cpu-scores', action='store_true', help='vv_create flag bit 5: as the CPU code')
arguments = parser.parse_args()
os.environ['VMAF_FAST_DIST'] = arguments.tools
sys.path.insert(0, str(Path(arguments.lvfast) / 'fast' / 'python'))
# The wrappers import numpy for functions not called here: an empty module does, so that none has to be installed.
sys.modules['numpy'] = types.ModuleType('numpy')
from vmaf_fast import libvmaf as cpu  # noqa: E402
from vmaf_fast import vulkan  # noqa: E402

# The instruction sets libvmaf may not use (VmafConfiguration.cpumask).
VERSIONS = {'default': 0, 'AVX2': 16 | 32, 'C': 63}
DEBUG = [f'integer_adm_{part}_scale{scale}' for scale in range(4) for part in ('num', 'den')]
FEATURES = {'vmaf': ['VMAF_integer_feature_adm2_score', *DEBUG],
            'neg': ['integer_adm2_egl_1', *(name + '_egl_1' for name in DEBUG)]}
if arguments.cpu_scores:
    create = vulkan._load().vv_create
    vulkan._load().vv_create = lambda *given: create(*given[:-1], given[-1] | 1 << 5)
GPU_COLUMN = {'vmaf': vulkan._ADM2, 'neg': vulkan._ADM2_NEG}


def decode(path):
    size = subprocess.run([str(Path(arguments.ffmpeg).with_name('ffprobe')) if os.sep in arguments.ffmpeg else 'ffprobe',
                           '-v', 'error', '-select_streams', 'v:0', '-show_entries', 'stream=width,height', '-of',
                           'csv=p=0', path], capture_output=True, text=True, check=True).stdout.split()[0].split(',')
    width, height = map(int, arguments.size.split('x')) if arguments.size else (int(size[0]), int(size[1]))
    scale = ['-vf', f'scale={width}:{height}:flags=bicubic'] if arguments.size else []
    pixel_format = 'yuv420p' if arguments.bits == 8 else f'yuv420p{arguments.bits}le'
    frame = (width * height + 2 * ((width + 1) // 2) * ((height + 1) // 2)) * (1 if arguments.bits == 8 else 2)
    ffmpeg = subprocess.Popen([arguments.ffmpeg, '-v', 'error', '-i', path, '-map', '0:v:0', '-fps_mode', 'passthrough',
                               *scale, '-frames:v', str(arguments.frames), '-pix_fmt', pixel_format, '-f', 'rawvideo', '-'],
                              stdout=subprocess.PIPE)
    frames = []
    while len(data := ffmpeg.stdout.read(frame)) == frame:
        frames.append(bytearray(data))
    if ffmpeg.wait() or data:
        sys.exit(f'{path} was not decoded')
    return frames, width, height


def picture(lib, frame, width, height):
    sample = 1 if arguments.bits == 8 else 2
    made = cpu._Picture()
    cpu._check(lib.vmaf_picture_alloc(ctypes.byref(made), 1, arguments.bits, width, height), 'A picture')
    row = width * sample
    luma = (ctypes.c_char * (height * row)).from_buffer(frame)
    for y in range(height):
        ctypes.memmove(made.data[0] + y * made.stride[0], ctypes.addressof(luma) + y * row, row)
    return made


def cpu_run(mask, reference, distorted, width, height):
    lib = cpu._load()
    pointer = ctypes.POINTER(ctypes.c_void_p)
    lib.vmaf_picture_alloc.argtypes = [ctypes.POINTER(cpu._Picture), ctypes.c_int, ctypes.c_uint, ctypes.c_uint, ctypes.c_uint]
    lib.vmaf_feature_dictionary_set.argtypes = [pointer, ctypes.c_char_p, ctypes.c_char_p]
    lib.vmaf_use_feature.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_void_p]
    lib.vmaf_feature_score_at_index.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.POINTER(ctypes.c_double), ctypes.c_uint]
    context = ctypes.c_void_p()
    cpu._check(lib.vmaf_init(ctypes.byref(context), cpu._Configuration(1, 4, 1, mask, 0)), 'Starting libvmaf')
    try:
        for limit in (None, b'1'):
            options = ctypes.c_void_p()
            lib.vmaf_feature_dictionary_set(ctypes.byref(options), b'debug', b'true')
            if limit:
                lib.vmaf_feature_dictionary_set(ctypes.byref(options), b'adm_enhn_gain_limit', limit)
            cpu._check(lib.vmaf_use_feature(context, b'adm', options), 'ADM')
        for index, (ref, dis) in enumerate(zip(reference, distorted)):
            one, two = picture(lib, ref, width, height), picture(lib, dis, width, height)
            cpu._check(lib.vmaf_read_pictures(context, ctypes.byref(one), ctypes.byref(two), index), 'Scoring')
        cpu._check(lib.vmaf_read_pictures(context, None, None, 0), 'Finishing')
        value, found = ctypes.c_double(), {}
        for name in FEATURES['vmaf'] + FEATURES['neg']:
            row = []
            for index in range(min(len(reference), len(distorted))):
                cpu._check(lib.vmaf_feature_score_at_index(context, name.encode(), ctypes.byref(value), index), name)
                row.append(value.value)
            found[name] = row
        return found
    finally:
        lib.vmaf_close(context)


def gpu_run(device, reference, distorted, width, height):
    scorer = vulkan.VulkanScorer(width, height, arguments.bits, {}, device=device)
    try:
        for ref, dis in zip(reference, distorted):
            scorer.add(ref, dis)
        lib, pairs = scorer._lib, range(min(len(reference), len(distorted)))
        vulkan._check(lib, lib.vv_flush(scorer._context), 'Scoring')
        found, sums = {FEATURES[model][0]: [] for model in GPU_COLUMN}, []
        row = (ctypes.c_double * vulkan.FEATURE_COUNT)()
        slots = lib.vv_sums(scorer._context, 0, None, 0)
        vulkan._check(lib, slots, 'Counting the raw sums')
        raw = (ctypes.c_uint64 * slots)()
        for index in pairs:
            vulkan._check(lib, lib.vv_features(scorer._context, index, row), f'Reading frame {index}')
            vulkan._check(lib, lib.vv_sums(scorer._context, index, raw, slots), f'Reading the sums of frame {index}')
            for model, column in GPU_COLUMN.items():
                found[FEATURES[model][0]].append(row[column])
            sums.append(list(raw)[:vulkan._PROBE_SLOTS])
        return found, sums
    finally:
        scorer.close()


reference, width, height = decode(arguments.reference)
distorted, *size = decode(arguments.distorted)
assert [width, height] == size, f'different sizes: {width}x{height} and {size}'
count = min(len(reference), len(distorted))
assert count > 1, 'no frames'
print(f'{count} pairs, {width}x{height}, {arguments.bits} bits; {cpu._load().vmaf_version().decode()}')
results, sums = {name: cpu_run(mask, reference, distorted, width, height) for name, mask in VERSIONS.items()}, {}
for gpu in vulkan.devices():
    if gpu.usable and gpu.kind in (1, 2):
        results[gpu.name], sums[gpu.name] = gpu_run(gpu.index, reference, distorted, width, height)

for name, values in results.items():
    for model in FEATURES:
        for feature in FEATURES[model]:
            if name == 'C' or feature not in values:
                continue
            wrong = [i for i in range(count) if values[feature][i] != results['C'][feature][i]]
            if wrong:
                i = wrong[0]
                print(f'  {name}: {feature} differs from C in {len(wrong)} frames {wrong[:12]}; '
                      f'frame {i}: {values[feature][i]!r}, C {results["C"][feature][i]!r}')
                if name in sums:  # ADM's raw sums: 12 of the denominator, then 12 numerators a gain limit
                    for i in wrong[:6]:
                        print(f'    frame {i}: raw ADM sums {sums[name][i][37:]}')
                        print('      C: ' + ', '.join(f'{x} {results["C"][x][i]!r}' for x in FEATURES[model]))
    adm2 = [FEATURES[model][0] for model in FEATURES]
    same = all(values[f] == results['C'][f] for f in adm2)
    print(f'{name}: ADM of both models ' + ('is C\'s in every frame' if same else 'DIFFERS from C\'s'))
names = list(sums)
for other in names[1:]:
    print(f'raw sums of {names[0]} and {other}: ' + ('the same' if sums[names[0]] == sums[other] else 'DIFFERENT'))
if arguments.json:
    Path(arguments.json).write_text(json.dumps({'results': results, 'sums': sums}), encoding='utf-8')
