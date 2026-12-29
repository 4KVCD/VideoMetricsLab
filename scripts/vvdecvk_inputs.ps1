# Both the adapter builder and the release packager use this provenance marker.
# Include project headers reached indirectly through gpu_frames.h as well.
function Get-VvdecvkInputs([string]$Native) {
    $files = @(
        'vvdecvk_frames.cpp', 'frame_queue.h', 'gpu_frames.h', 'decoder_abi.h',
        'packet_facts.h', 'scale/scale_bands.h', 'scale/scale_filter.h', 'grain/grain_decoding.h'
    )
    $inputs = foreach ($file in $files) {
        $hash = Get-FileHash -LiteralPath (Join-Path $Native $file) -Algorithm SHA256 -ErrorAction Stop
        "$file=$($hash.Hash)"
    }
    $inputs -join ' '
}
