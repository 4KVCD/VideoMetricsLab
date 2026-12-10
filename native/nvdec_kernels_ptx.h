// nvdec_frames.cpp's kernels, as the PTX text the NVIDIA driver compiles.
//
// One thread per output sample: dst[y][x] = src[y * src_pitch + x * src_step]
// (bytes), and for 16-bit samples shifted right by `shift`. U and V are two
// launches over the interleaved chroma plane, src_step 2 samples apart.
//
// Scaling (scale_filter.h) is swscale's two passes, in its integer
// arithmetic: hpass filters each input row into its 15-bit intermediate at
// the output width (taps from starts[x], 16-bit weights[x * taps + k], edges
// repeated; 16-bit samples shifted right by in_shift first, 8-bit ones
// widened first if asked; the sum shifted right by `shift` and capped at
// 32767), vpass filters those down each column to the output height as
// column_sample does (10-bit; or 8-bit, rows below simd_rows as swscale's
// SSE/AVX code, the rest as its C code), clamps and shifts left by
// out_shift. widen8 makes an 8-bit plane 16-bit as FFmpeg does: v << 2, with
// the top bits repeated if asked.

#pragma once

const char kKernels[] = R"PTX(
.version 6.0
.target sm_30
.address_size 64

.visible .entry plane8(
    .param .u64 p_src, .param .u32 p_src_pitch, .param .u32 p_src_step,
    .param .u64 p_dst, .param .u32 p_dst_pitch,
    .param .u32 p_width, .param .u32 p_height)
{
    .reg .pred %p<3>;
    .reg .b16 %rs<2>;
    .reg .b32 %r<16>;
    .reg .b64 %rd<10>;

    mov.u32 %r1, %ctaid.x;
    mov.u32 %r2, %ntid.x;
    mov.u32 %r3, %tid.x;
    mad.lo.s32 %r4, %r1, %r2, %r3;
    mov.u32 %r5, %ctaid.y;
    mov.u32 %r6, %ntid.y;
    mov.u32 %r7, %tid.y;
    mad.lo.s32 %r8, %r5, %r6, %r7;
    ld.param.u32 %r9, [p_width];
    ld.param.u32 %r10, [p_height];
    setp.ge.u32 %p1, %r4, %r9;
    setp.ge.u32 %p2, %r8, %r10;
    or.pred %p1, %p1, %p2;
    @%p1 bra PLANE8_DONE;
    ld.param.u64 %rd1, [p_src];
    ld.param.u32 %r11, [p_src_pitch];
    ld.param.u32 %r12, [p_src_step];
    ld.param.u64 %rd2, [p_dst];
    ld.param.u32 %r13, [p_dst_pitch];
    cvta.to.global.u64 %rd1, %rd1;
    cvta.to.global.u64 %rd2, %rd2;
    mul.wide.u32 %rd3, %r8, %r11;
    mul.wide.u32 %rd4, %r4, %r12;
    add.s64 %rd5, %rd1, %rd3;
    add.s64 %rd5, %rd5, %rd4;
    ld.global.u8 %rs1, [%rd5];
    mul.wide.u32 %rd6, %r8, %r13;
    cvt.u64.u32 %rd7, %r4;
    add.s64 %rd8, %rd2, %rd6;
    add.s64 %rd8, %rd8, %rd7;
    st.global.u8 [%rd8], %rs1;
PLANE8_DONE:
    ret;
}

.visible .entry plane16(
    .param .u64 p_src, .param .u32 p_src_pitch, .param .u32 p_src_step,
    .param .u64 p_dst, .param .u32 p_dst_pitch,
    .param .u32 p_width, .param .u32 p_height, .param .u32 p_shift)
{
    .reg .pred %p<3>;
    .reg .b16 %rs<3>;
    .reg .b32 %r<16>;
    .reg .b64 %rd<10>;

    mov.u32 %r1, %ctaid.x;
    mov.u32 %r2, %ntid.x;
    mov.u32 %r3, %tid.x;
    mad.lo.s32 %r4, %r1, %r2, %r3;
    mov.u32 %r5, %ctaid.y;
    mov.u32 %r6, %ntid.y;
    mov.u32 %r7, %tid.y;
    mad.lo.s32 %r8, %r5, %r6, %r7;
    ld.param.u32 %r9, [p_width];
    ld.param.u32 %r10, [p_height];
    setp.ge.u32 %p1, %r4, %r9;
    setp.ge.u32 %p2, %r8, %r10;
    or.pred %p1, %p1, %p2;
    @%p1 bra PLANE16_DONE;
    ld.param.u64 %rd1, [p_src];
    ld.param.u32 %r11, [p_src_pitch];
    ld.param.u32 %r12, [p_src_step];
    ld.param.u64 %rd2, [p_dst];
    ld.param.u32 %r13, [p_dst_pitch];
    ld.param.u32 %r14, [p_shift];
    cvta.to.global.u64 %rd1, %rd1;
    cvta.to.global.u64 %rd2, %rd2;
    mul.wide.u32 %rd3, %r8, %r11;
    mul.wide.u32 %rd4, %r4, %r12;
    add.s64 %rd5, %rd1, %rd3;
    add.s64 %rd5, %rd5, %rd4;
    ld.global.u16 %rs1, [%rd5];
    shr.u16 %rs2, %rs1, %r14;
    mul.wide.u32 %rd6, %r8, %r13;
    mul.wide.u32 %rd7, %r4, 2;
    add.s64 %rd8, %rd2, %rd6;
    add.s64 %rd8, %rd8, %rd7;
    st.global.u16 [%rd8], %rs2;
PLANE16_DONE:
    ret;
}

.visible .entry hpass(
    .param .u64 p_src, .param .u32 p_src_pitch, .param .u32 p_src_step, .param .u32 p_wide, .param .u32 p_in_shift,
    .param .u32 p_src_w, .param .u64 p_dst, .param .u32 p_dst_pitch, .param .u32 p_width, .param .u32 p_height,
    .param .u64 p_starts, .param .u64 p_weights, .param .u32 p_taps, .param .u32 p_widen, .param .u32 p_shift)
{
    .reg .pred %p<8>;
    .reg .b16 %rs<3>;
    .reg .b32 %r<28>;
    .reg .b64 %rd<20>;

    mov.u32 %r1, %ctaid.x;
    mov.u32 %r2, %ntid.x;
    mov.u32 %r3, %tid.x;
    mad.lo.s32 %r4, %r1, %r2, %r3;
    mov.u32 %r1, %ctaid.y;
    mov.u32 %r2, %ntid.y;
    mov.u32 %r3, %tid.y;
    mad.lo.s32 %r5, %r1, %r2, %r3;
    ld.param.u32 %r6, [p_width];
    ld.param.u32 %r7, [p_height];
    setp.ge.u32 %p1, %r4, %r6;
    setp.ge.u32 %p2, %r5, %r7;
    or.pred %p1, %p1, %p2;
    @%p1 bra HPASS_DONE;
    ld.param.u64 %rd1, [p_src];
    ld.param.u32 %r8, [p_src_pitch];
    ld.param.u32 %r9, [p_src_step];
    ld.param.u32 %r10, [p_wide];
    ld.param.u32 %r11, [p_in_shift];
    ld.param.u32 %r12, [p_src_w];
    ld.param.u64 %rd2, [p_starts];
    ld.param.u64 %rd3, [p_weights];
    ld.param.u32 %r13, [p_taps];
    cvta.to.global.u64 %rd1, %rd1;
    cvta.to.global.u64 %rd2, %rd2;
    cvta.to.global.u64 %rd3, %rd3;
    mul.wide.u32 %rd4, %r5, %r8;
    add.s64 %rd5, %rd1, %rd4;
    mul.wide.u32 %rd6, %r4, 4;
    add.s64 %rd7, %rd2, %rd6;
    ld.global.s32 %r14, [%rd7];
    mul.lo.s32 %r15, %r4, %r13;
    mul.wide.u32 %rd8, %r15, 2;
    add.s64 %rd9, %rd3, %rd8;
    sub.s32 %r16, %r12, 1;
    setp.ne.u32 %p3, %r10, 0;
    ld.param.u32 %r21, [p_widen];
    setp.ne.u32 %p5, %r21, 0;
    setp.eq.u32 %p6, %r21, 2;
    mov.u32 %r23, 0;
    mov.u32 %r17, 0;
HPASS_LOOP:
    setp.ge.u32 %p4, %r17, %r13;
    @%p4 bra HPASS_STORE;
    add.s32 %r18, %r14, %r17;
    max.s32 %r18, %r18, 0;
    min.s32 %r18, %r18, %r16;
    mul.wide.s32 %rd10, %r18, %r9;
    add.s64 %rd11, %rd5, %rd10;
    @%p3 bra HPASS_WIDE;
    ld.global.u8 %rs1, [%rd11];
    cvt.u32.u16 %r19, %rs1;
    @!%p5 bra HPASS_ADD;
    shl.b32 %r24, %r19, 2;
    shr.u32 %r25, %r19, 6;
    @%p6 or.b32 %r24, %r24, %r25;
    mov.b32 %r19, %r24;
    bra HPASS_ADD;
HPASS_WIDE:
    ld.global.u16 %rs1, [%rd11];
    cvt.u32.u16 %r19, %rs1;
    shr.u32 %r19, %r19, %r11;
HPASS_ADD:
    mul.wide.u32 %rd12, %r17, 2;
    add.s64 %rd13, %rd9, %rd12;
    ld.global.s16 %rs2, [%rd13];
    cvt.s32.s16 %r20, %rs2;
    mad.lo.s32 %r23, %r20, %r19, %r23;
    add.u32 %r17, %r17, 1;
    bra HPASS_LOOP;
HPASS_STORE:
    ld.param.u32 %r22, [p_shift];
    shr.s32 %r23, %r23, %r22;
    min.s32 %r23, %r23, 32767;
    cvt.u16.u32 %rs1, %r23;
    ld.param.u64 %rd14, [p_dst];
    ld.param.u32 %r20, [p_dst_pitch];
    cvta.to.global.u64 %rd14, %rd14;
    mul.wide.u32 %rd15, %r5, %r20;
    add.s64 %rd16, %rd14, %rd15;
    mul.wide.u32 %rd17, %r4, 2;
    add.s64 %rd16, %rd16, %rd17;
    st.global.u16 [%rd16], %rs1;
HPASS_DONE:
    ret;
}

.visible .entry vpass(
    .param .u64 p_src, .param .u32 p_src_pitch, .param .u32 p_src_h, .param .u64 p_dst, .param .u32 p_dst_pitch,
    .param .u32 p_wide, .param .u32 p_out_shift, .param .u32 p_simd_rows,
    .param .u32 p_width, .param .u32 p_height, .param .u64 p_starts, .param .u64 p_weights, .param .u32 p_taps)
{
    .reg .pred %p<10>;
    .reg .b16 %rs<3>;
    .reg .b32 %r<28>;
    .reg .b64 %rd<20>;

    mov.u32 %r1, %ctaid.x;
    mov.u32 %r2, %ntid.x;
    mov.u32 %r3, %tid.x;
    mad.lo.s32 %r4, %r1, %r2, %r3;
    mov.u32 %r1, %ctaid.y;
    mov.u32 %r2, %ntid.y;
    mov.u32 %r3, %tid.y;
    mad.lo.s32 %r5, %r1, %r2, %r3;
    ld.param.u32 %r6, [p_width];
    ld.param.u32 %r7, [p_height];
    setp.ge.u32 %p1, %r4, %r6;
    setp.ge.u32 %p2, %r5, %r7;
    or.pred %p1, %p1, %p2;
    @%p1 bra VPASS_DONE;
    ld.param.u64 %rd1, [p_src];
    ld.param.u32 %r8, [p_src_pitch];
    ld.param.u32 %r9, [p_src_h];
    ld.param.u64 %rd2, [p_starts];
    ld.param.u64 %rd3, [p_weights];
    ld.param.u32 %r13, [p_taps];
    cvta.to.global.u64 %rd1, %rd1;
    cvta.to.global.u64 %rd2, %rd2;
    cvta.to.global.u64 %rd3, %rd3;
    mul.wide.u32 %rd4, %r4, 2;
    add.s64 %rd5, %rd1, %rd4;
    mul.wide.u32 %rd6, %r5, 4;
    add.s64 %rd7, %rd2, %rd6;
    ld.global.s32 %r14, [%rd7];
    mul.lo.s32 %r15, %r5, %r13;
    mul.wide.u32 %rd8, %r15, 2;
    add.s64 %rd9, %rd3, %rd8;
    sub.s32 %r16, %r9, 1;
    ld.param.u32 %r22, [p_wide];
    ld.param.u32 %r23, [p_simd_rows];
    setp.ne.u32 %p5, %r22, 0;
    // %p6: this row is swscale's SSE/AVX sum (8-bit, more than one tap,
    // above the last rows), which starts from its rounding and adds each
    // product's top 16 bits; otherwise the C code's sum from its rounding.
    setp.eq.u32 %p7, %r22, 0;
    setp.gt.and.u32 %p8, %r13, 1, %p7;
    setp.lt.and.s32 %p6, %r5, %r23, %p8;
    selp.u32 %r24, 65536, 262144, %p5;
    sub.s32 %r25, %r13, 1;
    shl.b32 %r25, %r25, 3;
    add.s32 %r25, %r25, 64;
    shr.s32 %r25, %r25, 4;
    selp.u32 %r24, %r25, %r24, %p6;
    mov.u32 %r17, 0;
VPASS_LOOP:
    setp.ge.u32 %p4, %r17, %r13;
    @%p4 bra VPASS_STORE;
    add.s32 %r18, %r14, %r17;
    max.s32 %r18, %r18, 0;
    min.s32 %r18, %r18, %r16;
    mul.wide.s32 %rd10, %r18, %r8;
    add.s64 %rd11, %rd5, %rd10;
    ld.global.s16 %rs1, [%rd11];
    cvt.s32.s16 %r19, %rs1;
    mul.wide.u32 %rd12, %r17, 2;
    add.s64 %rd13, %rd9, %rd12;
    ld.global.s16 %rs2, [%rd13];
    cvt.s32.s16 %r20, %rs2;
    mul.lo.s32 %r21, %r20, %r19;
    @%p6 shr.s32 %r21, %r21, 16;
    add.s32 %r24, %r24, %r21;
    add.u32 %r17, %r17, 1;
    bra VPASS_LOOP;
VPASS_STORE:
    // 10-bit: >> 17; 8-bit C: >> 19; 8-bit SSE/AVX: the 16-bit sum >> 3.
    @%p6 shl.b32 %r24, %r24, 16;
    @%p6 shr.s32 %r24, %r24, 16;
    selp.u32 %r25, 17, 19, %p5;
    @%p6 mov.u32 %r25, 3;
    shr.s32 %r19, %r24, %r25;
    selp.u32 %r26, 1023, 255, %p5;
    max.s32 %r19, %r19, 0;
    min.s32 %r19, %r19, %r26;
    ld.param.u32 %r20, [p_out_shift];
    shl.b32 %r19, %r19, %r20;
    ld.param.u64 %rd14, [p_dst];
    ld.param.u32 %r21, [p_dst_pitch];
    cvta.to.global.u64 %rd14, %rd14;
    mul.wide.u32 %rd15, %r5, %r21;
    add.s64 %rd16, %rd14, %rd15;
    cvt.u16.u32 %rs1, %r19;
    @%p5 bra VPASS_WIDE;
    cvt.u64.u32 %rd17, %r4;
    add.s64 %rd18, %rd16, %rd17;
    st.global.u8 [%rd18], %rs1;
    bra VPASS_DONE;
VPASS_WIDE:
    mul.wide.u32 %rd17, %r4, 2;
    add.s64 %rd18, %rd16, %rd17;
    st.global.u16 [%rd18], %rs1;
VPASS_DONE:
    ret;
}

.visible .entry widen8(
    .param .u64 p_src, .param .u32 p_src_pitch, .param .u32 p_src_step,
    .param .u64 p_dst, .param .u32 p_dst_pitch,
    .param .u32 p_width, .param .u32 p_height, .param .u32 p_repeat)
{
    .reg .pred %p<4>;
    .reg .b16 %rs<3>;
    .reg .b32 %r<20>;
    .reg .b64 %rd<12>;

    mov.u32 %r1, %ctaid.x;
    mov.u32 %r2, %ntid.x;
    mov.u32 %r3, %tid.x;
    mad.lo.s32 %r4, %r1, %r2, %r3;
    mov.u32 %r5, %ctaid.y;
    mov.u32 %r6, %ntid.y;
    mov.u32 %r7, %tid.y;
    mad.lo.s32 %r8, %r5, %r6, %r7;
    ld.param.u32 %r9, [p_width];
    ld.param.u32 %r10, [p_height];
    setp.ge.u32 %p1, %r4, %r9;
    setp.ge.u32 %p2, %r8, %r10;
    or.pred %p1, %p1, %p2;
    @%p1 bra WIDEN_DONE;
    ld.param.u64 %rd1, [p_src];
    ld.param.u32 %r11, [p_src_pitch];
    ld.param.u32 %r12, [p_src_step];
    ld.param.u64 %rd2, [p_dst];
    ld.param.u32 %r13, [p_dst_pitch];
    ld.param.u32 %r14, [p_repeat];
    cvta.to.global.u64 %rd1, %rd1;
    cvta.to.global.u64 %rd2, %rd2;
    mul.wide.u32 %rd3, %r8, %r11;
    mul.wide.u32 %rd4, %r4, %r12;
    add.s64 %rd5, %rd1, %rd3;
    add.s64 %rd5, %rd5, %rd4;
    ld.global.u8 %rs1, [%rd5];
    cvt.u32.u16 %r15, %rs1;
    shl.b32 %r16, %r15, 2;
    setp.ne.u32 %p3, %r14, 0;
    shr.u32 %r17, %r15, 6;
    @%p3 or.b32 %r16, %r16, %r17;
    cvt.u16.u32 %rs2, %r16;
    mul.wide.u32 %rd6, %r8, %r13;
    mul.wide.u32 %rd7, %r4, 2;
    add.s64 %rd8, %rd2, %rd6;
    add.s64 %rd8, %rd8, %rd7;
    st.global.u16 [%rd8], %rs2;
WIDEN_DONE:
    ret;
}
)PTX";
