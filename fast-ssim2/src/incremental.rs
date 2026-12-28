//! Region-incremental SSIMULACRA2 scoring for perceptual encoder RDO loops.
//!
//! Matches official SSIMULACRA2 (`compute_ssimulacra2`) to `< 1e-4` points using
//! the exact 9 nonzero taps of libjxl's Charalampidis σ = 1.5 Gaussian kernel
//! (`radius = 4`; the outer taps at `±5` vanish identically because
//! `cos((2k+1)π/2) == 0`) and all nonzero weights of the canonical 108-weight
//! table.
//!
//! Supports two complementary encoder patterns:
//! - **Read-only speculative evaluation** ([`IncrementalState::eval_patch`]):
//!   prices a candidate rectangular patch without mutating the incumbent
//!   pixels, error maps, or pooled sums and without saving/rolling back a
//!   checkpoint (zero allocations in steady state; ideal when 80–90% of
//!   candidate trials are rejected).
//! - **Checkpointed update & rollback** ([`IncrementalState::update_checkpointed`],
//!   [`IncrementalState::rollback`]) and direct commit ([`IncrementalState::apply_patch`]).

#![allow(non_camel_case_types, clippy::needless_range_loop)]

use crate::Ssimulacra2Error;
use crate::pipeline::xyb::{
    BIAS, M00, M01, M02, M10, M11, M12, M20, M21, M22, NEG_CBRT_BIAS, linear_rgb_to_xyb_pixel,
};
use crate::weights::WEIGHT;
use archmage::{incant, magetypes};
use enough::Stop;
use std::ops::Range;
use std::sync::Arc;

/// Maximum SSIMULACRA2 pyramid scales.
const MAX_SCALES: usize = 6;
/// Exact nonzero support radius of the Charalampidis σ = 1.5 Gaussian (`[-4..=4]`).
pub const HALO_RADIUS_PX: usize = 4;
const RADIUS: usize = HALO_RADIUS_PX;
const TAPS: usize = 2 * RADIUS + 1;
const K_C2: f32 = 0.0009;

/// Exact 9 nonzero taps of libjxl's σ = 1.5 Charalampidis Gaussian kernel
/// (`radius = 5` has `k[±5] = cos(±(2m+1)π/2) = 0`, leaving 9 symmetric taps
/// at offsets `-4..=4`).
const KERNEL_9: [f32; TAPS] = [
    0.009_414_368,
    0.036_011_115,
    0.109_335_37,
    0.212_928_6,
    0.264_621_1,
    0.212_928_6,
    0.109_335_37,
    0.036_011_115,
    0.009_414_368,
];

/// Half-open pixel rectangle `[x0, x1) × [y0, y1)`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Rect {
    pub x0: usize,
    pub y0: usize,
    pub x1: usize,
    pub y1: usize,
}

impl Rect {
    /// Construct a half-open pixel rectangle `[x0, x1) × [y0, y1)`.
    #[inline]
    #[must_use]
    pub const fn new(x0: usize, y0: usize, x1: usize, y1: usize) -> Self {
        Self { x0, y0, x1, y1 }
    }

    /// Full image rectangle `[0, width) × [0, height)`.
    #[inline]
    #[must_use]
    pub const fn full(width: usize, height: usize) -> Self {
        Self {
            x0: 0,
            y0: 0,
            x1: width,
            y1: height,
        }
    }

    #[inline]
    #[must_use]
    pub const fn width(self) -> usize {
        self.x1.saturating_sub(self.x0)
    }

    #[inline]
    #[must_use]
    pub const fn height(self) -> usize {
        self.y1.saturating_sub(self.y0)
    }

    #[inline]
    #[must_use]
    pub const fn is_empty(self) -> bool {
        self.x1 <= self.x0 || self.y1 <= self.y0
    }

    #[inline]
    #[must_use]
    fn clamp(self, w: usize, h: usize) -> Self {
        Self::new(
            self.x0.min(w),
            self.y0.min(h),
            self.x1.min(w),
            self.y1.min(h),
        )
    }

    #[inline]
    #[must_use]
    fn expand(self, r: usize, w: usize, h: usize) -> Self {
        Self::new(
            self.x0.saturating_sub(r),
            self.y0.saturating_sub(r),
            self.x1.saturating_add(r).min(w),
            self.y1.saturating_add(r).min(h),
        )
    }

    #[inline]
    #[must_use]
    fn half(self, nw: usize, nh: usize) -> Self {
        Self::new(
            self.x0 / 2,
            self.y0 / 2,
            self.x1.div_ceil(2).min(nw),
            self.y1.div_ceil(2).min(nh),
        )
    }
}

/// Borrowed planar linear-sRGB image or patch in `[0.0, 1.0]` nominal range.
#[derive(Clone, Copy, Debug)]
pub struct LinearPlanes<'a> {
    pub planes: [&'a [f32]; 3],
    pub width: usize,
    pub height: usize,
    pub stride: usize,
}

impl<'a> LinearPlanes<'a> {
    /// Validate and construct a planar linear-sRGB view.
    pub fn new(
        planes: [&'a [f32]; 3],
        width: usize,
        height: usize,
        stride: usize,
    ) -> Result<Self, Ssimulacra2Error> {
        if width == 0 || height == 0 {
            return Err(Ssimulacra2Error::InvalidImageSize);
        }
        if stride < width {
            return Err(Ssimulacra2Error::InvalidConfiguration(
                "planar stride must be at least width",
            ));
        }
        let needed = (height - 1)
            .checked_mul(stride)
            .and_then(|v| v.checked_add(width))
            .ok_or(Ssimulacra2Error::InvalidImageSize)?;
        for plane in planes {
            if plane.len() < needed {
                return Err(Ssimulacra2Error::InvalidConfiguration(
                    "planar buffer shorter than (height - 1) * stride + width",
                ));
            }
        }
        Ok(Self {
            planes,
            width,
            height,
            stride,
        })
    }

    #[inline]
    pub(crate) fn row(&self, c: usize, y: usize) -> &'a [f32] {
        let start = y * self.stride;
        &self.planes[c][start..start + self.width]
    }
}

/// Crate-internal planar linear-sRGB view supporting independent per-plane strides.
#[derive(Clone, Copy, Debug)]
pub(crate) struct StridedLinearPlanes<'a> {
    pub(crate) planes: [&'a [f32]; 3],
    pub(crate) width: usize,
    pub(crate) height: usize,
    pub(crate) strides: [usize; 3],
}

impl<'a> StridedLinearPlanes<'a> {
    #[cfg(feature = "zenpsy")]
    pub(crate) fn new(
        planes: [&'a [f32]; 3],
        width: usize,
        height: usize,
        strides: [usize; 3],
    ) -> Result<Self, Ssimulacra2Error> {
        if width == 0 || height == 0 {
            return Err(Ssimulacra2Error::InvalidImageSize);
        }
        for c in 0..3 {
            if strides[c] < width {
                return Err(Ssimulacra2Error::InvalidConfiguration(
                    "planar stride must be at least width",
                ));
            }
            let needed = (height - 1)
                .checked_mul(strides[c])
                .and_then(|v| v.checked_add(width))
                .ok_or(Ssimulacra2Error::InvalidImageSize)?;
            if planes[c].len() < needed {
                return Err(Ssimulacra2Error::InvalidConfiguration(
                    "planar buffer shorter than (height - 1) * stride + width",
                ));
            }
        }
        Ok(Self {
            planes,
            width,
            height,
            strides,
        })
    }

    #[inline]
    pub(crate) fn row(&self, c: usize, y: usize) -> &'a [f32] {
        let start = y * self.strides[c];
        &self.planes[c][start..start + self.width]
    }
}

impl<'a> From<LinearPlanes<'a>> for StridedLinearPlanes<'a> {
    #[inline]
    fn from(p: LinearPlanes<'a>) -> Self {
        Self {
            planes: p.planes,
            width: p.width,
            height: p.height,
            strides: [p.stride; 3],
        }
    }
}

/// Reusable scratch buffers for zero-allocation steady-state full-frame
/// comparisons (both score-only and spatial error map).
#[derive(Default, Debug)]
pub(crate) struct CompareScratch {
    lin_cur: [Vec<f32>; 3],
    lin_next: [Vec<f32>; 3],
    xyb: [Vec<f32>; 3],
    h_mu: Vec<f32>,
    h_s22: Vec<f32>,
    h_s12: Vec<f32>,
    pad: Vec<f32>,
    row_mu2: Vec<f32>,
    row_s22: Vec<f32>,
    row_s12: Vec<f32>,
    tmp_sq: Vec<f32>,
    tmp_cr: Vec<f32>,
    zeros: Vec<f32>,
    // Lazily allocated only when a spatial map is requested.
    map_ssim: Vec<f32>,
    map_art: Vec<f32>,
    map_det: Vec<f32>,
    scale_acc: Vec<f32>,
    pub(crate) full_map: Vec<f32>,
}

impl CompareScratch {
    #[cfg(feature = "zenpsy")]
    pub(crate) fn release(&mut self) {
        *self = Self::default();
    }
}

#[inline]
fn accumulate_scale_map(scale_acc: &mut [f32], map: &[f32], w1: f64, w4: f64) {
    for (dst, &m) in scale_acc.iter_mut().zip(map.iter()) {
        let v = f64::from(m);
        *dst += (w1 * v + w4 * to_4th(v)) as f32;
    }
}

fn ensure_buf(buf: &mut Vec<f32>, len: usize) -> Result<(), Ssimulacra2Error> {
    if buf.len() < len {
        buf.try_reserve(len - buf.len())
            .map_err(|_| Ssimulacra2Error::AllocationFailed)?;
        buf.resize(len, 0.0);
    }
    Ok(())
}

#[inline]
fn weight_base(channel: usize, scale: usize, n_scales: usize) -> usize {
    (channel * n_scales + scale) * 6
}

#[inline]
fn active_maps(channel: usize, scale: usize, n_scales: usize) -> [bool; 3] {
    let base = weight_base(channel, scale, n_scales);
    [
        WEIGHT[base] != 0.0 || WEIGHT[base + 3] != 0.0,
        WEIGHT[base + 1] != 0.0 || WEIGHT[base + 4] != 0.0,
        WEIGHT[base + 2] != 0.0 || WEIGHT[base + 5] != 0.0,
    ]
}

#[inline]
fn moment_planes(active: [bool; 3]) -> usize {
    if active[0] {
        3
    } else if active[1] || active[2] {
        1
    } else {
        0
    }
}

/// Convert the canonical weighted pooled sum into the SSIMULACRA2 score.
#[inline]
#[must_use]
pub fn score_from_weighted_sum(s: f64) -> f64 {
    let u = s * 0.956_238_261_683_484_4;
    let g = 2.326_765_642_916_932 * u - 0.020_884_521_182_843_837 * u * u
        + 6.248_496_625_763_138e-05 * u * u * u;
    if g > 0.0 {
        100.0 - 10.0 * g.powf(0.627_633_646_783_138_7)
    } else {
        100.0
    }
}

/// Analytical derivative `d(100 - score) / d(weighted_sum)` at `s`.
#[inline]
#[must_use]
pub fn deficit_slope_from_weighted_sum(s: f64) -> f64 {
    let u = s * 0.956_238_261_683_484_4;
    let g = 2.326_765_642_916_932 * u - 0.020_884_521_182_843_837 * u * u
        + 6.248_496_625_763_138e-05 * u * u * u;
    if g <= 0.0 {
        return 0.0;
    }
    let dg = (2.326_765_642_916_932 - 2.0 * 0.020_884_521_182_843_837 * u
        + 3.0 * 6.248_496_625_763_138e-05 * u * u)
        * 0.956_238_261_683_484_4;
    10.0 * 0.627_633_646_783_138_7 * g.powf(0.627_633_646_783_138_7 - 1.0) * dg
}

#[inline(always)]
fn to_4th(x: f64) -> f64 {
    let x2 = x * x;
    x2 * x2
}

// =============================================================================
// Safe cross-arch SIMD kernels (archmage + magetypes, #![forbid(unsafe_code)])
// =============================================================================

macro_rules! cube_root_and_add_x8 {
    ($token:ident, $x:expr, $add:expr) => {{
        let k_exp_bias = i32x8::splat_t($token, 0x5480_0000_i32);
        let k_exp_mul = i32x8::splat_t($token, 0x002a_aaaa_i32);
        let k1_3 = f32x8::splat_t($token, 1.0 / 3.0);
        let k4_3 = f32x8::splat_t($token, 4.0 / 3.0);

        let xa = $x;
        let xa_3 = k1_3 * xa;
        let m1 = xa.bitcast_to_i32();
        let zero_i = i32x8::zero_t($token);
        let is_zero = m1.simd_eq(zero_i);
        let shifted = m1.shr_arithmetic_const::<23>();
        let m2_nz = k_exp_bias - (shifted * k_exp_mul);
        let m2 = i32x8::blend(is_zero, zero_i, m2_nz);
        let mut r = m2.bitcast_to_f32();

        let r2 = r * r;
        r = (-xa_3).mul_add_portable(r2 * r2, k4_3 * r);
        let r2 = r * r;
        r = (-xa_3).mul_add_portable(r2 * r2, k4_3 * r);
        let r2 = r * r;
        r = (-xa_3).mul_add_portable(r2 * r2, k4_3 * r);

        let r2 = r * r;
        r = k1_3.mul_add_portable((-xa).mul_add_portable(r2 * r2, r), r);
        let r2 = r * r;
        r2.mul_add_portable($x, $add)
    }};
}

#[magetypes(v3, neon, wasm128, scalar)]
fn linear_to_xyb_row_inner(
    token: Token,
    r: &[f32],
    g: &[f32],
    b: &[f32],
    x_out: &mut [f32],
    y_out: &mut [f32],
    b_out: &mut [f32],
) {
    type f32x8 = magetypes::simd::generic::f32x8<Token>;
    type i32x8 = magetypes::simd::generic::i32x8<Token>;
    let n = r.len();
    let full = n & !7;

    let m00 = f32x8::splat_t(token, M00);
    let m01 = f32x8::splat_t(token, M01);
    let m02 = f32x8::splat_t(token, M02);
    let m10 = f32x8::splat_t(token, M10);
    let m11 = f32x8::splat_t(token, M11);
    let m12 = f32x8::splat_t(token, M12);
    let m20 = f32x8::splat_t(token, M20);
    let m21 = f32x8::splat_t(token, M21);
    let m22 = f32x8::splat_t(token, M22);
    let bias = f32x8::splat_t(token, BIAS);
    let zero = f32x8::zero_t(token);
    let half = f32x8::splat_t(token, 0.5);
    let add_bias = f32x8::splat_t(token, NEG_CBRT_BIAS);
    let c055 = f32x8::splat_t(token, 0.55);
    let c14 = f32x8::splat_t(token, 14.0);
    let c042 = f32x8::splat_t(token, 0.42);
    let c001 = f32x8::splat_t(token, 0.01);

    let mut i = 0;
    while i < full {
        let rv = f32x8::from_slice_t(token, &r[i..i + 8]);
        let gv = f32x8::from_slice_t(token, &g[i..i + 8]);
        let bv = f32x8::from_slice_t(token, &b[i..i + 8]);

        let mx0 =
            m00.mul_add_portable(rv, m01.mul_add_portable(gv, m02.mul_add_portable(bv, bias)));
        let mx1 =
            m10.mul_add_portable(rv, m11.mul_add_portable(gv, m12.mul_add_portable(bv, bias)));
        let mx2 =
            m20.mul_add_portable(rv, m21.mul_add_portable(gv, m22.mul_add_portable(bv, bias)));

        let m0 = cube_root_and_add_x8!(token, mx0.max(zero), add_bias);
        let m1 = cube_root_and_add_x8!(token, mx1.max(zero), add_bias);
        let m2 = cube_root_and_add_x8!(token, mx2.max(zero), add_bias);

        let x = half * (m0 - m1);
        let y = half * (m0 + m1);
        x_out[i..i + 8].copy_from_slice(&(x * c14 + c042).to_array());
        y_out[i..i + 8].copy_from_slice(&(y + c001).to_array());
        b_out[i..i + 8].copy_from_slice(&((m2 - y) + c055).to_array());
        i += 8;
    }
    while i < n {
        let px = linear_rgb_to_xyb_pixel([r[i], g[i], b[i]]);
        x_out[i] = px[0];
        y_out[i] = px[1];
        b_out[i] = px[2];
        i += 1;
    }
}

#[inline]
fn linear_to_xyb_row(
    r: &[f32],
    g: &[f32],
    b: &[f32],
    x_out: &mut [f32],
    y_out: &mut [f32],
    b_out: &mut [f32],
) {
    incant!(
        linear_to_xyb_row_inner(r, g, b, x_out, y_out, b_out),
        [v3, neon, wasm128, scalar]
    );
}

/// Symmetric 9-tap horizontal blur over `padded[0..out.len() + 8]` -> `out[0..out.len()]`.
#[magetypes(v3, neon, wasm128, scalar)]
fn blur9_h_padded_inner(token: Token, padded: &[f32], out: &mut [f32]) {
    type f32x8 = magetypes::simd::generic::f32x8<Token>;
    let n = out.len();
    debug_assert!(padded.len() >= n + 2 * RADIUS);

    let k4 = f32x8::splat_t(token, KERNEL_9[0]);
    let k3 = f32x8::splat_t(token, KERNEL_9[1]);
    let k2 = f32x8::splat_t(token, KERNEL_9[2]);
    let k1 = f32x8::splat_t(token, KERNEL_9[3]);
    let k0 = f32x8::splat_t(token, KERNEL_9[4]);

    let full = n & !7;
    let mut i = 0;
    while i < full {
        let v_m4 = f32x8::from_slice_t(token, &padded[i..i + 8]);
        let v_m3 = f32x8::from_slice_t(token, &padded[i + 1..i + 9]);
        let v_m2 = f32x8::from_slice_t(token, &padded[i + 2..i + 10]);
        let v_m1 = f32x8::from_slice_t(token, &padded[i + 3..i + 11]);
        let v_0 = f32x8::from_slice_t(token, &padded[i + 4..i + 12]);
        let v_p1 = f32x8::from_slice_t(token, &padded[i + 5..i + 13]);
        let v_p2 = f32x8::from_slice_t(token, &padded[i + 6..i + 14]);
        let v_p3 = f32x8::from_slice_t(token, &padded[i + 7..i + 15]);
        let v_p4 = f32x8::from_slice_t(token, &padded[i + 8..i + 16]);

        let acc = k0 * v_0;
        let acc = k1.mul_add_portable(v_m1 + v_p1, acc);
        let acc = k2.mul_add_portable(v_m2 + v_p2, acc);
        let acc = k3.mul_add_portable(v_m3 + v_p3, acc);
        let acc = k4.mul_add_portable(v_m4 + v_p4, acc);
        out[i..i + 8].copy_from_slice(&acc.to_array());
        i += 8;
    }
    let sk4 = KERNEL_9[0];
    let sk3 = KERNEL_9[1];
    let sk2 = KERNEL_9[2];
    let sk1 = KERNEL_9[3];
    let sk0 = KERNEL_9[4];
    while i < n {
        let acc = sk0 * padded[i + 4];
        let acc = sk1.mul_add(padded[i + 3] + padded[i + 5], acc);
        let acc = sk2.mul_add(padded[i + 2] + padded[i + 6], acc);
        let acc = sk3.mul_add(padded[i + 1] + padded[i + 7], acc);
        out[i] = sk4.mul_add(padded[i] + padded[i + 8], acc);
        i += 1;
    }
}

#[inline]
fn blur9_h_padded(padded: &[f32], out: &mut [f32]) {
    incant!(
        blur9_h_padded_inner(padded, out),
        [v3, neon, wasm128, scalar]
    );
}

#[magetypes(v3, neon, wasm128, scalar)]
fn mul_moments_inner(
    token: Token,
    test: &[f32],
    ref_xyb: &[f32],
    s22: &mut [f32],
    s12: &mut [f32],
) {
    type f32x8 = magetypes::simd::generic::f32x8<Token>;
    let n = test.len();
    let full = n & !7;
    let mut i = 0;
    while i < full {
        let t = f32x8::from_slice_t(token, &test[i..i + 8]);
        let r = f32x8::from_slice_t(token, &ref_xyb[i..i + 8]);
        s22[i..i + 8].copy_from_slice(&(t * t).to_array());
        s12[i..i + 8].copy_from_slice(&(t * r).to_array());
        i += 8;
    }
    while i < n {
        let t = test[i];
        s22[i] = t * t;
        s12[i] = t * ref_xyb[i];
        i += 1;
    }
}

#[inline]
fn mul_moments(test: &[f32], ref_xyb: &[f32], s22: &mut [f32], s12: &mut [f32]) {
    incant!(
        mul_moments_inner(test, ref_xyb, s22, s12),
        [v3, neon, wasm128, scalar]
    );
}

#[magetypes(v3, neon, wasm128, scalar)]
fn blur9_v_1_inner(token: Token, rows: [&[f32]; TAPS], out: &mut [f32]) {
    type f32x8 = magetypes::simd::generic::f32x8<Token>;
    let n = out.len();
    let k4 = f32x8::splat_t(token, KERNEL_9[0]);
    let k3 = f32x8::splat_t(token, KERNEL_9[1]);
    let k2 = f32x8::splat_t(token, KERNEL_9[2]);
    let k1 = f32x8::splat_t(token, KERNEL_9[3]);
    let k0 = f32x8::splat_t(token, KERNEL_9[4]);

    let [r0, r1, r2, r3, r4, r5, r6, r7, r8] = rows;
    let full = n & !7;
    let mut i = 0;
    while i < full {
        let a0 = f32x8::from_slice_t(token, &r4[i..i + 8]);
        let a1 =
            f32x8::from_slice_t(token, &r3[i..i + 8]) + f32x8::from_slice_t(token, &r5[i..i + 8]);
        let a2 =
            f32x8::from_slice_t(token, &r2[i..i + 8]) + f32x8::from_slice_t(token, &r6[i..i + 8]);
        let a3 =
            f32x8::from_slice_t(token, &r1[i..i + 8]) + f32x8::from_slice_t(token, &r7[i..i + 8]);
        let a4 =
            f32x8::from_slice_t(token, &r0[i..i + 8]) + f32x8::from_slice_t(token, &r8[i..i + 8]);
        let acc = k0 * a0;
        let acc = k1.mul_add_portable(a1, acc);
        let acc = k2.mul_add_portable(a2, acc);
        let acc = k3.mul_add_portable(a3, acc);
        let acc = k4.mul_add_portable(a4, acc);
        out[i..i + 8].copy_from_slice(&acc.to_array());
        i += 8;
    }
    let sk4 = KERNEL_9[0];
    let sk3 = KERNEL_9[1];
    let sk2 = KERNEL_9[2];
    let sk1 = KERNEL_9[3];
    let sk0 = KERNEL_9[4];
    while i < n {
        let acc = sk0 * r4[i];
        let acc = sk1.mul_add(r3[i] + r5[i], acc);
        let acc = sk2.mul_add(r2[i] + r6[i], acc);
        let acc = sk3.mul_add(r1[i] + r7[i], acc);
        out[i] = sk4.mul_add(r0[i] + r8[i], acc);
        i += 1;
    }
}

#[inline]
fn blur9_v_1(rows: [&[f32]; TAPS], out: &mut [f32]) {
    incant!(blur9_v_1_inner(rows, out), [v3, neon, wasm128, scalar]);
}

#[magetypes(v3, neon, wasm128, scalar)]
fn blur9_v_3_inner(
    token: Token,
    r_m: [&[f32]; TAPS],
    r_s2: [&[f32]; TAPS],
    r_s12: [&[f32]; TAPS],
    out_m: &mut [f32],
    out_s2: &mut [f32],
    out_s12: &mut [f32],
) {
    type f32x8 = magetypes::simd::generic::f32x8<Token>;
    let n = out_m.len();
    let full = n & !7;
    let k4 = f32x8::splat_t(token, KERNEL_9[0]);
    let k3 = f32x8::splat_t(token, KERNEL_9[1]);
    let k2 = f32x8::splat_t(token, KERNEL_9[2]);
    let k1 = f32x8::splat_t(token, KERNEL_9[3]);
    let k0 = f32x8::splat_t(token, KERNEL_9[4]);

    let mut i = 0;
    while i < full {
        // Plane 0: mu2
        let a0 = f32x8::from_slice_t(token, &r_m[4][i..i + 8]);
        let a1 = f32x8::from_slice_t(token, &r_m[3][i..i + 8])
            + f32x8::from_slice_t(token, &r_m[5][i..i + 8]);
        let a2 = f32x8::from_slice_t(token, &r_m[2][i..i + 8])
            + f32x8::from_slice_t(token, &r_m[6][i..i + 8]);
        let a3 = f32x8::from_slice_t(token, &r_m[1][i..i + 8])
            + f32x8::from_slice_t(token, &r_m[7][i..i + 8]);
        let a4 = f32x8::from_slice_t(token, &r_m[0][i..i + 8])
            + f32x8::from_slice_t(token, &r_m[8][i..i + 8]);
        let acc = k4.mul_add_portable(
            a4,
            k3.mul_add_portable(
                a3,
                k2.mul_add_portable(a2, k1.mul_add_portable(a1, k0 * a0)),
            ),
        );
        out_m[i..i + 8].copy_from_slice(&acc.to_array());

        // Plane 1: s22
        let b0 = f32x8::from_slice_t(token, &r_s2[4][i..i + 8]);
        let b1 = f32x8::from_slice_t(token, &r_s2[3][i..i + 8])
            + f32x8::from_slice_t(token, &r_s2[5][i..i + 8]);
        let b2 = f32x8::from_slice_t(token, &r_s2[2][i..i + 8])
            + f32x8::from_slice_t(token, &r_s2[6][i..i + 8]);
        let b3 = f32x8::from_slice_t(token, &r_s2[1][i..i + 8])
            + f32x8::from_slice_t(token, &r_s2[7][i..i + 8]);
        let b4 = f32x8::from_slice_t(token, &r_s2[0][i..i + 8])
            + f32x8::from_slice_t(token, &r_s2[8][i..i + 8]);
        let acc = k4.mul_add_portable(
            b4,
            k3.mul_add_portable(
                b3,
                k2.mul_add_portable(b2, k1.mul_add_portable(b1, k0 * b0)),
            ),
        );
        out_s2[i..i + 8].copy_from_slice(&acc.to_array());

        // Plane 2: s12
        let c0 = f32x8::from_slice_t(token, &r_s12[4][i..i + 8]);
        let c1 = f32x8::from_slice_t(token, &r_s12[3][i..i + 8])
            + f32x8::from_slice_t(token, &r_s12[5][i..i + 8]);
        let c2 = f32x8::from_slice_t(token, &r_s12[2][i..i + 8])
            + f32x8::from_slice_t(token, &r_s12[6][i..i + 8]);
        let c3 = f32x8::from_slice_t(token, &r_s12[1][i..i + 8])
            + f32x8::from_slice_t(token, &r_s12[7][i..i + 8]);
        let c4 = f32x8::from_slice_t(token, &r_s12[0][i..i + 8])
            + f32x8::from_slice_t(token, &r_s12[8][i..i + 8]);
        let acc = k4.mul_add_portable(
            c4,
            k3.mul_add_portable(
                c3,
                k2.mul_add_portable(c2, k1.mul_add_portable(c1, k0 * c0)),
            ),
        );
        out_s12[i..i + 8].copy_from_slice(&acc.to_array());

        i += 8;
    }
    let sk4 = KERNEL_9[0];
    let sk3 = KERNEL_9[1];
    let sk2 = KERNEL_9[2];
    let sk1 = KERNEL_9[3];
    let sk0 = KERNEL_9[4];
    while i < n {
        out_m[i] = sk4.mul_add(
            r_m[0][i] + r_m[8][i],
            sk3.mul_add(
                r_m[1][i] + r_m[7][i],
                sk2.mul_add(
                    r_m[2][i] + r_m[6][i],
                    sk1.mul_add(r_m[3][i] + r_m[5][i], sk0 * r_m[4][i]),
                ),
            ),
        );
        out_s2[i] = sk4.mul_add(
            r_s2[0][i] + r_s2[8][i],
            sk3.mul_add(
                r_s2[1][i] + r_s2[7][i],
                sk2.mul_add(
                    r_s2[2][i] + r_s2[6][i],
                    sk1.mul_add(r_s2[3][i] + r_s2[5][i], sk0 * r_s2[4][i]),
                ),
            ),
        );
        out_s12[i] = sk4.mul_add(
            r_s12[0][i] + r_s12[8][i],
            sk3.mul_add(
                r_s12[1][i] + r_s12[7][i],
                sk2.mul_add(
                    r_s12[2][i] + r_s12[6][i],
                    sk1.mul_add(r_s12[3][i] + r_s12[5][i], sk0 * r_s12[4][i]),
                ),
            ),
        );
        i += 1;
    }
}

#[inline]
fn blur9_v_3(
    r_m: [&[f32]; TAPS],
    r_s2: [&[f32]; TAPS],
    r_s12: [&[f32]; TAPS],
    out_m: &mut [f32],
    out_s2: &mut [f32],
    out_s12: &mut [f32],
) {
    incant!(
        blur9_v_3_inner(r_m, r_s2, r_s12, out_m, out_s2, out_s12),
        [v3, neon, wasm128, scalar]
    );
}

/// Fused SSIM + EdgeDiff delta against incumbent f32 maps: SIMD `f32x8`
/// divisions + exact `f64` L1/L4 accumulation (zero cancellation drift across
/// repeated incremental edits).
#[magetypes(v3, neon, wasm128, scalar)]
#[allow(clippy::too_many_arguments)]
fn eval_maps_row_inner(
    token: Token,
    active: [bool; 3],
    xyb1: &[f32],
    mu1: &[f32],
    s11: &[f32],
    xyb2: &[f32],
    mu2: &[f32],
    s22: &[f32],
    s12: &[f32],
    old_ssim: &[f32],
    old_art: &[f32],
    old_det: &[f32],
) -> [(f64, f64); 3] {
    type f32x8 = magetypes::simd::generic::f32x8<Token>;
    let n = xyb2.len();
    let full = n & !7;
    let mut deltas = [(0.0f64, 0.0f64); 3];
    let one = f32x8::splat_t(token, 1.0);
    let zero = f32x8::zero_t(token);

    if active[0] {
        let c2 = f32x8::splat_t(token, K_C2);
        let two = f32x8::splat_t(token, 2.0);
        let mut d1 = 0.0f64;
        let mut d4 = 0.0f64;
        let mut i = 0;
        while i < full {
            let m1 = f32x8::from_slice_t(token, &mu1[i..i + 8]);
            let m2 = f32x8::from_slice_t(token, &mu2[i..i + 8]);
            let v11 = f32x8::from_slice_t(token, &s11[i..i + 8]);
            let v22 = f32x8::from_slice_t(token, &s22[i..i + 8]);
            let v12 = f32x8::from_slice_t(token, &s12[i..i + 8]);
            let dm = m1 - m2;
            let num_m = (-dm).mul_add_portable(dm, one);
            let num_s = two.mul_add_portable(v12 - m1 * m2, c2);
            let den_s = v11 + (v22 - m2 * m2) + c2;
            let nv = (one - num_m * num_s / den_s).max(zero).to_array();
            let ov = &old_ssim[i..i + 8];
            for j in 0..8 {
                let a = f64::from(nv[j]);
                let b = f64::from(ov[j]);
                d1 += a - b;
                d4 += to_4th(a) - to_4th(b);
            }
            i += 8;
        }
        while i < n {
            let m1 = mu1[i];
            let m2 = mu2[i];
            let dm = m1 - m2;
            let num_m = (-dm).mul_add(dm, 1.0);
            let num_s = 2.0 * (s12[i] - m1 * m2) + K_C2;
            let den_s = s11[i] + (s22[i] - m2 * m2) + K_C2;
            let a = f64::from((1.0f32 - num_m * num_s / den_s).max(0.0));
            let b = f64::from(old_ssim[i]);
            d1 += a - b;
            d4 += to_4th(a) - to_4th(b);
            i += 1;
        }
        deltas[0] = (d1, d4);
    }

    if active[1] || active[2] {
        let mut a1 = 0.0f64;
        let mut a4 = 0.0f64;
        let mut l1 = 0.0f64;
        let mut l4 = 0.0f64;
        let mut i = 0;
        while i < full {
            let e2 = (f32x8::from_slice_t(token, &xyb2[i..i + 8])
                - f32x8::from_slice_t(token, &mu2[i..i + 8]))
            .abs();
            let e1 = (f32x8::from_slice_t(token, &xyb1[i..i + 8])
                - f32x8::from_slice_t(token, &mu1[i..i + 8]))
            .abs();
            let d = (one + e2) / (one + e1) - one;
            if active[1] {
                let nv = d.max(zero).to_array();
                let ov = &old_art[i..i + 8];
                for j in 0..8 {
                    let a = f64::from(nv[j]);
                    let b = f64::from(ov[j]);
                    a1 += a - b;
                    a4 += to_4th(a) - to_4th(b);
                }
            }
            if active[2] {
                let nv = (-d).max(zero).to_array();
                let ov = &old_det[i..i + 8];
                for j in 0..8 {
                    let a = f64::from(nv[j]);
                    let b = f64::from(ov[j]);
                    l1 += a - b;
                    l4 += to_4th(a) - to_4th(b);
                }
            }
            i += 8;
        }
        while i < n {
            let d =
                (1.0f32 + (xyb2[i] - mu2[i]).abs()) / (1.0f32 + (xyb1[i] - mu1[i]).abs()) - 1.0f32;
            if active[1] {
                let a = f64::from(d.max(0.0));
                let b = f64::from(old_art[i]);
                a1 += a - b;
                a4 += to_4th(a) - to_4th(b);
            }
            if active[2] {
                let a = f64::from((-d).max(0.0));
                let b = f64::from(old_det[i]);
                l1 += a - b;
                l4 += to_4th(a) - to_4th(b);
            }
            i += 1;
        }
        deltas[1] = (a1, a4);
        deltas[2] = (l1, l4);
    }

    deltas
}

#[allow(clippy::too_many_arguments)]
#[inline]
fn eval_maps_row(
    active: [bool; 3],
    xyb1: &[f32],
    mu1: &[f32],
    s11: &[f32],
    xyb2: &[f32],
    mu2: &[f32],
    s22: &[f32],
    s12: &[f32],
    old_ssim: &[f32],
    old_art: &[f32],
    old_det: &[f32],
) -> [(f64, f64); 3] {
    incant!(
        eval_maps_row_inner(
            active, xyb1, mu1, s11, xyb2, mu2, s22, s12, old_ssim, old_art, old_det
        ),
        [v3, neon, wasm128, scalar]
    )
}

#[magetypes(v3, neon, wasm128, scalar)]
#[allow(clippy::too_many_arguments)]
fn update_maps_row_inner(
    token: Token,
    active: [bool; 3],
    subtract_old: bool,
    xyb1: &[f32],
    mu1: &[f32],
    s11: &[f32],
    xyb2: &[f32],
    mu2: &[f32],
    s22: &[f32],
    s12: &[f32],
    map_ssim: &mut [f32],
    map_art: &mut [f32],
    map_det: &mut [f32],
) -> [(f64, f64); 3] {
    type f32x8 = magetypes::simd::generic::f32x8<Token>;
    let n = xyb2.len();
    let full = n & !7;
    let mut deltas = [(0.0f64, 0.0f64); 3];
    let one = f32x8::splat_t(token, 1.0);
    let zero = f32x8::zero_t(token);

    if active[0] {
        let c2 = f32x8::splat_t(token, K_C2);
        let two = f32x8::splat_t(token, 2.0);
        let mut d1 = 0.0f64;
        let mut d4 = 0.0f64;
        let mut i = 0;
        while i < full {
            let m1 = f32x8::from_slice_t(token, &mu1[i..i + 8]);
            let m2 = f32x8::from_slice_t(token, &mu2[i..i + 8]);
            let v11 = f32x8::from_slice_t(token, &s11[i..i + 8]);
            let v22 = f32x8::from_slice_t(token, &s22[i..i + 8]);
            let v12 = f32x8::from_slice_t(token, &s12[i..i + 8]);
            let dm = m1 - m2;
            let num_m = (-dm).mul_add_portable(dm, one);
            let num_s = two.mul_add_portable(v12 - m1 * m2, c2);
            let den_s = v11 + (v22 - m2 * m2) + c2;
            let nv = (one - num_m * num_s / den_s).max(zero).to_array();
            let dst = &mut map_ssim[i..i + 8];
            if subtract_old {
                for j in 0..8 {
                    let a = f64::from(nv[j]);
                    let b = f64::from(dst[j]);
                    d1 += a - b;
                    d4 += to_4th(a) - to_4th(b);
                    dst[j] = nv[j];
                }
            } else {
                for j in 0..8 {
                    let a = f64::from(nv[j]);
                    d1 += a;
                    d4 += to_4th(a);
                    dst[j] = nv[j];
                }
            }
            i += 8;
        }
        while i < n {
            let m1 = mu1[i];
            let m2 = mu2[i];
            let dm = m1 - m2;
            let num_m = (-dm).mul_add(dm, 1.0);
            let num_s = 2.0 * (s12[i] - m1 * m2) + K_C2;
            let den_s = s11[i] + (s22[i] - m2 * m2) + K_C2;
            let nv_f32 = (1.0f32 - num_m * num_s / den_s).max(0.0);
            let a = f64::from(nv_f32);
            if subtract_old {
                let b = f64::from(map_ssim[i]);
                d1 += a - b;
                d4 += to_4th(a) - to_4th(b);
            } else {
                d1 += a;
                d4 += to_4th(a);
            }
            map_ssim[i] = nv_f32;
            i += 1;
        }
        deltas[0] = (d1, d4);
    }

    if active[1] || active[2] {
        let mut a1 = 0.0f64;
        let mut a4 = 0.0f64;
        let mut l1 = 0.0f64;
        let mut l4 = 0.0f64;
        let mut i = 0;
        while i < full {
            let e2 = (f32x8::from_slice_t(token, &xyb2[i..i + 8])
                - f32x8::from_slice_t(token, &mu2[i..i + 8]))
            .abs();
            let e1 = (f32x8::from_slice_t(token, &xyb1[i..i + 8])
                - f32x8::from_slice_t(token, &mu1[i..i + 8]))
            .abs();
            let d = (one + e2) / (one + e1) - one;
            if active[1] {
                let nv = d.max(zero).to_array();
                let dst = &mut map_art[i..i + 8];
                if subtract_old {
                    for j in 0..8 {
                        let a = f64::from(nv[j]);
                        let b = f64::from(dst[j]);
                        a1 += a - b;
                        a4 += to_4th(a) - to_4th(b);
                        dst[j] = nv[j];
                    }
                } else {
                    for j in 0..8 {
                        let a = f64::from(nv[j]);
                        a1 += a;
                        a4 += to_4th(a);
                        dst[j] = nv[j];
                    }
                }
            }
            if active[2] {
                let nv = (-d).max(zero).to_array();
                let dst = &mut map_det[i..i + 8];
                if subtract_old {
                    for j in 0..8 {
                        let a = f64::from(nv[j]);
                        let b = f64::from(dst[j]);
                        l1 += a - b;
                        l4 += to_4th(a) - to_4th(b);
                        dst[j] = nv[j];
                    }
                } else {
                    for j in 0..8 {
                        let a = f64::from(nv[j]);
                        l1 += a;
                        l4 += to_4th(a);
                        dst[j] = nv[j];
                    }
                }
            }
            i += 8;
        }
        while i < n {
            let d =
                (1.0f32 + (xyb2[i] - mu2[i]).abs()) / (1.0f32 + (xyb1[i] - mu1[i]).abs()) - 1.0f32;
            if active[1] {
                let nv_f32 = d.max(0.0);
                let a = f64::from(nv_f32);
                if subtract_old {
                    let b = f64::from(map_art[i]);
                    a1 += a - b;
                    a4 += to_4th(a) - to_4th(b);
                } else {
                    a1 += a;
                    a4 += to_4th(a);
                }
                map_art[i] = nv_f32;
            }
            if active[2] {
                let nv_f32 = (-d).max(0.0);
                let a = f64::from(nv_f32);
                if subtract_old {
                    let b = f64::from(map_det[i]);
                    l1 += a - b;
                    l4 += to_4th(a) - to_4th(b);
                } else {
                    l1 += a;
                    l4 += to_4th(a);
                }
                map_det[i] = nv_f32;
            }
            i += 1;
        }
        deltas[1] = (a1, a4);
        deltas[2] = (l1, l4);
    }

    deltas
}

#[allow(clippy::too_many_arguments)]
#[inline]
fn update_maps_row(
    active: [bool; 3],
    subtract_old: bool,
    xyb1: &[f32],
    mu1: &[f32],
    s11: &[f32],
    xyb2: &[f32],
    mu2: &[f32],
    s22: &[f32],
    s12: &[f32],
    map_ssim: &mut [f32],
    map_art: &mut [f32],
    map_det: &mut [f32],
) -> [(f64, f64); 3] {
    incant!(
        update_maps_row_inner(
            active,
            subtract_old,
            xyb1,
            mu1,
            s11,
            xyb2,
            mu2,
            s22,
            s12,
            map_ssim,
            map_art,
            map_det
        ),
        [v3, neon, wasm128, scalar]
    )
}

fn blur9_full_plane(
    src: &[f32],
    w: usize,
    h: usize,
    h_buf: &mut [f32],
    pad: &mut Vec<f32>,
    out: &mut [f32],
) {
    pad.resize(w + 2 * RADIUS, 0.0);
    pad[..RADIUS].fill(0.0);
    pad[RADIUS + w..].fill(0.0);
    for y in 0..h {
        let row = &src[y * w..(y + 1) * w];
        pad[RADIUS..RADIUS + w].copy_from_slice(row);
        blur9_h_padded(pad, &mut h_buf[y * w..(y + 1) * w]);
    }
    let zeros = vec![0.0f32; w];
    for y in 0..h {
        let rows: [&[f32]; TAPS] = core::array::from_fn(|k| {
            let iy = y as isize + k as isize - RADIUS as isize;
            if iy < 0 || iy >= h as isize {
                zeros.as_slice()
            } else {
                let uy = iy as usize;
                &h_buf[uy * w..(uy + 1) * w]
            }
        });
        blur9_v_1(rows, &mut out[y * w..(y + 1) * w]);
    }
}

fn downsample_plane_full(src: &[f32], w: usize, h: usize, dst: &mut [f32]) {
    downsample_plane_strided(src, w, h, w, dst);
}

fn downsample_plane_strided(src: &[f32], w: usize, h: usize, stride: usize, dst: &mut [f32]) {
    let nw = w.div_ceil(2);
    let nh = h.div_ceil(2);
    for oy in 0..nh {
        let y0 = (2 * oy).min(h - 1) * stride;
        let y1 = (2 * oy + 1).min(h - 1) * stride;
        let out_row = &mut dst[oy * nw..(oy + 1) * nw];
        let pairs = w / 2;
        for ox in 0..pairs {
            let x0 = 2 * ox;
            out_row[ox] =
                (src[y0 + x0] + src[y0 + x0 + 1] + src[y1 + x0] + src[y1 + x0 + 1]) * 0.25;
        }
        if nw > pairs {
            let x0 = w - 1;
            out_row[pairs] = (src[y0 + x0] + src[y1 + x0]) * 0.5;
        }
    }
}

// =============================================================================
// Reference pyramid (shared via Arc across IncrementalState instances)
// =============================================================================

struct RefChannel {
    active: [bool; 3],
    xyb1: Vec<f32>,
    mu1: Vec<f32>,
    s11: Vec<f32>,
}

struct RefScale {
    w: usize,
    h: usize,
    channels: [RefChannel; 3],
}

struct RefData {
    width: usize,
    height: usize,
    scales: Vec<RefScale>,
}

/// Precomputed multi-scale SSIMULACRA2 reference for fast repeated full-frame
/// and region-incremental comparisons.
#[derive(Clone)]
pub struct IncrementalRef {
    inner: Arc<RefData>,
}

impl IncrementalRef {
    /// Precompute the 6-scale reference pyramid from planar linear-sRGB `[0, 1]`.
    pub fn new(reference: LinearPlanes<'_>) -> Result<Self, Ssimulacra2Error> {
        Self::new_strided(reference.into(), &enough::Unstoppable)
    }

    pub(crate) fn new_strided(
        reference: StridedLinearPlanes<'_>,
        stop: &dyn enough::Stop,
    ) -> Result<Self, Ssimulacra2Error> {
        let stop = stop.may_stop().then_some(stop);
        let width = reference.width;
        let height = reference.height;
        let npix0 = width
            .checked_mul(height)
            .ok_or(Ssimulacra2Error::ImageTooLarge { actual: usize::MAX })?;
        if npix0 > crate::MAX_IMAGE_PIXELS {
            return Err(Ssimulacra2Error::ImageTooLarge { actual: npix0 });
        }

        let mut dims = Vec::with_capacity(MAX_SCALES);
        let (mut w, mut h) = (width, height);
        let (mut gw, mut gh) = (width, height);
        for s in 0..MAX_SCALES {
            if s > 0 && (gw < 8 || gh < 8) {
                break;
            }
            dims.push((w, h));
            gw = w;
            gh = h;
            w = w.div_ceil(2);
            h = h.div_ceil(2);
        }
        let n_scales = dims.len();

        let mut lin: Option<[Vec<f32>; 3]> = None;
        let mut scales = Vec::with_capacity(n_scales);
        let mut h_buf = vec![0.0f32; npix0];
        let mut sq_buf = vec![0.0f32; npix0];
        let mut pad = Vec::with_capacity(width + 2 * RADIUS);

        for (s, &(sw, sh)) in dims.iter().enumerate() {
            stop.check().map_err(Ssimulacra2Error::Cancelled)?;
            let next_lin = if s + 1 < n_scales {
                let (nw, nh) = dims[s + 1];
                Some(core::array::from_fn(|c| {
                    let mut dst = vec![0.0f32; nw * nh];
                    if s == 0 {
                        downsample_plane_strided(
                            reference.planes[c],
                            sw,
                            sh,
                            reference.strides[c],
                            &mut dst,
                        );
                    } else {
                        downsample_plane_full(&lin.as_ref().unwrap()[c], sw, sh, &mut dst);
                    }
                    dst
                }))
            } else {
                None
            };

            let npix = sw * sh;
            let mut xyb: [Vec<f32>; 3] =
                [vec![0.0f32; npix], vec![0.0f32; npix], vec![0.0f32; npix]];
            for y in 0..sh {
                if y & 63 == 0 {
                    stop.check().map_err(Ssimulacra2Error::Cancelled)?;
                }
                let off = y * sw;
                let (x0, rest) = xyb.split_at_mut(1);
                let (y0, b0) = rest.split_at_mut(1);
                if s == 0 {
                    linear_to_xyb_row(
                        reference.row(0, y),
                        reference.row(1, y),
                        reference.row(2, y),
                        &mut x0[0][off..off + sw],
                        &mut y0[0][off..off + sw],
                        &mut b0[0][off..off + sw],
                    );
                } else {
                    let cur = lin.as_ref().unwrap();
                    linear_to_xyb_row(
                        &cur[0][off..off + sw],
                        &cur[1][off..off + sw],
                        &cur[2][off..off + sw],
                        &mut x0[0][off..off + sw],
                        &mut y0[0][off..off + sw],
                        &mut b0[0][off..off + sw],
                    );
                }
            }

            let mut channels: [Option<RefChannel>; 3] = [None, None, None];
            for c in 0..3 {
                stop.check().map_err(Ssimulacra2Error::Cancelled)?;
                let active = active_maps(c, s, n_scales);
                let mut need_xyb_mu = moment_planes(active) > 0;
                let mut need_s11 = active[0];
                for rn in (s + 1)..n_scales {
                    let ra = active_maps(c, s, rn);
                    if moment_planes(ra) > 0 {
                        need_xyb_mu = true;
                    }
                    if ra[0] {
                        need_s11 = true;
                    }
                }
                if !need_xyb_mu {
                    channels[c] = Some(RefChannel {
                        active,
                        xyb1: Vec::new(),
                        mu1: Vec::new(),
                        s11: Vec::new(),
                    });
                    continue;
                }
                let xyb1 = core::mem::take(&mut xyb[c]);
                let mut mu1 = vec![0.0f32; npix];
                blur9_full_plane(&xyb1, sw, sh, &mut h_buf[..npix], &mut pad, &mut mu1);
                let s11 = if need_s11 {
                    for i in 0..npix {
                        sq_buf[i] = xyb1[i] * xyb1[i];
                    }
                    let mut out = vec![0.0f32; npix];
                    blur9_full_plane(
                        &sq_buf[..npix],
                        sw,
                        sh,
                        &mut h_buf[..npix],
                        &mut pad,
                        &mut out,
                    );
                    for i in 0..npix {
                        out[i] -= mu1[i] * mu1[i];
                    }
                    out
                } else {
                    Vec::new()
                };
                channels[c] = Some(RefChannel {
                    active,
                    xyb1,
                    mu1,
                    s11,
                });
            }
            let [c0, c1, c2] = channels;
            let channels = [c0.unwrap(), c1.unwrap(), c2.unwrap()];

            scales.push(RefScale {
                w: sw,
                h: sh,
                channels,
            });
            lin = next_lin;
        }

        Ok(Self {
            inner: Arc::new(RefData {
                width,
                height,
                scales,
            }),
        })
    }

    #[inline]
    #[must_use]
    pub fn width(&self) -> usize {
        self.inner.width
    }

    #[inline]
    #[must_use]
    pub fn height(&self) -> usize {
        self.inner.height
    }

    /// Approximate heap bytes retained by the prepared reference pyramid.
    #[must_use]
    pub fn memory_bytes(&self) -> usize {
        self.inner
            .scales
            .iter()
            .map(|s| {
                s.channels
                    .iter()
                    .map(|c| (c.xyb1.capacity() + c.mu1.capacity() + c.s11.capacity()) * 4)
                    .sum::<usize>()
            })
            .sum()
    }

    /// One-shot full-frame comparison reusing this prepared reference.
    pub fn compare(&self, candidate: LinearPlanes<'_>) -> Result<f64, Ssimulacra2Error> {
        self.compare_weighted_sum(candidate)
            .map(score_from_weighted_sum)
    }

    pub(crate) fn compare_weighted_sum(
        &self,
        candidate: LinearPlanes<'_>,
    ) -> Result<f64, Ssimulacra2Error> {
        let mut scratch = CompareScratch::default();
        self.compare_strided_into(candidate.into(), &mut scratch, false, &enough::Unstoppable)
    }

    /// One-shot full-frame comparison returning both the SSIMULACRA2 score and
    /// a `width * height` per-pixel spatial error map whose sum equals the
    /// multi-scale pooled error (`weighted_sum`).
    pub fn compare_with_map(
        &self,
        candidate: LinearPlanes<'_>,
    ) -> Result<(f64, Vec<f32>), Ssimulacra2Error> {
        self.compare_weighted_sum_with_map(candidate)
            .map(|(weighted_sum, map)| (score_from_weighted_sum(weighted_sum), map))
    }

    pub(crate) fn compare_weighted_sum_with_map(
        &self,
        candidate: LinearPlanes<'_>,
    ) -> Result<(f64, Vec<f32>), Ssimulacra2Error> {
        let mut scratch = CompareScratch::default();
        let ws =
            self.compare_strided_into(candidate.into(), &mut scratch, true, &enough::Unstoppable)?;
        let npix0 = self.inner.width * self.inner.height;
        scratch.full_map.truncate(npix0);
        Ok((ws, scratch.full_map))
    }

    /// Full-frame comparison reusing `scratch` (zero steady-state allocations
    /// for both score-only and spatial map requests) and borrowing scale-0
    /// `candidate` directly with independent per-plane strides.
    ///
    /// When `want_map` is true, the `width * height` error map is written to
    /// `scratch.full_map[..width * height]`. When `want_map` is false, map
    /// buffers are never allocated or touched.
    pub(crate) fn validate_region(
        &self,
        (x, y, w, h): (usize, usize, usize, usize),
    ) -> Result<usize, Ssimulacra2Error> {
        if w < 8 || h < 8 {
            return Err(Ssimulacra2Error::InvalidImageSize);
        }
        let right = x
            .checked_add(w)
            .ok_or(Ssimulacra2Error::NonMatchingImageDimensions)?;
        let bottom = y
            .checked_add(h)
            .ok_or(Ssimulacra2Error::NonMatchingImageDimensions)?;
        if right > self.inner.width || bottom > self.inner.height {
            return Err(Ssimulacra2Error::NonMatchingImageDimensions);
        }
        let mut n_scales = 0usize;
        let (mut cur_w, mut cur_h) = (w, h);
        let (mut gw, mut gh) = (w, h);
        for s in 0..MAX_SCALES {
            if s > 0 && (gw < 8 || gh < 8) {
                break;
            }
            n_scales += 1;
            gw = cur_w;
            gh = cur_h;
            cur_w = cur_w.div_ceil(2);
            cur_h = cur_h.div_ceil(2);
        }
        n_scales = n_scales.min(self.inner.scales.len());
        let align = 1usize << (n_scales - 1);
        if x % align != 0
            || y % align != 0
            || (right != self.inner.width && w % align != 0)
            || (bottom != self.inner.height && h % align != 0)
        {
            return Err(Ssimulacra2Error::InvalidPlanes(
                "region must align to its active pyramid scales (except parent edges)",
            ));
        }
        Ok(n_scales)
    }

    pub(crate) fn compare_strided_into(
        &self,
        candidate: StridedLinearPlanes<'_>,
        scratch: &mut CompareScratch,
        want_map: bool,
        stop: &dyn enough::Stop,
    ) -> Result<f64, Ssimulacra2Error> {
        self.compare_region_strided_into(
            (0, 0, self.inner.width, self.inner.height),
            candidate,
            scratch,
            want_map,
            stop,
        )
    }

    pub(crate) fn compare_region_strided_into(
        &self,
        rect: (usize, usize, usize, usize),
        candidate: StridedLinearPlanes<'_>,
        scratch: &mut CompareScratch,
        want_map: bool,
        stop: &dyn enough::Stop,
    ) -> Result<f64, Ssimulacra2Error> {
        if want_map {
            self.compare_region_strided_into_impl::<true>(rect, candidate, scratch, stop)
        } else {
            self.compare_region_strided_into_impl::<false>(rect, candidate, scratch, stop)
        }
    }

    fn compare_region_strided_into_impl<const WANT_MAP: bool>(
        &self,
        rect: (usize, usize, usize, usize),
        candidate: StridedLinearPlanes<'_>,
        scratch: &mut CompareScratch,
        stop: &dyn enough::Stop,
    ) -> Result<f64, Ssimulacra2Error> {
        let stop = stop.may_stop().then_some(stop);
        let n_scales = self.validate_region(rect)?;
        let (rx0, ry0, w0, h0) = rect;
        if candidate.width != w0 || candidate.height != h0 {
            return Err(Ssimulacra2Error::NonMatchingImageDimensions);
        }
        stop.check().map_err(Ssimulacra2Error::Cancelled)?;

        let mut dims = [(0usize, 0usize); MAX_SCALES];
        let (mut cur_w, mut cur_h) = (w0, h0);
        for d in &mut dims[..n_scales] {
            *d = (cur_w, cur_h);
            cur_w = cur_w.div_ceil(2);
            cur_h = cur_h.div_ceil(2);
        }
        let npix0 = w0 * h0;

        for c in 0..3 {
            ensure_buf(&mut scratch.xyb[c], npix0)?;
        }
        if n_scales > 1 {
            let npix1 = dims[1].0 * dims[1].1;
            for c in 0..3 {
                ensure_buf(&mut scratch.lin_next[c], npix1)?;
                if n_scales > 2 {
                    ensure_buf(&mut scratch.lin_cur[c], npix1)?;
                }
            }
        }
        ensure_buf(&mut scratch.h_mu, npix0)?;
        ensure_buf(&mut scratch.h_s22, npix0)?;
        ensure_buf(&mut scratch.h_s12, npix0)?;
        ensure_buf(&mut scratch.pad, w0 + 2 * RADIUS)?;
        ensure_buf(&mut scratch.row_mu2, w0)?;
        ensure_buf(&mut scratch.row_s22, w0)?;
        ensure_buf(&mut scratch.row_s12, w0)?;
        ensure_buf(&mut scratch.tmp_sq, w0)?;
        ensure_buf(&mut scratch.tmp_cr, w0)?;
        if scratch.zeros.len() < w0 {
            scratch
                .zeros
                .try_reserve(w0 - scratch.zeros.len())
                .map_err(|_| Ssimulacra2Error::AllocationFailed)?;
            scratch.zeros.resize(w0, 0.0);
        }

        if WANT_MAP {
            ensure_buf(&mut scratch.map_ssim, npix0)?;
            ensure_buf(&mut scratch.map_art, npix0)?;
            ensure_buf(&mut scratch.map_det, npix0)?;
            ensure_buf(&mut scratch.scale_acc, npix0)?;
            ensure_buf(&mut scratch.full_map, npix0)?;
        }

        let mut weighted_sum = 0.0f64;

        for (s, &(sw, sh)) in dims[..n_scales].iter().enumerate() {
            stop.check().map_err(Ssimulacra2Error::Cancelled)?;
            let rs = &self.inner.scales[s];
            let sx = rx0 >> s;
            let sy = ry0 >> s;
            let npix = sw * sh;

            if s + 1 < n_scales {
                let nnpix = dims[s + 1].0 * dims[s + 1].1;
                for c in 0..3 {
                    if s == 0 {
                        downsample_plane_strided(
                            candidate.planes[c],
                            sw,
                            sh,
                            candidate.strides[c],
                            &mut scratch.lin_next[c][..nnpix],
                        );
                    } else {
                        downsample_plane_full(
                            &scratch.lin_cur[c][..npix],
                            sw,
                            sh,
                            &mut scratch.lin_next[c][..nnpix],
                        );
                    }
                }
            }

            {
                let (x0, rest) = scratch.xyb.split_at_mut(1);
                let (y0, b0) = rest.split_at_mut(1);
                let x_out = &mut x0[0][..npix];
                let y_out = &mut y0[0][..npix];
                let b_out = &mut b0[0][..npix];
                if s == 0 {
                    for y in 0..sh {
                        if y & 63 == 0 {
                            stop.check().map_err(Ssimulacra2Error::Cancelled)?;
                        }
                        let off = y * sw;
                        linear_to_xyb_row(
                            candidate.row(0, y),
                            candidate.row(1, y),
                            candidate.row(2, y),
                            &mut x_out[off..off + sw],
                            &mut y_out[off..off + sw],
                            &mut b_out[off..off + sw],
                        );
                    }
                } else {
                    let r_in = &scratch.lin_cur[0][..npix];
                    let g_in = &scratch.lin_cur[1][..npix];
                    let b_in = &scratch.lin_cur[2][..npix];
                    for y in 0..sh {
                        if y & 63 == 0 {
                            stop.check().map_err(Ssimulacra2Error::Cancelled)?;
                        }
                        let off = y * sw;
                        linear_to_xyb_row(
                            &r_in[off..off + sw],
                            &g_in[off..off + sw],
                            &b_in[off..off + sw],
                            &mut x_out[off..off + sw],
                            &mut y_out[off..off + sw],
                            &mut b_out[off..off + sw],
                        );
                    }
                }
            }

            let inv_n = 1.0 / npix as f64;
            let pad_len = sw + 2 * RADIUS;
            let pad = &mut scratch.pad[..pad_len];
            pad[..RADIUS].fill(0.0);
            pad[RADIUS + sw..].fill(0.0);

            let h_mu = &mut scratch.h_mu[..npix];
            let h_s22 = &mut scratch.h_s22[..npix];
            let h_s12 = &mut scratch.h_s12[..npix];
            let row_mu2 = &mut scratch.row_mu2[..sw];
            let row_s22 = &mut scratch.row_s22[..sw];
            let row_s12 = &mut scratch.row_s12[..sw];
            let tmp_sq = &mut scratch.tmp_sq[..sw];
            let tmp_cr = &mut scratch.tmp_cr[..sw];
            let z = &scratch.zeros[..sw];
            let scale_acc = if WANT_MAP {
                let s_acc = &mut scratch.scale_acc[..npix];
                s_acc.fill(0.0);
                s_acc
            } else {
                &mut [][..]
            };
            let map_ssim = if WANT_MAP {
                &mut scratch.map_ssim[..npix]
            } else {
                &mut [][..]
            };
            let map_art = if WANT_MAP {
                &mut scratch.map_art[..npix]
            } else {
                &mut [][..]
            };
            let map_det = if WANT_MAP {
                &mut scratch.map_det[..npix]
            } else {
                &mut [][..]
            };

            for c in 0..3 {
                stop.check().map_err(Ssimulacra2Error::Cancelled)?;
                let rc = &rs.channels[c];
                let active = if n_scales == self.inner.scales.len() {
                    rc.active
                } else {
                    active_maps(c, s, n_scales)
                };
                let mp = moment_planes(active);
                if mp == 0 {
                    continue;
                }
                let xyb2 = &scratch.xyb[c][..npix];
                for y in 0..sh {
                    if y & 63 == 0 {
                        stop.check().map_err(Ssimulacra2Error::Cancelled)?;
                    }
                    let off = y * sw;
                    let ref_off = (sy + y) * rs.w + sx;
                    pad[RADIUS..RADIUS + sw].copy_from_slice(&xyb2[off..off + sw]);
                    blur9_h_padded(pad, &mut h_mu[off..off + sw]);
                    if mp == 3 {
                        mul_moments(
                            &xyb2[off..off + sw],
                            &rc.xyb1[ref_off..ref_off + sw],
                            tmp_sq,
                            tmp_cr,
                        );
                        pad[RADIUS..RADIUS + sw].copy_from_slice(tmp_sq);
                        blur9_h_padded(pad, &mut h_s22[off..off + sw]);
                        pad[RADIUS..RADIUS + sw].copy_from_slice(tmp_cr);
                        blur9_h_padded(pad, &mut h_s12[off..off + sw]);
                    }
                }
                let mut sums = [(0.0f64, 0.0f64); 3];
                let h_mu_ro: &[f32] = h_mu;
                let h_s22_ro: &[f32] = h_s22;
                let h_s12_ro: &[f32] = h_s12;
                for y in 0..sh {
                    if y & 63 == 0 {
                        stop.check().map_err(Ssimulacra2Error::Cancelled)?;
                    }
                    let off = y * sw;
                    let ref_off = (sy + y) * rs.w + sx;
                    let m_rows: [&[f32]; TAPS] = core::array::from_fn(|k| {
                        let iy = y as isize + k as isize - RADIUS as isize;
                        if iy < 0 || iy >= sh as isize {
                            z
                        } else {
                            let uy = iy as usize;
                            &h_mu_ro[uy * sw..(uy + 1) * sw]
                        }
                    });
                    blur9_v_1(m_rows, row_mu2);
                    if mp == 3 {
                        let s2_rows: [&[f32]; TAPS] = core::array::from_fn(|k| {
                            let iy = y as isize + k as isize - RADIUS as isize;
                            if iy < 0 || iy >= sh as isize {
                                z
                            } else {
                                let uy = iy as usize;
                                &h_s22_ro[uy * sw..(uy + 1) * sw]
                            }
                        });
                        blur9_v_1(s2_rows, row_s22);
                        let s12_rows: [&[f32]; TAPS] = core::array::from_fn(|k| {
                            let iy = y as isize + k as isize - RADIUS as isize;
                            if iy < 0 || iy >= sh as isize {
                                z
                            } else {
                                let uy = iy as usize;
                                &h_s12_ro[uy * sw..(uy + 1) * sw]
                            }
                        });
                        blur9_v_1(s12_rows, row_s12);
                    }
                    let d = if WANT_MAP {
                        update_maps_row(
                            active,
                            false,
                            &rc.xyb1[ref_off..ref_off + sw],
                            &rc.mu1[ref_off..ref_off + sw],
                            if active[0] {
                                &rc.s11[ref_off..ref_off + sw]
                            } else {
                                &[]
                            },
                            &xyb2[off..off + sw],
                            row_mu2,
                            row_s22,
                            row_s12,
                            if active[0] {
                                &mut map_ssim[off..off + sw]
                            } else {
                                &mut []
                            },
                            if active[1] {
                                &mut map_art[off..off + sw]
                            } else {
                                &mut []
                            },
                            if active[2] {
                                &mut map_det[off..off + sw]
                            } else {
                                &mut []
                            },
                        )
                    } else {
                        eval_maps_row(
                            active,
                            &rc.xyb1[ref_off..ref_off + sw],
                            &rc.mu1[ref_off..ref_off + sw],
                            if active[0] {
                                &rc.s11[ref_off..ref_off + sw]
                            } else {
                                &[]
                            },
                            &xyb2[off..off + sw],
                            row_mu2,
                            row_s22,
                            row_s12,
                            z,
                            z,
                            z,
                        )
                    };
                    for m in 0..3 {
                        sums[m].0 += d[m].0;
                        sums[m].1 += d[m].1;
                    }
                }
                let base = weight_base(c, s, n_scales);
                let mut w1 = [0.0f64; 3];
                let mut w4 = [0.0f64; 3];
                for m in 0..3 {
                    if active[m] {
                        let l1 = (sums[m].0 * inv_n).max(0.0);
                        let l4 = (sums[m].1 * inv_n).max(0.0).sqrt().sqrt();
                        weighted_sum += WEIGHT[base + m] * l1 + WEIGHT[base + 3 + m] * l4;
                        if WANT_MAP {
                            w1[m] = WEIGHT[base + m] * inv_n;
                            if sums[m].1 > 0.0 {
                                w4[m] = WEIGHT[base + 3 + m] * l4 / sums[m].1;
                            }
                        }
                    }
                }
                if WANT_MAP {
                    if active[0] && (w1[0] > 0.0 || w4[0] > 0.0) {
                        accumulate_scale_map(scale_acc, map_ssim, w1[0], w4[0]);
                    }
                    if active[1] && (w1[1] > 0.0 || w4[1] > 0.0) {
                        accumulate_scale_map(scale_acc, map_art, w1[1], w4[1]);
                    }
                    if active[2] && (w1[2] > 0.0 || w4[2] > 0.0) {
                        accumulate_scale_map(scale_acc, map_det, w1[2], w4[2]);
                    }
                }
            }

            if WANT_MAP {
                let full_map = &mut scratch.full_map[..npix0];
                if s == 0 {
                    full_map.copy_from_slice(scale_acc);
                } else {
                    let step = 1usize << s;
                    for sy in 0..sh {
                        let y0 = sy * step;
                        let y1 = (y0 + step).min(h0);
                        let bh = y1 - y0;
                        for sx in 0..sw {
                            let x0 = sx * step;
                            let x1 = (x0 + step).min(w0);
                            let share = scale_acc[sy * sw + sx] / (bh * (x1 - x0)) as f32;
                            for y in y0..y1 {
                                let row = &mut full_map[y * w0 + x0..y * w0 + x1];
                                for dst in row {
                                    *dst += share;
                                }
                            }
                        }
                    }
                }
            }

            if s + 1 < n_scales {
                core::mem::swap(&mut scratch.lin_cur, &mut scratch.lin_next);
            }
        }

        Ok(weighted_sum)
    }

    /// Initialize an incremental state from a baseline distorted image.
    pub fn incremental(
        &self,
        initial: LinearPlanes<'_>,
    ) -> Result<IncrementalState, Ssimulacra2Error> {
        IncrementalState::new(self.clone(), initial.into())
    }

    #[cfg(feature = "zenpsy")]
    pub(crate) fn incremental_strided(
        &self,
        initial: StridedLinearPlanes<'_>,
        stop: &dyn enough::Stop,
    ) -> Result<IncrementalState, Ssimulacra2Error> {
        IncrementalState::new_with_stop(self.clone(), initial, stop)
    }
}

// =============================================================================
// Horizontally-blurred moment row ring cache
// =============================================================================

const ROW_SLOTS: usize = 64;

struct FilteredRows {
    planes: usize,
    width: usize,
    data: Vec<f32>,
    row: [usize; ROW_SLOTS],
    valid: [(usize, usize); ROW_SLOTS],
}

impl FilteredRows {
    fn new(planes: usize, width: usize) -> Self {
        let len = if planes == 0 {
            0
        } else {
            ROW_SLOTS * planes * width
        };
        Self {
            planes,
            width,
            data: vec![0.0f32; len],
            row: [usize::MAX; ROW_SLOTS],
            valid: [(0, 0); ROW_SLOTS],
        }
    }

    #[inline]
    fn invalidate_all(&mut self) {
        if self.planes == 0 {
            return;
        }
        self.row.fill(usize::MAX);
        self.valid.fill((0, 0));
    }

    #[inline]
    fn invalidate(&mut self, rows: Range<usize>) {
        if self.planes == 0 {
            return;
        }
        for y in rows {
            let slot = y % ROW_SLOTS;
            if self.row[slot] == y {
                self.row[slot] = usize::MAX;
            }
        }
    }

    #[inline]
    fn row_plane(&self, y: usize, plane: usize) -> &[f32] {
        let slot = y % ROW_SLOTS;
        debug_assert_eq!(self.row[slot], y);
        let base = (slot * self.planes + plane) * self.width;
        &self.data[base..base + self.width]
    }

    #[allow(clippy::too_many_arguments)]
    fn ensure_row(
        &mut self,
        y: usize,
        cols: Range<usize>,
        xyb2: &[f32],
        xyb1: &[f32],
        pad: &mut Vec<f32>,
        tmp_sq: &mut Vec<f32>,
        tmp_cr: &mut Vec<f32>,
    ) {
        if self.planes == 0 || cols.is_empty() {
            return;
        }
        let slot = y % ROW_SLOTS;
        if self.row[slot] != y {
            self.row[slot] = y;
            self.valid[slot] = (0, 0);
        }
        let (a, b) = self.valid[slot];
        if a < b && cols.start >= a && cols.end <= b {
            return;
        }
        let w = self.width;
        let off = y * w;
        let row_t = &xyb2[off..off + w];
        let row_r = if self.planes == 3 {
            &xyb1[off..off + w]
        } else {
            &[]
        };

        let compute_span = |span: Range<usize>,
                            data: &mut [f32],
                            pad: &mut Vec<f32>,
                            tmp_sq: &mut Vec<f32>,
                            tmp_cr: &mut Vec<f32>| {
            let len = span.len();
            if len == 0 {
                return;
            }
            let p_len = len + 2 * RADIUS;
            if pad.len() < p_len {
                pad.resize(p_len, 0.0);
            }
            let src_start = span.start.saturating_sub(RADIUS);
            let src_end = (span.end + RADIUS).min(w);
            let left_pad = RADIUS.saturating_sub(span.start);
            let copy_len = src_end - src_start;
            let right_pad = p_len - left_pad - copy_len;

            let p = &mut pad[..p_len];
            p[..left_pad].fill(0.0);
            p[left_pad..left_pad + copy_len].copy_from_slice(&row_t[src_start..src_end]);
            p[left_pad + copy_len..left_pad + copy_len + right_pad].fill(0.0);
            let dst_base = slot * self.planes * w;
            blur9_h_padded(p, &mut data[dst_base + span.start..dst_base + span.end]);

            if self.planes == 3 {
                if tmp_sq.len() < copy_len {
                    tmp_sq.resize(copy_len, 0.0);
                }
                if tmp_cr.len() < copy_len {
                    tmp_cr.resize(copy_len, 0.0);
                }
                mul_moments(
                    &row_t[src_start..src_end],
                    &row_r[src_start..src_end],
                    &mut tmp_sq[..copy_len],
                    &mut tmp_cr[..copy_len],
                );
                p[..left_pad].fill(0.0);
                p[left_pad..left_pad + copy_len].copy_from_slice(&tmp_sq[..copy_len]);
                p[left_pad + copy_len..left_pad + copy_len + right_pad].fill(0.0);
                let dst_s22 = dst_base + w;
                blur9_h_padded(p, &mut data[dst_s22 + span.start..dst_s22 + span.end]);

                p[..left_pad].fill(0.0);
                p[left_pad..left_pad + copy_len].copy_from_slice(&tmp_cr[..copy_len]);
                p[left_pad + copy_len..left_pad + copy_len + right_pad].fill(0.0);
                let dst_s12 = dst_base + 2 * w;
                blur9_h_padded(p, &mut data[dst_s12 + span.start..dst_s12 + span.end]);
            }
        };

        if a < b && cols.start <= b && a <= cols.end {
            if cols.start < a {
                compute_span(cols.start..a, &mut self.data, pad, tmp_sq, tmp_cr);
            }
            if b < cols.end {
                compute_span(b..cols.end, &mut self.data, pad, tmp_sq, tmp_cr);
            }
            self.valid[slot] = (a.min(cols.start), b.max(cols.end));
        } else {
            compute_span(cols.clone(), &mut self.data, pad, tmp_sq, tmp_cr);
            self.valid[slot] = (cols.start, cols.end);
        }
    }
}

// =============================================================================
// Incremental state, zero-alloc speculative eval scratch, and exact checkpoint
// =============================================================================

struct ScaleState {
    w: usize,
    h: usize,
    rgb: [Vec<f32>; 3],
    xyb: [Vec<f32>; 3],
    maps: [[Vec<f32>; 3]; 3],
    sums: [[(f64, f64); 3]; 3],
    filtered: [FilteredRows; 3],
}

/// Reusable scratch buffers for zero-mutation speculative [`IncrementalState::eval_patch`].
#[derive(Default)]
pub struct EvalScratch {
    rgb_a: [Vec<f32>; 3],
    rgb_b: [Vec<f32>; 3],
    xyb: [Vec<f32>; 3],
    dirty_h: [Vec<f32>; 3],
    pad: Vec<f32>,
    tmp_sq: Vec<f32>,
    tmp_cr: Vec<f32>,
    row_mu2: Vec<f32>,
    row_s22: Vec<f32>,
    row_s12: Vec<f32>,
    cand_xyb_row: Vec<f32>,
    zeros: Vec<f32>,
}

/// Saved state slice for exact [`IncrementalState::update_checkpointed`] / [`IncrementalState::rollback`].
#[derive(Default)]
pub struct Checkpoint {
    rect: Option<Rect>,
    data: Vec<f32>,
    sums: Vec<[[(f64, f64); 3]; 3]>,
}

#[cfg(feature = "zenpsy")]
impl Checkpoint {
    #[inline]
    pub(crate) fn has_rect(&self) -> bool {
        self.rect.is_some()
    }

    /// Clear logical contents while retaining allocated vector capacities for reuse.
    #[inline]
    pub(crate) fn clear(&mut self) {
        self.rect = None;
        self.data.clear();
        self.sums.clear();
    }

    /// Release heap allocations back to the allocator.
    pub(crate) fn release(&mut self) {
        self.rect = None;
        self.data = Vec::new();
        self.sums = Vec::new();
    }
}

fn save_rect_into(buf: &[f32], w: usize, r: Rect, out: &mut Vec<f32>) {
    if buf.is_empty() || r.is_empty() {
        return;
    }
    for y in r.y0..r.y1 {
        out.extend_from_slice(&buf[y * w + r.x0..y * w + r.x1]);
    }
}

fn load_rect_from(buf: &mut [f32], w: usize, r: Rect, data: &[f32], at: &mut usize) {
    if buf.is_empty() || r.is_empty() {
        return;
    }
    let n = r.width();
    for y in r.y0..r.y1 {
        buf[y * w + r.x0..y * w + r.x1].copy_from_slice(&data[*at..*at + n]);
        *at += n;
    }
}

/// Live multi-scale SSIMULACRA2 state supporting both read-only speculative
/// evaluation ([`Self::eval_patch`]) and in-place / checkpointed updates.
pub struct IncrementalState {
    reference: Arc<RefData>,
    scales: Vec<ScaleState>,
    weighted_sum: f64,
    scratch: EvalScratch,
}

impl EvalScratch {
    /// Release reusable heap allocations back to the allocator.
    pub fn release(&mut self) {
        for v in &mut self.rgb_a {
            *v = Vec::new();
        }
        for v in &mut self.rgb_b {
            *v = Vec::new();
        }
        for v in &mut self.xyb {
            *v = Vec::new();
        }
        for v in &mut self.dirty_h {
            *v = Vec::new();
        }
        self.tmp_sq = Vec::new();
        self.tmp_cr = Vec::new();
        self.pad = Vec::new();
    }
}

impl IncrementalState {
    fn new(
        reference: IncrementalRef,
        initial: StridedLinearPlanes<'_>,
    ) -> Result<Self, Ssimulacra2Error> {
        Self::new_with_stop(reference, initial, &enough::Unstoppable)
    }

    fn new_with_stop(
        reference: IncrementalRef,
        initial: StridedLinearPlanes<'_>,
        stop: &dyn enough::Stop,
    ) -> Result<Self, Ssimulacra2Error> {
        stop.check().map_err(Ssimulacra2Error::Cancelled)?;
        let ref_data = reference.inner;
        if initial.width != ref_data.width || initial.height != ref_data.height {
            return Err(Ssimulacra2Error::NonMatchingImageDimensions);
        }
        let n_scales = ref_data.scales.len();
        let mut scales = Vec::with_capacity(n_scales);

        let mut lin: [Vec<f32>; 3] = core::array::from_fn(|c| {
            let mut v = Vec::with_capacity(initial.width * initial.height);
            for y in 0..initial.height {
                v.extend_from_slice(initial.row(c, y));
            }
            v
        });
        stop.check().map_err(Ssimulacra2Error::Cancelled)?;

        let w0 = ref_data.width;
        let mut scratch = EvalScratch::default();
        scratch.pad.resize(w0 + 2 * RADIUS, 0.0);
        scratch.tmp_sq.resize(w0, 0.0);
        scratch.tmp_cr.resize(w0, 0.0);
        scratch.row_mu2.resize(w0, 0.0);
        scratch.row_s22.resize(w0, 0.0);
        scratch.row_s12.resize(w0, 0.0);
        scratch.zeros.resize(w0, 0.0);

        let mut h_mu = vec![0.0f32; ref_data.width * ref_data.height];
        let mut h_s22 = vec![0.0f32; ref_data.width * ref_data.height];
        let mut h_s12 = vec![0.0f32; ref_data.width * ref_data.height];

        for (s, rs) in ref_data.scales.iter().enumerate() {
            stop.check().map_err(Ssimulacra2Error::Cancelled)?;
            let (sw, sh) = (rs.w, rs.h);
            let npix = sw * sh;
            let next_lin = if s + 1 < n_scales {
                let ns = &ref_data.scales[s + 1];
                Some(core::array::from_fn(|c| {
                    let mut dst = vec![0.0f32; ns.w * ns.h];
                    downsample_plane_full(&lin[c], sw, sh, &mut dst);
                    dst
                }))
            } else {
                None
            };

            let mut xyb: [Vec<f32>; 3] =
                [vec![0.0f32; npix], vec![0.0f32; npix], vec![0.0f32; npix]];
            for y in 0..sh {
                if (y & 31) == 0 {
                    stop.check().map_err(Ssimulacra2Error::Cancelled)?;
                }
                let off = y * sw;
                let (x0, rest) = xyb.split_at_mut(1);
                let (y0, b0) = rest.split_at_mut(1);
                linear_to_xyb_row(
                    &lin[0][off..off + sw],
                    &lin[1][off..off + sw],
                    &lin[2][off..off + sw],
                    &mut x0[0][off..off + sw],
                    &mut y0[0][off..off + sw],
                    &mut b0[0][off..off + sw],
                );
            }

            let mut maps: [[Vec<f32>; 3]; 3] = Default::default();
            let mut sums = [[(0.0f64, 0.0f64); 3]; 3];
            let filtered: [FilteredRows; 3] = core::array::from_fn(|c| {
                FilteredRows::new(moment_planes(rs.channels[c].active), sw)
            });

            scratch.pad.resize(sw + 2 * RADIUS, 0.0);
            scratch.pad[..RADIUS].fill(0.0);
            scratch.pad[RADIUS + sw..].fill(0.0);
            let z = &scratch.zeros[..sw];

            for c in 0..3 {
                stop.check().map_err(Ssimulacra2Error::Cancelled)?;
                let rc = &rs.channels[c];
                let mp = moment_planes(rc.active);
                if mp == 0 {
                    xyb[c] = Vec::new();
                    continue;
                }
                for m in 0..3 {
                    if rc.active[m] {
                        maps[c][m] = vec![0.0f32; npix];
                    }
                }
                let xyb2 = &xyb[c];
                for y in 0..sh {
                    if (y & 31) == 0 {
                        stop.check().map_err(Ssimulacra2Error::Cancelled)?;
                    }
                    let off = y * sw;
                    scratch.pad[RADIUS..RADIUS + sw].copy_from_slice(&xyb2[off..off + sw]);
                    blur9_h_padded(&scratch.pad, &mut h_mu[off..off + sw]);
                    if mp == 3 {
                        mul_moments(
                            &xyb2[off..off + sw],
                            &rc.xyb1[off..off + sw],
                            &mut scratch.tmp_sq[..sw],
                            &mut scratch.tmp_cr[..sw],
                        );
                        scratch.pad[RADIUS..RADIUS + sw].copy_from_slice(&scratch.tmp_sq[..sw]);
                        blur9_h_padded(&scratch.pad, &mut h_s22[off..off + sw]);
                        scratch.pad[RADIUS..RADIUS + sw].copy_from_slice(&scratch.tmp_cr[..sw]);
                        blur9_h_padded(&scratch.pad, &mut h_s12[off..off + sw]);
                    }
                }
                let [ms, ma, md] = &mut maps[c];
                for y in 0..sh {
                    if (y & 31) == 0 {
                        stop.check().map_err(Ssimulacra2Error::Cancelled)?;
                    }
                    let off = y * sw;
                    let m_rows: [&[f32]; TAPS] = core::array::from_fn(|k| {
                        let iy = y as isize + k as isize - RADIUS as isize;
                        if iy < 0 || iy >= sh as isize {
                            z
                        } else {
                            let uy = iy as usize;
                            &h_mu[uy * sw..(uy + 1) * sw]
                        }
                    });
                    blur9_v_1(m_rows, &mut scratch.row_mu2[..sw]);
                    if mp == 3 {
                        let s2_rows: [&[f32]; TAPS] = core::array::from_fn(|k| {
                            let iy = y as isize + k as isize - RADIUS as isize;
                            if iy < 0 || iy >= sh as isize {
                                z
                            } else {
                                let uy = iy as usize;
                                &h_s22[uy * sw..(uy + 1) * sw]
                            }
                        });
                        blur9_v_1(s2_rows, &mut scratch.row_s22[..sw]);
                        let s12_rows: [&[f32]; TAPS] = core::array::from_fn(|k| {
                            let iy = y as isize + k as isize - RADIUS as isize;
                            if iy < 0 || iy >= sh as isize {
                                z
                            } else {
                                let uy = iy as usize;
                                &h_s12[uy * sw..(uy + 1) * sw]
                            }
                        });
                        blur9_v_1(s12_rows, &mut scratch.row_s12[..sw]);
                    }
                    let d = update_maps_row(
                        rc.active,
                        false,
                        &rc.xyb1[off..off + sw],
                        &rc.mu1[off..off + sw],
                        if rc.active[0] {
                            &rc.s11[off..off + sw]
                        } else {
                            &[]
                        },
                        &xyb2[off..off + sw],
                        &scratch.row_mu2[..sw],
                        &scratch.row_s22[..sw],
                        &scratch.row_s12[..sw],
                        if rc.active[0] {
                            &mut ms[off..off + sw]
                        } else {
                            &mut []
                        },
                        if rc.active[1] {
                            &mut ma[off..off + sw]
                        } else {
                            &mut []
                        },
                        if rc.active[2] {
                            &mut md[off..off + sw]
                        } else {
                            &mut []
                        },
                    );
                    for m in 0..3 {
                        sums[c][m].0 += d[m].0;
                        sums[c][m].1 += d[m].1;
                    }
                }
            }

            scales.push(ScaleState {
                w: sw,
                h: sh,
                rgb: lin,
                xyb,
                maps,
                sums,
                filtered,
            });
            if let Some(next) = next_lin {
                lin = next;
            } else {
                break;
            }
        }

        let mut state = Self {
            reference: ref_data,
            scales,
            weighted_sum: 0.0,
            scratch,
        };
        state.recompute_weighted_sum();
        Ok(state)
    }

    /// Replace the live candidate frame.
    ///
    /// When `stop.may_stop()` is `true`, builds a fresh state and swaps atomically on
    /// completion so cancellation never leaves committed planes partially overwritten.
    /// When `stop.may_stop()` is `false`, reuses all allocated multi-scale plane, map,
    /// and filter buffers in place without allocating full-frame scratch.
    #[cfg(feature = "zenpsy")]
    pub(crate) fn reset_strided(
        &mut self,
        initial: StridedLinearPlanes<'_>,
        stop: &dyn enough::Stop,
    ) -> Result<(), Ssimulacra2Error> {
        stop.check().map_err(Ssimulacra2Error::Cancelled)?;
        if initial.width != self.reference.width || initial.height != self.reference.height {
            return Err(Ssimulacra2Error::NonMatchingImageDimensions);
        }
        if stop.may_stop() {
            let fresh = Self::new_with_stop(
                IncrementalRef {
                    inner: Arc::clone(&self.reference),
                },
                initial,
                stop,
            )?;
            stop.check().map_err(Ssimulacra2Error::Cancelled)?;
            *self = fresh;
            return Ok(());
        }

        let w0 = self.reference.width;
        let h0 = self.reference.height;

        // Pre-reserve every row scratch buffer fallibly BEFORE mutating scale-0
        // planes so an allocation failure cannot leave the session half-updated.
        ensure_buf(&mut self.scratch.pad, w0 + 2 * RADIUS)?;
        ensure_buf(&mut self.scratch.tmp_sq, w0)?;
        ensure_buf(&mut self.scratch.tmp_cr, w0)?;
        ensure_buf(&mut self.scratch.row_mu2, w0)?;
        ensure_buf(&mut self.scratch.row_s22, w0)?;
        ensure_buf(&mut self.scratch.row_s12, w0)?;
        ensure_buf(&mut self.scratch.zeros, w0)?;
        for c in 0..3 {
            ensure_buf(&mut self.scratch.xyb[c], w0)?;
        }

        // Copy scale-0 linear planes into existing allocated buffers (infallible).
        for c in 0..3 {
            let dst = &mut self.scales[0].rgb[c];
            for y in 0..h0 {
                dst[y * w0..(y + 1) * w0].copy_from_slice(initial.row(c, y));
            }
        }

        self.propagate_from_scale0_with_stop(Rect::full(w0, h0), &enough::Unstoppable)
    }

    #[inline]
    #[must_use]
    pub fn width(&self) -> usize {
        self.reference.width
    }

    #[inline]
    #[must_use]
    pub fn height(&self) -> usize {
        self.reference.height
    }

    /// Current SSIMULACRA2 score (`100.0` = identical, lower is worse).
    #[inline]
    #[must_use]
    pub fn score(&self) -> f64 {
        score_from_weighted_sum(self.weighted_sum)
    }

    /// Current raw weighted sum prior to nonlinear score transform.
    #[inline]
    #[must_use]
    pub fn weighted_sum(&self) -> f64 {
        self.weighted_sum
    }

    /// Current analytical derivative `d(100 - score) / d(weighted_sum)`.
    #[inline]
    #[must_use]
    pub fn deficit_slope(&self) -> f64 {
        deficit_slope_from_weighted_sum(self.weighted_sum)
    }

    /// Borrow the scale-0 linear-sRGB incumbent planes.
    #[inline]
    #[must_use]
    pub fn linear_planes(&self) -> [&[f32]; 3] {
        self.scales[0].rgb.each_ref().map(Vec::as_slice)
    }

    /// Approximate heap bytes retained by this incremental state (excluding shared ref).
    #[must_use]
    pub fn memory_bytes(&self) -> usize {
        self.scales
            .iter()
            .map(|s| {
                let rgb: usize = s.rgb.iter().map(|v| v.capacity() * 4).sum();
                let xyb: usize = s.xyb.iter().map(|v| v.capacity() * 4).sum();
                let maps: usize = s.maps.iter().flatten().map(|v| v.capacity() * 4).sum();
                let filt: usize = s.filtered.iter().map(|f| f.data.capacity() * 4).sum();
                rgb + xyb + maps + filt
            })
            .sum()
    }

    fn recompute_weighted_sum(&mut self) {
        let n_scales = self.scales.len();
        let mut total = 0.0f64;
        for (s, (scale, rs)) in self.scales.iter().zip(&self.reference.scales).enumerate() {
            let inv_n = 1.0 / (scale.w * scale.h) as f64;
            for c in 0..3 {
                let rc = &rs.channels[c];
                let base = weight_base(c, s, n_scales);
                for m in 0..3 {
                    if rc.active[m] {
                        let (s1, s4) = scale.sums[c][m];
                        let l1 = (s1 * inv_n).max(0.0);
                        let l4 = (s4 * inv_n).max(0.0).sqrt().sqrt();
                        total += WEIGHT[base + m] * l1 + WEIGHT[base + 3 + m] * l4;
                    }
                }
            }
        }
        self.weighted_sum = total;
    }

    /// **Read-only speculative evaluation** of replacing `rect` with `patch`
    /// (`patch.width == rect.width()`, `patch.height == rect.height()`).
    ///
    /// Leaves the incumbent pixels, maps, and pooled sums completely untouched
    /// (zero checkpoint copy, zero rollback, zero allocations in steady state).
    pub fn eval_patch(
        &mut self,
        rect: Rect,
        patch: LinearPlanes<'_>,
        scratch: &mut EvalScratch,
    ) -> Result<f64, Ssimulacra2Error> {
        self.eval_patch_with_sum(rect, patch, scratch)
            .map(|(score, _)| score)
    }

    /// Speculatively evaluate replacing `rect` with `patch` without mutating
    /// incumbent state, returning `(ssimulacra2_score, weighted_sum)`.
    pub fn eval_patch_with_sum(
        &mut self,
        rect: Rect,
        patch: LinearPlanes<'_>,
        scratch: &mut EvalScratch,
    ) -> Result<(f64, f64), Ssimulacra2Error> {
        let mut compare_scratch = CompareScratch::default();
        self.eval_patch_with_sum_strided(
            rect,
            patch.into(),
            scratch,
            &mut compare_scratch,
            &enough::Unstoppable,
        )
    }

    pub(crate) fn eval_patch_with_sum_strided(
        &mut self,
        rect: Rect,
        patch: StridedLinearPlanes<'_>,
        scratch: &mut EvalScratch,
        compare_scratch: &mut CompareScratch,
        stop: &dyn enough::Stop,
    ) -> Result<(f64, f64), Ssimulacra2Error> {
        let rect = rect.clamp(self.reference.width, self.reference.height);
        if rect.is_empty() {
            return Ok((self.score(), self.weighted_sum));
        }
        if patch.width != rect.width() || patch.height != rect.height() {
            return Err(Ssimulacra2Error::NonMatchingImageDimensions);
        }
        if rect == Rect::full(self.reference.width, self.reference.height) {
            // Recompute a complete replacement directly. Subtracting the entire
            // incumbent L4 sum can leave positive roundoff at exact identity.
            let reference = IncrementalRef {
                inner: self.reference.clone(),
            };
            let total = reference.compare_strided_into(patch, compare_scratch, false, stop)?;
            return Ok((score_from_weighted_sum(total), total));
        }
        let area0 = rect.width() * rect.height();
        for c in 0..3 {
            scratch.rgb_a[c].clear();
            scratch.rgb_a[c].reserve(area0);
            for dy in 0..rect.height() {
                scratch.rgb_a[c].extend_from_slice(patch.row(c, dy));
            }
        }
        let total_weighted = incant!(
            eval_patch_inner(&self.reference, &mut self.scales, rect, scratch),
            [v3, neon, wasm128, scalar]
        );
        Ok((score_from_weighted_sum(total_weighted), total_weighted))
    }

    /// Commit `patch` (`patch.width == rect.width()`, `patch.height == rect.height()`)
    /// into the incumbent state and return the updated SSIMULACRA2 score.
    pub fn apply_patch(
        &mut self,
        rect: Rect,
        patch: LinearPlanes<'_>,
    ) -> Result<f64, Ssimulacra2Error> {
        self.apply_patch_strided(rect, patch.into())
    }

    pub(crate) fn apply_patch_strided(
        &mut self,
        rect: Rect,
        patch: StridedLinearPlanes<'_>,
    ) -> Result<f64, Ssimulacra2Error> {
        let rect = rect.clamp(self.reference.width, self.reference.height);
        if rect.is_empty() {
            return Ok(self.score());
        }
        if patch.width != rect.width() || patch.height != rect.height() {
            return Err(Ssimulacra2Error::NonMatchingImageDimensions);
        }
        let s0 = &mut self.scales[0];
        let w0 = s0.w;
        for c in 0..3 {
            for dy in 0..rect.height() {
                let y = rect.y0 + dy;
                s0.rgb[c][y * w0 + rect.x0..y * w0 + rect.x1].copy_from_slice(patch.row(c, dy));
            }
        }
        self.propagate_from_scale0(rect);
        Ok(self.score())
    }

    /// Update a full-frame `candidate` image over `rect` in-place (no checkpoint).
    pub fn update(
        &mut self,
        candidate: LinearPlanes<'_>,
        rect: Rect,
    ) -> Result<f64, Ssimulacra2Error> {
        if candidate.width != self.reference.width || candidate.height != self.reference.height {
            return Err(Ssimulacra2Error::NonMatchingImageDimensions);
        }
        let rect = rect.clamp(self.reference.width, self.reference.height);
        if rect.is_empty() {
            return Ok(self.score());
        }
        let s0 = &mut self.scales[0];
        let w0 = s0.w;
        for c in 0..3 {
            for y in rect.y0..rect.y1 {
                let src = &candidate.row(c, y)[rect.x0..rect.x1];
                s0.rgb[c][y * w0 + rect.x0..y * w0 + rect.x1].copy_from_slice(src);
            }
        }
        self.propagate_from_scale0(rect);
        Ok(self.score())
    }

    /// Exact float count required for a checkpoint slice covering `rect`.
    fn checkpoint_exact_floats(&self, rect: Rect) -> usize {
        if rect.is_empty() {
            return 0;
        }
        let mut floats = 0usize;
        let mut r = rect;
        for (scale, rs) in self.scales.iter().zip(&self.reference.scales) {
            let r_area = r.width() * r.height();
            let blurred = r.expand(RADIUS, scale.w, scale.h);
            let b_area = blurred.width() * blurred.height();
            floats += r_area * 3;
            for c in 0..3 {
                let active = rs.channels[c].active;
                if moment_planes(active) > 0 {
                    floats += r_area;
                    for m in 0..3 {
                        if active[m] {
                            floats += b_area;
                        }
                    }
                }
            }
            r = r.half(scale.w.div_ceil(2), scale.h.div_ceil(2));
        }
        floats
    }

    /// Capture the multi-scale slice covering `rect` into `checkpoint` (reusing
    /// its vector capacities when large enough, or reserving exact capacity
    /// fallibly without doubling). Can later be replayed onto this state via
    /// [`Self::rollback`] to restore a baseline or commit a precomputed staged patch.
    pub(crate) fn save_checkpoint_slice(
        &self,
        rect: Rect,
        checkpoint: &mut Checkpoint,
        stop: &dyn enough::Stop,
    ) -> Result<(), Ssimulacra2Error> {
        let stop = stop.may_stop().then_some(stop);
        stop.check().map_err(Ssimulacra2Error::Cancelled)?;
        let rect = rect.clamp(self.reference.width, self.reference.height);
        if rect.is_empty() {
            checkpoint.rect = Some(rect);
            checkpoint.data.clear();
            checkpoint.sums.clear();
            return Ok(());
        }
        let total_floats = self.checkpoint_exact_floats(rect);
        let n_scales = self.scales.len();
        let reuse_in_place =
            checkpoint.data.capacity() >= total_floats && checkpoint.sums.capacity() >= n_scales;

        if reuse_in_place {
            let mut data_tmp = if checkpoint.rect.is_some() && stop.is_some() {
                let mut v = Vec::new();
                v.try_reserve_exact(total_floats)
                    .map_err(|_| Ssimulacra2Error::AllocationFailed)?;
                Some(v)
            } else {
                None
            };
            let mut sums_tmp = if data_tmp.is_some() {
                let mut v = Vec::new();
                v.try_reserve_exact(n_scales)
                    .map_err(|_| Ssimulacra2Error::AllocationFailed)?;
                Some(v)
            } else {
                None
            };
            let (data_out, sums_out) = match (&mut data_tmp, &mut sums_tmp) {
                (Some(d), Some(s)) => (d, s),
                _ => {
                    checkpoint.rect = None;
                    checkpoint.data.clear();
                    checkpoint.sums.clear();
                    (&mut checkpoint.data, &mut checkpoint.sums)
                }
            };
            let mut r = rect;
            for (scale, rs) in self.scales.iter().zip(&self.reference.scales) {
                stop.check().map_err(Ssimulacra2Error::Cancelled)?;
                sums_out.push(scale.sums);
                let blurred = r.expand(RADIUS, scale.w, scale.h);
                for c in 0..3 {
                    save_rect_into(&scale.rgb[c], scale.w, r, data_out);
                    if moment_planes(rs.channels[c].active) > 0 {
                        save_rect_into(&scale.xyb[c], scale.w, r, data_out);
                        for m in 0..3 {
                            if rs.channels[c].active[m] {
                                save_rect_into(&scale.maps[c][m], scale.w, blurred, data_out);
                            }
                        }
                    }
                }
                r = r.half(scale.w.div_ceil(2), scale.h.div_ceil(2));
            }
            debug_assert_eq!(data_out.len(), total_floats);
            if let (Some(d), Some(s)) = (data_tmp, sums_tmp) {
                checkpoint.data = d;
                checkpoint.sums = s;
            }
            checkpoint.rect = Some(rect);
            return Ok(());
        }

        // If `checkpoint` currently holds a valid staged candidate, allocate the
        // replacement buffers first so OOM preserves the prior staged candidate.
        // Otherwise drop old buffers first so old and new never coexist.
        if checkpoint.rect.is_none() {
            checkpoint.data = Vec::new();
            checkpoint.sums = Vec::new();
        }
        let mut new_data = Vec::new();
        new_data
            .try_reserve_exact(total_floats)
            .map_err(|_| Ssimulacra2Error::AllocationFailed)?;
        let mut new_sums = Vec::new();
        new_sums
            .try_reserve_exact(n_scales)
            .map_err(|_| Ssimulacra2Error::AllocationFailed)?;
        let mut r = rect;
        for (scale, rs) in self.scales.iter().zip(&self.reference.scales) {
            stop.check().map_err(Ssimulacra2Error::Cancelled)?;
            new_sums.push(scale.sums);
            let blurred = r.expand(RADIUS, scale.w, scale.h);
            for c in 0..3 {
                save_rect_into(&scale.rgb[c], scale.w, r, &mut new_data);
                if moment_planes(rs.channels[c].active) > 0 {
                    save_rect_into(&scale.xyb[c], scale.w, r, &mut new_data);
                    for m in 0..3 {
                        if rs.channels[c].active[m] {
                            save_rect_into(&scale.maps[c][m], scale.w, blurred, &mut new_data);
                        }
                    }
                }
            }
            r = r.half(scale.w.div_ceil(2), scale.h.div_ceil(2));
        }
        debug_assert_eq!(new_data.len(), total_floats);
        checkpoint.data = new_data;
        checkpoint.sums = new_sums;
        checkpoint.rect = Some(rect);
        Ok(())
    }

    /// Save the overwritten slice for `rect` into `checkpoint`, apply `patch`
    /// in place with cooperative cancellation, and return `(score, weighted_sum)`.
    /// If cancelled mid-propagation, rolls back cleanly from `checkpoint` before
    /// returning `Err(Ssimulacra2Error::Cancelled(..))`.
    #[cfg(feature = "zenpsy")]
    pub(crate) fn apply_patch_checkpointed_strided(
        &mut self,
        rect: Rect,
        patch: StridedLinearPlanes<'_>,
        checkpoint: &mut Checkpoint,
        stop: &dyn enough::Stop,
    ) -> Result<(f64, f64), Ssimulacra2Error> {
        stop.check().map_err(Ssimulacra2Error::Cancelled)?;
        let rect = rect.clamp(self.reference.width, self.reference.height);
        if rect.is_empty() {
            checkpoint.clear();
            return Ok((self.score(), self.weighted_sum));
        }
        if patch.width != rect.width() || patch.height != rect.height() {
            return Err(Ssimulacra2Error::NonMatchingImageDimensions);
        }
        self.save_checkpoint_slice(rect, checkpoint, stop)?;
        let s0 = &mut self.scales[0];
        let w0 = s0.w;
        for c in 0..3 {
            for dy in 0..rect.height() {
                if dy & 63 == 0
                    && let Err(reason) = stop.check()
                {
                    self.rollback(checkpoint);
                    return Err(Ssimulacra2Error::Cancelled(reason));
                }
                let y = rect.y0 + dy;
                s0.rgb[c][y * w0 + rect.x0..y * w0 + rect.x1].copy_from_slice(patch.row(c, dy));
            }
        }
        if let Err(err) = self.propagate_from_scale0_with_stop(rect, stop) {
            self.rollback(checkpoint);
            return Err(err);
        }
        Ok((self.score(), self.weighted_sum))
    }

    /// Update a full-frame `candidate` image over `rect`, saving overwritten
    /// data into `checkpoint` for exact [`Self::rollback`].
    pub fn update_checkpointed(
        &mut self,
        candidate: LinearPlanes<'_>,
        rect: Rect,
        checkpoint: &mut Checkpoint,
    ) -> Result<f64, Ssimulacra2Error> {
        if candidate.width != self.reference.width || candidate.height != self.reference.height {
            return Err(Ssimulacra2Error::NonMatchingImageDimensions);
        }
        let rect = rect.clamp(self.reference.width, self.reference.height);
        self.save_checkpoint_slice(rect, checkpoint, &enough::Unstoppable)?;
        if rect.is_empty() {
            return Ok(self.score());
        }

        let s0 = &mut self.scales[0];
        let w0 = s0.w;
        for c in 0..3 {
            for y in rect.y0..rect.y1 {
                let src = &candidate.row(c, y)[rect.x0..rect.x1];
                s0.rgb[c][y * w0 + rect.x0..y * w0 + rect.x1].copy_from_slice(src);
            }
        }
        self.propagate_from_scale0(rect);
        Ok(self.score())
    }

    /// Restore the exact state captured by the last [`Self::update_checkpointed`].
    pub fn rollback(&mut self, checkpoint: &Checkpoint) {
        let Some(mut r) = checkpoint.rect else {
            return;
        };
        if r.is_empty() {
            return;
        }
        let mut at = 0usize;
        for ((scale, rs), &saved_sums) in self
            .scales
            .iter_mut()
            .zip(&self.reference.scales)
            .zip(&checkpoint.sums)
        {
            scale.sums = saved_sums;
            let blurred = r.expand(RADIUS, scale.w, scale.h);
            for c in 0..3 {
                load_rect_from(&mut scale.rgb[c], scale.w, r, &checkpoint.data, &mut at);
                if moment_planes(rs.channels[c].active) > 0 {
                    load_rect_from(&mut scale.xyb[c], scale.w, r, &checkpoint.data, &mut at);
                    scale.filtered[c].invalidate(r.y0..r.y1);
                    for m in 0..3 {
                        if rs.channels[c].active[m] {
                            load_rect_from(
                                &mut scale.maps[c][m],
                                scale.w,
                                blurred,
                                &checkpoint.data,
                                &mut at,
                            );
                        }
                    }
                }
            }
            r = r.half(scale.w.div_ceil(2), scale.h.div_ceil(2));
        }
        debug_assert_eq!(at, checkpoint.data.len());
        self.recompute_weighted_sum();
    }

    fn propagate_from_scale0(&mut self, r: Rect) {
        let _ = self.propagate_from_scale0_with_stop(r, &enough::Unstoppable);
    }

    fn propagate_from_scale0_with_stop(
        &mut self,
        mut r: Rect,
        stop: &dyn enough::Stop,
    ) -> Result<(), Ssimulacra2Error> {
        let stop = stop.may_stop().then_some(stop);
        let full_replacement = r == Rect::full(self.reference.width, self.reference.height);
        let n_scales = self.scales.len();
        for s in 0..n_scales {
            stop.check().map_err(Ssimulacra2Error::Cancelled)?;
            if s > 0 {
                let (prev_slice, cur_slice) = self.scales.split_at_mut(s);
                let prev = &prev_slice[s - 1];
                let cur = &mut cur_slice[0];
                let (pw, ph) = (prev.w, prev.h);
                let cw = cur.w;
                let pairs = pw / 2;
                let end_pairs = r.x1.min(pairs);
                let has_odd_tail = r.x1 > pairs && r.x0 <= pairs;
                for c in 0..3 {
                    let src = &prev.rgb[c];
                    let dst = &mut cur.rgb[c];
                    for (row_idx, oy) in (r.y0..r.y1).enumerate() {
                        if row_idx & 63 == 0 {
                            stop.check().map_err(Ssimulacra2Error::Cancelled)?;
                        }
                        let y0 = (2 * oy).min(ph - 1) * pw;
                        let y1 = (2 * oy + 1).min(ph - 1) * pw;
                        let out_row = &mut dst[oy * cw..];
                        for ox in r.x0..end_pairs {
                            let x0 = 2 * ox;
                            out_row[ox] =
                                (src[y0 + x0] + src[y0 + x0 + 1] + src[y1 + x0] + src[y1 + x0 + 1])
                                    * 0.25;
                        }
                        if has_odd_tail {
                            let x0 = pw - 1;
                            out_row[pairs] = (src[y0 + x0] + src[y1 + x0]) * 0.5;
                        }
                    }
                }
            }

            let scale = &mut self.scales[s];
            let rs = &self.reference.scales[s];
            let (sw, sh) = (scale.w, scale.h);
            let rw = r.width();

            if scratch_needs_xyb(rs) {
                let need_x = !scale.xyb[0].is_empty();
                let need_y = !scale.xyb[1].is_empty();
                let need_b = !scale.xyb[2].is_empty();
                if self.scratch.xyb[0].len() < rw {
                    self.scratch.xyb[0].resize(rw, 0.0);
                }
                if self.scratch.xyb[1].len() < rw {
                    self.scratch.xyb[1].resize(rw, 0.0);
                }
                if self.scratch.xyb[2].len() < rw {
                    self.scratch.xyb[2].resize(rw, 0.0);
                }
                for (row_idx, y) in (r.y0..r.y1).enumerate() {
                    if row_idx & 63 == 0 {
                        stop.check().map_err(Ssimulacra2Error::Cancelled)?;
                    }
                    let off = y * sw + r.x0;
                    let (x0, rest) = self.scratch.xyb.split_at_mut(1);
                    let (y0, b0) = rest.split_at_mut(1);
                    linear_to_xyb_row(
                        &scale.rgb[0][off..off + rw],
                        &scale.rgb[1][off..off + rw],
                        &scale.rgb[2][off..off + rw],
                        &mut x0[0][..rw],
                        &mut y0[0][..rw],
                        &mut b0[0][..rw],
                    );
                    if need_x {
                        scale.xyb[0][off..off + rw].copy_from_slice(&x0[0][..rw]);
                    }
                    if need_y {
                        scale.xyb[1][off..off + rw].copy_from_slice(&y0[0][..rw]);
                    }
                    if need_b {
                        scale.xyb[2][off..off + rw].copy_from_slice(&b0[0][..rw]);
                    }
                }
            }

            let blurred = r.expand(RADIUS, sw, sh);
            let bw = blurred.width();
            if self.scratch.row_mu2.len() < bw {
                self.scratch.row_mu2.resize(bw, 0.0);
            }
            if self.scratch.row_s22.len() < bw {
                self.scratch.row_s22.resize(bw, 0.0);
            }
            if self.scratch.row_s12.len() < bw {
                self.scratch.row_s12.resize(bw, 0.0);
            }
            if self.scratch.zeros.len() < bw {
                self.scratch.zeros.resize(bw, 0.0);
            }
            let z = &self.scratch.zeros[..bw];

            if full_replacement {
                scale.sums = [[(0.0f64, 0.0f64); 3]; 3];
            }

            for c in 0..3 {
                stop.check().map_err(Ssimulacra2Error::Cancelled)?;
                let rc = &rs.channels[c];
                let mp = moment_planes(rc.active);
                if mp == 0 {
                    continue;
                }
                let filt = &mut scale.filtered[c];
                if full_replacement {
                    filt.invalidate_all();
                } else {
                    filt.invalidate(r.y0..r.y1);
                }
                let [ms, ma, md] = &mut scale.maps[c];
                const STRIP_ROWS: usize = ROW_SLOTS - 2 * RADIUS - 8; // 48; 48 + 8 = 56 <= 64
                let mut strip_y0 = blurred.y0;
                while strip_y0 < blurred.y1 {
                    stop.check().map_err(Ssimulacra2Error::Cancelled)?;
                    let strip_y1 = (strip_y0 + STRIP_ROWS).min(blurred.y1);
                    let h_rows_start = strip_y0.saturating_sub(RADIUS);
                    let h_rows_end = (strip_y1 + RADIUS).min(sh);
                    for y in h_rows_start..h_rows_end {
                        filt.ensure_row(
                            y,
                            blurred.x0..blurred.x1,
                            &scale.xyb[c],
                            &rc.xyb1,
                            &mut self.scratch.pad,
                            &mut self.scratch.tmp_sq,
                            &mut self.scratch.tmp_cr,
                        );
                    }
                    for y in strip_y0..strip_y1 {
                        let off = y * sw + blurred.x0;
                        if mp == 3 {
                            let mut m_rows = [z; TAPS];
                            let mut s2_rows = [z; TAPS];
                            let mut s12_rows = [z; TAPS];
                            for k in 0..TAPS {
                                let iy = y as isize + k as isize - RADIUS as isize;
                                if iy >= 0 && iy < sh as isize {
                                    let uy = iy as usize;
                                    m_rows[k] = &filt.row_plane(uy, 0)[blurred.x0..blurred.x1];
                                    s2_rows[k] = &filt.row_plane(uy, 1)[blurred.x0..blurred.x1];
                                    s12_rows[k] = &filt.row_plane(uy, 2)[blurred.x0..blurred.x1];
                                }
                            }
                            blur9_v_3(
                                m_rows,
                                s2_rows,
                                s12_rows,
                                &mut self.scratch.row_mu2[..bw],
                                &mut self.scratch.row_s22[..bw],
                                &mut self.scratch.row_s12[..bw],
                            );
                        } else {
                            let mut m_rows = [z; TAPS];
                            for k in 0..TAPS {
                                let iy = y as isize + k as isize - RADIUS as isize;
                                if iy >= 0 && iy < sh as isize {
                                    m_rows[k] =
                                        &filt.row_plane(iy as usize, 0)[blurred.x0..blurred.x1];
                                }
                            }
                            blur9_v_1(m_rows, &mut self.scratch.row_mu2[..bw]);
                        }
                        let d = update_maps_row(
                            rc.active,
                            !full_replacement,
                            &rc.xyb1[off..off + bw],
                            &rc.mu1[off..off + bw],
                            if rc.active[0] {
                                &rc.s11[off..off + bw]
                            } else {
                                &[]
                            },
                            &scale.xyb[c][off..off + bw],
                            &self.scratch.row_mu2[..bw],
                            &self.scratch.row_s22[..bw],
                            &self.scratch.row_s12[..bw],
                            if rc.active[0] {
                                &mut ms[off..off + bw]
                            } else {
                                &mut []
                            },
                            if rc.active[1] {
                                &mut ma[off..off + bw]
                            } else {
                                &mut []
                            },
                            if rc.active[2] {
                                &mut md[off..off + bw]
                            } else {
                                &mut []
                            },
                        );
                        for m in 0..3 {
                            scale.sums[c][m].0 += d[m].0;
                            scale.sums[c][m].1 += d[m].1;
                        }
                    }
                    strip_y0 = strip_y1;
                }
            }

            if s + 1 < n_scales {
                let ns = &self.reference.scales[s + 1];
                r = r.half(ns.w, ns.h);
            }
        }
        self.recompute_weighted_sum();
        Ok(())
    }
}

macro_rules! accum_f64x4_diff {
    ($token:ident, $nv:expr, $ov_slice:expr, $acc1:expr, $acc4:expr) => {{
        let nv = $nv;
        let ov = $ov_slice;
        let a_lo = magetypes::simd::generic::f64x4::from_array_t(
            $token,
            [
                f64::from(nv[0]),
                f64::from(nv[1]),
                f64::from(nv[2]),
                f64::from(nv[3]),
            ],
        );
        let b_lo = magetypes::simd::generic::f64x4::from_array_t(
            $token,
            [
                f64::from(ov[0]),
                f64::from(ov[1]),
                f64::from(ov[2]),
                f64::from(ov[3]),
            ],
        );
        let a_hi = magetypes::simd::generic::f64x4::from_array_t(
            $token,
            [
                f64::from(nv[4]),
                f64::from(nv[5]),
                f64::from(nv[6]),
                f64::from(nv[7]),
            ],
        );
        let b_hi = magetypes::simd::generic::f64x4::from_array_t(
            $token,
            [
                f64::from(ov[4]),
                f64::from(ov[5]),
                f64::from(ov[6]),
                f64::from(ov[7]),
            ],
        );
        $acc1 = $acc1 + (a_lo - b_lo) + (a_hi - b_hi);
        let a2_lo = a_lo * a_lo;
        let b2_lo = b_lo * b_lo;
        let a2_hi = a_hi * a_hi;
        let b2_hi = b_hi * b_hi;
        $acc4 = $acc4 + (a2_lo * a2_lo - b2_lo * b2_lo) + (a2_hi * a2_hi - b2_hi * b2_hi);
    }};
}

#[inline(always)]
fn blur9_h_slice<Token: magetypes::simd::backends::F32x8Backend>(
    token: Token,
    padded: &[f32],
    out: &mut [f32],
) {
    let n = out.len();
    assert!(padded.len() >= n + 8);
    let k4 = magetypes::simd::generic::f32x8::<Token>::splat_t(token, KERNEL_9[0]);
    let k3 = magetypes::simd::generic::f32x8::<Token>::splat_t(token, KERNEL_9[1]);
    let k2 = magetypes::simd::generic::f32x8::<Token>::splat_t(token, KERNEL_9[2]);
    let k1 = magetypes::simd::generic::f32x8::<Token>::splat_t(token, KERNEL_9[3]);
    let k0 = magetypes::simd::generic::f32x8::<Token>::splat_t(token, KERNEL_9[4]);
    let full = n & !7;
    let p0 = &padded[..n];
    let p1 = &padded[1..n + 1];
    let p2 = &padded[2..n + 2];
    let p3 = &padded[3..n + 3];
    let p4 = &padded[4..n + 4];
    let p5 = &padded[5..n + 5];
    let p6 = &padded[6..n + 6];
    let p7 = &padded[7..n + 7];
    let p8 = &padded[8..n + 8];
    let (out_chunks, out_rem) = out[..n].as_chunks_mut::<8>();
    for (ci, dst) in out_chunks.iter_mut().enumerate() {
        let i = ci * 8;
        let a4 = magetypes::simd::generic::f32x8::<Token>::from_slice_t(token, &p0[i..i + 8])
            + magetypes::simd::generic::f32x8::<Token>::from_slice_t(token, &p8[i..i + 8]);
        let a3 = magetypes::simd::generic::f32x8::<Token>::from_slice_t(token, &p1[i..i + 8])
            + magetypes::simd::generic::f32x8::<Token>::from_slice_t(token, &p7[i..i + 8]);
        let a2 = magetypes::simd::generic::f32x8::<Token>::from_slice_t(token, &p2[i..i + 8])
            + magetypes::simd::generic::f32x8::<Token>::from_slice_t(token, &p6[i..i + 8]);
        let a1 = magetypes::simd::generic::f32x8::<Token>::from_slice_t(token, &p3[i..i + 8])
            + magetypes::simd::generic::f32x8::<Token>::from_slice_t(token, &p5[i..i + 8]);
        let a0 = magetypes::simd::generic::f32x8::<Token>::from_slice_t(token, &p4[i..i + 8]);
        let v = k4.mul_add_portable(
            a4,
            k3.mul_add_portable(
                a3,
                k2.mul_add_portable(a2, k1.mul_add_portable(a1, k0 * a0)),
            ),
        );
        *dst = v.to_array();
    }
    for (j, dst) in out_rem.iter_mut().enumerate() {
        let i = full + j;
        *dst = KERNEL_9[0].mul_add(
            p0[i] + p8[i],
            KERNEL_9[1].mul_add(
                p1[i] + p7[i],
                KERNEL_9[2].mul_add(
                    p2[i] + p6[i],
                    KERNEL_9[3].mul_add(p3[i] + p5[i], KERNEL_9[4] * p4[i]),
                ),
            ),
        );
    }
}

#[inline(always)]
fn blur9_v_slice<Token: magetypes::simd::backends::F32x8Backend>(
    token: Token,
    rows: [&[f32]; TAPS],
    out: &mut [f32],
) {
    let n = out.len();
    let (r0c, r0r) = rows[0][..n].as_chunks::<8>();
    let (r1c, r1r) = rows[1][..n].as_chunks::<8>();
    let (r2c, r2r) = rows[2][..n].as_chunks::<8>();
    let (r3c, r3r) = rows[3][..n].as_chunks::<8>();
    let (r4c, r4r) = rows[4][..n].as_chunks::<8>();
    let (r5c, r5r) = rows[5][..n].as_chunks::<8>();
    let (r6c, r6r) = rows[6][..n].as_chunks::<8>();
    let (r7c, r7r) = rows[7][..n].as_chunks::<8>();
    let (r8c, r8r) = rows[8][..n].as_chunks::<8>();
    let (out_c, out_r) = out[..n].as_chunks_mut::<8>();
    let k4 = magetypes::simd::generic::f32x8::<Token>::splat_t(token, KERNEL_9[0]);
    let k3 = magetypes::simd::generic::f32x8::<Token>::splat_t(token, KERNEL_9[1]);
    let k2 = magetypes::simd::generic::f32x8::<Token>::splat_t(token, KERNEL_9[2]);
    let k1 = magetypes::simd::generic::f32x8::<Token>::splat_t(token, KERNEL_9[3]);
    let k0 = magetypes::simd::generic::f32x8::<Token>::splat_t(token, KERNEL_9[4]);
    for i in 0..out_c.len() {
        let a4 = magetypes::simd::generic::f32x8::<Token>::from_array_t(token, r0c[i])
            + magetypes::simd::generic::f32x8::<Token>::from_array_t(token, r8c[i]);
        let a3 = magetypes::simd::generic::f32x8::<Token>::from_array_t(token, r1c[i])
            + magetypes::simd::generic::f32x8::<Token>::from_array_t(token, r7c[i]);
        let a2 = magetypes::simd::generic::f32x8::<Token>::from_array_t(token, r2c[i])
            + magetypes::simd::generic::f32x8::<Token>::from_array_t(token, r6c[i]);
        let a1 = magetypes::simd::generic::f32x8::<Token>::from_array_t(token, r3c[i])
            + magetypes::simd::generic::f32x8::<Token>::from_array_t(token, r5c[i]);
        let a0 = magetypes::simd::generic::f32x8::<Token>::from_array_t(token, r4c[i]);
        let v = k4.mul_add_portable(
            a4,
            k3.mul_add_portable(
                a3,
                k2.mul_add_portable(a2, k1.mul_add_portable(a1, k0 * a0)),
            ),
        );
        out_c[i] = v.to_array();
    }
    for i in 0..out_r.len() {
        out_r[i] = KERNEL_9[0].mul_add(
            r0r[i] + r8r[i],
            KERNEL_9[1].mul_add(
                r1r[i] + r7r[i],
                KERNEL_9[2].mul_add(
                    r2r[i] + r6r[i],
                    KERNEL_9[3].mul_add(r3r[i] + r5r[i], KERNEL_9[4] * r4r[i]),
                ),
            ),
        );
    }
}

#[inline(always)]
fn eval_ssim_row_3<
    Token: magetypes::simd::backends::F32x8Backend + magetypes::simd::backends::F64x4Backend,
>(
    token: Token,
    mu2: &[f32],
    s22: &[f32],
    s12: &[f32],
    mu1: &[f32],
    var1: &[f32],
    old_ssim: &[f32],
) -> (f64, f64) {
    let n = mu2.len();
    let (mu2_c, mu2_r) = mu2[..n].as_chunks::<8>();
    let (s22_c, s22_r) = s22[..n].as_chunks::<8>();
    let (s12_c, s12_r) = s12[..n].as_chunks::<8>();
    let (mu1_c, mu1_r) = mu1[..n].as_chunks::<8>();
    let (v1_c, v1_r) = var1[..n].as_chunks::<8>();
    let (old_c, old_r) = old_ssim[..n].as_chunks::<8>();
    let zero = magetypes::simd::generic::f32x8::<Token>::zero_t(token);
    let one = magetypes::simd::generic::f32x8::<Token>::splat_t(token, 1.0);
    let two = magetypes::simd::generic::f32x8::<Token>::splat_t(token, 2.0);
    let c2 = magetypes::simd::generic::f32x8::<Token>::splat_t(token, K_C2);
    let mut d1_v = magetypes::simd::generic::f64x4::<Token>::zero_t(token);
    let mut d4_v = magetypes::simd::generic::f64x4::<Token>::zero_t(token);
    for i in 0..mu2_c.len() {
        let m2 = magetypes::simd::generic::f32x8::<Token>::from_array_t(token, mu2_c[i]);
        let v22 = magetypes::simd::generic::f32x8::<Token>::from_array_t(token, s22_c[i]);
        let v12 = magetypes::simd::generic::f32x8::<Token>::from_array_t(token, s12_c[i]);
        let m1 = magetypes::simd::generic::f32x8::<Token>::from_array_t(token, mu1_c[i]);
        let v1 = magetypes::simd::generic::f32x8::<Token>::from_array_t(token, v1_c[i]);
        let dm = m1 - m2;
        let num_m = (-dm).mul_add_portable(dm, one);
        let num_s = two.mul_add_portable(v12 - m1 * m2, c2);
        let den_s = v1 + (v22 - m2 * m2) + c2;
        let nv = (one - num_m * num_s / den_s).max(zero).to_array();
        accum_f64x4_diff!(token, nv, &old_c[i], d1_v, d4_v);
    }
    let mut d1 = d1_v.reduce_add();
    let mut d4 = d4_v.reduce_add();
    for i in 0..mu2_r.len() {
        let m2 = mu2_r[i];
        let m1 = mu1_r[i];
        let dm = m1 - m2;
        let num_m = (-dm).mul_add(dm, 1.0);
        let num_s = 2.0 * (s12_r[i] - m1 * m2) + K_C2;
        let den_s = v1_r[i] + (s22_r[i] - m2 * m2) + K_C2;
        let a = f64::from((1.0f32 - num_m * num_s / den_s).max(0.0));
        let b = f64::from(old_r[i]);
        d1 += a - b;
        d4 += to_4th(a) - to_4th(b);
    }
    (d1, d4)
}

#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn eval_edge_row<
    Token: magetypes::simd::backends::F32x8Backend + magetypes::simd::backends::F64x4Backend,
>(
    token: Token,
    mu2: &[f32],
    mu1: &[f32],
    xyb2: &[f32],
    xyb1: &[f32],
    old_art: &[f32],
    old_det: &[f32],
    do_art: bool,
    do_det: bool,
) -> ((f64, f64), (f64, f64)) {
    let n = mu2.len();
    let (mu2_c, mu2_r) = mu2[..n].as_chunks::<8>();
    let (mu1_c, mu1_r) = mu1[..n].as_chunks::<8>();
    let (x2_c, x2_r) = xyb2[..n].as_chunks::<8>();
    let (x1_c, x1_r) = xyb1[..n].as_chunks::<8>();
    let zero = magetypes::simd::generic::f32x8::<Token>::zero_t(token);
    let one = magetypes::simd::generic::f32x8::<Token>::splat_t(token, 1.0);
    let mut a1_v = magetypes::simd::generic::f64x4::<Token>::zero_t(token);
    let mut a4_v = magetypes::simd::generic::f64x4::<Token>::zero_t(token);
    let mut l1_v = magetypes::simd::generic::f64x4::<Token>::zero_t(token);
    let mut l4_v = magetypes::simd::generic::f64x4::<Token>::zero_t(token);
    if do_art && do_det {
        let (oa_c, _) = old_art[..n].as_chunks::<8>();
        let (od_c, _) = old_det[..n].as_chunks::<8>();
        for i in 0..mu2_c.len() {
            let m2 = magetypes::simd::generic::f32x8::<Token>::from_array_t(token, mu2_c[i]);
            let m1 = magetypes::simd::generic::f32x8::<Token>::from_array_t(token, mu1_c[i]);
            let e2 =
                (magetypes::simd::generic::f32x8::<Token>::from_array_t(token, x2_c[i]) - m2).abs();
            let e1 =
                (magetypes::simd::generic::f32x8::<Token>::from_array_t(token, x1_c[i]) - m1).abs();
            let d = (one + e2) / (one + e1) - one;
            let nv_a = d.max(zero).to_array();
            accum_f64x4_diff!(token, nv_a, &oa_c[i], a1_v, a4_v);
            let nv_l = (-d).max(zero).to_array();
            accum_f64x4_diff!(token, nv_l, &od_c[i], l1_v, l4_v);
        }
    } else if do_art {
        let (oa_c, _) = old_art[..n].as_chunks::<8>();
        for i in 0..mu2_c.len() {
            let m2 = magetypes::simd::generic::f32x8::<Token>::from_array_t(token, mu2_c[i]);
            let m1 = magetypes::simd::generic::f32x8::<Token>::from_array_t(token, mu1_c[i]);
            let e2 =
                (magetypes::simd::generic::f32x8::<Token>::from_array_t(token, x2_c[i]) - m2).abs();
            let e1 =
                (magetypes::simd::generic::f32x8::<Token>::from_array_t(token, x1_c[i]) - m1).abs();
            let d = (one + e2) / (one + e1) - one;
            let nv_a = d.max(zero).to_array();
            accum_f64x4_diff!(token, nv_a, &oa_c[i], a1_v, a4_v);
        }
    } else if do_det {
        let (od_c, _) = old_det[..n].as_chunks::<8>();
        for i in 0..mu2_c.len() {
            let m2 = magetypes::simd::generic::f32x8::<Token>::from_array_t(token, mu2_c[i]);
            let m1 = magetypes::simd::generic::f32x8::<Token>::from_array_t(token, mu1_c[i]);
            let e2 =
                (magetypes::simd::generic::f32x8::<Token>::from_array_t(token, x2_c[i]) - m2).abs();
            let e1 =
                (magetypes::simd::generic::f32x8::<Token>::from_array_t(token, x1_c[i]) - m1).abs();
            let d = (one + e2) / (one + e1) - one;
            let nv_l = (-d).max(zero).to_array();
            accum_f64x4_diff!(token, nv_l, &od_c[i], l1_v, l4_v);
        }
    }
    let mut a1 = a1_v.reduce_add();
    let mut a4 = a4_v.reduce_add();
    let mut l1 = l1_v.reduce_add();
    let mut l4 = l4_v.reduce_add();
    let full = n & !7;
    for i in 0..mu2_r.len() {
        let d =
            (1.0f32 + (x2_r[i] - mu2_r[i]).abs()) / (1.0f32 + (x1_r[i] - mu1_r[i]).abs()) - 1.0f32;
        if do_art {
            let a = f64::from(d.max(0.0));
            let b = f64::from(old_art[full + i]);
            a1 += a - b;
            a4 += to_4th(a) - to_4th(b);
        }
        if do_det {
            let a = f64::from((-d).max(0.0));
            let b = f64::from(old_det[full + i]);
            l1 += a - b;
            l4 += to_4th(a) - to_4th(b);
        }
    }
    ((a1, a4), (l1, l4))
}

#[magetypes(v3, neon, wasm128, scalar)]
fn eval_patch_inner(
    token: Token,
    reference: &RefData,
    scales: &mut [ScaleState],
    rect: Rect,
    scratch: &mut EvalScratch,
) -> f64 {
    type f32x8 = magetypes::simd::generic::f32x8<Token>;
    type i32x8 = magetypes::simd::generic::i32x8<Token>;

    let n_scales = scales.len();
    let mut cur_rect = rect;
    let mut use_a = true;
    let mut total_weighted = 0.0f64;

    for s in 0..n_scales {
        let scale = &mut scales[s];
        let rs = &reference.scales[s];
        let (sw, sh) = (scale.w, scale.h);
        let rw = cur_rect.width();
        let rh = cur_rect.height();
        let r_area = rw * rh;

        let cur_rgb: &[Vec<f32>; 3] = if use_a {
            &scratch.rgb_a
        } else {
            &scratch.rgb_b
        };
        for c in 0..3 {
            if scratch.xyb[c].len() < r_area {
                scratch.xyb[c].resize(r_area, 0.0);
            }
        }
        {
            let m00 = f32x8::splat_t(token, M00);
            let m01 = f32x8::splat_t(token, M01);
            let m02 = f32x8::splat_t(token, M02);
            let m10 = f32x8::splat_t(token, M10);
            let m11 = f32x8::splat_t(token, M11);
            let m12 = f32x8::splat_t(token, M12);
            let m20 = f32x8::splat_t(token, M20);
            let m21 = f32x8::splat_t(token, M21);
            let m22 = f32x8::splat_t(token, M22);
            let bias = f32x8::splat_t(token, BIAS);
            let add_bias = f32x8::splat_t(token, NEG_CBRT_BIAS);
            let zero = f32x8::zero_t(token);
            let half = f32x8::splat_t(token, 0.5);
            let c14 = f32x8::splat_t(token, 14.0);
            let c042 = f32x8::splat_t(token, 0.42);
            let c001 = f32x8::splat_t(token, 0.01);
            let c055 = f32x8::splat_t(token, 0.55);
            let rw_full = rw & !7;
            for dy in 0..rh {
                let off = dy * rw;
                let r_row = &cur_rgb[0][off..off + rw];
                let g_row = &cur_rgb[1][off..off + rw];
                let b_row = &cur_rgb[2][off..off + rw];
                let (x0, rest) = scratch.xyb.split_at_mut(1);
                let (y0, b0) = rest.split_at_mut(1);
                let xo = &mut x0[0][off..off + rw];
                let yo = &mut y0[0][off..off + rw];
                let bo = &mut b0[0][off..off + rw];
                let mut i = 0;
                while i < rw_full {
                    let rv = f32x8::from_slice_t(token, &r_row[i..i + 8]);
                    let gv = f32x8::from_slice_t(token, &g_row[i..i + 8]);
                    let bv = f32x8::from_slice_t(token, &b_row[i..i + 8]);
                    let mx0 = m00.mul_add_portable(
                        rv,
                        m01.mul_add_portable(gv, m02.mul_add_portable(bv, bias)),
                    );
                    let mx1 = m10.mul_add_portable(
                        rv,
                        m11.mul_add_portable(gv, m12.mul_add_portable(bv, bias)),
                    );
                    let mx2 = m20.mul_add_portable(
                        rv,
                        m21.mul_add_portable(gv, m22.mul_add_portable(bv, bias)),
                    );
                    let m0 = cube_root_and_add_x8!(token, mx0.max(zero), add_bias);
                    let m1 = cube_root_and_add_x8!(token, mx1.max(zero), add_bias);
                    let m2 = cube_root_and_add_x8!(token, mx2.max(zero), add_bias);
                    let x = half * (m0 - m1);
                    let y = half * (m0 + m1);
                    xo[i..i + 8].copy_from_slice(&(x * c14 + c042).to_array());
                    yo[i..i + 8].copy_from_slice(&(y + c001).to_array());
                    bo[i..i + 8].copy_from_slice(&((m2 - y) + c055).to_array());
                    i += 8;
                }
                while i < rw {
                    let px = linear_rgb_to_xyb_pixel([r_row[i], g_row[i], b_row[i]]);
                    xo[i] = px[0];
                    yo[i] = px[1];
                    bo[i] = px[2];
                    i += 1;
                }
            }
        }

        let blurred = cur_rect.expand(RADIUS, sw, sh);
        let bw = blurred.width();
        if scratch.zeros.len() < bw {
            scratch.zeros.resize(bw, 0.0);
        }
        if scratch.cand_xyb_row.len() < bw {
            scratch.cand_xyb_row.resize(bw, 0.0);
        }
        if scratch.row_mu2.len() < bw {
            scratch.row_mu2.resize(bw, 0.0);
        }
        if scratch.row_s22.len() < bw {
            scratch.row_s22.resize(bw, 0.0);
        }
        if scratch.row_s12.len() < bw {
            scratch.row_s12.resize(bw, 0.0);
        }

        let inv_n = 1.0 / (sw * sh) as f64;
        let p_len = bw + 2 * RADIUS;
        if scratch.pad.len() < p_len {
            scratch.pad.resize(p_len, 0.0);
        }
        let src_x0 = blurred.x0.saturating_sub(RADIUS);
        let src_x1 = (blurred.x1 + RADIUS).min(sw);
        let left_pad = RADIUS.saturating_sub(blurred.x0);
        let copy_len = src_x1 - src_x0;
        if scratch.tmp_sq.len() < p_len {
            scratch.tmp_sq.resize(p_len, 0.0);
        }
        if scratch.tmp_cr.len() < p_len {
            scratch.tmp_cr.resize(p_len, 0.0);
        }

        for c in 0..3 {
            let rc = &rs.channels[c];
            let mp = moment_planes(rc.active);
            if mp == 0 {
                continue;
            }
            let filt = &mut scale.filtered[c];
            let h_top0 = blurred.y0.saturating_sub(RADIUS);
            let h_bot1 = (blurred.y1 + RADIUS).min(sh);
            for y in h_top0..cur_rect.y0 {
                filt.ensure_row(
                    y,
                    blurred.x0..blurred.x1,
                    &scale.xyb[c],
                    &rc.xyb1,
                    &mut scratch.pad,
                    &mut scratch.tmp_sq,
                    &mut scratch.tmp_cr,
                );
            }
            let defer_bottom = h_bot1.saturating_sub(h_top0) > ROW_SLOTS;
            if !defer_bottom {
                for y in cur_rect.y1..h_bot1 {
                    filt.ensure_row(
                        y,
                        blurred.x0..blurred.x1,
                        &scale.xyb[c],
                        &rc.xyb1,
                        &mut scratch.pad,
                        &mut scratch.tmp_sq,
                        &mut scratch.tmp_cr,
                    );
                }
            }
            let mut bottom_ensured = !defer_bottom;

            let dirty_h_len = rh * bw;
            for p in 0..mp {
                if scratch.dirty_h[p].len() < dirty_h_len {
                    scratch.dirty_h[p].resize(dirty_h_len, 0.0);
                }
            }
            let p_mu = &mut scratch.pad[..p_len];
            let p_sq = &mut scratch.tmp_sq[..p_len];
            let p_cr = &mut scratch.tmp_cr[..p_len];
            p_mu[..left_pad].fill(0.0);
            p_mu[left_pad + copy_len..p_len].fill(0.0);
            if mp == 3 {
                p_sq[..left_pad].fill(0.0);
                p_sq[left_pad + copy_len..p_len].fill(0.0);
                p_cr[..left_pad].fill(0.0);
                p_cr[left_pad + copy_len..p_len].fill(0.0);
            }
            let copy_full = copy_len & !7;
            let left_old = cur_rect.x0 - src_x0;
            let right_start = left_old + rw;
            for dy in 0..rh {
                let y = cur_rect.y0 + dy;
                let off = y * sw;
                let mix = &mut p_mu[left_pad..left_pad + copy_len];
                if left_old > 0 {
                    mix[..left_old].copy_from_slice(&scale.xyb[c][off + src_x0..off + cur_rect.x0]);
                }
                mix[left_old..right_start].copy_from_slice(&scratch.xyb[c][dy * rw..(dy + 1) * rw]);
                if copy_len > right_start {
                    mix[right_start..copy_len]
                        .copy_from_slice(&scale.xyb[c][off + cur_rect.x1..off + src_x1]);
                }
                blur9_h_slice(token, p_mu, &mut scratch.dirty_h[0][dy * bw..(dy + 1) * bw]);

                if mp == 3 {
                    let mix_ro = &p_mu[left_pad..left_pad + copy_len];
                    let r_src = &rc.xyb1[off + src_x0..off + src_x1];
                    let sq = &mut p_sq[left_pad..left_pad + copy_len];
                    let cr = &mut p_cr[left_pad..left_pad + copy_len];
                    let mut j = 0;
                    while j < copy_full {
                        let t = f32x8::from_slice_t(token, &mix_ro[j..j + 8]);
                        let r = f32x8::from_slice_t(token, &r_src[j..j + 8]);
                        sq[j..j + 8].copy_from_slice(&(t * t).to_array());
                        cr[j..j + 8].copy_from_slice(&(t * r).to_array());
                        j += 8;
                    }
                    while j < copy_len {
                        let t = mix_ro[j];
                        sq[j] = t * t;
                        cr[j] = t * r_src[j];
                        j += 1;
                    }
                    blur9_h_slice(token, p_sq, &mut scratch.dirty_h[1][dy * bw..(dy + 1) * bw]);
                    blur9_h_slice(token, p_cr, &mut scratch.dirty_h[2][dy * bw..(dy + 1) * bw]);
                }
            }

            let active = rc.active;
            let need_edge = active[1] || active[2];
            let mut sums = scale.sums[c];
            let (mut d1, mut d4) = (0.0f64, 0.0f64);
            let (mut a1, mut a4) = (0.0f64, 0.0f64);
            let (mut l1, mut l4) = (0.0f64, 0.0f64);

            let z = &scratch.zeros[..bw];
            let cand_row = &mut scratch.cand_xyb_row[..bw];
            let row_mu2 = &mut scratch.row_mu2[..bw];
            let row_s22 = &mut scratch.row_s22[..bw];
            let row_s12 = &mut scratch.row_s12[..bw];

            if !defer_bottom {
                let filt_ro: &FilteredRows = &*filt;
                let dirty0 = &scratch.dirty_h[0][..];
                let dirty1 = &scratch.dirty_h[1][..];
                let dirty2 = &scratch.dirty_h[2][..];
                let resolve_1 = |iy: isize| -> &[f32] {
                    if iy < 0 || iy >= sh as isize {
                        z
                    } else {
                        let uy = iy as usize;
                        if uy >= cur_rect.y0 && uy < cur_rect.y1 {
                            let dy = uy - cur_rect.y0;
                            &dirty0[dy * bw..(dy + 1) * bw]
                        } else {
                            &filt_ro.row_plane(uy, 0)[blurred.x0..blurred.x1]
                        }
                    }
                };
                let resolve_3 = |iy: isize| -> (&[f32], &[f32], &[f32]) {
                    if iy < 0 || iy >= sh as isize {
                        (z, z, z)
                    } else {
                        let uy = iy as usize;
                        if uy >= cur_rect.y0 && uy < cur_rect.y1 {
                            let dy = uy - cur_rect.y0;
                            (
                                &dirty0[dy * bw..(dy + 1) * bw],
                                &dirty1[dy * bw..(dy + 1) * bw],
                                &dirty2[dy * bw..(dy + 1) * bw],
                            )
                        } else {
                            (
                                &filt_ro.row_plane(uy, 0)[blurred.x0..blurred.x1],
                                &filt_ro.row_plane(uy, 1)[blurred.x0..blurred.x1],
                                &filt_ro.row_plane(uy, 2)[blurred.x0..blurred.x1],
                            )
                        }
                    }
                };
                let y_start = blurred.y0 as isize - RADIUS as isize;
                if mp == 3 {
                    let mut m_rows = [z; TAPS];
                    let mut s2_rows = [z; TAPS];
                    let mut s12_rows = [z; TAPS];
                    for k in 0..TAPS {
                        let (r0, r1, r2) = resolve_3(y_start + k as isize);
                        m_rows[k] = r0;
                        s2_rows[k] = r1;
                        s12_rows[k] = r2;
                    }
                    for y in blurred.y0..blurred.y1 {
                        let off = y * sw + blurred.x0;
                        let mu1_row = &rc.mu1[off..off + bw];
                        blur9_v_slice(token, m_rows, row_mu2);
                        blur9_v_slice(token, s2_rows, row_s22);
                        blur9_v_slice(token, s12_rows, row_s12);
                        let (rd1, rd4) = eval_ssim_row_3(
                            token,
                            row_mu2,
                            row_s22,
                            row_s12,
                            mu1_row,
                            &rc.s11[off..off + bw],
                            &scale.maps[c][0][off..off + bw],
                        );
                        d1 += rd1;
                        d4 += rd4;
                        if need_edge {
                            let xyb1_row = &rc.xyb1[off..off + bw];
                            let xyb2_row: &[f32] = if y >= cur_rect.y0 && y < cur_rect.y1 {
                                let dy = y - cur_rect.y0;
                                let left_o = cur_rect.x0 - blurred.x0;
                                if left_o > 0 {
                                    cand_row[..left_o]
                                        .copy_from_slice(&scale.xyb[c][off..off + left_o]);
                                }
                                cand_row[left_o..left_o + rw]
                                    .copy_from_slice(&scratch.xyb[c][dy * rw..(dy + 1) * rw]);
                                let r_start = left_o + rw;
                                if bw > r_start {
                                    cand_row[r_start..bw]
                                        .copy_from_slice(&scale.xyb[c][off + r_start..off + bw]);
                                }
                                cand_row
                            } else {
                                &scale.xyb[c][off..off + bw]
                            };
                            let old_art = if active[1] {
                                &scale.maps[c][1][off..off + bw]
                            } else {
                                z
                            };
                            let old_det = if active[2] {
                                &scale.maps[c][2][off..off + bw]
                            } else {
                                z
                            };
                            let ((ra1, ra4), (rl1, rl4)) = eval_edge_row(
                                token, row_mu2, mu1_row, xyb2_row, xyb1_row, old_art, old_det,
                                active[1], active[2],
                            );
                            a1 += ra1;
                            a4 += ra4;
                            l1 += rl1;
                            l4 += rl4;
                        }
                        if y + 1 < blurred.y1 {
                            m_rows.copy_within(1..TAPS, 0);
                            s2_rows.copy_within(1..TAPS, 0);
                            s12_rows.copy_within(1..TAPS, 0);
                            let (r0, r1, r2) = resolve_3((y + 1 + RADIUS) as isize);
                            m_rows[TAPS - 1] = r0;
                            s2_rows[TAPS - 1] = r1;
                            s12_rows[TAPS - 1] = r2;
                        }
                    }
                } else {
                    let mut m_rows = [z; TAPS];
                    for k in 0..TAPS {
                        m_rows[k] = resolve_1(y_start + k as isize);
                    }
                    for y in blurred.y0..blurred.y1 {
                        let off = y * sw + blurred.x0;
                        let mu1_row = &rc.mu1[off..off + bw];
                        blur9_v_slice(token, m_rows, row_mu2);
                        if need_edge {
                            let xyb1_row = &rc.xyb1[off..off + bw];
                            let xyb2_row: &[f32] = if y >= cur_rect.y0 && y < cur_rect.y1 {
                                let dy = y - cur_rect.y0;
                                let left_o = cur_rect.x0 - blurred.x0;
                                if left_o > 0 {
                                    cand_row[..left_o]
                                        .copy_from_slice(&scale.xyb[c][off..off + left_o]);
                                }
                                cand_row[left_o..left_o + rw]
                                    .copy_from_slice(&scratch.xyb[c][dy * rw..(dy + 1) * rw]);
                                let r_start = left_o + rw;
                                if bw > r_start {
                                    cand_row[r_start..bw]
                                        .copy_from_slice(&scale.xyb[c][off + r_start..off + bw]);
                                }
                                cand_row
                            } else {
                                &scale.xyb[c][off..off + bw]
                            };
                            let old_art = if active[1] {
                                &scale.maps[c][1][off..off + bw]
                            } else {
                                z
                            };
                            let old_det = if active[2] {
                                &scale.maps[c][2][off..off + bw]
                            } else {
                                z
                            };
                            let ((ra1, ra4), (rl1, rl4)) = eval_edge_row(
                                token, row_mu2, mu1_row, xyb2_row, xyb1_row, old_art, old_det,
                                active[1], active[2],
                            );
                            a1 += ra1;
                            a4 += ra4;
                            l1 += rl1;
                            l4 += rl4;
                        }
                        if y + 1 < blurred.y1 {
                            m_rows.copy_within(1..TAPS, 0);
                            m_rows[TAPS - 1] = resolve_1((y + 1 + RADIUS) as isize);
                        }
                    }
                }
            } else {
                for y in blurred.y0..blurred.y1 {
                    if !bottom_ensured && y + RADIUS >= cur_rect.y1 {
                        for by in cur_rect.y1..h_bot1 {
                            filt.ensure_row(
                                by,
                                blurred.x0..blurred.x1,
                                &scale.xyb[c],
                                &rc.xyb1,
                                &mut scratch.pad,
                                &mut scratch.tmp_sq,
                                &mut scratch.tmp_cr,
                            );
                        }
                        bottom_ensured = true;
                    }
                    let off = y * sw + blurred.x0;
                    let mu1_row = &rc.mu1[off..off + bw];

                    let mut m_rows = [z; TAPS];
                    for k in 0..TAPS {
                        let iy = y as isize + k as isize - RADIUS as isize;
                        if iy >= 0 && iy < sh as isize {
                            let uy = iy as usize;
                            m_rows[k] = if uy >= cur_rect.y0 && uy < cur_rect.y1 {
                                let dy = uy - cur_rect.y0;
                                &scratch.dirty_h[0][dy * bw..(dy + 1) * bw]
                            } else {
                                &filt.row_plane(uy, 0)[blurred.x0..blurred.x1]
                            };
                        }
                    }
                    blur9_v_slice(token, m_rows, row_mu2);

                    if mp == 3 {
                        let mut s2_rows = [z; TAPS];
                        let mut s12_rows = [z; TAPS];
                        for k in 0..TAPS {
                            let iy = y as isize + k as isize - RADIUS as isize;
                            if iy >= 0 && iy < sh as isize {
                                let uy = iy as usize;
                                if uy >= cur_rect.y0 && uy < cur_rect.y1 {
                                    let dy = uy - cur_rect.y0;
                                    s2_rows[k] = &scratch.dirty_h[1][dy * bw..(dy + 1) * bw];
                                    s12_rows[k] = &scratch.dirty_h[2][dy * bw..(dy + 1) * bw];
                                } else {
                                    s2_rows[k] = &filt.row_plane(uy, 1)[blurred.x0..blurred.x1];
                                    s12_rows[k] = &filt.row_plane(uy, 2)[blurred.x0..blurred.x1];
                                }
                            }
                        }
                        blur9_v_slice(token, s2_rows, row_s22);
                        blur9_v_slice(token, s12_rows, row_s12);

                        let (rd1, rd4) = eval_ssim_row_3(
                            token,
                            row_mu2,
                            row_s22,
                            row_s12,
                            mu1_row,
                            &rc.s11[off..off + bw],
                            &scale.maps[c][0][off..off + bw],
                        );
                        d1 += rd1;
                        d4 += rd4;
                    }

                    if need_edge {
                        let xyb1_row = &rc.xyb1[off..off + bw];
                        let xyb2_row: &[f32] = if y >= cur_rect.y0 && y < cur_rect.y1 {
                            let dy = y - cur_rect.y0;
                            let left_o = cur_rect.x0 - blurred.x0;
                            if left_o > 0 {
                                cand_row[..left_o]
                                    .copy_from_slice(&scale.xyb[c][off..off + left_o]);
                            }
                            cand_row[left_o..left_o + rw]
                                .copy_from_slice(&scratch.xyb[c][dy * rw..(dy + 1) * rw]);
                            let r_start = left_o + rw;
                            if bw > r_start {
                                cand_row[r_start..bw]
                                    .copy_from_slice(&scale.xyb[c][off + r_start..off + bw]);
                            }
                            cand_row
                        } else {
                            &scale.xyb[c][off..off + bw]
                        };
                        let old_art = if active[1] {
                            &scale.maps[c][1][off..off + bw]
                        } else {
                            z
                        };
                        let old_det = if active[2] {
                            &scale.maps[c][2][off..off + bw]
                        } else {
                            z
                        };
                        let ((ra1, ra4), (rl1, rl4)) = eval_edge_row(
                            token, row_mu2, mu1_row, xyb2_row, xyb1_row, old_art, old_det,
                            active[1], active[2],
                        );
                        a1 += ra1;
                        a4 += ra4;
                        l1 += rl1;
                        l4 += rl4;
                    }
                }
            }

            if active[0] {
                sums[0].0 += d1;
                sums[0].1 += d4;
            }
            if active[1] {
                sums[1].0 += a1;
                sums[1].1 += a4;
            }
            if active[2] {
                sums[2].0 += l1;
                sums[2].1 += l4;
            }

            let base = weight_base(c, s, n_scales);
            for m in 0..3 {
                if active[m] {
                    let s1 = (sums[m].0 * inv_n).max(0.0);
                    let s4 = (sums[m].1 * inv_n).max(0.0).sqrt().sqrt();
                    total_weighted += WEIGHT[base + m] * s1 + WEIGHT[base + 3 + m] * s4;
                }
            }
        }

        if s + 1 < n_scales {
            let ns = &reference.scales[s + 1];
            let next_rect = cur_rect.half(ns.w, ns.h);
            let nrw = next_rect.width();
            let nrh = next_rect.height();
            let (src_rgb, dst_rgb) = if use_a {
                (&scratch.rgb_a, &mut scratch.rgb_b)
            } else {
                (&scratch.rgb_b, &mut scratch.rgb_a)
            };
            let ix0 = cur_rect.x0.div_ceil(2).max(next_rect.x0).min(next_rect.x1);
            let ix1 = (cur_rect.x1 / 2).max(ix0).min(next_rect.x1);
            let iy0 = cur_rect.y0.div_ceil(2).max(next_rect.y0).min(next_rect.y1);
            let iy1 = (cur_rect.y1 / 2).max(iy0).min(next_rect.y1);
            for c in 0..3 {
                dst_rgb[c].resize(nrw * nrh, 0.0);
                let base_plane = &scales[s].rgb[c];
                let patch_plane = &src_rgb[c];
                for oy in next_rect.y0..next_rect.y1 {
                    let y0 = (2 * oy).min(sh - 1);
                    let y1 = (2 * oy + 1).min(sh - 1);
                    let dy = oy - next_rect.y0;
                    let out_row = &mut dst_rgb[c][dy * nrw..(dy + 1) * nrw];
                    if oy >= iy0 && oy < iy1 && ix0 < ix1 {
                        let py0 = &patch_plane[(y0 - cur_rect.y0) * rw..];
                        let py1 = &patch_plane[(y1 - cur_rect.y0) * rw..];
                        for ox in next_rect.x0..ix0 {
                            let x0 = (2 * ox).min(sw - 1);
                            let x1 = (2 * ox + 1).min(sw - 1);
                            let s00 = if x0 >= cur_rect.x0 {
                                py0[x0 - cur_rect.x0]
                            } else {
                                base_plane[y0 * sw + x0]
                            };
                            let s10 = if x1 >= cur_rect.x0 && x1 < cur_rect.x1 {
                                py0[x1 - cur_rect.x0]
                            } else {
                                base_plane[y0 * sw + x1]
                            };
                            let s01 = if x0 >= cur_rect.x0 {
                                py1[x0 - cur_rect.x0]
                            } else {
                                base_plane[y1 * sw + x0]
                            };
                            let s11 = if x1 >= cur_rect.x0 && x1 < cur_rect.x1 {
                                py1[x1 - cur_rect.x0]
                            } else {
                                base_plane[y1 * sw + x1]
                            };
                            out_row[ox - next_rect.x0] = if x0 == x1 {
                                (s00 + s01) * 0.5
                            } else {
                                (s00 + s10 + s01 + s11) * 0.25
                            };
                        }
                        let p_off = 2 * ix0 - cur_rect.x0;
                        let o_off = ix0 - next_rect.x0;
                        let count = ix1 - ix0;
                        let r0 = &py0[p_off..p_off + 2 * count];
                        let r1 = &py1[p_off..p_off + 2 * count];
                        let dst_int = &mut out_row[o_off..o_off + count];
                        for k in 0..count {
                            dst_int[k] =
                                (r0[2 * k] + r0[2 * k + 1] + r1[2 * k] + r1[2 * k + 1]) * 0.25;
                        }
                        for ox in ix1..next_rect.x1 {
                            let x0 = (2 * ox).min(sw - 1);
                            let x1 = (2 * ox + 1).min(sw - 1);
                            let s00 = if x0 >= cur_rect.x0 && x0 < cur_rect.x1 {
                                py0[x0 - cur_rect.x0]
                            } else {
                                base_plane[y0 * sw + x0]
                            };
                            let s10 = if x1 >= cur_rect.x0 && x1 < cur_rect.x1 {
                                py0[x1 - cur_rect.x0]
                            } else {
                                base_plane[y0 * sw + x1]
                            };
                            let s01 = if x0 >= cur_rect.x0 && x0 < cur_rect.x1 {
                                py1[x0 - cur_rect.x0]
                            } else {
                                base_plane[y1 * sw + x0]
                            };
                            let s11 = if x1 >= cur_rect.x0 && x1 < cur_rect.x1 {
                                py1[x1 - cur_rect.x0]
                            } else {
                                base_plane[y1 * sw + x1]
                            };
                            out_row[ox - next_rect.x0] = if x0 == x1 {
                                (s00 + s01) * 0.5
                            } else {
                                (s00 + s10 + s01 + s11) * 0.25
                            };
                        }
                    } else {
                        let y0_in = y0 >= cur_rect.y0 && y0 < cur_rect.y1;
                        let y1_in = y1 >= cur_rect.y0 && y1 < cur_rect.y1;
                        for ox in next_rect.x0..next_rect.x1 {
                            let x0 = (2 * ox).min(sw - 1);
                            let x1 = (2 * ox + 1).min(sw - 1);
                            let x0_in = x0 >= cur_rect.x0 && x0 < cur_rect.x1;
                            let x1_in = x1 >= cur_rect.x0 && x1 < cur_rect.x1;
                            let s00 = if y0_in && x0_in {
                                patch_plane[(y0 - cur_rect.y0) * rw + (x0 - cur_rect.x0)]
                            } else {
                                base_plane[y0 * sw + x0]
                            };
                            let s10 = if y0_in && x1_in {
                                patch_plane[(y0 - cur_rect.y0) * rw + (x1 - cur_rect.x0)]
                            } else {
                                base_plane[y0 * sw + x1]
                            };
                            let s01 = if y1_in && x0_in {
                                patch_plane[(y1 - cur_rect.y0) * rw + (x0 - cur_rect.x0)]
                            } else {
                                base_plane[y1 * sw + x0]
                            };
                            let s11 = if y1_in && x1_in {
                                patch_plane[(y1 - cur_rect.y0) * rw + (x1 - cur_rect.x0)]
                            } else {
                                base_plane[y1 * sw + x1]
                            };
                            out_row[ox - next_rect.x0] = if x0 == x1 {
                                (s00 + s01) * 0.5
                            } else {
                                (s00 + s10 + s01 + s11) * 0.25
                            };
                        }
                    }
                }
            }
            cur_rect = next_rect;
            use_a = !use_a;
        }
    }

    total_weighted
}
#[inline]
fn scratch_needs_xyb(rs: &RefScale) -> bool {
    rs.channels.iter().any(|c| moment_planes(c.active) > 0)
}

#[cfg(feature = "zenpsy")]
pub(crate) mod plan {
    use super::{
        MAX_SCALES, RADIUS, ROW_SLOTS, Rect, RefData, RefScale, ScaleState, active_maps,
        moment_planes,
    };

    const F32_BYTES: u64 = size_of::<f32>() as u64;
    /// Rust `RawVec::MIN_NON_ZERO_CAP` for 4-byte `f32` elements.
    const F32_MIN_CAP: u64 = 4;

    #[inline]
    fn f32_vec_bytes(len: u64) -> Option<u64> {
        if len == 0 {
            Some(0)
        } else {
            len.max(F32_MIN_CAP).checked_mul(F32_BYTES)
        }
    }

    #[inline]
    fn f32_exact_bytes(len: u64) -> Option<u64> {
        len.checked_mul(F32_BYTES)
    }

    #[inline]
    fn grow_f32_cap(cur: u64, needed: u64) -> u64 {
        if needed <= cur {
            cur
        } else if cur == 0 {
            needed.max(F32_MIN_CAP)
        } else {
            needed.max(cur.saturating_mul(2)).max(F32_MIN_CAP)
        }
    }

    /// Exact active scale pyramid dimensions matching `IncrementalRef::new_strided`
    /// and `IncrementalRef::validate_region`.
    pub(crate) fn scale_dims(
        w: u64,
        h: u64,
        cap_scales: usize,
    ) -> ([(u64, u64); MAX_SCALES], usize) {
        let mut dims = [(0u64, 0u64); MAX_SCALES];
        let mut n = 0usize;
        let (mut cw, mut ch) = (w, h);
        let (mut gw, mut gh) = (w, h);
        let limit = MAX_SCALES.min(cap_scales);
        for slot in dims.iter_mut().take(limit) {
            if n > 0 && (gw < 8 || gh < 8) {
                break;
            }
            *slot = (cw, ch);
            n += 1;
            gw = cw;
            gh = ch;
            cw = cw.div_ceil(2);
            ch = ch.div_ceil(2);
        }
        (dims, n)
    }

    #[inline]
    fn ref_channel_needs(c: usize, s: usize, n_scales: usize) -> (bool, bool) {
        let active = active_maps(c, s, n_scales);
        let mut need_xyb_mu = moment_planes(active) > 0;
        let mut need_s11 = active[0];
        for rn in (s + 1)..n_scales {
            let ra = active_maps(c, s, rn);
            if moment_planes(ra) > 0 {
                need_xyb_mu = true;
            }
            if ra[0] {
                need_s11 = true;
            }
        }
        (need_xyb_mu, need_s11)
    }

    /// Exact `(prepare_peak_planar, retained)` bytes for `IncrementalRef::new_strided`.
    pub(crate) fn prepare_ref_bytes(w: u64, h: u64) -> Option<(u64, u64)> {
        let (dims, n_scales) = scale_dims(w, h, MAX_SCALES);
        let npix0 = w.checked_mul(h)?;
        let arc_header = (2 * size_of::<usize>() + size_of::<RefData>()) as u64;
        let scales_vec = (n_scales as u64).checked_mul(size_of::<RefScale>() as u64)?;
        let dims_vec = (MAX_SCALES as u64).checked_mul(size_of::<(usize, usize)>() as u64)?;
        let h_buf = f32_exact_bytes(npix0)?;
        let sq_buf = f32_exact_bytes(npix0)?;
        let pad = f32_exact_bytes(w.checked_add(2 * RADIUS as u64)?)?;
        let base_temps = dims_vec
            .checked_add(scales_vec)?
            .checked_add(h_buf)?
            .checked_add(sq_buf)?
            .checked_add(pad)?;

        let mut retained_planes = 0u64;
        let mut cur_lin = 0u64;
        let mut peak = base_temps;

        for (s, &(sw, sh)) in dims[..n_scales].iter().enumerate() {
            let npix = sw.checked_mul(sh)?;
            let plane = f32_exact_bytes(npix)?;
            let next_lin = if s + 1 < n_scales {
                let (nw, nh) = dims[s + 1];
                f32_exact_bytes(nw.checked_mul(nh)?)?.checked_mul(3)?
            } else {
                0
            };
            // `xyb` starts as 3 allocated planes; channels with `need_xyb_mu`
            // move `xyb[c]` into `xyb1`, inactive channels stay until end of scale.
            let mut live = base_temps
                .checked_add(retained_planes)?
                .checked_add(cur_lin)?
                .checked_add(next_lin)?
                .checked_add(plane.checked_mul(3)?)?;
            peak = peak.max(live);

            for c in 0..3 {
                let (need_xyb_mu, need_s11) = ref_channel_needs(c, s, n_scales);
                if need_xyb_mu {
                    // `xyb[c]` moved into `xyb1` (+0); allocate `mu1` (+1 plane).
                    // `blur9_full_plane` also allocates a temporary `zeros: Vec<f32>` of len `sw`.
                    let zeros_row = f32_exact_bytes(sw)?;
                    live = live.checked_add(plane)?;
                    peak = peak.max(live.checked_add(zeros_row)?);
                    retained_planes = retained_planes.checked_add(plane.checked_mul(2)?)?;
                    if need_s11 {
                        live = live.checked_add(plane)?;
                        peak = peak.max(live.checked_add(zeros_row)?);
                        retained_planes = retained_planes.checked_add(plane)?;
                    }
                }
            }
            cur_lin = next_lin;
        }

        // `Arc::new(RefData)` runs while `dims`, `h_buf`, `sq_buf`, `pad` are still live.
        let at_return = base_temps
            .checked_add(retained_planes)?
            .checked_add(arc_header)?;
        peak = peak.max(at_return);

        let retained = arc_header
            .checked_add(scales_vec)?
            .checked_add(retained_planes)?;
        Some((peak, retained))
    }

    /// Exact `CompareScratch` heap bytes `(first_call, steady_state_retained)`
    /// for `compare_region_strided_into_impl`.
    ///
    /// For `n_scales == 2`, call #1 allocates `lin_next` (`3 * npix1`) and
    /// swaps it into `lin_cur`, so call #2 allocates `lin_next` a second time
    /// before steady state becomes zero-allocation (`first_call < steady_state`).
    /// For `n_scales != 2`, `first_call == steady_state`.
    pub(crate) fn compare_scratch_bytes(
        w: u64,
        h: u64,
        parent_scales: usize,
        want_map: bool,
    ) -> Option<(u64, u64)> {
        let (dims, n_scales) = scale_dims(w, h, parent_scales);
        let npix0 = w.checked_mul(h)?;
        let p0 = f32_vec_bytes(npix0)?;
        let mut first = p0.checked_mul(6)?; // 3 xyb + h_mu + h_s22 + h_s12
        let mut steady = first;
        if n_scales > 1 {
            let npix1 = dims[1].0.checked_mul(dims[1].1)?;
            let p1 = f32_vec_bytes(npix1)?;
            let lin_first = if n_scales > 2 { 6 } else { 3 };
            first = first.checked_add(p1.checked_mul(lin_first)?)?;
            steady = steady.checked_add(p1.checked_mul(6)?)?;
        }
        let pad = f32_vec_bytes(w.checked_add(2 * RADIUS as u64)?)?;
        let row = f32_vec_bytes(w)?;
        let row_bytes = pad.checked_add(row.checked_mul(6)?)?;
        first = first.checked_add(row_bytes)?;
        steady = steady.checked_add(row_bytes)?;
        if want_map {
            let map_bytes = p0.checked_mul(5)?;
            first = first.checked_add(map_bytes)?;
            steady = steady.checked_add(map_bytes)?;
        }
        Some((first, steady))
    }

    /// Exact `(prepare_peak_planar, retained)` bytes for `IncrementalState::new`.
    pub(crate) fn patch_session_bytes(w: u64, h: u64) -> Option<(u64, u64)> {
        let (dims, n_scales) = scale_dims(w, h, MAX_SCALES);
        let npix0 = w.checked_mul(h)?;
        let scales_vec = (n_scales as u64).checked_mul(size_of::<ScaleState>() as u64)?;
        let pad = f32_vec_bytes(w.checked_add(2 * RADIUS as u64)?)?;
        let row = f32_vec_bytes(w)?;
        let scratch_fixed = pad.checked_add(row.checked_mul(6)?)?;
        let h_temps = f32_exact_bytes(npix0)?.checked_mul(3)?; // h_mu, h_s22, h_s12

        let mut retained_scales = 0u64;
        let mut cur_lin = f32_exact_bytes(npix0)?.checked_mul(3)?;
        let mut peak = scales_vec
            .checked_add(scratch_fixed)?
            .checked_add(h_temps)?
            .checked_add(cur_lin)?;

        for (s, &(sw, sh)) in dims[..n_scales].iter().enumerate() {
            let npix = sw.checked_mul(sh)?;
            let plane = f32_exact_bytes(npix)?;
            let next_lin = if s + 1 < n_scales {
                let (nw, nh) = dims[s + 1];
                f32_exact_bytes(nw.checked_mul(nh)?)?.checked_mul(3)?
            } else {
                0
            };

            let mut filtered_bytes = 0u64;
            for c in 0..3 {
                let mp = moment_planes(active_maps(c, s, n_scales)) as u64;
                if mp > 0 {
                    let flen = (ROW_SLOTS as u64).checked_mul(mp)?.checked_mul(sw)?;
                    filtered_bytes = filtered_bytes.checked_add(f32_exact_bytes(flen)?)?;
                }
            }

            let mut live = scales_vec
                .checked_add(scratch_fixed)?
                .checked_add(h_temps)?
                .checked_add(retained_scales)?
                .checked_add(cur_lin)?
                .checked_add(next_lin)?
                .checked_add(plane.checked_mul(3)?)? // xyb
                .checked_add(filtered_bytes)?;
            peak = peak.max(live);

            let mut scale_retained = cur_lin.checked_add(filtered_bytes)?;
            for c in 0..3 {
                let active = active_maps(c, s, n_scales);
                let mp = moment_planes(active);
                if mp == 0 {
                    // `xyb[c] = Vec::new()` drops the inactive plane immediately.
                    live = live.saturating_sub(plane);
                    continue;
                }
                scale_retained = scale_retained.checked_add(plane)?;
                for &is_active in &active {
                    if is_active {
                        live = live.checked_add(plane)?;
                        scale_retained = scale_retained.checked_add(plane)?;
                    }
                }
                peak = peak.max(live);
            }
            retained_scales = retained_scales.checked_add(scale_retained)?;
            cur_lin = next_lin;
        }

        let retained = scales_vec
            .checked_add(scratch_fixed)?
            .checked_add(retained_scales)?;
        Some((peak, retained))
    }

    /// Exact `EvalScratch` (or full-frame `CompareScratch`) heap bytes for
    /// `IncrementalState::eval_patch_with_sum_strided`.
    pub(crate) fn patch_probe_scratch_bytes(
        parent_w: u64,
        parent_h: u64,
        rx: u64,
        ry: u64,
        rw: u64,
        rh: u64,
    ) -> Option<u64> {
        let (dims, n_scales) = scale_dims(parent_w, parent_h, MAX_SCALES);
        if rx == 0 && ry == 0 && rw == parent_w && rh == parent_h {
            return compare_scratch_bytes(parent_w, parent_h, n_scales, false).map(|(f, _)| f);
        }
        let mut cur = Rect::new(
            rx as usize,
            ry as usize,
            (rx + rw) as usize,
            (ry + rh) as usize,
        )
        .clamp(parent_w as usize, parent_h as usize);
        if cur.is_empty() {
            return Some(0);
        }

        let area0 = (cur.width() as u64).checked_mul(cur.height() as u64)?;
        let mut cap_rgb_a = area0.max(F32_MIN_CAP);
        let mut cap_rgb_b = 0u64;
        let mut cap_xyb = 0u64;
        let mut cap_dirty = [0u64; 3];
        let mut cap_bw = 0u64;
        let mut cap_plen = 0u64;
        let mut use_a = true;

        for (s, &(sw, sh)) in dims[..n_scales].iter().enumerate() {
            let cw = cur.width() as u64;
            let ch = cur.height() as u64;
            let r_area = cw.checked_mul(ch)?;
            cap_xyb = grow_f32_cap(cap_xyb, r_area);

            let blurred = cur.expand(RADIUS, sw as usize, sh as usize);
            let bw = blurred.width() as u64;
            let p_len = bw.checked_add(2 * RADIUS as u64)?;
            cap_bw = grow_f32_cap(cap_bw, bw);
            cap_plen = grow_f32_cap(cap_plen, p_len);

            let dirty_len = ch.checked_mul(bw)?;
            for c in 0..3 {
                let mp = moment_planes(active_maps(c, s, n_scales));
                for slot in cap_dirty.iter_mut().take(mp) {
                    *slot = grow_f32_cap(*slot, dirty_len);
                }
            }

            if s + 1 < n_scales {
                let (nw, nh) = dims[s + 1];
                let next = cur.half(nw as usize, nh as usize);
                let n_area = (next.width() as u64).checked_mul(next.height() as u64)?;
                if use_a {
                    cap_rgb_b = grow_f32_cap(cap_rgb_b, n_area);
                } else {
                    cap_rgb_a = grow_f32_cap(cap_rgb_a, n_area);
                }
                cur = next;
                use_a = !use_a;
            }
        }

        let elems = cap_rgb_a
            .checked_mul(3)?
            .checked_add(cap_rgb_b.checked_mul(3)?)?
            .checked_add(cap_xyb.checked_mul(3)?)?
            .checked_add(cap_dirty[0])?
            .checked_add(cap_dirty[1])?
            .checked_add(cap_dirty[2])?
            .checked_add(cap_bw.checked_mul(5)?)?
            .checked_add(cap_plen.checked_mul(3)?)?;
        elems.checked_mul(F32_BYTES)
    }

    /// Upper-bound heap bytes for a single [`super::Checkpoint`] covering `(rx, ry, rw, rh)`.
    pub(crate) fn patch_checkpoint_bytes(
        parent_w: u64,
        parent_h: u64,
        rx: u64,
        ry: u64,
        rw: u64,
        rh: u64,
    ) -> Option<u64> {
        let (dims, n_scales) = scale_dims(parent_w, parent_h, MAX_SCALES);
        let cur_init = Rect::new(
            rx as usize,
            ry as usize,
            (rx + rw) as usize,
            (ry + rh) as usize,
        )
        .clamp(parent_w as usize, parent_h as usize);
        let mut cur = cur_init;
        if cur.is_empty() {
            return Some(0);
        }
        let mut floats = 0u64;
        for (s, &(sw, sh)) in dims[..n_scales].iter().enumerate() {
            let r_area = (cur.width() as u64).checked_mul(cur.height() as u64)?;
            let blurred = cur.expand(RADIUS, sw as usize, sh as usize);
            let b_area = (blurred.width() as u64).checked_mul(blurred.height() as u64)?;
            floats = floats.checked_add(r_area.checked_mul(3)?)?;
            for c in 0..3 {
                let active = active_maps(c, s, n_scales);
                if moment_planes(active) > 0 {
                    floats = floats.checked_add(r_area)?;
                    let active_cnt = active.iter().filter(|&&a| a).count() as u64;
                    floats = floats.checked_add(b_area.checked_mul(active_cnt)?)?;
                }
            }
            cur = cur.half((sw as usize).div_ceil(2), (sh as usize).div_ceil(2));
        }
        // `save_checkpoint_slice` uses `try_reserve_exact`, so live and peak
        // checkpoint bytes match the exact element count with zero doubling.
        // Also cover the row scratch buffers (`xyb[0..3]`, `row_*`, `zeros`,
        // `pad`, `tmp_sq`, `tmp_cr`) grown lazily inside `propagate_from_scale0`.
        let rw0 = cur_init.width() as u64;
        let bw0 = cur_init
            .expand(RADIUS, parent_w as usize, parent_h as usize)
            .width() as u64;
        let row_scratch_floats = rw0
            .checked_mul(3)?
            .checked_add(bw0.checked_mul(7)?)?
            .checked_add((RADIUS as u64).checked_mul(2)?)?;
        let data_bytes = floats.checked_mul(F32_BYTES)?;
        let sums_bytes = (n_scales as u64).checked_mul(size_of::<[[(f64, f64); 3]; 3]>() as u64)?;
        let row_bytes = row_scratch_floats.checked_mul(F32_BYTES)?;
        data_bytes.checked_add(sums_bytes)?.checked_add(row_bytes)
    }

    pub(crate) fn ref_scales_count(iref: &super::IncrementalRef) -> usize {
        iref.inner.scales.len()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{PixelFormat, PixelView, compute_ssimulacra2};

    fn make_linear_image(w: usize, h: usize, seed: u32) -> [Vec<f32>; 3] {
        core::array::from_fn(|c| {
            (0..w * h)
                .map(|i| {
                    let x = i % w;
                    let y = i / w;
                    let h = ((i as u32).wrapping_mul(2_654_435_761) ^ seed ^ (c as u32 * 97)) >> 24;
                    let base = ((x * 5 + y * 7 + c * 31) % 180) as f32 / 255.0;
                    (base + (h as f32) / 1024.0).clamp(0.0, 1.0)
                })
                .collect()
        })
    }

    fn to_packed_f32(planes: &[Vec<f32>; 3], w: usize, h: usize) -> Vec<u8> {
        let mut out = Vec::with_capacity(w * h * 3 * 4);
        for i in 0..w * h {
            for c in 0..3 {
                out.extend_from_slice(&planes[c][i].to_ne_bytes());
            }
        }
        out
    }

    #[test]
    fn incremental_matches_official_compute_ssimulacra2() {
        for (w, h) in [(64, 48), (137, 113), (256, 192)] {
            let src = make_linear_image(w, h, 1);
            let noise = make_linear_image(w, h, 2);
            let mut dst = src.clone();
            for c in 0..3 {
                for i in 0..w * h {
                    // Realistic lossy compression distortion (~55-80 SSIM2).
                    let delta = (noise[c][i] - 0.35) * 0.08;
                    dst[c][i] = (src[c][i] + delta).clamp(0.0, 1.0);
                }
            }
            let ref_bytes = to_packed_f32(&src, w, h);
            let dst_bytes = to_packed_f32(&dst, w, h);
            let s_ref = PixelView::new(
                &ref_bytes,
                w as u32,
                h as u32,
                w * 12,
                PixelFormat::RGBF32_LINEAR,
            )
            .unwrap();
            let s_dst = PixelView::new(
                &dst_bytes,
                w as u32,
                h as u32,
                w * 12,
                PixelFormat::RGBF32_LINEAR,
            )
            .unwrap();
            let official = compute_ssimulacra2(&s_ref, &s_dst).unwrap();

            let iref = IncrementalRef::new(
                LinearPlanes::new(src.each_ref().map(Vec::as_slice), w, h, w).unwrap(),
            )
            .unwrap();
            let oneshot = iref
                .compare(LinearPlanes::new(dst.each_ref().map(Vec::as_slice), w, h, w).unwrap())
                .unwrap();
            let state = iref
                .incremental(LinearPlanes::new(dst.each_ref().map(Vec::as_slice), w, h, w).unwrap())
                .unwrap();
            let inc_score = state.score();
            eprintln!(
                "{w}x{h}: official={official:.6} oneshot={oneshot:.6} inc={inc_score:.6} diff={:.2e}",
                (official - inc_score).abs()
            );
            assert!(
                (official - oneshot).abs() < 0.05,
                "{w}x{h}: official={official} oneshot={oneshot} diff={}",
                (official - oneshot).abs()
            );
            assert!(
                (official - inc_score).abs() < 0.05,
                "{w}x{h}: official={official} inc={inc_score} diff={}",
                (official - inc_score).abs()
            );
            assert!(
                (oneshot - inc_score).abs() < 1e-6,
                "{w}x{h}: oneshot={oneshot} inc={inc_score}"
            );
        }
    }

    #[test]
    fn eval_patch_matches_apply_and_fresh_state_and_preserves_incumbent() {
        let (w, h) = (137, 113);
        let src = make_linear_image(w, h, 11);
        let mut dst = make_linear_image(w, h, 22);
        for c in 0..3 {
            for i in 0..w * h {
                dst[c][i] = (src[c][i] * 0.9 + dst[c][i] * 0.1).clamp(0.0, 1.0);
            }
        }
        let iref = IncrementalRef::new(
            LinearPlanes::new(src.each_ref().map(Vec::as_slice), w, h, w).unwrap(),
        )
        .unwrap();
        let mut state = iref
            .incremental(LinearPlanes::new(dst.each_ref().map(Vec::as_slice), w, h, w).unwrap())
            .unwrap();
        let mut scratch = EvalScratch::default();

        for (step, rect) in [
            Rect::new(0, 0, 16, 16),
            Rect::new(17, 23, 49, 55),
            Rect::new(105, 81, 137, 113),
            Rect::new(32, 0, 64, 24),
        ]
        .into_iter()
        .enumerate()
        {
            let pitch = rect.width() + 5;
            let patch: [Vec<f32>; 3] = core::array::from_fn(|c| {
                (0..pitch * rect.height())
                    .map(|i| (((i * 73 + c * 19 + step * 37) % 251) as f32) / 255.0)
                    .collect()
            });
            let pview = LinearPlanes::new(
                patch.each_ref().map(Vec::as_slice),
                rect.width(),
                rect.height(),
                pitch,
            )
            .unwrap();

            let before_bits = state.score().to_bits();
            let spec1 = state.eval_patch(rect, pview, &mut scratch).unwrap();
            let spec2 = state.eval_patch(rect, pview, &mut scratch).unwrap();
            assert_eq!(state.score().to_bits(), before_bits);
            assert_eq!(spec1.to_bits(), spec2.to_bits(), "step {step} spec repeat");

            let applied = state.apply_patch(rect, pview).unwrap();
            assert_eq!(
                spec1.to_bits(),
                applied.to_bits(),
                "step {step} {rect:?}: spec={spec1} applied={applied}"
            );

            for c in 0..3 {
                for dy in 0..rect.height() {
                    let y = rect.y0 + dy;
                    dst[c][y * w + rect.x0..y * w + rect.x1]
                        .copy_from_slice(&patch[c][dy * pitch..dy * pitch + rect.width()]);
                }
            }
            let fresh = iref
                .incremental(LinearPlanes::new(dst.each_ref().map(Vec::as_slice), w, h, w).unwrap())
                .unwrap();
            assert!(
                (applied - fresh.score()).abs() < 1e-5,
                "step {step} {rect:?}: applied={applied} fresh={}",
                fresh.score()
            );
        }
    }

    #[test]
    fn compare_with_map_matches_score_and_localizes_error() {
        let (w, h) = (96, 80);
        let src = make_linear_image(w, h, 0);
        let mut dst = src.clone();
        // Distort only the bottom-right quadrant.
        for c in 0..3 {
            for y in 48..72 {
                for x in 56..88 {
                    dst[c][y * w + x] = (dst[c][y * w + x] * 0.72 + 0.14).clamp(0.0, 1.0);
                }
            }
        }
        let s_ref = LinearPlanes::new([&src[0], &src[1], &src[2]], w, h, w).unwrap();
        let d_ref = LinearPlanes::new([&dst[0], &dst[1], &dst[2]], w, h, w).unwrap();
        let iref = IncrementalRef::new(s_ref).unwrap();
        let score_only = iref.compare(d_ref).unwrap();
        let (score_map, map) = iref.compare_with_map(d_ref).unwrap();
        assert_eq!(map.len(), w * h);
        assert!(
            (score_only - score_map).abs() < 1e-12,
            "score mismatch: {score_only} vs {score_map}"
        );
        let state = iref.incremental(d_ref).unwrap();
        let map_sum: f64 = map.iter().map(|&v| f64::from(v)).sum();
        assert!(
            (map_sum - state.weighted_sum()).abs() < 1e-4,
            "map sum {map_sum} != weighted_sum {}",
            state.weighted_sum()
        );
        let mut hot = 0.0f64;
        let mut cold = 0.0f64;
        for y in 48..72 {
            for x in 56..88 {
                hot += f64::from(map[y * w + x]);
            }
        }
        for y in 4..28 {
            for x in 4..36 {
                cold += f64::from(map[y * w + x]);
            }
        }
        assert!(
            hot > cold * 5.0,
            "expected localized error: hot={hot} cold={cold}"
        );
    }

    #[test]
    fn large_patches_exceeding_row_slots_match_fresh_state() {
        let (w, h) = (256, 200);
        let src = make_linear_image(w, h, 3);
        let mut dst = make_linear_image(w, h, 4);
        for c in 0..3 {
            for i in 0..w * h {
                dst[c][i] = (0.9 * src[c][i] + 0.1 * dst[c][i]).clamp(0.0, 1.0);
            }
        }
        let s_ref = LinearPlanes::new([&src[0], &src[1], &src[2]], w, h, w).unwrap();
        let d_ref = LinearPlanes::new([&dst[0], &dst[1], &dst[2]], w, h, w).unwrap();
        let iref = IncrementalRef::new(s_ref).unwrap();
        let mut state = iref.incremental(d_ref).unwrap();
        let mut scratch = EvalScratch::default();

        for (step, rect) in [
            Rect::new(16, 16, 80, 80),   // 64x64 (exact ROW_SLOTS wraparound!)
            Rect::new(64, 32, 160, 128), // 96x96 (> ROW_SLOTS)
            Rect::new(32, 24, 160, 152), // 128x128 (2 * ROW_SLOTS)
            Rect::new(0, 0, 256, 200),   // full frame (> 3 * ROW_SLOTS)
        ]
        .into_iter()
        .enumerate()
        {
            let rw = rect.width();
            let rh = rect.height();
            let mut patch: [Vec<f32>; 3] =
                [vec![0.0; rw * rh], vec![0.0; rw * rh], vec![0.0; rw * rh]];
            for c in 0..3 {
                for dy in 0..rh {
                    let y = rect.y0 + dy;
                    for dx in 0..rw {
                        let x = rect.x0 + dx;
                        let v = (src[c][y * w + x] + 0.08 * ((step as f32 + 1.0) * 0.37).sin())
                            .clamp(0.0, 1.0);
                        patch[c][dy * rw + dx] = v;
                    }
                }
            }
            let pview = LinearPlanes::new([&patch[0], &patch[1], &patch[2]], rw, rh, rw).unwrap();
            let before = state.score();
            let spec = state.eval_patch(rect, pview, &mut scratch).unwrap();
            assert_eq!(
                state.score().to_bits(),
                before.to_bits(),
                "eval_patch mutated incumbent"
            );

            let applied = state.apply_patch(rect, pview).unwrap();
            assert!(
                (spec - applied).abs() < 1e-11,
                "step {step} {rect:?}: eval_patch={spec} apply_patch={applied}"
            );

            for c in 0..3 {
                for dy in 0..rh {
                    let y = rect.y0 + dy;
                    dst[c][y * w + rect.x0..y * w + rect.x1]
                        .copy_from_slice(&patch[c][dy * rw..(dy + 1) * rw]);
                }
            }
            let fresh = iref
                .compare(LinearPlanes::new([&dst[0], &dst[1], &dst[2]], w, h, w).unwrap())
                .unwrap();
            assert!(
                (applied - fresh).abs() < 1e-10,
                "step {step} {rect:?}: applied={applied} fresh={fresh}"
            );
        }
    }

    #[test]
    fn identical_images_score_100() {
        let (w, h) = (64, 48);
        let img = make_linear_image(w, h, 42);
        let view = LinearPlanes::new(img.each_ref().map(Vec::as_slice), w, h, w).unwrap();
        let iref = IncrementalRef::new(view).unwrap();
        assert_eq!(iref.compare(view).unwrap(), 100.0);
        assert_eq!(iref.incremental(view).unwrap().score(), 100.0);
    }

    #[test]
    fn checkpoint_and_rollback_restore_exact_bits() {
        let (w, h) = (97, 83);
        let src = make_linear_image(w, h, 3);
        let mut dst = make_linear_image(w, h, 7);
        let iref = IncrementalRef::new(
            LinearPlanes::new(src.each_ref().map(Vec::as_slice), w, h, w).unwrap(),
        )
        .unwrap();
        let mut state = iref
            .incremental(LinearPlanes::new(dst.each_ref().map(Vec::as_slice), w, h, w).unwrap())
            .unwrap();
        let orig_bits = state.score().to_bits();
        let orig_planes = [
            state.linear_planes()[0].to_vec(),
            state.linear_planes()[1].to_vec(),
            state.linear_planes()[2].to_vec(),
        ];

        let rect = Rect::new(16, 16, 48, 48);
        for c in 0..3 {
            for y in rect.y0..rect.y1 {
                for x in rect.x0..rect.x1 {
                    dst[c][y * w + x] = 0.75;
                }
            }
        }
        let mut ckpt = Checkpoint::default();
        let cand = LinearPlanes::new(dst.each_ref().map(Vec::as_slice), w, h, w).unwrap();
        let after = state.update_checkpointed(cand, rect, &mut ckpt).unwrap();
        assert_ne!(after.to_bits(), orig_bits);
        state.rollback(&ckpt);
        assert_eq!(state.score().to_bits(), orig_bits);
        assert_eq!(state.linear_planes()[0], orig_planes[0].as_slice());
        assert_eq!(state.linear_planes()[1], orig_planes[1].as_slice());
        assert_eq!(state.linear_planes()[2], orig_planes[2].as_slice());
    }
}
