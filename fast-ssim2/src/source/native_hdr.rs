// Copyright (c) the JPEG XL Project Authors. All rights reserved.
// Native HDR transfer/color port: BSD-3-Clause, see ../../LICENSE.libjxl.

//! Native Cloudinary SSIMULACRA2 2.1 color frontend. See
//! `docs/native-hdr-parity.md` for the independent oracle and provenance.
//! PQ coefficients and HLG operation order follow bundled libjxl (BSD-3-Clause).

use super::*;
use zenpixels::{ChannelOrder, Primaries, SampleType};

pub(crate) fn validate_native_layout(
    layout: SampleLayout,
    primaries: Primaries,
    transfer: Transfer,
    diffuse_white: Option<zenpixels::DiffuseWhite>,
) -> Result<f32, Ssimulacra2Error> {
    let supported_layout = matches!(
        layout,
        SampleLayout::RGB8
            | SampleLayout::RGBA8
            | SampleLayout::RGBX8
            | SampleLayout::BGRA8
            | SampleLayout::BGRX8
            | SampleLayout::GRAY8
            | SampleLayout::RGB16
            | SampleLayout::RGBA16
            | SampleLayout::GRAY16
            | SampleLayout::GRAYA16
            | SampleLayout::RGBF32
            | SampleLayout::RGBAF32
            | SampleLayout::GRAYF32
            | SampleLayout::GRAYAF32
    );
    if !supported_layout {
        return Err(Ssimulacra2Error::UnsupportedInput(
            "unsupported native HDR pixel layout",
        ));
    }
    if transfer == Transfer::Linear && layout.sample() != SampleType::F32 {
        return Err(Ssimulacra2Error::UnsupportedInput(
            "linear transfer requires an f32 format",
        ));
    }
    let is_gray = matches!(layout.order(), ChannelOrder::Gray | ChannelOrder::GrayAlpha);
    if !is_gray
        && !matches!(
            primaries,
            Primaries::Bt709 | Primaries::Bt2020 | Primaries::DisplayP3
        )
    {
        return Err(Ssimulacra2Error::UnsupportedInput(
            "native HDR supports BT.709, BT.2020 and Display P3 primaries",
        ));
    }
    let default_target = match transfer {
        Transfer::Pq => 10000.0,
        Transfer::Hlg(_) => 1000.0,
        _ => 255.0,
    };
    let intensity_target = diffuse_white.map_or(default_target, |w| w.nits());
    if !intensity_target.is_finite() || intensity_target <= 0.0 {
        return Err(Ssimulacra2Error::UnsupportedInput(
            "luminance anchor must be finite and positive",
        ));
    }
    Ok(intensity_target)
}

pub(crate) struct NativeView<'a> {
    view: &'a PixelView<'a>,
    pub(crate) width: usize,
    pub(crate) height: usize,
    pub(crate) intensity_target: f32,
    pub(crate) has_alpha: bool,
    #[cfg(feature = "zenpsy")]
    pub(crate) is_hdr_signal: bool,
    premult: bool,
    layout: SampleLayout,
    transfer: Transfer,
    primaries: Primaries,
}

impl<'a> NativeView<'a> {
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn from_validated(
        view: &'a PixelView<'a>,
        width: usize,
        height: usize,
        layout: SampleLayout,
        primaries: Primaries,
        transfer: Transfer,
        intensity_target: f32,
        has_alpha: bool,
        premult: bool,
        is_hdr_signal: bool,
    ) -> Self {
        #[cfg(not(feature = "zenpsy"))]
        let _ = is_hdr_signal;
        Self {
            view,
            width,
            height,
            intensity_target,
            has_alpha,
            #[cfg(feature = "zenpsy")]
            is_hdr_signal,
            premult,
            layout,
            transfer,
            primaries,
        }
    }

    #[inline]
    fn is_gray(&self) -> bool {
        matches!(
            self.layout.order(),
            ChannelOrder::Gray | ChannelOrder::GrayAlpha
        )
    }

    #[inline]
    fn is_bgr(&self) -> bool {
        matches!(self.layout.order(), ChannelOrder::Bgra | ChannelOrder::Bgrx)
    }

    #[inline]
    fn decode_pixel(&self, px: &[u8], bg: f32) -> [f32; 3] {
        let gray = self.is_gray();
        let bgr = self.is_bgr();
        let (mut rgb, alpha) = match self.layout.sample() {
            SampleType::U8 => {
                let a_u8 = if self.has_alpha {
                    px[if gray { 1 } else { 3 }]
                } else {
                    255
                };
                let ch = |raw: u8| {
                    let v = if self.premult {
                        unpremul_u8(raw, a_u8)
                    } else {
                        raw
                    };
                    v as f32 * (1.0 / 255.0)
                };
                let rgb = if gray {
                    [ch(px[0]); 3]
                } else if bgr {
                    [ch(px[2]), ch(px[1]), ch(px[0])]
                } else {
                    [ch(px[0]), ch(px[1]), ch(px[2])]
                };
                (rgb, self.has_alpha.then_some(a_u8 as f32 * (1.0 / 255.0)))
            }
            SampleType::U16 => {
                let rd16 = |off: usize| u16::from_ne_bytes([px[off], px[off + 1]]);
                let a_u16 = if self.has_alpha {
                    rd16((if gray { 1 } else { 3 }) * 2)
                } else {
                    65535
                };
                let ch = |raw: u16| {
                    let v = if self.premult {
                        unpremul_u16(raw, a_u16)
                    } else {
                        raw
                    };
                    v as f32 * (1.0 / 65535.0)
                };
                let rgb = if gray {
                    [ch(rd16(0)); 3]
                } else if bgr {
                    [ch(rd16(4)), ch(rd16(2)), ch(rd16(0))]
                } else {
                    [ch(rd16(0)), ch(rd16(2)), ch(rd16(4))]
                };
                (
                    rgb,
                    self.has_alpha.then_some(a_u16 as f32 * (1.0 / 65535.0)),
                )
            }
            _ => {
                let rdf = |off: usize| {
                    f32::from_ne_bytes([px[off], px[off + 1], px[off + 2], px[off + 3]])
                };
                let a_f = if self.has_alpha {
                    rdf((if gray { 1 } else { 3 }) * 4)
                } else {
                    1.0
                };
                let ch = |raw: f32| {
                    if self.premult {
                        unpremul_f32(raw, a_f)
                    } else {
                        raw
                    }
                };
                let rgb = if gray {
                    [ch(rdf(0)); 3]
                } else if bgr {
                    [ch(rdf(8)), ch(rdf(4)), ch(rdf(0))]
                } else {
                    [ch(rdf(0)), ch(rdf(4)), ch(rdf(8))]
                };
                (rgb, self.has_alpha.then_some(a_f))
            }
        };
        if let Some(a) = alpha {
            rgb = rgb.map(|v| a * v + (1.0 - a) * bg);
        }
        rgb = match self.transfer {
            Transfer::Pq => {
                let scale = if self.intensity_target == 10000.0 {
                    1.0
                } else {
                    10000.0 / self.intensity_target
                };
                rgb.map(|v| scale * pq_decode(v))
            }
            Transfer::Hlg(_) => hlg_decode(rgb, self.primaries, self.intensity_target, gray),
            Transfer::Srgb => rgb.map(|v| crate::input::srgb_to_linear(v.clamp(0.0, 1.0))),
            _ => rgb,
        };
        if !gray {
            rgb = gamut_to_srgb(rgb, self.primaries);
        }
        rgb
    }

    pub(crate) fn linearize(
        &self,
        bg: f32,
        pad_to_8: bool,
        stop: &dyn enough::Stop,
    ) -> Result<[Vec<f32>; 3], enough::StopReason> {
        let (ow, oh) = if pad_to_8 {
            (self.width.max(8), self.height.max(8))
        } else {
            (self.width, self.height)
        };
        let n = ow * oh;
        let mut planes = [
            Vec::with_capacity(n),
            Vec::with_capacity(n),
            Vec::with_capacity(n),
        ];
        let bpp = self.layout.bytes_per_pixel();
        if ow == self.width && oh == self.height {
            for y in 0..self.height {
                if y & 63 == 0 {
                    stop.check()?;
                }
                let row = self.view.row(y as u32);
                for px in row[..self.width * bpp].chunks_exact(bpp) {
                    let rgb = self.decode_pixel(px, bg);
                    planes[0].push(rgb[0]);
                    planes[1].push(rgb[1]);
                    planes[2].push(rgb[2]);
                }
            }
        } else {
            for y in 0..oh {
                if y & 63 == 0 {
                    stop.check()?;
                }
                let sy = crate::reflect_index(y, self.height);
                let row = self.view.row(sy as u32);
                for x in 0..ow {
                    let sx = crate::reflect_index(x, self.width);
                    let px = &row[sx * bpp..(sx + 1) * bpp];
                    let rgb = self.decode_pixel(px, bg);
                    planes[0].push(rgb[0]);
                    planes[1].push(rgb[1]);
                    planes[2].push(rgb[2]);
                }
            }
        }
        Ok(planes)
    }

    /// Linearize into caller-owned reusable `scratch` planes with an explicit
    /// intensity multiplier (`intensity_target / 255.0`), rejecting non-finite
    /// floating-point samples and reserving fallibly (zero steady-state
    /// allocations when `scratch` capacity is already sufficient).
    #[cfg(feature = "zenpsy")]
    pub(crate) fn linearize_into_scaled(
        &self,
        bg: f32,
        scale: f32,
        scratch: &mut [Vec<f32>; 3],
        stop: &dyn enough::Stop,
    ) -> Result<(), Ssimulacra2Error> {
        let n = self
            .width
            .checked_mul(self.height)
            .ok_or(Ssimulacra2Error::AllocationFailed)?;
        for buf in scratch.iter_mut() {
            buf.clear();
            buf.try_reserve(n)
                .map_err(|_| Ssimulacra2Error::AllocationFailed)?;
        }
        let bpp = self.layout.bytes_per_pixel();
        let check_float = self.layout.sample() == SampleType::F32;
        let channels = if self.is_gray() { 1 } else { 3 };
        for y in 0..self.height {
            if y & 63 == 0 {
                stop.check().map_err(Ssimulacra2Error::Cancelled)?;
            }
            let row = self.view.row(y as u32);
            for px in row[..self.width * bpp].chunks_exact(bpp) {
                if check_float {
                    for c in 0..channels {
                        let off = c * 4;
                        let v =
                            f32::from_ne_bytes([px[off], px[off + 1], px[off + 2], px[off + 3]]);
                        if !v.is_finite() {
                            return Err(Ssimulacra2Error::InvalidPlanes(
                                "non-finite sample in native HDR frame",
                            ));
                        }
                    }
                }
                let mut rgb = self.decode_pixel(px, bg);
                if scale != 1.0 {
                    rgb = [rgb[0] * scale, rgb[1] * scale, rgb[2] * scale];
                }
                if !(rgb[0].is_finite() && rgb[1].is_finite() && rgb[2].is_finite()) {
                    return Err(Ssimulacra2Error::InvalidPlanes(
                        "non-finite linearized sample in native HDR frame",
                    ));
                }
                scratch[0].push(rgb[0]);
                scratch[1].push(rgb[1]);
                scratch[2].push(rgb[2]);
            }
        }
        Ok(())
    }
}

fn pq_decode(v: f32) -> f32 {
    let x = v.abs();
    let x = x.mul_add(x, x);
    // libjxl's fused 4/4 rational polynomial on x+x*x, not pow(ST 2084).
    let p = 0.550_034_9_f32
        .mul_add(x, 2.645_531_7)
        .mul_add(x, 0.738_602_3)
        .mul_add(x, -0.006_235_531)
        .mul_add(x, 0.000_262_975_66);
    let q = 2.677_187_7_f32
        .mul_add(x, -33.907_887)
        .mul_add(x, 174.364_67)
        .mul_add(x, -428.736_82)
        .mul_add(x, 421.350_1);
    (p / q).abs().copysign(v)
}

#[inline]
fn hlg_inverse_oetf(v: f32) -> f32 {
    // TF_HLG::InvOETF returns +0.0 for either signed zero before restoring
    // the sign of nonzero inputs.
    if v == 0.0 {
        return 0.0;
    }
    let e = f64::from(v.abs());
    let scene = if e <= 0.5 {
        e * e * (1.0 / 3.0)
    } else {
        (((e - 0.559_910_729_5) * (1.0 / 0.178_832_77)).exp() + (1.0 - 4.0 * 0.178_832_77))
            * (1.0 / 12.0)
    };
    (scene as f32).copysign(v)
}

fn hlg_decode(rgb: [f32; 3], primaries: Primaries, target: f32, gray: bool) -> [f32; 3] {
    // Ingest expands grayscale into identical channels. Decode its single
    // stored channel once, as the reference CMS does, then expand the result.
    let mut rgb = if gray {
        [hlg_inverse_oetf(rgb[0]); 3]
    } else {
        rgb.map(hlg_inverse_oetf)
    };
    if (295.0..=305.0).contains(&target) {
        return rgb;
    }
    let gamma = 1.2 * 1.111_f32.powf((target * 1e-3).log2());
    if gray {
        // Keep the oracle's powf polynomial and rounding across platforms.
        return [super::native_hdr_pow::powf(rgb[0], gamma); 3];
    }
    let lum = match primaries {
        Primaries::Bt2020 => [0x3e8680a4, 0x3f2d9148, 0x3d72e65a],
        Primaries::DisplayP3 => [0x3e6a784e, 0x3f3115c7, 0x3da2612d],
        _ => [0x3e59bee3, 0x3f37153b, 0x3d93d85f],
    }
    .map(f32::from_bits);
    let y = (rgb[0] * lum[0] + rgb[1] * lum[1]) + rgb[2] * lum[2];
    let ratio = y.powf(gamma - 1.0);
    if ratio.is_finite() {
        rgb = rgb.map(|v| v * ratio);
        if gamma < 1.0 {
            let max = rgb[0].max(rgb[1].max(rgb[2]));
            if max > 1.0 {
                rgb = rgb.map(|v| v * (1.0 / max));
            }
        }
    }
    rgb
}

#[allow(clippy::excessive_precision)] // Exact oracle-captured f64 coefficients.
fn gamut_to_srgb(rgb: [f32; 3], primaries: Primaries) -> [f32; 3] {
    // Inverse destination ICC colorants times source ICC colorants, computed
    // in f64. These include the reference profiles' 15.16 quantization.
    let m = match primaries {
        Primaries::Bt2020 => [
            [
                1.6605489717172115,
                -0.58764255219249795,
                -0.07284140369155373,
            ],
            [
                -0.12458788429670342,
                1.1328994991842685,
                -0.008355278081633815,
            ],
            [
                -0.018110241302956312,
                -0.10057918868756022,
                1.1187154637140566,
            ],
        ],
        Primaries::DisplayP3 => [
            [
                1.2249939720802692,
                -0.22493976928479925,
                -3.7013567941057701e-05,
            ],
            [
                -0.04209546229039899,
                1.0420416884814589,
                2.5046319613523937e-05,
            ],
            [
                -0.019598792376690974,
                -0.078630222497538468,
                1.0982539500628608,
            ],
        ],
        _ => return rgb,
    };
    m.map(|r| {
        // The reference CMS starts its sum at +0.0. Keep that first add:
        // omitting it can retain -0.0 when all three products are negative zero.
        (((0.0 + r[0] * f64::from(rgb[0])) + r[1] * f64::from(rgb[1])) + r[2] * f64::from(rgb[2]))
            as f32
    })
}
