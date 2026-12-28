//! Zero-copy input validation and single-pass linearization directly from
//! [`zenpixels::PixelView`] (packed, strided, or banded).
//!
//! Quantized 8-bit opaque sRGB pixels take the reference-captured LUT for
//! bit-exact parity; u16/f32 sRGB inputs evaluate the sRGB polynomial;
//! linear-f32 and native HDR descriptors decode directly into linear planes
//! without materializing intermediate full-image buffers.
#![allow(clippy::chunks_exact_to_as_chunks)]

use enough::Stop;
use zenpixels::{
    AlphaMode, ColorSpace, Orientation, PixelFormat, PixelView, Primaries, SampleLayout,
    SignalRange, Transfer,
};
#[cfg(feature = "zenpsy")]
use zenpixels::{ChannelOrder, SampleType};

use crate::Ssimulacra2Error;
use crate::pipeline::lut8::LINEAR_LUT_U8;

mod native_hdr;
mod native_hdr_pow;

/// Rows between cooperative cancellation polls during input linearization.
const LINEARIZE_STOP_ROWS: usize = 64;

/// Validated, zero-copy reference to a caller's [`PixelView`].
pub(crate) enum ValidatedInput<'a> {
    /// SDR encoded sRGB or linear-f32 BT.709 / grayscale input.
    Sdr(SdrView<'a>),
    /// Native reference HDR / wide-gamut / anchored linear input.
    Native(native_hdr::NativeView<'a>),
}

/// Validated SDR pixel view ready for direct row-wise linearization.
pub(crate) struct SdrView<'a> {
    view: &'a PixelView<'a>,
    width: usize,
    height: usize,
    layout: SampleLayout,
    transfer: Transfer,
    has_alpha: bool,
    premult: bool,
}

impl<'a> ValidatedInput<'a> {
    /// Original (width, height) before any sub-8px reflect padding.
    #[inline]
    pub(crate) fn dims(&self) -> (usize, usize) {
        match self {
            Self::Sdr(s) => (s.width, s.height),
            Self::Native(n) => (n.width, n.height),
        }
    }

    #[inline]
    pub(crate) fn has_alpha(&self) -> bool {
        match self {
            Self::Sdr(s) => s.has_alpha,
            Self::Native(n) => n.has_alpha,
        }
    }

    #[inline]
    pub(crate) fn is_native_hdr(&self) -> bool {
        matches!(self, Self::Native(_))
    }

    #[cfg(feature = "zenpsy")]
    #[inline]
    pub(crate) fn accepts_hdr_metadata(&self) -> bool {
        match self {
            Self::Sdr(_) => false,
            Self::Native(n) => n.is_hdr_signal,
        }
    }

    #[inline]
    pub(crate) fn intensity_target(&self) -> f32 {
        match self {
            Self::Sdr(_) => 255.0,
            Self::Native(n) => n.intensity_target,
        }
    }

    /// Linearize the whole image (reflect-101 padded to at least 8×8 when
    /// `pad_to_8` is true) directly into `[Vec<f32>; 3]` with no intermediate
    /// whole-image buffer.
    pub(crate) fn linearize_stop(
        &self,
        bg: f32,
        pad_to_8: bool,
        stop: &dyn enough::Stop,
    ) -> Result<[Vec<f32>; 3], enough::StopReason> {
        match self {
            Self::Sdr(s) => {
                let oh = if pad_to_8 { s.height.max(8) } else { s.height };
                s.linearize_rows_stop(0, oh, bg, pad_to_8, stop)
            }
            Self::Native(n) => n.linearize(bg, pad_to_8, stop),
        }
    }

    /// Linearize rows `[y0, y1)` of an SDR view directly from the caller's
    /// `PixelView` (used by bounded-memory strip evaluation).
    pub(crate) fn linearize_sdr_rows(
        &self,
        y0: usize,
        y1: usize,
        bg: f32,
        pad_to_8: bool,
    ) -> [Vec<f32>; 3] {
        let Self::Sdr(s) = self else {
            unreachable!("strip evaluation rejects native HDR inputs")
        };
        s.linearize_rows_stop(y0, y1, bg, pad_to_8, &enough::Unstoppable)
            .unwrap_or_else(|_| unreachable!("Unstoppable never stops"))
    }
}

/// Validate original and padded dimensions before allocating input planes.
pub(crate) fn checked_dimensions(w: usize, h: usize) -> Result<usize, Ssimulacra2Error> {
    if w == 0 || h == 0 {
        return Err(Ssimulacra2Error::InvalidImageSize);
    }
    let npix = w
        .checked_mul(h)
        .ok_or(Ssimulacra2Error::ImageTooLarge { actual: usize::MAX })?;
    if npix > crate::MAX_IMAGE_PIXELS {
        return Err(Ssimulacra2Error::ImageTooLarge { actual: npix });
    }
    let padded_pixels = w
        .max(8)
        .checked_mul(h.max(8))
        .ok_or(Ssimulacra2Error::ImageTooLarge { actual: usize::MAX })?;
    if padded_pixels > crate::MAX_IMAGE_PIXELS {
        return Err(Ssimulacra2Error::ImageTooLarge {
            actual: padded_pixels,
        });
    }
    Ok(npix)
}

#[cfg(feature = "hdr-pu")]
fn validate_view(view: &PixelView<'_>) -> Result<(), Ssimulacra2Error> {
    if view.orientation() != Orientation::Identity {
        return Err(Ssimulacra2Error::UnsupportedInput(
            "apply orientation before scoring",
        ));
    }
    if matches!(view.format().transfer(), Some(Transfer::Hlg(mode)) if mode != zenpixels::HlgMode::Scene)
    {
        return Err(Ssimulacra2Error::UnsupportedInput(
            "native HLG scoring requires scene-referred input",
        ));
    }
    Ok(())
}

struct ColorInfo {
    primaries: Option<Primaries>,
    transfer: Transfer,
    range: SignalRange,
    alpha: AlphaMode,
    diffuse_white: Option<zenpixels::DiffuseWhite>,
}

/// Extract validated RGB/Gray color semantics explicitly, refusing custom
/// primaries, ICC, XYZ, Oklab, CMYK, and untagged color spaces rather than
/// silently assuming BT.709.
fn extract_rgb_or_gray_color(color: &ColorSpace) -> Result<ColorInfo, Ssimulacra2Error> {
    match *color {
        ColorSpace::Rgb {
            primaries,
            transfer,
            range,
            alpha,
            diffuse_white,
            ..
        } => Ok(ColorInfo {
            primaries: Some(primaries),
            transfer,
            range,
            alpha,
            diffuse_white,
        }),
        ColorSpace::Gray {
            transfer,
            range,
            alpha,
            diffuse_white,
            ..
        } => Ok(ColorInfo {
            primaries: None,
            transfer,
            range,
            alpha,
            diffuse_white,
        }),
        ColorSpace::RgbCustom { .. } => Err(Ssimulacra2Error::UnsupportedInput(
            "custom primaries are not supported — gamut-convert via zenpixels-convert first",
        )),
        _ => Err(Ssimulacra2Error::UnsupportedInput(
            "unsupported color space — convert to RGB or Gray via zenpixels-convert first",
        )),
    }
}

/// Validated [`zenpixels::PixelFormat`] + [`Orientation`] classification shared
/// between direct `PixelView` ingestion and `zenpsy` resource planning.
pub(crate) enum ValidatedFormat {
    Sdr {
        layout: SampleLayout,
        transfer: Transfer,
        has_alpha: bool,
        premult: bool,
    },
    Native {
        layout: SampleLayout,
        primaries: Primaries,
        transfer: Transfer,
        intensity_target: f32,
        has_alpha: bool,
        premult: bool,
        is_hdr_signal: bool,
    },
}

impl ValidatedFormat {
    #[cfg(feature = "zenpsy")]
    #[inline]
    pub(crate) fn has_alpha(&self) -> bool {
        match self {
            Self::Sdr { has_alpha, .. } | Self::Native { has_alpha, .. } => *has_alpha,
        }
    }

    #[cfg(feature = "zenpsy")]
    #[inline]
    pub(crate) fn accepts_hdr_metadata(&self) -> bool {
        match self {
            Self::Sdr { .. } => false,
            Self::Native { is_hdr_signal, .. } => *is_hdr_signal,
        }
    }
}

/// Validate a [`zenpixels::PixelFormat`] and [`Orientation`] directly against
/// native `zenpixels` descriptors without requiring pixel data or constructing
/// shadow descriptor copies.
pub(crate) fn validate_format(
    desc: &PixelFormat,
    orientation: Orientation,
) -> Result<ValidatedFormat, Ssimulacra2Error> {
    if orientation != Orientation::Identity {
        return Err(Ssimulacra2Error::UnsupportedInput(
            "apply orientation before scoring",
        ));
    }
    if matches!(desc.transfer(), Some(Transfer::Hlg(mode)) if mode != zenpixels::HlgMode::Scene) {
        return Err(Ssimulacra2Error::UnsupportedInput(
            "native HLG scoring requires scene-referred input",
        ));
    }

    let ColorInfo {
        primaries: primaries_opt,
        transfer,
        range,
        alpha,
        diffuse_white,
    } = extract_rgb_or_gray_color(desc.color())?;

    let layout = desc.layout();
    let has_alpha = matches!(alpha, AlphaMode::Straight | AlphaMode::Premultiplied);
    let premult = alpha == AlphaMode::Premultiplied;

    if matches!(transfer, Transfer::Pq | Transfer::Hlg(_))
        || (transfer == Transfer::Linear
            && (primaries_opt.is_some_and(|p| p != Primaries::Bt709) || diffuse_white.is_some()))
        || (transfer == Transfer::Srgb
            && primaries_opt.is_some_and(|p| matches!(p, Primaries::DisplayP3 | Primaries::Bt2020))
            && diffuse_white.is_none())
    {
        if range != SignalRange::Full {
            return Err(Ssimulacra2Error::UnsupportedInput(
                "native HDR requires full signal range",
            ));
        }
        let primaries = primaries_opt.unwrap_or(Primaries::Bt709);
        let intensity_target =
            native_hdr::validate_native_layout(layout, primaries, transfer, diffuse_white)?;
        let is_hdr_signal =
            matches!(transfer, Transfer::Pq | Transfer::Hlg(_)) || diffuse_white.is_some();
        return Ok(ValidatedFormat::Native {
            layout,
            primaries,
            transfer,
            intensity_target,
            has_alpha,
            premult,
            is_hdr_signal,
        });
    }

    // Descriptor gates — reject what the SDR metric can't honestly score.
    match transfer {
        Transfer::Srgb => {
            if diffuse_white.is_some() {
                return Err(Ssimulacra2Error::UnsupportedInput(
                    "custom diffuse white is not supported on sRGB inputs — convert to linear HDR first",
                ));
            }
        }
        Transfer::Linear => {
            if !matches!(
                layout,
                SampleLayout::RGBAF32
                    | SampleLayout::RGBF32
                    | SampleLayout::GRAYF32
                    | SampleLayout::GRAYAF32
            ) {
                return Err(Ssimulacra2Error::UnsupportedInput(
                    "linear transfer requires an f32 format",
                ));
            }
        }
        Transfer::Bt709 | Transfer::Gamma22 => {
            return Err(Ssimulacra2Error::UnsupportedInput(
                "non-sRGB encoded transfer — the LUT is sRGB-shaped; convert upstream",
            ));
        }
        _ => {
            return Err(Ssimulacra2Error::UnsupportedInput(
                "unknown transfer — state it explicitly (e.g. RGB8_SRGB) so the bytes aren't silently misread",
            ));
        }
    }
    if primaries_opt.is_some_and(|p| p != Primaries::Bt709) {
        return Err(Ssimulacra2Error::UnsupportedInput(
            "non-BT.709 primaries — gamut-convert via zenpixels-convert first",
        ));
    }
    if range != SignalRange::Full {
        return Err(Ssimulacra2Error::UnsupportedInput(
            "narrow/limited signal range — expand to full range upstream",
        ));
    }

    let supported = matches!(
        (layout, transfer),
        (
            SampleLayout::RGB8
                | SampleLayout::RGBA8
                | SampleLayout::RGBX8
                | SampleLayout::BGRA8
                | SampleLayout::BGRX8
                | SampleLayout::GRAY8
                | SampleLayout::RGB16
                | SampleLayout::RGBA16
                | SampleLayout::GRAY16
                | SampleLayout::RGBF32
                | SampleLayout::RGBAF32,
            Transfer::Srgb,
        ) | (
            SampleLayout::RGBF32
                | SampleLayout::RGBAF32
                | SampleLayout::GRAYF32
                | SampleLayout::GRAYAF32,
            Transfer::Linear,
        )
    );
    if !supported {
        return Err(Ssimulacra2Error::UnsupportedInput(
            "unsupported pixel format for SSIMULACRA2 — RGB/RGBA/BGRA/Gray \
             in u8/u16/f32-sRGB or f32-linear only",
        ));
    }

    Ok(ValidatedFormat::Sdr {
        layout,
        transfer,
        has_alpha,
        premult,
    })
}

/// Validate `slice` per its [`zenpixels::PixelFormat`] without allocating or
/// copying any pixel data.
pub(crate) fn validate_input<'a>(
    slice: &'a PixelView<'a>,
) -> Result<ValidatedInput<'a>, Ssimulacra2Error> {
    let fmt = validate_format(slice.format(), slice.orientation())?;
    let (w, h) = (slice.width() as usize, slice.height() as usize);
    checked_dimensions(w, h)?;
    match fmt {
        ValidatedFormat::Native {
            layout,
            primaries,
            transfer,
            intensity_target,
            has_alpha,
            premult,
            is_hdr_signal,
        } => Ok(ValidatedInput::Native(
            native_hdr::NativeView::from_validated(
                slice,
                w,
                h,
                layout,
                primaries,
                transfer,
                intensity_target,
                has_alpha,
                premult,
                is_hdr_signal,
            ),
        )),
        ValidatedFormat::Sdr {
            layout,
            transfer,
            has_alpha,
            premult,
        } => Ok(ValidatedInput::Sdr(SdrView {
            view: slice,
            width: w,
            height: h,
            layout,
            transfer,
            has_alpha,
            premult,
        })),
    }
}

#[inline]
pub(crate) fn unpremul_u8(v: u8, a: u8) -> u8 {
    if a == 0 {
        0
    } else if a < 255 {
        let inv = 255.0 / a as f32;
        (v as f32 * inv).round().min(255.0) as u8
    } else {
        v
    }
}

#[inline]
pub(crate) fn unpremul_u16(v: u16, a: u16) -> u16 {
    if a == 0 {
        0
    } else if a < 65535 {
        let inv = 65535.0 / a as f32;
        (v as f32 * inv).round().min(65535.0) as u16
    } else {
        v
    }
}

#[inline]
pub(crate) fn unpremul_f32(v: f32, a: f32) -> f32 {
    if a <= 0.0 {
        0.0
    } else if a < 1.0 {
        v * (1.0 / a)
    } else {
        v
    }
}

#[inline]
fn encoded_f32_to_linear(x: f32) -> f32 {
    crate::input::srgb_to_linear(x.clamp(0.0, 1.0))
}

#[inline]
fn read_u16(p: &[u8]) -> u16 {
    u16::from_ne_bytes([p[0], p[1]])
}

#[inline]
fn read_f32(p: &[u8]) -> f32 {
    f32::from_ne_bytes([p[0], p[1], p[2], p[3]])
}

impl SdrView<'_> {
    /// Decode one pixel at `px` into linear `[r, g, b]`, honoring layout,
    /// transfer, premultiplication, and alpha-background compositing.
    #[inline]
    fn decode_pixel(&self, px: &[u8], bg: f32) -> [f32; 3] {
        match (self.layout, self.transfer) {
            (SampleLayout::RGB8, Transfer::Srgb) => [
                LINEAR_LUT_U8[px[0] as usize],
                LINEAR_LUT_U8[px[1] as usize],
                LINEAR_LUT_U8[px[2] as usize],
            ],
            (
                SampleLayout::RGBA8
                | SampleLayout::RGBX8
                | SampleLayout::BGRA8
                | SampleLayout::BGRX8,
                Transfer::Srgb,
            ) => {
                let bgr = matches!(self.layout, SampleLayout::BGRA8 | SampleLayout::BGRX8);
                let (mut r, mut g, mut b) = if bgr {
                    (px[2], px[1], px[0])
                } else {
                    (px[0], px[1], px[2])
                };
                if !self.has_alpha {
                    return [
                        LINEAR_LUT_U8[r as usize],
                        LINEAR_LUT_U8[g as usize],
                        LINEAR_LUT_U8[b as usize],
                    ];
                }
                let a = px[3];
                if self.premult {
                    r = unpremul_u8(r, a);
                    g = unpremul_u8(g, a);
                    b = unpremul_u8(b, a);
                }
                let af = a as f32 * (1.0 / 255.0);
                if af == 1.0 {
                    [
                        LINEAR_LUT_U8[r as usize],
                        LINEAR_LUT_U8[g as usize],
                        LINEAR_LUT_U8[b as usize],
                    ]
                } else {
                    let blend = |v: u8| {
                        encoded_f32_to_linear(af * (v as f32 * (1.0 / 255.0)) + (1.0 - af) * bg)
                    };
                    [blend(r), blend(g), blend(b)]
                }
            }
            (SampleLayout::GRAY8, Transfer::Srgb) => [LINEAR_LUT_U8[px[0] as usize]; 3],
            (SampleLayout::RGB16, Transfer::Srgb) => {
                let f = |off: usize| {
                    crate::input::srgb_to_linear(read_u16(&px[off..]) as f32 * (1.0 / 65535.0))
                };
                [f(0), f(2), f(4)]
            }
            (SampleLayout::RGBA16, Transfer::Srgb) => {
                let mut r = read_u16(&px[0..]);
                let mut g = read_u16(&px[2..]);
                let mut b = read_u16(&px[4..]);
                if !self.has_alpha {
                    let f = |v: u16| crate::input::srgb_to_linear(v as f32 * (1.0 / 65535.0));
                    return [f(r), f(g), f(b)];
                }
                let a = read_u16(&px[6..]);
                if self.premult {
                    r = unpremul_u16(r, a);
                    g = unpremul_u16(g, a);
                    b = unpremul_u16(b, a);
                }
                let af = a as f32 * (1.0 / 65535.0);
                let blend = |v: u16| {
                    encoded_f32_to_linear(af * (v as f32 * (1.0 / 65535.0)) + (1.0 - af) * bg)
                };
                [blend(r), blend(g), blend(b)]
            }
            (SampleLayout::GRAY16, Transfer::Srgb) => {
                let v = crate::input::srgb_to_linear(read_u16(px) as f32 * (1.0 / 65535.0));
                [v; 3]
            }
            (SampleLayout::RGBF32, Transfer::Srgb) => [
                encoded_f32_to_linear(read_f32(&px[0..])),
                encoded_f32_to_linear(read_f32(&px[4..])),
                encoded_f32_to_linear(read_f32(&px[8..])),
            ],
            (SampleLayout::RGBAF32, Transfer::Srgb) => {
                let mut r = read_f32(&px[0..]);
                let mut g = read_f32(&px[4..]);
                let mut b = read_f32(&px[8..]);
                if !self.has_alpha {
                    return [
                        encoded_f32_to_linear(r),
                        encoded_f32_to_linear(g),
                        encoded_f32_to_linear(b),
                    ];
                }
                let af = read_f32(&px[12..]);
                if self.premult {
                    r = unpremul_f32(r, af);
                    g = unpremul_f32(g, af);
                    b = unpremul_f32(b, af);
                }
                let blend = |v: f32| encoded_f32_to_linear(af * v + (1.0 - af) * bg);
                [blend(r), blend(g), blend(b)]
            }
            (SampleLayout::RGBF32, Transfer::Linear) => {
                [read_f32(&px[0..]), read_f32(&px[4..]), read_f32(&px[8..])]
            }
            (SampleLayout::RGBAF32, Transfer::Linear) => {
                let mut r = read_f32(&px[0..]);
                let mut g = read_f32(&px[4..]);
                let mut b = read_f32(&px[8..]);
                if !self.has_alpha {
                    return [r, g, b];
                }
                let af = read_f32(&px[12..]);
                if self.premult {
                    r = unpremul_f32(r, af);
                    g = unpremul_f32(g, af);
                    b = unpremul_f32(b, af);
                }
                let blend = |v: f32| af * v + (1.0 - af) * bg;
                [blend(r), blend(g), blend(b)]
            }
            (SampleLayout::GRAYF32, Transfer::Linear) => [read_f32(px); 3],
            (SampleLayout::GRAYAF32, Transfer::Linear) => {
                let mut g = read_f32(&px[0..]);
                if !self.has_alpha {
                    return [g; 3];
                }
                let af = read_f32(&px[4..]);
                if self.premult {
                    g = unpremul_f32(g, af);
                }
                [af * g + (1.0 - af) * bg; 3]
            }
            _ => unreachable!("validated SDR format"),
        }
    }

    fn linearize_rows_stop(
        &self,
        y0: usize,
        y1: usize,
        bg: f32,
        pad_to_8: bool,
        stop: &dyn enough::Stop,
    ) -> Result<[Vec<f32>; 3], enough::StopReason> {
        let stop = stop.may_stop().then_some(stop);
        let ow = if pad_to_8 {
            self.width.max(8)
        } else {
            self.width
        };
        let rows = y1.saturating_sub(y0);
        if ow == 0 || rows == 0 {
            return Ok([Vec::new(), Vec::new(), Vec::new()]);
        }
        let n = ow * rows;
        let mut out = [
            Vec::with_capacity(n),
            Vec::with_capacity(n),
            Vec::with_capacity(n),
        ];
        let bpp = self.layout.bytes_per_pixel();

        // Fast path: unpadded width & height (the 99.99% >= 8x8 case).
        if ow == self.width && y1 <= self.height {
            match (self.layout, self.transfer, self.has_alpha) {
                (SampleLayout::RGB8, Transfer::Srgb, false) => {
                    for (ri, y) in (y0..y1).enumerate() {
                        if ri & (LINEARIZE_STOP_ROWS - 1) == 0 {
                            stop.check()?;
                        }
                        let row = self.view.row(y as u32);
                        for px in row[..self.width * 3].chunks_exact(3) {
                            out[0].push(LINEAR_LUT_U8[px[0] as usize]);
                            out[1].push(LINEAR_LUT_U8[px[1] as usize]);
                            out[2].push(LINEAR_LUT_U8[px[2] as usize]);
                        }
                    }
                    return Ok(out);
                }
                (SampleLayout::RGBA8 | SampleLayout::RGBX8, Transfer::Srgb, false) => {
                    for (ri, y) in (y0..y1).enumerate() {
                        if ri & (LINEARIZE_STOP_ROWS - 1) == 0 {
                            stop.check()?;
                        }
                        let row = self.view.row(y as u32);
                        for px in row[..self.width * 4].chunks_exact(4) {
                            out[0].push(LINEAR_LUT_U8[px[0] as usize]);
                            out[1].push(LINEAR_LUT_U8[px[1] as usize]);
                            out[2].push(LINEAR_LUT_U8[px[2] as usize]);
                        }
                    }
                    return Ok(out);
                }
                (SampleLayout::BGRA8 | SampleLayout::BGRX8, Transfer::Srgb, false) => {
                    for (ri, y) in (y0..y1).enumerate() {
                        if ri & (LINEARIZE_STOP_ROWS - 1) == 0 {
                            stop.check()?;
                        }
                        let row = self.view.row(y as u32);
                        for px in row[..self.width * 4].chunks_exact(4) {
                            out[0].push(LINEAR_LUT_U8[px[2] as usize]);
                            out[1].push(LINEAR_LUT_U8[px[1] as usize]);
                            out[2].push(LINEAR_LUT_U8[px[0] as usize]);
                        }
                    }
                    return Ok(out);
                }
                (SampleLayout::RGBF32, Transfer::Linear, false) => {
                    for (ri, y) in (y0..y1).enumerate() {
                        if ri & (LINEARIZE_STOP_ROWS - 1) == 0 {
                            stop.check()?;
                        }
                        let row = self.view.row(y as u32);
                        for px in row[..self.width * 12].chunks_exact(12) {
                            out[0].push(read_f32(&px[0..]));
                            out[1].push(read_f32(&px[4..]));
                            out[2].push(read_f32(&px[8..]));
                        }
                    }
                    return Ok(out);
                }
                _ => {
                    for (ri, y) in (y0..y1).enumerate() {
                        if ri & (LINEARIZE_STOP_ROWS - 1) == 0 {
                            stop.check()?;
                        }
                        let row = self.view.row(y as u32);
                        for px in row[..self.width * bpp].chunks_exact(bpp) {
                            let rgb = self.decode_pixel(px, bg);
                            out[0].push(rgb[0]);
                            out[1].push(rgb[1]);
                            out[2].push(rgb[2]);
                        }
                    }
                    return Ok(out);
                }
            }
        }

        // Reflect-101 padded path (sub-8px inputs).
        for (ri, y) in (y0..y1).enumerate() {
            if ri & (LINEARIZE_STOP_ROWS - 1) == 0 {
                stop.check()?;
            }
            let sy = crate::reflect_index(y, self.height);
            let row = self.view.row(sy as u32);
            for x in 0..ow {
                let sx = crate::reflect_index(x, self.width);
                let px = &row[sx * bpp..(sx + 1) * bpp];
                let rgb = self.decode_pixel(px, bg);
                out[0].push(rgb[0]);
                out[1].push(rgb[1]);
                out[2].push(rgb[2]);
            }
        }
        Ok(out)
    }

    /// Linearize an opaque SDR [`PixelView`] into caller-owned reusable
    /// `scratch` planes with fallible reservation and finite-f32 validation
    /// (zero steady-state allocations when `scratch` capacity is sufficient).
    #[cfg(feature = "zenpsy")]
    pub(crate) fn linearize_into_scratch(
        &self,
        bg: f32,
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
        let is_gray = matches!(
            self.layout.order(),
            ChannelOrder::Gray | ChannelOrder::GrayAlpha
        );
        let float_channels = if is_gray { 1 } else { 3 };
        for y in 0..self.height {
            if y & (LINEARIZE_STOP_ROWS - 1) == 0 {
                stop.check().map_err(Ssimulacra2Error::Cancelled)?;
            }
            let row = self.view.row(y as u32);
            for px in row[..self.width * bpp].chunks_exact(bpp) {
                if check_float {
                    for c in 0..float_channels {
                        let v = read_f32(&px[c * 4..]);
                        if !v.is_finite() {
                            return Err(Ssimulacra2Error::InvalidPlanes(
                                "non-finite sample in SDR frame",
                            ));
                        }
                    }
                }
                let rgb = self.decode_pixel(px, bg);
                scratch[0].push(rgb[0]);
                scratch[1].push(rgb[1]);
                scratch[2].push(rgb[2]);
            }
        }
        Ok(())
    }
}

// ============================================================================
// HDR/PU21 funnel (`hdr-pu` feature)
// ============================================================================

/// Materialized linear nits planes produced by the deprecated PU21 path.
#[cfg(feature = "hdr-pu")]
pub(crate) struct NitsInput {
    pub(crate) planes: [Vec<f32>; 3],
    pub(crate) alpha: Option<Vec<f32>>,
    pub(crate) width: usize,
    pub(crate) height: usize,
}

/// Variant for the deprecated PU21 path: produces linear planes of
/// **absolute luminance in cd/m²** directly from `PixelView::row(y)` with no
/// intermediate whole-image copy (including on banded or premultiplied views).
///
/// Accepted descriptors:
/// - `Linear` f32 — treated as absolute nits directly.
/// - `Pq`/`Hlg` (u8/u16/f32) — EOTF-decoded to nits. BT.2020 primaries
///   are *not* gamut-converted (the opsin matrix consumes whatever
///   primaries the source declares — same convention as zensim's PU path).
#[cfg(feature = "hdr-pu")]
pub(crate) fn funnel_nits(slice: &PixelView<'_>) -> Result<NitsInput, Ssimulacra2Error> {
    use crate::pipeline::pu21;

    validate_view(slice)?;
    let desc = slice.format();
    let ColorInfo {
        transfer,
        range,
        alpha: alpha_mode,
        ..
    } = extract_rgb_or_gray_color(desc.color())?;
    let (w, h) = (slice.width() as usize, slice.height() as usize);
    let npix = checked_dimensions(w, h)?;
    if range != SignalRange::Full {
        return Err(Ssimulacra2Error::UnsupportedInput(
            "narrow/limited signal range — expand to full range upstream",
        ));
    }

    let pq = matches!(transfer, Transfer::Pq);
    let hlg = matches!(transfer, Transfer::Hlg(_));
    let linear = matches!(transfer, Transfer::Linear);
    if !(pq || hlg || linear) {
        return Err(Ssimulacra2Error::UnsupportedInput(
            "PU path needs Linear f32 (nits) or Pq/Hlg descriptors",
        ));
    }
    if linear
        && !matches!(
            desc.layout(),
            SampleLayout::RGBF32
                | SampleLayout::RGBAF32
                | SampleLayout::GRAYF32
                | SampleLayout::GRAYAF32
        )
    {
        return Err(Ssimulacra2Error::UnsupportedInput(
            "linear transfer requires an f32 format",
        ));
    }

    let (bytes, gray, bgr) = match desc.layout() {
        SampleLayout::RGB8 | SampleLayout::RGBA8 | SampleLayout::RGBX8 => (1, false, false),
        SampleLayout::BGRA8 | SampleLayout::BGRX8 => (1, false, true),
        SampleLayout::GRAY8 => (1, true, false),
        SampleLayout::RGB16 | SampleLayout::RGBA16 => (2, false, false),
        SampleLayout::GRAY16 | SampleLayout::GRAYA16 => (2, true, false),
        SampleLayout::RGBF32 | SampleLayout::RGBAF32 => (4, false, false),
        SampleLayout::GRAYF32 | SampleLayout::GRAYAF32 => (4, true, false),
        _ => {
            return Err(Ssimulacra2Error::UnsupportedInput(
                "PU path supports RGB/RGBA/Gray/GrayA layouts",
            ));
        }
    };

    let has_alpha = matches!(alpha_mode, AlphaMode::Straight | AlphaMode::Premultiplied);
    let premult = alpha_mode == AlphaMode::Premultiplied;
    let bpp = desc.layout().bytes_per_pixel();
    let decode01 = |v01: f32| -> f32 {
        if pq {
            pu21::pq_channel_to_nits(v01)
        } else {
            v01
        }
    };

    let mut planes = [
        Vec::with_capacity(npix),
        Vec::with_capacity(npix),
        Vec::with_capacity(npix),
    ];
    let mut alpha = has_alpha.then(|| Vec::with_capacity(npix));

    for y in 0..h {
        let row = slice.row(y as u32);
        for px in row[..w * bpp].chunks_exact(bpp) {
            let (rgb01, a_val) = match bytes {
                1 => {
                    let a_u8 = if has_alpha {
                        px[if gray { 1 } else { 3 }]
                    } else {
                        255
                    };
                    let ch = |raw: u8| {
                        let v = if premult { unpremul_u8(raw, a_u8) } else { raw };
                        v as f32 * (1.0 / 255.0)
                    };
                    let rgb = if gray {
                        [ch(px[0]); 3]
                    } else if bgr {
                        [ch(px[2]), ch(px[1]), ch(px[0])]
                    } else {
                        [ch(px[0]), ch(px[1]), ch(px[2])]
                    };
                    (rgb, has_alpha.then_some(a_u8 as f32 * (1.0 / 255.0)))
                }
                2 => {
                    let a_u16 = if has_alpha {
                        read_u16(&px[(if gray { 1 } else { 3 }) * 2..])
                    } else {
                        65535
                    };
                    let ch = |raw: u16| {
                        let v = if premult {
                            unpremul_u16(raw, a_u16)
                        } else {
                            raw
                        };
                        v as f32 * (1.0 / 65535.0)
                    };
                    let rgb = if gray {
                        [ch(read_u16(&px[0..])); 3]
                    } else if bgr {
                        [
                            ch(read_u16(&px[4..])),
                            ch(read_u16(&px[2..])),
                            ch(read_u16(&px[0..])),
                        ]
                    } else {
                        [
                            ch(read_u16(&px[0..])),
                            ch(read_u16(&px[2..])),
                            ch(read_u16(&px[4..])),
                        ]
                    };
                    (rgb, has_alpha.then_some(a_u16 as f32 * (1.0 / 65535.0)))
                }
                _ => {
                    let a_f = if has_alpha {
                        read_f32(&px[(if gray { 1 } else { 3 }) * 4..])
                    } else {
                        1.0
                    };
                    let ch = |raw: f32| if premult { unpremul_f32(raw, a_f) } else { raw };
                    let rgb = if gray {
                        [ch(read_f32(&px[0..])); 3]
                    } else if bgr {
                        [
                            ch(read_f32(&px[8..])),
                            ch(read_f32(&px[4..])),
                            ch(read_f32(&px[0..])),
                        ]
                    } else {
                        [
                            ch(read_f32(&px[0..])),
                            ch(read_f32(&px[4..])),
                            ch(read_f32(&px[8..])),
                        ]
                    };
                    (rgb, has_alpha.then_some(a_f))
                }
            };
            if hlg {
                let n = pu21::hlg_triple_to_nits(rgb01);
                for c in 0..3 {
                    planes[c].push(if gray { n[0] } else { n[c] });
                }
            } else if gray {
                let g = decode01(rgb01[0]);
                planes[0].push(g);
                planes[1].push(g);
                planes[2].push(g);
            } else {
                planes[0].push(decode01(rgb01[0]));
                planes[1].push(decode01(rgb01[1]));
                planes[2].push(decode01(rgb01[2]));
            }
            if let (Some(dst), Some(av)) = (alpha.as_mut(), a_val) {
                dst.push(av);
            }
        }
    }

    Ok(NitsInput {
        planes,
        alpha,
        width: w,
        height: h,
    })
}

#[cfg(test)]
mod tests;
