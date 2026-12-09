//! Owned reference-side pyramid for repeated SDR and native HDR comparisons.
//! Construction and comparisons honor backend selection and cancellation.
//! Strip options apply to comparisons only; reference storage remains full-image.

use crate::pipeline::precompute::ReferenceCache;
use crate::{MAX_IMAGE_PIXELS, Ssimulacra2Config, Ssimulacra2Error};
use zenpixels::PixelView;

/// Precomputed SSIMULACRA2 reference state for fast repeated comparisons.
///
/// Stores the reference-side per-scale planes (XYB, μ, σ) so comparing
/// multiple distorted images against the same source skips that work
/// entirely. `Clone` deep-copies the planes — keep one instance per
/// batch loop. `Send`/`Sync`: one reference can be shared across worker
/// threads.
///
/// Images below the metric's 8×8 pyramid floor are reflect-padded at
/// construction (the crate-level extension — the reference binary
/// refuses them), matching [`crate::compute_ssimulacra2`].
#[derive(Clone, Debug)]
pub struct Ssimulacra2Reference {
    cache: ReferenceCache,
    pub(crate) native_hdr: bool,
    /// Dimensions of the source as the caller supplied it (before any
    /// sub-8px reflect-padding) — `compare*` validates the distorted
    /// side against these.
    original_width: usize,
    original_height: usize,
}

impl Ssimulacra2Reference {
    /// Precompute the reference pipeline for `source`.
    ///
    /// Inputs use the same descriptor-driven conversion as
    /// [`crate::compute_ssimulacra2`].
    ///
    /// # Errors
    /// - [`Ssimulacra2Error::InvalidImageSize`] if the image is empty
    ///   (0×0).
    /// - [`Ssimulacra2Error::ImageTooLarge`] if the (padded) image
    ///   exceeds [`MAX_IMAGE_PIXELS`].
    pub fn new(source: &PixelView<'_>) -> Result<Self, Ssimulacra2Error> {
        Self::new_with_config(source, &Ssimulacra2Config::default())
    }

    /// [`Self::new`] with explicit options — `impl_type` chooses the
    /// scalar-oracle or SIMD kernels (bit-identical output); `stop`
    /// allows cooperative cancellation of the precompute itself.
    /// `strip` must be `None`; otherwise returns
    /// [`crate::Ssimulacra2Error::InvalidConfiguration`].
    pub fn new_with_config(
        source: &PixelView<'_>,
        config: &Ssimulacra2Config<'_>,
    ) -> Result<Self, Ssimulacra2Error> {
        config.check_stop()?;
        if config.strip.is_some() {
            return Err(Ssimulacra2Error::InvalidConfiguration(
                "reference construction stores full-image scales; strips apply to comparison only",
            ));
        }
        let kernel = crate::pipeline::Kernel::from_impl(config.impl_type);
        use crate::source::PreparedInput;
        let prepared = crate::source::funnel(source)?;
        let (w, h) = prepared.dims();
        let count = crate::pipeline::precompute::planar_scale_count(w.max(8), h.max(8))
            * if crate::prepared_has_alpha(&prepared) {
                2
            } else {
                1
            };
        config.observed(|pulse| {
            crate::progress::scales(pulse, "prepare reference scales", count, |pulse| {
                let stop: &dyn enough::Stop = pulse;
                match prepared {
                    PreparedInput::Encoded(e) => {
                        let ow = e.width;
                        let oh = e.height;
                        let padded = e.reflect_padded(8);
                        if padded.width * padded.height > MAX_IMAGE_PIXELS {
                            return Err(Ssimulacra2Error::ImageTooLarge {
                                actual: padded.width * padded.height,
                            });
                        }
                        Ok(Self {
                            cache: ReferenceCache::new_with_options(&padded, kernel, pulse)?,
                            native_hdr: false,
                            original_width: ow,
                            original_height: oh,
                        })
                    }
                    p @ (PreparedInput::Linear { .. } | PreparedInput::Native(_)) => {
                        let (ow, oh) = p.dims();
                        let (w, h) = (ow.max(8), oh.max(8));
                        if w * h > MAX_IMAGE_PIXELS {
                            return Err(Ssimulacra2Error::ImageTooLarge { actual: w * h });
                        }
                        // Reference alpha compositing — two backgrounds on the ref
                        // side, before transfer decoding and gamut conversion.
                        let has_alpha = crate::prepared_has_alpha(&p);
                        let sets = if has_alpha {
                            vec![
                                pad_or_pass(
                                    crate::linearize_prepared_stop(&p, 0.1, stop)
                                        .map_err(Ssimulacra2Error::Cancelled)?,
                                    ow,
                                    oh,
                                    w,
                                    h,
                                ),
                                pad_or_pass(
                                    crate::linearize_prepared_stop(&p, 0.9, stop)
                                        .map_err(Ssimulacra2Error::Cancelled)?,
                                    ow,
                                    oh,
                                    w,
                                    h,
                                ),
                            ]
                        } else {
                            vec![pad_or_pass(
                                crate::linearize_prepared_stop(&p, 0.5, stop)
                                    .map_err(Ssimulacra2Error::Cancelled)?,
                                ow,
                                oh,
                                w,
                                h,
                            )]
                        };
                        Ok(Self {
                            cache: ReferenceCache::new_linear_sets_with_options(
                                sets,
                                w,
                                h,
                                has_alpha,
                                kernel,
                                pulse,
                                p.intensity_target(),
                            )?,
                            original_width: ow,
                            original_height: oh,
                            native_hdr: matches!(p, PreparedInput::Native(_)),
                        })
                    }
                }
            })
        })
    }

    /// Compare a distorted image against the precomputed reference.
    ///
    /// Bit-identical to [`crate::compute_ssimulacra2`] on the same pair
    /// (encoded, linear and native HDR inputs alike).
    ///
    /// # Errors
    /// - [`Ssimulacra2Error::NonMatchingImageDimensions`] if dimensions
    ///   differ from the source used at construction.
    pub fn compare(&self, distorted: &PixelView<'_>) -> Result<f64, Ssimulacra2Error> {
        self.compare_with_config(distorted, &Ssimulacra2Config::default())
    }

    /// [`Self::compare`] with per-call options — `strip` bounds the
    /// distorted side's memory, `stop` enables cooperative cancellation
    /// (checked at scale boundaries / per strip).
    /// Native HDR comparisons reject strip options; they use whole-image planes.
    ///
    /// # Errors
    /// As [`Self::compare`], plus [`Ssimulacra2Error::Cancelled`].
    pub fn compare_with_config(
        &self,
        distorted: &PixelView<'_>,
        config: &Ssimulacra2Config<'_>,
    ) -> Result<f64, Ssimulacra2Error> {
        config.check_stop()?;
        if config.strip.is_some() {
            return config.observed(|pulse| {
                crate::progress::unit(pulse, "compare strips", |leaf| {
                    self.compare_strip_inner(distorted, &config.with_pulse(leaf))
                })
            });
        }
        use crate::source::PreparedInput;
        let p = crate::source::funnel(distorted)?;
        if p.dims() != (self.original_width, self.original_height) {
            return Err(Ssimulacra2Error::NonMatchingImageDimensions);
        }
        let count = self.num_scales()
            * if self.cache.has_alpha() || crate::prepared_has_alpha(&p) {
                2
            } else {
                1
            };
        config.observed(|pulse| {
            crate::progress::scales(pulse, "compare reference scales", count, |pulse| {
                let stop: &dyn enough::Stop = pulse;
                match p {
                    PreparedInput::Encoded(e) => {
                        let padded = e.reflect_padded(8);
                        self.cache.compare_stop_kernel(
                            &padded,
                            pulse,
                            crate::pipeline::Kernel::from_impl(config.impl_type),
                        )
                    }
                    p @ (PreparedInput::Linear { .. } | PreparedInput::Native(_)) => {
                        let (w, h) = (self.cache.width(), self.cache.height());
                        // Evaluate dist against each ref stack; the stack's bg
                        // (0.1/0.9 for alpha caches, 0.5 otherwise) drives the
                        // dist-side premultiply — same pairing as compare_stop.
                        let bgs: &[f32] = if self.cache.has_alpha() || crate::prepared_has_alpha(&p)
                        {
                            &[0.1, 0.9]
                        } else {
                            &[0.5]
                        };
                        let mut best = f64::INFINITY;
                        for (si, &bg) in bgs.iter().enumerate() {
                            let planes = pad_or_pass(
                                crate::linearize_prepared_stop(&p, bg, stop)
                                    .map_err(Ssimulacra2Error::Cancelled)?,
                                self.original_width,
                                self.original_height,
                                w,
                                h,
                            );
                            best = best.min(self.cache.compare_linear_stack_stop(
                                if self.cache.has_alpha() { si } else { 0 },
                                planes,
                                w,
                                h,
                                pulse,
                                crate::pipeline::Kernel::from_impl(config.impl_type),
                                p.intensity_target(),
                            )?);
                        }
                        Ok(best)
                    }
                }
            })
        })
    }

    /// Compare a distorted image against the precomputed reference and
    /// return the per-pixel terms behind the score, for quantization loops
    /// that score many candidates against one source.
    ///
    /// Bit-identical to [`crate::compute_ssimulacra2_maps`] on the same pair
    /// (score, every map value and the alpha background); the score equals
    /// [`Self::compare`]. [`crate::Ssimulacra2Maps::diffmap`] fuses the terms
    /// into one full-resolution map.
    ///
    /// # Errors
    /// As [`Self::compare`].
    pub fn compare_with_maps(
        &self,
        distorted: &PixelView<'_>,
    ) -> Result<crate::Ssimulacra2Maps, Ssimulacra2Error> {
        self.compare_with_maps_with_config(distorted, &Ssimulacra2Config::default())
    }

    /// [`Self::compare_with_maps`] with per-call options (`impl_type`,
    /// `stop`). `strip` must be `None`: maps need whole-image evaluation.
    ///
    /// # Errors
    /// As [`Self::compare_with_config`], plus
    /// [`Ssimulacra2Error::InvalidConfiguration`] when `strip` is set.
    pub fn compare_with_maps_with_config(
        &self,
        distorted: &PixelView<'_>,
        config: &Ssimulacra2Config<'_>,
    ) -> Result<crate::Ssimulacra2Maps, Ssimulacra2Error> {
        config.check_stop()?;
        if config.strip.is_some() {
            return Err(Ssimulacra2Error::InvalidConfiguration(
                "spatial maps need whole-image evaluation; strip evaluation is not supported",
            ));
        }
        use crate::source::PreparedInput;
        let kernel = crate::pipeline::Kernel::from_impl(config.impl_type);
        let p = crate::source::funnel(distorted)?;
        if p.dims() != (self.original_width, self.original_height) {
            return Err(Ssimulacra2Error::NonMatchingImageDimensions);
        }
        let count = self.num_scales()
            * if self.cache.has_alpha() || crate::prepared_has_alpha(&p) {
                2
            } else {
                1
            };
        config.observed(|pulse| {
            crate::progress::scales(pulse, "compare map scales", count, |pulse| {
                let stop: &dyn enough::Stop = pulse;
                let (score, scales, alpha_background) = match p {
                    PreparedInput::Encoded(e) => {
                        self.cache
                            .compare_maps_kernel(&e.reflect_padded(8), pulse, kernel)?
                    }
                    p @ (PreparedInput::Linear { .. } | PreparedInput::Native(_)) => {
                        let (w, h) = (self.cache.width(), self.cache.height());
                        let run = |si: usize, bg: f32| {
                            let planes = pad_or_pass(
                                crate::linearize_prepared_stop(&p, bg, stop)
                                    .map_err(Ssimulacra2Error::Cancelled)?,
                                self.original_width,
                                self.original_height,
                                w,
                                h,
                            );
                            self.cache.compare_linear_stack_maps(
                                if self.cache.has_alpha() { si } else { 0 },
                                planes,
                                w,
                                h,
                                pulse,
                                kernel,
                                p.intensity_target(),
                            )
                        };
                        if self.cache.has_alpha() || crate::prepared_has_alpha(&p) {
                            let (lo, lo_maps) = run(0, 0.1)?;
                            let (hi, hi_maps) = run(1, 0.9)?;
                            let score = lo.min(hi);
                            let (maps, bg) = crate::pipeline::pick_alpha_maps(
                                score,
                                lo,
                                Some(lo_maps),
                                hi,
                                Some(hi_maps),
                            )
                            .expect("both backgrounds produced maps");
                            (score, maps, bg)
                        } else {
                            let (score, maps) = run(0, 0.5)?;
                            (score, maps, None)
                        }
                    }
                };
                Ok(crate::Ssimulacra2Maps {
                    score,
                    scales,
                    alpha_background,
                    width: self.original_width,
                    height: self.original_height,
                })
            })
        })
    }

    /// Source width in pixels (as supplied at construction).
    #[must_use]
    pub fn width(&self) -> usize {
        self.original_width
    }

    /// Source height in pixels (as supplied at construction).
    #[must_use]
    pub fn height(&self) -> usize {
        self.original_height
    }

    /// Number of precomputed scales (image-size dependent, 1–6).
    #[must_use]
    pub fn num_scales(&self) -> usize {
        self.cache.num_scales()
    }

    /// The underlying pipeline cache — shared with the strip module.
    pub(crate) fn cache(&self) -> &ReferenceCache {
        &self.cache
    }
}

/// Mirror-pad linear planes to the 8px pyramid floor when needed.
fn pad_or_pass(planes: [Vec<f32>; 3], w: usize, h: usize, pw: usize, ph: usize) -> [Vec<f32>; 3] {
    if pw == w && ph == h {
        planes
    } else {
        crate::pad_planes(planes, w, h, pw, ph)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{compute_ssimulacra2, compute_ssimulacra2_with_config};
    use zenpixels::{PixelFormat, PixelView, Transfer};

    fn srgb_f32(data: &[[f32; 3]], w: usize, h: usize) -> PixelView<'_> {
        PixelView::new(
            bytemuck::cast_slice(data),
            w as u32,
            h as u32,
            w * 12,
            zenpixels::PixelFormat::new(
                zenpixels::SampleLayout::RGBF32,
                zenpixels::ColorSpace::LINEAR_SRGB,
            )
            .unwrap()
            .with_transfer(Transfer::Srgb)
            .unwrap(),
        )
        .unwrap()
    }

    fn lin_f32(data: &[[f32; 3]], w: usize, h: usize) -> PixelView<'_> {
        PixelView::new(
            bytemuck::cast_slice(data),
            w as u32,
            h as u32,
            w * 12,
            PixelFormat::RGBF32_LINEAR,
        )
        .unwrap()
    }

    /// sRGB-encoded f32 raster (values k/255 — on the u8 grid).
    fn rgb8(img: &image::RgbImage) -> (Vec<[f32; 3]>, usize, usize) {
        let (w, h) = img.dimensions();
        let px: Vec<[f32; 3]> = img
            .pixels()
            .map(|p| {
                [
                    p[0] as f32 / 255.0,
                    p[1] as f32 / 255.0,
                    p[2] as f32 / 255.0,
                ]
            })
            .collect();
        (px, w as usize, h as usize)
    }

    fn tank() -> (Vec<[f32; 3]>, Vec<[f32; 3]>, usize, usize) {
        let base = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("test_data");
        let mk = |name: &str| rgb8(&image::open(base.join(name)).unwrap().to_rgb8());
        let (a, wa, ha) = mk("tank_source.png");
        let (b, wb, hb) = mk("tank_distorted.png");
        assert_eq!((wa, ha), (wb, hb));
        (a, b, wa, ha)
    }

    #[test]
    fn test_precompute_matches_full_compute() {
        let (a, b, w, h) = tank();
        let full = compute_ssimulacra2(&srgb_f32(&a, w, h), &srgb_f32(&b, w, h)).unwrap();
        let ref_ = Ssimulacra2Reference::new(&srgb_f32(&a, w, h)).unwrap();
        let cached = ref_.compare(&srgb_f32(&b, w, h)).unwrap();
        // bit-identical — same kernel family on both paths
        assert_eq!(full, cached, "one-shot {full} != cached {cached}");
    }

    #[test]
    fn test_precompute_scalar_matches_default() {
        let (a, b, w, h) = tank();
        let scalar = Ssimulacra2Reference::new_with_config(
            &srgb_f32(&a, w, h),
            &Ssimulacra2Config::scalar(),
        )
        .unwrap();
        let simd = Ssimulacra2Reference::new(&srgb_f32(&a, w, h)).unwrap();
        assert_eq!(
            scalar.compare(&srgb_f32(&b, w, h)).unwrap(),
            simd.compare(&srgb_f32(&b, w, h)).unwrap(),
        );
    }

    #[test]
    fn test_precompute_dimension_mismatch() {
        let (a, _b, w, h) = tank();
        let ref_ = Ssimulacra2Reference::new(&srgb_f32(&a, w, h)).unwrap();
        // 1×1 — smaller than the reference; still mismatched vs the
        // 512² source.
        let tiny = vec![[0.5f32; 3]];
        assert_eq!(
            ref_.compare(&lin_f32(&tiny, 1, 1)),
            Err(Ssimulacra2Error::NonMatchingImageDimensions)
        );
    }

    #[test]
    fn test_sub_8_reference_pads_and_matches_one_shot() {
        // 7×5 source — below the pyramid floor: `new` reflect-pads it to
        // 8×8, `compute_ssimulacra2` pads identically.
        let mk = |seed: u32| {
            let px: Vec<[f32; 3]> = (0..7 * 5)
                .map(|i| {
                    let v = (((i as u32).wrapping_mul(2654435761u32) ^ seed) >> 20) as u8;
                    [v as f32 / 255.0, v as f32 / 510.0, 1.0 - v as f32 / 255.0]
                })
                .collect();
            px
        };
        let a = mk(0xabcdef);
        let b = mk(0x123456);
        let full = compute_ssimulacra2(&srgb_f32(&a, 7, 5), &srgb_f32(&b, 7, 5)).unwrap();
        let ref_ = Ssimulacra2Reference::new(&srgb_f32(&a, 7, 5)).unwrap();
        assert_eq!(full, ref_.compare(&srgb_f32(&b, 7, 5)).unwrap());
        assert_eq!(ref_.width(), 7);
        assert_eq!(ref_.height(), 5);
    }

    #[test]
    fn test_sub_8_reference_rejects_mismatched_dims() {
        let tiny = vec![[0.5f32; 3]; 7 * 5];
        let ref_ = Ssimulacra2Reference::new(&lin_f32(&tiny, 7, 5)).unwrap();
        let larger = vec![[0.5f32; 3]; 16 * 16];
        assert_eq!(
            ref_.compare(&lin_f32(&larger, 16, 16)),
            Err(Ssimulacra2Error::NonMatchingImageDimensions)
        );
    }

    #[test]
    fn test_precompute_metadata() {
        let (a, _b, w, h) = tank();
        let ref_ = Ssimulacra2Reference::new(&srgb_f32(&a, w, h)).unwrap();
        assert_eq!(ref_.width(), w);
        assert_eq!(ref_.height(), h);
        assert!((1..=6).contains(&ref_.num_scales()));
    }

    #[test]
    fn test_precompute_linear_source() {
        // LinearRgbImage input — no encoded form, cache built from
        // linear planes; must match one-shot compute bit-for-bit.
        let px: Vec<[f32; 3]> = (0..64 * 64)
            .map(|i| {
                let f = (i as f32 * 0.6180339) % 1.0;
                [f, f * 0.7, f * 0.3]
            })
            .collect();
        let px2: Vec<[f32; 3]> = px.iter().map(|p| [p[0] * 0.95, p[1], p[2]]).collect();
        let full = compute_ssimulacra2_with_config(
            &lin_f32(&px, 64, 64),
            &lin_f32(&px2, 64, 64),
            &Ssimulacra2Config::default(),
        )
        .unwrap();
        let ref_ = Ssimulacra2Reference::new(&lin_f32(&px, 64, 64)).unwrap();
        assert_eq!(full, ref_.compare(&lin_f32(&px2, 64, 64)).unwrap());
    }
}

/// Borrowed opaque linear-sRGB planes with independent sample strides.
/// Values are in the SDR linear domain (1.0 is SDR white); no transfer or gamut
/// conversion is performed. Active samples must be finite; padding is ignored.
/// The native planar API requires at least 8×8 pixels.
#[derive(Clone, Copy, Debug)]
pub struct LinearRgbPlanes<'a> {
    planes: [&'a [f32]; 3],
    strides: [usize; 3],
    width: usize,
    height: usize,
}
impl<'a> LinearRgbPlanes<'a> {
    /// Validate dimensions, independent strides, storage and active samples.
    pub fn new(
        planes: [&'a [f32]; 3],
        width: usize,
        height: usize,
        strides: [usize; 3],
    ) -> Result<Self, Ssimulacra2Error> {
        let input = Self {
            planes,
            strides,
            width,
            height,
        };
        input.validate()?;
        Ok(input)
    }
    /// Active width.
    pub fn width(self) -> usize {
        self.width
    }
    /// Active height.
    pub fn height(self) -> usize {
        self.height
    }
    pub(crate) fn row(self, channel: usize, y: usize) -> &'a [f32] {
        let start = y * self.strides[channel];
        &self.planes[channel][start..start + self.width]
    }
    pub(crate) fn validate(self) -> Result<(), Ssimulacra2Error> {
        if self.width < 8 || self.height < 8 {
            return Err(Ssimulacra2Error::InvalidImageSize);
        }
        let n = self
            .width
            .checked_mul(self.height)
            .ok_or(Ssimulacra2Error::ImageTooLarge { actual: usize::MAX })?;
        if n > MAX_IMAGE_PIXELS {
            return Err(Ssimulacra2Error::ImageTooLarge { actual: n });
        }
        for c in 0..3 {
            let len = (self.height - 1)
                .checked_mul(self.strides[c])
                .and_then(|n| n.checked_add(self.width));
            if self.strides[c] < self.width || len.is_none_or(|n| n > self.planes[c].len()) {
                return Err(Ssimulacra2Error::InvalidPlanes(
                    "stride or backing storage is too short",
                ));
            }
            for y in 0..self.height {
                if self.row(c, y).iter().any(|v| !v.is_finite()) {
                    return Err(Ssimulacra2Error::InvalidPlanes("nonfinite active sample"));
                }
            }
        }
        Ok(())
    }
}

impl Ssimulacra2Reference {
    /// Own a reference pyramid directly from strided linear-sRGB planes.
    /// Copies into working RGB planes, without an interleaved packing buffer.
    pub fn new_linear_planes(source: LinearRgbPlanes<'_>) -> Result<Self, Ssimulacra2Error> {
        Self::new_linear_planes_with_config(source, &Ssimulacra2Config::default())
    }
    /// Planar construction with backend selection and cancellation. Strips are refused.
    pub fn new_linear_planes_with_config(
        source: LinearRgbPlanes<'_>,
        config: &Ssimulacra2Config<'_>,
    ) -> Result<Self, Ssimulacra2Error> {
        config.check_stop()?;
        if config.strip.is_some() {
            return Err(Ssimulacra2Error::InvalidConfiguration(
                "planar reference requires whole-image evaluation",
            ));
        }
        source.validate()?;
        let (w, h) = (source.width, source.height);
        config.observed(|pulse| {
            crate::progress::scales(
                pulse,
                "prepare planar reference scales",
                crate::pipeline::precompute::planar_scale_count(w, h),
                |pulse| {
                    let mut planes: [Vec<f32>; 3] = Default::default();
                    for (c, p) in planes.iter_mut().enumerate() {
                        p.try_reserve_exact(w * h)
                            .map_err(|_| Ssimulacra2Error::AllocationFailed)?;
                        for y in 0..h {
                            p.extend_from_slice(source.row(c, y));
                        }
                    }
                    Ok(Self {
                        cache: ReferenceCache::new_linear_sets_with_options(
                            vec![planes],
                            w,
                            h,
                            false,
                            crate::pipeline::Kernel::from_impl(config.impl_type),
                            pulse,
                            255.0,
                        )?,
                        native_hdr: false,
                        original_width: w,
                        original_height: h,
                    })
                },
            )
        })
    }
    /// Compare native strided linear planes, reusing candidate buffers.
    pub fn compare_linear_planes(
        &self,
        candidate: LinearRgbPlanes<'_>,
        scratch: &mut crate::Ssimulacra2Scratch,
    ) -> Result<f64, Ssimulacra2Error> {
        self.compare_region_linear_planes((0, 0, self.width(), self.height()), candidate, scratch)
    }
    /// Compare an aligned region by borrowing this parent's per-scale XYB, mean
    /// and variance planes at `(x >> scale, y >> scale)`. No reference planes are
    /// allocated or recomputed. Candidate blur boundaries are local to the region;
    /// cached reference statistics retain parent context, so this is not a fresh crop.
    ///
    /// Regions must be at least 8×8 and inside the parent. Origins and non-edge
    /// extents must align to `2^(active_scales-1)`. Parent right/bottom edges may
    /// have partial blocks. Only opaque SDR caches support this planar operation.
    pub fn compare_region_linear_planes(
        &self,
        rect: (usize, usize, usize, usize),
        candidate: LinearRgbPlanes<'_>,
        scratch: &mut crate::Ssimulacra2Scratch,
    ) -> Result<f64, Ssimulacra2Error> {
        self.compare_region_linear_planes_with_config(
            rect,
            candidate,
            scratch,
            &Ssimulacra2Config::default(),
        )
    }
    /// Region comparison with backend selection and cancellation. Strips are refused.
    pub fn compare_region_linear_planes_with_config(
        &self,
        rect: (usize, usize, usize, usize),
        candidate: LinearRgbPlanes<'_>,
        scratch: &mut crate::Ssimulacra2Scratch,
        config: &Ssimulacra2Config<'_>,
    ) -> Result<f64, Ssimulacra2Error> {
        Ok(self
            .planar_region(rect, candidate, scratch, config, false)?
            .score)
    }
    /// Planar region comparison with native per-scale diagnostics.
    /// Has the same parent-cache semantics as [`Self::compare_region_linear_planes`].
    pub fn compare_region_linear_planes_with_maps(
        &self,
        rect: (usize, usize, usize, usize),
        candidate: LinearRgbPlanes<'_>,
        scratch: &mut crate::Ssimulacra2Scratch,
        config: &Ssimulacra2Config<'_>,
    ) -> Result<crate::Ssimulacra2Maps, Ssimulacra2Error> {
        self.planar_region(rect, candidate, scratch, config, true)
    }
    pub(crate) fn check_planar_region(
        &self,
        rect: (usize, usize, usize, usize),
    ) -> Result<usize, Ssimulacra2Error> {
        if self.native_hdr || self.cache.has_alpha() {
            return Err(Ssimulacra2Error::UnsupportedInput(
                "native planes require an opaque SDR reference",
            ));
        }
        let count = self.cache.validate_region(rect)?;
        if rect
            .0
            .checked_add(rect.2)
            .is_none_or(|right| right > self.original_width)
            || rect
                .1
                .checked_add(rect.3)
                .is_none_or(|bottom| bottom > self.original_height)
        {
            return Err(Ssimulacra2Error::InvalidPlanes(
                "region outside original reference",
            ));
        }
        Ok(count)
    }
    fn planar_region(
        &self,
        rect: (usize, usize, usize, usize),
        candidate: LinearRgbPlanes<'_>,
        scratch: &mut crate::Ssimulacra2Scratch,
        config: &Ssimulacra2Config<'_>,
        maps: bool,
    ) -> Result<crate::Ssimulacra2Maps, Ssimulacra2Error> {
        config.check_stop()?;
        if config.strip.is_some() {
            return Err(Ssimulacra2Error::InvalidConfiguration(
                "planar comparison requires whole-image evaluation",
            ));
        }
        let count = self.check_planar_region(rect)?;
        config.observed(|pulse| {
            crate::progress::scales(
                pulse,
                "compare parent-cache region scales",
                count,
                |pulse| {
                    self.cache.compare_planar_region(
                        rect,
                        candidate,
                        scratch,
                        crate::pipeline::Kernel::from_impl(config.impl_type),
                        pulse,
                        maps,
                    )
                },
            )
        })
    }
    /// Bytes retained by this owned cache, including allocation capacities.
    pub fn memory_bytes(&self) -> usize {
        core::mem::size_of::<Self>() - core::mem::size_of::<ReferenceCache>()
            + self.cache.memory_bytes()
    }
}

#[cfg(test)]
mod planar_tests {
    use super::*;
    use crate::{SimdImpl, Ssimulacra2Scratch};
    fn data(w: usize, h: usize) -> Vec<[f32; 3]> {
        (0..w * h)
            .map(|i| {
                let v = ((i * 127 + i / w * 19) % 1021) as f32 / 1021.0;
                [v, v * 0.7, 1.0 - v * 0.8]
            })
            .collect()
    }
    fn planes(data: &[[f32; 3]], w: usize, h: usize) -> [Vec<f32>; 3] {
        std::array::from_fn(|c| {
            let stride = w + c + 1;
            let mut p = vec![f32::NAN; stride * (h - 1) + w];
            for y in 0..h {
                for x in 0..w {
                    p[y * stride + x] = data[y * w + x][c];
                }
            }
            p
        })
    }
    fn view(p: &[Vec<f32>; 3], w: usize, h: usize) -> LinearRgbPlanes<'_> {
        LinearRgbPlanes::new(p.each_ref().map(Vec::as_slice), w, h, [w + 1, w + 2, w + 3]).unwrap()
    }
    #[test]
    fn strided_planar_exact_packed_parity_and_scratch_reuse() {
        for (w, h) in [(64, 64), (97, 73), (131, 129)] {
            let a = data(w, h);
            let b: Vec<_> = a.iter().map(|p| [p[0] * 0.94, p[1] * 0.97, p[2]]).collect();
            let (ap, bp) = (planes(&a, w, h), planes(&b, w, h));
            let packed = |p: &[[f32; 3]]| {
                Ssimulacra2Reference::new(
                    &PixelView::new(
                        bytemuck::cast_slice(p),
                        w as u32,
                        h as u32,
                        w * 12,
                        zenpixels::PixelFormat::RGBF32_LINEAR,
                    )
                    .unwrap(),
                )
                .unwrap()
            };
            let source = packed(&a);
            for backend in [SimdImpl::Scalar, SimdImpl::Simd] {
                let config = Ssimulacra2Config::new(backend);
                let r =
                    Ssimulacra2Reference::new_linear_planes_with_config(view(&ap, w, h), &config)
                        .unwrap();
                let expected = source
                    .compare_with_config(
                        &PixelView::new(
                            bytemuck::cast_slice(&b),
                            w as u32,
                            h as u32,
                            w * 12,
                            zenpixels::PixelFormat::RGBF32_LINEAR,
                        )
                        .unwrap(),
                        &config,
                    )
                    .unwrap();
                let mut scratch = Ssimulacra2Scratch::default();
                let rect = (0, 0, w, h);
                let actual = r
                    .compare_region_linear_planes_with_config(
                        rect,
                        view(&bp, w, h),
                        &mut scratch,
                        &config,
                    )
                    .unwrap();
                assert_eq!(actual.to_bits(), expected.to_bits(), "{w}x{h} {backend:?}");
                let maps = r
                    .compare_region_linear_planes_with_maps(
                        rect,
                        view(&bp, w, h),
                        &mut scratch,
                        &config,
                    )
                    .unwrap();
                assert_eq!(maps.score.to_bits(), expected.to_bits());
                let old = source
                    .compare_with_maps_with_config(
                        &PixelView::new(
                            bytemuck::cast_slice(&b),
                            w as u32,
                            h as u32,
                            w * 12,
                            zenpixels::PixelFormat::RGBF32_LINEAR,
                        )
                        .unwrap(),
                        &config,
                    )
                    .unwrap();
                for (a, b) in maps.scales.iter().zip(&old.scales) {
                    assert_eq!(a.ssim, b.ssim);
                    assert_eq!(a.artifact, b.artifact);
                    assert_eq!(a.detail_lost, b.detail_lost);
                }
                assert_eq!(
                    r.compare_region_linear_planes_with_config(
                        rect,
                        view(&bp, w, h),
                        &mut scratch,
                        &config
                    )
                    .unwrap()
                    .to_bits(),
                    expected.to_bits()
                );
                scratch.release();
                assert_eq!(
                    r.compare_linear_planes(view(&bp, w, h), &mut scratch)
                        .unwrap()
                        .to_bits(),
                    expected.to_bits()
                );
            }
        }
    }
    #[test]
    fn planar_validation_checks_only_active_samples() {
        let mut p = planes(&data(8, 8), 8, 8);
        assert!(LinearRgbPlanes::new(p.each_ref().map(Vec::as_slice), 8, 8, [9, 10, 11]).is_ok());
        p[1][4] = f32::INFINITY;
        assert!(LinearRgbPlanes::new(p.each_ref().map(Vec::as_slice), 8, 8, [9, 10, 11]).is_err());
        assert!(LinearRgbPlanes::new([&[]; 3], 8, 8, [8; 3]).is_err());
        assert!(LinearRgbPlanes::new([&[]; 3], usize::MAX, 8, [usize::MAX; 3]).is_err());
        assert!(LinearRgbPlanes::new([&[]; 3], 7, 8, [8; 3]).is_err());
        assert!(LinearRgbPlanes::new([&[]; 3], 8, 8, [usize::MAX; 3]).is_err());
    }
    #[test]
    fn parent_regions_edges_minimum_and_concurrent() {
        let (w, h) = (137, 137);
        let mut a = planes(&data(w, h), w, h);
        let r = Ssimulacra2Reference::new_linear_planes(view(&a, w, h)).unwrap();
        for p in &mut a {
            p.fill(f32::NAN);
        }
        drop(a);
        let rects = [
            (0, 0, 8, 8),
            (128, 128, 9, 9),
            (64, 64, 73, 73),
            (0, 0, 137, 137),
            (64, 0, 73, 64),
            (0, 64, 64, 73),
        ];
        let check_rect = |rect: (usize, usize, usize, usize)| {
            let p = planes(&data(rect.2, rect.3), rect.2, rect.3);
            let mut scratch = Ssimulacra2Scratch::default();
            let mut scores = Vec::new();
            for backend in [SimdImpl::Scalar, SimdImpl::Simd] {
                scores.push(
                    r.compare_region_linear_planes_with_config(
                        rect,
                        view(&p, rect.2, rect.3),
                        &mut scratch,
                        &Ssimulacra2Config::new(backend),
                    )
                    .unwrap(),
                );
            }
            assert!(scores[0].is_finite());
            assert_eq!(scores[0].to_bits(), scores[1].to_bits());
        };
        #[cfg(not(target_arch = "wasm32"))]
        std::thread::scope(|scope| {
            let handles: Vec<_> = rects
                .into_iter()
                .map(|rect| scope.spawn(move || check_rect(rect)))
                .collect();
            for handle in handles {
                handle.join().unwrap();
            }
        });
        #[cfg(target_arch = "wasm32")]
        for rect in rects {
            check_rect(rect);
        }
        // Exact 8x8 bottom-right edge region on a 128x96 parent.
        let p_br = planes(&data(128, 96), 128, 96);
        let r_br = Ssimulacra2Reference::new_linear_planes(view(&p_br, 128, 96)).unwrap();
        let c_br = planes(&data(8, 8), 8, 8);
        let mut s_br = Ssimulacra2Scratch::default();
        let br_scalar = r_br
            .compare_region_linear_planes_with_config(
                (120, 88, 8, 8),
                view(&c_br, 8, 8),
                &mut s_br,
                &Ssimulacra2Config::new(SimdImpl::Scalar),
            )
            .unwrap();
        let br_simd = r_br
            .compare_region_linear_planes_with_config(
                (120, 88, 8, 8),
                view(&c_br, 8, 8),
                &mut s_br,
                &Ssimulacra2Config::new(SimdImpl::Simd),
            )
            .unwrap();
        assert!(br_scalar.is_finite());
        assert_eq!(br_scalar.to_bits(), br_simd.to_bits());
        for rect in [
            (1, 0, 8, 8),
            (0, 0, 7, 8),
            (136, 136, 8, 8),
            (usize::MAX, 0, 8, 8),
            (0, 0, 65, 64),
        ] {
            assert!(r.check_planar_region(rect).is_err(), "{rect:?}");
        }
    }
}

#[cfg(test)]
mod region_bounds_tests {
    use super::*;
    #[test]
    fn planar_regions_cannot_expose_reflect_padding() {
        let bytes = vec![127; 7 * 8 * 3];
        let pixels = PixelView::new(&bytes, 7, 8, 21, zenpixels::PixelFormat::RGB8_SRGB).unwrap();
        let reference = Ssimulacra2Reference::new(&pixels).unwrap();
        assert!(reference.check_planar_region((0, 0, 8, 8)).is_err());
    }
}
