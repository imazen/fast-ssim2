//! Strip evaluation reduces intermediate working buffers; input conversion
//! still materializes whole images. Cached comparisons also retain the full
//! reference pyramid. Select strips through [`crate::Ssimulacra2Config::with_strip`].

use crate::pipeline::{Kernel, Opts, XybFlavor};
use crate::precompute::Ssimulacra2Reference;
use crate::{Ssimulacra2Config, Ssimulacra2Error};
use zenpixels::PixelView;

/// Default number of halo rows above and below each strip.
///
/// Halo rows warm up the recursive blur and are excluded from reductions.
/// Larger halos cost more work and reduce boundary effects; whole-image
/// evaluation remains the choice for exact whole-image scores.
pub const HALO_ROWS_DEFAULT: usize = 96;

/// Minimum supported strip height (in scale-0 rows).
///
/// SSIMULACRA2's minimum scale-0 input is 8×8; a strip interior below
/// 8 rows would degenerate the per-scale halo accounting.
pub const MIN_STRIP_HEIGHT: usize = 8;

/// Strip-wise evaluation parameters, selected via
/// [`Ssimulacra2Config::strip`]. `strip_height` is in scale-0 rows.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub struct StripConfig {
    /// Interior rows per strip (min [`MIN_STRIP_HEIGHT`]).
    pub strip_height: usize,
    /// Number of rows above and below each strip's "interior" that
    /// are processed but excluded from the per-pixel reductions.
    pub halo_rows: usize,
    /// Process strips in parallel (requires the `rayon` feature).
    ///
    /// Off by default because parallelism multiplies the memory bound:
    /// intermediate buffers are replicated per active strip. The concurrency cap is `min(threads, 8)` — at most eight strips run concurrently. On low-RAM machines keep
    /// this `false` — the memory bound is the strip path's contract.
    /// Scores are bit-identical either way (sums merge in fixed strip
    /// order).
    pub parallel_strips: bool,
}

impl Default for StripConfig {
    fn default() -> Self {
        Self {
            strip_height: 256,
            halo_rows: HALO_ROWS_DEFAULT,
            parallel_strips: false,
        }
    }
}

impl StripConfig {
    /// Set the requested number of interior rows; validated when scoring.
    #[must_use]
    pub fn new(strip_height: usize) -> Self {
        Self {
            strip_height,
            ..Self::default()
        }
    }

    /// Set the number of halo rows used to warm up each strip's blur.
    #[must_use]
    pub fn with_halo_rows(mut self, halo_rows: usize) -> Self {
        self.halo_rows = halo_rows;
        self
    }

    pub(crate) fn validate(&self) -> Result<(), Ssimulacra2Error> {
        if self.strip_height < MIN_STRIP_HEIGHT {
            return Err(Ssimulacra2Error::InvalidConfiguration(
                "strip_height must be at least 8",
            ));
        }
        #[cfg(not(feature = "rayon"))]
        if self.parallel_strips {
            return Err(Ssimulacra2Error::InvalidConfiguration(
                "parallel strips require the rayon feature",
            ));
        }
        Ok(())
    }

    /// Enable parallel strip processing (requires `rayon`; multiplies
    /// peak memory by the thread count — see [`Self::parallel_strips`]).
    #[must_use]
    pub fn with_parallel_strips(mut self, parallel: bool) -> Self {
        self.parallel_strips = parallel;
        self
    }
}

/// Internal SDR strip runner. Streams rows directly from the borrowed
/// [`PixelView`]s without materializing whole-image input buffers.
pub(crate) fn compute_strip_inner(
    source: &PixelView<'_>,
    distorted: &PixelView<'_>,
    config: &Ssimulacra2Config<'_>,
) -> Result<f64, Ssimulacra2Error> {
    let sc = config.strip.expect("strip config required");
    sc.validate()?;
    let stop: &dyn enough::Stop = config.stop.unwrap_or(&enough::Unstoppable);
    let opts = Opts {
        kernel: Kernel::from_impl(config.impl_type),
        flavor: XybFlavor::CubeRoot,
    };
    let strip_height = sc.strip_height;
    let v1 = crate::source::validate_input(source)?;
    let v2 = crate::source::validate_input(distorted)?;
    if v1.is_native_hdr() || v2.is_native_hdr() {
        return Err(Ssimulacra2Error::InvalidConfiguration(
            "native HDR strip evaluation is not supported",
        ));
    }
    let (w1, h1) = v1.dims();
    let (w2, h2) = v2.dims();
    if w1 != w2 || h1 != h2 {
        return Err(Ssimulacra2Error::NonMatchingImageDimensions);
    }
    let (pw, ph) = (w1.max(8), h1.max(8));
    let has_alpha = v1.has_alpha() || v2.has_alpha();
    let strip_once = |bg: f32| -> Result<f64, Ssimulacra2Error> {
        let mut acc = crate::pipeline::strip::StripAcc::new(pw, ph);
        crate::pipeline::strip::accumulate_strips(
            pw,
            ph,
            strip_height,
            sc.halo_rows,
            |i, y0, y1| {
                let v = if i == 0 { &v1 } else { &v2 };
                v.linearize_sdr_rows(y0, y1, bg, true)
            },
            opts,
            sc.parallel_strips,
            stop,
            &mut acc,
        )?;
        Ok(acc.finalise(opts))
    };
    if has_alpha {
        Ok(strip_once(0.1)?.min(strip_once(0.9)?))
    } else {
        strip_once(0.5)
    }
}

impl Ssimulacra2Reference {
    /// Strip-bounded comparison — crate-internal; the public surface is
    /// [`Ssimulacra2Reference::compare_with_config`] with `config.strip`.
    pub(crate) fn compare_strip_inner(
        &self,
        distorted: &PixelView<'_>,
        config: &Ssimulacra2Config<'_>,
    ) -> Result<f64, Ssimulacra2Error> {
        if distorted.width() as usize != self.width()
            || distorted.height() as usize != self.height()
        {
            return Err(Ssimulacra2Error::NonMatchingImageDimensions);
        }
        config.check_stop()?;
        let sc = config.strip.expect("strip config required");
        sc.validate()?;
        let stop: &dyn enough::Stop = config.stop.unwrap_or(&enough::Unstoppable);
        let strip_height = sc.strip_height;
        let cache = self.cache();
        let v = crate::source::validate_input(distorted)?;
        if self.native_hdr || v.is_native_hdr() {
            return Err(Ssimulacra2Error::InvalidConfiguration(
                "native HDR strip evaluation is not supported",
            ));
        }
        let (pw, ph) = (cache.width(), cache.height());
        let opts = Opts {
            kernel: Kernel::from_impl(config.impl_type),
            flavor: XybFlavor::CubeRoot,
        };
        let has_alpha = cache.has_alpha() || v.has_alpha();
        let bgs: &[f32] = if has_alpha { &[0.1, 0.9] } else { &[0.5] };
        let mut best = f64::INFINITY;
        for (si, &bg) in bgs.iter().enumerate() {
            let mut acc = crate::pipeline::strip::StripAcc::new(pw, ph);
            crate::pipeline::strip::accumulate_strips_cached(
                pw,
                ph,
                strip_height,
                sc.halo_rows,
                cache.stack(if cache.has_alpha() { si } else { 0 }),
                |y0, y1| v.linearize_sdr_rows(y0, y1, bg, true),
                opts,
                sc.parallel_strips,
                stop,
                &mut acc,
            )?;
            best = best.min(acc.finalise(opts));
        }
        Ok(best)
    }
}
