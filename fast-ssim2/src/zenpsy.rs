//! Opt-in zenpsy-api adapter for opaque SDR RGB8 and linear-sRGB F32.
//! Uses native planar ingress; prepared regions borrow the parent's pyramid.
//! Maps are opt-in: `diffmap`, and `scale{n}.{ssim|artifact|detail_lost}.{x|y|b}`.

use crate::{
    LinearRgbPlanes, Ssimulacra2Config, Ssimulacra2Error, Ssimulacra2Reference, Ssimulacra2Scratch,
};
use zenpsy_api::helpers::{self, Assessment, MapData, RgbInput};
use zenpsy_api::zenpixels::PixelRect;
use zenpsy_api::{
    Direction, ErrorKind, EvalOpts, FrameView, MapGrid, MapRequest, Metric, MetricError, MetricId,
    MetricResult, PrepareReference, PrepareRegion, ReferenceMemory, ResultMetricExt, ScoreSpec,
    WarmReference,
};

const FAMILY: &str = "ssimulacra2";
const SCORE: ScoreSpec = ScoreSpec::new("ssimulacra2", Direction::Higher).with_perfect(100.0);

/// Opaque SDR SSIMULACRA2 with deterministic scores and runtime SIMD dispatch.
/// With `rayon`, kernels retain their parallelism; an explicit thread ceiling
/// selects a local pool of that size.
#[derive(Default, Debug)]
pub struct Ssimulacra2;

/// Owned, input-independent parent pyramid plus reusable candidate scratch.
pub struct PreparedSsimulacra2 {
    reference: Ssimulacra2Reference,
    scratch: Ssimulacra2Scratch,
}

/// Region evaluator borrowing the actual parent cache, with candidate-only scratch.
pub struct Ssimulacra2Region<'a> {
    reference: &'a Ssimulacra2Reference,
    rect: (usize, usize, usize, usize),
    scratch: Ssimulacra2Scratch,
}

fn classify(e: &Ssimulacra2Error) -> ErrorKind {
    match e {
        Ssimulacra2Error::InvalidImageSize => ErrorKind::TooSmall,
        Ssimulacra2Error::NonMatchingImageDimensions => ErrorKind::DimensionMismatch,
        Ssimulacra2Error::ImageTooLarge { .. } | Ssimulacra2Error::AllocationFailed => {
            ErrorKind::Resource
        }
        Ssimulacra2Error::InvalidConfiguration(_) => ErrorKind::InvalidConfig,
        Ssimulacra2Error::UnsupportedInput(_) => ErrorKind::UnsupportedInput,
        Ssimulacra2Error::InvalidPlanes(_) => ErrorKind::InvalidInput,
        Ssimulacra2Error::Cancelled(r) => ErrorKind::Stopped(*r),
        _ => ErrorKind::Internal,
    }
}
fn native<T>(r: Result<T, Ssimulacra2Error>) -> MetricResult<T> {
    r.metric_err_with(FAMILY, classify)
}

// The lifetime belongs to the frame's sample storage, not to this short-lived
// interpretation. Packed or unaligned input is extracted directly into planes.
enum Input<'a> {
    Borrowed(LinearRgbPlanes<'a>),
    Owned([Vec<f32>; 3], usize, usize),
}
impl Input<'_> {
    fn planes(&self) -> MetricResult<LinearRgbPlanes<'_>> {
        match self {
            Self::Borrowed(p) => Ok(*p),
            Self::Owned(p, w, h) => native(LinearRgbPlanes::new(
                p.each_ref().map(Vec::as_slice),
                *w,
                *h,
                [*w; 3],
            )),
        }
    }
}
fn input<'a>(frame: &FrameView<'a>, opts: EvalOpts<'_>) -> MetricResult<Input<'a>> {
    let admitted =
        helpers::validate_rgb(frame, opts, (8, 8)).map_err(|e| helpers::context(e, FAMILY))?;
    let (w, h) = frame.size();
    let (w, h) = (w as usize, h as usize);
    if let RgbInput::LinearPlanar(p) = &admitted {
        let ps = p.planes();
        let cast = |c: usize| bytemuck::try_cast_slice::<u8, f32>(ps[c].data());
        if ps.iter().all(|p| p.stride_bytes() % 4 == 0)
            && let (Ok(r), Ok(g), Ok(b)) = (cast(0), cast(1), cast(2))
        {
            return native(LinearRgbPlanes::new(
                [r, g, b],
                w,
                h,
                std::array::from_fn(|c| ps[c].stride_bytes() / 4),
            ))
            .map(Input::Borrowed);
        }
    }
    let n = w.checked_mul(h).ok_or_else(|| {
        zenpsy_api::whereat::at(MetricError::new(ErrorKind::Resource).with_metric(FAMILY))
    })?;
    if n > crate::MAX_IMAGE_PIXELS {
        return native(Err(Ssimulacra2Error::ImageTooLarge { actual: n }));
    }
    let mut planes = [
        helpers::reserved(n)?,
        helpers::reserved(n)?,
        helpers::reserved(n)?,
    ];
    for y in 0..h {
        opts.checkpoint()?;
        match &admitted {
            RgbInput::Srgb(p) => {
                for px in p.row(y as u32).as_chunks::<3>().0 {
                    for c in 0..3 {
                        planes[c].push(crate::pipeline::linear_u8(px[c]));
                    }
                }
            }
            RgbInput::LinearPacked(p) => {
                for px in p.row(y as u32).as_chunks::<12>().0 {
                    for c in 0..3 {
                        planes[c]
                            .push(f32::from_ne_bytes(px[c * 4..c * 4 + 4].try_into().unwrap()));
                    }
                }
            }
            RgbInput::LinearPlanar(p) => {
                for (c, plane) in planes.iter_mut().enumerate() {
                    for bytes in p.planes()[c].row(y as u32).as_chunks::<4>().0 {
                        plane.push(f32::from_ne_bytes(*bytes));
                    }
                }
            }
            _ => {
                return zenpsy_api::fail(
                    MetricError::new(ErrorKind::UnsupportedInput).with_metric(FAMILY),
                );
            }
        }
    }
    let out = Input::Owned(planes, w, h);
    out.planes()?;
    Ok(out)
}

fn keys(w: usize, h: usize) -> Vec<String> {
    let mut keys = vec!["diffmap".into()];
    for s in 0..crate::pipeline::precompute::planar_scale_count(w, h) {
        for term in ["ssim", "artifact", "detail_lost"] {
            for channel in ["x", "y", "b"] {
                keys.push(format!("scale{s}.{term}.{channel}"));
            }
        }
    }
    keys
}
fn check_maps(opts: EvalOpts<'_>, w: usize, h: usize) -> MetricResult<()> {
    if matches!(opts.map_request(), MapRequest::Named(_)) {
        helpers::validate_map_request(opts, keys(w, h).iter().map(String::as_str))?;
    }
    Ok(())
}
fn evaluate(
    reference: &Ssimulacra2Reference,
    rect: (usize, usize, usize, usize),
    scratch: &mut Ssimulacra2Scratch,
    candidate: &FrameView<'_>,
    opts: EvalOpts<'_>,
) -> MetricResult<Assessment> {
    let result = with_threads(opts, || {
        opts.checkpoint()?;
        check_maps(opts, rect.2, rect.3)?;
        let candidate = input(candidate, opts)?;
        let config = Ssimulacra2Config::default().with_pulse(opts.pulse());
        let mut maps = Vec::new();
        let score = if opts.diagnostics() {
            let native_maps = native(reference.compare_region_linear_planes_with_maps(
                rect,
                candidate.planes()?,
                scratch,
                &config,
            ))?;
            let grid = MapGrid::new(rect.2 as u32, rect.3 as u32)?;
            let wants = |key: &str| {
                matches!(opts.map_request(), MapRequest::Native)
                    || matches!(opts.map_request(),MapRequest::Named(k) if k==key)
            };
            if wants("diffmap") {
                maps.push(MapData::new(
                    ScoreSpec::new("diffmap", Direction::Lower)
                        .with_perfect(0.0)
                        .with_unit("weighted error contribution"),
                    native_maps.diffmap(),
                    (rect.2, rect.3),
                    rect.2,
                    grid,
                )?);
            }
            for (s, scale) in native_maps.scales.into_iter().enumerate() {
                let step = 1 << s;
                for (term, planes) in [
                    ("ssim", scale.ssim),
                    ("artifact", scale.artifact),
                    ("detail_lost", scale.detail_lost),
                ] {
                    for (c, values) in planes.into_iter().enumerate() {
                        let key = format!("scale{s}.{term}.{}", ["x", "y", "b"][c]);
                        if wants(&key) {
                            maps.push(MapData::new(
                                ScoreSpec::new("component", Direction::Lower)
                                    .with_key(key)
                                    .with_perfect(0.0)
                                    .with_unit("native error term"),
                                values,
                                (scale.width, scale.height),
                                scale.width,
                                grid.with_cells(0, 0, step, step)?,
                            )?);
                        }
                    }
                }
            }
            native_maps.score
        } else {
            native(reference.compare_region_linear_planes_with_config(
                rect,
                candidate.planes()?,
                scratch,
                &config,
            ))?
        };
        opts.checkpoint()?;
        Assessment::new(&[SCORE], vec![score], maps)
    });
    result.map_err(|e| helpers::context(e, FAMILY))
}

impl Metric for Ssimulacra2 {
    type Output = Assessment;
    fn id(&self) -> MetricId {
        MetricId::new(FAMILY, zenpsy_api::implementation!(1))
            .with_config("input", "opaque-sdr")
            .with_config("regions", "parent-cache-local-candidate-boundaries")
    }
    fn primary_map_key(&self) -> Option<&str> {
        Some("diffmap")
    }
    fn evaluate(
        &mut self,
        reference: &FrameView<'_>,
        candidate: &FrameView<'_>,
        opts: EvalOpts<'_>,
    ) -> MetricResult<Assessment> {
        if reference.size() != candidate.size() {
            return zenpsy_api::fail(
                MetricError::new(ErrorKind::DimensionMismatch).with_metric(FAMILY),
            );
        }
        if !opts.pulse().may_report() {
            return self
                .warm_reference(reference, opts)?
                .evaluate(candidate, opts);
        }
        use how_far::{Complete, PhaseSpec, Stages, Total};
        let mut stages = Stages::new(
            opts.pulse(),
            &[
                PhaseSpec::new("prepare reference", 1, Total::Unknown),
                PhaseSpec::new("score candidate", 1, Total::Unknown),
            ],
        );
        let prepared = stages.run_classified(zenpsy_api::is_stopped, |pulse| {
            self.warm_reference(reference, opts.with_pulse(pulse))
        });
        let result = match prepared {
            Ok(mut prepared) => stages.run_classified(zenpsy_api::is_stopped, |pulse| {
                prepared.evaluate(candidate, opts.with_pulse(pulse))
            }),
            Err(error) => Err(error),
        };
        stages.complete_classified(result, zenpsy_api::is_stopped)
    }
}
impl PrepareReference for Ssimulacra2 {
    type Prepared = PreparedSsimulacra2;
    fn reference_memory(&self, w: u32, h: u32) -> Option<ReferenceMemory> {
        if w < 8 || h < 8 || u64::from(w) * u64::from(h) > crate::MAX_IMAGE_PIXELS as u64 {
            return None;
        }
        let (mut sw, mut sh) = (w as usize, h as usize);
        let mut samples = 0u64;
        let count = crate::pipeline::precompute::planar_scale_count(sw, sh);
        for _ in 0..count {
            samples += (sw * sh) as u64;
            (sw, sh) = (sw.div_ceil(2), sh.div_ceil(2));
        }
        // Nine persistent f32 planes per scale, plus vector/cache headers.
        let persistent = samples * 36
            + (6 * std::mem::size_of::<crate::pipeline::precompute::RefScale>()) as u64
            + (std::mem::size_of::<PreparedSsimulacra2>()
                + std::mem::size_of::<Vec<crate::pipeline::precompute::RefScale>>())
                as u64;
        Some(ReferenceMemory::new(persistent, None))
    }
    fn warm_reference(
        &self,
        reference: &FrameView<'_>,
        opts: EvalOpts<'_>,
    ) -> MetricResult<Self::Prepared> {
        let result = (|| {
            let input = input(reference, opts)?;
            check_maps(opts, input.planes()?.width(), input.planes()?.height())?;
            // Explicit ceilings use a bounded local pool; otherwise preserve
            // the native kernels' existing Rayon scheduling.
            let config = Ssimulacra2Config::default().with_pulse(opts.pulse());
            let reference = build_reference(input.planes()?, &config, opts)?;
            opts.checkpoint()?;
            Ok(PreparedSsimulacra2 {
                reference,
                scratch: Ssimulacra2Scratch::default(),
            })
        })();
        result.map_err(|e| helpers::context(e, FAMILY))
    }
}
fn build_reference(
    input: LinearRgbPlanes<'_>,
    config: &Ssimulacra2Config<'_>,
    opts: EvalOpts<'_>,
) -> MetricResult<Ssimulacra2Reference> {
    with_threads(opts, || {
        native(Ssimulacra2Reference::new_linear_planes_with_config(
            input, config,
        ))
    })
}
fn with_threads<T: Send>(
    opts: EvalOpts<'_>,
    work: impl FnOnce() -> MetricResult<T> + Send,
) -> MetricResult<T> {
    #[cfg(feature = "rayon")]
    {
        let Some(threads) = opts.max_threads() else {
            return work();
        };
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(threads.get())
            .build()
            .metric_err(FAMILY, ErrorKind::Backend)?;
        pool.install(work)
    }
    #[cfg(not(feature = "rayon"))]
    {
        let _ = opts;
        work()
    }
}

impl WarmReference for PreparedSsimulacra2 {
    type Output = Assessment;
    fn is_deterministic(&self) -> bool {
        true
    }
    fn release_scratch(&mut self) {
        self.scratch.release();
    }
    fn evaluate(
        &mut self,
        candidate: &FrameView<'_>,
        opts: EvalOpts<'_>,
    ) -> MetricResult<Assessment> {
        evaluate(
            &self.reference,
            (0, 0, self.reference.width(), self.reference.height()),
            &mut self.scratch,
            candidate,
            opts,
        )
    }
}
impl PrepareRegion for PreparedSsimulacra2 {
    type Region<'a> = Ssimulacra2Region<'a>;
    fn region_memory(&self, w: u32, h: u32) -> Option<ReferenceMemory> {
        if w < 8
            || h < 8
            || w as usize > self.reference.width()
            || h as usize > self.reference.height()
        {
            return None;
        }
        // The region borrows all persistent reference data; only candidate
        // scratch can allocate. No persistent crop reference allocation.
        Some(ReferenceMemory::new(0, None))
    }
    fn warm_region<'a>(
        &'a self,
        region: PixelRect,
        opts: EvalOpts<'_>,
    ) -> MetricResult<Self::Region<'a>> {
        let result = (|| {
            opts.checkpoint()?;
            let rect = (
                region.x as usize,
                region.y as usize,
                region.width as usize,
                region.height as usize,
            );
            if opts
                .max_pixels()
                .is_some_and(|n| u64::from(region.width) * u64::from(region.height) > n)
            {
                return zenpsy_api::fail(MetricError::new(ErrorKind::Resource));
            }
            native(self.reference.check_planar_region(rect))?;
            check_maps(opts, rect.2, rect.3)?;
            Ok(Ssimulacra2Region {
                reference: &self.reference,
                rect,
                scratch: Ssimulacra2Scratch::default(),
            })
        })();
        result.map_err(|e| helpers::context(e, FAMILY))
    }
}
impl WarmReference for Ssimulacra2Region<'_> {
    type Output = Assessment;
    fn is_deterministic(&self) -> bool {
        true
    }
    fn release_scratch(&mut self) {
        self.scratch.release();
    }
    fn evaluate(
        &mut self,
        candidate: &FrameView<'_>,
        opts: EvalOpts<'_>,
    ) -> MetricResult<Assessment> {
        evaluate(
            self.reference,
            self.rect,
            &mut self.scratch,
            candidate,
            opts,
        )
    }
}

#[cfg(test)]
mod memory_tests {
    use super::*;
    use zenpsy_api::zenpixels::{PixelView, formats};
    #[test]
    fn estimate_counts_owned_pyramid_and_regions_borrow_it() {
        for (w, h) in [(8, 8), (97, 73), (131, 129)] {
            let bytes = vec![127; w * h * 3];
            let frame = FrameView::Packed(
                PixelView::new(&bytes, w as u32, h as u32, w * 3, &formats::RGB8_SRGB).unwrap(),
            );
            let metric = Ssimulacra2;
            let prepared = metric.warm_reference(&frame, EvalOpts::new()).unwrap();
            let estimated = metric.reference_memory(w as u32, h as u32).unwrap();
            assert_eq!(
                estimated.persistent_bytes,
                (prepared.reference.memory_bytes() + std::mem::size_of::<Ssimulacra2Scratch>())
                    as u64
            );
            assert_eq!(prepared.region_memory(8, 8).unwrap().persistent_bytes, 0);
            let region = prepared
                .warm_region(PixelRect::new(0, 0, 8, 8), EvalOpts::new())
                .unwrap();
            assert!(std::ptr::eq(region.reference, &prepared.reference));
        }
    }
}

#[cfg(all(test, feature = "rayon"))]
mod worker_tests {
    use super::*;
    #[test]
    fn explicit_one_worker_ceiling_and_default_parallelism_are_preserved() {
        let outer = rayon::ThreadPoolBuilder::new()
            .num_threads(2)
            .build()
            .unwrap();
        outer.install(|| {
            let default =
                with_threads(EvalOpts::new(), || Ok(rayon::current_num_threads())).unwrap();
            assert_eq!(default, 2);
            let opts = EvalOpts::new().with_max_threads(std::num::NonZeroUsize::new(1).unwrap());
            let limited = with_threads(opts, || Ok(rayon::current_num_threads())).unwrap();
            assert_eq!(limited, 1);
        });
    }
}
