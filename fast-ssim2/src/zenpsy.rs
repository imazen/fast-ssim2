//! Opt-in `zenpsy-api` adapter for `fast-ssim2`, exposing full-frame scoring,
//! reusable prepared references, opt-in `"diffmap"` spatial error attribution,
//! and stateful zero-rollback [`PatchSession`] incremental RDO.

/// The shared metric contract and its compatible Zenpixels types.
pub use zenpsy_api;

use crate::Ssimulacra2Error;
use crate::incremental::{
    CompareScratch, EvalScratch, IncrementalRef, IncrementalState, LinearPlanes, Rect,
    StridedLinearPlanes, score_from_weighted_sum,
};
use linear_srgb::default::srgb_u8_to_linear;
use zenpsy_api::helpers::{self, Assessment, MapData, RgbInput};
use zenpsy_api::zenpixels::{ColorSpace, Orientation, PixelRect, SampleLayout};
use zenpsy_api::{
    BoundScope, Direction, ErrorKind, EvalOpts, Evaluation, EvaluationRef, FrameLayoutSpec,
    FrameSpec, FrameView, MapGrid, MapRequest, MapView, MemoryAmount, MemoryFootprint, Metric,
    MetricError, MetricId, MetricResult, OperationKind, OutputDelivery, PatchSession,
    PreparePatchSession, PrepareReference, PrepareRegion, ReferenceMemory, ResourcePlan,
    ResourceQuery, ResultMetricExt, Score, ScoreSpec, StorageKind, ThreadingInformation,
    WarmReference, fail,
};

const FAMILY: &str = "ssimulacra2";
/// Primary SSIMULACRA2 score key (`100.0` = identical, higher is better).
pub const SCORE_KEY: &str = "ssimulacra2";
/// Raw pre-nonlinear Euler weighted sum (`0.0` = identical, lower is better).
pub const WEIGHTED_SUM_KEY: &str = "ssimulacra2.weighted_sum";
/// Per-pixel Euler-weighted spatial error map key (`0.0` = identical, lower is better).
pub const MAP_KEY: &str = "diffmap";

const SCORE_SPEC: ScoreSpec = ScoreSpec::new(SCORE_KEY, Direction::Higher).with_perfect(100.0);
const WEIGHTED_SUM_SPEC: ScoreSpec =
    ScoreSpec::new(WEIGHTED_SUM_KEY, Direction::Lower).with_perfect(0.0);
static SCORE_SPECS: [ScoreSpec; 2] = [SCORE_SPEC, WEIGHTED_SUM_SPEC];
static MAP_SPEC: ScoreSpec = ScoreSpec::new(MAP_KEY, Direction::Lower).with_perfect(0.0);

fn classify(e: &Ssimulacra2Error) -> ErrorKind {
    match e {
        Ssimulacra2Error::InvalidImageSize => ErrorKind::TooSmall,
        Ssimulacra2Error::NonMatchingImageDimensions => ErrorKind::DimensionMismatch,
        Ssimulacra2Error::Cancelled(reason) => ErrorKind::Stopped(*reason),
        Ssimulacra2Error::AllocationFailed | Ssimulacra2Error::ImageTooLarge { .. } => {
            ErrorKind::Resource
        }
        Ssimulacra2Error::UnsupportedInput(_) => ErrorKind::UnsupportedInput,
        Ssimulacra2Error::InvalidPlanes(_) => ErrorKind::InvalidInput,
        Ssimulacra2Error::InvalidConfiguration(_) => ErrorKind::InvalidConfig,
        _ => ErrorKind::Internal,
    }
}

fn native<T>(r: Result<T, Ssimulacra2Error>) -> MetricResult<T> {
    r.metric_err_with(FAMILY, classify)
}

/// Zero-allocation stack evaluation for score-only lending (`with_current`,
/// `with_probe_patch`, `with_apply_patch`, `try_patch`).
#[derive(Clone, Copy, Debug)]
struct ScalarEval {
    score: f64,
    weighted_sum: f64,
}

impl Evaluation for ScalarEval {
    fn scores(&self) -> impl Iterator<Item = Score<'_>> {
        [
            Score::new(&SCORE_SPECS[0], self.score),
            Score::new(&SCORE_SPECS[1], self.weighted_sum),
        ]
        .into_iter()
    }
}

/// Zero-allocation stack evaluation for lending both scalar scores and a
/// borrowed `"diffmap"` slice (`with_evaluation`, `with_apply_patch`).
#[derive(Clone, Copy, Debug)]
struct MapEval<'a> {
    score: f64,
    weighted_sum: f64,
    map: MapView<'a>,
}

impl Evaluation for MapEval<'_> {
    fn scores(&self) -> impl Iterator<Item = Score<'_>> {
        [
            Score::new(&SCORE_SPECS[0], self.score),
            Score::new(&SCORE_SPECS[1], self.weighted_sum),
        ]
        .into_iter()
    }

    fn maps(&self) -> impl Iterator<Item = MapView<'_>> {
        core::iter::once(self.map)
    }
}

#[inline]
fn all_finite(slice: &[f32]) -> bool {
    const EXP_MASK: u32 = 0x7f80_0000;
    let (chunks, rem) = slice.as_chunks::<64>();
    for chunk in chunks {
        let mut non_finite = 0u32;
        for &v in chunk {
            non_finite |= u32::from((v.to_bits() & EXP_MASK) == EXP_MASK);
        }
        if non_finite != 0 {
            return false;
        }
    }
    rem.iter().all(|v| v.is_finite())
}

/// Borrowed zero-copy linear planar view or scratch-backed unpacked planes.
enum PlaneSource<'a> {
    Borrowed(StridedLinearPlanes<'a>),
    Scratch { width: usize, height: usize },
}

fn extract_into_scratch<'a>(
    frame: &FrameView<'a>,
    opts: EvalOpts<'_>,
    min_size: (u32, u32),
    scratch: &mut [Vec<f32>; 3],
) -> MetricResult<PlaneSource<'a>> {
    let admitted =
        helpers::validate_rgb(frame, opts, min_size).map_err(|e| helpers::context(e, FAMILY))?;
    let (w, h) = frame.size();
    let (w, h) = (w as usize, h as usize);
    if let RgbInput::LinearPlanar(p) = &admitted {
        let ps = p.planes();
        if let (Some((b0, s0)), Some((b1, s1)), Some((b2, s2))) =
            (ps[0].as_strided(), ps[1].as_strided(), ps[2].as_strided())
            && s0 % 4 == 0
            && s1 % 4 == 0
            && s2 % 4 == 0
            && let (Ok(r), Ok(g), Ok(b)) = (
                bytemuck::try_cast_slice::<u8, f32>(b0),
                bytemuck::try_cast_slice::<u8, f32>(b1),
                bytemuck::try_cast_slice::<u8, f32>(b2),
            )
        {
            let planes = native(StridedLinearPlanes::new(
                [r, g, b],
                w,
                h,
                [s0 / 4, s1 / 4, s2 / 4],
            ))?;
            // Validate active samples are finite without allocating.
            for c in 0..3 {
                for y in 0..h {
                    if !all_finite(planes.row(c, y)) {
                        return fail(MetricError::new(ErrorKind::InvalidInput).with_metric(FAMILY));
                    }
                }
            }
            return Ok(PlaneSource::Borrowed(planes));
        }
    }

    let n = w.checked_mul(h).ok_or_else(|| {
        zenpsy_api::whereat::at(MetricError::new(ErrorKind::Resource).with_metric(FAMILY))
    })?;
    for buf in scratch.iter_mut() {
        buf.clear();
        buf.try_reserve(n).map_err(|e| {
            zenpsy_api::whereat::at(
                MetricError::from_detail(ErrorKind::Resource, e).with_metric(FAMILY),
            )
        })?;
    }
    match admitted {
        RgbInput::Srgb(p) => {
            for y in 0..h as u32 {
                let row = p.row(y);
                for px in row.as_chunks::<3>().0.iter().take(w) {
                    scratch[0].push(srgb_u8_to_linear(px[0]));
                    scratch[1].push(srgb_u8_to_linear(px[1]));
                    scratch[2].push(srgb_u8_to_linear(px[2]));
                }
            }
        }
        RgbInput::LinearPacked(p) => {
            for y in 0..h as u32 {
                let row = p.row(y);
                for px in row.as_chunks::<12>().0.iter().take(w) {
                    let r = f32::from_ne_bytes([px[0], px[1], px[2], px[3]]);
                    let g = f32::from_ne_bytes([px[4], px[5], px[6], px[7]]);
                    let b = f32::from_ne_bytes([px[8], px[9], px[10], px[11]]);
                    if !(r.is_finite() && g.is_finite() && b.is_finite()) {
                        return fail(MetricError::new(ErrorKind::InvalidInput).with_metric(FAMILY));
                    }
                    scratch[0].push(r);
                    scratch[1].push(g);
                    scratch[2].push(b);
                }
            }
        }
        RgbInput::LinearPlanar(p) => {
            let ps = p.planes();
            for c in 0..3 {
                for y in 0..h as u32 {
                    let row = ps[c].row(y);
                    for chunk in row.as_chunks::<4>().0.iter().take(w) {
                        let v = f32::from_ne_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
                        if !v.is_finite() {
                            return fail(
                                MetricError::new(ErrorKind::InvalidInput).with_metric(FAMILY),
                            );
                        }
                        scratch[c].push(v);
                    }
                }
            }
        }
        _ => return fail(MetricError::new(ErrorKind::UnsupportedInput).with_metric(FAMILY)),
    }
    Ok(PlaneSource::Scratch {
        width: w,
        height: h,
    })
}

fn with_planes<T>(
    frame: &FrameView<'_>,
    opts: EvalOpts<'_>,
    min_size: (u32, u32),
    scratch: &mut [Vec<f32>; 3],
    f: impl FnOnce(StridedLinearPlanes<'_>) -> MetricResult<T>,
) -> MetricResult<T> {
    match extract_into_scratch(frame, opts, min_size, scratch)? {
        PlaneSource::Borrowed(planes) => f(planes),
        PlaneSource::Scratch { width, height } => {
            let planes = native(StridedLinearPlanes::new(
                [&scratch[0], &scratch[1], &scratch[2]],
                width,
                height,
                [width; 3],
            ))?;
            f(planes)
        }
    }
}

fn build_assessment(
    score: f64,
    weighted_sum: f64,
    map: Option<(Vec<f32>, usize, usize)>,
) -> MetricResult<Assessment> {
    let mut maps = Vec::new();
    if let Some((values, w, h)) = map {
        let grid = MapGrid::new(w as u32, h as u32)?;
        maps.push(MapData::new(MAP_SPEC.clone(), values, (w, h), w, grid)?);
    }
    Assessment::new(&SCORE_SPECS, vec![score, weighted_sum], maps)
}

/// Configured SSIMULACRA2 `zenpsy-api` metric backed by `fast_ssim2::incremental`.
///
/// Supports deterministic full-frame scoring, opt-in `"diffmap"` spatial error
/// attribution, reusable prepared references, and zero-rollback incremental
/// [`PatchSession`]s for rate-distortion loops.
#[derive(Clone, Copy, Debug, Default)]
pub struct Ssimulacra2;

/// Owned, input-independent SSIMULACRA2 reference pyramid (`Send + Sync`).
pub struct PreparedSsimulacra2 {
    reference: IncrementalRef,
    scratch: [Vec<f32>; 3],
    compare_scratch: CompareScratch,
}

/// Borrowed parent-cache region evaluator returned by [`PrepareRegion`].
///
/// Borrows the parent [`PreparedSsimulacra2`] pyramid with zero persistent
/// region reference allocation; candidate blurs remain region-local.
pub struct Ssimulacra2Region<'a> {
    reference: &'a IncrementalRef,
    rect: (usize, usize, usize, usize),
    scratch: [Vec<f32>; 3],
    compare_scratch: CompareScratch,
}

/// Stateful full-frame incremental SSIMULACRA2 patch session borrowing a
/// [`PreparedSsimulacra2`].
pub struct Ssimulacra2PatchSession<'a> {
    reference: &'a IncrementalRef,
    state: IncrementalState,
    eval_scratch: EvalScratch,
    compare_scratch: CompareScratch,
    patch_buf: [Vec<f32>; 3],
}

/// Fixed conservative overhead slack added to modeled `upper_bound_bytes`
/// for `Vec` growth/alignment and internal descriptor allocations.
const BOUND_SLACK_BYTES: u64 = 64 * 1024;

fn conservative_amount(estimate: u64) -> MemoryAmount {
    let bound = estimate
        .saturating_add(estimate / 16)
        .saturating_add(BOUND_SLACK_BYTES);
    MemoryAmount::bounded(estimate, bound)
}

fn validate_frame_spec(
    spec: &FrameSpec,
    min_size: (u32, u32),
) -> MetricResult<(usize, usize, u64)> {
    let (w, h) = spec.size();
    if w == 0 || h == 0 {
        return fail(MetricError::new(ErrorKind::InvalidInput).with_metric(FAMILY));
    }
    if spec.orientation() != Orientation::Identity {
        return fail(MetricError::new(ErrorKind::UnsupportedInput).with_metric(FAMILY));
    }
    if w < min_size.0 || h < min_size.1 {
        return fail(MetricError::new(ErrorKind::TooSmall).with_metric(FAMILY));
    }
    let pixels = spec.pixels().ok_or_else(|| {
        zenpsy_api::whereat::at(MetricError::new(ErrorKind::Resource).with_metric(FAMILY))
    })?;
    if pixels > crate::MAX_IMAGE_PIXELS as u64 {
        return fail(MetricError::new(ErrorKind::Resource).with_metric(FAMILY));
    }
    let supported = match spec.layout() {
        FrameLayoutSpec::Packed(fmt) => {
            (fmt.layout() == SampleLayout::RGB8 && *fmt.color() == ColorSpace::SRGB)
                || (fmt.layout() == SampleLayout::RGBF32 && *fmt.color() == ColorSpace::LINEAR_SRGB)
        }
        FrameLayoutSpec::Planar(_) => spec.is_linear_srgb_f32_planar(),
        _ => false,
    };
    if !supported {
        return fail(MetricError::new(ErrorKind::UnsupportedInput).with_metric(FAMILY));
    }
    let wu = usize::try_from(w).map_err(|_| {
        zenpsy_api::whereat::at(MetricError::new(ErrorKind::Resource).with_metric(FAMILY))
    })?;
    let hu = usize::try_from(h).map_err(|_| {
        zenpsy_api::whereat::at(MetricError::new(ErrorKind::Resource).with_metric(FAMILY))
    })?;
    Ok((wu, hu, pixels))
}

fn validate_query_maps(query: &ResourceQuery<'_>) -> MetricResult<bool> {
    match query.map_request() {
        MapRequest::None => Ok(false),
        MapRequest::Native | MapRequest::Named(MAP_KEY) => Ok(true),
        MapRequest::Named("") => {
            fail(MetricError::new(ErrorKind::InvalidConfig).with_metric(FAMILY))
        }
        MapRequest::Named(_) => fail(MetricError::new(ErrorKind::NoMap).with_metric(FAMILY)),
        _ => fail(MetricError::new(ErrorKind::UnsupportedRequest).with_metric(FAMILY)),
    }
}

fn unpack_scratch_bytes(spec: &FrameSpec, pixels: u64) -> u64 {
    if spec.is_linear_srgb_f32_planar() && spec.storage() != StorageKind::Banded {
        0
    } else {
        pixels.saturating_mul(12)
    }
}

fn owned_output_bytes(pixels: u64, want_map: bool, delivery: OutputDelivery) -> u64 {
    if want_map && delivery == OutputDelivery::Owned {
        pixels.saturating_mul(4)
    } else {
        0
    }
}

fn estimate_wall_ms(pixels: u64, pixels_per_ms: u64) -> u64 {
    pixels.div_ceil(pixels_per_ms.max(1)).max(1)
}

fn query_concurrency(query: &ResourceQuery<'_>) -> u32 {
    query.concurrency().get().min(u32::MAX as usize) as u32
}

impl Metric for Ssimulacra2 {
    type Output = Assessment;

    fn id(&self) -> MetricId {
        MetricId::new(FAMILY, zenpsy_api::implementation!(1)).with_reference("libjxl ssimulacra2")
    }

    fn score_specs(&self) -> &[ScoreSpec] {
        &SCORE_SPECS
    }

    fn map_specs(&self) -> &[ScoreSpec] {
        core::slice::from_ref(&MAP_SPEC)
    }

    fn min_size(&self) -> Option<(u32, u32)> {
        Some((8, 8))
    }

    fn plan_resources(&self, query: &ResourceQuery<'_>) -> MetricResult<ResourcePlan> {
        let (w, h, pixels) = validate_frame_spec(query.reference(), (8, 8))?;
        let cand = query.effective_candidate();
        let (cw, ch, _) = validate_frame_spec(cand, (8, 8))?;
        if (cw, ch) != (w, h) {
            return fail(MetricError::new(ErrorKind::DimensionMismatch).with_metric(FAMILY));
        }
        if query.max_pixels().is_some_and(|cap| pixels > cap) {
            return fail(MetricError::new(ErrorKind::Resource).with_metric(FAMILY));
        }
        let want_map = validate_query_maps(query)?;
        let (retained, prep_peak_base) =
            IncrementalRef::estimate_ref_bytes(w, h).ok_or_else(|| {
                zenpsy_api::whereat::at(MetricError::new(ErrorKind::Resource).with_metric(FAMILY))
            })?;
        let compare_base = IncrementalRef::estimate_compare_scratch_bytes(w, h, want_map)
            .ok_or_else(|| {
                zenpsy_api::whereat::at(MetricError::new(ErrorKind::Resource).with_metric(FAMILY))
            })?;
        let ref_unpack = unpack_scratch_bytes(query.reference(), pixels);
        let cand_unpack = unpack_scratch_bytes(cand, pixels);
        let prep_peak = prep_peak_base.saturating_add(ref_unpack);
        let eval_working = retained
            .saturating_add(compare_base)
            .saturating_add(cand_unpack);
        let out_bytes = owned_output_bytes(pixels, want_map, query.delivery());
        // One-shot drops ref prepare temporaries before compare begins.
        let one_shot_scratch = eval_working.max(prep_peak.saturating_sub(out_bytes));
        let wall = estimate_wall_ms(pixels, 35_000);
        Ok(ResourcePlan::cpu(OperationKind::Evaluate)
            .with_bound_scope(BoundScope::MetricOwned)
            .with_eval_scratch(MemoryFootprint::host_only(conservative_amount(
                one_shot_scratch,
            )))
            .with_output(MemoryFootprint::host_only(MemoryAmount::exact(out_bytes)))
            .with_wall_ms(wall)
            .with_cpu_ms(wall)
            .with_threading(ThreadingInformation::SERIAL)
            .with_concurrency(query_concurrency(query)))
    }

    fn evaluate(
        &mut self,
        reference: &FrameView<'_>,
        candidate: &FrameView<'_>,
        opts: EvalOpts<'_>,
    ) -> MetricResult<Self::Output> {
        let mut prepared = self.warm_reference(reference, opts)?;
        prepared.evaluate(candidate, opts)
    }
}

impl PrepareReference for Ssimulacra2 {
    type Prepared = PreparedSsimulacra2;

    fn reference_memory(&self, width: u32, height: u32) -> Option<ReferenceMemory> {
        let (w, h) = (usize::try_from(width).ok()?, usize::try_from(height).ok()?);
        if w < 8 || h < 8 {
            return None;
        }
        let (retained, _) = IncrementalRef::estimate_ref_bytes(w, h)?;
        let scratch = IncrementalRef::estimate_compare_scratch_bytes(w, h, false)?;
        Some(ReferenceMemory::new(retained, Some(scratch)))
    }

    fn plan_prepare(&self, query: &ResourceQuery<'_>) -> MetricResult<ResourcePlan> {
        let (w, h, pixels) = validate_frame_spec(query.reference(), (8, 8))?;
        if query.max_pixels().is_some_and(|cap| pixels > cap) {
            return fail(MetricError::new(ErrorKind::Resource).with_metric(FAMILY));
        }
        let _ = validate_query_maps(query)?;
        let (retained, prep_peak_base) =
            IncrementalRef::estimate_ref_bytes(w, h).ok_or_else(|| {
                zenpsy_api::whereat::at(MetricError::new(ErrorKind::Resource).with_metric(FAMILY))
            })?;
        let prep_peak =
            prep_peak_base.saturating_add(unpack_scratch_bytes(query.reference(), pixels));
        let wall = estimate_wall_ms(pixels, 75_000);
        Ok(ResourcePlan::cpu(OperationKind::PrepareReference)
            .with_bound_scope(BoundScope::MetricOwned)
            .with_prepare_peak(MemoryFootprint::host_only(conservative_amount(prep_peak)))
            .with_retained(MemoryFootprint::host_only(conservative_amount(retained)))
            .with_wall_ms(wall)
            .with_cpu_ms(wall)
            .with_threading(ThreadingInformation::SERIAL))
    }

    fn warm_reference(
        &self,
        reference: &FrameView<'_>,
        opts: EvalOpts<'_>,
    ) -> MetricResult<Self::Prepared> {
        opts.checkpoint()?;
        let mut scratch = [Vec::new(), Vec::new(), Vec::new()];
        let iref = with_planes(reference, opts, (8, 8), &mut scratch, |planes| {
            opts.checkpoint()?;
            native(IncrementalRef::new_strided(planes, opts.pulse()))
        })?;
        opts.checkpoint()?;
        Ok(PreparedSsimulacra2 {
            reference: iref,
            scratch: [Vec::new(), Vec::new(), Vec::new()],
            compare_scratch: CompareScratch::default(),
        })
    }
}

impl WarmReference for PreparedSsimulacra2 {
    type Output = Assessment;

    fn is_deterministic(&self) -> bool {
        true
    }

    fn release_scratch(&mut self) {
        for v in &mut self.scratch {
            *v = Vec::new();
        }
        self.compare_scratch.release();
    }

    fn plan_eval(&self, query: &ResourceQuery<'_>) -> MetricResult<ResourcePlan> {
        let cand = query.effective_candidate();
        let (cw, ch, pixels) = validate_frame_spec(cand, (8, 8))?;
        let (w, h) = (self.reference.width(), self.reference.height());
        if (cw, ch) != (w, h) {
            return fail(MetricError::new(ErrorKind::DimensionMismatch).with_metric(FAMILY));
        }
        if query.max_pixels().is_some_and(|cap| pixels > cap) {
            return fail(MetricError::new(ErrorKind::Resource).with_metric(FAMILY));
        }
        let want_map = validate_query_maps(query)?;
        let compare_base = IncrementalRef::estimate_compare_scratch_bytes(w, h, want_map)
            .ok_or_else(|| {
                zenpsy_api::whereat::at(MetricError::new(ErrorKind::Resource).with_metric(FAMILY))
            })?;
        let scratch = compare_base.saturating_add(unpack_scratch_bytes(cand, pixels));
        let out_bytes = owned_output_bytes(pixels, want_map, query.delivery());
        let wall = estimate_wall_ms(pixels, 55_000);
        Ok(ResourcePlan::cpu(OperationKind::WarmEvaluate)
            .with_bound_scope(BoundScope::MetricOwned)
            .with_eval_scratch(MemoryFootprint::host_only(conservative_amount(scratch)))
            .with_output(MemoryFootprint::host_only(MemoryAmount::exact(out_bytes)))
            .with_wall_ms(wall)
            .with_cpu_ms(wall)
            .with_threading(ThreadingInformation::SERIAL)
            .with_concurrency(query_concurrency(query)))
    }

    fn evaluate(
        &mut self,
        candidate: &FrameView<'_>,
        opts: EvalOpts<'_>,
    ) -> MetricResult<Self::Output> {
        opts.checkpoint()?;
        helpers::validate_map_request(opts, [MAP_KEY])?;
        let want_map = !matches!(opts.map_request(), MapRequest::None);
        let (w, h) = (self.reference.width(), self.reference.height());
        let iref = &self.reference;
        let compare_scratch = &mut self.compare_scratch;
        let weighted_sum = with_planes(candidate, opts, (8, 8), &mut self.scratch, |planes| {
            opts.checkpoint()?;
            native(iref.compare_strided_into(planes, compare_scratch, want_map, opts.pulse()))
        })?;
        opts.checkpoint()?;
        let map = want_map.then(|| self.compare_scratch.full_map[..w * h].to_vec());
        build_assessment(
            score_from_weighted_sum(weighted_sum),
            weighted_sum,
            map.map(|m| (m, w, h)),
        )
    }

    fn with_evaluation(
        &mut self,
        candidate: &FrameView<'_>,
        opts: EvalOpts<'_>,
        consumer: &mut dyn FnMut(&EvaluationRef<'_>) -> MetricResult<()>,
    ) -> MetricResult<()> {
        opts.checkpoint()?;
        helpers::validate_map_request(opts, [MAP_KEY])?;
        let want_map = !matches!(opts.map_request(), MapRequest::None);
        let (w, h) = (self.reference.width(), self.reference.height());
        let iref = &self.reference;
        let compare_scratch = &mut self.compare_scratch;
        let weighted_sum = with_planes(candidate, opts, (8, 8), &mut self.scratch, |planes| {
            opts.checkpoint()?;
            native(iref.compare_strided_into(planes, compare_scratch, want_map, opts.pulse()))
        })?;
        opts.checkpoint()?;
        let score = score_from_weighted_sum(weighted_sum);
        if want_map {
            let map = MapView::from_f32(
                &MAP_SPEC,
                &self.compare_scratch.full_map[..w * h],
                w as u32,
                h as u32,
            )?;
            let eval = MapEval {
                score,
                weighted_sum,
                map,
            };
            consumer(&EvaluationRef::new(&eval))
        } else {
            let eval = ScalarEval {
                score,
                weighted_sum,
            };
            consumer(&EvaluationRef::new(&eval))
        }
    }
}

impl PrepareRegion for PreparedSsimulacra2 {
    type Region<'a> = Ssimulacra2Region<'a>;

    fn region_memory(&self, width: u32, height: u32) -> Option<ReferenceMemory> {
        if width < 8
            || height < 8
            || width as usize > self.reference.width()
            || height as usize > self.reference.height()
        {
            return None;
        }
        let scratch =
            IncrementalRef::estimate_compare_scratch_bytes(width as usize, height as usize, false)?;
        Some(ReferenceMemory::new(0, Some(scratch)))
    }

    fn plan_region(
        &self,
        region: PixelRect,
        query: &ResourceQuery<'_>,
    ) -> MetricResult<ResourcePlan> {
        let pixels = u64::from(region.width).saturating_mul(u64::from(region.height));
        if query.max_pixels().is_some_and(|cap| pixels > cap) {
            return fail(MetricError::new(ErrorKind::Resource).with_metric(FAMILY));
        }
        let rect = (
            region.x as usize,
            region.y as usize,
            region.width as usize,
            region.height as usize,
        );
        native(self.reference.validate_region(rect))?;
        let _ = validate_query_maps(query)?;
        // Borrows parent pyramid zero-copy: zero preparation peak and zero retained state.
        Ok(ResourcePlan::cpu(OperationKind::PrepareRegion { region })
            .with_bound_scope(BoundScope::MetricOwned)
            .with_prepare_peak(MemoryFootprint::zero())
            .with_retained(MemoryFootprint::zero())
            .with_threading(ThreadingInformation::SERIAL))
    }

    fn warm_region<'a>(
        &'a self,
        region: PixelRect,
        opts: EvalOpts<'_>,
    ) -> MetricResult<Self::Region<'a>> {
        opts.checkpoint()?;
        if opts
            .max_pixels()
            .is_some_and(|n| u64::from(region.width) * u64::from(region.height) > n)
        {
            return fail(MetricError::new(ErrorKind::Resource).with_metric(FAMILY));
        }
        let rect = (
            region.x as usize,
            region.y as usize,
            region.width as usize,
            region.height as usize,
        );
        native(self.reference.validate_region(rect))?;
        helpers::validate_map_request(opts, [MAP_KEY])?;
        Ok(Ssimulacra2Region {
            reference: &self.reference,
            rect,
            scratch: [Vec::new(), Vec::new(), Vec::new()],
            compare_scratch: CompareScratch::default(),
        })
    }
}

impl WarmReference for Ssimulacra2Region<'_> {
    type Output = Assessment;

    fn is_deterministic(&self) -> bool {
        true
    }

    fn release_scratch(&mut self) {
        for v in &mut self.scratch {
            *v = Vec::new();
        }
        self.compare_scratch.release();
    }

    fn plan_eval(&self, query: &ResourceQuery<'_>) -> MetricResult<ResourcePlan> {
        let cand = query.effective_candidate();
        let (cw, ch, pixels) = validate_frame_spec(cand, (8, 8))?;
        let (rx, ry, w, h) = self.rect;
        if (cw, ch) != (w, h) {
            return fail(MetricError::new(ErrorKind::DimensionMismatch).with_metric(FAMILY));
        }
        if query.max_pixels().is_some_and(|cap| pixels > cap) {
            return fail(MetricError::new(ErrorKind::Resource).with_metric(FAMILY));
        }
        let want_map = validate_query_maps(query)?;
        let compare_base = IncrementalRef::estimate_compare_scratch_bytes(w, h, want_map)
            .ok_or_else(|| {
                zenpsy_api::whereat::at(MetricError::new(ErrorKind::Resource).with_metric(FAMILY))
            })?;
        let scratch = compare_base.saturating_add(unpack_scratch_bytes(cand, pixels));
        let out_bytes = owned_output_bytes(pixels, want_map, query.delivery());
        let region = PixelRect::new(rx as u32, ry as u32, w as u32, h as u32);
        let wall = estimate_wall_ms(pixels, 55_000);
        Ok(
            ResourcePlan::cpu(OperationKind::WarmRegionEvaluate { region })
                .with_bound_scope(BoundScope::MetricOwned)
                .with_eval_scratch(MemoryFootprint::host_only(conservative_amount(scratch)))
                .with_output(MemoryFootprint::host_only(MemoryAmount::exact(out_bytes)))
                .with_wall_ms(wall)
                .with_cpu_ms(wall)
                .with_threading(ThreadingInformation::SERIAL)
                .with_concurrency(query_concurrency(query)),
        )
    }

    fn evaluate(
        &mut self,
        candidate: &FrameView<'_>,
        opts: EvalOpts<'_>,
    ) -> MetricResult<Self::Output> {
        opts.checkpoint()?;
        helpers::validate_map_request(opts, [MAP_KEY])?;
        let want_map = !matches!(opts.map_request(), MapRequest::None);
        let (_, _, w, h) = self.rect;
        let iref = self.reference;
        let rect = self.rect;
        let compare_scratch = &mut self.compare_scratch;
        let weighted_sum = with_planes(candidate, opts, (8, 8), &mut self.scratch, |planes| {
            opts.checkpoint()?;
            native(iref.compare_region_strided_into(
                rect,
                planes,
                compare_scratch,
                want_map,
                opts.pulse(),
            ))
        })?;
        opts.checkpoint()?;
        let map = want_map.then(|| self.compare_scratch.full_map[..w * h].to_vec());
        build_assessment(
            score_from_weighted_sum(weighted_sum),
            weighted_sum,
            map.map(|m| (m, w, h)),
        )
    }

    fn with_evaluation(
        &mut self,
        candidate: &FrameView<'_>,
        opts: EvalOpts<'_>,
        consumer: &mut dyn FnMut(&EvaluationRef<'_>) -> MetricResult<()>,
    ) -> MetricResult<()> {
        opts.checkpoint()?;
        helpers::validate_map_request(opts, [MAP_KEY])?;
        let want_map = !matches!(opts.map_request(), MapRequest::None);
        let (_, _, w, h) = self.rect;
        let iref = self.reference;
        let rect = self.rect;
        let compare_scratch = &mut self.compare_scratch;
        let weighted_sum = with_planes(candidate, opts, (8, 8), &mut self.scratch, |planes| {
            opts.checkpoint()?;
            native(iref.compare_region_strided_into(
                rect,
                planes,
                compare_scratch,
                want_map,
                opts.pulse(),
            ))
        })?;
        opts.checkpoint()?;
        let score = score_from_weighted_sum(weighted_sum);
        if want_map {
            let map = MapView::from_f32(
                &MAP_SPEC,
                &self.compare_scratch.full_map[..w * h],
                w as u32,
                h as u32,
            )?;
            let eval = MapEval {
                score,
                weighted_sum,
                map,
            };
            consumer(&EvaluationRef::new(&eval))
        } else {
            let eval = ScalarEval {
                score,
                weighted_sum,
            };
            consumer(&EvaluationRef::new(&eval))
        }
    }
}

impl PreparePatchSession for PreparedSsimulacra2 {
    type Session<'a> = Ssimulacra2PatchSession<'a>;

    fn patch_session_memory(&self) -> Option<ReferenceMemory> {
        let (retained, _) = IncrementalRef::estimate_patch_session_bytes(
            self.reference.width(),
            self.reference.height(),
        )?;
        let scratch = IncrementalRef::estimate_patch_scratch_bytes(
            self.reference.width(),
            self.reference.height(),
            64.min(self.reference.width()),
            64.min(self.reference.height()),
        )?;
        Some(ReferenceMemory::new(retained, Some(scratch)))
    }

    fn plan_patch_session(&self, query: &ResourceQuery<'_>) -> MetricResult<ResourcePlan> {
        let baseline = query.effective_candidate();
        let (bw, bh, pixels) = validate_frame_spec(baseline, (8, 8))?;
        let (w, h) = (self.reference.width(), self.reference.height());
        if (bw, bh) != (w, h) {
            return fail(MetricError::new(ErrorKind::DimensionMismatch).with_metric(FAMILY));
        }
        if query.max_pixels().is_some_and(|cap| pixels > cap) {
            return fail(MetricError::new(ErrorKind::Resource).with_metric(FAMILY));
        }
        let (retained, prep_peak_base) = IncrementalRef::estimate_patch_session_bytes(w, h)
            .ok_or_else(|| {
                zenpsy_api::whereat::at(MetricError::new(ErrorKind::Resource).with_metric(FAMILY))
            })?;
        let prep_peak = prep_peak_base.saturating_add(unpack_scratch_bytes(baseline, pixels));
        let wall = estimate_wall_ms(pixels, 50_000);
        Ok(ResourcePlan::cpu(OperationKind::PreparePatchSession)
            .with_bound_scope(BoundScope::MetricOwned)
            .with_prepare_peak(MemoryFootprint::host_only(conservative_amount(prep_peak)))
            .with_retained(MemoryFootprint::host_only(conservative_amount(retained)))
            .with_wall_ms(wall)
            .with_cpu_ms(wall)
            .with_threading(ThreadingInformation::SERIAL))
    }

    fn patch_halo_pixels(&self) -> Option<u32> {
        Some(48)
    }

    fn warm_patch_session<'a>(
        &'a self,
        baseline: &FrameView<'_>,
        opts: EvalOpts<'_>,
    ) -> MetricResult<Self::Session<'a>> {
        opts.checkpoint()?;
        let mut patch_buf = [Vec::new(), Vec::new(), Vec::new()];
        let state = with_planes(baseline, opts, (8, 8), &mut patch_buf, |planes| {
            opts.checkpoint()?;
            native(self.reference.incremental_strided(planes))
        })?;
        for v in &mut patch_buf {
            *v = Vec::new();
        }
        opts.checkpoint()?;
        Ok(Ssimulacra2PatchSession {
            reference: &self.reference,
            state,
            eval_scratch: EvalScratch::default(),
            compare_scratch: CompareScratch::default(),
            patch_buf,
        })
    }
}

fn to_rect(r: PixelRect) -> Rect {
    Rect::new(
        r.x as usize,
        r.y as usize,
        (r.x + r.width) as usize,
        (r.y + r.height) as usize,
    )
}

impl PatchSession for Ssimulacra2PatchSession<'_> {
    type Output = Assessment;

    fn is_deterministic(&self) -> bool {
        true
    }

    fn release_scratch(&mut self) {
        self.eval_scratch.release();
        self.compare_scratch.release();
        for v in &mut self.patch_buf {
            *v = Vec::new();
        }
    }

    fn plan_patch(
        &self,
        region: PixelRect,
        query: &ResourceQuery<'_>,
    ) -> MetricResult<ResourcePlan> {
        if !matches!(query.map_request(), MapRequest::None) {
            return fail(
                MetricError::new(ErrorKind::UnsupportedRequest)
                    .with_metric(FAMILY)
                    .with_message("maps are not computed on speculative patch probes"),
            );
        }
        let (full_w, full_h) = (self.reference.width(), self.reference.height());
        let (pw, ph, pixels) = validate_frame_spec(query.reference(), (1, 1))?;
        if region.width == 0
            || region.height == 0
            || (region.x as usize).saturating_add(region.width as usize) > full_w
            || (region.y as usize).saturating_add(region.height as usize) > full_h
            || (pw, ph) != (region.width as usize, region.height as usize)
        {
            return fail(MetricError::new(ErrorKind::DimensionMismatch).with_metric(FAMILY));
        }
        if query.max_pixels().is_some_and(|cap| pixels > cap) {
            return fail(MetricError::new(ErrorKind::Resource).with_metric(FAMILY));
        }
        let base_scratch = IncrementalRef::estimate_patch_scratch_bytes(full_w, full_h, pw, ph)
            .ok_or_else(|| {
                zenpsy_api::whereat::at(MetricError::new(ErrorKind::Resource).with_metric(FAMILY))
            })?;
        let scratch = base_scratch.saturating_add(unpack_scratch_bytes(query.reference(), pixels));
        let wall = estimate_wall_ms(pixels.saturating_add(48 * 48), 55_000);
        Ok(ResourcePlan::cpu(OperationKind::PatchProbe { region })
            .with_bound_scope(BoundScope::MetricOwned)
            .with_eval_scratch(MemoryFootprint::host_only(conservative_amount(scratch)))
            .with_output(MemoryFootprint::zero())
            .with_wall_ms(wall)
            .with_cpu_ms(wall)
            .with_threading(ThreadingInformation::SERIAL))
    }

    fn with_current(
        &self,
        consumer: &mut dyn FnMut(&EvaluationRef<'_>) -> MetricResult<()>,
    ) -> MetricResult<()> {
        let eval = ScalarEval {
            score: self.state.score(),
            weighted_sum: self.state.weighted_sum(),
        };
        consumer(&EvaluationRef::new(&eval))
    }

    fn reset_candidate(
        &mut self,
        baseline: &FrameView<'_>,
        opts: EvalOpts<'_>,
    ) -> MetricResult<Self::Output> {
        opts.checkpoint()?;
        helpers::validate_map_request(opts, [MAP_KEY])?;
        let want_map = !matches!(opts.map_request(), MapRequest::None);
        let iref = self.reference;
        let new_state = with_planes(baseline, opts, (8, 8), &mut self.patch_buf, |planes| {
            opts.checkpoint()?;
            native(iref.incremental_strided(planes))
        })?;
        self.state = new_state;
        let score = self.state.score();
        let ws = self.state.weighted_sum();
        if want_map {
            let (w, h) = (iref.width(), iref.height());
            let planes = native(LinearPlanes::new(self.state.linear_planes(), w, h, w))?;
            let mws = native(iref.compare_strided_into(
                planes.into(),
                &mut self.compare_scratch,
                true,
                opts.pulse(),
            ))?;
            let map = self.compare_scratch.full_map[..w * h].to_vec();
            build_assessment(score_from_weighted_sum(mws), ws, Some((map, w, h)))
        } else {
            build_assessment(score, ws, None)
        }
    }

    fn probe_patch(
        &mut self,
        region: PixelRect,
        patch: &FrameView<'_>,
        opts: EvalOpts<'_>,
    ) -> MetricResult<Self::Output> {
        opts.checkpoint()?;
        if !matches!(opts.map_request(), MapRequest::None) {
            return fail(
                MetricError::new(ErrorKind::UnsupportedRequest)
                    .with_metric(FAMILY)
                    .with_message("maps are not computed on speculative patch probes"),
            );
        }
        let rect = to_rect(region);
        let state = &mut self.state;
        let eval_scratch = &mut self.eval_scratch;
        let compare_scratch = &mut self.compare_scratch;
        let (score, ws) = with_planes(patch, opts, (1, 1), &mut self.patch_buf, |planes| {
            native(state.eval_patch_with_sum_strided(
                rect,
                planes,
                eval_scratch,
                compare_scratch,
                opts.pulse(),
            ))
        })?;
        build_assessment(score, ws, None)
    }

    fn with_probe_patch(
        &mut self,
        region: PixelRect,
        patch: &FrameView<'_>,
        opts: EvalOpts<'_>,
        consumer: &mut dyn FnMut(&EvaluationRef<'_>) -> MetricResult<()>,
    ) -> MetricResult<()> {
        opts.checkpoint()?;
        if !matches!(opts.map_request(), MapRequest::None) {
            return fail(
                MetricError::new(ErrorKind::UnsupportedRequest)
                    .with_metric(FAMILY)
                    .with_message("maps are not computed on speculative patch probes"),
            );
        }
        let rect = to_rect(region);
        let state = &mut self.state;
        let eval_scratch = &mut self.eval_scratch;
        let compare_scratch = &mut self.compare_scratch;
        let (score, ws) = with_planes(patch, opts, (1, 1), &mut self.patch_buf, |planes| {
            native(state.eval_patch_with_sum_strided(
                rect,
                planes,
                eval_scratch,
                compare_scratch,
                opts.pulse(),
            ))
        })?;
        let eval = ScalarEval {
            score,
            weighted_sum: ws,
        };
        consumer(&EvaluationRef::new(&eval))
    }

    fn apply_patch(
        &mut self,
        region: PixelRect,
        patch: &FrameView<'_>,
        opts: EvalOpts<'_>,
    ) -> MetricResult<Self::Output> {
        opts.checkpoint()?;
        helpers::validate_map_request(opts, [MAP_KEY])?;
        let want_map = !matches!(opts.map_request(), MapRequest::None);
        let rect = to_rect(region);
        let state = &mut self.state;
        let score = with_planes(patch, opts, (1, 1), &mut self.patch_buf, |planes| {
            native(state.apply_patch_strided(rect, planes))
        })?;
        let ws = self.state.weighted_sum();
        if want_map {
            let (w, h) = (self.reference.width(), self.reference.height());
            let planes = native(LinearPlanes::new(self.state.linear_planes(), w, h, w))?;
            let mws = native(self.reference.compare_strided_into(
                planes.into(),
                &mut self.compare_scratch,
                true,
                opts.pulse(),
            ))?;
            let map = self.compare_scratch.full_map[..w * h].to_vec();
            build_assessment(score_from_weighted_sum(mws), ws, Some((map, w, h)))
        } else {
            build_assessment(score, ws, None)
        }
    }

    fn with_apply_patch(
        &mut self,
        region: PixelRect,
        patch: &FrameView<'_>,
        opts: EvalOpts<'_>,
        consumer: &mut dyn FnMut(&EvaluationRef<'_>) -> MetricResult<()>,
    ) -> MetricResult<()> {
        opts.checkpoint()?;
        helpers::validate_map_request(opts, [MAP_KEY])?;
        let want_map = !matches!(opts.map_request(), MapRequest::None);
        let rect = to_rect(region);
        let state = &mut self.state;
        let score = with_planes(patch, opts, (1, 1), &mut self.patch_buf, |planes| {
            native(state.apply_patch_strided(rect, planes))
        })?;
        let ws = self.state.weighted_sum();
        if want_map {
            let (w, h) = (self.reference.width(), self.reference.height());
            let planes = native(LinearPlanes::new(self.state.linear_planes(), w, h, w))?;
            let mws = native(self.reference.compare_strided_into(
                planes.into(),
                &mut self.compare_scratch,
                true,
                opts.pulse(),
            ))?;
            let map = MapView::from_f32(
                &MAP_SPEC,
                &self.compare_scratch.full_map[..w * h],
                w as u32,
                h as u32,
            )?;
            let eval = MapEval {
                score: score_from_weighted_sum(mws),
                weighted_sum: ws,
                map,
            };
            consumer(&EvaluationRef::new(&eval))
        } else {
            let eval = ScalarEval {
                score,
                weighted_sum: ws,
            };
            consumer(&EvaluationRef::new(&eval))
        }
    }
}
