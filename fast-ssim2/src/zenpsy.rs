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
use zenpsy_api::zenpixels::PixelRect;
use zenpsy_api::{
    Direction, ErrorKind, EvalOpts, Evaluation, EvaluationRef, FrameView, MapGrid, MapRequest,
    MapView, MemoryFormula, Metric, MetricCostProfile, MetricError, MetricId, MetricResult,
    OperationKind, PatchSession, PreparePatchSession, PrepareReference, PrepareRegion,
    ReferenceMemory, ResourcePlan, ResourceQuery, ResultMetricExt, ScaleLayout, Score, ScoreSpec,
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

// Calibrated externally via `zenpsy_testkit::calibration::calibrate_prepared_metric`.
const COST_PROFILE: MetricCostProfile =
    MetricCostProfile::new(ScaleLayout::new(6, 16, 0, 1), (8, 8))
        .with_host_formulas(
            MemoryFormula::ZERO
                .with_fixed(301)
                .with_linear(25, 19)
                .with_scales_q8([13395, 0, 0, 3837])
                .with_bound(13, 65_536),
            MemoryFormula::ZERO
                .with_fixed(195)
                .with_linear(16, 16)
                .with_scales_q8([10822, 1055, 0, 7535])
                .with_bound(13, 65_536),
            MemoryFormula::ZERO
                .with_linear(32, 4)
                .with_scales_q8([7349, 1290, 0, 0])
                .with_bound(13, 65_536),
        )
        .with_layout_deltas(
            MemoryFormula::ZERO.with_scale0_q8(3072).with_bound(10, 0),
            MemoryFormula::ZERO.with_scale0_q8(3072).with_bound(10, 0),
            MemoryFormula::ZERO.with_scale0_q8(3072).with_bound(10, 0),
        )
        .with_map_deltas(
            MemoryFormula::ZERO
                .with_all_scales_q8(3845)
                .with_bound(13, 32_768),
            MemoryFormula::ZERO,
            1024,
        )
        .with_patch_formulas(
            32,
            MemoryFormula::ZERO
                .with_fixed(11_738)
                .with_linear(3_826, 408)
                .with_all_scales_q8(12_948)
                .with_bound(19, 65_536),
            MemoryFormula::ZERO
                .with_fixed(12_387)
                .with_linear(3_782, 399)
                .with_all_scales_q8(10_700)
                .with_bound(19, 65_536),
            MemoryFormula::ZERO
                .with_fixed(2_548)
                .with_scale0_q8(152)
                .with_bound(12, 135_686),
        )
        .with_wall_ns_per_px(11, 14);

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
        if query
            .reference()
            .pixels()
            .is_none_or(|p| p > crate::MAX_IMAGE_PIXELS as u64)
        {
            return fail(MetricError::new(ErrorKind::Resource).with_metric(FAMILY));
        }
        COST_PROFILE.plan_standard_rgb(OperationKind::Evaluate, query, &[MAP_KEY], None, FAMILY)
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
        COST_PROFILE.reference_memory(width, height)
    }

    fn plan_prepare(&self, query: &ResourceQuery<'_>) -> MetricResult<ResourcePlan> {
        if query
            .reference()
            .pixels()
            .is_none_or(|p| p > crate::MAX_IMAGE_PIXELS as u64)
        {
            return fail(MetricError::new(ErrorKind::Resource).with_metric(FAMILY));
        }
        COST_PROFILE.plan_standard_rgb(
            OperationKind::PrepareReference,
            query,
            &[MAP_KEY],
            None,
            FAMILY,
        )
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
        COST_PROFILE.plan_standard_rgb(
            OperationKind::WarmEvaluate,
            query,
            &[MAP_KEY],
            Some((
                self.reference.width() as u32,
                self.reference.height() as u32,
            )),
            FAMILY,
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
        let scratch = COST_PROFILE
            .reference_memory(width, height)?
            .eval_scratch_bytes;
        Some(ReferenceMemory::new(0, scratch))
    }

    fn plan_region(
        &self,
        region: PixelRect,
        query: &ResourceQuery<'_>,
    ) -> MetricResult<ResourcePlan> {
        let rect = (
            region.x as usize,
            region.y as usize,
            region.width as usize,
            region.height as usize,
        );
        native(self.reference.validate_region(rect))?;
        COST_PROFILE.plan_standard_rgb(
            OperationKind::PrepareRegion { region },
            query,
            &[MAP_KEY],
            Some((
                self.reference.width() as u32,
                self.reference.height() as u32,
            )),
            FAMILY,
        )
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
        let (rx, ry, w, h) = self.rect;
        let region = PixelRect::new(rx as u32, ry as u32, w as u32, h as u32);
        COST_PROFILE.plan_standard_rgb(
            OperationKind::WarmRegionEvaluate { region },
            query,
            &[MAP_KEY],
            Some((w as u32, h as u32)),
            FAMILY,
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
        let (w, h) = (
            self.reference.width() as u32,
            self.reference.height() as u32,
        );
        let spec = zenpsy_api::FrameSpec::packed(
            w,
            h,
            zenpsy_api::zenpixels::formats::RGBF32_LINEAR.clone(),
        );
        let p = COST_PROFILE
            .plan(
                OperationKind::PreparePatchSession,
                &ResourceQuery::new(spec),
                &[],
                Some((w, h)),
            )
            .ok()?;
        let ret = p.retained().host().estimate_bytes()?;
        Some(ReferenceMemory::new(ret, None))
    }

    fn plan_patch_session(&self, query: &ResourceQuery<'_>) -> MetricResult<ResourcePlan> {
        COST_PROFILE.plan_standard_rgb(
            OperationKind::PreparePatchSession,
            query,
            &[],
            Some((
                self.reference.width() as u32,
                self.reference.height() as u32,
            )),
            FAMILY,
        )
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
        COST_PROFILE.plan_standard_rgb(
            OperationKind::PatchProbe { region },
            query,
            &[],
            Some((
                self.reference.width() as u32,
                self.reference.height() as u32,
            )),
            FAMILY,
        )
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
