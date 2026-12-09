//! Opt-in `zenpsy-api` adapter for `fast-ssim2`, exposing full-frame scoring,
//! reusable prepared references, opt-in `"diffmap"` spatial error attribution,
//! and stateful zero-rollback [`PatchSession`] incremental RDO.

/// The shared metric contract and its compatible Zenpixels types.
pub use zenpsy_api;

use crate::Ssimulacra2Error;
use crate::incremental::{
    EvalScratch, IncrementalRef, IncrementalState, LinearPlanes, Rect, score_from_weighted_sum,
};
use linear_srgb::default::srgb_u8_to_linear;
use zenpsy_api::helpers::{self, Assessment, MapData, RgbInput};
use zenpsy_api::zenpixels::PixelRect;
use zenpsy_api::{
    Direction, ErrorKind, EvalOpts, Evaluation, EvaluationRef, FrameView, MapGrid, MapRequest,
    Metric, MetricError, MetricId, MetricResult, PatchSession, PreparePatchSession,
    PrepareReference, ReferenceMemory, ResultMetricExt, Score, ScoreSpec, WarmReference, fail,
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

/// Borrowed zero-copy linear planar view or scratch-backed unpacked planes.
enum PlaneSource<'a> {
    Borrowed(LinearPlanes<'a>),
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
            && s0 == s1
            && s1 == s2
            && s0 % 4 == 0
            && let (Ok(r), Ok(g), Ok(b)) = (
                bytemuck::try_cast_slice::<u8, f32>(b0),
                bytemuck::try_cast_slice::<u8, f32>(b1),
                bytemuck::try_cast_slice::<u8, f32>(b2),
            )
        {
            let stride = s0 / 4;
            let planes = native(LinearPlanes::new([r, g, b], w, h, stride))?;
            // Validate active samples are finite without allocating.
            for c in 0..3 {
                for y in 0..h {
                    if planes.row(c, y).iter().any(|v| !v.is_finite()) {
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
    f: impl FnOnce(LinearPlanes<'_>) -> MetricResult<T>,
) -> MetricResult<T> {
    match extract_into_scratch(frame, opts, min_size, scratch)? {
        PlaneSource::Borrowed(planes) => f(planes),
        PlaneSource::Scratch { width, height } => {
            let planes = native(LinearPlanes::new(
                [&scratch[0], &scratch[1], &scratch[2]],
                width,
                height,
                width,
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
}

/// Stateful full-frame incremental SSIMULACRA2 patch session borrowing a
/// [`PreparedSsimulacra2`].
pub struct Ssimulacra2PatchSession<'a> {
    reference: &'a IncrementalRef,
    state: IncrementalState,
    eval_scratch: EvalScratch,
    patch_buf: [Vec<f32>; 3],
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
        let px = u64::from(width).checked_mul(u64::from(height))?;
        // 6-scale XYB + mu1 + s11 pyramid (~36 B/px persistent, ~48 B/px candidate scratch).
        Some(ReferenceMemory::new(
            px.saturating_mul(36),
            Some(px.saturating_mul(48)),
        ))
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
            native(IncrementalRef::new(planes))
        })?;
        opts.checkpoint()?;
        Ok(PreparedSsimulacra2 {
            reference: iref,
            scratch: [Vec::new(), Vec::new(), Vec::new()],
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
        with_planes(candidate, opts, (8, 8), &mut self.scratch, |planes| {
            opts.checkpoint()?;
            if want_map {
                let (weighted_sum, map) = native(iref.compare_weighted_sum_with_map(planes))?;
                opts.checkpoint()?;
                build_assessment(
                    score_from_weighted_sum(weighted_sum),
                    weighted_sum,
                    Some((map, w, h)),
                )
            } else {
                let weighted_sum = native(iref.compare_weighted_sum(planes))?;
                opts.checkpoint()?;
                build_assessment(score_from_weighted_sum(weighted_sum), weighted_sum, None)
            }
        })
    }

    fn with_evaluation(
        &mut self,
        candidate: &FrameView<'_>,
        opts: EvalOpts<'_>,
        consumer: &mut dyn FnMut(&EvaluationRef<'_>) -> MetricResult<()>,
    ) -> MetricResult<()> {
        if !matches!(opts.map_request(), MapRequest::None) {
            let out = self.evaluate(candidate, opts)?;
            return consumer(&EvaluationRef::new(&out));
        }
        opts.checkpoint()?;
        let iref = &self.reference;
        let weighted_sum = with_planes(candidate, opts, (8, 8), &mut self.scratch, |planes| {
            opts.checkpoint()?;
            native(iref.compare_weighted_sum(planes))
        })?;
        opts.checkpoint()?;
        let eval = ScalarEval {
            score: score_from_weighted_sum(weighted_sum),
            weighted_sum,
        };
        consumer(&EvaluationRef::new(&eval))
    }
}

impl PreparePatchSession for PreparedSsimulacra2 {
    type Session<'a> = Ssimulacra2PatchSession<'a>;

    fn patch_session_memory(&self) -> Option<ReferenceMemory> {
        let persistent = self.reference.memory_bytes() as u64;
        Some(ReferenceMemory::new(
            persistent.saturating_mul(2),
            Some(512 * 1024),
        ))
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
            native(self.reference.incremental(planes))
        })?;
        for v in &mut patch_buf {
            *v = Vec::new();
        }
        opts.checkpoint()?;
        Ok(Ssimulacra2PatchSession {
            reference: &self.reference,
            state,
            eval_scratch: EvalScratch::default(),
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
        for v in &mut self.patch_buf {
            *v = Vec::new();
        }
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
            native(iref.incremental(planes))
        })?;
        self.state = new_state;
        let score = self.state.score();
        let ws = self.state.weighted_sum();
        if want_map {
            let (w, h) = (iref.width(), iref.height());
            let planes = native(LinearPlanes::new(self.state.linear_planes(), w, h, w))?;
            let (ms, map) = native(iref.compare_with_map(planes))?;
            build_assessment(ms, ws, Some((map, w, h)))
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
        let (score, ws) = with_planes(patch, opts, (1, 1), &mut self.patch_buf, |planes| {
            native(state.eval_patch_with_sum(rect, planes, eval_scratch))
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
        let (score, ws) = with_planes(patch, opts, (1, 1), &mut self.patch_buf, |planes| {
            native(state.eval_patch_with_sum(rect, planes, eval_scratch))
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
            native(state.apply_patch(rect, planes))
        })?;
        let ws = self.state.weighted_sum();
        if want_map {
            let (w, h) = (self.reference.width(), self.reference.height());
            let planes = native(LinearPlanes::new(self.state.linear_planes(), w, h, w))?;
            let (ms, map) = native(self.reference.compare_with_map(planes))?;
            build_assessment(ms, ws, Some((map, w, h)))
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
        if !matches!(opts.map_request(), MapRequest::None) {
            let out = self.apply_patch(region, patch, opts)?;
            return consumer(&EvaluationRef::new(&out));
        }
        opts.checkpoint()?;
        let rect = to_rect(region);
        let state = &mut self.state;
        let score = with_planes(patch, opts, (1, 1), &mut self.patch_buf, |planes| {
            native(state.apply_patch(rect, planes))
        })?;
        let eval = ScalarEval {
            score,
            weighted_sum: self.state.weighted_sum(),
        };
        consumer(&EvaluationRef::new(&eval))
    }
}
