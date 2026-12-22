//! Opt-in `zenpsy-api` adapter for `fast-ssim2`, exposing full-frame scoring,
//! reusable prepared references, opt-in `"diffmap"` spatial error attribution,
//! and stateful zero-rollback [`PatchSession`] incremental RDO.

/// The shared metric contract and its compatible Zenpixels types.
pub use zenpsy_api;

use crate::Ssimulacra2Error;
use crate::incremental::plan as mem_plan;
use crate::incremental::{
    CompareScratch, EvalScratch, IncrementalRef, IncrementalState, LinearPlanes, Rect,
    StridedLinearPlanes, score_from_weighted_sum,
};
use linear_srgb::default::srgb_u8_to_linear;
use zenpsy_api::helpers::{self, Assessment, MapData, RgbInput};
use zenpsy_api::zenpixels::{
    AlphaMode, ColorSpace, HlgMode, Orientation, PixelRect, Primaries, SampleLayout, SignalRange,
    Transfer,
};
use zenpsy_api::{
    Direction, ErrorKind, EvalOpts, Evaluation, EvaluationRef, FrameLayoutSpec, FrameSpec,
    FrameView, MapGrid, MapNormalization, MapRequest, MapView, MemoryAmount, MemoryFootprint,
    Metric, MetricError, MetricId, MetricResult, OperationKind, OutputDelivery, PatchSession,
    PreparePatchSession, PrepareReference, PrepareRegion, ReferenceMemory, ResourcePlan,
    ResourceQuery, ResultMetricExt, Score, ScoreScale, ScoreSpec, SpatialPooling, StorageKind,
    WarmReference, fail, validate_standard_rgb_spec,
};

const FAMILY: &str = "ssimulacra2";
/// Primary SSIMULACRA2 score key (`100.0` = identical, higher is better).
pub const SCORE_KEY: &str = "ssimulacra2";
/// Raw pre-nonlinear Euler weighted sum (`0.0` = identical, lower is better).
pub const WEIGHTED_SUM_KEY: &str = "ssimulacra2.weighted_sum";
/// Per-pixel Euler-weighted spatial error map key (`0.0` = identical, lower is better).
pub const MAP_KEY: &str = "diffmap";

const SCORE_SPEC: ScoreSpec = ScoreSpec::new(SCORE_KEY, Direction::Higher)
    .with_perfect(100.0)
    .with_scale(ScoreScale::Psychophysical);
const WEIGHTED_SUM_SPEC: ScoreSpec = ScoreSpec::new(WEIGHTED_SUM_KEY, Direction::Lower)
    .with_perfect(0.0)
    .with_scale(ScoreScale::LinearEnergy);
static SCORE_SPECS: [ScoreSpec; 2] = [SCORE_SPEC, WEIGHTED_SUM_SPEC];
static MAP_SPEC: ScoreSpec = ScoreSpec::new(MAP_KEY, Direction::Lower)
    .with_perfect(0.0)
    .with_scale(ScoreScale::LinearEnergy)
    .with_map_normalization(MapNormalization::AdditiveShare)
    .with_spatial_pooling(SpatialPooling::Mean);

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

/// Zero-allocation stack evaluation for lending a borrowed `"diffmap"` slice
/// with optional scalar scores (`with_evaluation`, `with_apply_patch`).
#[derive(Clone, Copy, Debug)]
struct MapEval<'a> {
    scores: Option<(f64, f64)>,
    map: MapView<'a>,
}

impl Evaluation for MapEval<'_> {
    fn scores(&self) -> impl Iterator<Item = Score<'_>> {
        self.scores.into_iter().flat_map(|(score, weighted_sum)| {
            [
                Score::new(&SCORE_SPECS[0], score),
                Score::new(&SCORE_SPECS[1], weighted_sum),
            ]
        })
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

fn is_native_hdr_spec(spec: &FrameSpec) -> bool {
    if spec.orientation() != Orientation::Identity {
        return false;
    }
    let FrameLayoutSpec::Packed(fmt) = spec.layout() else {
        return false;
    };
    let layout = fmt.layout();
    match *fmt.color() {
        ColorSpace::Rgb {
            primaries,
            transfer,
            range: SignalRange::Full,
            alpha,
            diffuse_white,
            ..
        } => {
            if !matches!(alpha, AlphaMode::None | AlphaMode::Opaque)
                || !matches!(
                    primaries,
                    Primaries::Bt709 | Primaries::DisplayP3 | Primaries::Bt2020
                )
                || diffuse_white.is_some_and(|w| !w.nits().is_finite() || w.nits() <= 0.0)
            {
                return false;
            }
            match transfer {
                Transfer::Pq | Transfer::Hlg(HlgMode::Scene) => matches!(
                    layout,
                    SampleLayout::RGB8
                        | SampleLayout::RGBX8
                        | SampleLayout::BGRX8
                        | SampleLayout::RGB16
                        | SampleLayout::RGBF32
                ),
                Transfer::Linear if primaries != Primaries::Bt709 || diffuse_white.is_some() => {
                    layout == SampleLayout::RGBF32
                }
                _ => false,
            }
        }
        ColorSpace::Gray {
            transfer,
            range: SignalRange::Full,
            alpha,
            diffuse_white,
            ..
        } => {
            if !matches!(alpha, AlphaMode::None | AlphaMode::Opaque)
                || diffuse_white.is_some_and(|w| !w.nits().is_finite() || w.nits() <= 0.0)
            {
                return false;
            }
            match transfer {
                Transfer::Pq | Transfer::Hlg(HlgMode::Scene) => matches!(
                    layout,
                    SampleLayout::GRAY8 | SampleLayout::GRAY16 | SampleLayout::GRAYF32
                ),
                Transfer::Linear if diffuse_white.is_some() => layout == SampleLayout::GRAYF32,
                _ => false,
            }
        }
        _ => false,
    }
}

fn validate_ssim2_spec(spec: &FrameSpec, min_size: (u32, u32)) -> MetricResult<()> {
    if is_native_hdr_spec(spec) {
        let (w, h) = spec.size();
        if w == 0 || h == 0 {
            return Err(res_err(ErrorKind::InvalidInput));
        }
        if w < min_size.0 || h < min_size.1 {
            return Err(res_err(ErrorKind::TooSmall));
        }
        return Ok(());
    }
    validate_standard_rgb_spec(spec, min_size).map_err(|e| helpers::context(e, FAMILY))
}

fn extract_into_scratch<'a>(
    frame: &FrameView<'a>,
    opts: EvalOpts<'_>,
    min_size: (u32, u32),
    scratch: &mut [Vec<f32>; 3],
) -> MetricResult<PlaneSource<'a>> {
    if let FrameView::Packed(p) = frame
        && is_native_hdr_spec(&FrameSpec::from_frame(frame))
    {
        opts.checkpoint()?;
        let (w, h) = frame.size();
        if w == 0 || h == 0 {
            return Err(res_err(ErrorKind::InvalidInput));
        }
        if w < min_size.0 || h < min_size.1 {
            return Err(res_err(ErrorKind::TooSmall));
        }
        if opts
            .max_pixels()
            .is_some_and(|cap| u64::from(w) * u64::from(h) > cap)
        {
            return Err(res_err(ErrorKind::Resource));
        }
        let crate::source::ValidatedInput::Native(nv) = native(crate::source::validate_input(p))?
        else {
            return Err(res_err(ErrorKind::UnsupportedInput));
        };
        if nv.has_alpha {
            return Err(res_err(ErrorKind::UnsupportedInput));
        }
        let scale = nv.intensity_target / 255.0;
        native(nv.linearize_into_scaled(0.5, scale, scratch, opts.stop()))?;
        return Ok(PlaneSource::Scratch {
            width: w as usize,
            height: h as usize,
        });
    }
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
    scores: Option<(f64, f64)>,
    map: Option<(Vec<f32>, usize, usize)>,
) -> MetricResult<Assessment> {
    let mut maps = Vec::with_capacity(usize::from(map.is_some()));
    if let Some((values, w, h)) = map {
        let grid = MapGrid::new(w as u32, h as u32)?;
        maps.push(MapData::new(MAP_SPEC.clone(), values, (w, h), w, grid)?);
    }
    match scores {
        Some((score, weighted_sum)) => {
            Assessment::new(&SCORE_SPECS, vec![score, weighted_sum], maps)
        }
        None => Assessment::from_maps(maps),
    }
}

fn validate_map_opts(opts: EvalOpts<'_>) -> MetricResult<(bool, bool)> {
    opts.checkpoint()?;
    if opts.skip_scores() && !opts.diagnostics() {
        return Err(res_err(ErrorKind::InvalidConfig));
    }
    helpers::validate_map_request(opts, [MAP_KEY])?;
    let want_map = opts.map_request().wants_key(MAP_KEY);
    Ok((want_map, opts.skip_scores() && want_map))
}

/// Configured SSIMULACRA2 `zenpsy-api` metric backed by `fast_ssim2::incremental`.
///
/// Supports deterministic full-frame scoring (SDR sRGB/linear BT.709 plus native
/// Cloudinary SSIMULACRA2 2.1 HDR PQ/HLG and diffuse-white-anchored linear
/// BT.709/Display P3/BT.2020), opt-in `"diffmap"` spatial error attribution,
/// reusable prepared references, and zero-rollback incremental [`PatchSession`]s
/// for rate-distortion loops.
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

const PREPARE_WALL_NS_PER_PX: u64 = 11;
const EVAL_WALL_NS_PER_PX: u64 = 14;
const SCORE_VEC_BYTES: u64 = (2 * size_of::<(ScoreSpec, f64)>()) as u64;
const TEMP_SCORES_VEC_BYTES: u64 = (2 * size_of::<f64>()) as u64;

fn res_err(kind: ErrorKind) -> zenpsy_api::whereat::At<MetricError> {
    zenpsy_api::whereat::at(MetricError::new(kind).with_metric(FAMILY))
}

fn wall_ms(px: u64, ns_per_px: u64) -> u64 {
    let ms = (u128::from(px) * u128::from(ns_per_px))
        .div_ceil(1_000_000)
        .max(1);
    ms.min(u64::MAX as u128) as u64
}

fn check_dims(
    w: u32,
    h: u32,
    min_size: (u32, u32),
    query: &ResourceQuery<'_>,
) -> MetricResult<u64> {
    if w == 0 || h == 0 {
        return Err(res_err(ErrorKind::InvalidInput));
    }
    if w < min_size.0 || h < min_size.1 {
        return Err(res_err(ErrorKind::TooSmall));
    }
    let px = u64::from(w)
        .checked_mul(u64::from(h))
        .ok_or_else(|| res_err(ErrorKind::Resource))?;
    if px > crate::MAX_IMAGE_PIXELS as u64 {
        return Err(res_err(ErrorKind::Resource));
    }
    if query.max_pixels().is_some_and(|cap| px > cap) {
        return Err(res_err(ErrorKind::Resource));
    }
    Ok(px)
}

fn check_map_request(query: &ResourceQuery<'_>, allow_map: bool) -> MetricResult<bool> {
    match query.map_request() {
        MapRequest::None => Ok(false),
        MapRequest::Named("") => Err(res_err(ErrorKind::InvalidConfig)),
        MapRequest::NamedSet(ks) if ks.is_empty() || ks.iter().any(|k| k.is_empty()) => {
            Err(res_err(ErrorKind::InvalidConfig))
        }
        MapRequest::Native if allow_map => Ok(true),
        MapRequest::Named(k) if allow_map && k == MAP_KEY => Ok(true),
        MapRequest::NamedSet(ks) if allow_map && ks.iter().all(|&k| k == MAP_KEY) => Ok(true),
        _ => Err(res_err(ErrorKind::NoMap)),
    }
}

fn unpack_bytes(spec: &FrameSpec) -> Option<u64> {
    if spec.is_linear_srgb_f32_planar() && spec.storage() != StorageKind::Banded {
        return Some(0);
    }
    let px = spec.pixels()?;
    if px == 0 {
        return Some(0);
    }
    px.max(4).checked_mul(12)
}

fn owned_output_bytes(px: u64, want_map: bool, delivery: OutputDelivery) -> Option<u64> {
    if delivery == OutputDelivery::Lending {
        return Some(0);
    }
    if !want_map {
        return Some(SCORE_VEC_BYTES);
    }
    let map_pixels = px.checked_mul(size_of::<f32>() as u64)?;
    let map_vec = size_of::<MapData>() as u64;
    map_pixels
        .checked_add(SCORE_VEC_BYTES)?
        .checked_add(map_vec)
}

fn eval_scratch_amount(
    est_base: u64,
    bnd_base: u64,
    want_map: bool,
    delivery: OutputDelivery,
) -> MemoryAmount {
    let (est, bnd) = match delivery {
        OutputDelivery::Lending => (est_base, bnd_base),
        OutputDelivery::Owned if want_map => (
            est_base.saturating_add(TEMP_SCORES_VEC_BYTES),
            bnd_base.saturating_add(TEMP_SCORES_VEC_BYTES),
        ),
        OutputDelivery::Owned => {
            let e = est_base.saturating_add(TEMP_SCORES_VEC_BYTES);
            let b = bnd_base
                .saturating_add(TEMP_SCORES_VEC_BYTES)
                .saturating_add(SCORE_VEC_BYTES);
            (e, b)
        }
        _ => (est_base, bnd_base),
    };
    if est == bnd {
        MemoryAmount::exact(est)
    } else {
        MemoryAmount::bounded(est, bnd)
    }
}

fn plan_closed_form(
    op: OperationKind,
    query: &ResourceQuery<'_>,
    bound_size: Option<(u32, u32)>,
    parent_scales: Option<usize>,
) -> MetricResult<ResourcePlan> {
    let lanes = query.concurrency().get().min(u32::MAX as usize) as u32;
    let max_scales = parent_scales.unwrap_or(6);
    // Native cold calls fault in code and allocator pages outside the heap
    // plan. The Linux calibration observed up to 348 KiB on 8x8–1920x1080
    // score and map calls. Keep this once per process, outside exact buffers.
    let runtime = if cfg!(target_family = "wasm") {
        MemoryFootprint::ZERO
    } else {
        MemoryFootprint::host_only(MemoryAmount::bounded(0, 512 * 1024))
    };

    match op {
        OperationKind::PrepareReference => {
            let _ = check_map_request(query, true)?;
            let r = query.reference();
            validate_ssim2_spec(r, (8, 8))?;
            let px = check_dims(r.width(), r.height(), (8, 8), query)?;
            let (prep_planar, ret) =
                mem_plan::prepare_ref_bytes(u64::from(r.width()), u64::from(r.height()))
                    .ok_or_else(|| res_err(ErrorKind::Resource))?;
            let unpack = unpack_bytes(r).ok_or_else(|| res_err(ErrorKind::Resource))?;
            let prep = prep_planar
                .checked_add(unpack)
                .ok_or_else(|| res_err(ErrorKind::Resource))?;
            Ok(ResourcePlan::modeled(op)
                .with_context_init(runtime)
                .with_prepare_peak(MemoryFootprint::host_only(MemoryAmount::exact(prep)))
                .with_retained(MemoryFootprint::host_only(MemoryAmount::exact(ret)))
                .with_wall_ms(wall_ms(px, PREPARE_WALL_NS_PER_PX))
                .with_max_scaling_threads(1))
        }
        OperationKind::PrepareRegion { region } => {
            let _ = check_map_request(query, true)?;
            let (pw, ph) = bound_size.unwrap_or_else(|| query.reference().size());
            let _ = check_dims(region.width, region.height, (8, 8), query)?;
            if region.x.checked_add(region.width).is_none_or(|e| e > pw)
                || region.y.checked_add(region.height).is_none_or(|e| e > ph)
            {
                return Err(res_err(ErrorKind::DimensionMismatch));
            }
            Ok(ResourcePlan::modeled(op)
                .with_context_init(runtime)
                .with_prepare_peak(MemoryFootprint::host_only(MemoryAmount::ZERO))
                .with_retained(MemoryFootprint::host_only(MemoryAmount::ZERO))
                .with_wall_ms(0)
                .with_max_scaling_threads(1))
        }
        OperationKind::WarmEvaluate | OperationKind::WarmRegionEvaluate { .. } => {
            let want_map = check_map_request(query, true)?;
            let c = query.candidate().unwrap_or_else(|| query.reference());
            validate_ssim2_spec(c, (8, 8))?;
            let px = check_dims(c.width(), c.height(), (8, 8), query)?;
            if let Some((bw, bh)) = bound_size
                && c.size() != (bw, bh)
            {
                return Err(res_err(ErrorKind::DimensionMismatch));
            }
            let (cmp_first, cmp_steady) = mem_plan::compare_scratch_bytes(
                u64::from(c.width()),
                u64::from(c.height()),
                max_scales,
                want_map,
            )
            .ok_or_else(|| res_err(ErrorKind::Resource))?;
            let unpack = unpack_bytes(c).ok_or_else(|| res_err(ErrorKind::Resource))?;
            let est_base = cmp_first
                .checked_add(unpack)
                .ok_or_else(|| res_err(ErrorKind::Resource))?;
            let bnd_base = cmp_steady
                .checked_add(unpack)
                .ok_or_else(|| res_err(ErrorKind::Resource))?;
            let scratch = eval_scratch_amount(est_base, bnd_base, want_map, query.delivery());
            let out = owned_output_bytes(px, want_map, query.delivery())
                .ok_or_else(|| res_err(ErrorKind::Resource))?;
            Ok(ResourcePlan::modeled(op)
                .with_context_init(runtime)
                .with_eval_scratch(MemoryFootprint::host_only(scratch))
                .with_output(MemoryFootprint::host_only(MemoryAmount::exact(out)))
                .with_wall_ms(wall_ms(px, EVAL_WALL_NS_PER_PX))
                .with_max_scaling_threads(1)
                .with_concurrency(lanes))
        }
        OperationKind::Evaluate => {
            let want_map = check_map_request(query, true)?;
            let r = query.reference();
            let c = query.candidate().unwrap_or(r);
            validate_ssim2_spec(r, (8, 8))?;
            validate_ssim2_spec(c, (8, 8))?;
            let px = check_dims(r.width(), r.height(), (8, 8), query)?;
            if r.size() != c.size() {
                return Err(res_err(ErrorKind::DimensionMismatch));
            }
            let (prep_planar, ret) =
                mem_plan::prepare_ref_bytes(u64::from(r.width()), u64::from(r.height()))
                    .ok_or_else(|| res_err(ErrorKind::Resource))?;
            let ref_unpack = unpack_bytes(r).ok_or_else(|| res_err(ErrorKind::Resource))?;
            let prep = prep_planar
                .checked_add(ref_unpack)
                .ok_or_else(|| res_err(ErrorKind::Resource))?;
            let (cmp_first, _) = mem_plan::compare_scratch_bytes(
                u64::from(c.width()),
                u64::from(c.height()),
                6,
                want_map,
            )
            .ok_or_else(|| res_err(ErrorKind::Resource))?;
            let cand_unpack = unpack_bytes(c).ok_or_else(|| res_err(ErrorKind::Resource))?;
            let warm_base = cmp_first
                .checked_add(cand_unpack)
                .ok_or_else(|| res_err(ErrorKind::Resource))?;
            // One-shot evaluation constructs an Assessment even when the caller
            // consumes it locally. Account for that allocation as scratch when
            // the caller requests lending.
            let output = owned_output_bytes(px, want_map, OutputDelivery::Owned)
                .ok_or_else(|| res_err(ErrorKind::Resource))?;
            let (warm_scratch, out) = if query.delivery() == OutputDelivery::Lending {
                let bytes = warm_base
                    .checked_add(TEMP_SCORES_VEC_BYTES)
                    .and_then(|v| v.checked_add(output))
                    .ok_or_else(|| res_err(ErrorKind::Resource))?;
                (MemoryAmount::exact(bytes), 0)
            } else {
                (
                    eval_scratch_amount(warm_base, warm_base, want_map, query.delivery()),
                    output,
                )
            };
            let eval_scratch = MemoryAmount::exact(prep)
                .max_envelope(MemoryAmount::exact(ret).saturating_add(warm_scratch));
            Ok(ResourcePlan::modeled(op)
                .with_context_init(runtime)
                .with_prepare_peak(MemoryFootprint::host_only(MemoryAmount::exact(prep)))
                .with_eval_scratch(MemoryFootprint::host_only(eval_scratch))
                .with_output(MemoryFootprint::host_only(MemoryAmount::exact(out)))
                .with_wall_ms(wall_ms(px, PREPARE_WALL_NS_PER_PX + EVAL_WALL_NS_PER_PX))
                .with_max_scaling_threads(1)
                .with_concurrency(lanes))
        }
        OperationKind::PreparePatchSession => {
            let _ = check_map_request(query, false)?;
            let c = query.candidate().unwrap_or_else(|| query.reference());
            validate_ssim2_spec(c, (8, 8))?;
            let px = check_dims(c.width(), c.height(), (8, 8), query)?;
            if let Some((bw, bh)) = bound_size
                && c.size() != (bw, bh)
            {
                return Err(res_err(ErrorKind::DimensionMismatch));
            }
            let (prep_planar, ret) =
                mem_plan::patch_session_bytes(u64::from(c.width()), u64::from(c.height()))
                    .ok_or_else(|| res_err(ErrorKind::Resource))?;
            let unpack = unpack_bytes(c).ok_or_else(|| res_err(ErrorKind::Resource))?;
            let prep = prep_planar
                .checked_add(unpack)
                .ok_or_else(|| res_err(ErrorKind::Resource))?;
            Ok(ResourcePlan::modeled(op)
                .with_context_init(runtime)
                .with_prepare_peak(MemoryFootprint::host_only(MemoryAmount::exact(prep)))
                .with_retained(MemoryFootprint::host_only(MemoryAmount::exact(ret)))
                .with_wall_ms(wall_ms(px, PREPARE_WALL_NS_PER_PX + EVAL_WALL_NS_PER_PX))
                .with_max_scaling_threads(1))
        }
        OperationKind::PatchProbe { region } => {
            let (pw, ph) = bound_size.unwrap_or_else(|| query.reference().size());
            let c = query.candidate().unwrap_or_else(|| query.reference());
            validate_ssim2_spec(c, (1, 1))?;
            let px = check_dims(region.width, region.height, (1, 1), query)?;
            if region.x.checked_add(region.width).is_none_or(|e| e > pw)
                || region.y.checked_add(region.height).is_none_or(|e| e > ph)
                || c.size() != (region.width, region.height)
            {
                return Err(res_err(ErrorKind::DimensionMismatch));
            }
            let probe = mem_plan::patch_probe_scratch_bytes(
                u64::from(pw),
                u64::from(ph),
                u64::from(region.x),
                u64::from(region.y),
                u64::from(region.width),
                u64::from(region.height),
            )
            .ok_or_else(|| res_err(ErrorKind::Resource))?;
            let unpack = unpack_bytes(c).ok_or_else(|| res_err(ErrorKind::Resource))?;
            let base = probe
                .checked_add(unpack)
                .ok_or_else(|| res_err(ErrorKind::Resource))?;
            let scratch = eval_scratch_amount(base, base, false, query.delivery());
            let out = owned_output_bytes(px, false, query.delivery())
                .ok_or_else(|| res_err(ErrorKind::Resource))?;
            Ok(ResourcePlan::modeled(op)
                .with_context_init(runtime)
                .with_eval_scratch(MemoryFootprint::host_only(scratch))
                .with_output(MemoryFootprint::host_only(MemoryAmount::exact(out)))
                .with_wall_ms(wall_ms(px, EVAL_WALL_NS_PER_PX))
                .with_max_scaling_threads(1)
                .with_concurrency(lanes))
        }
        _ => Err(res_err(ErrorKind::UnsupportedRequest)),
    }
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
        plan_closed_form(OperationKind::Evaluate, query, None, None)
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
        if width < 8 || height < 8 {
            return None;
        }
        let px = u64::from(width).checked_mul(u64::from(height))?;
        if px > crate::MAX_IMAGE_PIXELS as u64 {
            return None;
        }
        let (_, ret) = mem_plan::prepare_ref_bytes(u64::from(width), u64::from(height))?;
        let (_, scratch) =
            mem_plan::compare_scratch_bytes(u64::from(width), u64::from(height), 6, false)?;
        Some(ReferenceMemory::new(ret, Some(scratch)))
    }

    fn plan_prepare(&self, query: &ResourceQuery<'_>) -> MetricResult<ResourcePlan> {
        plan_closed_form(OperationKind::PrepareReference, query, None, None)
    }

    fn warm_reference(
        &self,
        reference: &FrameView<'_>,
        opts: EvalOpts<'_>,
    ) -> MetricResult<Self::Prepared> {
        opts.checkpoint()?;
        if opts.skip_scores() && !opts.diagnostics() {
            return Err(res_err(ErrorKind::InvalidConfig));
        }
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

    fn score_specs(&self) -> &[ScoreSpec] {
        &SCORE_SPECS
    }

    fn map_specs(&self) -> &[ScoreSpec] {
        core::slice::from_ref(&MAP_SPEC)
    }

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
        plan_closed_form(
            OperationKind::WarmEvaluate,
            query,
            Some((
                self.reference.width() as u32,
                self.reference.height() as u32,
            )),
            Some(mem_plan::ref_scales_count(&self.reference)),
        )
    }

    fn evaluate(
        &mut self,
        candidate: &FrameView<'_>,
        opts: EvalOpts<'_>,
    ) -> MetricResult<Self::Output> {
        let (want_map, skip_scores) = validate_map_opts(opts)?;
        let (w, h) = (self.reference.width(), self.reference.height());
        let iref = &self.reference;
        let compare_scratch = &mut self.compare_scratch;
        let weighted_sum = with_planes(candidate, opts, (8, 8), &mut self.scratch, |planes| {
            opts.checkpoint()?;
            native(iref.compare_strided_into(planes, compare_scratch, want_map, opts.pulse()))
        })?;
        opts.checkpoint()?;
        let map = want_map.then(|| self.compare_scratch.full_map[..w * h].to_vec());
        let scores = (!skip_scores).then(|| (score_from_weighted_sum(weighted_sum), weighted_sum));
        build_assessment(scores, map.map(|m| (m, w, h)))
    }

    fn with_evaluation(
        &mut self,
        candidate: &FrameView<'_>,
        opts: EvalOpts<'_>,
        consumer: &mut dyn FnMut(&EvaluationRef<'_>) -> MetricResult<()>,
    ) -> MetricResult<()> {
        let (want_map, skip_scores) = validate_map_opts(opts)?;
        let (w, h) = (self.reference.width(), self.reference.height());
        let iref = &self.reference;
        let compare_scratch = &mut self.compare_scratch;
        let weighted_sum = with_planes(candidate, opts, (8, 8), &mut self.scratch, |planes| {
            opts.checkpoint()?;
            native(iref.compare_strided_into(planes, compare_scratch, want_map, opts.pulse()))
        })?;
        opts.checkpoint()?;
        if want_map {
            let map = MapView::from_f32(
                &MAP_SPEC,
                &self.compare_scratch.full_map[..w * h],
                w as u32,
                h as u32,
            )?;
            let scores =
                (!skip_scores).then(|| (score_from_weighted_sum(weighted_sum), weighted_sum));
            let eval = MapEval { scores, map };
            consumer(&EvaluationRef::new(&eval))
        } else {
            let eval = ScalarEval {
                score: score_from_weighted_sum(weighted_sum),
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
        let (_, scratch) = mem_plan::compare_scratch_bytes(
            u64::from(width),
            u64::from(height),
            mem_plan::ref_scales_count(&self.reference),
            false,
        )?;
        Some(ReferenceMemory::new(0, Some(scratch)))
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
        plan_closed_form(
            OperationKind::PrepareRegion { region },
            query,
            Some((
                self.reference.width() as u32,
                self.reference.height() as u32,
            )),
            Some(mem_plan::ref_scales_count(&self.reference)),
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
        let _ = validate_map_opts(opts)?;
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

    fn score_specs(&self) -> &[ScoreSpec] {
        &SCORE_SPECS
    }

    fn map_specs(&self) -> &[ScoreSpec] {
        core::slice::from_ref(&MAP_SPEC)
    }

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
        plan_closed_form(
            OperationKind::WarmRegionEvaluate { region },
            query,
            Some((w as u32, h as u32)),
            Some(mem_plan::ref_scales_count(self.reference)),
        )
    }

    fn evaluate(
        &mut self,
        candidate: &FrameView<'_>,
        opts: EvalOpts<'_>,
    ) -> MetricResult<Self::Output> {
        let (want_map, skip_scores) = validate_map_opts(opts)?;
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
        let scores = (!skip_scores).then(|| (score_from_weighted_sum(weighted_sum), weighted_sum));
        build_assessment(scores, map.map(|m| (m, w, h)))
    }

    fn with_evaluation(
        &mut self,
        candidate: &FrameView<'_>,
        opts: EvalOpts<'_>,
        consumer: &mut dyn FnMut(&EvaluationRef<'_>) -> MetricResult<()>,
    ) -> MetricResult<()> {
        let (want_map, skip_scores) = validate_map_opts(opts)?;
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
        if want_map {
            let map = MapView::from_f32(
                &MAP_SPEC,
                &self.compare_scratch.full_map[..w * h],
                w as u32,
                h as u32,
            )?;
            let scores =
                (!skip_scores).then(|| (score_from_weighted_sum(weighted_sum), weighted_sum));
            let eval = MapEval { scores, map };
            consumer(&EvaluationRef::new(&eval))
        } else {
            let eval = ScalarEval {
                score: score_from_weighted_sum(weighted_sum),
                weighted_sum,
            };
            consumer(&EvaluationRef::new(&eval))
        }
    }
}

impl PreparePatchSession for PreparedSsimulacra2 {
    type Session<'a> = Ssimulacra2PatchSession<'a>;

    fn patch_session_memory(&self) -> Option<ReferenceMemory> {
        let (_, ret) = mem_plan::patch_session_bytes(
            self.reference.width() as u64,
            self.reference.height() as u64,
        )?;
        Some(ReferenceMemory::new(ret, None))
    }

    fn plan_patch_session(&self, query: &ResourceQuery<'_>) -> MetricResult<ResourcePlan> {
        plan_closed_form(
            OperationKind::PreparePatchSession,
            query,
            Some((
                self.reference.width() as u32,
                self.reference.height() as u32,
            )),
            Some(mem_plan::ref_scales_count(&self.reference)),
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
        plan_closed_form(
            OperationKind::PatchProbe { region },
            query,
            Some((
                self.reference.width() as u32,
                self.reference.height() as u32,
            )),
            Some(mem_plan::ref_scales_count(self.reference)),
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
        let (want_map, skip_scores) = validate_map_opts(opts)?;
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
            let scores = (!skip_scores).then(|| (score_from_weighted_sum(mws), ws));
            build_assessment(scores, Some((map, w, h)))
        } else {
            build_assessment(Some((score, ws)), None)
        }
    }

    fn probe_patch(
        &mut self,
        region: PixelRect,
        patch: &FrameView<'_>,
        opts: EvalOpts<'_>,
    ) -> MetricResult<Self::Output> {
        opts.checkpoint()?;
        if opts.skip_scores() && !opts.diagnostics() {
            return Err(res_err(ErrorKind::InvalidConfig));
        }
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
        build_assessment(Some((score, ws)), None)
    }

    fn with_probe_patch(
        &mut self,
        region: PixelRect,
        patch: &FrameView<'_>,
        opts: EvalOpts<'_>,
        consumer: &mut dyn FnMut(&EvaluationRef<'_>) -> MetricResult<()>,
    ) -> MetricResult<()> {
        opts.checkpoint()?;
        if opts.skip_scores() && !opts.diagnostics() {
            return Err(res_err(ErrorKind::InvalidConfig));
        }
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
        let (want_map, skip_scores) = validate_map_opts(opts)?;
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
            let scores = (!skip_scores).then(|| (score_from_weighted_sum(mws), ws));
            build_assessment(scores, Some((map, w, h)))
        } else {
            build_assessment(Some((score, ws)), None)
        }
    }

    fn with_apply_patch(
        &mut self,
        region: PixelRect,
        patch: &FrameView<'_>,
        opts: EvalOpts<'_>,
        consumer: &mut dyn FnMut(&EvaluationRef<'_>) -> MetricResult<()>,
    ) -> MetricResult<()> {
        let (want_map, skip_scores) = validate_map_opts(opts)?;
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
            let scores = (!skip_scores).then(|| (score_from_weighted_sum(mws), ws));
            let eval = MapEval { scores, map };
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
