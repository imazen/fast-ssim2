#![cfg(all(feature = "zenpsy", not(target_arch = "wasm32")))]
use fast_ssim2::zenpsy::Ssimulacra2;
use zenpsy_api::{
    helpers::Assessment,
    zenpixels::{
        ColorSpace, PixelRect, PixelView, PlanarView, PlaneFormat, PlaneRole, PlaneView,
        SampleStride, SampleType, formats,
    },
    *,
};

fn packed(data: &[u8], w: u32, h: u32) -> FrameView<'_> {
    FrameView::Packed(PixelView::new(data, w, h, w as usize * 3, &formats::RGB8_SRGB).unwrap())
}
fn planar(data: &[Vec<f32>; 3], w: usize, h: usize) -> FrameView<'_> {
    let planes: Vec<_> = data
        .iter()
        .enumerate()
        .map(|(c, p)| {
            PlaneView::from_samples_strided(
                p,
                w as u32,
                h as u32,
                SampleStride(w + c + 1),
                PlaneFormat::new(
                    [PlaneRole::R, PlaneRole::G, PlaneRole::B][c],
                    SampleType::F32,
                ),
            )
            .unwrap()
        })
        .collect();
    FrameView::Planar(
        PlanarView::new(w as u32, h as u32, &planes)
            .unwrap()
            .with_color(ColorSpace::LINEAR_SRGB),
    )
}
fn pixels(w: usize, h: usize) -> [Vec<f32>; 3] {
    std::array::from_fn(|c| {
        let stride = w + c + 1;
        let mut p = vec![f32::NAN; (h - 1) * stride + w];
        for y in 0..h {
            for x in 0..w {
                p[y * stride + x] = ((x * 13 + y * 19 + c * 29) % 251) as f32 / 251.0;
            }
        }
        p
    })
}
fn scalar(out: &Assessment) -> u64 {
    out.primary_score().unwrap().value.to_bits()
}
fn kind<T>(result: MetricResult<T>) -> ErrorKind {
    match result {
        Ok(_) => panic!("expected error"),
        Err(e) => {
            assert!(e.frames().next().is_some());
            e.error().kind()
        }
    }
}
#[test]
fn exact_attainable_scale_map_keys_and_region_grids() {
    let (w, h) = (97, 73);
    let data = pixels(w, h);
    let candidate = pixels(w, h);
    let metric = Ssimulacra2;
    assert_eq!(metric.primary_map_key(), Some("diffmap"));
    let mut warm = prepare_reference(&metric, &planar(&data, w, h), EvalOpts::new()).unwrap();
    let baseline = warm
        .score(&planar(&candidate, w, h), EvalOpts::new())
        .unwrap();
    let maps = warm
        .score(&planar(&candidate, w, h), EvalOpts::new().with_native_map())
        .unwrap();
    assert_eq!(scalar(&maps), scalar(&baseline));
    let keys: Vec<_> = maps.maps().map(|m| m.spec.key().to_string()).collect();
    // Lagging gate: 97x73 -> 49x37 -> 25x19 -> 13x10 -> 7x5.
    assert_eq!(keys.len(), 1 + 5 * 9);
    for key in &keys {
        let selected = warm
            .score(&planar(&candidate, w, h), EvalOpts::new().with_map(key))
            .unwrap();
        assert_eq!(scalar(&selected), scalar(&baseline));
        assert_eq!(selected.maps().count(), 1);
        assert_eq!(selected.maps().next().unwrap().spec.key(), key);
        let expected = maps.maps().find(|m| m.spec.key() == key).unwrap();
        let actual = selected.maps().next().unwrap();
        assert_eq!(expected.grid, actual.grid);
        for y in 0..actual.height() {
            assert_eq!(expected.f32_row(y), actual.f32_row(y));
        }
    }
    assert_eq!(
        kind(warm.score(
            &planar(&candidate, w, h),
            EvalOpts::new().with_map("scale5.ssim.x")
        )),
        ErrorKind::NoMap
    );
    assert_eq!(
        kind(warm.score(
            &planar(&candidate, w, h),
            EvalOpts::new().with_map("scale0.ssim.r")
        )),
        ErrorKind::NoMap
    );
    let crop = pixels(65, 57);
    let mut region = warm
        .prepare_region(PixelRect::new(32, 16, 65, 57), EvalOpts::new())
        .unwrap();
    assert!(region.is_deterministic());
    let score = region
        .score(&planar(&crop, 65, 57), EvalOpts::new())
        .unwrap();
    let mapped = region
        .score(&planar(&crop, 65, 57), EvalOpts::new().with_map("diffmap"))
        .unwrap();
    assert_eq!(scalar(&mapped), scalar(&score));
    let map = mapped.maps().next().unwrap();
    assert_eq!((map.width(), map.height()), (65, 57));
    assert_eq!((map.grid.input_width(), map.grid.input_height()), (65, 57));
}
#[test]
fn packed_rgb8_native_parity_and_minimum_map_keys() {
    let metric = Ssimulacra2;
    assert!(metric.reference_memory(97, 73).unwrap().persistent_bytes > 97 * 73 * 36);
    assert!(metric.reference_memory(7, 8).is_none());
    assert!(metric.reference_memory(u32::MAX, u32::MAX).is_none());
    let a: Vec<u8> = (0..16 * 16 * 3).map(|i| (i * 19 % 251) as u8).collect();
    let b: Vec<u8> = a.iter().map(|&v| v.saturating_sub(7)).collect();
    let ps = |p: &[u8]| {
        fast_ssim2::Ssimulacra2Reference::new(
            &fast_ssim2::PixelSlice::new(p, 16, 16, 48, fast_ssim2::PixelDescriptor::RGB8_SRGB)
                .unwrap(),
        )
        .unwrap()
    };
    let expected = ps(&a)
        .compare(
            &fast_ssim2::PixelSlice::new(&b, 16, 16, 48, fast_ssim2::PixelDescriptor::RGB8_SRGB)
                .unwrap(),
        )
        .unwrap();
    let mut warm = metric
        .warm_reference(&packed(&a, 16, 16), EvalOpts::new())
        .unwrap();
    assert_eq!(
        scalar(&warm.evaluate(&packed(&b, 16, 16), EvalOpts::new()).unwrap()),
        expected.to_bits()
    );
    let tiny = vec![128; 8 * 8 * 3];
    let mut minimum = metric
        .warm_reference(&packed(&tiny, 8, 8), EvalOpts::new())
        .unwrap();
    assert_eq!(
        minimum
            .evaluate(&packed(&tiny, 8, 8), EvalOpts::new().with_native_map())
            .unwrap()
            .maps()
            .count(),
        1 + 2 * 9
    );
    assert_eq!(
        kind(minimum.evaluate(
            &packed(&tiny, 8, 8),
            EvalOpts::new().with_map("scale2.ssim.x")
        )),
        ErrorKind::NoMap
    );
    assert_eq!(
        kind(metric.warm_reference(&packed(&tiny[..7 * 8 * 3], 7, 8), EvalOpts::new())),
        ErrorKind::TooSmall
    );
}
#[test]
fn nonfinite_active_samples_and_planar_trailing_byte_extraction() {
    let metric = Ssimulacra2;
    let mut p = pixels(8, 8);
    for value in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        p[1][1] = value;
        assert_eq!(
            kind(metric.warm_reference(&planar(&p, 8, 8), EvalOpts::new())),
            ErrorKind::InvalidInput
        );
    }
    let p = pixels(8, 8);
    // Extra trailing bytes are valid backing storage but prevent a whole-buffer
    // f32 cast. Fallible extraction must read only the active row samples.
    let mut backing: [Vec<f32>; 3] = std::array::from_fn(|_| vec![f32::NAN; 8 * 9 + 1]);
    for c in 0..3 {
        for y in 0..8 {
            for x in 0..8 {
                backing[c][y * 9 + x] = p[c][y * (9 + c) + x];
            }
        }
    }
    let planes: Vec<_> = (0..3)
        .map(|c| {
            PlaneView::new(
                &bytemuck::cast_slice::<f32, u8>(&backing[c])[..8 * 36 + 1],
                8,
                8,
                36,
                PlaneFormat::new(
                    [PlaneRole::R, PlaneRole::G, PlaneRole::B][c],
                    SampleType::F32,
                ),
            )
            .unwrap()
        })
        .collect();
    let frame = FrameView::Planar(
        PlanarView::new(8, 8, &planes)
            .unwrap()
            .with_color(ColorSpace::LINEAR_SRGB),
    );
    let mut prepared = metric.warm_reference(&frame, EvalOpts::new()).unwrap();
    let expected = metric
        .warm_reference(&planar(&p, 8, 8), EvalOpts::new())
        .unwrap()
        .evaluate(&planar(&p, 8, 8), EvalOpts::new())
        .unwrap();
    assert_eq!(
        scalar(&prepared.evaluate(&frame, EvalOpts::new()).unwrap()),
        scalar(&expected)
    );
}

#[test]
fn packed_linear_matches_native_planar_and_errors_keep_context() {
    let (w, h) = (16, 16);
    let p = pixels(w, h);
    let mut packed = vec![f32::NAN; (w + 3) * h * 3];
    for y in 0..h {
        for x in 0..w {
            for c in 0..3 {
                packed[(y * (w + 3) + x) * 3 + c] = p[c][y * (w + c + 1) + x];
            }
        }
    }
    let frame = FrameView::Packed(
        PixelView::new(
            bytemuck::cast_slice(&packed),
            w as u32,
            h as u32,
            (w + 3) * 12,
            &formats::RGBF32_LINEAR,
        )
        .unwrap(),
    );
    let metric = Ssimulacra2;
    let mut reference = metric.warm_reference(&frame, EvalOpts::new()).unwrap();
    let a = reference.evaluate(&frame, EvalOpts::new()).unwrap();
    let b = reference
        .evaluate(&planar(&p, w, h), EvalOpts::new())
        .unwrap();
    assert_eq!(scalar(&a), scalar(&b));
    let error = match reference.evaluate(&frame, EvalOpts::new().with_map("scale9.ssim.x")) {
        Err(e) => e,
        Ok(_) => panic!("unknown map accepted"),
    };
    assert_eq!(error.error().kind(), ErrorKind::NoMap);
    assert_eq!(error.error().metric(), Some("ssimulacra2"));
    assert!(
        error.frames().count() >= 2,
        "helper trace must survive adapter context"
    );
    let bytes = vec![127u8; w * h * 4];
    let rgba = FrameView::Packed(
        PixelView::new(&bytes, w as u32, h as u32, w * 4, &formats::RGBA8_SRGB).unwrap(),
    );
    assert_eq!(
        kind(metric.warm_reference(&rgba, EvalOpts::new())),
        ErrorKind::UnsupportedInput
    );
    let single = std::num::NonZeroUsize::new(1).unwrap();
    assert_eq!(
        scalar(
            &reference
                .evaluate(&frame, EvalOpts::new().with_max_threads(single))
                .unwrap()
        ),
        scalar(&a)
    );
}

fn profile() -> zenpsy_testkit::MetricProfile {
    zenpsy_testkit::MetricProfile::new()
        .with_inputs(true, true, true)
        .with_min_size((8, 8))
        .with_primary_map(Some("diffmap"))
        .with_scalar_keys(&["ssimulacra2"])
        .with_max_threads(Some(true))
        .with_sample_size((64, 64))
        .with_regions(vec![
            PixelRect::new(0, 0, 64, 64),
            PixelRect::new(0, 0, 8, 8),
            PixelRect::new(56, 56, 8, 8),
        ])
        .with_invalid_regions(vec![PixelRect::new(1, 0, 8, 8)])
}

#[test]
fn testkit_metric_prepared_and_region_contracts() {
    use zenpsy_testkit::{assert_conformance, check_metric, check_prepared, check_regions};
    let mut metric = Ssimulacra2;
    let profile = profile();
    assert_conformance(check_metric(&mut metric, &profile));
    assert_conformance(check_prepared(&mut metric, &profile));
    assert_conformance(check_regions(&metric, &profile));
}

#[test]
fn testkit_progress_and_all_observed_stop_checkpoints() {
    use zenpsy_testkit::{assert_conformance, pulse};
    let profile = profile()
        .with_sample_size((8, 8))
        .with_regions(vec![PixelRect::new(0, 0, 8, 8)]);
    let limits = pulse::Limits::new(512, 4096).with_require_progress(true);
    assert_conformance(pulse::check_metric_pulse(|| Ssimulacra2, &profile, limits));
    assert_conformance(pulse::check_prepare_and_score_pulse(
        || Ssimulacra2,
        &profile,
        limits,
    ));
    assert_conformance(pulse::check_region_pulse(|| Ssimulacra2, &profile, limits));
}

/// A cancellation-only observer must never incur phase planning, even if it
/// can stop only at a later checkpoint or uses a borrowed non-static policy.
struct NoPlan {
    calls: std::sync::atomic::AtomicUsize,
    at: usize,
    reason: how_far::StopReason,
}
impl how_far::Stop for NoPlan {
    fn check(&self) -> Result<(), how_far::StopReason> {
        let n = self.calls.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
        if n == self.at {
            Err(self.reason)
        } else {
            Ok(())
        }
    }
}
impl how_far::Report for NoPlan {
    fn advance(&self, _: u64) {}
    fn may_report(&self) -> bool {
        false
    }
}
impl how_far::Pulse for NoPlan {
    fn split(
        &self,
        _: how_far::Execution,
        _: &[how_far::PhaseSpec<'_>],
    ) -> Result<Vec<how_far::Child<'_>>, how_far::PlanError> {
        panic!("non-reporting pulse was asked to plan")
    }
}
fn no_plan(at: usize, reason: how_far::StopReason) -> NoPlan {
    NoPlan {
        calls: std::sync::atomic::AtomicUsize::new(0),
        at,
        reason,
    }
}

#[test]
fn non_reporting_native_hooks_never_plan_and_preserve_both_stop_reasons() {
    // Native hooks intentionally isolate this crate from zenpsy-api's checked
    // facade, whose pinned operation wrapper currently plans unconditionally.
    let bytes = vec![127; 16 * 16 * 3];
    let frame = packed(&bytes, 16, 16);
    let metric = Ssimulacra2;
    let parent = metric.warm_reference(&frame, EvalOpts::new()).unwrap();
    let crop = vec![121; 8 * 8 * 3];
    let crop = packed(&crop, 8, 8);
    for operation in 0..7 {
        let run = |pulse: &dyn how_far::Pulse| -> MetricResult<()> {
            let opts = EvalOpts::new().with_pulse(pulse);
            match operation {
                0 => {
                    metric.warm_reference(&frame, opts)?;
                }
                1 => {
                    Ssimulacra2.evaluate(&frame, &frame, opts)?;
                }
                2 => {
                    metric
                        .warm_reference(&frame, EvalOpts::new())?
                        .evaluate(&frame, opts)?;
                }
                3 => {
                    metric
                        .warm_reference(&frame, EvalOpts::new())?
                        .evaluate(&frame, opts.with_native_map())?;
                }
                4 => {
                    parent.warm_region(PixelRect::new(8, 8, 8, 8), opts)?;
                }
                _ => {
                    let opts = if operation == 6 {
                        opts.with_native_map()
                    } else {
                        opts
                    };
                    parent
                        .warm_region(PixelRect::new(8, 8, 8, 8), EvalOpts::new())?
                        .evaluate(&crop, opts)?;
                }
            }
            Ok(())
        };
        let discovery = no_plan(usize::MAX, how_far::StopReason::Cancelled);
        run(&discovery).unwrap();
        let checks = discovery.calls.load(std::sync::atomic::Ordering::SeqCst);
        assert!(checks > 0);
        for reason in [
            how_far::StopReason::Cancelled,
            how_far::StopReason::TimedOut,
        ] {
            for at in 0..checks {
                let pulse = no_plan(at, reason);
                let error = run(&pulse).expect_err("stop was swallowed");
                assert_eq!(zenpsy_api::stop_reason(&error), Some(reason));
            }
        }
    }
    // Also exercise all native cached frontends with the sentinel and with a
    // borrowed StopOnly: the latter has no 'static lifetime or heap ownership.
    let pixels =
        fast_ssim2::PixelSlice::new(&bytes, 16, 16, 48, fast_ssim2::PixelDescriptor::RGB8_SRGB)
            .unwrap();
    let pulse = no_plan(usize::MAX, how_far::StopReason::Cancelled);
    let config = fast_ssim2::Ssimulacra2Config::default().with_pulse(&pulse);
    let cache = fast_ssim2::Ssimulacra2Reference::new_with_config(&pixels, &config).unwrap();
    cache.compare_with_config(&pixels, &config).unwrap();
    cache
        .compare_with_maps_with_config(&pixels, &config)
        .unwrap();
    fast_ssim2::compute_ssimulacra2_with_config(&pixels, &pixels, &config).unwrap();
    fast_ssim2::compute_ssimulacra2_maps_with_config(&pixels, &pixels, &config).unwrap();
    for reason in [
        how_far::StopReason::Cancelled,
        how_far::StopReason::TimedOut,
    ] {
        let stop = no_plan(0, reason);
        let config = fast_ssim2::Ssimulacra2Config::default().with_stop(&stop);
        assert!(
            matches!(cache.compare_with_config(&pixels,&config),Err(fast_ssim2::Ssimulacra2Error::Cancelled(r)) if r==reason)
        );
    }
}

#[test]
fn parent_region_progress_checkpoint_discovery() {
    use zenpsy_testkit::{
        assert_conformance,
        pulse::{self, Case, Limits},
    };
    let bytes = vec![123; 16 * 16 * 3];
    let frame = packed(&bytes, 16, 16);
    let parent = Ssimulacra2.warm_reference(&frame, EvalOpts::new()).unwrap();
    let crop_bytes = vec![119; 8 * 8 * 3];
    let crop = packed(&crop_bytes, 8, 8);
    for maps in [false, true] {
        assert_conformance(pulse::check_checkpoints(
            Limits::new(512, 4096).with_require_progress(true),
            |pulse| {
                let mut region = parent.warm_region(PixelRect::new(8, 8, 8, 8), EvalOpts::new())?;
                let opts = EvalOpts::new().with_pulse(pulse);
                let opts = if maps { opts.with_native_map() } else { opts };
                region.evaluate(&crop, opts).map(|_| ())
            },
            zenpsy_api::stop_reason,
            |case, trace| {
                if case == Case::Uninterrupted {
                    let checks: u64 = trace.spans.iter().map(|s| s.stats.checks).sum();
                    eprintln!("native parent-region maps={maps}: {checks} discovered checks");
                    let tree = trace.progress.as_ref().unwrap();
                    assert_eq!(tree.children[0].completed, 2);
                    assert!(tree.children[0].children.is_empty());
                }
                Ok(())
            },
        ));
    }
}
