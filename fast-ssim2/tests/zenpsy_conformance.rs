#![cfg(feature = "zenpsy")]

use fast_ssim2::zenpsy::{MAP_KEY, SCORE_KEY, Ssimulacra2, WEIGHTED_SUM_KEY};
use zenpsy_api::zenpixels::{
    ColorSpace, PixelRect, PlanarView, PlaneFormat, PlaneRole, PlaneView, SampleType,
};
use zenpsy_api::{
    DynPrepareReference, Erased, EvalOpts, FrameView, PatchDecision, PatchSession,
    prepare_reference,
};
use zenpsy_testkit::{
    MetricProfile, assert_conformance, check_metric, check_patch_session, check_prepared,
    check_prepared_erased,
};

fn mk_frame(buf: &[Vec<f32>; 3], w: u32, h: u32) -> FrameView<'_> {
    let p0 = PlaneView::from_samples(
        &buf[0],
        w,
        h,
        PlaneFormat::new(PlaneRole::R, SampleType::F32),
    )
    .unwrap();
    let p1 = PlaneView::from_samples(
        &buf[1],
        w,
        h,
        PlaneFormat::new(PlaneRole::G, SampleType::F32),
    )
    .unwrap();
    let p2 = PlaneView::from_samples(
        &buf[2],
        w,
        h,
        PlaneFormat::new(PlaneRole::B, SampleType::F32),
    )
    .unwrap();
    FrameView::from(
        PlanarView::new(w, h, &[p0, p1, p2])
            .unwrap()
            .with_color(ColorSpace::LINEAR_SRGB),
    )
}

#[test]
fn fast_ssim2_passes_full_zenpsy_testkit_and_patch_session_conformance() {
    let profile = MetricProfile::new()
        .with_min_size((8, 8))
        .with_sample_size((64, 64))
        .with_primary_map(Some(MAP_KEY))
        .with_scalar_keys(&[SCORE_KEY, WEIGHTED_SUM_KEY])
        .with_deterministic(true);

    let mut m = Ssimulacra2;
    assert_conformance(check_metric(&mut m, &profile));
    assert_conformance(check_prepared(&mut m, &profile));
    assert_conformance(check_prepared_erased(
        &Erased::new(Ssimulacra2).enable_sync().enable_patch(),
        &profile,
    ));

    let patch_profile = MetricProfile::new()
        .with_min_size((8, 8))
        .with_sample_size((64, 64))
        .with_deterministic(true);
    assert_conformance(check_patch_session(&Ssimulacra2, &patch_profile, 1e-10));
}

#[test]
fn fast_ssim2_hot_patch_probe_allocates_zero_after_warmup() {
    let (w, h) = (64u32, 64u32);
    let n = (w * h) as usize;
    let mk = |seed: usize| -> [Vec<f32>; 3] {
        core::array::from_fn(|c| {
            (0..n)
                .map(|i| 0.1 + (((i * 37 + c * 73 + seed * 19) % 251) as f32) / 300.0)
                .collect()
        })
    };
    let r_buf = mk(1);
    let d_buf = mk(2);
    let c_buf = mk(3);

    let ref_v = mk_frame(&r_buf, w, h);
    let base_v = mk_frame(&d_buf, w, h);
    let cand_v = mk_frame(&c_buf, w, h);

    let prepared = prepare_reference(&Ssimulacra2, &ref_v, EvalOpts::new()).unwrap();
    assert_eq!(prepared.patch_halo_pixels(), Some(48));
    let mut sess = prepared
        .prepare_patch_session(&base_v, EvalOpts::new())
        .unwrap();

    let rect = PixelRect::new(16, 16, 16, 16);
    let patch_v = cand_v.crop(rect).unwrap();

    // Warm up probe & apply scratch buffers once.
    sess.with_probe_patch(rect, &patch_v, EvalOpts::new(), &mut |e| {
        assert!(e.score(SCORE_KEY).is_some());
        assert!(e.score(WEIGHTED_SUM_KEY).is_some());
        Ok(())
    })
    .unwrap();
    sess.with_apply_patch(rect, &patch_v, EvalOpts::new(), &mut |_| Ok(()))
        .unwrap();

    // Steady-state probe + rollback + commit must allocate 0 bytes!
    let info = allocation_counter::measure(|| {
        sess.with_current(&mut |_| Ok(())).unwrap();
        sess.with_probe_patch(rect, &patch_v, EvalOpts::new(), &mut |_| Ok(()))
            .unwrap();
        sess.try_patch(rect, &patch_v, EvalOpts::new(), &mut |_| {
            Ok(PatchDecision::Rollback)
        })
        .unwrap();
        sess.with_apply_patch(rect, &patch_v, EvalOpts::new(), &mut |_| Ok(()))
            .unwrap();
    });
    assert_eq!(
        info.count_total, 0,
        "steady-state fast-ssim2 PatchSession hot loop allocated {} times",
        info.count_total
    );

    let factory: Box<dyn DynPrepareReference> =
        Box::new(Erased::new(Ssimulacra2).enable_sync().enable_patch());
    let warm = factory
        .warm_reference_erased_sync(&ref_v, EvalOpts::new())
        .expect("sync")
        .unwrap();
    let mut esess = warm
        .warm_patch_session_erased(&base_v, EvalOpts::new())
        .expect("patch")
        .unwrap();
    esess
        .with_probe_patch(rect, &patch_v, EvalOpts::new(), &mut |e| {
            assert!(e.primary_score().unwrap().value.is_finite());
            Ok(())
        })
        .unwrap();
}
