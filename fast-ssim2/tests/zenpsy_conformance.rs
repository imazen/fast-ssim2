#![cfg(feature = "zenpsy")]

use fast_ssim2::zenpsy::{MAP_KEY, SCORE_KEY, Ssimulacra2, WEIGHTED_SUM_KEY};
use zenpsy_api::zenpixels::{
    ColorSpace, PixelRect, PlanarView, PlaneFormat, PlaneRole, PlaneView, SampleStride, SampleType,
};
use zenpsy_api::{
    DynPrepareReference, Erased, EvalOpts, Evaluation, FrameView, PatchDecision, PatchSession,
    prepare_reference,
};
use zenpsy_testkit::{
    MetricProfile, assert_conformance, check_metric, check_patch_session, check_prepared,
    check_prepared_erased, check_regions,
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
    assert_conformance(check_regions(&Ssimulacra2, &profile));
    assert_conformance(check_prepared_erased(
        &Erased::new(Ssimulacra2)
            .enable_sync()
            .enable_region()
            .enable_patch(),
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

#[test]
fn fast_ssim2_warm_reference_independent_strides_and_diffmap_allocate_zero() {
    let (w, h) = (64u32, 48u32);
    let strides = [w as usize + 1, w as usize + 3, w as usize + 5];
    let mk_strided = |seed: usize| -> [Vec<f32>; 3] {
        core::array::from_fn(|c| {
            let s = strides[c];
            // Fill padding with NaN so any out-of-active-row read fails validation.
            let mut plane = vec![f32::NAN; (h as usize - 1) * s + w as usize];
            for y in 0..h as usize {
                for x in 0..w as usize {
                    plane[y * s + x] =
                        0.1 + (((y * 53 + x * 37 + c * 73 + seed * 19) % 251) as f32) / 300.0;
                }
            }
            plane
        })
    };
    fn as_frame<'a>(buf: &'a [Vec<f32>; 3], w: u32, h: u32, strides: [usize; 3]) -> FrameView<'a> {
        let p0 = PlaneView::from_samples_strided(
            &buf[0],
            w,
            h,
            SampleStride(strides[0]),
            PlaneFormat::new(PlaneRole::R, SampleType::F32),
        )
        .unwrap();
        let p1 = PlaneView::from_samples_strided(
            &buf[1],
            w,
            h,
            SampleStride(strides[1]),
            PlaneFormat::new(PlaneRole::G, SampleType::F32),
        )
        .unwrap();
        let p2 = PlaneView::from_samples_strided(
            &buf[2],
            w,
            h,
            SampleStride(strides[2]),
            PlaneFormat::new(PlaneRole::B, SampleType::F32),
        )
        .unwrap();
        FrameView::from(
            PlanarView::new(w, h, &[p0, p1, p2])
                .unwrap()
                .with_color(ColorSpace::LINEAR_SRGB),
        )
    }

    let r_buf = mk_strided(1);
    let c_buf = mk_strided(2);
    let ref_v = as_frame(&r_buf, w, h, strides);
    let cand_v = as_frame(&c_buf, w, h, strides);

    let mut prepared = prepare_reference(&Ssimulacra2, &ref_v, EvalOpts::new()).unwrap();

    // Verify owned evaluate vs borrowed with_evaluation match bit-for-bit on score + map.
    let owned = prepared
        .score(&cand_v, EvalOpts::new().with_map(MAP_KEY))
        .unwrap();
    let owned_score = owned.score(SCORE_KEY).unwrap().value;
    let owned_ws = owned.score(WEIGHTED_SUM_KEY).unwrap().value;
    let owned_map_view = owned.map(MAP_KEY).unwrap();
    let owned_map: Vec<f32> = (0..h)
        .flat_map(|y| owned_map_view.f32_row(y).unwrap().iter().copied())
        .collect();

    let mut lent_score = 0.0;
    let mut lent_ws = 0.0;
    let mut lent_map = Vec::new();
    prepared
        .with_evaluation(&cand_v, EvalOpts::new().with_map(MAP_KEY), &mut |e| {
            lent_score = e.score(SCORE_KEY).unwrap().value;
            lent_ws = e.score(WEIGHTED_SUM_KEY).unwrap().value;
            let mv = e.map(MAP_KEY).unwrap();
            for y in 0..h {
                lent_map.extend_from_slice(mv.f32_row(y).unwrap());
            }
            Ok(())
        })
        .unwrap();
    assert_eq!(lent_score.to_bits(), owned_score.to_bits());
    assert_eq!(lent_ws.to_bits(), owned_ws.to_bits());
    assert_eq!(lent_map, owned_map);

    // Warm up score-only too, then prove 0 heap allocations in steady state for BOTH!
    prepared
        .with_evaluation(&cand_v, EvalOpts::new(), &mut |_| Ok(()))
        .unwrap();

    let info_score = allocation_counter::measure(|| {
        prepared
            .with_evaluation(&cand_v, EvalOpts::new(), &mut |e| {
                assert_eq!(
                    e.score(SCORE_KEY).unwrap().value.to_bits(),
                    owned_score.to_bits()
                );
                Ok(())
            })
            .unwrap();
    });
    assert_eq!(
        info_score.count_total, 0,
        "steady-state score-only with_evaluation allocated {} times",
        info_score.count_total
    );

    let info_map = allocation_counter::measure(|| {
        prepared
            .with_evaluation(&cand_v, EvalOpts::new().with_map(MAP_KEY), &mut |e| {
                let mv = e.map(MAP_KEY).unwrap();
                assert_eq!(mv.f32_row(0).unwrap().len(), w as usize);
                assert_eq!(
                    e.score(SCORE_KEY).unwrap().value.to_bits(),
                    owned_score.to_bits()
                );
                Ok(())
            })
            .unwrap();
    });
    assert_eq!(
        info_map.count_total, 0,
        "steady-state map with_evaluation allocated {} times",
        info_map.count_total
    );
}

#[test]
fn fast_ssim2_prepare_region_borrows_parent_and_enforces_alignment() {
    let (w, h) = (64u32, 64u32);
    let n = (w * h) as usize;
    let mk = |seed: usize| -> [Vec<f32>; 3] {
        core::array::from_fn(|c| {
            (0..n)
                .map(|i| 0.08 + (((i * 41 + c * 67 + seed * 23) % 247) as f32) / 290.0)
                .collect()
        })
    };
    let r_buf = mk(1);
    let d_buf = mk(2);
    let ref_v = mk_frame(&r_buf, w, h);
    let cand_v = mk_frame(&d_buf, w, h);

    let prepared = prepare_reference(&Ssimulacra2, &ref_v, EvalOpts::new()).unwrap();
    let full_score = {
        let mut p = prepare_reference(&Ssimulacra2, &ref_v, EvalOpts::new()).unwrap();
        p.score(&cand_v, EvalOpts::new())
            .unwrap()
            .primary_score()
            .unwrap()
            .value
    };
    let mut full_reg = prepared
        .prepare_region(PixelRect::new(0, 0, w, h), EvalOpts::new())
        .unwrap();
    let reg_full_score = full_reg
        .score(&cand_v, EvalOpts::new())
        .unwrap()
        .primary_score()
        .unwrap()
        .value;
    assert_eq!(full_score.to_bits(), reg_full_score.to_bits());

    // Aligned sub-region scores with zero steady-state allocations on lending path.
    let tile = PixelRect::new(16, 16, 16, 16);
    let crop = cand_v.crop(tile).unwrap();
    let mut reg = prepared.prepare_region(tile, EvalOpts::new()).unwrap();
    reg.with_evaluation(&crop, EvalOpts::new().with_map(MAP_KEY), &mut |e| {
        assert!(e.primary_score().unwrap().value.is_finite());
        assert!(e.map(MAP_KEY).is_some());
        Ok(())
    })
    .unwrap();
    let info = allocation_counter::measure(|| {
        reg.with_evaluation(&crop, EvalOpts::new(), &mut |_| Ok(()))
            .unwrap();
        reg.with_evaluation(&crop, EvalOpts::new().with_map(MAP_KEY), &mut |_| Ok(()))
            .unwrap();
    });
    assert_eq!(
        info.count_total, 0,
        "region lending allocated {} times",
        info.count_total
    );

    // Unaligned non-edge origin must fail cleanly with InvalidInput.
    let bad = prepared.prepare_region(PixelRect::new(1, 0, 16, 16), EvalOpts::new());
    assert_eq!(
        bad.err().unwrap().error().kind(),
        zenpsy_api::ErrorKind::InvalidInput
    );
}
