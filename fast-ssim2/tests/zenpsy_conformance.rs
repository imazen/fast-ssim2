#![cfg(feature = "zenpsy")]

use fast_ssim2::zenpsy::{MAP_KEY, SCORE_KEY, Ssimulacra2, WEIGHTED_SUM_KEY};
use zenpsy_api::zenpixels::{
    ColorSpace, PixelRect, PlanarView, PlaneFormat, PlaneRole, PlaneView, SampleStride, SampleType,
};
use zenpsy_api::{
    DynPrepareReference, Erased, EvalOpts, Evaluation, FrameView, InputFormatPreference, Metric,
    PatchDecision, PatchSession, StageDecision, prepare_reference,
};
use zenpsy_testkit::{
    MetricProfile, assert_conformance, check_erased_resource_plan, check_map_semantics,
    check_max_threads_one, check_metric, check_patch_resource_plan, check_patch_session,
    check_prepare_region, check_prepared, check_prepared_erased, check_prepared_resource_plan,
    check_region_resource_plan, check_resource_plan, check_staged_patch_session,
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
    assert_eq!(
        m.preferred_input_format(),
        InputFormatPreference::LinearRgbF32Planar
    );
    assert_conformance(check_metric(&mut m, &profile));
    assert_conformance(check_max_threads_one(&mut m, &profile));
    assert_conformance(check_map_semantics(&mut m, &profile));
    assert_conformance(check_prepared(&mut m, &profile));
    assert_conformance(check_prepare_region(&Ssimulacra2, &profile));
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
    assert_conformance(check_staged_patch_session(
        &Ssimulacra2,
        &patch_profile,
        1e-10,
    ));

    // Also verify prepare_region on >=128x128 frames keeps 8x8 and 16x16 tiles accepted
    // (region_alignment_pixels stays None so smaller tiles aren't rejected by parent alignment).
    let profile_128 = MetricProfile::new()
        .with_min_size((8, 8))
        .with_sample_size((128, 128))
        .with_primary_map(Some(MAP_KEY))
        .with_scalar_keys(&[SCORE_KEY, WEIGHTED_SUM_KEY])
        .with_deterministic(true);
    assert_conformance(check_prepare_region(&Ssimulacra2, &profile_128));

    // Resource planning conformance across cold, prepared, region, patch, and erased paths.
    assert_conformance(check_resource_plan(&Ssimulacra2, &profile));
    assert_conformance(check_prepared_resource_plan(&Ssimulacra2, &profile));
    assert_conformance(check_region_resource_plan(&Ssimulacra2, &profile));
    assert_conformance(check_patch_resource_plan(&Ssimulacra2, &patch_profile));
    assert_conformance(check_erased_resource_plan(
        &Erased::new(Ssimulacra2),
        &profile,
    ));
}

#[test]
fn fast_ssim2_resource_plan_reflects_zero_copy_planar_and_maps() {
    use zenpsy_api::zenpixels::{ColorSpace, PlaneFormat, PlaneRole, SampleType, formats};
    use zenpsy_api::{
        FrameSpec, OutputDelivery, ResourcePlan, ResourceQuery, StorageKind, plan_prepare,
        plan_score,
    };

    let planar = FrameSpec::planar(
        256,
        192,
        &[
            PlaneFormat::new(PlaneRole::R, SampleType::F32),
            PlaneFormat::new(PlaneRole::G, SampleType::F32),
            PlaneFormat::new(PlaneRole::B, SampleType::F32),
        ],
    )
    .with_color(ColorSpace::LINEAR_SRGB);
    let packed = FrameSpec::packed(256, 192, formats::RGB8_SRGB.clone());
    let banded = planar.clone().with_storage(StorageKind::Banded);

    let p_planar = plan_prepare(&Ssimulacra2, &ResourceQuery::new(planar.clone())).unwrap();
    let p_packed = plan_prepare(&Ssimulacra2, &ResourceQuery::new(packed.clone())).unwrap();
    let p_banded = plan_prepare(&Ssimulacra2, &ResourceQuery::new(banded)).unwrap();
    // Retained pyramid is identical across layouts; packed/banded add unpack scratch to prepare_peak.
    assert_eq!(p_planar.retained(), p_packed.retained());
    assert!(
        p_packed.prepare_peak().host().estimate_bytes().unwrap()
            > p_planar.prepare_peak().host().estimate_bytes().unwrap()
    );
    assert!(
        p_banded.prepare_peak().host().estimate_bytes().unwrap()
            > p_planar.prepare_peak().host().estimate_bytes().unwrap()
    );

    // Map OFF vs ON (owned vs lending)
    let score_only = plan_score(&Ssimulacra2, &ResourceQuery::new(planar.clone())).unwrap();
    let map_owned = plan_score(
        &Ssimulacra2,
        &ResourceQuery::new(planar.clone()).with_map(MAP_KEY),
    )
    .unwrap();
    let map_lend = plan_score(
        &Ssimulacra2,
        &ResourceQuery::new(planar)
            .with_map(MAP_KEY)
            .with_delivery(OutputDelivery::Lending),
    )
    .unwrap();
    assert!(matches!(
        p_planar.retained().host(),
        zenpsy_api::MemoryAmount::Exact(_)
    ));
    assert!(matches!(
        p_planar.prepare_peak().host(),
        zenpsy_api::MemoryAmount::Exact(_)
    ));
    assert_eq!(p_planar.context_init().host().estimate_bytes(), Some(0));
    assert_eq!(
        p_planar.context_init().host().upper_bound_bytes(),
        Some(if cfg!(target_family = "wasm") {
            0
        } else {
            512 * 1024
        })
    );
    assert!(
        map_owned.eval_scratch().host().estimate_bytes().unwrap()
            > score_only.eval_scratch().host().estimate_bytes().unwrap()
    );
    let expected_map_out = (256 * 192 * 4
        + 2 * size_of::<(zenpsy_api::ScoreSpec, f64)>()
        + size_of::<zenpsy_api::helpers::MapData>()) as u64;
    assert_eq!(
        map_owned.output().host(),
        zenpsy_api::MemoryAmount::Exact(expected_map_out)
    );
    assert_eq!(map_lend.output().host(), zenpsy_api::MemoryAmount::Exact(0));

    // Concurrent warm scaling charges retained pyramid once
    let c1 = ResourcePlan::combined_prepare_and_eval_host(&p_planar, &score_only, 1);
    let c4 = ResourcePlan::combined_prepare_and_eval_host(&p_planar, &score_only, 4);
    assert!(c4.upper_bound_bytes().unwrap() > c1.upper_bound_bytes().unwrap());
}

#[test]
fn cold_lending_plan_covers_locally_consumed_assessment() {
    use zenpsy_api::{FrameSpec, OutputDelivery, ResourceQuery, plan_score, score};

    let (w, h) = (128, 96);
    let reference = core::array::from_fn(|channel| vec![0.25 + channel as f32 * 0.05; w * h]);
    let candidate = core::array::from_fn(|channel| vec![0.21 + channel as f32 * 0.05; w * h]);
    let reference = mk_frame(&reference, w as u32, h as u32);
    let candidate = mk_frame(&candidate, w as u32, h as u32);
    let query = ResourceQuery::new(FrameSpec::from_frame(&reference))
        .with_map(MAP_KEY)
        .with_delivery(OutputDelivery::Lending);
    let plan = plan_score(&Ssimulacra2, &query).unwrap();
    let bound = plan
        .total_host_bytes_for_concurrency(1)
        .upper_bound_bytes()
        .unwrap();
    let usage = allocation_counter::measure(|| {
        let output = score(
            &mut Ssimulacra2,
            &reference,
            &candidate,
            EvalOpts::default().with_map(MAP_KEY),
        )
        .unwrap();
        assert_eq!(output.maps().count(), 1);
    });
    assert!(
        usage.bytes_max as u64 <= bound,
        "{} > {bound}",
        usage.bytes_max
    );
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

    // Warm up probe, native try_patch, StagedPatchSession, and apply buffers once.
    sess.with_probe_patch(rect, &patch_v, EvalOpts::new(), &mut |e| {
        assert!(e.score(SCORE_KEY).is_some());
        assert!(e.score(WEIGHTED_SUM_KEY).is_some());
        Ok(())
    })
    .unwrap();
    sess.try_patch(rect, &patch_v, EvalOpts::new(), &mut |_| {
        Ok(PatchDecision::Rollback)
    })
    .unwrap();
    sess.stage_patch(rect, &patch_v, EvalOpts::new(), &mut |_| {
        Ok(StageDecision::KeepAsBest)
    })
    .unwrap();
    sess.commit_staged().unwrap();
    sess.with_apply_patch(rect, &patch_v, EvalOpts::new(), &mut |_| Ok(()))
        .unwrap();

    // Steady-state probe + try_patch + staged + commit must allocate 0 bytes!
    let info = allocation_counter::measure(|| {
        sess.with_current(&mut |_| Ok(())).unwrap();
        sess.with_probe_patch(rect, &patch_v, EvalOpts::new(), &mut |_| Ok(()))
            .unwrap();
        sess.try_patch(rect, &patch_v, EvalOpts::new(), &mut |_| {
            Ok(PatchDecision::Rollback)
        })
        .unwrap();
        sess.try_patch(rect, &patch_v, EvalOpts::new(), &mut |_| {
            Ok(PatchDecision::Commit)
        })
        .unwrap();
        sess.stage_patch(rect, &patch_v, EvalOpts::new(), &mut |_| {
            Ok(StageDecision::KeepAsBest)
        })
        .unwrap();
        sess.stage_patch(rect, &patch_v, EvalOpts::new(), &mut |_| {
            Ok(StageDecision::Discard)
        })
        .unwrap();
        sess.commit_staged().unwrap();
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

#[test]
fn fast_ssim2_declares_score_scale_and_additive_share_map_semantics() {
    use zenpsy_api::{Direction, MapNormalization, Metric, ScoreScale, SpatialPooling};

    let m = Ssimulacra2;
    let scores = m.score_specs();
    assert_eq!(scores.len(), 2);
    assert_eq!(scores[0].key(), SCORE_KEY);
    assert_eq!(scores[0].direction(), Direction::Higher);
    assert_eq!(scores[0].perfect(), Some(100.0));
    assert_eq!(scores[0].scale(), ScoreScale::Psychophysical);

    assert_eq!(scores[1].key(), WEIGHTED_SUM_KEY);
    assert_eq!(scores[1].direction(), Direction::Lower);
    assert_eq!(scores[1].perfect(), Some(0.0));
    assert_eq!(scores[1].scale(), ScoreScale::LinearEnergy);

    let maps = m.map_specs();
    assert_eq!(maps.len(), 1);
    assert_eq!(maps[0].key(), MAP_KEY);
    assert_eq!(maps[0].direction(), Direction::Lower);
    assert_eq!(maps[0].perfect(), Some(0.0));
    assert_eq!(maps[0].scale(), ScoreScale::LinearEnergy);
    assert_eq!(maps[0].map_normalization(), MapNormalization::AdditiveShare);
    assert_eq!(maps[0].spatial_pooling(), SpatialPooling::Mean);

    let (w, h) = (32u32, 32u32);
    let n = (w * h) as usize;
    let r_buf: [Vec<f32>; 3] = core::array::from_fn(|c| {
        (0..n)
            .map(|i| ((i * 17 + c * 31) % 251) as f32 / 255.0)
            .collect()
    });
    let d_buf: [Vec<f32>; 3] = core::array::from_fn(|c| {
        (0..n)
            .map(|i| ((i * 29 + c * 47) % 251) as f32 / 255.0)
            .collect()
    });
    let ref_v = mk_frame(&r_buf, w, h);
    let cand_v = mk_frame(&d_buf, w, h);

    let mut prepared = prepare_reference(&Ssimulacra2, &ref_v, EvalOpts::new()).unwrap();
    assert_eq!(prepared.score_specs(), scores);
    assert_eq!(prepared.map_specs(), maps);

    let reg = prepared
        .prepare_region(PixelRect::new(0, 0, w, h), EvalOpts::new())
        .unwrap();
    assert_eq!(reg.score_specs(), scores);
    assert_eq!(reg.map_specs(), maps);

    let eval = prepared
        .score(&cand_v, EvalOpts::new().with_map(MAP_KEY))
        .unwrap();
    let energy = eval.linear_energy_score().expect("LinearEnergy scalar");
    assert_eq!(energy.spec.key(), WEIGHTED_SUM_KEY);
    let map = eval.map(MAP_KEY).expect("diffmap");
    let mean_density = map.mean_rect_density(PixelRect::new(0, 0, w, h)).unwrap();
    let rel_err = (mean_density - energy.value).abs() / energy.value.abs().max(1e-6);
    assert!(
        rel_err < 1e-4,
        "AdditiveShare full-frame mean_rect_density {mean_density} vs weighted_sum {} (rel={rel_err})",
        energy.value
    );
}

#[test]
fn fast_ssim2_named_set_and_skip_scores_preserve_bit_exact_diffmap() {
    use zenpsy_api::zenpixels::formats;
    use zenpsy_api::{ErrorKind, FrameSpec, Metric, ResourceQuery, WarmReference, plan_score};

    fn map_bits(e: &impl Evaluation) -> Vec<u32> {
        let m = e.map(MAP_KEY).unwrap();
        (0..m.values.height())
            .flat_map(|y| m.f32_row(y).unwrap().iter().copied())
            .map(f32::to_bits)
            .collect()
    }

    let (w, h) = (32u32, 32u32);
    let n = (w * h) as usize;
    let mk = |seed: usize| -> [Vec<f32>; 3] {
        core::array::from_fn(|c| {
            (0..n)
                .map(|i| 0.1 + (((i * 37 + c * 73 + seed * 19) % 251) as f32) / 300.0)
                .collect()
        })
    };
    let (rb, cb) = (mk(1), mk(2));
    let (rf, cf) = (mk_frame(&rb, w, h), mk_frame(&cb, w, h));
    let keys = [MAP_KEY];

    let mut metric = Ssimulacra2;
    let base = metric
        .evaluate(&rf, &cf, EvalOpts::new().with_map(MAP_KEY))
        .unwrap();
    let expected = map_bits(&base);
    let named_set = metric
        .evaluate(&rf, &cf, EvalOpts::new().with_maps(&keys))
        .unwrap();
    assert_eq!(map_bits(&named_set), expected);
    assert_eq!(
        named_set.primary_score().unwrap().value.to_bits(),
        base.primary_score().unwrap().value.to_bits()
    );

    let mut warm = prepare_reference(&Ssimulacra2, &rf, EvalOpts::new()).unwrap();
    for opts in [
        EvalOpts::new().with_map_only(MAP_KEY),
        EvalOpts::new().with_maps_only(&keys),
        EvalOpts::new().with_native_map_only(),
    ] {
        let cold = metric.evaluate(&rf, &cf, opts).unwrap();
        assert_eq!(cold.scores().count(), 0);
        assert_eq!(map_bits(&cold), expected);

        let via_api = zenpsy_api::score(&mut metric, &rf, &cf, opts).unwrap();
        assert_eq!(via_api.scores().count(), 0);
        assert_eq!(map_bits(&via_api), expected);

        warm.with_evaluation(&cf, opts, &mut |e| {
            let mut count = 0;
            e.visit_scores(|_| count += 1);
            assert_eq!(count, 0);
            let m = e.map(MAP_KEY).unwrap();
            let got: Vec<u32> = (0..h)
                .flat_map(|y| m.f32_row(y).unwrap().iter().copied())
                .map(f32::to_bits)
                .collect();
            assert_eq!(got, expected);
            Ok(())
        })
        .unwrap();
    }

    let tile = PixelRect::new(0, 0, 16, 16);
    let crop = cf.crop(tile).unwrap();
    let mut reg = warm.prepare_region(tile, EvalOpts::new()).unwrap();
    let reg_base = reg.score(&crop, EvalOpts::new().with_native_map()).unwrap();
    let reg_mo = reg
        .score(&crop, EvalOpts::new().with_maps_only(&keys))
        .unwrap();
    assert_eq!(reg_mo.scores().count(), 0);
    assert_eq!(map_bits(&reg_mo), map_bits(&reg_base));

    let spec = FrameSpec::packed(w, h, formats::RGB8_SRGB.clone());
    let p_named = plan_score(
        &Ssimulacra2,
        &ResourceQuery::new(spec.clone()).with_map(MAP_KEY),
    )
    .unwrap();
    let p_set = plan_score(
        &Ssimulacra2,
        &ResourceQuery::new(spec.clone()).with_maps(&keys),
    )
    .unwrap();
    assert_eq!(p_set.output(), p_named.output());
    assert_eq!(
        plan_score(
            &Ssimulacra2,
            &ResourceQuery::new(spec.clone()).with_maps(&[])
        )
        .unwrap_err()
        .error()
        .kind(),
        ErrorKind::InvalidConfig
    );
    assert_eq!(
        plan_score(
            &Ssimulacra2,
            &ResourceQuery::new(spec).with_maps(&[MAP_KEY, "nope"])
        )
        .unwrap_err()
        .error()
        .kind(),
        ErrorKind::NoMap
    );
    assert_eq!(
        warm.evaluate(&cf, EvalOpts::new().with_skip_scores(true))
            .err()
            .unwrap()
            .error()
            .kind(),
        ErrorKind::InvalidConfig
    );
}

#[test]
fn fast_ssim2_zenpsy_native_hdr_pq_hlg_and_anchored_linear_match_direct_api() {
    use fast_ssim2::compute_ssimulacra2;
    use zenpsy_api::zenpixels::{
        AlphaMode, ContentLightLevel, DiffuseWhite, HdrMetadata, HlgMode, PixelBuf, PixelFormat,
        Primaries, SampleLayout, SignalRange, Transfer,
    };
    use zenpsy_api::{ErrorKind, FrameSpec, ResourceQuery, plan_prepare, plan_score, score};

    let (w, h) = (256u32, 192u32);
    let n = (w * h * 3) as usize;
    let mk_u16 = |delta: i32| -> Vec<u8> {
        let mut out = Vec::with_capacity(n * 2);
        for y in 0..h as i32 {
            for x in 0..w as i32 {
                // Full 6-scale smooth HDR gradient + gentle texture (~60-85 SSIM2).
                let base = [
                    18_000 + x * 60 + y * 50 + ((x * y) % 1_200),
                    16_000 + x * 45 + y * 70 + (((x + 3) * (y + 5)) % 1_100),
                    14_000 + x * 40 + y * 80 + (((x * 2) ^ (y * 3)) % 900),
                ];
                let wave = (((x / 4) * 3 + (y / 4) * 5) % 5) - 2;
                for (c, &b) in base.iter().enumerate() {
                    let d = delta * (wave + (c as i32 - 1)) / 2;
                    let v = (b + d).clamp(0, 65_535) as u16;
                    out.extend_from_slice(&v.to_ne_bytes());
                }
            }
        }
        out
    };

    let hdr_meta = HdrMetadata::new(Some(ContentLightLevel::new(1000, 400)), None);
    let cases = [
        ("display_p3_pq", Primaries::DisplayP3, Transfer::Pq, None),
        ("bt2100_pq", Primaries::Bt2020, Transfer::Pq, None),
        (
            "bt2100_hlg",
            Primaries::Bt2020,
            Transfer::Hlg(HlgMode::Scene),
            None,
        ),
        (
            "display_p3_pq_203",
            Primaries::DisplayP3,
            Transfer::Pq,
            Some(DiffuseWhite::BT2408),
        ),
    ];

    for (name, primaries, transfer, dw) in cases {
        let cs = ColorSpace::rgb(primaries, transfer, SignalRange::Full, AlphaMode::None, dw);
        let fmt = PixelFormat::new(SampleLayout::RGB16, cs).unwrap();
        let ref_buf = PixelBuf::from_bytes(mk_u16(0), w, h, fmt.clone())
            .unwrap()
            .with_hdr(hdr_meta.clone());
        let dist_buf = PixelBuf::from_bytes(mk_u16(420), w, h, fmt)
            .unwrap()
            .with_hdr(hdr_meta.clone());

        let direct = compute_ssimulacra2(&ref_buf.as_view(), &dist_buf.as_view()).unwrap();
        let ref_f = FrameView::from(ref_buf.as_view());
        let dist_f = FrameView::from(dist_buf.as_view());

        let spec = FrameSpec::from_frame(&ref_f);
        let prep_plan = plan_prepare(&Ssimulacra2, &ResourceQuery::new(spec.clone())).unwrap();
        let score_plan = plan_score(&Ssimulacra2, &ResourceQuery::new(spec)).unwrap();
        assert!(prep_plan.prepare_peak().host().estimate_bytes().unwrap() > 0);
        assert!(score_plan.eval_scratch().host().estimate_bytes().unwrap() > 0);

        let cold = score(&mut Ssimulacra2, &ref_f, &dist_f, EvalOpts::new())
            .unwrap()
            .primary_score()
            .unwrap()
            .value;
        let ident = score(&mut Ssimulacra2, &ref_f, &ref_f, EvalOpts::new())
            .unwrap()
            .primary_score()
            .unwrap()
            .value;
        assert_eq!(ident, 100.0, "{name}: identical HDR pair must score 100.0");
        let mut warm = prepare_reference(&Ssimulacra2, &ref_f, EvalOpts::new()).unwrap();
        let warm_eval = warm
            .score(&dist_f, EvalOpts::new().with_map(MAP_KEY))
            .unwrap();
        let warm_score = warm_eval.primary_score().unwrap().value;
        assert!(warm_eval.map(MAP_KEY).is_some());
        assert_eq!(cold.to_bits(), warm_score.to_bits());
        let diff = (warm_score - direct).abs();
        eprintln!("{name}: zenpsy={warm_score:.6} direct={direct:.6} diff={diff:.6}");
        assert!(
            diff < 0.05,
            "{name}: zenpsy={warm_score} vs direct={direct} (diff={diff})"
        );

        // Steady-state warm lending on native HDR must allocate 0 bytes.
        warm.with_evaluation(&dist_f, EvalOpts::new(), &mut |_| Ok(()))
            .unwrap();
        let usage = allocation_counter::measure(|| {
            warm.with_evaluation(&dist_f, EvalOpts::new(), &mut |e| {
                assert_eq!(
                    e.primary_score().unwrap().value.to_bits(),
                    warm_score.to_bits()
                );
                Ok(())
            })
            .unwrap();
        });
        assert_eq!(
            usage.count_total, 0,
            "{name}: steady-state HDR warm evaluation allocated {} times",
            usage.count_total
        );
    }

    // Anchored linear Display P3 F32 is accepted natively (smooth HDR texture
    // matches compute_ssimulacra2 within FIR-vs-IIR tolerance and allocates 0
    // bytes on warm steady-state lending); non-finite fails InvalidInput.
    let lin_p3_cs = ColorSpace::rgb(
        Primaries::DisplayP3,
        Transfer::Linear,
        SignalRange::Full,
        AlphaMode::None,
        Some(DiffuseWhite::BT2408),
    );
    let lin_p3_fmt = PixelFormat::new(SampleLayout::RGBF32, lin_p3_cs).unwrap();
    let mk_f32 = |delta: f32| -> Vec<u8> {
        let mut out = Vec::with_capacity(n * 4);
        for y in 0..h as i32 {
            for x in 0..w as i32 {
                let base = [
                    0.08 + (x as f32) * 0.004 + (y as f32) * 0.003 + ((x * y) % 100) as f32 * 0.002,
                    0.06 + (x as f32) * 0.003
                        + (y as f32) * 0.005
                        + (((x + 3) * (y + 5)) % 90) as f32 * 0.002,
                    0.05 + (x as f32) * 0.002
                        + (y as f32) * 0.006
                        + (((x * 2) ^ (y * 3)) % 80) as f32 * 0.002,
                ];
                let wave = ((((x / 4) * 3 + (y / 4) * 5) % 5) - 2) as f32;
                for (c, &b) in base.iter().enumerate() {
                    let v = (b + delta * (wave + (c as f32 - 1.0)) * 0.5).max(0.0);
                    out.extend_from_slice(&v.to_ne_bytes());
                }
            }
        }
        out
    };
    let r_lin = PixelBuf::from_bytes(mk_f32(0.0), w, h, lin_p3_fmt.clone()).unwrap();
    let d_lin = PixelBuf::from_bytes(mk_f32(0.04), w, h, lin_p3_fmt.clone()).unwrap();
    let direct_lin = compute_ssimulacra2(&r_lin.as_view(), &d_lin.as_view()).unwrap();
    let r_lin_f = FrameView::from(r_lin.as_view());
    let d_lin_f = FrameView::from(d_lin.as_view());
    let mut warm_lin = prepare_reference(&Ssimulacra2, &r_lin_f, EvalOpts::new()).unwrap();
    let zenpsy_lin = warm_lin
        .score(&d_lin_f, EvalOpts::new())
        .unwrap()
        .primary_score()
        .unwrap()
        .value;
    eprintln!(
        "anchored_lin_p3: zenpsy={zenpsy_lin:.6} direct={direct_lin:.6} diff={:.6}",
        (zenpsy_lin - direct_lin).abs()
    );
    assert!(
        (zenpsy_lin - direct_lin).abs() < 0.05,
        "anchored_lin_p3: zenpsy={zenpsy_lin} vs direct={direct_lin}"
    );
    warm_lin
        .with_evaluation(&d_lin_f, EvalOpts::new(), &mut |_| Ok(()))
        .unwrap();
    let usage_lin = allocation_counter::measure(|| {
        warm_lin
            .with_evaluation(&d_lin_f, EvalOpts::new(), &mut |e| {
                assert_eq!(
                    e.primary_score().unwrap().value.to_bits(),
                    zenpsy_lin.to_bits()
                );
                Ok(())
            })
            .unwrap();
    });
    assert_eq!(
        usage_lin.count_total, 0,
        "anchored_lin_p3 steady-state warm evaluation allocated {} times",
        usage_lin.count_total
    );

    // Grayscale 16-bit PQ is also accepted natively and matches compute_ssimulacra2.
    let gray_pq_cs = ColorSpace::gray(Transfer::Pq, SignalRange::Full, AlphaMode::None, None);
    let gray_pq_fmt = PixelFormat::new(SampleLayout::GRAY16, gray_pq_cs).unwrap();
    let mk_gray16 = |delta: i32| -> Vec<u8> {
        let mut out = Vec::with_capacity((w * h * 2) as usize);
        for y in 0..h as i32 {
            for x in 0..w as i32 {
                let b = 18_000 + x * 60 + y * 50 + ((x * y) % 1_200);
                let wave = (((x / 4) * 3 + (y / 4) * 5) % 5) - 2;
                let v = (b + delta * wave / 2).clamp(0, 65_535) as u16;
                out.extend_from_slice(&v.to_ne_bytes());
            }
        }
        out
    };
    let r_gray = PixelBuf::from_bytes(mk_gray16(0), w, h, gray_pq_fmt.clone()).unwrap();
    let d_gray = PixelBuf::from_bytes(mk_gray16(420), w, h, gray_pq_fmt).unwrap();
    let direct_gray = compute_ssimulacra2(&r_gray.as_view(), &d_gray.as_view()).unwrap();
    let zenpsy_gray = score(
        &mut Ssimulacra2,
        &FrameView::from(r_gray.as_view()),
        &FrameView::from(d_gray.as_view()),
        EvalOpts::new(),
    )
    .unwrap()
    .primary_score()
    .unwrap()
    .value;
    eprintln!(
        "gray16_pq: zenpsy={zenpsy_gray:.6} direct={direct_gray:.6} diff={:.6}",
        (zenpsy_gray - direct_gray).abs()
    );
    assert!(
        (zenpsy_gray - direct_gray).abs() < 0.05,
        "gray16_pq: zenpsy={zenpsy_gray} vs direct={direct_gray}"
    );

    let mut bad_bytes = mk_f32(0.0);
    bad_bytes[..4].copy_from_slice(&f32::NAN.to_ne_bytes());
    let bad_lin = PixelBuf::from_bytes(bad_bytes, w, h, lin_p3_fmt).unwrap();
    assert_eq!(
        score(
            &mut Ssimulacra2,
            &FrameView::from(r_lin.as_view()),
            &FrameView::from(bad_lin.as_view()),
            EvalOpts::new(),
        )
        .err()
        .unwrap()
        .error()
        .kind(),
        ErrorKind::InvalidInput
    );

    // SDR Display P3 / BT.2020 sRGB route natively via exact sRGB EOTF + gamut
    // conversion to linear BT.709 with parity against Linear P3/BT.2020 and
    // zero steady-state allocations, while diffuse_white on sRGB, unknown
    // primaries, Bt709/Gamma22 transfer, narrow range, and alpha-bearing HDR
    // remain refused.
    for primaries in [Primaries::DisplayP3, Primaries::Bt2020] {
        let srgb_u8_fmt = PixelFormat::new(
            SampleLayout::RGB8,
            ColorSpace::rgb(
                primaries,
                Transfer::Srgb,
                SignalRange::Full,
                AlphaMode::None,
                None,
            ),
        )
        .unwrap();
        let srgb_u16_fmt = PixelFormat::new(
            SampleLayout::RGB16,
            ColorSpace::rgb(
                primaries,
                Transfer::Srgb,
                SignalRange::Full,
                AlphaMode::None,
                None,
            ),
        )
        .unwrap();
        let srgb_f32_fmt = PixelFormat::new(
            SampleLayout::RGBF32,
            ColorSpace::rgb(
                primaries,
                Transfer::Srgb,
                SignalRange::Full,
                AlphaMode::None,
                None,
            ),
        )
        .unwrap();
        let lin_fmt = PixelFormat::new(
            SampleLayout::RGBF32,
            ColorSpace::rgb(
                primaries,
                Transfer::Linear,
                SignalRange::Full,
                AlphaMode::None,
                None,
            ),
        )
        .unwrap();
        let u8_r: Vec<[u8; 3]> = (0..(w * h) as usize)
            .map(|i| {
                [
                    ((i * 19 + 7) % 256) as u8,
                    ((i * 37 + 13) % 256) as u8,
                    ((i * 53 + 29) % 256) as u8,
                ]
            })
            .collect();
        let u8_c: Vec<[u8; 3]> = u8_r
            .iter()
            .map(|p| [p[0].saturating_add(4), p[1].saturating_sub(3), p[2]])
            .collect();
        let u16_r: Vec<[u16; 3]> = u8_r.iter().map(|p| p.map(|v| u16::from(v) * 257)).collect();
        let u16_c: Vec<[u16; 3]> = u8_c.iter().map(|p| p.map(|v| u16::from(v) * 257)).collect();
        let sf32_r: Vec<[f32; 3]> = u8_r
            .iter()
            .map(|p| p.map(|v| f32::from(v) * (1.0 / 255.0)))
            .collect();
        let sf32_c: Vec<[f32; 3]> = u8_c
            .iter()
            .map(|p| p.map(|v| f32::from(v) * (1.0 / 255.0)))
            .collect();
        let lin_r: Vec<[f32; 3]> = sf32_r
            .iter()
            .map(|p| p.map(linear_srgb::default::srgb_to_linear))
            .collect();
        let lin_c: Vec<[f32; 3]> = sf32_c
            .iter()
            .map(|p| p.map(linear_srgb::default::srgb_to_linear))
            .collect();
        let lin16_r: Vec<[f32; 3]> = u16_r
            .iter()
            .map(|p| {
                p.map(|v| linear_srgb::default::srgb_to_linear(f32::from(v) * (1.0 / 65535.0)))
            })
            .collect();
        let lin16_c: Vec<[f32; 3]> = u16_c
            .iter()
            .map(|p| {
                p.map(|v| linear_srgb::default::srgb_to_linear(f32::from(v) * (1.0 / 65535.0)))
            })
            .collect();
        fn pv<'a>(
            bytes: &'a [u8],
            w: u32,
            h: u32,
            bpp: usize,
            fmt: &'a PixelFormat,
        ) -> FrameView<'a> {
            FrameView::from(
                zenpsy_api::zenpixels::PixelView::new(bytes, w, h, w as usize * bpp, fmt).unwrap(),
            )
        }
        let oracle = score(
            &mut Ssimulacra2,
            &pv(bytemuck::cast_slice(&lin_r), w, h, 12, &lin_fmt),
            &pv(bytemuck::cast_slice(&lin_c), w, h, 12, &lin_fmt),
            EvalOpts::new(),
        )
        .unwrap()
        .scores()
        .next()
        .unwrap()
        .value;
        let oracle16 = score(
            &mut Ssimulacra2,
            &pv(bytemuck::cast_slice(&lin16_r), w, h, 12, &lin_fmt),
            &pv(bytemuck::cast_slice(&lin16_c), w, h, 12, &lin_fmt),
            EvalOpts::new(),
        )
        .unwrap()
        .scores()
        .next()
        .unwrap()
        .value;
        for (name, r_bytes, c_bytes, bpp, fmt, expected) in [
            (
                "RGB8",
                bytemuck::cast_slice::<_, u8>(&u8_r),
                bytemuck::cast_slice::<_, u8>(&u8_c),
                3,
                &srgb_u8_fmt,
                oracle,
            ),
            (
                "RGB16",
                bytemuck::cast_slice::<_, u8>(&u16_r),
                bytemuck::cast_slice::<_, u8>(&u16_c),
                6,
                &srgb_u16_fmt,
                oracle16,
            ),
            (
                "RGBF32",
                bytemuck::cast_slice::<_, u8>(&sf32_r),
                bytemuck::cast_slice::<_, u8>(&sf32_c),
                12,
                &srgb_f32_fmt,
                oracle,
            ),
        ] {
            let rf = pv(r_bytes, w, h, bpp, fmt);
            let cf = pv(c_bytes, w, h, bpp, fmt);
            let mut warm = prepare_reference(&Ssimulacra2, &rf, EvalOpts::new()).unwrap();
            warm.with_evaluation(&cf, EvalOpts::new(), &mut |_| Ok(()))
                .unwrap();
            let info = allocation_counter::measure(|| {
                warm.with_evaluation(&cf, EvalOpts::new(), &mut |ev| {
                    let s = ev.primary_score().unwrap().value;
                    assert!(
                        (s - expected).abs() < 1e-4,
                        "{primaries:?} {name}: {s} != {expected}"
                    );
                    Ok(())
                })
                .unwrap();
            });
            assert_eq!(
                info.count_total, 0,
                "{primaries:?} {name} allocated {info:?}"
            );
        }
    }

    let sdr_p3_dw = PixelFormat::new(
        SampleLayout::RGB8,
        ColorSpace::rgb(
            Primaries::DisplayP3,
            Transfer::Srgb,
            SignalRange::Full,
            AlphaMode::None,
            DiffuseWhite::new(203.0),
        ),
    )
    .unwrap();
    let sdr_p3_dw_buf = PixelBuf::new(w, h, sdr_p3_dw).unwrap();
    assert_eq!(
        score(
            &mut Ssimulacra2,
            &FrameView::from(sdr_p3_dw_buf.as_view()),
            &FrameView::from(sdr_p3_dw_buf.as_view()),
            EvalOpts::new(),
        )
        .err()
        .unwrap()
        .error()
        .kind(),
        ErrorKind::UnsupportedInput
    );

    let sdr_unknown = PixelFormat::new(
        SampleLayout::RGB8,
        ColorSpace::rgb(
            Primaries::Unknown,
            Transfer::Srgb,
            SignalRange::Full,
            AlphaMode::None,
            None,
        ),
    )
    .unwrap();
    let sdr_unknown_buf = PixelBuf::new(w, h, sdr_unknown).unwrap();
    assert_eq!(
        score(
            &mut Ssimulacra2,
            &FrameView::from(sdr_unknown_buf.as_view()),
            &FrameView::from(sdr_unknown_buf.as_view()),
            EvalOpts::new(),
        )
        .err()
        .unwrap()
        .error()
        .kind(),
        ErrorKind::UnsupportedInput
    );

    let sdr_p3_narrow = PixelFormat::new(
        SampleLayout::RGB8,
        ColorSpace::rgb(
            Primaries::DisplayP3,
            Transfer::Srgb,
            SignalRange::Narrow,
            AlphaMode::None,
            None,
        ),
    )
    .unwrap();
    let sdr_p3_narrow_buf = PixelBuf::new(w, h, sdr_p3_narrow).unwrap();
    assert_eq!(
        score(
            &mut Ssimulacra2,
            &FrameView::from(sdr_p3_narrow_buf.as_view()),
            &FrameView::from(sdr_p3_narrow_buf.as_view()),
            EvalOpts::new(),
        )
        .err()
        .unwrap()
        .error()
        .kind(),
        ErrorKind::UnsupportedInput
    );

    // SDR Display P3 / BT.2020 (both sRGB and unanchored Linear) must still
    // fail closed when carrying HDR static metadata in both plan and score.
    for (primaries, layout, transfer) in [
        (Primaries::DisplayP3, SampleLayout::RGB8, Transfer::Srgb),
        (Primaries::Bt2020, SampleLayout::RGB16, Transfer::Srgb),
        (Primaries::DisplayP3, SampleLayout::RGBF32, Transfer::Linear),
        (Primaries::Bt2020, SampleLayout::RGBF32, Transfer::Linear),
    ] {
        let fmt = PixelFormat::new(
            layout,
            ColorSpace::rgb(
                primaries,
                transfer,
                SignalRange::Full,
                AlphaMode::None,
                None,
            ),
        )
        .unwrap();
        let buf = PixelBuf::new(w, h, fmt).unwrap().with_hdr(hdr_meta.clone());
        let fv = FrameView::from(buf.as_view());
        assert_eq!(
            plan_score(
                &Ssimulacra2,
                &ResourceQuery::new(FrameSpec::from_frame(&fv))
            )
            .err()
            .unwrap()
            .error()
            .kind(),
            ErrorKind::UnsupportedInput,
            "SDR {primaries:?} {transfer:?} with HDR metadata must fail plan"
        );
        assert_eq!(
            score(&mut Ssimulacra2, &fv, &fv, EvalOpts::new())
                .err()
                .unwrap()
                .error()
                .kind(),
            ErrorKind::UnsupportedInput,
            "SDR {primaries:?} {transfer:?} with HDR metadata must fail score"
        );
    }

    let hdr_alpha = PixelFormat::new(
        SampleLayout::RGBA16,
        ColorSpace::rgb(
            Primaries::Bt2020,
            Transfer::Pq,
            SignalRange::Full,
            AlphaMode::Straight,
            None,
        ),
    )
    .unwrap();
    let hdr_alpha_buf = PixelBuf::new(w, h, hdr_alpha).unwrap();
    assert_eq!(
        score(
            &mut Ssimulacra2,
            &FrameView::from(hdr_alpha_buf.as_view()),
            &FrameView::from(hdr_alpha_buf.as_view()),
            EvalOpts::new(),
        )
        .err()
        .unwrap()
        .error()
        .kind(),
        ErrorKind::UnsupportedInput
    );

    // Opaque 4-channel HDR (RGBA16 Display P3 PQ with AlphaMode::Opaque) and
    // native SDR zenpixels layouts (RGB16_SRGB, GRAY8_SRGB, BGRA8 Opaque) are
    // admitted consistently via the shared zenpixels format validator.
    let rgba16_p3_pq = PixelFormat::new(
        SampleLayout::RGBA16,
        ColorSpace::rgb(
            Primaries::DisplayP3,
            Transfer::Pq,
            SignalRange::Full,
            AlphaMode::Opaque,
            None,
        ),
    )
    .unwrap();
    let expand_rgba16 = |rgb16_bytes: &[u8]| -> Vec<u8> {
        let mut out = Vec::with_capacity((w * h * 8) as usize);
        for px in rgb16_bytes.as_chunks::<6>().0 {
            out.extend_from_slice(px);
            out.extend_from_slice(&65_535u16.to_ne_bytes());
        }
        out
    };
    let r_rgba16 = PixelBuf::from_bytes(expand_rgba16(&mk_u16(0)), w, h, rgba16_p3_pq.clone())
        .unwrap()
        .with_hdr(hdr_meta.clone());
    let d_rgba16 = PixelBuf::from_bytes(expand_rgba16(&mk_u16(420)), w, h, rgba16_p3_pq)
        .unwrap()
        .with_hdr(hdr_meta);
    let direct_rgba16 = compute_ssimulacra2(&r_rgba16.as_view(), &d_rgba16.as_view()).unwrap();
    let zenpsy_rgba16 = score(
        &mut Ssimulacra2,
        &FrameView::from(r_rgba16.as_view()),
        &FrameView::from(d_rgba16.as_view()),
        EvalOpts::new(),
    )
    .unwrap()
    .primary_score()
    .unwrap()
    .value;
    assert!(
        (zenpsy_rgba16 - direct_rgba16).abs() < 0.05,
        "rgba16_p3_pq_opaque: zenpsy={zenpsy_rgba16} vs direct={direct_rgba16}"
    );

    let bgra8_opaque = PixelFormat::new(
        SampleLayout::BGRA8,
        ColorSpace::rgb(
            Primaries::Bt709,
            Transfer::Srgb,
            SignalRange::Full,
            AlphaMode::Opaque,
            None,
        ),
    )
    .unwrap();
    let mk_bgra8 = |delta: i32| -> Vec<u8> {
        let mut out = Vec::with_capacity((w * h * 4) as usize);
        for y in 0..h as i32 {
            for x in 0..w as i32 {
                let wave = (((x / 4) * 3 + (y / 4) * 5) % 5) - 2;
                let r = (70 + x / 2 + delta * wave).clamp(0, 255) as u8;
                let g = (80 + y / 2 + delta * wave).clamp(0, 255) as u8;
                let b = (90 + (x + y) / 4 + delta * wave).clamp(0, 255) as u8;
                out.extend_from_slice(&[b, g, r, 255]);
            }
        }
        out
    };
    let r_bgra = PixelBuf::from_bytes(mk_bgra8(0), w, h, bgra8_opaque.clone()).unwrap();
    let d_bgra = PixelBuf::from_bytes(mk_bgra8(4), w, h, bgra8_opaque).unwrap();
    let direct_bgra = compute_ssimulacra2(&r_bgra.as_view(), &d_bgra.as_view()).unwrap();
    let zenpsy_bgra = score(
        &mut Ssimulacra2,
        &FrameView::from(r_bgra.as_view()),
        &FrameView::from(d_bgra.as_view()),
        EvalOpts::new(),
    )
    .unwrap()
    .primary_score()
    .unwrap()
    .value;
    assert!(
        (zenpsy_bgra - direct_bgra).abs() < 0.05,
        "bgra8_srgb_opaque: zenpsy={zenpsy_bgra} vs direct={direct_bgra}"
    );
}

#[test]
fn fast_ssim2_reset_candidate_reuses_buffers_and_is_atomic_on_cancel() {
    use enough::{Stop, StopReason};
    use std::sync::Arc;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use zenpsy_api::how_far::StopOnly;
    use zenpsy_api::{ErrorKind, PreparePatchSession, PrepareReference, StagedPatchSession};

    struct StopAfter {
        limit: usize,
        calls: Arc<AtomicUsize>,
    }

    impl Stop for StopAfter {
        fn check(&self) -> Result<(), StopReason> {
            let n = self.calls.fetch_add(1, Ordering::Relaxed) + 1;
            if n >= self.limit {
                Err(StopReason::Cancelled)
            } else {
                Ok(())
            }
        }

        fn may_stop(&self) -> bool {
            true
        }
    }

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
    let b0_buf = mk(2);
    let b1_buf = mk(3);
    let p_buf = mk(4);
    let ref_v = mk_frame(&r_buf, w, h);
    let b0_v = mk_frame(&b0_buf, w, h);
    let b1_v = mk_frame(&b1_buf, w, h);
    let p_v = mk_frame(&p_buf, w, h);

    let prepared = Ssimulacra2.warm_reference(&ref_v, EvalOpts::new()).unwrap();
    let mut sess = prepared.warm_patch_session(&b0_v, EvalOpts::new()).unwrap();

    // Non-cancellable reset_candidate reuses IncrementalState + compare_scratch buffers:
    // warm up once, then verify peak transient bytes stay tiny (only the owned Assessment).
    let expected_b1 = sess.reset_candidate(&b1_v, EvalOpts::new()).unwrap();
    let expected_b1_score = expected_b1.primary_score().unwrap().value;
    let info = allocation_counter::measure(|| {
        let out = sess.reset_candidate(&b0_v, EvalOpts::new()).unwrap();
        assert!(out.primary_score().unwrap().value.is_finite());
    });
    assert!(
        info.bytes_max < 4096,
        "in-place reset_candidate allocated {} peak bytes (expected only small Assessment)",
        info.bytes_max
    );

    // Verify out-of-bounds region is rejected cleanly without touching staged state.
    let rect = PixelRect::new(16, 16, 16, 16);
    let patch_v = p_v.crop(rect).unwrap();
    let mut staged_score = 0.0;
    sess.stage_patch(rect, &patch_v, EvalOpts::new(), &mut |e| {
        staged_score = e.primary_score().unwrap().value;
        Ok(StageDecision::KeepAsBest)
    })
    .unwrap();
    assert!(sess.has_staged());

    let oob = PixelRect::new(w, 0, 16, 16);
    assert_eq!(
        sess.probe_patch(oob, &patch_v, EvalOpts::new())
            .err()
            .unwrap()
            .error()
            .kind(),
        ErrorKind::DimensionMismatch
    );
    assert_eq!(
        sess.try_patch(oob, &patch_v, EvalOpts::new(), &mut |_| {
            Ok(PatchDecision::Commit)
        })
        .err()
        .unwrap()
        .error()
        .kind(),
        ErrorKind::DimensionMismatch
    );
    assert_eq!(
        sess.stage_patch(oob, &patch_v, EvalOpts::new(), &mut |_| {
            Ok(StageDecision::KeepAsBest)
        })
        .err()
        .unwrap()
        .error()
        .kind(),
        ErrorKind::DimensionMismatch
    );
    assert!(sess.has_staged());

    let mut committed_score = 0.0;
    sess.with_current(&mut |e| {
        committed_score = e.primary_score().unwrap().value;
        Ok(())
    })
    .unwrap();

    // Count total stop checkpoints during a cancellable reset_candidate (with and without map),
    // then cancel at every single checkpoint and verify committed + staged state stay intact.
    for want_map in [false, true] {
        let probe_calls = Arc::new(AtomicUsize::new(0));
        let probe_stop = StopAfter {
            limit: usize::MAX,
            calls: Arc::clone(&probe_calls),
        };
        let mut probe_sess = prepared.warm_patch_session(&b0_v, EvalOpts::new()).unwrap();
        let probe_pulse = StopOnly::new(probe_stop);
        let probe_opts = if want_map {
            EvalOpts::new().with_map(MAP_KEY).with_pulse(&probe_pulse)
        } else {
            EvalOpts::new().with_pulse(&probe_pulse)
        };
        let ok = probe_sess.reset_candidate(&b1_v, probe_opts).unwrap();
        assert_eq!(
            ok.primary_score().unwrap().value.to_bits(),
            expected_b1_score.to_bits()
        );
        let total_checks = probe_calls.load(Ordering::Relaxed);
        assert!(total_checks >= 3, "expected multiple stop checkpoints");

        for limit in 1..=total_checks {
            let calls = Arc::new(AtomicUsize::new(0));
            let stop = StopAfter { limit, calls };
            let pulse = StopOnly::new(stop);
            let opts = if want_map {
                EvalOpts::new().with_map(MAP_KEY).with_pulse(&pulse)
            } else {
                EvalOpts::new().with_pulse(&pulse)
            };
            let err = sess
                .reset_candidate(&b1_v, opts)
                .err()
                .expect("expected cancellation");
            assert_eq!(
                err.error().kind(),
                ErrorKind::Stopped(StopReason::Cancelled)
            );
            sess.with_current(&mut |e| {
                assert_eq!(
                    e.primary_score().unwrap().value.to_bits(),
                    committed_score.to_bits()
                );
                Ok(())
            })
            .unwrap();
            assert!(
                sess.has_staged(),
                "cancelled reset_candidate (want_map={want_map}, limit={limit}) cleared staged state"
            );
        }
    }

    // Committing the still-intact staged candidate produces the exact staged score.
    sess.commit_staged().unwrap();
    assert!(!sess.has_staged());
    sess.with_current(&mut |e| {
        assert_eq!(
            e.primary_score().unwrap().value.to_bits(),
            staged_score.to_bits()
        );
        Ok(())
    })
    .unwrap();
}

#[test]
fn fast_ssim2_evaluate_shared_matches_exclusive_across_threads() {
    use zenpsy_api::WarmReference;

    let (w, h) = (64u32, 64u32);
    let n = (w * h) as usize;
    let mk = |seed: usize| -> [Vec<f32>; 3] {
        core::array::from_fn(|c| {
            (0..n)
                .map(|i| 0.1 + (((i * 29 + c * 61 + seed * 17) % 247) as f32) / 290.0)
                .collect()
        })
    };
    let r_buf = mk(1);
    let cands: Vec<[Vec<f32>; 3]> = (2..6).map(mk).collect();
    let ref_v = mk_frame(&r_buf, w, h);

    let mut prepared = prepare_reference(&Ssimulacra2, &ref_v, EvalOpts::new()).unwrap();
    let expected: Vec<(u64, Vec<u32>)> = cands
        .iter()
        .map(|cb| {
            let cv = mk_frame(cb, w, h);
            let out = prepared
                .evaluate(&cv, EvalOpts::new().with_map(MAP_KEY))
                .unwrap();
            let s = out.primary_score().unwrap().value.to_bits();
            let mv = out.map(MAP_KEY).unwrap();
            let map: Vec<u32> = (0..h)
                .flat_map(|y| mv.f32_row(y).unwrap().iter().copied())
                .map(f32::to_bits)
                .collect();
            (s, map)
        })
        .collect();

    let tile = PixelRect::new(16, 16, 16, 16);
    let mut reg = prepared.prepare_region(tile, EvalOpts::new()).unwrap();
    let expected_reg: Vec<u64> = cands
        .iter()
        .map(|cb| {
            let cv = mk_frame(cb, w, h);
            let crop = cv.crop(tile).unwrap();
            reg.evaluate(&crop, EvalOpts::new())
                .unwrap()
                .primary_score()
                .unwrap()
                .value
                .to_bits()
        })
        .collect();

    std::thread::scope(|scope| {
        let p_ref = &prepared;
        let r_ref = &reg;
        for (idx, cb) in cands.iter().enumerate() {
            let (exp_s, exp_m) = &expected[idx];
            let exp_rs = expected_reg[idx];
            scope.spawn(move || {
                let cv = mk_frame(cb, w, h);
                let out = p_ref
                    .evaluate_shared(&cv, EvalOpts::new().with_map(MAP_KEY))
                    .unwrap();
                assert_eq!(out.primary_score().unwrap().value.to_bits(), *exp_s);
                let mv = out.map(MAP_KEY).unwrap();
                let got_m: Vec<u32> = (0..h)
                    .flat_map(|y| mv.f32_row(y).unwrap().iter().copied())
                    .map(f32::to_bits)
                    .collect();
                assert_eq!(got_m, *exp_m);

                let crop = cv.crop(tile).unwrap();
                let rout = r_ref.evaluate_shared(&crop, EvalOpts::new()).unwrap();
                assert_eq!(rout.primary_score().unwrap().value.to_bits(), exp_rs);
            });
        }
    });
}

#[test]
fn fast_ssim2_small_tiles_on_large_frames_staging_plan_and_odd_width_identity() {
    use enough::{Stop, StopReason};
    use std::sync::Arc;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use zenpsy_api::how_far::StopOnly;
    use zenpsy_api::{
        ErrorKind, FrameSpec, OutputDelivery, PreparePatchSession, PrepareReference, ResourceQuery,
        StagedPatchSession,
    };

    // B1 regression: 8x8 on 64x64 and 16x16 on 128x128 / 256x256 must remain accepted
    // by checked prepare_region while genuinely misaligned origins fail InvalidInput.
    for &(fw, fh, tw, th, tx, ty) in &[
        (64u32, 64u32, 8u32, 8u32, 8u32, 16u32),
        (128, 128, 16, 16, 16, 48),
        (256, 256, 16, 16, 16, 32),
    ] {
        let n = (fw * fh) as usize;
        let r_buf: [Vec<f32>; 3] = core::array::from_fn(|c| {
            (0..n)
                .map(|i| 0.1 + (((i * 37 + c * 73) % 251) as f32) / 300.0)
                .collect()
        });
        let d_buf: [Vec<f32>; 3] = core::array::from_fn(|c| {
            (0..n)
                .map(|i| 0.1 + (((i * 41 + c * 59) % 251) as f32) / 300.0)
                .collect()
        });
        let rv = mk_frame(&r_buf, fw, fh);
        let dv = mk_frame(&d_buf, fw, fh);
        let prep = prepare_reference(&Ssimulacra2, &rv, EvalOpts::new()).unwrap();
        assert_eq!(prep.region_alignment_pixels(), None);
        let tile = PixelRect::new(tx, ty, tw, th);
        let mut reg = prep.prepare_region(tile, EvalOpts::new()).unwrap();
        let crop = dv.crop(tile).unwrap();
        let s = reg
            .score(&crop, EvalOpts::new())
            .unwrap()
            .primary_score()
            .unwrap()
            .value;
        assert!(s.is_finite());
        let bad = prep.prepare_region(PixelRect::new(1, 0, tw, th), EvalOpts::new());
        assert_eq!(bad.err().unwrap().error().kind(), ErrorKind::InvalidInput);
    }

    // S1 regression: staging memory on odd-sized rects (including 60x124 in 512x512)
    // must stay within plan_patch's upper bound even on first allocation.
    {
        let (w, h) = (512u32, 512u32);
        let n = (w * h) as usize;
        let r_buf: [Vec<f32>; 3] = core::array::from_fn(|c| {
            (0..n)
                .map(|i| 0.1 + (((i * 23 + c * 47) % 241) as f32) / 300.0)
                .collect()
        });
        let d_buf: [Vec<f32>; 3] = core::array::from_fn(|c| {
            (0..n)
                .map(|i| 0.1 + (((i * 31 + c * 53) % 241) as f32) / 300.0)
                .collect()
        });
        let rv = mk_frame(&r_buf, w, h);
        let dv = mk_frame(&d_buf, w, h);
        let prep = prepare_reference(&Ssimulacra2, &rv, EvalOpts::new()).unwrap();

        for rect in [
            PixelRect::new(13, 17, 60, 124),
            PixelRect::new(0, 0, 64, 64),
            PixelRect::new(101, 77, 137, 89),
        ] {
            let mut sess = prep.prepare_patch_session(&dv, EvalOpts::new()).unwrap();
            let patch = rv.crop(rect).unwrap();
            let q = ResourceQuery::new(FrameSpec::from_frame(&rv))
                .with_candidate(FrameSpec::from_frame(&patch))
                .with_delivery(OutputDelivery::Lending);
            let plan = sess.plan_patch(rect, &q).unwrap();
            let bound = plan.eval_scratch().host().upper_bound_bytes().unwrap();
            let usage = allocation_counter::measure(|| {
                sess.stage_patch(rect, &patch, EvalOpts::new(), &mut |_| {
                    Ok(StageDecision::KeepAsBest)
                })
                .unwrap();
                sess.commit_staged().unwrap();
            });
            assert!(
                usage.bytes_max as u64 <= bound,
                "rect {rect:?}: peak {} > plan_patch upper bound {bound}",
                usage.bytes_max
            );
        }

        // S5 regression: first non-cancellable reset_candidate allocates zero full-frame scratch.
        let mut sess = prep.prepare_patch_session(&dv, EvalOpts::new()).unwrap();
        let usage = allocation_counter::measure(|| {
            let out = sess.reset_candidate(&rv, EvalOpts::new()).unwrap();
            assert_eq!(out.primary_score().unwrap().value, 100.0);
        });
        assert!(
            usage.bytes_max < 64 * 1024,
            "first non-cancellable reset_candidate at 512x512 allocated {} peak bytes (expected < 64 KiB)",
            usage.bytes_max
        );
    }

    // S4 regression: odd / non-multiple-of-8 widths must score exact 100.0 on full-frame
    // reference patches across probe_patch, try_patch, stage_patch, apply_patch, and reset.
    for (w, h) in [(33u32, 150u32), (137, 113), (130, 128)] {
        let n = (w * h) as usize;
        let r_buf: [Vec<f32>; 3] = core::array::from_fn(|c| {
            (0..n)
                .map(|i| 0.1 + (((i * 29 + c * 61) % 247) as f32) / 300.0)
                .collect()
        });
        let d_buf: [Vec<f32>; 3] = core::array::from_fn(|c| {
            r_buf[c]
                .iter()
                .enumerate()
                .map(|(i, &v)| (v + if i % 2 == 0 { 0.08 } else { -0.06 }).clamp(0.0, 1.0))
                .collect()
        });
        let rv = mk_frame(&r_buf, w, h);
        let dv = mk_frame(&d_buf, w, h);
        let full = PixelRect::new(0, 0, w, h);
        let prep = prepare_reference(&Ssimulacra2, &rv, EvalOpts::new()).unwrap();
        let mut sess = prep.prepare_patch_session(&dv, EvalOpts::new()).unwrap();

        let probe_s = sess
            .probe_patch(full, &rv, EvalOpts::new())
            .unwrap()
            .primary_score()
            .unwrap()
            .value;
        let mut try_s = 0.0;
        sess.try_patch(full, &rv, EvalOpts::new(), &mut |e| {
            try_s = e.primary_score().unwrap().value;
            Ok(PatchDecision::Rollback)
        })
        .unwrap();
        let mut stage_s = 0.0;
        sess.stage_patch(full, &rv, EvalOpts::new(), &mut |e| {
            stage_s = e.primary_score().unwrap().value;
            Ok(StageDecision::KeepAsBest)
        })
        .unwrap();
        let apply_s = sess
            .apply_patch(full, &rv, EvalOpts::new())
            .unwrap()
            .primary_score()
            .unwrap()
            .value;
        let reset_s = sess
            .reset_candidate(&rv, EvalOpts::new())
            .unwrap()
            .primary_score()
            .unwrap()
            .value;
        assert_eq!(probe_s, 100.0, "{w}x{h} probe_patch");
        assert_eq!(try_s, 100.0, "{w}x{h} try_patch");
        assert_eq!(stage_s, 100.0, "{w}x{h} stage_patch");
        assert_eq!(apply_s, 100.0, "{w}x{h} apply_patch");
        assert_eq!(reset_s, 100.0, "{w}x{h} reset_candidate");
    }

    // S3 + unwind regression: try_patch / stage_patch poll stop during propagation,
    // roll back cleanly on cancel, and roll back cleanly if decide panics.
    {
        struct StopAfter {
            limit: usize,
            calls: Arc<AtomicUsize>,
        }
        impl Stop for StopAfter {
            fn check(&self) -> Result<(), StopReason> {
                if self.calls.fetch_add(1, Ordering::Relaxed) + 1 >= self.limit {
                    Err(StopReason::Cancelled)
                } else {
                    Ok(())
                }
            }
            fn may_stop(&self) -> bool {
                true
            }
        }

        let (w, h) = (128u32, 128u32);
        let n = (w * h) as usize;
        let r_buf: [Vec<f32>; 3] = core::array::from_fn(|c| {
            (0..n)
                .map(|i| 0.1 + (((i * 19 + c * 43) % 251) as f32) / 300.0)
                .collect()
        });
        let d_buf: [Vec<f32>; 3] = core::array::from_fn(|c| {
            (0..n)
                .map(|i| 0.1 + (((i * 31 + c * 67) % 251) as f32) / 300.0)
                .collect()
        });
        let rv = mk_frame(&r_buf, w, h);
        let dv = mk_frame(&d_buf, w, h);
        let full = PixelRect::new(0, 0, w, h);
        let small = PixelRect::new(16, 16, 16, 16);
        let small_p = rv.crop(small).unwrap();

        let raw_prep = Ssimulacra2.warm_reference(&rv, EvalOpts::new()).unwrap();
        let mut sess = raw_prep.warm_patch_session(&dv, EvalOpts::new()).unwrap();
        let mut staged_score = 0.0;
        sess.stage_patch(small, &small_p, EvalOpts::new(), &mut |e| {
            staged_score = e.primary_score().unwrap().value;
            Ok(StageDecision::KeepAsBest)
        })
        .unwrap();
        let mut base_score = 0.0;
        sess.with_current(&mut |e| {
            base_score = e.primary_score().unwrap().value;
            Ok(())
        })
        .unwrap();

        // Count checkpoints during full-frame try_patch, then cancel at mid-propagation.
        let calls = Arc::new(AtomicUsize::new(0));
        let probe_pulse = StopOnly::new(StopAfter {
            limit: usize::MAX,
            calls: Arc::clone(&calls),
        });
        sess.try_patch(
            full,
            &rv,
            EvalOpts::new().with_pulse(&probe_pulse),
            &mut |_| Ok(PatchDecision::Rollback),
        )
        .unwrap();
        let total = calls.load(Ordering::Relaxed);
        assert!(
            total >= 15,
            "expected fine-grained stop checks in propagate_from_scale0, got {total}"
        );

        let mid = total / 2;
        for is_stage in [false, true] {
            let pulse = StopOnly::new(StopAfter {
                limit: mid,
                calls: Arc::new(AtomicUsize::new(0)),
            });
            let err = if is_stage {
                sess.stage_patch(full, &rv, EvalOpts::new().with_pulse(&pulse), &mut |_| {
                    Ok(StageDecision::KeepAsBest)
                })
                .err()
                .unwrap()
            } else {
                sess.try_patch(full, &rv, EvalOpts::new().with_pulse(&pulse), &mut |_| {
                    Ok(PatchDecision::Commit)
                })
                .err()
                .unwrap()
            };
            assert_eq!(
                err.error().kind(),
                ErrorKind::Stopped(StopReason::Cancelled)
            );
            assert!(sess.has_staged());
            sess.with_current(&mut |e| {
                assert_eq!(
                    e.primary_score().unwrap().value.to_bits(),
                    base_score.to_bits()
                );
                Ok(())
            })
            .unwrap();
        }

        // Unwind safety: panicking inside decide rolls back cleanly.
        let panicked = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let _ = sess.try_patch(full, &rv, EvalOpts::new(), &mut |_| {
                panic!("simulated callback unwind");
            });
        }));
        assert!(panicked.is_err());
        assert!(sess.has_staged());
        sess.with_current(&mut |e| {
            assert_eq!(
                e.primary_score().unwrap().value.to_bits(),
                base_score.to_bits()
            );
            Ok(())
        })
        .unwrap();
        sess.commit_staged().unwrap();
        sess.with_current(&mut |e| {
            assert_eq!(
                e.primary_score().unwrap().value.to_bits(),
                staged_score.to_bits()
            );
            Ok(())
        })
        .unwrap();
    }
}
