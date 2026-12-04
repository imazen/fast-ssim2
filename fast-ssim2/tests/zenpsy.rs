#![cfg(feature = "zenpsy")]
use fast_ssim2::zenpsy::Ssimulacra2;
use zenpsy_api::{
    helpers::Assessment,
    zenpixels::{
        ColorSpace, Orientation, PixelRect, PixelView, PlanarView, PlaneFormat, PlaneRole,
        PlaneView, SampleStride, SampleType, formats,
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
fn owned_prepared_planar_cold_warm_maps_regions_and_release() {
    let (w, h) = (97, 73);
    let mut data = pixels(w, h);
    let candidate = pixels(w, h);
    let mut metric = Ssimulacra2;
    assert_eq!(metric.primary_map_key(), Some("diffmap"));
    let cold = score(
        &mut metric,
        &planar(&data, w, h),
        &planar(&candidate, w, h),
        EvalOpts::new(),
    )
    .unwrap();
    assert!(cold.maps().next().is_none());
    let mut warm = prepare_reference(&metric, &planar(&data, w, h), EvalOpts::new()).unwrap();
    assert!(warm.is_deterministic());
    for p in &mut data {
        p.fill(f32::INFINITY);
    }
    drop(data);
    let base = warm
        .score(&planar(&candidate, w, h), EvalOpts::new())
        .unwrap();
    assert_eq!(scalar(&base), scalar(&cold));
    let maps = warm
        .score(&planar(&candidate, w, h), EvalOpts::new().with_native_map())
        .unwrap();
    assert_eq!(scalar(&maps), scalar(&cold));
    let keys: Vec<_> = maps.maps().map(|m| m.spec.key().to_string()).collect();
    // Lagging gate: 97x73 -> 49x37 -> 25x19 -> 13x10 -> 7x5.
    assert_eq!(keys.len(), 1 + 5 * 9);
    for key in &keys {
        let selected = warm
            .score(&planar(&candidate, w, h), EvalOpts::new().with_map(key))
            .unwrap();
        assert_eq!(scalar(&selected), scalar(&cold));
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
    warm.release_scratch();
    assert_eq!(
        scalar(
            &warm
                .score(&planar(&candidate, w, h), EvalOpts::new())
                .unwrap()
        ),
        scalar(&cold)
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
    region.release_scratch();
    assert_eq!(
        scalar(
            &region
                .score(&planar(&crop, 65, 57), EvalOpts::new())
                .unwrap()
        ),
        scalar(&score)
    );
    assert_eq!(
        kind(warm.prepare_region(PixelRect::new(1, 0, 8, 8), EvalOpts::new())),
        ErrorKind::InvalidInput
    );
    assert_eq!(
        kind(warm.prepare_region(PixelRect::new(96, 72, 8, 8), EvalOpts::new())),
        ErrorKind::DimensionMismatch
    );
    assert_eq!(
        kind(warm.prepare_region(PixelRect::new(0, 0, 7, 8), EvalOpts::new())),
        ErrorKind::TooSmall
    );
}
#[test]
fn orientation_refusal_all_seven_packed_and_planar() {
    let bytes = vec![128; 16 * 16 * 3];
    let planes = pixels(16, 16);
    let metric = Ssimulacra2;
    let mut warm = metric
        .warm_reference(&packed(&bytes, 16, 16), EvalOpts::new())
        .unwrap();
    for orientation in Orientation::ALL.into_iter().filter(|o| !o.is_identity()) {
        let FrameView::Packed(p) = packed(&bytes, 16, 16) else {
            unreachable!()
        };
        let FrameView::Planar(q) = planar(&planes, 16, 16) else {
            unreachable!()
        };
        for frame in [
            FrameView::Packed(p.with_orientation(orientation)),
            FrameView::Planar(q.with_orientation(orientation)),
        ] {
            assert_eq!(
                kind(metric.warm_reference(&frame, EvalOpts::new())),
                ErrorKind::UnsupportedInput
            );
            assert_eq!(
                kind(warm.evaluate(&frame, EvalOpts::new())),
                ErrorKind::UnsupportedInput
            );
        }
    }
}
#[test]
fn packed_rgb8_parity_resource_stop_dimensions_and_minimum_map_keys() {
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
    assert_eq!(
        kind(warm.evaluate(&packed(&b, 16, 16), EvalOpts::new().with_max_pixels(255))),
        ErrorKind::Resource
    );
    let stop = zenpsy_api::how_far::StopOnly::new(almost_enough::Stopper::cancelled());
    assert!(matches!(
        kind(warm.evaluate(&packed(&b, 16, 16), EvalOpts::new().with_pulse(&stop))),
        ErrorKind::Stopped(_)
    ));
    let tiny = vec![128; 8 * 8 * 3];
    assert_eq!(
        kind(warm.evaluate(&packed(&tiny, 8, 8), EvalOpts::new())),
        ErrorKind::DimensionMismatch
    );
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
