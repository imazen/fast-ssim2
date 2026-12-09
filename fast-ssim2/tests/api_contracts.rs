//! Cross-path API contracts: original dimensions, options, and pixel semantics.
use fast_ssim2::{
    PixelFormat, PixelView, Ssimulacra2Config, Ssimulacra2Error, Ssimulacra2Reference,
    compute_ssimulacra2_with_config,
};

fn rgb(bytes: &[u8], w: u32, h: u32) -> PixelView<'_> {
    PixelView::new(bytes, w, h, w as usize * 3, PixelFormat::RGB8_SRGB).unwrap()
}
fn floats(data: &[f32], w: u32, h: u32, desc: PixelFormat) -> PixelView<'_> {
    PixelView::new(
        bytemuck::cast_slice(data),
        w,
        h,
        w as usize * desc.bytes_per_pixel(),
        desc,
    )
    .unwrap()
}

#[test]
fn original_dimensions_must_match_on_every_path() {
    for (w, h, dw, dh) in [(1, 1, 2, 2), (7, 5, 5, 7), (8, 8, 16, 16), (16, 16, 8, 8)] {
        let a = vec![128; w * h * 3];
        let b = vec![128; dw * dh * 3];
        let af = vec![0.5; w * h * 3];
        let bf = vec![0.5; dw * dh * 3];
        for linear in [false, true] {
            let a = if linear {
                floats(&af, w as u32, h as u32, PixelFormat::RGBF32_LINEAR)
            } else {
                rgb(&a, w as u32, h as u32)
            };
            let b = if linear {
                floats(&bf, dw as u32, dh as u32, PixelFormat::RGBF32_LINEAR)
            } else {
                rgb(&b, dw as u32, dh as u32)
            };
            let cache = Ssimulacra2Reference::new(&a).unwrap();
            for cfg in [Ssimulacra2Config::default(), Ssimulacra2Config::strips(8)] {
                assert_eq!(
                    compute_ssimulacra2_with_config(&a, &b, &cfg),
                    Err(Ssimulacra2Error::NonMatchingImageDimensions)
                );
                assert_eq!(
                    cache.compare_with_config(&b, &cfg),
                    Err(Ssimulacra2Error::NonMatchingImageDimensions)
                );
            }
        }
    }
}

#[test]
fn cancelled_reference_construction_and_unsupported_options_error() {
    let data = vec![128; 8 * 8 * 3];
    let source = rgb(&data, 8, 8);
    let stop = almost_enough::Stopper::cancelled();
    assert!(matches!(
        Ssimulacra2Reference::new_with_config(
            &source,
            &Ssimulacra2Config::default().with_stop(&stop)
        ),
        Err(Ssimulacra2Error::Cancelled(_))
    ));
    assert!(matches!(
        Ssimulacra2Reference::new_with_config(&source, &Ssimulacra2Config::strips(8)),
        Err(Ssimulacra2Error::InvalidConfiguration(_))
    ));
    assert!(matches!(
        compute_ssimulacra2_with_config(&source, &source, &Ssimulacra2Config::strips(0)),
        Err(Ssimulacra2Error::InvalidConfiguration(_))
    ));
}

#[test]
fn alpha_only_on_distorted_side_matches_explicit_opaque_reference() {
    let w = 16;
    for linear in [false, true] {
        let rgb8: Vec<u8> = (0..w * w * 3).map(|i| (i * 17 % 251) as u8).collect();
        let rgba8: Vec<u8> = rgb8
            .as_chunks::<3>()
            .0
            .iter()
            .flat_map(|p| [p[0], p[1], p[2], 255])
            .collect();
        let dist8: Vec<u8> = rgba8
            .as_chunks::<4>()
            .0
            .iter()
            .enumerate()
            .flat_map(|(i, p)| [p[0], p[1], p[2], (i * 31 % 255) as u8])
            .collect();
        let rf: Vec<f32> = rgb8.iter().map(|&v| v as f32 / 255.0).collect();
        let raf: Vec<f32> = rgba8.iter().map(|&v| v as f32 / 255.0).collect();
        let df: Vec<f32> = dist8.iter().map(|&v| v as f32 / 255.0).collect();
        let a = if linear {
            floats(&rf, w as u32, w as u32, PixelFormat::RGBF32_LINEAR)
        } else {
            rgb(&rgb8, w as u32, w as u32)
        };
        let aa = if linear {
            floats(&raf, w as u32, w as u32, PixelFormat::RGBAF32_LINEAR)
        } else {
            PixelView::new(&rgba8, w as u32, w as u32, w * 4, PixelFormat::RGBA8_SRGB).unwrap()
        };
        let d = if linear {
            floats(&df, w as u32, w as u32, PixelFormat::RGBAF32_LINEAR)
        } else {
            PixelView::new(&dist8, w as u32, w as u32, w * 4, PixelFormat::RGBA8_SRGB).unwrap()
        };
        for backend in [Ssimulacra2Config::scalar(), Ssimulacra2Config::simd()] {
            let cache = Ssimulacra2Reference::new_with_config(&a, &backend).unwrap();
            let expected = compute_ssimulacra2_with_config(&aa, &d, &backend).unwrap();
            assert_eq!(
                compute_ssimulacra2_with_config(&a, &d, &backend).unwrap(),
                expected
            );
            assert_eq!(cache.compare_with_config(&d, &backend).unwrap(), expected);
            let cfg = backend.with_strip(fast_ssim2::StripConfig::new(8));
            assert_eq!(
                cache.compare_with_config(&d, &cfg).unwrap(),
                compute_ssimulacra2_with_config(&a, &d, &cfg).unwrap()
            );
        }
    }
}

#[cfg(feature = "hdr-pu")]
#[test]
#[allow(deprecated)] // The legacy PU21 contract remains covered during migration.
fn hdr_composites_in_nits_and_rejects_strips() {
    use fast_ssim2::{compute_ssimulacra2_pu, compute_ssimulacra2_pu_with_config};
    let data: Vec<f32> = (0..64)
        .flat_map(|i| [20.0 + i as f32, 100.0, 300.0, 0.25])
        .collect();
    let other: Vec<f32> = (0..64)
        .flat_map(|i| [40.0, 80.0 + i as f32, 200.0, 0.75])
        .collect();
    let desc = PixelFormat::RGBAF32_LINEAR;
    let a = floats(&data, 8, 8, desc.clone());
    let b = floats(&other, 8, 8, desc);
    let mut expected = f64::INFINITY;
    for bg in [20.0, 200.0] {
        let composite = |p: &[f32]| {
            p.as_chunks::<4>()
                .0
                .iter()
                .flat_map(|p| {
                    [
                        p[3] * p[0] + (1.0 - p[3]) * bg,
                        p[3] * p[1] + (1.0 - p[3]) * bg,
                        p[3] * p[2] + (1.0 - p[3]) * bg,
                    ]
                })
                .collect::<Vec<_>>()
        };
        let ac = composite(&data);
        let bc = composite(&other);
        expected = expected.min(
            compute_ssimulacra2_pu(
                &floats(&ac, 8, 8, PixelFormat::RGBF32_LINEAR),
                &floats(&bc, 8, 8, PixelFormat::RGBF32_LINEAR),
            )
            .unwrap(),
        );
    }
    assert_eq!(compute_ssimulacra2_pu(&a, &b).unwrap(), expected);
    assert!(matches!(
        compute_ssimulacra2_pu_with_config(&a, &b, &Ssimulacra2Config::strips(8)),
        Err(Ssimulacra2Error::InvalidConfiguration(_))
    ));
}

#[test]
fn integer_grayscale_matches_expanded_rgb() {
    for bits in [8, 16] {
        let gray: Vec<u8> = (0..64).map(|i| (i * 37 % 255) as u8).collect();
        let other: Vec<u8> = gray.iter().map(|&v| v.saturating_add(7)).collect();
        let expand = |data: &[u8], channels: usize| -> Vec<u8> {
            data.iter()
                .flat_map(|&v| {
                    (0..channels).flat_map(move |_| {
                        if bits == 8 {
                            vec![v]
                        } else {
                            (v as u16 * 257).to_ne_bytes().to_vec()
                        }
                    })
                })
                .collect()
        };
        let a = expand(&gray, 1);
        let b = expand(&other, 1);
        let ar = expand(&gray, 3);
        let br = expand(&other, 3);
        let (gd, rd) = if bits == 8 {
            (PixelFormat::GRAY8_SRGB, PixelFormat::RGB8_SRGB)
        } else {
            (PixelFormat::GRAY16_SRGB, PixelFormat::RGB16_SRGB)
        };
        let mk = |data, desc: &PixelFormat| {
            PixelView::new(data, 8, 8, 8 * desc.bytes_per_pixel(), desc.clone()).unwrap()
        };
        for cfg in [Ssimulacra2Config::default(), Ssimulacra2Config::strips(8)] {
            let expected =
                compute_ssimulacra2_with_config(&mk(&ar, &rd), &mk(&br, &rd), &cfg).unwrap();
            assert_eq!(
                compute_ssimulacra2_with_config(&mk(&a, &gd), &mk(&b, &gd), &cfg).unwrap(),
                expected
            );
            assert_eq!(
                Ssimulacra2Reference::new(&mk(&a, &gd))
                    .unwrap()
                    .compare_with_config(&mk(&b, &gd), &cfg)
                    .unwrap(),
                expected
            );
        }
    }
}

#[test]
fn extreme_strip_height_is_clamped_without_overflow() {
    let data = vec![128; 8 * 8 * 3];
    let image = rgb(&data, 8, 8);
    let cfg = Ssimulacra2Config::default()
        .with_strip(fast_ssim2::StripConfig::new(usize::MAX).with_halo_rows(usize::MAX));
    assert_eq!(
        compute_ssimulacra2_with_config(&image, &image, &cfg).unwrap(),
        100.0
    );
    assert_eq!(
        Ssimulacra2Reference::new(&image)
            .unwrap()
            .compare_with_config(&image, &cfg)
            .unwrap(),
        100.0
    );
}

#[cfg(not(feature = "rayon"))]
#[test]
fn parallel_strips_require_rayon() {
    let data = vec![128; 8 * 8 * 3];
    let image = rgb(&data, 8, 8);
    let cfg = Ssimulacra2Config::default()
        .with_strip(fast_ssim2::StripConfig::default().with_parallel_strips(true));
    assert!(matches!(
        compute_ssimulacra2_with_config(&image, &image, &cfg),
        Err(Ssimulacra2Error::InvalidConfiguration(_))
    ));
}

#[test]
fn banded_pixel_views_match_packed_bit_exact() {
    let (w, h) = (32u32, 24u32);
    let src_bytes: Vec<u8> = (0..(w * h * 3) as usize)
        .map(|i| ((i * 37 + 13) % 251) as u8)
        .collect();
    let dst_bytes: Vec<u8> = src_bytes
        .iter()
        .enumerate()
        .map(|(i, &v)| v.wrapping_add(((i % 7) as u8).saturating_sub(3)))
        .collect();

    let mut src_banded = zenpixels::PixelBuf::new_banded(
        w,
        h,
        PixelFormat::RGB8_SRGB,
        zenpixels::BandSizing::RowsPerBand(5),
    )
    .unwrap();
    let mut dst_banded = zenpixels::PixelBuf::new_banded(
        w,
        h,
        PixelFormat::RGB8_SRGB,
        zenpixels::BandSizing::RowsPerBand(7),
    )
    .unwrap();
    assert!(src_banded.is_banded());
    assert!(dst_banded.is_banded());
    for y in 0..h {
        let row_len = w as usize * 3;
        src_banded
            .row_mut(y)
            .copy_from_slice(&src_bytes[y as usize * row_len..(y as usize + 1) * row_len]);
        dst_banded
            .row_mut(y)
            .copy_from_slice(&dst_bytes[y as usize * row_len..(y as usize + 1) * row_len]);
    }

    let packed_s = rgb(&src_bytes, w, h);
    let packed_d = rgb(&dst_bytes, w, h);
    let banded_s = src_banded.as_view();
    let banded_d = dst_banded.as_view();

    for cfg in [Ssimulacra2Config::default(), Ssimulacra2Config::strips(8)] {
        let expected = compute_ssimulacra2_with_config(&packed_s, &packed_d, &cfg).unwrap();
        let actual = compute_ssimulacra2_with_config(&banded_s, &banded_d, &cfg).unwrap();
        assert_eq!(actual.to_bits(), expected.to_bits(), "{cfg:?}");

        let ref_p = Ssimulacra2Reference::new(&packed_s).unwrap();
        let ref_b = Ssimulacra2Reference::new(&banded_s).unwrap();
        assert_eq!(
            ref_b
                .compare_with_config(&banded_d, &cfg)
                .unwrap()
                .to_bits(),
            ref_p
                .compare_with_config(&packed_d, &cfg)
                .unwrap()
                .to_bits(),
            "cached {cfg:?}"
        );
    }

    let maps_p = fast_ssim2::compute_ssimulacra2_maps(&packed_s, &packed_d).unwrap();
    let maps_b = fast_ssim2::compute_ssimulacra2_maps(&banded_s, &banded_d).unwrap();
    assert_eq!(maps_b.score.to_bits(), maps_p.score.to_bits());
    assert_eq!(maps_b.diffmap(), maps_p.diffmap());
}
