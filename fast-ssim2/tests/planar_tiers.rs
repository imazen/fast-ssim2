//! Process-local tier toggling lives in its own integration-test executable.
use fast_ssim2::{
    LinearRgbPlanes, PixelFormat, PixelView, SimdImpl, Ssimulacra2Config, Ssimulacra2Reference,
    Ssimulacra2Scratch,
};

#[test]
fn planar_parity_and_edge_regions_on_every_compiled_available_tier() {
    #[cfg(target_arch = "x86_64")]
    type Tier = archmage::X64V3Token;
    #[cfg(target_arch = "aarch64")]
    type Tier = archmage::NeonToken;
    // The pipeline dispatch list is v3, neon, wasm128, scalar. Test both the
    // native available tier and the SIMD scalar emulation in this process.
    for enabled in [true, false] {
        #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
        assert!(Tier::dangerously_disable_token_process_wide(!enabled).is_ok());
        let _ = enabled;
        for (w, h) in [(64, 64), (97, 73), (131, 129)] {
            let mut packed = vec![[f32::NAN; 3]; (w + 5) * h];
            let mut planes: [Vec<f32>; 3] =
                std::array::from_fn(|c| vec![f32::NAN; (w + c + 1) * h]);
            for y in 0..h {
                for x in 0..w {
                    for c in 0..3 {
                        let v = ((x * 17 + y * 31 + c * 53) % 257) as f32 / 257.0;
                        packed[y * (w + 5) + x][c] = v;
                        planes[c][y * (w + c + 1) + x] = v;
                    }
                }
            }
            let input = LinearRgbPlanes::new(
                planes.each_ref().map(Vec::as_slice),
                w,
                h,
                [w + 1, w + 2, w + 3],
            )
            .unwrap();
            let packed_view = PixelView::new(
                bytemuck::cast_slice(&packed),
                w as u32,
                h as u32,
                (w + 5) * 12,
                PixelFormat::RGBF32_LINEAR,
            )
            .unwrap();
            let reference = Ssimulacra2Reference::new_linear_planes(input).unwrap();
            let packed_reference = Ssimulacra2Reference::new(&packed_view).unwrap();
            let mut scratch = Ssimulacra2Scratch::default();
            for c in &mut planes[0] {
                if c.is_finite() {
                    *c *= 0.96;
                }
            }
            for y in 0..h {
                for x in 0..w {
                    packed[y * (w + 5) + x][0] *= 0.96;
                }
            }
            let candidate = LinearRgbPlanes::new(
                planes.each_ref().map(Vec::as_slice),
                w,
                h,
                [w + 1, w + 2, w + 3],
            )
            .unwrap();
            let expected = packed_reference
                .compare(
                    &PixelView::new(
                        bytemuck::cast_slice(&packed),
                        w as u32,
                        h as u32,
                        (w + 5) * 12,
                        PixelFormat::RGBF32_LINEAR,
                    )
                    .unwrap(),
                )
                .unwrap();
            let actual = reference
                .compare_linear_planes(candidate, &mut scratch)
                .unwrap();
            assert_eq!(actual.to_bits(), expected.to_bits());
            #[cfg(feature = "imgref")]
            {
                let rgb: Vec<rgb::Rgb<f32>> = packed
                    .iter()
                    .map(|p| rgb::Rgb::new(p[0], p[1], p[2]))
                    .collect();
                let img = imgref::Img::new_stride(rgb.as_slice(), w, h, w + 5);
                let view =
                    zenpixels::PixelView::from_imgref(img, zenpixels::ColorSpace::LINEAR_SRGB)
                        .unwrap();
                assert_eq!(
                    reference.compare(&view).unwrap().to_bits(),
                    actual.to_bits()
                );
            }
            for rect in [
                (w - 9 - (w - 9) % 2, h - 9 - (h - 9) % 2, 0, 0),
                (0, 0, 8, 8),
            ] {
                let rect = if rect.2 == 0 {
                    (rect.0, rect.1, w - rect.0, h - rect.1)
                } else {
                    rect
                };
                let p: [Vec<f32>; 3] = std::array::from_fn(|_| vec![0.3; rect.2 * rect.3]);
                let input = LinearRgbPlanes::new(
                    p.each_ref().map(Vec::as_slice),
                    rect.2,
                    rect.3,
                    [rect.2; 3],
                )
                .unwrap();
                let simd = reference
                    .compare_region_linear_planes(rect, input, &mut scratch)
                    .unwrap();
                let scalar = reference
                    .compare_region_linear_planes_with_config(
                        rect,
                        input,
                        &mut scratch,
                        &Ssimulacra2Config::new(SimdImpl::Scalar),
                    )
                    .unwrap();
                assert!(simd.is_finite());
                assert_eq!(simd.to_bits(), scalar.to_bits());
            }
        }
    }
    #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
    assert!(Tier::dangerously_disable_token_process_wide(false).is_ok());
}
