use super::*;
use zenpixels::PixelFormat;

fn floats(values: &[f32], desc: PixelFormat, stride: usize) -> PixelView<'_> {
    PixelView::new(bytemuck::cast_slice(values), 1, 2, stride, desc).unwrap()
}

#[test]
fn linear_alpha_and_gray_respect_layout_and_stride() {
    let rgba = [
        0.2, 0.4, 0.6, 0.5, 99.0, 99.0, 99.0, 99.0, 0.8, 0.6, 0.4, 0.25,
    ];
    let v = floats(&rgba, PixelFormat::RGBAF32_LINEAR, 32);
    let p = validate_input(&v).unwrap();
    assert!(p.has_alpha());
    let bg0 = p.linearize_stop(0.0, false, &enough::Unstoppable).unwrap();
    let bg1 = p.linearize_stop(1.0, false, &enough::Unstoppable).unwrap();
    assert_eq!(bg0, [vec![0.1, 0.2], vec![0.2, 0.15], vec![0.3, 0.1]]);
    assert_eq!(bg1, [vec![0.6, 0.95], vec![0.7, 0.9], vec![0.8, 0.85]]);
    for premult in [false, true] {
        let gray = if premult {
            [0.125, 0.5, 99.0, 99.0, 0.1875, 0.25]
        } else {
            [0.25, 0.5, 99.0, 99.0, 0.75, 0.25]
        };
        let desc = zenpixels::PixelFormat::new(
            zenpixels::SampleLayout::GRAYAF32,
            zenpixels::ColorSpace::GRAY_LINEAR.with_alpha(zenpixels::AlphaMode::Straight),
        )
        .unwrap()
        .with_alpha(if premult {
            AlphaMode::Premultiplied
        } else {
            AlphaMode::Straight
        })
        .unwrap();
        let v = floats(&gray, desc, 16);
        let p = validate_input(&v).unwrap();
        assert!(p.has_alpha());
        let bg0 = p.linearize_stop(0.0, false, &enough::Unstoppable).unwrap();
        let bg1 = p.linearize_stop(1.0, false, &enough::Unstoppable).unwrap();
        assert_eq!(
            bg0,
            [
                vec![0.125, 0.1875],
                vec![0.125, 0.1875],
                vec![0.125, 0.1875]
            ]
        );
        assert_eq!(
            bg1,
            [
                vec![0.625, 0.9375],
                vec![0.625, 0.9375],
                vec![0.625, 0.9375]
            ]
        );
    }
    let gray = [0.25, 99.0, 0.75];
    let v = floats(&gray, PixelFormat::GRAYF32_LINEAR, 8);
    let p = validate_input(&v).unwrap();
    assert!(!p.has_alpha());
    let lin = p.linearize_stop(0.5, false, &enough::Unstoppable).unwrap();
    assert_eq!(lin[0], [0.25, 0.75]);
    assert_eq!(lin[1], [0.25, 0.75]);
    assert_eq!(lin[2], [0.25, 0.75]);
}

#[test]
fn rejects_custom_primaries_non_rgb_spaces_and_srgb_diffuse_white() {
    let bytes = [128u8; 8 * 8 * 3];
    // Custom CIE 1931 primaries must not silently fall back to BT.709.
    let custom = zenpixels::CustomPrimaries::new(
        (0.7347, 0.2653),
        (0.0, 1.0),
        (0.0001, -0.077),
        (0.3127, 0.3290),
    )
    .unwrap();
    let custom_srgb = PixelFormat::new(
        SampleLayout::RGB8,
        ColorSpace::SRGB.with_custom_primaries(custom),
    )
    .unwrap();
    let view = PixelView::new(&bytes, 8, 8, 24, &custom_srgb).unwrap();
    assert!(matches!(
        validate_input(&view),
        Err(Ssimulacra2Error::UnsupportedInput(_))
    ));

    let floats_rgb = [0.5f32; 8 * 8 * 3];
    let custom_lin = PixelFormat::new(
        SampleLayout::RGBF32,
        ColorSpace::LINEAR_SRGB.with_custom_primaries(custom),
    )
    .unwrap();
    let view = PixelView::new(bytemuck::cast_slice(&floats_rgb), 8, 8, 96, &custom_lin).unwrap();
    assert!(matches!(
        validate_input(&view),
        Err(Ssimulacra2Error::UnsupportedInput(_))
    ));

    // Non-RGB/Gray color spaces (Oklab, Untagged) must be refused.
    for fmt in [
        PixelFormat::OKLAB_F32,
        PixelFormat::new(
            SampleLayout::RGBF32,
            ColorSpace::untagged(3, AlphaMode::None),
        )
        .unwrap(),
    ] {
        let view = PixelView::new(bytemuck::cast_slice(&floats_rgb), 8, 8, 96, &fmt).unwrap();
        assert!(matches!(
            validate_input(&view),
            Err(Ssimulacra2Error::UnsupportedInput(_))
        ));
    }

    // Custom diffuse white on SDR sRGB must not be silently ignored.
    let srgb_anchored =
        PixelFormat::RGB8_SRGB.with_diffuse_white(zenpixels::DiffuseWhite::new(203.0).unwrap());
    let view = PixelView::new(&bytes, 8, 8, 24, &srgb_anchored).unwrap();
    assert!(matches!(
        validate_input(&view),
        Err(Ssimulacra2Error::UnsupportedInput(_))
    ));
}

#[cfg(feature = "hdr-pu")]
#[test]
fn hdr_layouts_decode_the_same_colors() {
    use crate::pipeline::pu21::{hlg_triple_to_nits, pq_channel_to_nits};
    for transfer in [
        Transfer::Pq,
        Transfer::Hlg(zenpixels::HlgMode::Scene),
        Transfer::Linear,
    ] {
        for bits in [8, 16, 32] {
            if transfer == Transfer::Linear && bits != 32 {
                continue;
            }
            for gray in [false, true] {
                for alpha in [false, true] {
                    if gray && alpha && bits == 8 {
                        continue;
                    }
                    let desc = match (bits, gray, alpha) {
                        (8, false, false) => PixelFormat::RGB8_SRGB,
                        (8, false, true) => PixelFormat::RGBA8_SRGB,
                        (8, true, false) => PixelFormat::GRAY8_SRGB,
                        (16, false, false) => PixelFormat::RGB16_SRGB,
                        (16, false, true) => PixelFormat::RGBA16_SRGB,
                        (16, true, false) => PixelFormat::GRAY16_SRGB,
                        (16, true, true) => zenpixels::PixelFormat::new(
                            zenpixels::SampleLayout::GRAYA16,
                            zenpixels::ColorSpace::GRAY_SRGB
                                .with_alpha(zenpixels::AlphaMode::Straight),
                        )
                        .unwrap(),
                        (32, false, false) => PixelFormat::RGBF32_LINEAR,
                        (32, false, true) => PixelFormat::RGBAF32_LINEAR,
                        (32, true, false) => PixelFormat::GRAYF32_LINEAR,
                        (32, true, true) => zenpixels::PixelFormat::new(
                            zenpixels::SampleLayout::GRAYAF32,
                            zenpixels::ColorSpace::GRAY_LINEAR
                                .with_alpha(zenpixels::AlphaMode::Straight),
                        )
                        .unwrap(),
                        _ => unreachable!(),
                    }
                    .with_transfer(transfer)
                    .unwrap();
                    let values: &[u8] = if gray {
                        &[51, 128]
                    } else {
                        &[51, 102, 153, 128]
                    };
                    let count = (if gray { 1 } else { 3 }) + usize::from(alpha);
                    let mut pixel = Vec::new();
                    for &v in &values[..count] {
                        match bits {
                            8 => pixel.push(v),
                            16 => pixel.extend_from_slice(&(v as u16 * 257).to_ne_bytes()),
                            _ => pixel.extend_from_slice(&(v as f32 * (1.0 / 255.0)).to_ne_bytes()),
                        }
                    }
                    let stride = pixel.len() * 2;
                    let mut bytes = pixel.clone();
                    bytes.resize(stride, 0xff);
                    bytes.extend_from_slice(&pixel);
                    let slice = PixelView::new(&bytes, 1, 2, stride, &desc).unwrap();
                    let NitsInput {
                        planes, alpha: a, ..
                    } = funnel_nits(&slice).unwrap();
                    let rgb = if gray { [0.2; 3] } else { [0.2, 0.4, 0.6] };
                    let expected = match transfer {
                        Transfer::Pq => rgb.map(pq_channel_to_nits),
                        Transfer::Hlg(zenpixels::HlgMode::Scene) => hlg_triple_to_nits(rgb),
                        _ => rgb,
                    };
                    for c in 0..3 {
                        for &actual in &planes[c] {
                            assert!(
                                (actual - expected[c]).abs() <= 0.001 * expected[c].max(1.0),
                                "{desc:?}: {actual} != {}",
                                expected[c]
                            );
                        }
                    }
                    assert_eq!(a.is_some(), alpha);
                    if bits == 8 && !gray && alpha {
                        let mut bgr = bytes.clone();
                        for y in 0..2 {
                            bgr.swap(y * stride, y * stride + 2);
                        }
                        let desc = PixelFormat::BGRA8_SRGB.with_transfer(transfer).unwrap();
                        let slice = PixelView::new(&bgr, 1, 2, stride, &desc).unwrap();
                        let NitsInput {
                            planes: bgr_planes,
                            alpha: bgr_alpha,
                            ..
                        } = funnel_nits(&slice).unwrap();
                        assert_eq!(planes, bgr_planes);
                        assert_eq!(a, bgr_alpha);
                    }
                }
            }
        }
    }
}

#[test]
fn dimensions_validate_before_allocation() {
    assert_eq!(checked_dimensions(1, 1).unwrap(), 1);
    assert_eq!(
        checked_dimensions(16384, 16384).unwrap(),
        crate::MAX_IMAGE_PIXELS
    );
    for (w, h) in [(0, 8), (8, 0)] {
        assert_eq!(
            checked_dimensions(w, h),
            Err(Ssimulacra2Error::InvalidImageSize)
        );
    }
    // Original fits, but its padded shape does not.
    assert!(matches!(
        checked_dimensions(crate::MAX_IMAGE_PIXELS, 1),
        Err(Ssimulacra2Error::ImageTooLarge { .. })
    ));
    assert!(matches!(
        checked_dimensions(usize::MAX, 2),
        Err(Ssimulacra2Error::ImageTooLarge { .. })
    ));
    assert!(matches!(
        checked_dimensions(16385, 16384),
        Err(Ssimulacra2Error::ImageTooLarge { .. })
    ));
}

#[test]
fn native_hdr_gray_power_keeps_cpp_rounding() {
    // Independent C++ frontend-gray capture, HLG at 1000 nits, code 271/65535.
    // f64::powf followed by an f32 cast differs by one bit from this oracle.
    let samples = [f32::from_bits(0x3b878088)];
    let image = PixelView::new(
        bytemuck::cast_slice(&samples),
        1,
        1,
        4,
        PixelFormat::GRAYF32_LINEAR
            .with_transfer(Transfer::Hlg(zenpixels::HlgMode::Scene))
            .unwrap(),
    )
    .unwrap();
    let prepared = validate_input(&image).unwrap();
    let linear = prepared
        .linearize_stop(0.5, false, &enough::Unstoppable)
        .unwrap();
    for plane in &linear {
        assert_eq!(plane[0].to_bits(), 0x3508bc8e);
    }
}

#[test]
fn native_hdr_frontend_matches_cpp() {
    let mut descriptor = PixelFormat::RGBF32_LINEAR;
    let mut target = 255.0;
    let mut bg = 0.5;
    for line in include_str!("native_hdr_cpp.tsv")
        .lines()
        .chain(include_str!("native_hdr_gray_cpp.tsv").lines())
        .chain(include_str!("native_hdr_signed_cpp.tsv").lines())
        .chain(include_str!("native_hdr_low_peak_cpp.tsv").lines())
        .chain(include_str!("native_hdr_low_peak_gray_cpp.tsv").lines())
    {
        if line.starts_with('#') {
            continue;
        }
        if let Some(case) = line
            .strip_prefix("case ")
            .or_else(|| line.strip_prefix("case-gray "))
        {
            let fields: Vec<_> = case.split_whitespace().collect();
            descriptor = if line.starts_with("case-gray") {
                zenpixels::PixelFormat::new(
                    zenpixels::SampleLayout::GRAYAF32,
                    zenpixels::ColorSpace::GRAY_LINEAR.with_alpha(zenpixels::AlphaMode::Straight),
                )
                .unwrap()
            } else {
                PixelFormat::RGBAF32_LINEAR
            }
            .with_transfer(match fields[0] {
                "8" => Transfer::Linear,
                "16" => Transfer::Pq,
                "18" => Transfer::Hlg(zenpixels::HlgMode::Scene),
                _ => panic!("transfer"),
            })
            .unwrap()
            .with_primaries(match fields[1] {
                "1" => zenpixels::Primaries::Bt709,
                "9" => zenpixels::Primaries::Bt2020,
                "11" => zenpixels::Primaries::DisplayP3,
                _ => panic!("primaries"),
            })
            .unwrap()
            .with_alpha(if fields[4] == "1" {
                AlphaMode::Straight
            } else {
                AlphaMode::Opaque
            })
            .unwrap();
            target = fields[2].parse::<f32>().unwrap();
            bg = fields[3].parse::<f32>().unwrap();
            continue;
        }
        assert_eq!(line.len(), 80);
        let values: Vec<f32> = (0..10)
            .map(|i| f32::from_bits(u32::from_str_radix(&line[i * 8..i * 8 + 8], 16).unwrap()))
            .collect();
        let gray = [values[0], values[3]];
        let samples = if descriptor.layout() == zenpixels::SampleLayout::GRAYAF32 {
            &gray[..]
        } else {
            &values[..4]
        };
        let image = PixelView::new(
            bytemuck::cast_slice(samples),
            1,
            1,
            descriptor.layout().bytes_per_pixel(),
            descriptor
                .clone()
                .with_diffuse_white(zenpixels::DiffuseWhite::new(target).unwrap()),
        )
        .unwrap();
        let prepared = validate_input(&image).unwrap();
        let linear = prepared
            .linearize_stop(bg, false, &enough::Unstoppable)
            .unwrap();
        for c in 0..3 {
            assert_eq!(
                linear[c][0].to_bits(),
                values[4 + c].to_bits(),
                "{descriptor:?}, target={target}, bg={bg}, pixel={:?}, channel={c}",
                &values[..4]
            );
        }
        let matrix = crate::pipeline::xyb::intensity_matrix(target);
        let xyb = crate::pipeline::xyb::linear_rgb_to_xyb_pixel_matrix(
            [linear[0][0], linear[1][0], linear[2][0]],
            matrix,
        );
        let mut simd = core::array::from_fn(|c| vec![linear[c][0]; 9]);
        crate::pipeline::simd::planes_to_positive_xyb_matrix_simd(&mut simd, matrix);
        for c in 0..3 {
            assert_eq!(
                xyb[c].to_bits(),
                values[7 + c].to_bits(),
                "scalar XYB {descriptor:?}, target={target}, channel={c}"
            );
            for &value in &simd[c] {
                assert_eq!(
                    value.to_bits(),
                    values[7 + c].to_bits(),
                    "SIMD XYB {descriptor:?}, target={target}, channel={c}"
                );
            }
        }
    }
}

/// The caller opts into this external-oracle test through `just native-hdr-dense`.
/// Missing tools/configuration are errors when it is selected.
#[test]
#[ignore = "requires SSIM2_HDR_ORACLE; run just native-hdr-dense ORACLE"]
#[cfg(not(target_arch = "wasm32"))]
fn native_hdr_dense_frontend_matches_cpp() {
    use std::{
        fmt::Write,
        io::Write as IoWrite,
        process::{Command, Stdio},
    };
    let oracle =
        std::env::var_os("SSIM2_HDR_ORACLE").expect("SSIM2_HDR_ORACLE must name the C++ oracle");
    let mut checked = 0usize;
    for (tf, transfer, targets) in [
        (8, Transfer::Linear, &[255.0, 203.0][..]),
        (16, Transfer::Pq, &[10000.0, 255.0][..]),
        (
            18,
            Transfer::Hlg(zenpixels::HlgMode::Scene),
            &[1000.0, 300.0, 203.0][..],
        ),
    ] {
        for (p, primaries, gray) in [
            (1, zenpixels::Primaries::Bt709, false),
            (9, zenpixels::Primaries::Bt2020, false),
            (11, zenpixels::Primaries::DisplayP3, false),
            (1, zenpixels::Primaries::Bt709, true),
        ] {
            for &target in targets {
                for alpha in [false, true] {
                    for bg in if alpha { &[0.1, 0.9][..] } else { &[0.5][..] } {
                        let data: Vec<u16> = (0..=u16::MAX)
                            .flat_map(|v| {
                                [
                                    v,
                                    v.wrapping_mul(37).wrapping_add(13),
                                    v.wrapping_mul(691).wrapping_add(11),
                                    v.wrapping_mul(11),
                                ]
                            })
                            .collect();
                        let mode = if gray { "frontend-gray" } else { "frontend" };
                        let mut request = format!(
                            "{mode}\n{tf} {p} {target} {bg} {} 65536 1\n",
                            u8::from(alpha)
                        );
                        for px in data.as_chunks::<4>().0 {
                            let bits = px.map(|v| (v as f32 * (1.0 / 65535.0)).to_bits());
                            writeln!(
                                request,
                                "{:08x} {:08x} {:08x} {:08x}",
                                bits[0],
                                bits[if gray { 0 } else { 1 }],
                                bits[if gray { 0 } else { 2 }],
                                bits[3]
                            )
                            .unwrap();
                        }
                        // Linear u16 is intentionally unsupported. Test the same decoded
                        // f32 samples for linear transfer; PQ/HLG exercise the u16 reader.
                        let samples: Vec<u16> = if gray {
                            data.as_chunks::<4>()
                                .0
                                .iter()
                                .flat_map(|px| [px[0], px[3]])
                                .collect()
                        } else {
                            data
                        };
                        let floats: Vec<f32> = samples
                            .iter()
                            .map(|&v| v as f32 * (1.0 / 65535.0))
                            .collect();
                        let desc = match (transfer == Transfer::Linear, gray) {
                            (true, false) => PixelFormat::RGBAF32_LINEAR,
                            (true, true) => zenpixels::PixelFormat::new(
                                zenpixels::SampleLayout::GRAYAF32,
                                zenpixels::ColorSpace::GRAY_LINEAR
                                    .with_alpha(zenpixels::AlphaMode::Straight),
                            )
                            .unwrap(),
                            (false, false) => PixelFormat::RGBA16_SRGB,
                            (false, true) => zenpixels::PixelFormat::new(
                                zenpixels::SampleLayout::GRAYA16,
                                zenpixels::ColorSpace::GRAY_SRGB
                                    .with_alpha(zenpixels::AlphaMode::Straight),
                            )
                            .unwrap(),
                        };
                        let desc = desc
                            .with_transfer(transfer)
                            .unwrap()
                            .with_primaries(primaries)
                            .unwrap()
                            .with_alpha(if alpha {
                                AlphaMode::Straight
                            } else {
                                AlphaMode::Opaque
                            })
                            .unwrap();
                        let bytes = if transfer == Transfer::Linear {
                            bytemuck::cast_slice(&floats)
                        } else {
                            bytemuck::cast_slice(&samples)
                        };
                        let image = PixelView::new(
                            bytes,
                            65536,
                            1,
                            65536 * desc.layout().bytes_per_pixel(),
                            desc.clone()
                                .with_diffuse_white(zenpixels::DiffuseWhite::new(target).unwrap()),
                        )
                        .unwrap();
                        let prepared = validate_input(&image).unwrap();
                        let linear = prepared
                            .linearize_stop(*bg, false, &enough::Unstoppable)
                            .unwrap();
                        let mut xyb = linear.clone();
                        crate::pipeline::simd::planes_to_positive_xyb_matrix_simd(
                            &mut xyb,
                            crate::pipeline::xyb::intensity_matrix(target),
                        );
                        let mut child = Command::new(&oracle)
                            .stdin(Stdio::piped())
                            .stdout(Stdio::piped())
                            .spawn()
                            .expect("start oracle");
                        child
                            .stdin
                            .take()
                            .unwrap()
                            .write_all(request.as_bytes())
                            .unwrap();
                        let output = child.wait_with_output().unwrap();
                        assert!(output.status.success());
                        let text = String::from_utf8(output.stdout).unwrap();
                        let mut lines = text.lines();
                        for i in 0..65536 {
                            let line = lines.next().expect("missing oracle pixel");
                            let expected: Vec<_> = line
                                .split_whitespace()
                                .map(|s| u32::from_str_radix(s, 16).unwrap())
                                .collect();
                            assert_eq!(expected.len(), 6);
                            for c in 0..3 {
                                assert_eq!(
                                    linear[c][i].to_bits(),
                                    expected[c],
                                    "linear: {desc:?} target={target} bg={bg} code={i} channel={c}"
                                );
                                assert_eq!(
                                    xyb[c][i].to_bits(),
                                    expected[c + 3],
                                    "XYB: {desc:?} target={target} bg={bg} code={i} channel={c}"
                                );
                            }
                            checked += 1;
                        }
                        assert!(lines.next().is_none());
                    }
                }
            }
        }
        println!("native frontend tf={tf}: {checked} cumulative pixels exactly match C++");
    }
}
