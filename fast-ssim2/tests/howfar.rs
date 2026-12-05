#![cfg(not(target_arch = "wasm32"))]
//! Native cached frontends must produce exact, completed leaf progress as well
//! as preserving both stop reasons at every discovered checkpoint.
use fast_ssim2::{
    PixelDescriptor, PixelSlice, Ssimulacra2Config, Ssimulacra2Error, Ssimulacra2Reference,
};
use how_far::StopReason;
use zenpsy_testkit::{
    assert_conformance,
    pulse::{self, Case, Limits},
};

fn reason(error: &Ssimulacra2Error) -> Option<StopReason> {
    match error {
        Ssimulacra2Error::Cancelled(reason) => Some(*reason),
        _ => None,
    }
}
#[test]
fn cached_preparation_scores_and_maps_have_exact_progress() {
    for alpha in [false, true] {
        let channels = if alpha { 4 } else { 3 };
        let bytes: Vec<u8> = (0..8 * 8 * channels)
            .map(|i| (i * 31 % 253) as u8)
            .collect();
        let descriptor = if alpha {
            PixelDescriptor::RGBA8_SRGB
        } else {
            PixelDescriptor::RGB8_SRGB
        };
        let image = PixelSlice::new(&bytes, 8, 8, 8 * channels, descriptor).unwrap();
        let reference = Ssimulacra2Reference::new(&image).unwrap();
        for mode in ["prep", "score", "maps", "one-shot", "one-shot-maps"] {
            assert_conformance(pulse::check_checkpoints(
                Limits::new(512, 4096).with_require_progress(true),
                |pulse| {
                    let config = Ssimulacra2Config::default().with_pulse(pulse);
                    match mode {
                        "prep" => {
                            Ssimulacra2Reference::new_with_config(&image, &config)?;
                        }
                        "score" => {
                            reference.compare_with_config(&image, &config)?;
                        }
                        "maps" => {
                            reference.compare_with_maps_with_config(&image, &config)?;
                        }
                        "one-shot" => {
                            fast_ssim2::compute_ssimulacra2_with_config(&image, &image, &config)?;
                        }
                        _ => {
                            fast_ssim2::compute_ssimulacra2_maps_with_config(
                                &image, &image, &config,
                            )?;
                        }
                    }
                    Ok::<_, Ssimulacra2Error>(())
                },
                reason,
                |case, trace| {
                    if case == Case::Uninterrupted {
                        let checks: u64 = trace.spans.iter().map(|span| span.stats.checks).sum();
                        eprintln!("native {mode} alpha={alpha}: {checks} discovered checks");
                        let tree = trace.progress.as_ref().unwrap();
                        let phase = &tree.children[0];
                        let expected = if mode.starts_with("one-shot") {
                            1
                        } else if alpha {
                            4
                        } else {
                            2
                        };
                        assert_eq!(phase.completed, expected);
                        assert!(phase.children.is_empty(), "only the exact leaf may count");
                    }
                    Ok(())
                },
            ));
        }
    }
}
