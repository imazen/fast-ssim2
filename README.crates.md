# <img src="https://raw.githubusercontent.com/imazen/fast-ssim2/main/assets/icon.svg" width="32" height="32" align="absmiddle" alt=""> fast-ssim2

<!-- crates.io:skip-start -->
[![crates.io](https://img.shields.io/crates/v/fast-ssim2?style=flat-square)](https://crates.io/crates/fast-ssim2)
[![docs.rs](https://img.shields.io/docsrs/fast-ssim2/latest?style=flat-square)](https://docs.rs/fast-ssim2/latest/fast_ssim2/)
[![MSRV](https://img.shields.io/badge/MSRV-1.89.0-52525b?style=flat-square)](https://github.com/imazen/fast-ssim2/blob/main/Cargo.toml)
[![crates.io dependents](https://img.shields.io/crates/dependents/fast-ssim2?style=flat-square)](https://crates.io/crates/fast-ssim2/reverse_dependencies)
[![crates.io downloads](https://img.shields.io/crates/d/fast-ssim2?style=flat-square)](https://crates.io/crates/fast-ssim2)
<!-- crates.io:skip-end -->

<a href="#license--support">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://www.imazen.io/badges/fast-ssim2-dark.svg">
    <source media="(prefers-color-scheme: light)" srcset="https://www.imazen.io/badges/fast-ssim2-light.svg">
    <img alt="Imazen-Supported fast-ssim2 spec plate" src="https://www.imazen.io/badges/fast-ssim2.svg">
  </picture>
</a>

Fast SIMD-accelerated [SSIMULACRA2](https://github.com/cloudinary/ssimulacra2)
image quality scoring in Pure safe-Rust. Compare two images, or cache a reference
for repeated comparisons. Runtime dispatch selects SIMD where available;
`SimdImpl::Scalar` selects the scalar kernels.

**SDR and native HDR use the same API.** PQ, HLG and linear f32 HDR work with
ordinary comparisons, cached references and spatial maps, without an HDR
feature flag. The deprecated `hdr-pu` feature selects a separate PU21 scoring
variant.

## Zenpixels and incremental scoring

Enable `zenpsy` to score Zenpixels 0.6 packed or planar frames using
`fast_ssim2::zenpsy::Ssimulacra2` (`zenpsy-api 0.1.3`). Import `FrameView`,
`EvalOpts`, and `prepare_reference` from `fast_ssim2::zenpsy::zenpsy_api`. The
prepared reference supports repeated and shared concurrent comparisons
(`evaluate_shared`), optional `"diffmap"` Euler attribution maps
(`MapNormalization::AdditiveShare`, `SpatialPooling::Mean`, including map-only
`skip_scores`), `prepare_region` for zero-copy borrowed parent-cache tile
scoring, `prepare_patch_session` with read-only `with_probe_patch`, native
checkpoint/rollback `try_patch`, `StagedPatchSession` candidate staging, and
in-place `reset_candidate` buffer reuse, plus exact closed-form pre-allocation
resource planning (`plan_score`, `plan_prepare`, `plan_eval`, `plan_region`,
`plan_patch_session`, `plan_patch`). Preferred input format is
`LinearRgbF32Planar`; packed SDR sRGB, Display P3, BT.2020, and native HDR
PQ/HLG/anchored-linear layouts are also accepted directly.

## Compare images

Inputs are borrowed `PixelView` views. The descriptor declares the pixel
layout and color semantics; stride is **bytes per row**, including padding.
Dimensions are `u32`; stride is `usize`. Both images must have the same original
width and height, even when they are smaller than 8×8.

```rust
use fast_ssim2::{PixelFormat, PixelView, compute_ssimulacra2};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let (width, height) = (16u32, 16u32);
    let source_bytes = vec![128u8; width as usize * height as usize * 3];
    let distorted_bytes = vec![120u8; source_bytes.len()];
    let stride = width as usize * 3;
    let source = PixelView::new(
        &source_bytes, width, height, stride, PixelFormat::RGB8_SRGB,
    )?;
    let distorted = PixelView::new(
        &distorted_bytes, width, height, stride, PixelFormat::RGB8_SRGB,
    )?;
    let score = compute_ssimulacra2(&source, &distorted)?;
    println!("SSIMULACRA2: {score}");
    Ok(())
}
```

Higher scores indicate closer agreement. Identical images score 100; severe
distortions can produce negative scores. Scores are not percentages, and a
single threshold does not guarantee that a difference is invisible.

`PixelBuf` owners pass `&buffer.as_view()`. With the `imgref` feature,
`zenpixels` provides conversions from supported `imgref`/`rgb` pixel types.
Raw interleaved bytes need no intermediate pixel vector.

## Configure a comparison

`Ssimulacra2Config` combines backend selection, strip options, and cancellation.
The default uses SIMD dispatch and full-image reference-order evaluation.
`SimdImpl::Scalar` and `SimdImpl::Simd` select kernels with identical scores;
`Ssimulacra2Config::simd()` is shorthand for `default()`. SIMD currently
dispatches to AVX2/FMA, NEON, WASM SIMD128 or a scalar fallback.

Reference compatibility depends on input conversion and the oracle build.
The [Cloudinary/libjxl spot test](https://github.com/imazen/fast-ssim2/blob/main/docs/reference-spot-2026-10-26.md) records
their measured HDR differences and the default path's coverage.

Builders retain the other options. Configuration and error types are
non-exhaustive so callers can adopt future additions without exhaustive matches
or struct literals.

```rust
use fast_ssim2::{
    PixelFormat, PixelView, SimdImpl, Ssimulacra2Config, StripConfig,
    compute_ssimulacra2_with_config,
};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let pixels = vec![128u8; 16 * 16 * 3];
    let image = PixelView::new(&pixels, 16, 16, 48, PixelFormat::RGB8_SRGB)?;
    let config = Ssimulacra2Config::default()
        .with_impl(SimdImpl::Scalar)
        .with_strip(StripConfig::new(128).with_halo_rows(96));
    let score = compute_ssimulacra2_with_config(&image, &image, &config)?;
    assert_eq!(score, 100.0);
    Ok(())
}
```

`Ssimulacra2Config::strips(rows)` is shorthand for SIMD strip evaluation.
`StripConfig::default()` requests 256 interior rows and 96 halo rows.
Interior boundaries are rounded to the pipeline's 32-row alignment.
A requested height below eight returns `InvalidConfiguration`.

Strip processing reduces the size of intermediate blur and metric buffers and
streams rows directly from the borrowed `PixelView` without materializing a
whole-image input buffer. Cached strip comparisons still retain the full
reference pyramid. Strip boundaries and reduction order can change the score
slightly; use whole-image mode when exact agreement with that mode is required.
Increasing the halo trades more work for smaller boundary effects.

Parallel strips require `rayon` and explicit
`StripConfig::with_parallel_strips(true)`. Without the feature this option
returns `InvalidConfiguration`. Parallel processing runs up to eight strips at
once and increases intermediate memory use. Results merge in fixed strip order.

## Reuse a reference

```rust
use fast_ssim2::{PixelFormat, PixelView, Ssimulacra2Reference};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let source_bytes = vec![128u8; 16 * 16 * 3];
    let source = PixelView::new(&source_bytes, 16, 16, 48, PixelFormat::RGB8_SRGB)?;
    let reference = Ssimulacra2Reference::new(&source)?;
    for value in [120u8, 124, 128] {
        let bytes = vec![value; source_bytes.len()];
        let distorted = PixelView::new(&bytes, 16, 16, 48, PixelFormat::RGB8_SRGB)?;
        println!("{value}: {}", reference.compare(&distorted)?);
    }
    Ok(())
}
```

`new_with_config` accepts backend selection and cancellation. It rejects strip
options because construction stores a full reference pyramid. Use
`compare_with_config` to select strips for subsequent SDR comparisons; native
HDR rejects strip options. The reference
owns its data and can be shared across threads; cloning it copies its buffers.
`Ssimulacra2Reference::compare` allocates temporary buffers per call. For
reusable candidate storage, use `compare_linear_planes` /
`compare_region_linear_planes` with `Ssimulacra2Scratch`, or enable `zenpsy`
for `with_evaluation` and `PatchSession` lending with zero steady-state
allocations.

## Spatial maps

SSIMULACRA2 has no single per-pixel score map. `compute_ssimulacra2_maps`
returns the per-pixel terms the score pools: for each pyramid scale (finest
first) and positive-XYB channel, `max(0, 1 - SSIM)`, edge artifact and edge
detail lost. The score takes the mean and the 4-norm of each term over its
scale, then a weighted sum and a nonlinear transform. The returned score is
bit-identical to `compute_ssimulacra2_with_config` with the same configuration.

```rust
use fast_ssim2::{PixelFormat, PixelView, compute_ssimulacra2_maps};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let a: Vec<u8> = (0..32 * 32 * 3).map(|i| (i * 7 % 251) as u8).collect();
    let mut b = a.clone();
    b[3 * (16 * 32 + 16)] ^= 0x40; // one changed pixel
    let source = PixelView::new(&a, 32, 32, 96, PixelFormat::RGB8_SRGB)?;
    let distorted = PixelView::new(&b, 32, 32, 96, PixelFormat::RGB8_SRGB)?;
    let maps = compute_ssimulacra2_maps(&source, &distorted)?;
    let finest = &maps.scales[0];
    assert_eq!((finest.width, finest.height), (32, 32));
    assert!(finest.ssim[0].iter().any(|&v| v > 0.0));
    Ok(())
}
```

Scale `s` samples `2^s x 2^s` pixel blocks; each value also depends on samples
within the 5-sample radius of that scale's Gaussian blur. The recursive blur
leaves small rounding residue past that radius. Images under 8x8 are
reflect-padded, and their maps cover the padded image. With alpha, the maps come
from the background composite that set the score (`alpha_background`). Maps are
opt-in, store nine `f32` planes per scale and do not support strip evaluation.

For an encoder's quantization loop, score many candidates against one source:
`Ssimulacra2Reference::compare_with_maps` returns the same maps as
`compute_ssimulacra2_maps`, bit for bit, without recomputing the reference.
`Ssimulacra2Maps::diffmap` fuses the terms into one `width x height` map,
higher where the images differ more. It splits each weighted L1 and L4
aggregate into per-sample shares with the score's own weights and spreads each
scale's shares over the pixels it covers, so the map's mean is the weighted sum
the score transforms. Every value depends on the whole image, because the L4
normalization is global.

## Cancellation

Pass an `enough::Stop` token through `with_stop`. Cancellation is checked before
input conversion, between row or pixel chunks inside expensive passes, and at
scale or strip boundaries, including reference construction. It does not
interrupt a pixel operation already in progress.
An already-cancelled token returns `Ssimulacra2Error::Cancelled`.

```rust
use fast_ssim2::{PixelFormat, PixelView, Ssimulacra2Config, compute_ssimulacra2_with_config};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let bytes = vec![128u8; 16 * 16 * 3];
    let image = PixelView::new(&bytes, 16, 16, 48, PixelFormat::RGB8_SRGB)?;
    // Replace Unstoppable with your application's enough::Stop implementation.
    let stop = enough::Unstoppable;
    let config = Ssimulacra2Config::default().with_stop(&stop);
    assert_eq!(compute_ssimulacra2_with_config(&image, &image, &config)?, 100.0);
    Ok(())
}
```

## Input semantics

The descriptor controls interpretation; sample type alone does not determine
transfer function. The sRGB path requires full-range BT.709 primaries and
supports these layouts; native HDR inputs are described below:

| Layout | Transfer | Conversion |
|---|---|---|
| RGB8, RGBA8, BGRA8, RGBX8, BGRX8, Gray8 | sRGB | Captured u8 LUT for opaque pixels |
| RGB16, RGBA16, Gray16 | sRGB | sRGB polynomial |
| RGBF32, RGBAF32 | sRGB | sRGB polynomial |
| RGBF32, RGBAF32, GrayF32, GrayAF32 | Linear | Used directly |

Integer samples span their full type range. SDR float inputs use normalized
color values; alpha is normalized to 0–1. Grayscale expands to equal RGB
channels. Alpha mode comes from the descriptor: straight alpha is composited,
premultiplied alpha is unmultiplied first, and absent/opaque alpha is ignored.
Integer unpremultiplication rounds back to integer samples. X channels are
padding under their standard descriptors.

If either image has alpha, scoring evaluates two backgrounds and takes the
lower score. Encoded inputs composite at sRGB values 0.1 and 0.9 before
linearization. Linear inputs composite at 0.1 and 0.9 in their input domain,
as in the C++ reference.
For sRGB conversion, only opaque u8 uses the captured LUT throughout;
u16, float, and fractional-alpha sRGB conversions do not promise binary-reference
bit equality. Native HDR has its own reference-parity coverage below.

Unsupported descriptors return `UnsupportedInput`. Convert other color spaces
upstream, for example with [zenpixels-convert](https://lib.rs/crates/zenpixels-convert).

## HDR

The standard scoring functions, cached references and spatial maps accept
native HDR without a feature flag: PQ and scene-referred HLG in u8/u16/f32, and linear f32 with
BT.709, BT.2020 or Display P3 primaries. They keep the reference's cube-root
XYB encoding and weights. Signal range must be full; RGB/RGBA, BGRX/BGRA u8,
and grayscale layouts support padded rows.

Linear samples are relative to a luminance anchor. Defaults match the pinned
C++ reference: 255 nits for linear, 10000 for PQ, and 1000 for HLG. Set
`PixelFormat::with_diffuse_white` with a validated `DiffuseWhite` to state
the luminance represented by linear 1.0, or the HLG display peak. For absolute
linear nits, use an anchor of 1.0. Linear values above 1 and negative
gamut-conversion results are retained. PQ/HLG, wide-gamut and anchored-linear
inputs require whole-image evaluation; strip options return `InvalidConfiguration`.

For example, linear BT.2020 with 1.0 representing 1000 nits:

```rust
use fast_ssim2::{compute_ssimulacra2, PixelFormat, PixelView};
use zenpixels::{DiffuseWhite, Primaries};

let source = [0.25_f32, 0.5, 0.75];
let distorted = [0.26_f32, 0.5, 0.74];
let descriptor = PixelFormat::RGBF32_LINEAR
    .with_primaries(Primaries::Bt2020)?
    .with_diffuse_white(DiffuseWhite::new(1000.0).unwrap());
let a = PixelView::new(bytemuck::cast_slice(&source), 1, 1, 12, &descriptor)?;
let b = PixelView::new(bytemuck::cast_slice(&distorted), 1, 1, 12, &descriptor)?;
assert!(compute_ssimulacra2(&a, &b)?.is_finite());
# Ok::<(), Box<dyn std::error::Error>>(())
```

The [native HDR guide](https://github.com/imazen/fast-ssim2/blob/main/docs/native-hdr.md)
covers sample units, layouts, alpha and caching.
The [native HDR parity record](https://github.com/imazen/fast-ssim2/blob/main/docs/native-hdr-parity.md)
records 5,505,024 exact frontend pixel comparisons and 264 exact x86-64 Linux
GNU score pairs against pinned Cloudinary SSIMULACRA2 2.1. Final f64 scores can
vary across platform math libraries even when frontend values match. The
compatibility target is that pinned Cloudinary build. The
[libjxl comparison](https://github.com/imazen/fast-ssim2/blob/main/docs/reference-spot-2026-10-26.md#explicit-hdr-metadata-control-2026-10-31)
separates legacy ICC inference from explicitly signaled PNG HDR; their CLI
outputs are not universally bit-identical.
The [performance review](https://github.com/imazen/fast-ssim2/blob/main/docs/native-hdr-performance-2026-10-26.md)
includes paired before/after timings, profiling and measurement limits.

### Deprecated PU21 variant (`hdr-pu`)

The deprecated `hdr-pu` feature retains `compute_ssimulacra2_pu` and
`compute_ssimulacra2_pu_with_config`, a separate PU21 encoding variant.
Use it when reproducing PU21 scores; ordinary native HDR scoring uses the
standard functions above. Switching between these paths changes the metric
and requires separate score baselines.
Its linear f32 samples remain absolute nits; PQ decodes to nits and HLG uses
a 1000-nit display. Primaries are consumed as supplied. Alpha composites on
20/200-nit backgrounds. PU21 scores are not interchangeable with native scores;
PU21 has no cached reference or strip API.

Enabling `hdr-pu` emits a Cargo build warning for local/path builds. Cargo
normally suppresses build-script warnings from registry/git dependencies;
both PU21 functions also carry Rust deprecation warnings at call sites.
Existing callers retaining PU21 baselines can explicitly allow `deprecated`
on those calls during migration. The feature and functions remain available.

## Features and limits

| Feature | Purpose |
|---|---|
| `imgref` | Forward `zenpixels/imgref` conversions |
| `rayon` | Parallel kernels and opt-in parallel strips |
| `zenpsy` | Zenpixels 0.6 frame views and ZenPsyAPI scoring, diffmaps, and patch sessions |
| `hdr-pu` | Deprecated PU21 score variant; native HDR needs no feature |
| `unstable-internals` | Development tools only; exposes kernels without an API stability guarantee |

No features are enabled by default. Runtime SIMD dispatch is available without
a feature flag. The MSRV is Rust 1.89.

Empty images are rejected. Images below 8×8 are reflect-padded, including strip
and cached paths. Original and padded sizes must fit `MAX_IMAGE_PIXELS`
(268,435,456 pixels). This is a pixel-count limit, not a memory budget; impose
smaller application limits where needed. Scoring allocations are infallible.

See [CHANGELOG.md](https://github.com/imazen/fast-ssim2/blob/main/CHANGELOG.md)
for migration from the released trait-based API, and
[benchmarks/README.md](https://github.com/imazen/fast-ssim2/blob/main/benchmarks/README.md)
for recorded benchmark methodology and results.

## Credits

This crate is a fork of [rust-av/ssimulacra2](https://github.com/rust-av/ssimulacra2)
(BSD-2-Clause) — thank you to the rust-av team for the original Rust
implementation. The SSIMULACRA2 metric itself was created by
[Cloudinary](https://github.com/cloudinary/ssimulacra2) (Jon Sneyers and
colleagues) and is maintained in [libjxl](https://github.com/libjxl/libjxl); all
credit for the algorithm and its calibration belongs to them.

**What this fork adds:** cross-platform SIMD acceleration (x86_64 / aarch64 /
wasm32 via [archmage](https://crates.io/crates/archmage)), a precomputed-reference
batch API, spatial maps, native HDR color conversion, strip processing for
intermediate buffers, cooperative cancellation, `imgref` support, and
`#![forbid(unsafe_code)]`.

## License & Support
**Imazen-Supported:** Tier 1 — Core Production · **API (Semver):** Settled

Sustainably maintained by [Imazen](https://www.imazen.io). Our business, for the last 15 years, has been entirely focused on providing reliable OSS libraries, tools, and imaging servers to developers. Need our dual-licensed `zen*` codecs or imaging servers in closed-source or SaaS projects? One [All Products Pack](https://www.imazen.io/pricing) commercial-permissive license covers all of them (starting at $1 for qualifying startups/OSS).

BSD-2-Clause, the same license as upstream
[rust-av/ssimulacra2](https://github.com/rust-av/ssimulacra2). See
[LICENSE](https://github.com/imazen/fast-ssim2/blob/main/LICENSE). The native HDR
color port also carries the bundled libjxl BSD-3-Clause
[notice](https://github.com/imazen/fast-ssim2/blob/main/fast-ssim2/LICENSE.libjxl).
The portable HLG power kernel carries Arm's MIT
[notice](https://github.com/imazen/fast-ssim2/blob/main/fast-ssim2/LICENSE.arm).

We are glad to release our improvements under the original BSD-2-Clause license
if upstream wants to take over maintenance of them — we would rather contribute
back than maintain a parallel codebase. Open an issue or reach out.

## Part of the Imazen Ecosystem

| | |
|:--|:--|
| **Codecs** ¹ | [zenjpeg] · [zenpng] · [zenwebp] · [zengif] · [zenavif] · [zenjxl] · [zenjxl-decoder] · [jxl-encoder] · [zenbitmaps] · [zentiff] · [ultrahdr] |
| Internals & compression | [rav1d-safe] · [zenavif-parse] · [zenavif-serialize] · [zenav1-svt] · [zenflate] · [zenzstd] · [zenhash] |
| Processing & color | [zenresize] · [zenquant] · [zenblend] · [zenfilters] · [zensally] · [zentone] · [zenpixels] · [zenpixels-convert] · [linear-srgb] · [garb] · [zenyuv] · [lcms] |
| Pipeline, metrics & ML | [zenpipe] · [zencodec] · [zencodecs] · [zenlayout] · [zennode] · [zenwasm] · [zensim] · [zensim-regress] · **fast-ssim2** · [butteraugli] · [zenanalyze] · [zenpredict] · [zenpicker] · [zenanalyze-api] · [imazen-26] |
| Rust foundations | [archmage] · [magetypes] · [magemath] · [enough] · [how-far] · [how-far-really] · [whereat] · [zenbench] · [winarm-cpufeatures] · [cargo-copter] · [cargo-read] |
| Products & catalog | [Imageflow] ([.NET][imageflow-dotnet] · [Node][imageflow-node] · [Go][imageflow-go]) · [Imageflow Server] · [ImageResizer] (C#) · [All 80+ crates & support tiers](https://www.imazen.io/open-source) · [All Products Pack](https://www.imazen.io/pricing) |

<sub>¹ 100% safe, pure-Rust codecs</sub>

[Imazen Open Source](https://www.imazen.io/open-source) · [All Products Pack ($1+)](https://www.imazen.io/pricing) · [@imazen](https://github.com/imazen) · [@lilith](https://github.com/lilith) · [lib.rs/~lilith](https://lib.rs/~lilith)

[zenjpeg]: https://github.com/imazen/zenjpeg
[zenpng]: https://github.com/imazen/zenpng
[zenwebp]: https://github.com/imazen/zenwebp
[zengif]: https://github.com/imazen/zengif
[zenavif]: https://github.com/imazen/zenavif
[zenjxl]: https://github.com/imazen/zenjxl
[zenjxl-decoder]: https://github.com/imazen/zenjxl-decoder
[jxl-encoder]: https://github.com/imazen/jxl-encoder
[zenbitmaps]: https://github.com/imazen/zenbitmaps
[zentiff]: https://github.com/imazen/zenextras
[ultrahdr]: https://github.com/imazen/ultrahdr
[rav1d-safe]: https://github.com/imazen/rav1d-safe
[zenavif-parse]: https://github.com/imazen/zenavif
[zenavif-serialize]: https://github.com/imazen/zenavif
[zenav1-svt]: https://github.com/imazen/zenav1-svt
[zenflate]: https://github.com/imazen/zenflate
[zenzstd]: https://github.com/imazen/zenzstd
[zenhash]: https://github.com/imazen/zenhash
[zenresize]: https://github.com/imazen/zenresize
[zenquant]: https://github.com/imazen/zenquant
[zenblend]: https://github.com/imazen/zenblend
[zenfilters]: https://github.com/imazen/zenpipe
[zensally]: https://github.com/imazen/zensally
[zentone]: https://github.com/imazen/zentone
[zenpixels]: https://github.com/imazen/zenpixels
[zenpixels-convert]: https://github.com/imazen/zenpixels
[linear-srgb]: https://github.com/imazen/linear-srgb
[garb]: https://github.com/imazen/garb
[zenyuv]: https://github.com/imazen/zenjpeg
[lcms]: https://github.com/imazen/lcms
[zenpipe]: https://github.com/imazen/zenpipe
[zencodec]: https://github.com/imazen/zencodec
[zencodecs]: https://github.com/imazen/zenpipe
[zenlayout]: https://github.com/imazen/zenpipe
[zennode]: https://github.com/imazen/zennode
[zenwasm]: https://github.com/imazen/zenwasm
[zensim]: https://github.com/imazen/zensim
[zensim-regress]: https://github.com/imazen/zensim
[butteraugli]: https://github.com/imazen/butteraugli
[zenanalyze]: https://github.com/imazen/zenanalyze
[zenpredict]: https://github.com/imazen/zenanalyze
[zenpicker]: https://github.com/imazen/zenanalyze
[zenanalyze-api]: https://github.com/imazen/zenanalyze
[imazen-26]: https://github.com/imazen/imazen-26
[archmage]: https://github.com/imazen/archmage
[magetypes]: https://github.com/imazen/archmage
[magemath]: https://github.com/imazen/archmage
[enough]: https://github.com/imazen/enough
[how-far]: https://github.com/imazen/how-far
[how-far-really]: https://github.com/imazen/how-far
[whereat]: https://github.com/lilith/whereat
[zenbench]: https://github.com/imazen/zenbench
[winarm-cpufeatures]: https://github.com/imazen/winarm-cpufeatures
[cargo-copter]: https://github.com/imazen/cargo-copter
[cargo-read]: https://github.com/imazen/cargo-read
[Imageflow]: https://github.com/imazen/imageflow
[Imageflow Server]: https://github.com/imazen/imageflow-dotnet-server
[ImageResizer]: https://github.com/imazen/resizer
[imageflow-dotnet]: https://github.com/imazen/imageflow-dotnet
[imageflow-node]: https://github.com/imazen/imageflow-node
[imageflow-go]: https://github.com/imazen/imageflow-go
