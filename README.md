# fast-ssim2 [![CI](https://img.shields.io/github/actions/workflow/status/imazen/fast-ssim2/ci.yml?style=flat-square&label=CI)](https://github.com/imazen/fast-ssim2/actions/workflows/ci.yml) [![crates.io](https://img.shields.io/crates/v/fast-ssim2?style=flat-square)](https://crates.io/crates/fast-ssim2) [![lib.rs](https://img.shields.io/crates/v/fast-ssim2?style=flat-square&label=lib.rs&color=blue)](https://lib.rs/crates/fast-ssim2) [![docs.rs](https://img.shields.io/docsrs/fast-ssim2?style=flat-square)](https://docs.rs/fast-ssim2) [![MSRV](https://img.shields.io/badge/MSRV-1.89-blue?style=flat-square)](https://doc.rust-lang.org/cargo/reference/manifest.html#the-rust-version-field) [![license](https://img.shields.io/crates/l/fast-ssim2?style=flat-square)](#license)

Fast SIMD-accelerated [SSIMULACRA2](https://github.com/cloudinary/ssimulacra2)
image quality scoring in safe Rust. Compare two images, or cache a reference
for repeated comparisons. Runtime dispatch selects SIMD where available;
`SimdImpl::Scalar` selects the scalar kernels.

**SDR and native HDR use the same API.** PQ, HLG and linear f32 HDR work with
ordinary comparisons, cached references and spatial maps, without an HDR
feature flag. The deprecated `hdr-pu` feature selects a separate PU21 scoring
variant.

## Compare images

Inputs are borrowed `PixelSlice` views. The descriptor declares the pixel
layout and color semantics; stride is **bytes per row**, including padding.
Dimensions are `u32`; stride is `usize`. Both images must have the same original
width and height, even when they are smaller than 8×8.

```rust
use fast_ssim2::{PixelDescriptor, PixelSlice, compute_ssimulacra2};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let (width, height) = (16u32, 16u32);
    let source_bytes = vec![128u8; width as usize * height as usize * 3];
    let distorted_bytes = vec![120u8; source_bytes.len()];
    let stride = width as usize * 3;
    let source = PixelSlice::new(
        &source_bytes, width, height, stride, PixelDescriptor::RGB8_SRGB,
    )?;
    let distorted = PixelSlice::new(
        &distorted_bytes, width, height, stride, PixelDescriptor::RGB8_SRGB,
    )?;
    let score = compute_ssimulacra2(&source, &distorted)?;
    println!("SSIMULACRA2: {score}");
    Ok(())
}
```

Higher scores indicate closer agreement. Identical images score 100; severe
distortions can produce negative scores. Scores are not percentages, and a
single threshold does not guarantee that a difference is invisible.

`PixelBuffer` owners pass `&buffer.as_slice()`. With the `imgref` feature,
`zenpixels` provides conversions from supported `imgref`/`rgb` pixel types.
Raw interleaved bytes need no intermediate pixel vector.

## Configure a comparison

`Ssimulacra2Config` combines backend selection, strip options, cancellation, and optional progress.
The default uses SIMD dispatch and full-image reference-order evaluation.
`SimdImpl::Scalar` and `SimdImpl::Simd` select kernels with identical scores;
`Ssimulacra2Config::simd()` is shorthand for `default()`. SIMD currently
dispatches to AVX2/FMA, NEON, WASM SIMD128 or a scalar fallback.

Reference compatibility depends on input conversion and the oracle build.
The [Cloudinary/libjxl spot test](https://github.com/imazen/fast-ssim2/blob/main/docs/reference-spot-2026-10-26.md) records
their measured HDR differences and the default path's coverage.

`with_pulse(&dyn how_far::Pulse)` reports exact completed-scale totals during
reference preparation and cached full/map/region comparisons. Legacy whole-image one-shot
and cached strip paths report one completed comparison. Phase owners plan before work;
only their leaf handles report counts, and paced counters flush before success.
Observers with `may_report() == false` bypass all native phase planning, including
cancellable borrowed `StopOnly` observers. `with_stop` remains allocation-free
and accepts non-static borrowed stop policies. The last `with_stop`/`with_pulse`
call selects the observer; both cancellation and timeout reasons are preserved.

Builders retain the other options. Configuration and error types are
non-exhaustive so callers can adopt future additions without exhaustive matches
or struct literals.

```rust
use fast_ssim2::{
    PixelDescriptor, PixelSlice, SimdImpl, Ssimulacra2Config, StripConfig,
    compute_ssimulacra2_with_config,
};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let pixels = vec![128u8; 16 * 16 * 3];
    let image = PixelSlice::new(&pixels, 16, 16, 48, PixelDescriptor::RGB8_SRGB)?;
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

Strip processing reduces the size of intermediate blur and metric buffers.
**It is not a streaming input API:** input conversion still materializes
whole-image buffers, and cached comparisons retain the full reference pyramid.
Total memory therefore still includes terms proportional to image size.
Strip boundaries and reduction order can change the score slightly; use
whole-image mode when exact agreement with that mode is required. Increasing
the halo trades more work for smaller boundary effects.

Parallel strips require `rayon` and explicit
`StripConfig::with_parallel_strips(true)`. Without the feature this option
returns `InvalidConfiguration`. Parallel processing runs up to eight strips at
once and increases intermediate memory use. Results merge in fixed strip order.

## Reuse a reference

```rust
use fast_ssim2::{PixelDescriptor, PixelSlice, Ssimulacra2Reference};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let source_bytes = vec![128u8; 16 * 16 * 3];
    let source = PixelSlice::new(&source_bytes, 16, 16, 48, PixelDescriptor::RGB8_SRGB)?;
    let reference = Ssimulacra2Reference::new(&source)?;
    for value in [120u8, 124, 128] {
        let bytes = vec![value; source_bytes.len()];
        let distorted = PixelSlice::new(&bytes, 16, 16, 48, PixelDescriptor::RGB8_SRGB)?;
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
The descriptor-driven comparisons allocate temporary storage. Native opaque
linear-sRGB planes can reuse candidate scratch:

```rust
use fast_ssim2::{LinearRgbPlanes, Ssimulacra2Reference, Ssimulacra2Scratch};

let planes = [vec![0.2f32; 64 * 64], vec![0.4; 64 * 64], vec![0.6; 64 * 64]];
let source = LinearRgbPlanes::new(
    planes.each_ref().map(Vec::as_slice), 64, 64, [64; 3],
)?;
let reference = Ssimulacra2Reference::new_linear_planes(source)?;
let mut scratch = Ssimulacra2Scratch::default();
let score = reference.compare_linear_planes(source, &mut scratch)?;
assert_eq!(score, 100.0);
scratch.release();
# Ok::<(), fast_ssim2::Ssimulacra2Error>(())
```

Strides are **f32 samples per row**, independently specified for R/G/B.
Only active samples must be finite; padding may contain NaNs. This path requires
at least 8×8 pixels and performs no interleaved RGB/RGBA packing or color
conversion. Values are SDR linear sRGB, with 1.0 representing SDR white.

`compare_region_linear_planes((x, y, width, height), candidate, scratch)`
borrows the parent's cached XYB, mean and variance at `(x >> s, y >> s)` for
each active scale. It allocates no crop reference and recomputes no reference
statistics. Regions must be at least 8×8; origins and extents must align to
`2^(active_scales - 1)`, except extents reaching the parent's right/bottom edge.
Candidate blurs have region-local boundaries while reference statistics retain
parent context. Scores therefore differ from freshly prepared crop scores.
Use one scratch per worker to compare regions concurrently on a shared cache.

With `zenpsy`, `fast_ssim2::zenpsy::Ssimulacra2` implements `Metric`,
`PrepareReference`, `WarmReference` and parent-cache `PrepareRegion` from the
pinned `zenpsy-api` dependency. It admits opaque RGB8 sRGB or linear RGBF32
(packed or three full-resolution planes), requires 8×8, refuses pending
orientation, and honors cancellation and pixel/thread ceilings. Score-only
requests omit diagnostic planes. The primary map is `diffmap`; exact component
keys are `scale{s}.{ssim|artifact|detail_lost}.{x|y|b}`, for attainable scales
only (the existing lagging scale gate). Maps retain their native scale grid.
With `rayon`, the adapter retains native kernel parallelism. An explicit worker
ceiling selects a local pool of that size, including a one-worker ceiling. Reference memory estimates include the owned pyramid;
region evaluators borrow it and allocate only candidate scratch.

## Spatial maps

SSIMULACRA2 has no single per-pixel score map. `compute_ssimulacra2_maps`
returns the per-pixel terms the score pools: for each pyramid scale (finest
first) and positive-XYB channel, `max(0, 1 - SSIM)`, edge artifact and edge
detail lost. The score takes the mean and the 4-norm of each term over its
scale, then a weighted sum and a nonlinear transform. The returned score is
bit-identical to `compute_ssimulacra2_with_config` with the same configuration.

```rust
use fast_ssim2::{PixelDescriptor, PixelSlice, compute_ssimulacra2_maps};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let a: Vec<u8> = (0..32 * 32 * 3).map(|i| (i * 7 % 251) as u8).collect();
    let mut b = a.clone();
    b[3 * (16 * 32 + 16)] ^= 0x40; // one changed pixel
    let source = PixelSlice::new(&a, 32, 32, 96, PixelDescriptor::RGB8_SRGB)?;
    let distorted = PixelSlice::new(&b, 32, 32, 96, PixelDescriptor::RGB8_SRGB)?;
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
use fast_ssim2::{PixelDescriptor, PixelSlice, Ssimulacra2Config, compute_ssimulacra2_with_config};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let bytes = vec![128u8; 16 * 16 * 3];
    let image = PixelSlice::new(&bytes, 16, 16, 48, PixelDescriptor::RGB8_SRGB)?;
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
native HDR without a feature flag: PQ/HLG in u8/u16/f32, and linear f32 with
BT.709, BT.2020 or Display P3 primaries. They keep the reference's cube-root
XYB encoding and weights. Signal range must be full; RGB/RGBA, BGRX/BGRA u8,
and grayscale layouts support padded rows.

Linear samples are relative to a luminance anchor. Defaults match the pinned
C++ reference: 255 nits for linear, 10000 for PQ, and 1000 for HLG. Set
`PixelSlice::with_diffuse_white(zenpixels::DiffuseWhite::new(nits))` to state
the luminance represented by linear 1.0, or the HLG display peak. For absolute
linear nits, use an anchor of 1.0. Linear values above 1 and negative
gamut-conversion results are retained. PQ/HLG, wide-gamut and anchored-linear
inputs require whole-image evaluation; strip options return `InvalidConfiguration`.

For example, linear BT.2020 with 1.0 representing 1000 nits:

```rust
use fast_ssim2::{compute_ssimulacra2, PixelDescriptor, PixelSlice};
use zenpixels::{ColorPrimaries, DiffuseWhite};

let source = [0.25_f32, 0.5, 0.75];
let distorted = [0.26_f32, 0.5, 0.74];
let descriptor = PixelDescriptor::RGBF32_LINEAR
    .with_primaries(ColorPrimaries::Bt2020);
let a = PixelSlice::new(bytemuck::cast_slice(&source), 1, 1, 12, descriptor)?
    .with_diffuse_white(DiffuseWhite::new(1000.0));
let b = PixelSlice::new(bytemuck::cast_slice(&distorted), 1, 1, 12, descriptor)?
    .with_diffuse_white(DiffuseWhite::new(1000.0));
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
| `zenpsy` | Opt-in zenpsy-api adapter with owned references and borrowed regions |
| `imgref` | Forward `zenpixels/imgref` conversions |
| `rayon` | Parallel kernels and opt-in parallel strips |
| `hdr-pu` | Deprecated PU21 score variant; native HDR needs no feature |
| `unstable-internals` | Development tools only; exposes kernels without an API stability guarantee |

No features are enabled by default. Runtime SIMD dispatch is available without
a feature flag. The MSRV is Rust 1.89.

Empty images are rejected. Images below 8×8 are reflect-padded, including strip
and cached paths. Original and padded sizes must fit `MAX_IMAGE_PIXELS`
(268,435,456 pixels). This is a pixel-count limit, not a memory budget; impose
smaller application limits where needed. The descriptor-driven pipeline retains infallible internal allocations; native planar input and reusable scratch reservations are fallible.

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

## License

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

## Image tech I maintain

| | |
|:--|:--|
| **Codecs** ¹ | [zenjpeg] · [zenpng] · [zenwebp] · [zengif] · [zenavif] · [zenjxl] · [zenbitmaps] · [heic] · [zentiff] · [zenpdf] · [zensvg] · [zenjp2] · [zenraw] · [ultrahdr] |
| Codec internals | [zenjxl-decoder] · [jxl-encoder] · [zenrav1e] · [rav1d-safe] · [zenavif-parse] · [zenavif-serialize] |
| Compression | [zenflate] · [zenzop] · [zenzstd] |
| Processing | [zenresize] · [zenquant] · [zenblend] · [zenfilters] · [zensally] · [zentone] |
| Pixels & color | [zenpixels] · [zenpixels-convert] · [linear-srgb] · [garb] |
| Pipeline & framework | [zenpipe] · [zencodec] · [zencodecs] · [zenlayout] · [zennode] · [zenwasm] · [zentract] |
| Metrics | [zensim] · **fast-ssim2** · [butteraugli] · [zenmetrics] · [resamplescope-rs] |
| Pickers & ML | [zenanalyze] · [zenpredict] · [zenpicker] |
| Products | [Imageflow] image engine ([.NET][imageflow-dotnet] · [Node][imageflow-node] · [Go][imageflow-go]) · [Imageflow Server] · [ImageResizer] (C#) |

<sub>¹ pure-Rust, `#![forbid(unsafe_code)]` codecs, as of 2026</sub>

### General Rust awesomeness

[zenbench] · [archmage] · [magetypes] · [enough] · [whereat] · [cargo-copter]

[Open source](https://www.imazen.io/open-source) · [@imazen](https://github.com/imazen) · [@lilith](https://github.com/lilith) · [lib.rs/~lilith](https://lib.rs/~lilith)

[zenjpeg]: https://github.com/imazen/zenjpeg
[zenpng]: https://github.com/imazen/zenpng
[zenwebp]: https://github.com/imazen/zenwebp
[zengif]: https://github.com/imazen/zengif
[zenavif]: https://github.com/imazen/zenavif
[zenjxl]: https://github.com/imazen/zenjxl
[zenbitmaps]: https://github.com/imazen/zenbitmaps
[heic]: https://github.com/imazen/heic
[zentiff]: https://github.com/imazen/zentiff
[zenpdf]: https://github.com/imazen/zenpdf
[zensvg]: https://github.com/imazen/zenextras
[zenjp2]: https://github.com/imazen/zenextras
[zenraw]: https://github.com/imazen/zenraw
[ultrahdr]: https://github.com/imazen/ultrahdr
[zenjxl-decoder]: https://github.com/imazen/zenjxl-decoder
[jxl-encoder]: https://github.com/imazen/jxl-encoder
[zenrav1e]: https://github.com/imazen/zenrav1e
[rav1d-safe]: https://github.com/imazen/rav1d-safe
[zenavif-parse]: https://github.com/imazen/zenavif-parse
[zenavif-serialize]: https://github.com/imazen/zenavif-serialize
[zenflate]: https://github.com/imazen/zenflate
[zenzop]: https://github.com/imazen/zenzop
[zenzstd]: https://github.com/imazen/zenzstd
[zenresize]: https://github.com/imazen/zenresize
[zenquant]: https://github.com/imazen/zenquant
[zenblend]: https://github.com/imazen/zenblend
[zenfilters]: https://github.com/imazen/zenfilters
[zensally]: https://github.com/imazen/zensally
[zentone]: https://github.com/imazen/zentone
[zenpixels]: https://github.com/imazen/zenpixels
[zenpixels-convert]: https://github.com/imazen/zenpixels
[linear-srgb]: https://github.com/imazen/linear-srgb
[garb]: https://github.com/imazen/garb
[zenpipe]: https://github.com/imazen/zenpipe
[zencodec]: https://github.com/imazen/zencodec
[zencodecs]: https://github.com/imazen/zencodecs
[zenlayout]: https://github.com/imazen/zenlayout
[zennode]: https://github.com/imazen/zennode
[zenwasm]: https://github.com/imazen/zenwasm
[zentract]: https://github.com/imazen/zentract
[zensim]: https://github.com/imazen/zensim
[butteraugli]: https://github.com/imazen/butteraugli
[zenmetrics]: https://github.com/imazen/zenmetrics
[resamplescope-rs]: https://github.com/imazen/resamplescope-rs
[zenanalyze]: https://github.com/imazen/zenanalyze
[zenpredict]: https://github.com/imazen/zenanalyze
[zenpicker]: https://github.com/imazen/zenanalyze
[zenbench]: https://github.com/imazen/zenbench
[archmage]: https://github.com/imazen/archmage
[magetypes]: https://github.com/imazen/archmage
[enough]: https://github.com/imazen/enough
[whereat]: https://github.com/lilith/whereat
[cargo-copter]: https://github.com/imazen/cargo-copter
[Imageflow]: https://github.com/imazen/imageflow
[Imageflow Server]: https://github.com/imazen/imageflow-dotnet-server
[ImageResizer]: https://github.com/imazen/resizer
[imageflow-dotnet]: https://github.com/imazen/imageflow-dotnet
[imageflow-node]: https://github.com/imazen/imageflow-node
[imageflow-go]: https://github.com/imazen/imageflow-go
[`enough::Unstoppable`]: https://docs.rs/enough/latest/enough/struct.Unstoppable.html
[`Ssimulacra2Error::Cancelled`]: https://docs.rs/fast-ssim2/latest/fast_ssim2/enum.Ssimulacra2Error.html#variant.Cancelled
