# Changelog

[![commits since latest release](https://img.shields.io/github/commits-since/imazen/fast-ssim2/latest?style=flat-square)](https://github.com/imazen/fast-ssim2/releases)
## [Unreleased]

### QUEUED BREAKING CHANGES

## [0.10.2] - Unreleased

### Added
- Upgrade optional `zenpsy-api` dependency and `zenpsy-testkit` dev-dependency to `0.1.3`.
- Implement `StagedPatchSession` (`as_staged`, `as_staged_mut`, `stage_patch`, `commit_staged`, `discard_staged`, `has_staged`) and native checkpoint/rollback `PatchSession::try_patch` on `Ssimulacra2PatchSession`, avoiding redundant recomputation on commit with zero steady-state heap allocations. Native `try_patch` speeds up committed patches (~25–35% faster) at the cost of ~1.5–2× higher reject latency; callers with reject-heavy single-probe loops can use read-only `with_probe_patch`.
- Implement `WarmReference::evaluate_shared(&self)` on `PreparedSsimulacra2` and `Ssimulacra2Region` for concurrent read-only evaluation against a shared prepared reference.
- Declare `Metric::preferred_input_format() -> InputFormatPreference::LinearRgbF32Planar` on `Ssimulacra2`. (`PreparedSsimulacra2::region_alignment_pixels` stays `None` because valid tile alignment depends on the region's own scale depth, keeping 8×8 and 16×16 tiles accepted on `>= 128×128` frames while `validate_region` rejects misaligned tiles with `ErrorKind::InvalidInput`.)
- Native Cloudinary SSIMULACRA2 2.1 HDR (PQ, scene-referred HLG, anchored linear RGB, grayscale PQ) and SDR Display P3 / BT.2020 color routing in the `zenpsy` adapter (`#23`, `#24`).
- Support `MapRequest::NamedSet` and `skip_scores` map-only evaluation in the `zenpsy` adapter (`#22`).

### Changed
- Reuse allocated `IncrementalState` multi-scale planes and filter ring buffers in place during non-cancellable `Ssimulacra2PatchSession::reset_candidate` with zero extra full-frame scratch, preserving atomic state on cancellation (and on allocation failure during non-cancellable score-only resets and map-bearing patch updates).
- Reserve exact checkpoint capacity (`try_reserve_exact`) for undo and staged-best checkpoints and account for both (plus row propagation scratch) in `Ssimulacra2PatchSession::plan_patch` upper bounds, plus account for the local assessment in cold lending resource plans.

### Fixed
- Match the full-frame odd-width right-edge downsampler (`(a + b) * 0.5`) inside incremental `propagate_from_scale0` and `eval_patch_inner`, eliminating near-identity score drift on full-frame patches for frames whose width is odd at any pyramid scale (such as `33×150`, `137×113`, and `130×128`).
- Check cooperative cancellation (`Stop`) inside incremental patch propagation (`try_patch`, `stage_patch`, `apply_patch`, `with_apply_patch`) and roll back atomically on cancellation, allocation failure, or callback unwind.
- Reject HDR static metadata on SDR Display P3 and BT.2020 frames consistently across resource planning and evaluation (`#25`).
- Validate out-of-bounds and empty patch rectangles on `Ssimulacra2PatchSession` before clamping, returning `ErrorKind::DimensionMismatch` cleanly.
- Bound cold metric runtime residency and switch CI CodeQL analysis to the supported Rust build mode.

## [0.10.1] - 2026-12-14

### Added
- Exact closed-form pre-allocation resource planning for the `zenpsy` adapter (`Metric::plan_resources`, `PrepareReference::plan_prepare`, `WarmReference::plan_eval` on `PreparedSsimulacra2` and `Ssimulacra2Region`, `PrepareRegion::plan_region`, `PreparePatchSession::plan_patch_session`, and `PatchSession::plan_patch`), modeling exact pyramid, scratch, incremental-state, unpack, and output heap footprints on both 64-bit and 32-bit WASM targets.
- `zenpsy-api 0.1.1` scalar and spatial-map semantics metadata:
  - `"ssimulacra2"` declares `ScoreScale::Psychophysical` (`Direction::Higher`, `perfect = 100.0`).
  - `"ssimulacra2.weighted_sum"` declares `ScoreScale::LinearEnergy` (`Direction::Lower`, `perfect = 0.0`).
  - `"diffmap"` declares `ScoreScale::LinearEnergy`, `MapNormalization::AdditiveShare` (Euler per-pixel attribution shares summing to `ssimulacra2.weighted_sum`), and `SpatialPooling::Mean`.
- `WarmReference::score_specs` and `WarmReference::map_specs` implementations on `PreparedSsimulacra2` and `Ssimulacra2Region`.

### Changed
- Upgrade optional `zenpsy-api` dependency and `zenpsy-testkit` dev-dependency from `0.1.0` to `0.1.1` (all crates resolved from crates.io).
- Tighten `build_assessment` map `Vec` initial capacity to exact size (bit-identical outputs, zero numeric change).
- Expand `zenpsy_conformance` with `zenpsy-testkit` resource-planning conformance checks (`check_resource_plan`, `check_prepared_resource_plan`, `check_region_resource_plan`, `check_patch_resource_plan`, `check_erased_resource_plan`), `check_map_semantics`, and explicit score-scale / `AdditiveShare` metadata assertions.
- Trigger full cross-platform CI on release tags (`v*`, `*-v*`) in `.github/workflows/ci.yml`.

## [0.10.0] - 2026-12-10

### Breaking Changes

- Migrate all public pixel inputs to `zenpixels 0.6`: replace `PixelSlice`, `PixelBuffer`, and `PixelDescriptor` with `PixelView`, `PixelBuf`, and `PixelFormat`. Borrow owned pixels with `as_view()` or wrap typed images with `PixelView::from_imgref` and an explicit color space.
- Attach native HDR luminance anchors to `PixelFormat` with `with_diffuse_white`. Native HLG scoring accepts scene-referred HLG (`HlgMode::Scene`) and rejects display-referred HLG and non-identity orientation.
- Refuse custom CIE primaries (`ColorSpace::RgbCustom`), non-RGB/Gray color spaces, and custom `diffuse_white` on SDR sRGB inputs with `UnsupportedInput` instead of silently assuming BT.709 / default SDR white.

### Added
- Incremental SSIMULACRA2 (`fast_ssim2::incremental`) for linear RGB frames, with zero-allocation speculative patch probes (`eval_patch`), checkpoint/rollback, and per-pixel Euler-weighted error maps.
- Opt-in `zenpsy` feature exposing `fast_ssim2::zenpsy::Ssimulacra2` (`zenpsy-api 0.1`): full-frame scoring, prepared references, opt-in `"diffmap"` spatial error attribution, zero-copy borrowed parent-cache region evaluation (`PrepareRegion` / `Ssimulacra2Region`), and stateful patch sessions (`PreparePatchSession` / `Ssimulacra2PatchSession`) with zero steady-state allocations on lending paths.
- Independent-stride planar linear-RGB scoring (`LinearRgbPlanes`, `Ssimulacra2Scratch`), parent-cache aligned region comparisons (`compare_region_linear_planes*`), and scoped `how-far` progress (`Ssimulacra2Config::with_pulse`).

### Performance & Zero-Copy
- Linearize directly from `PixelView::row` (packed, strided, and banded views) in a single pass with inline unpremultiplication and sub-8px reflect padding, eliminating intermediate whole-image `EncodedSrgb`, `NativeInput`, alpha, and `reflect_padded` allocations and making strip evaluation stream directly from the caller's view.
- Reuse internal scratch across `PreparedSsimulacra2::evaluate` and `with_evaluation` (for both score-only and `"diffmap"` requests) and borrow independently strided scale-0 planar inputs zero-copy.
- Remove a dead 3-plane allocation in non-rayon `dist_scales`, avoid deep-cloning blurred planes out of rayon results in `ref_scales`/`dist_scales`, and skip wasted downsampling on the final pyramid scale.
- Eliminate full-image buffer copies in `fast-ssim2-cli` image and video paths, gate `yuvxyb` behind the `video` feature, and avoid poisoning mutex locks.

### Changed
- Upgrade `archmage` and `magetypes` to `0.9.33`, `enough` / `almost-enough` to `0.4.5`, `linear-srgb` to `0.6.12`, `thiserror` to `2.0.21`, and `zenbench` to `0.1.12`.
- Keep development fixtures, tests, examples, benches, and docs out of the published `.crate` archive.
- Refresh `docs/public-api` snapshots and fix `clippy::needless_range_loop` in `examples/photo_parity.rs`.

### Fixed
- Pass `CROSS_CONTAINER_OPTS: --security-opt seccomp=unconfined` on the `i686` CI job.
- Map all `Ssimulacra2Error` variants accurately in `zenpsy` error classification and check cancellation inside incremental full-frame comparisons.
- Pin the dev-only `zenjpeg` test oracle to its `zencodec 0.1` + `IdctMethod::Libjpeg` commit so CI resolves cleanly alongside `zencodec 0.2`.

## [0.9.1] - 2026-10-31

### Deprecated
- `hdr-pu`, `compute_ssimulacra2_pu` and `compute_ssimulacra2_pu_with_config`: native HDR uses the standard APIs without the feature; PU21 remains available with its existing score definition. Local/path builds warn on feature enablement and callers receive Rust deprecation warnings (49c93ea).

### Added
- Native PQ/HLG and linear HDR through the existing comparison, cached-reference and spatial-map APIs, with BT.709/BT.2020/Display P3 conversion and explicit luminance anchors; native HDR frontends require whole-image evaluation (48ceb607).
- `compute_ssimulacra2_maps` / `compute_ssimulacra2_maps_with_config` with `Ssimulacra2Maps` / `Ssimulacra2ScaleMaps`: the per-scale, per-channel SSIM-error, edge-artifact and detail-lost terms the score pools. Opt-in; the score is bit-identical to the score-only path. Strip evaluation is refused for maps (242497f).
- `Ssimulacra2Reference::compare_with_maps` / `compare_with_maps_with_config`: the same maps against a cached reference, bit-identical to the cold path (encoded, sub-8, alpha and linear inputs; both kernels). `Ssimulacra2Maps::diffmap`: one full-resolution map whose per-pixel shares decompose the score's weighted L1/L4 aggregates, so its mean is the weighted sum the score transforms (score rebuilt from the mean within 8.3e-8 on four fixtures). `Ssimulacra2Maps` gains `width`/`height` (input size) (242497f).
- `VERSION`, the crate version, for score provenance (242497f).

### Fixed
- Preserve pinned HLG grayscale power rounding on macOS ARM with a private portable kernel (6812c696).
- Composite linear alpha in its input domain before color conversion (48ceb607).
- Match the reference's separately rounded SSIM mean-error multiply/subtract; some SDR, native HDR and PU21 scores change in their low bits (14c78a68).
- Preserve native HDR signed-zero behavior and reject alpha metadata on layouts without stored alpha channels (3bb5a557).

### Changed
- Document pinned Cloudinary native HDR compatibility and libjxl ICC/cICP interpretation differences with controlled, unchanged-pixel comparisons (d5f2f09).
- Decode grayscale HLG once before RGB expansion, preserving the reference's bits (ce735008).
- Retain the bundled libjxl BSD-3-Clause notice for the HDR color port and record the combined package license expression (83bec0c0).

## [0.9.0] - 2026-10-12

Published from the `v0.9.0-release` tag. The earlier `v0.9.0` GitHub tag
remains as a historical development snapshot; it was not published to crates.io.

### Breaking changes

- Replace the released input traits and entry-point variants with `PixelSlice` and config-driven calls (7fc0e6be).
- Make configuration structs non-exhaustive and gate kernel access behind `unstable-internals` (6db4ac0b).

### Migration guide

**Inputs.** Everything takes `&PixelSlice<'_>` (borrowed, self-describing: bytes + dims + stride + `PixelDescriptor`).

| 0.8.2 / earlier development API | 0.9.0 API |
|---|---|
| `imgref::ImgRef<[u8;3]>` | `PixelSlice::new(&bytes, w, h, w*3, PixelDescriptor::RGB8_SRGB)` or `PixelSlice::from(img)` (imgref feature → `zenpixels/imgref`, rgb-crate pixels) |
| `yuvxyb::Rgb<f32>` | `PixelSlice`/`PixelBuffer` + `RGBF32.with_transfer(TransferFunction::Srgb)` — or quantize to u8 for the bit-exact LUT path |
| `yuvxyb::LinearRgb` / `LinearRgbImage` | `PixelBuffer` + `RGBF32_LINEAR` |
| `yuvxyb::Yuv` | decode to linear RGB upstream (yuvxyb/zenpixels-convert), pass linear f32 |

`ToLinearRgb`, `LinearRgbImage`, `LinearRgbImageError`, `LinearRgbConversionFailed`, the `yuvxyb`/`yuvxyb-math` deps, and the `srgb_*_to_linear` re-exports are gone (use `linear_srgb::default::*` directly).

**Calls.** The `_with_stop` / `_strip*` matrix collapsed into `Ssimulacra2Config`:

| 0.8.2 / earlier development API | 0.9.0 API |
|---|---|
| `compute_ssimulacra2_with_stop(a, b, stop)` | `compute_ssimulacra2_with_config(a, b, &Ssimulacra2Config::default().with_stop(&stop))` |
| `compute_ssimulacra2_strip(a, b, h)` | `compute_ssimulacra2_with_config(a, b, &Ssimulacra2Config::strips(h))` |
| `compute_ssimulacra2_strip_with_config(...)` | `Ssimulacra2Config::default().with_strip(StripConfig::new(h))` |
| `ref.compare_with_stop(d, stop)` | `ref.compare_with_config(d, &cfg.with_stop(&stop))` |
| `ref.compare_strip(d, h)` / `compare_strip_with_*` | `ref.compare_with_config(d, &Ssimulacra2Config::strips(h))` |
| `compute_frame_ssimulacra2*` (deprecated) | removed — decode to `RGBF32_LINEAR` upstream |

`StripConfig` (renamed from `Ssimulacra2StripConfig`) is flattened: `strip_height`, `halo_rows`, `parallel_strips` — `inner` config moves to the outer `Ssimulacra2Config::impl_type`.

**Removed types/variants.** `Fidelity` (+`official`/`precise`/`with_fidelity`/`UnsupportedFidelity`), `Ssimulacra2Reference::{new_precise,new_official,is_official,compare_with,compare_with_and_stop}`, `CompareContext`, `ScalePlanesView`. One engine now — the bit-exact port; `SimdImpl::{Scalar,Simd}` picks kernels (outputs bit-identical).

**Descriptor gating.** PQ/HLG transfers, narrow signal range, non-BT.709 primaries, and unmapped layouts error with `Ssimulacra2Error::UnsupportedInput` instead of being silently mis-scored — convert via `zenpixels-convert` upstream, or use the PU21 path (`hdr-pu`).

### Added
- `zenpixels` mandatory dep; `PixelSlice`/`PixelBuffer`/`PixelDescriptor`/`TransferFunction` re-exported. (7fc0e6be)
- `Ssimulacra2Config::{strip, stop}` + `StripConfig`; `Ssimulacra2Config::strips(h)` / `.with_stop(&token)` conveniences. (7fc0e6be)
- Alpha everywhere: RGBA/BGRA/RGBX/BGRX/GrayA layouts; premultiplied alpha un-multiplied on ingest; straight alpha composited onto the reference's 0.1/0.9 dual backgrounds — including cached (`Ssimulacra2Reference`) and linear-f32 inputs. (7fc0e6be)
- `hdr-pu` feature: `compute_ssimulacra2_pu` — PU21 `banding_glare` replaces the cube-root on absolute-nits planes. Accepts `Linear` f32 (cd/m²) plus `Pq`/`Hlg` u8/u16/f32 descriptors (EOTF-decoded internally; BT.2100 system-gamma 1.2 at a 1000-nit display for HLG). Scores are not comparable to SDR scores. Alpha composites at 20/200 cd/m². (7fc0e6be)
- `Ssimulacra2Error::{Cancelled, UnsupportedInput}`; `Ssimulacra2Error` is `#[non_exhaustive]`. (7fc0e6be)

### Changed
- `pipeline` module is private by default and exposed by `unstable-internals` for conformance tooling — internals are version-locked and unstable. `XybFlavor::{CubeRootHi,CubeRootLo}` exist as divergence-probe knobs only (measured: no scoring benefit; the near-99 flat-field sawtooth is structural LUT-step geometry, not cbrt error — see `examples/flat_probe.rs`).
- `ssimulacra2_bin` keeps `yuvxyb` (it owns YUV decode → linear); library is yuvxyb-free.


### Fixed
- Restore strict Rust 1.99 lint compatibility and require magetypes 0.9.30 (60fa136).
- Preserve fused SIMD arithmetic on WASM and scalar emulation without relaxing conformance assertions (ced2337a).
- Cancellation polling now reaches inside the pipeline's expensive passes — the `stop` token is checked between row chunks in `linearize`/`composite_linear`, per channel and between row/column blocks in the recursive-Gaussian blurs (scalar and SIMD), between pixel chunks in the fused SSIM/edge-diff maps, and at every scale-loop boundary. Measured on a 2048×2048 RGB8 pair: worst inter-poll gap 456 ms → 26 ms, score bit-identical. Checks sit outside per-pixel loops and behind `Stop::may_stop()` (`Option<&dyn Stop>`), so `Unstoppable` stays free of vtable calls.
- Decode HDR RGB channel sizes, BGR order, strided alpha, and premultiplied grayscale correctly (5ce7dbd6).
- Reject original dimension mismatches before padding, honor cached backend/cancellation options, and reject unsupported options (6db4ac0b).
- Composite HDR backgrounds in nits and use both backgrounds when only the distorted image has alpha (6db4ac0b).
- Expand integer grayscale correctly and preserve RGB8 conversion for fully opaque RGBA8 pixels (6db4ac0b).

Previous-engine development measurements and implementation notes are preserved
in [the historical record](docs/history/pre-pixelslice-development.md).

## Historical development snapshot - 2026-08-31

`fast-ssim2-cli` goes to **0.6.1** in the same commit. Its own surface — the `image <source> <distorted>` command and the score it prints — is unchanged, so it takes a patch bump, not a leading-digit one; only its `fast-ssim2` requirement moved (`0.8` → `0.9.0`).

### Removed

- **`compute_frame_ssimulacra2` and `compute_frame_ssimulacra2_with_config`** (deprecated since 0.8.0). Migration: `compute_ssimulacra2` / `compute_ssimulacra2_with_config`, which take `ToLinearRgb` inputs — including `Yuv`, which is new in this release (see below) (4e5d42c)

  One consumer in the zen workspace calls them: `zenjpeg/tests/bundled/edge_tile_ssim2_comparison.rs`, in a `#[ignore]`d test behind `#[allow(deprecated)]`. It is **not broken by this release** — zenjpeg requires `fast-ssim2 = "0.8.0"`, which does not resolve to 0.9.0 — but it will need one line changed whenever that requirement is widened: it passes two `LinearRgbImage`s, which implement `ToLinearRgb`, so `compute_frame_ssimulacra2(a, b)` becomes `compute_ssimulacra2(a, b)` and the `#[allow(deprecated)]` goes. (An earlier ablation report said no workspace consumer used them; that was wrong.)

  Three workspace crates depend on this one by **path**, so they compile against 0.9.0 with no version bump: `codec-eval/crates/codec-iter`, `zenmetrics/crates/zenmetrics-cli`, and `glassa`. None of them call the removed functions or implement `ToLinearRgb` — a `grep` over `~/work` finds no `ToLinearRgb` implementor outside this repo at all — so the break reaches nothing.

### Changed

- **BREAKING: `ToLinearRgb` conversion is fallible.** The required method is now `try_to_linear_rgb(&self) -> Result<LinearRgbImage, Ssimulacra2Error>`, and the provided buffer-reusing method is `try_into_linear_rgb(self)`. `to_linear_rgb` / `into_linear_rgb` are gone; **no infallible convenience method replaces them**, because a panicking provided method on a trait whose purpose is to stop panicking would defeat the change (4e5d42c)

  Migration — implementors:
  ```rust
  // before
  fn to_linear_rgb(&self) -> LinearRgbImage { LinearRgbImage::new(data, w, h) }
  // after
  fn try_to_linear_rgb(&self) -> Result<LinearRgbImage, Ssimulacra2Error> {
      LinearRgbImage::try_new(data, w, h).map_err(|_| Ssimulacra2Error::InvalidImageSize)
  }
  ```
  Migration — direct callers: `x.to_linear_rgb()` → `x.try_to_linear_rgb()?`. Callers who only go through `compute_ssimulacra2` / `Ssimulacra2Reference` / the strip APIs need no change; those already returned `Result<f64, Ssimulacra2Error>` and now propagate conversion failures through it.

  Why: the deleted `compute_frame_*` pair was bounded on `LinearRgb: TryFrom<T>`, which accepts `Yuv<u8>`, while its documented replacement was bounded on `ToLinearRgb`, for which no `Yuv` impl existed. The deprecated pair was therefore the only public YUV entry point and its migration note was false. YUV→linear RGB fails on ordinary caller-supplied colour signalling, so a `ToLinearRgb for Yuv` impl built on an infallible trait would have had to panic — turning a recoverable `Err` into an abort. Making fallibility the primitive removes that temptation everywhere.

- **BREAKING: `Ssimulacra2Error` is `#[non_exhaustive]` and gained `Cancelled(enough::StopReason)`.** Downstream `match` arms need a wildcard `_ =>`. Shipped with the cooperative-cancellation API below (5e92b1f)
- **Zero-sized inputs are `Err(Ssimulacra2Error::InvalidImageSize)` instead of a panic.** Every `ToLinearRgb` impl now builds through `LinearRgbImage::try_new`; previously a 0-dimension `ImgRef` panicked inside `LinearRgbImage::new`. `InvalidImageSize`'s documentation now covers both this and the sub-8×8 strip case (4e5d42c)

### Added

- **`ToLinearRgb` for `yuvxyb::Yuv<T>` and `&yuvxyb::Yuv<T>`** (`T: yuvxyb::Pixel`, i.e. `u8` and `u16` — its only implementors), so planar YUV straight off a decoder is a first-class input to `compute_ssimulacra2`, `Ssimulacra2Reference` and the strip APIs. Unconvertible colour signalling returns `Err(Ssimulacra2Error::LinearRgbConversionFailed)`; verified reachable in yuvxyb 0.5.0 for H.273 MC=3 (`Reserved`) and MC=12 (`ChromaticityDerivedNonConstantLuminance`). `MatrixCoefficients::Unspecified` is *not* one of them — `Yuv::new` rewrites it — and neither is `ICtCp`, which converts fine against BT.709/BT.2020 primaries (4e5d42c, ff514ce)
- **`ToLinearRgb` for `yuvxyb::Xyb`** — infallible, and the input type the crate's own `test_ssimulacra2` uses (4e5d42c)
- `input.rs::yuv_tests` — six tests covering the YUV path: bit-for-bit agreement with `yuvxyb`'s own conversion, owned-vs-borrowed equivalence through a generic bound, unsupported matrix coefficients as `Err` on both impls, propagation through `compute_ssimulacra2`, identical frames scoring 100, and the `Rgb` ST428 regression below (4e5d42c)
- Cooperative cancellation across every slow path: `compute_ssimulacra2_with_stop` / `compute_ssimulacra2_strip_with_stop` (one-shot), and on `Ssimulacra2Reference` the warm-reference batch paths `compare_with_stop` / `compare_with_and_stop` (zero-alloc, reuses a `CompareContext`) and the cached-ref strip paths `compare_strip_with_stop` / `compare_strip_with_config_and_stop`. All take a `&dyn enough::Stop` token and return `Err(Ssimulacra2Error::Cancelled)` if cancelled; the token is checked at the per-scale / per-strip outer-loop boundary — never per-pixel. The existing non-`_stop` methods delegate with `enough::Unstoppable` (unchanged behavior) (5e92b1f)
- `examples/photo_parity.rs` — C++ parity on real photographic content (codec-corpus: CID22, KADID-10k, gb82, CLIC2025) across four sizes and six distortion families, 576 pairs. The compiled-in reference table is entirely synthetic and 40 of its 66 cases compare an image against *itself*, which every implementation scores exactly 100.0; this measures the thing that table cannot (3b9e493)
- `examples/parity_report.rs` — **signed** per-case delta against the C++ binary for both backends. `tests/reference_parity.rs` asserts only `|error| <= tolerance`, which cannot distinguish symmetric FP noise from a one-directional bias (3b9e493)
- `examples/flat_field_probe.rs` — sweeps texture amplitude to show how much of a `uniform_shift` disagreement is flat-field degeneracy (3b9e493)
- `src/cpp_parity_diag.rs` (test-only) — per-stage diagnostics with swappable cube root (ours-f32 / ours-f64 / a verbatim transliteration of jpegli's `CubeRootAndAdd`) and swappable horizontal Gaussian (sequential / jpegli's 4-unrolled / f64 reference), so a divergence can be localised to a stage instead of guessed at from the final score (3b9e493)
- `tests/simd_consistency.rs`: `dispatched_kernels_are_bit_identical_across_tiers` (bit-identity, not a tolerance) and `blur_tier_divergence_is_bounded` (1e-5 per blurred sample). The end-to-end tier check now partitions combinations by blur-equivalence class, so combinations with an identical blur are held to 1e-4 instead of the old blanket 0.5 (3b9e493)
- `fast-ssim2/dev/testcases.rs` — one copy of the synthetic-case generators, `include!`d by `capture_cpp_reference`, `parity_report` and `reference_parity`. Those three previously carried hand-synchronised copies, with a comment in the test reading "must match capture_cpp_reference.rs exactly" (3b9e493)

### Fixed
- **`SimdImpl::Scalar` and `SimdImpl::Simd` computed different metrics, not the same metric at different speeds.** `SimdImpl::Scalar` routed the XYB conversion through `yuvxyb`, whose cube root is two Newton steps in f64 (0.50 ulp), while `SimdImpl::Simd` used two Halley steps in f32 (1.75 ulp). SSIMULACRA2 divides a blur residual of ~5e-7 by `kC2 = 9e-4` and rectifies the result with `max(d, 0)`, so it amplifies a ~1e-7 input difference by ~1e6: measured over 576 real photographic pairs the two backends disagreed by up to **0.879** on the 0..100 scale. `tests/simd_consistency.rs` carried a 0.5 tolerance and synthetic images that never provoked it. Both backends now share one cube root and one operation order (`xyb_simd::linear_rgb_to_xyb_scalar`); the same corpus now measures a maximum disagreement of **2.6e-7**. Agreement with the C++ binary is unchanged (mean |delta| 0.0244 → 0.0239) (efaa961)
- **Within `linear_rgb_to_xyb_simd`, a plane's last seven pixels were converted with different arithmetic than the rest of it** — the `len % 8` remainder used the f64 cube root while the vectorised body used the f32 one. Both now use `cbrtf_halley_f32` (efaa961)
- **`edge_diff_map`'s SIMD kernel lost the whole signal on smooth content.** It computed `d1 = (1 + diff2) / (1 + diff1) - 1` in f32, where the subtraction carries ~1 ulp of 1.0 (6e-8) of *absolute* error however small the true value is; on smooth content both diffs are ~1e-7, so `d1` was noise, and `max(d1, 0)` rectified it into a one-directional bias. Replaced with the algebraically identical, cancellation-free `(diff2 - diff1) / (1 + diff1)` in the vector body, its scalar remainder (which previously used a *third* formulation, in f64) and the scalar kernel (efaa961)
- **Fusion-sensitive expressions removed from the dispatched kernels, which were not arch-consistent.** `magetypes` lowers `mul_add` to a real FMA on NEON/AVX2/AVX-512 but to `a * b + c` on wasm128 and on its scalar polyfill, so the opsin matrix and the SSIM' `num_m` term returned different values on any target without AVX2/NEON — 1.79e-7 in the XYB output, amplified to **0.085** end-to-end. Both are now written unfused (which also matches the C++ reference, whose `SSIMMap` writes `num_m` unfused). All four dispatched kernels are now bit-identical across every archmage tier permutation. The recursive Gaussian's `MUL_PREV` step is deliberately left fused because the reference fuses it; unfusing it was implemented, measured and rejected — see `benchmarks/cpp_parity_2026-08-31.md` (efaa961, b41e382)
- **`ToLinearRgb for yuvxyb::Rgb` could abort the process on a valid image.** Its non-sRGB arm unwrapped `LinearRgb::try_from` with `.expect("Rgb to LinearRgb conversion should not fail")`. It does fail: H.273 TC=17 (`ST428`, digital cinema) — and TC=0/3 `Reserved0`/`Reserved` and TC=12 `BT1361E` — have no `to_linear` in yuvxyb, so an ST428-tagged image panicked instead of returning an error. Now `Err(Ssimulacra2Error::LinearRgbConversionFailed)`, with a regression test (4e5d42c)
- `Blur`'s doc claimed the scalar path was an "f64 IIR baseline (most accurate)". It has always been f32 (efaa961)
- **Pushes to `main` now cancel their superseded CI runs.** `ci.yml` keyed its concurrency group on `${{ github.head_ref || github.run_id }}`. `github.head_ref` is populated only for `pull_request` events, so on a push it was empty and the group fell through to `github.run_id` — unique per run, so no two pushes ever shared a group and `cancel-in-progress` could never fire. Every push started a full matrix that ran to completion even when several commits landed seconds apart. Now keyed on `${{ github.ref }}`, which is set for both event types (`refs/heads/main` on push, `refs/pull/N/merge` on a PR), so PR cancellation is unchanged and consecutive pushes supersede each other (3a85ef8)

### Performance

Measured on x86_64 (Ryzen 9 7900X, Zen 4), `nice -n 19 ionice -c 3 cargo bench --bench benches`, full suite, no `target-cpu=native`. Full record with every run: `benchmarks/ssim2_perf/2026-08-31_x86_0.9.0.md`.

**No measurable regression.** Three consecutive runs of the 0.9.0 build:

| Benchmark | run 1 | run 2 | run 3 | v0.8.2 (2 runs) |
|---|---|---|---|---|
| `ssimulacra2_320x240` (YUV) | 7.5 ms | 8.2 ms | 7.5 ms | 7.5 / 7.8 ms |
| `ssimulacra2_1920x1080` (YUV) | 231.5 ms | 231.5 ms | 231.2 ms | 231.2 / 230.2 ms |
| `ssimulacra2_3840x2160` (YUV) | 965.9 ms | 965.0 ms | 962.6 ms | 960.3 ms |
| `ssimulacra2_rgb_320x240` | 8.4 ms | 8.4 ms | 8.4 ms | flat |
| `ssimulacra2_rgb_1920x1080` | 312.2 ms | 312.1 ms | 311.7 ms | flat |
| `ssimulacra2_rgb_3840x2160` | 1.31 s | 1.31 s | 1.31 s | flat |
| `blur` | 5.4 ms | 5.5 ms | — | flat |

An earlier v0.8.2-vs-`62f0540` comparison on this host read `ssimulacra2_320x240` at 8.5 / 8.1 ms and looked like a +8–9% regression at the smallest YUV size. **It does not reproduce, and it is not established by the data**: the 0.9.0 build alone spans 7.5–8.2 ms across three runs of the identical binary, so a 0.7 ms band is run-to-run spread on one build, not an effect of a code change. zenbench reports `0 rounds` on every case here — it never completes its round budget — and 320×240 is the only benchmark short enough (7–8 ms/iter) for that to dominate the mean. Every other case reproduces to ≤0.3% across runs *and* across builds; 4K sits ~0.5% above v0.8.2's single sample, inside its own spread.

No per-call fixed-overhead figure is claimed. Establishing one needs an `α + β·pixels` fit over ≥4 sizes on a build where zenbench completes its rounds; that has not been done.

Not measured on aarch64.

### Semver

`cargo semver-checks check-release -p fast-ssim2 --baseline-version 0.8.2` reports **4 major-category failures, 6 items** (run with the version temporarily set to 0.8.3, since a 0.9.0 bump makes every check "unnecessary" and reports nothing):

| Lint | Item |
|---|---|
| `function_missing` | `compute_frame_ssimulacra2` |
| `function_missing` | `compute_frame_ssimulacra2_with_config` |
| `trait_method_missing` | `ToLinearRgb::to_linear_rgb` |
| `trait_method_missing` | `ToLinearRgb::into_linear_rgb` |
| `trait_method_added` | `ToLinearRgb::try_to_linear_rgb` (new required method) |
| `enum_marked_non_exhaustive` | `Ssimulacra2Error` |

Two further source-compatible-but-visible changes that no lint fires on: `Ssimulacra2Error::Cancelled` was added (covered by the `#[non_exhaustive]` failure above), and `yuvxyb::Hsl` — reachable as an input through the old `LinearRgb: TryFrom<T>` bound — is **no longer accepted**. Nothing in the workspace used it; convert with `yuvxyb::LinearRgb::from(hsl)` and pass the result.

### Documentation
- `benchmarks/cpp_parity_2026-08-31.md` — full C++ parity and cross-tier measurement record (aarch64/M4 Pro, jpeg-xl 0.12.0 reference binary): why the `uniform_shift` reference cases disagree, why that disagreement is one-directional, real-photo agreement, tier maxima, and the 0.7.1-vs-0.8.2 version comparison (3b9e493, b41e382)
- `tests/reference_parity.rs`: replaced the `uniform_shift` tolerance justification. It read "different FP rounding in SIMD paths", which was wrong twice — the two backends agree there to ~1e-8, and the disagreement is with the reference and is one-directional (18 of 20 cases positive, mean +0.408). The real cause, and the measurements behind it, are now in the comment (3b9e493, 425a2c0)
- README: documented the cooperative-cancellation API (the `*_with_stop` variants were shipped but never appeared in the README — found via an insulated external-developer usability test), the flat-`Vec<u8>` → `ImgVec` on-ramp in the Quick Start, the `f64` score type, the no-`[u8; 4]`/alpha note, and the strip API signatures + strip-height semantics (c30e16b)
- README overhaul to the zen-family conventions: canonical badge row (dropped `branch=` and the codecov badge, `license` → in-page anchor), rendered crosslink footer, credit to the SSIMULACRA2 authors (Cloudinary / libjxl) alongside the rust-av port, and a split crates.io README (`README.crates.md`, generated; `readme` now points at it). Replaced the unverifiable "vs upstream crate" speedup table with measured, committed scalar-vs-SIMD / batch figures + repro, and added `benchmarks/README.md` methodology (c1bdc6c, 585006c, 96f7975)

## [0.8.2] - 2026-06-10

### Added
- Add independent-stride planar RGB scoring, parent-cache region comparisons, and scoped progress.
- Sub-8px inputs are reflect(mirror)-padded up to the metric's 8px pyramid floor instead of returning `InvalidImageSize`: `compute_ssimulacra2` / `compute_ssimulacra2_with_config` now score images down to 1×1 (identical pairs still score 100) (7d7b5b0)
- `Ssimulacra2Reference` applies the same sub-8px reflect-padding, so the batch path accepts the same inputs as the one-shot path and produces identical scores; `width()`/`height()` report the caller-supplied (pre-padding) dimensions and mismatched pre-padding dimensions are still rejected. Strip APIs intentionally keep the ≥8×8 requirement (41193b53)
- Experimental `hdr-pu` feature: `compute_ssimulacra2_pu_nits` scores HDR content using the PU21 (banding_glare) encoding in place of the cube-root opsin nonlinearity; input is absolute-luminance linear RGB in cd/m². Validated on UPIQ HDR (380 pairs, SROCC 0.7044; see imazen/zenmetrics#25) (8dd7554d)
- CI now lints (`clippy -D warnings`) and tests the non-default `hdr-pu` feature on the Linux clippy job, so the feature-gated path is exercised on every push (158a87de)

### Changed
- Vectorised the recursive-Gaussian blur **horizontal pass** across rows (8 rows per SIMD lane group, one row per lane), mirroring the across-columns trick the vertical pass already uses. Bit-identical output to the scalar path — the SIMD IIR replicates the scalar op order exactly. Measured on Neoverse-N1 (where the scalar per-row recurrence was ~50% of the blur kernel): blur-only +9–12%, full SSIMULACRA2 +3.6–9.5% (`ssimulacra2_1920x1080` 540.9 → 503.0 ms). x86 (AVX2) unaffected — blur was already well-vectorised there (9ddef1b)

## [0.8.1] - 2026-05-27

### Added
- Add independent-stride planar RGB scoring, parent-cache region comparisons, and scoped progress.
- `compute_ssimulacra2_strip` and `Ssimulacra2Reference::compare_strip` — strip-wise SSIMULACRA2 with bounded peak memory for very large images. Processes the image in horizontal strips (default 32-aligned, halo of 96 rows for IIR Gaussian convergence) and accumulates per-scale SSIM and edge-diff sums across strips. Scores match the full-image path to within ~1e-5 on the 0..100 scale at 1024² and larger; identical-image inputs round-trip to 100 in both modes. Bounds dist-side peak memory to ~`24 * strip_h * width * 4 B` instead of ~`24 * height * width * 4 B`.
- `Ssimulacra2StripConfig` — configurable halo size and underlying SIMD backend for strip processing. Defaults are tuned for atomic-tolerance parity with the full path.
- `HALO_ROWS_DEFAULT` (96) and `MIN_STRIP_HEIGHT` (8) public constants for callers that need the strip walker's tuning constants
- Hidden `Ssimulacra2Reference::scale_planes` accessor returning a `ScalePlanesView` of the cached per-scale XYB-planar data; required by the strip walker to derive ref-side strip slices, marked `#[doc(hidden)]` because the representation is an implementation detail

### Added (from prior unreleased work)
- `CompareContext` and `Ssimulacra2Reference::compare_with(&mut ctx, distorted)` — zero-allocation batch-comparison API. Pair with `reference.compare_context()`; subsequent calls reuse the working buffers (`mul`, `mu2`, `sigma2_sq`, `sigma12`, `img2_planar`, blur state) instead of allocating ~13 image-sized `Vec<f32>` planes per call. Measured 1.10–1.25× faster than `compare()` on the precompute benchmark at 256x256 / 512x512 / 1024x1024 / 1920x1080 (7e16710)
- `LinearRgbImage::try_new` fallible constructor returning `LinearRgbImageError` for invalid dimensions or data length
- `Ssimulacra2Error::ImageTooLarge` variant and public `MAX_IMAGE_PIXELS` constant (16384*16384) capping caller-supplied image size to prevent unbounded working-buffer allocation

### Changed
- Skip per-channel SSIM and edge-difference work whose final-score weight is zero. Bit-identical to the prior path (the dropped contributions multiplied by zero downstream); reference-parity test passes across the C++ corpus including 64x64 cases where `scales_n < NUM_SCALES` makes `score()`'s linear WEIGHT walk shift in the layout. Lossless variant of Technique 2 from Kanetaka et al. IWAIT 2026, DOI 10.1117/12.3100969 (e671231)
- Hoist the 6 IIR-state vectors used by the SIMD vertical blur pass out of the per-call inner function and onto `SimdGaussian`, eliminating ~180 small `Vec<f32>` allocations per ssim2 frame (a133157)

### Fixed
- `LinearRgbImage::new` now validates dimensions and data length at runtime (was `debug_assert_eq!` only) so release-mode misuse no longer constructs malformed images that panic deep in `From<LinearRgbImage> for yuvxyb::LinearRgb`
- `SimdGaussian::new` no longer eagerly allocates `max_width * 4096` floats; the temp buffer grows on demand. Also guards against `usize` overflow on 32-bit targets when `width * height` would wrap

## Version 0.7.3

- Add proper CI workflow with full platform matrix (Linux, macOS, Windows on x64/ARM64), i686 cross testing, WASM testing, MSRV verification, and code coverage
- Fix unused import lint on i686 from archmage `#[autoversion]` dispatch

## Version 0.7.0

- Update all dependencies to latest versions
- criterion 0.5 → 0.8, rand 0.8 → 0.10, png 0.17 → 0.18, which 7 → 8
- crossterm 0.27 → 0.29, indicatif 0.17 → 0.18, statrs 0.17 → 0.18
- safe_unaligned_simd 0.2.3 → 0.2.4, thiserror 2.0.9 → 2.0.18

## Version 0.6.0

- Rename crate from `ssimulacra2` to `fast-ssim2`
- Add `imgref` support and simplified input API
- Add precomputed reference API (`Ssimulacra2Reference`) for batch comparisons
- Add runtime SIMD backend selection via `Ssimulacra2Config`
- Add unsafe SIMD backend with x86 intrinsics for best performance
- Reduce memory allocations by 77% and memory usage by 36%
- Add C++ reference parity tests and JPEG quality regression tests
- Update multiversion to 0.8
- Improve API documentation and README

## Version 0.5.1

- Remove nalgebra-macros and update criterion
- Use yuvxyb-math to calculate float constants
- Cleanup way too verbose Clippy settings
- Update thiserror to 2.0

## Version 0.5.0

- Return a concrete `Ssimulacra2Error` error type instead of a freeform `anyhow::Result`
- Precalculate float consts for RecursiveGaussian at build time (performance)
- Update `yuvxyb` dependency to 0.4

## Version 0.4.0

- Update to [version 2.1 of the metric](https://github.com/cloudinary/ssimulacra2/compare/v2.0...v2.1)

## Version 0.3.1

- Minor optimizations
- Bump `nalgebra` dependency to 0.32

## Version 0.3.0

- [Breaking] Reexported structs from yuvxyb have had `From<&T>` impls removed
- Considerably speedups and optimizations

## Version 0.2.0

- [Breaking] Implement updates to the algorithm from upstream (https://github.com/libjxl/libjxl/pull/1848)
- Bump yuvxyb version
- Speed improvements

## Version 0.1.0

- Initial release
