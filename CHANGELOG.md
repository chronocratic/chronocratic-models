# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

Changes are managed using [towncrier](https://towncrier.readthedocs.io/) and stored in the
[`changelog.d/`](changelog.d/) directory. See [`changelog.d/README.md`](changelog.d/README.md)
for instructions on adding changelog fragments.

<!-- towncrier release notes start -->

## v0.1.0rc3 (2026-12-15)

### Fixed

- Fixed CoST training failing with `ValueError: queue_size (256) must be divisible by batch_size (N)` whenever the rows per step, after the per-batch section split, did not divide `queue_size`. This was a regression from the section split in v0.1.0rc2 that made every forecasting run with the defaults fail. The key queue now accepts any row count through its wrap-around write, and when a step has more rows than `queue_size` only the newest `queue_size` keys are enqueued. ([#124](https://github.com/chronocratic/chronocratic-models/issues/124))


## v0.1.0rc2 (2026-11-20)

### Added

- Added a `num_covariate_channels` argument (default `0`) to `TimeNet`, `RecurrentAutoEncoder`, `TimeVAE`, `TST` and `Series2Vec`, and to their config dataclasses, for inputs laid out as `[covariates | raw channels]` as the forecasting datamodules produce. The leading channels are still fed to the encoder but are excluded from the reconstruction loss, since covariates are known inputs rather than targets. For `TimeVAE` both the elementwise and the per-axis reconstruction terms skip them, and for `TST` they are never masked, so they are never scored either, with the mask still drawn over every channel so the random stream is unchanged. For `Series2Vec` the soft-DTW and frequency-distance targets are computed on the raw channels only, while the encoder still sees all channels. The decoder keeps its full width, so layer shapes, state dicts and checkpoints do not change, and the default `0` leaves every loss identical to before. Values outside `0 <= num_covariate_channels < input_dim` raise `ValueError`. For `TimeVAE` the reconstruction term is a sum over channels while the KL term is not, so with `num_covariate_channels > 0` the KL term gains relative weight by about `C/(C-k)` times (8 times for a univariate series with 7 covariates). This matches upstream `TimeVAE` on a truly univariate series, so `reconstruction_weight` is left unchanged, but `TimeVAE` results with `k > 0` are not like-for-like with earlier runs; scaling `reconstruction_weight` by about `C/(C-k)` approximates the old balance, though not exactly because the per-axis term does not scale with the channel count. ([#121](https://github.com/chronocratic/chronocratic-models/issues/121))

### Changed

- **Breaking:** `TSTCCScaling` and `TSTCCScalingParameters` moved from `tstcc.augmentations` to `chronocratic.models.convolutional.standard.augmentation` as `PerTimestepScaling` and `PerTimestepScalingParameters`, since TS-TCC and SimCLR both use them. Behavior and defaults are unchanged. The per-series z-normalization behind `instance_normalize` is now the public `chronocratic.models.utils.normalize_per_series`. ([#107](https://github.com/chronocratic/chronocratic-models/issues/107))

### Fixed

- **Behavior change:** SimCLR's default augmentation now gives better features than an untrained encoder. Its reference strong view permutes segments, and because SimCLR's loss compares the two views timestep by timestep, the encoder learned to ignore where things happen in a series. `SimCLR` now z-normalizes each series over time before augmentation and in `encode()` (`instance_normalize=True`, also on `SimCLRModelParameters`). The default pair is now `PerTimestepScaling` (weak) and `Jitter(0.8)` (strong) with segment permutation off (`_default_simclr_pair(max_segments=..., jitter_sigma=...)` sets both); the previous per-series `Scaling` was cancelled by the encoder's GroupNorm. The reference's strong view is `augmentation=_default_simclr_pair(max_segments=5)`. Checkpoints trained with the old defaults encode differently, because `encode()` now normalizes its input; pass `instance_normalize=False` to load them unchanged. ([#107](https://github.com/chronocratic/chronocratic-models/issues/107))
- **Behavior change:** the `Series2Vec` frequency target now applies the FFT and the low-pass or high-pass filter along the time axis, as upstream does and as the frequency branch of the network already did. Before, they ran along the channel axis, so for univariate data the target reduced to a plain Euclidean distance between raw windows. Series2Vec results change accordingly. ([#121](https://github.com/chronocratic/chronocratic-models/issues/121))
- **Behavior change:** `TS2Vec`, `CoST` and `AutoTCL` now split each series into `T // max_train_length` sections (NaN-padded at the end) before the random crop, as upstream `fit()` does. Because Lightning owns the loop, this runs per batch, so the sections of a series stay within one batch, and a single long series no longer trains at batch size 1 with a silently zero instance-contrastive loss. The default `max_train_length` of `TS2Vec` is now 3000 (was `None`), the value the upstream runner uses for every task; `CoST` stays at 201, the value of every upstream script. `AutoTCL` keeps `None` because upstream sets it per dataset (256 to 1024), so pass a value to enable the crop and the split. For `TS2Vec` and `CoST`, series longer than `max_train_length` are therefore cropped by default and those at least twice as long are split; pass `max_train_length=None` to disable both. Separately from the split, whenever a batch contains NaN padding, even when no split happens and every series is short, every row is rolled to center its valid span if padding touches the first or last timestep of any row, and rows that are entirely NaN are dropped, so training on NaN-padded variable-length inputs changes accordingly. CoST batch-filling multiplier of upstream is not ported. ([#121](https://github.com/chronocratic/chronocratic-models/issues/121))


## v0.1.0rc1 (2026-10-17)

### Removed

- **Breaking:** removed the `Reseedable` protocol (`chronocratic.models.augmentation.Reseedable`) and `CropShiftProducer.reseed()`. Producers draw from the global torch generator, which `Seeded` already seeds through `torch.manual_seed`, so the extra NumPy hook is no longer needed. Custom producers that implemented `reseed()` should draw with `torch.randint`, `torch.rand` and similar instead; wrapping them in `Seeded` then makes them deterministic with no further code. ([#104](https://github.com/chronocratic/chronocratic-models/issues/104))

### Fixed

- **Behavior change:** training is now repeatable under a fixed seed. Every random draw in the library now comes from the global torch generator, so `lightning.seed_everything` (or `torch.manual_seed`) controls all of it; no NumPy or Python `random` generator is used anywhere. Previously three NumPy generators were never seeded: the training crop of `process_sample_length` (TS2Vec, AutoTCL, CoST, TST, MHCCL, SimCLR, TimeVAE when `max_train_length` is set), the binomial and continuous masks of the dilated encoder (which never ran in training before the masking fix below), and the default TS2Vec crop-and-shift views. The CoST temporal index draw moved from a NumPy generator to torch as well. Draws use the CPU generator, so they are identical on CPU, CUDA and MPS. Results for these models change once (new random streams) and are reproducible from then on; earlier numbers for them cannot be reproduced exactly. ([#104](https://github.com/chronocratic/chronocratic-models/issues/104))
- **Behavior change:** TS2Vec and AutoTCL now apply their configured `mask_mode` (default `BINOMIAL`) while training, as upstream does. The dilated encoder `forward` defaulted to `mask_mode=ALL_TRUE`, which overrode the configured mode, so since the first port these models trained without any input mask. The encoder `forward` now defaults to `None`: the configured mode in training, `ALL_TRUE` in eval and `encode()`. The AutoTCL augmentation step still encodes without a mask, as upstream does. CoST is unchanged: upstream CoST applies no mask in training, and its `mask_mode` argument has no effect there either. Training results for TS2Vec and AutoTCL change. ([#104](https://github.com/chronocratic/chronocratic-models/issues/104))


## v0.1.0a20 (2026-10-13)

### Added

- Added the MHCCL model for cluster-level contrastive learning, ported from [MHCCL](https://github.com/mqwfrog/MHCCL). A query encoder and a momentum-updated key encoder embed two augmented views; FINCH hierarchical clustering partitions those embeddings from fine to coarse with no cluster count to choose; and each anchor is contrasted against both the instances sharing its finest-grained cluster and every partition's prototypes, under multi-label sigmoid objectives rather than softmax InfoNCE. Upward masking drops per-cluster outliers before a prototype is recomputed, and downward masking moves candidate negatives sharing the anchor's parent cluster into the positives. It accepts an injected `AugmentationProducer[ViewPair]` like the other contrastive models and supports both `VECTOR` and `SEQUENCE` output. FINCH is reimplemented in torch on the input's device, the reference's scikit-learn, SciPy and pynndescent path not being a dependency here; connected-component labeling is asserted equal to `scipy.sparse.csgraph`. Clustering runs per batch over each sample's raw series and both views unioned with a momentum feature bank, because the reference addresses its per-epoch assignments through a dataset-global sample index this library's batch contract does not carry; that bank is capped at one epoch of rows, making `feature_bank_size` a ceiling the data can lower. Candidate scores are inner products computed with `einsum`, where the reference reshapes its `(B, M, D)` candidate stack to `(B, D, M)` and so reinterprets the flat buffer rather than permuting axes. Ten further divergences, a singleton-batch guard via `ensure_pairable_batch`, and one open limit are recorded in the *Current divergences and known limits* section of the contributing guide. ([#94](https://github.com/chronocratic/chronocratic-models/issues/94))
- Add end-to-end pipeline tests that train every model on structured synthetic data through a `LightningDataModule` and assert it learns (loss drop, gradient flow, linear probe / reconstruction / accuracy). Disable them with `--skip-pipeline`; a completeness test requires a pipeline spec for every new model. ([#101](https://github.com/chronocratic/chronocratic-models/issues/101))

### Changed

- Moved `Conv1dResNetEncoder` and its residual blocks out of `chronocratic.models.convolutional.standard.simclr`, now that MHCCL is a second consumer: general-purpose blocks live in `chronocratic.models.convolutional.standard.layers.residual` and the named architecture that assembles them in `chronocratic.models.convolutional.standard.encoders.resnet`. Import `Conv1dResNetEncoder` from the latter instead. The encoder also gained `stem_conv_kernel_size`, which lets the stem convolution use a different kernel size from the residual convolutions; it defaults to `None` and falls back to `conv_kernel_size`, so existing configurations, `state_dict` shapes and checkpoints are unaffected. ([#94](https://github.com/chronocratic/chronocratic-models/issues/94))

### Fixed

- **Behavior change:** TS-TCC's default augmentation no longer collapses the encoder on data that is not zero-mean and unit-scale (for example MINMAX-scaled UCR/UEA series, where the loss sat at chance). `TSTCC` now z-normalizes each series over time before augmentation and in `encode()` (`instance_normalize=True`, also on `TSTCCModelParameters`). The default pair is now per-timestep `TSTCCScaling` (weak) and `Jitter(0.8)` (strong) with segment permutation off (`_default_tstcc_pair(max_segments=..., jitter_sigma=...)` sets both). The original HAR recipe is `augmentation=_default_tstcc_pair(max_segments=8)`. Training also warns once when the loss is still at chance after 500 steps. `_compute_loss` now returns `(loss, batch_size)`, and `tstcc.augmentations` no longer re-exports the shared primitives (import them from `chronocratic.models.augmentation.primitives`). ([#100](https://github.com/chronocratic/chronocratic-models/issues/100))


## v0.1.0a19 (2026-10-01)

### Added

- Series2Vec `soft_dtw_bandwidth` (Sakoe-Chiba band) to trade target accuracy for speed on long series. `ensure_pairable_batch(min_batch_size=...)`. `pairwise_soft_dtw_values` in `chronocratic.models.utils.distances.soft_dtw`. ([#96](https://github.com/chronocratic/chronocratic-models/issues/96))

### Changed

- TimeVAE: new `residual_projection` option (`ResidualProjectionType`, in `chronocratic.models.generative.timevae.enums`). Defaults to `DENSE`, matching upstream TimeVAE exactly; `CROP` is the added memory-saving alternative that crops the deconvolution output to `sequence_length` instead of applying the O((C·T)²) final `Linear` layer. `series2vec.losses.pairwise_soft_dtw_distances` now takes `(time_series, *, gamma, bandwidth=None)` instead of `(soft_dtw_module, time_series)`. ([#96](https://github.com/chronocratic/chronocratic-models/issues/96))

### Fixed

- TimeVAE's residual decoder can now skip its O((C·T)²) dense layer via `residual_projection=CROP`; training memory at T=5200, C=5 (DuckDuckGeese) drops from ~10.5 GB (measured) to ~0.51 GB (measured), and parameter count drops from ~678M to ~3.4M. Series2Vec computes soft-DTW targets in O(T) memory per pair instead of keeping the full T×T table for every pair in the batch; at T=7500 (EigenWorms), batch size 4 drops from ~7.4 GB (measured, spec §3.2) to ~0.62 GB (measured) and batch size 8 drops from ~28-31 GB (measured, spec §3.2) to ~0.77 GB (measured). Series2Vec batches of size 2 now split into windows so the pairwise loss has a gradient instead of being exactly zero. ([#96](https://github.com/chronocratic/chronocratic-models/issues/96))


## v0.1.0a18 (2026-08-14)

### Added

- Added the SimCLR model for instance-level contrastive learning, ported from [ULTS](https://github.com/mqwfrog/ULTS) (`models/SimCLR/`). A ResNet-1D backbone feeds a two-layer projection head trained with NT-Xent over two augmented views, and accepts an injected `AugmentationProducer[ViewPair]` like the other contrastive models. The reference's 2-D ResNet over a width-1 axis is ported as the numerically identical 1-D stack; each encoder stage honors its own configured depth, where the reference repeats the third stage's index in place of the fourth; the learning rate warms up linearly and then anneals to zero as in the original SimCLR, rather than following the reference's scheduler, which decays it to 1e-15 within two epochs (pass `use_lr_scheduler=False` for a constant rate); normalization defaults to `GroupNorm(1, C)` rather than the reference's hardcoded `BatchNorm`; and the default augmentation draws a per-sample scale factor from a distribution narrow enough not to invert the series, rather than the reference's single shared factor. A singleton batch is split into `singleton_split_count` contiguous windows via `ensure_pairable_batch`, since NT-Xent is defined against the rest of the batch and would otherwise be a constant with zero gradient at `batch_size=1`. See the *Current divergences and known limits* section of the contributing guide. `NTXentLoss` moved from `tstcc/losses.py` to the shared `models/losses/` package, since it originates with SimCLR and is now used by two models. ([#87](https://github.com/chronocratic/chronocratic-models/issues/87))

### Removed

- Removed `chronocratic.models.convolutional.standard.tstcc.losses`. The module contained nothing but a re-export of `NTXentLoss`, which now lives in the shared `chronocratic.models.losses` package. It was never exported from any `__init__` or `__all__`, and the only importer was TS-TCC's own `model.py`. Import `NTXentLoss` from `chronocratic.models.losses` instead. ([#87](https://github.com/chronocratic/chronocratic-models/issues/87))

### Fixed

- Fixed TSTCC training silently producing zero loss and zero gradients at `batch_size=1`. Both the temporal-contrastive and NT-Xent terms are batch-relative and degenerate with a single sample, so a singleton batch is now re-split into contiguous windows via the new `chronocratic.models.utils.ensure_pairable_batch` helper. `TemporalContrast` now clamps its prediction horizon to the sequence it is given instead of requiring the module to be rebuilt. ([#89](https://github.com/chronocratic/chronocratic-models/issues/89))
- fix(simclr): decouple pooling from encoder so NT-Xent can learn: SimCLR pretraining was frozen: the loss sat at `log(2N-1)` from step zero because the encoder pooled over time before returning, leaving every sample pointing in nearly the same direction. NT-Xent compares only angles, so it had no gradient to follow. The encoder now returns its unpooled `(B, C, T')` feature map. The contrastive path projects per timestep and concatenates, preserving angular diversity. `encode()` owns the reduction: `VECTOR` averages over time (numerically unchanged), `SEQUENCE` transposes to `(B, T', C)` (real temporal axis, no more warning). ([#90](https://github.com/chronocratic/chronocratic-models/issues/90))


## v0.1.0a17 (2026-07-30)

### Fixed

- **TST:** `FixedPositionalEncoding` now computes sinusoidal encoding analytically at forward time instead of reading a pre-allocated buffer, removing the silent-truncation hazard when input length exceeds `sequence_length`. `LearnablePositionalEncoding` raises a clear `ValueError` on overlong input instead of broadcasting. Both TST and TimeVAE gain `max_train_length: int | None = None` — when set, long training batches are randomly cropped via `process_sample_length`, matching TS2Vec/CoST/AutoTCL behavior.

  **TimeVAE:** `TimeVAEEncoder` now accepts inputs of any length at inference time. An `nn.AdaptiveAvgPool1d` layer resamples the conv stack output to a fixed temporal width before `nn.Flatten`, so the latent `nn.Linear` layers work regardless of input T. Exact identity at the nominal `sequence_length`; no training behavior change. This pool layer has no counterpart in the reference TimeVAE implementation and is required because one pretrained model must encode multiple forecast window lengths. ([#84](https://github.com/chronocratic/chronocratic-models/issues/84))


## v0.1.0a16 (2026-07-28)

### Fixed

- fix(models): Series2Vec pretraining alignment and NaN defense: Align Series2Vec pretraining with upstream (Navidfoumani/Series2Vec) and add NaN safeguards to the encode path. ([#76](https://github.com/chronocratic/chronocratic-models/issues/76))
- fix(models): TimeVAE training collapse — 6 fixes restoring TensorFlow parity: TimeVAE did not learn (val_loss stalled ~160 for 300 epochs) and produced 100% NaN encodes downstream. Five root causes found by cloning and comparing against both the original TensorFlow codebase ([abudesai/timeVAE](https://github.com/abudesai/timeVAE)) and the independent PyTorch port ([wangyz1999/timeVAE-pytorch](https://github.com/wangyz1999/timeVAE-pytorch)). ([#77](https://github.com/chronocratic/chronocratic-models/issues/77))
- fix(models): align encode() NaN handling with training across 5 models: Align `encode()` and `encode_batch()` NaN handling with the training path for all 5 remaining `BasicEncodingMixin` models. Training already called `zero_fill_padding` via `_step` / `_compute_masked_loss`; inference did not, producing NaN representations for padded series. **TL;DR: Added `zero_fill_padding` guards to `TimeVAE`, `MCL`, `TSTCC`, `TimeNet`, and `RecurrentAE` encoding paths (and `TimeVAE.forward`/`.predict`) so `encode()` on NaN-padded input returns finite vectors instead of NaN. Guard placed in each model's `_encode_batch`, not the mixin, to preserve TST's NaN-derived padding masks.** ([#79](https://github.com/chronocratic/chronocratic-models/issues/79))
- Add slicing to CoST ([#81](https://github.com/chronocratic/chronocratic-models/issues/81))


## v0.1.0a15 (2026-07-15)

### Fixed

- fix(models): align __init__ params with config across all models: Full param-audit: 10 models scanned in parallel,  signatures now match  config dataclasses exactly. ([#73](https://github.com/chronocratic/chronocratic-models/issues/73))


## v0.1.0a14 (2026-07-15)

### Fixed

- fix: NaN defense, StrEnum enums, and explicit output shape checks: Bug fixes and consistency improvements across all 10 models, plus 13 new test files covering NaN handling, short sequences, and encoding output shapes. ([#69](https://github.com/chronocratic/chronocratic-models/issues/69))
- fix(models): repair TST batch contract — model-internal Bernoulli masking: Fix TST's hardcoded 5-tuple batch unpack that crashed on UEA/UCR  inputs with `ValueError: not enough values to unpack (expected 5, got 2)`. TST now accepts **any batch format** via `extract_features_from_batch` (matching 9/10 other models) and generates its own Bernoulli input mask internally — masking is the training objective, not a dataloader detail. ([#70](https://github.com/chronocratic/chronocratic-models/issues/70))


## v0.1.0a13 (2026-07-10)

### Changed

- **Breaking: dimension parameter naming unification.** All dimension parameters renamed from plural ``*_dims`` to singular ``*_dim`` (e.g., ``input_dims`` -> ``input_dim``, ``hidden_dims`` -> ``hidden_dim``, ``output_dims`` -> ``representation_dim``). The encode-output width parameter is now uniformly ``representation_dim`` across all 10 models. ``RepresentationBackbone`` protocol updated to list all implementers and define ``representation_dim`` as the feature dim of ``encode()`` output. CONTRIBUTING.md updated with canonical singular names table and keyword-only signature convention. ([#67](https://github.com/chronocratic/chronocratic-models/issues/67))
- **Refactor: move distances to utils.** Distance modules (e.g., SoftDTW) relocated from ``chronocratic.models.distances`` to ``chronocratic.models.utils.distances``. Import paths updated accordingly.

### Breaking Changes

Full old -> new rename map for dimension parameters:

| Old Name | New Name | Scope |
|---|---|---|
| ``input_dims`` | ``input_dim`` | All models |
| ``hidden_dims`` | ``hidden_dim`` | All models |
| ``feedforward_dims`` | ``feedforward_dim`` | TST, Series2Vec |
| ``embedding_dims`` | ``embedding_dim`` | Series2Vec |
| ``projection_dims`` | ``projection_dim`` | MCL |
| ``output_dims`` | ``representation_dim`` | MCL, TSTCC, TS2Vec, AutoTCL, CoST |
| ``representation_dims`` | ``representation_dim`` | Series2Vec |
| ``component_dims`` | ``component_dim`` | CoST (internal) |
| ``branch_dims`` | ``branch_dim`` | Series2Vec (internal) |
| ``_hidden_dims`` | ``_hidden_dim`` | TimeNet (private attr) |
| ``_input_dims`` | ``_input_dim`` | Private attrs |

Names that did NOT change: ``latent_dim`` (TimeVAE — stochastic bottleneck), ``layers`` (RecurrentAE — genuine tuple), ``temporal_contrast_hidden_dim`` (TSTCC).

Pretrained checkpoints saved with old hyperparameter names will not reload cleanly. This is expected for an alpha release.

## v0.1.0a12 (2026-07-07)

### Changed

- refactor(models): replace norm: str with NormalizationLayerType enum: Audited default hyperparameters across 10 models against upstream source repositories (7 models fixed), replaced duplicated `norm: str` parameter with type-safe `NormalizationLayerType(StrEnum)` enum, added missing Args docstrings to 8 model classes, and updated contributing guide with dataclass docstring and shared enum guidelines. ([#64](https://github.com/chronocratic/chronocratic-models/issues/64))


## v0.1.0a11 (2026-07-03)

### Fixed

- fix(series2vec): Series2Vec batch_size=1 crash + representation_dim consistency: Fixes Series2Vec training crashes at `batch_size=1` and aligns `representation_dims` with actual encoding output. Adds norm strategy toggle and reorganizes test files. ([#61](https://github.com/chronocratic/chronocratic-models/issues/61))


## v0.1.0a10 (2026-07-02)

### Fixed

- fix(11): Series2Vec distance normalizer fix + batch_size=1 gradient safety across MCL/TSTCC/S2V: Fixed Series2Vec `_distance_normalizer` gradient break at batch_size=1, added `norm` parameter with GroupNorm default to MCL, TSTCC, and Series2Vec encoders for batch_size=1 safety, and created 40 parametrized gradient flow tests across all 10 models. ([#57](https://github.com/chronocratic/chronocratic-models/issues/57))


## v0.1.0a9 (2026-07-01)

### Added

- feat(models): encoding output shape contract (VECTOR/SEQUENCE) across 10 models: Introduces a typed `EncodingOutputShape` contract (VECTOR / SEQUENCE) across all 10 models, so `encode()` can return a flat vector `(B, D)` or a full sequence `(B, T, D)` / `(B, L', C)` depending on model architecture. Adds `supported_outputs` to each mixin, `_encode_batch` output branching on 7 models, a `_warn_sequence_fallback` helper for Tier-C models with no native temporal axis, and a utils/ package split. Includes 2892 lines of new code (16 new test files, 10 model/mixin edits) and renames FCN → MCL. ([#54](https://github.com/chronocratic/chronocratic-models/issues/54))


## v0.1.0a8 (2026-06-29)

### Added

- Add encode_batch() public API for DataLoader-free single-batch encoding. ([#51](https://github.com/chronocratic/chronocratic-models/issues/51))


## v0.1.0a7 (2026-06-26)

### Fixed

- Align default parameters with source repositories. ([#46](https://github.com/chronocratic/chronocratic-models/issues/46))


## v0.1.0a6 (2026-06-25)

### Added

- Conv1D encoder fix, mixin refactor, GPU/MPS hardening. ([#43](https://github.com/chronocratic/chronocratic-models/issues/43))


## v0.1.0a5 (2026-06-23)

### Changed

- Standardize batch extraction across all models. ([#39](https://github.com/chronocratic/chronocratic-models/issues/39))
- Strip supervision leakage from TSTCC core model. ([#40](https://github.com/chronocratic/chronocratic-models/issues/40))


## v0.1.0a4 (2026-06-22)

### Added

- Add RecurrentAutoEncoder. ([#20](https://github.com/chronocratic/chronocratic-models/issues/20))

### Changed

- Remove BC code, standardize *Producer naming, add parameter docs. ([#34](https://github.com/chronocratic/chronocratic-models/issues/34))


## v0.1.0a3 (2026-06-18)

### Changed

- Standardize hyperparameter naming and defaults across all models. ([#31](https://github.com/chronocratic/chronocratic-models/issues/31))


## v0.1.0a2 (2026-06-17)

### Added

- Standardize encoder/decoder access with HasEncoder/HasDecoder. ([#25](https://github.com/chronocratic/chronocratic-models/issues/25))

### Changed

- Phase 06: prepare chronocratic-models for PyPI publication. ([#21](https://github.com/chronocratic/chronocratic-models/issues/21))

### Fixed

- Correct Quick Start example and pin build badge to main. ([#26](https://github.com/chronocratic/chronocratic-models/issues/26))


## v0.1.0a1 (2026-06-15) — First Alpha Release

The first pre-release of chronocratic-models.

This alpha introduces the complete set of self-supervised time series models, the polymorphic augmentation framework, supervised fine-tuning infrastructure, and the Sphinx-based documentation.

Expect breaking changes before the 1.0 release.

### Added

- **Convolutional (Dilated) models:** TS2Vec, CoST, AutoTCL — multi-scale representation learning via dilated convolutions, with `PoolingEncodingMixin` for sliding-window encoding.
- **Convolutional (Standard) models:** Series2Vec, TSTCC, FCN — contrastive and clustering-based pretraining with `BasicEncodingMixin`.
- **Transformer model:** TST — masked-reconstruction pretraining with configurable encoder depth and positional encoding.
- **Recurrent model:** TimeNet — GRU-based encoder-decoder with autoencoder pretraining.
- **Generative model:** TimeVAE — variational autoencoder with KL divergence + reconstruction loss.
- **Polymorphic augmentation producer contract:** Models accept any augmentation through `{AugmentationProducer}` protocols, eliminating enum-based branching.
- **Augmentation primitives:** Jitter, Scaling, Permutation, ComposeAugmentation with configurable `*Parameters` dataclasses.
- **Augmentation producers:** `SingleViewProducer`, `IndependentPair`, `RolePair`, `FullOverlapPair`.
- **Trainable augmentation support:** `TrainableAugmentationProducer` ABC and `maybe_train_augmentation` / `maybe_configure_augmentation_optimizer` utilities.
- **Supervised fine-tuning:** `SupervisedModule` wrapper with four modes — linear probe, full fine-tune, gradual unfreeze, supervised-from-scratch.
- **Factory functions:** `make_tst_supervised`, `make_series2vec_supervised`, `make_tstcc_supervised` for quick backbone + head setup.
- **`BackboneUnfreeze` callback:** Lightning callback for gradual unfreezing of pretrained encoders.
- **`ModelParameters` dataclasses:** One per model, with `kw_only=True` and Google-style `Args:` docstrings.
- **Shared layers:** `BandedFourierLayer`, `LevelModel`, `ResidualConnection`, `SeasonalLayer`, `TrendLayer`.
- **Distance metrics:** `SoftDTW` (differentiable dynamic time warping).
- **Encoding mixins:** `BasicEncodingMixin` and `PoolingEncodingMixin`.
- **Sphinx documentation** with autodoc-generated API reference per model family.
- **BSD 3-Clause license**.

### Notes

- Namespace is `chronocratic.models` (PyPI name is `chronocratic-models`).
- Requires Python 3.12+.
- Uses PyTorch and PyTorch Lightning as the primary framework.
