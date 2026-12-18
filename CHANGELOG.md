# Changelog

## 0.5.10-rc.1 — Performance, stability, HDR Paper White, changelog viewer & VRAM fit bar (RC1)

> Pre-release candidate based on `v0.5.9` (`bc351a12`) for testing and benchmarking.
> No shader rebuild required beyond normal first-run updates; verify `neovi-win64.zip` against `SHA256SUMS.txt`.

### Runtime & GPU
- Exempt `LARP_HDR_PAPER_WHITE`, `LARP_HDR_REFRESH`, `LARP_UPSCALER_PAUSE_RESET`, and `LARP_COMMIT_PRESSURE` from warm pipeline manifest keys (`manifest.rs`).
- Raise NVIDIA per-executable driver shader-heap floor (`LEAST`) from 1 GiB to 2 GiB (`0x8000_0000`) (`nvprofile.rs`).
- Expand `PromotedStageCache` from 32 to 64 two-way MRU sets (`draw.rs`).
- Replace repeated `Vec` allocations, `busy.clone()`, and duplicate sorting in `Shadow::update` with a shared stack `SmallVec` (`shadow.rs`).
- Switch `dlssfg::Presenting::wait` from a 200 µs sleep loop to event-driven `SetEventOnCompletion` + bounded `WaitForSingleObject(..., 2_000)` with poll fallback (`dlssfg.rs`).
- Default `> 6656 MiB` GPUs to DLSS Preset K (keeping Preset E on `<= 6656 MiB`), gate `PRESET_M` under `#[cfg(test)]`, and add `> 1 s` idle temporal history reset (`LARP_UPSCALER_PAUSE_RESET`) (`dlss.rs`).
- Trim empty retained D3D12MA texture blocks when Windows commit headroom drops below 2 GiB (`LARP_COMMIT_PRESSURE`) and check `GetDeviceRemovedReason()` on failed relay fence waits (`texheap.rs`, `host.rs`).
- Keep primary DirectStorage reads at `NORMAL` across all classes on `<= 12T` non-hybrid CPUs (`dstorage.rs`).
- Opt APU/DSP/XMA worker threads out of Windows 11 EcoQoS, bind APU/DSP hybrid CPU sets, and gate MMCSS `"Pro Audio"` behind opt-in `LARP_AUDIO_MMCSS=1` (`placement.rs`, `apu/workers.rs`, `audio.rs`).
- Defer live `shadow_alpha_tinted_shadows`, `shadow_long_shadows`, and `shadow_particle_shadows` toggles to next start (`larp-game/src/settings.rs`).
- Convert 8 strictly-local lookup maps/sets in `larp-shader/src/emit/lower.rs` to `crate::det::HashMap`/`HashSet` and internal maps in `poolheap.rs`, `bufobj/rings.rs`, and `bufobj/seen.rs` to `crate::host::FastMap`.

### Launcher
- Gate the 2.5 s `settings.ini` IPC poll to `process?.active` and align workstation RTX detection in `runtimePlan.ts` with `dlss/nr/runtime.rs::workstation_card`.
- Add 3-attempt `send_with_retry()` helper to updater metadata/archive requests and retain bounded (4 KiB) release notes for rollback listings.
- Move 14 synchronous filesystem Tauri commands onto `async_runtime::spawn_blocking`.
- Expose **HDR Paper White** (`LARP_HDR_PAPER_WHITE`, 80–500 nits) across Rust config/process, TS UI, and all 12 locale catalogs.
- Add XSS-safe **Changelog Viewer** (update banner notes, cache-impact badge, and rollback notes preview) and **VRAM Fit Bar** with 1-click **Trim to fit**, localized across all 12 locale catalogs.

### Maintenance
- Silence 7 pre-existing `dead_code` warnings in `larp-gpu` and `larp-hle` `--lib` builds (`5344b639`).

### Verification Status
- Runtime: `2773/2773` passed (`64` skipped) on the 16-commit series; `cargo check --locked --lib -p larp-gpu -p larp-hle` passed with 0 warnings after `5344b639`.
- Launcher: `61/61` JS tests passed, `tsc --noEmit && vite build` green, `160/160` Tauri tests passed (`3` skipped) with 0 warnings.

## 0.5.9 — Flicker-safe GPU defaults, changed-page buffer uploads, reaper offload, translator scaling, world LOD hold, and opt-in SM 6.2 native f16

> **First launch rebuilds the shader cache and warm pipeline manifest (full shader-cache impact):** the translation cache key hashes the shader-compiler sources and now records the `native_f16` switch (`646aa11`). Expect a longer first start and some first-run hitching.

- **Flicker-safe GPU defaults (`d301e53`, `2d29284`, `1d1aeea`):** `LARP_REBAR_FAST_PATH` is opt-in again (`lib.rs`), so unordered CPU writes into mapped card memory (heap/object direct, submit-ahead, CPU detile) stay off unless `=1`/`auto`. Host copy-queue batches stay ordered behind graphics/compute (`host.rs`); only an explicit `LARP_PIECES_COPY_UNORDERED=1`/`on`/`true`/`yes` unorders them. `CopyBufferRegion` honours each send's destination offset.
- **Changed-page buffer-object uploads (`2a78d06`, `b55304e`, `3915257`, `e0cdf97`, `584fbf8`, `81af904`, `cfe829a`):** After the first send, closes upload only the 4 KiB pages whose fingerprint changed (`shadow.rs`, `LARP_OBJECT_PAGES`, default on; `=0` restores whole-object sends). Fingerprints are taken before copying, so a page the title writes during the copy is resent rather than skipped. `host/small_fast.rs` plans offset copies with `copy_spans` (last writer wins, no overlapping copies in one list). `staging.rs` adds `Staging::shared()`. `shadow/objdirect.rs` gains whole-object/changed-run in-place writes for `LARP_OBJECT_DIRECT` (opt-in).
- **Reaper offload (`af9da3c`, `bf98fc0`, `c471fd3`, `3e6795b`, `076060d`, `242cf09`, `5d92e27`, `9fa7af1`, `f506122`, `2d29284`):** `renderopt::reap_any`/`reap_boxed` move drops of lists, texture events, query chunks, pool heaps, upload pieces, owned slabs, fed-heap uploads, readbacks and host trims to the background `larp-reaper` thread (bounded queue, inline fallback).
- **Recording/translator priority and scaling (`c82066b`, `f506122`, `bf37060`, `2206b4a`):** `LARP_RECORD_PRIORITY` (default on) raises title recording threads to `HIGHEST` at list reset. Translators default to AboveNormal on every CPU count, with up to 12 translators on 24+ threads (`list/thin.rs`). Mip maintenance runs as a background-class thread.
- **Lock and descriptor contention (`e86b997`, `a752331`, `e26d610`, `2d29284`, `1d1aeea`):** Write tickets park in `WaitOnAddress` instead of 1 ms sleeps (`heapfeed/direct.rs`). `descriptor/host.rs` drains kept slots with the allocator lock released. The striped descriptor sweep is on by default (`LARP_STRIPED_SWEEP`). The in-air write set is an epoch-cached `Arc` snapshot, and the epoch and snapshot are read under one guard.
- **Deferred view-table entries (`d92cdc2`):** Entries the building stage does not read are resolved on first read (`draw.rs`, `LARP_UNBUILT`, default on).
- **Texture and pacing defaults (`fb34a7f`, `db041ba`, `bb5fca6`, `2d29284`):** Batched GPU detile is on by default (`LARP_BATCH_DETILE`). The kept-mip cache scales to `target/8`, clamped 512–1536 MiB, on cards with 9 GiB or more (`mips.rs`). The late-submit limit is 512 on >6 GB VRAM and 256 otherwise (`LARP_LATE_MOST`). The submit-ahead queue grows 64 -> 128 (opt-in path). D3D12 driver background processing is disabled on first host use.
- **World LOD scale hold (`5e3bf9d`, `ec27138`, `1e662ea`, `41ca6ba`):** The configured `lod_scale`/`draw_scale` is restored after the title's start-up and subsystem init reset it, every frame through the settings hook or otherwise on a 500 ms thread. Nothing changes when neither setting is configured.
- **SM 6.2 native f16, opt-in (`acea19e`, `2b5caf8`, `1b6f3f6`, `412693f`, `0d27fc9`, `646aa11`, `2d29284`, `7fac61c`, `59c7130`):** `LARP_HOST_NATIVE_F16=1` (default **off**; needs D3D12 OPTIONS4 support on a hardware adapter) lowers exact f16 ops natively: add/sub/mul, min/max(3), trunc/floor/ceil/rndne, packed add/mul/min/max and conversions. Multiply-adds and transcendentals stay on f32. Half ops never get fast-math flags. With the switch off, lowering emits no 16-bit types, so translated shaders carry no SM 6.2 low-precision flags.
- **Verification:** `cargo test --release --locked --workspace --lib --bins --tests` passed: 2,774 tests at `2d29284`, and the follow-up fixes re-ran green. One run hit a known test race in `pieces::tests::take_keeps_uploads_still_being_prepared_and_cancel_wakes_waiters` (shared global state); it passes on rerun and in isolation. An adversarial review confirmed all fixes. **Not yet verified in game:** the black-flicker A/B and RTX 3080 4K frame-time measurements are pending, so this release makes no performance claim.

## 0.5.8 — Fix missing opaque geometry, tiled lighting & DoF blur, and cross-release pipeline cache reuse

- **Opaque world geometry & indirect mesh draws (`11fed37`):** Restored exact reverse-postorder (`CopyStep`) interleaving in `propagate_copies` (`crates/larp-shader/src/resource.rs`), fixing `copies that do not settle` shader translation failures that dropped 18+ opaque pixel shaders and 80–99 indirect mesh executions per frame since `v0.4.11`.
- **Tiled deferred lighting, hair vbuffer & DoF composite blur (`11fed37`):** Fixed out-of-bounds `USER_ZERO` (`Other(266)`) root-constant reads (`ud[4].x`) across all 11 `#2811` graphics replacement shaders (`tiled_light_rect.hlsli`, `2d0cace65bc05bb2.pixel.hlsl`, `e732a8b4bea4c0dd.vertex.hlsl`, `456f02b52910aabc.pixel.hlsl`, `5bd95fdec765c0d6.mesh.hlsl`, `f841ad74ec6e7367.mesh.hlsl`, `43e24028d4a1faef.pixel.hlsl`, `43fc2af1f70920f1.pixel.hlsl`), restoring full tiled deferred lighting and crisp DoF rendering across all 122 replacement shaders (`usable=122`, `refused=0`).
- **Cross-release pipeline cache reuse (`11fed37`):** Fingerprinted Agility SDK / D3D12 runtime DLLs by BLAKE3 file bytes instead of install path (`crates/larp-gpu/src/pipeline/blobs.rs`) so portable releases sharing the same cache folder reuse compiled pipeline blobs without forced recompilation.
- **6 GB VRAM & pool optimization suite (auto-scaled on `<= 6656 MiB` GPUs):** Fixed the 424-505 MB `AliasPool` double-heap reset leak (`poolheap.rs`, all GPUs); sized `<= 1080p` UI plane 1:1 and enabled universal `LARP_UI_PLANE=0` (`settings.rs`, `hooks.rs`); extended `placedrt.rs` to float/UNORM RTs and Depth/Stencil targets on native Windows NVIDIA; capped `Shadow::uploaded_copy` (64 MiB), mapped windows (`64/32/0 MiB`), and `card_most_for` (32 MiB) with L0 readbacks (`shadow.rs`, `ownedslab.rs`); routed `staging` arenas and `Pool::Bind` to system upload memory; tightened `heaps.rs` (16 MiB `TINY_CARD_HEAP`, 4 MiB `CardGeomTiles`), `pieces.rs` (2 MiB chunks), `texheap.rs` (16 MiB blocks + `block_ramp`), `mips.rs` (`SPARSE_MILLI=750`, 16 MiB kept limit), `pager.rs` (1600 MiB category target), `cardmem.rs` (65% placement cap + proactive far/mid-band mip thinning leaving near band 3 untouched), `sparse.rs` (250 ms idle unmap), and `rt.rs` (auto prebuilt BLAS compaction + `MINIMIZE_MEMORY`).
- **6C/12T CPU frame-prep, direct recording & 16 GB RAM hardening:** Defaulted `LARP_DEFER_LISTS=0` on `<= 12` logical CPUs (`list/thin.rs`) and closed draw lists in parallel on `SUBRENDER_WORKER`s (`host.rs::close_title`); time-sliced `host::sweep()` into 5 buckets (200 ms) with 256-entry cursor pagination in `evict_idle_placed_textures()` (`resource.rs`); flipped `prelude_fast`/`copy_batch`/`texture_fast`/`mips_fast` and `scoped_barriers` to default ON; added TLS `FastMap` `Batch`, zero-QI COM upcasts, `stated_batch`, `draw.rs` pipeline cache + `rt::heap_structures` epoch memo, `even_pacing` at `<= 40 FPS`, and DLSS Preset E (CNN) default on Ampere / `<= 6656 MiB`; fixed `evict_cold_psos` 768 MiB hysteresis + skipped unasked in-world warming on `<= 12T`, added `drivercache` exponential backoff (`BELOW_NORMAL`), tightened `copyslab` (64 MiB) & `dstorage` (32 MiB) on `<= 16 GiB` RAM, and tuned `<= 12T` thread priorities (`placement.rs`, `dstorage.rs`, `audio.rs`, `apu/workers.rs`, `subrender.rs`).

## 0.5.7 — Audit hotfixes: HDR scRGB & DLSS-G display resync, 6–8 GB VRAM thrash fix, HLE thread safety, and SM 6.6 shader fixes

- **HDR, Streamline & DLSS-G (5ad2360):** Preserved scRGB (G10_NONE_P709) for R16G16B16A16_FLOAT swap chains on HDR display changes (hdr.rs), released DLSS-G before SetColorSpace1 (host.rs), moved ocus_regained re-arm ahead of slSetConstants/slSetTagForFrame (dlssfg.rs), and synced SL_DISPLAY_EPOCH on count == 0 transitions.
- **6–8 GB VRAM & RT/DriverCache (5ad2360):** Gated D3D12MA empty-block destruction on used > target (cardmem.rs, 	exheap.rs) and capped over_placement reclaim at kept_limit / 2 below 	arget (mips.rs) to break the 6–8 GB kept-texture thrashing loop; separated busy-gate deferrals from unmapped-view skips in drivercache::take_out and guarded 
t/opt.rs prebuild memo against zero-size PrebuildInfo.
- **HLE thread safety & DStorage (5ad2360):** Extracted entry_rva before CreateThread to eliminate the orig_parameter UAF/race (placement.rs), keyed THREAD_ENTRY_RVA by GetThreadId() with EvictOnExit cleanup, gated hardcoded trampoline RVA  x221_5ea0 on joinwake::known_build_base(), clamped Destinations::key size class to 31 (dstorage/destinations.rs), and hooked WAIT_RESET before WAIT_END (joinwake.rs).
- **SM 6.6 replacement shaders (5ad2360):** Fixed the detail-normal overlay else branch for 	ex1.z >= 0.5f (47ec43235084505f.pixel.hlsl), clamped table-loaded descriptors to NULL_SLOT (0e293b1b8fa5a77.pixel.hlsl), added bit-31 in_heap (
aw_view/
aw_at) handling in RT shadow tile classification (classification_list_counts.hlsli, 4e9b58cc637d9272.compute.hlsl), and clamped octahedral visibility coords + guarded 
sqrt(0.0f) in DDGI (27eda70a9b51b1b7.compute.hlsl).
- **Verification:** scripts/check.ps1 green (2,757 runtime tests, 56 launcher JS tests, 160 launcher Rust tests, 0 new warnings) + independent dual-verifier PASS reviews.
## 0.5.6 — Visual corruption fixes, shader compiler & SM 6.6 overhaul, RT/CPU/HLE contention wins, and VRAM pooling

- **Visual & stability fixes (51d6c1f, dd74fa1):** Removed unsafe cbv_gpu_cache caching of GPU-written 	ouches_cards_own buffers and card_constants snapshots in draw.rs, restored the single-address contract for pieces in release-only 	ry_find_with_span (shadow.rs), and added typeless RTV clear_format validation, SYNC_SPLIT discard barrier syncing, and compute-queue write barrier layout fixes in arriers.rs.
- **Shader compiler & AMD RDNA WaveSize(32) (932270d):** Ported 20 shader compiler optimization modules (inite_legacy_mul, lm3, lm_bounds, odka_passes, ounded_loops, load_vec, structural W5-T253-BYPASS, 
euse/uniform_analysis/uniformity, mesh_fold/mesh_fold_v2, cbv_remat, lds_preload, pressure, 	ile_alloc, 	ile_balance) plus AMD RDNA2/3/4 WaveSize(32) override and Wave64 early-out retranslation.
- **16 SM 6.6 replacement shaders & bloom box fix (4bc47a1):** Added deferred main lighting (1cd9bc634417a981, 78a7a69c077ecfdc), DDGI filter (27eda70a9b51b1b7), ray bin offsets (2809db6c31de483d), depth dilation (488b12f581b37bfc), FP16 MatMul (8425d3c03df62a0), auto-exposure histogram (d46520032208bed), bloom box artifact fix (6318f669e4f17d65), RT shadow tile classification, and hot G-buffer/alpha-cutout pixel shaders (keeping broken foliage mesh shaders excluded).
- **RT, CPU, HLE & VRAM pooling (8f938b0, dd74fa1, 151ac3c):** Added 6 default-on RT CPU micro-optimizations + TLS record scratch (
t/opt.rs, 
t/scratch.rs), work-priced inline shadow flushes (shadow/wide_small.rs), 16,384-stripe descriptor locks (descriptor/host/stripes.rs), card_pool.rs (4 MiB device-local pool for ≤ 256 KiB buffers), copyslab.rs, drivercache.rs pipeline::make::busy() gating, joinwake.rs, O(log N) dstorage/destinations.rs, and SetThreadSelectedCpuSets hybrid audio/RVA 	hread_policy.rs.
- **Verification:** scripts/check.ps1 green (2,751 runtime tests, 56 launcher JS tests, 159 launcher Rust tests) + 1,406/1,406 larp-gpu tests green after 51d6c1f.
## 0.5.5 — Lightweight system-tray mode with WebView2 teardown while playing

- **Background system-tray mode (`ab957e3`):** Launches `neovi.exe` into a lightweight Windows system-tray host (~3.4 MB RAM, ~0% CPU/GPU) by destroying the WebView2 UI window while the game is running instead of merely minimizing it, eliminating WebView2's background CPU/GPU/RAM usage during gameplay.
- **Tray menu & safe window close (`ab957e3`):** Adds a notification-area tray icon (`Open NeoVI`, `Stop Game`, `Open Logs Folder`, `Quit NeoVI`, plus left-click to restore), sends accidental `X` closes while playing to the tray instead of killing the game, and automatically reopens the launcher when the game exits.
- **Zero-IPC background logging & instant hydration (`ab957e3`):** Skips Tauri IPC event emission while the UI is closed, keeps `launcher.log` and a bounded Rust ring buffer (`500` lines / `256 KB`) updated, hydrates live status/timer/logs via `process_snapshot` when reopened, and guards the frontend 1-second ticker with `document.hidden`.
- **Verification:** Launcher JS tests (`56/56`, including all 12 locale catalogs), `tsc --noEmit` + `vite build`, and launcher Rust tests (`159/159`, 0 warnings) all green.
## 0.5.4 — AMD Wine/Proton fix, early deferred list retirement, NVIDIA material-flicker opt-in, scan buffer reuse, and CJK IME suppression

- **AMD Wine/Proton stability (`b8118e5`):** Defaults `LARP_PLAIN_INTS` off on AMD under Wine/Proton (vkd3d-proton -> RADV/ACO) while keeping it on for native Windows AMD (`amdxc64`), and hashes effective `plain_ints_enabled()` into `shader_cache.rs` (`#2914`).
- **Deferred command-list retirement & visual-stability defaults (`67bf916`):** Retires idle/abandoned deferred command-list payloads before pooling in `list/thin.rs` (`#2817`), adds opt-in `LARP_NVIDIA_MATERIAL_FLICKER=1` with its 948-hash graphics profile and warm-manifest identity (`#2749`), makes `LARP_LIGHTING_SPLIT` and `LARP_P11_SPLIT` opt-in (`#2751`), and defaults `LARP_PINGPONG_EXCHANGE` off with regression tests (`#2835`).
- **Chinese/CJK IME suppression (`bc8022e`):** Disables IMM32 and TSF for the game process (`ImmDisableIME`, `ImmDisableTextFrameService`), detaches window IMM contexts (`ImmAssociateContextEx`), and swallows `WM_IME_*` messages in both `larp-gpu` and `larp-hle` window procs without altering system keyboard layouts (`LARP_KEEP_IME=1` opt-out, `#1433`/`#2851`/`#2909`).
- **Shader discovery buffer reuse (`028a936`):** Reuses a single scan buffer across files in `translate/discovery.rs` and `translate/prepare.rs` with overlap preservation, window cap shrinking, and exact-size OOM retry (`#2905`).
- **Verification:** `scripts/check.ps1` green (2,623 runtime tests, 56 launcher JS tests, 158 launcher Rust tests).

## 0.5.3 — GPU hot-path overhaul, AVX2 SafeCopy & DSP, DoF-off skip, Streamline display resync, and 8 GB VRAM / 16 GB RAM fixes

- **GPU hot-path & memory fixes (`69d964d`, `85a61fb`, `81af430`):** Replaced leaked descriptor-heap snapshots with generation-keyed TLS buffers (`#2886`), added 1-bit MRU `PromotedStageCache` (`#2879`), removed hot-path locks/allocations across `descriptor`, `draw`, `host`, `list`, `pieces`, `query`, and `shadow` (`#2870`), detached stale RT instance tables during the 1 Hz host sweep (`#2892`), and reclaimed kept mip textures / D3D12MA empty blocks / loose shadow windows past `placement_cap` while enabling `LARP_PIPELINE_RECOVERY` by default on 16 GB systems (`#2904`).
- **AVX2 SafeCopy & HLE DSP (`69d964d`):** Added AVX2 non-temporal `vmovntdq` + `prefetcht0` + `sfence` copy path in `safecopy.rs` with full VEH fault recovery and `LARP_SAFECOPY_NT=0` opt-out (`#2869`), plus AVX2+FMA 4-partition convolution reverb and radix-2 FFT butterflies in `larp-hle` `dsp.rs` (`#2866`).
- **DoF-off composite skip (`97543f4`):** Skips both PSO compilation and draw/indirect submission for the `456f02b52910aabc` DoF bokeh overlay pass when `depth_of_field = off` and blend/depth/store invariants hold (`#2890`).
- **Streamline/DLSS-G monitor move resync (`2dc231b`):** Tracks settled monitor identity, bounds, and refresh rate across borderless and windowed moves, pauses Streamline/DLSS-G and FSR pacing during transient refits, and cleanly releases/re-arms DLSS-G, HDR cache, and pacing once settled (`#2899`).
- **Opt-in submit-thread fast paths & unsigned DLSSNR (`e1adc38`, `69d964d`):** Added default-off `LARP_COPY_BATCH`, `LARP_SMALL_FAST`, `LARP_PRELUDE_FAST`, `LARP_WAITING_FAST`, `LARP_TEXTURE_FAST`, and `LARP_MIPS_FAST` flags (with `VODKA_*` aliases and `RUNTIME_ONLY` manifest registration, `#2882`), and opt-in `LARP_DLSS_NR_ALLOW_UNSIGNED=1` / RTX-gated launcher toggle for custom unsigned `nvngx_dlssnr.dll` builds (`#2887`).
- **Verification:** `scripts/check.ps1` green (2,601 runtime tests, 56 launcher JS tests, 158 launcher Rust tests), plus 1,367/1,367 `larp-gpu` tests with all `#2882` fast-path flags enabled.
## 0.5.2 — GPU promoted caches, priority inversion fix, and coalesced card-copy barriers

- **GPU promoted caches (`dd35ee4`, `8a7160c`):** Keeps promoted CBV/SRV caches across read-only mesh and indirect draws (only bumping epochs for stages that store or are replaced), caches heap tables by `(list, heaps)` in `heap_buffers`/`view_shifts` (port of `skuza-oss/vodka#2864`), and caches `card_constants` snapshots in `promoted_cbv_gpu`.
- **Coalesced `card_copy` enhanced barriers (`8a7160c`):** Defers `card_copy_after` into `HostList`'s pending barrier flush (`card_copy_after_batch`, mutually exclusive with queued title barriers) so back-to-back `card_constants_at` / `card_srv_padded` copies emit one batched post-copy barrier group right before the next GPU action or title barrier.
- **Thread priority & launcher default (`8a7160c`):** Defaults `LARP_SUBRENDER_BOOST_PRIORITY` to off (keeping `above`/`highest`/`critical` opt-in) so recording workers do not preempt `NORMAL`-priority deferred-list translators before submission, adds `SubmitterBoostGuard` in `thin::submitted()` while draining incomplete recordings inline, and aligns `LaunchOptions::default().subrender_workers` to `5` (matching `async_compute: true`).
- **Verification:** `larp-gpu` (1,339 passed), `neovi` `subrender` (21 passed), and `neovi-launcher` (157 passed) green.

## 0.5.1 — Wave 0.5 hotfixes: GPU RT/present/core, runtime and launcher fixes, and shared shader bodies

- **GPU ray tracing (`gpu-rt-wave05-hotfixes`):** BLAS range sharing is marked only once a copy is admitted (`share_blas_range` no longer freezes a source range on failure), post-build slot ownership is snapshotted once so barriers and `give_sizes` agree, `drain_ended` and `KeptLease` handling is tightened, and the N19 fixes landed. Merged onto the batched `publish_builds` path, which keeps its own stale-generation guard.
- **GPU presentation (`gpu-present-wave-05-hotfixes`):** Fixes N1, N4, N18 (DLSS), N20-N22, and overlay/DLSS corrections; overlay glyph blending uses the sRGB lookup table.
- **GPU core (`wave05-lane-hc1-gpu-core`):** Tighter upload ordering, memory accounting and shader-cache work, plus structure-index bitmap tracking and heap-feed in-place write handling.
- **Runtime & launcher (`wave05-lane-hb-runtime-launcher`):** Guards timer delivery, decommits and sampler lifetimes in HLE, fits the HUD hook code in one RX page, adds bounded-pool saturation handling to `xasync` (with a deadlock regression test), makes DStorage batch de-duplication linear, and carries the launcher fixes (N2, N29-N34).
- **Shaders & compiler (`shader-compiler-hlsl-corpus`):** Fixes float bounds, atomic dependencies, liveness convergence and exact FMA lowering, shares equivalent shader bodies through common `.hlsli` files (about 24k fewer lines), and guards wave, buffer and meshlet access. `ray_safe` is applied to the shared screen-probe and deferred-gather bodies, and the TraceShadowRays 64-on-32 wave fix keeps the #1033 `_wave_pair` form.
- **Verification:** `scripts/check.ps1` green on the merged tree (2,570 runtime tests, 56 launcher JS tests, 157 launcher Rust tests).

## 0.5.0 — Vodka 0.7.3 parity, community optimizations, 5x/6x frame generation, and faster CI/release builds

- **Upstream parity & feature work:** Brought NeoVI to parity with skuza-oss/vodka v0.7.3 and landed the useful community optimizations: DLSS frame generation up to 6x where supported, `Frame Warp reach` (`LARP_FRAME_WARP_MAX_DEG`) and `Falling rain` (`LARP_RAIN_FIX`) settings, plus a broad `larp-gpu` / `larp-hle` / `larp-shader` performance and fix pass (ran-list bitmap recycling, queue/pipeline/heap updates, DStorage, audio and input fixes).
- **Branding cleanup:** Removed leftover Vodka naming from startup errors, generated DLSS configuration, launcher internals and docs. `LARP_BATCH_DETILE` and `LARP_SCOPED_BARRIERS` are the preferred names, and the `VODKA_` aliases still work. Legacy install/rollback detection and upstream credits are preserved.
- **Launcher:** Added 5x and 6x to the Frame Generation selector (capped to 2x for FSR and for XeSS on non-Intel GPUs, to 4x for XeSS on Intel Arc, with automatic clamping when the generator changes), exposed `Frame Warp reach` and `Falling rain` in the Upscaling and Graphics pages, and added all new strings to the 11 non-English catalogs, which fixes the Arabic catalog test failure.
- **Build & CI speed:** Parallel `neovi.exe` + `neovi-launcher.exe` release builds overlapped with the UI build and NSIS packaging, content-hash DXIL cache, sccache, split `check-runtime` / `check-launcher` jobs with an aligned launcher target cache, `skip_checks` release dispatch input, NSIS and shader-replace caches, Linux CI caching, `[profile.dev] debug = "line-tables-only"` (PDBs 58-81% smaller), scoped dev `opt-level`, consolidated `larp-shader` integration tests, and removal of the stale-sidecar mtime shortcut. Windows checks dropped from 12m33s to about 5-7 min.
- **Warnings:** Eliminated all 36 `larp-gpu` `dead_code` warnings across default, `diagnostics`, `replay` and test builds.

## 0.4.15 — Full-system performance/visual pass, GPU memory/RT/pipeline rework, and shader fixes

- **GPU submission, draws & descriptors (`8ff6ea9`, `87edceb`, `e09ec1e`):** Gated `Host::card_before` on `card_dirty_due()`, reused `PLANNED` `FastMap` and `coalesce_batches` scratch, streamed `sendprep` without unused `LIVE` allocations, swapped hot-path SipHash maps to `FastSet`/`FastMap`; added direct `copy_bundle` descriptor copies, skipped `RANGED`/`RANGED_ENTRIES` locks when unranged, gated `input_buffers` on `!cpu_rects`, cached null/constant promoted table SRVs, dropped redundant `USER_GROUP_BASE = 0` writes, removed duplicate `in_upload_block` scans, used `SmallVec` in `barrier_groups`, and fixed `list::read_back` owned `note_gpu_work`/`bump_indirect_epoch`; added `LARP_OBJECT_DIRECT` slab, tightened idle trims, and fixed `place_move`/`read_to`/`BaseVertexLocation`.
- **GPU memory, textures, RT & pipelines (`8c293ba`, `12f4eb1`, `ca745a5`, `2efd1ff`, `7f2d9ba`, `ecdeb2b`):** Parallelized `texevents::take` `Bytes::Waiting` detiling, replaced per-page `SeqCst` fences in `memory::Copies` with 64-bit `write_volatile`, and scoped copyback UAV barriers; split RT/DS `D3D12MA` pools, added opt-in ramp/alias/residency tiers, and fixed `poolheap`/`wcdemand` hazards; added opt-in extra format casts, sparse chunk override, title-cast retry, and typed neutral SRVs; fixed non-AMD RT compaction queries / `LARP_RT_COMPACTION=0`, deduped kept leases, and closed the `bvh` arena race; activated warm-run container shedding via `SHADER_INDEX`, bounded cold PSO eviction, throttled headroom, and removed unused `copyheaps`.
- **PostFX, UI & HDR10 (`574bc51`, `221e0b8`):** Aligned `ui_surface::color_alpha` to `DXGI_FORMAT_R8G8B8A8_UNORM_SRGB` with consistent `UNORM`↔`UNORM_SRGB` handling across `planes`, `overlay`, `host`, and `dlssfg`; flushed pending barriers before raw `mask_composite::combine` and `rr::convert::record` dispatches; skipped `pow` on transparent HDR10 HUD pixels; used `SmallVec` in `dlssfg::dispatched`; refined overlay/planes precision, cleared HDR metadata, upgraded DLSS/RR masks, and tightened idle reclaim.
- **Shaders & compiler (`963be0a`, `10e36f4`, `5a81c76`):** Hoisted `zero_term_bias`/`records_shift`/`palette_shift` out of the RT candidate loop in `trace_shadow_rays.hlsli`, gated `tex86.Load` in `tiled_light_rect.hlsli`, simplified constant `mul_legacy` in `volumetric_froxel_march.hlsli`, clamped G-buffer `f0` and temporal GI `tonemap_inv` against `NaN`, and replaced double `rcp` in `prop_foliage_gbuffer.hlsli`; precomputed `merge()` use counts (`O(N²) → O(N)` ballot fold), added bit-exact float `Op::Cmp` self-folds and `fast` `-1.0` mul, added exact `fma_f32_exact`, fixed `s_bcnt1`/float bounds, and trimmed translator peak RAM.
- **HLE, runtime & docs (`25ebcc7`, `e2bf221`, `876ec16`):** Cached `GetCurrentProcessId` + `[u32; 256]` `MapVirtualKeyW` LUT and skipped unassigned VKs in `gameinput.rs`; moved DualSense WASAPI haptics to `AUDCLNT_STREAMFLAGS_EVENTCALLBACK` + `WaitForSingleObject`; skipped `PROMPT_MOTION` lock when `KeyboardMouse` is active; reused `Scratch::intermediate` in `inflate_cache`; passed precomputed BLAKE3 hashes via `warm_container_with_hash`; stat-gated 300ms `bindings.ini` polling; added `dstorage` headroom, idle shrinks, ramp fast path, RX checks, and bidirectional `alloc_near`; refreshed GitHub page, `README.md`, docs, and issue templates.

## 0.4.14 — CI fixes, Linux packaging alignment, and standalone NeoVI decoupling

- **Windows CI & 8.3 short-path support (`crates/larp-gpu/src/dlss/nr/runtime.rs`):** Fixed `local_copy()` to expand DOS 8.3 short names (e.g. `C:\Users\RUNNER~1\...` on `windows-2025` runners) via `GetLongPathNameW` while every ancestor and the model handle remain pinned with `FILE_SHARE_READ`, keeping `same_location()` strict and adding `local_copy_accepts_dos_short_path_without_weakening_comparator` plus RAII temp-dir cleanup guards.
- **Linux CI & native candidate packaging (`linux/`, `launcher/src-tauri/`, `.github/workflows/linux.yml`):** Aligned `NEOVI_BUILD_ID`, restored `NEOVI_SOURCE_COMMIT` / `NEOVI-SOURCE` ELF embedding, fixed uppercase `NEOVI-BUILD-ID` / `NEOVI-SOURCE` patterns in `package.py` and tests, aligned `pnpm 12.29.0`, added `launcher/src-tauri/icons/icon.png` (extracted from `icon.ico` for Tauri on Linux), switched stale `larp-launcher` binary paths to `neovi-launcher`, fixed ShellCheck `SC1007` in `linux/tests/launcher.sh`, silenced non-Windows `unused_mut` in `process.rs`, and scoped `linux/tests/native_smoke.py` to window startup/shutdown (since `--play` / `platform/linux` quick-play is not yet ported).
- **GitHub Actions Node 24 upgrades (`.github/workflows/`):** Upgraded `actions/checkout@v6`, `actions/setup-node@v6`, `pnpm/action-setup@v5`, and `actions/github-script@v8` across all workflows to eliminate Node 20 deprecation warnings.
- **Standalone NeoVI decoupling (`scripts/build-release.ps1`, `README.md`, `linux/README.md`, `apps/larp/src/translate/prepare.rs`, `scripts/tests/get-runtimes.ps1`):** Removed hardcoded `Upstream Base: skuza-oss/vodka v0.7.3` metadata from generated release notes, `BUILD-INFO.txt`, and `release-manifest.json`; reframed `README.md` as a standalone project while preserving full upstream attribution in License & Credits and all legacy migration/rollback guards; updated remaining `VODKA` / `vodka.exe` strings in `linux/README.md`, `prepare.rs` tests, and `get-runtimes.ps1`.
- **Verification:** `Windows checks` CI passed green on `2981d74` (`49498541881`, `12m27s`); local `scripts/check.ps1`, `scripts/tests/build-release.ps1`, `scripts/tests/get-runtimes.ps1`, `linux.tests.test_package`, and `larp` `translate::prepare::tests` passed.

## 0.4.13 — Audit fixes, memory/VRAM pressure overhaul, live warnings, hardware recommendations, and paired launcher sync

- **Launcher paired build sync (`config.rs`, `updater/history.rs`, `main.rs`, `main.ts`):** Added streaming `NEOVI-BUILD-ID` scanning and `sync_paired_core_exe()` so opening a release launcher beside its matching `neovi.exe` automatically repoints a stale standard runner from an older build folder (leaving dev builds and custom-named runners untouched), plus live mismatch alerts with a one-click **Use matching neovi.exe** button on **Play** and **Game & Paths**.
- **Launcher live compilation warnings & hardware recommendations (`hardware.rs`, `pcsetup.rs`, `compileWarnings.ts`, `main.ts`, 12 locales):** Added `GlobalMemoryStatusEx` total/available RAM and commit headroom telemetry, live inline warnings for `prepareMode`, `lazyPipelines`, `subrenderWorkers`, and `asyncCompute` thresholds (matching `larp-gpu` and `subrender` rules), hardware-aware defaults on fresh installs, a `compile_preset` check in **PC Setup**, and one-click **Apply recommended** callouts across **Play**, **PC Setup**, and **Settings → Advanced** (translated across all 12 locales).
- **39 verified audit fixes & F7b RT shader CSE (`e60fe51`):** Landed the full Neon-validated audit batch across `larp-gpu`, `larp-shader`, `larp-hle`, `apps/larp`, and `launcher`, removed 248 additional dominated `view_shifts.Load<uint>` calls across 20 RT compute shaders (`-2,864` total across 47 RT shaders), and fixed the two `--features diagnostics` compile errors.
- **Runtime RAM & VRAM pressure overhaul (`apps/larp`, `larp-gpu`, `d3d12ma`, `larp-hle`, `larp-shader`):** Added `D3D12MA::TrimEmptyBlocks` with unified `reserve_grow`/`reserve_place` spend tracking and tight-budget hysteresis in `cardmem`; shed persisted DXIL after drained pipeline batches and shared replacement bytes via `Arc<[u8]>`; added idle trimming and tighter caps across `cardzones`, `copyback`, `descriptor`, `detile_gpu`, `dlss`/`dlssfg`/`streamline`, `drivercache`, `heapfeed`, `heaps`, `host`, `mips`, `overlay`, `ownedslab`, `pager`, `pieces`, `planes`, `poolheap`, `residency`, `rr/convert`, `shadow`, `sparse`, `staging`, `texevents`, `texheap`, `ui_surface`, `watch`, `wcheap`, and `inflate_cache`; added `PipelineState` ZST when `!diagnostics`, `structure::release_tables`, `bitcode::clear_id_maps`/`write_into`, and demand-commit gating + `free_near_data` rollback in `hooks.rs`.
- **Verification:** `scripts/check.ps1` green (`2,318` workspace tests, `56` launcher JS tests, `153` launcher Rust tests, `3` issue-logs tests, `build-release.ps1` checks); clean paired `neovi.exe` + `neovi-launcher.exe` portable release.

## 0.4.11 — larp-shader compile-time CPU and RAM optimizations

> **Note:** Build and verification run at the Final Gate immediately following this commit (all Phase 1–6 edits complete across `v0.4.6` → `v0.4.11`).

- **R6 `H-13`, `L-5`, `L-6` (`emit/mod.rs`, `by_hash.rs`, `shader.rs`, `container.rs`, `abi.rs`, `host.rs`, `made.rs`, `meshexact.rs`):** Compute `hash` / `ProgramMeta` once with `*_of(hash)` helpers and length-guarded `code_key`; cache `LARP_NO_LIVE_QUADS`, lazy `form1`, dedup `without_skips`/`constant_edges`, skip `psv_interps` on CS; eliminate `.clone()` loops, preallocate `container`/`shader` buffers, zero-alloc `find_nul`, lazy `abi` `views_all` & stamped `loop_depths`, flat `D3D12_DESCRIPTOR_RANGE1` vec, `FxHashMap`/`FxHashSet` + stack buffers in `made`/`meshexact`.
- **R6 `H-14` Tier A + opted-in Tier B (`f16native.rs`, `interphigh.rs`, incl. `H-6` op-model sync):** Reuse internal `FxHasher` + `get_mut` fast path, gate bookkeeping/counting strictly on `Report` mode (zero counts in `Live`), and sync `f16native.rs` op models/counts (`41/26`, `22/20`, `18`).
- **R6 `H-16`, `M-18`, `M-26` (`sites.rs`, `guarded.rs`, `wave.rs`, `own_bits.rs`, `alike.rs`):** `FxHashMap`/`FxHashSet`, saved `proven_compares`, zero-alloc `exec_kept`, memoized `kept.derive`; eligible-`Select` early-out, lightweight `natural_loop_blocks()` when `!allow_loops`, double-negation elimination; borrowed `Src<'a>` / `Tracked::Unknown`, shared `wave::sections`, skipped `operand_reads()`, dense `Vec` in `alike`.
- **R6 `M-19`–`M-23`, `M-28`, `L-9` (`ir.rs`, `gfx10/*`, `resource.rs`, `structure.rs`, `io.rs`, `spill.rs`):** Generation-stamped `StallCtx` + dense worklists in `without_skips::stalls`, `Vec<u128>` + stack bitsets in `unspill`/`effects`/`build`; numeric opcode matching in `gfx10`; zero-alloc `SourceLeaves<'_>` + memoized `sum`/`carried` + `binary_search_by_key` in `resource.rs`; dense `Lanes` + `implies_with` + `all_atoms_with` in `structure.rs`; lazy PS `Halves` + worklist mesh propagation + `O(N)` `spill.rs`; Tarjan SCC, path-compressed phis, inline `Successors`, move `inputs`.
- *Note:* `H-15`, `M-24`, `M-25`, `M-27`, `L-1`–`L-3` (`lower.rs`, `bitcode/opt.rs`) were committed in `v0.4.9`; `L-4` (`bitcode.rs`) was committed in `v0.4.10`.

## 0.4.10 — larp-shader strict-FP cone precision and dead class-check cleanup

> **Note:** Build and verification deferred until the Final Gate after Phase 6 (`v0.4.11`). Because Phases 4–6 ran in parallel by disjoint file groups, `bitcode.rs` also carries Phase 4 `M-17` (safe subset) and Phase 6 `L-4`; `lower.rs` and `bitcode/opt.rs` Phase 5 items (`H-1` seeds, `M-16`) were committed with `v0.4.9`.

- **R6 `H-2` (`bitcode.rs`):** Resolve `root_global(ptr)` walking `Op::Gep` chains via lazy `StoreIndex` (skipping non-private constant tables, scoping stores per global with fallback for unresolvable pointers), raise `may_be_non_finite` depth `2 → 4`, and recognize `Exp(FMin(x, k))` for finite `k <= 120.0`.
- **R6 `H-1` narrowed safe design (`bitcode.rs`, `intersect.rs`, plus `lower.rs`/`rayquery.rs`):** Keep `note_class_input` seeding all `larp-shader` bit-level float checks and narrow `OWN-3`'s integer `Op::Cmp` rule to IEEE special constants / masked exponent checks (allowing `0` only after `& 0x7fff_ffff` / `& 0x7f80_0000` / `& 0x8000_0000`, so bare `asuint(packed) == 0` stops tainting). Added targeted strict-FP unit tests.
- **R6 `M-16` (`bitcode.rs`, plus `lower.rs`/`opt.rs`):** Remove uncalled `note_class_product` (keeping `class_inputs`/`note_class_input` active for safe `H-1`; `has_class_check` and `relax_class_products` removed in `v0.4.9`).
- *Co-committed from parallel Phase 4/6 file ownership:* `bitcode.rs` `M-17` safe subset (`FAbs`, `Exp`, sign-clear `FMin`/`FMax`, bounded `Op::Phi`; `Sqrt`/`Saturate`/`Frac` excluded) and `L-4` (CSR `strict_fp_insts`, `FxHashMap` `coalesce_exchanges`, shared `rpo_and_preds`).

## 0.4.9 — larp-shader bit-exact DXIL codegen and optimizer wins

> **Note:** Build and verification deferred until the Final Gate after Phase 6 (`v0.4.11`). Because Phases 4–6 ran in parallel by disjoint file groups, `lower.rs` and `bitcode/opt.rs` also include their Phase 5/6 items (noted below).

- **R6 `H-3`, `H-4`, `H-5`, `H-6`, `H-7`, `H-8`:** `quad_lanes` / `first_lane` wave32 & constant shortcuts (`lower.rs`); `waveGetLaneIndex`/`waveGetLaneCount` classified `Effect::Pure` (`opt.rs`); `dedup_barriers` union-merging with `Effect::Lanes` break & `2` subsuming `4` (`opt.rs`); `f16_short`/`f16_emulated` shared `a13` and `exact || rtz` (`lower.rs`); `image_gather4_l*` `lod <= 0.5`, zero-offset elision, `dims0` cache, and finite-guarded `rounded_points` (`lower.rs`); `clamp_tmin`, `ray_valid` `SLE` bit trick + paired `ORD`, and reused opcode `209` (`rayquery.rs`).
- **R6 `M-1`–`M-13`:** `canonical_cmp`, exact int/shift/compare identities, post-widening/FMad `FOLD|LOADS|DOM_LOADS` + ungated int `simplify_nextgen_idioms`, Wave32 `ballot.x == 0` -> `!waveAnyTrue`, `cur_mask & (cur_mask - 1)` (`opt.rs`); `wave_base` `Some(0)` + skipped 3-dword LDS for `group <= 32`, uniform `wave_base`/`wave_half`, partner-only reload, `add_halves`/`half_sum` masks, FTZ-safe normal/inf signed-zero bypass, redundant 16-bit masks, `v_permlanex16_b32` & `*ashrrev_i16` (`lower.rs`); `UMin`/`UMax` (`meshcounts.rs`).
- **R6 `L-7` (excl. done `pairs.rs:902`), `L-8`:** `WAVE_PREFIX_OP`, constant-lane `WAVE_READ_LANE_AT`, deferred `local_geps`, zero-clone `demote_phis`/`one_exit` (`pairs.rs`, `loops.rs`); remove dead `postfx::active()`, gate `composite`, single decode per program, lazy `halves`, reused `fcmp oeq` (`rect.rs`), `emit_float_class` shortcut, `legacy_mul` `a == b` (`lower.rs`).
- *Co-committed from parallel Phase 5/6 file ownership:* `lower.rs` (`H-1` seeds, `M-16`, `M-24`, `M-27`, `L-1`, `L-2`) and `bitcode/opt.rs` (`M-16`, `H-15`, `M-25`, `L-3`).

## 0.4.8 — Active HLSL replacement shader optimizations

> **Note:** Build and verification deferred until the Final Gate after Phase 6 (`v0.4.11`).

- **R6 `H-11` (48 active CS):** Remove 32 dead `groupshared uint _NN[512]` arrays (`-2 KiB` TGSM/wg each) and 45 dead writes; guard entry LDS zero-init + `InterlockedAdd(..., 32u, first)` on `WaveGetLaneIndex() == 0u` across 10 CS (`-992` atomics/wg in `b8f3f797`, `-62`/wg in 9 others); collapse 55 duplicate `spvTextureSize` queries (`86 → 31`) across 13 CS.
- **R6 `H-9` (`trace_shadow_rays.hlsli`):** Move owner-match early reject before `records` load, drop always-zero `0x90000FAC` mip-shift repack, and fetch `heap_tex2d(NonUniformResourceIndex(...))` once.
- **R6 `H-10` (`191ecaed66eea3b1.compute.hlsl`):** Sink `geo_n`/`d_nx`/`d_ny` into `if (do_geo_off)`, guard lines `435-764` on sky `stencil_lo != 7u` (keeping Barrier 2 and `WaveActiveAnyTrue` at depth `1`), simplify `do_contact` and `saturate(pmax(x, x))`, sink 36 conditional `list_word`s + 6 `view_shift`s, coalesce contiguous `view_float`/`view_dword` rows with `Load2/3/4`, and share `half_x`/`half_y` while preserving fused `fmad`.
- **R6 `H-12` (`34fb51b8a0312e82.compute.hlsl`):** Use bit-identical `if (blendFactor != 0.0f)`, replace `normalize(prevRay * negMaxPrevDepth)` + `-dot(...)` with `normalize(prevRay)` + `+dot(...)`, reuse `hwSum`, and drop dead `t_tables`/`table_word_at`/`t1Base`.
- **R6 `M-14` (`2dc364df`, `940c2635`):** Cache `risRaw`/`fbRaw` to remove redundant `probeBuf.Load3` (guarding `selectedProbe < 0`).
- **R6 `M-15` (targeted + bulk across 81 active non-hero shaders):** Complete all 13 targeted duplicate-load/hoisting/44 B `Load4+Load4+Load3` volume-loader fixes (with uniform `(vs & 3u) == 0u` + wrap/`MAX_BYTE` guards), remove **4,647** dominated duplicate `table_lists.Load`/`t252` loads across 57 files (`518` `_tl_` temps), and coalesce **2,750** safe scalarized `Load<uint>` runs (**-4,868** scalar loads across 55 files).
- **R6 `L-10` (opt-in: `f841ad74ec6e7367.mesh.hlsl`, `5bd95fdec765c0d6.mesh.hlsl`):** Reuse `svWorldPos` in place of redundant `mad` reconstruction.

## 0.4.7 — larp-gpu shader tiling, Frame Warp, FG/NR and CPU optimizations

> **Note:** Build and verification deferred until the Final Gate after Phase 6 (`v0.4.11`).

- **R5 `H3`, `H4` (`dlss/nr/shader.hlsl`, `dlss/nr.rs`):** Add split `#define` variants with `[9][9]` LDS tile cache (`1,944 B`, covering tiny `65..=74` px windows) for `resolve_pass`, exact-rational `[12][12]` LDS tile (`1,728 B`, gated on `8*src <= 11*work`) + exact `2×2` shortcut + `UntiledBox` fallback for `encode_pass`; move OOB early returns strictly after `GroupMemoryBarrierWithGroupSync()`.
- **R5 `H5` (`sharpen.rs`, incl. `rsqrt` opt-in):** Default `LARP_SHARPEN_RCAS_TILE` on for linear HDR RCAS and add `10×10` LDS tile (+4 corners on lanes `32..35`) for linear HDR CAS; opt in to `rsqrt(m * (1.0 + m))` with updated CPU reference/test parity; keep `#[cfg(feature = "replay")]` live/capture hooks active via lazy `replay_direct` baseline.
- **R5 `M1` (`dlssfg.rs`, `framewarp.rs`, `framewarp/margin.rs`, `host.rs`):** Tag `work.output` directly in `COPY_SOURCE` for Streamline (eliminating the `kept` copy on the serialized graphics queue) and crop Direct Frame Warp `margin` `targets.out` directly into `back` via `CopyTextureRegion` (skipping `eng.output` + 4 barriers; DLSS-G + Margin crop remains deferred).
- **R5 `M2`, `M3`, `M5`, `M6`, `M8`, `M9`, `M10`:** Skip consecutive still-frame zero-fills in `framewarp/field.rs` (`is_zero` committed only when `p.run` succeeds); pass `hdr_active && hudless_direct.is_some()` for `want_alpha_only`; pack lock-free `LIVE_MOUSE` into one `AtomicU64` `(i32, i32)` + plain `live_stick_x`/`y` + delay-0 fast path; reuse `thread_local!` Streamline `FrameToken*` per present; add `16 B` 2-compare open depth interval fast path (`d > d_lo && d < d_hi`) in `framewarp/mask.rs` guarding `NaN`/`±Inf`/poles/`view.w` overflow; cache `GetModuleHandleW(NULL)` and consolidate `dlss::lock()` in `dlss/nr/runtime`; track observed XeSS reactive mask presence.
- **R5 `L2`, `L3`, `L4`, `L5` (#1, #3–6, #8–10):** Promote `mask_composite` pass with release, root-constant scales, redundant flush removal, and compute-only `draw.rs::after_foreign_compute` (`dirty_targets = false`); gate `GpuTimer` with fence-paired `timer_token` and cache `field.rs` `(root, pipeline)` in `OnceLock` (`MatrixRing` excluded); add idle `ui_surface` trim after 120 UI-less frames, `SmallVec` FSR barriers, direct `over_for` comparison, and immediate post-wait resize drop; remove redundant `host_side`/`alias_of`/`GetDimensions`/`GetDesc()`/lock churn across `fsr`, `xess`, `xefg`, `rr/convert`, `streamline`, `reflex`, and `framewarp/margin`.

## 0.4.6 — larp-gpu safe runtime skips and idle VRAM reclamation

> **Note:** Build and verification deferred until the Final Gate after Phase 6 (`v0.4.11`).

- **R5 `H1` (`dlss.rs`, `dlss/bias_mask.rs`):** Skip unreachable Ray Reconstruction luminance-fallback `reactive_out` pass when `bias_mask::use_rr_fallback(reactive.is_some())` is false (saves `31.64 MiB/frame` at 1440p / `71.19 MiB/frame` at 4K + `1.98–7.91 MiB` VRAM and 2 barriers).
- **R5 `H2` (`dlss.rs`, `rr.rs`, `rr/convert.rs`):** Skip `rr::gather` / `convert::record` and release guides when `ctx.rr_feature` already refused the exact `(render, rr_req)` request (reuses extracted `FeatureSlot::matches` and `HAS_TARGETS` fast path).
- **R5 `H6.1–H6.4` (`framewarp.rs`, `dlssfg.rs`, `sharpen.rs`, `rr.rs`, `dlss.rs`):** Reclaim idle VRAM safely — presenter-thread fence-retired Frame Warp teardown on `Mode::Off`, `dlssfg::forget_inputs_if_idle()` gated on `!wants_inputs()` (preserving Frame Warp / XeSS FG / DLSS-NR shared copies), `sharpen::release_scratch()` on `ask(0.0)` / upscaler switch away from DLSS/XeSS / `destroy_context`, and `rr::release_guides()` on switch away from DLSS / `destroy_context`.
- **R5 `M4` (`rr/convert.rs`):** Add `ROUGH_SHARED` `#define` fast path when roughness shares the normals slot/format, reading `normal_texel[ROUGH_CHANNEL]` and writing a null `t2` SRV (bit-identical, removes 1 full render-res load/frame).
- **R5 `M7` (`dlss.rs`):** Use `crate::xess::loaded()` instead of `crate::xess::ready()` in diagnostics reporting so XeSS is not loaded/probed when unused.
- **R5 `L1` (`dlss.rs`):** Gate dead `why_missing` behind `#[cfg(test)]`.

## 0.4.5 — VODKA v0.7.3 parity, community fork optimizations & upscaler/FG/UI hardening

> **Scope:** upgraded engine parity from `skuza-oss/vodka` `v0.7.2` to `v0.7.3` (preserving NeoVI branding, `fast-bcpack`, launcher structure, and existing fixes), ported targeted optimizations and large rewrites from `larpcity/larp`, `Praisser/DarlingLucia`, `VGLALALA/vodka-rdna`, and `iceboerg00/larp-amd`, fully decoupled UI/overlay rendering from motion vectors, upscalers, and frame generation (including 4K 2-plane UI and explicit DLSS-G / XeSS-FG UI planes), and fixed all issues found by a 4-way audit of upscalers, frame generation, UI/HDR composition, and Frame Warp.
>
> **Verification:** `cargo check --workspace --all-targets`, `cargo test --workspace --no-fail-fast` (`2,208` passed, `0` failed across all workspace crates including `1,116` `larp-gpu` and `428` `larp-hle` unit tests), `launcher` frontend `pnpm run build` + `pnpm test` (`52` passed, `0` failed), `cargo check --manifest-path launcher/src-tauri/Cargo.toml --all-targets`, `cargo test --manifest-path launcher/src-tauri/Cargo.toml --no-fail-fast` (`146` passed, `0` failed, `3` ignored), and `scripts/set-version.ps1 -Check` (`v0.4.5`) all pass (`rustc 1.98.1`, VS 2026 C++ Build Tools + Windows SDK). Removed upstream's `v072_cache_compat.rs` snapshot hash guard (`disk_formats` passed; NeoVI intentionally diverges from upstream v0.7.2 snapshot hashes).

### UI Decoupling, Upscaler, Frame Gen, HDR & Frame Warp Fixes
- **4K 2-plane UI & unified `UiSurface` (`larp-hle/src/settings.rs`, `apps/larp/src/hooks.rs`, `ui_surface.rs`, `streamline.rs`, `xefg.rs`, `dlssfg.rs`, `host.rs`):**
  - Enabled native 2-plane UI separation at 4K (`uiOverlay = 1` by default, opt-out `LARP_UI_PLANE=0`) with expanded `backbuffer_budget_for` (`0x0800_0000`) so title HUD/menus stay off the 3D `shown` plane.
  - Added unified `ui_surface.rs` combining title `over` UI and host overlay (`F9`/`F10`/banner) after FG/upscaler work, with an HLSL CS 5.1 alpha-extraction pass for HDR10 recomposition.
  - Wired explicit UI planes into Streamline DLSS FG (`kBufferTypeUIColorAndAlpha = 23` in SDR, `kBufferTypeUIAlpha = 69` in HDR10, `enable_user_interface_recomposition = 1`) and Intel XeSS FG (`XEFG_SWAPCHAIN_RES_UI = 3`, `UI_MODE_AUTO`, `xefgSwapChainSetUiCompositionState(ENABLED)`).
- **`fsr.rs`, `dlss.rs`, `xess.rs`:**
  - `fsr::dispatch`: stack-allocated `[_; 7]` arrays, `missing_mask` checked before transitions, format-alias exclusion + checked `ffx::texture_legacy_state`, `list.flush_pending_barriers()` before `(api.dispatch)`, and `ffx::device_removed()` guard.
  - `dlss::dispatch`: scoped `LARP_DLSS_JITTER=negate` strictly to NGX DLSS (keeping title projection jitter for XeSS and all 3 frame generators), added `dlssfg::missed_upscale()` on XeSS failure paths, honored `bias_mask::use_title()` for XeSS, skipped `input(exposure)` when `FFX_AUTO_EXPOSURE` is set and stopped permanently latching `auto_exposure`, included `extra_dirs` in `rr_runtime_present()`, used `upscale` aspect for `view_to_clip`, sanitized `frame_ms` and `MV.Scale`, and gated `JITTER` mutex updates behind `cfg(feature = "diagnostics")`.
  - `xess.rs`: added `RESPONSIVE_PIXEL_MASK` (`1 << 3`), `gap` history-reset tracking after skipped/failed dispatches, `.is_finite()` `vectors_scale` guard, and corrected preset comments.
- **`dlss/nr*`, `planes.rs`, `hdr.rs`, `sharpen.rs`, `mip_bias.rs`, `sampler.rs`, `descriptor*.rs`:**
  - `dlss/nr`: case-insensitive `drive_letter` check in `runtime.rs`, `DLSSNR.UICorrection = 0` while `UI`/`UIAlpha` are null, avoid permanent `give_up` during live resize while `s.retiring` is non-empty, and `g_same_size` single-tap fast path in `encode_pass` (`shader.hlsl`).
  - `planes.rs` & `hdr.rs`: exact piecewise sRGB EOTF across `hdr::pq_word` (fixing `overlay.rs` `Rgb10a2` parity) and `planes.rs` HDR10 shader (blending in linear BT.2020), preserved additive premultiplied glow pixels (`alpha == 0, rgb > 0`), removed dead `flags = 1`, replaced the unfenced 64-slot SRV ring with `Arc<()>` slot leases held by `host.rs` and `dlssfg.rs`, and replaced `hdr::display_info()`'s permanent `OnceLock` with adapter-LUID + TTL refresh (`LARP_HDR_MAX_NITS` override).
  - `sharpen.rs`: replaced the unfenced 32-pair descriptor ring with `Arc<()>` slot leases held on `list.hold`, relaxed HDR `from_work` asymptote clamp (`0.99999` / `1e-5`), and stopped latching global `GIVEN_UP` on per-resource incompatible dimensions/formats.
  - `mip_bias.rs`, `sampler.rs`, `descriptor*.rs`: only suppress console secondary LOD bias (`words[12]`) when `Auto`/`AutoSoft` has an active render ratio, skip redundant `RENDER_RATIO` stores, and refresh existing sampler descriptors dynamically when `LARP_MIP_BIAS` changes.
- **`host.rs`, `barriers.rs`, `dlssfg.rs`, `framewarp*.rs`, `fsrfg.rs`, `xefg.rs`, `streamline.rs`, `reflex.rs`, `frame.rs`, `draw.rs`, `mouselook.rs`:**
  - Cross-queue & lifetime safety: `Host::run_own_over_picture()` now calls `sends_signal(&mut submitted, late())`; `dlssfg::Presenting::run()` routes through `run_own_over_picture()` and clears `PendingMatrix` on close failure; `XefgInputs` and `WarpFrameInputs` carry `hold: Box<dyn Any + Send>` keeping `COPIES` slots alive until command-list completion (including `xefg::tag`, which now passes the real incoming barrier state via `barriers::bracketed_legacy_state`); `Presenting::retire` unconditionally retains `shown.texture` and `over` planes; `GetCompletedValue() == u64::MAX` (`DXGI_ERROR_DEVICE_REMOVED`) no longer drains retiring items or recycles allocators.
  - `SL_WARPED` & `SL_STRETCHED`: cleared across `streamline_off()`, `before_resize()`, and `streamline_frame()` entry; `host.rs` skips redundant `bracket(shown)` when warping succeeded, guards `copy.hold` on actual warp output, and captures `copy_src` when warped.
  - `framewarp.rs` & `framewarp/margin.rs`: split `PoseTracker::predict()` into mutating update + side-effect-free `sample_prediction()` so `PendingMatrix::refresh()` no longer resets calibration and overwrites `Latewarp.MatrixBuffer` with identity; deferred `framewarp::publish_view()` to submission time; enabled `NoWarpMask` even when `edge_pad > 0`; nulled the 4 CPU matrix pointers when switching to `MatrixBuffer`; required `WarpPath::RotationField` when warping into DLSS-G; cleared stick state on `look_locked()`.
  - `dlssfg.rs`: unlocked `Presenting` mutex around blocking VSync `Present(1, 0)`, avoided redundant `CopyResource(back, shown)` on unwarped zero-copy DLSS FG frames, released `SL_SIDE` buffers when inactive, replaced `500 µs` `pacer()` polling with event-driven signaling, moved `WAS_FOCUSED` update ahead of early returns, stopped `rearm()` from clobbering `*earlier = None` / `SL_WAS_ON` / `GENERATED`, passed `grace = 0` on cooldown retry, clamped FSR FG `frame_ms`, reset `interval`/`anew` on `> 160 ms` pauses, and stamped `anchor` right before `show()`.
  - `fsrfg.rs`: read live display luminance from `hdr::display_info()` for PQ and scRGB (replacing `80.0` nits scRGB peak).
  - `xefg.rs`: paused instead of feeding `IDENTITY` cameras or bad extents/scalars, measured real `frame_render_time`, guarded `set_present_id` on `r.tagged`, reset `r.tagged` after present, destroyed partial contexts on init failure, respected dynamic inverted-depth state, and moved XeLL sleep/markers onto unlocked `reflex` hooks.
  - `streamline.rs` & `reflex.rs`: cleared `STEPPED_DOWN_MAX` on `resizing()`; enforced strictly monotonic `present_begin()` Reflex IDs; checked `wanted_now()` in `status()`; avoided latching `GIVEN` when mode setting failed.
  - `frame.rs`, `draw.rs`, `mouselook.rs`: reset `LAST_BEGIN` in `FrameClock::restart()`, stopped `even` waits from advancing grid `last(kind)` or inflating `HITCH_FRAME_WAIT`, updated `LAST_BEGIN` on `TOKEN_ON_TIMEOUT`; restored default `blend_factor` / `stencil_ref` in `flush_replay()` when `dirty_targets` is set; gated `record_mouse_counts()` on `RIGHT_STICK_OVERRIDE` and snapshotted `framewarp::active()` once.

### Taken from VODKA v0.7.3
- **DLSS 5 Neural Rendering (`dlss::nr`, `launcher/src-tauri/src/runtimes.rs`):** updated openNR `310.9.16.0` runtime modules (`caller`, `digest`, `direct`) with SHA-256 pinning, and added opt-in `dlss-nr` / `dlss-nr-compat` launcher runtime entries (excluded from bulk auto-install; reparse-point and directory-identity checks via Win32 `GetFileInformationByHandle` with zero new crate dependencies). Updated `neural_rendering` setting description and `dlss.rs` `extra_dirs` split.
- **GPU detiling, staging, heaps & barriers (`detile_gpu.rs`, `host.rs`, `staging.rs`, `heaps.rs`, `barriers.rs`):** replaced NeoVI's `WaveBatch` (which risked re-suballocating from offset `0` of a pinned arena) with upstream v0.7.3's `16 MiB` `Card`-heap scratch pool, VRAM-aware burst cap, anti-repinning livelock fix, `trim_idle()`, row/pitch bounds checks, and `VODKA_BATCH_DETILE=1` `record_wave`; single-pass `next_arena`; `larp-heap-release` 256 MiB reaper + `should_prefill_upload`; `twin_waits` / `VODKA_SCOPED_BARRIERS=1` alongside NeoVI's `zero_textures`.
- **Command lists, descriptors, draws & mips (`list/thin.rs`, `list.rs`, `descriptor/stage.rs`, `draw.rs`, `mips/maintenance.rs`, `pipeline/host.rs`):** `PriorityMode::Demand`, `WORKER_QUANTUM = 1`, `early_priority` default on; `mark_published` / `claim_idle` / `extract_if`; `PromotedTableSlot` / `PromotedSource` / `cbv_cache_key` `indirect_epoch` / `promoted_constant_shadow` / `pad_unwritten_piece` / `cache_srv_snapshot`; `RwLock` + `BELOW_NORMAL` background `CompactionMode::Worker`; `nvidia_lean_compute_guard` for `2f03a2df10503cef` and `9991e29feaa26e3e`.
- **Scheduling, DirectStorage, audio & tests (`subrender.rs`, `placement.rs`, `dstorage.rs`, `dstorage/store.rs`, `audio.rs`, `hooks.rs`, `shader_output.rs`, `shader_replace.rs`):** `effective_frame_threads()` merged with NeoVI's 5-worker async-compute context-slot safety; burst overflow workers on `<=12T` non-hybrid CPUs; `WRITE_MERGE_MAX = 64 KiB` / `append_batch` / `take_batch`; `Input::pin` paired with NeoVI's `read_split_frame`; opt-in `LARP_TITLE_WATCHDOG=lock-retry` (`#1889`); preserved `CARGO_BIN_EXE_neovi` and NeoVI installer names in `shader_replace.rs`.

### Ported from community forks
- **`larpcity/larp`:**
  - `#4682`: `device_lost` / `creation_failure` propagation in `pipeline/blobs.rs` & `pipeline/host.rs` (skip `rect_gs` retry on lost device).
  - `#6604`: `clearable` / `clearable_desc` add `ALLOW_RENDER_TARGET` to eligible single-sample non-typeless alias-pool UAV textures (`barriers.rs`, `resource.rs`) so zero-initialization clears instead of copying zeros.
  - `#6697`: `AliasCopyState` + per-list `write_epoch` (`host.rs`, `texture.rs`) so texture aliases refresh after source writes even across intervening SRV reads.
  - `#6732`: 256-entry `LazyLock` sRGB→FP16 `LINEAR` lookup table in `overlay.rs`.
  - `#6738`: VRAM budget-gated 32 MiB `card_mapped_buffer` staging arenas (`ARENA_PIECE_MOST = 16 MiB`, `PlaceReservation` / `PLACED_SINCE` look-gen reservation accounting preserving `placement_cap` & `UPSCALER_ROOM`) in `cardmem.rs` and `staging.rs`.
  - `#6757`: `PostCopyBarriers` inline resource-scoped UAV barriers (up to 8 buffers, global fallback on overflow) in `rt.rs::give_sizes()`.
  - `#6758`: O(1) pure-safe intrusive index-slab `WarmPool` with out-of-lock `PendingDecommit` / `PendingBatch` / `finish_decommits`, `ARENA_LIFECYCLE`, and `ReclaimAndRetry` in `pager.rs` (preserving NeoVI's `LARP_ARENA_KEEP`, `low_ram`, and elastic budget controls).
  - `#6794`: added missing UI/overlay/display/haptics `RUNTIME_ONLY` keys in `pipeline/manifest.rs` (plus `LARP_STAGING_IDLE_MS`, `LARP_DSTORAGE_STAGING_MB`, `LARP_DSTORAGE_WORKERS`, `LARP_HDR_MAX_NITS`, `LARP_KEEP_DISPLAY_ON`, `LARP_WAIT_SPIN_US`, `LARP_UI_PLANE`).
  - `#6796`: unified `RingCore<B>` + `PinnedStaging` + RAII `Pin` + `UploadStats`/`UploadReport` and padded `detile_upload_bytes` across `staging.rs`, `texture.rs`, `pieces.rs`, `texevents.rs`, `texevents/versions.rs`, `mips.rs`, `detile_gpu.rs`, and `host.rs` (preserving NeoVI's `LARP_UPLOAD_TAILS`, `LARP_STAGING_IDLE_MS`, `LARP_OBJECT_DEDUP`, and `detile_gpu` integration).
  - `#6797`: bounded MPMC `work_queue.rs` (`WorkQueue`, `pool_workers`, `spawn_pool`) backing `texevents::late_pool()` (`3` workers), `mips::ahead_pool()` (`4` workers), and `mips::loaded_detile` (`3` workers) while keeping `texture_maker()` deterministic. (`#1260` was already present in NeoVI.)
- **`Praisser/DarlingLucia`:**
  - `4bdd488d`: `FENCE_WAIT_TIMEOUT_MS = 100` (`apps/larp/src/hooks.rs`); zero-alloc `visit_wrote` / `visit_readback_writes` (`host.rs`, `copyback/buffers.rs`, `copyback/readbacks.rs`); `merge_ask_spans` before `watch::ask_once`.
  - `25e83af6`: avoided cloning `line.written` / `line.by_copy` in `host/sendprep.rs::plan_with` (kept `host.submitted` lock for NeoVI ordering invariants).
  - `380a5ef7`: `memory::ready_cached` keyed on `(list.id(), frame, MEMORY_GEN, addresses, constants, writes)` with `bump_handed` on every hand-out and give-back (`memory.rs`, `draw.rs`).
  - `17d4d8f5`: TLS `SEEN_LOCAL` fast path for `rt::walks_bound` and `rt::walks_unbuilt`.
  - `50110c4e`: `#[inline]` on `descriptor/stage.rs` `quick`, `take`, and `take_entry`.
- **`VGLALALA/vodka-rdna`:**
  - `9cd83d07`: `TIGHT_SLACK = 16 MiB` and `may_grow_with_slack` growth cap under `tight_budget()` in `ownedslab.rs`.
  - `ff63505b`: `LARP_STAGING_IDLE_MS` (clamped `1_000..=600_000`, default `60_000`) in `staging.rs`; `LARP_DSTORAGE_STAGING_MB` override + RAM-scaled `staging_floor` (`64`/`128 MiB`) in `dstorage.rs`.
  - `20b03d55`: resolve host/aliased resources before state transitions in `fsr.rs::dispatch`; XeSS `105` Ultra Quality Plus preset, title reactive mask pass-through (with `RestoreMask` RAII transition guard), and zero-copy `sharpen` RCAS/CAS support (`xess.rs`, `dlss.rs`, `sharpen.rs`).
  - `5b8061e7`: opt-in `LARP_WAIT_SPIN_US` (`0` default, capped `200 µs`, alertable waits untouched) in `larp-hle/src/modules/waits.rs`.
- **`iceboerg00/larp-amd`:**
  - `3b762b79` (1107): `keep_display_on()` on `larp-awake` thread (opt-out `LARP_KEEP_DISPLAY_ON=0`) in `host.rs`.
  - `3b762b79` (1108): `PromptMotion` (`48` counts within `250 ms`) replacing single-packet `>= 4` check in `mouselook.rs`.

## 0.4.0 — VODKA v0.7.2 merge & upstream port wave

> **Caches:** VODKA 0.7.2 changes the VSH shader cache (promoted bindings are stored in it) and this release also batches `larp-shader` fixes. Expect a one-time rebuild of CPU shader translations and pipeline blobs.
>
> **Scope:** upstream `skuza-oss/vodka` v0.7.2 merged into NeoVI (upstream first in overlapping engine conflicts; NeoVI's launcher, branding, release tooling and packaging are kept), followed by safe targeted ports from `VictoryX-dev/Revive`, `larpcity/larp`, `niansi12580/kestrel-next`, `larpcity/larpcity-neo` and `ka1qux/clancy-larp`.

### Taken from VODKA v0.7.2
- Direct shader bindings (`LARP_PROMOTE_BINDINGS`) and the `.cbvs`, `.srvs`, `.tsrvs`, `.tuavs` shader sidecars, now shipped by `build-release.ps1`, the launcher build and the PC Setup shader audit.
- Shared constant-buffer pool, early-depth recovery, lane-paired shadow shaders, barrier coalescing, ray-tracing lifetime fixes, pager and compaction changes, DLSS 5 Neural Rendering (experimental), upstream's descriptor, direct-write and sweep rewrites, and the upstream shader-cache and pipeline-prepare code.
- The Linux scripts and native launcher support (`linux/`), rebranded to `neovi`.

### Ported fixes (`larp-gpu`, `larp-hle`, `larp-game`, `larp-shader`, `apps/larp`)
- **Memory, paging & stability:** pager yields instead of parking on refusal streaks (`larpcity/larp#6659`, opt-in `LARP_REFUSAL_PARK=1`); `pager::unblock` releases pieces/RT before dropping blocks (`clancy 50eb1f7`); `write_told` forwards to `heapfeed::layer_wrote` (`#6653`); retryable zero-buffer fallbacks for unset root CBVs/SRVs and unset heap tables plus VB/IB clamping (`Revive #142` / `#6324` / `clancy 05231d0`); `pieces::meets` range-overlap guard (`cfb21b3`); `CARDED` registration before publishing `entry.shadow` (`04766f2`); re-check free pieces after `CreateHeap`; checked 32-bit directory offsets (`#4974`); `texevents::read_late` byte-budget return on release (`da609f0`).
- **D3D12, barriers & descriptors:** `global_takes` non-COMMON→COMMON guard (`#2911`); final GPU compare sent in its own `ExecuteCommandLists` (`larp-amd 3b762b7`); self-`CopyResource`, zero-flag `ClearDepthStencilView` and checked `ResolveQueryData` guards (`#6533`); recovered `host_barrier` resource/twin retention (`2db8e277`); `copy_into_block` fail-closed subresource check (`#2259`); descriptor-table `from_before` length guard (`#3844`); second-chance LRU for ownerless views (`a9bd049`) with pre-eviction generation capture.
- **Upscaling, frame pacing, samplers & pipeline hold:** 4096 px render-size cap (`#6127`); non-finite camera dispatch guard in `dlssfg::View::of` (`183675df`); recovered `LARP_EVEN_PACING` (default on while FSR FG generates); console sampler secondary LOD bias (skipped when `LARP_MIP_BIAS` is active, preserving `-0.0` bits when zero) and opt-in `LARP_ANISOTROPY` floor; 180 s `HOLD_STUCK` startup pipeline hold release.
- **HLE, input & game hooks:** DirectStorage transient Win32 read retries (`Revive #133`); DSP convolver IR/gain non-finite scrubbing; XMA queued-input selection and split-frame decoding; suppress/release `ClipCursor` during `WM_ENTERSIZEMOVE..WM_EXITSIZEMOVE` (`Kestrel #4`); 9 pool-reallocating `Page::Untested` settings changed to `When::Start` (`Kestrel #2`); verified 72-byte null-safe `EntityColumnGuard` at `title+0x56ed70` (`Kestrel 0.18.0`).
- **Batched shader fixes (`larp-shader`):** re-wired `ROUNDED_POINT_SAMPLES` (`#4426`); `keep_integer_calls` for `0xc1eee35dbc50a9ef` (`Neo #324/#325`); `inline64` for 64-bit inline float constants (`#5918`); single-select `readfirstlane` workaround (`clancy 69d6dba`); Wave32-on-Wave64 AMD PS/VS ballot/`v_readlane`/`v_mbcnt` and non-waterfall compute `v_readfirstlane` wave size (`Revive #146`); `_cl` min-LOD clamp on non-pixel `SampleLevel` (`4300e9fc`); `keep_first_lane`/`keep_non_uniform` for AMD pixel heap reads (`Revive #132`).

### Not merged (NeoVI keeps its own)
- The 0.7.2 launcher redesign and its new modules: NeoVI's launcher is unchanged.
- `-WithLinux` packaging in `build-release.ps1`.
- Where upstream and NeoVI rewrote the same engine code (Wave P1–P4 parts, VSH2 cache, offline pipeline prepare), upstream's version won and NeoVI's version is no longer wired in. See the merge notes for the file list.

## 0.3.6 — Whiskey Runtime Merge

> **Caches:** no translator or cache-format change: the shader cache of 0.3.5 is kept.
>
> **Scope:** this is the part of Whiskey 0.1.1 (nerofrizzy/Whiskey, GPL-3.0-or-later, built on VODKA v0.7.0) that merges with NeoVI's own changes. Whiskey's shader codegen, root-binding planner, `draw.rs` bundling and barrier coalescing were not taken: they rest on a different shader-cache and pipeline design (see `docs/audits/whiskey-analysis.md`).

### From Whiskey 0.1.1 (`larp-gpu`, `larp-hle`, `apps/larp`)
- Texture event and streaming changes (`texevents`, `texevents/versions`), staging, pager and streamed tweaks, thin command list changes, primitive/rect handling, shadow and descriptor changes, capture and pass recording.
- `LARP_DISABLE_ECOQOS` (placement thread).
- In the tree but not wired to a caller yet: `cache_space`, PIX/Nsight markers, host queue helpers.

## 0.3.5 — Wave S Shader Fixes, DirectStorage Hardening & fast-bcpack

> **One-time rebuilds (this release replaces the unreleased 0.3.0 notes on caches):**
> - **Shader cache: FULL rebuild.** The translator changed (Wave S below), so every kept shader translation is made again on the first start, or run **Prepare Shaders** after updating. Pipeline blobs follow their shaders and compile again once.
> - **DirectStorage decoded-texture store: emptied once.** BCPack now decodes with `fast-bcpack`, and the crate's version is part of the store's identity.
> - The unreleased 0.3.0 changes below ship in this release unchanged.

### Wave S: shader correctness and one per-program speedup (`larp-shader`)
- **Wave32 (NVIDIA):** implicit destination reads in `lane_uniform` and the DPP `row_mask` lane (#2096); ballot extracts in conditional regions and `WAVE_READ_AT` lane modulo 64 in lane pairing (#5604); `v_permlane` counted as a console-lane instruction (#6294). These are the stair-stepped tiled-shadow-edge fixes on 32-lane hosts.
- **Sun shadows:** the two sun tiled-shadow programs run as `LanePairs` (144 workgroup barriers become 1). Measured upstream, A/B/A on an RTX 5080 at 4K: shadow card time 0.80 -> 0.33 -> 0.79 ms a frame. Not yet measured on an RTX 3080 here: **watch the tiled shadows for dark blocks, and report any** (the guarded stripped form is the fallback in code; `LARP_LEAVE_OUT` can drop the program).
- **Cube samples with explicit gradients** now apply their least level (`_cl`) (#3832). **16-bit integer operands** read an inline float as its f32 bits (#4916). **Barycentrics:** one `SV_Barycentrics` element per interpolation mode, two-pass lookup (VODKA #563, adapted).
- **Heap indexes:** CSE merges within an index kind only, through the optimiser's fold and dominating-load passes, so a uniform and a non-uniform heap handle never share one value.
- **Idle LDS reads** in the static sphere emitter are guarded (#5329).
- **Legacy multiply:** the host's plain multiply is used only where no zero can turn negative (two never-zero constants, or two factors that cannot be negative). Everything else keeps the zero compares, so `-3 * 0` is +0 as on the console rather than -0. This adds a few ALU instructions to some shaders: it is the correctness side of `FAST_MUL_LEGACY` (larp `236f4d10`, adapted).
- **Ray queries:** a ray's t min is clamped by its bits, so a positive denormal t min is kept as `ray_valid` keeps it (larp #4550).
- **Samplers:** the secondary LOD bias of an immediate sampler (word 2, bits 14-19) now joins the bias, within D3D12's range.
- Not changed: the `FAST_FP` default (D38).

### DirectStorage and decoding (`larp-hle`, `larp-formats`)
- BCPack decodes with the pinned `fast-bcpack = 0.2.0` crate: about 4.5x faster in the game's intro, and BC1/BC4 streams the in-tree decoder refused now decode as GDK does (#3784, #1855).
- Reads that continue each other in a file can be merged into one disk read (`LARP_DSTORAGE_MERGE=1`, opt-in, off by default). A merged run writes each read's status as soon as it has run.
- A panicking request fails that request instead of losing its worker (#4371). The default worker count is capped by available RAM, on top of the small-CPU cap.
- `LARP_DSTORAGE_MERGE` and `LARP_DSTORAGE_WORKERS` no longer invalidate the warm pipeline manifest.

### Audio
- The coprocessor's first-use log check is an atomic instead of a double lock on every command.

### Not ported in this release
- LarpCity's `RwLock` save rework (VODKA's background save queue already covers it), mouselook/gameinput scratch changes, mip-tail strip detiling (clashes with NeoVI's detiling), the APU/DSP rework and the planned bitcode-optimiser strictness work (OWN-1/OWN-3), the `clancy` wave-wide `s_barrier` guard (#5980) and `LATER_SWITCHES`: each is recorded in `docs/decision-log.md` (D46) for a later release.

## 0.3.0 — Real Offline Pipelines, Shorter Startup Hold & CPU/VRAM Performance Waves

> **Caches (as of 0.3.0, before 0.3.5 rebuilt the shader cache):** the shader cache is kept (no translator or cache-format change). Pipeline blobs are kept too, except for pipelines that use a restored or changed `shader-replace` program (Wave P2), which compile once. The warm pipeline manifest is keyed by the pipeline sources, so the first start describes the listed pipelines once and saves a new one. To move the remaining compiles out of the game, run **Prepare Shaders** (Balanced or Full) after updating.

### Prepare Shaders makes the game's own pipelines (`apps/larp`, `larp-gpu`, launcher)
- Balanced and Full no longer compile stub pipelines (their own root signature and stub stages, whose blobs no run read). When the game's pipeline list from an earlier run is present (`created-pipelines.bin`), preparation makes the listed pipelines through the run's own path: the same translation, root signature, graphics state and blob name. Each one whose blob is already on disk is passed over. **Balanced** covers what the game holds its title for (compute, previously drawn, preload-kept). **Full** covers every listed pipeline and its quad-mask variants. Without a list, the older check runs as before (`LARP_PREPARE_PIPELINES=stub` forces it).
- Measured on an RTX 3080 against a real cache: all 102,648 listed pipelines were found under the game's own blob names (2 were real gaps and were compiled). A warm Full verify takes about 1 s.
- The launcher gives Prepare Shaders the same `LARP_*` environment as Play, without Play's files (key bindings, MFG overlay settings), and Prepare reads the game's F10 screen-effect settings. Its translations, blobs and warm manifest are therefore the game's. A manifest of another identity is never replaced by preparation.

### Shorter startup hold (`larp-gpu`)
- `LARP_STARTUP_HOLD=needed` (the default once 500 or more pipelines have been drawn): at its render phases the title is held only for compute, drawn, bake and cull pipelines and the tiers the startup preload keeps. The rest are made by the in-world workers at below-normal priority, with no banner. A draw that needs one still waits for it; nothing is dropped. `LARP_STARTUP_HOLD=all` restores the old hold.
- The log names the 24 slowest pipeline makes and splits making time between compute and graphics. Translated DXIL is shed only once the in-world backlog is made, off the title's thread.

### Wave P1: CPU, memory and loader (`larp-loader`, `larp-hle`, `larp-gpu`)
- Dual-CCD offload, lazy `xmem` commit, render-option defaults, DXIL shedding after warm-up, 16 GB preload policy, `purge=0` and a faster title loader.

### Wave P2: graphics replacements and ray tracing (`larp-gpu`, `shaders/replace`)
- Restored Zero-GS/11 graphics replacements and fp16 / `Load4` / `RayQuery` shader replacements, RT compaction, barriers and pool, and detile wave batching.

### Wave P3: VRAM (`larp-gpu`, `d3d12ma`)
- NVIDIA placed render targets (`placedrt`), Wave G2 alias-pool sharing and reuse, D3D12MA compaction, WDDM residency, detile wave batching and VRAM leak trims (memory shadow pin, pager, texture events, command lists).

### Wave P4: CPU frame time, submission and frame pacing (`larp-gpu`)
- Lock-free title views, SSE2 safe copies, batched fill/close, seqlock object lookups, small finals, O(1) private-object release, a draw shift/buffer cache, thread-local descriptor chunks, an incremental descriptor stage sweep, thread-affine allocators and O(1) thin-list stealing.
- ReBAR fed heaps, AVX2 changed-run detection, packed copy heaps, background coalesced `sweepfree`, EcoQoS off on frame threads, zero-allocation ready lines and single-resolve send preparation.
- `LARP_EVEN_PACING` for FSR 3.1 frame generation, an event-based DLSS-FG pacer, a Reflex `Off` fix, DLSS preset validation and Streamline recovery.

### Fixes
- Prepare Shaders could hang at the end when memory was short (throttled workers never left their wait). It could also lose shader translations it made itself (quad-mask variants) at exit.

## 0.2.0 - Shader & Pipeline Compilation Speedup

> **One-Time Shader Cache Rebuild:** `v0.2.0` upgrades the on-disk shader cache format to `VSH2` and updates `larp-shader`, so existing `VSH1` shader translations rebuild once on first launch or during `prepare-shaders`. All translator and cache changes are batched into this single release, and the new source-based warm pipeline manifest keying keeps future unrelated rebuilds from invalidating cached pipeline manifests.

### Measured Performance (Ryzen 9 5950X 16C/32T, 64 GB RAM, RTX 3080 12 GB, Full GTA 6 Corpus — 25,753 Translated Shaders)
- **Cold `prepare-shaders --prepare-mode fast`:** `133.5 s → 69.7 s` wall (`1.91×` faster; `134.5 s → 70.3 s` process end-to-end, `76.2 s` on cold OS page cache), with `shader_worker_ms` cut from `3,661.5 s → 2,204.1 s` (`1.66×` faster CPU translation), scan time cut from `20.9 s → 10.1 s` (`2.08×`), and `98.8%` sustained 32-thread utilization.
- **Warm `prepare-shaders --prepare-mode fast` (25,753 cached):** `10.16 s → 3.18 s` wall (`3.20×` faster; `10.77 s → 3.78 s` process end-to-end), with scan time cut from `9.56 s → 3.18 s` (`3.01×`).
- **Bit-Exactness:** Verified 100% bit-for-bit identical across all `25,753` GTA 6 `HostShader` entries (`16,005` unique DXIL payloads + all binding metadata) against the `v0.1.0` oracle.

### Shader Translation & DXIL Emission (`larp-deflate`, `larp-shader`)
- Switched XBCH zlib decompression and SGD5 raw deflate decompression to thread-local `libdeflate` with safe `zlib-rs` fallbacks for oversized streams.
- Replaced per-bit DXIL bitcode emission with a direct byte-writing `Writer`, upgraded the BDD structurer to an open-addressed unique table with growable memo and `FxWords` hashing, and moved hot non-iterated lookup maps to `FxHashMap`.
- Hoisted all retry-invariant CFG, dominator, section, LDS, uniform, and `alike` analyses into `Shared::of` (eliminating up to 82× redundant recomputations per large compute shader) and replaced `alike::find` with zero-allocation `alike::find_with`.
- Accelerated `bitcode::opt` with a shared dominator tree across passes, cheap structural pre-checks in `rewrite_interval_scan_loops`, an `O(B²) → O(1)` phi reachability precomputation in `wave_uniform_set`, lazy allocations, and precomputed function-kind tables.
- Added single-pass `translate_native` / `container_hash` / `CodeKey` APIs (removing redundant BLAKE3 hashes and re-parses) and cached `ID3D12RootSignature` and `ID3D12Device2` in `emit::host`.

### Shader Disk Cache (`VSH2`) & Offline `prepare-shaders` (`larp-pipeline`, `larp-game`, `larp-gpu`, `apps/larp`)
- Upgraded the disk shader cache to `VSH2`, storing `HostShader` alongside `NativeMeta` so warm hits skip both XBCH decompression and GFX10 ISA decoding.
- Replaced synchronous shader cache writes with 4 bucket-sharded background writer threads, lock-free `[AtomicBool; 256]` bucket directory tracking, `Flight` miss coalescing, and lossless durable backpressure + `flush_all()` for `prepare-shaders`.
- Added parallel multi-file priority-ordered container discovery (4 MiB chunks + reusable `memmem::Finder`s), largest-first LPT work scheduling with `blake3::Hash` forwarding, and shared `RwLock` vertex stubs.

### Runtime Pipeline Compilation & Caching (`larp-gpu`)
- Added Windows read-only memory-mapped pipeline catalog loading (`LARP_CATALOG_MMAP=0` fallback), cached `GraphicsState` + `Described` BLAKE3 subtree keys, demand-driven worker priority boosting for foreground draws, and raised the high-RAM (`>= 48 GiB`, non-AMD) pipeline worker cap to 24 (keeping `<= 32 GiB` and AMD caps unchanged).
- Accelerated pipeline blob indexing and storage with an O(1) `IdentityHasher`, 16-way parallel bucket scans, lock-free bucket directory caching, scaled blob writers, lock-free `ID3D12Device2` lookup, and source-based warm pipeline manifest identity (excluding test files).

### Build, Packaging & Developer Tooling
- Switched default Windows release LTO to parallel ThinLTO (`lto = "thin"`, `codegen-units = 16`) with Rust's bundled `rust-lld` linker (`.cargo/config.toml` and `launcher/src-tauri/.cargo/config.toml`), cutting release relink time **3.77×** (`165.7 s → 43.9 s`) and clean-target rebuilds with warm `sccache` to `56.0 s` (`99.6%` cache hit rate) while running `3.1%` faster (`66.6 s → 64.5 s` warm-FS wall) with `25,753/25,753` bit-exact GTA 6 shaders; `-Lto fat` and `-UseMsvcLinker` remain available in `scripts/build-release.ps1` and `scripts/release.ps1`.
- Pinned internal `crates/*` workspace version at `0.1.0` while keeping release-facing manifests (`VERSION`, `apps/larp`, `launcher`, `CHANGELOG.md`) on the NeoVI release version via `scripts/set-version.ps1`, so future version bumps avoid invalidating compiled dependency and C/C++ wrapper caches (`larp-opus`, `larp-deflate`, `d3d12ma`).
- Auto-wired `sccache` and `cargo-nextest` in `scripts/check.ps1` and `scripts/build-release.ps1` (with `-NoSccache` / `-NoNextest` opt-outs), skipped redundant `pnpm install` when `launcher/pnpm-lock.yaml` is unchanged (`launcher/node_modules/.neovi-pnpm-lock.sha256`), added `scripts/setup-build-env.ps1` (tool setup + Windows Defender exclusion helper), and added Rust/pnpm/`nextest` caching to `.github/workflows/release.yml`.

## 0.1.0 - Initial NeoVI Release

### Project Identity, Versioning, and Release System
- Renamed the downstream project, runtime (`neovi.exe`), launcher (`neovi-launcher.exe`), installer (`NeoVI-Setup.exe`), portable archive (`neovi-win64.zip`), build IDs (`NEOVI-BUILD-ID`), and repository references from VODKA to **NeoVI** (`Dracu0/NeoVI`).
- Added automatic first-launch migration from previous `app.skuza.vodka` launcher configurations (`launcher-config.json`) and legacy `vodka.exe` / `larp.exe` runtime selections without duplicating multi-gigabyte shader caches or saves.
- Replaced manual multi-file version syncing with a single-source `VERSION` manifest and `scripts\set-version.ps1` (`-Check`, `-Version`, `-Bump`), aligned workspace crate versions with the launcher (`neovi.exe --version` now matches the release version), and added `scripts\release.ps1`, `.github\workflows\release.yml`, `RELEASE-NOTES.md`, `BUILD-INFO.txt`, and `release-manifest.json`.
- Updated the launcher updater (`Dracu0/NeoVI`) and removed the upstream mirror fallback.

### Graphics, Shader, Stability, VRAM & Frame Generation Integrations (on upstream `skuza-oss/vodka` `v0.7.0`)
- Keep thick 3D depth slabs' full mip chain (VODKA #991 / LarpCity #4123).
- Allocate alias pool capacity to fit the maximum pages its count holds (LarpCity #4585).
- Bound atmospheric fog tile worklists to the visible grid (LarpCity #2998).
- Parse `LARP_CARD_TIMES` as a boolean switch word so `"0 "` and `"off"` stay off (LarpCity #5283).
- Allocate the RT counts buffer in `DEFAULT` VRAM outside diagnostics builds (LarpCity #2335).
- Batch shader precision and performance fixes: sun-shadow min/max mips alignment on NVIDIA (LarpCity #4426), `readfirstlane` on empty EXEC masks (LarpCity #5912), and vectorized wide `s_buffer_load_dwordx{2,4,8,16}` loads (VODKA #1088).
- VRAM management: idle trims for scratch buffers and command allocators, side frame-generation presenter drain on resize, tighter idle policy under VRAM pressure, and free-space copy-heap reuse (safe subset of VODKA #975).
- Fix NVIDIA driver shader-heap profile configuration to enforce at least 1 GiB without OR-ing into user sizes, plus elevated retry handling.
- Report missing FSR/DLSS frame-generation runtimes specifically in status messages (LarpCity #4191).
- Log Windows VRAM budget drops >= 256 MB and over-budget crossings (`LARP_BUDGET_ADVISOR=0` disables; LarpCity Neo 0003).
- Fix f16 rectangle corner rounding ties-to-even with NaN preservation (LarpCity #5323) and disable unused blend slots on dual-source PSOs (VODKA #1043).
- Smooth FSR frame generation pacing from generated frame timestamps (`LARP_FG_PACE_MADE=0` disables; LarpCity).
- Fall back gracefully when Streamline cannot read the NVIDIA NGX model cache instead of crashing at startup (VODKA #979).
- Keep CPU readback submissions whole under send-ahead (VODKA #1048) and order distant-window emissive culling before dependent GPU work (LarpCity #5243).
- Handle queue-specific UAV barrier layouts on depth twins, preserve split barriers when `LARP_BARRIER_MERGE=0`, retain depth twins and owned textures in `host_barrier` (LarpCity #4011), and scan all overlapping prior textures in `texevents` (LarpCity #4557).
- Fix `ResourceDesc1` 64-byte D3D12 ABI and `allocation_info2` stride (LarpCity #1825), synchronize deferred rectangle copies with piece release (LarpCity #6285, #2251), zero-bind unset root views/heap tables with bounded VB/IB views (LarpCity #6324), and run the bindless buffer-view heap pass at submit to prevent T-pose flicker (VODKA #453).

---

_Below is the upstream changelog history from `skuza-oss/vodka` prior to the NeoVI fork._

## 0.7.0 - Camera controls, background saves and experimental Radeon support

### Camera and launcher
- Resize the F9 performance overlay from Graphics or F10 → Picture to keep more of the HUD visible. Thanks to Christopher-Sundeby (#936).
- Accept both `vodka nv-profile` and `vodka nvprofile` so third-party launchers can use either spelling. Thanks to rinsrevenge (#906).
- Suggest verifying game files when repeated `packs.rpf` read failures immediately precede the matching crash (#927).
- Include the interface and tile padding when expanding Series X ultrawide back buffers. At 5440×1440 the output alone exceeded the old budget by 512 KiB (#940).
- Choose 3440×1440 directly in Resolution. VODKA applies the ultrawide fixes automatically. Thanks to pskocir (#933).
- F10 saves Reflection Quality changes for the next launch to avoid a live renderer reset reported before a crash (#931). Ultra remains available.
- Roll back to a previous stable VODKA release from Game & Paths. Verify the download and matching launcher and runtime before replacing files. If file replacement fails or Windows cannot start the new launcher process, the updater tries to restore the previous files.
- Choose Full, Balanced or Fast shader preparation. Show progress during discovery, explain incompatible processors, and offer optional GPU crash details.
- Adjust first-person FOV in Graphics or the F10 menu on the supported 1.0.2.1 game executable. Use Default for the original view. The slider uses horizontal degrees at 16:9.
- Manage native mods and detected VISE plugins and scripts from **Mods**. Check folder conflicts and disable native mods separately.
- Added shortcuts to repair Direct3D 12 or choose a supported game folder when startup fails. Opening the shader cache now waits for folder changes to save. Thanks to Altroo (#602, #634).
- Start on Play, review PC recommendations in the background, and find save imports and shader files directly from Game & Paths. Check required paths before preparing shaders.
- Use consistent switches, keyboard navigation and localized labels. Runtime recommendations follow graphics settings and flag files that need repair.
- Detect incomplete bundled shader packs, retain shader preparation results, and prevent multiple keys on single-key actions. Keep existing save locations and recognize more save folder layouts.
- Increased the default worker stack on Windows to prevent stack overflows during shader translation and gameplay. Thanks to rinsrevenge (#905).
- Scan large shader files in smaller chunks to limit memory use during preparation.
- Windows Setup now estimates its size from the packaged files, skipping scans of installed mods and caches. The updater writes all files before replacement and preserves files changed by another program during rollback.
- Release scripts check for NSIS early, handle bracketed checkout paths, restore unset build variables in PowerShell 7 and stop before pushing to the mirror if GitHub release lookup fails.

### Compatibility preview
- Added experimental Radeon support based on [VGLALALA/vodka-rdna](https://github.com/VGLALALA/vodka-rdna/tree/e096f26), with contributions from SousaTrashBin, ReVictory-RDNA3, shadow9owo and LarpCity. Shader preparation and play use the same adapter policy.
- Backported [reflection and ray tracing fixes](https://github.com/VGLALALA/vodka-rdna/pull/39) from [vodka-rdna v1.2.3](https://github.com/VGLALALA/vodka-rdna/tree/v1.2.3), including work by SousaTrashBin and frontier.
- Restored the [car glass shader](https://github.com/VGLALALA/vodka-rdna/pull/27) on selected RX 6000 and 7000 cards. It stays off by default on RX 9000 and unrecognized Radeon cards. Radeon texture remapping now waits for outstanding GPU copies.
- Added a [Radeon shader compiler safeguard](https://github.com/VGLALALA/vodka-rdna/commit/bbd26617eb06106b210224801d970312bcc14ff9) from iceboerg00 and vodka-rdna. On native Windows, certain read faults in `amdxc64.dll` during shader preparation or play now return a pipeline creation error. Affected effects may still be missing.
- Added experimental [Linux command-line support](linux/README.md) through Proton with umu or Wine with vkd3d-proton. A compute test passed on integrated Radeon graphics under Windows. Gameplay on Linux and Radeon still needs testing.
- CPU shader translations will rebuild once. Keep your existing cache so unaffected driver pipelines can be reused.

### Stability and controls
- Correct the allocation of local ray-traced shadow samples and the handling of shadow masks on GPUs that process 32 lanes at a time. These changes target grainy columns and square blocks in shadows.
- Prepare the Super Resolution fallback when Ray Reconstruction first succeeds and enough GPU memory is available. Discard old reflection inputs on a camera reset.
- Reduce repeated work when checking large NVIDIA shader-cache mappings, preparing graphics descriptors and waiting for command lists.
- Reuse GPU scratch buffers by size within the existing memory limit. Thanks to Altroo (#909).
- Release the audio mixer lock when no output is available. Thanks to SlyWater (#930) and larpcity/larp#211.
- Skip redundant Ray Reconstruction work and refresh its inputs when a complete set of render targets follows an incomplete one. Thanks to Altroo (#695).
- Limit how long upload requests wait for another thread to reserve memory. Thanks to otormund (#677).
- Control aircraft throttle with W/S and pitch with Shift/Ctrl. Press G for landing gear. Rebind these controls from the launcher or F10.
- Reuse command buffers and free pending uploads when a recording is discarded. Avoid reading a released resource when clearing a graphics descriptor (#910).
- Prevent delayed work from running on a newer request after the game reuses an asynchronous operation. Thanks to s3lverd (larpcity/larp#4913).
- Reduce repeated work when uploading data and looking up texture descriptors. Release excess temporary storage after large batches.
- Added an optional memory threshold for extra GPU copies. Thanks to dazacode (#919), larpcity/larp#1162 and Kelvaroq.
- Use smaller texture memory blocks when the GPU budget is tight. This reduces unused space without lowering texture detail.
- Identify crashes inside the AMD shader compiler during shader preparation when Windows reports the faulting module.
- Keep the original crash report when C++ exception details are missing or unreadable, or when the launcher closes its log pipe (#894).
- Include copy time and data volume in individual hitch reports to help investigate frame drops (#315).
- Prevent copied button prompts from reusing character IDs and handle cache folders with missing path components.
- Auto now accepts PlayStation input alongside idle controllers and sends vibration to one controller at a time. Thanks to rinsrevenge (#898).
- Hold and adjust LT and RT independently on the keyboard, including in single-trigger minigames. Use U for LT and O for RT. Add Alt outside detected trigger pairs. Thanks to joldibaev (#667) and fuloskop (larpcity/larp#1579) for the analog trigger work and ideas (#619, #650, #891).
- Driving and motorcycle prompts now account for handbrake, horn and lean bindings. On the standard layout, use **X** for controller X and **E + X** for Right + X. Space remains the handbrake (#920).
- When the launcher detects an existing TrueKeys installation, Play routes mouse input through the game window unless you chose a different route. Thanks to rinsrevenge (#400).
- Choose **Auto**, **Native** or **SDL** under **Controls → DualSense Controller → PlayStation input**. Try SDL if your controller stops responding (#862, #924). Thanks to Altroo (#635).
- Write saves on a separate worker so the game can keep rendering during disk writes. Save operations stay in order and report success only after the files are committed.
- Preserve old saves during migration, keep deleted slots from reappearing and rank imports by the newest readable save. F10 keeps unrelated settings and lets you retry failed saves.
- Limit background pipeline work when memory runs low, check memory separately for used and unseen pipelines, and wake workers that can run queued jobs. Count failed jobs so compilation can finish after a worker error.
- Shut down the game when its window closes or disappears to reduce crashes on exit.
- Apply mouse sensitivity shortcuts only after saving succeeds. Preserve edits made in the settings file.
- Log a warning when save storage or quota checks fail, without including file paths or player identifiers (#942).
- Check each listed save file before pruning an older version. Stop imports with unreadable save containers and show which ones need another backup (#886).
- Allow Shift to trigger repeated taps on foot when assigned to both Run and Auto-Sprint. Keep Enter available for menus.
- Follow the active controller layout for keyboard and mouse play. Keep menu confirmation separate and use N for the horn by default so leaning with Ctrl stays quiet.
- Respect zero Vibration & Haptics Strength and clear queued controller effects. Improve mouse input during long frames.
- Retry failed archive reads and recover short zlib trailers only when the full record and checksum verify. Thanks to ifaftertime for the report (#827).
- Fixed a cause of striped reflections when Global Illumination is set to Ultra. Thanks to MarkPorohnja (#902) and zeldapkmn (larpcity/larp#5225).
- Corrected ray start distances, shader rounding and texture detail queries for array textures. Thanks to Jaerin (#893).
- Extended the indirect lighting dispatch limit to cover native 4K. Thanks to jokinclown1 (#502), KleynArt (#601) and upstream LarpCity. Diagnostic builds flag oversized lighting requests when command lists are reused. Thanks to rinsrevenge (#904).
- Reduced memory use during pipeline preparation, removed redundant work, and fixed stale descriptor handling. Rewrote the tiled shadow shader to address runaway driver memory use on Blackwell. Older and unrecognized packs retain the workaround on Windows drivers 616.00 through 620.99. Thanks to ly05010419 (#939), jstBRA (larpcity/larp#5603) and KleynArt (#585).
- Improved save recovery, storage checks, audio fallback, Windows startup errors and ultrawide output handling. On the supported Series X 1.0.2.1 executable, enable the optional parachute recovery guard with `LARP_PARACHUTE_GUARD=1`.
- Improved driving input, short clicks, trigger minigames, and the accuracy of frame-time and frame-generation readouts.

### Contributors
- Shadow rendering, upscaler fallback and CPU optimizations adapted from Xmarc / recompdev's [Tequila v0.2.0](https://github.com/recompdev/tequila/tree/94e3ef884a2abf9ed48337ca2a23569587bf26ed). Thanks to Hoernchen (larpcity/larp#3958), megafist-dragon (#468), ZerefDragnee1l (larpcity/larp#3765) and vaststudios (#641, #669).
- Windows ultrawide tests — fromthemoonx (#564). Linux build testing — portastorta.
- Keyboard tap tests — mihalij (larpcity/larp#3596) and byburak3525 (larpcity/larp#3364). Camera research references — ChuangHoward902 and erfet.
- Keyboard flight controls — Altroo (#656) and rinsrevenge (#896).
- Deferred command recording and recycling — Altroo (#844, #889).
- Launcher translations and coverage tests (#842) and log attachment checks from #830 — kstaff123.
- Upload batching and descriptor lookups — Altroo (#758, #870) and parts of mpea3’s overlap handling (#435).
- Texture memory sizing — adapted from huesss (#793), with measurements informed by x0sman (#547) and the hospital report (#871).
- Paths, cache and decoder tests, prompt graphics and crash reporting — kstaff123 (#834, #835, #836, #837, #861).
- Installer, release scripts, updates and save recovery — kstaff123 (#828, #829, #858, #859) and SovietBearz0r (#848).
- Pipeline preparation and shutdown — kstaff123 (#857), Altroo (#743, #854), rinsrevenge (#385, #402) and vaststudios (worker scheduling from #670).
- Shader preparation, diagnostics and launcher fixes — v8816 (#805, #806), Altroo (#737, #804), MaybeMeibeMaybi (#819), rinsrevenge (#411) and kstaff123 (#838, #839, #840).
- Launcher, packaging and saves — Nickollasgarroio (#790), Yoshi-233 (#749, #752, #755, #776), Altroo (#600, #612, #613, #628, #634), druvrmenon (#788) and rinsrevenge (#399).
- Linux and graphics — XiRIseven (#204), freasy (#356), theolindqvistcode (#745, #746), justr4mzi (#527), KleynArt (#585, #591), Robilol (#598), Altroo and outcome (#651), adwen-007 (#729), rison1337 (#443), OmarAlaaeldein (#721), and vaststudios (#641).
- Pipelines and shaders — Altroo (#698, #701, #708, #716, #726, #765, #780, #783), Yoshi-233 (#754, #766, #767, #768, #771, #773, #774) and brunofgmag (#503).
- Input and stability — borxR (#802), LarpCity, aqu1nex (#528, #532), joldibaev (#667), Yoshi-233 (#769), Sans0001010 (#719) and bakdakonusuruz (#556). Some contributions were adapted or used for regression coverage.

## 0.6.3 - First menu input and reflections

- Fixed the first menu ignoring keyboard, mouse and controller input during startup compilation on supported builds. Thanks to the players who reported this in #756 and #781.
- Loading still waits for queued graphics work before gameplay. Unsupported builds retain the earlier startup check.
- Restored 16-pixel alignment for scaled DLSS to address lines on reflective surfaces (#807). At 3440×1440, Balanced now uses 2000×832 again. Native DLAA stays at the selected resolution.
- The shader pack is unchanged. Shader translation cache invalidation is 0%.

## 0.6.2 - Smoother aiming, Series S DLAA and Arabic support

### Smoother camera zoom
- Fixed a recurring hitch when zooming in to aim. The game now reuses recently decoded textures and avoids making rendering threads wait on unrelated texture updates.
- In our 11-zoom test on one PC, the median of the slowest frame per zoom fell from 62.8 ms to 45.1 ms. Over the full 44 seconds, frames slower than 60 ms fell from 14 to zero. We used the same 1080p DLSS Quality settings in both runs. Other causes of stutter can still occur.

### Easier setup
- The launcher follows your Windows display language on first use. Choose a different language in Settings → Game & Paths. Existing language choices stay in place.
- Added Arabic with a right-to-left layout. Translated more settings, PC checks, progress messages and buttons across all 13 launcher languages. Raw logs stay in their original language.
- Shortened setting descriptions. Moved detailed DLSS tuning and the sharpening filter to Advanced.
- Save imports check the new files before moving your saves and keep a backup. A blank `vodka-portable.txt` beside the launcher enables portable settings.
- PC Setup checks the game executable and counts pagefiles across drives. A declined administrator prompt is reported as a failure. The pagefile button changes only the pagefile.
- Crash notices preserve GPU error codes and distinguish internal errors from low video memory. The launcher can recover from a missing custom bindings file. It reloads settings if saving fails.

### Graphics and controls
- Texture streaming improvements include work by [s3lverd, LarpCity #4910](https://github.com/larpcity/larp/pull/4910), [qwe4559999, LarpCity #5400](https://github.com/larpcity/larp/pull/5400) and [MrHumanRebel, LarpCity #5698](https://github.com/larpcity/larp/pull/5698).
- Renamed Off to Game Default (TAAU). This keeps the built-in upscaler. Existing settings stay the same.
- Added experimental Series S DLAA through **2560×1440** with DLSS. If memory checks fail, the renderer uses Quality. Both profiles now use pixel-accurate DLSS sizes. The launcher previews each mode’s input resolution and F9 shows the actual input and output.
- Reduced memory use when saving pipelines and avoided unnecessary work when binding textures. The game can reclaim more video memory after switching DLSS modes. Frame generation now reports when it fails to restart.
- Addressed crashes involving texture data and simultaneous memory allocations. F9 now distinguishes video memory use, target and budget.
- Fixed vehicle radio and horn controls, controller prompts, duplicate controller input and mouse clicks when switching back to the game. Saved keyboard bindings reload during play.
- Keep your shader cache. This update invalidates 0% of translated shaders and leaves replacement shaders unchanged. The warm-start list refreshes for the new executable.

### Other fixes
- Shader preparation reports progress during discovery and skips unrelated files on the second pass ([Altroo, #690](https://github.com/skuza-oss/vodka/pull/690)). Existing shader and pipeline caches remain valid.
- The van door minigame now recognizes mouse movement without holding Alt ([joldibaev, #683](https://github.com/skuza-oss/vodka/pull/683)).
- PC Setup leaves shader removal to its own button. Cleanup and updates preserve notes, backups and unrelated files. The updater checks for missing or empty executables before writing files ([rinsrevenge, #398](https://github.com/skuza-oss/vodka/pull/398), [Altroo, #632](https://github.com/skuza-oss/vodka/pull/632) and [#637](https://github.com/skuza-oss/vodka/pull/637)).

### Development
- Added Windows checks for pull requests and local builds, parallelized replacement shader compilation and tightened release package checks. The launcher permits esbuild's install step with pnpm 11 ([rinsrevenge, #353](https://github.com/skuza-oss/vodka/pull/353)).

### Community contributions
Thanks to everyone who contributed fixes, translations and testing. This build adapts work from the following pull requests.

- Altroo — [#603](https://github.com/skuza-oss/vodka/pull/603), [#614](https://github.com/skuza-oss/vodka/pull/614), [#615](https://github.com/skuza-oss/vodka/pull/615), [#616](https://github.com/skuza-oss/vodka/pull/616), [#629](https://github.com/skuza-oss/vodka/pull/629), [#630](https://github.com/skuza-oss/vodka/pull/630), [#631](https://github.com/skuza-oss/vodka/pull/631), [#633](https://github.com/skuza-oss/vodka/pull/633), [#652](https://github.com/skuza-oss/vodka/pull/652), [#653](https://github.com/skuza-oss/vodka/pull/653), [#654](https://github.com/skuza-oss/vodka/pull/654), [#655](https://github.com/skuza-oss/vodka/pull/655), [#657](https://github.com/skuza-oss/vodka/pull/657), [#659](https://github.com/skuza-oss/vodka/pull/659), [#682](https://github.com/skuza-oss/vodka/pull/682), [#688](https://github.com/skuza-oss/vodka/pull/688)
- Anon0ne — [#664](https://github.com/skuza-oss/vodka/pull/664)
- aqu1nex — [#529](https://github.com/skuza-oss/vodka/pull/529)
- bangforyourbuck-sudo — [#467](https://github.com/skuza-oss/vodka/pull/467), [#472](https://github.com/skuza-oss/vodka/pull/472)
- Bauboy — [#558](https://github.com/skuza-oss/vodka/pull/558)
- cergo666 — [#313](https://github.com/skuza-oss/vodka/pull/313)
- ChildishKauai — [#692](https://github.com/skuza-oss/vodka/pull/692)
- Dark3581 — [#345](https://github.com/skuza-oss/vodka/pull/345)
- Excaliburcccc — [#276](https://github.com/skuza-oss/vodka/pull/276)
- Fentom — [#703](https://github.com/skuza-oss/vodka/pull/703)
- Kal0s-design — [#363](https://github.com/skuza-oss/vodka/pull/363), [#364](https://github.com/skuza-oss/vodka/pull/364)
- rinsrevenge — [#360](https://github.com/skuza-oss/vodka/pull/360), [#367](https://github.com/skuza-oss/vodka/pull/367), [#369](https://github.com/skuza-oss/vodka/pull/369), [#370](https://github.com/skuza-oss/vodka/pull/370), [#371](https://github.com/skuza-oss/vodka/pull/371), [#373](https://github.com/skuza-oss/vodka/pull/373), [#376](https://github.com/skuza-oss/vodka/pull/376), [#377](https://github.com/skuza-oss/vodka/pull/377), [#384](https://github.com/skuza-oss/vodka/pull/384), [#386](https://github.com/skuza-oss/vodka/pull/386), [#387](https://github.com/skuza-oss/vodka/pull/387), [#388](https://github.com/skuza-oss/vodka/pull/388), [#389](https://github.com/skuza-oss/vodka/pull/389), [#390](https://github.com/skuza-oss/vodka/pull/390), [#391](https://github.com/skuza-oss/vodka/pull/391), [#392](https://github.com/skuza-oss/vodka/pull/392), [#393](https://github.com/skuza-oss/vodka/pull/393), [#394](https://github.com/skuza-oss/vodka/pull/394), [#396](https://github.com/skuza-oss/vodka/pull/396), [#397](https://github.com/skuza-oss/vodka/pull/397)
- xiuyanawa — [#294](https://github.com/skuza-oss/vodka/pull/294)
- Zerohoon00 — [#281](https://github.com/skuza-oss/vodka/pull/281)

Additional thanks to megumiss for the original Simplified Chinese translation, SlickAmogus for alias-pool work, fromthemoonx for save import testing, and rtho782, deebsy and vMohammad24 for upstream texture and allocation fixes.

## 0.6.1 - Nightclub lighting and aiming stutter

- Fixed bright blocks in nightclub fog by restoring the original lighting shader. Updates also ignore the affected file left by 0.6.0 ([#663](https://github.com/skuza-oss/vodka/issues/663), [#675](https://github.com/skuza-oss/vodka/issues/675)).
- Reduced texture loading stalls that can cause frame drops when aiming or during gunfights ([#680](https://github.com/skuza-oss/vodka/issues/680)). Thanks to [iPixzl](https://github.com/iPixzl/larp/tree/ba78cbcbebeb9a236ac6ce1632a5e6ca3cdfb484) for the texture streaming work adapted for VODKA.
- Keep your shader cache. Only pipelines that used the affected shader need to rebuild.

## 0.6.0 - Frame pacing, streaming and cutscene transitions

### Rendering and memory
- VODKA keeps DLSS Super Resolution available while Ray Reconstruction runs. When the first upscale uses Ray Reconstruction and the GPU has enough spare memory, VODKA prepares the fallback early. This reduces the risk of a pause when a cutscene needs Super Resolution. The renderer still checks that lighting and surface data are current.
- Fixed a startup race that could discard previously used graphics pipelines. Lazy Pipeline Compilation now prepares compute pipelines and previously drawn graphics during loading to reduce the risk of the opening cutscene dropping into an unfinished world during a long stall.
- Previously drawn pipelines and shadow casters load ahead of gameplay while memory permits. The runtime checks free RAM and Windows commit headroom before retaining more. Some startup work may take longer in exchange for fewer pipeline builds during play.
- Added GPU texture detiling, sparse texture allocation on supported hardware and compaction under VRAM pressure. Released unused shader data after warmup and reduced redundant graphics barriers.
- Reduced heap creation during busy transitions by allocating textures in larger blocks when VRAM permits. Limited GPU detiling scratch space to 16 MiB. Bursts can fall back to CPU detiling. Optional texture compaction now checks memory pressure before inspecting heaps and skips busy streaming queues.
- Fixed copy-queue and texture mapping races, shoreline color fringes and invalid ray-tracing geometry. Updated the volumetric lighting shader.

### Scheduling and diagnostics
- Fixed a delay where waiting on a CPU fence could start graphics-device initialization before there was any GPU work to finish.
- Adjusted command-list translation priority and CPU power policy. On supported hybrid CPUs, background decompression and in-game pipeline workers can use a separate set of efficiency cores. Worker counts now account for the processors available to the frame threads.
- Added timing details for long frames and reasons for DLSS Frame Generation pauses. The timing fields can overlap across threads. See the README for tuning and troubleshooting.
- These changes target stalls. Results depend on scene, driver, available memory and cache state.

### Installation and cache
- Use **VODKA-Setup.exe** for a per-user Windows install or **vodka-win64.zip** for a portable install. Verify either download with **SHA256SUMS.txt**. Existing portable installations can continue using the launcher updater.
- **Keep your existing cache.** The shader translator is unchanged from 0.5.5. The new executable refreshes the warm pipeline manifest and changed shaders can rebuild affected pipelines. The first launch can take longer.

### Credits
Thanks to the upstream larp and LarpCity contributors, OceanDrive, DarlingLucia, rison1337 for the shoreline fix (#443), and Xmarc / [recompdev](https://github.com/recompdev/tequila) for Tequila's scheduling, pipeline retention and hitch diagnostics work. VODKA adapts those changes with its own memory limits and camera-data checks.

## 0.5.5 — Warm Pipeline Manifest, Red Smoke Compiler Fix, Ray Reconstruction Moiré Fix, 16:10, Languages & Launcher Polish

> **First launch after upgrading (~5–7 min one-time, >92% cache preserved):** Fixing the `narrow_guarded_selects` shader compiler bug triggers a one-time CPU DXIL re-translation and recompiles only the ~5% of pipelines (`~5,520` of `107,356`) whose DXIL actually changed — **over 92% of your existing D3D12 pipeline blobs remain cached on disk**. Every launch after that uses the new **Warm Pipeline Manifest** (`warm-manifest-v1.bin`) and completes startup in **~10 seconds**.

### Startup Speed & Pipeline Caching
- **Near-instant warm launches via `warm-manifest-v1.bin` (ported from `larpcity/larp`):**
  - Persists a validated mapping from title pipeline keys to on-disk blob hashes (`crates/larp-gpu/src/pipeline/manifest.rs`), skipping ~97% of already-cached graphics pipelines (`~104,665` of `107,356` in ~70 ms) without re-translating shaders or rebuilding host descriptions (`LARP_WARM_MANIFEST=0|1|verify`, default on).
- **Hide "Compiling pipelines" banner option (#223):**
  - Added **Hide Compiling Pipelines Banner** in **Settings → Graphics** (`LARP_HIDE_PIPELINE_BANNER=1`) to hide the top-of-screen banner while background compilation continues.

### Visual & Shader Fixes
- **Fixed red/orange smoke & explosions at night and indoors (#222 — huge credit to Heyguys34 for isolating `6a17862db2c70793` and the `FOLD` pass):**
  - Fixed a live-arm corruption bug in `narrow_guarded_selects()` (`crates/larp-shader/src/emit/bitcode/opt.rs`) where dead `select` instructions (`uses == 0`) mutated operands shared with live arms during the backward pass, stripping the `Texture3D` volumetric ambient Red channel on `ptfx_PS_alphathreshold_mv_uvdistort` and ~5,500 affected pipeline permutations.
- **Fixed bright screen-door moiré in DLSS Ray Reconstruction (PR #242 by @Jaerin):**
  - Preserved the signed normal-to-view dot product in `crates/larp-gpu/src/rr/convert.rs` and clamped `saturate(abs(NoV))` inside `EnvBRDFApprox2` so back-facing normals no longer collapse to grazing angles.
- **Cleaned retired shader overrides from the release package (#227):**
  - Excluded 13 retired `.dxil` files from `vodka-win64.zip` (now ships 163 active shaders instead of 176).

### Frame Generation & Display
- **Fixed `frame_generator = xess` in `settings.ini` silently falling back to DLSS FG (#265):**
  - `dlssfg::ask_generator()` now retains `3` (`xess`) and `xefg::asked()` falls back to `settings.ini` when `LARP_XESS_FG` is unset.
- **Cleaner DLSS-G re-arm & fewer sync-present mutex skips (#227):**
  - Split `dlssg_rearm()` into a clean two-frame `Off → On` transition to eliminate same-frame duplicate `slDLSSGSetOptions` calls.
- **16:10 resolutions & auto-ultrawide support (PR #233 by @SixEyedVixen):**
  - Added `3840×2400`, `2560×1600`, `1920×1200`, `1680×1050`, and `1280×800` presets with automatic `larp-ultrawide` scaling and proper UI plane backbuffer budgeting.
- **Dynamic Default resolution label (#227):**
  - Resolution dropdown now shows `Default (3840×2160 · Series X)` or `Default (1920×1080 · Series S)` dynamically based on the active console profile.

### Languages, Controls & Launcher Quality-of-Life
- **In-game Language selector + 12-language Launcher UI (#231, building on PR #137 by @megumiss):**
  - Added **Game Language** in **Settings → Game & Paths** (`LARP_GAME_LANGUAGE`, supporting all 13 title locales via `GetUserDefaultLocaleName` and `XPackageGetUserLocale`).
  - Added **Launcher Language** selector supporting 12 languages: English, Simplified Chinese, Traditional Chinese, Spanish, Portuguese (Brazil), French, German, Russian, Italian, Polish, Turkish, and Korean.
- **Auto-minimize launcher while playing:**
  - Automatically minimizes `vodka-launcher.exe` when the game starts and restores it on exit (default on; helps prevent WebView2 from interfering with NVIDIA Instant Replay / ShadowPlay).
- **Configurable Texture Retention Cache Budget in Launcher (#263):**
  - Exposed **Texture Retention Cache Budget (MiB)** (`LARP_KEPT_MIPS_MB`) under **Settings → Advanced** so 16–32 GB GPUs can keep more streamed texture mips resident in VRAM.
- **Right-stick minigame KBM prompts & control-enabled detection:**
  - Replaced `(R)` right-stick prompt glyphs in KBM mode with `Mouse` / directional mouse labels (`crates/larp-game/src/prompts.rs`) and upgraded `native_actions.rs` to check the title's per-control resolved enabled bit (`[control + 0x158] & 2`).

## 0.5.4 — 8 GB VRAM DLSS Frame Gen Hotfix, 32 GB Compile RAM Guard & PC Setup Pagefile Fix (No Shader Recompile)

Drop-in hotfix over `v0.5.3` with **zero shader or pipeline cache invalidation** (all `v0.5.3` compiled shaders and pipelines stay intact):

- **Fixed DLSS Frame Generation shutting itself off past ~7 GB VRAM on 8 GB GPUs:**
  - Accepted `sl::Result::eWarnOutOfVRAM` (`39`) in `slDLSSGGetState` alongside `slDLSSGSetOptions` (`dlssg_result_ok`). Previously, Streamline's non-fatal VRAM warning made `dlssg_state()` return `None`, causing the stuck-FG watchdog to shut off working DLSS Frame Generation every 90 frames.
- **Fixed physical RAM exhaustion / pagefile thrashing during startup pipeline compilation on 32 GB PCs (#239):**
  - `wait_for_commit_headroom` now monitors both virtual commit (`ullAvailPageFile`) and available physical RAM (`ullAvailPhys`), throttling extra bulk compile workers whenever either drops below 2 GiB until both recover above 3 GiB, and caps default 32 GB RAM worker concurrency at 8.
- **Fixed false PC Setup pagefile free-space warning when the pagefile is on a non-`C:` drive (#236):**
  - PC Setup now reads the actual configured drive(s) from Windows `PagingFiles` / `ExistingPageFiles` instead of always checking free space on `C:`.

## 0.5.3 — Stability, Mouse Smoothness, Visual Fixes, GPU Crash Prevention & Faster Startup Compiles

> **Partial pipeline rebuild on first launch:** The mirror makeup shader fix (`larpcity/larp` #3260 + #3261) triggers a quick one-time CPU DXIL re-translation and rebuilds ~6,000 affected pipelines through the GPU driver (~93% of existing pipeline blobs remain cached on disk). Startup worker scaling has also been upgraded to speed up that rebuild.

### Mouse & Camera Smoothness
- **Fixed mouse camera stepping/stutter at locked frame rates:**
  - Spawned a dedicated `HWND_MESSAGE` raw-input thread (`vodka-raw-mouse`, `RIDEV_INPUTSINK`) so raw mouse reports accumulate in real time instead of beating against the title's once-per-frame `PeekMessageA` pump (`LARP_MOUSE_RAW_THREAD=0` opt-out, automatic fallback).
  - Packed `(dx, dy)` into an indivisible lock-free `AtomicPair` and extended multi-camera latch sharing across the same engine tick (`ENGINE_TIME_MS`).
- **Fixed fast mouse-turn motion-vector breakup (#117 — ported from `larpcity/larp` PR #3362 / SASKOMANDO):**
  - Removed the title's ~330 deg/s camera turn-rate clamp (`0x87_52D4`, opt-out `LARP_TURN_LIMIT=1`) so DLSS/XeSS and Frame Generation get accurate motion vectors during quick flicks.

### Visual Fixes
- **Fixed mirror makeup turning faces dark and glossy (#199 — ported from `larpcity/larp` PRs #3260 + #3261 by @iPixzl):**
  - Routed compact pixel exports to the enabled `SV_Target` rows (`CB_SHADER_MASK`) and bounded the decoration blur's scalar table SRV reads so out-of-bounds reads return zero as on console.
- **Fixed blue/red/purple haloing & outlines around water and edges (#215 — ported from `larpcity/larp` #1816 by @hasmangreg & @ivorycrayon):**
  - Bounded host alias-pool overlaps to each pair's common console bytes scaled to host size (`LARP_ALIAS_OVERLAP_LIMIT`, default on).

### Stability, Crashes & GPU Device-Removed Prevention
- **Fixed GPU device-removed (`0x887A0005` / `0x887A0006`) & async-compute illegal state barriers (#206, #165, #220):**
  - Stopped `PreludeWork::Fills`, `card_constants_at`, and `own_use`/`own_back` from emitting graphics-only resource states (`GENERIC_READ`, `PIXEL_SHADER_RESOURCE`, etc.) on `D3D12_COMMAND_LIST_TYPE_COMPUTE` command lists, hardened compute enhanced-barrier sanitization, and added an **Async Compute Queue** toggle in **Settings → Advanced** (`LARP_ASYNC_COMPUTE=0` when off).
  - Ported 11 upstream stability fixes from `larp` / Clancy `v1.7.1`: cross-queue RT ordering (`rt_read`/`rt_write` in `Touch::meet`), `PERFORM_UPDATE` BLAS geometry/flag validation (`#5464`), owned `Shifts<B>` backing buffers + `VIEW_SLACK = 4096` for typed buffer views (`#5488`/`#5522`), post-refresh `HeapPass` stamp publication (`#5504`), relay-merge `write_mapped`/`take_stored` + off-lock shadow retirement (`#5122`/`#5470`), `wcheap` read-lock unlock guard (`#5466`), unaligned `Bytecode` reads in `create_stream` (`#5473`), `QueuedRequest` `IDStorageFile` lifetime pins (`#5461`), and `xasync` completion queue/routine retention (`#5490`).
- **Fixed pipeline compilation worker deadlock on low commit headroom (PR #209 adapted, thanks @Ioneelll):**
  - Moved `wait_for_commit_headroom` before popping work so workers `>= 2` never sleep while holding queued pipelines, exiting cleanly once bulk startup finishes (`COMMIT_LOW_BYTES = 2 GiB`, `RESUME_BYTES = 3 GiB`).
- **Faster & safer startup pipeline compilation (ported from `larpcity/larp`):**
  - Scales startup menu-hold workers up to 100% of logical cores capped by installed RAM (4 on 16 GB, 6 on 24 GB, 12 on 32 GB, 16 on 64 GB, 24 on >64 GB; extra burst threads exit once gameplay begins) and accepts `LARP_PRELOAD_THREADS` / `LARP_PRELOAD_CPU` alongside `LARP_PIPELINE_WORKERS`.
- **Fixed 8 GB VRAM FPS collapse after 15–20 minutes (#210 — PR #186 by @Pharex38):**
  - Restored `D3D12_RESIDENCY_PRIORITY_HIGH` on alias-pool heaps for `<10 GiB` GPUs (`LARP_RESIDENCY_ALIAS_POOL`, default on).
- **Fixed XeSS FG + NVIDIA Reflex sleeper contention (#224):**
  - Automatically pauses raw NVAPI Reflex while Intel XeSS Frame Generation runs its own XeLL pacer (`LARP_REFLEX_WITH_XEFG=1` opt-in override).
- **Fixed DLSS-G stuck recovery & out-of-VRAM error code (#205, thanks @ghosted111):**
  - Corrected `RESULT_WARN_OUT_OF_VRAM` from `24` (`eErrorExceptionHandler`) back to `39` (`eWarnOutOfVRAM`), fed persistent `dlssg_state() == None` failures into stuck-FG recovery, and logged `dlssg_rearm()` results.
- **Fixed MFG-Unlocker 3×/4× detection on RTX 20/30/40 (#198, thanks @ancodctrl):**
  - Detects loaded MFG-Unlocker DLLs so 3×/4× stays selectable on older RTX cards (`LARP_MFG_STREAMLINE_MOST=1` opt-out, while still honoring `stepped_down_max`).
- **Fixed live F10 frame-rate cap changes applying the previous value (#219, thanks @41437y):**
  - `apply_live_fps()` now applies the new interval immediately and guards against stale `SetFrameIntervalX` calls from the title during commit.
- **Fixed DirectStorage audio/streaming slowdown on busy CPUs (#185, thanks @zaafonin):**
  - Restored decompression worker priority to `THREAD_PRIORITY_NORMAL` (while keeping audio threads protected at `HIGHEST` / `TIME_CRITICAL`).
- **Slab backing for oversized ray-tracing BLAS (#158 — RT fix from PR #178 by @Jaerin):**
  - Added dedicated slab backing for oversized bottom-level RT acceleration structures while keeping `LARP_WAIT_PIPELINES` non-blocking by default.
- **Fixed 1 px-short borderless window when tearing is disabled (#207 — PR #196 by @endcerro):**
  - Stopped `LARP_NO_TEARING` and oversized swap chains from forcing the 1 px-short composed borderless mode (`LARP_BORDERLESS_COMPOSED=1` opt-in).
- **Cross-platform release zip entry paths (PR #179 by @endcerro):**
  - Release archives now use forward-slash `/` paths cleanly on Windows PowerShell 5.1.

## 0.5.2 — DLSS Frame Gen Pacing Fix, Explicit VSync, Deferred-List Crash Fix, RT Compaction, Weather Fix & Community PRs (No Full Shader Recompile)

Drop-in update over `v0.5.0`/`v0.5.1` with **zero shader-translator cache invalidation** (all `v0.5.0` compiled shaders stay intact; only the single particle light-atlas replacement shader `2561af9577c47289` recompiles):

- **Fixed DLSS Frame Generation pacing, camera jumpiness, random cut-outs & inflated FPS overlay (#156, #157, #161):**
  - Restored the proven Streamline 2-buffer swap-chain and tagging path (re-enabling RTX 50 hardware flip metering and eliminating the `v0.5.0` sync-present mutex sawtooth), with optional `LARP_SL_BUFFERS` (`2..=8`, default `2`).
  - Expanded the DLSS-G input copy ring (`COPY_SLOTS = 12`), persisted `slDLSSGSetOptions` step-down so Ada/Ampere cards never churn options per present, auto-promoted Reflex `Off -> On` while DLSS FG is active, disabled Streamline debug text, cleanly disabled DLSS-G during `ResizeBuffers`, and replaced fabricated generated-frame counts with a honest 5-present post-rearm grace window.
- **Explicit VSync toggle + Streamline DLSS-G VSync support (#145, thanks @thesedperson):**
  - Added a dedicated **VSync** toggle (`LARP_VSYNC=1`) beside **Allow Tearing** in **Settings → Graphics**.
  - Wired `is_vsync_support_available` from `slDLSSGGetState` and switched presents to `Present(1, 0)` when VSync is on and supported (including Streamline DLSS-G), logging `tearing`, `vsync`, and `sync_interval`.
- **Fixed background / minimized crash in `nvwgf2umx.dll` on deferred list threads (`0xC0000005`):**
  - Pinned every COM object pointer (`Pipeline`, `Resource`, `Heap`, `Signature`, query heaps, barriers, copy textures) recorded into deferred command lists (`thin.rs`) via `IUnknown::AddRef` until translation finishes or drops.
- **Fixed cars vanishing when shot/crashed & RT copy refusals (#158, #66, #164 — PR #154 by @NAJEMWEHBE):**
  - Preserved `Structure::compactable` across in-place RT acceleration-structure updates, kept custom user `LARP_*` environment overrides intact (#57), and added `pnpm` preflight checks to `build-release.ps1` (#128).
- **Fixed 32 GB RAM exhaustion during shader/pipeline compilation (#149, #129 — PR #153 by @NAJEMWEHBE):**
  - Bounded the pipeline blob writer queue (`min(256 MiB, commit_headroom / 8)`) with Condvar backpressure and shared a single D3D12 device across offline shader preparation.
- **Ray Reconstruction descriptor ring & tight-budget VRAM headroom (#114, #99 — PR #150 by @NAJEMWEHBE):**
  - Replaced per-frame `CreateDescriptorHeap` + destroy in RR G-buffer conversion with a persistent shader-visible descriptor heap ring, lazy optional guides, and reserved tight-budget VRAM headroom.
- **DLSS / CPU polish (#67, #88, #40 — PR #151 by @NAJEMWEHBE) & particle light-atlas `precise` restore (#106 — PR #152 by @NAJEMWEHBE):**
  - Monotonic `DLSS_MOST` (never transiently drops 4× on resume), non-finite/non-positive `pre_exposure` sanitization, direct `list7.OMSetDepthBounds` (no per-call `QueryInterface`), zero-alloc stack tag arrays in `streamline::tag()`, and restored 1,721 `precise` qualifiers on `2561af9577c47289.compute.hlsl`.
- **Automatic foreign `shader-replace` safety & PC Setup cleanup:**
  - Automatically falls back to the unreplaced translated shader if D3D12 refuses a root signature or PSO using a foreign/stale `shader-replace` override, and flags foreign shader packs in **PC Setup** with one-click **Remove foreign shaders**.
- **Experimental Dynamic Weather Fix (opt-in, off by default):**
  - Ported from `sov87/larp-weather-fix` & LarpCity PR #3715 (`@sov87`, `@maxdoorman`, GPL-3.0-or-later) with atomic 11-hook install and full rollback on partial failure. Enable under **Settings → Game → Dynamic Weather Fix (Experimental)** (`LARP_WEATHER_FIX=1`).
- **Launcher & XeSS UX polish:**
  - Clarified Intel's hardware 2× cap for XeSS Frame Generation on NVIDIA/AMD GPUs (3×/4× require Intel Arc), auto-clamped 3×/4× to 2× in the launcher for FSR and non-Intel XeSS, and removed the broken `Ray Tracing: Off` toggle (migrating legacy `rt: "off"` configs to hardware RT).

## 0.5.1 — Audio Crackling & Frame-Pacing Hotfix (No Shader Recompile)

Drop-in hotfix over `v0.5.0` with **zero shader-cache or PSO-cache invalidation** (all `v0.5.0` compiled shaders stay intact):

- **Fixed audio crackling regression on 6-core / busy CPUs:**
  - `placement::SetThreadPriority` now always preserves `THREAD_PRIORITY_TIME_CRITICAL` so the game's real-time audio mixer is never clamped down to `ABOVE_NORMAL` on `<=12T` CPUs.
  - Restored `THREAD_PRIORITY_HIGHEST` for `larp-apu` (Opus audio decode) and `larp-dsp` (FFT convolution reverb) on all CPUs so heavy render/translator threads never preempt audio.
- **Fixed frame pacing & micro-stutter across 30/40/60 FPS caps and 8C+ CPUs:**
  - Restored frame-cap `SPIN_MARGIN` from `250 µs` back to `1500 µs` (`1.5 ms`) to absorb Windows `sleep()` timer overshoot for smooth capped frame pacing.
  - Restored `larp-relay` (GPU submit) and `larp-land` (fence landing) worker priority to `ABOVE_NORMAL` on `<=12T` CPUs and full MMCSS `"Games"` on `>12T` CPUs instead of dropping them to `NORMAL`.
  - Ported LarpCity `#5602`: raised `fence_wait_detour` `WaitOnAddress` safety-net timeout from `1 ms` to `25 ms`, eliminating tens of thousands of spurious 1 ms OS timer wakeups per session.
  - Restored DirectStorage decompression workers to `BELOW_NORMAL` priority so streaming bursts never preempt frame submission or audio.

## 0.5.0 — Massive City CPU Speedup (+27%), Intel XeSS 3.0.2 (SR & FG), RTX 50 White Cutscenes Fix & NVIDIA Visual Overhaul

> **One-time shader recompile:** This release includes DXIL compiler optimizations and the RTX 50 auto-exposure fix, so your shader cache will rebuild once after updating (click **Prepare Shaders** before playing). All saves, settings, and runtimes stay intact.

### Major Performance (+27.1% CPU-bound City FPS)
Measured in symmetric alternating A/B runs vs `v0.4.15` on an RTX 3070 + 6C/12T CPU (Series S, RT Hardware):
- **City Spin (CPU-bound, 720p DLSS Ultra Perf):** `30.60 → 38.90 FPS` (**+27.1%**), 1% low `28.10 → 34.80 FPS` (**+23.8%**), median CPU frame prep `9.00 → 5.90 ms` (**−34.4%**).
- **City Spin (1080p DLSS Quality):** `28.70 → 31.20 FPS` (**+8.7%**), 1% low `26.00 → 28.70 FPS` (**+10.4%**), median CPU frame prep `9.60 → 5.10 ms` (**−46.9%**).
- **Prologue (GPU-bound, 1080p DLSS Quality):** `50.20 → 51.40 FPS` (**+2.4%**).
- **What's under the hood:**
  - Multi-threaded deferred command lists + true async compute queue enabled by default, batch-stealing `thin::submitted` with priority promotion, lock-free `HostHeap::make_from` / `resource::hosted` / `DONE_WAITERS`, and `WaitOnAddress` fence waits.
  - Zero-copy standing descriptor table fast path, `byte_views` SRV cache (~2,500 SRVs/frame), `HostList` MRU/dirty-mask tracking, minimal-span `SetRoot32BitConstants`, sharded barrier-aware heap-feed coalescing, O(1) wave-batched `mips_send`, and 128-byte unrolled AVX2 `safecopy`.
  - 6-core scheduler pack (bounded watch backoff, empirical 6-translator default, 4-class DirectStorage priority, ToolHelp32 D3D Background Thread throttling, `NtQuery` overlay telemetry) and 8 GB VRAM shield (cold-residency tuning + fixed `0x887A0001` illegal `SetResidencyPriority` on placed mips).
  - Shader compiler upgrades: OceanDrive `fold_simple_diamonds` + 4-lane descriptor loads, CFG simplification (`#3758`), parallel shader indexing, and cold-compile dedup (`#4434`).

### Intel XeSS 3.0.2 Super Resolution & Frame Generation (2×–4×)
- **Full Intel XeSS 3.0.2 support:** Works on **NVIDIA GPUs** as well as Intel/AMD. Includes **XeSS Super Resolution** and **XeSS Frame Generation (2×, 3×, 4×)** with **1-click Install XeSS** in the launcher (Play, Settings, and Runtimes, verified via pinned SHA-256).
- **Recommended Frame Generation:** In testing on NVIDIA GPUs, **XeSS Frame Generation** currently delivers the smoothest frame pacing and cleanest horizontal camera pans compared to DLSS FG and FSR FG.
- **Streamline DLSS-G overhaul:** Upgraded Streamline swap chains to 4 back buffers (`LARP_SL_BUFFERS`, default `4`), proxied direct command queue + DXGI factory, automatic NVIDIA Reflex On when DLSS FG is active, `use_markers_to_optimize = false`, `VALID_UNTIL_PRESENT` tagging, and validated camera/projection constants (`LARP_SLFG_NO_CAMERA=1` toggle) + Alt-Tab and map-screen auto re-arm (`#67`).

### Visual & Stability Fixes
- **RTX 50 white cutscenes / auto-exposure runaway fixed (PR #142 by @nuntax; fixes #39, #40, #54, #90, #115, #146):** Stops `narrow_raw_loads` from shifting leading components on wide `rawBufferLoad` calls, fixing solid-white 21:9 letterboxed cutscenes on Blackwell / 610.x drivers while keeping trailing-component trimming.
- **NVIDIA black objects, tree model swapping & flickering fixed (#109, #31, #63):** Retired 13 hand-written graphics-stage shader replacements that lacked the `#2811` `USER_ZERO` fix and added automatic stale-shader pruning during launcher updates (all 92 compute replacements remain active).
- **Unbounded commit charge during shader/pipeline compilation fixed (#129):** Throttles bulk pipeline compilation workers automatically whenever Windows available commit headroom runs low (plus `LARP_PIPELINE_WORKERS` override).
- **Ray-traced sunlight leaks indoors fixed (#66):** Applied `fast_trace_flags` only to TLAS ray queries instead of BLAS geometry.
- **Prevent display sleep & zombie headless window (#96, #121):** Keeps the display awake during gamepad play (`SetThreadExecutionState`) and exits cleanly if the game window handle is destroyed externally.
- **20-second stall stack dumps & clearer crash diagnostics (#122, #119, os error 1455):** Captures thread stacks at 20 s (before the title's 30 s watchdog kills the process), classifies `0xC0000005` watchdog exits and Windows pagefile OOM (`os error 1455`) accurately, and moves noisy `RT-HOST` messages off stderr (`#42`).

### New Launcher Controls & Polish
- **World & Performance sliders (applied live):** Draw Distance, Crowd Density, and Traffic Density under **Settings → Graphics** to cut CPU load in the city.
- **Allow Tearing toggle (#145):** Turn Off under **Settings → Graphics** (`LARP_NO_TEARING=1`) if you see horizontal tearing on non-VRR or hybrid laptop displays.
- **20 FPS cap option (#144):** Added `20` to FPS Cap choices (Play, Graphics, and F10 menu) for lower-end CPUs pairing a 20 FPS base with 2×/3× Frame Generation.
- **Subrender Workers clamped to 5–8 (#95):** Matches the runtime bitmask cap so selecting higher values never silently falls back to 5.
- **Launcher fixes:** Clear `Experimental` badges (`#79`), `dataDir` path warning (`#60`), fixed failure banner action buttons (`refineFailureNotice`), and merged community PRs `#74` (window restore) and `#82` (runtime download polish).

## 0.4.15 — Fixed v0.4.14 Package (Correct Game Executable)

- **v0.4.14 shipped an old `vodka.exe`:** the v0.4.14 download had the new launcher but a game executable from before v0.4.12. Ultrawide, DualSense triggers and haptics, DLAA / Ultra Quality, the City CPU Pack, the NVIDIA black-objects fix and the `mods` folder did not work, even though the launcher showed their options. This release ships the right `vodka.exe` with everything listed for 0.4.12–0.4.14. Update and everything works as described; no settings change is needed.
- **Release check:** both programs now carry a build ID, and the release script refuses to package an executable from any other build, so this cannot happen again. `vodka.exe` writes its build ID at the top of its log.
- **VI-Ultrawide credits** are back in `licenses\` (left out of the v0.4.14 zip).

## 0.4.14 — City CPU Pack (+7% FPS), DualSense Adaptive Triggers & Haptics, DLAA / Ultra Quality, Simple F9 Overlay

Drop-in update over `v0.4.13` with **zero shader-cache or PSO-cache invalidation**:

- **City CPU Performance Pack (+2.25 fps / +7.4% median in city A/B benchmark on RTX 3070, even larger on CPU-bound setups):**
  - **8-shard fed graphics heap (`#3859`):** eliminates global mutex contention across worker threads and copies upload bytes outside the lock.
  - **Pager refusal spin-loop backoff (`#3746`):** stops streaming threads from burning a full CPU core when VRAM budget saturates in the city.
  - **Intel `CLZERO` load-time binary patching (`#4648`):** replaces Xbox `clzero` zeroing loops with native x86-64 thunks on Intel CPUs instead of trapping via Windows VEH exceptions.
  - **Multi-threaded row-band texture detile (`#3635`):** splits large (>= 16 MiB) texture detiles across up to 4 threads.
  - **Faster decompression, audio & memory:** `libdeflate 1.27` (3x faster zlib), `libopus 1.5.2`, XMA 2-level O(1) VLC + `quant_table()`, and 256 MB arena page retention (`LARP_ARENA_KEEP`, default 256 MB).
  - **Direct GPU alias copies (`LARP_ALIAS_DIRECT`):** copies same-family aliased textures directly on the GPU; opt-in `LARP_ASYNC_COMPUTE=1` for true compute queue.
- **DualSense adaptive triggers, PS5 rumble, light bar & USB haptics (#48, #52, #55):** ported from LarpCity (`#1525`, `#840`, `#1380`, `#1672`) with launcher controls under **Controls** (adaptive triggers, trigger strength, light bar, USB haptics).
- **Native / DLAA and Ultra Quality upscaler modes (PR #46 by @endcerro):**
  - **Native / DLAA (1.0):** renders at full output resolution (DLAA on DLSS, Native AA on FSR). Series X only (hidden and safely clamped to Quality on Series S).
  - **Ultra Quality (0.77):** 1472x832 at 1080p, between Quality and Native, works on both profiles.
- **Simple F9 Performance Overlay:** pressing **F9** now cycles **Off → Simple** (compact 2-row corner HUD: FPS, frame-gen rate, frame time, and 1% low) **→ Full** (graph, lows, GPU, CPU, busiest thread, RAM, VRAM breakdown, pipelines) **→ Off**. `LARP_PERF_OVERLAY=mini` starts in Simple mode.
- **Controller tutorial pop-ups fix:** detects connected Xbox/XInput controllers at startup (matching PlayStation detection) so tutorial pop-ups show controller prompts instead of keyboard keys.
- **Smarter crash banner & launcher guard (#32):** GPU reset (`0x887A0005`) banners only suggest fixes not yet applied in PC Setup (with 1-click **Apply missing fixes** / **Open Graphics Settings** / **Open Logs Folder** buttons), and the launcher refuses to spawn `vodka-launcher.exe` recursively if mistakenly selected instead of `vodka.exe`.

## 0.4.13 — Ultrawide, CPU in the Overlay

- **Ultrawide support (#35):** new **Ultrawide** toggle in the Graphics page. With it on, the game renders at your monitor's own resolution (21:9 such as 3440x1440, 32:9 such as 5120x1440, or any other shape) with the HUD, menus and loading art laid out for it. This is [VI-Ultrawide](https://github.com/outcome/VI-Ultrawide) v0.1.9 by **outcome**, built into `vodka.exe`; thanks to outcome for it. Options (fixed resolution, FOV, HUD size) are in `ultrawide\uw-options.ini`. Off by default.
- **CPU in the performance overlay (F9):** VODKA's CPU use, the whole PC's, and the busiest thread as a share of one core (shown in orange from 90 %, where that thread limits the frame rate).

## 0.4.12 — Black Textures Fix, PC Setup, Mods Folder

- **Fewer black or flashing cars, faces, props and terrain on NVIDIA (#31, #36, #38):** ported LarpCity's fix (PR #2811) for an NVIDIA driver bug that hands some shaders an older draw's data, which got worse over a session and happens on every VRAM size. The shader cache is rebuilt once after updating.
- **New PC Setup page:** checks pagefile, NVIDIA shader cache profile, the GPU used on two-GPU PCs, hardware-accelerated GPU scheduling, driver, game files, controller remappers, overlays, RAM and disk, and the right settings for your VRAM (Series S; texture detail −2 on 6 GB cards). **Apply all recommended** fixes them in one go. Opens once on first start.
- **Import saves from LarpCity:** PC Setup finds LarpCity saves (or a folder you pick) and copies them in, backing up your VODKA saves first.
- **Mods folder:** `.dll` / `.asi` mods in `mods\` beside `vodka.exe` load before the game starts (ported from LarpCity; `.asi` files beside ViceHook are left to it; `LARP_NO_MODS=1` turns it off).
- **MFG-Unlocker menu no longer pops up on first start:** VODKA already configures it; open it with its hotkey when you need it.
- **Clearer crash messages:** `0xE06D7363` crashes now say what failed with a hint, and crashes while preparing shaders get their own advice (click Prepare Shaders again; it continues where it stopped).
- **NVIDIA only:** VODKA is now stated as NVIDIA-only. AMD users: please use LarpCity's AMD build.

## 0.4.11 — Series S at 4K Crash Fix

- **Series S no longer crashes at start with a 4K output (`0x80000003` at `+0x247af2d`):** switching the console profile to Series S after playing on Series X (which saves a 3840x2160 output), or choosing 4K on Series S, crashed the game right away. VODKA now sizes the title's back-buffer memory for 4K on both profiles.

## 0.4.10 — Update Mirror

- **Updates keep working when GitHub is down:** the launcher checks GitHub first and falls back to the mirror at [git.gtahub.st/skuza/vodka](https://git.gtahub.st/skuza/vodka) when GitHub cannot be reached or the download fails. Each download is still checked against the `SHA256SUMS.txt` of the release it came from.

## 0.4.9 — Foliage Vertex Explosion Fix

- **No more vertex explosions on palms, plants and ground cover (#16):** the four hand-written mesh shader replacements added in v0.4.6 (`adc5c689`, `89a62261` foliage, `a6a6702e` ground cover, `b7a81f5b` PBR mesh) are no longer shipped, and `vodka.exe` skips them even if an older copy is still in `shader-replace\` (the launcher update only adds files); the layer's own translated shaders are used for them again. The foliage ones mixed up meshlets in packed groups, so some triangles joined vertices from the wrong meshlet. Thanks to @dliedke for narrowing it down.

- **Clearer crash message (#12, #15):** when VODKA itself stops on an internal error, the launcher now says so and shows where, instead of blaming VRAM, the pagefile or the GPU choice.

## 0.4.8 — Borderless Letterboxing on 16:10 & Ultrawide, Community & Support Links

- **Borderless fullscreen keeps the picture's shape (PR #22 by @SixEyedVixen):** on monitors that are not 16:9 (16:10 such as 2560x1600 or 1920x1200, ultrawide such as 3440x1440), borderless mode no longer stretches the 16:9 picture. The game window is sized to the picture and centred, with black bars over the rest of the monitor; the bars hide when the game is minimized and follow the window to another monitor or after a display or scaling change. 16:9 monitors behave as before. `LARP_BORDERLESS_STRETCH=1` brings back the stretched picture. Not applied under Wine.
- **Launcher:** new **Join Fluxer** (VODKA community server) and **Support VODKA** (Ko-fi) buttons at the bottom of the sidebar, above the version card. They open in your default browser.
- **README:** links to the [VODKA Fluxer server](https://fluxer.gg/KWtkSeP9) and [Ko-fi](https://ko-fi.com/skuza).

## 0.4.7 — AMD RX 9070 XT `amdxc64.dll` Crash Fix, Async Opus/DSP Audio Crackling Cure, O(1) XMA Cursor & Fixed Launcher Crash Log Reader

Drop-in stability & audio hotfix over `v0.4.6` built with **Fat LTO (`x86-64-v3`)** and `vodka-launcher.exe` `0.4.7`:

- **AMD RDNA4 / RX 9070 XT `amdxc64.dll+0x861b9f` Crash Fix (Issue #8, LarpCity `#1723`):**
  - `getDimensions` on descriptor-heap buffers now uses a dedicated non-uniform handle (`size_view_handle` in `lower.rs`), `merge()` keeps uniform and non-uniform heap-handle indices apart (`heap_index_kinds` in `opt.rs`), and `fold_uniform_wave_reads` no longer clears `nonUniformIndex` on handles feeding `getDimensions`. Fixes the repeatable `0xC0000005` (`read 0x8`) crash in `amdxc64.dll` during shader compilation on RX 9070 XT (Adrenalin 25.x / 26.x).
- **Audio Crackling Fix — Async Opus Decode & DSP Reverb + O(1) XMA Reads (Issue #7, LarpCity `#3858` & `#3828`):**
  - **Async Opus & DSP Convolution (`apu.rs`, `dsp.rs`, `LARP_AUDIO_ASYNC`, default on):** Moves Opus packet decoding (`1..=4` `THREAD_PRIORITY_HIGHEST` workers) and 1024-frame FFT convolution reverb (`1..=2` `THREAD_PRIORITY_HIGHEST` workers) off the title's real-time audio mixing thread, preventing audio crackles during frame pacing or streaming spikes.
  - **O(1) Sequential XMA Frame Cursor (`xma.rs`, `audio.rs`):** Adds `PacketCursor` to carry the within-packet frame index across sequential XMA reads instead of rescanning from `first_frame_bit` on every frame (`O(N^2)` → `O(1)`).
- **Fixed Launcher Crash Log Lookup (`launcher/src-tauri/src/process.rs`, Issue #9):**
  - Fixed `read_recent_crash_tail` resolving `data\data\7952987A\crashes.log` instead of `data\7952987A\crashes.log`, so exact `0x80000003` offsets (like `+0x2237178` missing/corrupt `appdata0.rpf`) and faulting DLLs are now diagnosed reliably.

## 0.4.6 — Live Mid-Game KBM/PS5/Xbox Button Prompts, Native PS5/DS4 Controller Support (No SDL3 Needed), Crash Diagnostics & LarpCity Stability/Streaming PRs (0% Shader & PSO Cache Impact)

Drop-in update over `v0.4.5` with **0% DXIL shader-cache and 0% PSO-cache invalidation** (all cached shaders, pipelines, saves, settings, and runtimes stay intact). Built with **Fat LTO (`x86-64-v3`)** and `vodka-launcher.exe` `0.4.6`:

- **Live Mid-Game Auto-Switching Button Prompts (`Prompts = auto` — KBM ↔ PS5 ↔ Xbox, ported from LarpCity `#3135`):**
  - Embeds PC key caps, PlayStation symbols, and stock Xbox icons together into a single live Scaleform icon movie (`larp_live.LiveIcon`) with an `ApplicationDomain.getDefinition` detour, so **every prompt already on screen** (HUD, instructional buttons bar, weapon wheel, map, settings, doors, vehicles, QTEs) switches live on the very next frame based on the last active input device, with stick-drift filtering and a 4-count raw mouse motion threshold so bumping the desk doesn't flip prompts.
- **Native Windows HID PlayStation Controller Support (`gameinput/playstation.rs`):**
  - DualSense, DualSense Edge, DualShock 4, and Sony Wireless Adapter now work out of the box over **USB and Bluetooth** with **zero `SDL3.dll` required** (automatically falls back to native HID whenever SDL3 is not installed or doesn't claim the pad), fixing "No controller input" reports on PS5/PS4 pads.
- **Ported LarpCity Stability & Streaming PRs:**
  - **`#3033` (`fence.rs`, `queue.rs`):** Held queue `Wait`/`Signal` entries now retain a COM reference (`FenceRef`), preventing `0xC0000005` use-after-free crashes when a fence is released while queued.
  - **`#3951` (`dstorage.rs`):** Per-worker `ReOpenFile` handle pool eliminates Windows `FILE_OBJECT` lock serialization across storage workers (~4× faster parallel archive reads during loading and driving).
- **Friendly Crash Diagnostics in VODKA Launcher (`launcher/src-tauri/src/process.rs`):**
  - Automatically reads `data\7952987A\crashes.log` on non-zero exit and displays plain-English causes & fixes for `0xC0000005`, `0x887A0005`/`0x887A0006` (GPU device removed), `0xC0000409` (`WaterTarget`/iGPU/pagefile), `0x80000003` (exact `+0x...` game assertion offsets), and exit `78` (unsupported GPU).
- **Known Issue:**
  - **Glass RT reflections (#5):** Jason's body/clothes are missing in glass ray-traced reflections (only hair/cap/beard silhouette appears); tracked in [#5](https://github.com/skuza-oss/vodka/issues/5).

## 0.4.5 — HDR10 Output, Ray Tracing Off Moved to Advanced & Missing `shader-replace` Pre-Launch Guard (0% Shader & PSO Cache Impact)

Drop-in update over `v0.4.4` with **0% DXIL shader-cache and 0% PSO-cache invalidation** (all cached shaders, pipelines, saves, settings, and runtimes stay intact). Built with **Fat LTO (`x86-64-v3`)** and `vodka-launcher.exe` `0.4.5`:

- **HDR10 Output (`hdr = on` / `LARP_HDR=1`, ported from Darner/bandaid):**
  - Queries Windows HDR display luminance via `IDXGIOutput6` (`XDisplayTryEnableHdrMode`), sets `DXGI_COLOR_SPACE_RGB_FULL_G2084_NONE_P2020` + HDR10 static metadata on 10-bit swap chains, and falls back cleanly to SDR when Windows HDR is off.
  - Handles two-plane HDR10 presentation (Series S HUD plane over HDR10 scene) with sRGB→BT.2020→PQ UI conversion at configurable paper white (`LARP_HDR_PAPER_WHITE`, default 150 nits), PQ-encodes the in-game `F9`/`F10` overlays, and wires `TRANSFER_PQ` into FSR Frame Generation.
  - Selectable via **VODKA Launcher** (**Settings → Graphics → HDR10**), the in-game **F10 → Picture** menu, `settings.ini` (`hdr = on | off`), or `LARP_HDR=1`.
- **Moved Ray Tracing Off to Advanced (`launcher`):**
  - Removed **Ray tracing** from the **Play** screen Quick Settings and moved it to **Settings → Advanced** with a clear warning, since the title relies on hardware RTGI/reflections and turning RT Off causes broken indoor lighting and blown-out bloom.
- **Friendly Missing `shader-replace` Pre-Launch Check (`launcher`):**
  - Validates that the `shader-replace` folder exists beside `vodka.exe` before launching and shows a clear message telling users to extract the full `vodka-win64.zip` archive instead of failing with exit code 1.

## 0.4.4 — Redesigned VODKA Launcher UI (Downhill Revived-Style Shell, Archivo Typography & Interface Scaling) (0% Shader & PSO Cache Impact)

Drop-in launcher update over `v0.4.3` with **0% DXIL shader-cache and 0% PSO-cache invalidation** (all cached shaders, pipelines, saves, settings, and runtimes stay intact; `vodka.exe` runtime is identical to `v0.4.3` Fat LTO `x86-64-v3`):

- **New Downhill Revived-Style Launcher Shell (`launcher/src/shell.css`, `main.ts`):**
  - Clean sidebar rail with the VODKA wordmark and a persistent footer bar holding live status, **Prepare Shaders**, and the **Play / Stop** button.
  - Bundled **Archivo** webfont (`archivo-latin.woff2` / `archivo-italic-latin.woff2`, SIL OFL) and rebuilt layout strictly using the 14 existing theme tokens so every color theme continues to sync seamlessly.
  - Redesigned **Play** screen quick-settings rows, live FPS/stats panel, unified page headers, and cleaner **Settings** tab bar.
- **Interface Size / WebView Zoom (`Appearance → Interface size`):**
  - Added live UI scaling powered by Tauri's `getCurrentWebview().setZoom(...)` (with `core:webview:allow-set-webview-zoom` capability) and updated default window dimensions (`1040×700`, minimum `820×560`, dark `#0c0b0a` background on startup to prevent white flash).

## 0.4.3 — HDR-Safe AMD RCAS/CAS Sharpening (Replacing NIS) + Native Hybrid Rockstar PC Keyboard & Mouse + PC Key-Cap Prompts (0% Shader & PSO Cache Impact)

Drop-in update over `v0.4.2` with **0% DXIL shader-cache and 0% PSO-cache invalidation** (all cached shaders, pipelines, saves, settings, and runtimes stay intact). Built with **Fat LTO (`x86-64-v3`)**, `_Mtx_init_in_situ` verified, `384/384` unit tests passing, and `vodka-launcher.exe` `0.4.3`:

- **HDR-Safe AMD RCAS & CAS Sharpening (`larp-gpu/sharpen.rs`, replaces NVIDIA NIS):**
  - Dropped NVIDIA NIS (`nis/` removed) and added native compute shaders for **AMD FidelityFX RCAS** (default — analytical anti-ringing lobe bounds + single-pixel denoise damping for RT/DLSS) and **AMD FidelityFX CAS** (3×3 contrast-adaptive micro-contrast), selectable live via **VODKA Launcher** (**Settings → Upscaling & Frame Gen**), the in-game **F10 overlay**, `settings.ini` (`upscaler_sharpener = rcas | cas`), or `LARP_SHARPENER`.
  - Both shaders wrap linear pre-tonemap HDR in a hue-preserving perceptual Reinhard transform with a local neighborhood radiance ceiling, eliminating NIS's dark halos, shimmering midtones, and bloom blowups.
  - Default upscaler sharpening is now subtle **`0.2` HDR-safe RCAS** (`Auto (0.2)`), easily adjustable (`0.1`–`1.0`) or disabled (`Off`) live.
- **Native Hybrid Rockstar PC Keyboard & Mouse Support (ported from `CNF-Mouse-Keyboard`, `Night6767/NativeKeyboardandMouse`, `Darner`, and `larpcity/larp`, GPL-3.0-or-later):**
  - **Surgical Native RAGE Action Bridge (`larp-hle/native_actions.rs`):** Scroll-wheel weapon switching (`WheelUp`/`WheelDown` on foot and in Weapon Wheel, leaving Map zoom & Menus untouched), `H` headlights without ducking, `G` quick-throw / detonate explosives, `X` swap camera shoulder while aiming (suppresses jump), `Ctrl` underwater dive, `RMB` car/boat drive-by aim without braking or opening Weapon Wheel, and **0 ms** instant minigame right-stick detection (lockpicking, hotwiring, fishing).
  - **Per-Seat Driving, Boats, Aircraft & Smart Camera Auto-Center (`larp-hle/vehicle.rs`, `mouselook.rs`):** Land vehicles (`W`/`S` gas/brake, `Shift`/`Ctrl` lean, `Space` handbrake, `LMB` fire, `RMB` aim), boats (`Space` stays boat-to-boat jump), Cinematic Camera (`Space` Auto Drive, `LMB`/`RMB` speed), aircraft (`Q`/`E` rudder yaw, `Space` fire), wheelchair detection, and `VehicleAutoCenter = auto` (1.5 s GTA V PC free-look hold, `F8` cycles live).
  - **PC Keyboard Key-Cap & PlayStation Button Prompts (`larp-game/prompts.rs`, `Prompts = auto`):** Replaces on-screen Xbox icons with crisp vector PC key caps dynamically matching `bindings.ini` (switchable to `auto`, `keys`, `xbox`, or `playstation`).
  - **Live `F10 → Controls` Editor & Upgraded Launcher Keybinds Tab (`menu.rs`, `bindings.rs`, `launcher`):** Live in-game rebinding (including `Mouse1`–`Mouse5` and `CapsLock`) with atomic saves, `0xE000` extended scan codes, Settings header/separator hover skip & scroll-edge clipping, controller coexistence without stationary mouse stealing focus, automatic default `bindings.ini` creation, and `Classic` in-game controller scheme reminders.

## 0.4.2 — Borderless Fullscreen Default, Window Modes & Alt-Tab Pipeline Compilation Fix (0% Shader & PSO Cache Impact)

Drop-in update over `v0.4.1` with **0% DXIL shader-cache and 0% PSO-cache invalidation** (all cached shaders, pipelines, saves, settings, and runtimes stay intact). Built with **Fat LTO (`x86-64-v3`)**, `_Mtx_init_in_situ` verified, `274/274` unit tests passing, and `vodka-launcher.exe` `0.4.2`:

- **Window Modes (`Borderless Fullscreen` default + `Windowed`) — ported from `larpcity/larp` (`#116`, `#804`, `#1650`, `#2533`):**
  - Launches into **Borderless Fullscreen** by default with Direct Flip / Independent Flip (MPO), G-SYNC/VRR support, and instant Alt+Tab.
  - Added **Window mode** (`Borderless` | `Windowed`) to the **VODKA Launcher** (**Settings → Graphics**), the in-game **F10 overlay** (live switching, `When::Now`), `settings.ini` (`display_mode`), and `LARP_DISPLAY_MODE` env var, while keeping **Alt+Enter** instant toggling in sync.
  - Added **Per-Monitor DPI v2** borderless placement (`PerMonitorDpiAwareness`) so 125%/150%/200% Windows scaling places borderless windows at exact physical monitor pixels, plus oversized-swapchain / Composed Flip `WM_ACTIVATE` topmost Z-order handling so Alt+Tab never gets trapped behind the game.
- **Fixed Alt-Tab Pipeline Compilation Slowdown on Windows 11 (`larp-hle/runtime.rs`, `larp-gpu/pipeline/make.rs`):**
  - Opted the process out of `PROCESS_POWER_THROTTLING_EXECUTION_SPEED` (Windows 11 EcoQoS / background CPU throttling) in addition to `PROCESS_POWER_THROTTLING_IGNORE_TIMER_RESOLUTION`.
  - Opted `larp-pipelines-*` compile workers out of `THREAD_POWER_THROTTLING_EXECUTION_SPEED` and kept them at `THREAD_PRIORITY_NORMAL` during bulk startup/loading pipeline compilation (`HOLD` / `AT_PHASES`), automatically dropping back to `THREAD_PRIORITY_BELOW_NORMAL` once gameplay begins so Alt-Tabbing to a browser no longer starves pipeline builds.

## 0.4.1 — Fixed Warm-Start & Startup Blocky Shadows + DLSS Ray Reconstruction Car-Window & Denoiser Fixes (0% Shader Cache Impact)

Drop-in update over `v0.4.0` with **0% DXIL shader-cache invalidation** (all 25,689 translated shaders stay cached; static-sampler PSO blobs re-save once on first launch via NVIDIA's driver cache). Built with **Fat LTO (`x86-64-v3`)**, `_Mtx_init_in_situ` verified, `211/211` `larp-gpu` + `larp-game` unit tests passing, and `vodka-launcher.exe` `0.4.1`:

- **Warm-Start Blocky Shadows & Scrambled Static Samplers Fix (ported `larpcity/larp` `#1858` + `#3431`):**
  - Added [samplers.rs](crates/larp-gpu/src/pipeline/samplers.rs) priming all **27** static samplers in a fixed deterministic order right after `D3D12CreateDevice` on Windows NVIDIA and hashing their hardware table places into PSO blob names — permanently fixing warm-start blocky shadows and sampler mismatches across launches.
- **First-30s Blocky / Missing Shadows Fix (`pipeline/host.rs`):**
  - Kept depth-only shadow-map / static shadow-cache passes (`NumRenderTargets == 0`) synchronous while leaving depth-tested color world geometry (`NumRenderTargets > 0`) asynchronous, preventing dropped shadow casters during initial shadow-cache population.
- **DLSS Ray Reconstruction Car-Window Red Artifact & Shadow Grain Fix (`run.rs`, `larp-game`, `dlss.rs`, `rr.rs`, `rr/convert.rs`):**
  - Stopped automatically disabling the title's shadow and reflection spatial denoisers under `ray_reconstruction = on` (eliminating red/salmon car-window reflection blotches, stationary shadow grain, and `-16%` to `-34%` reflective-scene GPU regressions; `LARP_TITLE_DENOISERS=0` / `=reflections` kept as opt-in switches).
  - Wired `DLSS.Input.Bias.Current.Color.Mask` into DLSS Ray Reconstruction (preferring the title's reactive transparency mask with a computed `R8_UNORM` bright-specular reactive fallback).

## 0.4.0 — Open-World Performance Sprint (+19.7% City FPS vs LarpCity v1.2.6-rc.2), DLSS Ray Reconstruction, Lock-Free Recording & Water Foam Fix

Major performance, visual quality, and correctness release built with **Fat LTO (`x86-64-v3`)** and `_Mtx_init_in_situ` verified:

> **Note:** Because `v0.4.0` includes the `#3145` DXIL optimizer and water-foam shader fixes, shaders will re-translate once on first launch (or ahead of time via `vodka.exe prepare-shaders`). Your saves, settings, and runtimes are untouched.

- **Open-World CPU & GPU Performance Sprint (`larp-gpu`, `larp-formats`, `larp-hle`, `apps/larp`):**
  - **Lock-Free Recording & Sharded Hot Maps (`subrender.rs`, `draw.rs`, `list.rs`, `passes.rs`, `texevents.rs`):** Sharded hot lookup maps, cached `DispatchMesh` List7 recording paths, and eliminated recording-thread mutex contention — cutting dense open-world City CPU frame prep by **38.1%** (`3.9 ms` vs `6.3 ms` on `LarpCity v1.2.6-rc.2`).
  - **GPU Queue Overlap & Coalesced Uploads (`host.rs`, `heapfeed.rs`, `fence.rs`, `mips.rs`):** Coalesced graphics uploads, early copy-fence dispatch, deferred detiling, `mimalloc` global allocator, **AVX2 BCPack** texture decompression, and 2-worker XMA audio decoding (`#2458`).
  - **DXIL Shader Optimizer (`larpcity/larp` `#3145`, `#3096`, `#3121`, `#1965`):** Multi-pass bitcode optimizer (`opt.rs`) + updated hand-written compute shader replacements (`111` signed `.dxil` total, including `b1317a69b11072be`).
- **DLSS Ray Reconstruction & RTX 20/30 INT8 Acceleration (`larp-gpu`, `vodka-launcher.exe` `0.4.0`):**
  - Ported **DLSS Ray Reconstruction** (`PR #930`, `rr.rs` + G-buffer conversion) and RTX 20/30 **INT8 DLSS-G acceleration (`dlssg_sm86`)** with full launcher & `scripts/get-runtimes.ps1` support.
- **Expanding Water Foam Bug Fix & Upstream Water/SSR Fixes (`larp-shader`):**
  - **Water Foam Simulation Fix (`bitcode.rs`, `lower.rs`):** Guarded `v_mul_legacy_f32` (`0.0 * ±Inf` / `0.0 * NaN` always returns `0.0`), expanded `strict_fp_insts()` across the full backward dataflow cone of `dx.op.isSpecialFloat.*` / `ORD` / `UNO` and non-finite producers/consumers (`ShallowWaterSim:CS_SweepX/Y/Sweep`, `PS_FoamIntensity`, `PS_InteractionFoam`), and preserved the `< 1.0` clamp in `fract()` under `fast_fp` (`ShallowWaterSim:CS_AdvectionStep`) — fixing the expanding white foam band covering open water.
  - **Upstream Water/SSR Fixes:** Ported `larpcity/larp` `#3251` (`rcp_quantized`/`rcp_rounded`, fixing 4×4 water/glass SSR squares on NVIDIA) and `#3531` (`CS_CullWaterPatchesUsingCalmingInfo` + plane-shot idle LDS read fault). All `148/148` `larp-shader` unit tests pass.

### Benchmark Summary (`v0.4.0` vs `LarpCity v1.2.6-rc.2` — Back-to-Back Warm Runs)
Measured on **RTX 3070 8 GB + Ryzen 5 7600**, Xbox Series S preset, **1920×1080 DLSS Quality (Preset K)**, **Hardware Ray Tracing ON**, **Native / Frame Generation OFF**, 8 workers, `-NoCardTimes`:

| Benchmark | **VODKA v0.4.0** | LarpCity `v1.2.6-rc.2` (`06c7b857`) | Gain |
| --- | ---: | ---: | ---: |
| **City — Median (120 s open world)** | **`30.4 fps`** (`33.0 ms`) | `25.4 fps` (`39.4 ms`) | **+19.7%** (`+5.0 fps` / `-6.4 ms`) |
| **City — Matched Draws (`8.4k–9.1k`)** | **`29.8 fps`** | `26.0 fps` | **+14.6%** (`+3.8 fps`) |
| **City — 1% Low (p99 frametime)** | **`23.4 fps`** (`42.8 ms`) | `20.4 fps` (`49.1 ms`) | **+14.7%** (`+3.0 fps`) |
| **City — CPU Frame Prep** | **`3.9 ms`** | `6.3 ms` | **-38.1%** (`-2.4 ms`) |
| **Prologue — Median (best of 2 `rc.2`)** | **`47.0 fps`** | `43.2 fps` | **+8.8%** (`+3.8 fps`) |
| **Prologue — 1% Low (p99 frametime)** | **`36.2 fps`** | `33.0 fps` | **+9.7%** (`+3.2 fps`) |
| **Prologue — Peak VRAM** | **`6,122 MB`** | `6,414 MB` | **-292 MB** |

## 0.3.2 — Phone/Map/Shirt Streaming Fix, DLSS MIP Bias, Boxon CPU/Bandwidth Turbo, First-Person View & DualSense Touchpad (0% Shader & PSO Cache Impact)

Drop-in update over `v0.3.1` with **0% shader-cache and 0% PSO-cache invalidation** (keeps your entire warm shader/PSO cache, saves, settings, and runtimes). Built with **Fat LTO (`x86-64-v3`)**, `_Mtx_init_in_situ` verified, and **234+ unit tests passing**:

- **Phone/Map Stall & Stuck Low-Res Shirt/Textures Fix (`larpcity/larp` `#2411`, fixes `#2026` & `#2062`):**
  - Preserves the native `3977 MB` total streaming pool on 8 GB GPUs while still scaling category targets (`2416 MB`), reserves large-block costs before allocation, and allows existing small-page slots to be reused at the budget limit — fixing black/delayed in-game phone & map screens and character clothing/world textures getting stuck blurry.
- **Automatic DLSS/FSR Texture Sharpness (`larpcity/larp` `#2018`, `LARP_MIP_BIAS`):**
  - Applies NVIDIA's official `log2(render_w / display_w) - 1.0` sampler LOD bias (`auto`, `auto-soft`, or explicit float; `LARP_MIP_BIAS=0` to disable) while DLSS/FSR is active so textures stay crisp under DLSS Quality.
- **Black Phone Photos & Heap Leak Fixes (`larpcity/larp` `#2259`, `#1836`, `#1903`):**
  - Brackets `copy_into_block` readbacks with `COPY_SOURCE` Enhanced Barriers (fixing black in-game phone camera photos on AMD), evicts per-heap caches when descriptor heaps are destroyed (`#1836`), and computes F9 1%/0.1% frame-time lows consistently in O(N) (`#1903`).
- **City CPU, Write-Watch & Copy-Queue Turbo (`Androtim/MiniXS` `#482` / `CaullenOmdahl/Boxon` + `larpcity/larp` `#1066`, `#1073`, `#1161`, `#1566`, `#1602`, `#1926`, `#2158`, `#2159`, `#2167`):**
  - 64-way address-striped `watch.rs` (`JOURNALS[64]`, `WRITE_WATCH_LOCKS[64]`, two-level lock-free `PUBLISHED` bitmap, off-lock VEH block opening) + single-pass mapped-view alias lookup (`#1926`).
  - 4 KiB sub-page dirty tracking (`LARP_DIRTY_4K`) + 2 MiB `cold_skip` (`LARP_COLD_SKIP`) cutting shadow upload bandwidth, plus hybrid 1.5 ms frame-pacing spin tail (`frame.rs`) and dynamic `avrt.dll` MMCSS `"Games"` worker boost (zero static import).
  - Early copy-fence signaling during prep (`#1161`), preordered disjoint copy streaming (`#1066`/`#1073`), coalesced `heapfeed` copy regions (`#1602`), seqlock `finals` bounds (`#1566`), sorted-cursor RT instance scan (`#2167`), and retained allocator/query capacities (`#2158`/`#2159`).
  - **Measured gains (even before Fat LTO):** Prologue 1% low jumped to **`36.70 fps`** (new all-time record, **+11.30 FPS vs v0.2.2**), `3000–4500` draws broke **`40.70 fps`**, `cpu_med` hit **`2.90 ms`**, and City `7000+` draws 1% low jumped to **`27.60 fps`** (with `LARP_CARD_TIMES=1`).
- **HLE Stability & QOL Pack (`larpcity/larp` `#86`, `#2151`, `#2215`, `#2217`, `#2287`, `#2392`, `#2485`, `#2514`):**
  - **First-Person View Toggle (`#86`):** Toggle first-person camera via **`F7`**, the **`F10` menu**, or `LARP_FIRST_PERSON=1` (diagnostic capture moved to `F6`).
  - **DualSense / DualShock 4 Touchpad (`#2485`):** Touchpad click now maps cleanly to `VIEW` (camera/interaction).
  - **Keep Compiled Pipelines on Exit/Restart (`#2514`)**, zero-alloc keyboard polling (`#2151`), `ID3D12Fence::SetEventOnCompletion(NULL)` blocking (`#2215`), `XTaskQueueTerminate` & `XAsyncGetStatus` race fixes (`#2217`/`#2287`), and `xmem` placeholder joins (`#2392`).

## 0.3.1 — Black Close-Up Terrain & Streamed Texture Fixes (0% Shader Cache Impact)

Fixes black ground/terrain textures appearing up close (and intermittent black placed-texture slots) with **zero shader-cache invalidation**:

- **First-Filled Mip Level View Clamping (`LARP_FILLED_LEVELS`, default ON; `=0` to disable) — ported from `DropItLikeItsHot` (`RicerBoy/DropItLikeItsHot`) / `larpcity/larp` `#764`:**
  - When a placed texture's finer mip levels (`mip 0`/`mip 1`) have unmapped pages that would otherwise sample as zeros (rendering normal from afar on coarse mips, then black up close), views now clamp to the first mip level whose bytes are all present (`shown_from`) and re-check every 8 frames (`filled_watch`) to automatically upgrade the slot once finer mips arrive.
- **Placed Descriptor Remake & Pending Heap Queue Fix — ported from `larpcity/larp` `#939` + `Androtim/MiniXS` `#469` / `#471`:**
  - Fixes a `normalize_placed_desc()` interaction where re-placing a texture of the same shape at the same address reused the prior normalized descriptor key, causing `mirror` / `texture_drain` to skip rebuilding the D3D12 SRV before `unmake_shown` nulled the old texture's slot (black squares/ground patches).
  - `placed_record()` and `texture_drain()` now force `descriptor::remake()`, and `remake()` shares `with_host_or_pending()` so slots written before a shader-visible heap materializes are queued in `heap.pending` instead of silently dropped.
- **DirectStorage Unrun Mip-Read Cleanup — ported from `larpcity/larp` `#2231`:**
  - Calls `larp_gpu::mips::landed(into, false)` whenever unrun mip reads are dropped in `close_lane` or early-return `queue`, preventing leaked transient mip buffers and stuck `reads_pending` state.

## 0.3.0 — Major FPS & 1% Low Overhaul, Audio Crackling Cure, RAM/VRAM Leak Fixes, Fat LTO + PGO & Themed Overlays

Massive performance, stability, audio, memory, and UX release built with **Fat LTO + real Prologue/City Profile-Guided Optimization (`x86-64-v3`)**, integrating verified fixes from upstream `larpcity/larp` (GPL-3.0-or-later) and **GIMZZY v3.0.0** (GPL-3.0-or-later):

- **Audio Crackling Cure (`larp-hle` — ported from GIMZZY v3.0.0):**
  - Elevated the XMA decoder thread to `THREAD_PRIORITY_TIME_CRITICAL` with Windows MMCSS `"Pro Audio"` registration (`critical=true mmcss=true`) and preserved Windows wake priority boosts (`LARP_PRIORITY_BOOST=keep`).
  - Enabled x86_64 MXCSR Flush-to-Zero + Denormals-Are-Zero (`0x8040`, default ON; `LARP_DENORMALS=keep` to opt out) on all title and audio threads to eliminate denormal CPU spikes.
  - Added a 60 ms decoded-ahead XMA lead buffer, pooled `(VecDeque<i16>, Vec<i16>, Vec<u8>)` audio scratch wired to VODKA's `xma::read_frame_into()`, non-blocking `try_lock()` instant refill in `advance_read()` (with ring wrap fix), 50 ms `dry_since` underrun hold + `refill` resume, and pooled `OpusDecoder` instances in `apu.rs`.
- **RAM & VRAM Leak Fixes + Hitch Elimination (`larp-gpu`, `larp-hle` — GIMZZY v3.0.0 + upstream `#1017`, `#1403`, `#1549`, `#1585`, `#1717`):**
  - Added NVIDIA DXCache working-set trimmer (`drivercache.rs`, `LARP_DRIVER_CACHE_TRIM`, default ON) using `VirtualUnlock` — reclaimed up to **2,992 MB (~3.0 GB)** of system RAM working set in live open-world runs.
  - Added non-blocking `sweepfree` retirement (`LARP_SWEEP`, `LARP_BURY_LAG=64`) eliminating multi-second GPU settle hitches, and `cardwait` (`LARP_CARD_WAIT`) with 1 s wait slices and device-removal watchdog.
  - Gated diagnostic `PLACED_RAW`/`PLACED_TWINS` tables behind `#[cfg(feature = "diagnostics")]`, normalized placed descriptors with an unconditional 1M ownerless cap, and added a lock-free epoch-validated per-frame placed-view shape ring (`LARP_VIEW_SHAPES`).
  - Ported size-segregated texture heaps (`#1017`, preserving VODKA's 32 MiB compact mode), 16 MiB GPU-owned copy slabs (`#1717` `ownedslab.rs`), 4-arena idle staging cap (`#1403`), DirectStorage RAM-capped workers & exact 48-byte store keys (`#1549` + GIMZZY `dstorage/store.rs`), and BCPack/XMA/Opus/DSP scratch reductions (`#1585`).
  - Peak Prologue VRAM dropped by **>1.0 GB** (`7428 MB` → **`6415 MB`**); City open-world peak VRAM sits at **`5867 MB`** on RTX 3070 8 GB with Hardware RT ON.
- **CPU, GPU, DXR & Compute RT Performance (`larp-gpu`, `larp-formats`, `shaders/replace`):**
  - Optimized **81 compute-only RT & shadow HLSL replacements** (removed release `u252` counter atomics in all 6 `RaytraceVBuffer` shaders — dropping the #1 RT shader `6d7fe7745ab9c6d8` from `1.442 ms peak / 0.425 ms avg` to `< 0.10 ms`; added 253 `RAY_FLAG_SKIP_PROCEDURAL_PRIMITIVES` flags across 48 `RayQuery` shaders; kept all vertex/mesh/pixel `SV_Position` untouched). All 110 `.dxil` validated with Windows SDK `dxil.dll`.
  - Ported `#1444` 2 MiB VRAM `LiveSlab` + `RwLock` fast path + `INSTANCES` `Load4` + scoped UAV barriers, plus `LARP_RT_FAST_TRACE` (`PREFER_FAST_TRACE` for TLAS & static BLAS).
  - Ported scoped Enhanced `D3D12_BUFFER_BARRIER`s, `#1477` 64→1 group-aggregated clamp atomics, `#1437`/`#1447`/`#1459`/`#1526`/`#1713`/`#1716` (CLOCK-pinned RTV/DSV cache, seqlock `regions.rs`, `OnceLock` plans, macro-tile LUT detile/tile), `#1712` pre-decoded `[u64; 4]` records & lock-free `mirror_sampler_fast`, `#1432` chunk-stealing `WideBatch`, `#1400` `IN_AIR` fast path, `#1700` single-pass store classifier, `#1640` non-blocking quad-mask base-PSO fallback, and `#1684`/`#1719` sharded parallel PSO blob writers + 256-bucket `DiskIndex` (**world entry dropped from `52.4 s` → `42.4 s`**).
  - Ported GIMZZY `sendprep` (`LARP_SEND_AS_PREPARED`, splitting heavy submissions into up to 3 dependency-closed groups for up to **1.29 ms/frame** of CPU/GPU overlap and **+4–7 FPS 1% low**), `placeline` (`LARP_PLACE_MOVE`, promoting hot spilled read-only shadows back into VRAM up to 64 MiB/frame), and `cullfirst` (`LARP_CULL_FIRST`, preventing depth-pyramid/culling PSO skips).
- **Shader Translator & Correctness Fixes (`larp-shader`, `larp-gpu`, `larp-hle`):**
  - Ported GIMZZY `meshexact`/`meshcounts` (`LARP_MESH_EXACT`, exact `setMeshOutputCounts`), `interphigh` (`LARP_INTERP_HIGH_HALF`, fixing `v_interp_p2_f16` high half/clamp/omod), and `f16native` (`LARP_F16_NATIVE`), plus upstream `#1092`, `#1140`, `#1769`/`#1874`, `#1860`, `#1837` (signed overflow SCC), and `#1465` (barrier widening guard).
  - Ported `#1418` purple-outline NaN/visibility guards (`7c649c422f6208e4`, `b96880482a17f632`, `c4183d3cbee28e8e`) and 9 upstream stability/correctness fixes (`#1436` thick 3D mip layout, `#1127` APU checked bounds, `#1864` null staged SRVs, `#1755` `stage::changed`, `#1735` slot recycle race, `#1820` typed buffer validation, `#1818` neutral gray waiting texture fallback, `#1774` readback seqlock race, `#1679` zero-alloc replacement hash lookup).
- **Themed In-Game Overlays & Launcher UX (`vodka-launcher.exe` `0.3.0`):**
  - Synchronized all 3 in-game overlays (`F9` performance HUD, `F10` menu, Compiling Pipelines banner) to the launcher's active palette via `LARP_OVERLAY_THEME` (default Ember dark + orange).
  - Moved Palette Studio into **Settings → Game & Paths**, added an interactive **Settings → Keybinds** tab backed by `bindings.ini` (`bindings.rs`), and added a Lazy Pipelines visual-stutter warning.
- **Fat LTO + Profile-Guided Optimization (`vodka.exe`, `x86-64-v3`):**
  - Built with `lto = "fat"`, `codegen-units = 1`, and a merged `9.71 MB` LLVM PGO profile (`31,246` functions, `539B` counter hits) trained across both Prologue and dense 7000+ draw City — delivering an extra **+4.10 FPS median / +4.50 FPS on `500–2000` draws / −0.50 ms CPU prep** on top of Round 3.5 thin-LTO, with `_Mtx_init_in_situ` verified for full VC++ Redistributable compatibility.

### Benchmark Summary (`v0.3.0` — RTX 3070 8 GB + Ryzen 5 7600, 1080p Series S, DLSS Quality, Hardware RT ON, Native / No FG)

- **Apples-to-Apples Same-Path `v0.2.2` → `v0.3.0` (`LARP_CARD_TIMES=1`, `-Fast`):**
  - Overall Median: `38.70` → **`50.00 fps` (`20.00 ms`, +29.2% / +11.30 FPS)**
  - Overall Mean: `39.67` → **`47.14 fps` (+7.47 FPS)** · 1% Low: `25.40` → **`33.40 fps` (+31.5% / +8.00 FPS)**
  - CPU Prep Median: `6.20 ms` → **`3.00 ms` (>2× faster)** · `500–2000` draws: `49.50` → **`55.70 fps`** · `3000–4500` draws: `30.20` → **`37.60 fps`**
- **Full 120 s Prologue (`-NoCardTimes`):** `49.70 fps` median, **`47.11 fps` mean**, `55.20 fps` (`500–2000`), `38.60 fps` (`3000–4500`), `36.90 fps` (`4500–7000`), **`42.4 s` world entry (−10.0 s vs v0.2.2)**, **`6415 MB` peak VRAM (−1,013 MB vs v0.2.2)**.
- **Full 120 s City (`-NoCardTimes`, 7000+ draws):** **`33.00 fps` median**, **`32.96 fps` mean**, `37.70 fps` (`3000–4500`), `33.10 fps` (`4500–7000`), `32.00 fps` (`7000+`), **`48.4 s` world entry**, **`5867 MB` peak VRAM**.

## 0.2.2 — NVIDIA Shadow, Water & Reflection Fixes + GPU/CPU Perf Pack

Ported battle-tested shadow, graphics, ray-tracing, and CPU/GPU performance fixes from Community Enhanced larp (`gamingwithhomie/larp`, GPL-3.0-or-later):

- **Tiled Sun, Hair & Local-Light Shadow Fixes (`#432`, `#1249`, `1903165`, `b7a19c6`, `eae4837`, `11db1ac`, `4e4e005`):**
  - Fixed 16×16 blocky/staircase local-light shadows (`CS_ShadowRenderTiledMiscCB`) and dark square sun/hair shadows on 32-lane NVIDIA GPUs (`9` `CS_ShadowRenderTiled*` programs now translate in exact wave-exchanged form with `LOOPS_OPEN` + Darner's `CS_TransmissionVolumetrics_Tiled` stall guard).
  - Fixed `R32_UINT` shadow classifier UAV typing, cascade tile-list scalar `UINT` SRV reads (`191ecaed66eea3b1.compute.hlsl`), and heap-picked buffer atomics on typed `R32_UINT`/`R32_SINT` views.
- **Water Mosaic, Car/Window Reflections & Shader Correctness (`#1090`, `#1293`, `#1347`, `#1691`):**
  - Added hand-written `1aa247ed3653b616.compute.hlsl` (`CS_TransmissionVolumetrics_GenerateTiles`) fixing the dark water tile mosaic near lights on NVIDIA (110 replacement shaders total).
  - Fixed approximate wave32 reflection/probe/shadow passes (`CS_GenerateShadowMasks*`, `CS_DeferredFallback_*`, `CS_Gather_Reference`, `CS_ResolveVBuffer_Voxels`, `CS_IrradianceCache_Shade*`, `CS_TV_Tiled*`) for cleaner vehicle paint and glass reflections.
  - Emitted `textureLoad.i32` for integer `image_load` views and widened/non-uniformed scalar descriptors joined across per-lane skips.
- **Ray-Tracing Stability & Performance (`7e0a7f0`, `d6fd4bf`, `#1690`):**
  - Added `RAY_FLAG_SKIP_PROCEDURAL_PRIMITIVES` to translated `RayQuery` calls for faster hardware triangle traversal.
  - Stripped `ALLOW_COMPACTION` on in-place BLAS updates to prevent NVIDIA `Xid 109` / 10 s `CardWait` hangs.
  - Guarded heap-indexed RT light records with `SHIFT_STRUCTURE` (`shows_structure`) to prevent RDNA 2 world-entry crashes.
- **GPU/CPU Hot-Path Optimizations (`#1587`, `#1576`, `#1683`, `#1223`, `#1642`):**
  - Zero-allocation write-watch clean-guard scan, binary-searched ahead runs, and single-block VEH fast path (`watch.rs`).
  - Stamped prefix cursor in `slotfree.rs` eliminating $O(N^2)$ deferred-free rescans.
  - In-place resting-block settlement in `pager.rs`, lock-free `peek_host_pipeline()` for read-only draw probes, and symmetric dual-CCD L3 domain pinning in `placement.rs`.

## 0.2.1 — Zero-Stutter Async PSO Compilation, Auto `nvprofile` & Series S TAAU Fallback

- **Async Geometry / Shadow / Depth-Only / Quad-Mask PSO Compilation** *(ported from OceanDrive by SpaYco)*: Non-lasting depth-tested world geometry, depth-only/shadow, and quad-mask geometry pipelines now compile asynchronously on background workers instead of stalling the render thread, eliminating almost all mid-gameplay shader-compilation stutters while keeping compute, bake, fullscreen lighting, post-processing, and UI passes synchronous. Set `LARP_WAIT_PIPELINES=1` to force synchronous compilation for deterministic benchmarks.
- **Slow PSO Stall Telemetry:** Any remaining synchronous `wait_for` pipeline stall `>= 50 ms` now logs its duration, kind (`compute`, `bake`, `graphics_depth`, `graphics_no_depth`), render-target count, and whether it compiled inline.
- **Automatic NVIDIA Shader-Heap Profile (`nvprofile`) on Play:** On NVIDIA GPUs, `vodka-launcher.exe` now silently ensures the driver shader-heap profile is registered for `vodka.exe` before launching (prompting UAC once only if administrator permission is needed, and continuing cleanly if declined).
- **Series S Native TAAU Fallback:** Hooks `frame_upscaler_pick_mode` even when DLSS/FSR is off or unavailable so Series S cleanly falls back from `FFX_FSR4` to the title's native TAAU instead of stalling or failing on unsupported Xbox FSR4 shaders.

## 0.2.0 — Auto-Updater & `vodka.exe` Rename

- **GitHub Releases Auto-Updater:** `vodka-launcher.exe` now checks `skuza-oss/vodka` GitHub Releases automatically on startup (plus a manual **Check updates** button in the sidebar footer). When a newer release is available, clicking **Update & Restart** downloads `vodka-win64.zip`, verifies its SHA-256 digest against `SHA256SUMS.txt`, updates `vodka.exe`, `shader-replace/`, `scripts/`, and self-replaces `vodka-launcher.exe` atomically while preserving saves (`data/`), `settings.ini`, shader caches, and installed runtimes.
- **Renamed Core Executable to `vodka.exe`:** Renamed the core runner binary from `larp.exe` to `vodka.exe` across Cargo packaging, release builds, and the launcher UI. Existing `launcher-config.json` files pointing to `larp.exe` automatically migrate to `vodka.exe` on load.

## 0.1.1 — Heat Haze Toggle, App Icon & MSVC Compatibility Fix

- **Heat Haze Toggle (`heat_haze` / `LARP_HEAT_HAZE=0`):** Added an experimental **Heat Haze** toggle in **VODKA → Settings → Graphics → Post-Processing & Screen Effects**, `settings.ini`, and the in-game `F10` menu. Patches the 4 `PS_EarlyComposite_HeatHaze_*` pixel shaders and 2 `CS_*ApplyDiffusionInScattering_HeatHaze` compute shaders to take their built-in zero-heat-haze paths — skipping heat shimmer distortion, motion-vector perturbation, and 6–8 spherical noise texture samples per pixel while keeping sky and atmospheric in-scattering intact.
- **Fixed `0xc0000005` in `MSVCP140.dll!_Mtx_lock` on older VC++ Redistributables:** Compiled `D3D12MemAlloc.cpp` with `_DISABLE_CONSTEXPR_MUTEX_CONSTRUCTOR` so `larp.exe` initializes `std::mutex` safely on every Visual C++ 2015–2022 Redistributable version (`< 14.40` and `>= 14.40`).
- **VODKA `V` App Icon:** Replaced the launcher executable icon with a multi-resolution (`16×16`–`256×256`) Ember dark + orange `V` icon.

## 0.1.0 — VODKA (by skuza)

First standalone Windows x64 release of **VODKA**. It includes an x86-64-v3 core binary (`larp.exe`), the custom-titlebar **VODKA** Tauri v2 desktop launcher (`vodka-launcher.exe`) with the default dark + ember-orange theme, 109 compiled replacement shaders, a SHA-256 manifest, and a verified runtime downloader (`scripts/get-runtimes.ps1`).

| Sprint | Changes |
| --- | --- |
| 1 | Removed recurring draw, barrier, and range allocations, reduced lock and COM traffic, and added 1080p output and DLSS controls. |
| 2 | Coalesced copy-queue drains, reduced descriptor allocation overhead, cached root signatures, and added integer-range DXIL optimizations. |
| 3 | Hoisted redundant descriptor operations, vectorized raw buffer loads, simplified sampler and lane operations, and added depth-of-field and foliage replacements. |
| 4 | Bypassed a redundant geometry-shader path, deferred state replay, and improved depth-twin and barrier handling. Added fast-math and native DXIL operations where applicable. |
| 5 | Coalesced command lists and batched ray-tracing BVH barriers. Widened more raw loads and added native SM 6.6 replacements for classification, terrain, and deferred lighting. |
| 6 | Coalesced maintenance lists, reused ray-tracing work, and made NIS sharpening zero-copy. Added native floating-point class tests, fold optimizations, and post-processing and foliage replacements. |
| 7 | Extended copy-back coalescing and read-only depth-twin synchronization. Removed redundant bitcasts, widened more loads, and added native SM 6.6 replacements for mesh and global illumination shaders. |
| 8 | Coalesced trailing copy-back and comparison work, tightened depth-twin subresource synchronization, and trimmed a 128 MiB spare DEFAULT heap. Added guarded select elimination and further Wave32 replacements for material masks, pedestrian meshes, cloud, and hair shaders. |
| Release Polish | Fixed `DepthFunc = EQUAL` Z-fighting black spots on character skin/clothing below the neck by keeping RDNA2 unfused `v_mad_*` / `v_mac_*` as separate `fmul + fadd` (disabling `FMad` contraction and LLVM `fast` `UnsafeAlgebra` flags in `larp-shader`, and using exact `precise` unfused `SV_Position` math in `ped_mesh_common.hlsli`). Restored `precise` qualifiers on the 83 stock RT/compute replacement shaders. Added `larp prepare-shaders` for offline disk cache prewarming with live progress output. Built the player-first minimal monochrome Tauri v2 launcher with instant auto-save, clean underline settings tabs, contextual option dimming, quick graphics controls on Play, built-in **Universal MFG-Unlocker v1.7.3** (`dashdogy/MFG-Unlocker`) for native RTX 20/30/40 Streamline DLSS Frame Generation + Reflex, live palette studio, and verified runtime manager. Fixed `LARP_CAPTURE` (`note_gpu_work`) so full-res 1080p PNG captures work reliably. |
| Community Fixes | Ported 16 verified stability, accuracy, VRAM, and performance fixes from [gamingwithhomie/larp](https://github.com/gamingwithhomie/larp): save-slot recovery & identity checks (`d522834`, `4a13f4b`), unfilled indirect draw/mesh record guards (`037e2b7`), rebound descriptor stride-table lifetime retention (`a3eef66`), GPU-owned buffer copy synchronization (`c2821e4`), disjoint GPU write-range readback preservation (`eb7ea1f`), byte-exact BC7 dictionary index decoding (`7aecddd`), `Wait32BitValueX` guest mask enforcement (`7f6b7a3`), Chapter 1 boat/binoculars view-finish hang fix (`cf2ef8f`), per-submission buffer upload deduplication (`a7b8618`), auto-lowered stream budget on `<10 GiB` GPUs (`a086408`), earlier unused mip & idle upload arena reclamation (`e159429`), 64 MiB shadow snapshot pool cap with lock-free drops (`ed3d31d`), `RwLock` on RT structure map + cached `empty_gpu`/`counts_gpu` addresses (`da4376e`), hoisted 3×4 transform loads in the RT `TRIANGLES` compute shader (`8a84753`), and idle `query::drawn` fast-path + diagnostics-gated `halves` atomics (`de3ab30`). |

| Post-Processing | Ported experimental post-processing screen-effect toggles from Darner `v2026.12.04.01` / VIda / ZiZc3 VI-Patch & `gamingwithhomie/larp` PR #591: **Depth of Field** (`depth_of_field`), **Vignette** (`vignette`), **Aim & Speed Vignette** (`aim_vignette`, build 1.0.2.1), and **Dark Screen Edges** (`dark_edges`), with per-program shader cache keying (so only the ~10–13 modified shaders re-translate when toggled off), composite shader-replacement bypass when stripped, in-game `F10` menu entries, and dedicated **Post-Processing & Screen Effects** toggles in **VODKA → Settings → Graphics**. |

D3D12 submissions fell from **152.5 to 78 command lists per frame**. Level 1–5 DXIL compiler optimizations removed **more than 28,000 static DXIL instructions** from the benchmark shader corpus.

### Benchmark Summary (Prologue Cutscene — RTX 3070 8 GB, 1080p, Series S, DLSS Quality, Hardware RT ON, Native / No FG, 8 workers, Warm Cache)

- **Original `cnf` v2 (`ce75e9b`):** `40.20 fps` median (`25.60 ms`), `36.34 fps` mean, `60.5 s` load, `7511 MB` peak VRAM.
- **VODKA Final (`x86-64-v3`):** **`49.70 fps` median (`20.10 ms`, +23.6%)**, **`45.59 fps` mean (+25.5%)**, **`52.4 s` load (-13.4%)**, **`7428 MB` peak VRAM (-83 MB)**.
  - `500–2000` draws: `43.80` → **`52.50 fps`** (+19.9%)
  - `2000–3000` draws: `32.70` → **`47.90 fps`** (+46.5%)
  - `3000–4500` draws: `27.60` → **`35.90 fps`** (+30.1%)
  - `4500–7000` draws: `31.50` → **`35.90 fps`** (+14.0%)

The project is GPL-3.0-or-later and credits VIctory, XCL, Darner, larp (CNF build), and community contributors in the [README](README.md). The source and release archives contain no game files, game code, game assets, or proprietary SDK binaries. See [LICENSE](LICENSE) for the distribution terms.
