# Migrating to 0.33.0-alpha.2

This release changes no existing Rust API and no native build recipe. Cargo does not move a pre-release requirement on its own, so change the requirement in `Cargo.toml` to `0.33.0-alpha.2`. Coming from an earlier release, the sections below apply as well.

## Moving to 0.33.0-alpha.2

**Documentation, comment, and test polish.** The native pair is unchanged (`v0.33.0` + `v0.8.0`, recipe 13, prefix identity `6ed62f69e9bf66c0`), so nothing recompiles on machines that already built `0.33.0-alpha.1`. This release updates the remaining `config_get` comments and guides for MLX `v0.33.0`'s per-thread caching and cross-thread `config_update` propagation, documents the ten `v0.33.0` wrappers across the task guides with runnable examples, and adds negative and cross-thread contract tests.

## Moving to 0.33.0-alpha.1

**The native pair compiles once more.** The pinned MLX moved to `v0.33.0` (carried on MLX-C `v0.8.0` by five reviewed forward edits and recipe 13), so the automatic build has a new identity and compiles once on each machine. No new system libraries or macOS frameworks are required.

**MLX itself changed some behaviors.** These come from MLX `v0.33.0`, not from this crate:
- `config_update` propagates to threads that already read a key, and first reads from the environment or a default are cached per thread until an update refreshes the generation.
- `import_function` uses the current thread's stream instead of a cached default stream.
- `save_safetensors` aligns arrays like the reference writer.
- Improved JIT op fusion for training, opt-in automatic JIT checkpointing (`MLX_COMPILE_RECOMPUTE=1`), and an opt-in int8 NAX path for affine quantized matmul (`MLX_ENABLE_INT8_QMM=1`, disabled by default).
- Upstream dropped prebuilt binaries for Ubuntu 22.04 and macOS 14; source builds remain supported.

**New capabilities worth adopting:**
- `signbit` tests the sign bit of non-complex arrays (including `-0.0`).
- `linalg_vector_norm` computes the Array API vector norm over all axes or a chosen axis slice.
- `gated_delta_update_with_states` forwards MLX's `state_at` and `intermediate_states` outputs.
- `quantized_matmul_nvfp4_with_global_scale` forwards an optional scalar `float32` `global_scale` for NVFP4 matmul.
- `searchsorted_with_sorter` accepts an explicit `sorter` index array.
- `moveaxis_sequence` moves multiple axes in one call.
- `fft_fftfreq_with_dtype` and `fft_rfftfreq_with_dtype` accept an explicit output `MlxDtype`.
- `fft_hfft` and `fft_ihfft` expose MLX's 1D Hermitian FFT and inverse Hermitian FFT.

## Moving to 0.32.5-alpha.2

**The half-precision bit readers exist on every host.** `to_vec_f16_bits`, `to_vec_bf16_bits`, `item_f16_bits`, and `item_bf16_bits` were compiled for 64-bit ARM only. They now compile everywhere and return the same bits. If you wrote your own fallback for other hosts, such as a uint16 `view` of the array, or wrapped calls in `#[cfg(target_arch = "aarch64")]`, you can remove it. The native pair is unchanged, so nothing recompiles.

## Moving to 0.32.5-alpha.1

**The native pair compiles once more.** The pinned MLX changed, so the automatic build has a new identity and compiles once on each machine, which takes a few minutes. The previous pair stays in `~/.cache/mlx-bridge/native/` until you remove it.

**Static MLX on macOS needs IOKit.** MLX `v0.32.5` reads the GPU core count through the IOKit framework. The default `link` feature adds it for the automatic build and for a static prefix you supply. In bindings-only mode, add `cargo:rustc-link-lib=framework=IOKit` to your own build script; see [Troubleshooting](troubleshooting.md).

**The gap shim now has two source files.** If you compile it yourself, compile every `.cpp` file in `native_gap_shim/src`, not `gap_shim.cpp` alone.

**MLX itself changed some behaviors.** These come from MLX `v0.32.5`, not from this crate:
- Saving writes a temporary file beside the target and renames it, so a failed save leaves an existing file intact.
- Each thread starts with its own default random key.
- `import_function` checks that trace input ids match the trace inputs.
- From MLX's own release notes: `full` honors the requested dtype for array values, `take` handles negative indices, and `gated_delta_update` keeps `g` and `beta` in float32.

**New capabilities worth adopting:**
- Sliding window attention: `windowed_scaled_dot_product_attention` and its causal and masked forms.
- `config_update`, `config_get`, and `MlxConfigScope` set MLX's tunables in code instead of through environment variables.
- `is_over_memory_limit` reports when MLX will hold back new evaluations.
- `metal_is_nax_available` reports whether MLX's kernels can use the GPU neural accelerators.
- `MlxDtype::promote_with`, `kind`, and `is_in_category` answer element-type questions without creating arrays.

## Moving to 0.32.4-alpha.6

This release changed no Rust API. It added Linux: the crate links and runs there on MLX's CPU backend; see [Native build](native-build.md#linux).

Coming from `alpha.4` or earlier, the `alpha.5` rename below applies, and from `alpha.3` or earlier, the `alpha.4` changes further down apply as well.

## The crate is now named `mlx-bridge`

From `0.32.4-alpha.5` on, releases are published as `mlx-bridge`. Releases up to and including `0.32.4-alpha.4` stay on crates.io under the former name, `mlx-c-rust`. Moving over is a matter of new names:

| Before | After |
|---|---|
| `mlx-c-rust = "…"` in `Cargo.toml` | `mlx-bridge = "…"` |
| `use mlx_c_rust::…` | `use mlx_bridge::…` |
| `MLX_C_RUST_MLX_C_PREFIX` | `MLX_BRIDGE_MLX_C_PREFIX` |
| `MLX_C_RUST_NATIVE_PROGRESS_FILE` | `MLX_BRIDGE_NATIVE_PROGRESS_FILE` |
| `~/.cache/mlx-c-rust/native/` | `~/.cache/mlx-bridge/native/` |

The former prefix variable is no longer read. A build that still sets only `MLX_C_RUST_MLX_C_PREFIX` prints a warning naming the new variable and continues down the discovery ladder without your prefix, so rename it before relying on a custom MLX-C.

The automatic native pair compiles once more into the new folder, after which you can remove `~/.cache/mlx-c-rust`. To keep both names building during a gradual move, Cargo can alias the dependency: `mlx_c_rust = { package = "mlx-bridge", version = "…" }`.

## Changes carried over from 0.32.4-alpha.4

The `alpha.4` release fixed safety defects, moved to MLX-C v0.8.0, and widened the safe API. Upgrade from `alpha.3` if you use keyword closures, read views, or iterate maps, because those paths could abort the process or read out of bounds.

## Changes that need code edits

| Before | After | Why |
|---|---|---|
| `group.rank()` returns `i32` | Returns `Result<i32, MlxCError>` | MLX-C's query now reports failure |
| `group.size()` returns `i32` | Returns `Result<i32, MlxCError>` | Same |
| `array.strides()` returns `Vec<usize>` | Returns `Vec<i64>` | Reversed views have negative strides, which read as `usize::MAX` |
| `vmap_trace` returns three values | Returns two | The third was always empty |
| `MlxMapStringToArrayIterator` | `MlxMapStringToArrayIterator<'_>` | The iterator now borrows its map |
| `MlxMapStringToStringIterator` | `MlxMapStringToStringIterator<'_>` | Same |
| `raw::mlx_distributed_group_rank(group)` | `raw::mlx_distributed_group_get_rank(&mut rank, group)` | Renamed in MLX-C v0.8.0, as is `_size` |
| `raw::mlx_gather_qmm(...)` | Takes `global_scale` before `sorted_indices` | Added in MLX-C v0.8.0 |

Most of these only need a `?` or a type annotation.

## Calls that now behave differently

**Wrong-type reads return an error.** `to_vec_*` and `item_*` used to reinterpret memory, so `item_u32` on `1.5` returned `1069547520`, and wider reads could run out of bounds. Convert first with `astype` if you relied on a conversion.

**Views read in logical order.** `to_vec_f32` on a transpose used to return storage order, and a reversed view read past the buffer. Readers now return row-major logical order, so code that compensated for the old behavior must stop.

**Direct transfers refuse views.** `copy_evaluated_u8_values` and `copy_evaluated_u32_values` return an error for a view. Use `to_vec_*` or `copy_u32_values`.

**Missing map entries are `None`.** Map `value_at` returned an error for a missing key, and iterators returned one at the end. Both now return `Ok(None)`, so a `while let Some(...)` loop finishes cleanly. GGUF `has_metadata_*` returns `Ok(false)` for an absent key.

**Keyword closures work.** Every `MlxClosureKwargs` call used to abort with a double free.

**Some failure messages changed.** Failures from `matrix_transpose` and `unique` now name `apply MLX matrix_transpose` and `apply MLX unique`. Don't match on `operation` text unless you have to.

## Native libraries

If you supply your own MLX-C through the prefix variable, Homebrew, or `pkg-config`, you now need version 0.8. The automatic build needs no action, and no longer compiles MLX's tests and examples.

## New capabilities worth adopting

- Constructors for every element type replace casts through `f32` or `i32`.
- `MlxBindingsContext::on_cpu` and `on_stream` reach linear algebra, `float64`, and your own streams.
- `MlxClosure::vmapped`, `stft`, `istft`, `result_type`, `broadcast_shapes`, and `einsum_path` replace workarounds and `raw` calls.
- `MlxStream::on_device`, `equals`, `device`, `index`, `synchronize`, and `all_streams` were unreachable on the public type, and now work.
