//! MLX's fast primitives without a family of their own: the gated-delta update
//! and fused cross entropy.

use crate::bindings::support::raw_optional_int;
use crate::error::check_status;
use crate::raw;
use crate::{MlxArray, MlxArrayVector, MlxBindingsContext, MlxCError};

impl MlxBindingsContext {
    /// Applies MLX-C `mlx_fast_gated_delta_update`, returning the outputs first
    /// and the final recurrent state second.
    ///
    /// `queries` and `keys` are shaped `(batch, steps, key_heads, key_dims)`,
    /// `values` is `(batch, steps, value_heads, value_dims)`, `gates` and `beta`
    /// are `(batch, steps, value_heads)`, and `initial_state` is
    /// `(batch, value_heads, value_dims, key_dims)`, zero when absent. `mask` is
    /// a boolean `(batch, steps)` selecting the steps that update the state.
    ///
    /// # Errors
    /// Returns the captured MLX-C description when the graph cannot be built.
    #[allow(clippy::too_many_arguments)]
    pub fn gated_delta_update(
        &self,
        queries: &MlxArray,
        keys: &MlxArray,
        values: &MlxArray,
        gates: &MlxArray,
        beta: &MlxArray,
        initial_state: Option<&MlxArray>,
        mask: Option<&MlxArray>,
    ) -> Result<MlxArrayVector, MlxCError> {
        let operation: &'static str = "apply the MLX gated-delta update";
        let mut outputs = MlxArrayVector::empty(operation)?;
        // SAFETY: Every array handle and the stream are live, absent optional
        // arrays use MLX's empty handle convention, and the output is uniquely
        // writable.
        let status = unsafe {
            raw::mlx_fast_gated_delta_update(
                outputs.raw_mut(),
                queries.raw(),
                keys.raw(),
                values.raw(),
                gates.raw(),
                beta.raw(),
                initial_state.map_or_else(MlxArray::empty_raw, MlxArray::raw),
                mask.map_or_else(MlxArray::empty_raw, MlxArray::raw),
                self.stream().raw(),
            )
        };
        check_status(status, operation)?;
        Ok(outputs)
    }

    /// Applies MLX `fast::gated_delta_update` with optional state capture
    /// (`state_at` or `intermediate_states`), via the gap shim
    /// `mlxrs_fast_gated_delta_update_with_states`.
    ///
    /// With `state_at = Some(c)` (`0 < c < steps`), the second returned array
    /// has shape `(2, batch, value_heads, value_dims, key_dims)` holding the
    /// states after step `c` and after the final step. With
    /// `intermediate_states = true`, it has shape
    /// `(steps, batch, value_heads, value_dims, key_dims)`.
    ///
    /// # Errors
    /// Returns the captured MLX-C description when the graph cannot be built.
    #[allow(clippy::too_many_arguments)]
    pub fn gated_delta_update_with_states(
        &self,
        queries: &MlxArray,
        keys: &MlxArray,
        values: &MlxArray,
        gates: &MlxArray,
        beta: &MlxArray,
        initial_state: Option<&MlxArray>,
        mask: Option<&MlxArray>,
        state_at: Option<i32>,
        intermediate_states: bool,
    ) -> Result<MlxArrayVector, MlxCError> {
        let operation: &'static str = "apply the MLX gated-delta update with state capture";
        self.output_vector_array(operation, |outputs, stream| {
            // SAFETY: Every array handle and the stream are live, absent optional
            // arrays use MLX's empty handle convention, and the output is uniquely
            // writable.
            unsafe {
                raw::mlxrs_fast_gated_delta_update_with_states(
                    outputs,
                    queries.raw(),
                    keys.raw(),
                    values.raw(),
                    gates.raw(),
                    beta.raw(),
                    initial_state.map_or_else(MlxArray::empty_raw, MlxArray::raw),
                    mask.map_or_else(MlxArray::empty_raw, MlxArray::raw),
                    raw_optional_int(state_at),
                    intermediate_states,
                    stream,
                )
            }
        })
    }

    /// Applies MLX-C `mlx_fast_cross_entropy` over `logits` and class `targets`.
    ///
    /// # Errors
    /// Returns the captured MLX-C description when the graph cannot be built.
    pub fn fast_cross_entropy(
        &self,
        logits: &MlxArray,
        targets: &MlxArray,
    ) -> Result<MlxArray, MlxCError> {
        let operation: &'static str = "apply MLX fast cross entropy";
        let mut output = MlxArray::empty();
        // SAFETY: Every array handle and the stream are live and the output is
        // uniquely writable.
        let status = unsafe {
            raw::mlx_fast_cross_entropy(
                output.raw_mut(),
                logits.raw(),
                targets.raw(),
                self.stream().raw(),
            )
        };
        check_status(status, operation)?;
        output.require_populated(operation)?;
        Ok(output)
    }
}
