//! Generated MLX-C wrappers for the array shape family.
//!
//! Each wrapper maps one MLX-C operation onto this context's stream
//! with the crate's owned-handle and captured-error semantics. The
//! coverage contract keeps this family in lockstep with the pinned
//! upstream headers.

use crate::bindings::support::{c_string_argument, optional_i32_slice};
use crate::raw;
use crate::{MlxArray, MlxArrayVector, MlxBindingsContext, MlxCError, MlxDtype};
impl MlxBindingsContext {
    /// Applies MLX-C `mlx_atleast_1d` on this context's stream.
    pub fn atleast_1d(&self, a: &MlxArray) -> Result<MlxArray, MlxCError> {
        self.output_array("apply MLX atleast_1d", |output, stream| {
            // SAFETY: Inputs and stream are live and output is uniquely writable.
            unsafe { raw::mlx_atleast_1d(output, a.raw(), stream) }
        })
    }

    /// Applies MLX-C `mlx_atleast_2d` on this context's stream.
    pub fn atleast_2d(&self, a: &MlxArray) -> Result<MlxArray, MlxCError> {
        self.output_array("apply MLX atleast_2d", |output, stream| {
            // SAFETY: Inputs and stream are live and output is uniquely writable.
            unsafe { raw::mlx_atleast_2d(output, a.raw(), stream) }
        })
    }

    /// Applies MLX-C `mlx_atleast_3d` on this context's stream.
    pub fn atleast_3d(&self, a: &MlxArray) -> Result<MlxArray, MlxCError> {
        self.output_array("apply MLX atleast_3d", |output, stream| {
            // SAFETY: Inputs and stream are live and output is uniquely writable.
            unsafe { raw::mlx_atleast_3d(output, a.raw(), stream) }
        })
    }

    /// Builds the MLX-C `mlx_broadcast_arrays` outputs on this context's stream.
    pub fn broadcast_arrays(&self, inputs: &MlxArrayVector) -> Result<MlxArrayVector, MlxCError> {
        self.output_vector_array("apply MLX broadcast_arrays", |output, stream| {
            // SAFETY: Inputs and stream are live and output is uniquely writable.
            unsafe { raw::mlx_broadcast_arrays(output, inputs.raw(), stream) }
        })
    }

    /// Applies MLX-C `mlx_copy` on this context's stream.
    pub fn copy(&self, a: &MlxArray) -> Result<MlxArray, MlxCError> {
        self.output_array("apply MLX copy", |output, stream| {
            // SAFETY: Inputs and stream are live and output is uniquely writable.
            unsafe { raw::mlx_copy(output, a.raw(), stream) }
        })
    }

    /// Synchronizes the evaluation of `dependencies` after `inputs` through
    /// MLX-C `mlx_depends`.
    pub fn depends(
        &self,
        inputs: &MlxArrayVector,
        dependencies: &MlxArrayVector,
    ) -> Result<MlxArrayVector, MlxCError> {
        let mut output = MlxArrayVector::empty("apply MLX depends")?;
        // SAFETY: Inputs are live and output is uniquely writable.
        let status =
            unsafe { raw::mlx_depends(output.raw_mut(), inputs.raw(), dependencies.raw()) };
        crate::error::check_status(status, "apply MLX depends")?;
        Ok(output)
    }

    /// Applies MLX-C `mlx_diag` on this context's stream.
    pub fn diag(&self, a: &MlxArray, k: i32) -> Result<MlxArray, MlxCError> {
        self.output_array("apply MLX diag", |output, stream| {
            // SAFETY: Inputs and stream are live and output is uniquely writable.
            unsafe { raw::mlx_diag(output, a.raw(), k, stream) }
        })
    }

    /// Applies MLX-C `mlx_diagonal` on this context's stream.
    pub fn diagonal(
        &self,
        a: &MlxArray,
        offset: i32,
        axis1: i32,
        axis2: i32,
    ) -> Result<MlxArray, MlxCError> {
        self.output_array("apply MLX diagonal", |output, stream| {
            // SAFETY: Inputs and stream are live and output is uniquely writable.
            unsafe { raw::mlx_diagonal(output, a.raw(), offset, axis1, axis2, stream) }
        })
    }

    /// Applies MLX-C `mlx_expand_dims_axes` on this context's stream.
    pub fn expand_dims_axes(&self, a: &MlxArray, axes: &[i32]) -> Result<MlxArray, MlxCError> {
        self.output_array("apply MLX expand_dims_axes", |output, stream| {
            // SAFETY: Inputs and stream are live and output is uniquely writable.
            unsafe {
                raw::mlx_expand_dims_axes(
                    output,
                    a.raw(),
                    optional_i32_slice(axes),
                    axes.len(),
                    stream,
                )
            }
        })
    }

    /// Applies MLX-C `mlx_flatten` on this context's stream.
    pub fn flatten(
        &self,
        a: &MlxArray,
        start_axis: i32,
        end_axis: i32,
    ) -> Result<MlxArray, MlxCError> {
        self.output_array("apply MLX flatten", |output, stream| {
            // SAFETY: Inputs and stream are live and output is uniquely writable.
            unsafe { raw::mlx_flatten(output, a.raw(), start_axis, end_axis, stream) }
        })
    }

    /// Applies MLX-C `mlx_flip` on this context's stream.
    pub fn flip(&self, a: &MlxArray) -> Result<MlxArray, MlxCError> {
        self.output_array("apply MLX flip", |output, stream| {
            // SAFETY: Inputs and stream are live and output is uniquely writable.
            unsafe { raw::mlx_flip(output, a.raw(), stream) }
        })
    }

    /// Applies MLX-C `mlx_flip_axes` on this context's stream.
    pub fn flip_axes(&self, a: &MlxArray, axes: &[i32]) -> Result<MlxArray, MlxCError> {
        self.output_array("apply MLX flip_axes", |output, stream| {
            // SAFETY: Inputs and stream are live and output is uniquely writable.
            unsafe {
                raw::mlx_flip_axes(
                    output,
                    a.raw(),
                    optional_i32_slice(axes),
                    axes.len(),
                    stream,
                )
            }
        })
    }

    /// Applies MLX-C `mlx_flip_axis` on this context's stream.
    pub fn flip_axis(&self, a: &MlxArray, axis: i32) -> Result<MlxArray, MlxCError> {
        self.output_array("apply MLX flip_axis", |output, stream| {
            // SAFETY: Inputs and stream are live and output is uniquely writable.
            unsafe { raw::mlx_flip_axis(output, a.raw(), axis, stream) }
        })
    }

    /// Applies MLX-C `mlx_identity` on this context's stream.
    pub fn identity(&self, n: i32, dtype: MlxDtype) -> Result<MlxArray, MlxCError> {
        self.output_array("apply MLX identity", |output, stream| {
            // SAFETY: Inputs and stream are live and output is uniquely writable.
            unsafe { raw::mlx_identity(output, n, dtype.to_raw(), stream) }
        })
    }

    /// Builds the MLX-C `mlx_meshgrid` outputs on this context's stream.
    pub fn meshgrid(
        &self,
        arrays: &MlxArrayVector,
        sparse: bool,
        indexing: &str,
    ) -> Result<MlxArrayVector, MlxCError> {
        let indexing_argument = c_string_argument(indexing, "meshgrid")?;
        self.output_vector_array("apply MLX meshgrid", |output, stream| {
            // SAFETY: Inputs and stream are live and output is uniquely writable.
            unsafe {
                raw::mlx_meshgrid(
                    output,
                    arrays.raw(),
                    sparse,
                    indexing_argument.as_ptr(),
                    stream,
                )
            }
        })
    }

    /// Applies MLX-C `mlx_moveaxis` on this context's stream.
    pub fn moveaxis(
        &self,
        a: &MlxArray,
        source: i32,
        destination: i32,
    ) -> Result<MlxArray, MlxCError> {
        self.output_array("apply MLX moveaxis", |output, stream| {
            // SAFETY: Inputs and stream are live and output is uniquely writable.
            unsafe { raw::mlx_moveaxis(output, a.raw(), source, destination, stream) }
        })
    }

    /// Moves axes in `source` to the corresponding positions in `destination`
    /// (MLX `moveaxis` sequence overload, via the gap shim
    /// `mlxrs_moveaxis_sequence`).
    pub fn moveaxis_sequence(
        &self,
        a: &MlxArray,
        source: &[i32],
        destination: &[i32],
    ) -> Result<MlxArray, MlxCError> {
        self.output_array("apply MLX moveaxis_sequence", |output, stream| {
            // SAFETY: Inputs and stream are live and output is uniquely writable.
            unsafe {
                raw::mlxrs_moveaxis_sequence(
                    output,
                    a.raw(),
                    optional_i32_slice(source),
                    source.len(),
                    optional_i32_slice(destination),
                    destination.len(),
                    stream,
                )
            }
        })
    }

    /// Applies MLX-C `mlx_repeat` on this context's stream.
    pub fn repeat(&self, arr: &MlxArray, repeats: i32) -> Result<MlxArray, MlxCError> {
        self.output_array("apply MLX repeat", |output, stream| {
            // SAFETY: Inputs and stream are live and output is uniquely writable.
            unsafe { raw::mlx_repeat(output, arr.raw(), repeats, stream) }
        })
    }

    /// Applies MLX-C `mlx_roll` on this context's stream.
    pub fn roll(&self, a: &MlxArray, shift: &[i32]) -> Result<MlxArray, MlxCError> {
        self.output_array("apply MLX roll", |output, stream| {
            // SAFETY: Inputs and stream are live and output is uniquely writable.
            unsafe {
                raw::mlx_roll(
                    output,
                    a.raw(),
                    optional_i32_slice(shift),
                    shift.len(),
                    stream,
                )
            }
        })
    }

    /// Applies MLX-C `mlx_roll_axes` on this context's stream.
    pub fn roll_axes(
        &self,
        a: &MlxArray,
        shift: &[i32],
        axes: &[i32],
    ) -> Result<MlxArray, MlxCError> {
        self.output_array("apply MLX roll_axes", |output, stream| {
            // SAFETY: Inputs and stream are live and output is uniquely writable.
            unsafe {
                raw::mlx_roll_axes(
                    output,
                    a.raw(),
                    optional_i32_slice(shift),
                    shift.len(),
                    optional_i32_slice(axes),
                    axes.len(),
                    stream,
                )
            }
        })
    }

    /// Applies MLX-C `mlx_roll_axis` on this context's stream.
    pub fn roll_axis(&self, a: &MlxArray, shift: &[i32], axis: i32) -> Result<MlxArray, MlxCError> {
        self.output_array("apply MLX roll_axis", |output, stream| {
            // SAFETY: Inputs and stream are live and output is uniquely writable.
            unsafe {
                raw::mlx_roll_axis(
                    output,
                    a.raw(),
                    optional_i32_slice(shift),
                    shift.len(),
                    axis,
                    stream,
                )
            }
        })
    }

    /// Builds the MLX-C `mlx_split` outputs on this context's stream.
    pub fn split(
        &self,
        a: &MlxArray,
        num_splits: i32,
        axis: i32,
    ) -> Result<MlxArrayVector, MlxCError> {
        self.output_vector_array("apply MLX split", |output, stream| {
            // SAFETY: Inputs and stream are live and output is uniquely writable.
            unsafe { raw::mlx_split(output, a.raw(), num_splits, axis, stream) }
        })
    }

    /// Builds the MLX-C `mlx_split_sections` outputs on this context's stream.
    pub fn split_sections(
        &self,
        a: &MlxArray,
        indices: &[i32],
        axis: i32,
    ) -> Result<MlxArrayVector, MlxCError> {
        self.output_vector_array("apply MLX split_sections", |output, stream| {
            // SAFETY: Inputs and stream are live and output is uniquely writable.
            unsafe {
                raw::mlx_split_sections(
                    output,
                    a.raw(),
                    optional_i32_slice(indices),
                    indices.len(),
                    axis,
                    stream,
                )
            }
        })
    }

    /// Applies MLX-C `mlx_squeeze` on this context's stream.
    pub fn squeeze(&self, a: &MlxArray) -> Result<MlxArray, MlxCError> {
        self.output_array("apply MLX squeeze", |output, stream| {
            // SAFETY: Inputs and stream are live and output is uniquely writable.
            unsafe { raw::mlx_squeeze(output, a.raw(), stream) }
        })
    }

    /// Applies MLX-C `mlx_squeeze_axes` on this context's stream.
    pub fn squeeze_axes(&self, a: &MlxArray, axes: &[i32]) -> Result<MlxArray, MlxCError> {
        self.output_array("apply MLX squeeze_axes", |output, stream| {
            // SAFETY: Inputs and stream are live and output is uniquely writable.
            unsafe {
                raw::mlx_squeeze_axes(
                    output,
                    a.raw(),
                    optional_i32_slice(axes),
                    axes.len(),
                    stream,
                )
            }
        })
    }

    /// Applies MLX-C `mlx_swapaxes` on this context's stream.
    pub fn swapaxes(&self, a: &MlxArray, axis1: i32, axis2: i32) -> Result<MlxArray, MlxCError> {
        self.output_array("apply MLX swapaxes", |output, stream| {
            // SAFETY: Inputs and stream are live and output is uniquely writable.
            unsafe { raw::mlx_swapaxes(output, a.raw(), axis1, axis2, stream) }
        })
    }

    /// Applies MLX-C `mlx_tile` on this context's stream.
    pub fn tile(&self, arr: &MlxArray, reps: &[i32]) -> Result<MlxArray, MlxCError> {
        self.output_array("apply MLX tile", |output, stream| {
            // SAFETY: Inputs and stream are live and output is uniquely writable.
            unsafe {
                raw::mlx_tile(
                    output,
                    arr.raw(),
                    optional_i32_slice(reps),
                    reps.len(),
                    stream,
                )
            }
        })
    }

    /// Applies MLX-C `mlx_trace` on this context's stream.
    pub fn trace(&self, a: &MlxArray) -> Result<MlxArray, MlxCError> {
        self.output_array("apply MLX trace", |output, stream| {
            // SAFETY: Inputs and stream are live and output is uniquely writable.
            unsafe { raw::mlx_trace(output, a.raw(), stream) }
        })
    }

    /// Applies MLX-C `mlx_trace_axes` on this context's stream.
    pub fn trace_axes(
        &self,
        a: &MlxArray,
        offset: i32,
        axis1: i32,
        axis2: i32,
        dtype: MlxDtype,
    ) -> Result<MlxArray, MlxCError> {
        self.output_array("apply MLX trace_axes", |output, stream| {
            // SAFETY: Inputs and stream are live and output is uniquely writable.
            unsafe {
                raw::mlx_trace_axes(
                    output,
                    a.raw(),
                    offset,
                    axis1,
                    axis2,
                    dtype.to_raw(),
                    stream,
                )
            }
        })
    }

    /// Applies MLX-C `mlx_transpose` on this context's stream.
    pub fn transpose(&self, a: &MlxArray) -> Result<MlxArray, MlxCError> {
        self.output_array("apply MLX transpose", |output, stream| {
            // SAFETY: Inputs and stream are live and output is uniquely writable.
            unsafe { raw::mlx_transpose(output, a.raw(), stream) }
        })
    }

    /// Applies MLX-C `mlx_unflatten` on this context's stream.
    pub fn unflatten(&self, a: &MlxArray, axis: i32, shape: &[i32]) -> Result<MlxArray, MlxCError> {
        self.output_array("apply MLX unflatten", |output, stream| {
            // SAFETY: Inputs and stream are live and output is uniquely writable.
            unsafe {
                raw::mlx_unflatten(
                    output,
                    a.raw(),
                    axis,
                    optional_i32_slice(shape),
                    shape.len(),
                    stream,
                )
            }
        })
    }

    /// Builds the MLX-C `mlx_unstack` outputs on this context's stream.
    pub fn unstack(&self, a: &MlxArray) -> Result<MlxArrayVector, MlxCError> {
        self.output_vector_array("apply MLX unstack", |output, stream| {
            // SAFETY: Inputs and stream are live and output is uniquely writable.
            unsafe { raw::mlx_unstack(output, a.raw(), stream) }
        })
    }

    /// Builds the MLX-C `mlx_unstack_axis` outputs on this context's stream.
    pub fn unstack_axis(&self, a: &MlxArray, axis: i32) -> Result<MlxArrayVector, MlxCError> {
        self.output_vector_array("apply MLX unstack_axis", |output, stream| {
            // SAFETY: Inputs and stream are live and output is uniquely writable.
            unsafe { raw::mlx_unstack_axis(output, a.raw(), axis, stream) }
        })
    }

    /// Applies MLX-C `mlx_view` on this context's stream.
    pub fn view(&self, a: &MlxArray, dtype: MlxDtype) -> Result<MlxArray, MlxCError> {
        self.output_array("apply MLX view", |output, stream| {
            // SAFETY: Inputs and stream are live and output is uniquely writable.
            unsafe { raw::mlx_view(output, a.raw(), dtype.to_raw(), stream) }
        })
    }

    /// Transposes the last two dimensions through MLX-C `mlx_matrix_transpose`.
    pub fn matrix_transpose(&self, a: &MlxArray) -> Result<MlxArray, MlxCError> {
        self.output_array("apply MLX matrix_transpose", |output, stream| {
            // SAFETY: Inputs and stream are live and output is uniquely writable.
            unsafe { raw::mlx_matrix_transpose(output, a.raw(), stream) }
        })
    }

    /// Applies MLX-C `mlx_unique`. `size` is the exact unique count the result
    /// carries: fewer actual uniques get padded (with `fill_value` when
    /// supplied), so callers either know the count a priori or pass the array
    /// size and trim. The returned vector carries the unique values first, then
    /// the `return_index`, `return_inverse`, and `return_counts` arrays in that
    /// order when requested.
    pub fn unique(
        &self,
        a: &MlxArray,
        size: i32,
        return_index: bool,
        return_inverse: bool,
        return_counts: bool,
        fill_value: Option<&MlxArray>,
    ) -> Result<MlxArrayVector, MlxCError> {
        let fill_value_argument = fill_value.map_or_else(MlxArray::empty_raw, MlxArray::raw);
        self.output_vector_array("apply MLX unique", |output, stream| {
            // SAFETY: Inputs and stream are live and output is uniquely
            // writable; MLX reads a null fill value handle as absent.
            unsafe {
                raw::mlx_unique(
                    output,
                    a.raw(),
                    size,
                    return_index,
                    return_inverse,
                    return_counts,
                    fill_value_argument,
                    stream,
                )
            }
        })
    }
}
