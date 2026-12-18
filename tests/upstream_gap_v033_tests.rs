//! Contracts for the MLX v0.33.0 gap-shim wrappers: verifies argument
//! marshalling, optional-parameter forwarding, result shapes, and error
//! translation for every new capability added in the v0.33.0 pin.

#[path = "support/bridge_fixtures.rs"]
mod bridge_fixtures;

use bridge_fixtures::{
    FLOAT_TOLERANCE, assert_floats_close, assert_translated_failure, bools_of, float_array,
    floats_of, gpu_context, int_array, skip_without_gpu_backend,
};
use mlx_bridge::{MlxDtype, raw};

#[test]
fn should_detect_negative_zero_and_sign_bits_with_signbit() {
    let context = gpu_context();
    let values = float_array(&[-2.0, -0.0, 0.0, 3.0], &[4]);

    let sign_bits = context.signbit(&values).expect("signbit should succeed");

    assert_eq!(sign_bits.dtype(), MlxDtype::Bool);
    assert_eq!(bools_of(&sign_bits), vec![true, true, false, false]);
}

#[test]
fn should_reject_complex_input_in_signbit() {
    let context = gpu_context();
    let real = float_array(&[1.0, -1.0], &[2]);
    let complex_values = context
        .astype(&real, MlxDtype::Complex64)
        .expect("cast to complex64 should succeed");

    let failure = context
        .signbit(&complex_values)
        .expect_err("signbit must reject complex64 arrays");

    assert_translated_failure(&failure, "signbit");
}

#[test]
fn should_compute_vector_norm_over_all_axes_and_along_one_axis() {
    let context = gpu_context();
    let matrix = float_array(&[3.0, 4.0, 0.0, 0.0], &[2, 2]);

    let total_norm = context
        .linalg_vector_norm(&matrix, 2.0, &[], false)
        .expect("full vector_norm should succeed");
    assert_eq!(total_norm.shape(), Vec::<i32>::new());
    assert_floats_close(&floats_of(&total_norm), &[5.0], FLOAT_TOLERANCE);

    let row_norms = context
        .linalg_vector_norm(&matrix, 1.0, &[1], true)
        .expect("axis vector_norm with keepdims should succeed");
    assert_eq!(row_norms.shape(), vec![2, 1]);
    assert_floats_close(&floats_of(&row_norms), &[7.0, 0.0], FLOAT_TOLERANCE);
}

#[test]
fn should_reject_out_of_bounds_axis_in_vector_norm() {
    let context = gpu_context();
    let vector = float_array(&[1.0, 2.0], &[2]);

    let failure = context
        .linalg_vector_norm(&vector, 2.0, &[3], false)
        .expect_err("vector_norm must reject an out-of-bounds axis");

    assert_translated_failure(&failure, "linalg_vector_norm");
}

#[test]
fn should_capture_state_at_and_intermediate_states_in_gated_delta_update() {
    let context = gpu_context();
    let queries = float_array(&[0.5; 4 * 2], &[1, 4, 1, 2]);
    let keys = float_array(&[0.25; 4 * 2], &[1, 4, 1, 2]);
    let values = float_array(&[1.0; 4 * 2], &[1, 4, 1, 2]);
    let gates = float_array(&[0.9; 4], &[1, 4, 1]);
    let beta = float_array(&[0.1; 4], &[1, 4, 1]);

    let at_step = context
        .gated_delta_update_with_states(
            &queries,
            &keys,
            &values,
            &gates,
            &beta,
            None,
            None,
            Some(2),
            false,
        )
        .expect("gated_delta_update with state_at should succeed");
    let captured = at_step.array_at(1, "read state_at output").unwrap();
    assert_eq!(captured.shape(), vec![2, 1, 1, 2, 2]);

    let all_steps = context
        .gated_delta_update_with_states(
            &queries, &keys, &values, &gates, &beta, None, None, None, true,
        )
        .expect("gated_delta_update with intermediate_states should succeed");
    let intermediate = all_steps
        .array_at(1, "read intermediate_states output")
        .unwrap();
    assert_eq!(intermediate.shape(), vec![4, 1, 1, 2, 2]);
}

#[test]
fn should_reject_invalid_state_at_in_gated_delta_update() {
    let context = gpu_context();
    let queries = float_array(&[0.5; 4 * 2], &[1, 4, 1, 2]);
    let keys = float_array(&[0.25; 4 * 2], &[1, 4, 1, 2]);
    let values = float_array(&[1.0; 4 * 2], &[1, 4, 1, 2]);
    let gates = float_array(&[0.9; 4], &[1, 4, 1]);
    let beta = float_array(&[0.1; 4], &[1, 4, 1]);

    let failure = context
        .gated_delta_update_with_states(
            &queries,
            &keys,
            &values,
            &gates,
            &beta,
            None,
            None,
            Some(0),
            false,
        )
        .expect_err("state_at=0 must be rejected");

    assert_translated_failure(&failure, "gated-delta");
}

#[test]
fn should_scale_nvfp4_quantized_matmul_when_global_scale_is_provided() {
    if skip_without_gpu_backend("should_scale_nvfp4_quantized_matmul_when_global_scale_is_provided")
    {
        return;
    }
    let context = gpu_context();
    let activations = float_array(&[1.0; 16], &[1, 16]);
    let weights = float_array(&[0.5; 16 * 16], &[16, 16]);
    let (packed_weights, scales) = context
        .quantize_nvfp4(&weights)
        .expect("NVFP4 quantization should succeed");

    let unscaled = context
        .quantized_matmul_nvfp4(&activations, &packed_weights, &scales, true)
        .expect("unscaled NVFP4 matmul should succeed");
    let without_scale = context
        .quantized_matmul_nvfp4_with_global_scale(
            &activations,
            &packed_weights,
            &scales,
            true,
            None,
        )
        .expect("scaled wrapper with None should succeed");
    assert_floats_close(&floats_of(&without_scale), &floats_of(&unscaled), 1e-4);

    let global_scale = float_array(&[2.0], &[1]);
    let scaled = context
        .quantized_matmul_nvfp4_with_global_scale(
            &activations,
            &packed_weights,
            &scales,
            true,
            Some(&global_scale),
        )
        .expect("scaled NVFP4 matmul should succeed");
    let scaled_values = floats_of(&scaled);
    assert_eq!(scaled_values.len(), 16);
    assert!(
        scaled_values
            .iter()
            .zip(floats_of(&unscaled))
            .any(|(with_scale, base)| (*with_scale - base).abs() > 1e-4),
        "providing global_scale=2.0 must change the NVFP4 output"
    );
}

#[test]
fn should_reject_non_scalar_global_scale_in_nvfp4_quantized_matmul() {
    if skip_without_gpu_backend("should_reject_non_scalar_global_scale_in_nvfp4_quantized_matmul") {
        return;
    }
    let context = gpu_context();
    let activations = float_array(&[1.0; 16], &[1, 16]);
    let weights = float_array(&[0.5; 16 * 16], &[16, 16]);
    let (packed_weights, scales) = context
        .quantize_nvfp4(&weights)
        .expect("NVFP4 quantization should succeed");
    let bad_scale = float_array(&[1.0, 2.0], &[2]);

    let failure = context
        .quantized_matmul_nvfp4_with_global_scale(
            &activations,
            &packed_weights,
            &scales,
            true,
            Some(&bad_scale),
        )
        .expect_err("non-scalar global_scale must be rejected");

    assert_translated_failure(&failure, "NVFP4");
}

#[test]
fn should_find_indices_using_sorter_in_searchsorted() {
    let context = gpu_context();
    let unsorted = int_array(&[30, 10, 20], &[3]);
    let sorter = int_array(&[1, 2, 0], &[3]);
    let queries = int_array(&[20], &[1]);

    let left = context
        .searchsorted_with_sorter(&unsorted, &queries, "left", &sorter)
        .expect("searchsorted left with sorter should succeed");
    let right = context
        .searchsorted_with_sorter(&unsorted, &queries, "right", &sorter)
        .expect("searchsorted right with sorter should succeed");

    assert_eq!(left.to_vec_u32().unwrap(), vec![1]);
    assert_eq!(right.to_vec_u32().unwrap(), vec![2]);
}

#[test]
fn should_reject_interior_null_side_in_searchsorted_with_sorter() {
    let context = gpu_context();
    let values = int_array(&[1, 2], &[2]);
    let sorter = int_array(&[0, 1], &[2]);

    let failure = context
        .searchsorted_with_sorter(&values, &values, "le\0ft", &sorter)
        .expect_err("interior null side must be rejected");

    assert_translated_failure(&failure, "searchsorted_with_sorter");
}

#[test]
fn should_reject_invalid_side_in_searchsorted_with_sorter() {
    let context = gpu_context();
    let values = int_array(&[10, 20], &[2]);
    let sorter = int_array(&[0, 1], &[2]);

    let failure = context
        .searchsorted_with_sorter(&values, &values, "middle", &sorter)
        .expect_err("invalid search side must be rejected");

    assert_translated_failure(&failure, "searchsorted_with_sorter");
}

#[test]
fn should_move_multiple_axes_with_moveaxis_sequence() {
    let context = gpu_context();
    let tensor = float_array(&[0.0; 24], &[2, 3, 4]);

    let moved = context
        .moveaxis_sequence(&tensor, &[0, 2], &[2, 0])
        .expect("moveaxis_sequence should succeed");
    assert_eq!(moved.shape(), vec![4, 3, 2]);

    let unchanged = context
        .moveaxis_sequence(&tensor, &[], &[])
        .expect("empty moveaxis_sequence should preserve shape");
    assert_eq!(unchanged.shape(), vec![2, 3, 4]);
}

#[test]
fn should_reject_mismatched_axis_lengths_in_moveaxis_sequence() {
    let context = gpu_context();
    let tensor = float_array(&[0.0; 6], &[2, 3]);

    let failure = context
        .moveaxis_sequence(&tensor, &[0, 1], &[0])
        .expect_err("mismatched source and destination lengths must be rejected");

    assert_translated_failure(&failure, "moveaxis_sequence");
}

#[test]
fn should_honor_requested_dtype_in_fftfreq_and_rfftfreq() {
    let context = gpu_context();

    let freqs = context
        .fft_fftfreq_with_dtype(4, 1.0, MlxDtype::Float16)
        .expect("fftfreq_with_dtype should succeed");
    let rfreqs = context
        .fft_rfftfreq_with_dtype(4, 1.0, MlxDtype::Float16)
        .expect("rfftfreq_with_dtype should succeed");

    assert_eq!(freqs.dtype(), MlxDtype::Float16);
    assert_eq!(freqs.shape(), vec![4]);
    assert_eq!(rfreqs.dtype(), MlxDtype::Float16);
    assert_eq!(rfreqs.shape(), vec![3]);
}

#[test]
fn should_reject_invalid_dtype_or_parameters_in_fftfreq_and_rfftfreq() {
    let context = gpu_context();

    for (window_length, sample_spacing, dtype) in [
        (4, 1.0, MlxDtype::Int32),
        (0, 1.0, MlxDtype::Float32),
        (-2, 1.0, MlxDtype::Float32),
        (4, 0.0, MlxDtype::Float32),
    ] {
        let fftfreq_failure = context
            .fft_fftfreq_with_dtype(window_length, sample_spacing, dtype)
            .expect_err("fftfreq_with_dtype must reject invalid arguments");
        assert_translated_failure(&fftfreq_failure, "fft_fftfreq_with_dtype");

        let rfftfreq_failure = context
            .fft_rfftfreq_with_dtype(window_length, sample_spacing, dtype)
            .expect_err("rfftfreq_with_dtype must reject invalid arguments");
        assert_translated_failure(&rfftfreq_failure, "fft_rfftfreq_with_dtype");
    }
}

#[test]
fn should_round_trip_hfft_and_ihfft_with_optional_length() {
    let context = gpu_context();
    let signal = float_array(&[1.0, 2.0, 3.0, 4.0], &[4]);

    let spectrum = context
        .fft_ihfft(&signal, None, -1, raw::mlx_fft_norm__MLX_FFT_NORM_BACKWARD)
        .expect("ihfft should succeed");
    assert_eq!(spectrum.dtype(), MlxDtype::Complex64);
    assert_eq!(spectrum.shape(), vec![3]);

    let reconstructed = context
        .fft_hfft(
            &spectrum,
            Some(4),
            -1,
            raw::mlx_fft_norm__MLX_FFT_NORM_BACKWARD,
        )
        .expect("hfft should succeed");
    assert_eq!(reconstructed.dtype(), MlxDtype::Float32);
    assert_floats_close(&floats_of(&reconstructed), &[1.0, 2.0, 3.0, 4.0], 1e-4);
}

#[test]
fn should_reject_out_of_bounds_axis_in_hfft_and_ihfft() {
    let context = gpu_context();
    let signal = float_array(&[1.0, 2.0, 3.0, 4.0], &[4]);
    let norm = raw::mlx_fft_norm__MLX_FFT_NORM_BACKWARD;

    let ihfft_failure = context
        .fft_ihfft(&signal, None, 2, norm)
        .expect_err("ihfft must reject an out-of-bounds axis");
    assert_translated_failure(&ihfft_failure, "fft_ihfft");

    let spectrum = context
        .fft_ihfft(&signal, None, -1, norm)
        .expect("ihfft should build a valid spectrum");
    let hfft_failure = context
        .fft_hfft(&spectrum, None, 2, norm)
        .expect_err("hfft must reject an out-of-bounds axis");
    assert_translated_failure(&hfft_failure, "fft_hfft");
}
