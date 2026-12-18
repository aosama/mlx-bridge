//! Contracts for the forward-edit machinery that carries the pinned MLX-C
//! sources up to the pinned MLX — the linchpin of the track-MLX charter.
//! The engine is a source module shared by the build script and xtask, so
//! these tests include it directly instead of going through the crate's
//! library (the module's own tests never run under `cargo test`, since
//! build scripts are compiled for the host but never executed as tests).
//!
//! Every case seeds a synthetic extracted tree with text taken from the
//! real edit set, so the tests drift with the edits they protect: if an
//! entry's literals change, these contracts exercise the new form.

#[path = "../native_forward_edits.rs"]
mod native_forward_edits;

use native_forward_edits::{
    ForwardSourceEdit, MLX_C_FORWARD_SOURCE_EDITS, apply_edit_set, apply_forward_source_edits,
};
use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};

const SIBLING_EDIT_SEPARATOR: &str = "\n// --- sibling forward edit ---\n";

/// A fresh temporary tree shaped like the extracted MLX-C sources. Every
/// edit in the set gets its file seeded with fresh find text (so a whole-
/// set apply proceeds past the entries the test is not exercising), and
/// the first edit's file carries the given body — the one each contract
/// varies.
fn extracted_tree_with_target_body(target_body: &str) -> PathBuf {
    extracted_tree_with_edit_body(&MLX_C_FORWARD_SOURCE_EDITS[0], target_body)
}

/// The same seeded tree, with the given body in the file of whichever edit
/// the contract exercises.
fn extracted_tree_with_edit_body(exercised_edit: &ForwardSourceEdit, edit_body: &str) -> PathBuf {
    let mlx_c_directory = std::env::temp_dir().join(format!(
        "mlx-bridge-forward-edit-test-{}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .expect("the system clock should be past the Unix epoch")
            .as_nanos()
    ));
    let mut file_sections: BTreeMap<&str, Vec<&str>> = BTreeMap::new();
    for forward_edit in MLX_C_FORWARD_SOURCE_EDITS {
        let is_exercised = std::ptr::eq(forward_edit, exercised_edit);
        let section = if is_exercised {
            edit_body
        } else {
            forward_edit.find
        };
        let entry = file_sections.entry(forward_edit.path).or_default();
        // Place the exercised body first so callers slicing line indexes see
        // it before any sibling edit targeting the same upstream file.
        if is_exercised {
            entry.insert(0, section);
        } else {
            entry.push(section);
        }
    }
    for (relative_path, sections) in file_sections {
        let seeded_file = mlx_c_directory.join(relative_path);
        fs::create_dir_all(
            seeded_file
                .parent()
                .expect("the edit path names a file in directories"),
        )
        .expect("the synthetic extracted tree should create");
        fs::write(&seeded_file, sections.join(SIBLING_EDIT_SEPARATOR))
            .expect("the synthetic file should write");
    }
    mlx_c_directory
}

fn target_file_path(mlx_c_directory: &Path) -> PathBuf {
    mlx_c_directory.join(MLX_C_FORWARD_SOURCE_EDITS[0].path)
}

/// The edit that passes MLX's default `window_size` at MLX-C's attention
/// call site, found by its path and anchor fragment so it stays distinct from
/// sibling edits in `mlx/c/fast.cpp`.
fn attention_window_edit() -> &'static ForwardSourceEdit {
    MLX_C_FORWARD_SOURCE_EDITS
        .iter()
        .find(|forward_edit| {
            forward_edit.path == "mlx/c/fast.cpp" && forward_edit.find.contains("mask_mode")
        })
        .expect("the set carries the attention window_size edit")
}

/// The edit that passes MLX's default `state_at` and `intermediate_states` at
/// MLX-C's `gated_delta_update` call site.
fn gated_delta_update_edit() -> &'static ForwardSourceEdit {
    MLX_C_FORWARD_SOURCE_EDITS
        .iter()
        .find(|forward_edit| {
            forward_edit.path == "mlx/c/fast.cpp" && forward_edit.find.contains("mask.ctx")
        })
        .expect("the set carries the gated_delta_update edit")
}

/// The edit that passes MLX's default `global_scale` at MLX-C's
/// `quantized_matmul` call site.
fn quantized_matmul_edit() -> &'static ForwardSourceEdit {
    MLX_C_FORWARD_SOURCE_EDITS
        .iter()
        .find(|forward_edit| {
            forward_edit.path == "mlx/c/ops.cpp" && forward_edit.find.contains("std::string(mode)")
        })
        .expect("the set carries the quantized_matmul edit")
}

/// The edit that adds the `<format>` include to MLX-C's private I/O header.
fn io_header_format_edit() -> &'static ForwardSourceEdit {
    MLX_C_FORWARD_SOURCE_EDITS
        .iter()
        .find(|forward_edit| forward_edit.path == "mlx/c/private/io.h")
        .expect("the set carries the io.h format include edit")
}

/// The opening of MLX-C v0.8.0's `mlx/c/private/io.h`, copied from the
/// release: the include block the edit anchors on and the line after it.
const MLX_C_IO_HEADER_OPENING: &str = "#ifndef MLX_IO_PRIVATE_H
#define MLX_IO_PRIVATE_H

#include <iostream>
#include <streambuf>

#include \"mlx/mlx.h\"
";

/// MLX-C v0.8.0's attention call site, the lines around the edit's anchor
/// copied from `mlx/c/fast.cpp`: enough of the real argument list to prove
/// the default lands in the fifth position and nowhere else.
const MLX_C_ATTENTION_CALL_SITE: &str = "        mlx::core::fast::scaled_dot_product_attention(
            mlx_array_get_(queries),
            mlx_array_get_(keys),
            mlx_array_get_(values),
            scale,
            std::string(mask_mode),
            (mask_arr.ctx ? std::make_optional(mlx_array_get_(mask_arr))
                          : std::nullopt),
";

#[test]
fn should_apply_the_edit_to_fresh_upstream_sources() {
    let edit = &MLX_C_FORWARD_SOURCE_EDITS[0];
    let upstream_body = format!(
        "preceding context\n{find_text}\ntrailing context\n",
        find_text = edit.find
    );
    let mlx_c_directory = extracted_tree_with_target_body(&upstream_body);

    let apply_outcome = apply_forward_source_edits(&mlx_c_directory);

    assert!(
        apply_outcome.is_some(),
        "a fresh tree carrying the exact find text must edit cleanly"
    );
    let edited_body = fs::read_to_string(target_file_path(&mlx_c_directory))
        .expect("the edited file should still read");
    // Exact equality, not substring checks: this set's replacement CONTAINS
    // its find text, so "find no longer present" is not a valid expectation
    // — the edited file must be precisely the seeded body with the edit
    // applied and nothing else touched.
    assert_eq!(
        edited_body,
        format!(
            "preceding context\n{replacement_text}\ntrailing context\n",
            replacement_text = edit.replacement
        ),
        "the applied file must be exactly the seeded body with the edit applied"
    );
    let _ = fs::remove_dir_all(&mlx_c_directory);
}

#[test]
fn should_skip_idempotently_when_the_replacement_is_already_present() {
    let edit = &MLX_C_FORWARD_SOURCE_EDITS[0];
    let already_edited_body = format!(
        "preceding context\n{replacement_text}\ntrailing context\n",
        replacement_text = edit.replacement
    );
    let mlx_c_directory = extracted_tree_with_target_body(&already_edited_body);

    let apply_outcome = apply_forward_source_edits(&mlx_c_directory);

    assert!(
        apply_outcome.is_some(),
        "a retry over an already-edited tree must succeed without touching the file"
    );
    let body_after_retry =
        fs::read_to_string(target_file_path(&mlx_c_directory)).expect("the file should still read");
    assert_eq!(
        body_after_retry, already_edited_body,
        "the idempotent skip must leave the file byte-identical"
    );
    let _ = fs::remove_dir_all(&mlx_c_directory);
}

#[test]
fn should_fail_loudly_when_upstream_drifts_away_from_the_find_text() {
    let drifted_body = "the upstream call was rewritten upstream and no longer \
         carries the text this edit anchors on\n";
    let mlx_c_directory = extracted_tree_with_target_body(drifted_body);

    let apply_outcome = apply_forward_source_edits(&mlx_c_directory);

    assert!(
        apply_outcome.is_none(),
        "a drifted target must fail the build loudly instead of silently skipping"
    );
    let _ = fs::remove_dir_all(&mlx_c_directory);
}

#[test]
fn should_fail_loudly_when_the_find_text_occurs_more_than_once() {
    let edit = &MLX_C_FORWARD_SOURCE_EDITS[0];
    let duplicated_body = format!(
        "{find_text}\nsome separation\n{find_text}\n",
        find_text = edit.find
    );
    let mlx_c_directory = extracted_tree_with_target_body(&duplicated_body);

    let apply_outcome = apply_forward_source_edits(&mlx_c_directory);

    assert!(
        apply_outcome.is_none(),
        "an ambiguous target must fail the build loudly instead of editing one arbitrary site"
    );
    let _ = fs::remove_dir_all(&mlx_c_directory);
}

#[test]
fn should_handle_edits_whose_replacement_does_not_contain_the_find_text() {
    // A second shape exists in the set: edits whose replacement interrupts
    // the find text, so an applied tree shows find ZERO times rather than
    // nested inside the replacement. The real CMakeLists edit carries this
    // shape; a synthetic set drives the same counting rule through apply,
    // skip, and drift.
    let synthetic_edit = ForwardSourceEdit {
        path: "synthetic/CMakeLists.txt",
        find: "if(SYSTEM_MODE)\n  find_package(SYSTEM REQUIRED)",
        replacement: "if(SYSTEM_MODE)\n  # injected dependency resolution\n  \
                      find_package(dep REQUIRED)\n  find_package(SYSTEM REQUIRED)",
        drop_with: "nothing; this edit exists only in tests",
    };
    let synthetic_set = [synthetic_edit];
    let mlx_c_directory = std::env::temp_dir().join(format!(
        "mlx-bridge-forward-edit-shape-test-{}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .expect("the system clock should be past the Unix epoch")
            .as_nanos()
    ));
    let target_file = mlx_c_directory.join(synthetic_set[0].path);
    fs::create_dir_all(target_file.parent().expect("the path names directories"))
        .expect("the synthetic tree should create");

    // Fresh tree: applies exactly once.
    fs::write(&target_file, format!("{}\n", synthetic_set[0].find))
        .expect("the fresh target should write");
    assert!(
        apply_edit_set(&synthetic_set, &mlx_c_directory).is_some(),
        "a fresh tree carrying the exact find text must edit cleanly"
    );
    assert_eq!(
        fs::read_to_string(&target_file).expect("the edited file should read"),
        format!("{}\n", synthetic_set[0].replacement),
        "the non-containing shape must apply the full replacement"
    );

    // Applied tree: replacement once, find absent — the state that
    // previously misclassified as drift — must skip byte-identically.
    assert!(
        apply_edit_set(&synthetic_set, &mlx_c_directory).is_some(),
        "a retry over the applied non-containing form must succeed"
    );
    assert_eq!(
        fs::read_to_string(&target_file).expect("the file should still read"),
        format!("{}\n", synthetic_set[0].replacement),
        "the idempotent skip must leave the file byte-identical"
    );

    // Drifted tree: neither form present — loud failure.
    fs::write(&target_file, "upstream rewrote the block entirely\n")
        .expect("the drifted target should write");
    assert!(
        apply_edit_set(&synthetic_set, &mlx_c_directory).is_none(),
        "a drifted target must fail the build loudly"
    );
    let _ = fs::remove_dir_all(&mlx_c_directory);
}

#[test]
fn should_pass_the_default_window_size_at_the_attention_call_site() {
    let mlx_c_directory =
        extracted_tree_with_edit_body(attention_window_edit(), MLX_C_ATTENTION_CALL_SITE);

    let apply_outcome = apply_forward_source_edits(&mlx_c_directory);

    assert!(
        apply_outcome.is_some(),
        "the v0.8.0 call site must edit cleanly"
    );
    let edited_file = fs::read_to_string(mlx_c_directory.join(attention_window_edit().path))
        .expect("the edited file should still read");
    let edited_call_site = edited_file
        .split(SIBLING_EDIT_SEPARATOR)
        .next()
        .expect("the exercised section should be present");
    let argument_lines: Vec<&str> = edited_call_site.lines().map(str::trim).collect();
    // MLX v0.32.5's parameter order is queries, keys, values, scale,
    // window_size, mask_mode: the default must sit exactly between the two
    // arguments it was inserted between upstream.
    assert_eq!(argument_lines[4], "scale,");
    assert!(
        argument_lines[5].starts_with("-1,"),
        "the fifth argument must be MLX's no-window default, found {:?}",
        argument_lines[5]
    );
    assert_eq!(argument_lines[6], "std::string(mask_mode),");
    assert_eq!(
        argument_lines.len(),
        MLX_C_ATTENTION_CALL_SITE.lines().count() + 1,
        "the edit must add one line and touch nothing else"
    );
    let _ = fs::remove_dir_all(&mlx_c_directory);
}

#[test]
fn should_leave_an_already_edited_attention_call_site_unchanged() {
    // Boundary: a retry after a later build step failed sees the edited
    // tree. This entry's replacement interrupts its find text, so the
    // applied state shows the find text zero times.
    let mlx_c_directory =
        extracted_tree_with_edit_body(attention_window_edit(), MLX_C_ATTENTION_CALL_SITE);
    apply_forward_source_edits(&mlx_c_directory).expect("the first apply should succeed");
    let call_site_after_first_apply =
        fs::read_to_string(mlx_c_directory.join(attention_window_edit().path))
            .expect("the edited file should read");

    let retry_outcome = apply_forward_source_edits(&mlx_c_directory);

    assert!(retry_outcome.is_some(), "a retry must succeed");
    assert_eq!(
        fs::read_to_string(mlx_c_directory.join(attention_window_edit().path))
            .expect("the file should still read"),
        call_site_after_first_apply,
        "a retry must not insert the default a second time"
    );
    let _ = fs::remove_dir_all(&mlx_c_directory);
}

#[test]
fn should_fail_loudly_when_mlx_c_forwards_the_window_size_itself() {
    // Negative: the shape an MLX-C release that catches up would carry.
    // Editing it would pass two window sizes, so the build must stop and
    // name the entry to drop.
    let caught_up_call_site = MLX_C_ATTENTION_CALL_SITE.replace(
        "            scale,\n",
        "            scale,\n            window_size,\n",
    );
    let mlx_c_directory =
        extracted_tree_with_edit_body(attention_window_edit(), &caught_up_call_site);

    let apply_outcome = apply_forward_source_edits(&mlx_c_directory);

    assert!(
        apply_outcome.is_none(),
        "a call site that already forwards window_size must fail the build"
    );
    let _ = fs::remove_dir_all(&mlx_c_directory);
}

#[test]
fn should_include_format_in_the_mlx_c_io_header() {
    let mlx_c_directory =
        extracted_tree_with_edit_body(io_header_format_edit(), MLX_C_IO_HEADER_OPENING);

    let apply_outcome = apply_forward_source_edits(&mlx_c_directory);

    assert!(
        apply_outcome.is_some(),
        "the v0.8.0 header must edit cleanly"
    );
    let edited_header = fs::read_to_string(mlx_c_directory.join(io_header_format_edit().path))
        .expect("the edited header should still read");
    assert_eq!(
        edited_header,
        MLX_C_IO_HEADER_OPENING.replace(
            "#include <iostream>",
            "#include <format>\n#include <iostream>"
        ),
        "the edit must add exactly the one include and touch nothing else"
    );
    let _ = fs::remove_dir_all(&mlx_c_directory);
}

#[test]
fn should_leave_an_io_header_that_already_includes_format_unchanged() {
    // Boundary: this entry's replacement contains its find text, so an
    // already-edited header still matches the find text once, nested inside
    // the replacement. A retry must recognize that as applied.
    let already_edited_header = MLX_C_IO_HEADER_OPENING.replace(
        "#include <iostream>",
        "#include <format>\n#include <iostream>",
    );
    let mlx_c_directory =
        extracted_tree_with_edit_body(io_header_format_edit(), &already_edited_header);

    let apply_outcome = apply_forward_source_edits(&mlx_c_directory);

    assert!(apply_outcome.is_some(), "a retry must succeed");
    assert_eq!(
        fs::read_to_string(mlx_c_directory.join(io_header_format_edit().path))
            .expect("the file should still read"),
        already_edited_header,
        "a retry must not add the include a second time"
    );
    let _ = fs::remove_dir_all(&mlx_c_directory);
}

#[test]
fn should_fail_loudly_when_mlx_c_includes_format_in_its_own_place() {
    // Negative: an MLX-C release that fixes this itself may put the include
    // anywhere. Once the anchored block no longer matches, the build stops
    // and names the entry to drop instead of adding a second include.
    let upstream_fixed_header = MLX_C_IO_HEADER_OPENING.replace(
        "#include <streambuf>",
        "#include <format>\n#include <streambuf>",
    );
    let mlx_c_directory =
        extracted_tree_with_edit_body(io_header_format_edit(), &upstream_fixed_header);

    let apply_outcome = apply_forward_source_edits(&mlx_c_directory);

    assert!(
        apply_outcome.is_none(),
        "a header that changed its include block must fail the build"
    );
    let _ = fs::remove_dir_all(&mlx_c_directory);
}

#[test]
fn should_pass_default_state_capture_args_in_gated_delta_update() {
    let forward_edit = gated_delta_update_edit();
    let mlx_c_directory = extracted_tree_with_edit_body(forward_edit, forward_edit.find);

    assert!(apply_forward_source_edits(&mlx_c_directory).is_some());
    let edited_source = fs::read_to_string(mlx_c_directory.join(forward_edit.path))
        .expect("the edited fast.cpp should read");
    assert!(edited_source.contains(forward_edit.replacement));
    assert!(apply_forward_source_edits(&mlx_c_directory).is_some());
    assert_eq!(
        fs::read_to_string(mlx_c_directory.join(forward_edit.path)).unwrap(),
        edited_source
    );
    let _ = fs::remove_dir_all(&mlx_c_directory);
}

#[test]
fn should_fail_loudly_when_gated_delta_update_forwards_state_at_itself() {
    let forward_edit = gated_delta_update_edit();
    let caught_up = forward_edit.find.replace(
        "mlx_stream_get_(s)));",
        "state_at, intermediate_states, mlx_stream_get_(s)));",
    );
    let mlx_c_directory = extracted_tree_with_edit_body(forward_edit, &caught_up);

    assert!(apply_forward_source_edits(&mlx_c_directory).is_none());
    let _ = fs::remove_dir_all(&mlx_c_directory);
}

#[test]
fn should_pass_default_global_scale_in_quantized_matmul() {
    let forward_edit = quantized_matmul_edit();
    let mlx_c_directory = extracted_tree_with_edit_body(forward_edit, forward_edit.find);

    assert!(apply_forward_source_edits(&mlx_c_directory).is_some());
    let edited_source = fs::read_to_string(mlx_c_directory.join(forward_edit.path))
        .expect("the edited ops.cpp should read");
    assert_eq!(edited_source, forward_edit.replacement);
    assert!(apply_forward_source_edits(&mlx_c_directory).is_some());
    assert_eq!(
        fs::read_to_string(mlx_c_directory.join(forward_edit.path)).unwrap(),
        edited_source
    );
    let _ = fs::remove_dir_all(&mlx_c_directory);
}

#[test]
fn should_fail_loudly_when_quantized_matmul_forwards_global_scale_itself() {
    let forward_edit = quantized_matmul_edit();
    let caught_up = forward_edit.find.replace(
        "mlx_stream_get_(s)));",
        "global_scale, mlx_stream_get_(s)));",
    );
    let mlx_c_directory = extracted_tree_with_edit_body(forward_edit, &caught_up);

    assert!(apply_forward_source_edits(&mlx_c_directory).is_none());
    let _ = fs::remove_dir_all(&mlx_c_directory);
}
