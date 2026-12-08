//! Turns a Studio-generated `model-parameters/model_metadata.h` into the Rust constants
//! that `src/model_metadata.rs` exposes.
//!
//! This lives outside `build.rs` for two reasons:
//!
//! * `build.rs` refuses to run without a model in `model/`, so building the
//!   `edge-impulse-ffi-rs` package - and with it any test target - needs one. The tests below
//!   are compiled by the `ei-build-support-tests` crate instead
//!   (`cargo test -p ei-build-support-tests`), while `build.rs` includes this file with
//!   `#[path]`. It stays outside that nested package because cargo would otherwise leave it
//!   out of the `edge-impulse-ffi-rs` package archive.
//! * it must only depend on `std`, so it stays cheap to compile and to test.
//!
//! The header is a real C header, so the parser has to cope with whatever Studio emits:
//! arbitrary whitespace between the macro name and its value, `//` and `/* */` comments
//! (multi-line ones included, and comment markers inside string literals are left alone),
//! aliases of other macros and simple arithmetic such as
//! `(EI_CLASSIFIER_RAW_SAMPLE_COUNT * EI_CLASSIFIER_RAW_SAMPLES_PER_FRAME)`.

use std::collections::HashMap;

/// Constants that `edge-impulse-runner-rs` (and therefore every plugin built on top of it)
/// reads from `edge_impulse_ffi_rs::model_metadata`.
///
/// `build.rs` fails when one of these cannot be resolved: dropping it instead only moves the
/// failure to the dependent crate, where it shows up as a `cannot find value ...` error that
/// says nothing about `model_metadata.h`, or - worse - silently changes a value (an
/// unresolvable `EI_CLASSIFIER_RAW_SAMPLE_COUNT` used to turn `EI_CLASSIFIER_SLICE_SIZE`
/// into 0).
pub const REQUIRED_CONSTANTS: &[&str] = &[
    "EI_CLASSIFIER_FREQUENCY",
    "EI_CLASSIFIER_HAS_ANOMALY",
    "EI_CLASSIFIER_INFERENCING_ENGINE",
    "EI_CLASSIFIER_INPUT_FRAMES",
    "EI_CLASSIFIER_INPUT_HEIGHT",
    "EI_CLASSIFIER_INPUT_WIDTH",
    "EI_CLASSIFIER_INTERVAL_MS",
    "EI_CLASSIFIER_LABEL_COUNT",
    "EI_CLASSIFIER_NN_INPUT_FRAME_SIZE",
    "EI_CLASSIFIER_OBJECT_DETECTION",
    "EI_CLASSIFIER_OBJECT_TRACKING_ENABLED",
    "EI_CLASSIFIER_PROJECT_DEPLOY_VERSION",
    "EI_CLASSIFIER_PROJECT_ID",
    "EI_CLASSIFIER_PROJECT_NAME",
    "EI_CLASSIFIER_PROJECT_OWNER",
    "EI_CLASSIFIER_RAW_SAMPLE_COUNT",
    "EI_CLASSIFIER_RAW_SAMPLES_PER_FRAME",
    "EI_CLASSIFIER_SENSOR",
    "EI_CLASSIFIER_SLICE_SIZE",
];

/// Environment variable that turns a missing [`REQUIRED_CONSTANTS`] entry from a build failure
/// into a warning. `build.rs` must pair this with
/// `cargo:rerun-if-env-changed=EI_ALLOW_MISSING_METADATA_CONSTANTS`, otherwise flipping it back
/// off would reuse the cached - unvalidated - build.
pub const ALLOW_MISSING_CONSTANTS_ENV: &str = "EI_ALLOW_MISSING_METADATA_CONSTANTS";

/// Whether [`ALLOW_MISSING_CONSTANTS_ENV`] is switched on. Unset, empty, `0` and `false` all
/// keep the check enabled.
pub fn allow_missing_constants(value: Option<&str>) -> bool {
    !matches!(
        value.unwrap_or("").trim().to_ascii_lowercase().as_str(),
        "" | "0" | "false" | "no"
    )
}

/// The generated `src/model_metadata.rs`, plus whatever we had to skip.
#[derive(Debug)]
pub struct GeneratedMetadata {
    /// Contents of `src/model_metadata.rs`.
    pub source: String,
    /// `name = value` of every macro we could not turn into a constant. Typically these are
    /// aliases of macros that live in `ei_constants.h` rather than in `model_metadata.h`.
    pub unresolved: Vec<String>,
    /// Entries of [`REQUIRED_CONSTANTS`] that the header does not define, or whose value we
    /// could not resolve.
    pub missing_required: Vec<String>,
}

/// Drops `//` and `/* */` comments from a header, keeping line structure intact so that the
/// result can still be read line by line.
///
/// Comment markers inside string literals are kept (project names may contain them), block
/// comments are replaced by a single space so that they still separate tokens, and block
/// comments spanning lines blank out every line they cover - a `#define` commented out that way
/// must not turn into a constant. An unterminated block comment swallows the rest of the
/// header, as it does in C.
pub fn strip_comments(source: &str) -> String {
    let chars: Vec<char> = source.chars().collect();
    let mut out = String::with_capacity(source.len());
    let mut i = 0;
    let mut in_string = false;
    let mut in_block_comment = false;

    while i < chars.len() {
        let c = chars[i];

        if in_block_comment {
            if c == '*' && chars.get(i + 1) == Some(&'/') {
                in_block_comment = false;
                out.push(' ');
                i += 2;
                continue;
            }
            if c == '\n' {
                out.push('\n');
            }
            i += 1;
            continue;
        }

        if in_string {
            out.push(c);
            if c == '\\' && i + 1 < chars.len() {
                out.push(chars[i + 1]);
                i += 2;
                continue;
            }
            // String literals do not span lines in these headers.
            if c == '"' || c == '\n' {
                in_string = false;
            }
            i += 1;
            continue;
        }

        if c == '"' {
            in_string = true;
            out.push(c);
            i += 1;
            continue;
        }
        if c == '/' && chars.get(i + 1) == Some(&'/') {
            // Skip to the newline, which the next iteration keeps.
            while i < chars.len() && chars[i] != '\n' {
                i += 1;
            }
            continue;
        }
        if c == '/' && chars.get(i + 1) == Some(&'*') {
            in_block_comment = true;
            i += 2;
            continue;
        }

        out.push(c);
        i += 1;
    }

    out
}

/// Parses a single `#define NAME VALUE` line into `(name, value)`. Returns `None` for anything
/// else: other preprocessor directives, value-less and function-like macros.
///
/// Comments on the line itself are stripped. Multi-line block comments cannot be detected from
/// a single line, so callers that read a whole header must run it through [`strip_comments`]
/// first, like [`generate_model_metadata`] does.
pub fn parse_define(line: &str) -> Option<(String, String)> {
    let line = strip_comments(line);
    let rest = line.trim_start().strip_prefix("#define")?;
    if !rest.starts_with(char::is_whitespace) {
        return None;
    }

    let rest = rest.trim_start();
    let name_end = rest
        .find(char::is_whitespace)
        .unwrap_or_else(|| rest.trim_end().len());
    let (name, value) = rest.split_at(name_end);
    let value = value.trim();

    // Function-like macros (`#define FOO(x) ...`) and value-less ones (include guards) are not
    // constants.
    if name.is_empty() || name.contains('(') || value.is_empty() {
        return None;
    }

    Some((name.to_string(), value.to_string()))
}

/// Follows a chain of macro aliases until it hits a literal value.
fn resolve(name: &str, emitted: &HashMap<String, String>) -> Option<String> {
    let mut current = name;
    for _ in 0..10 {
        let val = emitted.get(current)?;
        if is_literal(val) {
            return Some(val.clone());
        }
        current = val;
    }
    None
}

fn is_literal(val: &str) -> bool {
    (val.starts_with('"') && val.ends_with('"'))
        || val.parse::<i32>().is_ok()
        || val.parse::<f32>().is_ok()
}

/// Resolves a single token - an integer literal or a macro alias of one - to an integer.
fn int_token(token: &str, emitted: &HashMap<String, String>) -> Option<i64> {
    let token = token.trim();
    if let Ok(num) = token.parse::<i64>() {
        return Some(num);
    }
    resolve(token, emitted)?.parse::<i64>().ok()
}

/// Evaluates the integer expressions Studio puts in the header, e.g.
/// `(EI_CLASSIFIER_RAW_SAMPLE_COUNT * EI_CLASSIFIER_RAW_SAMPLES_PER_FRAME)`. Supports `+ - * /`
/// over integer literals and macro aliases, with parentheses.
fn eval_int_expr(expr: &str, emitted: &HashMap<String, String>) -> Option<i64> {
    let expr = strip_outer_parens(expr.trim());
    if !expr.is_ascii() {
        return None;
    }
    if let Some(num) = int_token(expr, emitted) {
        return Some(num);
    }

    let bytes = expr.as_bytes();
    // `+ -` bind loosest, so split on those first; scan right to left for left associativity.
    for operators in [b"+-".as_slice(), b"*/".as_slice()] {
        let mut depth = 0usize;
        for i in (1..bytes.len()).rev() {
            match bytes[i] {
                b')' => depth += 1,
                b'(' => depth = depth.saturating_sub(1),
                _ => {}
            }
            if depth != 0 || !operators.contains(&bytes[i]) {
                continue;
            }
            let lhs = eval_int_expr(&expr[..i], emitted);
            let rhs = eval_int_expr(&expr[i + 1..], emitted);
            let (lhs, rhs) = match (lhs, rhs) {
                (Some(lhs), Some(rhs)) => (lhs, rhs),
                // Not a binary operator here after all (e.g. a negative literal); keep looking.
                _ => continue,
            };
            return match bytes[i] {
                b'+' => lhs.checked_add(rhs),
                b'-' => lhs.checked_sub(rhs),
                b'*' => lhs.checked_mul(rhs),
                b'/' => lhs.checked_div(rhs),
                _ => None,
            };
        }
    }

    None
}

fn strip_outer_parens(expr: &str) -> &str {
    let mut expr = expr.trim();
    while let Some(inner) = expr.strip_prefix('(').and_then(|e| e.strip_suffix(')')) {
        // Only strip if the parentheses actually wrap the whole expression, i.e. `(a) * (b)`
        // must stay as it is.
        let mut depth = 0usize;
        let balanced = inner.bytes().all(|b| {
            match b {
                b'(' => depth += 1,
                b')' => {
                    if depth == 0 {
                        return false;
                    }
                    depth -= 1;
                }
                _ => {}
            }
            true
        });
        if !balanced || depth != 0 {
            break;
        }
        expr = inner.trim();
    }
    expr
}

/// Rust type and literal for a resolved macro value, or `None` when the value has no Rust
/// constant equivalent (`inf`, `NaN`, ...).
fn const_literal(value: &str) -> Option<(&'static str, String)> {
    if value.starts_with('"') && value.ends_with('"') {
        return Some(("&str", value.to_string()));
    }
    if let Ok(num) = value.parse::<i64>() {
        // Most constants are used as sizes; only emit i32 when the value cannot be a usize.
        let ty = if num < 0 { "i32" } else { "usize" };
        return Some((ty, num.to_string()));
    }
    if let Ok(num) = value.parse::<f32>() {
        // Debug keeps the fractional part, Display does not: `pub const X: f32 = 100;` is a
        // type error, while `100.0` is not.
        return num.is_finite().then(|| ("f32", format!("{num:?}")));
    }
    None
}

/// Emits `pub const NAME: TYPE = VALUE;` and returns the literal it used. Returns `None`
/// without writing anything when [`const_literal`] cannot represent the value.
fn push_const(out: &mut String, name: &str, value: &str) -> Option<String> {
    let (ty, literal) = const_literal(value)?;
    out.push_str(&format!("pub const {name}: {ty} = {literal};\n"));
    Some(literal)
}

/// Generates the contents of `src/model_metadata.rs` from a `model_metadata.h`.
pub fn generate_model_metadata(header: &str) -> GeneratedMetadata {
    let mut out = String::from("// This file is @generated by build.rs. Do not edit manually.\n");
    out.push_str("// Model metadata constants extracted from model_metadata.h\n\n");

    // Comments first: a block comment can span lines, so this cannot be done per line below.
    let header = strip_comments(header);

    // First pass: collect the macros we care about. The header redefines some of them inside
    // `#if` blocks that we do not evaluate, so the first definition wins.
    let mut raw_defs: Vec<(String, String)> = Vec::new();
    let mut seen: HashMap<String, ()> = HashMap::new();
    for line in header.lines() {
        let Some((name, value)) = parse_define(line) else {
            continue;
        };
        if !(name.starts_with("EI_CLASSIFIER_") || name.starts_with("EI_ANOMALY_TYPE_")) {
            continue;
        }
        if seen.insert(name.clone(), ()).is_some() {
            continue;
        }
        raw_defs.push((name, value));
    }

    // Second pass: resolve values against the constants emitted so far and write them out.
    let mut emitted: HashMap<String, String> = HashMap::new();
    let mut unresolved: Vec<String> = Vec::new();

    for (name, val) in &raw_defs {
        // Type aliases (e.g. `EI_CLASSIFIER_DSP_AXES_INDEX_TYPE uint8_t`) are not constants.
        if val == "uint8_t" || val == "bool" || val == "size_t" {
            continue;
        }

        // `sensor()` in edge-impulse-runner-rs is an i32, so this one is never a usize.
        if name == "EI_CLASSIFIER_SENSOR" {
            match eval_int_expr(val, &emitted).and_then(|num| i32::try_from(num).ok()) {
                Some(num) => {
                    out.push_str(&format!("pub const {}: i32 = {};\n", name, num));
                    emitted.insert(name.clone(), num.to_string());
                }
                None => {
                    out.push_str(&format!(
                        "// Could not resolve EI_CLASSIFIER_SENSOR as i32: {}\n",
                        val
                    ));
                    unresolved.push(format!("{} = {}", name, val));
                }
            }
            continue;
        }

        // String, integer and float literals.
        if let Some(literal) = push_const(&mut out, name, val) {
            emitted.insert(name.clone(), literal);
            continue;
        }

        // Aliases of other macros and integer expressions over them.
        if let Some(num) = eval_int_expr(val, &emitted) {
            if let Some(literal) = push_const(&mut out, name, &num.to_string()) {
                emitted.insert(name.clone(), literal);
                continue;
            }
        }

        // Aliases of string/float macros.
        if let Some(resolved) = resolve(val, &emitted) {
            if let Some(literal) = push_const(&mut out, name, &resolved) {
                emitted.insert(name.clone(), literal);
                continue;
            }
        }

        // `EI_CLASSIFIER_RESIZE_MODE` is usually an alias of one of the RESIZE_* macros, which
        // live in ei_constants.h and therefore did not resolve above. Emit the alias so the
        // real per-model mode reaches Rust (the fallbacks below define the RESIZE_* constants).
        // Numeric resize modes are handled by the literal/expression branches above.
        if name == "EI_CLASSIFIER_RESIZE_MODE" {
            const RESIZE_MODES: &[&str] = &[
                "EI_CLASSIFIER_RESIZE_NONE",
                "EI_CLASSIFIER_RESIZE_FIT_SHORTEST",
                "EI_CLASSIFIER_RESIZE_FIT_LONGEST",
                "EI_CLASSIFIER_RESIZE_SQUASH",
            ];
            let target = if RESIZE_MODES.contains(&val.as_str()) {
                val.clone()
            } else {
                unresolved.push(format!(
                    "{name} = {val} (unrecognized resize mode, defaulting to EI_CLASSIFIER_RESIZE_SQUASH)"
                ));
                "EI_CLASSIFIER_RESIZE_SQUASH".to_string()
            };
            out.push_str(&format!(
                "pub const EI_CLASSIFIER_RESIZE_MODE: usize = {target};\n"
            ));
            emitted.insert(name.clone(), target);
            continue;
        }

        out.push_str(&format!("// Could not resolve: {} = {}\n", name, val));
        unresolved.push(format!("{} = {}", name, val));
    }

    // Constants that the generated code references but that live in ei_constants.h.
    for (name, value) in [
        ("EI_CLASSIFIER_RESIZE_NONE", 0),
        ("EI_CLASSIFIER_RESIZE_FIT_SHORTEST", 1),
        ("EI_CLASSIFIER_RESIZE_FIT_LONGEST", 2),
        ("EI_CLASSIFIER_RESIZE_SQUASH", 3),
        ("EI_CLASSIFIER_LAST_LAYER_YOLOV5", 0),
    ] {
        if !emitted.contains_key(name) {
            out.push_str(&format!("pub const {}: usize = {};\n", name, value));
        }
    }

    let missing_required = REQUIRED_CONSTANTS
        .iter()
        .filter(|name| !emitted.contains_key(**name))
        .map(|name| (*name).to_string())
        .collect();

    GeneratedMetadata {
        source: out,
        unresolved,
        missing_required,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Trimmed down version of what Studio generates, with every shape the parser has to
    /// handle: padded values, aliases, expressions, strings and floats.
    fn header() -> String {
        [
            "#ifndef _EI_CLASSIFIER_MODEL_METADATA_H_",
            "#define _EI_CLASSIFIER_MODEL_METADATA_H_",
            "#define EI_CLASSIFIER_TFLITE                     2",
            "#define EI_CLASSIFIER_SENSOR_CAMERA              3",
            "#define EI_ANOMALY_TYPE_UNKNOWN                  0",
            "#define EI_CLASSIFIER_PROJECT_ID                 1337",
            "#define EI_CLASSIFIER_PROJECT_OWNER              \"Edge Impulse\"",
            "#define EI_CLASSIFIER_PROJECT_NAME               \"Continuous gestures\"",
            "#define EI_CLASSIFIER_PROJECT_DEPLOY_VERSION     7",
            "#define EI_CLASSIFIER_NN_INPUT_FRAME_SIZE        9216",
            "// note a sample is 1 value from EVERY channel",
            "#define EI_CLASSIFIER_RAW_SAMPLE_COUNT           9216",
            "// aka total number of input axes/channels",
            "#define EI_CLASSIFIER_RAW_SAMPLES_PER_FRAME      1",
            "#define EI_CLASSIFIER_DSP_INPUT_FRAME_SIZE       (EI_CLASSIFIER_RAW_SAMPLE_COUNT * EI_CLASSIFIER_RAW_SAMPLES_PER_FRAME)",
            "#define EI_CLASSIFIER_INPUT_WIDTH                96",
            "#define EI_CLASSIFIER_INPUT_HEIGHT               96",
            "#define EI_CLASSIFIER_RESIZE_MODE                EI_CLASSIFIER_RESIZE_FIT_SHORTEST",
            "#define EI_CLASSIFIER_INPUT_FRAMES               1",
            "#define EI_CLASSIFIER_INTERVAL_MS                1",
            "#define EI_CLASSIFIER_LABEL_COUNT                5",
            "#define EI_CLASSIFIER_FREQUENCY                  0",
            "#define EI_CLASSIFIER_SENSOR                     EI_CLASSIFIER_SENSOR_CAMERA",
            "#define EI_CLASSIFIER_FUSION_AXES_STRING         \"accX + accY + accZ\"",
            "#define EI_CLASSIFIER_HAS_ANOMALY                EI_ANOMALY_TYPE_UNKNOWN",
            "#define EI_CLASSIFIER_THRESHOLD                  0.5",
            "#define EI_CLASSIFIER_INFERENCING_ENGINE         EI_CLASSIFIER_TFLITE",
            "#define EI_CLASSIFIER_OBJECT_DETECTION           1",
            "#define EI_CLASSIFIER_OBJECT_TRACKING_ENABLED    0",
            "#define EI_CLASSIFIER_OBJECT_DETECTION_LAST_LAYER EI_CLASSIFIER_LAST_LAYER_FOMO",
            "#define EI_CLASSIFIER_DSP_AXES_INDEX_TYPE        uint8_t",
            "#ifndef EI_CLASSIFIER_SLICES_PER_MODEL_WINDOW",
            "#define EI_CLASSIFIER_SLICES_PER_MODEL_WINDOW    4",
            "#endif",
            "#define EI_CLASSIFIER_SLICE_SIZE                 (EI_CLASSIFIER_RAW_SAMPLE_COUNT / EI_CLASSIFIER_SLICES_PER_MODEL_WINDOW)",
        ]
        .join("\n")
    }

    fn generate(header: &str) -> GeneratedMetadata {
        let generated = generate_model_metadata(header);
        assert!(
            generated.missing_required.is_empty(),
            "missing required constants: {:?}",
            generated.missing_required
        );
        assert_compiles(&generated.source);
        generated
    }

    /// The generated module is only useful if rustc accepts it, and getting a literal subtly
    /// wrong (`pub const X: f32 = 100;`) is easy, so compile every generated module we test.
    fn assert_compiles(source: &str) {
        let dir = std::env::temp_dir().join(format!(
            "ei-model-metadata-{}-{:?}",
            std::process::id(),
            std::thread::current().id()
        ));
        std::fs::create_dir_all(&dir).expect("failed to create temp dir");
        let path = dir.join("model_metadata.rs");
        std::fs::write(&path, source).expect("failed to write generated source");

        let output = std::process::Command::new(std::env::var("RUSTC").unwrap_or("rustc".into()))
            .args([
                "--edition",
                "2021",
                "--crate-type",
                "lib",
                "--emit",
                "metadata",
            ])
            .arg("--out-dir")
            .arg(&dir)
            .arg(&path)
            .output()
            .expect("failed to run rustc");

        let _ = std::fs::remove_dir_all(&dir);
        assert!(
            output.status.success(),
            "generated source does not compile:\n{}\n{}",
            String::from_utf8_lossy(&output.stderr),
            source
        );
    }

    #[test]
    fn parses_the_studio_header() {
        let generated = generate(&header());
        for expected in [
            "pub const EI_CLASSIFIER_PROJECT_ID: usize = 1337;\n",
            "pub const EI_CLASSIFIER_PROJECT_NAME: &str = \"Continuous gestures\";\n",
            "pub const EI_CLASSIFIER_RAW_SAMPLE_COUNT: usize = 9216;\n",
            "pub const EI_CLASSIFIER_RAW_SAMPLES_PER_FRAME: usize = 1;\n",
            "pub const EI_CLASSIFIER_LABEL_COUNT: usize = 5;\n",
            "pub const EI_CLASSIFIER_THRESHOLD: f32 = 0.5;\n",
            "pub const EI_CLASSIFIER_FUSION_AXES_STRING: &str = \"accX + accY + accZ\";\n",
            "pub const EI_CLASSIFIER_HAS_ANOMALY: usize = 0;\n",
            "pub const EI_CLASSIFIER_INFERENCING_ENGINE: usize = 2;\n",
            // the sensor is an i32 because edge-impulse-runner-rs reads it as one
            "pub const EI_CLASSIFIER_SENSOR: i32 = 3;\n",
            "pub const EI_CLASSIFIER_RESIZE_MODE: usize = EI_CLASSIFIER_RESIZE_FIT_SHORTEST;\n",
        ] {
            assert!(
                generated.source.contains(expected),
                "missing {expected:?} in:\n{}",
                generated.source
            );
        }
        // Type aliases are not constants, and macros defined elsewhere are reported but do not
        // fail the build.
        assert!(!generated
            .source
            .contains("EI_CLASSIFIER_DSP_AXES_INDEX_TYPE"));
        assert_eq!(
            generated.unresolved,
            vec![
                "EI_CLASSIFIER_OBJECT_DETECTION_LAST_LAYER = EI_CLASSIFIER_LAST_LAYER_FOMO"
                    .to_string()
            ]
        );
    }

    /// The regression that broke every GStreamer/IMSDK deployment: Studio added a trailing
    /// comment to the macro and the value stopped parsing as a number.
    #[test]
    fn ignores_trailing_comments() {
        let header = header()
            .replace(
                "#define EI_CLASSIFIER_RAW_SAMPLE_COUNT           9216",
                "#define EI_CLASSIFIER_RAW_SAMPLE_COUNT           9216 // note a sample is 1 value from EVERY channel",
            )
            .replace(
                "#define EI_CLASSIFIER_RAW_SAMPLES_PER_FRAME      1",
                "#define EI_CLASSIFIER_RAW_SAMPLES_PER_FRAME      1 /* axes */",
            )
            .replace(
                "#define EI_CLASSIFIER_LABEL_COUNT                5",
                "#define\tEI_CLASSIFIER_LABEL_COUNT\t\t5\t// tabs, too",
            );
        let generated = generate(&header);
        assert!(generated
            .source
            .contains("pub const EI_CLASSIFIER_RAW_SAMPLE_COUNT: usize = 9216;\n"));
        assert!(generated
            .source
            .contains("pub const EI_CLASSIFIER_RAW_SAMPLES_PER_FRAME: usize = 1;\n"));
        assert!(generated
            .source
            .contains("pub const EI_CLASSIFIER_LABEL_COUNT: usize = 5;\n"));
    }

    #[test]
    fn keeps_comment_markers_inside_strings() {
        let header = header().replace(
            "\"Continuous gestures\"",
            "\"Gestures // not a comment /* either */\"",
        );
        let generated = generate(&header);
        assert!(generated.source.contains(
            "pub const EI_CLASSIFIER_PROJECT_NAME: &str = \"Gestures // not a comment /* either */\";\n"
        ));
    }

    #[test]
    fn folds_integer_expressions() {
        let generated = generate(&header());
        assert!(generated
            .source
            .contains("pub const EI_CLASSIFIER_DSP_INPUT_FRAME_SIZE: usize = 9216;\n"));
        assert!(generated
            .source
            .contains("pub const EI_CLASSIFIER_SLICE_SIZE: usize = 2304;\n"));
    }

    /// Dropping a required constant used to produce a `cannot find value ...` error in
    /// edge-impulse-runner-rs, and a silent `EI_CLASSIFIER_SLICE_SIZE = 0`. It is reported so
    /// that build.rs can fail with the macro names instead.
    #[test]
    fn reports_missing_required_constants() {
        let header = header().replace("#define EI_CLASSIFIER_RAW_SAMPLE_COUNT           9216", "");
        let generated = generate_model_metadata(&header);
        // The module itself stays valid Rust; build.rs is what refuses to use it.
        assert_compiles(&generated.source);
        assert_eq!(
            generated.missing_required,
            vec![
                "EI_CLASSIFIER_RAW_SAMPLE_COUNT".to_string(),
                "EI_CLASSIFIER_SLICE_SIZE".to_string(),
            ]
        );
        assert!(!generated
            .source
            .contains("EI_CLASSIFIER_SLICE_SIZE: usize = 0"));
    }

    /// `#define EI_CLASSIFIER_RESIZE_MODE 1` has to keep its value: resolving it to SQUASH
    /// would silently change how images are preprocessed.
    #[test]
    fn keeps_numeric_resize_modes() {
        for (value, expected) in [
            ("1", "pub const EI_CLASSIFIER_RESIZE_MODE: usize = 1;\n"),
            ("0", "pub const EI_CLASSIFIER_RESIZE_MODE: usize = 0;\n"),
            (
                "EI_CLASSIFIER_RESIZE_FIT_LONGEST",
                "pub const EI_CLASSIFIER_RESIZE_MODE: usize = EI_CLASSIFIER_RESIZE_FIT_LONGEST;\n",
            ),
        ] {
            let header = header().replace(
                "#define EI_CLASSIFIER_RESIZE_MODE                EI_CLASSIFIER_RESIZE_FIT_SHORTEST",
                &format!("#define EI_CLASSIFIER_RESIZE_MODE                {value} // resize"),
            );
            let generated = generate(&header);
            assert!(
                generated.source.contains(expected),
                "missing {expected:?} for resize mode {value:?} in:\n{}",
                generated.source
            );
            assert!(!generated
                .unresolved
                .iter()
                .any(|u| u.starts_with("EI_CLASSIFIER_RESIZE_MODE")));
        }
    }

    #[test]
    fn falls_back_to_squash_for_unknown_resize_modes() {
        let header = header().replace(
            "EI_CLASSIFIER_RESIZE_FIT_SHORTEST",
            "EI_CLASSIFIER_RESIZE_SOMETHING_NEW",
        );
        let generated = generate(&header);
        assert!(generated.source.contains(
            "pub const EI_CLASSIFIER_RESIZE_MODE: usize = EI_CLASSIFIER_RESIZE_SQUASH;\n"
        ));
        assert!(generated.unresolved.iter().any(|u| u.contains(
            "EI_CLASSIFIER_RESIZE_MODE = EI_CLASSIFIER_RESIZE_SOMETHING_NEW (unrecognized"
        )));
    }

    /// `f32` constants need a fractional part - `pub const X: f32 = 100;` does not compile.
    #[test]
    fn keeps_float_values_valid() {
        let header = format!(
            "{}\n#define EI_CLASSIFIER_CUSTOM_HZ                  100.0 // Hz\n#define EI_CLASSIFIER_CUSTOM_INTERVAL            16.666666666666668\n#define EI_CLASSIFIER_CUSTOM_LEADING_DOT         .5\n#define EI_CLASSIFIER_CUSTOM_ALIAS               EI_CLASSIFIER_CUSTOM_HZ\n",
            header()
        );
        let generated = generate(&header);
        assert!(generated
            .source
            .contains("pub const EI_CLASSIFIER_CUSTOM_HZ: f32 = 100.0;\n"));
        assert!(generated
            .source
            .contains("pub const EI_CLASSIFIER_CUSTOM_ALIAS: f32 = 100.0;\n"));
        // Values are normalized through f32, which is what the constants are typed as.
        assert!(generated
            .source
            .contains("pub const EI_CLASSIFIER_CUSTOM_INTERVAL: f32 = 16.666666;\n"));
        // `.5` is a C float literal but not a Rust one.
        assert!(generated
            .source
            .contains("pub const EI_CLASSIFIER_CUSTOM_LEADING_DOT: f32 = 0.5;\n"));
    }

    /// `NaN`/`inf` parse as floats but are not Rust literals, so they must not be emitted.
    #[test]
    fn skips_values_without_a_rust_literal() {
        let header = format!(
            "{}\n#define EI_CLASSIFIER_CUSTOM_NAN                 NaN\n#define EI_CLASSIFIER_CUSTOM_INF                 inf\n",
            header()
        );
        let generated = generate(&header);
        assert!(!generated
            .source
            .contains("pub const EI_CLASSIFIER_CUSTOM_NAN"));
        assert!(!generated
            .source
            .contains("pub const EI_CLASSIFIER_CUSTOM_INF"));
        assert!(generated
            .unresolved
            .contains(&"EI_CLASSIFIER_CUSTOM_NAN = NaN".to_string()));
        assert!(generated
            .unresolved
            .contains(&"EI_CLASSIFIER_CUSTOM_INF = inf".to_string()));
    }

    /// build.rs pairs this with `cargo:rerun-if-env-changed`, so that going from permissive
    /// back to strict re-runs the validation instead of reusing the cached build.
    #[test]
    fn override_is_off_unless_explicitly_set() {
        assert!(!allow_missing_constants(None));
        assert!(!allow_missing_constants(Some("")));
        assert!(!allow_missing_constants(Some("0")));
        assert!(!allow_missing_constants(Some("false")));
        assert!(allow_missing_constants(Some("1")));
        assert!(allow_missing_constants(Some("true")));
    }

    #[test]
    fn parses_negative_and_padded_values() {
        let header = format!(
            "{}\n#define EI_CLASSIFIER_CUSTOM_NEGATIVE            -1\n#define EI_CLASSIFIER_CUSTOM_PADDED      \t  42  ",
            header()
        );
        let generated = generate(&header);
        assert!(generated
            .source
            .contains("pub const EI_CLASSIFIER_CUSTOM_NEGATIVE: i32 = -1;\n"));
        assert!(generated
            .source
            .contains("pub const EI_CLASSIFIER_CUSTOM_PADDED: usize = 42;\n"));
    }

    #[test]
    fn first_definition_wins() {
        // The header redefines the engine inside an `#if` block we do not evaluate.
        let header = format!(
            "{}\n#undef EI_CLASSIFIER_INFERENCING_ENGINE\n#define EI_CLASSIFIER_INFERENCING_ENGINE 4\n",
            header()
        );
        let generated = generate(&header);
        assert!(generated
            .source
            .contains("pub const EI_CLASSIFIER_INFERENCING_ENGINE: usize = 2;\n"));
    }

    #[test]
    fn skips_non_constant_defines() {
        assert_eq!(
            parse_define("#define _EI_CLASSIFIER_MODEL_METADATA_H_"),
            None
        );
        assert_eq!(parse_define("#define EI_FOO(x) ((x) + 1)"), None);
        assert_eq!(parse_define("#include <stdint.h>"), None);
        assert_eq!(
            parse_define("#define EI_A 1 // c"),
            Some(("EI_A".to_string(), "1".to_string()))
        );
    }

    #[test]
    fn strips_comments_outside_strings_only() {
        assert_eq!(strip_comments("1 // two").trim(), "1");
        assert_eq!(strip_comments("1 /* two */ 3").trim(), "1   3");
        assert_eq!(strip_comments("1 /* unterminated").trim(), "1");
        assert_eq!(strip_comments("\"a // b\"").trim(), "\"a // b\"");
        assert_eq!(strip_comments("\"a \\\" // b\"").trim(), "\"a \\\" // b\"");
    }

    /// A `//` comment ends at its newline, and a block comment keeps the lines it spans (as
    /// empty ones) so that the result can still be read line by line.
    #[test]
    fn strips_comments_across_lines() {
        // The closing `*/` leaves a space behind, so that it still separates tokens.
        assert_eq!(
            strip_comments("a // one\nb /* two\nthree */ c\nd"),
            "a \nb \n  c\nd"
        );
        assert_eq!(strip_comments("a\n/* b\nc").lines().count(), 2);
    }

    /// A macro commented out with a block comment must not become a constant, no matter which
    /// line of the comment it sits on.
    #[test]
    fn ignores_defines_inside_block_comments() {
        let header = header().replace(
            "#define EI_CLASSIFIER_LABEL_COUNT                5",
            "#define EI_CLASSIFIER_LABEL_COUNT                5\n/*\n#define EI_CLASSIFIER_LABEL_COUNT                11\n#define EI_CLASSIFIER_COMMENTED_OUT             7\n*/",
        );
        let generated = generate(&header);
        assert!(generated
            .source
            .contains("pub const EI_CLASSIFIER_LABEL_COUNT: usize = 5;\n"));
        assert!(!generated.source.contains("EI_CLASSIFIER_COMMENTED_OUT"));
        assert!(!generated.source.contains("11"));
    }

    /// Defines surrounding a multi-line comment are still picked up, including one that shares
    /// a line with the start of the comment.
    #[test]
    fn keeps_defines_around_block_comments() {
        let header = format!(
            "{}\n#define EI_CLASSIFIER_CUSTOM_BEFORE            1 /* explanation\n   continued */\n#define EI_CLASSIFIER_CUSTOM_AFTER             2\n",
            header()
        );
        let generated = generate(&header);
        assert!(generated
            .source
            .contains("pub const EI_CLASSIFIER_CUSTOM_BEFORE: usize = 1;\n"));
        assert!(generated
            .source
            .contains("pub const EI_CLASSIFIER_CUSTOM_AFTER: usize = 2;\n"));
    }
}
