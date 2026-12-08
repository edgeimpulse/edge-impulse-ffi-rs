//! Compiles the build script helpers from `../build_support` (which `build.rs` includes with
//! `#[path]`) so that `cargo test -p ei-build-support-tests` can run their tests.

#[path = "../../build_support/model_metadata.rs"]
pub mod model_metadata;

/// Checks that everything `build.rs` includes with `#[path]` also ends up in the
/// `edge-impulse-ffi-rs` package archive.
#[cfg(test)]
mod packaging {
    use std::path::{Path, PathBuf};

    fn repo_root() -> PathBuf {
        let root = Path::new(env!("CARGO_MANIFEST_DIR"))
            .parent()
            .expect("this crate must be nested in the edge-impulse-ffi-rs repository")
            .to_path_buf();
        assert!(
            root.join("build.rs").is_file(),
            "{} does not look like the repository root",
            root.display()
        );
        root
    }

    /// Paths of the `#[path = "..."]` module declarations in build.rs.
    fn build_script_module_paths(build_script: &str) -> Vec<String> {
        build_script
            .lines()
            .filter_map(|line| {
                let rest = line.trim().strip_prefix("#[path = \"")?;
                Some(rest.split('"').next()?.to_string())
            })
            .collect()
    }

    /// `cargo package` and `cargo vendor` leave out directories that contain their own
    /// Cargo.toml - the `include` key does not override that - so sources shared with build.rs
    /// must not live inside this (nested) test package. Otherwise packaged and vendored builds
    /// fail on the `#[path]` import with "couldn't read ...", while a plain `cargo build` in a
    /// git checkout keeps working.
    #[test]
    fn build_script_sources_are_not_in_a_nested_package() {
        let root = repo_root();
        let build_script =
            std::fs::read_to_string(root.join("build.rs")).expect("failed to read build.rs");

        let modules = build_script_module_paths(&build_script);
        assert!(
            !modules.is_empty(),
            "expected build.rs to include modules with #[path]"
        );

        for module in modules {
            let path = root.join(&module);
            assert!(
                path.is_file(),
                "build.rs includes {module}, which does not exist"
            );

            // Walk back up to the repository root; no directory in between may be a package.
            let mut dir = path.parent().expect("module must have a parent directory");
            while dir != root {
                assert!(
                    !dir.join("Cargo.toml").is_file(),
                    "{module} sits inside the nested package {}, so cargo would leave it out \
                     of the edge-impulse-ffi-rs package archive",
                    dir.display()
                );
                dir = dir.parent().expect("walked past the repository root");
            }
        }
    }

    /// The counterpart of the test above: this crate is expected to be a nested package (that
    /// is why the shared sources cannot live in it), and to reach them from outside.
    #[test]
    fn this_crate_is_nested_and_reaches_outside() {
        let manifest_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
        assert!(manifest_dir.join("Cargo.toml").is_file());
        assert_eq!(manifest_dir.parent(), Some(repo_root().as_path()));
        assert!(repo_root()
            .join("build_support/model_metadata.rs")
            .is_file());
    }
}
