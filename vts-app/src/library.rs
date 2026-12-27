//! The avatar library: imported models on disk and their cached preview images.

use std::path::{Path, PathBuf};

use vts_render::{Framing, Scene3dRenderer};

/// Path the app checks at startup for a user-supplied default avatar (see
/// project_asset_sourcing_limits memory: a real bundled sample VRM can't be safely
/// auto-downloaded, so this is a documented drop-in convention instead).
pub const DEFAULT_AVATAR_PATH: &str = "assets/default_avatar.vrm";

/// Where imported avatar models are kept, so they can be picked from a list on later runs instead
/// of re-opening the file picker and re-navigating to wherever the original file lives. Created on
/// startup if missing (see `App::new`). Files here are user-imported copies, independent of
/// whatever they were originally named/located at - safe to import a model from a path that later
/// moves or gets deleted, and safe for the user to just delete a file from this folder to remove
/// it from the picker.
pub const AVATAR_LIBRARY_DIR: &str = "models/avatars";

/// Where per-model preview PNGs are cached (a hidden subdirectory of the library so it doesn't
/// show up as an importable file). Regenerated automatically whenever a model is loaded and has no
/// thumbnail yet - see `capture_thumbnail`.
const THUMBNAIL_DIR: &str = "models/avatars/.thumbnails/portrait";
const THUMBNAIL_SIZE: u32 = 256;

/// PNG path for a given model file: `<library>/.thumbnails/<stem>.png`.
pub fn thumbnail_path_for(model: &Path) -> PathBuf {
    let stem = model.file_stem().and_then(|s| s.to_str()).unwrap_or("model");
    Path::new(THUMBNAIL_DIR).join(format!("{stem}.png"))
}

/// Renders the currently-loaded avatar to a small PNG (once per model). Called right after
/// `load_model` in the avatar-load path, so the scene already holds the model we want a picture
/// of; the next frame's normal render restores the full-size target.
pub fn capture_thumbnail(scene: &mut Scene3dRenderer, model_path: &Path) {
    let out = thumbnail_path_for(model_path);
    if out.exists() {
        return;
    }
    // Head and shoulders, arms down. The next frame's normal render sets its own pose and framing.
    let pose = scene.skeleton().map(vts_vrm::presets::relaxed).unwrap_or_default();
    scene.set_pose(pose);
    scene.set_expression_weights(Default::default());
    scene.set_framing(if scene.skeleton().is_some_and(|s| !s.is_empty()) {
        Framing { zoom: 3.7, x: 0.0, y: 0.36 }
    } else {
        Framing::FULL
    });
    let shot = match scene.render_with_readback(THUMBNAIL_SIZE, THUMBNAIL_SIZE) {
        Ok(shot) => shot,
        Err(e) => {
            log::warn!("thumbnail render failed for {}: {e:#}", model_path.display());
            return;
        }
    };
    if let Err(e) = std::fs::create_dir_all(THUMBNAIL_DIR) {
        log::warn!("couldn't create {THUMBNAIL_DIR}: {e}");
        return;
    }
    match image::RgbaImage::from_raw(shot.width as u32, shot.height as u32, shot.rgba) {
        Some(img) => {
            if let Err(e) = img.save(&out) {
                log::warn!("couldn't write thumbnail {}: {e}", out.display());
            }
        }
        None => log::warn!("thumbnail buffer size mismatch for {}", model_path.display()),
    }
}

/// Loads a model's cached thumbnail PNG as an egui texture, or `None` if it hasn't been generated
/// yet (or failed to decode).
pub fn load_thumbnail_texture(
    ctx: &egui::Context,
    model_path: &Path,
) -> Option<egui::TextureHandle> {
    let png = thumbnail_path_for(model_path);
    let bytes = std::fs::read(&png).ok()?;
    let rgba = image::load_from_memory(&bytes).ok()?.to_rgba8();
    let (w, h) = rgba.dimensions();
    let color = egui::ColorImage::from_rgba_unmultiplied([w as usize, h as usize], rgba.as_raw());
    Some(ctx.load_texture(format!("thumb:{}", png.display()), color, egui::TextureOptions::LINEAR))
}

/// Lists every VRM/glTF file currently in `AVATAR_LIBRARY_DIR`, sorted by filename.
pub fn scan_avatar_library() -> Vec<PathBuf> {
    scan_avatar_library_in(Path::new(AVATAR_LIBRARY_DIR))
}

/// Core of `scan_avatar_library`, parameterized on the directory so it's testable against a
/// scratch directory. Missing directory (shouldn't happen for the real one after `App::new`
/// creates it, but a user could delete it later) is just an empty list, not an error - nothing to
/// pick yet is a normal state, not a failure.
fn scan_avatar_library_in(dir: &Path) -> Vec<PathBuf> {
    let Ok(entries) = std::fs::read_dir(dir) else {
        return Vec::new();
    };
    let mut files: Vec<PathBuf> = entries
        .filter_map(|e| e.ok())
        .map(|e| e.path())
        .filter(|p| {
            p.extension()
                .and_then(|ext| ext.to_str())
                .is_some_and(|ext| ext.eq_ignore_ascii_case("vrm") || ext.eq_ignore_ascii_case("glb") || ext.eq_ignore_ascii_case("gltf"))
        })
        .collect();
    files.sort();
    files
}

/// Copies `source` into `AVATAR_LIBRARY_DIR` and returns the copy's path. Thin wrapper around
/// `import_into_dir` (parameterized on the destination dir so it's testable against a scratch
/// directory instead of the real one).
pub fn import_into_avatar_library(source: &Path) -> std::io::Result<PathBuf> {
    import_into_dir(source, Path::new(AVATAR_LIBRARY_DIR))
}

/// Copies `source` into `library_dir` and returns the copy's path, so the library only ever grows
/// by explicit user action (picking a new file), never by silently re-copying one already
/// imported. If `source` is already inside `library_dir` (the user re-picked an already-imported
/// file, or is re-importing from a previous session's copy), it's reused as-is - no self-copy.
/// A same-named-but-different file already in the library gets a numeric suffix rather than
/// silently overwriting whatever's already there under that name.
fn import_into_dir(source: &Path, library_dir: &Path) -> std::io::Result<PathBuf> {
    std::fs::create_dir_all(library_dir)?;
    if source.canonicalize().ok().as_deref().and_then(Path::parent) == library_dir.canonicalize().ok().as_deref()
    {
        return Ok(source.to_path_buf());
    }

    let file_name = source.file_name().unwrap_or_else(|| std::ffi::OsStr::new("model.vrm"));
    let mut dest = library_dir.join(file_name);
    if dest.exists() && std::fs::read(&dest).ok() != std::fs::read(source).ok() {
        let stem = source.file_stem().and_then(|s| s.to_str()).unwrap_or("model");
        let ext = source.extension().and_then(|s| s.to_str()).unwrap_or("vrm");
        let mut n = 1;
        loop {
            let candidate = library_dir.join(format!("{stem} ({n}).{ext}"));
            if !candidate.exists() {
                dest = candidate;
                break;
            }
            n += 1;
        }
    }
    if dest != source {
        std::fs::copy(source, &dest)?;
    }
    Ok(dest)
}

/// True if two paths point at the same file, tolerating one being relative and one absolute.
pub fn same_file(a: &Path, b: &Path) -> bool {
    match (a.canonicalize(), b.canonicalize()) {
        (Ok(x), Ok(y)) => x == y,
        _ => a == b,
    }
}

#[cfg(test)]
mod thumbnail_tests {
    use super::{thumbnail_path_for, THUMBNAIL_DIR};
    use std::path::Path;

    #[test]
    fn thumbnail_path_is_a_sibling_png_in_the_hidden_dir() {
        let p = thumbnail_path_for(Path::new("models/avatars/My Model.vrm"));
        assert_eq!(p, Path::new(THUMBNAIL_DIR).join("My Model.png"));
    }

    #[test]
    fn odd_paths_still_produce_something() {
        assert_eq!(
            thumbnail_path_for(Path::new("/tmp/x.glb")),
            Path::new(THUMBNAIL_DIR).join("x.png")
        );
        assert_eq!(
            thumbnail_path_for(Path::new("noext")),
            Path::new(THUMBNAIL_DIR).join("noext.png")
        );
    }
}

#[cfg(test)]
mod avatar_library_tests {
    use super::import_into_dir;
    use std::path::PathBuf;

    /// A fresh scratch directory per test (never the real `AVATAR_LIBRARY_DIR`), removed on drop
    /// so repeated/parallel test runs don't interfere with each other or leave files behind.
    struct ScratchDir(PathBuf);
    impl ScratchDir {
        fn new(name: &str) -> Self {
            let dir = std::env::temp_dir().join(format!("vts_avatar_library_test_{name}_{}", std::process::id()));
            let _ = std::fs::remove_dir_all(&dir);
            Self(dir)
        }
    }
    impl Drop for ScratchDir {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    #[test]
    fn import_copies_a_new_file_into_the_library() {
        let scratch = ScratchDir::new("copy");
        let src_dir = std::env::temp_dir().join(format!("vts_avatar_library_src_copy_{}", std::process::id()));
        std::fs::create_dir_all(&src_dir).unwrap();
        let source = src_dir.join("model.vrm");
        std::fs::write(&source, b"fake vrm bytes").unwrap();

        let dest = import_into_dir(&source, &scratch.0).unwrap();
        assert_eq!(dest, scratch.0.join("model.vrm"));
        assert_eq!(std::fs::read(&dest).unwrap(), b"fake vrm bytes");

        let _ = std::fs::remove_dir_all(&src_dir);
    }

    #[test]
    fn reimporting_a_file_already_in_the_library_does_not_copy_it_again() {
        let scratch = ScratchDir::new("reuse");
        std::fs::create_dir_all(&scratch.0).unwrap();
        let already_there = scratch.0.join("model.vrm");
        std::fs::write(&already_there, b"fake vrm bytes").unwrap();

        let dest = import_into_dir(&already_there, &scratch.0).unwrap();
        assert_eq!(dest, already_there);
    }

    #[test]
    fn a_different_file_with_the_same_name_gets_a_numbered_suffix_not_overwritten() {
        let scratch = ScratchDir::new("collision");
        std::fs::create_dir_all(&scratch.0).unwrap();
        std::fs::write(scratch.0.join("model.vrm"), b"original bytes").unwrap();

        let src_dir = std::env::temp_dir().join(format!("vts_avatar_library_src_collision_{}", std::process::id()));
        std::fs::create_dir_all(&src_dir).unwrap();
        let source = src_dir.join("model.vrm");
        std::fs::write(&source, b"different bytes").unwrap();

        let dest = import_into_dir(&source, &scratch.0).unwrap();
        assert_eq!(dest, scratch.0.join("model (1).vrm"));
        assert_eq!(std::fs::read(scratch.0.join("model.vrm")).unwrap(), b"original bytes");
        assert_eq!(std::fs::read(&dest).unwrap(), b"different bytes");

        let _ = std::fs::remove_dir_all(&src_dir);
    }

    #[test]
    fn scan_finds_only_model_files_and_ignores_everything_else() {
        let scratch = ScratchDir::new("scan");
        std::fs::create_dir_all(&scratch.0).unwrap();
        std::fs::write(scratch.0.join("a.vrm"), b"x").unwrap();
        std::fs::write(scratch.0.join("b.glb"), b"x").unwrap();
        std::fs::write(scratch.0.join("readme.txt"), b"not a model").unwrap();

        let found: Vec<_> = super::scan_avatar_library_in(&scratch.0)
            .iter()
            .filter_map(|p| p.file_name().map(|n| n.to_string_lossy().into_owned()))
            .collect();
        assert_eq!(found, vec!["a.vrm".to_string(), "b.glb".to_string()]);
    }
}
