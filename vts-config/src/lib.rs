//! Tiny TOML-backed settings persistence. It doesn't know anything about the app's config shape -
//! the caller passes any `serde`-able type. Responsibilities: pick the on-disk path, load
//! tolerantly (a missing or corrupt file falls back to `Default` with a warning, never an error),
//! save atomically, and debounce writes so dragging a slider doesn't hammer the disk.

use std::io::ErrorKind;
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

use anyhow::{Context, Result};
use serde::de::DeserializeOwned;
use serde::Serialize;

/// `~/.config/vts-studio/config.toml` on Linux (XDG), the platform equivalent elsewhere. Falls
/// back to `./vts-studio-config.toml` if the OS config dir can't be resolved.
pub fn default_path() -> PathBuf {
    match dirs::config_dir() {
        Some(dir) => dir.join("vts-studio").join("config.toml"),
        None => PathBuf::from("vts-studio-config.toml"),
    }
}

/// Loads `T` from `path`. A missing file, an unreadable file, or invalid TOML all yield
/// `T::default()` (with a log line for the latter two) - starting fresh is a normal state, not a
/// failure the app should have to handle.
pub fn load<T: DeserializeOwned + Default>(path: &Path) -> T {
    match std::fs::read_to_string(path) {
        Ok(text) => match toml::from_str(&text) {
            Ok(value) => value,
            Err(e) => {
                log::warn!("config at {} is invalid ({e}); starting from defaults", path.display());
                T::default()
            }
        },
        Err(e) if e.kind() == ErrorKind::NotFound => T::default(),
        Err(e) => {
            log::warn!("couldn't read config at {} ({e}); starting from defaults", path.display());
            T::default()
        }
    }
}

/// Serializes `value` to TOML and writes it to `path` atomically (write a sibling temp file, then
/// rename over the target) so a crash mid-write can't leave a half-written config.
pub fn save<T: Serialize>(path: &Path, value: &T) -> Result<()> {
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent)
            .with_context(|| format!("creating config directory {}", parent.display()))?;
    }
    let text = toml::to_string_pretty(value).context("serializing config to TOML")?;
    let tmp = path.with_extension("toml.tmp");
    std::fs::write(&tmp, text).with_context(|| format!("writing {}", tmp.display()))?;
    std::fs::rename(&tmp, path)
        .with_context(|| format!("renaming {} -> {}", tmp.display(), path.display()))?;
    Ok(())
}

/// Debounced saver: the app calls [`Persister::note_change`] whenever a persisted setting moves and
/// [`Persister::tick`] every frame; the actual write happens once things have been quiet for
/// [`Self::DEBOUNCE`].
pub struct Persister {
    path: PathBuf,
    dirty_since: Option<Instant>,
}

impl Persister {
    const DEBOUNCE: Duration = Duration::from_millis(750);

    pub fn new(path: PathBuf) -> Self {
        Self { path, dirty_since: None }
    }

    pub fn path(&self) -> &Path {
        &self.path
    }

    /// Mark the config as changed. Cheap; call it freely (e.g. after a snapshot comparison).
    pub fn note_change(&mut self) {
        if self.dirty_since.is_none() {
            self.dirty_since = Some(Instant::now());
        }
    }

    /// Write `value` if it's been dirty and quiet for `DEBOUNCE`. Call once per frame.
    pub fn tick<T: Serialize>(&mut self, value: &T) {
        if self.dirty_since.is_some_and(|t| t.elapsed() >= Self::DEBOUNCE) {
            self.write(value);
        }
    }

    /// Write immediately if there are unsaved changes - for app shutdown.
    pub fn flush<T: Serialize>(&mut self, value: &T) {
        if self.dirty_since.is_some() {
            self.write(value);
        }
    }

    fn write<T: Serialize>(&mut self, value: &T) {
        match save(&self.path, value) {
            Ok(()) => log::debug!("saved config to {}", self.path.display()),
            Err(e) => log::warn!("failed to save config to {}: {e:#}", self.path.display()),
        }
        self.dirty_since = None;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde::Deserialize;

    #[derive(Serialize, Deserialize, Default, PartialEq, Debug)]
    #[serde(default)]
    struct Sample {
        name: String,
        count: u32,
        nested: Option<Vec<f32>>,
    }

    fn tmp_path(tag: &str) -> PathBuf {
        std::env::temp_dir().join(format!("vts-config-test-{tag}-{}.toml", std::process::id()))
    }

    #[test]
    fn load_of_a_missing_file_is_default_not_an_error() {
        let path = tmp_path("missing");
        let _ = std::fs::remove_file(&path);
        assert_eq!(load::<Sample>(&path), Sample::default());
    }

    #[test]
    fn save_then_load_round_trips() {
        let path = tmp_path("roundtrip");
        let value = Sample { name: "hi".into(), count: 7, nested: Some(vec![1.0, 2.5]) };
        save(&path, &value).unwrap();
        assert_eq!(load::<Sample>(&path), value);
        std::fs::remove_file(&path).unwrap();
    }

    #[test]
    fn invalid_toml_falls_back_to_default() {
        let path = tmp_path("garbage");
        std::fs::write(&path, "this is not = valid toml [[[").unwrap();
        assert_eq!(load::<Sample>(&path), Sample::default());
        std::fs::remove_file(&path).unwrap();
    }

    #[test]
    fn unknown_fields_are_ignored_for_forward_compat() {
        let path = tmp_path("unknown");
        std::fs::write(&path, "name = \"x\"\ncount = 1\nfuture_setting = 42\n").unwrap();
        let loaded = load::<Sample>(&path);
        assert_eq!(loaded.name, "x");
        assert_eq!(loaded.count, 1);
        std::fs::remove_file(&path).unwrap();
    }

    #[test]
    fn persister_debounces_then_writes() {
        let path = tmp_path("persister");
        let _ = std::fs::remove_file(&path);
        let mut p = Persister::new(path.clone());
        let value = Sample { name: "v".into(), count: 1, nested: None };

        p.tick(&value); // nothing dirty -> no file
        assert!(!path.exists());

        p.note_change();
        p.tick(&value); // dirty but not yet past the debounce window
        assert!(!path.exists());

        std::thread::sleep(Duration::from_millis(800));
        p.tick(&value);
        assert!(path.exists());
        assert_eq!(load::<Sample>(&path), value);
        std::fs::remove_file(&path).unwrap();
    }
}
