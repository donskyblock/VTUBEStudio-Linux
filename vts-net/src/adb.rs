//! Helpers for the Android/USB transport. A USB-tethered phone can't reach the desktop's TCP
//! listener directly, but `adb reverse tcp:<port> tcp:<port>` makes the phone's own
//! `127.0.0.1:<port>` tunnel to the desktop over the debug bridge - so the companion app just
//! dials localhost and doesn't need to know any IP.
//!
//! `adb` itself is not bundled (it ships in Android's platform-tools / distro `android-tools`
//! packages); everything here degrades to a clear "adb not found" rather than panicking when it's
//! absent, exactly like the MediaPipe / v4l2loopback setup steps elsewhere in the project.

use std::process::Command;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::thread::JoinHandle;
use std::time::Duration;

use anyhow::{anyhow, Context, Result};

/// True if an `adb` binary is on `PATH` and runnable.
pub fn adb_available() -> bool {
    Command::new("adb")
        .arg("version")
        .output()
        .map(|o| o.status.success())
        .unwrap_or(false)
}

/// One line of `adb devices -l`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AdbDevice {
    pub serial: String,
    /// `device`, `unauthorized`, `offline`, `no permissions`, ...
    pub state: String,
    /// The `model:` field when adb reports one.
    pub model: Option<String>,
}

impl AdbDevice {
    /// A phone that's actually usable for a reverse tunnel right now.
    pub fn is_ready(&self) -> bool {
        self.state == "device"
    }
}

/// Runs `adb devices -l` and parses it. An empty list (adb present, nothing plugged in) is `Ok`,
/// not an error; only a failure to *run* adb is an error.
pub fn list_devices() -> Result<Vec<AdbDevice>> {
    let output = Command::new("adb")
        .args(["devices", "-l"])
        .output()
        .context("running `adb devices -l` (is adb installed and on PATH?)")?;
    if !output.status.success() {
        return Err(anyhow!(
            "`adb devices -l` failed: {}",
            String::from_utf8_lossy(&output.stderr).trim()
        ));
    }
    Ok(parse_devices(&String::from_utf8_lossy(&output.stdout)))
}

/// Splits the `adb devices -l` output into structured rows. Kept separate from the process call so
/// it's unit-testable against captured output.
fn parse_devices(stdout: &str) -> Vec<AdbDevice> {
    stdout
        .lines()
        .skip_while(|l| !l.starts_with("List of devices attached"))
        .skip(1)
        .filter_map(|line| {
            let line = line.trim();
            if line.is_empty() {
                return None;
            }
            let mut fields = line.split_whitespace();
            let serial = fields.next()?.to_string();
            let state = fields.next().unwrap_or("unknown").to_string();
            let model = fields
                .find_map(|f| f.strip_prefix("model:"))
                .map(|m| m.replace('_', " "));
            Some(AdbDevice { serial, state, model })
        })
        .collect()
}

/// `adb [-s serial] reverse tcp:<port> tcp:<port>`. With `serial = None` adb targets the only
/// device and errors if several are attached.
pub fn reverse(port: u16, serial: Option<&str>) -> Result<()> {
    run_adb(serial, &["reverse", &format!("tcp:{port}"), &format!("tcp:{port}")])
        .with_context(|| format!("setting up `adb reverse` for tcp:{port}"))
}

/// `adb [-s serial] reverse --remove tcp:<port>`. Safe to call when no such tunnel exists.
pub fn remove_reverse(port: u16, serial: Option<&str>) -> Result<()> {
    run_adb(serial, &["reverse", "--remove", &format!("tcp:{port}")])
        .with_context(|| format!("removing `adb reverse` for tcp:{port}"))
}

fn run_adb(serial: Option<&str>, args: &[&str]) -> Result<()> {
    let mut command = Command::new("adb");
    if let Some(serial) = serial {
        command.arg("-s").arg(serial);
    }
    let output = command.args(args).output().context("running adb")?;
    if output.status.success() {
        Ok(())
    } else {
        Err(anyhow!("adb {:?} failed: {}", args, String::from_utf8_lossy(&output.stderr).trim()))
    }
}

/// What the UI shows for the USB transport.
#[derive(Clone, Debug, Default)]
pub struct AdbStatus {
    /// `false` when no `adb` binary was found - the UI should point the user at platform-tools.
    pub adb_present: bool,
    pub devices: Vec<AdbDevice>,
    /// The device serial the reverse tunnel is currently pointed at, if any.
    pub tunnel_serial: Option<String>,
    /// Last error from a poll / tunnel attempt, cleared on the next success.
    pub last_error: Option<String>,
}

/// Background helper that keeps an `adb reverse` tunnel pointed at whichever single Android device
/// is plugged in. Polls `adb devices` every couple of seconds; when exactly one ready device is
/// present and no tunnel is set, it creates one. On drop it removes the tunnel it made.
pub struct AdbBridge {
    port: u16,
    status: Arc<Mutex<AdbStatus>>,
    stop: Arc<AtomicBool>,
    handle: Option<JoinHandle<()>>,
}

impl AdbBridge {
    /// Starts the poll loop. Returns immediately; the first poll happens on the worker thread.
    pub fn start(port: u16) -> Self {
        let status = Arc::new(Mutex::new(AdbStatus::default()));
        let stop = Arc::new(AtomicBool::new(false));
        let handle = {
            let status = status.clone();
            let stop = stop.clone();
            std::thread::Builder::new()
                .name("vts-adb-bridge".into())
                .spawn(move || poll_loop(port, status, stop))
                .expect("spawning adb bridge thread")
        };
        Self { port, status, stop, handle: Some(handle) }
    }

    pub fn status(&self) -> AdbStatus {
        self.status.lock().unwrap().clone()
    }
}

impl Drop for AdbBridge {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::SeqCst);
        if let Some(handle) = self.handle.take() {
            let _ = handle.join();
        }
        // Best effort - if adb is gone or the device unplugged, the tunnel is already gone too.
        let serial = self.status.lock().unwrap().tunnel_serial.clone();
        if serial.is_some() {
            let _ = remove_reverse(self.port, serial.as_deref());
        }
    }
}

fn poll_loop(port: u16, status: Arc<Mutex<AdbStatus>>, stop: Arc<AtomicBool>) {
    // Short sleeps in a loop rather than one long sleep so Drop doesn't block for the full poll
    // interval waiting to join.
    let mut ticks_until_poll = 0u32;
    while !stop.load(Ordering::SeqCst) {
        if ticks_until_poll == 0 {
            poll_once(port, &status);
            ticks_until_poll = 20; // 20 * 100ms = ~2s between polls
        }
        ticks_until_poll -= 1;
        std::thread::sleep(Duration::from_millis(100));
    }
}

fn poll_once(port: u16, status: &Arc<Mutex<AdbStatus>>) {
    if !adb_available() {
        let mut s = status.lock().unwrap();
        *s = AdbStatus { adb_present: false, ..Default::default() };
        return;
    }
    let devices = match list_devices() {
        Ok(devices) => devices,
        Err(e) => {
            let mut s = status.lock().unwrap();
            s.adb_present = true;
            s.last_error = Some(e.to_string());
            return;
        }
    };

    let ready: Vec<&AdbDevice> = devices.iter().filter(|d| d.is_ready()).collect();
    let current_tunnel = status.lock().unwrap().tunnel_serial.clone();

    // Drop a stale tunnel if its device went away.
    if let Some(serial) = &current_tunnel
        && !ready.iter().any(|d| &d.serial == serial)
    {
        let _ = remove_reverse(port, Some(serial));
        status.lock().unwrap().tunnel_serial = None;
    }

    // Create one when there's exactly one candidate and nothing set up yet.
    let mut new_error = None;
    let mut new_tunnel = status.lock().unwrap().tunnel_serial.clone();
    if new_tunnel.is_none()
        && let [only] = ready.as_slice()
    {
        match reverse(port, Some(&only.serial)) {
            Ok(()) => new_tunnel = Some(only.serial.clone()),
            Err(e) => new_error = Some(e.to_string()),
        }
    }

    let mut s = status.lock().unwrap();
    s.adb_present = true;
    s.devices = devices;
    s.tunnel_serial = new_tunnel;
    s.last_error = new_error;
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_a_normal_two_device_listing() {
        let out = "List of devices attached\n\
                   A1B2C3D4  device usb:1-1.4 product:panther model:Pixel_7 device:panther transport_id:3\n\
                   99887766  unauthorized usb:1-1.2 transport_id:5\n\
                   \n";
        let devices = parse_devices(out);
        assert_eq!(devices.len(), 2);
        assert_eq!(devices[0].serial, "A1B2C3D4");
        assert_eq!(devices[0].state, "device");
        assert_eq!(devices[0].model.as_deref(), Some("Pixel 7"));
        assert!(devices[0].is_ready());
        assert_eq!(devices[1].state, "unauthorized");
        assert_eq!(devices[1].model, None);
        assert!(!devices[1].is_ready());
    }

    #[test]
    fn empty_listing_is_no_devices_not_an_error() {
        assert!(parse_devices("List of devices attached\n\n").is_empty());
        assert!(parse_devices("List of devices attached\n").is_empty());
    }

    #[test]
    fn ignores_daemon_startup_chatter_before_the_header() {
        let out = "* daemon not running; starting now at tcp:5037\n\
                   * daemon started successfully\n\
                   List of devices attached\n\
                   DEADBEEF  device model:OnePlus_9\n";
        let devices = parse_devices(out);
        assert_eq!(devices.len(), 1);
        assert_eq!(devices[0].model.as_deref(), Some("OnePlus 9"));
    }
}
