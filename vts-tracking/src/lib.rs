use anyhow::{anyhow, Result};
use nokhwa::pixel_format::RgbAFormat;
use nokhwa::utils::{ApiBackend, CameraIndex, RequestedFormat, RequestedFormatType, Resolution};
use nokhwa::Camera;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{sync_channel, Receiver, SyncSender};
use std::sync::Arc;
use std::thread::JoinHandle;

mod face;
pub use face::{find_workspace_root, FaceTracker, FaceTrackingSample};

mod pose;
pub use pose::{PoseTracker, PoseTrackingSample};

mod steamvr;
pub use steamvr::{SteamVrStatus, SteamVrTracker, TrackedControllerRole, TrackedPose};

/// A camera the user can pick from the tracking dropdown.
#[derive(Clone, Debug)]
pub struct Device {
    pub index: CameraIndex,
    pub name: String,
}

pub fn list_devices() -> Result<Vec<Device>> {
    let backend = ApiBackend::Auto;
    let infos = nokhwa::query(backend).map_err(|e| anyhow!("enumerating cameras: {e}"))?;
    Ok(infos
        .into_iter()
        .filter(|info| supports_video_capture(info.index()))
        .map(|info| Device {
            index: info.index().clone(),
            name: info.human_name(),
        })
        .collect())
}

/// Some UVC cameras expose extra `/dev/videoN` nodes (metadata/IR streams) alongside the real
/// capture node; nokhwa's V4L2 backend lists them as ordinary cameras even though they support no
/// capture formats at all. Probe by briefly opening the device (without starting a stream) so the
/// dropdown only ever offers devices that can actually produce frames.
fn supports_video_capture(index: &CameraIndex) -> bool {
    let requested =
        RequestedFormat::new::<RgbAFormat>(RequestedFormatType::AbsoluteHighestFrameRate);
    Camera::new(index.clone(), requested).is_ok()
}

/// A single decoded webcam frame, tightly-packed RGBA8, as delivered by the capture thread.
pub struct CameraFrame {
    pub width: usize,
    pub height: usize,
    pub rgba: Vec<u8>,
}

/// Horizontally flips an RGBA8 frame in place, row by row.
///
/// The raw camera feed is not mirrored (it's the same orientation a photo of you would be, not a
/// mirror reflection), but a face/body tracker is expected to behave like a mirror: turning your
/// head to your own right should turn the avatar's head the way your mirror reflection would, not
/// the way a photo of you turning would look. Flipping the image before it reaches MediaPipe gets
/// this right for every derived rotation (yaw *and* roll) at once, rather than negating individual
/// quaternion components after the fact - that would risk turning a valid rotation matrix into a
/// reflection (determinant -1), which doesn't decompose to a sane quaternion.
pub fn mirror_horizontal(width: usize, height: usize, rgba: &mut [u8]) {
    debug_assert_eq!(rgba.len(), width * height * 4);
    for row in rgba.chunks_exact_mut(width * 4) {
        for i in 0..width / 2 {
            let (left, right) = row.split_at_mut(4 * (width - 1 - i));
            let l = &mut left[4 * i..4 * i + 4];
            let r = &mut right[..4];
            l.swap_with_slice(r);
        }
    }
}

#[cfg(test)]
mod mirror_tests {
    use super::mirror_horizontal;

    #[test]
    fn flips_a_2x1_frame() {
        let mut rgba = vec![
            10, 10, 10, 255, // left pixel
            20, 20, 20, 255, // right pixel
        ];
        mirror_horizontal(2, 1, &mut rgba);
        assert_eq!(rgba, vec![20, 20, 20, 255, 10, 10, 10, 255]);
    }

    #[test]
    fn odd_width_leaves_center_pixel_untouched() {
        let mut rgba = vec![
            1, 0, 0, 255, // left
            2, 0, 0, 255, // center
            3, 0, 0, 255, // right
        ];
        mirror_horizontal(3, 1, &mut rgba);
        assert_eq!(
            rgba,
            vec![3, 0, 0, 255, 2, 0, 0, 255, 1, 0, 0, 255]
        );
    }
}

/// Owns a background capture thread for one camera device. Dropping it stops the stream and
/// releases the device.
pub struct CaptureHandle {
    receiver: Receiver<CameraFrame>,
    stop: Arc<AtomicBool>,
    handle: Option<JoinHandle<()>>,
}

impl CaptureHandle {
    pub fn start(index: CameraIndex) -> Result<Self> {
        let (sender, receiver) = sync_channel(2);
        let stop = Arc::new(AtomicBool::new(false));
        let stop_thread = stop.clone();

        let handle = std::thread::Builder::new()
            .name("vts-camera-capture".into())
            .spawn(move || {
                if let Err(e) = capture_loop(index, &sender, &stop_thread) {
                    log::error!("camera capture stopped: {e:#}");
                }
            })?;

        Ok(Self {
            receiver,
            stop,
            handle: Some(handle),
        })
    }

    /// Returns the newest frame available without blocking, or `None` if nothing new has arrived.
    pub fn try_recv(&self) -> Option<CameraFrame> {
        let mut latest = None;
        while let Ok(frame) = self.receiver.try_recv() {
            latest = Some(frame);
        }
        latest
    }
}

impl Drop for CaptureHandle {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::SeqCst);
        if let Some(handle) = self.handle.take() {
            let _ = handle.join();
        }
    }
}

fn capture_loop(
    index: CameraIndex,
    sender: &SyncSender<CameraFrame>,
    stop: &AtomicBool,
) -> Result<()> {
    // Cap the negotiated resolution: this is a tracking-preview feed, not a recording, and
    // high-res MJPEG (e.g. the 1920x1080/60fps some UVC cameras pick under
    // AbsoluteHighestFrameRate) was observed to make nokhwa's software MJPEG decoder hang on real
    // hardware. A modest fixed target decodes reliably and is all a face-tracking preview needs.
    let requested = RequestedFormat::new::<RgbAFormat>(RequestedFormatType::HighestResolution(
        Resolution::new(640, 480),
    ));
    let mut camera =
        Camera::new(index, requested).map_err(|e| anyhow!("opening camera: {e}"))?;
    log::info!("camera opened with format {:?}", camera.camera_format());
    camera
        .open_stream()
        .map_err(|e| anyhow!("starting camera stream: {e}"))?;

    while !stop.load(Ordering::SeqCst) { // Check's if the camera is currently not being told to stop
        let buffer = match camera.frame() {
            Ok(buffer) => buffer,
            Err(e) => {
                log::warn!("camera frame read failed, stopping capture: {e}");
                break;
            }
        };
        let decoded = buffer
            .decode_image::<RgbAFormat>()
            .map_err(|e| anyhow!("decoding camera frame: {e}"))?;
        let width = decoded.width() as usize;
        let height = decoded.height() as usize;
        if sender
            .send(CameraFrame {
                width,
                height,
                rgba: decoded.into_raw(),
            })
            .is_err()
        {
            break;
        }
    }

    let _ = camera.stop_stream();
    Ok(())
}
