use anyhow::{anyhow, Result};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{sync_channel, Receiver, SyncSender};
use std::sync::Arc;
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

/// A single decoded background frame, already converted to tightly-packed RGBA8.
pub struct Frame {
    pub width: usize,
    pub height: usize,
    pub rgba: Vec<u8>,
}

/// Decodes a single static image (png/jpg/bmp/webp/... - anything the `image` crate supports)
/// into one RGBA8 frame. Unlike `BackgroundPlayer`, there's no playback loop or background
/// thread - this is a one-shot decode for a static-image backdrop, called once when the user
/// picks a file.
pub fn load_image_backdrop(path: impl AsRef<Path>) -> Result<Frame> {
    let path = path.as_ref();
    let rgba = image::open(path)
        .map_err(|e| anyhow!("decoding image {}: {e}", path.display()))?
        .into_rgba8();
    let (width, height) = rgba.dimensions();
    Ok(Frame { width: width as usize, height: height as usize, rgba: rgba.into_raw() })
}

/// Decodes a video/gif file in a background thread, pacing output to the file's own timestamps
/// and looping forever. Call `try_recv` once per render frame to pick up the latest decoded
/// frame without blocking the render loop.
pub struct BackgroundPlayer {
    receiver: Receiver<Frame>,
    stop: Arc<AtomicBool>,
    handle: Option<JoinHandle<()>>,
}

impl BackgroundPlayer {
    pub fn new(path: impl AsRef<Path>) -> Result<Self> {
        ffmpeg_next::init()?;

        let path: PathBuf = path.as_ref().to_path_buf();
        let (sender, receiver): (SyncSender<Frame>, Receiver<Frame>) = sync_channel(2);
        let stop = Arc::new(AtomicBool::new(false));
        let stop_thread = stop.clone();

        let handle = std::thread::Builder::new()
            .name("vts-background-decode".into())
            .spawn(move || {
                if let Err(e) = decode_loop(&path, &sender, &stop_thread) {
                    log::error!("background decode of {} stopped: {e:#}", path.display());
                }
            })?;

        Ok(Self {
            receiver,
            stop,
            handle: Some(handle),
        })
    }

    /// Returns the newest frame available without blocking, or `None` if nothing new has arrived.
    pub fn try_recv(&self) -> Option<Frame> {
        // Drain the (small, bounded) channel so we always render the most recent frame rather
        // than falling behind if the render loop is slower than the decoder for a moment.
        let mut latest = None;
        while let Ok(frame) = self.receiver.try_recv() {
            latest = Some(frame);
        }
        latest
    }
}

impl Drop for BackgroundPlayer {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::SeqCst);
        if let Some(handle) = self.handle.take() {
            let _ = handle.join();
        }
    }
}

fn decode_loop(path: &Path, sender: &SyncSender<Frame>, stop: &AtomicBool) -> Result<()> {
    use ffmpeg_next::format::Pixel;
    use ffmpeg_next::media::Type;
    use ffmpeg_next::software::scaling::{context::Context as Scaler, flag::Flags};

    while !stop.load(Ordering::SeqCst) {
        let mut input = ffmpeg_next::format::input(&path)?;
        let video_stream_index = input
            .streams()
            .best(Type::Video)
            .ok_or_else(|| anyhow!("no video stream in {}", path.display()))?
            .index();
        let stream_time_base = input.stream(video_stream_index).unwrap().time_base();

        let context = ffmpeg_next::codec::context::Context::from_parameters(
            input.stream(video_stream_index).unwrap().parameters(),
        )?;
        let mut decoder = context.decoder().video()?;

        let width = decoder.width();
        let height = decoder.height();
        let mut scaler = Scaler::get(
            decoder.format(),
            width,
            height,
            Pixel::RGBA,
            width,
            height,
            Flags::BILINEAR,
        )?;

        let playback_start = Instant::now();
        let mut decoded = ffmpeg_next::frame::Video::empty();
        let mut rgba_frame = ffmpeg_next::frame::Video::empty();

        'decode: for (stream, packet) in input.packets() {
            if stop.load(Ordering::SeqCst) {
                break;
            }
            if stream.index() != video_stream_index {
                continue;
            }
            decoder.send_packet(&packet)?;
            while decoder.receive_frame(&mut decoded).is_ok() {
                if stop.load(Ordering::SeqCst) {
                    break 'decode;
                }
                scaler.run(&decoded, &mut rgba_frame)?;

                if let Some(pts) = decoded.pts() {
                    let seconds = pts as f64 * f64::from(stream_time_base);
                    let target = playback_start + Duration::from_secs_f64(seconds.max(0.0));
                    let now = Instant::now();
                    if target > now {
                        std::thread::sleep(target - now);
                    }
                }

                let stride = rgba_frame.stride(0);
                let data = rgba_frame.data(0);
                let mut rgba = Vec::with_capacity(width as usize * height as usize * 4);
                for row in 0..height as usize {
                    let start = row * stride;
                    rgba.extend_from_slice(&data[start..start + width as usize * 4]);
                }

                if sender
                    .send(Frame {
                        width: width as usize,
                        height: height as usize,
                        rgba,
                    })
                    .is_err()
                {
                    // Receiver dropped (app shutting down).
                    return Ok(());
                }
            }
        }
        // EOF: loop back to the top and reopen the file to play again from the start.
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::load_image_backdrop;

    #[test]
    fn decodes_a_static_image_into_a_matching_rgba_frame() {
        let path = std::env::temp_dir().join("vts_media_test_image_load.png");
        let img = image::RgbaImage::from_fn(4, 3, |x, _y| {
            if x < 2 { image::Rgba([255, 0, 0, 255]) } else { image::Rgba([0, 255, 0, 128]) }
        });
        img.save(&path).unwrap();

        let frame = load_image_backdrop(&path).unwrap();
        assert_eq!(frame.width, 4);
        assert_eq!(frame.height, 3);
        assert_eq!(frame.rgba.len(), 4 * 3 * 4);
        assert_eq!(&frame.rgba[0..4], &[255, 0, 0, 255]);
        assert_eq!(&frame.rgba[8..12], &[0, 255, 0, 128]);

        std::fs::remove_file(&path).ok();
    }

    #[test]
    fn missing_file_is_a_clean_error_not_a_panic() {
        assert!(load_image_backdrop("/nonexistent/path/to/nothing.png").is_err());
    }
}
