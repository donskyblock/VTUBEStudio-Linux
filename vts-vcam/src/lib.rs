//! Writes composited frames to a `v4l2loopback` device (`/dev/videoN`) so any V4L2 consumer -
//! OBS's "Video Capture Device" source included - can add it like a normal webcam.
//!
//! This does **not** manage the loopback device itself (creating it needs root, either via
//! `modprobe` module parameters or the `v4l2loopback-ctl` tool against the module's control
//! device) - see `scripts/setup_v4l2loopback.sh`, which the user runs once with `sudo`. This
//! crate only opens an *already-existing* device node and writes frames to it.
//!
//! ## Why hand-rolled ioctl structs instead of an existing V4L2 crate
//!
//! Two higher-level options were considered and rejected:
//! - `virtualcam` (a purpose-built "feed a virtual camera" crate with a V4L2 backend) is
//!   AGPL-3.0-licensed. Every other dependency in this project is permissively licensed
//!   (MIT/Apache-2.0 style); pulling in AGPL code would change the licensing obligations of the
//!   *entire* application, not just this crate, and isn't a call to make unilaterally.
//! - The `v4l` crate is MIT, but its default `v4l2` feature pulls in `v4l2-sys`
//!   (LGPL-3.0, bindgen'd against the system's V4L2 headers). LGPL is far less restrictive than
//!   AGPL (it permits static linking with fewer obligations), but it's still a license shift
//!   worth a human decision rather than a silent one, and what we actually need from it - one
//!   ioctl call to set the output format, then plain `write()` calls - is a tiny surface.
//!
//! So: this module hand-defines the tiny slice of the V4L2 UAPI it needs (`v4l2_format`,
//! `v4l2_pix_format`, `v4l2_capability`) as `#[repr(C)]` structs matching `linux/videodev2.h`,
//! and uses the (MIT/Apache-2.0) `nix` crate's `ioctl_readwrite!`/`ioctl_read!` macros to invoke
//! them. **This could not be tested against a real loopback device in this environment** (none
//! is installed here - see the setup script) - the struct layouts were cross-checked by
//! recomputing two independently well-known ioctl request numbers (`VIDIOC_QUERYCAP` =
//! `0x80685600`, `VIDIOC_S_FMT` = `0xc0d05605`) from these struct sizes and confirming they match
//! (see the `layout` tests below), which at least proves internal consistency with the documented
//! ABI - but the actual `ioctl()`/`write()` calls against a live `/dev/videoN` remain unverified
//! and are the one thing the user needs to confirm once `scripts/setup_v4l2loopback.sh` has run.

use anyhow::{anyhow, Context, Result};
use std::fs::{File, OpenOptions};
use std::io::Write;
use std::os::fd::AsRawFd;
use std::path::Path;

pub mod compositor;

const V4L2_BUF_TYPE_VIDEO_OUTPUT: u32 = 2;
const V4L2_FIELD_NONE: u32 = 1;
/// FourCC for packed 24-bit RGB (`v4l2_fourcc('R','G','B','3')`). Chosen because our composited
/// frame is already RGB(A) and this needs no colorspace conversion (just drop alpha) - unlike
/// YUYV/NV12, which are more universally supported by V4L2 consumers but need a real YUV
/// conversion. **Unverified against real OBS** - if OBS's V4L2 source doesn't offer this format
/// live, switching to YUYV is the documented fallback (see `compositor` for where the conversion
/// would go).
const V4L2_PIX_FMT_RGB24: u32 = 0x33424752;

#[repr(C)]
#[derive(Clone, Copy)]
struct V4l2PixFormat {
    width: u32,
    height: u32,
    pixelformat: u32,
    field: u32,
    bytesperline: u32,
    sizeimage: u32,
    colorspace: u32,
    priv_: u32,
    flags: u32,
    ycbcr_enc: u32,
    quantization: u32,
    xfer_func: u32,
}

const V4L2_PIX_FORMAT_SIZE: usize = std::mem::size_of::<V4l2PixFormat>();
/// `struct v4l2_format`'s `fmt` union (`union { pix; pix_mp; win; vbi; sliced; sdr; meta;
/// __u8 raw_data[200]; }`) is exactly 200 bytes (`raw_data`'s size) - only `pix` (48 bytes) is
/// populated here, the rest is padding the kernel ignores for `V4L2_BUF_TYPE_VIDEO_OUTPUT`.
const V4L2_FORMAT_UNION_SIZE: usize = 200;

#[repr(C)]
struct V4l2Format {
    type_: u32,
    /// Matches the compiler-inserted padding in the real kernel struct: the `fmt` union holds
    /// `struct v4l2_window`, which contains a pointer (`struct v4l2_clip *clips`), so the whole
    /// union needs 8-byte alignment on 64-bit - forcing 4 bytes of padding here that our
    /// all-`u32` `V4l2PixFormat` doesn't need on its own and so Rust wouldn't insert
    /// automatically. Confirmed against the real header: `offsetof(struct v4l2_format, fmt)` is
    /// 8, not 4. Without this, every field from `pix.width` onward was read 4 bytes off by the
    /// kernel, which is exactly why `VIDIOC_S_FMT` failed with EINVAL on real hardware.
    _pad: u32,
    pix: V4l2PixFormat,
    _reserved: [u8; V4L2_FORMAT_UNION_SIZE - V4L2_PIX_FORMAT_SIZE],
}

#[repr(C)]
struct V4l2Capability {
    driver: [u8; 16],
    card: [u8; 32],
    bus_info: [u8; 32],
    version: u32,
    capabilities: u32,
    device_caps: u32,
    reserved: [u32; 3],
}

nix::ioctl_readwrite!(vidioc_s_fmt, b'V', 5, V4l2Format);
nix::ioctl_read!(vidioc_querycap, b'V', 0, V4l2Capability);

/// Writes composited RGBA frames (converted to packed RGB24) to a `v4l2loopback` device.
pub struct VirtualCameraWriter {
    file: File,
    width: u32,
    height: u32,
    /// Scratch buffer reused every frame so `write_frame` doesn't allocate per call.
    rgb_scratch: Vec<u8>,
}

impl VirtualCameraWriter {
    /// Opens `path` (e.g. `/dev/video10`) and declares an RGB24 output format of `width`x`height`
    /// via `VIDIOC_S_FMT`. Fails cleanly (no panic) if the device doesn't exist or doesn't accept
    /// the ioctl (e.g. the `v4l2loopback` module isn't loaded, or `path` isn't a V4L2 device at
    /// all) - callers should treat that as "virtual camera unavailable" and show a status message,
    /// not crash the app.
    pub fn open(path: impl AsRef<Path>, width: u32, height: u32) -> Result<Self> {
        let path = path.as_ref();
        let file = OpenOptions::new()
            .read(true)
            .write(true)
            .open(path)
            .with_context(|| format!("opening {}", path.display()))?;

        let mut cap = V4l2Capability {
            driver: [0; 16],
            card: [0; 32],
            bus_info: [0; 32],
            version: 0,
            capabilities: 0,
            device_caps: 0,
            reserved: [0; 3],
        };
        unsafe { vidioc_querycap(file.as_raw_fd(), &mut cap) }
            .with_context(|| format!("{} doesn't answer VIDIOC_QUERYCAP - not a V4L2 device?", path.display()))?;

        let mut fmt = V4l2Format {
            type_: V4L2_BUF_TYPE_VIDEO_OUTPUT,
            _pad: 0,
            pix: V4l2PixFormat {
                width,
                height,
                pixelformat: V4L2_PIX_FMT_RGB24,
                field: V4L2_FIELD_NONE,
                bytesperline: width * 3,
                sizeimage: width * height * 3,
                colorspace: 0,
                priv_: 0,
                flags: 0,
                ycbcr_enc: 0,
                quantization: 0,
                xfer_func: 0,
            },
            _reserved: [0; V4L2_FORMAT_UNION_SIZE - V4L2_PIX_FORMAT_SIZE],
        };
        unsafe { vidioc_s_fmt(file.as_raw_fd(), &mut fmt) }
            .with_context(|| format!("VIDIOC_S_FMT failed on {} (is it a v4l2loopback device?)", path.display()))?;

        Ok(Self { file, width, height, rgb_scratch: vec![0u8; (width * height * 3) as usize] })
    }

    /// Converts one RGBA8 frame (tightly packed, `width`x`height` matching what `open` declared)
    /// to RGB24 and writes it to the device. Returns an error rather than panicking if the sizes
    /// don't match or the write fails (e.g. no reader currently has the device open - some V4L2
    /// output paths treat that as an error, not a silent no-op).
    pub fn write_frame(&mut self, rgba: &[u8]) -> Result<()> {
        let expected = (self.width * self.height * 4) as usize;
        if rgba.len() != expected {
            return Err(anyhow!(
                "frame size mismatch: expected {expected} bytes ({}x{} RGBA), got {}",
                self.width,
                self.height,
                rgba.len()
            ));
        }
        for (dst, src) in self.rgb_scratch.chunks_exact_mut(3).zip(rgba.chunks_exact(4)) {
            dst.copy_from_slice(&src[..3]);
        }
        self.file.write_all(&self.rgb_scratch).context("writing frame to virtual camera device")?;
        Ok(())
    }
}

#[cfg(test)]
mod layout_tests {
    use super::*;

    /// Cross-checks the hand-rolled struct sizes against two independently well-known V4L2 ioctl
    /// request numbers, computed the same way the kernel's `_IOC`/`_IOR`/`_IOWR` macros do:
    /// `(dir << 30) | (size << 16) | (type << 8) | nr`. If either struct's size is wrong, the
    /// number this reconstructs won't match the documented constant.
    fn ioc(dir: u32, size: usize, nr: u32) -> u32 {
        (dir << 30) | ((size as u32) << 16) | (b'V' as u32) << 8 | nr
    }

    #[test]
    fn v4l2_capability_size_matches_querycap_ioctl_number() {
        assert_eq!(std::mem::size_of::<V4l2Capability>(), 104);
        assert_eq!(ioc(2 /* _IOC_READ */, 104, 0), 0x80685600, "VIDIOC_QUERYCAP");
    }

    #[test]
    fn v4l2_format_size_matches_s_fmt_ioctl_number() {
        assert_eq!(std::mem::size_of::<V4l2Format>(), 208);
        assert_eq!(ioc(3 /* _IOC_READ|_IOC_WRITE */, 208, 5), 0xc0d05605, "VIDIOC_S_FMT");
    }

    /// Regression test for the real EINVAL bug this struct had: matching *total size* isn't
    /// enough to get the ioctl number right if fields inside are at the wrong offsets - the
    /// kernel reads `pix.width` etc. at whatever offset it expects regardless of our total size
    /// being coincidentally correct. Confirmed against a real `linux/videodev2.h` via
    /// `offsetof(struct v4l2_format, fmt)`, which is 8, not 4 (the union needs 8-byte alignment
    /// because of a pointer field in one of its other variants, `struct v4l2_window`).
    #[test]
    fn pix_field_is_at_the_kernels_expected_offset() {
        assert_eq!(std::mem::offset_of!(V4l2Format, pix), 8);
    }

    #[test]
    fn opening_a_nonexistent_device_is_a_clean_error() {
        assert!(VirtualCameraWriter::open("/dev/vts_vcam_does_not_exist", 640, 480).is_err());
    }

    #[test]
    fn opening_a_plain_file_fails_cleanly_instead_of_hanging_or_panicking() {
        // A regular file answers neither VIDIOC_QUERYCAP nor VIDIOC_S_FMT (ENOTTY) - this is
        // exactly the "not a V4L2 device" error path real callers hit when the v4l2loopback
        // module isn't loaded and /dev/videoN doesn't exist at all, or points at something else.
        let path = std::env::temp_dir().join("vts_vcam_test_plain_file");
        std::fs::write(&path, b"not a device").unwrap();
        assert!(VirtualCameraWriter::open(&path, 640, 480).is_err());
        std::fs::remove_file(&path).ok();
    }

    #[test]
    fn write_frame_rejects_a_mismatched_buffer_size_instead_of_writing_garbage() {
        // Build a writer around a plain file so we can test write_frame's size-checking logic
        // without VIDIOC_S_FMT having succeeded - open() would normally reject this file before
        // we get here, so construct the struct directly for this one test.
        let path = std::env::temp_dir().join("vts_vcam_test_write_check");
        let file = OpenOptions::new().read(true).write(true).create(true).truncate(true).open(&path).unwrap();
        let mut writer = VirtualCameraWriter { file, width: 4, height: 2, rgb_scratch: vec![0u8; 4 * 2 * 3] };
        let wrong_size = vec![0u8; 10];
        assert!(writer.write_frame(&wrong_size).is_err());
        std::fs::remove_file(&path).ok();
    }
}
