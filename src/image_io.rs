//! Image file loading helpers (PNG/JPEG → grayscale pixel array).
//!
//! Gated behind the `image-io` feature. Enable in `Cargo.toml`:
//!
//! ```toml
//! [dependencies]
//! retinula = { version = "0.1", features = ["image-io"] }
//! ```
//!
//! ```no_run
//! # #[cfg(feature = "image-io")]
//! # fn doc() -> std::io::Result<()> {
//! use retinula::{Retina, image_io};
//!
//! let (pixels, w, h) = image_io::load_grayscale("photo.png")?;
//! let mut retina = Retina::for_image(w, h).resolution(32, 32).seed(42);
//! let output = retina.simulate(&pixels, 0.1);
//! println!("Total spikes: {}", output.total_spikes());
//! # Ok(())
//! # }
//! ```

use image::imageops::FilterType;
use std::io::{Error, ErrorKind};
use std::path::Path;

/// Load an image file (PNG, JPEG) and convert to a row-major grayscale pixel
/// array (0-255 as `f64`). Returns `(pixels, width, height)`.
///
/// Pixel values are 0–255 — the `Retina::simulate` API auto-normalizes them.
///
/// For large images (megapixel photos), prefer [`load_grayscale_resized`] —
/// running a 16×16 ganglion grid over a 12-megapixel image wastes memory
/// since each cell only samples a small neighborhood.
pub fn load_grayscale<P: AsRef<Path>>(path: P) -> std::io::Result<(Vec<f64>, usize, usize)> {
    let img = image::open(path).map_err(image_err)?;
    let gray = img.to_luma8();
    let (w, h) = gray.dimensions();
    let pixels: Vec<f64> = gray.pixels().map(|p| p[0] as f64).collect();
    Ok((pixels, w as usize, h as usize))
}

/// Load an image and resize it to `target_w × target_h` before returning the
/// grayscale pixel array. Uses Lanczos3 filtering for downscaling quality.
pub fn load_grayscale_resized<P: AsRef<Path>>(
    path: P,
    target_w: u32,
    target_h: u32,
) -> std::io::Result<(Vec<f64>, usize, usize)> {
    let img = image::open(path).map_err(image_err)?;
    let gray = img.to_luma8();
    let resized = image::imageops::resize(&gray, target_w, target_h, FilterType::Lanczos3);
    let pixels: Vec<f64> = resized.pixels().map(|p| p[0] as f64).collect();
    Ok((pixels, target_w as usize, target_h as usize))
}

fn image_err(e: image::ImageError) -> Error {
    Error::new(ErrorKind::InvalidData, e)
}

#[cfg(test)]
mod tests {
    use super::*;
    use image::{GrayImage, Luma};
    use tempfile::NamedTempFile;

    fn write_test_png(width: u32, height: u32) -> NamedTempFile {
        let mut img = GrayImage::new(width, height);
        for (x, y, px) in img.enumerate_pixels_mut() {
            // Diagonal gradient — easy to verify directionality after load.
            let v = ((x + y) % 256) as u8;
            *px = Luma([v]);
        }
        let file = NamedTempFile::with_suffix(".png").unwrap();
        img.save(file.path()).unwrap();
        file
    }

    #[test]
    fn roundtrip_grayscale_png() {
        let file = write_test_png(32, 24);
        let (pixels, w, h) = load_grayscale(file.path()).unwrap();
        assert_eq!(w, 32);
        assert_eq!(h, 24);
        assert_eq!(pixels.len(), 32 * 24);
        // (0, 0) → 0, (1, 0) → 1
        assert_eq!(pixels[0], 0.0);
        assert_eq!(pixels[1], 1.0);
    }

    #[test]
    fn resize_changes_dimensions() {
        let file = write_test_png(64, 64);
        let (pixels, w, h) = load_grayscale_resized(file.path(), 16, 16).unwrap();
        assert_eq!(w, 16);
        assert_eq!(h, 16);
        assert_eq!(pixels.len(), 16 * 16);
    }

    #[test]
    fn missing_file_errors_cleanly() {
        let result = load_grayscale("/nonexistent/path/to/image.png");
        assert!(result.is_err());
    }

    #[test]
    fn integrates_with_retina() {
        use crate::Retina;
        // Use a high-contrast checkerboard so the retina has clear DOG drive.
        let block = 4;
        let w = 32u32;
        let h = 32u32;
        let mut img = GrayImage::new(w, h);
        for (x, y, px) in img.enumerate_pixels_mut() {
            let on = ((x as usize / block + y as usize / block) % 2) == 0;
            *px = Luma([if on { 255 } else { 0 }]);
        }
        let file = NamedTempFile::with_suffix(".png").unwrap();
        img.save(file.path()).unwrap();

        let (pixels, lw, lh) = load_grayscale(file.path()).unwrap();
        let mut retina = Retina::for_image(lw, lh).resolution(4, 4).seed(42);
        let output = retina.simulate(&pixels, 0.5);
        assert!(output.total_spikes() > 0, "checkerboard PNG must drive spikes through the retina");
    }
}
