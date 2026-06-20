//! Feed an image to retinula and print the spike output.
//!
//! Run with:
//!     cargo run --release --example simulate_image --features image-io -- path/to/image.png
//!
//! The image is loaded as grayscale, resized to 64×64, and fed to a 32×32
//! ganglion cell grid simulating 100 ms of viewing.

use retinula::{Retina, image_io};

fn main() -> std::io::Result<()> {
    let path = std::env::args().nth(1).unwrap_or_else(|| {
        eprintln!("Usage: cargo run --release --example simulate_image --features image-io -- <image.png>");
        std::process::exit(1);
    });

    // Downsample to a retina-appropriate size; 32×32 cells × ~2 px/cell ≈ 64×64.
    let (pixels, w, h) = image_io::load_grayscale_resized(&path, 64, 64)?;
    println!("Loaded {} → {}×{} pixels", path, w, h);

    let mut retina = Retina::for_image(w, h)
        .resolution(32, 32)
        .midget_cells()
        .seed(42);

    let duration_s = 0.1;
    let output = retina.simulate(&pixels, duration_s);

    println!(
        "Simulated {:.0} ms, {} cells ({} ON + {} OFF)",
        duration_s * 1000.0,
        output.on_cells.len() + output.off_cells.len(),
        output.on_cells.len(),
        output.off_cells.len(),
    );
    println!("Total spikes: {}", output.total_spikes());

    let on_rates: Vec<f64> = output.on_cells.iter().map(|c| c.firing_rate).collect();
    let off_rates: Vec<f64> = output.off_cells.iter().map(|c| c.firing_rate).collect();
    println!(
        "ON  cells: mean {:.1} Hz, max {:.1} Hz",
        on_rates.iter().sum::<f64>() / on_rates.len() as f64,
        on_rates.iter().cloned().fold(0.0f64, f64::max),
    );
    println!(
        "OFF cells: mean {:.1} Hz, max {:.1} Hz",
        off_rates.iter().sum::<f64>() / off_rates.len() as f64,
        off_rates.iter().cloned().fold(0.0f64, f64::max),
    );

    println!("\nON firing-rate heatmap (32×32, brighter = higher rate):");
    print_heatmap(&output.on_firing_rate_map(32, 32));

    println!("\nOFF firing-rate heatmap:");
    print_heatmap(&output.off_firing_rate_map(32, 32));

    Ok(())
}

fn print_heatmap(map: &[Vec<f64>]) {
    let max = map
        .iter()
        .flatten()
        .cloned()
        .fold(0.0f64, f64::max)
        .max(1e-9);
    let chars = [' ', '.', ':', '-', '=', '+', '*', '#', '%', '@'];
    for row in map {
        for &v in row {
            let i = ((v / max) * (chars.len() - 1) as f64) as usize;
            print!("{}", chars[i.min(chars.len() - 1)]);
        }
        println!();
    }
}
