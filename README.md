# retinula

A retina model in Rust. Converts images into ganglion cell spike trains.

```
Image
  → DOG receptive field (ON/OFF center-surround)
  → Biphasic temporal filter
  → Contrast gain control
  → Ribbon synapse
  → LIF spike generation
```

## Usage

```rust
use retinula::Retina;

let mut retina = Retina::for_image(64, 64)
    .resolution(32, 32)
    .seed(42);

let image: Vec<f64> = vec![0.5; 64 * 64];
let output = retina.simulate(&image, 0.1);

println!("Total spikes: {}", output.total_spikes());
for cell in &output.on_cells {
    println!("ON cell ({:.0}, {:.0}): {:.1} Hz", cell.x, cell.y, cell.firing_rate);
}
```

### Loading images from PNG or JPEG

```toml
retinula = { version = "0.1", features = ["image-io"] }
```

```rust
use retinula::{Retina, image_io};

let (pixels, w, h) = image_io::load_grayscale_resized("photo.png", 64, 64)?;
let mut retina = Retina::for_image(w, h).resolution(32, 32).seed(42);
let output = retina.simulate(&pixels, 0.1);
```

## Build

```bash
cargo build
cargo test
```

## License

GPL-3.0
