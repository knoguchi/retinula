# retinula

Biologically plausible retina model in Rust. Converts images and image sequences into ganglion cell spike trains.

```
Image
  → DOG receptive field (ON/OFF center-surround)
  → Biphasic temporal filter
  → Contrast gain control (divisive normalization)
  → Ribbon synapse (vesicle dynamics, eccentricity-dependent)
  → LIF spike generation
```

## Features

- **Midget (P) and parasol (M) ganglion cells**, ON-center and OFF-center
- **Center-surround receptive fields** via Difference of Gaussians (Rodieck 1965)
- **Contrast gain control** — divisive normalization based on lowpass-filtered local activity (Shapley & Victor 1979)
- **Eccentricity-dependent adaptation** — fovea vs periphery via the ribbon synapse
- **LIF spike generation** with refractory period and Gaussian noise (Tuckwell 1988, Gerstner & Kistler 2002)
- **Parallel processing** across ganglion cells via Rayon
- Photoreceptor types (rod, L/M/S cones) with spectral sensitivity (Stockman & Sharpe 2000)

## Scope

This is an **engineering implementation** of established retinal mechanisms with published parameter ranges. It is **not** fit to specific electrode recordings, **not** a port of a specific paper, and **not** intended to reproduce any one published model. Each mechanism cites its source; see individual module docs.

If you need a paper-faithful reimplementation of VirtualRetina (Wohrer & Kornprobst 2009), see [Convis](https://github.com/jahuth/convis) (Python, GPL-3.0).

## Usage

```rust
use retinula::Retina;

let mut retina = Retina::for_image(64, 64)
    .resolution(16, 16)
    .sample_rate(1000.0)
    .midget_cells()
    .seed(42);

let image: Vec<f64> = vec![0.5; 64 * 64];
let output = retina.simulate(&image, 0.1);

println!("Total spikes: {}", output.total_spikes());
for cell in &output.on_cells {
    println!("ON cell ({:.0}, {:.0}): {:.1} Hz", cell.x, cell.y, cell.firing_rate);
}
```

Two retinas — one per eye — with different parameters:

```rust
let mut left  = Retina::for_image(64, 64).resolution(16, 16).seed(1);
let mut right = Retina::for_image(64, 64).resolution(16, 16).seed(2).parasol_cells();
```

Presets: `Retina::small(w, h)`, `Retina::medium(w, h)`, `Retina::high_res(w, h)`.

### Loading images from PNG/JPEG

Enable the `image-io` feature:

```toml
[dependencies]
retinula = { version = "0.1", features = ["image-io"] }
```

```rust
use retinula::{Retina, image_io};

let (pixels, w, h) = image_io::load_grayscale("photo.png")?;
let mut retina = Retina::for_image(w, h).resolution(32, 32).seed(42);
let output = retina.simulate(&pixels, 0.1);
```

For megapixel photos, use `load_grayscale_resized(path, w, h)` to downsample
first — running a 16×16 ganglion grid over a 12 MP image wastes memory.

## Build

```bash
cargo build
cargo test
```

## References

- Naka & Rushton (1966) "S-potentials from luminosity units in the retina of fish (Cyprinidae)." J. Physiol.
- Rodieck (1965) "Quantitative analysis of cat retinal ganglion cell response to visual stimuli." Vision Res.
- Shapley & Victor (1979) "The effect of contrast on the transfer properties of cat retinal ganglion cells." J. Physiol.
- Stockman & Sharpe (2000) "The spectral sensitivities of the middle- and long-wavelength-sensitive cones derived from measurements in observers of known genotype." Vision Res.
- Matthews & Bhave (2008) "Sensory Processing at Ribbon Synapses in the Retina and the Cochlea."
- Tuckwell (1988) "Introduction to Theoretical Neurobiology."
- Gerstner & Kistler (2002) "Spiking Neuron Models."

## License

GPL-3.0
