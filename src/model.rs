//! Retina model — converts images to ganglion-cell spike trains.
//!
//! ```text
//! image → DOG receptive field → biphasic temporal → CGC → ribbon synapse → LIF spikes
//! ```
//!
//! The canonical API is the [`Retina`] struct with builder methods.

use crate::ganglion::{GanglionCell, GanglionCellType};
use crate::photoreceptor::gray_to_luminance;
use rand::Rng;
use rand::SeedableRng;
use rand::rngs::StdRng;
use rayon::prelude::*;

/// Configuration for a retina.
#[derive(Clone, Debug)]
pub struct RetinaConfig {
    /// Sample rate for temporal processing (Hz).
    pub sample_rate: f64,
    /// Number of ganglion cells horizontally.
    pub cells_x: usize,
    /// Number of ganglion cells vertically.
    pub cells_y: usize,
    /// Receptive field center radius (pixels).
    pub rf_radius: f64,
    /// Include ON-center cells.
    pub include_on: bool,
    /// Include OFF-center cells.
    pub include_off: bool,
    /// Cell type (the ON/OFF half of the enum is ignored — both polarities
    /// are emitted when `include_on`/`include_off` are set; only Midget vs
    /// Parasol matters here).
    pub cell_type: GanglionCellType,
    /// Random seed (None for entropy).
    pub seed: Option<u64>,
    /// Pixels per degree of visual angle (for eccentricity calculation).
    pub pixels_per_degree: f64,
    /// Use eccentricity-dependent ribbon-synapse adaptation.
    pub use_eccentricity: bool,
}

impl Default for RetinaConfig {
    fn default() -> Self {
        Self {
            sample_rate: 1000.0,
            cells_x: 16,
            cells_y: 16,
            rf_radius: 2.0,
            include_on: true,
            include_off: true,
            cell_type: GanglionCellType::MidgetOn,
            seed: None,
            pixels_per_degree: 30.0,
            use_eccentricity: true,
        }
    }
}

/// Output for a single ganglion cell.
#[derive(Clone, Debug)]
pub struct CellOutput {
    pub x: f64,
    pub y: f64,
    pub is_on: bool,
    pub spike_times: Vec<f64>,
    pub firing_rate: f64,
}

/// Output for one simulate() call across all cells.
#[derive(Clone, Debug)]
pub struct RetinaOutput {
    pub on_cells: Vec<CellOutput>,
    pub off_cells: Vec<CellOutput>,
    pub duration: f64,
    pub image_width: usize,
    pub image_height: usize,
}

impl RetinaOutput {
    /// All spikes as `(cell_index_within_polarity, time, is_on)`, sorted by time.
    pub fn all_spike_times(&self) -> Vec<(usize, f64, bool)> {
        let mut spikes = Vec::new();
        for (i, cell) in self.on_cells.iter().enumerate() {
            for &t in &cell.spike_times {
                spikes.push((i, t, true));
            }
        }
        for (i, cell) in self.off_cells.iter().enumerate() {
            for &t in &cell.spike_times {
                spikes.push((i, t, false));
            }
        }
        spikes.sort_by(|a, b| a.1.partial_cmp(&b.1).unwrap());
        spikes
    }

    /// Total spike count across all cells.
    pub fn total_spikes(&self) -> usize {
        self.on_cells.iter().map(|c| c.spike_times.len()).sum::<usize>()
            + self.off_cells.iter().map(|c| c.spike_times.len()).sum::<usize>()
    }

    /// Firing-rate heatmap (cells_y rows × cells_x cols) for ON cells.
    pub fn on_firing_rate_map(&self, cells_x: usize, cells_y: usize) -> Vec<Vec<f64>> {
        rate_map(&self.on_cells, cells_x, cells_y)
    }

    /// Firing-rate heatmap (cells_y rows × cells_x cols) for OFF cells.
    pub fn off_firing_rate_map(&self, cells_x: usize, cells_y: usize) -> Vec<Vec<f64>> {
        rate_map(&self.off_cells, cells_x, cells_y)
    }
}

fn rate_map(cells: &[CellOutput], cells_x: usize, cells_y: usize) -> Vec<Vec<f64>> {
    // Cells were laid out as (yi * cells_x + xi) in build_cells, so the index
    // alone gives the grid position. Using cell.x/cell.y in pixels would alias
    // — multiple pixel positions hit the same grid bucket on uneven spacing.
    let mut map = vec![vec![0.0; cells_x]; cells_y];
    for (i, cell) in cells.iter().enumerate() {
        let xi = i % cells_x;
        let yi = i / cells_x;
        if yi < cells_y && xi < cells_x {
            map[yi][xi] = cell.firing_rate;
        }
    }
    map
}

/// A configured retina — one "eye" you can simulate images against.
///
/// Image dimensions are fixed at construction since cell positions and
/// eccentricities depend on them. Builder methods rebuild the cell grid
/// as needed.
///
/// Multiple `Retina` instances can coexist with independent parameters,
/// which is the natural way to model stereo eyes, foveal-vs-peripheral
/// patches, or species-specific retinas.
///
/// # Example
///
/// ```no_run
/// use retinula::Retina;
///
/// let mut retina = Retina::for_image(64, 64)
///     .resolution(16, 16)
///     .sample_rate(1000.0)
///     .midget_cells()
///     .seed(42);
///
/// let image: Vec<f64> = vec![0.5; 64 * 64];
/// let output = retina.simulate(&image, 0.1);
/// println!("Total spikes: {}", output.total_spikes());
/// ```
#[derive(Clone)]
pub struct Retina {
    config: RetinaConfig,
    image_width: usize,
    image_height: usize,
    on_cells: Vec<GanglionCell>,
    off_cells: Vec<GanglionCell>,
}

impl Retina {
    /// Create a retina for images of the given pixel dimensions, with default config.
    pub fn for_image(width: usize, height: usize) -> Self {
        Self::with_config(RetinaConfig::default(), width, height)
    }

    /// Create a small (8×8 cells) retina — fast, for tests and prototyping.
    pub fn small(width: usize, height: usize) -> Self {
        let config = RetinaConfig {
            cells_x: 8,
            cells_y: 8,
            rf_radius: 2.0,
            ..Default::default()
        };
        Self::with_config(config, width, height)
    }

    /// Create a medium (16×16 cells) retina.
    pub fn medium(width: usize, height: usize) -> Self {
        let config = RetinaConfig {
            cells_x: 16,
            cells_y: 16,
            rf_radius: 3.0,
            ..Default::default()
        };
        Self::with_config(config, width, height)
    }

    /// Create a high-resolution (32×32 cells) retina.
    pub fn high_res(width: usize, height: usize) -> Self {
        let config = RetinaConfig {
            cells_x: 32,
            cells_y: 32,
            rf_radius: 4.0,
            ..Default::default()
        };
        Self::with_config(config, width, height)
    }

    /// Create from an explicit [`RetinaConfig`] and image dimensions.
    pub fn with_config(config: RetinaConfig, image_width: usize, image_height: usize) -> Self {
        let (on_cells, off_cells) = build_cells(&config, image_width, image_height);
        Self {
            config,
            image_width,
            image_height,
            on_cells,
            off_cells,
        }
    }

    // ----- builder methods -----

    /// Set the ganglion cell grid resolution. Rebuilds cells.
    pub fn resolution(mut self, cells_x: usize, cells_y: usize) -> Self {
        self.config.cells_x = cells_x;
        self.config.cells_y = cells_y;
        self.rebuild_cells();
        self
    }

    /// Set the temporal sample rate (Hz). Rebuilds cells.
    pub fn sample_rate(mut self, fs: f64) -> Self {
        self.config.sample_rate = fs;
        self.rebuild_cells();
        self
    }

    /// Set pixels-per-degree (visual angle scale). Affects eccentricity.
    pub fn pixels_per_degree(mut self, ppd: f64) -> Self {
        self.config.pixels_per_degree = ppd;
        self.rebuild_cells();
        self
    }

    /// Set receptive-field center radius (pixels).
    pub fn rf_radius(mut self, px: f64) -> Self {
        self.config.rf_radius = px;
        self.rebuild_cells();
        self
    }

    /// Set the cell type (Midget vs Parasol). The ON/OFF variant of the enum
    /// is ignored — both polarities are emitted per `include_on`/`include_off`.
    pub fn cell_type(mut self, t: GanglionCellType) -> Self {
        self.config.cell_type = t;
        self.rebuild_cells();
        self
    }

    /// Use midget (P-pathway) cells — high spatial resolution, color-opponent in primates.
    pub fn midget_cells(self) -> Self {
        self.cell_type(GanglionCellType::MidgetOn)
    }

    /// Use parasol (M-pathway) cells — high temporal resolution, motion sensitive.
    pub fn parasol_cells(self) -> Self {
        self.cell_type(GanglionCellType::ParasolOn)
    }

    /// Only emit ON-center cells.
    pub fn on_cells_only(mut self) -> Self {
        self.config.include_on = true;
        self.config.include_off = false;
        self.rebuild_cells();
        self
    }

    /// Only emit OFF-center cells.
    pub fn off_cells_only(mut self) -> Self {
        self.config.include_on = false;
        self.config.include_off = true;
        self.rebuild_cells();
        self
    }

    /// Disable eccentricity-dependent adaptation — all cells treated as foveal.
    pub fn no_eccentricity(mut self) -> Self {
        self.config.use_eccentricity = false;
        self.rebuild_cells();
        self
    }

    /// Set the random seed for reproducibility.
    pub fn seed(mut self, seed: u64) -> Self {
        self.config.seed = Some(seed);
        self
    }

    /// View the underlying configuration.
    pub fn config(&self) -> &RetinaConfig {
        &self.config
    }

    /// Image dimensions this retina was built for.
    pub fn image_size(&self) -> (usize, usize) {
        (self.image_width, self.image_height)
    }

    /// Number of ON cells in the grid.
    pub fn num_on_cells(&self) -> usize {
        self.on_cells.len()
    }

    /// Number of OFF cells in the grid.
    pub fn num_off_cells(&self) -> usize {
        self.off_cells.len()
    }

    /// Reset all ganglion cell state (filters, synapses, LIF voltages).
    pub fn reset(&mut self) {
        for cell in &mut self.on_cells {
            cell.reset();
        }
        for cell in &mut self.off_cells {
            cell.reset();
        }
    }

    fn rebuild_cells(&mut self) {
        let (on, off) = build_cells(&self.config, self.image_width, self.image_height);
        self.on_cells = on;
        self.off_cells = off;
    }

    // ----- simulation -----

    /// Simulate the retina's response to a static image held for `duration_s` seconds.
    ///
    /// `image` must have `image_width * image_height` pixels (row-major).
    /// Pixel values can be 0.0–1.0 or 0–255; auto-normalized.
    pub fn simulate(&mut self, image: &[f64], duration_s: f64) -> RetinaOutput {
        let processed = preprocess_image(image);
        let width = self.image_width;
        let height = self.image_height;
        self.dispatch(duration_s, move |cell, rng| {
            cell.process_static_image(&processed, width, height, duration_s, rng)
        })
    }

    /// Simulate against a sequence of frames (video). Duration is derived from
    /// frame count and sample rate.
    pub fn simulate_sequence(&mut self, images: &[Vec<f64>]) -> RetinaOutput {
        let duration_s = images.len() as f64 / self.config.sample_rate;
        let processed: Vec<Vec<f64>> = images.iter().map(|img| preprocess_image(img)).collect();
        let width = self.image_width;
        let height = self.image_height;
        self.dispatch(duration_s, move |cell, rng| {
            cell.process_images(&processed, width, height, rng)
        })
    }

    fn dispatch<F>(&mut self, duration_s: f64, run: F) -> RetinaOutput
    where
        F: Fn(&mut GanglionCell, &mut StdRng) -> Vec<f64> + Sync,
    {
        let mut base_rng: StdRng = match self.config.seed {
            Some(seed) => StdRng::seed_from_u64(seed),
            None => StdRng::from_entropy(),
        };

        let num_on = self.on_cells.len();
        let num_off = self.off_cells.len();
        let seeds: Vec<u64> = (0..num_on + num_off).map(|_| base_rng.gen()).collect();

        let on_outputs: Vec<CellOutput> = self
            .on_cells
            .par_iter_mut()
            .zip(seeds[..num_on].par_iter())
            .map(|(cell, &seed)| simulate_one(cell, seed, true, duration_s, &run))
            .collect();

        let off_outputs: Vec<CellOutput> = self
            .off_cells
            .par_iter_mut()
            .zip(seeds[num_on..].par_iter())
            .map(|(cell, &seed)| simulate_one(cell, seed, false, duration_s, &run))
            .collect();

        RetinaOutput {
            on_cells: on_outputs,
            off_cells: off_outputs,
            duration: duration_s,
            image_width: self.image_width,
            image_height: self.image_height,
        }
    }
}

fn simulate_one<F>(
    cell: &mut GanglionCell,
    seed: u64,
    is_on: bool,
    duration_s: f64,
    run: &F,
) -> CellOutput
where
    F: Fn(&mut GanglionCell, &mut StdRng) -> Vec<f64>,
{
    let mut rng = StdRng::seed_from_u64(seed);
    let spikes = run(cell, &mut rng);
    let firing_rate = spikes.len() as f64 / duration_s;
    CellOutput {
        x: cell.receptive_field.x,
        y: cell.receptive_field.y,
        is_on,
        spike_times: spikes,
        firing_rate,
    }
}

fn preprocess_image(image: &[f64]) -> Vec<f64> {
    let max_val = image.iter().cloned().fold(0.0f64, f64::max);
    if max_val > 1.0 {
        image.iter().map(|&p| gray_to_luminance(p / 255.0)).collect()
    } else {
        image.iter().map(|&p| gray_to_luminance(p)).collect()
    }
}

fn build_cells(
    config: &RetinaConfig,
    image_width: usize,
    image_height: usize,
) -> (Vec<GanglionCell>, Vec<GanglionCell>) {
    let mut on_cells = Vec::new();
    let mut off_cells = Vec::new();

    let spacing_x = image_width as f64 / config.cells_x as f64;
    let spacing_y = image_height as f64 / config.cells_y as f64;
    let center_x = image_width as f64 / 2.0;
    let center_y = image_height as f64 / 2.0;

    let is_parasol = matches!(
        config.cell_type,
        GanglionCellType::ParasolOn | GanglionCellType::ParasolOff
    );

    for yi in 0..config.cells_y {
        for xi in 0..config.cells_x {
            let x = (xi as f64 + 0.5) * spacing_x;
            let y = (yi as f64 + 0.5) * spacing_y;

            let eccentricity_deg = if config.use_eccentricity {
                GanglionCell::eccentricity_from_position(
                    x,
                    y,
                    center_x,
                    center_y,
                    config.pixels_per_degree,
                )
            } else {
                0.0
            };

            if config.include_on {
                let cell = if is_parasol {
                    GanglionCell::parasol_on(x, y, config.rf_radius, config.sample_rate, eccentricity_deg)
                } else {
                    GanglionCell::midget_on(x, y, config.rf_radius, config.sample_rate, eccentricity_deg)
                };
                on_cells.push(cell);
            }

            if config.include_off {
                let cell = if is_parasol {
                    GanglionCell::parasol_off(x, y, config.rf_radius, config.sample_rate, eccentricity_deg)
                } else {
                    GanglionCell::midget_off(x, y, config.rf_radius, config.sample_rate, eccentricity_deg)
                };
                off_cells.push(cell);
            }
        }
    }

    (on_cells, off_cells)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn builder_chains() {
        let r = Retina::for_image(64, 64)
            .resolution(8, 8)
            .sample_rate(2000.0)
            .pixels_per_degree(20.0)
            .midget_cells()
            .on_cells_only()
            .seed(7);
        let c = r.config();
        assert_eq!(c.cells_x, 8);
        assert_eq!(c.cells_y, 8);
        assert_eq!(c.sample_rate, 2000.0);
        assert_eq!(c.pixels_per_degree, 20.0);
        assert_eq!(c.cell_type, GanglionCellType::MidgetOn);
        assert!(c.include_on && !c.include_off);
        assert_eq!(c.seed, Some(7));
        assert_eq!(r.num_off_cells(), 0);
        assert_eq!(r.num_on_cells(), 64);
    }

    /// Build a checkerboard-style high-contrast image — produces clear DOG
    /// responses across the cell grid so we can verify spike production.
    fn checkerboard(w: usize, h: usize, block: usize) -> Vec<f64> {
        (0..h)
            .flat_map(|y| (0..w).map(move |x| if (x / block + y / block) % 2 == 0 { 1.0 } else { 0.0 }))
            .collect()
    }

    #[test]
    fn simulate_basic() {
        let mut retina = Retina::for_image(32, 32).resolution(4, 4).seed(42);
        let image = checkerboard(32, 32, 8);
        let out = retina.simulate(&image, 0.5);
        assert_eq!(out.on_cells.len(), 16);
        assert_eq!(out.off_cells.len(), 16);
        assert!(out.total_spikes() > 0, "checkerboard must drive at least some spikes");
    }

    #[test]
    fn two_independent_retinas() {
        let mut left = Retina::for_image(32, 32).resolution(4, 4).seed(1);
        let mut right = Retina::for_image(32, 32).resolution(4, 4).seed(1).no_eccentricity();
        let image = checkerboard(32, 32, 8);
        let a = left.simulate(&image, 0.5);
        let b = right.simulate(&image, 0.5);
        let a_count = a.total_spikes();
        let b_count = b.total_spikes();
        assert!(a_count > 0 && b_count > 0);
        println!("with eccentricity: {} spikes, without: {} spikes", a_count, b_count);
    }

    #[test]
    fn presets_compile() {
        let _ = Retina::small(32, 32);
        let _ = Retina::medium(64, 64);
        let _ = Retina::high_res(128, 128);
    }

    #[test]
    fn on_off_response_difference() {
        let mut retina = Retina::for_image(32, 32).resolution(1, 1).rf_radius(5.0).seed(42);
        let bright = vec![0.9; 32 * 32];
        let dark = vec![0.1; 32 * 32];
        let b = retina.simulate(&bright, 0.2);
        retina.reset();
        let d = retina.simulate(&dark, 0.2);
        let on_b = b.on_cells[0].firing_rate;
        let on_d = d.on_cells[0].firing_rate;
        let off_b = b.off_cells[0].firing_rate;
        let off_d = d.off_cells[0].firing_rate;
        println!("ON bright={} dark={}, OFF bright={} dark={}", on_b, on_d, off_b, off_d);
    }
}
