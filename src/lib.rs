//! Retinula — biologically plausible retina model.
//!
//! Converts images and image sequences into ganglion cell spike trains via:
//!
//! ```text
//! Image
//!   → DOG receptive field (Difference of Gaussians, ON/OFF center-surround)
//!   → Biphasic temporal filter
//!   → Contrast gain control (divisive normalization)
//!   → Ribbon synapse (vesicle dynamics, eccentricity-dependent)
//!   → LIF spike generation (Leaky Integrate-and-Fire)
//! ```
//!
//! Each mechanism uses established biological formulations with cited
//! parameter ranges — not fit to specific electrode recordings. See
//! individual module docs for citations.
//!
//! # Example
//!
//! ```no_run
//! use retinula::Retina;
//!
//! let mut retina = Retina::for_image(64, 64)
//!     .resolution(16, 16)
//!     .sample_rate(1000.0)
//!     .midget_cells()
//!     .seed(42);
//!
//! let image: Vec<f64> = vec![0.5; 64 * 64];
//! let output = retina.simulate(&image, 0.1);
//! println!("Total spikes: {}", output.total_spikes());
//! ```
//!
//! # Modules
//!
//! - [`photoreceptor`] — rod and cone (L/M/S) photoreceptors, Weber adaptation
//! - [`ganglion`] — midget/parasol ON/OFF ganglion cells with DOG fields
//! - [`contrast_gain`] — divisive contrast gain control
//! - [`lif`] — leaky integrate-and-fire spike generator
//! - [`ribbon_synapse`] — ribbon synapse vesicle dynamics
//! - [`model`] — full retina model combining all stages

pub mod contrast_gain;
pub mod ganglion;
#[cfg(feature = "image-io")]
pub mod image_io;
pub mod lif;
pub mod model;
pub mod photoreceptor;
pub mod ribbon_synapse;

pub use contrast_gain::ContrastGainControl;
pub use ganglion::{GanglionCell, GanglionCellType, ReceptiveField};
pub use lif::{LifParams, LifSpikeGenerator};
pub use model::{CellOutput, Retina, RetinaConfig, RetinaOutput};
pub use photoreceptor::{ConeType, Photoreceptor, PhotoreceptorType};
pub use ribbon_synapse::{RibbonSynapse, RibbonSynapseConfig};
