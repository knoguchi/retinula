//! Leaky Integrate-and-Fire (LIF) Spike Generator
//!
//! Standard LIF model:
//!   tau_m * dV/dt = -(V - V_rest) + R * I(t)
//!   if V >= V_threshold:  emit spike, V := V_reset, refractory for t_ref
//!
//! Spike timing is determined by the integration of input current, giving
//! more precise temporal coding than inhomogeneous Poisson. This matters
//! for downstream computations that depend on spike timing (e.g.
//! predictive-coding cortex, STDP).
//!
//! References:
//! - Lapicque (1907) — original integrate-and-fire formulation
//! - Tuckwell (1988) "Introduction to Theoretical Neurobiology"
//! - Gerstner & Kistler (2002) "Spiking Neuron Models"

use rand::Rng;
use rand_distr::{Distribution, Normal};

/// Parameters for the LIF spike generator.
///
/// Defaults are textbook values for cortical/ganglion-like neurons.
#[derive(Clone, Debug)]
pub struct LifParams {
    /// Membrane time constant (seconds). Typical 10-20ms.
    pub tau_m: f64,
    /// Resting potential (mV). V relaxes here in absence of input.
    pub v_rest: f64,
    /// Reset potential after spike (mV).
    pub v_reset: f64,
    /// Spike threshold (mV).
    pub v_threshold: f64,
    /// Absolute refractory period (seconds).
    pub t_refractory: f64,
    /// Input gain: converts driving signal (e.g., ribbon-synapse rate)
    /// into an equivalent voltage offset per second.
    ///
    /// At steady state with input `x`, V approaches `v_rest + input_gain * x`,
    /// so set this so typical inputs push V into the firing regime.
    pub input_gain: f64,
    /// Gaussian noise standard deviation added to input each step.
    /// Set to 0.0 for deterministic LIF.
    pub noise_sigma: f64,
}

impl Default for LifParams {
    fn default() -> Self {
        // Defaults calibrated for ribbon-synapse output (vesicles/s, ~10 at
        // spontaneous to ~300 at peak) so that spontaneous activity produces
        // a few Hz, typical drive lands in the 30–80 Hz range, and only
        // very strong stimuli approach the LIF refractory ceiling.
        //
        // For a constant drive D (vesicles/s), steady-state V ≈ v_rest + input_gain*D.
        // input_gain=0.12 → drive of 10 gives V≈-68.8 (subthreshold, silent),
        // drive of 150 gives V≈-52 (~50 Hz), drive of 300 gives V≈-34 (saturating).
        Self {
            tau_m: 0.015,
            v_rest: -70.0,
            v_reset: -65.0,
            v_threshold: -55.0,
            t_refractory: 0.002,
            input_gain: 0.3,
            noise_sigma: 0.5,
        }
    }
}

/// Leaky integrate-and-fire spike generator.
#[derive(Clone, Debug)]
pub struct LifSpikeGenerator {
    params: LifParams,
    v: f64,
    refractory_remaining: f64,
}

impl LifSpikeGenerator {
    pub fn new(params: LifParams) -> Self {
        let v = params.v_rest;
        Self {
            params,
            v,
            refractory_remaining: 0.0,
        }
    }

    pub fn with_defaults() -> Self {
        Self::new(LifParams::default())
    }

    pub fn reset(&mut self) {
        self.v = self.params.v_rest;
        self.refractory_remaining = 0.0;
    }

    /// Drive the LIF with a sequence of inputs and return spike times (seconds).
    ///
    /// `input` is treated as an instantaneous driving signal proportional to
    /// synaptic current; combined with `params.input_gain` it determines the
    /// effective steady-state voltage.
    pub fn generate<R: Rng>(&mut self, input: &[f64], tdres: f64, rng: &mut R) -> Vec<f64> {
        let noise = if self.params.noise_sigma > 0.0 {
            Some(Normal::new(0.0, self.params.noise_sigma).unwrap())
        } else {
            None
        };

        let mut spikes = Vec::new();
        let alpha = tdres / self.params.tau_m;

        for (i, &drive) in input.iter().enumerate() {
            let t = i as f64 * tdres;

            if self.refractory_remaining > 0.0 {
                self.refractory_remaining -= tdres;
                self.v = self.params.v_reset;
                continue;
            }

            let noise_term = noise.as_ref().map_or(0.0, |n| n.sample(rng));
            let drive_voltage = self.params.input_gain * drive.max(0.0) + noise_term;
            let target = self.params.v_rest + drive_voltage;

            self.v += alpha * (target - self.v);

            if self.v >= self.params.v_threshold {
                spikes.push(t);
                self.v = self.params.v_reset;
                self.refractory_remaining = self.params.t_refractory;
            }
        }

        spikes
    }

    pub fn voltage(&self) -> f64 {
        self.v
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rand::SeedableRng;
    use rand::rngs::StdRng;

    #[test]
    fn silent_with_zero_input() {
        let mut lif = LifSpikeGenerator::new(LifParams {
            noise_sigma: 0.0,
            ..Default::default()
        });
        let mut rng = StdRng::seed_from_u64(42);
        let spikes = lif.generate(&vec![0.0; 10_000], 0.0001, &mut rng);
        assert!(spikes.is_empty(), "deterministic LIF with no input should be silent");
    }

    // Test inputs use ribbon-synapse-scale values (vesicles/s, ~10 at
    // spontaneous to ~300 at peak) — that's the unit the default LifParams
    // is calibrated for.

    #[test]
    fn fires_with_suprathreshold_input() {
        let mut lif = LifSpikeGenerator::new(LifParams {
            noise_sigma: 0.0,
            ..Default::default()
        });
        let mut rng = StdRng::seed_from_u64(42);
        let input = vec![200.0; 10_000];
        let spikes = lif.generate(&input, 0.0001, &mut rng);
        assert!(!spikes.is_empty(), "strong input must produce spikes");
    }

    #[test]
    fn refractory_period_respected() {
        let mut lif = LifSpikeGenerator::new(LifParams {
            noise_sigma: 0.0,
            t_refractory: 0.005,
            ..Default::default()
        });
        let mut rng = StdRng::seed_from_u64(42);
        let input = vec![300.0; 10_000];
        let spikes = lif.generate(&input, 0.0001, &mut rng);
        for pair in spikes.windows(2) {
            let isi = pair[1] - pair[0];
            assert!(isi >= 0.005 - 1e-9, "ISI {} violates 5ms refractory", isi);
        }
    }

    #[test]
    fn firing_rate_scales_with_input() {
        let make = || LifSpikeGenerator::new(LifParams { noise_sigma: 0.0, ..Default::default() });
        let mut rng = StdRng::seed_from_u64(42);
        let tdres = 0.0001;
        let dur_s = 1.0;
        let n = (dur_s / tdres) as usize;

        let mut low = make();
        let mut high = make();
        let n_low = low.generate(&vec![150.0; n], tdres, &mut rng).len();
        let n_high = high.generate(&vec![300.0; n], tdres, &mut rng).len();

        assert!(n_high > n_low, "stronger input must give more spikes: low={}, high={}", n_low, n_high);
    }

    #[test]
    fn physiological_firing_rate_range() {
        // With the calibrated defaults, a steady ribbon-synapse-scale drive
        // should land in the 10–200 Hz range — within physiological bounds
        // for retinal ganglion cells.
        let mut lif = LifSpikeGenerator::with_defaults();
        let mut rng = StdRng::seed_from_u64(42);
        let tdres = 0.0001;
        let dur_s = 1.0;
        let n = (dur_s / tdres) as usize;
        let spikes = lif.generate(&vec![150.0; n], tdres, &mut rng);
        let rate = spikes.len() as f64 / dur_s;
        assert!(rate > 10.0 && rate < 200.0, "expected 10–200 Hz, got {:.1}", rate);
    }
}
