//! Contrast Gain Control
//!
//! Divisive normalization that adjusts ganglion sensitivity based on
//! recent local contrast. Without this, the retina saturates at high
//! contrast and becomes noisy at low contrast.
//!
//! Mechanism: a lowpass-filtered measure of |drive| is used to divide
//! the instantaneous drive. High recent activity → reduced gain.
//!
//! References:
//! - Shapley & Victor (1979) "The effect of contrast on the transfer
//!   properties of cat retinal ganglion cells." J. Physiol.
//! - Wohrer & Kornprobst (2009) "Virtual Retina: a biological retina
//!   model and simulator, with contrast gain control." J. Comp. Neurosci.

/// Contrast gain control via divisive normalization on local activity.
///
/// Output: `drive / (1 + (k * A)^n)` where `A` is a lowpass of `|drive|`.
#[derive(Clone, Debug)]
pub struct ContrastGainControl {
    /// Time constant for local activity estimation (seconds).
    /// Typical: 50-200ms. Wohrer 2009 uses ~100ms.
    tau_gain: f64,
    /// Gain strength `k`. Larger → more suppression at high contrast.
    gain_strength: f64,
    /// Exponent `n`. Typical 1.0-2.0. Wohrer 2009 uses 2.0.
    exponent: f64,
    /// Running estimate of local activity.
    local_activity: f64,
    /// Sample period (seconds).
    tdres: f64,
}

impl ContrastGainControl {
    /// Create with default parameters tuned for typical retinal dynamics.
    pub fn new(sample_rate: f64) -> Self {
        Self::with_params(sample_rate, 0.1, 1.0, 2.0)
    }

    /// Create with explicit parameters.
    ///
    /// - `tau_gain` — local-activity time constant (seconds)
    /// - `gain_strength` — divisive gain `k`
    /// - `exponent` — divisive exponent `n`
    pub fn with_params(sample_rate: f64, tau_gain: f64, gain_strength: f64, exponent: f64) -> Self {
        Self {
            tau_gain,
            gain_strength,
            exponent,
            local_activity: 0.0,
            tdres: 1.0 / sample_rate,
        }
    }

    /// Reset internal state.
    pub fn reset(&mut self) {
        self.local_activity = 0.0;
    }

    /// Process one sample. Output: gain-controlled drive.
    #[inline]
    pub fn process_sample(&mut self, drive: f64) -> f64 {
        let alpha = self.tdres / (self.tau_gain + self.tdres);
        self.local_activity = (1.0 - alpha) * self.local_activity + alpha * drive.abs();

        let suppression = (self.gain_strength * self.local_activity).powf(self.exponent);
        drive / (1.0 + suppression)
    }

    /// Process a time series.
    pub fn process(&mut self, drive: &[f64]) -> Vec<f64> {
        drive.iter().map(|&d| self.process_sample(d)).collect()
    }

    /// Current local activity estimate (for diagnostics).
    pub fn local_activity(&self) -> f64 {
        self.local_activity
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use approx::assert_relative_eq;

    #[test]
    fn low_contrast_input_unattenuated() {
        let mut cgc = ContrastGainControl::new(1000.0);
        // Drive a small constant signal; gain should stay near 1.
        let drive = vec![0.05; 2000];
        let out = cgc.process(&drive);
        // After steady state, output should be close to input (small suppression).
        let last = *out.last().unwrap();
        assert!(last > 0.04 && last <= 0.05, "small input largely passes: got {}", last);
    }

    #[test]
    fn high_contrast_input_attenuated() {
        let mut cgc = ContrastGainControl::new(1000.0);
        // Large constant drive — local_activity grows, output should drop relative to input.
        let drive = vec![5.0; 2000];
        let out = cgc.process(&drive);
        let steady = *out.last().unwrap();
        // Steady-state output should be much smaller than the 5.0 input.
        assert!(steady < 2.5, "high-contrast input must be attenuated: got {}", steady);
        assert!(steady > 0.0, "but not extinguished: got {}", steady);
    }

    #[test]
    fn divisive_not_subtractive() {
        // Zero drive after high-contrast adaptation should still be zero,
        // not pushed negative (which a subtractive rule would do).
        let mut cgc = ContrastGainControl::new(1000.0);
        for _ in 0..2000 {
            cgc.process_sample(5.0);
        }
        let zero_out = cgc.process_sample(0.0);
        assert_relative_eq!(zero_out, 0.0, epsilon = 1e-12);
    }

    #[test]
    fn reset_clears_activity() {
        let mut cgc = ContrastGainControl::new(1000.0);
        for _ in 0..1000 {
            cgc.process_sample(3.0);
        }
        assert!(cgc.local_activity() > 0.5);
        cgc.reset();
        assert_eq!(cgc.local_activity(), 0.0);
    }
}
