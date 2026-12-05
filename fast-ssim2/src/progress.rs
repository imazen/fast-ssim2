//! Reporting plans belong to the operation owner; kernel loops count leaf work.
use crate::Ssimulacra2Error;
use how_far::{Complete, PhaseSpec, Pulse, Stages, Total};

fn stopped(error: &Ssimulacra2Error) -> bool {
    matches!(error, Ssimulacra2Error::Cancelled(_))
}

pub(crate) fn scales<T>(
    pulse: &dyn Pulse,
    label: &'static str,
    count: usize,
    work: impl FnOnce(&dyn Pulse) -> Result<T, Ssimulacra2Error>,
) -> Result<T, Ssimulacra2Error> {
    // Pulse::plan allocates even for NoPulse and StopOnly. Retain the original
    // cancellation policy and bypass both phase planning and its allocations.
    if !pulse.may_report() {
        return work(pulse);
    }
    let mut stages = Stages::new(
        pulse,
        &[PhaseSpec::new(label, 1, Total::Exact(count as u64))],
    );
    let result = stages.run_classified(stopped, work);
    stages.complete_classified(result, stopped)
}

pub(crate) fn unit<T>(
    pulse: &dyn Pulse,
    label: &'static str,
    work: impl FnOnce(&dyn Pulse) -> Result<T, Ssimulacra2Error>,
) -> Result<T, Ssimulacra2Error> {
    scales(pulse, label, 1, |leaf| {
        let out = work(leaf)?;
        let mut pace = how_far::Paced::new(leaf, 1);
        pace.step(1).map_err(Ssimulacra2Error::Cancelled)?;
        pace.finish().map_err(Ssimulacra2Error::Cancelled)?;
        Ok(out)
    })
}
