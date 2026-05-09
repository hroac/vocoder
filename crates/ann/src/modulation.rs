use crate::routing::Router;

/// Applies internal modulation from subjective bounds (Ti/Fi) to adjust paths.
pub struct GlobalModulator;

impl GlobalModulator {
    pub fn apply(router: &mut Router, modulation_factor: f32) {
        router.route_confidence *= modulation_factor;
        // Keep confidence bounded
        router.route_confidence = router.route_confidence.clamp(0.1, 5.0);
    }
}
