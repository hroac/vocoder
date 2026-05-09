pub mod routing;
pub mod modulation;

pub use routing::Router;
pub use modulation::GlobalModulator;
use serde::{Deserialize, Serialize};

#[derive(Clone, Serialize, Deserialize)]
pub struct GlobalAnn {
    pub router: Router,
}

impl GlobalAnn {
    pub fn new() -> Self {
        Self {
            router: Router::new(),
        }
    }
}
