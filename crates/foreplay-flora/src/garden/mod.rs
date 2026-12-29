// SPDX-License-Identifier: MPL-2.0
//! Every land plant of Flora with its sliders: trees, shrubs, ferns, grasses, flowers, moss,
//! mushrooms and what lies on the forest floor. Pick a [`LandPlant`], turn the dials of a
//! [`Style`], grow it. [`knobs`] says which sliders to show, [`habit`] where the plant likes to
//! stand. See `docs/design/land-flora.md`.
mod bark;
mod kinds;
mod mesh;
mod banana;
mod bloom;
mod palm;
pub mod spray;
mod plant;
mod small;
mod style;
mod tree;

pub use bark::BarkSite;
pub use kinds::{LandGrown, kinds};
pub use mesh::{LandMesh, LandVertex, Tissue};
pub use plant::{Habit, LandPlant, Sort, habit};
pub use style::{Dial, Finish, Knob, LandLod, Season, Style, knobs};
