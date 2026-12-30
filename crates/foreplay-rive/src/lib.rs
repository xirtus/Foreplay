//! Living layers that break.
//!
//! A [`Sheet`] is a layer of a body: skin, or the wall of muscle under it. It is
//! stretched a little at rest, as skin is, so a cut gapes by itself. A layer
//! hangs on the one below by the loose white web that a hunter's knife frees,
//! and peels off when that web gives way.
//!
//! What the pull does depends on the stuff. Skin does not rip from a cut: its
//! fibres turn into the pull and the end of the cut only rounds off (Yang and
//! others, *On the tear resistance of skin*, Nature Communications, 2015). It
//! has to be cut, by a blade or by the cheek teeth ([`Rive::shear`]). Muscle
//! splits from the end of a cut on, where the pull is strongest.
//!
//! [`Blood`] wells out of each break, runs down over whatever lies below, and
//! drips off.

mod blood;
mod fast;
mod meat;
mod sheet;

pub use blood::{Blood, Drop, Mark};
pub use meat::{Bit, Grain, Meat, Raw, Voxels};
pub use sheet::{Break, Free, Hold, Rive, Sheet, Stuff};
