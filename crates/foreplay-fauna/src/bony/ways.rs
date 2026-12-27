//! Which way of swimming each kind has. Its [`Stroke`](crate::swim::Stroke) still says how fast it
//! goes and how tightly it turns.

use super::Plan;
use crate::swim::{Way, water};

/// The way of this kind; one that is not named here gets it from its stroke.
pub(super) fn of(plan: &Plan) -> &'static Way {
    match plan.name {
        "trout" | "koi" | "goldkoi" | "carp" => &water::TROUT,
        "kingsalmon" => &water::SALMON,
        "sardine" | "anchovy" => &water::SARDINE,
        "roosterfish" | "dorado" | "greenjack" => &water::JACK,
        "tuna" => &water::TUNA,
        "marlin" => &water::MARLIN,
        // It lies on its side, so its tail beats up and down.
        "halibut" => &water::HALIBUT,
        // It rows a while on its breast fins, then drifts a while.
        "anglerfish" => &water::ANGLERFISH,
        "moray" | "wolfeel" => &water::EEL,
        "sunfish" => &water::SUNFISH,
        "balloonfish" => &water::PUFFER,
        // They fly on their breast fins; surgeonfish do so too.
        "parrotfish" | "cortezrainbow" | "sheephead" | "bluetang" | "yellowtang" => &water::WRASSE,
        "garibaldi" | "cortezangel" | "sergeant" | "kingangel" | "barberfish" | "moorishidol" => {
            &water::ROWER
        }
        "rockfish" | "bluerockfish" | "leopardgrouper" | "kelpbass" | "lingcod" | "cabezon"
        | "piranha" => &water::BASS,
        // Not named yet.
        _ if plan.stroke.lag > 1.0 => &water::EEL,
        _ if plan.stroke.row > 0.7 => &water::ROWER,
        _ if plan.stroke.row > 0.2 => &water::BASS,
        _ if plan.stroke.fast > 2.0 => &water::JACK,
        _ => &water::TROUT,
    }
}
