//! Face sculpt controls: named sliders for nose, eyes, brows, cheekbones,
//! jaw, chin and lips, on top of the learned head shape.
//!
//! Each control is our own regional displacement with a smooth, compact
//! falloff, placed on landmarks measured on the MHR mean head (centimetres,
//! feet on y = 0). Vertices are matched through the mean, so a control moves
//! the same part of any face the learned head components make, like a UV
//! region. Sliders run -1 .. 1 (0 = as learned); a slider at 1 is a strong
//! but still human change. Eyes, lashes and brows are built from the moved
//! surface, so they follow.
//!
//! These are original controls: nothing here comes from MetaHuman or any
//! other face rig's data.

use bevy_math::Vec3;

/// Height of the MHR mean body the landmarks were measured on (cm).
pub const MEAN_HEIGHT_CM: f32 = 172.59;

/// One slider per field, -1 .. 1, 0 = the learned face unchanged.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct FaceSculpt {
    /// Longer nose (tip lower and further out) vs shorter.
    pub nose_length: f32,
    /// Wider nose base and alae vs narrower.
    pub nose_width: f32,
    /// Higher nasal bridge (dorsum) vs flatter.
    pub nose_bridge: f32,
    /// Dorsal hump (Roman / aquiline nose) vs a scooped (concave) profile.
    pub nose_hump: f32,
    /// Tip turned up vs drooping.
    pub nose_tip_up: f32,
    /// Tip projects further from the face vs closer.
    pub nose_projection: f32,
    /// Nostrils flare out vs pinch in.
    pub nostril_flare: f32,
    /// Classical (statue) profile: the ridge runs in one straight line from
    /// the brow to the tip, with the dip at the top filled in. No hump, no hook.
    pub nose_classic: f32,
    /// Wider nasal bridge (dorsum) vs a thin, fine one.
    pub nose_bridge_width: f32,
    /// Broad, round tip vs a narrow, refined one.
    pub nose_tip_width: f32,
    /// Eyes set further apart vs closer.
    pub eye_spacing: f32,
    /// Larger eye openings vs smaller.
    pub eye_size: f32,
    /// Outer corners up (positive canthal tilt) vs down.
    pub eye_tilt: f32,
    /// Eyes set deeper vs more prominent.
    pub eye_depth: f32,
    /// Brows higher vs lower.
    pub brow_height: f32,
    /// Stronger brow ridge vs smoother.
    pub brow_ridge: f32,
    /// Cheekbones higher vs lower.
    pub cheekbone_height: f32,
    /// Wider, more prominent cheekbones vs flatter.
    pub cheekbone_width: f32,
    /// Fuller cheeks vs hollow.
    pub cheek_fullness: f32,
    /// Wider jaw at the angles vs narrower.
    pub jaw_width: f32,
    /// Sharper, lower jaw angle vs a soft, rounded one.
    pub jaw_angle: f32,
    /// Longer chin vs shorter.
    pub chin_length: f32,
    /// Chin projects forward vs recedes.
    pub chin_projection: f32,
    /// Broad, square chin vs narrow, pointed.
    pub chin_width: f32,
    /// Fuller lips vs thinner.
    pub lip_fullness: f32,
    /// Fuller upper lip relative to the lower vs the other way.
    pub upper_lip_ratio: f32,
    /// Wider mouth vs narrower.
    pub mouth_width: f32,
    /// Taller forehead vs shorter.
    pub forehead_height: f32,
    /// Wider whole face vs narrower (leaner).
    pub face_width: f32,
    /// Eyes, nose and mouth sit higher on the head vs lower (a taller cranium).
    pub feature_level: f32,
    /// Lids open taller (rounder eyes) vs narrower, at the same eye width.
    pub eye_open: f32,
    /// Lower face tapers in to a small chin vs stays broad.
    pub face_taper: f32,
    /// Thicker neck vs slimmer.
    pub neck_width: f32,
    /// Wider skull and face, ears included, vs a narrower head.
    pub head_width: f32,
    /// Longer lower face (mouth, jaw and chin move together) vs shorter.
    pub face_length: f32,
    /// Taller red of the upper lip (its border rises, the seam stays).
    pub upper_lip_height: f32,
    /// Taller red of the lower lip (its border drops, the seam stays).
    pub lower_lip_height: f32,
    /// Mouth corners up (+) or down (-).
    pub mouth_corner: f32,
    /// Longer eye openings, corner to corner.
    pub eye_width: f32,
    /// Higher (+) or deeper (-) nose root between the eyes.
    pub nose_radix: f32,
    /// Deeper hollow between the upper lid and the brow.
    pub socket_hollow: f32,
    /// Throat further forward under the chin (a short underside) vs back.
    pub neck_front: f32,
    /// Ears sit higher vs lower.
    pub ear_height: f32,
    /// Larger vs smaller ears.
    pub ear_size: f32,
    /// Ears stand out from the head vs lie flat.
    pub ear_out: f32,
    /// Ears sit further back vs forward.
    pub ear_back: f32,
    /// The top and back of the ear stand free of the head vs joined to it by
    /// a web of skin, as the scans leave it.
    pub ear_free: f32,
    /// The folds inside the ear: the inner ridge with its two arms and the
    /// groove under the rim, vs a smooth plate.
    pub ear_folds: f32,
    /// The soft-patch controls (temples, brow bone ends, creases, skull),
    /// in [`RELIEF`] order; set them by name.
    relief: Relief,
}

/// Values of the soft-patch controls, in [`RELIEF`] order.
#[derive(Debug, Clone, Copy, PartialEq)]
struct Relief([f32; RELIEF_COUNT]);

impl Default for Relief {
    fn default() -> Self {
        Self([0.0; RELIEF_COUNT])
    }
}

/// Number of [`RELIEF`] controls.
const RELIEF_COUNT: usize = 69;

/// Controls that each push one soft patch of the face or skull: name, centre,
/// radii and move in centimetres on the mean head's left half (x is mirrored).
const RELIEF: [(&str, Vec3, Vec3, Vec3); RELIEF_COUNT] = [
    // Outer end of the brow bone, over the eye's outer corner: forward vs back.
    ("brow_tail", Vec3::new(5.3, 164.0, 10.6), Vec3::new(2.0, 1.6, 2.8), Vec3::new(0.12, 0.0, 0.4)),
    // The bone between the brows: forward vs flat.
    ("glabella", Vec3::new(0.0, 165.0, 13.4), Vec3::new(1.9, 1.6, 2.0), Vec3::new(0.0, 0.0, 0.35)),
    // Fuller temples vs hollow.
    ("temple", Vec3::new(6.6, 165.6, 7.5), Vec3::new(2.2, 3.2, 4.0), Vec3::new(0.4, 0.0, 0.08)),
    // Fuller cheek between cheekbone and jaw vs a hollow line.
    ("cheek_line", Vec3::new(5.5, 156.0, 8.6), Vec3::new(2.4, 2.8, 4.0), Vec3::new(0.35, 0.0, 0.2)),
    // Fuller front cheek beside the nose vs flat.
    ("cheek_front", Vec3::new(2.8, 160.0, 12.4), Vec3::new(1.7, 1.8, 2.2), Vec3::new(0.0, 0.0, 0.3)),
    // Fold of the upper lid hangs lower and fuller vs lifted.
    ("lid_hood", Vec3::new(3.6, 163.3, 12.3), Vec3::new(2.4, 0.6, 1.6), Vec3::new(0.0, -0.18, 0.12)),
    // Broader side walls of the nose vs pinched.
    ("nose_side", Vec3::new(1.2, 160.8, 13.4), Vec3::new(0.9, 1.7, 1.5), Vec3::new(0.16, 0.0, 0.12)),
    // Inner eye corner reaches toward the nose, low, with its tear duct.
    ("eye_corner_in", Vec3::new(1.95, 162.09, 11.6), Vec3::new(1.0, 0.9, 1.8), Vec3::new(-0.36, -0.06, 0.0)),
    // Outer eye corner reaches toward the temple.
    ("eye_corner_out", Vec3::new(4.65, 162.08, 11.0), Vec3::new(1.3, 0.9, 2.0), Vec3::new(0.36, 0.0, -0.1)),
    // Outer eye corner sits higher vs lower.
    ("eye_corner_lift", Vec3::new(4.65, 162.08, 11.0), Vec3::new(1.3, 1.0, 2.0), Vec3::new(0.0, 0.25, 0.0)),
    // Rounder upper lid: its middle arches higher over the iris.
    ("lid_arch", Vec3::new(3.2, 162.8, 12.4), Vec3::new(1.5, 0.75, 1.6), Vec3::new(0.0, 0.22, 0.03)),
    // Nostril wings sit higher vs lower.
    ("nostril_height", Vec3::new(1.6, 158.7, 13.5), Vec3::new(1.0, 1.1, 1.6), Vec3::new(0.0, 0.28, 0.0)),
    // The columella and nose base sit lower vs higher.
    ("nose_base", Vec3::new(0.0, 158.1, 14.3), Vec3::new(1.0, 0.8, 1.6), Vec3::new(0.0, -0.28, 0.0)),
    // Skin between nose and lip: forward vs flat.
    ("philtrum", Vec3::new(0.0, 157.1, 14.2), Vec3::new(2.2, 1.0, 1.7), Vec3::new(0.0, 0.0, 0.28)),
    // Deeper crease under the lower lip.
    ("chin_crease", Vec3::new(0.0, 153.9, 13.6), Vec3::new(2.3, 0.9, 1.8), Vec3::new(0.0, 0.0, -0.28)),
    // Fuller chin sides (a square front) vs a tapered chin.
    ("chin_side", Vec3::new(2.7, 152.4, 11.4), Vec3::new(1.7, 1.9, 2.8), Vec3::new(0.16, 0.0, 0.32)),
    // Forehead comes forward vs slopes back.
    ("forehead_slope", Vec3::new(0.0, 168.8, 11.0), Vec3::new(6.5, 3.8, 5.5), Vec3::new(0.0, 0.0, 0.5)),
    // Taller crown vs lower.
    ("skull_height", Vec3::new(0.0, 177.0, 0.0), Vec3::new(13.0, 10.0, 14.0), Vec3::new(0.0, 0.9, 0.0)),
    // Fuller back of the head vs flat.
    ("skull_back", Vec3::new(0.0, 168.0, -9.0), Vec3::new(9.0, 9.0, 8.0), Vec3::new(0.0, 0.0, -0.8)),
    // Fuller lower lid and eye bag vs a hollow under the eye.
    ("eye_bag", Vec3::new(3.2, 160.9, 12.0), Vec3::new(2.3, 0.95, 1.8), Vec3::new(0.0, -0.03, 0.28)),
    // Deeper fold from the nostril to the mouth corner vs smooth.
    ("smile_fold", Vec3::new(2.75, 157.4, 12.9), Vec3::new(0.95, 2.3, 1.8), Vec3::new(0.0, 0.0, -0.3)),
    // Fuller low cheek outside the smile fold vs flat.
    ("cheek_low", Vec3::new(4.2, 157.6, 11.2), Vec3::new(1.7, 2.0, 2.4), Vec3::new(0.12, -0.05, 0.32)),
    // Skin at the mouth corner stands forward vs tucked in.
    ("mouth_corner_depth", Vec3::new(2.8, 155.3, 12.4), Vec3::new(1.2, 1.1, 1.8), Vec3::new(0.0, 0.0, 0.32)),
    // Jowl beside the chin vs a clean jaw line.
    ("jowl", Vec3::new(4.4, 153.2, 9.8), Vec3::new(2.0, 1.9, 3.0), Vec3::new(0.2, -0.15, 0.28)),
    // Fuller, lower underside of the chin vs lifted.
    ("chin_under", Vec3::new(0.0, 150.8, 11.2), Vec3::new(3.2, 1.7, 3.4), Vec3::new(0.0, -0.4, 0.1)),
    // Fuller throat under the chin vs a tight one.
    ("throat", Vec3::new(0.0, 150.2, 7.0), Vec3::new(4.5, 2.9, 4.5), Vec3::new(0.0, -0.5, 0.5)),
    // Wider side of the head above the ear vs flat.
    ("head_side", Vec3::new(7.3, 163.6, 4.0), Vec3::new(2.4, 4.2, 4.5), Vec3::new(0.4, 0.0, 0.0)),
    // Fuller middle of the forehead vs flat.
    ("forehead_mid", Vec3::new(0.0, 167.6, 12.9), Vec3::new(3.4, 2.4, 3.2), Vec3::new(0.0, 0.0, 0.32)),
    // Fuller forehead corners vs sloped.
    ("forehead_side", Vec3::new(4.6, 168.0, 10.6), Vec3::new(2.6, 3.0, 3.4), Vec3::new(0.12, 0.0, 0.36)),
    // Inner end of the brow bone: forward vs back.
    ("brow_inner", Vec3::new(2.1, 164.4, 13.0), Vec3::new(1.7, 1.2, 1.8), Vec3::new(0.0, 0.0, 0.3)),
    // Peaks of the upper lip border rise vs flatten.
    ("cupid_bow", Vec3::new(0.75, 156.55, 14.4), Vec3::new(1.2, 0.6, 1.4), Vec3::new(0.0, 0.2, 0.06)),
    // Upper lip pouts vs lies flat.
    ("upper_lip_out", Vec3::new(1.0, 156.1, 14.3), Vec3::new(2.2, 0.75, 1.5), Vec3::new(0.0, 0.0, 0.25)),
    // Lower lip pouts vs lies flat.
    ("lower_lip_out", Vec3::new(0.0, 155.2, 14.3), Vec3::new(2.3, 0.8, 1.5), Vec3::new(0.0, 0.0, 0.25)),
    // Fuller outer halves of the upper lip vs thin.
    ("lip_side", Vec3::new(1.7, 155.9, 13.6), Vec3::new(1.1, 0.8, 1.5), Vec3::new(0.0, 0.2, 0.12)),
    // Fuller cheek under the outer eye vs flat.
    ("cheek_mid", Vec3::new(4.6, 160.0, 11.0), Vec3::new(1.8, 1.7, 2.4), Vec3::new(0.14, 0.0, 0.28)),
    // Wider jaw below the ear vs narrow.
    ("jaw_back", Vec3::new(6.2, 155.6, 4.5), Vec3::new(2.2, 2.6, 3.8), Vec3::new(0.4, 0.0, 0.0)),
    // The jaw's corner below the ear flares out vs tucks in.
    ("jaw_corner", Vec3::new(5.9, 153.4, 2.6), Vec3::new(2.6, 3.4, 4.6), Vec3::new(0.65, 0.0, 0.0)),
    // Deeper groove above the nostril wing vs a smooth side.
    ("nose_groove", Vec3::new(1.4, 159.75, 13.5), Vec3::new(0.62, 0.62, 1.2), Vec3::new(-0.05, 0.0, -0.26)),
    // Fuller nostril wing vs a thin one.
    ("nose_wing", Vec3::new(1.72, 158.75, 13.2), Vec3::new(0.62, 0.8, 1.3), Vec3::new(0.14, 0.0, 0.2)),
    // Flat bridge with clear edges vs a round one.
    ("nose_edge", Vec3::new(0.66, 160.9, 14.1), Vec3::new(0.5, 2.0, 1.1), Vec3::new(0.12, 0.0, 0.16)),
    // Broad, squared tip vs a pointed one.
    ("nose_tip_side", Vec3::new(0.72, 159.15, 14.8), Vec3::new(0.55, 0.75, 1.0), Vec3::new(0.14, 0.0, 0.08)),
    // Fuller front of the tip vs flat.
    ("nose_tip_ball", Vec3::new(0.0, 159.35, 15.4), Vec3::new(0.8, 0.7, 1.1), Vec3::new(0.0, 0.0, 0.24)),
    // Nostril base sits lower vs higher.
    ("nostril_sill", Vec3::new(1.35, 158.05, 13.3), Vec3::new(0.85, 0.55, 1.4), Vec3::new(0.0, -0.24, 0.0)),
    // Deeper groove down to the lip vs smooth.
    ("philtrum_dip", Vec3::new(0.0, 157.05, 14.4), Vec3::new(0.42, 0.95, 1.2), Vec3::new(0.0, 0.0, -0.16)),
    // Hollow below the lower lip's sides vs full.
    ("lip_under", Vec3::new(1.5, 154.35, 13.2), Vec3::new(1.3, 0.72, 1.6), Vec3::new(0.0, 0.0, -0.3)),
    // Lips stay full out to the corner vs tapering.
    ("lip_corner_full", Vec3::new(2.05, 155.35, 13.2), Vec3::new(0.8, 0.62, 1.3), Vec3::new(0.0, 0.0, 0.24)),
    // Hollow above the inner eye corner vs full.
    ("socket_inner", Vec3::new(1.95, 163.0, 12.0), Vec3::new(0.8, 0.9, 1.5), Vec3::new(0.0, 0.0, -0.3)),
    // Wider sides of the nose root vs pinched.
    ("nose_root_side", Vec3::new(0.7, 162.1, 12.9), Vec3::new(0.6, 1.1, 1.2), Vec3::new(0.16, 0.0, 0.08)),
    // Wider bridge, halfway down vs narrower.
    ("nose_bridge_side", Vec3::new(0.75, 160.5, 13.9), Vec3::new(0.55, 1.0, 1.1), Vec3::new(0.16, 0.0, 0.06)),
    // Fuller just above the tip vs a dip that sets the tip off.
    ("nose_supratip", Vec3::new(0.0, 160.25, 15.0), Vec3::new(0.8, 0.6, 1.1), Vec3::new(0.0, 0.0, 0.2)),
    // Underside of the tip hangs lower vs lifted.
    ("nose_tip_low", Vec3::new(0.0, 158.55, 15.1), Vec3::new(0.75, 0.5, 0.9), Vec3::new(0.0, -0.2, 0.06)),
    // Tip is broad at its lower corners vs drawn to a point.
    ("nose_tip_corner", Vec3::new(0.62, 158.75, 14.9), Vec3::new(0.45, 0.5, 0.8), Vec3::new(0.12, -0.04, 0.1)),
    // Nostril wings curve further out vs lie flat.
    ("nose_wing_out", Vec3::new(1.95, 158.65, 12.8), Vec3::new(0.55, 0.75, 1.1), Vec3::new(0.18, 0.0, 0.0)),
    // Rim of the nostril wing sits lower vs lifted.
    ("nose_wing_low", Vec3::new(1.7, 158.2, 13.2), Vec3::new(0.55, 0.5, 1.0), Vec3::new(0.0, -0.18, 0.02)),
    // Deeper crease where the wing meets the cheek vs smooth.
    ("nose_wing_crease", Vec3::new(2.25, 158.75, 12.2), Vec3::new(0.45, 0.9, 1.0), Vec3::new(0.0, 0.0, -0.24)),
    // Nostril opening arches higher vs a level rim.
    ("nostril_rim", Vec3::new(1.0, 158.35, 14.2), Vec3::new(0.45, 0.45, 0.8), Vec3::new(0.0, 0.18, 0.0)),
    // Skin between the nostrils stands forward vs back.
    ("columella", Vec3::new(0.0, 158.05, 14.5), Vec3::new(0.4, 0.5, 0.9), Vec3::new(0.0, -0.05, 0.2)),
    // The two peaks of the upper lip stand forward vs flat.
    ("lip_peak", Vec3::new(0.6, 156.35, 14.6), Vec3::new(0.5, 0.4, 1.0), Vec3::new(0.0, 0.0, 0.16)),
    // The dip between the peaks sits lower vs level.
    ("lip_dip", Vec3::new(0.0, 156.45, 14.6), Vec3::new(0.4, 0.45, 1.0), Vec3::new(0.0, -0.16, 0.0)),
    // Fuller body of the upper lip vs flat.
    ("lip_upper_mid", Vec3::new(0.9, 156.0, 14.3), Vec3::new(0.9, 0.36, 1.0), Vec3::new(0.0, 0.0, 0.18)),
    // Fuller body of the lower lip vs flat.
    ("lip_lower_mid", Vec3::new(0.0, 155.05, 14.3), Vec3::new(1.6, 0.42, 1.0), Vec3::new(0.0, 0.0, 0.18)),
    // Border of the lower lip sits lower vs higher.
    ("lip_lower_edge", Vec3::new(0.0, 154.75, 14.0), Vec3::new(1.9, 0.45, 1.1), Vec3::new(0.0, -0.18, 0.03)),
    // Lower lip stays full to the sides vs thinning.
    ("lip_lower_side", Vec3::new(1.75, 155.0, 13.4), Vec3::new(0.7, 0.45, 1.1), Vec3::new(0.0, -0.1, 0.16)),
    // Skin just above the upper lip stands forward vs falls in, for a crisp border.
    ("lip_ledge", Vec3::new(1.2, 156.8, 14.0), Vec3::new(1.0, 0.38, 1.0), Vec3::new(0.0, 0.0, 0.16)),
    // Skin just below the lower lip vs falling in.
    ("lip_ledge_low", Vec3::new(0.0, 154.4, 13.8), Vec3::new(1.8, 0.45, 1.1), Vec3::new(0.0, 0.0, 0.26)),
    // Deeper flank just above the nostril wing vs full.
    ("nose_flank", Vec3::new(1.12, 160.35, 13.7), Vec3::new(0.5, 0.75, 1.1), Vec3::new(-0.04, 0.0, -0.28)),
    // Fuller cheek right beside the nostril vs flat.
    ("cheek_apple", Vec3::new(3.5, 158.9, 12.0), Vec3::new(1.4, 1.15, 2.0), Vec3::new(0.0, 0.0, 0.32)),
    // Skin beside the upper lip stands forward vs falls in.
    ("lip_beside", Vec3::new(2.7, 157.0, 13.0), Vec3::new(1.0, 0.9, 1.6), Vec3::new(0.0, 0.0, 0.26)),
    // The jaw's edge level with the lower lip bumps out vs runs straight to the chin.
    ("jaw_edge", Vec3::new(5.2, 153.5, 6.5), Vec3::new(2.2, 1.9, 4.6), Vec3::new(0.5, 0.0, 0.1)),
];

/// Every control's name, for menus and command lines (same order as the fields).
pub const SCULPT_CONTROLS: [&str; 117] = [
    "nose_length",
    "nose_width",
    "nose_bridge",
    "nose_hump",
    "nose_tip_up",
    "nose_projection",
    "nostril_flare",
    "nose_classic",
    "nose_bridge_width",
    "nose_tip_width",
    "eye_spacing",
    "eye_size",
    "eye_tilt",
    "eye_depth",
    "brow_height",
    "brow_ridge",
    "cheekbone_height",
    "cheekbone_width",
    "cheek_fullness",
    "jaw_width",
    "jaw_angle",
    "chin_length",
    "chin_projection",
    "chin_width",
    "lip_fullness",
    "upper_lip_ratio",
    "mouth_width",
    "forehead_height",
    "face_width",
    "feature_level",
    "eye_open",
    "face_taper",
    "neck_width",
    "head_width",
    "face_length",
    "upper_lip_height",
    "lower_lip_height",
    "mouth_corner",
    "eye_width",
    "nose_radix",
    "socket_hollow",
    "brow_tail",
    "glabella",
    "temple",
    "cheek_line",
    "cheek_front",
    "lid_hood",
    "nose_side",
    "eye_corner_in",
    "eye_corner_out",
    "eye_corner_lift",
    "lid_arch",
    "nostril_height",
    "nose_base",
    "philtrum",
    "chin_crease",
    "chin_side",
    "forehead_slope",
    "skull_height",
    "skull_back",
    "eye_bag",
    "smile_fold",
    "cheek_low",
    "mouth_corner_depth",
    "jowl",
    "chin_under",
    "throat",
    "head_side",
    "forehead_mid",
    "forehead_side",
    "brow_inner",
    "cupid_bow",
    "upper_lip_out",
    "lower_lip_out",
    "lip_side",
    "cheek_mid",
    "jaw_back",
    "jaw_corner",
    "nose_groove",
    "nose_wing",
    "nose_edge",
    "nose_tip_side",
    "nose_tip_ball",
    "nostril_sill",
    "philtrum_dip",
    "lip_under",
    "lip_corner_full",
    "socket_inner",
    "nose_root_side",
    "nose_bridge_side",
    "nose_supratip",
    "nose_tip_low",
    "nose_tip_corner",
    "nose_wing_out",
    "nose_wing_low",
    "nose_wing_crease",
    "nostril_rim",
    "columella",
    "lip_peak",
    "lip_dip",
    "lip_upper_mid",
    "lip_lower_mid",
    "lip_lower_edge",
    "lip_lower_side",
    "lip_ledge",
    "lip_ledge_low",
    "nose_flank",
    "cheek_apple",
    "lip_beside",
    "jaw_edge",
    "neck_front",
    "ear_height",
    "ear_size",
    "ear_out",
    "ear_back",
    "ear_free",
    "ear_folds",
];

impl FaceSculpt {
    fn slot(&mut self, name: &str) -> Option<&mut f32> {
        Some(match name {
            "nose_length" => &mut self.nose_length,
            "nose_width" => &mut self.nose_width,
            "nose_bridge" => &mut self.nose_bridge,
            "nose_hump" => &mut self.nose_hump,
            "nose_tip_up" => &mut self.nose_tip_up,
            "nose_projection" => &mut self.nose_projection,
            "nostril_flare" => &mut self.nostril_flare,
            "nose_classic" => &mut self.nose_classic,
            "nose_bridge_width" => &mut self.nose_bridge_width,
            "nose_tip_width" => &mut self.nose_tip_width,
            "eye_spacing" => &mut self.eye_spacing,
            "eye_size" => &mut self.eye_size,
            "eye_tilt" => &mut self.eye_tilt,
            "eye_depth" => &mut self.eye_depth,
            "brow_height" => &mut self.brow_height,
            "brow_ridge" => &mut self.brow_ridge,
            "cheekbone_height" => &mut self.cheekbone_height,
            "cheekbone_width" => &mut self.cheekbone_width,
            "cheek_fullness" => &mut self.cheek_fullness,
            "jaw_width" => &mut self.jaw_width,
            "jaw_angle" => &mut self.jaw_angle,
            "chin_length" => &mut self.chin_length,
            "chin_projection" => &mut self.chin_projection,
            "chin_width" => &mut self.chin_width,
            "lip_fullness" => &mut self.lip_fullness,
            "upper_lip_ratio" => &mut self.upper_lip_ratio,
            "mouth_width" => &mut self.mouth_width,
            "forehead_height" => &mut self.forehead_height,
            "face_width" => &mut self.face_width,
            "feature_level" => &mut self.feature_level,
            "eye_open" => &mut self.eye_open,
            "face_taper" => &mut self.face_taper,
            "neck_width" => &mut self.neck_width,
            "head_width" => &mut self.head_width,
            "face_length" => &mut self.face_length,
            "upper_lip_height" => &mut self.upper_lip_height,
            "lower_lip_height" => &mut self.lower_lip_height,
            "mouth_corner" => &mut self.mouth_corner,
            "eye_width" => &mut self.eye_width,
            "nose_radix" => &mut self.nose_radix,
            "socket_hollow" => &mut self.socket_hollow,
            "neck_front" => &mut self.neck_front,
            "ear_height" => &mut self.ear_height,
            "ear_size" => &mut self.ear_size,
            "ear_out" => &mut self.ear_out,
            "ear_back" => &mut self.ear_back,
            "ear_free" => &mut self.ear_free,
            "ear_folds" => &mut self.ear_folds,
            _ => {
                let i = RELIEF.iter().position(|r| r.0 == name)?;
                &mut self.relief.0[i]
            }
        })
    }

    /// Sets a control by name (clamped to -1.5 .. 1.5). Returns false for an unknown name.
    pub fn set(&mut self, name: &str, value: f32) -> bool {
        match self.slot(name) {
            Some(s) => {
                *s = value.clamp(-1.5, 1.5);
                true
            }
            None => false,
        }
    }

    /// A control's value by name.
    #[must_use]
    pub fn get(&self, name: &str) -> Option<f32> {
        let mut c = *self;
        c.slot(name).map(|v| *v)
    }

    /// True when every slider is 0.
    #[must_use]
    pub fn is_neutral(&self) -> bool {
        SCULPT_CONTROLS.iter().all(|n| self.get(n) == Some(0.0))
    }

    /// Move of the ear, as one piece, for the mirrored mean-mesh point `q`
    /// (cm, `x >= 0`). Inside a tilted outline around the ear it is rigid.
    fn ear_cm(&self, q: Vec3) -> Vec3 {
        let up = q.y - 159.6;
        let along = q.z - 3.05 + 0.286 * up;
        let ring = ((up / 3.05).powi(2) + (along / 1.75).powi(2)).sqrt();
        let w = smooth01((1.45 - ring) / 0.5) * smooth01((q.x - 4.8) / 1.2);
        if w == 0.0 {
            return Vec3::ZERO;
        }
        // It opens like a door, hinged at the front edge.
        let door = smooth01((4.5 - q.z) / 3.6);
        w * (Vec3::new(0.0, 0.8, 0.0) * self.ear_height
            + Vec3::new(0.0, up, q.z - 3.2) * 0.18 * self.ear_size
            + Vec3::new(0.6 * door, 0.0, 0.0) * self.ear_out
            + Vec3::new(0.0, 0.0, -0.6) * self.ear_back)
    }

    /// Sinks the skin behind the ear's rim toward the head, so the rim stands
    /// free. `q` is as for [`Self::ear_cm`].
    fn ear_groove_cm(&self, q: Vec3) -> Vec3 {
        /// Radius of the rim around the ear's middle, every 30 degrees from 60
        /// (forward and up) over the top (90) to 240 (back and down).
        const RIM: [f32; 7] = [2.3, 2.58, 2.38, 1.85, 1.45, 1.35, 1.4];
        if self.ear_free == 0.0 || q.x < 4.0 {
            return Vec3::ZERO;
        }
        let (up, ahead) = (q.y - 159.6, q.z - 2.4);
        let r = up.hypot(ahead).max(1e-6);
        let angle = up.atan2(ahead).to_degrees().rem_euclid(360.0);
        let x = ((angle - 60.0) / 30.0).clamp(0.0, 6.0);
        let i = (x as usize).min(5);
        let rim = RIM[i] + (RIM[i + 1] - RIM[i]) * (x - i as f32);
        let behind = r - rim;
        let w = smooth01((angle - 90.0) / 28.0)
            * smooth01((222.0 - angle) / 70.0)
            * smooth01((behind + 0.02) / 0.22)
            * smooth01((1.5 - behind) / 1.2)
            * smooth01((8.75 - q.x) / 0.35)
            * smooth01(q.x - 4.0);
        let pull = Vec3::new(-0.32, -0.62 * up / r, -0.62 * ahead / r) * w;
        // Over the top, the scans web the rim to the head: the rim stands up, the
        // skin between drops, and the head's side runs straight down to it.
        let rim_up = 0.28 * bump(q, Vec3::new(8.65, 162.0, 1.6), Vec3::new(0.6, 0.8, 2.2));
        let web = 0.42 * bump(q, Vec3::new(8.08, 162.7, 1.7), Vec3::new(0.5, 0.8, 2.2));
        let side = 0.2 * bump(q, Vec3::new(7.75, 164.5, 1.8), Vec3::new(0.9, 1.8, 3.4));
        (pull + Vec3::new(side, rim_up - web, 0.0)) * self.ear_free
    }

    /// Folds the plate between the ear's bowl and its rim: a ridge that splits
    /// into two arms toward the top front, a hollow between the arms, and a
    /// groove under the rim. `q` is as for [`Self::ear_cm`].
    fn ear_folds_cm(&self, q: Vec3) -> Vec3 {
        /// Radius of the bowl's edge and of the rim's crest around the ear's
        /// middle, every 15 degrees from 60 (forward and up) to 240.
        const BOWL: [f32; 13] = [
            1.2, 1.3, 1.0, 0.8, 0.7, 0.6, 0.6, 0.55, 0.5, 0.5, 0.55, 0.65, 0.7,
        ];
        const CREST: [f32; 13] = [
            2.5, 2.42, 2.5, 2.5, 2.2, 1.95, 1.7, 1.45, 1.35, 1.25, 1.25, 1.35, 1.4,
        ];
        if self.ear_folds == 0.0 || q.x < 7.2 {
            return Vec3::ZERO;
        }
        let (up, ahead) = (q.y - 159.6, q.z - 2.4);
        let angle = up.atan2(ahead).to_degrees().rem_euclid(360.0);
        let x = ((angle - 60.0) / 15.0).clamp(0.0, 12.0);
        let i = (x as usize).min(11);
        let at = |t: &[f32; 13]| t[i] + (t[i + 1] - t[i]) * (x - i as f32);
        let (bowl, crest) = (at(&BOWL), at(&CREST));
        // 0 at the bowl's edge, 1 at the rim's crest.
        let u = (up.hypot(ahead) - bowl) / (crest - bowl);
        let line = |c: f32, w: f32| (-((u - c) / w).powi(2)).exp();
        let front = smooth01((130.0 - angle) / 40.0);
        let ridge = line(0.42 + 0.1 * front, 0.24 * (1.0 - 0.4 * front))
            * smooth01((angle - 72.0) / 30.0)
            * smooth01((245.0 - angle) / 75.0);
        // Shallower where the plate narrows, so it never closes to a slit.
        let groove = line(0.78, 0.17)
            * ((crest - bowl) / 1.5).min(1.0)
            * smooth01((angle - 70.0) / 30.0)
            * smooth01((232.0 - angle) / 100.0);
        let arms = front
            * smooth01((angle - 62.0) / 18.0)
            * (0.11 * line(-0.02, 0.1) - 0.18 * line(0.2, 0.13));
        let inside = smooth01((q.x - 7.2) / 0.5)
            * smooth01((1.02 - u) / 0.16)
            * smooth01((u + 0.25) / 0.25);
        let out = (0.26 * ridge - 0.2 * groove + arms) * inside;
        Vec3::new(out, 0.0, 0.0) * self.ear_folds
    }

    /// Displacement in centimetres for a vertex at mean-mesh point `p` (cm).
    #[must_use]
    pub fn displacement_cm(&self, p: Vec3) -> Vec3 {
        let whole = self.whole_head_cm(p);
        // The regional controls move only the head; the neck and body stay put.
        if p.y < 147.0 || p.z < -12.0 {
            return whole;
        }
        let s = p.x.signum();
        let q = Vec3::new(p.x.abs(), p.y, p.z);
        let mirror = |d: Vec3| Vec3::new(d.x * s, d.y, d.z);
        let mut d = whole;
        for ((_, centre, radii, step), v) in RELIEF.iter().zip(self.relief.0) {
            if v != 0.0 {
                d += mirror(bump(q, *centre, *radii) * *step) * v;
            }
        }

        d += mirror(self.ear_cm(q));
        d += mirror(self.ear_groove_cm(q));
        d += mirror(self.ear_folds_cm(q));

        // Nose, in a frame along the ridge from the nasion to the tip, so the
        // profile bends as one line (no lumps or notches).
        let base = bump(p, Vec3::new(0.0, 158.8, 13.8), Vec3::new(2.8, 1.8, 3.0));
        let ala = bump(q, Vec3::new(1.7, 158.7, 13.3), Vec3::new(1.1, 1.0, 1.6));
        d += base * Vec3::new(0.5 * (p.x / 1.8).clamp(-1.0, 1.0), 0.0, 0.0) * self.nose_width;
        d += self.nose_cm(p);
        d += mirror(ala * Vec3::new(0.32, 0.0, -0.05)) * self.nostril_flare;

        // Eyes (each side around its own centre; the eyeball is refitted to the moved lids).
        let ec = Vec3::new(3.3, 162.2, 12.0);
        let eye = bump(q, ec, Vec3::new(2.7, 1.9, 3.2));
        let eye_core = bump(q, ec, Vec3::new(2.0, 1.35, 3.2));
        d += mirror(eye * Vec3::new(0.45, 0.0, 0.0)) * self.eye_spacing;
        d += mirror(eye_core * Vec3::new(q.x - ec.x, q.y - ec.y, 0.0) * 0.2) * self.eye_size;
        // The upper lid lifts more than the lower one drops, as real lids do.
        let lid = if q.y > ec.y { 0.42 } else { 0.3 };
        d += eye_core * Vec3::new(0.0, (q.y - ec.y) * lid, 0.0) * self.eye_open;
        let ang = 0.11 * self.eye_tilt;
        let r = Vec3::new(q.x - ec.x, q.y - ec.y, 0.0);
        let rot = Vec3::new(
            r.x * ang.cos() - r.y * ang.sin(),
            r.x * ang.sin() + r.y * ang.cos(),
            0.0,
        ) - r;
        d += mirror(eye_core * rot);
        d += eye * Vec3::new(0.0, 0.0, -0.3) * self.eye_depth;
        d += mirror(eye * Vec3::new(0.15 * (q.x - ec.x), 0.0, 0.0)) * self.eye_width;
        let hollow = bump(q, Vec3::new(3.3, 163.9, 12.4), Vec3::new(2.6, 1.0, 2.0));
        d.z -= 0.35 * hollow * self.socket_hollow;
        let radix = bump(p, Vec3::new(0.0, 163.2, 13.1), Vec3::new(1.4, 1.4, 1.6));
        d.z += 0.3 * radix * self.nose_radix;

        // Brows.
        let brow = bump(q, Vec3::new(3.4, 165.0, 12.6), Vec3::new(3.2, 1.35, 3.0));
        d += brow * Vec3::new(0.0, 0.45, 0.0) * self.brow_height;
        d += brow * Vec3::new(0.0, -0.05, 0.42) * self.brow_ridge;

        // Cheeks.
        let zyg = bump(q, Vec3::new(5.6, 160.6, 10.3), Vec3::new(2.8, 2.2, 3.6));
        let cheek = bump(q, Vec3::new(4.3, 157.6, 11.6), Vec3::new(2.2, 2.0, 2.8));
        d += zyg * Vec3::new(0.0, 0.5, 0.0) * self.cheekbone_height;
        d += mirror(zyg * Vec3::new(0.4, 0.0, 0.28)) * self.cheekbone_width;
        d += mirror(cheek * Vec3::new(0.18, 0.0, 0.35)) * self.cheek_fullness;

        // Jaw and chin.
        let gonion = bump(q, Vec3::new(5.7, 151.6, 3.8), Vec3::new(2.6, 3.0, 5.0));
        let jawline = bump(q, Vec3::new(4.2, 151.4, 8.5), Vec3::new(2.4, 2.4, 4.2));
        d += mirror(gonion * Vec3::new(0.62, 0.0, 0.0) + jawline * Vec3::new(0.3, 0.0, 0.0))
            * self.jaw_width;
        d += mirror(gonion * Vec3::new(0.18, -0.42, 0.0)) * self.jaw_angle;
        let chin = bump(p, Vec3::new(0.0, 151.4, 12.6), Vec3::new(3.0, 2.4, 4.2));
        d += chin * Vec3::new(0.0, -0.6, 0.1) * self.chin_length;
        d += chin * Vec3::new(0.0, -0.05, 0.55) * self.chin_projection;
        d += chin * Vec3::new(0.36 * (p.x / 2.0).clamp(-1.0, 1.0), 0.0, 0.0) * self.chin_width;

        // Lips.
        let upper = bump(p, Vec3::new(0.0, 156.2, 14.3), Vec3::new(2.7, 0.65, 1.6));
        let lower = bump(p, Vec3::new(0.0, 155.25, 14.1), Vec3::new(2.5, 0.75, 1.6));
        let (ku, kl) = (
            1.0 + 0.5 * self.upper_lip_ratio,
            1.0 - 0.5 * self.upper_lip_ratio,
        );
        let full = self.lip_fullness;
        d += upper * Vec3::new(0.0, 0.13, 0.2) * (full * ku + 0.5 * self.upper_lip_ratio);
        d += lower * Vec3::new(0.0, -0.15, 0.22) * (full * kl - 0.5 * self.upper_lip_ratio);
        let mouth = bump(p, Vec3::new(0.0, 155.8, 13.4), Vec3::new(3.9, 1.8, 3.0));
        d += mouth * Vec3::new(0.2 * p.x, 0.0, 0.0) * self.mouth_width;
        // Height of the red: only the borders slide, so the lips still meet.
        let across = smooth01((2.6 - q.x) / 1.2) * smooth01((p.z - 11.5) / 1.5);
        let above = smooth01((p.y - 155.8) / 0.55) * smooth01((157.9 - p.y) / 1.3);
        let below = smooth01((155.7 - p.y) / 0.8) * smooth01((p.y - 153.6) / 1.1);
        d.y += 0.2 * across * (above * self.upper_lip_height - below * self.lower_lip_height);
        let corner = bump(q, Vec3::new(2.45, 155.45, 12.7), Vec3::new(1.3, 0.9, 2.0));
        d.y += 0.2 * corner * self.mouth_corner;

        // Whole face width (the skull above the brows and the neck stay).
        let band = smooth01((p.y - 148.0) / 2.5) * smooth01((167.0 - p.y) / 3.0) * smooth01((p.z + 2.0) / 6.0);
        d.x += 0.07 * p.x * band * self.face_width;

        // Forehead: the top of the head rises; the brows stay.
        let fh = smooth01((p.y - 165.5) / 4.0);
        d += Vec3::new(0.0, 0.6 * fh, 0.0) * self.forehead_height;
        d
    }

    /// Proportions that act on the whole head and neck: where the features sit
    /// on the skull, how the lower face tapers, and how thick the neck is.
    fn whole_head_cm(&self, p: Vec3) -> Vec3 {
        let mut d = Vec3::ZERO;
        if p.y < 140.0 {
            return d;
        }
        // Heights slide between the chin and the crown, which both stay, so the
        // ears keep their place beside the eyes and nose.
        let level = smooth01((p.y - 150.5) / 12.0) * smooth01((173.0 - p.y) / 9.0);
        d.y += 0.9 * level * self.feature_level;
        // Taper: nothing at the cheekbones, most at the chin; the ears stay.
        let taper = smooth01((159.5 - p.y) / 7.5)
            * smooth01((p.y - 146.0) / 4.0)
            * smooth01((p.z + 1.5) / 6.0);
        d.x -= 0.14 * p.x * taper * self.face_taper;
        // Lower face: grows from the nose base to the chin and jaw line, then
        // eases out down the neck so no fold forms under the chin.
        let lower = smooth01((159.0 - p.y) / 7.0) * smooth01((p.y - 140.0) / 9.0);
        d.y -= 1.3 * lower * smooth01((p.z + 4.0) / 8.0) * self.face_length;
        d.x += 0.08 * p.x * smooth01((p.y - 149.0) / 7.0) * self.head_width;
        // Neck, about its own axis; fades into the jaw and the shoulders.
        let front = smooth01((p.z - 6.0) / 4.0);
        let neck = smooth01((p.y - 141.0) / 6.0)
            * smooth01((158.0 - p.y) / 7.0)
            * (1.0 - front)
            * smooth01((11.0 - p.x.abs()) / 4.0);
        d += Vec3::new(p.x, 0.0, 0.5 * (p.z + 1.0)) * (0.14 * neck * self.neck_width);
        d.z += 1.1 * neck * smooth01((p.z + 4.0) / 9.0) * self.neck_front;
        d
    }

    /// The nose controls that shape the profile: length, bridge, hump, tip
    /// rotation and projection. All act along the ridge line from the nasion
    /// (0, 163.3, 13.2) to the tip (0, 159.3, 15.5) on the mean head.
    fn nose_cm(&self, p: Vec3) -> Vec3 {
        let nasion = Vec3::new(0.0, 163.3, 13.2);
        let tip = Vec3::new(0.0, 159.3, 15.5);
        let len = (tip - nasion).length();
        let u = (tip - nasion) / len;
        // Forward normal of the ridge in the mid plane.
        let n = Vec3::new(0.0, -u.z, u.y).normalize() * if u.y < 0.0 { -1.0 } else { 1.0 };
        let n = if n.z < 0.0 { -n } else { n };
        let r = p - nasion;
        let t = r.dot(u) / len;
        let ahead = r.dot(n); // 0 on the ridge, negative on the side walls
        // The whole nose, softly: not the cheeks, lip or brow.
        let mask = smooth01((2.7 - p.x.abs()) / 1.1)
            * smooth01((t + 0.15) / 0.3)
            * smooth01((p.y - 157.55) / 0.7)
            * smooth01((ahead + 2.4) / 1.4);
        if mask <= 0.0 {
            return Vec3::ZERO;
        }
        let tc = t.clamp(0.0, 1.15);
        let ridge = (-(p.x / 0.8).powi(2)).exp() * smooth01((ahead + 1.3) / 1.3);
        let mut d = Vec3::ZERO;
        // Bridge: lifts the whole dorsum, less at the tip.
        let bridge = smooth01((t + 0.1) / 0.35) * smooth01((1.05 - t) / 0.35);
        d += n * (0.5 * bridge * ridge * mask * self.nose_bridge);
        // Hump: one wide convex arc over the upper two thirds of the ridge;
        // it fades out before the tip, which it never moves.
        let ht = (t - 0.42) / 0.5;
        let hump = if ht.abs() < 1.0 { 0.5 * (1.0 + (std::f32::consts::PI * ht).cos()) } else { 0.0 };
        d += n * (0.38 * hump * ridge * mask * self.nose_hump);
        // Tip rotation: the lobule turns about the nose base (subnasale), so the
        // columella and nostrils turn with it and no hook or notch forms.
        let ang = 0.16 * self.nose_tip_up;
        let w = smooth01((t - 0.45) / 0.45) * mask;
        if ang != 0.0 && w > 0.0 {
            let pivot = Vec3::new(0.0, 157.9, 13.9);
            let rr = p - pivot;
            let (sn, cs) = (ang * w).sin_cos();
            let rot = Vec3::new(rr.x, rr.y * cs + rr.z * sn, -rr.y * sn + rr.z * cs);
            d += rot - rr;
        }
        // Length along the ridge and projection away from the face.
        let ramp = smooth01(tc / 1.0);
        d += u * (0.35 * ramp * mask * self.nose_length);
        d += n * (0.45 * smooth01((tc - 0.3) / 0.7) * mask * self.nose_projection);
        // Classical profile: pull the mid-line ridge onto the straight line
        // from the glabella to the tip (z as a function of y), filling the
        // radix and flattening any hump; the side walls follow by the ridge falloff.
        if self.nose_classic != 0.0 {
            let (gy, gz) = (165.2, 13.35);
            let (ty, tz) = (159.6, 15.45);
            let f = ((gy - p.y) / (gy - ty)).clamp(0.0, 1.0);
            let line_z = gz + (tz - gz) * f;
            let along = smooth01((p.y - 159.3) / 0.6) * smooth01((164.0 - p.y) / 1.3);
            let wx = 0.85 + 1.4 * smooth01((p.y - 161.0) / 2.5);
            let wide = (-(p.x / wx).powi(2)).exp() * smooth01((p.z - (line_z - 2.2)) / 1.2);
            let dz = (line_z - p.z).clamp(-0.25, 0.3);
            d.z += dz * along * wide * self.nose_classic.clamp(0.0, 1.0)
                * smooth01((p.z - (line_z - 1.6)) / 1.6);
        }
        // Widths: squeeze toward (or spread from) the mid plane.
        let upper = smooth01((0.85 - t) / 0.35);
        let lower = smooth01((t - 0.55) / 0.35);
        d.x += p.x * mask * (0.22 * upper * self.nose_bridge_width + 0.2 * lower * self.nose_tip_width);
        d
    }

    /// Moves `positions` (metres, from [`crate::FaceRig::evaluate`]) by the
    /// controls. `mean_cm` is the shape space mean in centimetres; only the
    /// first `mean_cm.len()` positions are touched.
    pub fn apply(&self, mean_cm: &[Vec3], positions: &mut [Vec3], height_m: f32) {
        if self.is_neutral() {
            return;
        }
        let k = 0.01 * height_m * 100.0 / MEAN_HEIGHT_CM;
        for (p, m) in positions.iter_mut().zip(mean_cm) {
            let d = self.displacement_cm(*m);
            if d != Vec3::ZERO {
                *p += d * k;
            }
        }
    }
}

/// Shapes both eye corners, for every face: on the mean mesh the opening ends
/// in a short upright cut at each side. This draws the upper lid down to the
/// lower one in a long slope and pulls the inner corner out to a point.
/// Centimetres at mean-mesh point `p`.
#[must_use]
pub fn eye_corner_cm(p: Vec3) -> Vec3 {
    let x = p.x.abs();
    if !(1.2..=5.2).contains(&x) || !(160.8..=163.6).contains(&p.y) || p.z < 9.5 {
        return Vec3::ZERO;
    }
    // Between the lids' meeting height and the crease.
    let above = smooth01((p.y - 162.05) / 0.3) * smooth01((163.3 - p.y) / 0.85);
    let u = ((2.65 - x) / 0.6).clamp(0.0, 1.0);
    let inner = u.powf(1.4) * smooth01((x - 1.2) / 0.75);
    let level = (-((p.y - 162.08) / 0.22).powi(2)).exp();
    let outer = smooth01((x - 4.0) / 0.4) * smooth01((5.1 - x) / 0.5);
    // A fuller arch over the outer half.
    let round = smooth01((x - 3.3) / 0.6) * smooth01((4.6 - x) / 0.5);
    Vec3::new(
        p.x.signum() * (0.09 * outer - 0.2 * inner * u) * level,
        (0.07 * round - 0.21 * inner - 0.06 * outer) * above - 0.03 * inner * level,
        0.0,
    )
}

/// Compact smooth bump: 1 at `c`, 0 outside the ellipsoid of radii `r`.
fn bump(p: Vec3, c: Vec3, r: Vec3) -> f32 {
    let q = ((p - c) / r).length_squared();
    if q >= 1.0 {
        0.0
    } else {
        let t = 1.0 - q;
        t * t
    }
}

fn smooth01(t: f32) -> f32 {
    let t = t.clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn neutral_moves_nothing() {
        let s = FaceSculpt::default();
        assert!(s.is_neutral());
        assert_eq!(s.displacement_cm(Vec3::new(0.0, 159.2, 15.2)), Vec3::ZERO);
    }

    #[test]
    fn controls_are_local_and_symmetric() {
        let mut s = FaceSculpt::default();
        assert!(s.set("nose_hump", 1.0));
        assert!(!s.set("nope", 1.0));
        // The hump raises the mid dorsum and leaves the chin alone.
        assert!(s.displacement_cm(Vec3::new(0.0, 161.1, 14.6)).z > 0.2);
        assert_eq!(s.displacement_cm(Vec3::new(0.0, 151.4, 12.6)), Vec3::ZERO);
        let mut s = FaceSculpt::default();
        s.set("jaw_width", 1.0);
        let l = s.displacement_cm(Vec3::new(5.7, 151.6, 3.8));
        let r = s.displacement_cm(Vec3::new(-5.7, 151.6, 3.8));
        assert!(l.x > 0.5 && (l.x + r.x).abs() < 1e-6 && (l.y - r.y).abs() < 1e-6);
        // Every named control moves something.
        for n in SCULPT_CONTROLS {
            let mut s = FaceSculpt::default();
            assert!(s.set(n, 1.0), "{n}");
            let moved = [
                Vec3::new(0.0, 159.2, 15.2),
                Vec3::new(1.7, 158.7, 13.3),
                Vec3::new(4.5, 162.2, 12.0),
                Vec3::new(3.4, 165.0, 12.6),
                Vec3::new(5.7, 160.6, 10.3),
                Vec3::new(4.3, 157.6, 11.6),
                Vec3::new(5.7, 151.6, 3.8),
                Vec3::new(1.5, 151.4, 12.6),
                Vec3::new(1.0, 156.2, 14.3),
                Vec3::new(2.0, 155.8, 13.6),
                Vec3::new(0.0, 170.0, 10.0),
                Vec3::new(0.5, 161.5, 14.0),
                Vec3::new(0.0, 163.6, 13.2),
                Vec3::new(0.8, 159.3, 14.8),
                Vec3::new(3.3, 163.4, 12.0),
                Vec3::new(0.0, 161.2, 14.4),
                Vec3::new(5.5, 149.0, 1.0),
                Vec3::new(3.3, 162.9, 12.0),
                Vec3::new(0.0, 154.8, 14.0),
                Vec3::new(8.4, 161.5, 1.2),
                Vec3::new(8.0, 160.6, 0.3),
                Vec3::new(8.5, 160.4, 1.6),
                Vec3::new(0.0, 147.5, 7.0),
            ]
            .iter()
            .chain(RELIEF.iter().map(|r| &r.1))
            .any(|&p| s.displacement_cm(p).length() > 0.05);
            assert!(moved, "{n} moves nothing");
        }
    }
}
