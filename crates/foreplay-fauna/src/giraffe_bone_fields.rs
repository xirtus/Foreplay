//! Quantized normalised distance measurements of seven bones of MNHNL 132557.
//! Musée national d’histoire naturelle Luxembourg, CC BY 4.0.
//! https://data.public.lu/en/datasets/photogrammetric-3d-scan-of-a-giraffe-skeleton/
//! The scanner units and pose are unconfirmed. Joint centres supply registration.
//! Open articular recesses are retained. Small scan seams were closed before sampling.

use super::bone_profile::Field;

pub(super) const SCAPULA: Field = Field {
    size: [178, 78, 36],
    origin: [-12, -37, -14],
    per_span: 160.0,
    data: include_bytes!("giraffe_bone_fields/scapula.sdf"),
};

pub(super) const HUMERUS: Field = Field {
    size: [221, 87, 71],
    origin: [-21, -37, -28],
    per_span: 160.0,
    data: include_bytes!("giraffe_bone_fields/humerus.sdf"),
};

pub(super) const RADIUS_ULNA: Field = Field {
    size: [188, 42, 38],
    origin: [-7, -27, -17],
    per_span: 160.0,
    data: include_bytes!("giraffe_bone_fields/radius_ulna.sdf"),
};

pub(super) const METACARPE: Field = Field {
    size: [177, 26, 33],
    origin: [-9, -14, -16],
    per_span: 160.0,
    data: include_bytes!("giraffe_bone_fields/metacarpe.sdf"),
};

pub(super) const FEMUR: Field = Field {
    size: [200, 81, 80],
    origin: [-24, -27, -31],
    per_span: 160.0,
    data: include_bytes!("giraffe_bone_fields/femur.sdf"),
};

pub(super) const TIBIA: Field = Field {
    size: [189, 51, 49],
    origin: [-14, -30, -26],
    per_span: 160.0,
    data: include_bytes!("giraffe_bone_fields/tibia.sdf"),
};

pub(super) const METATARSE: Field = Field {
    size: [178, 28, 31],
    origin: [-10, -12, -16],
    per_span: 160.0,
    data: include_bytes!("giraffe_bone_fields/metatarse.sdf"),
};
