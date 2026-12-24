//! Internal `serde` helpers for `bevy_math` vector types so `foreplay-ai`
//! does not require extra workspace features on `bevy_math`.

pub(crate) mod vec2 {
    use bevy_math::Vec2;
    use serde::{Deserialize, Deserializer, Serialize, Serializer};

    pub(crate) fn serialize<S: Serializer>(v: &Vec2, serializer: S) -> Result<S::Ok, S::Error> {
        [v.x, v.y].serialize(serializer)
    }

    pub(crate) fn deserialize<'de, D: Deserializer<'de>>(
        deserializer: D,
    ) -> Result<Vec2, D::Error> {
        let [x, y] = <[f32; 2]>::deserialize(deserializer)?;
        Ok(Vec2::new(x, y))
    }
}

pub(crate) mod vec3 {
    use bevy_math::Vec3;
    use serde::{Deserialize, Deserializer, Serialize, Serializer};

    pub(crate) fn serialize<S: Serializer>(v: &Vec3, serializer: S) -> Result<S::Ok, S::Error> {
        [v.x, v.y, v.z].serialize(serializer)
    }

    pub(crate) fn deserialize<'de, D: Deserializer<'de>>(
        deserializer: D,
    ) -> Result<Vec3, D::Error> {
        let [x, y, z] = <[f32; 3]>::deserialize(deserializer)?;
        Ok(Vec3::new(x, y, z))
    }
}

pub(crate) mod option_vec3 {
    use bevy_math::Vec3;
    use serde::{Deserialize, Deserializer, Serialize, Serializer};

    pub(crate) fn serialize<S: Serializer>(
        v: &Option<Vec3>,
        serializer: S,
    ) -> Result<S::Ok, S::Error> {
        v.map(|vec| [vec.x, vec.y, vec.z]).serialize(serializer)
    }

    pub(crate) fn deserialize<'de, D: Deserializer<'de>>(
        deserializer: D,
    ) -> Result<Option<Vec3>, D::Error> {
        let opt = Option::<[f32; 3]>::deserialize(deserializer)?;
        Ok(opt.map(|[x, y, z]| Vec3::new(x, y, z)))
    }
}

pub(crate) mod vec2_vec {
    use bevy_math::Vec2;
    use serde::{Deserialize, Deserializer, Serialize, Serializer};

    pub(crate) fn serialize<S: Serializer>(v: &[Vec2], serializer: S) -> Result<S::Ok, S::Error> {
        let pairs: Vec<[f32; 2]> = v.iter().map(|p| [p.x, p.y]).collect();
        pairs.serialize(serializer)
    }

    pub(crate) fn deserialize<'de, D: Deserializer<'de>>(
        deserializer: D,
    ) -> Result<Vec<Vec2>, D::Error> {
        let pairs = Vec::<[f32; 2]>::deserialize(deserializer)?;
        Ok(pairs.into_iter().map(|[x, y]| Vec2::new(x, y)).collect())
    }
}
