//! Which way of going each four-legged kind has, by Instinct.

use foreplay_motion::animal::{
    graze::{self, Grazes},
    land::{self, Way},
    rest::{self, Lies},
    sit::{self, Sits},
};

/// The way of this kind. One that is not named here goes by the `duty` and
/// `stride` of its own [`Gait`](crate::plan::Gait), and does not lead with its
/// body: write it a `Way` of its own and add it.
pub(crate) fn of(name: &str) -> Option<Way> {
    Some(match name {
        "grey wolf" | "male grey wolf" | "coyote" | "red fox" | "cartoon fox" | "spotted hyena" | "dog" => land::DOG,
        "lynx" | "bobcat" | "house cat" | "mountain lion" | "leopard" | "tiger" | "lion" | "lioness" => land::CAT,
        "riding horse" | "zebra" => land::HORSE,
        "white-tailed doe" | "white-tailed buck" | "bull elk" | "cow elk" | "red stag" | "gazelle" | "bighorn ram" => land::DEER,
        "brown bear" | "polar bear" => land::BEAR,
        "raccoon" => land::RACCOON,
        "house mouse" | "brown rat" => land::MOUSE,
        "snowshoe hare" => land::HARE,
        "red squirrel" => land::SQUIRREL,
        "dromedary" | "llama" => land::CAMEL,
        "hippopotamus" => land::HIPPO,
        "elephant" => land::ELEPHANT,
        "Nile crocodile" => land::CROCODILE,
        "Komodo dragon" => land::CROCODILE,
        "American alligator" => land::ALLIGATOR,
        "cow" | "calf" | "bull" | "bison" | "buffalo" | "wildebeest" => land::OX,
        "giraffe" => land::GIRAFFE,
        "pig" | "boar" => land::PIG,
        _ => return None,
    })
}

/// How this kind lies down and gets up.
pub(crate) fn lies(name: &str) -> &'static Lies {
    match name {
        "riding horse" | "zebra" => &rest::HORSE,
        "white-tailed doe" | "white-tailed buck" | "bull elk" | "cow elk" | "red stag" | "gazelle" | "bighorn ram" => &rest::DEER,
        "dromedary" | "llama" => &rest::CAMEL,
        "cow" | "calf" | "bull" | "bison" | "buffalo" | "wildebeest" | "giraffe" => &rest::CATTLE,
        "pig" | "boar" | "hippopotamus" | "elephant" => &rest::PIG,
        _ if crate::herp::called(name).is_some() => &rest::SPRAWLS,
        _ if name.contains("croc") || name.contains("alligator") => &rest::SPRAWLS,
        _ => &rest::PAWS,
    }
}

/// How this kind sits on its haunches, if it does.
pub(crate) fn sits(name: &str) -> Option<&'static Sits> {
    match of(name) {
        Some(land::CAT) => Some(&sit::CAT),
        Some(land::DOG) if name != "spotted hyena" => Some(&sit::DOG),
        _ => None,
    }
}

/// How this kind crops grass.
pub(crate) fn grazes(name: &str) -> &'static Grazes {
    match name {
        "riding horse" | "zebra" => &graze::HORSE,
        _ => &graze::CATTLE,
    }
}
