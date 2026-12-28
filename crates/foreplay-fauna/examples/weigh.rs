//! What every four-legged animal weighs without its coat, and what a tape
//! round it reads: `weigh [NAME]`. A litre inside the skin is a kilogram. A
//! body that is too heavy was fitted to the outline of its fur.
use foreplay_fauna::{Plan, house};

fn main() {
    let only = std::env::args().nth(1).unwrap_or_default();
    let s = 4;
    println!(
        "name | kg | plan kg | trunk neck+head legs | height length | chest girth deep wide | belly | neck | cheeks (cm)"
    );
    let all: Vec<fn(u64) -> Plan> = vec![
        Plan::deer,
        Plan::buck,
        Plan::elk,
        Plan::elk_cow,
        Plan::stag,
        Plan::bighorn,
        Plan::llama,
        Plan::horse,
        Plan::zebra,
        Plan::bear,
        Plan::polar_bear,
        Plan::raccoon,
        Plan::mouse,
        Plan::rat,
        |s| Plan::hare(s, 0.0),
        Plan::squirrel,
        Plan::wolf_female,
        Plan::wolf_male,
        |s| Plan::wolf_lean(s, false),
        |s| Plan::wolf_lean(s, true),
        Plan::labrador,
        Plan::german_shepherd,
        Plan::husky,
        Plan::dachshund,
        Plan::greyhound,
        Plan::bulldog,
        Plan::coyote,
        Plan::coyote_lean,
        Plan::hyena,
        Plan::fox,
        Plan::fox_lean,
        Plan::lynx,
        Plan::camel,
        Plan::cow,
        |s| Plan::calf(s, foreplay_fauna::Breed::Holstein),
        |s| Plan::bull(s, foreplay_fauna::Breed::Holstein),
        Plan::pig,
        Plan::boar,
        Plan::bison,
        Plan::buffalo,
        Plan::wildebeest,
        Plan::gazelle,
        Plan::giraffe,
        Plan::puma,
        Plan::lion,
        Plan::lioness,
        Plan::tiger,
        Plan::leopard,
        Plan::bobcat,
        |s| Plan::house_cat(&(&house::SHORTHAIR).into(), s),
        |s| Plan::house_cat(&(&house::MAINE_COON).into(), s),
        Plan::hippo,
        Plan::elephant,
        Plan::crocodile,
        Plan::alligator,
    ];
    for of in all {
        let plan = of(s);
        if !plan.name.contains(only.as_str()) {
            continue;
        }
        let w = plan.weighed(110);
        let c = |s: foreplay_fauna::Tape| {
            format!(
                "{:.1} {:.1} {:.1}",
                100.0 * s.round,
                100.0 * s.deep,
                100.0 * s.wide
            )
        };
        println!(
            "{} | {:.4} | {:.4} | {:.3} {:.3} {:.3} | {:.1} {:.1} | {} | {} | {} | {:.1}",
            plan.name,
            w.kg,
            plan.mass,
            w.trunk,
            w.fore,
            w.legs,
            100.0 * w.height,
            100.0 * w.length,
            c(w.chest),
            c(w.belly),
            c(w.neck),
            100.0 * w.cheeks
        );
    }
}
