// SPDX-License-Identifier: GPL-3.0-only
//! Run with --features snowfield and a directory containing the local bank.
#[path = "winter/actors.rs"]
mod actors;
#[path = "winter/bank.rs"]
mod bank;
#[path = "winter/scenery.rs"]
mod scenery;
use bank::{Bank, ICE, SUPPORT, cover, road};
use bevy_math::{Vec2, Vec3};
use foreplay_core::causal_field::{ResponseEnv, WorldFieldCompactDiffPacket};
use foreplay_eris::{footing::Footing, living::World};
use foreplay_gameplay::{
    WorldQuery,
    neptune_water::{NeptuneWater, OceanCascade6},
    spatial::{Observer, Perception},
};
use foreplay_motion::{
    comfort::Body,
    duo::Build,
    instinct::{AdviserBank, AdviserHistory, AdviserRoute},
    own::Style,
    skeleton::Globals,
    swim::{self, Moment, Stroke, Swimmer},
    wade::{Wader, Wading, Wish},
};
use foreplay_showcase::play::{
    spatial::{Crossing, Driver, place},
    weather::wind_at,
};
use foreplay_terrain::contact_trail::{
    ContactKind, ContactStamp, ContactTrail, TrailMaterial, TrailRain, transfer::SoleLoad,
};
use serde_json::json;
use std::{fs, path::PathBuf};

const DT: f32 = 1. / 120.;
struct Walker {
    legs: Wader,
    now: Wading,
    route: AdviserRoute,
    history: AdviserHistory,
    boot: [SoleLoad; 2],
    phase: f32,
    wet: f32,
    skid: f32,
    slips: u32,
    prints: u32,
    following: u32,
    remembered: u32,
    duck: f32,
}
impl Walker {
    fn new(x: f32, z: f32, seed: u32) -> Self {
        let mut legs = Wader::new(
            Build::plain(1.75),
            Vec3::new(x, road(z), z),
            0.,
            &|_, z, _| road(z),
            seed,
        );
        let mut now = Wading::default();
        legs.style = if seed == 7 {
            Style::confident()
        } else {
            Style::relaxed()
        };
        legs.step(DT, &Wish::default(), &|_, z, _| road(z), &mut now);
        Self {
            legs,
            now,
            route: Default::default(),
            history: Default::default(),
            boot: Default::default(),
            phase: 0.,
            wet: 0.,
            skid: 0.,
            slips: 0,
            prints: 0,
            following: 0,
            remembered: 0,
            duck: 0.,
        }
    }
}
fn blend(
    w: &mut Walker,
    swimmer: &Swimmer,
    body: &Body,
    models: &AdviserBank,
    mix: [f32; 3],
    surface: f32,
) -> Globals {
    let mut pose = w.now.body.clone();
    let sk = &swimmer.sk;
    if mix[2] > 0. {
        let mut stroke = Moment::default();
        swimmer.at(Stroke::Breast, w.phase, 0., &mut stroke);
        let at = w.legs.place().0.with_y(surface) + stroke.root;
        let mut turns = Vec::with_capacity(sk.len());
        for (j, parent) in sk.parents.iter().enumerate() {
            let q = parent.map_or(pose.rot[j], |p| pose.rot[p].inverse() * pose.rot[j]);
            turns.push(q.slerp(stroke.rot[j], mix[2]).normalize());
        }
        sk.fk(pose.pos[0].lerp(at, mix[2]), &turns, &mut pose);
    }
    w.history
        .advise(models, sk, body, 0.5, mix, 4. * DT, &mut pose);
    pose
}
fn main() {
    let dir = PathBuf::from(std::env::args_os().nth(1).expect("local bank directory"));
    let control = std::env::args().any(|x| x == "--without-follow");
    let replay_only = std::env::args().any(|x| x == "--poses-only");
    let models = AdviserBank::load(&dir).unwrap();
    let mut town = World::small(7);
    let people: Vec<_> = (0..town.beings.len() as u32)
        .filter(|&id| town.is_person(id) && town.can_stand(id))
        .take(2)
        .collect();
    for &id in &people {
        town.embody(id);
    }
    let mut memory = Footing::default();
    let land = Bank::grow();
    let terrain = land.landscape();
    let water = OceanCascade6::flat(0.);
    let world = NeptuneWater::new(&land, &water);
    let (mut field, palette) = land.field();
    let mut baseline = field.clone();
    let mut env = ResponseEnv {
        ambient_temp_c: -3.,
        ..Default::default()
    };
    let mut trail = ContactTrail::new(Default::default()).unwrap();
    let mut walkers = [Walker::new(0., 0., 7), Walker::new(0.3, -1.8, 14)];
    let swimmer = Swimmer::default();
    let body = Body::human(&swimmer.sk);
    let mut frames = Vec::new();
    let mut marks = Vec::new();
    let mut times = Vec::new();
    let mut last = [None, None];
    let mut saved = [None, None];
    let mut count = 0;
    let mut pickup = 0.;
    let mut deposit = 0.;
    let mut extrema = [0_f32; 3];
    let mut continuity = 0_f32;
    let mut clearance = 10_f32;
    let mut prev = [[1., 0., 0.]; 2];
    for tick in 0..4200 {
        let start = std::time::Instant::now();
        let t = tick as f32 * DT;
        let wind = wind_at(Vec2::new(3.6, -1.1), walkers[0].legs.place().0, t, 0.18);
        if tick % 120 == 0 {
            if tick > 0 {
                town.advance(1);
            }
            env.wind_speed_mps = wind.length();
            trail
                .step_water_on_bed(
                    SUPPORT,
                    TrailRain {
                        rainfall_m: 0.00001,
                        evaporation_m: 0.000002,
                        ..Default::default()
                    },
                    |p| road(p[1]),
                    |_| {},
                )
                .unwrap();
        }
        let other = walkers.each_ref().map(|w| w.now.body.pos[0]);
        let mut pair = Vec::new();
        for (i, w) in walkers.iter_mut().enumerate() {
            let id = people[i];
            let (at, _, v) = w.legs.place();
            let footing = |p: Vec3| cover(&trail, p.x, p.z);
            let sense = Perception {
                world: &world,
                field: &field,
                palette: &palette,
                env: &env,
                cover: &footing,
            };
            if tick % 6 == 0 {
                let obs = Observer {
                    base: at,
                    velocity: v,
                    facing: Vec3::Z,
                    height: 1.75,
                    hands: [11, 21].map(|j| w.now.body.pos[j]),
                    feet: w.now.treads.map(|f| f.at),
                };
                let f = sense
                    .predict(
                        obs,
                        t,
                        &[Vec3::new(0., road(bank::LIMB) + 1.63, bank::LIMB)],
                        &[other[1 - i]],
                    )
                    .unwrap();
                last[i] = Some(f);
                // Find impressions in visible support, without giving the follower
                // another character's trajectory or animation history.
                let p = f.path[1].at;
                let mut best = 0.;
                let mut print = None;
                for a in -7..=7 {
                    for b in -4..=4 {
                        let q = p + Vec3::new(a as f32 * 0.055, 0., b as f32 * 0.065);
                        let c = trail.sample(SUPPORT, [q.x, q.z]);
                        let score = (c.compaction + c.depth_m * 12.) * (1. - q.distance(p)).max(0.);
                        if score > best && q.z > at.z + 0.18 {
                            best = score;
                            print = Some(q);
                        }
                    }
                }
                let driver = if i == 0 { Driver::Player } else { Driver::Eris };
                let speed = if i == 0 { 1.48 } else { 1.41 };
                let approach = Crossing {
                    world: &town,
                    memory: &memory,
                    second: town.now as u64,
                    support: SUPPORT,
                };
                let load = if i == 0 && at.z < 14. { 9. } else { 0. };
                if i == 0 || control {
                    print = None;
                }
                let mut plan = approach
                    .plan(id, driver, &f, Vec3::Z * speed, [0., load], 1.75, print)
                    .unwrap();
                if plan.intent.follow > 0.1 {
                    w.following += 1;
                }
                if matches!(
                    plan.intent.reason,
                    foreplay_eris::footing::Reason::RememberedSlip
                ) {
                    w.remembered += 1;
                }
                w.duck = w.duck.max(plan.approach.duck);
                if w.skid > 0.03 {
                    plan.approach.grip = 0.;
                }
                w.legs.anticipate(plan.approach);
                saved[i] = Some(plan);
            }
            let f = last[i].unwrap();
            let plan = saved[i].unwrap();
            let mix = w.route.step(plan.target, DT);
            for j in 0..3 {
                extrema[j] = extrema[j].max(mix[j]);
                continuity = continuity.max((mix[j] - prev[i][j]).abs());
            }
            prev[i] = mix;
            let here = f.path[0];
            let immersed = (here.immersion / 1.75).clamp(0., 1.);
            w.wet += (immersed - w.wet)
                * DT
                * if immersed > w.wet {
                    3.
                } else {
                    0.042 + wind.length() * 0.003
                };
            let flow = Vec3::new(here.current[0], 0., here.current[1]);
            let swim_speed = swim::metres(Stroke::Breast) / swim::seconds(Stroke::Breast);
            let velocity = plan.velocity.lerp(Vec3::Z * swim_speed + flow, mix[2]);
            let wish = Wish {
                velocity,
                look: plan.focus,
                effort: 6. - w.wet * 1.3,
                ..Default::default()
            };
            let support = |x: f32, z: f32, load: f32| {
                let c = trail.sample(SUPPORT, [x, z]);
                let snow = (bank::depth(z) + c.height_delta_m()).max(0.);
                world.height(x, z)
                    + snow * (1. - 0.78 * (load * 1.7).min(1.).sqrt() * (1. - c.compaction))
            };
            w.legs.step(DT, &wish, &support, &mut w.now);
            w.phase = (w.phase + DT / swim::seconds(Stroke::Breast)).fract();
            w.skid = w.now.slip_mps.into_iter().fold(0., f32::max);
            for (foot, step) in w.now.treads.iter().enumerate() {
                if !step.lands || mix[2] > 0.4 {
                    continue;
                }
                let p = step.at;
                let ground = world.height(p.x, p.z);
                let site = p.with_y(ground);
                let grip = field.get_cell(field.world_to_cell(site)).map_or(0.7, |c| {
                    palette
                        .get(c.response_palette_id())
                        .evaluate(c, &env)
                        .friction_mu
                });
                let demand = v.length() * (0.22 - 0.11 * w.now.brace);
                let excess = (demand - grip * 9.81 * 0.15).max(0.);
                let slip = excess > 0.04 && w.legs.slip(foot, excess);
                memory.learn(id, place(SUPPORT, site), town.now as u64, slip);
                if slip {
                    w.skid = excess;
                    w.slips += 1;
                }
                if p.z < 2.4 || ICE.contains(&p.z) {
                    continue;
                }
                let xz = [p.x, p.z];
                let [l, b] = w.legs.boot_size();
                let stamp = ContactStamp {
                    support_id: SUPPORT,
                    start_xz_m: xz,
                    end_xz_m: xz,
                    direction_xz: [step.yaw.sin(), step.yaw.cos()],
                    half_length_m: l * 0.5,
                    half_width_m: b * 0.5,
                    kind: ContactKind::Boot,
                    material: if p.z < 10.6 {
                        TrailMaterial::Snow
                    } else {
                        TrailMaterial::Mud
                    },
                    load_n: 9.81 * (73. + w.now.load_kg[1] + w.wet * 1.7),
                    slip_work_j: 36. * excess * excess,
                    wetness: here.wet,
                };
                let receipt = w.boot[foot]
                    .plant(&mut trail, &mut field, stamp, ground)
                    .unwrap();
                let finish =
                    trail.contact_finish(SUPPORT, xz, [0.52, 0.61, 0.74], 0.025, [-0.2, 0.8, 0.5]);
                pickup += receipt.picked_up_m3;
                deposit += receipt.deposited_m3;
                marks.push(json!([
                    t,
                    p.x,
                    ground + bank::depth(p.z),
                    p.z,
                    step.yaw,
                    finish.rgb,
                    finish.occlusion,
                    i
                ]));
                w.prints += 1;
            }
            if tick % 4 == 0 {
                let pose = blend(w, &swimmer, &body, &models, mix, 0.);
                if (pose.pos[7].z - bank::LIMB).abs() < 0.16 {
                    clearance = clearance.min(road(bank::LIMB) + 1.63 - pose.pos[7].y);
                }
                let bones: Vec<_> = pose
                    .pos
                    .iter()
                    .zip(&pose.rot)
                    .flat_map(|(&p, &q)| [p.x, p.y, p.z, q.x, q.y, q.z, q.w])
                    .map(|v| {
                        assert!(v.is_finite());
                        (v * 10000.).round() as i32
                    })
                    .collect();
                let n = &w.now;
                let activity = n.flex.iter().flatten().copied().fold(0_f32, f32::max);
                let frown = (n.brace + w.skid).min(1.);
                let blink =
                    ((0.09 - ((t + 0.75 * i as f32) % 3.83 - 1.6).abs()) * 17.).clamp(0., 1.);
                let gaze = n.eye_turn.map(|a| (a * 2.4).clamp(-1., 1.));
                let face = [
                    blink,
                    n.exertion * (0.6 + 0.4 * n.breath),
                    0.12 * (1. - frown),
                    frown,
                    gaze[0].max(0.),
                    (-gaze[0]).max(0.),
                    gaze[1].max(0.),
                    (-gaze[1]).max(0.),
                ];
                pair.push(json!({"b":bones,"mix":mix,"face":face,"brace":n.brace,"exertion":n.exertion,"flex":activity,"wet":w.wet,
            "plan":format!("{:?}",plan.intent.reason),"caution":plan.intent.caution,"confidence":f.confidence,"known":plan.intent.familiarity,
            "follow":plan.intent.follow,"grip":here.grip,"snow":here.snow,"depth":here.immersion,"look":plan.focus.map(|p|p.to_array()),
            "slide":w.skid,"duck":plan.approach.duck,"hold":f.reach,"near":f.crowd,
            "path":f.path.map(|p|[p.at.x,p.at.y+p.snow,p.at.z,p.grip]),"load":plan.approach.load_kg[1]}));
            }
        }
        if tick % 4 == 0 {
            frames.push(json!([pair, wind.to_array()]));
        }
        count += 1;
        times.push(start.elapsed().as_micros());
        if walkers.iter().all(|w| w.legs.place().0.z > 21.) {
            break;
        }
    }
    times.sort_unstable();
    let diff = field.extract_diff_packet(&baseline).encode_bytes();
    baseline
        .apply_compact_diff(&WorldFieldCompactDiffPacket::decode_bytes(&diff).unwrap())
        .unwrap();
    assert_eq!(baseline.digest_fnv1a(), field.digest_fnv1a());
    let checkpoint = trail.checkpoint();
    let bytes = serde_json::to_vec(&checkpoint).unwrap();
    let restored = ContactTrail::restore(serde_json::from_slice(&bytes).unwrap()).unwrap();
    assert_eq!(checkpoint, restored.checkpoint());
    let mem = memory.save().unwrap();
    assert_eq!(mem, Footing::load(&mem).unwrap().save().unwrap());
    let soles = serde_json::to_vec(&walkers.each_ref().map(|w| w.boot)).unwrap();
    assert_eq!(
        serde_json::from_slice::<[[SoleLoad; 2]; 2]>(&soles).unwrap(),
        walkers.each_ref().map(|w| w.boot)
    );
    assert!(
        walkers
            .iter()
            .all(|w| w.duck > 0.8 && w.legs.place().0.z > 21.)
    );
    assert!(continuity < 0.04 && clearance > 0. && clearance < 1.);
    assert!(extrema.iter().all(|&v| v > 0.99));
    assert!(walkers[0].slips > 0 && walkers[0].remembered > 0);
    assert!(control || walkers[1].following > 0);
    let result = json!({"branch_clearance_m":clearance,"memory_bytes":mem.len(),"ticks":count,"peak":extrema,"max_step":continuity,"sim_us_p50":times[count/2],"sim_us_p95":times[count*95/100],
 "picked_ml":pickup*1e6,"deposited_ml":deposit*1e6,"field_diff":diff.len(),"trail_cells":trail.cell_count(),
 "people":walkers.each_ref().map(|w|json!({"x":w.legs.place().0.x,"z":w.legs.place().0.z,"slips":w.slips,"printed":w.prints,"follow":w.following,"recall":w.remembered,"duck":w.duck}))});
    println!("{result}");
    if control {
        fs::write(
            dir.join("control-report.json"),
            serde_json::to_vec_pretty(&result).unwrap(),
        )
        .unwrap();
        return;
    }
    fs::write(dir.join("footing.bin"), mem).unwrap();
    fs::write(dir.join("sole-loads.json"), soles).unwrap();
    fs::write(
        dir.join("crossing-report.json"),
        serde_json::to_vec_pretty(&result).unwrap(),
    )
    .unwrap();
    fs::write(dir.join("crossing-trail.json"), bytes).unwrap();
    fs::write(dir.join("crossing-field.bin"), diff).unwrap();
    let record = json!({"frames":frames,"terrain":terrain,"marks":marks});
    fs::write(
        dir.join("crossing.json"),
        serde_json::to_vec(&record).unwrap(),
    )
    .unwrap();
    if replay_only {
        return;
    }
    let scenery = scenery::scenery(&land.0);
    let actor = actors::export();
    fs::write(
        dir.join("winter-geometry.json"),
        serde_json::to_vec(&json!({"actor":actor,"scenery":scenery})).unwrap(),
    )
    .unwrap();
}
