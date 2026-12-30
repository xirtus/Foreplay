// SPDX-License-Identifier: MPL-2.0
use crate::blast::Blast;
use crate::breath::Breath;
use crate::frame::Frame;
use crate::steel::{MELTS, Member, stiffness, strength};
use bevy_math::Vec3;

#[test]
fn a_wave_gets_weaker_and_arrives_later_further_out() {
    let b = Blast::new(Vec3::ZERO, 10.0, Some(0.0), 1);
    let (near, far) = (b.hit(Vec3::X * 15.0), b.hit(Vec3::X * 60.0));
    assert!(near.peak > far.peak * 4.0 && far.arrival > near.arrival);
    // never slower than sound, and the front is where the arrival time says
    assert!(far.arrival < 60.0 / 340.0);
    assert!((b.front_at(far.arrival) - 60.0).abs() < 3.0, "{}", b.front_at(far.arrival));
    assert_eq!(near.at(near.arrival - 1e-4), 0.0);
    assert!(near.at(near.arrival + near.lasts * 1.5) < 0.0);
    // the impulse is the pressure added up
    let sum: f32 = (0..1000).map(|i| near.at(near.arrival + near.lasts * (i as f32 + 0.5) / 1000.0) * near.lasts / 1000.0).sum();
    assert!((sum / near.impulse() - 1.0).abs() < 0.01);
}

#[test]
fn an_explosion_is_the_same_for_the_same_seed_and_ends() {
    let run = |seed| {
        let mut b = Blast::new(Vec3::Y, 6.0, Some(0.0), seed);
        let (mut a, mut c) = (Vec::new(), Vec::new());
        let mut steps = 0;
        while !b.spent() {
            b.feed(1.0 / 60.0, &mut a, &mut c);
            steps += 1;
            assert!(steps < 600);
        }
        (a, c)
    };
    assert_eq!(run(3), run(3));
    assert_ne!(run(3).0, run(4).0);
    let dust: f32 = run(3).1.iter().map(|t| t.dust).sum();
    // a few kilograms: a cloud needs only tens of grams per kilogram of air to look solid
    assert!((1.0..20.0).contains(&dust), "{dust}");
}

#[test]
fn breath_is_hottest_in_the_middle_and_ends() {
    let b = Breath { mouth: Vec3::ZERO, towards: Vec3::X, reach: 100.0, mouth_radius: 1.5, open: 1.0 };
    let t = |x: f32, y: f32| b.gust(Vec3::new(x, y, 0.0)).temperature;
    assert!(t(40.0, 0.0) > 1800.0 && t(40.0, 12.0) < 700.0 && t(140.0, 0.0) < 300.0 && t(-5.0, 0.0) < 300.0);
}

#[test]
fn blasts_and_breath_move_the_shared_air() {
    use foreplay_ground::Air;
    let b = Blast::new(Vec3::Y, 10.0, Some(0.0), 1);
    let mut air = Air { puffs: b.draft().to_vec(), ..Air::default() };
    let place = [40.0, 1.0, 0.0];
    let mut most = (0.0f32, 0.0);
    for i in 0..600 {
        let v = air.at(place)[0];
        if v > most.0 {
            most = (v, i as f32 * 1e-3);
        }
        air.step(1e-3);
    }
    // it comes when the pressure wave does, about as hard as the wave says
    let hit = b.hit(Vec3::from(place));
    assert!((most.1 - hit.arrival).abs() < 0.05, "{most:?} {hit:?}");
    assert!((20.0..120.0).contains(&most.0), "{most:?}");
    let jet = Breath { mouth: Vec3::ZERO, towards: Vec3::X, reach: 40.0, mouth_radius: 1.0, open: 1.0 };
    let whole = jet.draft(0.0, 1.0).len();
    let cut: usize = (0..60).map(|i| jet.draft(i as f32 / 60.0, (i + 1) as f32 / 60.0).len()).sum();
    assert!(whole >= 8 && cut >= whole && cut < 16, "{whole} {cut}");
    assert!(crate::draft::fire(Vec3::ZERO, 1.0, 6000.0).wind([1.0, 1.0, 0.0])[0] < 0.0, "a fire draws air in");
}

#[test]
fn steel_heats_as_the_fire_rules_say() {
    // a bare section of 200 1/m in the standard fire is past 700 °C after a quarter of an hour
    let mut m = Member::new(200.0);
    let mut t = 0.0;
    while t < 900.0 {
        t += 1.0;
        let gas = 293.0 + 345.0 * (8.0f32 * t / 60.0 + 1.0).log10();
        m.step(1.0, gas, 0.0, 1.0);
    }
    assert!((930.0..1015.0).contains(&m.temperature), "{}", m.temperature);
    assert!((strength(873.15) - 0.47).abs() < 1e-3 && (stiffness(773.15) - 0.6).abs() < 1e-3);
    assert!(strength(293.0) == 1.0 && strength(1600.0) == 0.0);
}

#[test]
fn melting_takes_heat_and_gives_it_back() {
    let mut m = Member::new(100.0);
    m.warm(MELTS - 293.0 + 180.0);
    assert!((m.temperature - MELTS).abs() < 0.1 && (m.melted - 0.5).abs() < 0.01);
    m.warm(-280.0);
    assert!(m.melted == 0.0 && (m.temperature - (MELTS - 100.0)).abs() < 0.5);
}

#[test]
fn a_push_adds_up_however_the_time_is_cut() {
    let b = Blast::new(Vec3::Y * 2.0, 6.0, Some(0.0), 1);
    let at = Vec3::new(20.0, 2.0, 0.0);
    let all_ = b.push(at, Vec3::NEG_X, 4.0, 0.0, 1.0);
    let cut: Vec3 = (0..60).map(|i| b.push(at, Vec3::NEG_X, 4.0, i as f32 / 60.0, (i + 1) as f32 / 60.0).impulse).sum();
    assert!(all_.impulse.x > 0.0 && (all_.impulse - cut).length() < 0.01 * all_.impulse.length(), "{all_:?} {cut}");
    assert!((all_.peak / b.hit(at).peak - 2.0).abs() < 0.01);
    let edge_on = b.push(at, Vec3::Z, 4.0, 0.0, 1.0);
    assert!(edge_on.impulse.length() < 1e-3 * all_.impulse.length());
    assert_eq!(b.push(at, Vec3::X, 4.0, 0.0, b.hit(at).arrival * 0.9), crate::blast::Push::default());
}

/// One bar between two walls.
fn bar(solid: f32) -> Frame {
    let mut f = Frame::default();
    let (a, b) = (f.joint(Vec3::Y * 5.0, true), f.joint(Vec3::new(3.0, 5.0, 0.0), true));
    f.member(a, b, solid, solid * 0.5, 16);
    f
}
fn low(f: &Frame) -> f32 {
    f.joints.iter().map(|k| k.at.y).fold(99.0, f32::min)
}

#[test]
fn a_cold_bar_stays_straight_and_a_hot_one_sags_parts_and_drips() {
    let mut cold = bar(0.05);
    for _ in 0..240 {
        cold.step(1.0 / 60.0, 1.0, 0.0, |_| (293.0, 0.0));
    }
    assert!(low(&cold) > 4.97, "{}", low(&cold));

    let mut hot = bar(0.05);
    let whole = hot.volume();
    let (mut sag, mut drops) = (0.0f32, 0);
    for i in 0..1800 {
        hot.step(1.0 / 60.0, 40.0, -50.0, |p| if (p.x - 1.5).abs() < 0.5 { (2300.0, 30.0) } else { (400.0, 0.0) });
        if !hot.struts.iter().any(|s| s.parted) {
            sag = 5.0 - low(&hot);
        }
        drops = drops.max(hot.drops.len());
        assert!(hot.joints.iter().all(|k| k.at.is_finite()), "step {i}");
    }
    eprintln!("sagged {sag:.2} m before it parted, {drops} drops at once");
    assert!(sag > 0.05 && hot.struts.iter().any(|s| s.parted));
    assert!(drops > 0 && hot.volume() < whole);
}

/// A mast as in the show, first cold, then in a monster's breath, hurried 25 times.
#[cfg(feature = "show")]
#[test]
fn a_mast_stands_until_breath_bends_it() {
    let mut mast = crate::show::mast();
    let top = |f: &Frame| f.joints.iter().map(|k| k.at.y).fold(0.0, f32::max);
    for _ in 0..300 {
        mast.step(1.0 / 60.0, 1.0, 0.0, |_| (293.0, 0.0));
    }
    assert!(top(&mast) > 19.9 && !mast.struts.iter().any(|s| s.parted), "it does not stand cold: {}", top(&mast));
    let b = Breath { mouth: Vec3::new(-29.0, 12.0, 0.0), towards: Vec3::new(1.0, -0.1, 0.0), reach: 48.0, mouth_radius: 0.9, open: 1.0 };
    let mut report = Vec::new();
    for i in 0..480 {
        mast.step(1.0 / 60.0, 25.0, 0.0, |p| {
            let g = b.gust(p);
            (g.temperature, g.speed)
        });
        if i % 60 == 59 {
            let hottest = mast.struts.iter().map(|s| s.heat.temperature).fold(0.0, f32::max);
            report.push((hottest as i32, (top(&mast) * 10.0).round() / 10.0, mast.struts.iter().filter(|s| s.parted).count(), mast.drops.len()));
        }
        assert!(mast.joints.iter().all(|k| k.at.is_finite() && k.at.length() < 60.0));
    }
    eprintln!("each second: hottest K, height, parted, drops: {report:?}");
    assert!(top(&mast) < 16.0);
}

#[cfg(feature = "gas")]
mod on_the_card {
    use crate::gas::{Gas, Puff, Room, Solid, Source};
    use bevy_math::{Quat, UVec3, Vec3};

    fn card() -> Option<(wgpu::Device, wgpu::Queue)> {
        let instance = wgpu::Instance::default();
        let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions::default())).ok()?;
        pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor::default())).ok()
    }

    fn bytes(dev: &wgpu::Device, queue: &wgpu::Queue, fill: impl FnOnce(&mut wgpu::CommandEncoder, &wgpu::Buffer), size: u64) -> Vec<u8> {
        let to = dev.create_buffer(&wgpu::BufferDescriptor { label: None, size, usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST, mapped_at_creation: false });
        let mut enc = dev.create_command_encoder(&Default::default());
        fill(&mut enc, &to);
        queue.submit([enc.finish()]);
        to.slice(..).map_async(wgpu::MapMode::Read, |r| r.expect("map"));
        dev.poll(wgpu::PollType::wait_indefinitely()).expect("poll");
        to.slice(..).get_mapped_range().expect("mapped").to_vec()
    }

    fn half(b: [u8; 2]) -> f32 {
        let h = u32::from(u16::from_le_bytes(b));
        let (e, m) = ((h >> 10) & 31, (h & 1023) as f32 / 1024.0);
        let v = if e == 0 { m * 2f32.powi(-14) } else { (1.0 + m) * 2f32.powi(e as i32 - 15) };
        if h & 0x8000 != 0 { -v } else { v }
    }

    /// All texels of a gas or velocity texture. Sides must be multiples of 32 cells.
    fn texels(dev: &wgpu::Device, queue: &wgpu::Queue, t: &wgpu::Texture) -> Vec<[f32; 4]> {
        let s = t.size();
        let layout = wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(s.width * 8), rows_per_image: Some(s.height) };
        let raw = bytes(dev, queue, |enc, to| enc.copy_texture_to_buffer(t.as_image_copy(), wgpu::TexelCopyBufferInfo { buffer: to, layout }, s), u64::from(s.width * s.height * s.depth_or_array_layers) * 8);
        raw.chunks_exact(8).map(|c| [0, 2, 4, 6].map(|i| half([c[i], c[i + 1]]))).collect()
    }

    fn numbers(dev: &wgpu::Device, queue: &wgpu::Queue, b: &wgpu::Buffer, many: usize) -> Vec<u32> {
        bytes(dev, queue, |enc, to| enc.copy_buffer_to_buffer(b, 0, to, 0, many as u64 * 4), many as u64 * 4).chunks_exact(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect()
    }

    fn room() -> Room {
        Room { origin: Vec3::new(-3.2, 0.0, -3.2), cell: 0.2, cells: UVec3::new(32, 64, 32), floor: true }
    }

    /// Flow out of each gas cell that the solver did not take out, over what it had to take out.
    fn leftover(dev: &wgpu::Device, queue: &wgpu::Queue, gas: &Gas) -> f32 {
        let n = gas.room().cells;
        let many = (n.x * n.y * n.z) as usize;
        let inside = gas.buffers();
        let kind = numbers(dev, queue, inside.kind, many);
        // rhs = flow out before, less the swelling asked for
        let before: Vec<f32> = numbers(dev, queue, inside.divergence, many).into_iter().map(f32::from_bits).collect();
        let (old, new) = (texels(dev, queue, inside.before), texels(dev, queue, gas.volume().velocity));
        let flow = |v: &[[f32; 4]], i: usize| v[i + 1][0] - v[i][0] + v[i + n.x as usize][1] - v[i][1] + v[i + (n.x * n.y) as usize][2] - v[i][2];
        let (mut bad, mut all) = (0.0f64, 0.0f64);
        for i in (0..many).filter(|&i| kind[i] & 3 == 1) {
            let left = flow(&new, i) - (flow(&old, i) - before[i]);
            bad += f64::from(left * left);
            all += f64::from(before[i] * before[i]);
        }
        (bad / all.max(1e-12)).sqrt() as f32
    }

    #[test]
    fn a_fire_burns_rises_and_its_air_goes_nowhere_twice() {
        let Some((dev, queue)) = card() else { return eprintln!("no graphics card, not checked") };
        let mut gas = Gas::new(&dev, room());
        gas.wind = Vec3::X * 1.0;
        // a table over the fire
        gas.set_solids(&queue, &[Solid { centre: Vec3::new(0.0, 4.0, 0.0), half: Vec3::new(1.2, 0.2, 1.2), turn: Quat::IDENTITY }]);
        for _ in 0..70 {
            gas.step(&dev, &queue, 1.0 / 40.0, &[Source::fire(Vec3::Y * 0.4, 0.8, 1.0)], &[]);
        }
        let left = leftover(&dev, &queue, &gas);
        eprintln!("left over {left}");
        assert!(left < 0.05, "{left}");
        let now = texels(&dev, &queue, gas.volume().gas);
        assert!(now.iter().flatten().all(|v| v.is_finite()));
        let n = gas.room().cells;
        let hot = |y: u32| now.iter().enumerate().filter(|(i, _)| (*i as u32 / n.x) % n.y == y).map(|(_, q)| q[0]).fold(0.0, f32::max);
        eprintln!("heat at 1, 3, 6 m: {} {} {}", hot(5), hot(15), hot(30));
        assert!(hot(5) > 0.7 && hot(5) < 2.2 && hot(15) > 0.3);
        assert!(now.iter().any(|q| q[1] > 0.05), "no soot");
    }

    #[test]
    fn a_gust_carries_smoke_off() {
        let Some((dev, queue)) = card() else { return eprintln!("no graphics card, not checked") };
        let middle = |air: &foreplay_ground::Air| {
            let mut gas = Gas::new(&dev, room());
            let puffs = [Puff { at: Vec3::Y * 4.0, radius: 0.6, dust: 0.05, ..Puff::default() }];
            for i in 0..30 {
                gas.feel(air);
                gas.step(&dev, &queue, 1.0 / 60.0, &[], if i == 0 { &puffs } else { &[] });
            }
            let t = texels(&dev, &queue, gas.volume().gas);
            t.iter().enumerate().map(|(i, q)| q[3] * (i % 32) as f32 * 0.2).sum::<f32>() / t.iter().map(|q| q[3]).sum::<f32>()
        };
        let mut air = foreplay_ground::Air::default();
        let still = middle(&air);
        air.puffs.push(foreplay_ground::Puff::gust([0.0, 4.0, 0.0], 1.5, [4.0, 0.0, 0.0]));
        let blown = middle(&air);
        eprintln!("a gust of 4 m/s took it {} m in half a second", blown - still);
        assert!((0.5..2.1).contains(&(blown - still)), "{still} {blown}");
    }

    #[test]
    fn flakes_ride_the_wind_and_sink_and_burn_out() {
        use crate::flakes::{Flake, Flakes};
        let Some((dev, queue)) = card() else { return eprintln!("no graphics card, not checked") };
        let mut gas = Gas::new(&dev, room());
        gas.wind = Vec3::X * 2.0;
        gas.wind_height = 5.0;
        let mut flakes = Flakes::new(&dev, wgpu::TextureFormat::Rgba16Float);
        let from = Vec3::new(0.0, 5.0, 0.0);
        let mut new: Vec<Flake> = (0..200).map(|i| Flake::new(from, Vec3::ZERO, 0.05, 1300.0, 9.0, i as f32 / 200.0)).collect();
        // a splinter flies on, a flake is stopped by the air
        let throw = Vec3::Z * 10.0;
        new.push(Flake::new(from, throw, 0.05, 300.0, 9.0, 0.5));
        new.push(new[200]);
        new[201].sinks = 20.0;
        for i in 0..60 {
            gas.step(&dev, &queue, 1.0 / 60.0, &[], &[]);
            flakes.step(&dev, &queue, &gas, 1.0 / 60.0, if i == 0 { &new } else { &[] });
        }
        let raw = numbers(&dev, &queue, flakes.buffer(), new.len() * size_of::<Flake>() / 4);
        let now: Vec<Flake> = bytemuck::cast_slice::<u32, Flake>(&raw).to_vec();
        let mean = |k: usize| now[..200].iter().map(|f| f.at[k]).sum::<f32>() / 200.0;
        eprintln!("after a second at {} {} {}", mean(0), mean(1), mean(2));
        assert!((1.0..2.6).contains(&mean(0)), "goes with a wind of 2 m/s");
        assert!((3.0..4.6).contains(&mean(1)), "sinks a metre or two");
        // some stay carbon, others end as ash
        let ash = now[..200].iter().map(|f| f.ash).sum::<f32>() / 200.0;
        assert!((0.15..0.5).contains(&ash), "{ash}");
        assert!(now[201].at[2] > 6.0 && now[200].at[2] < 3.5, "{} {}", now[201].at[2], now[200].at[2]);
    }

    #[test]
    fn dust_keeps_its_weight_and_an_empty_box_rests() {
        let Some((dev, queue)) = card() else { return eprintln!("no graphics card, not checked") };
        let mut gas = Gas::new(&dev, room());
        gas.nature.stir = 0.0;
        gas.step(&dev, &queue, 1.0 / 60.0, &[], &[]);
        assert_eq!(numbers(&dev, &queue, gas.buffers().lists, 1)[0], 0, "still air should cost nothing");
        let puffs: Vec<Puff> = (0..500).map(|i| Puff { at: Vec3::new((i % 10) as f32 * 0.1 - 0.5, 4.0 + (i / 100) as f32 * 0.2, (i / 10 % 10) as f32 * 0.1 - 0.5), radius: 0.5, dust: 0.002, ..Puff::default() }).collect();
        gas.step(&dev, &queue, 1.0 / 60.0, &[], &puffs);
        let weigh = |gas: &Gas| texels(&dev, &queue, gas.volume().gas).iter().map(|q| q[3]).sum::<f32>() * 1.2 * 0.2f32.powi(3);
        let mid = |gas: &Gas| {
            let t = texels(&dev, &queue, gas.volume().gas);
            t.iter().enumerate().map(|(i, q)| q[3] * ((i as u32 / 32) % 64) as f32 * 0.2).sum::<f32>() / t.iter().map(|q| q[3]).sum::<f32>()
        };
        let (first, high) = (weigh(&gas), mid(&gas));
        eprintln!("put in 1 kg, found {first}");
        assert!((first - 1.0).abs() < 0.03, "{first}");
        for _ in 0..60 {
            gas.step(&dev, &queue, 1.0 / 60.0, &[], &[]);
        }
        let (last, low) = (weigh(&gas), mid(&gas));
        eprintln!("after a second {last} kg, fallen {} m", high - low);
        assert!((last - first).abs() < 0.12 && low < high - 0.1);
    }
}

#[cfg(feature = "show")]
#[test]
fn the_eiffel_tower_stands_until_the_whirl_reaches_it() {
    let mut e = crate::eiffel::Eiffel::new();
    let dt = 1.0 / 60.0;
    let tip = e.rest.len() - 1;
    let mut say = String::new();
    for i in 0..60 * 20 {
        let t = i as f32 * dt;
        e.whirl(t, dt);
        e.step(t, dt);
        let moved = e.frame.joints[tip].at - e.rest[tip];
        if t < 3.0 {
            // the wind alone moves the real one by a few centimetres
            assert!(moved.length() < 0.3 && e.frame.struts.iter().all(|s| !s.parted), "it gives way cold: {moved} at {t} s");
        }
        if i % 60 == 0 {
            let hot = e.frame.struts.iter().map(|s| s.heat.temperature).fold(0.0, f32::max);
            say += &format!("{t:.0} s: tip {moved:.1}, hottest {hot:.0} K, parted {}, drops {}\n", e.frame.struts.iter().filter(|s| s.parted).count(), e.frame.drops.len());
        }
    }
    println!("{say}");
    let down = e.rest[tip].y - e.frame.joints[tip].at.y;
    assert!(down > 20.0, "it should have come down: {down} m");
    let aside = (e.frame.joints[tip].at - e.rest[tip]).with_y(0.0).length();
    assert!(aside > 20.0, "it should bend over, not sink: {aside} m");
    // the legs under the second floor are out of the fire
    assert!(e.frame.joints[4 * 6..4 * 7].iter().zip(&e.rest[4 * 6..]).all(|(j, r)| j.at.distance(*r) < 3.0));
}

/// Needs a graphics card or a stand-in for one; says so and passes where there is none.
#[cfg(feature = "gas")]
#[test]
fn a_moved_box_is_empty_and_fills_again() {
    use crate::gas::{Gas, Room, Source};
    let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle());
    let Ok(adapter) = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions::default())) else {
        println!("no graphics card here: not checked");
        return;
    };
    let (dev, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor::default())).unwrap();
    // bricks at work in the last step, and bricks that were wiped in it
    let bricks = |gas: &Gas| {
        let to = dev.create_buffer(&wgpu::BufferDescriptor { label: None, size: 8, usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ, mapped_at_creation: false });
        let mut enc = dev.create_command_encoder(&Default::default());
        enc.copy_buffer_to_buffer(gas.buffers().lists, 0, &to, 0, 8);
        queue.submit([enc.finish()]);
        to.slice(..).map_async(wgpu::MapMode::Read, |_| {});
        dev.poll(wgpu::PollType::wait_indefinitely()).unwrap();
        let data = to.slice(..).get_mapped_range().unwrap();
        let n: [u32; 2] = *bytemuck::from_bytes(&data);
        n
    };
    let mut gas = Gas::new(&dev, Room::on_ground(Vec3::ZERO, Vec3::splat(32.0), 32));
    let fire = |at: Vec3| [Source::fire(at, 3.0, 1.0)];
    for _ in 0..4 {
        gas.step(&dev, &queue, 1.0 / 60.0, &fire(Vec3::Y * 4.0), &[]);
    }
    let busy = bricks(&gas)[0];
    assert!(busy > 0);
    let there = Vec3::X * 500.0;
    gas.move_to(there + gas.room().origin);
    gas.step(&dev, &queue, 1.0 / 60.0, &fire(there + Vec3::Y * 4.0), &[]);
    assert_eq!(bricks(&gas), [0, busy], "everything that was at work is wiped");
    gas.step(&dev, &queue, 1.0 / 60.0, &[], &[]);
    assert_eq!(bricks(&gas), [0, 0], "nothing comes back by itself");
    gas.step(&dev, &queue, 1.0 / 60.0, &fire(there + Vec3::Y * 4.0), &[]);
    assert!(bricks(&gas)[0] > 0);
}

#[test]
fn perf_bench_cpu_paths() {
    use crate::breath::Breath;
    use crate::draft;
    use crate::steel::{Member, glow, specific_heat, stiffness, strength};
    use std::hint::black_box;
    use std::time::Instant;

    let t = Instant::now();
    let mut cold = Member::new(200.0);
    let mut hot = Member::new(200.0);
    let mut acc = 0.0f32;
    for i in 0..250_000u32 {
        cold.step(black_box(1.0 / 60.0), black_box(293.0), black_box(0.0), black_box(1.0));
        hot.temperature = 300.0 + (i % 1200) as f32;
        hot.melted = 0.0;
        hot.step(black_box(1.0 / 60.0), black_box(1400.0), black_box(12.0), black_box(25.0));
        acc += cold.temperature + hot.temperature;
    }
    let steel_step_ms = t.elapsed().as_secs_f64() * 1e3;

    let t = Instant::now();
    for i in 0..500_000u32 {
        let temp = black_box(293.0 + (i % 1600) as f32);
        acc += strength(temp) + stiffness(temp) + specific_heat(temp) + glow(temp).x;
    }
    let steel_lut_ms = t.elapsed().as_secs_f64() * 1e3;

    let b = Breath { mouth: Vec3::ZERO, towards: Vec3::X, reach: 100.0, mouth_radius: 1.5, open: 1.0 };
    let t = Instant::now();
    for i in 0..500_000u32 {
        let x = ((i % 160) as f32) - 10.0;
        let y = ((i / 160) % 40) as f32 - 20.0;
        let g = b.gust(black_box(Vec3::new(x, y, 0.5)));
        acc += g.temperature + g.speed;
    }
    let breath_gust_ms = t.elapsed().as_secs_f64() * 1e3;

    let blast = Blast::new(Vec3::Y, 10.0, Some(0.0), 1);
    let t = Instant::now();
    for i in 0..100_000u32 {
        let d = blast.draft();
        acc += d[0].out + d[1].lift;
        let f = draft::fire(Vec3::ZERO, black_box(1.5), black_box(4000.0 + (i % 100) as f32));
        acc += f.lift;
        let g = b.draft(0.0, 0.016);
        acc += g.len() as f32;
    }
    let draft_ms = t.elapsed().as_secs_f64() * 1e3;

    eprintln!(
        "[bench cpu] steel_step={steel_step_ms:.2}ms steel_lut={steel_lut_ms:.2}ms breath_gust={breath_gust_ms:.2}ms draft={draft_ms:.2}ms sink={acc:.2}"
    );
    assert!(acc.is_finite());
}

#[cfg(feature = "gas")]
#[test]
fn perf_bench_gas_and_flakes() {
    use crate::flakes::{Flake, Flakes};
    use crate::gas::{Gas, Puff, Room, Solid, Source};
    use bevy_math::{Quat, UVec3};
    use std::time::Instant;

    let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle());
    let Ok(adapter) = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions::default())) else {
        eprintln!("no graphics card: skipping gas bench");
        return;
    };
    let (dev, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor::default())).unwrap();
    let room = Room { origin: Vec3::new(-6.4, 0.0, -6.4), cell: 0.2, cells: UVec3::new(64, 64, 64), floor: true };
    let mut gas = Gas::new(&dev, room);
    let solids = [
        Solid { centre: Vec3::new(0.0, 4.0, 0.0), half: Vec3::new(4.0, 0.4, 4.0), turn: Quat::IDENTITY },
        Solid { centre: Vec3::new(2.0, 3.0, -1.5), half: Vec3::new(3.0, 1.5, 0.3), turn: Quat::from_rotation_y(0.6) * Quat::from_rotation_x(0.25) },
        Solid { centre: Vec3::new(-3.0, 6.0, 2.0), half: Vec3::new(1.5, 2.0, 1.5), turn: Quat::from_rotation_z(0.9) },
    ];
    // warmup
    gas.set_solids(&queue, &solids);
    dev.poll(wgpu::PollType::wait_indefinitely()).unwrap();

    let t = Instant::now();
    for _ in 0..100 {
        gas.set_solids(&queue, &solids);
    }
    dev.poll(wgpu::PollType::wait_indefinitely()).unwrap();
    let set_solids_ms = t.elapsed().as_secs_f64() * 1e3;

    // Quiescent empty box
    let t = Instant::now();
    for _ in 0..120 {
        gas.step(&dev, &queue, 1.0 / 60.0, &[], &[]);
    }
    dev.poll(wgpu::PollType::wait_indefinitely()).unwrap();
    let idle_step_ms = t.elapsed().as_secs_f64() * 1e3;

    // Active fire box
    let fire = [Source::fire(Vec3::Y * 0.4, 0.8, 1.0)];
    for _ in 0..10 {
        gas.step(&dev, &queue, 1.0 / 60.0, &fire, &[]);
    }
    dev.poll(wgpu::PollType::wait_indefinitely()).unwrap();
    let t = Instant::now();
    for _ in 0..40 {
        gas.step(&dev, &queue, 1.0 / 60.0, &fire, &[]);
    }
    dev.poll(wgpu::PollType::wait_indefinitely()).unwrap();
    let fire_step_ms = t.elapsed().as_secs_f64() * 1e3;

    // Forget (move_to) cycles
    let t = Instant::now();
    for i in 0..30 {
        gas.move_to(Vec3::new((i % 2) as f32 * 50.0, 0.0, 0.0) + room.origin);
        gas.step(&dev, &queue, 1.0 / 60.0, &fire, &[]);
    }
    dev.poll(wgpu::PollType::wait_indefinitely()).unwrap();
    let forget_step_ms = t.elapsed().as_secs_f64() * 1e3;

    // Puffs (4096 puffs)
    let puffs: Vec<Puff> = (0..4096)
        .map(|i| Puff {
            at: Vec3::new(((i % 16) as f32 - 8.0) * 0.25, 2.0 + ((i / 16) % 16) as f32 * 0.2, ((i / 256) as f32 - 8.0) * 0.25),
            radius: 0.5,
            dust: 0.001,
            ..Puff::default()
        })
        .collect();
    let t = Instant::now();
    for _ in 0..20 {
        gas.step(&dev, &queue, 1.0 / 60.0, &[], &puffs);
    }
    dev.poll(wgpu::PollType::wait_indefinitely()).unwrap();
    let puffs_step_ms = t.elapsed().as_secs_f64() * 1e3;

    // Flakes (idle + active 2048 flakes)
    let mut flakes = Flakes::new(&dev, wgpu::TextureFormat::Rgba16Float);
    let t = Instant::now();
    for _ in 0..120 {
        flakes.step(&dev, &queue, &gas, 1.0 / 60.0, &[]);
    }
    dev.poll(wgpu::PollType::wait_indefinitely()).unwrap();
    let flakes_idle_ms = t.elapsed().as_secs_f64() * 1e3;

    let spawn: Vec<Flake> = (0..2048).map(|i| Flake::new(Vec3::Y * 4.0, Vec3::X, 0.05, 1200.0, 10.0, i as f32 / 2048.0)).collect();
    flakes.step(&dev, &queue, &gas, 1.0 / 60.0, &spawn);
    dev.poll(wgpu::PollType::wait_indefinitely()).unwrap();
    let t = Instant::now();
    for _ in 0..80 {
        flakes.step(&dev, &queue, &gas, 1.0 / 60.0, &[]);
    }
    dev.poll(wgpu::PollType::wait_indefinitely()).unwrap();
    let flakes_active_ms = t.elapsed().as_secs_f64() * 1e3;

    eprintln!(
        "[bench gpu] set_solids={set_solids_ms:.2}ms idle_120={idle_step_ms:.2}ms fire_40={fire_step_ms:.2}ms forget_30={forget_step_ms:.2}ms puffs_20={puffs_step_ms:.2}ms flakes_idle_120={flakes_idle_ms:.2}ms flakes_active_80={flakes_active_ms:.2}ms"
    );
}

fn ref_table(t: f32, rows: &[(f32, f32)]) -> f32 {
    let c = t - 273.15;
    if c <= rows[0].0 {
        return rows[0].1;
    }
    for w in rows.windows(2) {
        if c <= w[1].0 {
            return w[0].1 + (w[1].1 - w[0].1) * (c - w[0].0) / (w[1].0 - w[0].0);
        }
    }
    0.0
}

#[test]
fn steel_parity_and_non_finite_stability() {
    use crate::steel::{Member, glow, specific_heat, stiffness, strength};
    const STR_ROWS: &[(f32, f32)] = &[(400.0, 1.0), (500.0, 0.78), (600.0, 0.47), (700.0, 0.23), (800.0, 0.11), (900.0, 0.06), (1000.0, 0.04), (1100.0, 0.02), (1200.0, 0.0)];
    const STF_ROWS: &[(f32, f32)] = &[(100.0, 1.0), (200.0, 0.9), (300.0, 0.8), (400.0, 0.7), (500.0, 0.6), (600.0, 0.31), (700.0, 0.13), (800.0, 0.09), (900.0, 0.0675), (1000.0, 0.045), (1100.0, 0.0225), (1200.0, 0.0)];

    for k in (0..=2000).step_by(3) {
        let t = k as f32;
        assert!((strength(t) - ref_table(t, STR_ROWS)).abs() < 1e-6, "strength mismatch at {t} K");
        assert!((stiffness(t) - ref_table(t, STF_ROWS)).abs() < 1e-6, "stiffness mismatch at {t} K");
        assert!(specific_heat(t).is_finite() && specific_heat(t) >= 100.0);
        assert!(glow(t).is_finite());
    }

    for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY, -500.0] {
        assert!(strength(bad).is_finite());
        assert!(stiffness(bad).is_finite());
        assert!(specific_heat(bad).is_finite() && specific_heat(bad) >= 100.0);
        assert!(glow(bad).is_finite());
    }

    // Member::step ignores non-finite / zero / negative dt without poisoning state.
    let mut m = Member::new(150.0);
    let before = m;
    for &(dt, gas, speed, hurry) in &[
        (0.0, 1500.0, 10.0, 1.0),
        (-1.0, 1500.0, 10.0, 1.0),
        (f32::NAN, 1500.0, 10.0, 1.0),
        (f32::INFINITY, 1500.0, 10.0, 1.0),
        (1.0, f32::NAN, 10.0, 1.0),
        (1.0, f32::INFINITY, 10.0, 1.0),
        (1.0, 1500.0, f32::NAN, 1.0),
        (1.0, 1500.0, 10.0, f32::NAN),
        (1.0, 1500.0, 10.0, 0.0),
    ] {
        m.step(dt, gas, speed, hurry);
        assert_eq!(m, before);
    }
    m.warm(f32::NAN);
    m.warm(f32::INFINITY);
    m.warm(f32::NEG_INFINITY);
    assert_eq!(m, before);
    m.warm(-10_000.0);
    assert!(m.temperature >= 0.0 && m.temperature.is_finite());
}

#[test]
fn breath_and_draft_parity_and_stability() {
    use crate::breath::Breath;
    use crate::draft;

    let b = Breath { mouth: Vec3::new(1.0, 2.0, -3.0), towards: Vec3::new(0.8, -0.2, 0.5), reach: 45.0, mouth_radius: 1.2, open: 0.75 };
    let d = b.towards.normalize();
    for along_i in -2..16 {
        for aside_i in 0..8 {
            let along = along_i as f32 * 4.0;
            let aside = aside_i as f32 * 2.5;
            let ortho = d.any_orthogonal_vector().normalize();
            let p = b.mouth + d * along + ortho * aside;
            let got = b.gust(p);
            let expected = if along <= 0.0 {
                (293.0, 0.0)
            } else {
                let wide = b.mouth_radius + along * 0.15;
                let near = (-(aside / wide).powi(4)).exp();
                let k = along / b.reach;
                let core = if k < 0.7 { 1.0 } else { (1.0 - (k - 0.7) / 0.6).max(0.0) };
                (293.0 + 1750.0 * near * core * b.open, b.speed() * b.open * near * (b.mouth_radius / wide).clamp(0.15, 1.0))
            };
            assert!((got.temperature - expected.0).abs() < 1e-3, "temp mismatch at {along},{aside}: {got:?} vs {expected:?}");
            assert!((got.speed - expected.1).abs() < 1e-3, "speed mismatch at {along},{aside}: {got:?} vs {expected:?}");
        }
    }

    // Closed-form Blast::draft matches Blast::hit exactly.
    let blast = Blast::new(Vec3::new(2.0, 1.0, -1.0), 8.0, Some(0.0), 7);
    let [front, rush] = blast.draft();
    let over = |k: f32| blast.hit(blast.at + Vec3::X * blast.radius * k).peak / crate::blast::AIR_PRESSURE;
    let behind = |o: f32| 5.0 / 7.0 * o * 340.0 / (1.0 + 6.0 / 7.0 * o).sqrt();
    let (near, far) = (behind(over(1.0)), behind(over(8.0)));
    let ref_life = 7.0 * blast.radius / 340.0 / (near / far).ln().max(0.1);
    assert!((front.out - near).abs() < 1e-4, "front.out {} vs {near}", front.out);
    assert!((front.life - ref_life).abs() < 1e-5, "front.life {} vs {ref_life}", front.life);
    assert!(rush.lift.is_finite() && rush.out.is_finite());

    // Non-finite and degenerate inputs stay finite and safe.
    let bad_breath = Breath { mouth: Vec3::splat(f32::NAN), towards: Vec3::ZERO, reach: -5.0, mouth_radius: 0.0, open: f32::INFINITY };
    assert_eq!(bad_breath.speed(), 0.0);
    assert_eq!(bad_breath.gust(Vec3::ZERO).temperature, 293.0);
    assert!(bad_breath.draft(0.0, 1.0).is_empty());
    assert!(b.draft(f32::NAN, 1.0).is_empty());
    assert!(b.draft(2.0, 1.0).is_empty());
    #[cfg(feature = "gas")]
    assert!(bad_breath.source().is_none());

    let mut bad_blast = Blast::new(Vec3::ZERO, 0.0, None, 1);
    bad_blast.force = f32::NAN;
    let [bf, br] = bad_blast.draft();
    assert!(bf.out.is_finite() && bf.life.is_finite() && br.lift.is_finite());

    let f0 = draft::fire(Vec3::ZERO, f32::NAN, -100.0);
    assert!(f0.lift == 0.0 && f0.out == 0.0 && f0.size.iter().all(|v| v.is_finite()));
    let f1 = draft::fire(Vec3::ZERO, 2.0, f32::INFINITY);
    assert!(f1.lift == 0.0 && f1.out == 0.0);
}

#[cfg(feature = "gas")]
#[test]
fn rasterize_solids_exact_parity_and_safety() {
    use crate::gas::{Room, Solid, pack_puffs, pack_sources, rasterize_solids};
    use bevy_math::{Quat, UVec3};

    fn ref_rasterize(room: Room, solids: &[Solid]) -> Vec<u32> {
        let mut bits = vec![0u32; (room.cells.x * room.cells.y * room.cells.z).div_ceil(32) as usize];
        for s in solids {
            let m = bevy_math::Mat3::from_quat(s.turn);
            let half = s.half.max(Vec3::splat(room.cell * 0.5));
            let reach = m.x_axis.abs() * half.x + m.y_axis.abs() * half.y + m.z_axis.abs() * half.z;
            let top = room.cells.as_vec3();
            let lo = ((s.centre - reach - room.origin) / room.cell).floor().clamp(Vec3::ZERO, top).as_uvec3();
            let hi = ((s.centre + reach - room.origin) / room.cell).ceil().clamp(Vec3::ZERO, top).as_uvec3();
            let back = m.transpose();
            for z in lo.z..hi.z {
                for y in lo.y..hi.y {
                    for x in lo.x..hi.x {
                        let q = back * (room.origin + (UVec3::new(x, y, z).as_vec3() + 0.5) * room.cell - s.centre);
                        if q.abs().cmple(half).all() {
                            let i = x + room.cells.x * (y + room.cells.y * z);
                            bits[(i >> 5) as usize] |= 1 << (i & 31);
                        }
                    }
                }
            }
        }
        bits
    }

    let room = Room { origin: Vec3::new(-3.2, 0.0, -3.2), cell: 0.2, cells: UVec3::new(32, 32, 32), floor: true };
    let solids = [
        Solid { centre: Vec3::new(0.0, 2.0, 0.0), half: Vec3::new(1.3, 0.05, 1.7), turn: Quat::IDENTITY },
        Solid { centre: Vec3::new(-1.0, 3.0, 1.0), half: Vec3::new(1.1, 0.4, 0.7), turn: Quat::from_rotation_y(std::f32::consts::PI) },
        Solid { centre: Vec3::new(1.0, 1.5, -0.5), half: Vec3::new(0.8, 0.3, 1.2), turn: Quat::from_rotation_x(std::f32::consts::FRAC_PI_2) },
        Solid { centre: Vec3::new(0.5, 4.0, 0.5), half: Vec3::new(1.2, 0.6, 0.2), turn: Quat::from_rotation_y(0.63) * Quat::from_rotation_x(0.31) },
        Solid { centre: Vec3::new(-2.8, 2.5, -2.8), half: Vec3::new(1.0, 1.0, 1.0), turn: Quat::from_rotation_z(0.45) },
        Solid { centre: Vec3::new(50.0, 50.0, 50.0), half: Vec3::ONE, turn: Quat::IDENTITY },
    ];
    let expected = ref_rasterize(room, &solids);
    let mut got = vec![0u32; expected.len()];
    rasterize_solids(room, &solids, &mut got);
    if got != expected {
        let mut diffs = 0usize;
        for (wi, (&g, &e)) in got.iter().zip(&expected).enumerate() {
            if g != e {
                if diffs < 10 {
                    let b = wi * 32;
                    let x = b % 32;
                    let y = (b / 32) % 32;
                    let z = b / (32 * 32);
                    eprintln!("diff word {wi} (x={x} y={y} z={z}): got={g:#010x} exp={e:#010x} xor={:#010x}", g ^ e);
                }
                diffs += 1;
            }
        }
        eprintln!("total diff words: {diffs}");
        for (si, s) in solids.iter().enumerate() {
            let e = ref_rasterize(room, std::slice::from_ref(s));
            let mut g = vec![0u32; e.len()];
            rasterize_solids(room, std::slice::from_ref(s), &mut g);
            if g != e {
                eprintln!("solid {si} mismatch: turn={:?} centre={:?} half={:?}", s.turn, s.centre, s.half);
            }
        }
    }
    assert_eq!(got, expected, "rasterize_solids must match reference bit-for-bit");

    // Huge finite solid must saturate cleanly without overflow and fill the entire room.
    let huge_solid = [Solid { centre: Vec3::ZERO, half: Vec3::splat(1e30), turn: Quat::IDENTITY }];
    rasterize_solids(room, &huge_solid, &mut got);
    assert!(got.iter().all(|&w| w == u32::MAX), "huge solid must fill every bit of the room");

    // Non-finite solids and rooms must not panic or write garbage.
    let bad_solids = [
        Solid { centre: Vec3::splat(f32::NAN), half: Vec3::ONE, turn: Quat::IDENTITY },
        Solid { centre: Vec3::ZERO, half: Vec3::splat(f32::INFINITY), turn: Quat::IDENTITY },
        Solid { centre: Vec3::ZERO, half: Vec3::ONE, turn: Quat::from_xyzw(0.0, 0.0, 0.0, 0.0) },
    ];
    rasterize_solids(room, &bad_solids, &mut got);
    rasterize_solids(Room { cell: 0.0, ..room }, &solids, &mut got);
    assert!(got.iter().all(|&w| w == 0));

    // Sanitizer checks for sources & puffs.
    use crate::gas::{Puff, Source};
    let mut raw_s = Vec::new();
    pack_sources(
        &[
            Source { from: Vec3::splat(f32::NAN), ..Source::fire(Vec3::Y, 1.0, 1.0) },
            Source { radius: [0.0, 0.0], ..Source::fire(Vec3::Y, 1.0, 1.0) },
            Source { heat: f32::INFINITY, soot: f32::NAN, soft: f32::NAN, spent: 99.0, ..Source::fire(Vec3::Y, 1.0, 1.0) },
        ],
        &mut raw_s,
    );
    assert_eq!(raw_s.len(), 1);
    assert!(bytemuck::bytes_of(&raw_s[0]).chunks_exact(4).all(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]).is_finite()));

    let mut raw_p = Vec::new();
    pack_puffs(
        &[
            Puff { at: Vec3::splat(f32::INFINITY), radius: 0.5, ..Puff::default() },
            Puff { radius: -1.0, ..Puff::default() },
            Puff { at: Vec3::Y, radius: 0.5, dust: f32::NAN, heat: f32::INFINITY, ..Puff::default() },
        ],
        &mut raw_p,
    );
    assert_eq!(raw_p.len(), 1);
    assert!(bytemuck::bytes_of(&raw_p[0]).chunks_exact(4).all(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]).is_finite()));
}

#[cfg(feature = "gas")]
#[test]
fn gas_and_flakes_handle_zero_and_non_finite_dt() {
    use crate::flakes::{Flake, Flakes};
    use crate::gas::{Gas, Puff, Room, Source};
    use bevy_math::UVec3;

    let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle());
    let Ok(adapter) = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions::default())) else {
        return;
    };
    let (dev, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor::default())).unwrap();
    let room = Room { origin: Vec3::new(-3.2, 0.0, -3.2), cell: 0.2, cells: UVec3::new(32, 32, 32), floor: true };
    let mut gas = Gas::new(&dev, room);
    gas.wind = Vec3::new(f32::NAN, 0.0, f32::INFINITY);
    gas.wind_height = f32::NAN;

    for bad_dt in [0.0, -1.0, f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        gas.step(&dev, &queue, bad_dt, &[], &[]);
        assert!(gas.time().is_finite());
    }
    let bad_src = [Source { velocity: Vec3::splat(f32::NAN), heat: f32::INFINITY, ..Source::fire(Vec3::Y, 0.8, 1.0) }];
    let bad_puff = [Puff { at: Vec3::Y * 2.0, radius: 0.5, dust: f32::NAN, velocity: Vec3::splat(f32::INFINITY), ..Puff::default() }];
    gas.step(&dev, &queue, f32::NAN, &bad_src, &bad_puff);
    gas.step(&dev, &queue, 1.0 / 60.0, &bad_src, &bad_puff);
    assert!(gas.time().is_finite());

    let mut flakes = Flakes::new(&dev, wgpu::TextureFormat::Rgba16Float);
    let inf_life = [Flake::new(Vec3::Y * 2.0, Vec3::X, 0.05, 1000.0, f32::INFINITY, 0.3)];
    flakes.step(&dev, &queue, &gas, 0.0, &inf_life);
    flakes.step(&dev, &queue, &gas, f32::NAN, &[]);
    flakes.step(&dev, &queue, &gas, 1.0 / 60.0, &[]);
    dev.poll(wgpu::PollType::wait_indefinitely()).unwrap();
}
