//! Pictures and timings without a window.
use super::panels::{self, Desk, Painter, Times};
use super::{Failure, Options, device};
use foreplay_sand::play::{ACTS, Beach, Input, tour};
use foreplay_sand::render::{Look, Renderer};
use std::time::Instant;

pub fn run(o: &Options) -> Result<(), Failure> {
    let (adapter, dev, queue) = device(&wgpu::Instance::default(), None)?;
    let info = adapter.get_info();
    println!("{} ({:?})", info.name, info.backend);
    let t0 = Instant::now();
    let mut b = Beach::new();
    b.play_mut().watch = o.watch;
    let format = wgpu::TextureFormat::Rgba8Unorm;
    let look = o.look.unwrap_or(Look::ALL[3]);
    let made = t0.elapsed();
    let mut r = Renderer::new(dev, queue, format, look, &mut b.play_mut().st.s);
    println!(
        "the beach took {:.1} s to make, the pictures' programs {:.1} s",
        made.as_secs_f32(),
        (t0.elapsed() - made).as_secs_f32()
    );
    let (w, h) = o.size.unwrap_or((1280, 720));
    let t = r.dev.create_texture(&wgpu::TextureDescriptor {
        label: None,
        size: wgpu::Extent3d {
            width: w,
            height: h,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
        view_formats: &[],
    });
    let view = t.create_view(&Default::default());
    let mut paint = Painter::new(&r.dev, format);
    let mut desk = Desk {
        look: Look::ALL.iter().position(|l| *l == look).unwrap_or(0),
        settings: o.panels && !o.play,
        times: o.panels,
        ..Default::default()
    };
    if o.play {
        return play(o, &mut b, &mut r, &mut paint, &mut desk, (&t, &view));
    }
    let only = o.scene;
    for act in (0..ACTS.len()).filter(|a| only.is_none_or(|s| s == *a)) {
        let id = ACTS[act].id;
        b.watch(act);
        let frames = o.frames.clone();
        let every = frames.is_none().then_some(240);
        let last = frames.iter().flatten().copied().max().unwrap_or(6000);
        let (mut sim, mut draw) = (vec![], vec![]);
        for n in 0..=last {
            let t0 = Instant::now();
            b.frame(1.0 / 60.0, &Input::default());
            sim.push(t0.elapsed().as_secs_f32() * 1e3);
            if b.act != act {
                println!("{id} lasts {:.1} s", n as f32 / 60.0);
                break;
            }
            let shot =
                every.is_some_and(|e| n % e == e / 2) || frames.iter().flatten().any(|f| *f == n);
            if shot || o.bench {
                let t0 = Instant::now();
                let p = &mut *b.play_mut();
                if !o.bench {
                    r.catch_up(&mut p.st.s);
                }
                r.render(&mut p.st.s, &mut p.st.c, &view, w, h);
                r.wait();
                draw.push(t0.elapsed().as_secs_f32() * 1e3);
            }
            if o.panels && shot {
                desk.update(&mut b.play_mut(), 0.0);
                over(&mut paint, &r, &view, (w, h), &desk, &b, act);
            }
            if let (true, Some(dir)) = (shot, &o.shots) {
                std::fs::create_dir_all(dir)?;
                image::RgbaImage::from_raw(w, h, r.read(&t))
                    .ok_or("the picture came back incomplete")?
                    .save(format!("{dir}/{id}_{n:04}.png"))?;
            }
        }
        let drift = b.play().missing();
        println!("{id}: sand gone missing {drift:.3} kg");
        let mut late: Vec<_> = (0..sim.len()).filter(|n| sim[*n] > 16.0).collect();
        late.sort_by(|a, b| sim[*b].total_cmp(&sim[*a]));
        for n in late.into_iter().take(6) {
            println!("  frame {n} took the sand {:.1} ms", sim[n]);
        }
        for (name, mut v) in [("sand, sea and hands", sim), ("picture", draw)] {
            v.sort_by(f32::total_cmp);
            if let Some(max) = v.last() {
                println!(
                    "  {name}: median {:.2} ms, 99th percentile {:.2} ms, slowest {max:.2} ms over {} frames",
                    v[v.len() / 2],
                    v[v.len() * 99 / 100],
                    v.len()
                );
            }
        }
    }
    Ok(())
}

/// Put the panels on a picture as the window does.
fn over(
    paint: &mut Painter,
    r: &Renderer,
    view: &wgpu::TextureView,
    size: (u32, u32),
    desk: &Desk,
    b: &Beach,
    act: usize,
) {
    let t = Times {
        size,
        ..Default::default()
    };
    // sizes are only known after the first pass
    for _ in 0..2 {
        paint.paint(
            &r.dev,
            &r.queue,
            view,
            size,
            1.0,
            Default::default(),
            false,
            |c| {
                panels::show(c, desk, &b.play(), act, &t);
            },
        );
    }
}
/// Work through every tool, or let the tide in on a tower.
fn play(
    o: &Options,
    b: &mut Beach,
    r: &mut Renderer,
    paint: &mut Painter,
    desk: &mut Desk,
    (t, view): (&wgpu::Texture, &wgpu::TextureView),
) -> Result<(), Failure> {
    let size = (t.width(), t.height());
    b.begin(o.game);
    let mut i = Input::default();
    let mut sim = vec![];
    for n in 0..=tour::LAST {
        tour::cue(n, &mut b.play_mut(), &mut i);
        let t0 = Instant::now();
        b.frame(1.0 / 60.0, &i);
        sim.push(t0.elapsed().as_secs_f32() * 1e3);
        desk.update(&mut b.play_mut(), 1.0 / 60.0);
        let Some((_, name)) = tour::SHOTS.iter().find(|s| s.0 == n) else {
            continue;
        };
        let Some(dir) = &o.shots else { continue };
        std::fs::create_dir_all(dir)?;
        {
            let p = &mut *b.play_mut();
            r.catch_up(&mut p.st.s);
            r.render(&mut p.st.s, &mut p.st.c, view, size.0, size.1);
        }
        if o.panels {
            over(paint, r, view, size, desk, b, 0);
        }
        image::RgbaImage::from_raw(size.0, size.1, r.read(t))
            .ok_or("the picture came back incomplete")?
            .save(format!("{dir}/play_{name}.png"))?;
        let p = b.play();
        println!(
            "{name}: hands {:.0} g, spade {:.1} kg, bucket {:.1} kg, ball {:.1} kg, built {:.1} kg, missing {:.3} kg",
            p.arms.kg * 1e3,
            p.spade.kg,
            p.bucket.kg,
            p.rolling.r.kg,
            p.st.s.built(),
            p.missing()
        );
    }
    sim.sort_by(f32::total_cmp);
    println!(
        "sand, sea and hands: median {:.2} ms, slowest {:.2} ms",
        sim[sim.len() / 2],
        sim[sim.len() - 1]
    );
    Ok(())
}
