//! What lies over the picture: the scenes to choose from, tools, what you hold, the game, the settings.
//! It only reads the beach and says what was asked for; the window carries that out.
use egui::{
    Align, Align2, Button, Color32, Context, CornerRadius, FontId, Frame, Id, Layout, Margin,
    Order, Pos2, Rect, RichText, Sense, Shadow, Slider, Stroke, Ui, Vec2, epaint, pos2, vec2,
};
use foreplay_sand::play::{ACTS, Camera, Mode, Play, Tool, game::Phase, tools::Bucket};
use foreplay_sand::render::{Hour, Look};

const FOAM: Color32 = Color32::from_rgb(0xf3, 0xfb, 0xf9);
const INK: Color32 = Color32::from_rgb(0x06, 0x30, 0x3a);
const SEA: Color32 = Color32::from_rgb(0x0b, 0x59, 0x68);
const MID: Color32 = Color32::from_rgb(0xd5, 0xec, 0xea);
const DIM: Color32 = Color32::from_rgb(0x3f, 0x6a, 0x72);
const FLAG: Color32 = Color32::from_rgb(0xff, 0xcb, 0x2e);
const RED: Color32 = Color32::from_rgb(0xe2, 0x37, 0x1f);

const TOOLS: [(Tool, &str, &str); 7] = [
    (
        Tool::Hands,
        "Hands",
        "Hold the right mouse button to scoop. Left button throws, F packs, N sets the lump down, G smooths, B cuts an arch.",
    ),
    (
        Tool::Spade,
        "Spade",
        "Left button cuts, left again tosses. Right button lays the load down as a block.",
    ),
    (
        Tool::Bucket,
        "Bucket",
        "Hold the right button on damp sand to fill, or on the sea for water. Left button turns it out or pours.",
    ),
    (
        Tool::Drip,
        "Drip",
        "Crouch with Q. Scoop soaked sand with the right button, then hold the left button to drip it into spires.",
    ),
    (
        Tool::Roller,
        "Big ball",
        "Right button starts a ball on damp sand; walk to roll it bigger. Left button sets it down, or stacks it on built sand you look at.",
    ),
    (
        Tool::Shovel,
        "Shovel",
        "Left button cuts a big load, left again heaves it. Right button lays it down as a block.",
    ),
    (
        Tool::Fort,
        "Fort",
        "Left button marks out a round fort on level sand, then hold it to lay the blocks. You can walk in through the door.",
    ),
];
const KEYS: [(&str, &str); 18] = [
    ("W A S D", "Walk"),
    ("Shift", "Run"),
    ("Space", "Jump"),
    ("Q", "Crouch"),
    ("Right mouse, R", "Scoop, fill, lay down"),
    ("Left mouse, E", "Throw, cut, turn out, drip"),
    ("F", "Pack the handful"),
    ("N", "Set the handful down"),
    ("G", "Smooth the sand"),
    ("B", "Cut an arch in a wall"),
    (
        "1 to 7",
        "Hands, spade, bucket, drip, big ball, shovel, fort",
    ),
    ("Enter", "Let the tide in"),
    ("V", "Camera"),
    ("C", "Moisture and flow views"),
    ("I", "Frame times"),
    ("M", "Sound"),
    ("T, P", "Half speed, pause"),
    ("Tab, Esc", "Settings, menu"),
];
const INTRO: &str = "Hold the tide: you have two and a half minutes to build a castle, then the sea comes up and your flag has to stay standing. Sand that is damp holds, dry sand runs and soaked sand sags. Or take all the time you like and just build.";

/// Something asked for on a panel or a key.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Ask {
    Watch(usize),
    Begin(bool),
    Menu,
    Back,
    /// the game is over: walk among what is left of it
    Stay,
    Hold(Tool),
    Ready,
    Light(Hour),
    From(Camera),
    View(u32),
    Tide(f32),
    Waves(f32),
    /// None: whatever this machine draws in time
    Quality(Option<usize>),
    Sound,
    Pause,
    Half,
    Settings,
    Times,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Menu {
    Start,
    Paused,
    Over,
}
/// How fast things go, for whoever wants to know.
#[derive(Clone, Copy, Debug, Default)]
pub struct Times {
    pub typical: f32,
    pub worst: f32,
    pub sand: f32,
    pub picture: f32,
    pub card: f32,
    pub start: f32,
    pub size: (u32, u32),
}
#[derive(Clone, Debug, Default)]
pub struct Desk {
    pub menu: Option<Menu>,
    pub settings: bool,
    pub times: bool,
    pub slow: bool,
    pub paused: bool,
    pub sound: bool,
    pub auto: bool,
    pub look: usize,
    pub hint: (String, f32),
    pub tool: Option<Tool>,
}
impl Desk {
    pub fn say(&mut self, t: &str, secs: f32) {
        self.hint = (t.into(), secs);
    }
    /// A tool new to the hand explains itself. `dt`: seconds since the last call.
    pub fn update(&mut self, p: &mut Play, dt: f32) {
        let tool = (p.mode == Mode::Play).then_some(p.you.tool);
        if tool != self.tool {
            self.tool = tool;
            let t = TOOLS.iter().find(|t| Some(t.0) == tool);
            self.say(t.map_or("", |t| t.2), 9.0);
        }
        if let Some(t) = p.hint.take() {
            self.say(t, 7.0);
        }
        if self.menu.is_none() {
            self.hint.1 -= dt;
        }
    }
}

pub fn style(ctx: &Context) {
    let mut v = egui::Visuals::light();
    v.override_text_color = None;
    v.panel_fill = FOAM;
    let round = CornerRadius::same(15);
    let w = &mut v.widgets;
    for (s, fill, text) in [
        (&mut w.noninteractive, FOAM, INK),
        (&mut w.inactive, MID, INK),
        (&mut w.hovered, Color32::from_rgb(0xbf, 0xe0, 0xdd), INK),
        (&mut w.active, SEA, FOAM),
        (&mut w.open, SEA, FOAM),
    ] {
        (s.bg_fill, s.weak_bg_fill) = (fill, fill);
        s.fg_stroke = Stroke::new(1.0, text);
        s.bg_stroke = Stroke::NONE;
        s.corner_radius = round;
        s.expansion = 0.0;
    }
    v.selection.bg_fill = SEA;
    v.selection.stroke = Stroke::new(1.0, Color32::WHITE);
    v.slider_trailing_fill = true;
    ctx.set_visuals_of(egui::Theme::Light, v);
    ctx.set_theme(egui::Theme::Light);
    ctx.all_styles_mut(|s| {
        s.spacing.button_padding = vec2(13.0, 6.0);
        s.spacing.item_spacing = vec2(6.0, 6.0);
        s.spacing.slider_width = 250.0;
        s.interaction.selectable_labels = false;
        for (k, f) in &mut s.text_styles {
            f.size = match k {
                egui::TextStyle::Heading => 34.0,
                egui::TextStyle::Small => 13.0,
                _ => 15.5,
            };
        }
    });
}
fn card() -> Frame {
    Frame::new()
        .fill(FOAM)
        .corner_radius(CornerRadius::same(18))
        .inner_margin(Margin::symmetric(16, 12))
        .shadow(Shadow {
            offset: [0, 3],
            blur: 16,
            spread: 0,
            color: Color32::from_rgba_unmultiplied(6, 48, 58, 60),
        })
}
fn at<R>(
    ctx: &Context,
    id: &str,
    to: Align2,
    off: Vec2,
    f: impl FnOnce(&mut Ui) -> R,
) -> egui::InnerResponse<R> {
    egui::Area::new(Id::new(id))
        .anchor(to, off)
        .order(Order::Middle)
        .fade_in(false)
        .show(ctx, f)
}
fn pill(ui: &mut Ui, on: bool, t: &str) -> bool {
    ui.add(Button::selectable(on, t).frame_when_inactive(true))
        .clicked()
}
fn main_button(ui: &mut Ui, t: &str) -> bool {
    ui.add(Button::new(RichText::new(t).strong().color(INK)).fill(FLAG))
        .clicked()
}
/// White words over the picture, with a dark edge so that they read on sand and on foam.
fn words(ctx: &Context, id: &str, t: &str, up: f32, size: f32, faint: f32) {
    if t.is_empty() || faint <= 0.0 {
        return;
    }
    let area = ctx.content_rect();
    let p = ctx.layer_painter(egui::LayerId::new(Order::Background, Id::new(id)));
    let mut job = epaint::text::LayoutJob::simple(
        t.into(),
        FontId::proportional(size),
        Color32::PLACEHOLDER,
        (area.width() * 0.9).min(620.0),
    );
    job.halign = Align::Center;
    let g = p.layout_job(job);
    let o = pos2(area.center().x, area.bottom() - up - g.size().y);
    // the galley is laid out round its middle, and a colour left open is taken from here
    for (far, dark) in [(2.6, 0.10), (1.6, 0.30)] {
        for i in 0..12 {
            let (s, c) = (i as f32 / 12.0 * std::f32::consts::TAU).sin_cos();
            let d = vec2(c * far, s * far + 0.6);
            p.galley(o + d, g.clone(), INK.gamma_multiply(dark * faint));
        }
    }
    let white = Color32::WHITE.gamma_multiply(faint);
    p.galley(o + vec2(0.45, 0.0), g.clone(), white);
    p.galley(o, g, white);
}
/// Draw a level: `fill` of it, or a gradient with a mark where `fill` is.
fn bar(ui: &mut Ui, fill: f32, tint: Color32) {
    let (r, _) = ui.allocate_exact_size(vec2(ui.available_width(), 11.0), Sense::hover());
    let p = ui.painter();
    p.rect_filled(r, 5.5, MID);
    let w = (r.width() * fill.clamp(0.0, 1.0)).max(11.0);
    p.rect_filled(Rect::from_min_size(r.min, vec2(w, r.height())), 5.5, tint);
}
fn scale(ui: &mut Ui, stops: &[(f32, [u8; 3])], mark: Option<f32>) {
    let (r, _) = ui.allocate_exact_size(vec2(ui.available_width(), 11.0), Sense::hover());
    let mut m = epaint::Mesh::default();
    for (k, c) in stops {
        let x = r.left() + r.width() * k;
        let c = Color32::from_rgb(c[0], c[1], c[2]);
        m.colored_vertex(pos2(x, r.top()), c);
        m.colored_vertex(pos2(x, r.bottom()), c);
    }
    for i in 0..stops.len().saturating_sub(1) as u32 {
        let k = i * 2;
        m.add_triangle(k, k + 1, k + 2);
        m.add_triangle(k + 1, k + 3, k + 2);
    }
    let p = ui.painter();
    p.add(m);
    if let Some(x) = mark {
        let c = Pos2::new(r.left() + r.width() * x.clamp(0.0, 1.0), r.center().y);
        let b = Rect::from_center_size(c, vec2(6.0, 18.0));
        p.rect_filled(b.expand(2.0), 4.0, INK);
        p.rect_filled(b, 3.0, Color32::WHITE);
    }
}
fn clock(s: f32) -> String {
    let s = s.max(0.0) as u32;
    format!("{}:{:02}", s / 60, s % 60)
}
fn feel(w: f32) -> &'static str {
    let holds = foreplay_sand::field::cohesion(w) > 0.45;
    match () {
        _ if w < 0.04 => "dry, it will run",
        _ if holds && w > 0.8 => "wet, holds a shape",
        _ if holds => "damp, holds a shape",
        _ if w < 0.5 => "barely damp",
        _ => "soaked, good for dripping",
    }
}
/// What is in the hands, the spade or the bucket: how much, and how wet if it is sand.
fn held(p: &Play) -> Option<(String, Option<f32>)> {
    match p.you.tool {
        Tool::Spade if p.spade.kg > 0.05 => {
            Some((format!("{:.1} kg", p.spade.kg), Some(p.spade.wet)))
        }
        Tool::Spade => None,
        Tool::Bucket if p.bucket.water => Some(("Seawater".into(), None)),
        Tool::Bucket if p.bucket.kg > 0.1 => {
            let k = (p.bucket.kg / Bucket::full()).min(1.0) * 100.0;
            Some((format!("{k:.0}% full"), Some(p.bucket.wet)))
        }
        Tool::Bucket => None,
        Tool::Roller if p.rolling.r.on => Some((format!("{:.1} kg", p.rolling.r.kg), None)),
        Tool::Shovel if p.digger.s.kg > 0.05 => {
            Some((format!("{:.1} kg", p.digger.s.kg), Some(p.digger.wet)))
        }
        Tool::Shovel => None,
        Tool::Fort => p
            .fort
            .g
            .as_ref()
            .map(|g| (format!("{} of {} blocks", g.placed, g.blocks.len()), None)),
        _ if p.arms.has() => {
            let kg = p.arms.kg;
            let t = if kg < 1.0 {
                format!("{:.0} g", kg * 1e3)
            } else {
                format!("{kg:.1} kg")
            };
            Some((t, Some(p.arms.wet)))
        }
        _ => None,
    }
}

/// Lay everything out for this moment and gather what was asked for.
pub fn show(ctx: &Context, d: &Desk, p: &Play, act: usize, t: &Times) -> Vec<Ask> {
    let mut asks = vec![];
    let playing = p.mode == Mode::Play;
    if playing {
        hud(ctx, d, p, &mut asks);
    } else {
        film(ctx, p, act, &mut asks);
    }
    if d.menu.is_none() {
        at(ctx, "top", Align2::RIGHT_TOP, vec2(-14.0, 14.0), |ui| {
            ui.horizontal(|ui| {
                if !playing {
                    if pill(ui, d.paused, "Pause") {
                        asks.push(Ask::Pause);
                    }
                    if pill(ui, d.slow, "Half speed") {
                        asks.push(Ask::Half);
                    }
                }
                if pill(ui, d.settings, "Settings") {
                    asks.push(Ask::Settings);
                }
                if playing {
                    if ui.button("Menu").clicked() {
                        asks.push(Ask::Menu);
                    }
                } else if main_button(ui, "Play on the beach") {
                    asks.push(Ask::Menu);
                }
            });
        });
    }
    let below = if d.menu.is_none() { 64.0 } else { 14.0 };
    if d.settings && d.menu.is_none() {
        settings(ctx, d, p, below, &mut asks);
    } else if d.times {
        times(ctx, d, p, below, t);
    }
    if let Some(m) = d.menu {
        menu(ctx, m, p, &mut asks);
    }
    asks
}
fn film(ctx: &Context, p: &Play, act: usize, asks: &mut Vec<Ask>) {
    words(ctx, "note", &p.film.note, 82.0, 19.0, 1.0);
    at(ctx, "acts", Align2::CENTER_BOTTOM, vec2(0.0, -14.0), |ui| {
        card().inner_margin(Margin::same(6)).show(ui, |ui| {
            ui.horizontal(|ui| {
                ui.spacing_mut().item_spacing.x = 2.0;
                for (i, a) in ACTS.iter().enumerate() {
                    if ui.add(Button::selectable(i == act, a.name)).clicked() {
                        asks.push(Ask::Watch(i));
                    }
                }
            });
        });
    });
}
fn hud(ctx: &Context, d: &Desk, p: &Play, asks: &mut Vec<Ask>) {
    if d.menu.is_none() && p.camera == Camera::First {
        let c = ctx.content_rect().center();
        let l = ctx.layer_painter(egui::LayerId::new(Order::Background, Id::new("aim")));
        l.circle_filled(c, 6.0, INK.gamma_multiply(0.5));
        l.circle_filled(c, 4.0, Color32::WHITE);
    }
    if d.menu.is_none() {
        words(
            ctx,
            "hint",
            &d.hint.0,
            84.0,
            17.0,
            (d.hint.1 * 2.5).clamp(0.0, 1.0),
        );
    }
    at(
        ctx,
        "tools",
        Align2::CENTER_BOTTOM,
        vec2(0.0, -16.0),
        |ui| {
            card().inner_margin(Margin::same(6)).show(ui, |ui| {
                ui.horizontal(|ui| {
                    ui.spacing_mut().item_spacing.x = 2.0;
                    for (i, (tool, name, _)) in TOOLS.iter().enumerate() {
                        let on = p.you.tool == *tool;
                        if ui
                            .add(Button::selectable(on, format!("{}  {name}", i + 1)))
                            .clicked()
                        {
                            asks.push(Ask::Hold(*tool));
                        }
                    }
                });
            });
        },
    );
    at(
        ctx,
        "held",
        Align2::RIGHT_BOTTOM,
        vec2(-16.0, -16.0),
        |ui| {
            card().show(ui, |ui| {
                ui.set_width(196.0);
                let (much, wet, text) = match held(p) {
                    Some((k, Some(w))) => (k, Some(w), format!("Sand is {}", feel(w))),
                    Some((k, None)) => (k, None, "Pour it with the left button".into()),
                    None => {
                        let b = p.body.pos;
                        let w = p.st.s.wet_at(b.x, p.st.surf(b) - 0.06, b.z);
                        let f = feel(w).split(',').next().unwrap_or("");
                        ("Empty".into(), Some(w), format!("Sand below you is {f}"))
                    }
                };
                ui.label(RichText::new(much).size(26.0).strong().color(INK));
                ui.label(RichText::new(text).size(14.5).color(INK));
                if wet.is_some() {
                    const SAND: [(f32, [u8; 3]); 5] = [
                        (0.0, [0xec, 0xd0, 0x9a]),
                        (0.06, [0xec, 0xd0, 0x9a]),
                        (0.14, [0xb9, 0x8a, 0x55]),
                        (0.78, [0xb9, 0x8a, 0x55]),
                        (1.0, [0x5d, 0x4a, 0x3c]),
                    ];
                    scale(ui, &SAND, wet);
                }
            });
        },
    );
    let g = &p.game;
    if g.on() {
        at(ctx, "game", Align2::LEFT_TOP, vec2(16.0, 14.0), |ui| {
            card().show(ui, |ui| {
                ui.set_width(232.0);
                let build = g.phase == Phase::Build;
                ui.label(match g.phase {
                    Phase::Build => "The tide turns in",
                    Phase::Tide => "Flag standing",
                    _ if g.won => "You held the tide",
                    _ => "The flag is down",
                });
                let time = if build { g.build - g.t } else { g.held };
                ui.label(RichText::new(clock(time)).size(34.0).strong().color(INK));
                if build {
                    bar(ui, g.t / g.build, SEA);
                    ui.label("Build where the sand is damp");
                    if main_button(ui, "Let the tide in (Enter)") {
                        asks.push(Ask::Ready);
                    }
                } else {
                    bar(ui, g.level / 0.42, RED);
                    let best = if g.best > 0.0 {
                        format!(", best {}", clock(g.best))
                    } else {
                        String::new()
                    };
                    ui.label(format!("Sea up {:.0} cm{best}", g.level * 100.0));
                }
            });
        });
    }
    const WATER: [(f32, [u8; 3]); 3] = [
        (0.0, [0xf2, 0xbf, 0x59]),
        (0.5, [0x40, 0xa6, 0x8c]),
        (1.0, [0x0d, 0x26, 0xa6]),
    ];
    const FLOW: [(f32, [u8; 3]); 2] = [(0.0, [0x1a, 0x4d, 0xcc]), (1.0, [0xff, 0x59, 0x1a])];
    let key = match p.st.c.view {
        1 => Some(("Water in the sand", &WATER[..], "Dry", "Full")),
        2 => Some(("Speed of the water", &FLOW[..], "Still", "2 m/s")),
        _ => None,
    };
    if let Some((name, stops, a, b)) = key {
        at(ctx, "key", Align2::LEFT_BOTTOM, vec2(16.0, -16.0), |ui| {
            card().show(ui, |ui| {
                ui.set_width(200.0);
                ui.label(name);
                scale(ui, stops, None);
                ui.horizontal(|ui| {
                    ui.label(RichText::new(a).size(14.0).color(DIM));
                    ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                        ui.label(RichText::new(b).size(14.0).color(DIM));
                    });
                });
            });
        });
    }
}
fn settings(ctx: &Context, d: &Desk, p: &Play, below: f32, asks: &mut Vec<Ask>) {
    at(ctx, "set", Align2::RIGHT_TOP, vec2(-14.0, below), |ui| {
        card().show(ui, |ui| {
            ui.set_width(300.0);
            let game = p.game.on();
            let cm = (p.tide * 100.0).round();
            let mut tide = cm;
            ui.label(match cm {
                0.0 => "Tide at mean level".into(),
                c => format!(
                    "Tide {:.0} cm {}",
                    c.abs(),
                    if c > 0.0 { "higher" } else { "lower" }
                ),
            });
            let s = Slider::new(&mut tide, -30.0..=35.0).show_value(false);
            if ui.add_enabled(!game, s).changed() {
                asks.push(Ask::Tide(tide / 100.0));
            }
            let mut surf = p.surf;
            ui.label(match surf {
                ..0.5 => "Waves small",
                ..0.9 => "Waves gentle",
                ..1.25 => "Waves as filmed",
                _ => "Waves big",
            });
            let s = Slider::new(&mut surf, 0.2..=1.4).show_value(false);
            if ui.add_enabled(!game, s).changed() {
                asks.push(Ask::Waves(surf));
            }
            let mut row = |ui: &mut Ui, name: &str, all: &[(&str, bool, Ask)]| {
                ui.add_space(4.0);
                ui.label(name);
                ui.horizontal_wrapped(|ui| {
                    for (t, on, a) in all {
                        if pill(ui, *on, t) {
                            asks.push(*a);
                        }
                    }
                });
            };
            let l = |t, h| (t, p.st.c.hour == h, Ask::Light(h));
            row(
                ui,
                "Light",
                &[
                    l("Late sun", Hour::Golden),
                    l("Noon", Hour::Noon),
                    l("Dusk", Hour::Dusk),
                ],
            );
            if p.mode == Mode::Play {
                let c = |t, h| (t, p.camera == h, Ask::From(h));
                row(
                    ui,
                    "Camera",
                    &[
                        c("First person", Camera::First),
                        c("Third person", Camera::Third),
                        c("Orbit", Camera::Orbit),
                        c("Cinematic", Camera::Film),
                    ],
                );
            }
            let v = |t, n| (t, p.st.c.view == n, Ask::View(n));
            row(
                ui,
                "See inside the sand",
                &[v("Beach", 0), v("Moisture", 1), v("Flow", 2)],
            );
            let now = Look::ALL[d.look].name;
            let mut q = vec![("Automatic", d.auto, Ask::Quality(None))];
            q.extend(
                Look::ALL
                    .iter()
                    .enumerate()
                    .map(|(i, l)| (l.name, !d.auto && d.look == i, Ask::Quality(Some(i)))),
            );
            let title = if d.auto {
                format!("Picture quality, now {}", now.to_lowercase())
            } else {
                "Picture quality".into()
            };
            row(ui, &title, &q);
            row(
                ui,
                "Extras",
                &[
                    ("Frame times", d.times, Ask::Times),
                    ("Sound", d.sound, Ask::Sound),
                    ("Half speed", d.slow, Ask::Half),
                ],
            );
        });
    });
}
fn times(ctx: &Context, d: &Desk, p: &Play, below: f32, t: &Times) {
    at(ctx, "times", Align2::RIGHT_TOP, vec2(-14.0, below), |ui| {
        card().show(ui, |ui| {
            ui.set_width(270.0);
            ui.spacing_mut().item_spacing.y = 3.0;
            let ms = |x: f32| format!("{x:.1} ms");
            let rate = if t.typical > 0.0 {
                format!("{:.0}", 1e3 / t.typical)
            } else {
                "counting".into()
            };
            let loose = p.st.s.mp.len() / 8 + p.st.s.d.g.len();
            for (name, v) in [
                ("Frames a second", rate),
                ("Typical frame", ms(t.typical)),
                ("Slowest in 5 seconds", ms(t.worst)),
                ("Sand, sea and hands", ms(t.sand)),
                ("Sending the picture", ms(t.picture)),
                ("Graphics card", ms(t.card)),
                ("Timed at the start", ms(t.start)),
                (
                    "Picture",
                    format!(
                        "{} x {}, {}",
                        t.size.0,
                        t.size.1,
                        Look::ALL[d.look].name.to_lowercase()
                    ),
                ),
                ("Loose sand", format!("{loose} pieces")),
            ] {
                ui.horizontal(|ui| {
                    ui.label(RichText::new(name).size(14.0).color(DIM));
                    ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                        ui.label(RichText::new(v).size(14.0).color(INK));
                    });
                });
            }
        });
    });
}
/// The choices a menu offers, the likeliest first.
pub fn choices(m: Menu) -> &'static [(&'static str, Ask)] {
    const GAME: (&str, Ask) = ("Hold the tide", Ask::Begin(true));
    const FREE: (&str, Ask) = ("Build freely", Ask::Begin(false));
    const FILM: (&str, Ask) = ("Watch the scenes", Ask::Watch(0));
    match m {
        Menu::Start => &[GAME, FREE, FILM],
        Menu::Paused => &[("Back to the beach", Ask::Back), GAME, FREE, FILM],
        Menu::Over => &[GAME, FREE, FILM, ("Look at what is left", Ask::Stay)],
    }
}
fn menu(ctx: &Context, m: Menu, p: &Play, asks: &mut Vec<Ask>) {
    let all = ctx.content_rect();
    let l = ctx.layer_painter(egui::LayerId::new(Order::Middle, Id::new("shade")));
    l.rect_filled(all, 0.0, INK.gamma_multiply(0.45));
    let g = &p.game;
    let (title, text) = match m {
        Menu::Start => ("Play on the beach", INTRO.into()),
        Menu::Paused => ("Paused", "The beach waits, waves and all.".into()),
        Menu::Over if g.won => (
            "You held the tide",
            "Three minutes, the sea at its highest, and the flag is still up. There is nothing left for the water to try.".into(),
        ),
        Menu::Over => (
            "The tide won",
            format!(
                "Your flag stood for {}. Your best so far is {}. Damp sand, thick walls and a spot further up the beach all buy time.",
                clock(g.held),
                clock(g.best)
            ),
        ),
    };
    egui::Area::new(Id::new("menu"))
        .anchor(Align2::CENTER_CENTER, Vec2::ZERO)
        .order(Order::Foreground)
        .fade_in(false)
        .show(ctx, |ui| {
            card()
                .inner_margin(Margin::symmetric(28, 24))
                .show(ui, |ui| {
                    ui.set_width((all.width() - 90.0).clamp(300.0, 640.0));
                    ui.label(RichText::new(title).size(36.0).strong().color(INK));
                    ui.add_space(4.0);
                    ui.label(RichText::new(text).size(16.0).color(INK));
                    ui.add_space(8.0);
                    ui.horizontal_wrapped(|ui| {
                        for (i, (t, a)) in choices(m).iter().enumerate() {
                            let hit = if i == 0 {
                                main_button(ui, t)
                            } else {
                                ui.button(*t).clicked()
                            };
                            if hit {
                                asks.push(*a);
                            }
                        }
                    });
                    ui.add_space(8.0);
                    ui.columns(2, |c| {
                        for (i, (k, t)) in KEYS.iter().enumerate() {
                            c[i / KEYS.len().div_ceil(2)].horizontal(|ui| {
                                ui.spacing_mut().interact_size.y = 18.0;
                                ui.allocate_ui_with_layout(
                                    vec2(112.0, 18.0),
                                    Layout::left_to_right(Align::Center),
                                    |ui| {
                                        ui.set_min_width(112.0);
                                        ui.label(RichText::new(*k).size(14.0).color(RED));
                                    },
                                );
                                ui.label(RichText::new(*t).size(14.0).color(INK));
                            });
                        }
                    });
                });
        });
}
/// A plain page of words, for while the beach is being made.
pub fn wait(ctx: &Context) {
    let r = ctx.content_rect();
    let p = ctx.layer_painter(egui::LayerId::background());
    p.rect_filled(r, 0.0, Color32::from_rgb(0xf6, 0xb7, 0x7a));
    let o = r.min + vec2(r.width() * 0.07, r.height() * 0.11);
    let line = |y: f32, size, t: &str| {
        p.text(
            o + vec2(0.0, y),
            Align2::LEFT_TOP,
            t,
            FontId::proportional(size),
            INK,
        );
    };
    line(0.0, 56.0, "Shoreline");
    line(
        78.0,
        18.0,
        "Wetting the sand and letting the waves find their rhythm",
    );
}

/// Puts the panels on top of a finished picture.
pub struct Painter {
    pub ctx: Context,
    r: egui_wgpu::Renderer,
}
impl Painter {
    pub fn new(dev: &wgpu::Device, format: wgpu::TextureFormat) -> Painter {
        let ctx = Context::default();
        style(&ctx);
        Painter {
            ctx,
            r: egui_wgpu::Renderer::new(dev, format, Default::default()),
        }
    }
    /// `points`: pixels to a point. `clear`: there is no picture below.
    #[allow(clippy::too_many_arguments)]
    pub fn paint(
        &mut self,
        dev: &wgpu::Device,
        queue: &wgpu::Queue,
        view: &wgpu::TextureView,
        size: (u32, u32),
        points: f32,
        mut input: egui::RawInput,
        clear: bool,
        mut f: impl FnMut(&Context),
    ) {
        let s = vec2(size.0 as f32, size.1 as f32) / points;
        input.screen_rect = Some(Rect::from_min_size(Pos2::ZERO, s));
        input
            .viewports
            .entry(input.viewport_id)
            .or_default()
            .native_pixels_per_point = Some(points);
        let out = self.ctx.run_ui(input, |ui| f(ui.ctx()));
        for (id, d) in out
            .textures_delta
            .set
            .iter()
            .flat_map(|(id, all)| all.iter().map(move |d| (id, d)))
        {
            self.r.update_texture(dev, queue, *id, d);
        }
        let jobs = self.ctx.tessellate(out.shapes, out.pixels_per_point);
        let screen = egui_wgpu::ScreenDescriptor {
            size_in_pixels: [size.0, size.1],
            pixels_per_point: out.pixels_per_point,
        };
        let mut enc = dev.create_command_encoder(&Default::default());
        let mut more = self.r.update_buffers(dev, queue, &mut enc, &jobs, &screen);
        let mut pass = enc
            .begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("panels"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: if clear {
                            wgpu::LoadOp::Clear(wgpu::Color::BLACK)
                        } else {
                            wgpu::LoadOp::Load
                        },
                        store: wgpu::StoreOp::Store,
                    },
                })],
                ..Default::default()
            })
            .forget_lifetime();
        self.r.render(&mut pass, &jobs, &screen);
        drop(pass);
        more.push(enc.finish());
        queue.submit(more);
        for id in &out.textures_delta.free {
            self.r.free_texture(id);
        }
    }
}
