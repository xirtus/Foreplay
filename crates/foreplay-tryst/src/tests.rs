// SPDX-License-Identifier: MPL-2.0
use super::*;

fn frame(view: View) -> Frame {
    Frame {
        view,
        time: 12.5,
        dt: 1.0 / 60.0,
        sun: Sun { dir: Vec3::new(0.4, 0.8, 0.3).normalize(), color: Vec3::new(1.5, 1.4, 1.25) },
        sky: Sky { color: Vec3::new(0.3, 0.36, 0.45), ground: Vec3::new(0.12, 0.1, 0.08) },
        wind: Wind { velocity: [3.0, -1.0], gusts: 0.5, time: 12.5, drift: [4.0, 2.0] },
        weather: Weather { rain_mm_h: 2.0, wetness: 0.4, snow_cover: 0.0 },
    }
}

const EYE: Vec3 = Vec3::new(3.0, 2.0, 8.0);
const TARGET: Vec3 = Vec3::new(0.0, 1.0, 0.0);

#[test]
fn reversed_depth_puts_near_things_higher() {
    let v = View::look_at(EYE, TARGET, 0.9, 1280, 720, 0.25);
    let dir = (TARGET - EYE).normalize();
    let near = clip(&v, EYE + dir * 2.0);
    let far = clip(&v, EYE + dir * 200.0);
    assert!(near.z / near.w > far.z / far.w);
    assert_eq!(v.nearer(), Nearer::Greater);
    assert_eq!(frame(v).iguazu_depth(), iguazu::DepthOrder::Reversed);
}

#[test]
fn linear_depth_inverts_both_projections() {
    let dir = (TARGET - EYE).normalize();
    for v in [View::look_at(EYE, TARGET, 0.9, 1280, 720, 0.25), View::look_at_normal(EYE, TARGET, 0.9, 1280, 720, 0.25, 500.0)] {
        for dist in [0.5f32, 3.0, 40.0, 300.0] {
            let c = clip(&v, EYE + dir * dist);
            let got = v.linear_depth(c.z / c.w);
            assert!((got - dist).abs() < dist * 1e-3, "{dist} -> {got}");
        }
    }
    // Reversed-infinite sky (d = 0.0) must stay finite and large instead of +inf.
    let rev = View::look_at(EYE, TARGET, 0.9, 1280, 720, 0.25);
    let sky = rev.linear_depth(0.0);
    assert!(sky.is_finite() && sky > 1e5, "reversed-inf sky depth: {sky}");
}

#[test]
fn tessera_camera_matches_tesseras_own_look_at() {
    // same numbers through Tryst and through Tessera's helper, normal depth
    let v = View::look_at_normal(EYE, TARGET, 0.9, 1280, 720, 0.25, 500.0);
    let ours = frame(v).scatter_camera();
    let theirs = tessera_scatter::camera::look_at(EYE.to_array(), TARGET.to_array(), 0.9, 1280, 720, 0.25, 500.0);
    for c in 0..4 {
        for r in 0..4 {
            assert!((ours.view_proj[c][r] - theirs.view_proj[c][r]).abs() < 1e-4, "[{c}][{r}]");
        }
    }
    assert!((ours.proj_scale - theirs.proj_scale).abs() < 1e-3);
    assert_eq!(ours.position, theirs.position);
}

#[test]
fn iguazu_camera_matches_iguazus_own_look_at() {
    let v = View::look_at_normal(EYE, TARGET, 0.9, 1280, 720, 0.25, 500.0);
    let ours = frame(v).iguazu_camera();
    let theirs = iguazu::Camera::look_at(EYE.to_array(), TARGET.to_array(), 0.9, 1280.0 / 720.0, 0.25, 500.0);
    for c in 0..4 {
        for r in 0..4 {
            assert!((ours.view_proj[c][r] - theirs.view_proj[c][r]).abs() < 1e-4, "[{c}][{r}]");
        }
    }
    for i in 0..3 {
        assert!((ours.right[i] - theirs.right[i]).abs() < 1e-5);
        assert!((ours.up[i] - theirs.up[i]).abs() < 1e-5);
    }
}

#[test]
fn every_system_gets_the_same_sun() {
    let f = frame(View::look_at(EYE, TARGET, 0.9, 1280, 720, 0.25));
    let t = f.scatter_light(0.3);
    let i = f.iguazu_draw(iguazu::DrawSettings { opacity: 0.4, ..Default::default() });
    let u = f.uniform();
    assert_eq!(t.sun_dir, i.sun_dir);
    assert_eq!(t.sun_color, i.sun_color);
    assert_eq!(t.sky_color, i.sky_color);
    assert_eq!(&u.sun_dir[..3], &t.sun_dir[..]);
    assert!((i.opacity - 0.4).abs() < 1e-6, "the look's own settings stay");
    assert_eq!(u.time[2], 1.0);
    assert_eq!(u.wind[..2], f.wind.velocity);
}

#[test]
fn motion_comes_from_the_previous_view() {
    let a = View::look_at(EYE, TARGET, 0.9, 1280, 720, 0.25);
    let b = View::look_at(EYE + Vec3::X, TARGET + Vec3::X, 0.9, 1280, 720, 0.25).after(&a);
    assert_eq!(b.prev_view_proj, a.view_proj);
    assert_ne!(b.view_proj, a.view_proj);
}

#[test]
fn uniform_is_352_bytes_and_wgsl_parses() {
    assert_eq!(std::mem::size_of::<FrameUniform>(), 352);
    let src = format!("{FRAME_WGSL}\n@group(0) @binding(0) var<uniform> tryst: TrystFrame;\n@fragment fn f() -> @location(0) vec4f {{ return vec4f(tryst_ambient(tryst, vec3f(0.0, 1.0, 0.0)), select(0.0, 1.0, tryst_nearer(tryst, 0.5, 0.4))); }}");
    let module = naga::front::wgsl::parse_str(&src).expect("frame.wgsl parses");
    let st = module.types.iter().find(|(_, t)| t.name.as_deref() == Some("TrystFrame")).expect("TrystFrame");
    if let naga::TypeInner::Struct { span, .. } = st.1.inner {
        assert_eq!(span, 352);
    }
}

fn lip(pos: Vec3) -> crate::falls::Lip {
    crate::falls::Lip { pos, vel: Vec3::new(0.0, 0.0, 2.0), outward: Vec3::Z, width: 2.0, flux: 1.0, fall: 1.43, white: 0.0, into_water: true }
}

#[test]
fn falls_shader_is_valid() {
    let module = naga::front::wgsl::parse_str(&format!("{FRAME_WGSL}\n{}", crate::falls::FALLS_WGSL)).expect("falls.wgsl parses");
    naga::valid::Validator::new(naga::valid::ValidationFlags::all(), naga::valid::Capabilities::all()).validate(&module).expect("falls.wgsl is valid");
}

#[test]
fn water_falls_ten_metres_in_free_fall() {
    // a 10 m drop lands at 14 m/s
    let l = lip(Vec3::ZERO);
    let (a, b) = (l.at(1.427, 9.81), l.at(1.428, 9.81));
    assert!((a.y + 10.0).abs() < 0.05, "{a}");
    assert!((((a.y - b.y) / 0.001) - 14.0).abs() < 0.2, "{}", (a.y - b.y) / 0.001);
}

#[test]
fn sheets_blend_far_to_near() {
    let lips = [lip(Vec3::new(0.0, 10.0, 0.0)), lip(Vec3::new(0.0, 30.0, -20.0)), lip(Vec3::new(0.0, 20.0, -10.0))];
    let z: Vec<f32> = crate::falls::FallsRenderer::far_to_near(&lips, Vec3::new(0.0, 2.0, 40.0), 9.81).iter().map(|l| l.pos.z).collect();
    assert_eq!(z, [-20.0, -10.0, 0.0]);
}

#[test]
fn bigger_falls_throw_more_drops() {
    let big = lip(Vec3::ZERO);
    let small = crate::falls::Lip { width: big.width * 0.25, ..lip(Vec3::X * 50.0) };
    let from = crate::falls::drop_sources(&[big, small]);
    let small_share = from.iter().filter(|l| l[0] == 50.0).count() as f32 / from.len() as f32;
    assert!((small_share - 0.2).abs() < 0.01, "{small_share}");
    // no lips: one still entry, so the buffer is never empty
    assert_eq!(crate::falls::drop_sources(&[]).len(), 1);
}
