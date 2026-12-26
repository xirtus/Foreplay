//! Three times of day, and the settings from the lightest to the best looking picture.
use bevy_math::Vec3;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Hour {
    #[default]
    Golden,
    Noon,
    Dusk,
}
#[derive(Clone, Copy, Debug)]
pub struct Light {
    /// towards the sun
    pub sun: Vec3,
    pub sun_c: Vec3,
    pub sky: Vec3,
    pub mid: Vec3,
    pub horizon: Vec3,
    pub bounce: Vec3,
    pub fog: Vec3,
    pub fog_density: f32,
    pub exposure: f32,
    pub cloud: f32,
}
impl Hour {
    pub fn light(self) -> Light {
        let l = |az: f32, el: f32, c: [[f32; 3]; 6], fog_density, exposure, cloud| {
            let (a, e) = (az.to_radians(), el.to_radians());
            let [sun_c, sky, mid, horizon, bounce, fog] = c.map(Vec3::from);
            Light {
                sun: Vec3::new(e.cos() * a.sin(), e.sin(), e.cos() * a.cos()),
                sun_c,
                sky,
                mid,
                horizon,
                bounce,
                fog,
                fog_density,
                exposure,
                cloud,
            }
        };
        match self {
            Hour::Golden => l(
                212.0,
                17.0,
                [
                    [8.6, 6.4, 4.1],
                    [0.085, 0.235, 0.62],
                    [0.40, 0.56, 0.84],
                    [1.75, 1.10, 0.60],
                    [0.33, 0.27, 0.21],
                    [1.25, 0.86, 0.56],
                ],
                0.0021,
                0.92,
                0.55,
            ),
            Hour::Noon => l(
                150.0,
                50.0,
                [
                    [6.8, 6.3, 5.5],
                    [0.055, 0.20, 0.66],
                    [0.24, 0.50, 0.98],
                    [0.72, 0.92, 1.10],
                    [0.40, 0.34, 0.26],
                    [0.70, 0.86, 1.0],
                ],
                0.0016,
                0.74,
                0.50,
            ),
            Hour::Dusk => l(
                200.0,
                5.0,
                [
                    [4.1, 2.25, 1.35],
                    [0.045, 0.090, 0.29],
                    [0.20, 0.22, 0.44],
                    [1.15, 0.52, 0.32],
                    [0.16, 0.125, 0.13],
                    [0.80, 0.42, 0.34],
                ],
                0.0030,
                1.45,
                0.72,
            ),
        }
    }
}

/// How finely things are drawn. Nothing here changes a form, only how well it is resolved.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Look {
    pub name: &'static str,
    /// pixels drawn for one point of the window
    pub scale: f32,
    pub samples: u32,
    pub shadow: u32,
    pub taps: u32,
    /// steps of the mirror march in wet sand; 0 mirrors the sky alone
    pub mirror: u32,
    pub contact: bool,
    /// half width of a ground ring in cells
    pub grid: u32,
    pub spray: bool,
    /// the wide shadow map is renewed every so many frames
    pub far: u64,
    pub blur: bool,
    /// most small grains of flying and flowing sand at once
    pub grains: u32,
}
impl Look {
    /// The browser version's five settings, and one that fills a high resolution display.
    pub const ALL: [Look; 6] = [
        Look::set(
            "Fastest", 0.55, 1, 1024, 3, 0, false, 48, false, 2, false, 60_000,
        ),
        Look::set(
            "Light", 0.7, 1, 1024, 4, 8, false, 64, true, 2, false, 120_000,
        ),
        Look::set(
            "Balanced", 0.85, 1, 2048, 5, 12, true, 80, true, 1, true, 250_000,
        ),
        Look::set(
            "Sharp", 1.0, 4, 2048, 6, 16, true, 96, true, 1, true, 500_000,
        ),
        Look::set(
            "Best", 1.4, 4, 2048, 8, 24, true, 128, true, 1, true, 1_000_000,
        ),
        Look::set(
            "Finest", 2.0, 4, 2048, 8, 28, true, 160, true, 1, true, 2_000_000,
        ),
    ];
    const fn set(
        name: &'static str,
        scale: f32,
        samples: u32,
        shadow: u32,
        taps: u32,
        mirror: u32,
        contact: bool,
        grid: u32,
        spray: bool,
        far: u64,
        blur: bool,
        grains: u32,
    ) -> Look {
        Look {
            name,
            scale,
            samples,
            shadow,
            taps,
            mirror,
            contact,
            grid,
            spray,
            far,
            blur,
            grains,
        }
    }
}
