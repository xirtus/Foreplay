//! Three times of day.
use bevy_math::Vec3;

#[derive(Clone, Copy, Debug)]
pub struct Light {
    /// towards the sun
    pub sun: Vec3,
    pub sun_c: Vec3,
    pub sky: Vec3,
    pub horizon: Vec3,
    pub bounce: Vec3,
    pub fog: Vec3,
    pub fog_density: f32,
    pub exposure: f32,
    /// how strongly the lamps burn against the daylight
    pub lamp: f32,
}
impl Light {
    fn new(
        az: f32,
        el: f32,
        c: [[f32; 3]; 5],
        fog_density: f32,
        exposure: f32,
        lamp: f32,
    ) -> Light {
        let (a, e) = (az.to_radians(), el.to_radians());
        let [sun_c, sky, horizon, bounce, fog] = c.map(Vec3::from);
        Light {
            sun: Vec3::new(e.cos() * a.sin(), e.sin(), e.cos() * a.cos()),
            sun_c,
            sky,
            horizon,
            bounce,
            fog,
            fog_density,
            exposure,
            lamp,
        }
    }
    pub fn golden() -> Light {
        Light::new(
            -62.0,
            23.0,
            [
                [7.6, 5.3, 3.1],
                [0.12, 0.29, 0.76],
                [0.66, 0.60, 0.64],
                [0.36, 0.39, 0.50],
                [0.70, 0.66, 0.74],
            ],
            0.0034,
            1.22,
            1.0,
        )
    }
    pub fn noon() -> Light {
        Light::new(
            -38.0,
            36.0,
            [
                [6.4, 5.8, 5.0],
                [0.10, 0.28, 0.86],
                [0.46, 0.68, 1.0],
                [0.42, 0.47, 0.55],
                [0.62, 0.76, 0.95],
            ],
            0.0024,
            0.80,
            0.25,
        )
    }
    pub fn blue() -> Light {
        Light::new(
            118.0,
            9.0,
            [
                [0.40, 0.52, 0.95],
                [0.075, 0.13, 0.33],
                [0.20, 0.25, 0.44],
                [0.10, 0.13, 0.22],
                [0.16, 0.21, 0.36],
            ],
            0.006,
            2.1,
            2.6,
        )
    }
}
