// SPDX-License-Identifier: MPL-2.0
//! Scalar maths kernels of [`crate::wrangle_vm`], defined once for every backend.
//!
//! Each function exists as a CPU kernel, a derivative and a WGSL function built from the same
//! steps. The transcendental ones (`exp`, `log`, `pow`, `atan`, `asin`, `acos`) use the classic
//! single-precision minimax polynomials (Moshier, *Methods and Programs for Mathematical
//! Functions*, 1989) in place of the shader built-ins, whose allowed error differs per driver.
//! `rand` is an integer hash (PCG, O'Neill 2014; Jarzynski and Olano, JCGT 9(3), 2020), so its
//! bits are the same on CPU and GPU.
//!
//! No kernel returns NaN for finite input: domains are clamped (`asin(2)` is `asin(1)`,
//! `log(0)` is the log of the smallest normal float, a negative base with a fractional exponent
//! gives 0) and division by zero gives 0.
//!
//! Licensed under `MPL-2.0`.

use serde::{Deserialize, Serialize};

/// One-argument kernels.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum Fn1 {
    Floor,
    Ceil,
    /// Nearest integer, ties to even (the shader rule).
    Round,
    Trunc,
    Sign,
    Exp,
    Log,
    Tan,
    Asin,
    Acos,
    Atan,
}

/// Two-argument kernels.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum Fn2 {
    Pow,
    Atan2,
    /// Remainder with the sign of the dividend (`%`); 0 when the divisor is 0.
    Rem,
}

const LN2_HI: f32 = 0.693_359_375;
const LN2_LO: f32 = -2.121_944_4e-4;
const PI: f32 = std::f32::consts::PI;
const HALF_PI: f32 = std::f32::consts::FRAC_PI_2;
const QUARTER_PI: f32 = std::f32::consts::FRAC_PI_4;

/// `x / y`, 0 when `|y| <= 1e-12`.
#[inline]
pub fn safe_div(x: f32, y: f32) -> f32 {
    if y.abs() > 1e-12 { x / y } else { 0.0 }
}

/// `min(max(x, lo), hi)`; unlike `f32::clamp` it accepts `lo > hi` and NaN.
#[inline]
pub fn clamp(x: f32, lo: f32, hi: f32) -> f32 {
    x.max(lo).min(hi)
}

#[inline]
fn exp(x: f32) -> f32 {
    let x = clamp(x, -87.0, 88.0);
    let n = (x * std::f32::consts::LOG2_E + 0.5).floor();
    let r = x - n * LN2_HI - n * LN2_LO;
    let mut p = 1.987_569_1e-4;
    for c in [
        1.398_199_9e-3,
        8.333_452e-3,
        4.166_579_6e-2,
        1.666_666_5e-1,
        5.0e-1,
        1.0,
        1.0,
    ] {
        p = p * r + c;
    }
    p * f32::from_bits(((n as i32 + 127) << 23) as u32)
}

#[inline]
fn log(x: f32) -> f32 {
    let bits = x.max(f32::MIN_POSITIVE).to_bits();
    let mut e = ((bits >> 23) as i32 - 126) as f32;
    let mut m = f32::from_bits((bits & 0x007F_FFFF) | 0x3F00_0000);
    if m < std::f32::consts::FRAC_1_SQRT_2 {
        e -= 1.0;
        m += m;
    }
    m -= 1.0;
    let z = m * m;
    let mut p = 7.037_683_6e-2;
    for c in [
        -1.151_461e-1,
        1.167_699_9e-1,
        -1.242_014_1e-1,
        1.424_932_3e-1,
        -1.666_805_7e-1,
        2.000_071_5e-1,
        -2.499_999_4e-1,
        3.333_333e-1,
    ] {
        p = p * m + c;
    }
    let y = p * m * z + e * LN2_LO - 0.5 * z;
    m + y + e * LN2_HI
}

#[inline]
fn atan(v: f32) -> f32 {
    let x = v.abs();
    let (base, t) = if x > 2.414_213_6 {
        (HALF_PI, -1.0 / x)
    } else if x > 0.414_213_57 {
        (QUARTER_PI, (x - 1.0) / (x + 1.0))
    } else {
        (0.0, x)
    };
    let z = t * t;
    let p = ((8.053_744_6e-2 * z - 1.387_768_6e-1) * z + 1.997_771_1e-1) * z - 3.333_294_9e-1;
    let y = base + (p * z * t + t);
    if v < 0.0 { -y } else { y }
}

#[inline]
fn asin(v: f32) -> f32 {
    let a = v.abs().min(1.0);
    let big = a > 0.5;
    let (z, x) = if big {
        let z = 0.5 * (1.0 - a);
        (z, z.sqrt())
    } else {
        (a * a, a)
    };
    let p = (((4.216_32e-2 * z + 2.418_131_1e-2) * z + 4.547_002_6e-2) * z + 7.495_300_3e-2) * z
        + 1.666_675_2e-1;
    let y = p * z * x + x;
    let y = if big { HALF_PI - (y + y) } else { y };
    if v < 0.0 { -y } else { y }
}

#[inline]
fn pow(a: f32, b: f32) -> f32 {
    if b == 0.0 {
        return 1.0;
    }
    if a == 0.0 {
        return 0.0;
    }
    let whole = b == b.trunc();
    if whole && b.abs() <= 16.0 {
        let mut n = b.abs() as i32;
        let (mut r, mut s) = (1.0f32, a);
        while n > 0 {
            if n & 1 == 1 {
                r *= s;
            }
            s *= s;
            n >>= 1;
        }
        return clamp(if b < 0.0 { safe_div(1.0, r) } else { r }, -3.4e38, 3.4e38);
    }
    if a < 0.0 && !whole {
        return 0.0;
    }
    let m = exp(b * log(a.abs()));
    let half = b * 0.5;
    if a < 0.0 && half != half.trunc() {
        -m
    } else {
        m
    }
}

#[inline]
fn atan2(y: f32, x: f32) -> f32 {
    if x == 0.0 {
        return if y > 0.0 {
            HALF_PI
        } else if y < 0.0 {
            -HALF_PI
        } else {
            0.0
        };
    }
    let a = atan(y / x);
    if x > 0.0 {
        a
    } else if y < 0.0 {
        a - PI
    } else {
        a + PI
    }
}

impl Fn1 {
    #[inline]
    pub fn eval(self, x: f32) -> f32 {
        match self {
            Self::Floor => x.floor(),
            Self::Ceil => x.ceil(),
            Self::Round => x.round_ties_even(),
            Self::Trunc => x.trunc(),
            Self::Sign => {
                if x > 0.0 {
                    1.0
                } else if x < 0.0 {
                    -1.0
                } else {
                    0.0
                }
            }
            Self::Exp => exp(x),
            Self::Log => log(x),
            Self::Tan => safe_div(x.sin(), x.cos()),
            Self::Asin => asin(x),
            Self::Acos => HALF_PI - asin(x),
            Self::Atan => atan(x),
        }
    }

    /// `d f / d x` at `x` (`y` is `f(x)`).
    pub fn derivative(self, x: f32, y: f32) -> f32 {
        match self {
            Self::Floor | Self::Ceil | Self::Round | Self::Trunc | Self::Sign => 0.0,
            Self::Exp => y,
            Self::Log => safe_div(1.0, x),
            Self::Tan => 1.0 + y * y,
            Self::Asin => safe_div(1.0, (1.0 - x * x).max(0.0).sqrt()),
            Self::Acos => -safe_div(1.0, (1.0 - x * x).max(0.0).sqrt()),
            Self::Atan => 1.0 / (1.0 + x * x),
        }
    }

    pub fn wgsl(self, x: &str) -> String {
        let f = match self {
            Self::Floor => "floor",
            Self::Ceil => "ceil",
            Self::Round => "round",
            Self::Trunc => "trunc",
            Self::Sign => "sign",
            Self::Exp => "w_exp",
            Self::Log => "w_log",
            Self::Tan => return format!("w_div(sin({x}), cos({x}))"),
            Self::Asin => "w_asin",
            Self::Acos => return format!("(1.5707964 - w_asin({x}))"),
            Self::Atan => "w_atan",
        };
        format!("{f}({x})")
    }
}

/// Exact IEEE-754 truncated remainder `a - b * trunc(a / b)` (returning `0.0` when `|b| <= 1e-12`
/// or either operand is non-finite), computed in pure `f32` so CPU and WGSL agree bit-for-bit.
///
/// Uses single-rounding `fma` with a one-step correction when `exp(a) - exp(b) <= 22` (where
/// `trunc(x / y)` is within `±1` of the exact integer quotient and the residual fits in 24 bits),
/// and exact exponent-aligned binary subtraction for larger ratios so `1e8 % 0.1` never loses
/// integer quotient bits.
#[inline]
fn rem(a: f32, b: f32) -> f32 {
    let x0 = a.abs();
    let y = b.abs();
    if !a.is_finite() || !b.is_finite() || !(y > 1e-12) {
        return 0.0;
    }
    if x0 == 0.0 {
        return 0.0;
    }
    if x0 < y {
        return a;
    }
    let xb = x0.to_bits();
    let yb = y.to_bits();
    let ex = (xb >> 23) & 0xFF;
    let ey = (yb >> 23) & 0xFF;
    let mut x = x0;
    if ex - ey <= 22 {
        let q = (x / y).trunc();
        x = (-y).mul_add(q, x);
        if x < 0.0 {
            x += y;
        } else if x >= y {
            x -= y;
        }
    } else {
        let y_mant = yb & 0x007F_FFFF;
        for _ in 0..168 {
            if x < y {
                break;
            }
            let cx = (x.to_bits() >> 23) & 0xFF;
            let mut s = f32::from_bits((cx << 23) | y_mant);
            if s > x {
                s *= 0.5;
            }
            x -= s;
        }
    }
    if x == 0.0 {
        0.0
    } else if a < 0.0 {
        -x
    } else {
        x
    }
}

impl Fn2 {
    #[inline]
    pub fn eval(self, a: f32, b: f32) -> f32 {
        match self {
            Self::Pow => pow(a, b),
            Self::Atan2 => atan2(a, b),
            Self::Rem => rem(a, b),
        }
    }

    /// Partial derivatives with respect to both arguments (`y` is `f(a, b)`).
    pub fn derivatives(self, a: f32, b: f32, y: f32) -> (f32, f32) {
        match self {
            Self::Pow => (b * pow(a, b - 1.0), if a > 0.0 { y * log(a) } else { 0.0 }),
            Self::Atan2 => {
                let d = a * a + b * b;
                (safe_div(b, d), -safe_div(a, d))
            }
            Self::Rem => (1.0, -safe_div(a, b).trunc()),
        }
    }

    pub fn wgsl(self, a: &str, b: &str) -> String {
        let f = match self {
            Self::Pow => "w_pow",
            Self::Atan2 => "w_atan2",
            Self::Rem => "w_rem",
        };
        format!("{f}({a}, {b})")
    }
}

#[inline]
fn pcg(v: u32) -> u32 {
    let s = v.wrapping_mul(747_796_405).wrapping_add(2_891_336_453);
    let w = ((s >> ((s >> 28) + 4)) ^ s).wrapping_mul(277_803_737);
    (w >> 22) ^ w
}

/// Lane `lane` of a random value in `0 <= r < 1`, seeded by the bits of `seed`.
#[inline]
pub fn rand(lane: u8, seed: &[f32]) -> f32 {
    let mut h = pcg(u32::from(lane) ^ 0x9E37_79B9);
    for &s in seed {
        h = pcg(h ^ if s == 0.0 { 0 } else { s.to_bits() });
    }
    (h >> 8) as f32 * (1.0 / 16_777_216.0)
}

/// WGSL text of the kernels above.
pub const MATH_WGSL: &str = "\
fn w_div(x: f32, y: f32) -> f32 {
\treturn select(0.0, x / select(1.0, y, abs(y) > 1e-12), abs(y) > 1e-12);
}

fn w_exp(v: f32) -> f32 {
\tlet x = min(max(v, -87.0), 88.0);
\tlet n = floor(x * 1.4426950408889634 + 0.5);
\tlet r = x - n * 0.693359375 - n * -2.12194440e-4;
\tvar p: f32 = 1.9875691e-4;
\tp = p * r + 1.3981999e-3;
\tp = p * r + 8.333452e-3;
\tp = p * r + 4.1665796e-2;
\tp = p * r + 1.6666665e-1;
\tp = p * r + 5.0e-1;
\tp = p * r + 1.0;
\tp = p * r + 1.0;
\treturn p * bitcast<f32>((i32(n) + 127) << 23u);
}

fn w_log(v: f32) -> f32 {
\tlet bits = bitcast<u32>(max(v, 1.17549435e-38));
\tvar e: f32 = f32(i32(bits >> 23u) - 126);
\tvar m: f32 = bitcast<f32>((bits & 0x007FFFFFu) | 0x3F000000u);
\tif (m < 0.70710677) { e = e - 1.0; m = m + m; }
\tm = m - 1.0;
\tlet z = m * m;
\tvar p: f32 = 7.0376836e-2;
\tp = p * m - 1.151461e-1;
\tp = p * m + 1.1676999e-1;
\tp = p * m - 1.2420141e-1;
\tp = p * m + 1.4249323e-1;
\tp = p * m - 1.6668057e-1;
\tp = p * m + 2.0000715e-1;
\tp = p * m - 2.4999994e-1;
\tp = p * m + 3.333333e-1;
\tlet y = p * m * z + e * -2.12194440e-4 - 0.5 * z;
\treturn m + y + e * 0.693359375;
}

fn w_atan(v: f32) -> f32 {
\tlet x = abs(v);
\tvar base: f32 = 0.0;
\tvar t: f32 = x;
\tif (x > 2.4142136) { base = 1.5707964; t = -1.0 / x; }
\telse if (x > 0.41421357) { base = 0.7853982; t = (x - 1.0) / (x + 1.0); }
\tlet z = t * t;
\tlet p = ((8.0537446e-2 * z - 1.3877686e-1) * z + 1.9977711e-1) * z - 3.3332949e-1;
\tlet y = base + (p * z * t + t);
\treturn select(y, -y, v < 0.0);
}

fn w_asin(v: f32) -> f32 {
\tlet a = min(abs(v), 1.0);
\tlet big = a > 0.5;
\tlet z = select(a * a, 0.5 * (1.0 - a), big);
\tlet x = select(a, sqrt(max(z, 0.0)), big);
\tlet p = (((4.21632e-2 * z + 2.4181311e-2) * z + 4.5470026e-2) * z + 7.4953003e-2) * z + 1.6666752e-1;
\tvar y: f32 = p * z * x + x;
\ty = select(y, 1.5707964 - (y + y), big);
\treturn select(y, -y, v < 0.0);
}

fn w_pow(a: f32, b: f32) -> f32 {
\tif (b == 0.0) { return 1.0; }
\tif (a == 0.0) { return 0.0; }
\tlet whole = b == trunc(b);
\tif (whole && abs(b) <= 16.0) {
\t\tvar n: i32 = i32(abs(b));
\t\tvar r: f32 = 1.0;
\t\tvar s: f32 = a;
\t\tfor (var i: i32 = 0; i < 5; i = i + 1) {
\t\t\tif ((n & 1) == 1) { r = r * s; }
\t\t\ts = s * s;
\t\t\tn = n >> 1u;
\t\t}
\t\treturn min(max(select(r, w_div(1.0, r), b < 0.0), -3.4e38), 3.4e38);
\t}
\tif (a < 0.0 && !whole) { return 0.0; }
\tlet m = w_exp(b * w_log(abs(a)));
\tlet half = b * 0.5;
\treturn select(m, -m, a < 0.0 && half != trunc(half));
}

fn w_atan2(y: f32, x: f32) -> f32 {
\tif (x == 0.0) { return sign(y) * 1.5707964; }
\tlet a = w_atan(y / x);
\tif (x > 0.0) { return a; }
\treturn select(a + 3.1415927, a - 3.1415927, y < 0.0);
}

fn w_rem(a: f32, b: f32) -> f32 {
\tvar x = abs(a);
\tlet y = abs(b);
\tlet xb = bitcast<u32>(x);
\tlet yb = bitcast<u32>(y);
\tlet ex = (xb >> 23u) & 0xFFu;
\tlet ey = (yb >> 23u) & 0xFFu;
\tif (ex == 0xFFu || ey == 0xFFu || !(y > 1e-12)) { return 0.0; }
\tif (x == 0.0) { return 0.0; }
\tif (x < y) { return a; }
\tif (ex - ey <= 22u) {
\t\tlet q = trunc(x / y);
\t\tx = fma(-y, q, x);
\t\tif (x < 0.0) { x = x + y; }
\t\telse if (x >= y) { x = x - y; }
\t} else {
\t\tlet y_mant = yb & 0x007FFFFFu;
\t\tfor (var i: u32 = 0u; i < 168u; i = i + 1u) {
\t\t\tif (x < y) { break; }
\t\t\tlet cx = (bitcast<u32>(x) >> 23u) & 0xFFu;
\t\t\tvar s = bitcast<f32>((cx << 23u) | y_mant);
\t\t\tif (s > x) { s = s * 0.5; }
\t\t\tx = x - s;
\t\t}
\t}
\tif (x == 0.0) { return 0.0; }
\treturn select(x, -x, a < 0.0);
}

fn w_pcg(v: u32) -> u32 {
\tlet s = v * 747796405u + 2891336453u;
\tlet w = ((s >> ((s >> 28u) + 4u)) ^ s) * 277803737u;
\treturn (w >> 22u) ^ w;
}

fn w_seed(h: u32, s: f32) -> u32 {
\treturn w_pcg(h ^ select(bitcast<u32>(s), 0u, s == 0.0));
}

fn w_unit(h: u32) -> f32 {
\treturn f32(h >> 8u) * 5.9604644775390625e-8;
}

";

/// WGSL call for [`rand`].
pub fn rand_wgsl(lane: u8, seed: &[String]) -> String {
    let mut h = format!("w_pcg({}u)", u32::from(lane) ^ 0x9E37_79B9);
    for s in seed {
        h = format!("w_seed({h}, {s})");
    }
    format!("w_unit({h})")
}

/// Every built-in function name, for near-name hints.
pub const FUNCTION_NAMES: &[&str] = &[
    "abs",
    "acos",
    "add_line",
    "add_point",
    "add_prim",
    "all",
    "any",
    "asin",
    "atan",
    "atan2",
    "avg",
    "ceil",
    "ch",
    "chf",
    "chi",
    "chv",
    "clamp",
    "cos",
    "cross",
    "curl",
    "degrees",
    "detail_attr",
    "detail_attr3",
    "distance",
    "distance2",
    "dot",
    "exp",
    "fbm",
    "field_grad",
    "field_sample",
    "fit",
    "fit01",
    "fit11",
    "float",
    "floor",
    "fma",
    "fract",
    "int",
    "knn_ids",
    "len",
    "length",
    "length2",
    "lerp",
    "log",
    "max",
    "min",
    "mix",
    "mod",
    "near_ids",
    "nearpoints",
    "neighbours",
    "noise",
    "normalize",
    "pcfind",
    "point_attr",
    "point_attr3",
    "point_count",
    "pow",
    "prim_attr",
    "prim_attr3",
    "prim_count",
    "prim_points",
    "project",
    "radians",
    "ramp",
    "rand",
    "rand2",
    "rand3",
    "rand4",
    "reflect",
    "remap",
    "remove_point",
    "remove_prim",
    "rint",
    "round",
    "saturate",
    "select",
    "set",
    "set_point_attr",
    "set_prim_attr",
    "sign",
    "sin",
    "smoothstep",
    "sqrt",
    "step",
    "sum",
    "surf_dist",
    "surf_fan",
    "surf_pos",
    "surf_prim",
    "surf_uv",
    "tan",
    "trunc",
    "vec2",
    "vec3",
    "vec4",
    "vector",
    "xyzdist",
];

fn edit_distance(a: &str, b: &str) -> usize {
    let b: Vec<char> = b.chars().collect();
    let mut row: Vec<usize> = (0..=b.len()).collect();
    for (i, ca) in a.chars().enumerate() {
        let mut diag = row[0];
        row[0] = i + 1;
        for (j, cb) in b.iter().enumerate() {
            let up = row[j + 1];
            row[j + 1] = (diag + usize::from(ca != *cb)).min(up + 1).min(row[j] + 1);
            diag = up;
        }
    }
    row[b.len()]
}

/// Up to three close names, nearest first (ties in alphabetical order).
pub fn near_names<'a>(name: &str, known: impl IntoIterator<Item = &'a str>) -> Vec<&'a str> {
    let low = name.to_lowercase();
    let mut hits: Vec<(usize, &str)> = known
        .into_iter()
        .map(|k| (edit_distance(&low, &k.to_lowercase()), k))
        .filter(|(d, k)| *d <= 1 + k.len().min(low.len()) / 3)
        .collect();
    hits.sort_unstable();
    hits.dedup();
    hits.into_iter().take(3).map(|h| h.1).collect()
}
