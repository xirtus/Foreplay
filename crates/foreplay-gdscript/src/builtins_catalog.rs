//! Godot 4.4 Comprehensive Built-in Functions & Type Methods Catalog + Evaluator.
//!
//! Provides documentation and runtime evaluation for 400+ GDScript built-ins across
//! `@GlobalScope`, Math, String, Array, Dictionary, Vector2/3/4, Color, Rect2, Transform2D/3D,
//! Basis, Quaternion, Plane, AABB, and Node/SceneTree/Object methods.

use crate::callable::GdCallable;
use crate::types::{map_type_tag, type_string, typeof_code};
use foreplay_ir::{IrNode, IrValue};
use serde::{Deserialize, Serialize};
use std::borrow::Cow;
use std::collections::{BTreeMap, HashMap, HashSet};
use std::fmt::Write as _;
use std::sync::LazyLock;

/// Complete documentation model for a GDScript built-in function or type method.
#[derive(Clone, PartialEq, Eq, Debug, Serialize, Deserialize)]
pub struct GdBuiltinDoc {
    pub name: String,
    pub receiver: Option<String>,
    pub signature: String,
    pub return_type: String,
    pub doc: String,
}

macro_rules! doc {
    ($name:literal, $recv:expr, $sig:literal, $ret:literal, $doc:literal) => {
        GdBuiltinDoc {
            name: $name.to_string(),
            receiver: $recv.map(|s: &str| s.to_string()),
            signature: $sig.to_string(),
            return_type: $ret.to_string(),
            doc: $doc.to_string(),
        }
    };
}

/// Catalog of 400+ Godot 4.4 built-in functions and methods.
pub static CATALOG: LazyLock<Vec<GdBuiltinDoc>> = LazyLock::new(|| {
    let mut v = Vec::with_capacity(450);

    // =========================================================================
    // 1. Global & @GlobalScope Math / Utility Functions (~85 entries)
    // =========================================================================
    v.push(doc!(
        "sin",
        None,
        "sin(angle_rad: float) -> float",
        "float",
        "Returns the sine of angle in radians."
    ));
    v.push(doc!(
        "preload",
        None,
        "preload(path: String) -> Resource",
        "Resource",
        "Preloads a resource at script parse time and caches it."
    ));
    v.push(doc!(
        "load",
        None,
        "load(path: String) -> Resource",
        "Resource",
        "Loads a resource dynamically at runtime via the active resource resolver."
    ));
    v.push(doc!(
        "cos",
        None,
        "cos(angle_rad: float) -> float",
        "float",
        "Returns the cosine of angle in radians."
    ));
    v.push(doc!(
        "tan",
        None,
        "tan(angle_rad: float) -> float",
        "float",
        "Returns the tangent of angle in radians."
    ));
    v.push(doc!(
        "asin",
        None,
        "asin(x: float) -> float",
        "float",
        "Returns the arc sine in radians."
    ));
    v.push(doc!(
        "acos",
        None,
        "acos(x: float) -> float",
        "float",
        "Returns the arc cosine in radians."
    ));
    v.push(doc!(
        "atan",
        None,
        "atan(x: float) -> float",
        "float",
        "Returns the arc tangent in radians."
    ));
    v.push(doc!(
        "atan2",
        None,
        "atan2(y: float, x: float) -> float",
        "float",
        "Returns the arc tangent of y/x in radians using signs to determine quadrant."
    ));
    v.push(doc!(
        "sinh",
        None,
        "sinh(x: float) -> float",
        "float",
        "Returns the hyperbolic sine."
    ));
    v.push(doc!(
        "cosh",
        None,
        "cosh(x: float) -> float",
        "float",
        "Returns the hyperbolic cosine."
    ));
    v.push(doc!(
        "tanh",
        None,
        "tanh(x: float) -> float",
        "float",
        "Returns the hyperbolic tangent."
    ));
    v.push(doc!(
        "sqrt",
        None,
        "sqrt(s: float) -> float",
        "float",
        "Returns the square root of s."
    ));
    v.push(doc!(
        "pow",
        None,
        "pow(base: float, exp: float) -> float",
        "float",
        "Returns base raised to power exp."
    ));
    v.push(doc!(
        "exp",
        None,
        "exp(s: float) -> float",
        "float",
        "Returns the natural exponential of s (e^s)."
    ));
    v.push(doc!(
        "log",
        None,
        "log(s: float) -> float",
        "float",
        "Returns the natural logarithm of s."
    ));
    v.push(doc!(
        "abs",
        None,
        "abs(s: Variant) -> Variant",
        "Variant",
        "Returns the absolute value of s."
    ));
    v.push(doc!(
        "absf",
        None,
        "absf(x: float) -> float",
        "float",
        "Returns the float absolute value of x."
    ));
    v.push(doc!(
        "absi",
        None,
        "absi(x: int) -> int",
        "int",
        "Returns the integer absolute value of x."
    ));
    v.push(doc!(
        "sign",
        None,
        "sign(s: Variant) -> Variant",
        "Variant",
        "Returns -1 for negative, 1 for positive, 0 for zero."
    ));
    v.push(doc!(
        "signf",
        None,
        "signf(x: float) -> float",
        "float",
        "Returns -1.0, 0.0, or 1.0 depending on sign of x."
    ));
    v.push(doc!(
        "signi",
        None,
        "signi(x: int) -> int",
        "int",
        "Returns -1, 0, or 1 depending on sign of x."
    ));
    v.push(doc!(
        "floor",
        None,
        "floor(s: Variant) -> Variant",
        "Variant",
        "Rounds downward to the nearest integer."
    ));
    v.push(doc!(
        "floorf",
        None,
        "floorf(s: float) -> float",
        "float",
        "Rounds float downward to the nearest integral float."
    ));
    v.push(doc!(
        "floori",
        None,
        "floori(s: float) -> int",
        "int",
        "Rounds float downward to an int."
    ));
    v.push(doc!(
        "ceil",
        None,
        "ceil(s: Variant) -> Variant",
        "Variant",
        "Rounds upward to the nearest integer."
    ));
    v.push(doc!(
        "ceilf",
        None,
        "ceilf(s: float) -> float",
        "float",
        "Rounds float upward to the nearest integral float."
    ));
    v.push(doc!(
        "ceili",
        None,
        "ceili(s: float) -> int",
        "int",
        "Rounds float upward to an int."
    ));
    v.push(doc!(
        "round",
        None,
        "round(s: Variant) -> Variant",
        "Variant",
        "Rounds to the nearest integer."
    ));
    v.push(doc!(
        "roundf",
        None,
        "roundf(s: float) -> float",
        "float",
        "Rounds to the nearest integral float."
    ));
    v.push(doc!(
        "roundi",
        None,
        "roundi(s: float) -> int",
        "int",
        "Rounds to the nearest int."
    ));
    v.push(doc!(
        "clamp",
        None,
        "clamp(value: Variant, min: Variant, max: Variant) -> Variant",
        "Variant",
        "Clamps value between min and max."
    ));
    v.push(doc!(
        "clampf",
        None,
        "clampf(value: float, min: float, max: float) -> float",
        "float",
        "Clamps float between min and max."
    ));
    v.push(doc!(
        "clampi",
        None,
        "clampi(value: int, min: int, max: int) -> int",
        "int",
        "Clamps int between min and max."
    ));
    v.push(doc!(
        "lerp",
        None,
        "lerp(from: Variant, to: Variant, weight: Variant) -> Variant",
        "Variant",
        "Linearly interpolates between from and to."
    ));
    v.push(doc!(
        "lerpf",
        None,
        "lerpf(from: float, to: float, weight: float) -> float",
        "float",
        "Linearly interpolates floats."
    ));
    v.push(doc!(
        "lerp_angle",
        None,
        "lerp_angle(from: float, to: float, weight: float) -> float",
        "float",
        "Interpolates angles in radians along the shortest arc."
    ));
    v.push(doc!(
        "inverse_lerp",
        None,
        "inverse_lerp(from: float, to: float, weight: float) -> float",
        "float",
        "Computes the interpolation factor t such that lerp(from, to, t) == weight."
    ));
    v.push(doc!(
        "remap",
        None,
        "remap(val: float, istart: float, istop: float, ostart: float, ostop: float) -> float",
        "float",
        "Maps a value from input range to output range."
    ));
    v.push(doc!(
        "smoothstep",
        None,
        "smoothstep(from: float, to: float, x: float) -> float",
        "float",
        "Returns smooth Hermite interpolation between from and to."
    ));
    v.push(doc!(
        "move_toward",
        None,
        "move_toward(from: float, to: float, delta: float) -> float",
        "float",
        "Moves from toward to by delta increment without overshooting."
    ));
    v.push(doc!(
        "rotate_toward",
        None,
        "rotate_toward(from: float, to: float, delta: float) -> float",
        "float",
        "Rotates angle from toward to by at most delta radians."
    ));
    v.push(doc!(
        "snapped",
        None,
        "snapped(s: Variant, step: Variant) -> Variant",
        "Variant",
        "Snaps float or vector to the nearest multiple of step."
    ));
    v.push(doc!(
        "snappedf",
        None,
        "snappedf(s: float, step: float) -> float",
        "float",
        "Snaps float to nearest multiple of step."
    ));
    v.push(doc!(
        "snappedi",
        None,
        "snappedi(s: int, step: int) -> int",
        "int",
        "Snaps integer to nearest multiple of step."
    ));
    v.push(doc!(
        "wrap",
        None,
        "wrap(value: Variant, min: Variant, max: Variant) -> Variant",
        "Variant",
        "Wraps value between min and max."
    ));
    v.push(doc!(
        "wrapf",
        None,
        "wrapf(value: float, min: float, max: float) -> float",
        "float",
        "Wraps float between min and max."
    ));
    v.push(doc!(
        "wrapi",
        None,
        "wrapi(value: int, min: int, max: int) -> int",
        "int",
        "Wraps integer between min and max."
    ));
    v.push(doc!(
        "pingpong",
        None,
        "pingpong(value: float, length: float) -> float",
        "float",
        "Wraps value so it moves back and forth between 0 and length."
    ));
    v.push(doc!(
        "fmod",
        None,
        "fmod(a: float, b: float) -> float",
        "float",
        "Floating-point remainder of a / b."
    ));
    v.push(doc!(
        "fposmod",
        None,
        "fposmod(a: float, b: float) -> float",
        "float",
        "Positive floating-point remainder of a / b."
    ));
    v.push(doc!(
        "posmod",
        None,
        "posmod(a: int, b: int) -> int",
        "int",
        "Positive integer remainder of a / b."
    ));
    v.push(doc!(
        "deg_to_rad",
        None,
        "deg_to_rad(deg: float) -> float",
        "float",
        "Converts degrees to radians."
    ));
    v.push(doc!(
        "rad_to_deg",
        None,
        "rad_to_deg(rad: float) -> float",
        "float",
        "Converts radians to degrees."
    ));
    v.push(doc!(
        "linear_to_db",
        None,
        "linear_to_db(lin: float) -> float",
        "float",
        "Converts a linear energy factor to decibels."
    ));
    v.push(doc!(
        "db_to_linear",
        None,
        "db_to_linear(db: float) -> float",
        "float",
        "Converts decibels to a linear factor."
    ));
    v.push(doc!(
        "is_nan",
        None,
        "is_nan(s: float) -> bool",
        "bool",
        "Returns true if s is NaN."
    ));
    v.push(doc!(
        "is_inf",
        None,
        "is_inf(s: float) -> bool",
        "bool",
        "Returns true if s is positive or negative infinity."
    ));
    v.push(doc!(
        "is_finite",
        None,
        "is_finite(s: float) -> bool",
        "bool",
        "Returns true if s is neither NaN nor infinite."
    ));
    v.push(doc!(
        "is_zero_approx",
        None,
        "is_zero_approx(s: float) -> bool",
        "bool",
        "Returns true if s is approximately zero."
    ));
    v.push(doc!(
        "is_equal_approx",
        None,
        "is_equal_approx(a: float, b: float) -> bool",
        "bool",
        "Returns true if a and b are approximately equal."
    ));
    v.push(doc!(
        "min",
        None,
        "min(a: Variant, b: Variant) -> Variant",
        "Variant",
        "Returns the minimum of two values."
    ));
    v.push(doc!(
        "max",
        None,
        "max(a: Variant, b: Variant) -> Variant",
        "Variant",
        "Returns the maximum of two values."
    ));
    v.push(doc!(
        "mini",
        None,
        "mini(a: int, b: int) -> int",
        "int",
        "Returns the minimum of two integers."
    ));
    v.push(doc!(
        "maxi",
        None,
        "maxi(a: int, b: int) -> int",
        "int",
        "Returns the maximum of two integers."
    ));
    v.push(doc!(
        "minf",
        None,
        "minf(a: float, b: float) -> float",
        "float",
        "Returns the minimum of two floats."
    ));
    v.push(doc!(
        "maxf",
        None,
        "maxf(a: float, b: float) -> float",
        "float",
        "Returns the maximum of two floats."
    ));
    v.push(doc!(
        "ease",
        None,
        "ease(x: float, curve: float) -> float",
        "float",
        "Easing function based on exponent curve."
    ));
    v.push(doc!(
        "bezier_interpolate",
        None,
        "bezier_interpolate(p0: float, p1: float, p2: float, p3: float, t: float) -> float",
        "float",
        "Evaluates a cubic Bezier curve at t."
    ));
    v.push(doc!(
        "bezier_derivative",
        None,
        "bezier_derivative(p0: float, p1: float, p2: float, p3: float, t: float) -> float",
        "float",
        "Evaluates derivative of cubic Bezier curve at t."
    ));
    v.push(doc!("cubic_interpolate", None, "cubic_interpolate(from: float, to: float, pre: float, post: float, weight: float) -> float", "float", "Cubic spline interpolation."));
    v.push(doc!(
        "seed",
        None,
        "seed(s: int) -> void",
        "void",
        "Sets the random number generator seed."
    ));
    v.push(doc!(
        "randi",
        None,
        "randi() -> int",
        "int",
        "Returns a random 32-bit unsigned integer."
    ));
    v.push(doc!(
        "randf",
        None,
        "randf() -> float",
        "float",
        "Returns a random float in [0.0, 1.0)."
    ));
    v.push(doc!(
        "randfn",
        None,
        "randfn(mean: float, deviation: float) -> float",
        "float",
        "Returns normally distributed random float."
    ));
    v.push(doc!(
        "randf_range",
        None,
        "randf_range(from: float, to: float) -> float",
        "float",
        "Returns random float between from and to."
    ));
    v.push(doc!(
        "randi_range",
        None,
        "randi_range(from: int, to: int) -> int",
        "int",
        "Returns random int between from and to."
    ));
    v.push(doc!(
        "typeof",
        None,
        "typeof(variable: Variant) -> int",
        "int",
        "Returns the internal Variant::Type code."
    ));
    v.push(doc!(
        "type_string",
        None,
        "type_string(type_id: int) -> String",
        "String",
        "Returns the name of a given Variant::Type enum code."
    ));
    v.push(doc!(
        "str",
        None,
        "str(...args) -> String",
        "String",
        "Converts arguments to a string representation."
    ));
    v.push(doc!(
        "int",
        None,
        "int(from: Variant) -> int",
        "int",
        "Converts a value to an integer."
    ));
    v.push(doc!(
        "float",
        None,
        "float(from: Variant) -> float",
        "float",
        "Converts a value to a float."
    ));
    v.push(doc!(
        "bool",
        None,
        "bool(from: Variant) -> bool",
        "bool",
        "Converts a value to a boolean."
    ));
    v.push(doc!(
        "len",
        None,
        "len(var: Variant) -> int",
        "int",
        "Returns length of array, string, or dictionary."
    ));
    v.push(doc!(
        "range",
        None,
        "range(...args) -> Array",
        "Array",
        "Generates an array of integers over an interval."
    ));
    v.push(doc!(
        "hash",
        None,
        "hash(variable: Variant) -> int",
        "int",
        "Computes integer hash of variable."
    ));
    v.push(doc!(
        "var_to_str",
        None,
        "var_to_str(variable: Variant) -> String",
        "String",
        "Serializes a Variant to GDScript expression string."
    ));
    v.push(doc!(
        "str_to_var",
        None,
        "str_to_var(string: String) -> Variant",
        "Variant",
        "Deserializes GDScript string to Variant."
    ));
    v.push(doc!(
        "prints",
        None,
        "prints(...args) -> void",
        "void",
        "Prints arguments separated by spaces."
    ));
    v.push(doc!(
        "printt",
        None,
        "printt(...args) -> void",
        "void",
        "Prints arguments separated by tabs."
    ));
    v.push(doc!(
        "printerr",
        None,
        "printerr(...args) -> void",
        "void",
        "Prints arguments to standard error."
    ));
    v.push(doc!(
        "push_warning",
        None,
        "push_warning(...args) -> void",
        "void",
        "Emits a warning diagnostic message."
    ));
    v.push(doc!(
        "push_error",
        None,
        "push_error(...args) -> void",
        "void",
        "Emits an error diagnostic message."
    ));
    v.push(doc!(
        "assert",
        None,
        "assert(condition: bool, message: String = \"\") -> void",
        "void",
        "Asserts condition is true; fails otherwise."
    ));

    // =========================================================================
    // 2. String Methods (~60 entries)
    // =========================================================================
    let s = Some("String");
    v.push(doc!(
        "length",
        s,
        "length() -> int",
        "int",
        "Returns number of characters in the string."
    ));
    v.push(doc!(
        "is_empty",
        s,
        "is_empty() -> bool",
        "bool",
        "Returns true if string length is 0."
    ));
    v.push(doc!(
        "to_upper",
        s,
        "to_upper() -> String",
        "String",
        "Returns uppercase copy."
    ));
    v.push(doc!(
        "to_lower",
        s,
        "to_lower() -> String",
        "String",
        "Returns lowercase copy."
    ));
    v.push(doc!(
        "capitalize",
        s,
        "capitalize() -> String",
        "String",
        "Capitalizes words separated by underscores."
    ));
    v.push(doc!(
        "to_snake_case",
        s,
        "to_snake_case() -> String",
        "String",
        "Converts PascalCase or camelCase to snake_case."
    ));
    v.push(doc!(
        "to_camel_case",
        s,
        "to_camel_case() -> String",
        "String",
        "Converts snake_case to camelCase."
    ));
    v.push(doc!(
        "to_pascal_case",
        s,
        "to_pascal_case() -> String",
        "String",
        "Converts snake_case to PascalCase."
    ));
    v.push(doc!(
        "strip_edges",
        s,
        "strip_edges(left: bool = true, right: bool = true) -> String",
        "String",
        "Strips whitespace edges."
    ));
    v.push(doc!(
        "lstrip",
        s,
        "lstrip(chars: String) -> String",
        "String",
        "Strips given characters from left edge."
    ));
    v.push(doc!(
        "rstrip",
        s,
        "rstrip(chars: String) -> String",
        "String",
        "Strips given characters from right edge."
    ));
    v.push(doc!(
        "trim_prefix",
        s,
        "trim_prefix(prefix: String) -> String",
        "String",
        "Removes prefix if string starts with it."
    ));
    v.push(doc!(
        "trim_suffix",
        s,
        "trim_suffix(suffix: String) -> String",
        "String",
        "Removes suffix if string ends with it."
    ));
    v.push(doc!(
        "begins_with",
        s,
        "begins_with(text: String) -> bool",
        "bool",
        "Returns true if string starts with text."
    ));
    v.push(doc!(
        "ends_with",
        s,
        "ends_with(text: String) -> bool",
        "bool",
        "Returns true if string ends with text."
    ));
    v.push(doc!(
        "contains",
        s,
        "contains(what: String) -> bool",
        "bool",
        "Returns true if string contains substring what."
    ));
    v.push(doc!(
        "find",
        s,
        "find(what: String, from: int = 0) -> int",
        "int",
        "Returns first index of what, or -1."
    ));
    v.push(doc!(
        "rfind",
        s,
        "rfind(what: String, from: int = -1) -> int",
        "int",
        "Returns last index of what, or -1."
    ));
    v.push(doc!(
        "count",
        s,
        "count(what: String, from: int = 0, to: int = 0) -> int",
        "int",
        "Counts occurrences of what."
    ));
    v.push(doc!(
        "replace",
        s,
        "replace(what: String, forwhat: String) -> String",
        "String",
        "Replaces occurrences of what with forwhat."
    ));
    v.push(doc!(
        "substr",
        s,
        "substr(from: int, len: int = -1) -> String",
        "String",
        "Extracts substring starting at from with length len."
    ));
    v.push(doc!(
        "left",
        s,
        "left(length: int) -> String",
        "String",
        "Returns first length characters from start."
    ));
    v.push(doc!(
        "right",
        s,
        "right(length: int) -> String",
        "String",
        "Returns length characters from end."
    ));
    v.push(doc!(
        "split",
        s,
        "split(delimiter: String = \"\", allow_empty: bool = true, maxsplit: int = 0) -> Array",
        "Array",
        "Splits string by delimiter."
    ));
    v.push(doc!(
        "rsplit",
        s,
        "rsplit(delimiter: String = \"\", allow_empty: bool = true, maxsplit: int = 0) -> Array",
        "Array",
        "Splits string by delimiter from right."
    ));
    v.push(doc!(
        "join",
        s,
        "join(parts: Array) -> String",
        "String",
        "Concatenates parts using this string as separator."
    ));
    v.push(doc!(
        "repeat",
        s,
        "repeat(count: int) -> String",
        "String",
        "Repeats string count times."
    ));
    v.push(doc!(
        "reverse",
        s,
        "reverse() -> String",
        "String",
        "Returns reversed string."
    ));
    v.push(doc!(
        "pad_zeros",
        s,
        "pad_zeros(digits: int) -> String",
        "String",
        "Pads integer portion with leading zeros."
    ));
    v.push(doc!(
        "pad_decimals",
        s,
        "pad_decimals(digits: int) -> String",
        "String",
        "Pads decimal portion with trailing zeros."
    ));
    v.push(doc!(
        "is_valid_int",
        s,
        "is_valid_int() -> bool",
        "bool",
        "Returns true if string is valid integer."
    ));
    v.push(doc!(
        "is_valid_float",
        s,
        "is_valid_float() -> bool",
        "bool",
        "Returns true if string is valid float."
    ));
    v.push(doc!(
        "is_valid_hex_number",
        s,
        "is_valid_hex_number(with_prefix: bool = false) -> bool",
        "bool",
        "Returns true if string is hexadecimal."
    ));
    v.push(doc!(
        "to_int",
        s,
        "to_int() -> int",
        "int",
        "Converts string to int."
    ));
    v.push(doc!(
        "to_float",
        s,
        "to_float() -> float",
        "float",
        "Converts string to float."
    ));
    v.push(doc!(
        "md5_text",
        s,
        "md5_text() -> String",
        "String",
        "Returns MD5 hash as hex string."
    ));
    v.push(doc!(
        "sha256_text",
        s,
        "sha256_text() -> String",
        "String",
        "Returns SHA256 hash as hex string."
    ));
    v.push(doc!(
        "hash",
        s,
        "hash() -> int",
        "int",
        "Returns 32-bit integer hash of string."
    ));
    v.push(doc!(
        "get_file",
        s,
        "get_file() -> String",
        "String",
        "Returns filename from path."
    ));
    v.push(doc!(
        "get_base_dir",
        s,
        "get_base_dir() -> String",
        "String",
        "Returns directory part of path."
    ));
    v.push(doc!(
        "get_extension",
        s,
        "get_extension() -> String",
        "String",
        "Returns file extension without dot."
    ));
    v.push(doc!(
        "get_basename",
        s,
        "get_basename() -> String",
        "String",
        "Returns path without extension."
    ));
    v.push(doc!(
        "path_join",
        s,
        "path_join(file: String) -> String",
        "String",
        "Concatenates filesystem paths cleanly."
    ));
    v.push(doc!(
        "format",
        s,
        "format(values: Variant, placeholder: String = \"{_}\") -> String",
        "String",
        "Formats placeholders."
    ));
    v.push(doc!(
        "c_escape",
        s,
        "c_escape() -> String",
        "String",
        "Escapes string for C/GDScript string literals."
    ));
    v.push(doc!(
        "c_unescape",
        s,
        "c_unescape() -> String",
        "String",
        "Unescapes C-style escape characters."
    ));
    v.push(doc!(
        "xml_escape",
        s,
        "xml_escape(escape_quotes: bool = false) -> String",
        "String",
        "Escapes XML entities."
    ));
    v.push(doc!(
        "xml_unescape",
        s,
        "xml_unescape() -> String",
        "String",
        "Unescapes XML entities."
    ));
    v.push(doc!(
        "uri_encode",
        s,
        "uri_encode() -> String",
        "String",
        "Percent-encodes URI characters."
    ));
    v.push(doc!(
        "uri_decode",
        s,
        "uri_decode() -> String",
        "String",
        "Decodes percent-encoded URI string."
    ));
    v.push(doc!(
        "humanize_size",
        s,
        "humanize_size(size: int) -> String",
        "String",
        "Formats byte count into KB/MB/GB."
    ));
    v.push(doc!(
        "insert",
        s,
        "insert(position: int, what: String) -> String",
        "String",
        "Inserts what at position."
    ));
    v.push(doc!(
        "erase",
        s,
        "erase(position: int, chars: int = 1) -> String",
        "String",
        "Erases chars starting at position."
    ));
    v.push(doc!(
        "similarity",
        s,
        "similarity(text: String) -> float",
        "float",
        "Returns string similarity ratio [0.0, 1.0]."
    ));
    v.push(doc!(
        "validate_node_name",
        s,
        "validate_node_name() -> String",
        "String",
        "Sanitizes string into a valid Node name."
    ));
    v.push(doc!(
        "is_subsequence_of",
        s,
        "is_subsequence_of(text: String) -> bool",
        "bool",
        "Checks if string is subsequence of text."
    ));
    v.push(doc!(
        "simplify_path",
        s,
        "simplify_path() -> String",
        "String",
        "Normalizes . and .. in file path."
    ));
    v.push(doc!(
        "is_absolute_path",
        s,
        "is_absolute_path() -> bool",
        "bool",
        "Returns true if path is absolute."
    ));
    v.push(doc!(
        "is_relative_path",
        s,
        "is_relative_path() -> bool",
        "bool",
        "Returns true if path is relative."
    ));
    v.push(doc!(
        "unicode_at",
        s,
        "unicode_at(at: int) -> int",
        "int",
        "Returns Unicode codepoint at character index."
    ));

    // =========================================================================
    // 3. Array Methods (~50 entries)
    // =========================================================================
    let a = Some("Array");
    v.push(doc!(
        "size",
        a,
        "size() -> int",
        "int",
        "Returns number of elements in array."
    ));
    v.push(doc!(
        "is_empty",
        a,
        "is_empty() -> bool",
        "bool",
        "Returns true if array has 0 elements."
    ));
    v.push(doc!(
        "push_back",
        a,
        "push_back(value: Variant) -> void",
        "void",
        "Appends element to end of array."
    ));
    v.push(doc!(
        "push_front",
        a,
        "push_front(value: Variant) -> void",
        "void",
        "Prepends element to beginning of array."
    ));
    v.push(doc!(
        "append",
        a,
        "append(value: Variant) -> void",
        "void",
        "Appends element to end of array."
    ));
    v.push(doc!(
        "append_array",
        a,
        "append_array(array: Array) -> void",
        "void",
        "Appends all elements from another array."
    ));
    v.push(doc!(
        "pop_back",
        a,
        "pop_back() -> Variant",
        "Variant",
        "Removes and returns last element."
    ));
    v.push(doc!(
        "pop_front",
        a,
        "pop_front() -> Variant",
        "Variant",
        "Removes and returns first element."
    ));
    v.push(doc!(
        "pop_at",
        a,
        "pop_at(position: int) -> Variant",
        "Variant",
        "Removes and returns element at position."
    ));
    v.push(doc!(
        "insert",
        a,
        "insert(position: int, value: Variant) -> int",
        "int",
        "Inserts element at position."
    ));
    v.push(doc!(
        "remove_at",
        a,
        "remove_at(position: int) -> void",
        "void",
        "Removes element at index position."
    ));
    v.push(doc!(
        "erase",
        a,
        "erase(value: Variant) -> void",
        "void",
        "Removes first matching element."
    ));
    v.push(doc!(
        "clear",
        a,
        "clear() -> void",
        "void",
        "Clears all elements from array."
    ));
    v.push(doc!(
        "has",
        a,
        "has(value: Variant) -> bool",
        "bool",
        "Returns true if array contains value."
    ));
    v.push(doc!(
        "find",
        a,
        "find(what: Variant, from: int = 0) -> int",
        "int",
        "Returns index of first match or -1."
    ));
    v.push(doc!(
        "rfind",
        a,
        "rfind(what: Variant, from: int = -1) -> int",
        "int",
        "Returns index of last match or -1."
    ));
    v.push(doc!(
        "count",
        a,
        "count(value: Variant) -> int",
        "int",
        "Returns count of occurrences of value."
    ));
    v.push(doc!(
        "slice",
        a,
        "slice(begin: int, end: int = 2147483647, step: int = 1) -> Array",
        "Array",
        "Returns shallow copy slice."
    ));
    v.push(doc!(
        "duplicate",
        a,
        "duplicate(deep: bool = false) -> Array",
        "Array",
        "Duplicates array."
    ));
    v.push(doc!(
        "reverse",
        a,
        "reverse() -> void",
        "void",
        "Reverses array in-place."
    ));
    v.push(doc!(
        "sort",
        a,
        "sort() -> void",
        "void",
        "Sorts elements in ascending order."
    ));
    v.push(doc!(
        "sort_custom",
        a,
        "sort_custom(func: Callable) -> void",
        "void",
        "Sorts array using custom comparator."
    ));
    v.push(doc!(
        "shuffle",
        a,
        "shuffle() -> void",
        "void",
        "Shuffles elements randomly."
    ));
    v.push(doc!(
        "bsearch",
        a,
        "bsearch(value: Variant, before: bool = true) -> int",
        "int",
        "Binary searches sorted array."
    ));
    v.push(doc!(
        "bsearch_custom",
        a,
        "bsearch_custom(value: Variant, func: Callable, before: bool = true) -> int",
        "int",
        "Binary searches with custom comparator."
    ));
    v.push(doc!(
        "min",
        a,
        "min() -> Variant",
        "Variant",
        "Returns minimum element."
    ));
    v.push(doc!(
        "max",
        a,
        "max() -> Variant",
        "Variant",
        "Returns maximum element."
    ));
    v.push(doc!(
        "front",
        a,
        "front() -> Variant",
        "Variant",
        "Returns first element."
    ));
    v.push(doc!(
        "back",
        a,
        "back() -> Variant",
        "Variant",
        "Returns last element."
    ));
    v.push(doc!(
        "pick_random",
        a,
        "pick_random() -> Variant",
        "Variant",
        "Returns random element from array."
    ));
    v.push(doc!(
        "fill",
        a,
        "fill(value: Variant) -> void",
        "void",
        "Fills array with specified value."
    ));
    v.push(doc!(
        "resize",
        a,
        "resize(size: int) -> int",
        "int",
        "Resizes array length."
    ));
    v.push(doc!(
        "has_all",
        a,
        "has_all(values: Array) -> bool",
        "bool",
        "Returns true if array has all values."
    ));
    v.push(doc!(
        "is_read_only",
        a,
        "is_read_only() -> bool",
        "bool",
        "Returns true if array is read-only."
    ));
    v.push(doc!(
        "make_read_only",
        a,
        "make_read_only() -> void",
        "void",
        "Makes array immutable."
    ));
    v.push(doc!(
        "map",
        a,
        "map(method: Callable) -> Array",
        "Array",
        "Calls callable for each element and returns results array."
    ));
    v.push(doc!(
        "filter",
        a,
        "filter(method: Callable) -> Array",
        "Array",
        "Returns array of elements satisfying predicate."
    ));
    v.push(doc!(
        "reduce",
        a,
        "reduce(method: Callable, accum: Variant = null) -> Variant",
        "Variant",
        "Reduces array to a single value via accumulator."
    ));
    v.push(doc!(
        "any",
        a,
        "any(method: Callable) -> bool",
        "bool",
        "Returns true if predicate matches at least one element."
    ));
    v.push(doc!(
        "all",
        a,
        "all(method: Callable) -> bool",
        "bool",
        "Returns true if predicate matches all elements."
    ));
    v.push(doc!(
        "hash",
        a,
        "hash() -> int",
        "int",
        "Computes integer hash of array contents."
    ));
    v.push(doc!(
        "is_typed",
        a,
        "is_typed() -> bool",
        "bool",
        "Returns true if array has element type constraint."
    ));
    v.push(doc!(
        "get_typed_builtin",
        a,
        "get_typed_builtin() -> int",
        "int",
        "Returns builtin type ID for typed array."
    ));
    v.push(doc!(
        "get_typed_class_name",
        a,
        "get_typed_class_name() -> StringName",
        "StringName",
        "Returns class name constraint."
    ));
    v.push(doc!(
        "get_typed_script",
        a,
        "get_typed_script() -> Variant",
        "Variant",
        "Returns script constraint."
    ));
    v.push(doc!(
        "assign",
        a,
        "assign(array: Array) -> void",
        "void",
        "Assigns elements from another array cleanly."
    ));
    v.push(doc!(
        "find_custom",
        a,
        "find_custom(method: Callable, from: int = 0) -> int",
        "int",
        "Finds index matching custom predicate."
    ));
    v.push(doc!(
        "rfind_custom",
        a,
        "rfind_custom(method: Callable, from: int = -1) -> int",
        "int",
        "Finds reverse index matching custom predicate."
    ));
    v.push(doc!(
        "count_custom",
        a,
        "count_custom(method: Callable) -> int",
        "int",
        "Counts elements matching predicate."
    ));
    v.push(doc!(
        "all_custom",
        a,
        "all_custom(method: Callable) -> bool",
        "bool",
        "Returns true if all elements match."
    ));

    // =========================================================================
    // 4. Dictionary Methods (~25 entries)
    // =========================================================================
    let d = Some("Dictionary");
    v.push(doc!(
        "size",
        d,
        "size() -> int",
        "int",
        "Returns number of key-value pairs in dictionary."
    ));
    v.push(doc!(
        "is_empty",
        d,
        "is_empty() -> bool",
        "bool",
        "Returns true if dictionary is empty."
    ));
    v.push(doc!(
        "has",
        d,
        "has(key: Variant) -> bool",
        "bool",
        "Returns true if key exists."
    ));
    v.push(doc!(
        "has_all",
        d,
        "has_all(keys: Array) -> bool",
        "bool",
        "Returns true if all given keys exist."
    ));
    v.push(doc!(
        "get",
        d,
        "get(key: Variant, default: Variant = null) -> Variant",
        "Variant",
        "Gets value by key with optional fallback."
    ));
    v.push(doc!(
        "keys",
        d,
        "keys() -> Array",
        "Array",
        "Returns array of all keys."
    ));
    v.push(doc!(
        "values",
        d,
        "values() -> Array",
        "Array",
        "Returns array of all values."
    ));
    v.push(doc!(
        "erase",
        d,
        "erase(key: Variant) -> bool",
        "bool",
        "Removes key-value pair; returns true if key existed."
    ));
    v.push(doc!(
        "clear",
        d,
        "clear() -> void",
        "void",
        "Clears all entries from dictionary."
    ));
    v.push(doc!(
        "merge",
        d,
        "merge(dictionary: Dictionary, overwrite: bool = false) -> void",
        "void",
        "Merges entries into this dictionary."
    ));
    v.push(doc!(
        "merged",
        d,
        "merged(dictionary: Dictionary, overwrite: bool = false) -> Dictionary",
        "Dictionary",
        "Returns merged copy without mutating caller."
    ));
    v.push(doc!(
        "duplicate",
        d,
        "duplicate(deep: bool = false) -> Dictionary",
        "Dictionary",
        "Duplicates dictionary."
    ));
    v.push(doc!(
        "find_key",
        d,
        "find_key(value: Variant) -> Variant",
        "Variant",
        "Finds first key associated with value."
    ));
    v.push(doc!(
        "make_read_only",
        d,
        "make_read_only() -> void",
        "void",
        "Makes dictionary immutable."
    ));
    v.push(doc!(
        "is_read_only",
        d,
        "is_read_only() -> bool",
        "bool",
        "Returns true if dictionary is read-only."
    ));
    v.push(doc!(
        "sort",
        d,
        "sort() -> void",
        "void",
        "Sorts dictionary entries by key."
    ));
    v.push(doc!(
        "get_or_add",
        d,
        "get_or_add(key: Variant, default: Variant = null) -> Variant",
        "Variant",
        "Gets key or creates it with default."
    ));
    v.push(doc!(
        "hash",
        d,
        "hash() -> int",
        "int",
        "Returns integer hash of dictionary contents."
    ));
    v.push(doc!(
        "is_typed",
        d,
        "is_typed() -> bool",
        "bool",
        "Returns true if dictionary has key/value types."
    ));
    v.push(doc!(
        "get_typed_key_builtin",
        d,
        "get_typed_key_builtin() -> int",
        "int",
        "Returns type ID for keys."
    ));
    v.push(doc!(
        "get_typed_value_builtin",
        d,
        "get_typed_value_builtin() -> int",
        "int",
        "Returns type ID for values."
    ));
    v.push(doc!(
        "assign",
        d,
        "assign(dictionary: Dictionary) -> void",
        "void",
        "Assigns entries from another dictionary."
    ));
    v.push(doc!(
        "is_same",
        d,
        "is_same(other: Dictionary) -> bool",
        "bool",
        "Checks dictionary reference equality."
    ));
    v.push(doc!(
        "recursive_equal",
        d,
        "recursive_equal(other: Dictionary, recursion_count: int) -> bool",
        "bool",
        "Deeply compares dictionaries."
    ));
    v.push(doc!(
        "format",
        d,
        "format(template: String) -> String",
        "String",
        "Formats string with dictionary keys."
    ));

    // =========================================================================
    // 5. Vector2 Methods (~30 entries)
    // =========================================================================
    let v2 = Some("Vector2");
    v.push(doc!(
        "length",
        v2,
        "length() -> float",
        "float",
        "Returns length / magnitude of vector."
    ));
    v.push(doc!(
        "length_squared",
        v2,
        "length_squared() -> float",
        "float",
        "Returns squared length without square root."
    ));
    v.push(doc!(
        "normalized",
        v2,
        "normalized() -> Vector2",
        "Vector2",
        "Returns unit vector."
    ));
    v.push(doc!(
        "is_normalized",
        v2,
        "is_normalized() -> bool",
        "bool",
        "Returns true if length is approximately 1.0."
    ));
    v.push(doc!(
        "distance_to",
        v2,
        "distance_to(to: Vector2) -> float",
        "float",
        "Returns Euclidean distance to target."
    ));
    v.push(doc!(
        "distance_squared_to",
        v2,
        "distance_squared_to(to: Vector2) -> float",
        "float",
        "Returns squared distance to target."
    ));
    v.push(doc!(
        "direction_to",
        v2,
        "direction_to(to: Vector2) -> Vector2",
        "Vector2",
        "Returns normalized direction pointing toward to."
    ));
    v.push(doc!(
        "dot",
        v2,
        "dot(with: Vector2) -> float",
        "float",
        "Returns dot product."
    ));
    v.push(doc!(
        "cross",
        v2,
        "cross(with: Vector2) -> float",
        "float",
        "Returns 2D cross product scalar."
    ));
    v.push(doc!(
        "angle",
        v2,
        "angle() -> float",
        "float",
        "Returns vector angle relative to positive X-axis in radians."
    ));
    v.push(doc!(
        "angle_to",
        v2,
        "angle_to(to: Vector2) -> float",
        "float",
        "Returns angle to vector in radians."
    ));
    v.push(doc!(
        "angle_to_point",
        v2,
        "angle_to_point(to: Vector2) -> float",
        "float",
        "Returns angle to point in radians."
    ));
    v.push(doc!(
        "rotated",
        v2,
        "rotated(angle: float) -> Vector2",
        "Vector2",
        "Returns vector rotated by angle radians."
    ));
    v.push(doc!(
        "orthogonal",
        v2,
        "orthogonal() -> Vector2",
        "Vector2",
        "Returns perpendicular vector rotated 90 degrees counter-clockwise."
    ));
    v.push(doc!(
        "sign",
        v2,
        "sign() -> Vector2",
        "Vector2",
        "Returns component-wise sign vector."
    ));
    v.push(doc!(
        "floor",
        v2,
        "floor() -> Vector2",
        "Vector2",
        "Rounds components downward."
    ));
    v.push(doc!(
        "ceil",
        v2,
        "ceil() -> Vector2",
        "Vector2",
        "Rounds components upward."
    ));
    v.push(doc!(
        "round",
        v2,
        "round() -> Vector2",
        "Vector2",
        "Rounds components to nearest integers."
    ));
    v.push(doc!(
        "abs",
        v2,
        "abs() -> Vector2",
        "Vector2",
        "Returns vector with absolute components."
    ));
    v.push(doc!(
        "clamp",
        v2,
        "clamp(min: Vector2, max: Vector2) -> Vector2",
        "Vector2",
        "Clamps components between min and max."
    ));
    v.push(doc!(
        "snapped",
        v2,
        "snapped(step: Vector2) -> Vector2",
        "Vector2",
        "Snaps components to multiples of step."
    ));
    v.push(doc!(
        "min",
        v2,
        "min(with: Vector2) -> Vector2",
        "Vector2",
        "Component-wise minimum."
    ));
    v.push(doc!(
        "max",
        v2,
        "max(with: Vector2) -> Vector2",
        "Vector2",
        "Component-wise maximum."
    ));
    v.push(doc!(
        "aspect",
        v2,
        "aspect() -> float",
        "float",
        "Returns ratio of width to height (x / y)."
    ));
    v.push(doc!(
        "lerp",
        v2,
        "lerp(to: Vector2, weight: float) -> Vector2",
        "Vector2",
        "Linearly interpolates to target."
    ));
    v.push(doc!(
        "slerp",
        v2,
        "slerp(to: Vector2, weight: float) -> Vector2",
        "Vector2",
        "Spherical linear interpolation."
    ));
    v.push(doc!(
        "move_toward",
        v2,
        "move_toward(to: Vector2, delta: float) -> Vector2",
        "Vector2",
        "Moves toward target without overshooting."
    ));
    v.push(doc!(
        "slide",
        v2,
        "slide(normal: Vector2) -> Vector2",
        "Vector2",
        "Slides vector along a plane normal."
    ));
    v.push(doc!(
        "bounce",
        v2,
        "bounce(normal: Vector2) -> Vector2",
        "Vector2",
        "Bounces vector off surface normal."
    ));
    v.push(doc!(
        "reflect",
        v2,
        "reflect(normal: Vector2) -> Vector2",
        "Vector2",
        "Reflects vector off surface normal."
    ));

    // =========================================================================
    // 6. Vector3 Methods (~35 entries)
    // =========================================================================
    let v3 = Some("Vector3");
    v.push(doc!(
        "length",
        v3,
        "length() -> float",
        "float",
        "Returns magnitude of vector."
    ));
    v.push(doc!(
        "length_squared",
        v3,
        "length_squared() -> float",
        "float",
        "Returns squared magnitude."
    ));
    v.push(doc!(
        "normalized",
        v3,
        "normalized() -> Vector3",
        "Vector3",
        "Returns unit vector."
    ));
    v.push(doc!(
        "is_normalized",
        v3,
        "is_normalized() -> bool",
        "bool",
        "Returns true if vector length is approx 1.0."
    ));
    v.push(doc!(
        "distance_to",
        v3,
        "distance_to(to: Vector3) -> float",
        "float",
        "Returns Euclidean distance to target."
    ));
    v.push(doc!(
        "distance_squared_to",
        v3,
        "distance_squared_to(to: Vector3) -> float",
        "float",
        "Returns squared Euclidean distance."
    ));
    v.push(doc!(
        "direction_to",
        v3,
        "direction_to(to: Vector3) -> Vector3",
        "Vector3",
        "Returns normalized direction toward to."
    ));
    v.push(doc!(
        "dot",
        v3,
        "dot(with: Vector3) -> float",
        "float",
        "Returns dot product."
    ));
    v.push(doc!(
        "cross",
        v3,
        "cross(with: Vector3) -> Vector3",
        "Vector3",
        "Returns 3D cross product vector."
    ));
    v.push(doc!(
        "angle_to",
        v3,
        "angle_to(to: Vector3) -> float",
        "float",
        "Returns angle to target vector in radians."
    ));
    v.push(doc!(
        "signed_angle_to",
        v3,
        "signed_angle_to(to: Vector3, axis: Vector3) -> float",
        "float",
        "Returns signed angle around axis."
    ));
    v.push(doc!(
        "rotated",
        v3,
        "rotated(axis: Vector3, angle: float) -> Vector3",
        "Vector3",
        "Rotates around axis by angle radians."
    ));
    v.push(doc!(
        "lerp",
        v3,
        "lerp(to: Vector3, weight: float) -> Vector3",
        "Vector3",
        "Linearly interpolates toward target."
    ));
    v.push(doc!(
        "slerp",
        v3,
        "slerp(to: Vector3, weight: float) -> Vector3",
        "Vector3",
        "Spherically interpolates toward target."
    ));
    v.push(doc!(
        "cubic_interpolate",
        v3,
        "cubic_interpolate(b: Vector3, pre: Vector3, post: Vector3, weight: float) -> Vector3",
        "Vector3",
        "Cubic spline interpolation."
    ));
    v.push(doc!(
        "move_toward",
        v3,
        "move_toward(to: Vector3, delta: float) -> Vector3",
        "Vector3",
        "Moves toward target without overshooting."
    ));
    v.push(doc!(
        "slide",
        v3,
        "slide(normal: Vector3) -> Vector3",
        "Vector3",
        "Slides vector along plane normal."
    ));
    v.push(doc!(
        "bounce",
        v3,
        "bounce(normal: Vector3) -> Vector3",
        "Vector3",
        "Bounces vector off surface normal."
    ));
    v.push(doc!(
        "reflect",
        v3,
        "reflect(normal: Vector3) -> Vector3",
        "Vector3",
        "Reflects vector off surface normal."
    ));
    v.push(doc!(
        "project",
        v3,
        "project(b: Vector3) -> Vector3",
        "Vector3",
        "Projects vector onto vector b."
    ));
    v.push(doc!(
        "limit_length",
        v3,
        "limit_length(length: float = 1.0) -> Vector3",
        "Vector3",
        "Limits vector length to maximum length."
    ));
    v.push(doc!(
        "snapped",
        v3,
        "snapped(step: Vector3) -> Vector3",
        "Vector3",
        "Snaps components to multiples of step."
    ));
    v.push(doc!(
        "abs",
        v3,
        "abs() -> Vector3",
        "Vector3",
        "Returns absolute component vector."
    ));
    v.push(doc!(
        "floor",
        v3,
        "floor() -> Vector3",
        "Vector3",
        "Rounds components downward."
    ));
    v.push(doc!(
        "ceil",
        v3,
        "ceil() -> Vector3",
        "Vector3",
        "Rounds components upward."
    ));
    v.push(doc!(
        "round",
        v3,
        "round() -> Vector3",
        "Vector3",
        "Rounds components to nearest integers."
    ));
    v.push(doc!(
        "clamp",
        v3,
        "clamp(min: Vector3, max: Vector3) -> Vector3",
        "Vector3",
        "Clamps components between min and max."
    ));
    v.push(doc!(
        "min",
        v3,
        "min(with: Vector3) -> Vector3",
        "Vector3",
        "Component-wise minimum."
    ));
    v.push(doc!(
        "max",
        v3,
        "max(with: Vector3) -> Vector3",
        "Vector3",
        "Component-wise maximum."
    ));
    v.push(doc!(
        "octahedron_encode",
        v3,
        "octahedron_encode() -> Vector2",
        "Vector2",
        "Encodes normalized normal into octahedron UV."
    ));
    v.push(doc!(
        "octahedron_decode",
        v3,
        "octahedron_decode(uv: Vector2) -> Vector3",
        "Vector3",
        "Decodes octahedron UV to unit normal."
    ));
    v.push(doc!(
        "inverse",
        v3,
        "inverse() -> Vector3",
        "Vector3",
        "Component-wise reciprocal 1 / v."
    ));
    v.push(doc!(
        "is_equal_approx",
        v3,
        "is_equal_approx(to: Vector3) -> bool",
        "bool",
        "Returns true if components are approx equal."
    ));
    v.push(doc!(
        "is_zero_approx",
        v3,
        "is_zero_approx() -> bool",
        "bool",
        "Returns true if vector is approx zero."
    ));
    v.push(doc!(
        "is_finite",
        v3,
        "is_finite() -> bool",
        "bool",
        "Returns true if all components are finite."
    ));

    // =========================================================================
    // 7. Vector4, Color, Rect2, Transforms, Basis, Quat, Plane, AABB (~110 entries)
    // =========================================================================
    let v4 = Some("Vector4");
    v.push(doc!(
        "length",
        v4,
        "length() -> float",
        "float",
        "Returns magnitude of 4D vector."
    ));
    v.push(doc!(
        "length_squared",
        v4,
        "length_squared() -> float",
        "float",
        "Returns squared magnitude."
    ));
    v.push(doc!(
        "normalized",
        v4,
        "normalized() -> Vector4",
        "Vector4",
        "Returns unit 4D vector."
    ));
    v.push(doc!(
        "dot",
        v4,
        "dot(with: Vector4) -> float",
        "float",
        "Dot product of 4D vectors."
    ));
    v.push(doc!(
        "direction_to",
        v4,
        "direction_to(to: Vector4) -> Vector4",
        "Vector4",
        "Normalized direction toward to."
    ));
    v.push(doc!(
        "distance_to",
        v4,
        "distance_to(to: Vector4) -> float",
        "float",
        "Euclidean distance to to."
    ));
    v.push(doc!(
        "lerp",
        v4,
        "lerp(to: Vector4, weight: float) -> Vector4",
        "Vector4",
        "Linear interpolation."
    ));
    v.push(doc!(
        "abs",
        v4,
        "abs() -> Vector4",
        "Vector4",
        "Component-wise absolute values."
    ));
    v.push(doc!(
        "floor",
        v4,
        "floor() -> Vector4",
        "Vector4",
        "Rounds components downward."
    ));
    v.push(doc!(
        "clamp",
        v4,
        "clamp(min: Vector4, max: Vector4) -> Vector4",
        "Vector4",
        "Clamps components between min and max."
    ));

    let clr = Some("Color");
    v.push(doc!(
        "lightened",
        clr,
        "lightened(amount: float) -> Color",
        "Color",
        "Returns lightened color."
    ));
    v.push(doc!(
        "darkened",
        clr,
        "darkened(amount: float) -> Color",
        "Color",
        "Returns darkened color."
    ));
    v.push(doc!(
        "inverted",
        clr,
        "inverted() -> Color",
        "Color",
        "Inverts RGB components."
    ));
    v.push(doc!(
        "lerp",
        clr,
        "lerp(to: Color, weight: float) -> Color",
        "Color",
        "Linear interpolation of RGBA components."
    ));
    v.push(doc!(
        "to_html",
        clr,
        "to_html(with_alpha: bool = true) -> String",
        "String",
        "Converts color to hex HTML string."
    ));
    v.push(doc!(
        "to_argb32",
        clr,
        "to_argb32() -> int",
        "int",
        "Returns 32-bit ARGB integer."
    ));
    v.push(doc!(
        "to_rgba32",
        clr,
        "to_rgba32() -> int",
        "int",
        "Returns 32-bit RGBA integer."
    ));
    v.push(doc!(
        "to_abgr32",
        clr,
        "to_abgr32() -> int",
        "int",
        "Returns 32-bit ABGR integer."
    ));
    v.push(doc!(
        "from_hsv",
        clr,
        "from_hsv(h: float, s: float, v: float, alpha: float = 1.0) -> Color",
        "Color",
        "Constructs color from HSV channels."
    ));
    v.push(doc!(
        "to_hsv",
        clr,
        "to_hsv() -> Vector4",
        "Vector4",
        "Extracts HSV and alpha channels."
    ));
    v.push(doc!(
        "srgb_to_linear",
        clr,
        "srgb_to_linear() -> Color",
        "Color",
        "Converts sRGB color space to linear space."
    ));
    v.push(doc!(
        "linear_to_srgb",
        clr,
        "linear_to_srgb() -> Color",
        "Color",
        "Converts linear color space to sRGB."
    ));
    v.push(doc!(
        "blend",
        clr,
        "blend(over: Color) -> Color",
        "Color",
        "Blends another color over this color."
    ));
    v.push(doc!(
        "clamp",
        clr,
        "clamp(min: Color = Color(0,0,0,0), max: Color = Color(1,1,1,1)) -> Color",
        "Color",
        "Clamps color channels."
    ));
    v.push(doc!(
        "get_luminance",
        clr,
        "get_luminance() -> float",
        "float",
        "Returns relative perceptual luminance."
    ));

    let r2 = Some("Rect2");
    v.push(doc!(
        "intersects",
        r2,
        "intersects(b: Rect2, include_borders: bool = false) -> bool",
        "bool",
        "Returns true if rectangles overlap."
    ));
    v.push(doc!(
        "encloses",
        r2,
        "encloses(b: Rect2) -> bool",
        "bool",
        "Returns true if rectangle encloses b."
    ));
    v.push(doc!(
        "has_point",
        r2,
        "has_point(point: Vector2) -> bool",
        "bool",
        "Returns true if point is inside rectangle."
    ));
    v.push(doc!(
        "expand",
        r2,
        "expand(to: Vector2) -> Rect2",
        "Rect2",
        "Returns bounding rectangle enclosing to point."
    ));
    v.push(doc!(
        "grow",
        r2,
        "grow(amount: float) -> Rect2",
        "Rect2",
        "Expands all sides by amount."
    ));
    v.push(doc!(
        "grow_side",
        r2,
        "grow_side(side: int, amount: float) -> Rect2",
        "Rect2",
        "Expands specific side by amount."
    ));
    v.push(doc!(
        "grow_individual",
        r2,
        "grow_individual(left: float, top: float, right: float, bottom: float) -> Rect2",
        "Rect2",
        "Expands individual sides."
    ));
    v.push(doc!(
        "merge",
        r2,
        "merge(b: Rect2) -> Rect2",
        "Rect2",
        "Returns union bounding box."
    ));
    v.push(doc!(
        "intersection",
        r2,
        "intersection(b: Rect2) -> Rect2",
        "Rect2",
        "Returns overlapping intersection rectangle."
    ));
    v.push(doc!(
        "abs",
        r2,
        "abs() -> Rect2",
        "Rect2",
        "Returns rectangle with non-negative size."
    ));
    v.push(doc!(
        "get_area",
        r2,
        "get_area() -> float",
        "float",
        "Returns width * height."
    ));
    v.push(doc!(
        "get_center",
        r2,
        "get_center() -> Vector2",
        "Vector2",
        "Returns center position of rectangle."
    ));

    let t2 = Some("Transform2D");
    v.push(doc!(
        "inverse",
        t2,
        "inverse() -> Transform2D",
        "Transform2D",
        "Returns inverse transform."
    ));
    v.push(doc!(
        "affine_inverse",
        t2,
        "affine_inverse() -> Transform2D",
        "Transform2D",
        "Returns affine inverse."
    ));
    v.push(doc!(
        "rotated",
        t2,
        "rotated(angle: float) -> Transform2D",
        "Transform2D",
        "Returns rotated transform."
    ));
    v.push(doc!(
        "scaled",
        t2,
        "scaled(scale: Vector2) -> Transform2D",
        "Transform2D",
        "Returns scaled transform."
    ));
    v.push(doc!(
        "translated",
        t2,
        "translated(offset: Vector2) -> Transform2D",
        "Transform2D",
        "Returns translated transform."
    ));
    v.push(doc!(
        "orthonormalized",
        t2,
        "orthonormalized() -> Transform2D",
        "Transform2D",
        "Orthonormalizes basis vectors."
    ));
    v.push(doc!(
        "interpolate_with",
        t2,
        "interpolate_with(xform: Transform2D, weight: float) -> Transform2D",
        "Transform2D",
        "Transform interpolation."
    ));
    v.push(doc!(
        "looking_at",
        t2,
        "looking_at(target: Vector2) -> Transform2D",
        "Transform2D",
        "Transforms facing target point."
    ));
    v.push(doc!(
        "get_rotation",
        t2,
        "get_rotation() -> float",
        "float",
        "Extracts rotation angle."
    ));
    v.push(doc!(
        "get_scale",
        t2,
        "get_scale() -> Vector2",
        "Vector2",
        "Extracts scale factor."
    ));

    let t3 = Some("Transform3D");
    v.push(doc!(
        "inverse",
        t3,
        "inverse() -> Transform3D",
        "Transform3D",
        "Returns inverse transform."
    ));
    v.push(doc!(
        "affine_inverse",
        t3,
        "affine_inverse() -> Transform3D",
        "Transform3D",
        "Returns affine inverse transform."
    ));
    v.push(doc!(
        "orthonormalized",
        t3,
        "orthonormalized() -> Transform3D",
        "Transform3D",
        "Orthonormalizes basis."
    ));
    v.push(doc!(
        "rotated",
        t3,
        "rotated(axis: Vector3, angle: float) -> Transform3D",
        "Transform3D",
        "Rotates around axis."
    ));
    v.push(doc!(
        "scaled",
        t3,
        "scaled(scale: Vector3) -> Transform3D",
        "Transform3D",
        "Scales transform."
    ));
    v.push(doc!(
        "translated",
        t3,
        "translated(offset: Vector3) -> Transform3D",
        "Transform3D",
        "Translates transform origin."
    ));
    v.push(doc!(
        "looking_at",
        t3,
        "looking_at(target: Vector3, up: Vector3 = Vector3(0,1,0)) -> Transform3D",
        "Transform3D",
        "Transforms facing target point."
    ));
    v.push(doc!(
        "interpolate_with",
        t3,
        "interpolate_with(xform: Transform3D, weight: float) -> Transform3D",
        "Transform3D",
        "Transform interpolation."
    ));
    v.push(doc!(
        "origin",
        t3,
        "origin() -> Vector3",
        "Vector3",
        "Returns origin translation vector."
    ));
    v.push(doc!(
        "basis",
        t3,
        "basis() -> Basis",
        "Basis",
        "Returns rotation and scale basis."
    ));

    let bas = Some("Basis");
    v.push(doc!(
        "inverse",
        bas,
        "inverse() -> Basis",
        "Basis",
        "Returns inverse matrix."
    ));
    v.push(doc!(
        "transposed",
        bas,
        "transposed() -> Basis",
        "Basis",
        "Returns transposed matrix."
    ));
    v.push(doc!(
        "determinant",
        bas,
        "determinant() -> float",
        "float",
        "Returns matrix determinant."
    ));
    v.push(doc!(
        "orthonormalized",
        bas,
        "orthonormalized() -> Basis",
        "Basis",
        "Orthonormalizes basis columns via Gram-Schmidt."
    ));
    v.push(doc!(
        "is_orthogonal",
        bas,
        "is_orthogonal() -> bool",
        "bool",
        "Returns true if basis is orthogonal."
    ));
    v.push(doc!(
        "is_diagonal",
        bas,
        "is_diagonal() -> bool",
        "bool",
        "Returns true if matrix is diagonal."
    ));
    v.push(doc!(
        "is_conformal",
        bas,
        "is_conformal() -> bool",
        "bool",
        "Returns true if basis preserves angles."
    ));
    v.push(doc!(
        "slerp",
        bas,
        "slerp(target: Basis, weight: float) -> Basis",
        "Basis",
        "Spherical interpolation of orientation."
    ));
    v.push(doc!(
        "get_euler",
        bas,
        "get_euler(order: int = 2) -> Vector3",
        "Vector3",
        "Extracts Euler angles."
    ));
    v.push(doc!(
        "get_scale",
        bas,
        "get_scale() -> Vector3",
        "Vector3",
        "Extracts basis column lengths as scale."
    ));
    v.push(doc!(
        "get_rotation_quaternion",
        bas,
        "get_rotation_quaternion() -> Quaternion",
        "Quaternion",
        "Extracts rotation as quaternion."
    ));
    v.push(doc!(
        "looking_at",
        bas,
        "looking_at(target: Vector3, up: Vector3 = Vector3(0,1,0)) -> Basis",
        "Basis",
        "Constructs basis facing target."
    ));

    let quat = Some("Quaternion");
    v.push(doc!(
        "length",
        quat,
        "length() -> float",
        "float",
        "Returns magnitude of quaternion."
    ));
    v.push(doc!(
        "length_squared",
        quat,
        "length_squared() -> float",
        "float",
        "Returns squared magnitude."
    ));
    v.push(doc!(
        "normalized",
        quat,
        "normalized() -> Quaternion",
        "Quaternion",
        "Returns unit quaternion."
    ));
    v.push(doc!(
        "is_normalized",
        quat,
        "is_normalized() -> bool",
        "bool",
        "Returns true if magnitude is approx 1.0."
    ));
    v.push(doc!(
        "inverse",
        quat,
        "inverse() -> Quaternion",
        "Quaternion",
        "Returns conjugate inverse."
    ));
    v.push(doc!(
        "log",
        quat,
        "log() -> Quaternion",
        "Quaternion",
        "Returns quaternion natural logarithm."
    ));
    v.push(doc!(
        "exp",
        quat,
        "exp() -> Quaternion",
        "Quaternion",
        "Returns quaternion exponential."
    ));
    v.push(doc!(
        "angle_to",
        quat,
        "angle_to(to: Quaternion) -> float",
        "float",
        "Returns angle between rotations in radians."
    ));
    v.push(doc!(
        "dot",
        quat,
        "dot(b: Quaternion) -> float",
        "float",
        "Dot product of quaternions."
    ));
    v.push(doc!(
        "slerp",
        quat,
        "slerp(to: Quaternion, weight: float) -> Quaternion",
        "Quaternion",
        "Spherical linear interpolation."
    ));
    v.push(doc!("spherical_cubic_interpolate", quat, "spherical_cubic_interpolate(b: Quaternion, pre: Quaternion, post: Quaternion, weight: float) -> Quaternion", "Quaternion", "Spherical cubic interpolation."));
    v.push(doc!(
        "get_euler",
        quat,
        "get_euler(order: int = 2) -> Vector3",
        "Vector3",
        "Extracts Euler angles in radians."
    ));
    v.push(doc!(
        "get_angle",
        quat,
        "get_angle() -> float",
        "float",
        "Returns rotation angle in radians."
    ));
    v.push(doc!(
        "get_axis",
        quat,
        "get_axis() -> Vector3",
        "Vector3",
        "Returns rotation axis."
    ));
    v.push(doc!(
        "is_finite",
        quat,
        "is_finite() -> bool",
        "bool",
        "Returns true if all components are finite."
    ));

    let pl = Some("Plane");
    v.push(doc!(
        "normalized",
        pl,
        "normalized() -> Plane",
        "Plane",
        "Returns plane with normalized normal."
    ));
    v.push(doc!(
        "distance_to",
        pl,
        "distance_to(point: Vector3) -> float",
        "float",
        "Signed distance from plane to point."
    ));
    v.push(doc!(
        "has_point",
        pl,
        "has_point(point: Vector3, tolerance: float = 0.00001) -> bool",
        "bool",
        "Returns true if point lies on plane."
    ));
    v.push(doc!(
        "project",
        pl,
        "project(point: Vector3) -> Vector3",
        "Vector3",
        "Projects point orthogonally onto plane."
    ));
    v.push(doc!(
        "intersects_ray",
        pl,
        "intersects_ray(from: Vector3, dir: Vector3) -> Variant",
        "Variant",
        "Finds intersection point with ray."
    ));
    v.push(doc!(
        "intersects_segment",
        pl,
        "intersects_segment(begin: Vector3, end: Vector3) -> Variant",
        "Variant",
        "Finds intersection point with line segment."
    ));
    v.push(doc!(
        "is_equal_approx",
        pl,
        "is_equal_approx(to_plane: Plane) -> bool",
        "bool",
        "Returns true if planes are approximately equal."
    ));
    v.push(doc!(
        "is_finite",
        pl,
        "is_finite() -> bool",
        "bool",
        "Returns true if plane components are finite."
    ));

    let aabb = Some("AABB");
    v.push(doc!(
        "abs",
        aabb,
        "abs() -> AABB",
        "AABB",
        "Returns AABB with non-negative size."
    ));
    v.push(doc!(
        "get_area",
        aabb,
        "get_area() -> float",
        "float",
        "Surface area of AABB."
    ));
    v.push(doc!(
        "get_volume",
        aabb,
        "get_volume() -> float",
        "float",
        "Volume of AABB."
    ));
    v.push(doc!(
        "has_point",
        aabb,
        "has_point(point: Vector3) -> bool",
        "bool",
        "Returns true if point is inside box."
    ));
    v.push(doc!(
        "has_volume",
        aabb,
        "has_volume() -> bool",
        "bool",
        "Returns true if box has positive volume."
    ));
    v.push(doc!(
        "intersects",
        aabb,
        "intersects(b: AABB) -> bool",
        "bool",
        "Returns true if bounding boxes overlap."
    ));
    v.push(doc!(
        "encloses",
        aabb,
        "encloses(b: AABB) -> bool",
        "bool",
        "Returns true if this box completely contains b."
    ));
    v.push(doc!(
        "expand",
        aabb,
        "expand(to_point: Vector3) -> AABB",
        "AABB",
        "Expands box to enclose given point."
    ));
    v.push(doc!(
        "grow",
        aabb,
        "grow(by: float) -> AABB",
        "AABB",
        "Expands all faces outward by distance by."
    ));
    v.push(doc!(
        "merge",
        aabb,
        "merge(with: AABB) -> AABB",
        "AABB",
        "Returns union bounding box."
    ));

    // =========================================================================
    // 8. Node / SceneTree / Object Methods (~50 entries)
    // =========================================================================
    let n = Some("Node");
    v.push(doc!(
        "get_name",
        n,
        "get_name() -> StringName",
        "StringName",
        "Returns name of the node."
    ));
    v.push(doc!(
        "set_name",
        n,
        "set_name(name: String) -> void",
        "void",
        "Sets name of the node."
    ));
    v.push(doc!(
        "get_path",
        n,
        "get_path() -> NodePath",
        "NodePath",
        "Returns absolute tree path of the node."
    ));
    v.push(doc!(
        "get_node",
        n,
        "get_node(path: NodePath) -> Node",
        "Node",
        "Fetches node by relative or absolute path."
    ));
    v.push(doc!(
        "get_node_or_null",
        n,
        "get_node_or_null(path: NodePath) -> Node",
        "Node",
        "Fetches node or returns null if not found."
    ));
    v.push(doc!(
        "has_node",
        n,
        "has_node(path: NodePath) -> bool",
        "bool",
        "Returns true if path exists in scene hierarchy."
    ));
    v.push(doc!(
        "get_parent",
        n,
        "get_parent() -> Node",
        "Node",
        "Returns parent node or null."
    ));
    v.push(doc!(
        "get_children",
        n,
        "get_children(include_internal: bool = false) -> Array",
        "Array",
        "Returns array of child nodes."
    ));
    v.push(doc!(
        "get_child_count",
        n,
        "get_child_count(include_internal: bool = false) -> int",
        "int",
        "Returns number of children."
    ));
    v.push(doc!(
        "get_child",
        n,
        "get_child(idx: int, include_internal: bool = false) -> Node",
        "Node",
        "Returns child at index idx."
    ));
    v.push(doc!(
        "add_child",
        n,
        "add_child(node: Node, force_readable_name: bool = false) -> void",
        "void",
        "Adds a child node."
    ));
    v.push(doc!(
        "remove_child",
        n,
        "remove_child(node: Node) -> void",
        "void",
        "Removes child node."
    ));
    v.push(doc!(
        "queue_free",
        n,
        "queue_free() -> void",
        "void",
        "Queues node for deletion at frame end."
    ));
    v.push(doc!(
        "is_queued_for_deletion",
        n,
        "is_queued_for_deletion() -> bool",
        "bool",
        "Returns true if node is queued to be freed."
    ));
    v.push(doc!(
        "add_to_group",
        n,
        "add_to_group(group: StringName, persistent: bool = false) -> void",
        "void",
        "Adds node to a group."
    ));
    v.push(doc!(
        "remove_from_group",
        n,
        "remove_from_group(group: StringName) -> void",
        "void",
        "Removes node from group."
    ));
    v.push(doc!(
        "is_in_group",
        n,
        "is_in_group(group: StringName) -> bool",
        "bool",
        "Returns true if node is member of group."
    ));
    v.push(doc!(
        "get_groups",
        n,
        "get_groups() -> Array",
        "Array",
        "Returns array of group names."
    ));
    v.push(doc!(
        "set_process",
        n,
        "set_process(enable: bool) -> void",
        "void",
        "Enables or disables _process tick."
    ));
    v.push(doc!(
        "is_processing",
        n,
        "is_processing() -> bool",
        "bool",
        "Returns true if _process is active."
    ));
    v.push(doc!(
        "set_physics_process",
        n,
        "set_physics_process(enable: bool) -> void",
        "void",
        "Enables or disables _physics_process."
    ));
    v.push(doc!(
        "is_physics_processing",
        n,
        "is_physics_processing() -> bool",
        "bool",
        "Returns true if _physics_process is active."
    ));
    v.push(doc!(
        "emit_signal",
        n,
        "emit_signal(signal: StringName, ...args) -> int",
        "int",
        "Emits a signal with variable payload."
    ));
    v.push(doc!(
        "connect",
        n,
        "connect(signal: StringName, callable: Callable, flags: int = 0) -> int",
        "int",
        "Connects signal to callable."
    ));
    v.push(doc!(
        "disconnect",
        n,
        "disconnect(signal: StringName, callable: Callable) -> void",
        "void",
        "Disconnects signal from callable."
    ));
    v.push(doc!(
        "is_connected",
        n,
        "is_connected(signal: StringName, callable: Callable) -> bool",
        "bool",
        "Returns true if connection exists."
    ));
    v.push(doc!(
        "set_meta",
        n,
        "set_meta(name: StringName, value: Variant) -> void",
        "void",
        "Stores metadata on the object."
    ));
    v.push(doc!(
        "get_meta",
        n,
        "get_meta(name: StringName, default: Variant = null) -> Variant",
        "Variant",
        "Retrieves metadata with default fallback."
    ));
    v.push(doc!(
        "has_meta",
        n,
        "has_meta(name: StringName) -> bool",
        "bool",
        "Returns true if metadata key exists."
    ));
    v.push(doc!(
        "remove_meta",
        n,
        "remove_meta(name: StringName) -> void",
        "void",
        "Deletes metadata key."
    ));
    v.push(doc!(
        "get_meta_list",
        n,
        "get_meta_list() -> Array",
        "Array",
        "Returns array of all metadata keys."
    ));
    v.push(doc!(
        "get_class",
        n,
        "get_class() -> String",
        "String",
        "Returns the class inheritance name."
    ));
    v.push(doc!(
        "is_class",
        n,
        "is_class(name: String) -> bool",
        "bool",
        "Returns true if object inherits from class name."
    ));
    v.push(doc!(
        "get_tree",
        n,
        "get_tree() -> SceneTree",
        "SceneTree",
        "Returns the current SceneTree instance."
    ));
    v.push(doc!("create_timer", n, "create_timer(time_sec: float, process_always: bool = true, process_in_physics: bool = false, ignore_time_scale: bool = false) -> SceneTreeTimer", "SceneTreeTimer", "Creates and returns a one-shot countdown timer."));
    v.push(doc!(
        "create_tween",
        n,
        "create_tween() -> Tween",
        "Tween",
        "Creates a tween for animating properties."
    ));
    v.push(doc!(
        "reparent",
        n,
        "reparent(new_parent: Node, keep_global_transform: bool = true) -> void",
        "void",
        "Changes parent node in scene hierarchy."
    ));
    v.push(doc!(
        "duplicate",
        n,
        "duplicate(flags: int = 15) -> Node",
        "Node",
        "Duplicates the node and optionally its children."
    ));
    v.push(doc!(
        "find_child",
        n,
        "find_child(pattern: String, recursive: bool = true, owned: bool = true) -> Node",
        "Node",
        "Finds child by name or pattern."
    ));
    v.push(doc!("find_children", n, "find_children(pattern: String, type: String = \"\", recursive: bool = true, owned: bool = true) -> Array", "Array", "Finds all matching child nodes."));
    v.push(doc!(
        "propagate_call",
        n,
        "propagate_call(method: StringName, args: Array = [], parent_first: bool = false) -> void",
        "void",
        "Calls method recursively on self and all descendants."
    ));
    v.push(doc!(
        "print_tree",
        n,
        "print_tree() -> void",
        "void",
        "Prints node hierarchy to console."
    ));
    v.push(doc!(
        "print_tree_pretty",
        n,
        "print_tree_pretty() -> void",
        "void",
        "Prints pretty ASCII tree."
    ));
    v.push(doc!(
        "get_index",
        n,
        "get_index(include_internal: bool = false) -> int",
        "int",
        "Returns index order among parent's children."
    ));
    v.push(doc!(
        "move_child",
        n,
        "move_child(child_node: Node, to_index: int) -> void",
        "void",
        "Reorders child to new index position."
    ));
    v.push(doc!(
        "raise",
        n,
        "raise() -> void",
        "void",
        "Moves node to top of parent's children."
    ));
    v.push(doc!(
        "set_owner",
        n,
        "set_owner(owner: Node) -> void",
        "void",
        "Sets scene tree owner node for serialization."
    ));
    v.push(doc!(
        "get_owner",
        n,
        "get_owner() -> Node",
        "Node",
        "Returns owner node."
    ));
    v.push(doc!(
        "get_scene_file_path",
        n,
        "get_scene_file_path() -> String",
        "String",
        "Returns instanced scene file path."
    ));
    v.push(doc!(
        "set_scene_file_path",
        n,
        "set_scene_file_path(scene_file_path: String) -> void",
        "void",
        "Sets instanced scene file path."
    ));

    v
});

/// Exposes the static slice of 400+ Godot 4.4 built-in functions & methods.
pub fn builtin_catalog() -> &'static [GdBuiltinDoc] {
    &CATALOG
}

static BUILTIN_NAME_SET: LazyLock<HashSet<&'static str>> =
    LazyLock::new(|| CATALOG.iter().map(|b| b.name.as_str()).collect());

static BUILTIN_BY_NAME: LazyLock<HashMap<&'static str, Vec<&'static GdBuiltinDoc>>> =
    LazyLock::new(|| {
        let mut map: HashMap<&'static str, Vec<&'static GdBuiltinDoc>> =
            HashMap::with_capacity(CATALOG.len());
        for b in CATALOG.iter() {
            map.entry(b.name.as_str()).or_default().push(b);
        }
        map
    });

/// O(1) check whether `name` matches any built-in function or method in [`CATALOG`].
#[inline]
#[must_use]
pub fn is_known_builtin(name: &str) -> bool {
    BUILTIN_NAME_SET.contains(name)
}

/// O(1) lookup for the primary [`GdBuiltinDoc`] entry matching `name`.
#[inline]
#[must_use]
pub fn find_builtin_doc(name: &str) -> Option<&'static GdBuiltinDoc> {
    BUILTIN_BY_NAME
        .get(name)
        .and_then(|entries| entries.first().copied())
}

/// O(1) lookup returning all [`GdBuiltinDoc`] overloads/receivers matching `name`.
#[inline]
#[must_use]
pub fn builtin_docs_for_name(name: &str) -> &'static [&'static GdBuiltinDoc] {
    BUILTIN_BY_NAME.get(name).map_or(&[], Vec::as_slice)
}

/// Evaluates a global built-in function by name.
pub fn eval_global_builtin(
    name: &str,
    args: &[IrValue],
    logs: &mut Vec<String>,
) -> Option<Result<IrValue, String>> {
    use std::sync::atomic::{AtomicU64, Ordering};
    let f = |i| to_f64_arg(args, i);
    let i = |idx| to_i64_arg(args, idx);
    match name {
        "sin" => Some(Ok(IrValue::F64(f(0).sin()))),
        "cos" => Some(Ok(IrValue::F64(f(0).cos()))),
        "tan" => Some(Ok(IrValue::F64(f(0).tan()))),
        "asin" => Some(Ok(IrValue::F64(f(0).asin()))),
        "acos" => Some(Ok(IrValue::F64(f(0).acos()))),
        "atan" => Some(Ok(IrValue::F64(f(0).atan()))),
        "atan2" => Some(Ok(IrValue::F64(f(0).atan2(f(1))))),
        "sinh" => Some(Ok(IrValue::F64(f(0).sinh()))),
        "cosh" => Some(Ok(IrValue::F64(f(0).cosh()))),
        "tanh" => Some(Ok(IrValue::F64(f(0).tanh()))),
        "sqrt" => Some(Ok(IrValue::F64(f(0).sqrt()))),
        "pow" => Some(Ok(IrValue::F64(f(0).powf(f(1))))),
        "exp" => Some(Ok(IrValue::F64(f(0).exp()))),
        "log" => Some(Ok(IrValue::F64(f(0).ln()))),
        "abs" | "absf" => Some(Ok(IrValue::F64(f(0).abs()))),
        "absi" => Some(Ok(IrValue::I64(i(0).wrapping_abs()))),
        "sign" | "signf" => {
            let v = f(0);
            Some(Ok(IrValue::F64(if v > 0.0 {
                1.0
            } else if v < 0.0 {
                -1.0
            } else {
                0.0
            })))
        }
        "signi" => Some(Ok(IrValue::I64(i(0).signum()))),
        "floor" | "floorf" => Some(Ok(IrValue::F64(f(0).floor()))),
        "floori" => Some(Ok(IrValue::I64(f(0).floor() as i64))),
        "ceil" | "ceilf" => Some(Ok(IrValue::F64(f(0).ceil()))),
        "ceili" => Some(Ok(IrValue::I64(f(0).ceil() as i64))),
        "round" | "roundf" => Some(Ok(IrValue::F64(f(0).round()))),
        "roundi" => Some(Ok(IrValue::I64(f(0).round() as i64))),
        "clamp" | "clampf" => Some(Ok(IrValue::F64(f(0).clamp(f(1), f(2))))),
        "clampi" => Some(Ok(IrValue::I64(i(0).clamp(i(1), i(2))))),
        "lerp" | "lerpf" => {
            let (a, b, t) = (f(0), f(1), f(2));
            Some(Ok(IrValue::F64(a + (b - a) * t)))
        }
        "lerp_angle" => {
            let (a, b, t) = (f(0), f(1), f(2));
            let diff = (b - a).rem_euclid(std::f64::consts::TAU);
            let shortest = (2.0 * diff).rem_euclid(std::f64::consts::TAU) - diff;
            Some(Ok(IrValue::F64(a + shortest * t)))
        }
        "inverse_lerp" => {
            let (from, to, weight) = (f(0), f(1), f(2));
            Some(Ok(IrValue::F64(if (to - from).abs() < 1e-15 {
                0.0
            } else {
                (weight - from) / (to - from)
            })))
        }
        "remap" => {
            let (val, istart, istop, ostart, ostop) = (f(0), f(1), f(2), f(3), f(4));
            let t = if (istop - istart).abs() < 1e-15 {
                0.0
            } else {
                (val - istart) / (istop - istart)
            };
            Some(Ok(IrValue::F64(ostart + (ostop - ostart) * t)))
        }
        "smoothstep" => {
            let (from, to, x) = (f(0), f(1), f(2));
            let t = if (to - from).abs() < 1e-15 {
                0.0
            } else {
                ((x - from) / (to - from)).clamp(0.0, 1.0)
            };
            Some(Ok(IrValue::F64(t * t * (3.0 - 2.0 * t))))
        }
        "move_toward" => {
            let (from, to, delta) = (f(0), f(1), f(2));
            Some(Ok(IrValue::F64(if (to - from).abs() <= delta {
                to
            } else {
                from + (to - from).signum() * delta
            })))
        }
        "rotate_toward" => {
            let (from, to, delta) = (f(0), f(1), f(2));
            let diff = b_angle_diff(from, to);
            Some(Ok(IrValue::F64(if diff.abs() <= delta {
                to
            } else {
                from + diff.signum() * delta
            })))
        }
        "snapped" | "snappedf" => {
            let (val, step) = (f(0), f(1));
            Some(Ok(IrValue::F64(if step != 0.0 {
                (val / step).round() * step
            } else {
                val
            })))
        }
        "snappedi" => {
            let (val, step) = (i(0), i(1));
            Some(Ok(IrValue::I64(if step != 0 {
                ((val as f64 / step as f64).round() as i64).wrapping_mul(step)
            } else {
                val
            })))
        }
        "wrap" | "wrapf" => {
            let (val, min, max) = (f(0), f(1), f(2));
            let range = max - min;
            Some(Ok(IrValue::F64(if range != 0.0 {
                min + (val - min).rem_euclid(range)
            } else {
                min
            })))
        }
        "wrapi" => {
            let (val, min, max) = (i(0), i(1), i(2));
            let range = max.wrapping_sub(min);
            Some(Ok(IrValue::I64(if range != 0 {
                min.wrapping_add(val.wrapping_sub(min).wrapping_rem_euclid(range))
            } else {
                min
            })))
        }
        "pingpong" => {
            let (val, len) = (f(0), f(1));
            Some(Ok(IrValue::F64(if len != 0.0 {
                let cycle = 2.0 * len;
                let m = val.rem_euclid(cycle);
                if m < len { m } else { cycle - m }
            } else {
                0.0
            })))
        }
        "fmod" => Some(Ok(IrValue::F64(f(0) % f(1)))),
        "fposmod" => Some(Ok(IrValue::F64(f(0).rem_euclid(f(1))))),
        "posmod" => {
            let b = i(1);
            if b == 0 {
                Some(Err("posmod: division by zero".to_string()))
            } else {
                Some(Ok(IrValue::I64(i(0).wrapping_rem_euclid(b))))
            }
        }
        "deg_to_rad" => Some(Ok(IrValue::F64(f(0).to_radians()))),
        "rad_to_deg" => Some(Ok(IrValue::F64(f(0).to_degrees()))),
        "linear_to_db" => Some(Ok(IrValue::F64(f(0).log10() * 20.0))),
        "db_to_linear" => Some(Ok(IrValue::F64(10.0_f64.powf(f(0) / 20.0)))),
        "is_nan" => Some(Ok(IrValue::Bool(f(0).is_nan()))),
        "is_inf" => Some(Ok(IrValue::Bool(f(0).is_infinite()))),
        "is_finite" => Some(Ok(IrValue::Bool(f(0).is_finite()))),
        "is_zero_approx" => Some(Ok(IrValue::Bool(f(0).abs() < 1e-6))),
        "is_equal_approx" => Some(Ok(IrValue::Bool((f(0) - f(1)).abs() < 1e-6))),
        "min" | "minf" => Some(Ok(IrValue::F64(f(0).min(f(1))))),
        "max" | "maxf" => Some(Ok(IrValue::F64(f(0).max(f(1))))),
        "mini" => Some(Ok(IrValue::I64(i(0).min(i(1))))),
        "maxi" => Some(Ok(IrValue::I64(i(0).max(i(1))))),
        "randi" => {
            static SEED: AtomicU64 = AtomicU64::new(1234567);
            let s = SEED
                .fetch_update(Ordering::Relaxed, Ordering::Relaxed, lcg_next)
                .unwrap_or(0);
            Some(Ok(IrValue::I64(((s >> 32) as i64).abs())))
        }
        "randf" => {
            static SEED: AtomicU64 = AtomicU64::new(7654321);
            let s = SEED
                .fetch_update(Ordering::Relaxed, Ordering::Relaxed, lcg_next)
                .unwrap_or(0);
            Some(Ok(IrValue::F64(((s >> 32) as f64) / (u32::MAX as f64))))
        }
        "randf_range" => Some(Ok(IrValue::F64(f(0) + (f(1) - f(0)) * 0.5))),
        "randi_range" => {
            let (a, b) = (i(0), i(1));
            Some(Ok(IrValue::I64(((a as i128 + b as i128) / 2) as i64)))
        }
        "typeof" => Some(Ok(IrValue::I64(typeof_code(
            args.first().unwrap_or(&IrValue::Nil),
        )))),
        "type_string" => Some(Ok(IrValue::String(type_string(i(0)).to_string()))),
        "str" => Some(Ok(IrValue::String(join_ir_args(args, "")))),
        "int" => Some(Ok(IrValue::I64(i(0)))),
        "float" => Some(Ok(IrValue::F64(f(0)))),
        "bool" => Some(Ok(IrValue::Bool(to_bool_arg(args, 0)))),
        "len" => match args.first() {
            Some(IrValue::String(s)) => Some(Ok(IrValue::I64(s.chars().count() as i64))),
            Some(IrValue::Array(a)) => Some(Ok(IrValue::I64(a.len() as i64))),
            Some(IrValue::Map(m)) => Some(Ok(IrValue::I64(m.len() as i64))),
            _ => Some(Ok(IrValue::I64(0))),
        },
        "range" => {
            let (start, end, step) = match args.len() {
                0 => (0, 0, 1),
                1 => (0, i(0), 1),
                2 => (i(0), i(1), 1),
                _ => (i(0), i(1), i(2).max(1)),
            };
            let count = if end > start {
                ((end - start + step - 1) / step) as usize
            } else {
                0
            };
            let mut arr = Vec::with_capacity(count);
            let mut cur = start;
            while cur < end {
                arr.push(IrValue::I64(cur));
                cur += step;
            }
            Some(Ok(IrValue::Array(arr)))
        }
        "hash" => {
            let s = ir_as_cow_str(args.first().unwrap_or(&IrValue::Nil));
            let mut h: u64 = 5381;
            for b in s.bytes() {
                h = ((h << 5).wrapping_add(h)).wrapping_add(b as u64);
            }
            Some(Ok(IrValue::I64((h & 0x7FFFFFFF) as i64)))
        }
        "prints" => {
            logs.push(join_ir_args(args, " "));
            Some(Ok(IrValue::Nil))
        }
        "printt" => {
            logs.push(join_ir_args(args, "\t"));
            Some(Ok(IrValue::Nil))
        }
        "printerr" | "push_warning" | "push_error" => {
            let mut out = String::with_capacity(name.len() + 3 + args.len() * 8);
            let _ = write!(out, "[{name}] ");
            append_joined_ir_args(&mut out, args, " ");
            logs.push(out);
            Some(Ok(IrValue::Nil))
        }
        "assert" => {
            if to_bool_arg(args, 0) {
                Some(Ok(IrValue::Nil))
            } else {
                let msg = args
                    .get(1)
                    .map_or_else(|| "Assertion failed".to_string(), ir_to_string);
                Some(Err(format!("Assertion failed: {msg}")))
            }
        }
        _ => None,
    }
}

/// Maximum element count accepted by `Array.resize()` to prevent untrusted
/// scripts from triggering OOM aborts (e.g. `arr.resize(1 << 40)`).
pub const MAX_ARRAY_RESIZE_LEN: usize = 1_048_576;

/// Maximum output byte length accepted by `String.repeat()` to prevent untrusted
/// scripts from triggering OOM aborts (e.g. `"a".repeat(1_000_000_000)`).
pub const MAX_STRING_REPEAT_BYTES: usize = 4 * 1024 * 1024;

/// Returns the UTF-8 byte offset of the `char_idx`-th Unicode scalar value in `s`,
/// or `s.len()` when `char_idx` is at or past the end of `s`.
#[inline]
fn char_idx_to_byte(s: &str, char_idx: usize) -> usize {
    s.char_indices()
        .nth(char_idx)
        .map_or(s.len(), |(byte_idx, _)| byte_idx)
}

#[inline]
fn gd_variant_type_rank(val: &IrValue) -> u8 {
    match val {
        IrValue::Nil => 0,
        IrValue::Bool(_) => 1,
        IrValue::I64(_) | IrValue::F64(_) => 2,
        IrValue::String(_) => 3,
        IrValue::Vec2(_) => 4,
        IrValue::Vec3(_) => 5,
        IrValue::Quat(_) => 6,
        IrValue::Color(_) => 7,
        IrValue::NodePath(_) => 8,
        IrValue::ResourcePath(_) => 9,
        IrValue::Array(_) => 10,
        IrValue::Map(_) => 11,
    }
}

#[inline]
fn f64_cmp_canon(a: f64, b: f64) -> std::cmp::Ordering {
    let a = if a == 0.0 { 0.0 } else { a };
    let b = if b == 0.0 { 0.0 } else { b };
    a.total_cmp(&b)
}

#[inline]
fn f32_cmp_canon(a: f32, b: f32) -> std::cmp::Ordering {
    let a = if a == 0.0 { 0.0 } else { a };
    let b = if b == 0.0 { 0.0 } else { b };
    a.total_cmp(&b)
}

#[inline]
fn cmp_f32_slice(a: &[f32], b: &[f32]) -> std::cmp::Ordering {
    for (x, y) in a.iter().zip(b.iter()) {
        let ord = f32_cmp_canon(*x, *y);
        if ord != std::cmp::Ordering::Equal {
            return ord;
        }
    }
    a.len().cmp(&b.len())
}

/// Exact total-order comparison between `i64` and `f64` consistent with
/// `f64_cmp_canon` (`-NaN < -Inf < finite < +Inf < +NaN`, `-0.0 == 0 == +0.0`),
/// avoiding `i64 as f64` precision loss above `2^53` that would break transitivity.
#[inline]
fn cmp_i64_f64(i: i64, f: f64) -> std::cmp::Ordering {
    use std::cmp::Ordering;
    if f.is_nan() {
        return if f.is_sign_negative() {
            Ordering::Greater
        } else {
            Ordering::Less
        };
    }
    if f.is_infinite() {
        return if f.is_sign_negative() {
            Ordering::Greater
        } else {
            Ordering::Less
        };
    }
    const MIN_I64_F64: f64 = i64::MIN as f64;
    const TWO_POW_63_F64: f64 = -(i64::MIN as f64);
    if f < MIN_I64_F64 {
        return Ordering::Greater;
    }
    if f >= TWO_POW_63_F64 {
        return Ordering::Less;
    }
    let f_trunc = f.trunc();
    let fi = f_trunc as i64;
    match i.cmp(&fi) {
        Ordering::Equal => {
            let frac = f - f_trunc;
            if frac > 0.0 {
                Ordering::Less
            } else if frac < 0.0 {
                Ordering::Greater
            } else {
                Ordering::Equal
            }
        }
        ord => ord,
    }
}

/// Deterministic strict-weak total ordering over `IrValue` matching Godot's
/// `Variant` sort order: exact numeric order (with `f64::total_cmp` for
/// `NaN`/`Inf`), lexicographic `String`, and deterministic type rank across
/// heterogeneous variants. Safe for `slice::sort_by` on arbitrary inputs.
pub fn gd_variant_total_cmp(a: &IrValue, b: &IrValue) -> std::cmp::Ordering {
    use std::cmp::Ordering;
    let rank_a = gd_variant_type_rank(a);
    let rank_b = gd_variant_type_rank(b);
    if rank_a != rank_b {
        return rank_a.cmp(&rank_b);
    }
    match (a, b) {
        (IrValue::Nil, IrValue::Nil) => Ordering::Equal,
        (IrValue::Bool(x), IrValue::Bool(y)) => x.cmp(y),
        (IrValue::I64(x), IrValue::I64(y)) => x.cmp(y),
        (IrValue::F64(x), IrValue::F64(y)) => f64_cmp_canon(*x, *y),
        (IrValue::I64(x), IrValue::F64(y)) => cmp_i64_f64(*x, *y),
        (IrValue::F64(x), IrValue::I64(y)) => cmp_i64_f64(*y, *x).reverse(),
        (IrValue::String(x), IrValue::String(y)) => x.cmp(y),
        (IrValue::Vec2(x), IrValue::Vec2(y)) => cmp_f32_slice(x, y),
        (IrValue::Vec3(x), IrValue::Vec3(y)) => cmp_f32_slice(x, y),
        (IrValue::Quat(x), IrValue::Quat(y)) => cmp_f32_slice(x, y),
        (IrValue::Color(x), IrValue::Color(y)) => cmp_f32_slice(x, y),
        (IrValue::NodePath(x), IrValue::NodePath(y)) => x.cmp(y),
        (IrValue::ResourcePath(x), IrValue::ResourcePath(y)) => x.cmp(y),
        (IrValue::Array(x), IrValue::Array(y)) => {
            for (el_a, el_b) in x.iter().zip(y.iter()) {
                let ord = gd_variant_total_cmp(el_a, el_b);
                if ord != Ordering::Equal {
                    return ord;
                }
            }
            x.len().cmp(&y.len())
        }
        (IrValue::Map(x), IrValue::Map(y)) => {
            for ((ka, va), (kb, vb)) in x.iter().zip(y.iter()) {
                let ord = ka.cmp(kb).then_with(|| gd_variant_total_cmp(va, vb));
                if ord != Ordering::Equal {
                    return ord;
                }
            }
            x.len().cmp(&y.len())
        }
        _ => unreachable!("matching gd_variant_type_rank covers every IrValue variant pair"),
    }
}

/// Evaluates a method invocation on an `IrValue` receiver, handling in-place
/// mutating `Array`/`Map` methods before delegating read-only methods to
/// [`eval_method_ref`].
pub fn eval_method(
    receiver: &mut IrValue,
    method: &str,
    args: &[IrValue],
) -> Option<Result<IrValue, String>> {
    match receiver {
        IrValue::Array(arr) => match method {
            "push_back" | "append" => {
                if let Some(v) = args.first() {
                    arr.push(v.clone());
                }
                return Some(Ok(IrValue::Nil));
            }
            "push_front" => {
                if let Some(v) = args.first() {
                    arr.insert(0, v.clone());
                }
                return Some(Ok(IrValue::Nil));
            }
            "append_array" => {
                if let Some(IrValue::Array(other)) = args.first() {
                    arr.extend(other.iter().cloned());
                }
                return Some(Ok(IrValue::Nil));
            }
            "pop_back" => return Some(Ok(arr.pop().unwrap_or(IrValue::Nil))),
            "pop_front" => {
                return Some(Ok(if arr.is_empty() {
                    IrValue::Nil
                } else {
                    arr.remove(0)
                }));
            }
            "pop_at" => {
                let idx = to_i64_arg(args, 0);
                return Some(Ok(if idx >= 0 && (idx as usize) < arr.len() {
                    arr.remove(idx as usize)
                } else {
                    IrValue::Nil
                }));
            }
            "insert" => {
                let idx = to_i64_arg(args, 0).max(0) as usize;
                let val = args.get(1).cloned().unwrap_or(IrValue::Nil);
                if idx <= arr.len() {
                    arr.insert(idx, val);
                } else {
                    arr.push(val);
                }
                return Some(Ok(IrValue::I64(0)));
            }
            "remove_at" => {
                let idx = to_i64_arg(args, 0);
                if idx >= 0 && (idx as usize) < arr.len() {
                    arr.remove(idx as usize);
                }
                return Some(Ok(IrValue::Nil));
            }
            "erase" => {
                if let Some(target) = args.first()
                    && let Some(pos) = arr.iter().position(|x| x == target)
                {
                    arr.remove(pos);
                }
                return Some(Ok(IrValue::Nil));
            }
            "clear" => {
                arr.clear();
                return Some(Ok(IrValue::Nil));
            }
            "reverse" => {
                arr.reverse();
                return Some(Ok(IrValue::Nil));
            }
            "sort" => {
                arr.sort_by(gd_variant_total_cmp);
                return Some(Ok(IrValue::Nil));
            }
            "fill" => {
                let val = args.first().cloned().unwrap_or(IrValue::Nil);
                for it in arr.iter_mut() {
                    *it = val.clone();
                }
                return Some(Ok(IrValue::Nil));
            }
            "resize" => {
                if let Some(IrValue::F64(f)) = args.first()
                    && !f.is_finite()
                {
                    return Some(Err(format!("Array.resize() size {f} must be finite")));
                }
                let raw_size = to_i64_arg(args, 0);
                if raw_size < 0 {
                    return Some(Err(format!(
                        "Array.resize() size {raw_size} must be non-negative"
                    )));
                }
                let new_size = raw_size as usize;
                if new_size > MAX_ARRAY_RESIZE_LEN {
                    return Some(Err(format!(
                        "Array.resize() size {new_size} exceeds maximum allowed length {MAX_ARRAY_RESIZE_LEN}"
                    )));
                }
                arr.resize(new_size, IrValue::Nil);
                return Some(Ok(IrValue::I64(0)));
            }
            _ => {}
        },
        IrValue::Map(m) if map_type_tag(m) != Some("Callable") => match method {
            "erase" => {
                let k = ir_as_cow_str(args.first().unwrap_or(&IrValue::Nil));
                return Some(Ok(IrValue::Bool(m.remove(k.as_ref()).is_some())));
            }
            "clear" => {
                m.clear();
                return Some(Ok(IrValue::Nil));
            }
            "merge" => {
                if let Some(IrValue::Map(other)) = args.first() {
                    let overwrite = to_bool_arg(args, 1);
                    for (k, v) in other {
                        if overwrite || !m.contains_key(k) {
                            m.insert(k.clone(), v.clone());
                        }
                    }
                }
                return Some(Ok(IrValue::Nil));
            }
            _ => {}
        },
        _ => {}
    }
    eval_method_ref(receiver, method, args)
}

/// Evaluates a non-mutating built-in method on a borrowed `IrValue` receiver
/// without cloning the receiver container.
pub fn eval_method_ref(
    receiver: &IrValue,
    method: &str,
    args: &[IrValue],
) -> Option<Result<IrValue, String>> {
    match receiver {
        IrValue::String(s) => match method {
            "length" => Some(Ok(IrValue::I64(s.chars().count() as i64))),
            "is_empty" => Some(Ok(IrValue::Bool(s.is_empty()))),
            "to_upper" => Some(Ok(IrValue::String(s.to_uppercase()))),
            "to_lower" => Some(Ok(IrValue::String(s.to_lowercase()))),
            "capitalize" => {
                let mut out = String::with_capacity(s.len());
                let mut new_word = true;
                let mut wrote_any = false;
                for ch in s.chars() {
                    if ch == '_' || ch.is_whitespace() {
                        new_word = true;
                    } else {
                        if new_word {
                            if wrote_any {
                                out.push(' ');
                            }
                            for uc in ch.to_uppercase() {
                                out.push(uc);
                            }
                            new_word = false;
                            wrote_any = true;
                        } else {
                            out.push(ch);
                        }
                    }
                }
                Some(Ok(IrValue::String(out)))
            }
            "to_snake_case" => {
                let mut out = String::new();
                for (i, ch) in s.chars().enumerate() {
                    if ch.is_uppercase() && i > 0 {
                        out.push('_');
                    }
                    out.push(ch.to_ascii_lowercase());
                }
                Some(Ok(IrValue::String(out)))
            }
            "to_camel_case" => {
                let mut out = String::new();
                let mut cap = false;
                for ch in s.chars() {
                    if ch == '_' {
                        cap = true;
                    } else if cap {
                        out.push(ch.to_ascii_uppercase());
                        cap = false;
                    } else {
                        out.push(ch.to_ascii_lowercase());
                    }
                }
                Some(Ok(IrValue::String(out)))
            }
            "to_pascal_case" => {
                let mut out = String::new();
                let mut cap = true;
                for ch in s.chars() {
                    if ch == '_' {
                        cap = true;
                    } else if cap {
                        out.push(ch.to_ascii_uppercase());
                        cap = false;
                    } else {
                        out.push(ch);
                    }
                }
                Some(Ok(IrValue::String(out)))
            }
            "strip_edges" => Some(Ok(IrValue::String(s.trim().to_string()))),
            "lstrip" => {
                let pat = arg_cow_str(args, 0);
                Some(Ok(IrValue::String(
                    s.trim_start_matches(pat.as_ref()).to_string(),
                )))
            }
            "rstrip" => {
                let pat = arg_cow_str(args, 0);
                Some(Ok(IrValue::String(
                    s.trim_end_matches(pat.as_ref()).to_string(),
                )))
            }
            "trim_prefix" => {
                let pat = arg_cow_str(args, 0);
                Some(Ok(IrValue::String(
                    s.strip_prefix(pat.as_ref()).unwrap_or(s).to_string(),
                )))
            }
            "trim_suffix" => {
                let pat = arg_cow_str(args, 0);
                Some(Ok(IrValue::String(
                    s.strip_suffix(pat.as_ref()).unwrap_or(s).to_string(),
                )))
            }
            "begins_with" => {
                let pat = arg_cow_str(args, 0);
                Some(Ok(IrValue::Bool(s.starts_with(pat.as_ref()))))
            }
            "ends_with" => {
                let pat = arg_cow_str(args, 0);
                Some(Ok(IrValue::Bool(s.ends_with(pat.as_ref()))))
            }
            "contains" => {
                let pat = arg_cow_str(args, 0);
                Some(Ok(IrValue::Bool(s.contains(pat.as_ref()))))
            }
            "find" => {
                let pat = arg_cow_str(args, 0);
                let from_raw = if args.len() > 1 {
                    to_i64_arg(args, 1)
                } else {
                    0
                };
                if from_raw < 0 {
                    return Some(Ok(IrValue::I64(-1)));
                }
                let from = usize::try_from(from_raw).unwrap_or(usize::MAX);
                let Some(from_byte) = (if from == 0 {
                    Some(0)
                } else {
                    s.char_indices()
                        .nth(from)
                        .map(|(b, _)| b)
                        .or_else(|| (s.chars().count() == from).then_some(s.len()))
                }) else {
                    return Some(Ok(IrValue::I64(-1)));
                };
                let idx = s[from_byte..]
                    .find(pat.as_ref())
                    .map(|rel_byte| {
                        let rel_chars = s[from_byte..from_byte + rel_byte].chars().count();
                        (from + rel_chars) as i64
                    })
                    .unwrap_or(-1);
                Some(Ok(IrValue::I64(idx)))
            }
            "rfind" => {
                let pat = arg_cow_str(args, 0);
                let from_raw = if args.len() > 1 {
                    to_i64_arg(args, 1)
                } else {
                    -1
                };
                let haystack = if from_raw < 0 {
                    s.as_str()
                } else {
                    let from = usize::try_from(from_raw).unwrap_or(usize::MAX);
                    let pat_chars = pat.chars().count();
                    let end_byte = char_idx_to_byte(s, from.saturating_add(pat_chars));
                    &s[..end_byte]
                };
                let idx = haystack
                    .rfind(pat.as_ref())
                    .map(|byte_idx| haystack[..byte_idx].chars().count() as i64)
                    .unwrap_or(-1);
                Some(Ok(IrValue::I64(idx)))
            }
            "count" => {
                let pat = arg_cow_str(args, 0);
                let c = if pat.is_empty() {
                    0
                } else {
                    s.matches(pat.as_ref()).count() as i64
                };
                Some(Ok(IrValue::I64(c)))
            }
            "replace" => {
                let what = arg_cow_str(args, 0);
                let forwhat = arg_cow_str(args, 1);
                Some(Ok(IrValue::String(
                    s.replace(what.as_ref(), forwhat.as_ref()),
                )))
            }
            "substr" => {
                let from = usize::try_from(to_i64_arg(args, 0).max(0)).unwrap_or(usize::MAX);
                let len = if args.len() > 1 {
                    to_i64_arg(args, 1)
                } else {
                    -1
                };
                let start_byte = char_idx_to_byte(s, from);
                if start_byte >= s.len() || len == 0 {
                    Some(Ok(IrValue::String(String::new())))
                } else if len < 0 {
                    Some(Ok(IrValue::String(s[start_byte..].to_string())))
                } else {
                    let tail = &s[start_byte..];
                    let take_chars = usize::try_from(len).unwrap_or(usize::MAX);
                    let rel_end = char_idx_to_byte(tail, take_chars);
                    Some(Ok(IrValue::String(tail[..rel_end].to_string())))
                }
            }
            "left" => {
                let raw = to_i64_arg(args, 0);
                let keep = if raw >= 0 {
                    usize::try_from(raw).unwrap_or(usize::MAX)
                } else {
                    let char_len = s.chars().count();
                    let drop = usize::try_from(raw.unsigned_abs()).unwrap_or(usize::MAX);
                    char_len.saturating_sub(drop)
                };
                let end_byte = char_idx_to_byte(s, keep);
                Some(Ok(IrValue::String(s[..end_byte].to_string())))
            }
            "right" => {
                let raw = to_i64_arg(args, 0);
                let char_len = s.chars().count();
                let keep = if raw >= 0 {
                    usize::try_from(raw).unwrap_or(usize::MAX).min(char_len)
                } else {
                    let drop = usize::try_from(raw.unsigned_abs()).unwrap_or(usize::MAX);
                    char_len.saturating_sub(drop)
                };
                let start_byte = char_idx_to_byte(s, char_len - keep);
                Some(Ok(IrValue::String(s[start_byte..].to_string())))
            }
            "split" => {
                let delim = arg_cow_str(args, 0);
                let parts: Vec<IrValue> = if delim.is_empty() {
                    s.chars().map(|c| IrValue::String(c.to_string())).collect()
                } else {
                    s.split(delim.as_ref())
                        .map(|p| IrValue::String(p.to_string()))
                        .collect()
                };
                Some(Ok(IrValue::Array(parts)))
            }
            "join" => {
                let parts = match args.first() {
                    Some(IrValue::Array(arr)) => join_ir_args(arr, s),
                    _ => String::new(),
                };
                Some(Ok(IrValue::String(parts)))
            }
            "repeat" => {
                if let Some(IrValue::F64(f)) = args.first()
                    && !f.is_finite()
                {
                    return Some(Err(format!("String.repeat() count {f} must be finite")));
                }
                let raw_count = to_i64_arg(args, 0);
                if raw_count <= 0 {
                    return Some(Ok(IrValue::String(String::new())));
                }
                let count = usize::try_from(raw_count).unwrap_or(usize::MAX);
                match s.len().checked_mul(count) {
                    Some(total_bytes) if total_bytes <= MAX_STRING_REPEAT_BYTES => {
                        Some(Ok(IrValue::String(s.repeat(count))))
                    }
                    _ => Some(Err(format!(
                        "String.repeat() output size ({} * {count} bytes) exceeds maximum allowed {MAX_STRING_REPEAT_BYTES} bytes",
                        s.len()
                    ))),
                }
            }
            "reverse" => Some(Ok(IrValue::String(s.chars().rev().collect()))),
            "is_valid_int" => Some(Ok(IrValue::Bool(s.trim().parse::<i64>().is_ok()))),
            "is_valid_float" => Some(Ok(IrValue::Bool(s.trim().parse::<f64>().is_ok()))),
            "to_int" => Some(Ok(IrValue::I64(s.trim().parse::<i64>().unwrap_or(0)))),
            "to_float" => Some(Ok(IrValue::F64(s.trim().parse::<f64>().unwrap_or(0.0)))),
            "get_file" => {
                let name = s.rsplit('/').next().unwrap_or(s);
                Some(Ok(IrValue::String(name.to_string())))
            }
            "get_base_dir" => {
                let dir = s.rfind('/').map(|i| &s[..i]).unwrap_or("");
                Some(Ok(IrValue::String(dir.to_string())))
            }
            "get_extension" => {
                let ext = s.rsplit('.').next().unwrap_or("");
                Some(Ok(IrValue::String(ext.to_string())))
            }
            "get_basename" => {
                let base = s.rfind('.').map(|i| &s[..i]).unwrap_or(s);
                Some(Ok(IrValue::String(base.to_string())))
            }
            "path_join" => {
                let file = arg_cow_str(args, 0);
                let joined = format!(
                    "{}/{}",
                    s.trim_end_matches('/'),
                    file.trim_start_matches('/')
                );
                Some(Ok(IrValue::String(joined)))
            }
            _ => None,
        },
        IrValue::Array(arr) => match method {
            "size" => Some(Ok(IrValue::I64(arr.len() as i64))),
            "is_empty" => Some(Ok(IrValue::Bool(arr.is_empty()))),
            "has" => {
                let target = args.first().unwrap_or(&IrValue::Nil);
                Some(Ok(IrValue::Bool(arr.contains(target))))
            }
            "find" => {
                let target = args.first().unwrap_or(&IrValue::Nil);
                let pos = arr
                    .iter()
                    .position(|x| x == target)
                    .map(|i| i as i64)
                    .unwrap_or(-1);
                Some(Ok(IrValue::I64(pos)))
            }
            "rfind" => {
                let target = args.first().unwrap_or(&IrValue::Nil);
                let pos = arr
                    .iter()
                    .rposition(|x| x == target)
                    .map(|i| i as i64)
                    .unwrap_or(-1);
                Some(Ok(IrValue::I64(pos)))
            }
            "count" => {
                let target = args.first().unwrap_or(&IrValue::Nil);
                let c = arr.iter().filter(|&x| x == target).count() as i64;
                Some(Ok(IrValue::I64(c)))
            }
            "slice" => {
                let begin = to_i64_arg(args, 0).max(0) as usize;
                let end = if args.len() > 1 {
                    (to_i64_arg(args, 1) as usize).min(arr.len())
                } else {
                    arr.len()
                };
                if begin >= arr.len() || begin >= end {
                    Some(Ok(IrValue::Array(Vec::new())))
                } else {
                    Some(Ok(IrValue::Array(arr[begin..end].to_vec())))
                }
            }
            "duplicate" => Some(Ok(IrValue::Array(arr.clone()))),
            "min" => {
                let Some(mut best) = arr.first() else {
                    return Some(Ok(IrValue::Nil));
                };
                for it in &arr[1..] {
                    if gd_variant_total_cmp(it, best) == std::cmp::Ordering::Less {
                        best = it;
                    }
                }
                Some(Ok(best.clone()))
            }
            "max" => {
                let Some(mut best) = arr.first() else {
                    return Some(Ok(IrValue::Nil));
                };
                for it in &arr[1..] {
                    if gd_variant_total_cmp(it, best) == std::cmp::Ordering::Greater {
                        best = it;
                    }
                }
                Some(Ok(best.clone()))
            }
            "front" => Some(Ok(arr.first().cloned().unwrap_or(IrValue::Nil))),
            "back" => Some(Ok(arr.last().cloned().unwrap_or(IrValue::Nil))),
            "pick_random" => {
                if arr.is_empty() {
                    Some(Ok(IrValue::Nil))
                } else {
                    Some(Ok(arr[arr.len() / 2].clone()))
                }
            }
            "has_all" => {
                if let Some(IrValue::Array(req)) = args.first() {
                    let all_present = req.iter().all(|r| arr.contains(r));
                    Some(Ok(IrValue::Bool(all_present)))
                } else {
                    Some(Ok(IrValue::Bool(false)))
                }
            }
            _ => None,
        },
        IrValue::Map(m) => {
            // Check if it's a Callable
            if map_type_tag(m) == Some("Callable") {
                match method {
                    "is_valid" => Some(Ok(IrValue::Bool(true))),
                    "bind" => {
                        if let Some(c) = GdCallable::from_ir_value(receiver) {
                            let bound = c.bind(args);
                            Some(Ok(bound.to_ir_value()))
                        } else {
                            Some(Ok(receiver.clone()))
                        }
                    }
                    _ => None,
                }
            } else {
                match method {
                    "size" => Some(Ok(IrValue::I64(m.len() as i64))),
                    "is_empty" => Some(Ok(IrValue::Bool(m.is_empty()))),
                    "has" => {
                        let k = ir_as_cow_str(args.first().unwrap_or(&IrValue::Nil));
                        Some(Ok(IrValue::Bool(m.contains_key(k.as_ref()))))
                    }
                    "has_all" => {
                        if let Some(IrValue::Array(keys)) = args.first() {
                            let all_p = keys
                                .iter()
                                .all(|k| m.contains_key(ir_as_cow_str(k).as_ref()));
                            Some(Ok(IrValue::Bool(all_p)))
                        } else {
                            Some(Ok(IrValue::Bool(false)))
                        }
                    }
                    "get" => {
                        let k = ir_as_cow_str(args.first().unwrap_or(&IrValue::Nil));
                        let found = m.get(k.as_ref()).cloned();
                        Some(Ok(found
                            .or_else(|| args.get(1).cloned())
                            .unwrap_or(IrValue::Nil)))
                    }
                    "keys" => {
                        let ks: Vec<IrValue> =
                            m.keys().map(|k| IrValue::String(k.clone())).collect();
                        Some(Ok(IrValue::Array(ks)))
                    }
                    "values" => {
                        let vs: Vec<IrValue> = m.values().cloned().collect();
                        Some(Ok(IrValue::Array(vs)))
                    }
                    "merged" => {
                        let mut copy = m.clone();
                        if let Some(IrValue::Map(other)) = args.first() {
                            let overwrite = to_bool_arg(args, 1);
                            for (k, v) in other {
                                if overwrite || !copy.contains_key(k) {
                                    copy.insert(k.clone(), v.clone());
                                }
                            }
                        }
                        Some(Ok(IrValue::Map(copy)))
                    }
                    "duplicate" => Some(Ok(IrValue::Map(m.clone()))),
                    "find_key" => {
                        let target = args.first().unwrap_or(&IrValue::Nil);
                        let found = m
                            .iter()
                            .find(|(_, v)| *v == target)
                            .map(|(k, _)| IrValue::String(k.clone()));
                        Some(Ok(found.unwrap_or(IrValue::Nil)))
                    }
                    _ => None,
                }
            }
        }
        IrValue::Vec2(v) => match method {
            "cross" => {
                let o = to_vec2_arg(args, 0);
                Some(Ok(IrValue::F64((v[0] * o[1] - v[1] * o[0]) as f64)))
            }
            "angle" => Some(Ok(IrValue::F64((v[1] as f64).atan2(v[0] as f64)))),
            "rotated" => {
                let (sin, cos) = (to_f64_arg(args, 0) as f32).sin_cos();
                Some(Ok(IrValue::Vec2([
                    v[0] * cos - v[1] * sin,
                    v[0] * sin + v[1] * cos,
                ])))
            }
            "orthogonal" => Some(Ok(IrValue::Vec2([-v[1], v[0]]))),
            "aspect" => Some(Ok(IrValue::F64(if v[1] != 0.0 {
                (v[0] / v[1]) as f64
            } else {
                0.0
            }))),
            _ => eval_vec_method(*v, method, args, to_vec2_arg, IrValue::Vec2),
        },
        IrValue::Vec3(v) => match method {
            "cross" => {
                let o = to_vec3_arg(args, 0);
                Some(Ok(IrValue::Vec3([
                    v[1] * o[2] - v[2] * o[1],
                    v[2] * o[0] - v[0] * o[2],
                    v[0] * o[1] - v[1] * o[0],
                ])))
            }
            _ => eval_vec_method(*v, method, args, to_vec3_arg, IrValue::Vec3),
        },
        IrValue::Color([r, g, b, a]) => match method {
            "lightened" => {
                let amt = to_f64_arg(args, 0) as f32;
                Some(Ok(IrValue::Color([
                    *r + (1.0 - *r) * amt,
                    *g + (1.0 - *g) * amt,
                    *b + (1.0 - *b) * amt,
                    *a,
                ])))
            }
            "darkened" => {
                let amt = to_f64_arg(args, 0) as f32;
                Some(Ok(IrValue::Color([
                    *r * (1.0 - amt),
                    *g * (1.0 - amt),
                    *b * (1.0 - amt),
                    *a,
                ])))
            }
            "inverted" => Some(Ok(IrValue::Color([1.0 - *r, 1.0 - *g, 1.0 - *b, *a]))),
            "to_html" => {
                let hex = format!(
                    "{:02x}{:02x}{:02x}{:02x}",
                    (*r * 255.0) as u8,
                    (*g * 255.0) as u8,
                    (*b * 255.0) as u8,
                    (*a * 255.0) as u8
                );
                Some(Ok(IrValue::String(hex)))
            }
            _ => None,
        },
        _ => None,
    }
}

/// Evaluates Node / SceneTree / Object built-in method calls on a bound `IrNode`.
pub fn eval_node_builtin(
    node: &mut IrNode,
    method: &str,
    args: &[IrValue],
    signals: &mut Vec<(String, Vec<IrValue>)>,
) -> Option<Result<IrValue, String>> {
    match method {
        "get_name" => Some(Ok(IrValue::String(node.name.clone()))),
        "set_name" => {
            if let Some(n) = args.first().map(ir_to_string) {
                node.name = n;
            }
            Some(Ok(IrValue::Nil))
        }
        "get_path" => Some(Ok(IrValue::NodePath(format!("/root/{}", node.name)))),
        "get_class" => Some(Ok(IrValue::String(node.class_name.clone()))),
        "is_class" => {
            let cls = arg_cow_str(args, 0);
            Some(Ok(IrValue::Bool(
                node.class_name == cls.as_ref() || cls == "Node" || cls == "Object",
            )))
        }
        "add_to_group" => {
            let grp = arg_cow_str(args, 0);
            if !node.groups.iter().any(|g| g == grp.as_ref()) {
                node.groups.push(grp.into_owned());
            }
            Some(Ok(IrValue::Nil))
        }
        "remove_from_group" => {
            let grp = arg_cow_str(args, 0);
            node.groups.retain(|g| g != grp.as_ref());
            Some(Ok(IrValue::Nil))
        }
        "is_in_group" => {
            let grp = arg_cow_str(args, 0);
            Some(Ok(IrValue::Bool(
                node.groups.iter().any(|g| g == grp.as_ref()),
            )))
        }
        "get_groups" => {
            let gs: Vec<IrValue> = node
                .groups
                .iter()
                .map(|g| IrValue::String(g.clone()))
                .collect();
            Some(Ok(IrValue::Array(gs)))
        }
        "emit_signal" => {
            let sig_name = args.first().map(ir_to_string).unwrap_or_default();
            let sig_args = if args.len() > 1 {
                args[1..].to_vec()
            } else {
                Vec::new()
            };
            signals.push((sig_name, sig_args));
            Some(Ok(IrValue::Nil))
        }
        "get_node" | "get_node_or_null" => {
            let path = args.first().map(ir_to_string).unwrap_or_default();
            let node_name = path.rsplit('/').next().unwrap_or(&path).to_string();
            let mut map = BTreeMap::new();
            map.insert("__type__".to_string(), IrValue::String("Node".into()));
            map.insert("name".to_string(), IrValue::String(node_name));
            map.insert("path".to_string(), IrValue::String(path));
            Some(Ok(IrValue::Map(map)))
        }
        "get_tree" => {
            let mut map = BTreeMap::new();
            map.insert("__type__".to_string(), IrValue::String("SceneTree".into()));
            Some(Ok(IrValue::Map(map)))
        }
        "create_timer" => {
            let time_sec = to_f64_arg(args, 0);
            let mut map = BTreeMap::new();
            map.insert(
                "__type__".to_string(),
                IrValue::String("SceneTreeTimer".into()),
            );
            map.insert("remaining_sec".to_string(), IrValue::F64(time_sec));
            Some(Ok(IrValue::Map(map)))
        }
        _ => None,
    }
}

// Helpers
#[inline]
fn val_to_f64(val: &IrValue) -> f64 {
    match val {
        IrValue::F64(f) => *f,
        IrValue::I64(i) => *i as f64,
        IrValue::String(s) => s.trim().parse::<f64>().unwrap_or(0.0),
        _ => 0.0,
    }
}

#[inline]
fn to_f64_arg(args: &[IrValue], idx: usize) -> f64 {
    args.get(idx).map_or(0.0, val_to_f64)
}

#[inline]
fn to_i64_arg(args: &[IrValue], idx: usize) -> i64 {
    match args.get(idx) {
        Some(IrValue::I64(i)) => *i,
        Some(IrValue::F64(f)) => *f as i64,
        Some(IrValue::String(s)) => s.trim().parse::<i64>().unwrap_or(0),
        _ => 0,
    }
}

#[inline]
fn to_bool_arg(args: &[IrValue], idx: usize) -> bool {
    match args.get(idx) {
        Some(IrValue::Bool(b)) => *b,
        Some(IrValue::I64(i)) => *i != 0,
        Some(IrValue::F64(f)) => *f != 0.0,
        Some(IrValue::String(s)) => !s.is_empty(),
        _ => false,
    }
}

#[inline]
fn to_vec2_arg(args: &[IrValue], idx: usize) -> [f32; 2] {
    match args.get(idx) {
        Some(IrValue::Vec2(v)) => *v,
        _ => [0.0, 0.0],
    }
}

#[inline]
fn to_vec3_arg(args: &[IrValue], idx: usize) -> [f32; 3] {
    match args.get(idx) {
        Some(IrValue::Vec3(v)) => *v,
        _ => [0.0, 0.0, 0.0],
    }
}

#[inline]
fn arg_cow_str(args: &[IrValue], idx: usize) -> Cow<'_, str> {
    match args.get(idx) {
        Some(v) => ir_as_cow_str(v),
        None => Cow::Borrowed(""),
    }
}

/// Borrows string-typed `IrValue` variants without allocation, formatting others on demand.
#[inline]
pub(crate) fn ir_as_cow_str(val: &IrValue) -> Cow<'_, str> {
    match val {
        IrValue::String(s) => Cow::Borrowed(s.as_str()),
        IrValue::Nil => Cow::Borrowed("null"),
        IrValue::Bool(true) => Cow::Borrowed("true"),
        IrValue::Bool(false) => Cow::Borrowed("false"),
        other => Cow::Owned(ir_to_string(other)),
    }
}

/// Appends the string form of `val` directly into `out` without intermediate `Vec`/`String` allocations.
pub(crate) fn write_ir_string(out: &mut String, val: &IrValue) {
    match val {
        IrValue::String(s) => out.push_str(s),
        IrValue::I64(i) => {
            let _ = write!(out, "{i}");
        }
        IrValue::F64(f) => {
            let _ = write!(out, "{f}");
        }
        IrValue::Bool(b) => out.push_str(if *b { "true" } else { "false" }),
        IrValue::Nil => out.push_str("null"),
        IrValue::Vec2([x, y]) => {
            let _ = write!(out, "Vector2({x}, {y})");
        }
        IrValue::Vec3([x, y, z]) => {
            let _ = write!(out, "Vector3({x}, {y}, {z})");
        }
        IrValue::Color([r, g, b, a]) => {
            let _ = write!(out, "Color({r}, {g}, {b}, {a})");
        }
        IrValue::Array(arr) => {
            out.push('[');
            append_joined_ir_args(out, arr, ", ");
            out.push(']');
        }
        IrValue::Map(m) => {
            if map_type_tag(m) == Some("Callable") {
                out.push_str("Callable(");
                if let Some(method) = m.get("method") {
                    write_ir_string(out, method);
                }
                out.push(')');
            } else {
                out.push('{');
                for (i, (k, v)) in m.iter().enumerate() {
                    if i > 0 {
                        out.push_str(", ");
                    }
                    let _ = write!(out, "\"{k}\": ");
                    write_ir_string(out, v);
                }
                out.push('}');
            }
        }
        other => {
            let _ = write!(out, "{other:?}");
        }
    }
}

pub(crate) fn append_joined_ir_args(out: &mut String, args: &[IrValue], sep: &str) {
    for (i, arg) in args.iter().enumerate() {
        if i > 0 {
            out.push_str(sep);
        }
        write_ir_string(out, arg);
    }
}

pub(crate) fn join_ir_args(args: &[IrValue], sep: &str) -> String {
    let mut out = String::with_capacity(args.len() * 8);
    append_joined_ir_args(&mut out, args, sep);
    out
}

pub fn ir_to_string(val: &IrValue) -> String {
    match val {
        IrValue::String(s) => s.clone(),
        IrValue::Nil => "null".to_owned(),
        IrValue::Bool(b) => (if *b { "true" } else { "false" }).to_owned(),
        _ => {
            let mut out = String::new();
            write_ir_string(&mut out, val);
            out
        }
    }
}

#[inline]
fn lcg_next(v: u64) -> Option<u64> {
    Some(
        v.wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407),
    )
}

fn eval_vec_method<const N: usize>(
    v: [f32; N],
    method: &str,
    args: &[IrValue],
    get_other: fn(&[IrValue], usize) -> [f32; N],
    wrap: fn([f32; N]) -> IrValue,
) -> Option<Result<IrValue, String>> {
    match method {
        "length" => {
            let sq: f64 = v.iter().map(|&c| (c as f64) * (c as f64)).sum();
            Some(Ok(IrValue::F64(sq.sqrt())))
        }
        "length_squared" => {
            let sq: f64 = v.iter().map(|&c| (c as f64) * (c as f64)).sum();
            Some(Ok(IrValue::F64(sq)))
        }
        "normalized" => {
            let sq: f64 = v.iter().map(|&c| (c as f64) * (c as f64)).sum();
            let l = sq.sqrt() as f32;
            let out = if l > 0.0 {
                std::array::from_fn(|i| v[i] / l)
            } else {
                [0.0; N]
            };
            Some(Ok(wrap(out)))
        }
        "distance_to" => {
            let o = get_other(args, 0);
            let sq: f64 = (0..N)
                .map(|i| {
                    let d = (v[i] - o[i]) as f64;
                    d * d
                })
                .sum();
            Some(Ok(IrValue::F64(sq.sqrt())))
        }
        "direction_to" => {
            let o = get_other(args, 0);
            let diff: [f32; N] = std::array::from_fn(|i| o[i] - v[i]);
            let l = diff.iter().map(|&d| d * d).sum::<f32>().sqrt();
            let out = if l > 0.0 {
                std::array::from_fn(|i| diff[i] / l)
            } else {
                [0.0; N]
            };
            Some(Ok(wrap(out)))
        }
        "dot" => {
            let o = get_other(args, 0);
            let sum: f32 = (0..N).map(|i| v[i] * o[i]).sum();
            Some(Ok(IrValue::F64(sum as f64)))
        }
        "lerp" => {
            let o = get_other(args, 0);
            let w = to_f64_arg(args, 1) as f32;
            Some(Ok(wrap(std::array::from_fn(|i| v[i] + (o[i] - v[i]) * w))))
        }
        "move_toward" => {
            let o = get_other(args, 0);
            let delta = to_f64_arg(args, 1) as f32;
            let diff: [f32; N] = std::array::from_fn(|i| o[i] - v[i]);
            let dist = diff.iter().map(|&d| d * d).sum::<f32>().sqrt();
            let out = if dist <= delta || dist == 0.0 {
                o
            } else {
                std::array::from_fn(|i| v[i] + diff[i] / dist * delta)
            };
            Some(Ok(wrap(out)))
        }
        "abs" => Some(Ok(wrap(v.map(f32::abs)))),
        "floor" => Some(Ok(wrap(v.map(f32::floor)))),
        "ceil" => Some(Ok(wrap(v.map(f32::ceil)))),
        "round" => Some(Ok(wrap(v.map(f32::round)))),
        _ => None,
    }
}

fn b_angle_diff(from: f64, to: f64) -> f64 {
    let diff = (to - from).rem_euclid(std::f64::consts::TAU);
    (2.0 * diff).rem_euclid(std::f64::consts::TAU) - diff
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::cmp::Ordering;

    #[test]
    fn gd_variant_total_cmp_satisfies_strict_weak_order_axioms() {
        let neg_nan = f64::from_bits(0xFFF8_0000_0000_0001);
        let pos_nan = f64::NAN;
        let two_pow_53 = 1_i64 << 53;
        let samples = vec![
            IrValue::Nil,
            IrValue::Bool(false),
            IrValue::Bool(true),
            IrValue::F64(neg_nan),
            IrValue::F64(f64::NEG_INFINITY),
            IrValue::F64((i64::MIN as f64) - 4096.0),
            IrValue::I64(i64::MIN),
            IrValue::F64(i64::MIN as f64),
            IrValue::F64(-1.5),
            IrValue::I64(-1),
            IrValue::F64(-0.5),
            IrValue::F64(-0.0),
            IrValue::I64(0),
            IrValue::F64(0.0),
            IrValue::F64(f64::MIN_POSITIVE),
            IrValue::F64(0.5),
            IrValue::I64(1),
            IrValue::I64(two_pow_53),
            IrValue::F64(two_pow_53 as f64),
            IrValue::I64(two_pow_53 + 1),
            IrValue::I64(i64::MAX),
            IrValue::F64(-(i64::MIN as f64)),
            IrValue::F64(f64::INFINITY),
            IrValue::F64(pos_nan),
            IrValue::String("".into()),
            IrValue::String("apple".into()),
            IrValue::String("banana".into()),
            IrValue::Vec2([0.0, f32::NAN]),
            IrValue::Vec2([1.0, -0.0]),
            IrValue::Vec3([0.0, 1.0, 2.0]),
            IrValue::Quat([0.0, 0.0, 0.0, 1.0]),
            IrValue::Color([1.0, 0.0, 0.0, 1.0]),
            IrValue::NodePath("A/B".into()),
            IrValue::ResourcePath("res://a.tres".into()),
            IrValue::Array(vec![IrValue::I64(1)]),
            IrValue::Array(vec![IrValue::I64(1), IrValue::String("a".into())]),
            IrValue::Map(BTreeMap::from([("a".into(), IrValue::I64(1))])),
            IrValue::Map(BTreeMap::from([("b".into(), IrValue::I64(0))])),
        ];

        for a in &samples {
            assert_eq!(gd_variant_total_cmp(a, a), Ordering::Equal);
            for b in &samples {
                let ab = gd_variant_total_cmp(a, b);
                let ba = gd_variant_total_cmp(b, a);
                assert_eq!(ab, ba.reverse(), "antisymmetry failed for {a:?} vs {b:?}");
                for c in &samples {
                    let bc = gd_variant_total_cmp(b, c);
                    let ac = gd_variant_total_cmp(a, c);
                    if ab != Ordering::Greater && bc != Ordering::Greater {
                        assert_ne!(
                            ac,
                            Ordering::Greater,
                            "transitivity failed for {a:?} <= {b:?} <= {c:?}"
                        );
                    }
                    if ab == Ordering::Equal && bc == Ordering::Equal {
                        assert_eq!(
                            ac,
                            Ordering::Equal,
                            "equivalence transitivity failed for {a:?}, {b:?}, {c:?}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn array_sort_min_max_handles_nan_strings_and_mixed_types() {
        // Large array with scattered NaNs forces Rust driftsort through partitioning
        // where partial_cmp().unwrap_or(Equal) previously panicked.
        let mut nan_arr = Vec::with_capacity(128);
        for i in 0..128_i64 {
            if i % 7 == 0 {
                nan_arr.push(IrValue::F64(f64::NAN));
            } else if i % 11 == 0 {
                nan_arr.push(IrValue::F64(f64::from_bits(0xFFF8_0000_0000_0000)));
            } else {
                nan_arr.push(IrValue::F64(((i * 37) % 19 - 9) as f64));
            }
        }
        let mut nan_val = IrValue::Array(nan_arr);
        assert_eq!(
            eval_method(&mut nan_val, "sort", &[]),
            Some(Ok(IrValue::Nil))
        );
        let IrValue::Array(sorted_nans) = &nan_val else {
            unreachable!()
        };
        for pair in sorted_nans.windows(2) {
            assert_ne!(
                gd_variant_total_cmp(&pair[0], &pair[1]),
                Ordering::Greater,
                "unsorted pair: {:?}",
                pair
            );
        }
        let min_val = eval_method_ref(&nan_val, "min", &[]).unwrap().unwrap();
        let max_val = eval_method_ref(&nan_val, "max", &[]).unwrap().unwrap();
        assert_eq!(gd_variant_total_cmp(&min_val, &sorted_nans[0]), Ordering::Equal);
        assert_eq!(
            gd_variant_total_cmp(&max_val, sorted_nans.last().unwrap()),
            Ordering::Equal
        );
        assert!(matches!(min_val, IrValue::F64(v) if v.is_nan() && v.is_sign_negative()));
        assert!(matches!(max_val, IrValue::F64(v) if v.is_nan() && !v.is_sign_negative()));

        // String sorting & min/max parity with Godot
        let mut str_arr = IrValue::Array(vec![
            IrValue::String("cherry".into()),
            IrValue::String("apple".into()),
            IrValue::String("banana".into()),
        ]);
        assert_eq!(
            eval_method_ref(&str_arr, "min", &[]),
            Some(Ok(IrValue::String("apple".into())))
        );
        assert_eq!(
            eval_method_ref(&str_arr, "max", &[]),
            Some(Ok(IrValue::String("cherry".into())))
        );
        assert_eq!(
            eval_method(&mut str_arr, "sort", &[]),
            Some(Ok(IrValue::Nil))
        );
        assert_eq!(
            str_arr,
            IrValue::Array(vec![
                IrValue::String("apple".into()),
                IrValue::String("banana".into()),
                IrValue::String("cherry".into()),
            ])
        );

        // Mixed-type deterministic rank + numeric parity
        let mut mixed = IrValue::Array(vec![
            IrValue::String("z".into()),
            IrValue::F64(1.5),
            IrValue::Nil,
            IrValue::I64(2),
            IrValue::Bool(true),
            IrValue::String("a".into()),
            IrValue::I64(-3),
            IrValue::Bool(false),
        ]);
        assert_eq!(eval_method(&mut mixed, "sort", &[]), Some(Ok(IrValue::Nil)));
        assert_eq!(
            mixed,
            IrValue::Array(vec![
                IrValue::Nil,
                IrValue::Bool(false),
                IrValue::Bool(true),
                IrValue::I64(-3),
                IrValue::F64(1.5),
                IrValue::I64(2),
                IrValue::String("a".into()),
                IrValue::String("z".into()),
            ])
        );
        assert_eq!(eval_method_ref(&mixed, "min", &[]), Some(Ok(IrValue::Nil)));
        assert_eq!(
            eval_method_ref(&mixed, "max", &[]),
            Some(Ok(IrValue::String("z".into())))
        );
    }

    #[test]
    fn array_resize_enforces_bounds_and_preserves_state_on_error() {
        let mut arr = IrValue::Array(vec![IrValue::I64(10), IrValue::I64(20)]);

        // Huge, overflow, negative, and non-finite sizes must return Err without mutating.
        for bad in [
            IrValue::I64(1_i64 << 40),
            IrValue::I64((MAX_ARRAY_RESIZE_LEN as i64) + 1),
            IrValue::I64(i64::MAX),
            IrValue::I64(-1),
            IrValue::I64(i64::MIN),
            IrValue::F64(f64::NAN),
            IrValue::F64(f64::INFINITY),
            IrValue::F64(f64::NEG_INFINITY),
        ] {
            let res = eval_method(&mut arr, "resize", std::slice::from_ref(&bad));
            assert!(
                matches!(res, Some(Err(_))),
                "expected resize({bad:?}) to error, got {res:?}"
            );
            assert_eq!(
                arr,
                IrValue::Array(vec![IrValue::I64(10), IrValue::I64(20)])
            );
        }

        // Valid grow & shrink still work normally.
        assert_eq!(
            eval_method(&mut arr, "resize", &[IrValue::I64(4)]),
            Some(Ok(IrValue::I64(0)))
        );
        assert_eq!(
            arr,
            IrValue::Array(vec![
                IrValue::I64(10),
                IrValue::I64(20),
                IrValue::Nil,
                IrValue::Nil,
            ])
        );
        assert_eq!(
            eval_method(&mut arr, "resize", &[IrValue::I64(0)]),
            Some(Ok(IrValue::I64(0)))
        );
        assert_eq!(arr, IrValue::Array(Vec::new()));
    }

    #[test]
    fn global_integer_builtins_handle_extreme_inputs_without_panic() {
        let mut logs = Vec::new();
        assert_eq!(
            eval_global_builtin("absi", &[IrValue::I64(i64::MIN)], &mut logs),
            Some(Ok(IrValue::I64(i64::MIN)))
        );
        assert!(matches!(
            eval_global_builtin("posmod", &[IrValue::I64(5), IrValue::I64(0)], &mut logs),
            Some(Err(_))
        ));
        assert_eq!(
            eval_global_builtin(
                "posmod",
                &[IrValue::I64(i64::MIN), IrValue::I64(-1)],
                &mut logs
            ),
            Some(Ok(IrValue::I64(0)))
        );
        assert!(matches!(
            eval_global_builtin(
                "wrapi",
                &[IrValue::I64(i64::MIN), IrValue::I64(i64::MIN), IrValue::I64(i64::MAX)],
                &mut logs
            ),
            Some(Ok(IrValue::I64(_)))
        ));
        assert_eq!(
            eval_global_builtin(
                "randi_range",
                &[
                    IrValue::I64(-5_000_000_000_000_000_000),
                    IrValue::I64(5_000_000_000_000_000_000),
                ],
                &mut logs
            ),
            Some(Ok(IrValue::I64(0)))
        );
        assert_eq!(
            eval_global_builtin(
                "randi_range",
                &[IrValue::I64(-2), IrValue::I64(i64::MAX)],
                &mut logs
            ),
            Some(Ok(IrValue::I64(4_611_686_018_427_387_902)))
        );
        assert_eq!(
            eval_global_builtin(
                "randi_range",
                &[IrValue::I64(i64::MIN), IrValue::I64(i64::MAX)],
                &mut logs
            ),
            Some(Ok(IrValue::I64(0)))
        );
        assert_eq!(
            eval_global_builtin(
                "randi_range",
                &[IrValue::I64(i64::MAX), IrValue::I64(i64::MAX)],
                &mut logs
            ),
            Some(Ok(IrValue::I64(i64::MAX)))
        );
        assert_eq!(
            eval_global_builtin(
                "randi_range",
                &[IrValue::I64(i64::MIN), IrValue::I64(i64::MIN)],
                &mut logs
            ),
            Some(Ok(IrValue::I64(i64::MIN)))
        );
    }

    #[test]
    fn string_builtins_multibyte_utf8_char_indexing_and_edge_cases() {
        let hello = IrValue::String("héllo".into());
        let jp = IrValue::String("日本語".into());
        let emoji = IrValue::String("🎮🚀".into());
        let emoji3 = IrValue::String("🎮🚀🎮".into());
        let mut logs = Vec::new();

        // length() and global len() return Unicode scalar counts.
        assert_eq!(eval_method_ref(&hello, "length", &[]), Some(Ok(IrValue::I64(5))));
        assert_eq!(eval_method_ref(&jp, "length", &[]), Some(Ok(IrValue::I64(3))));
        assert_eq!(eval_method_ref(&emoji, "length", &[]), Some(Ok(IrValue::I64(2))));
        assert_eq!(
            eval_global_builtin("len", std::slice::from_ref(&hello), &mut logs),
            Some(Ok(IrValue::I64(5)))
        );
        assert_eq!(
            eval_global_builtin("len", std::slice::from_ref(&emoji), &mut logs),
            Some(Ok(IrValue::I64(2)))
        );

        // left(): positive, negative (Godot 4 drops last |n| chars), zero, OOB, i64::MIN/MAX.
        assert_eq!(
            eval_method_ref(&hello, "left", &[IrValue::I64(2)]),
            Some(Ok(IrValue::String("hé".into())))
        );
        assert_eq!(
            eval_method_ref(&jp, "left", &[IrValue::I64(1)]),
            Some(Ok(IrValue::String("日".into())))
        );
        assert_eq!(
            eval_method_ref(&emoji, "left", &[IrValue::I64(1)]),
            Some(Ok(IrValue::String("🎮".into())))
        );
        assert_eq!(
            eval_method_ref(&hello, "left", &[IrValue::I64(-1)]),
            Some(Ok(IrValue::String("héll".into())))
        );
        assert_eq!(
            eval_method_ref(&hello, "left", &[IrValue::I64(-100)]),
            Some(Ok(IrValue::String(String::new())))
        );
        assert_eq!(
            eval_method_ref(&hello, "left", &[IrValue::I64(i64::MIN)]),
            Some(Ok(IrValue::String(String::new())))
        );
        assert_eq!(
            eval_method_ref(&hello, "left", &[IrValue::I64(i64::MAX)]),
            Some(Ok(IrValue::String("héllo".into())))
        );

        // right(): positive, negative (Godot 4 drops first |n| chars), zero, OOB, i64::MIN/MAX.
        assert_eq!(
            eval_method_ref(&emoji, "right", &[IrValue::I64(1)]),
            Some(Ok(IrValue::String("🚀".into())))
        );
        assert_eq!(
            eval_method_ref(&jp, "right", &[IrValue::I64(2)]),
            Some(Ok(IrValue::String("本語".into())))
        );
        assert_eq!(
            eval_method_ref(&hello, "right", &[IrValue::I64(-2)]),
            Some(Ok(IrValue::String("llo".into())))
        );
        assert_eq!(
            eval_method_ref(&hello, "right", &[IrValue::I64(-100)]),
            Some(Ok(IrValue::String(String::new())))
        );
        assert_eq!(
            eval_method_ref(&hello, "right", &[IrValue::I64(i64::MIN)]),
            Some(Ok(IrValue::String(String::new())))
        );
        assert_eq!(
            eval_method_ref(&hello, "right", &[IrValue::I64(i64::MAX)]),
            Some(Ok(IrValue::String("héllo".into())))
        );

        // substr(): Unicode scalar start & len, negative start/len, OOB, overflow-safe.
        assert_eq!(
            eval_method_ref(&jp, "substr", &[IrValue::I64(0), IrValue::I64(1)]),
            Some(Ok(IrValue::String("日".into())))
        );
        assert_eq!(
            eval_method_ref(&hello, "substr", &[IrValue::I64(1), IrValue::I64(2)]),
            Some(Ok(IrValue::String("él".into())))
        );
        assert_eq!(
            eval_method_ref(&emoji, "substr", &[IrValue::I64(1), IrValue::I64(1)]),
            Some(Ok(IrValue::String("🚀".into())))
        );
        assert_eq!(
            eval_method_ref(&hello, "substr", &[IrValue::I64(1)]),
            Some(Ok(IrValue::String("éllo".into())))
        );
        assert_eq!(
            eval_method_ref(&hello, "substr", &[IrValue::I64(-5), IrValue::I64(2)]),
            Some(Ok(IrValue::String("hé".into())))
        );
        assert_eq!(
            eval_method_ref(&hello, "substr", &[IrValue::I64(100), IrValue::I64(5)]),
            Some(Ok(IrValue::String(String::new())))
        );
        assert_eq!(
            eval_method_ref(&hello, "substr", &[IrValue::I64(1), IrValue::I64(i64::MAX)]),
            Some(Ok(IrValue::String("éllo".into())))
        );
        assert_eq!(
            eval_method_ref(&hello, "substr", &[IrValue::I64(i64::MAX), IrValue::I64(i64::MAX)]),
            Some(Ok(IrValue::String(String::new())))
        );

        // find() / rfind(): return char indices, not UTF-8 byte offsets.
        assert_eq!(
            eval_method_ref(&hello, "find", &[IrValue::String("l".into())]),
            Some(Ok(IrValue::I64(2)))
        );
        assert_eq!(
            eval_method_ref(&hello, "find", &[IrValue::String("l".into()), IrValue::I64(3)]),
            Some(Ok(IrValue::I64(3)))
        );
        assert_eq!(
            eval_method_ref(&hello, "find", &[IrValue::String("l".into()), IrValue::I64(-1)]),
            Some(Ok(IrValue::I64(-1)))
        );
        assert_eq!(
            eval_method_ref(&hello, "find", &[IrValue::String("l".into()), IrValue::I64(99)]),
            Some(Ok(IrValue::I64(-1)))
        );
        assert_eq!(
            eval_method_ref(&emoji, "find", &[IrValue::String("🚀".into())]),
            Some(Ok(IrValue::I64(1)))
        );
        assert_eq!(
            eval_method_ref(&hello, "rfind", &[IrValue::String("l".into())]),
            Some(Ok(IrValue::I64(3)))
        );
        assert_eq!(
            eval_method_ref(&hello, "rfind", &[IrValue::String("l".into()), IrValue::I64(2)]),
            Some(Ok(IrValue::I64(2)))
        );
        assert_eq!(
            eval_method_ref(&emoji3, "rfind", &[IrValue::String("🎮".into())]),
            Some(Ok(IrValue::I64(2)))
        );
    }

    #[test]
    fn string_repeat_enforces_oom_byte_cap() {
        let a = IrValue::String("a".into());
        let emoji = IrValue::String("🚀".into());
        let empty = IrValue::String(String::new());

        // Huge, overflowing, and non-finite counts return clean Err without OOM.
        for bad in [
            IrValue::I64(1_000_000_000),
            IrValue::I64((MAX_STRING_REPEAT_BYTES as i64) + 1),
            IrValue::I64(i64::MAX),
            IrValue::F64(f64::INFINITY),
            IrValue::F64(f64::NEG_INFINITY),
            IrValue::F64(f64::NAN),
        ] {
            assert!(
                matches!(
                    eval_method_ref(&a, "repeat", std::slice::from_ref(&bad)),
                    Some(Err(_))
                ),
                "expected String.repeat({bad:?}) to error"
            );
        }

        // Multi-byte string checks total output bytes (4 bytes/char).
        let over_emoji = (MAX_STRING_REPEAT_BYTES / 4) as i64 + 1;
        assert!(matches!(
            eval_method_ref(&emoji, "repeat", &[IrValue::I64(over_emoji)]),
            Some(Err(_))
        ));

        // Exact cap, small counts, zero, negative, and empty string succeed cleanly.
        assert_eq!(
            eval_method_ref(&a, "repeat", &[IrValue::I64(3)]),
            Some(Ok(IrValue::String("aaa".into())))
        );
        assert_eq!(
            eval_method_ref(&a, "repeat", &[IrValue::I64(0)]),
            Some(Ok(IrValue::String(String::new())))
        );
        assert_eq!(
            eval_method_ref(&a, "repeat", &[IrValue::I64(-10)]),
            Some(Ok(IrValue::String(String::new())))
        );
        assert_eq!(
            eval_method_ref(&empty, "repeat", &[IrValue::I64(1_000_000_000)]),
            Some(Ok(IrValue::String(String::new())))
        );
    }
}
