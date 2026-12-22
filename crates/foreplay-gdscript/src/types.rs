//! Type system, type inference, and runtime type enforcement for GDScript 2.0.
//!
//! Mirrors `GDScriptParser::DataType` (`modules/gdscript/gdscript_parser.h`).

use foreplay_ir::IrValue;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

/// Zero-allocation lookup of the internal `"__type__"` tag inside an [`IrValue::Map`].
#[inline]
pub(crate) fn map_type_tag(map: &BTreeMap<String, IrValue>) -> Option<&str> {
    match map.get("__type__") {
        Some(IrValue::String(s)) => Some(s.as_str()),
        _ => None,
    }
}

/// GDScript 2.0 static type representation.
#[derive(Clone, PartialEq, Eq, Debug, Serialize, Deserialize)]
pub enum GdType {
    Any,
    Void,
    Int,
    Float,
    String,
    Bool,
    Vector2,
    Vector3,
    Vector4,
    Color,
    Callable,
    Array(Box<GdType>),
    Dictionary(Box<GdType>, Box<GdType>),
    Custom(String),
}

impl GdType {
    /// Parses a GDScript type annotation string into a `GdType`, supporting nested
    /// `Array[T]` and `Dictionary[K, V]` generics.
    pub fn parse(s: &str) -> Self {
        let clean = s.trim();
        if clean.is_empty() || clean == "Variant" {
            return Self::Any;
        }
        if clean == "void" {
            return Self::Void;
        }
        if clean == "int" {
            return Self::Int;
        }
        if clean == "float" {
            return Self::Float;
        }
        if clean == "String" || clean == "StringName" || clean == "NodePath" {
            return Self::String;
        }
        if clean == "bool" {
            return Self::Bool;
        }
        if clean == "Vector2" {
            return Self::Vector2;
        }
        if clean == "Vector3" {
            return Self::Vector3;
        }
        if clean == "Vector4" || clean == "Quaternion" {
            return Self::Vector4;
        }
        if clean == "Color" {
            return Self::Color;
        }
        if clean == "Callable" {
            return Self::Callable;
        }

        // Typed array: Array[int], Array[Array[float]], etc.
        if let Some(inner) = clean.strip_prefix("Array[")
            && let Some(end) = inner.rfind(']')
        {
            let elem_str = &inner[..end];
            return Self::Array(Box::new(Self::parse(elem_str)));
        }

        if clean == "Array" {
            return Self::Array(Box::new(Self::Any));
        }

        // Typed dictionary: Dictionary[String, int], Dictionary[String, Array[int]]
        if let Some(inner) = clean.strip_prefix("Dictionary[")
            && let Some(end) = inner.rfind(']')
        {
            let parts = split_top_level_comma(&inner[..end]);
            if parts.len() == 2 {
                return Self::Dictionary(
                    Box::new(Self::parse(parts[0])),
                    Box::new(Self::parse(parts[1])),
                );
            }
        }

        if clean == "Dictionary" {
            return Self::Dictionary(Box::new(Self::Any), Box::new(Self::Any));
        }

        Self::Custom(clean.to_string())
    }

    /// Infers a static `GdType` from a concrete `IrValue` (for `const` and `:=` type inference).
    #[must_use]
    pub fn infer_from_value(val: &IrValue) -> Self {
        match val {
            IrValue::Nil => Self::Any,
            IrValue::Bool(_) => Self::Bool,
            IrValue::I64(_) => Self::Int,
            IrValue::F64(_) => Self::Float,
            IrValue::String(_) | IrValue::NodePath(_) | IrValue::ResourcePath(_) => Self::String,
            IrValue::Vec2(_) => Self::Vector2,
            IrValue::Vec3(_) => Self::Vector3,
            IrValue::Quat(_) => Self::Vector4,
            IrValue::Color(_) => Self::Color,
            IrValue::Array(items) => {
                if items.is_empty() {
                    Self::Array(Box::new(Self::Any))
                } else {
                    let first = Self::infer_from_value(&items[0]);
                    if items
                        .iter()
                        .skip(1)
                        .all(|it| Self::infer_from_value(it) == first)
                    {
                        Self::Array(Box::new(first))
                    } else {
                        Self::Array(Box::new(Self::Any))
                    }
                }
            }
            IrValue::Map(map) => {
                if let Some(ty) = map_type_tag(map) {
                    return if ty == "Callable" {
                        Self::Callable
                    } else {
                        Self::Custom(ty.to_owned())
                    };
                }
                if map.is_empty() {
                    Self::Dictionary(Box::new(Self::String), Box::new(Self::Any))
                } else {
                    let mut iter = map.values();
                    let first = iter.next().map(Self::infer_from_value).unwrap_or(Self::Any);
                    if iter.all(|v| Self::infer_from_value(v) == first) {
                        Self::Dictionary(Box::new(Self::String), Box::new(first))
                    } else {
                        Self::Dictionary(Box::new(Self::String), Box::new(Self::Any))
                    }
                }
            }
        }
    }

    /// Human-readable GDScript type name.
    #[must_use]
    pub fn display_name(&self) -> String {
        match self {
            Self::Any => "Variant".into(),
            Self::Void => "void".into(),
            Self::Int => "int".into(),
            Self::Float => "float".into(),
            Self::String => "String".into(),
            Self::Bool => "bool".into(),
            Self::Vector2 => "Vector2".into(),
            Self::Vector3 => "Vector3".into(),
            Self::Vector4 => "Vector4".into(),
            Self::Color => "Color".into(),
            Self::Callable => "Callable".into(),
            Self::Array(inner) => {
                if matches!(inner.as_ref(), Self::Any) {
                    "Array".into()
                } else {
                    format!("Array[{}]", inner.display_name())
                }
            }
            Self::Dictionary(k, v) => {
                if matches!(k.as_ref(), Self::Any) && matches!(v.as_ref(), Self::Any) {
                    "Dictionary".into()
                } else {
                    format!("Dictionary[{}, {}]", k.display_name(), v.display_name())
                }
            }
            Self::Custom(name) => name.clone(),
        }
    }

    /// Checks whether `val` is compatible with this type without cloning or mutating it.
    #[must_use]
    pub fn is_compatible(&self, val: &IrValue) -> bool {
        match self {
            Self::Any | Self::Void | Self::Bool | Self::Custom(_) => true,
            Self::Int => match val {
                IrValue::I64(_) | IrValue::F64(_) | IrValue::Bool(_) => true,
                IrValue::String(s) => s.trim().parse::<i64>().is_ok(),
                _ => false,
            },
            Self::Float => match val {
                IrValue::F64(_) | IrValue::I64(_) | IrValue::Bool(_) => true,
                IrValue::String(s) => s.trim().parse::<f64>().is_ok(),
                _ => false,
            },
            Self::String => matches!(
                val,
                IrValue::String(_)
                    | IrValue::NodePath(_)
                    | IrValue::ResourcePath(_)
                    | IrValue::I64(_)
                    | IrValue::F64(_)
                    | IrValue::Bool(_)
                    | IrValue::Nil
            ),
            Self::Vector2 => matches!(val, IrValue::Vec2(_)),
            Self::Vector3 => matches!(val, IrValue::Vec3(_)),
            Self::Vector4 => matches!(val, IrValue::Quat(_)),
            Self::Color => matches!(val, IrValue::Color(_)),
            Self::Callable => matches!(val, IrValue::Map(m) if map_type_tag(m) == Some("Callable")),
            Self::Array(elem_ty) => match val {
                IrValue::Array(items) => items.iter().all(|it| elem_ty.is_compatible(it)),
                _ => false,
            },
            Self::Dictionary(key_ty, val_ty) => match val {
                IrValue::Map(map) => map.iter().all(|(k, v)| {
                    let key_ok = match key_ty.as_ref() {
                        Self::Any | Self::String | Self::Bool | Self::Void | Self::Custom(_) => {
                            true
                        }
                        Self::Int => k.trim().parse::<i64>().is_ok(),
                        Self::Float => k.trim().parse::<f64>().is_ok(),
                        _ => false,
                    };
                    key_ok && val_ty.is_compatible(v)
                }),
                _ => false,
            },
        }
    }

    /// Enforces element type on a typed `Array[T]` mutation (such as `append`, `insert`, or `arr[i] = v`).
    pub fn coerce_array_element(&self, elem: IrValue) -> Result<IrValue, String> {
        match self {
            Self::Array(elem_ty) => elem_ty.coerce_value(elem),
            _ => Ok(elem),
        }
    }

    /// Enforces key and value types on a typed `Dictionary[K, V]` mutation (such as `dict[k] = v` or `merge`).
    pub fn coerce_dict_entry(
        &self,
        key: IrValue,
        val: IrValue,
    ) -> Result<(String, IrValue), String> {
        match self {
            Self::Dictionary(key_ty, val_ty) => {
                let coerced_key = coerce_dict_key(key_ty, key)?;
                let coerced_val = val_ty.coerce_value(val)?;
                Ok((coerced_key, coerced_val))
            }
            _ => Ok((key_to_string(&key), val)),
        }
    }

    /// Enforces or coerces an `IrValue` to conform to this type annotation.
    pub fn coerce_value(&self, val: IrValue) -> Result<IrValue, String> {
        match self {
            Self::Any => Ok(val),
            Self::Void => Ok(IrValue::Nil),
            Self::Int => match val {
                IrValue::I64(i) => Ok(IrValue::I64(i)),
                IrValue::F64(f) => Ok(IrValue::I64(f as i64)),
                IrValue::Bool(b) => Ok(IrValue::I64(if b { 1 } else { 0 })),
                IrValue::String(s) => s
                    .trim()
                    .parse::<i64>()
                    .map(IrValue::I64)
                    .map_err(|_| format!("cannot coerce string '{s}' to int")),
                other => Err(format!("expected int, got {other:?}")),
            },
            Self::Float => match val {
                IrValue::F64(f) => Ok(IrValue::F64(f)),
                IrValue::I64(i) => Ok(IrValue::F64(i as f64)),
                IrValue::Bool(b) => Ok(IrValue::F64(if b { 1.0 } else { 0.0 })),
                IrValue::String(s) => s
                    .trim()
                    .parse::<f64>()
                    .map(IrValue::F64)
                    .map_err(|_| format!("cannot coerce string '{s}' to float")),
                other => Err(format!("expected float, got {other:?}")),
            },
            Self::String => match val {
                IrValue::String(s) => Ok(IrValue::String(s)),
                IrValue::NodePath(s) | IrValue::ResourcePath(s) => Ok(IrValue::String(s)),
                IrValue::I64(i) => Ok(IrValue::String(i.to_string())),
                IrValue::F64(f) => Ok(IrValue::String(f.to_string())),
                IrValue::Bool(b) => Ok(IrValue::String(b.to_string())),
                IrValue::Nil => Ok(IrValue::String("null".into())),
                other => Err(format!("expected String, got {other:?}")),
            },
            Self::Bool => match val {
                IrValue::Bool(b) => Ok(IrValue::Bool(b)),
                IrValue::I64(i) => Ok(IrValue::Bool(i != 0)),
                IrValue::F64(f) => Ok(IrValue::Bool(f != 0.0)),
                IrValue::Nil => Ok(IrValue::Bool(false)),
                IrValue::String(s) => Ok(IrValue::Bool(!s.is_empty())),
                _ => Ok(IrValue::Bool(true)),
            },
            Self::Vector2 => match val {
                IrValue::Vec2(v) => Ok(IrValue::Vec2(v)),
                other => Err(format!("expected Vector2, got {other:?}")),
            },
            Self::Vector3 => match val {
                IrValue::Vec3(v) => Ok(IrValue::Vec3(v)),
                other => Err(format!("expected Vector3, got {other:?}")),
            },
            Self::Vector4 => match val {
                IrValue::Quat(q) => Ok(IrValue::Quat(q)),
                other => Err(format!("expected Vector4, got {other:?}")),
            },
            Self::Color => match val {
                IrValue::Color(c) => Ok(IrValue::Color(c)),
                other => Err(format!("expected Color, got {other:?}")),
            },
            Self::Callable => match val {
                IrValue::Map(ref m) if map_type_tag(m) == Some("Callable") => Ok(val),
                other => Err(format!("expected Callable, got {other:?}")),
            },
            Self::Array(elem_type) => match val {
                IrValue::Array(items) => {
                    let mut coerced = Vec::with_capacity(items.len());
                    for item in items {
                        coerced.push(elem_type.coerce_value(item)?);
                    }
                    Ok(IrValue::Array(coerced))
                }
                other => Err(format!("expected Array, got {other:?}")),
            },
            Self::Dictionary(key_type, val_type) => match val {
                IrValue::Map(map) => {
                    let mut coerced = std::collections::BTreeMap::new();
                    for (k, v) in map {
                        let coerced_k = coerce_dict_key(key_type, IrValue::String(k))?;
                        let coerced_v = val_type.coerce_value(v)?;
                        coerced.insert(coerced_k, coerced_v);
                    }
                    Ok(IrValue::Map(coerced))
                }
                other => Err(format!("expected Dictionary, got {other:?}")),
            },
            Self::Custom(_) => Ok(val),
        }
    }
}

fn coerce_dict_key(key_type: &GdType, key: IrValue) -> Result<String, String> {
    let coerced = key_type.coerce_value(key)?;
    Ok(key_to_string(&coerced))
}

fn key_to_string(val: &IrValue) -> String {
    match val {
        IrValue::String(s) | IrValue::NodePath(s) | IrValue::ResourcePath(s) => s.clone(),
        IrValue::I64(i) => i.to_string(),
        IrValue::F64(f) => f.to_string(),
        IrValue::Bool(b) => b.to_string(),
        IrValue::Nil => "null".into(),
        other => format!("{other:?}"),
    }
}

fn split_top_level_comma(s: &str) -> Vec<&str> {
    let mut out = Vec::new();
    let mut depth = 0usize;
    let mut start = 0usize;
    for (idx, ch) in s.char_indices() {
        match ch {
            '[' | '(' | '{' => depth += 1,
            ']' | ')' | '}' => depth = depth.saturating_sub(1),
            ',' if depth == 0 => {
                out.push(s[start..idx].trim());
                start = idx + 1;
            }
            _ => {}
        }
    }
    if start <= s.len() {
        out.push(s[start..].trim());
    }
    out
}

/// Godot 4 `typeof(...)` integer type code.
pub fn typeof_code(val: &IrValue) -> i64 {
    match val {
        IrValue::Nil => 0,              // TYPE_NIL
        IrValue::Bool(_) => 1,          // TYPE_BOOL
        IrValue::I64(_) => 2,           // TYPE_INT
        IrValue::F64(_) => 3,           // TYPE_FLOAT
        IrValue::String(_) => 4,        // TYPE_STRING
        IrValue::Vec2(_) => 5,          // TYPE_VECTOR2
        IrValue::Vec3(_) => 9,          // TYPE_VECTOR3
        IrValue::Quat(_) => 15,         // TYPE_QUATERNION
        IrValue::Color(_) => 20,        // TYPE_COLOR
        IrValue::NodePath(_) => 22,     // TYPE_NODE_PATH
        IrValue::ResourcePath(_) => 21, // TYPE_STRING_NAME
        IrValue::Map(m) => match map_type_tag(m) {
            Some("Callable") => 25, // TYPE_CALLABLE
            Some("Signal") => 26,   // TYPE_SIGNAL
            _ => 27,                // TYPE_DICTIONARY
        },
        IrValue::Array(_) => 28, // TYPE_ARRAY
    }
}

/// Godot 4 `type_string(...)` human-readable type name.
pub fn type_string(code: i64) -> &'static str {
    match code {
        0 => "Nil",
        1 => "bool",
        2 => "int",
        3 => "float",
        4 => "String",
        5 => "Vector2",
        6 => "Vector2i",
        7 => "Rect2",
        8 => "Rect2i",
        9 => "Vector3",
        10 => "Vector3i",
        11 => "Transform2D",
        12 => "Vector4",
        13 => "Vector4i",
        14 => "Plane",
        15 => "Quaternion",
        16 => "AABB",
        17 => "Basis",
        18 => "Transform3D",
        19 => "Projection",
        20 => "Color",
        21 => "StringName",
        22 => "NodePath",
        23 => "RID",
        24 => "Object",
        25 => "Callable",
        26 => "Signal",
        27 => "Dictionary",
        28 => "Array",
        _ => "Unknown",
    }
}
