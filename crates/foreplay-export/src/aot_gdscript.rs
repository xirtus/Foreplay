//! Wave 2-A: AOT GDScript 2.0 → Native Zero-GC Rust Transpiler (`GPL-3.0-only`).
//!
//! Compiles typed Godot 4 / GDScript 2.0 gameplay scripts directly into self-contained,
//! zero-GC, zero-allocation, `#[inline(always)]` Rust structs and methods ready to drop
//! into a `lto = "fat"` + PGO/BOLT release build for both normal OSes (macOS, Linux,
//! Windows) and non-POSIX SexOS (`--features sexos-userspace`).
//!
//! Zero `unsafe` code.

use std::collections::{HashMap, HashSet};
use std::fmt::Write as _;

use crate::universal_package::ReleaseOptimizationProfile;

/// Errors emitted by [`GdscriptAotTranspiler::transpile_script`].
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum AotGdscriptError {
    /// The input script was empty or contained only whitespace/comments.
    #[error("GDScript source is empty or contains no executable items")]
    EmptyScript,
    /// The input script contained a construct not supported by the AOT zero-GC subset.
    #[error("unsupported GDScript syntax at line {line}: {detail}")]
    UnsupportedSyntax { line: usize, detail: String },
}

/// Telemetry receipt returned by [`GdscriptAotTranspiler::transpile_script`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AotTranspileReceipt {
    pub struct_name: String,
    pub base_class: String,
    pub exported_fields: usize,
    pub functions_compiled: usize,
    pub generated_loc: usize,
    pub zero_gc_verified: bool,
}

/// Supported zero-GC Rust field/parameter types mapped from GDScript 2.0 type annotations.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum AotType {
    F32,
    I64,
    Bool,
    Vec3,
    Vec2,
    StaticStr,
    Void,
}

impl AotType {
    fn from_gdscript(ty: &str) -> Option<Self> {
        match ty.trim() {
            "float" => Some(Self::F32),
            "int" => Some(Self::I64),
            "bool" => Some(Self::Bool),
            "Vector3" => Some(Self::Vec3),
            "Vector2" => Some(Self::Vec2),
            "String" | "StringName" => Some(Self::StaticStr),
            "void" => Some(Self::Void),
            _ => None,
        }
    }

    fn rust_type(self) -> &'static str {
        match self {
            Self::F32 => "f32",
            Self::I64 => "i64",
            Self::Bool => "bool",
            Self::Vec3 => "[f32; 3]",
            Self::Vec2 => "[f32; 2]",
            Self::StaticStr => "&'static str",
            Self::Void => "()",
        }
    }

    fn default_expr(self) -> &'static str {
        match self {
            Self::F32 => "0.0",
            Self::I64 => "0",
            Self::Bool => "false",
            Self::Vec3 => "[0.0, 0.0, 0.0]",
            Self::Vec2 => "[0.0, 0.0]",
            Self::StaticStr => "\"\"",
            Self::Void => "()",
        }
    }
}

#[derive(Debug, Clone)]
struct ParsedField {
    name: String,
    ty: AotType,
    default_expr: String,
    exported: bool,
}

#[derive(Debug, Clone)]
struct ParsedParam {
    name: String,
    ty: AotType,
}

#[derive(Debug, Clone)]
struct ParsedFunction {
    gd_name: String,
    rust_name: String,
    params: Vec<ParsedParam>,
    return_type: AotType,
    body_lines: Vec<(usize, usize, String)>, // (1-based line_no, indent_cols, trimmed_code)
}

#[derive(Debug, Clone, PartialEq, Eq)]
enum Token {
    Ident(String),
    Number(String),
    StringLit(String),
    Punct(String),
}

/// AOT GDScript 2.0 → Native Zero-GC Rust Transpiler.
#[derive(Debug, Default, Clone, Copy)]
pub struct GdscriptAotTranspiler;

impl GdscriptAotTranspiler {
    /// Transpile a GDScript 2.0 script into a self-contained, zero-GC, zero-allocation
    /// Rust module with `#[inline(always)]` methods.
    pub fn transpile_script(
        module_name: &str,
        gdscript_source: &str,
    ) -> Result<(String, AotTranspileReceipt), AotGdscriptError> {
        let raw_lines: Vec<(usize, usize, String)> = gdscript_source
            .lines()
            .enumerate()
            .filter_map(|(idx, raw)| {
                let cleaned = strip_inline_comment(raw);
                let trimmed = cleaned.trim();
                if trimmed.is_empty() {
                    None
                } else {
                    let indent = measure_indent(&cleaned);
                    Some((idx + 1, indent, trimmed.to_string()))
                }
            })
            .collect();

        if raw_lines.is_empty() {
            return Err(AotGdscriptError::EmptyScript);
        }

        let mut base_class = "Node".to_string();
        let mut struct_name = to_pascal_case(module_name);
        if struct_name.is_empty() {
            struct_name = "AotScript".to_string();
        }

        let mut fields: Vec<ParsedField> = Vec::new();
        let mut functions: Vec<ParsedFunction> = Vec::new();

        let mut i = 0usize;
        while i < raw_lines.len() {
            let (line_no, indent, ref code) = raw_lines[i];
            if indent != 0 {
                return Err(AotGdscriptError::UnsupportedSyntax {
                    line: line_no,
                    detail: format!("unexpected top-level indentation: `{code}`"),
                });
            }

            if let Some(rest) = code.strip_prefix("extends ") {
                let class = rest.trim();
                if !is_valid_ident(class) {
                    return Err(AotGdscriptError::UnsupportedSyntax {
                        line: line_no,
                        detail: format!("invalid `extends` base class `{class}`"),
                    });
                }
                base_class = class.to_string();
                i += 1;
                continue;
            }

            if let Some(rest) = code.strip_prefix("class_name ") {
                let name = rest.trim();
                if !is_valid_ident(name) {
                    return Err(AotGdscriptError::UnsupportedSyntax {
                        line: line_no,
                        detail: format!("invalid `class_name` identifier `{name}`"),
                    });
                }
                struct_name = to_pascal_case(name);
                i += 1;
                continue;
            }

            if let Some(rest) = code.strip_prefix("@export ") {
                let var_rest = rest.trim().strip_prefix("var ").ok_or_else(|| {
                    AotGdscriptError::UnsupportedSyntax {
                        line: line_no,
                        detail: format!("`@export` must be followed by `var`: `{code}`"),
                    }
                })?;
                fields.push(parse_field_decl(line_no, var_rest, true)?);
                i += 1;
                continue;
            }

            if let Some(var_rest) = code.strip_prefix("var ") {
                fields.push(parse_field_decl(line_no, var_rest, false)?);
                i += 1;
                continue;
            }

            if let Some(func_rest) = code.strip_prefix("func ") {
                let (gd_name, params, return_type) = parse_func_signature(line_no, func_rest)?;
                let rust_name = map_function_name(&gd_name);
                i += 1;

                let mut body_lines = Vec::new();
                while i < raw_lines.len() && raw_lines[i].1 > 0 {
                    body_lines.push(raw_lines[i].clone());
                    i += 1;
                }

                functions.push(ParsedFunction {
                    gd_name,
                    rust_name,
                    params,
                    return_type,
                    body_lines,
                });
                continue;
            }

            return Err(AotGdscriptError::UnsupportedSyntax {
                line: line_no,
                detail: format!("unsupported top-level statement: `{code}`"),
            });
        }

        let field_map: HashMap<String, AotType> =
            fields.iter().map(|f| (f.name.clone(), f.ty)).collect();
        let method_map: HashMap<String, String> = functions
            .iter()
            .map(|f| (f.gd_name.clone(), f.rust_name.clone()))
            .collect();

        let mut out = String::with_capacity(2048);
        let _ = writeln!(
            out,
            "//! Auto-generated by Foreplay Wave 2-A AOT GDScript 2.0 -> Native Zero-GC Rust Transpiler."
        );
        let _ = writeln!(out, "//! Source base class: `{base_class}`");
        let _ = writeln!(
            out,
            "//! Zero-GC, zero-allocation, ready for `lto = \"fat\"` + PGO/BOLT."
        );
        let _ = writeln!(out);

        // Emit self-contained zero-GC body context.
        let _ = writeln!(
            out,
            "/// Zero-GC, stack-allocated runtime context bridged into AOT-compiled `{base_class}` methods."
        );
        let _ = writeln!(out, "#[derive(Debug, Clone, Copy, Default)]");
        let _ = writeln!(out, "pub struct AotBodyContext {{");
        let _ = writeln!(out, "    pub position: [f32; 3],");
        let _ = writeln!(out, "    pub velocity: [f32; 3],");
        let _ = writeln!(out, "    pub on_floor: bool,");
        let _ = writeln!(out, "    pub on_wall: bool,");
        let _ = writeln!(out, "    pub on_ceiling: bool,");
        let _ = writeln!(out, "    pub action_mask_pressed: u64,");
        let _ = writeln!(out, "    pub action_mask_just_pressed: u64,");
        let _ = writeln!(out, "    pub action_mask_just_released: u64,");
        let _ = writeln!(out, "}}");
        let _ = writeln!(out);
        let _ = writeln!(out, "impl AotBodyContext {{");
        let _ = writeln!(out, "    #[inline(always)]");
        let _ = writeln!(out, "    #[must_use]");
        let _ = writeln!(out, "    pub const fn is_on_floor(&self) -> bool {{");
        let _ = writeln!(out, "        self.on_floor");
        let _ = writeln!(out, "    }}");
        let _ = writeln!(out);
        let _ = writeln!(out, "    #[inline(always)]");
        let _ = writeln!(out, "    #[must_use]");
        let _ = writeln!(out, "    pub const fn is_on_wall(&self) -> bool {{");
        let _ = writeln!(out, "        self.on_wall");
        let _ = writeln!(out, "    }}");
        let _ = writeln!(out);
        let _ = writeln!(out, "    #[inline(always)]");
        let _ = writeln!(out, "    #[must_use]");
        let _ = writeln!(out, "    pub const fn is_on_ceiling(&self) -> bool {{");
        let _ = writeln!(out, "        self.on_ceiling");
        let _ = writeln!(out, "    }}");
        let _ = writeln!(out);
        let _ = writeln!(out, "    #[inline(always)]");
        let _ = writeln!(out, "    #[must_use]");
        let _ = writeln!(out, "    pub const fn action_bit(action: &str) -> u64 {{");
        let _ = writeln!(out, "        let bytes = action.as_bytes();");
        let _ = writeln!(out, "        let mut hash: u64 = 0xcbf2_9ce4_8422_2325;");
        let _ = writeln!(out, "        let mut idx = 0usize;");
        let _ = writeln!(out, "        while idx < bytes.len() {{");
        let _ = writeln!(out, "            hash ^= bytes[idx] as u64;");
        let _ = writeln!(
            out,
            "            hash = hash.wrapping_mul(0x0100_0000_01b3);"
        );
        let _ = writeln!(out, "            idx += 1;");
        let _ = writeln!(out, "        }}");
        let _ = writeln!(out, "        1u64 << (hash & 63)");
        let _ = writeln!(out, "    }}");
        let _ = writeln!(out);
        let _ = writeln!(out, "    #[inline(always)]");
        let _ = writeln!(out, "    #[must_use]");
        let _ = writeln!(
            out,
            "    pub const fn is_action_pressed(&self, action: &str) -> bool {{"
        );
        let _ = writeln!(
            out,
            "        (self.action_mask_pressed & Self::action_bit(action)) != 0"
        );
        let _ = writeln!(out, "    }}");
        let _ = writeln!(out);
        let _ = writeln!(out, "    #[inline(always)]");
        let _ = writeln!(out, "    #[must_use]");
        let _ = writeln!(
            out,
            "    pub const fn is_action_just_pressed(&self, action: &str) -> bool {{"
        );
        let _ = writeln!(
            out,
            "        (self.action_mask_just_pressed & Self::action_bit(action)) != 0"
        );
        let _ = writeln!(out, "    }}");
        let _ = writeln!(out);
        let _ = writeln!(out, "    #[inline(always)]");
        let _ = writeln!(out, "    #[must_use]");
        let _ = writeln!(
            out,
            "    pub const fn is_action_just_released(&self, action: &str) -> bool {{"
        );
        let _ = writeln!(
            out,
            "        (self.action_mask_just_released & Self::action_bit(action)) != 0"
        );
        let _ = writeln!(out, "    }}");
        let _ = writeln!(out);
        let _ = writeln!(out, "    #[inline(always)]");
        let _ = writeln!(out, "    pub fn move_and_slide(&mut self) {{");
        let _ = writeln!(out, "        self.position[0] += self.velocity[0];");
        let _ = writeln!(out, "        self.position[1] += self.velocity[1];");
        let _ = writeln!(out, "        self.position[2] += self.velocity[2];");
        let _ = writeln!(out, "    }}");
        let _ = writeln!(out, "}}");
        let _ = writeln!(out);

        // Emit AOT struct.
        let _ = writeln!(
            out,
            "/// AOT-compiled native Rust controller for `{base_class}`."
        );
        let _ = writeln!(out, "#[derive(Debug, Clone, Copy)]");
        let _ = writeln!(out, "pub struct {struct_name} {{");
        for field in &fields {
            if field.exported {
                let _ = writeln!(out, "    /// Exported GDScript inspector property.");
            }
            let _ = writeln!(out, "    pub {}: {},", field.name, field.ty.rust_type());
        }
        let _ = writeln!(out, "}}");
        let _ = writeln!(out);

        // Emit Default impl.
        let _ = writeln!(out, "impl Default for {struct_name} {{");
        let _ = writeln!(out, "    #[inline(always)]");
        let _ = writeln!(out, "    fn default() -> Self {{");
        let _ = writeln!(out, "        Self {{");
        for field in &fields {
            let _ = writeln!(out, "            {}: {},", field.name, field.default_expr);
        }
        let _ = writeln!(out, "        }}");
        let _ = writeln!(out, "    }}");
        let _ = writeln!(out, "}}");
        let _ = writeln!(out);

        // Emit impl block with compiled methods.
        let _ = writeln!(out, "impl {struct_name} {{");
        let _ = writeln!(out, "    /// Original Godot 4 base class.");
        let _ = writeln!(
            out,
            "    pub const BASE_CLASS: &'static str = \"{base_class}\";"
        );

        for func in &functions {
            let _ = writeln!(out);
            let _ = writeln!(out, "    #[inline(always)]");

            let mut sig = format!("    pub fn {}(&mut self", func.rust_name);
            for p in &func.params {
                let _ = write!(sig, ", {}: {}", p.name, p.ty.rust_type());
            }
            let _ = write!(sig, ", ctx: &mut AotBodyContext)");
            if func.return_type != AotType::Void {
                let _ = write!(sig, " -> {}", func.return_type.rust_type());
            }
            let _ = writeln!(out, "{sig} {{");

            let mut local_vars: HashSet<String> =
                func.params.iter().map(|p| p.name.clone()).collect();
            emit_function_body(
                &mut out,
                &func.body_lines,
                &field_map,
                &method_map,
                &mut local_vars,
            )?;

            let _ = writeln!(out, "    }}");
        }
        let _ = writeln!(out, "}}");

        let zero_gc_verified = verify_zero_gc(&out);
        let generated_loc = out.lines().count();
        let exported_fields = fields.iter().filter(|f| f.exported).count();

        let receipt = AotTranspileReceipt {
            struct_name,
            base_class,
            exported_fields,
            functions_compiled: functions.len(),
            generated_loc,
            zero_gc_verified,
        };

        Ok((out, receipt))
    }

    /// Generate a ready-to-build `Cargo.toml` release manifest targeting BOTH normal desktop
    /// OSes (macOS, Linux, Windows) AND non-POSIX SexOS (`--features sexos-userspace`) with
    /// `lto = "fat"`, `codegen-units = 1`, `panic = "abort"`, and PGO/BOLT metadata & flags.
    #[must_use]
    pub fn generate_dual_target_build_manifest(
        game_name: &str,
        opt: &ReleaseOptimizationProfile,
    ) -> String {
        let pkg_name = sanitize_crate_name(game_name);
        let lto_value = if opt.lto_fat { "fat" } else { "thin" };
        let cgu = opt.codegen_units.max(1);

        let mut rustflags = Vec::new();
        if opt.target_cpu_native {
            rustflags.push("-C target-cpu=native");
        }
        if opt.bolt_post_link {
            rustflags.push("-C link-arg=-Wl,--emit-relocs");
        }
        let base_rustflags = rustflags.join(" ");

        let pgo_gen_flags = if base_rustflags.is_empty() {
            "-C profile-generate=target/pgo-data".to_string()
        } else {
            format!("{base_rustflags} -C profile-generate=target/pgo-data")
        };
        let pgo_use_flags = if base_rustflags.is_empty() {
            "-C profile-use=target/pgo-data/merged.profdata".to_string()
        } else {
            format!("{base_rustflags} -C profile-use=target/pgo-data/merged.profdata")
        };

        let mut out = String::with_capacity(1400);
        let _ = writeln!(
            out,
            "# Foreplay Dual-Target AOT Release Manifest (`{pkg_name}`)"
        );
        let _ = writeln!(
            out,
            "# Normal OSes (macOS/Linux/Windows): cargo build --release"
        );
        let _ = writeln!(
            out,
            "# Non-POSIX SexOS Userspace:         cargo build --release --no-default-features --features sexos-userspace"
        );
        if opt.pgo_trace_ticks > 0 {
            let _ = writeln!(
                out,
                "# PGO Stage 1 (instrumented):        RUSTFLAGS=\"{pgo_gen_flags}\" cargo build --release"
            );
            let _ = writeln!(
                out,
                "# PGO Stage 2 (profile-guided):      RUSTFLAGS=\"{pgo_use_flags}\" cargo build --release"
            );
        }
        let _ = writeln!(out);
        let _ = writeln!(out, "[package]");
        let _ = writeln!(out, "name = \"{pkg_name}\"");
        let _ = writeln!(out, "version = \"0.1.0\"");
        let _ = writeln!(out, "edition = \"2024\"");
        let _ = writeln!(out);
        let _ = writeln!(out, "[features]");
        let _ = writeln!(out, "default = [\"portable-desktop\"]");
        let _ = writeln!(out, "portable-desktop = []");
        let _ = writeln!(out, "sexos-userspace = []");
        let _ = writeln!(out);
        let _ = writeln!(out, "[profile.release]");
        let _ = writeln!(out, "opt-level = 3");
        let _ = writeln!(out, "lto = \"{lto_value}\"");
        let _ = writeln!(out, "codegen-units = {cgu}");
        let _ = writeln!(out, "panic = \"abort\"");
        let _ = writeln!(out, "strip = \"symbols\"");
        let _ = writeln!(out);
        let _ = writeln!(out, "[package.metadata.foreplay]");
        let _ = writeln!(out, "aot_gdscript_to_rust = {}", opt.aot_gdscript_to_rust);
        let _ = writeln!(out, "target_cpu_native = {}", opt.target_cpu_native);
        let _ = writeln!(out, "pgo_trace_ticks = {}", opt.pgo_trace_ticks);
        let _ = writeln!(out, "bolt_post_link = {}", opt.bolt_post_link);
        let _ = writeln!(out, "pgo_generate_rustflags = \"{pgo_gen_flags}\"");
        let _ = writeln!(out, "pgo_use_rustflags = \"{pgo_use_flags}\"");

        out
    }
}

fn parse_field_decl(
    line_no: usize,
    rest: &str,
    exported: bool,
) -> Result<ParsedField, AotGdscriptError> {
    let (lhs, rhs_opt) = match rest.split_once('=') {
        Some((l, r)) => (l.trim(), Some(r.trim())),
        None => (rest.trim(), None),
    };

    let (name_str, explicit_ty) = match lhs.split_once(':') {
        Some((n, t)) => {
            let ty =
                AotType::from_gdscript(t).ok_or_else(|| AotGdscriptError::UnsupportedSyntax {
                    line: line_no,
                    detail: format!("unsupported GDScript field type `{}`", t.trim()),
                })?;
            (n.trim(), Some(ty))
        }
        None => (lhs, None),
    };

    if !is_valid_ident(name_str) {
        return Err(AotGdscriptError::UnsupportedSyntax {
            line: line_no,
            detail: format!("invalid field name `{name_str}`"),
        });
    }

    let ty = match (explicit_ty, rhs_opt) {
        (Some(t), _) => t,
        (None, Some(rhs)) => {
            infer_literal_type(rhs).ok_or_else(|| AotGdscriptError::UnsupportedSyntax {
                line: line_no,
                detail: format!("cannot infer type for field `{name_str}` from `{rhs}`"),
            })?
        }
        (None, None) => {
            return Err(AotGdscriptError::UnsupportedSyntax {
                line: line_no,
                detail: format!("field `{name_str}` requires either a type annotation or default"),
            });
        }
    };

    let default_expr = match rhs_opt {
        Some(rhs) => {
            let empty_fields = HashMap::new();
            let empty_methods = HashMap::new();
            let empty_locals = HashSet::new();
            let translated =
                translate_expr(line_no, rhs, &empty_fields, &empty_methods, &empty_locals)?;
            coerce_literal_for_type(&translated, ty)
        }
        None => ty.default_expr().to_string(),
    };

    Ok(ParsedField {
        name: name_str.to_string(),
        ty,
        default_expr,
        exported,
    })
}

fn parse_func_signature(
    line_no: usize,
    rest: &str,
) -> Result<(String, Vec<ParsedParam>, AotType), AotGdscriptError> {
    let without_colon = rest
        .trim()
        .strip_suffix(':')
        .ok_or_else(|| AotGdscriptError::UnsupportedSyntax {
            line: line_no,
            detail: format!("function signature missing trailing `:` in `{rest}`"),
        })?
        .trim();

    let open_paren =
        without_colon
            .find('(')
            .ok_or_else(|| AotGdscriptError::UnsupportedSyntax {
                line: line_no,
                detail: format!("function signature missing `(` in `{rest}`"),
            })?;
    let close_paren =
        without_colon
            .rfind(')')
            .ok_or_else(|| AotGdscriptError::UnsupportedSyntax {
                line: line_no,
                detail: format!("function signature missing `)` in `{rest}`"),
            })?;

    let fn_name = without_colon[..open_paren].trim();
    if !is_valid_ident(fn_name) {
        return Err(AotGdscriptError::UnsupportedSyntax {
            line: line_no,
            detail: format!("invalid function name `{fn_name}`"),
        });
    }

    let params_str = without_colon[open_paren + 1..close_paren].trim();
    let mut params = Vec::new();
    if !params_str.is_empty() {
        for raw_param in params_str.split(',') {
            let trimmed = raw_param.trim();
            let (p_name, p_ty) = match trimmed.split_once(':') {
                Some((n, t)) => {
                    let ty = AotType::from_gdscript(t).ok_or_else(|| {
                        AotGdscriptError::UnsupportedSyntax {
                            line: line_no,
                            detail: format!("unsupported parameter type `{}`", t.trim()),
                        }
                    })?;
                    (n.trim(), ty)
                }
                None => (trimmed, AotType::F32),
            };
            if !is_valid_ident(p_name) {
                return Err(AotGdscriptError::UnsupportedSyntax {
                    line: line_no,
                    detail: format!("invalid parameter name `{p_name}`"),
                });
            }
            params.push(ParsedParam {
                name: p_name.to_string(),
                ty: p_ty,
            });
        }
    }

    let after_paren = without_colon[close_paren + 1..].trim();
    let return_type = if after_paren.is_empty() {
        AotType::Void
    } else if let Some(ret_str) = after_paren.strip_prefix("->") {
        AotType::from_gdscript(ret_str).ok_or_else(|| AotGdscriptError::UnsupportedSyntax {
            line: line_no,
            detail: format!("unsupported return type `{}`", ret_str.trim()),
        })?
    } else {
        return Err(AotGdscriptError::UnsupportedSyntax {
            line: line_no,
            detail: format!("unexpected tokens after function parameters: `{after_paren}`"),
        });
    };

    Ok((fn_name.to_string(), params, return_type))
}

fn emit_function_body(
    out: &mut String,
    body_lines: &[(usize, usize, String)],
    fields: &HashMap<String, AotType>,
    methods: &HashMap<String, String>,
    local_vars: &mut HashSet<String>,
) -> Result<(), AotGdscriptError> {
    let mut indent_stack: Vec<usize> = Vec::new();

    for (line_no, indent, code) in body_lines {
        let is_elif = code.starts_with("elif ");
        let is_else = code == "else:" || code.starts_with("else :");

        // Close blocks that have ended before this statement.
        while let Some(&top) = indent_stack.last() {
            if *indent < top {
                indent_stack.pop();
                let pad = rust_indent(indent_stack.len());
                let _ = writeln!(out, "{pad}}}");
            } else if *indent == top && (is_elif || is_else) {
                // Keep matching block open so we emit `} else if ... {` or `} else {`.
                break;
            } else if *indent == top {
                indent_stack.pop();
                let pad = rust_indent(indent_stack.len());
                let _ = writeln!(out, "{pad}}}");
            } else {
                break;
            }
        }

        if is_elif {
            if indent_stack.last().copied() != Some(*indent) {
                return Err(AotGdscriptError::UnsupportedSyntax {
                    line: *line_no,
                    detail: "`elif` without matching `if` block".to_string(),
                });
            }
            let cond_raw = code
                .strip_prefix("elif ")
                .and_then(|s| s.strip_suffix(':'))
                .ok_or_else(|| AotGdscriptError::UnsupportedSyntax {
                    line: *line_no,
                    detail: format!("malformed `elif` header: `{code}`"),
                })?;
            let cond = translate_expr(*line_no, cond_raw, fields, methods, local_vars)?;
            let pad = rust_indent(indent_stack.len() - 1);
            let _ = writeln!(out, "{pad}}} else if {cond} {{");
            continue;
        }

        if is_else {
            if indent_stack.last().copied() != Some(*indent) {
                return Err(AotGdscriptError::UnsupportedSyntax {
                    line: *line_no,
                    detail: "`else` without matching `if` block".to_string(),
                });
            }
            let pad = rust_indent(indent_stack.len() - 1);
            let _ = writeln!(out, "{pad}}} else {{");
            continue;
        }

        let pad = rust_indent(indent_stack.len());

        if let Some(rest) = code.strip_prefix("if ") {
            let cond_raw =
                rest.strip_suffix(':')
                    .ok_or_else(|| AotGdscriptError::UnsupportedSyntax {
                        line: *line_no,
                        detail: format!("`if` statement missing trailing `:`: `{code}`"),
                    })?;
            let cond = translate_expr(*line_no, cond_raw, fields, methods, local_vars)?;
            let _ = writeln!(out, "{pad}if {cond} {{");
            indent_stack.push(*indent);
            continue;
        }

        if code == "pass" {
            let _ = writeln!(out, "{pad}// pass");
            continue;
        }

        if code == "return" {
            let _ = writeln!(out, "{pad}return;");
            continue;
        }

        if let Some(ret_expr) = code.strip_prefix("return ") {
            let translated = translate_expr(*line_no, ret_expr, fields, methods, local_vars)?;
            let _ = writeln!(out, "{pad}return {translated};");
            continue;
        }

        if let Some(var_rest) = code.strip_prefix("var ") {
            let (lhs, rhs) =
                var_rest
                    .split_once('=')
                    .ok_or_else(|| AotGdscriptError::UnsupportedSyntax {
                        line: *line_no,
                        detail: format!("local `var` requires an initializer: `{code}`"),
                    })?;
            let (v_name, v_ty) = match lhs.split_once(':') {
                Some((n, t)) => {
                    let ty = AotType::from_gdscript(t).ok_or_else(|| {
                        AotGdscriptError::UnsupportedSyntax {
                            line: *line_no,
                            detail: format!("unsupported local variable type `{}`", t.trim()),
                        }
                    })?;
                    (n.trim(), Some(ty))
                }
                None => (lhs.trim(), None),
            };
            if !is_valid_ident(v_name) {
                return Err(AotGdscriptError::UnsupportedSyntax {
                    line: *line_no,
                    detail: format!("invalid local variable name `{v_name}`"),
                });
            }
            let rhs_rust = translate_expr(*line_no, rhs, fields, methods, local_vars)?;
            local_vars.insert(v_name.to_string());
            if let Some(ty) = v_ty {
                let rhs_coerced = coerce_literal_for_type(&rhs_rust, ty);
                let _ = writeln!(
                    out,
                    "{pad}let mut {v_name}: {} = {rhs_coerced};",
                    ty.rust_type()
                );
            } else {
                let _ = writeln!(out, "{pad}let mut {v_name} = {rhs_rust};");
            }
            continue;
        }

        if code.starts_with("await ") || code.starts_with("yield(") || code.starts_with("eval(") {
            return Err(AotGdscriptError::UnsupportedSyntax {
                line: *line_no,
                detail: format!("dynamic runtime construct `{code}` is not zero-GC AOT compatible"),
            });
        }

        // Assignment or expression statement.
        if let Some((lhs, op, rhs)) = split_assignment(code) {
            let lhs_rust = translate_expr(*line_no, lhs, fields, methods, local_vars)?;
            let rhs_rust = translate_expr(*line_no, rhs, fields, methods, local_vars)?;
            let _ = writeln!(out, "{pad}{lhs_rust} {op} {rhs_rust};");
        } else {
            let expr_rust = translate_expr(*line_no, code, fields, methods, local_vars)?;
            let _ = writeln!(out, "{pad}{expr_rust};");
        }
    }

    while !indent_stack.is_empty() {
        indent_stack.pop();
        let pad = rust_indent(indent_stack.len());
        let _ = writeln!(out, "{pad}}}");
    }

    Ok(())
}

fn translate_expr(
    line_no: usize,
    expr: &str,
    fields: &HashMap<String, AotType>,
    methods: &HashMap<String, String>,
    local_vars: &HashSet<String>,
) -> Result<String, AotGdscriptError> {
    let tokens = tokenize_expr(line_no, expr)?;
    let mut out = String::new();
    let mut i = 0usize;

    while i < tokens.len() {
        match &tokens[i] {
            Token::Ident(ident) if ident == "not" => {
                out.push('!');
                i += 1;
            }
            Token::Ident(ident) if ident == "and" => {
                out.push_str(" && ");
                i += 1;
            }
            Token::Ident(ident) if ident == "or" => {
                out.push_str(" || ");
                i += 1;
            }
            Token::Ident(ident)
                if ident == "Input"
                    && matches!(tokens.get(i + 1), Some(Token::Punct(p)) if p == ".") =>
            {
                if let Some(Token::Ident(method_name)) = tokens.get(i + 2) {
                    let mapped = match method_name.as_str() {
                        "is_action_just_pressed" => "ctx.is_action_just_pressed",
                        "is_action_pressed" => "ctx.is_action_pressed",
                        "is_action_just_released" => "ctx.is_action_just_released",
                        other => {
                            return Err(AotGdscriptError::UnsupportedSyntax {
                                line: line_no,
                                detail: format!("unsupported `Input.{other}` call"),
                            });
                        }
                    };
                    out.push_str(mapped);
                    i += 3;
                } else {
                    return Err(AotGdscriptError::UnsupportedSyntax {
                        line: line_no,
                        detail: "expected method name after `Input.`".to_string(),
                    });
                }
            }
            Token::Ident(ident)
                if (ident == "Vector3" || ident == "Vector2")
                    && matches!(tokens.get(i + 1), Some(Token::Punct(p)) if p == ".") =>
            {
                if let Some(Token::Ident(konst)) = tokens.get(i + 2) {
                    let lit = match (ident.as_str(), konst.as_str()) {
                        ("Vector3", "ZERO") => "[0.0, 0.0, 0.0]",
                        ("Vector3", "ONE") => "[1.0, 1.0, 1.0]",
                        ("Vector3", "UP") => "[0.0, 1.0, 0.0]",
                        ("Vector3", "DOWN") => "[0.0, -1.0, 0.0]",
                        ("Vector2", "ZERO") => "[0.0, 0.0]",
                        ("Vector2", "ONE") => "[1.0, 1.0]",
                        _ => {
                            return Err(AotGdscriptError::UnsupportedSyntax {
                                line: line_no,
                                detail: format!("unsupported vector constant `{ident}.{konst}`"),
                            });
                        }
                    };
                    out.push_str(lit);
                    i += 3;
                } else {
                    return Err(AotGdscriptError::UnsupportedSyntax {
                        line: line_no,
                        detail: format!("expected constant after `{ident}.`"),
                    });
                }
            }
            Token::Ident(ident)
                if (ident == "Vector3" || ident == "Vector2")
                    && matches!(tokens.get(i + 1), Some(Token::Punct(p)) if p == "(") =>
            {
                let close = find_matching_paren(&tokens, i + 1).ok_or_else(|| {
                    AotGdscriptError::UnsupportedSyntax {
                        line: line_no,
                        detail: format!("unclosed `{ident}(...)` constructor"),
                    }
                })?;
                let inner = reconstruct_tokens(
                    line_no,
                    &tokens[i + 2..close],
                    fields,
                    methods,
                    local_vars,
                )?;
                let _ = write!(out, "[{inner}]");
                i = close + 1;
            }
            Token::Ident(ident)
                if (ident == "velocity" || ident == "position")
                    && !local_vars.contains(ident)
                    && !is_member_access(&tokens, i) =>
            {
                if matches!(tokens.get(i + 1), Some(Token::Punct(p)) if p == ".")
                    && let Some(Token::Ident(axis)) = tokens.get(i + 2)
                    && let Some(idx) = axis_index(axis)
                {
                    let _ = write!(out, "ctx.{ident}[{idx}]");
                    i += 3;
                } else {
                    let _ = write!(out, "ctx.{ident}");
                    i += 1;
                }
            }
            Token::Ident(ident)
                if matches!(
                    ident.as_str(),
                    "is_on_floor" | "is_on_wall" | "is_on_ceiling" | "move_and_slide"
                ) && matches!(tokens.get(i + 1), Some(Token::Punct(p)) if p == "(")
                    && !is_member_access(&tokens, i) =>
            {
                let _ = write!(out, "ctx.{ident}");
                i += 1;
            }
            Token::Ident(ident)
                if methods.contains_key(ident)
                    && matches!(tokens.get(i + 1), Some(Token::Punct(p)) if p == "(")
                    && !is_member_access(&tokens, i) =>
            {
                let close = find_matching_paren(&tokens, i + 1).ok_or_else(|| {
                    AotGdscriptError::UnsupportedSyntax {
                        line: line_no,
                        detail: format!("unclosed call to `{ident}(...)`"),
                    }
                })?;
                let args_rust = reconstruct_tokens(
                    line_no,
                    &tokens[i + 2..close],
                    fields,
                    methods,
                    local_vars,
                )?;
                let rust_method = &methods[ident];
                if args_rust.is_empty() {
                    let _ = write!(out, "self.{rust_method}(ctx)");
                } else {
                    let _ = write!(out, "self.{rust_method}({args_rust}, ctx)");
                }
                i = close + 1;
            }
            Token::Ident(ident)
                if fields.contains_key(ident)
                    && !local_vars.contains(ident)
                    && !is_member_access(&tokens, i) =>
            {
                let field_ty = fields[ident];
                if matches!(field_ty, AotType::Vec3 | AotType::Vec2)
                    && matches!(tokens.get(i + 1), Some(Token::Punct(p)) if p == ".")
                    && let Some(Token::Ident(axis)) = tokens.get(i + 2)
                    && let Some(idx) = axis_index(axis)
                {
                    let _ = write!(out, "self.{ident}[{idx}]");
                    i += 3;
                } else {
                    let _ = write!(out, "self.{ident}");
                    i += 1;
                }
            }
            Token::Ident(ident) => {
                out.push_str(ident);
                i += 1;
            }
            Token::Number(num) => {
                out.push_str(num);
                i += 1;
            }
            Token::StringLit(s) => {
                let _ = write!(out, "\"{s}\"");
                i += 1;
            }
            Token::Punct(p) => {
                match p.as_str() {
                    "+" | "-" | "*" | "/" | "%" | "==" | "!=" | "<=" | ">=" | "<" | ">" => {
                        let is_unary = p == "-"
                            && (i == 0
                                || matches!(
                                    tokens.get(i - 1),
                                    Some(Token::Punct(prev)) if matches!(prev.as_str(), "(" | "," | "[" | "+" | "-" | "*" | "/" | "==" | "!=" | "<" | ">" | "<=" | ">=")
                                )
                                || matches!(
                                    tokens.get(i - 1),
                                    Some(Token::Ident(prev)) if matches!(prev.as_str(), "and" | "or" | "not")
                                ));
                        if is_unary {
                            out.push('-');
                        } else {
                            let _ = write!(out, " {p} ");
                        }
                    }
                    "," => out.push_str(", "),
                    other => out.push_str(other),
                }
                i += 1;
            }
        }
    }

    Ok(out.trim().to_string())
}

fn reconstruct_tokens(
    line_no: usize,
    slice: &[Token],
    fields: &HashMap<String, AotType>,
    methods: &HashMap<String, String>,
    local_vars: &HashSet<String>,
) -> Result<String, AotGdscriptError> {
    let mut raw = String::new();
    for (idx, tok) in slice.iter().enumerate() {
        if idx > 0 {
            let needs_space = matches!(slice[idx - 1], Token::Ident(_) | Token::Number(_))
                && matches!(tok, Token::Ident(_) | Token::Number(_));
            if needs_space {
                raw.push(' ');
            }
        }
        match tok {
            Token::Ident(s) | Token::Number(s) | Token::Punct(s) => raw.push_str(s),
            Token::StringLit(s) => {
                let _ = write!(raw, "\"{s}\"");
            }
        }
    }
    translate_expr(line_no, &raw, fields, methods, local_vars)
}

fn tokenize_expr(line_no: usize, expr: &str) -> Result<Vec<Token>, AotGdscriptError> {
    let chars: Vec<char> = expr.chars().collect();
    let mut tokens = Vec::new();
    let mut i = 0usize;

    while i < chars.len() {
        let c = chars[i];
        if c.is_whitespace() {
            i += 1;
            continue;
        }

        if c == '"' || c == '\'' {
            let quote = c;
            i += 1;
            let mut lit = String::new();
            let mut closed = false;
            while i < chars.len() {
                let ch = chars[i];
                if ch == '\\' && i + 1 < chars.len() {
                    lit.push(ch);
                    lit.push(chars[i + 1]);
                    i += 2;
                    continue;
                }
                if ch == quote {
                    closed = true;
                    i += 1;
                    break;
                }
                lit.push(ch);
                i += 1;
            }
            if !closed {
                return Err(AotGdscriptError::UnsupportedSyntax {
                    line: line_no,
                    detail: "unterminated string literal".to_string(),
                });
            }
            tokens.push(Token::StringLit(lit));
            continue;
        }

        if c.is_ascii_alphabetic() || c == '_' {
            let start = i;
            i += 1;
            while i < chars.len() && (chars[i].is_ascii_alphanumeric() || chars[i] == '_') {
                i += 1;
            }
            let ident: String = chars[start..i].iter().collect();
            tokens.push(Token::Ident(ident));
            continue;
        }

        if c.is_ascii_digit() {
            let start = i;
            i += 1;
            let mut has_dot = false;
            while i < chars.len() {
                if chars[i].is_ascii_digit() {
                    i += 1;
                } else if chars[i] == '.'
                    && !has_dot
                    && chars.get(i + 1).is_some_and(char::is_ascii_digit)
                {
                    has_dot = true;
                    i += 1;
                } else {
                    break;
                }
            }
            let num: String = chars[start..i].iter().collect();
            tokens.push(Token::Number(num));
            continue;
        }

        // Two-character operators.
        if i + 1 < chars.len() {
            let two: String = [c, chars[i + 1]].iter().collect();
            if matches!(
                two.as_str(),
                "==" | "!=" | "<=" | ">=" | "+=" | "-=" | "*=" | "/=" | "->"
            ) {
                tokens.push(Token::Punct(two));
                i += 2;
                continue;
            }
        }

        if matches!(
            c,
            '.' | ',' | '(' | ')' | '[' | ']' | '+' | '-' | '*' | '/' | '%' | '<' | '>' | '=' | '!'
        ) {
            tokens.push(Token::Punct(c.to_string()));
            i += 1;
            continue;
        }

        return Err(AotGdscriptError::UnsupportedSyntax {
            line: line_no,
            detail: format!("unexpected character `{c}` in expression `{expr}`"),
        });
    }

    Ok(tokens)
}

fn find_matching_paren(tokens: &[Token], open_idx: usize) -> Option<usize> {
    let mut depth = 0usize;
    for (idx, tok) in tokens.iter().enumerate().skip(open_idx) {
        if let Token::Punct(p) = tok {
            if p == "(" {
                depth += 1;
            } else if p == ")" {
                depth = depth.saturating_sub(1);
                if depth == 0 {
                    return Some(idx);
                }
            }
        }
    }
    None
}

fn is_member_access(tokens: &[Token], idx: usize) -> bool {
    idx > 0 && matches!(tokens.get(idx - 1), Some(Token::Punct(p)) if p == ".")
}

fn axis_index(axis: &str) -> Option<usize> {
    match axis {
        "x" => Some(0),
        "y" => Some(1),
        "z" => Some(2),
        _ => None,
    }
}

fn split_assignment(code: &str) -> Option<(&str, &str, &str)> {
    let bytes = code.as_bytes();
    let mut in_quote: Option<u8> = None;
    let mut paren_depth = 0usize;

    let mut i = 0usize;
    while i < bytes.len() {
        let b = bytes[i];
        if let Some(q) = in_quote {
            if b == b'\\' {
                i += 2;
                continue;
            }
            if b == q {
                in_quote = None;
            }
            i += 1;
            continue;
        }
        if b == b'"' || b == b'\'' {
            in_quote = Some(b);
            i += 1;
            continue;
        }
        if b == b'(' {
            paren_depth += 1;
            i += 1;
            continue;
        }
        if b == b')' {
            paren_depth = paren_depth.saturating_sub(1);
            i += 1;
            continue;
        }
        if paren_depth == 0 && i + 1 < bytes.len() {
            let two = &code[i..i + 2];
            if matches!(two, "+=" | "-=" | "*=" | "/=") {
                return Some((code[..i].trim(), two, code[i + 2..].trim()));
            }
            if matches!(two, "==" | "!=" | "<=" | ">=") {
                i += 2;
                continue;
            }
        }
        if paren_depth == 0 && b == b'=' {
            return Some((code[..i].trim(), "=", code[i + 1..].trim()));
        }
        i += 1;
    }
    None
}

fn strip_inline_comment(line: &str) -> String {
    let mut out = String::with_capacity(line.len());
    let mut in_quote: Option<char> = None;
    let mut escaped = false;

    for ch in line.chars() {
        if escaped {
            out.push(ch);
            escaped = false;
            continue;
        }
        if let Some(q) = in_quote {
            out.push(ch);
            if ch == '\\' {
                escaped = true;
            } else if ch == q {
                in_quote = None;
            }
            continue;
        }
        if ch == '#' {
            break;
        }
        if ch == '"' || ch == '\'' {
            in_quote = Some(ch);
        }
        out.push(ch);
    }

    out
}

fn measure_indent(line: &str) -> usize {
    let mut cols = 0usize;
    for ch in line.chars() {
        match ch {
            ' ' => cols += 1,
            '\t' => cols += 4,
            _ => break,
        }
    }
    cols
}

fn rust_indent(block_depth: usize) -> String {
    "    ".repeat(block_depth + 2)
}

fn map_function_name(gd_name: &str) -> String {
    match gd_name {
        "_physics_process" => "physics_process".to_string(),
        "_process" => "process".to_string(),
        "_ready" => "ready".to_string(),
        other => other.trim_start_matches('_').to_string(),
    }
}

fn infer_literal_type(rhs: &str) -> Option<AotType> {
    let t = rhs.trim();
    if t == "true" || t == "false" {
        return Some(AotType::Bool);
    }
    if t.starts_with("Vector3") {
        return Some(AotType::Vec3);
    }
    if t.starts_with("Vector2") {
        return Some(AotType::Vec2);
    }
    if (t.starts_with('"') && t.ends_with('"')) || (t.starts_with('\'') && t.ends_with('\'')) {
        return Some(AotType::StaticStr);
    }
    let unsigned = t.strip_prefix('-').unwrap_or(t);
    if unsigned.contains('.') && unsigned.chars().all(|c| c.is_ascii_digit() || c == '.') {
        return Some(AotType::F32);
    }
    if !unsigned.is_empty() && unsigned.chars().all(|c| c.is_ascii_digit()) {
        return Some(AotType::I64);
    }
    None
}

fn coerce_literal_for_type(expr: &str, ty: AotType) -> String {
    if ty == AotType::F32
        && !expr.contains('.')
        && expr
            .strip_prefix('-')
            .unwrap_or(expr)
            .chars()
            .all(|c| c.is_ascii_digit())
    {
        format!("{expr}.0")
    } else {
        expr.to_string()
    }
}

fn is_valid_ident(s: &str) -> bool {
    let mut chars = s.chars();
    match chars.next() {
        Some(first) if first.is_ascii_alphabetic() || first == '_' => {
            chars.all(|c| c.is_ascii_alphanumeric() || c == '_')
        }
        _ => false,
    }
}

fn to_pascal_case(input: &str) -> String {
    let mut out = String::new();
    let mut cap_next = true;
    for ch in input.chars() {
        if ch.is_ascii_alphanumeric() {
            if cap_next {
                out.push(ch.to_ascii_uppercase());
                cap_next = false;
            } else {
                out.push(ch);
            }
        } else {
            cap_next = true;
        }
    }
    out
}

fn sanitize_crate_name(input: &str) -> String {
    let mut out = String::new();
    for ch in input.chars() {
        if ch.is_ascii_alphanumeric() {
            out.push(ch.to_ascii_lowercase());
        } else if (ch == '-' || ch == '_' || ch == ' ') && !out.ends_with('-') && !out.is_empty() {
            out.push('-');
        }
    }
    let trimmed = out.trim_matches('-').to_string();
    if trimmed.is_empty() {
        "foreplay-game".to_string()
    } else {
        trimmed
    }
}

/// Statically verifies the emitted Rust source contains zero GC, heap allocation,
/// interpreter VM, or `unsafe` calls.
fn verify_zero_gc(rust_code: &str) -> bool {
    const FORBIDDEN: &[&str] = &[
        "Box::",
        "Vec::",
        "String::",
        "Rc::",
        "Arc::",
        "GdVm",
        "GdInterpreter",
        "eval(",
        "unsafe ",
        "unsafe{",
    ];
    !FORBIDDEN.iter().any(|needle| rust_code.contains(needle))
}

#[cfg(test)]
mod tests {
    use super::*;

    const README_CHARACTER_BODY_3D_SCRIPT: &str = r#"extends CharacterBody3D

@export var grind_speed: float = 18.0
@export var jump_velocity: float = 9.5

func _physics_process(delta: float) -> void:
    if not is_on_floor():
        velocity.y -= 24.0 * delta
    if Input.is_action_just_pressed("jump") and is_on_floor():
        velocity.y = jump_velocity
    move_and_slide()
"#;

    #[test]
    fn transpiles_readme_character_body_3d_script_to_zero_gc_rust() {
        let (rust_src, receipt) = GdscriptAotTranspiler::transpile_script(
            "grind_skater",
            README_CHARACTER_BODY_3D_SCRIPT,
        )
        .expect("README CharacterBody3D script must transpile cleanly");

        assert_eq!(receipt.struct_name, "GrindSkater");
        assert_eq!(receipt.base_class, "CharacterBody3D");
        assert_eq!(receipt.exported_fields, 2);
        assert_eq!(receipt.functions_compiled, 1);
        assert!(receipt.generated_loc > 40);
        assert!(receipt.zero_gc_verified);

        // Verify required structural and semantic tokens in the emitted Rust code.
        assert!(rust_src.contains("pub struct GrindSkater"));
        assert!(rust_src.contains("pub grind_speed: f32,"));
        assert!(rust_src.contains("pub jump_velocity: f32,"));
        assert!(rust_src.contains("grind_speed: 18.0,"));
        assert!(rust_src.contains("jump_velocity: 9.5,"));
        assert!(rust_src.contains("#[inline(always)]"));
        assert!(
            rust_src.contains(
                "pub fn physics_process(&mut self, delta: f32, ctx: &mut AotBodyContext)"
            )
        );
        assert!(rust_src.contains("if !ctx.is_on_floor() {"));
        assert!(rust_src.contains("ctx.velocity[1] -= 24.0 * delta;"));
        assert!(
            rust_src.contains("if ctx.is_action_just_pressed(\"jump\") && ctx.is_on_floor() {")
        );
        assert!(rust_src.contains("ctx.velocity[1] = self.jump_velocity;"));
        assert!(rust_src.contains("ctx.move_and_slide();"));

        // Verify zero GC, zero heap allocation, and zero interpreter/VM calls.
        assert!(!rust_src.contains("Box::"));
        assert!(!rust_src.contains("Vec::"));
        assert!(!rust_src.contains("String::"));
        assert!(!rust_src.contains("GdVm"));
        assert!(!rust_src.contains("unsafe"));
    }

    #[test]
    fn transpiles_elif_else_vector3_and_custom_typed_methods() {
        let script = r#"extends Node3D

@export var max_speed: float = 12.0
var combo_count: int = 0
var is_grinding: bool = false
var rail_dir: Vector3 = Vector3(0.0, 0.0, 1.0)

func _process(delta: float) -> void:
    if is_grinding or combo_count > 0:
        velocity.z = max_speed * delta
    elif not is_on_floor():
        velocity.y -= 9.8 * delta
    else:
        velocity.z = 0.0

func reset_combo(bonus: int) -> int:
    combo_count = bonus
    return combo_count
"#;

        let (rust_src, receipt) =
            GdscriptAotTranspiler::transpile_script("rail_controller", script)
                .expect("script with elif/else and custom method must transpile");

        assert_eq!(receipt.struct_name, "RailController");
        assert_eq!(receipt.base_class, "Node3D");
        assert_eq!(receipt.exported_fields, 1);
        assert_eq!(receipt.functions_compiled, 2);
        assert!(receipt.zero_gc_verified);

        assert!(rust_src.contains("pub combo_count: i64,"));
        assert!(rust_src.contains("pub is_grinding: bool,"));
        assert!(rust_src.contains("pub rail_dir: [f32; 3],"));
        assert!(rust_src.contains("rail_dir: [0.0, 0.0, 1.0],"));
        assert!(
            rust_src.contains("pub fn process(&mut self, delta: f32, ctx: &mut AotBodyContext)")
        );
        assert!(rust_src.contains("if self.is_grinding || self.combo_count > 0 {"));
        assert!(rust_src.contains("} else if !ctx.is_on_floor() {"));
        assert!(rust_src.contains("} else {"));
        assert!(rust_src.contains(
            "pub fn reset_combo(&mut self, bonus: i64, ctx: &mut AotBodyContext) -> i64"
        ));
        assert!(rust_src.contains("return self.combo_count;"));
    }

    #[test]
    fn generates_dual_target_release_manifest_for_desktop_and_sexos() {
        let manifest = GdscriptAotTranspiler::generate_dual_target_build_manifest(
            "Neon Grind 3D",
            &ReleaseOptimizationProfile::max_1000fps(),
        );

        assert!(manifest.contains("name = \"neon-grind-3d\""));
        assert!(manifest.contains("portable-desktop = []"));
        assert!(manifest.contains("sexos-userspace = []"));
        assert!(manifest.contains("--features sexos-userspace"));
        assert!(manifest.contains("lto = \"fat\""));
        assert!(manifest.contains("codegen-units = 1"));
        assert!(manifest.contains("panic = \"abort\""));
        assert!(manifest.contains("-C profile-generate=target/pgo-data"));
        assert!(manifest.contains("-C profile-use=target/pgo-data/merged.profdata"));
        assert!(manifest.contains("-C target-cpu=native"));
        assert!(manifest.contains("-C link-arg=-Wl,--emit-relocs"));
        assert!(manifest.contains("pgo_trace_ticks = 600"));
        assert!(manifest.contains("aot_gdscript_to_rust = true"));
    }

    #[test]
    fn rejects_empty_and_unsupported_scripts_with_clear_errors() {
        let err = GdscriptAotTranspiler::transpile_script("empty", "   \n# comment only\n")
            .expect_err("empty script must fail");
        assert_eq!(err, AotGdscriptError::EmptyScript);

        let err2 = GdscriptAotTranspiler::transpile_script(
            "bad_async",
            "extends Node\nfunc _process(delta: float) -> void:\n    await get_tree()\n",
        )
        .expect_err("await must be rejected in zero-GC AOT mode");
        assert!(matches!(
            err2,
            AotGdscriptError::UnsupportedSyntax { line: 3, .. }
        ));
    }
}
