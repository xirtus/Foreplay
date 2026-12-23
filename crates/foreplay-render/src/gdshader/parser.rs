//! Clean-room Godot 4 ShaderLanguage Recursive-Descent & Pratt Parser.
//!
//! Mirrors `ShaderLanguage::_parse_shader` (`servers/rendering/shader_language.cpp`) with
//! strict recursion depth limits and zero panics on adversarial inputs.

use std::collections::{BTreeMap, HashSet};

use super::ast::{
    AssignOp, BinaryOp, ConstDecl, Expr, ExprKind, FunctionDecl, InterpQualifier, ParamDecl,
    ParamQualifier, Precision, RenderPipelineState, SamplerFilter, SamplerRepeat,
    ShaderCompileError, ShaderProgram, ShaderType, Span, Stmt, StructDecl, StructField, SwitchCase,
    Type, UnaryOp, UniformDecl, UniformHint, UniformHints, UniformScope, VarDeclarator,
    VaryingDecl,
};
use super::lexer::{Token, TokenKind};

/// Maximum AST recursion depth (handles 50+ nested blocks while rejecting stack-overflow bombs).
const MAX_RECURSION_DEPTH: usize = 128;
/// Maximum fixed-size array length accepted by the compiler.
const MAX_ARRAY_LEN: usize = 4096;

/// Parse a token stream into a `ShaderProgram` AST.
pub fn parse_tokens(tokens: &[Token], source: &str) -> Result<ShaderProgram, ShaderCompileError> {
    let mut parser = Parser {
        tokens,
        source,
        pos: 0,
        depth: 0,
        known_structs: HashSet::new(),
        int_consts: BTreeMap::new(),
        current_group: None,
    };
    parser.parse_program()
}

struct Parser<'a> {
    tokens: &'a [Token],
    source: &'a str,
    pos: usize,
    depth: usize,
    known_structs: HashSet<String>,
    int_consts: BTreeMap<String, i64>,
    current_group: Option<String>,
}

impl<'a> Parser<'a> {
    fn peek(&self) -> &Token {
        self.tokens
            .get(self.pos)
            .unwrap_or_else(|| self.tokens.last().expect("lexer always appends Eof"))
    }

    fn peek_n(&self, offset: usize) -> &Token {
        self.tokens
            .get(self.pos + offset)
            .unwrap_or_else(|| self.tokens.last().expect("lexer always appends Eof"))
    }

    fn advance(&mut self) -> Token {
        let tok = self.peek().clone();
        if !matches!(tok.kind, TokenKind::Eof) {
            self.pos += 1;
        }
        tok
    }

    fn check(&self, kind: &TokenKind) -> bool {
        &self.peek().kind == kind
    }

    fn eat(&mut self, kind: &TokenKind) -> bool {
        if self.check(kind) {
            self.advance();
            true
        } else {
            false
        }
    }

    fn expect(&mut self, expected: &TokenKind, label: &str) -> Result<Token, ShaderCompileError> {
        if self.check(expected) {
            Ok(self.advance())
        } else {
            let tok = self.peek();
            Err(ShaderCompileError::SyntaxError(format!(
                "Expected {label} at {}, found {:?}",
                tok.span, tok.kind
            )))
        }
    }

    fn expect_ident(&mut self, context: &str) -> Result<(String, Span), ShaderCompileError> {
        let tok = self.advance();
        match tok.kind {
            TokenKind::Ident(name) => Ok((name, tok.span)),
            other => Err(ShaderCompileError::SyntaxError(format!(
                "Expected identifier for {context} at {}, found {:?}",
                tok.span, other
            ))),
        }
    }

    fn enter_depth(&mut self, span: Span) -> Result<(), ShaderCompileError> {
        self.depth += 1;
        if self.depth > MAX_RECURSION_DEPTH {
            return Err(ShaderCompileError::SyntaxError(format!(
                "Exceeded maximum shader nesting depth ({MAX_RECURSION_DEPTH}) at {span}"
            )));
        }
        Ok(())
    }

    fn exit_depth(&mut self) {
        self.depth = self.depth.saturating_sub(1);
    }

    fn parse_program(&mut self) -> Result<ShaderProgram, ShaderCompileError> {
        let mut shader_type: Option<ShaderType> = None;
        let mut raw_render_modes: Vec<(String, Span)> = Vec::new();
        let mut structs = Vec::new();
        let mut consts = Vec::new();
        let mut uniforms = Vec::new();
        let mut varyings = Vec::new();
        let mut functions = Vec::new();

        while !matches!(self.peek().kind, TokenKind::Eof) {
            match &self.peek().kind {
                TokenKind::Semi => {
                    self.advance();
                }
                TokenKind::ShaderType => {
                    self.advance();
                    let tok = self.advance();
                    let st = match tok.kind {
                        TokenKind::Ident(ref name) => {
                            ShaderType::from_keyword(name).ok_or_else(|| {
                                ShaderCompileError::UnsupportedShaderType(name.clone())
                            })?
                        }
                        TokenKind::Semi | TokenKind::Eof => {
                            return Err(ShaderCompileError::SyntaxError(format!(
                                "Missing shader type identifier at {}",
                                tok.span
                            )));
                        }
                        other => {
                            return Err(ShaderCompileError::SyntaxError(format!(
                                "Expected shader_type identifier at {}, found {:?}",
                                tok.span, other
                            )));
                        }
                    };
                    if shader_type.is_some() {
                        return Err(ShaderCompileError::SyntaxError(format!(
                            "Duplicate 'shader_type' declaration at {}",
                            tok.span
                        )));
                    }
                    self.expect(&TokenKind::Semi, "';' after shader_type")?;
                    shader_type = Some(st);
                }
                TokenKind::RenderMode => {
                    self.advance();
                    loop {
                        let (mode, span) = self.expect_ident("render_mode")?;
                        raw_render_modes.push((mode, span));
                        if !self.eat(&TokenKind::Comma) {
                            break;
                        }
                    }
                    self.expect(&TokenKind::Semi, "';' after render_mode")?;
                }
                TokenKind::GroupUniforms => {
                    self.advance();
                    if self.eat(&TokenKind::Semi) {
                        self.current_group = None;
                    } else {
                        let mut parts = Vec::new();
                        let (first, _) = self.expect_ident("group_uniforms name")?;
                        parts.push(first);
                        while self.eat(&TokenKind::Dot) {
                            let (sub, _) = self.expect_ident("group_uniforms subgroup")?;
                            parts.push(sub);
                        }
                        self.expect(&TokenKind::Semi, "';' after group_uniforms")?;
                        self.current_group = Some(parts.join("."));
                    }
                }
                TokenKind::Struct => {
                    let s = self.parse_struct_decl()?;
                    self.known_structs.insert(s.name.clone());
                    structs.push(s);
                }
                TokenKind::Const => {
                    let mut decls = self.parse_top_level_const()?;
                    consts.append(&mut decls);
                }
                TokenKind::Uniform | TokenKind::Global | TokenKind::Instance => {
                    let u = self.parse_uniform_decl()?;
                    uniforms.push(u);
                }
                TokenKind::Varying | TokenKind::Flat | TokenKind::Smooth => {
                    let v = self.parse_varying_decl()?;
                    varyings.push(v);
                }
                _ => {
                    // Must be a function declaration
                    let f = self.parse_function_decl()?;
                    functions.push(f);
                }
            }
        }

        let st = shader_type.ok_or(ShaderCompileError::MissingShaderType)?;
        let mut pipeline_state = RenderPipelineState::default();
        for (mode, span) in raw_render_modes {
            pipeline_state.apply_mode(st, &mode, span)?;
        }

        Ok(ShaderProgram {
            shader_type: st,
            pipeline_state,
            structs,
            consts,
            uniforms,
            varyings,
            functions,
        })
    }

    fn parse_precision(&mut self) -> Precision {
        match self.peek().kind {
            TokenKind::Lowp => {
                self.advance();
                Precision::Low
            }
            TokenKind::Mediump => {
                self.advance();
                Precision::Medium
            }
            TokenKind::Highp => {
                self.advance();
                Precision::High
            }
            _ => Precision::Default,
        }
    }

    fn parse_base_type(&mut self) -> Result<(Type, Span), ShaderCompileError> {
        let tok = self.advance();
        match tok.kind {
            TokenKind::Ident(ref name) => {
                if let Some(ty) = Type::from_builtin_keyword(name) {
                    Ok((ty, tok.span))
                } else if self.known_structs.contains(name) {
                    Ok((Type::Struct(name.clone()), tok.span))
                } else {
                    Err(ShaderCompileError::SyntaxError(format!(
                        "Unknown type '{name}' at {}",
                        tok.span
                    )))
                }
            }
            other => Err(ShaderCompileError::SyntaxError(format!(
                "Expected type name at {}, found {:?}",
                tok.span, other
            ))),
        }
    }

    fn parse_optional_array_suffix(&mut self, base: Type) -> Result<Type, ShaderCompileError> {
        if self.eat(&TokenKind::LBracket) {
            let len_span = self.peek().span;
            let len_expr = self.parse_expr()?;
            self.expect(&TokenKind::RBracket, "']' after array length")?;
            let len_val = self.eval_const_int(&len_expr).ok_or_else(|| {
                ShaderCompileError::SyntaxError(format!(
                    "Array length must be a positive integer constant at {len_span}"
                ))
            })?;
            if len_val <= 0 || (len_val as usize) > MAX_ARRAY_LEN {
                return Err(ShaderCompileError::SyntaxError(format!(
                    "Array length {len_val} out of valid range 1..={MAX_ARRAY_LEN} at {len_span}"
                )));
            }
            Ok(Type::Array(Box::new(base), len_val as usize))
        } else {
            Ok(base)
        }
    }

    fn eval_const_int(&self, expr: &Expr) -> Option<i64> {
        match &expr.kind {
            ExprKind::IntLit(v) => Some(*v),
            ExprKind::UintLit(v) => i64::try_from(*v).ok(),
            ExprKind::Ident(name) => self.int_consts.get(name).copied(),
            ExprKind::Unary { op, expr } => {
                let v = self.eval_const_int(expr)?;
                match op {
                    UnaryOp::Neg => v.checked_neg(),
                    UnaryOp::Pos => Some(v),
                    _ => None,
                }
            }
            ExprKind::Binary { op, left, right } => {
                let l = self.eval_const_int(left)?;
                let r = self.eval_const_int(right)?;
                match op {
                    BinaryOp::Add => l.checked_add(r),
                    BinaryOp::Sub => l.checked_sub(r),
                    BinaryOp::Mul => l.checked_mul(r),
                    BinaryOp::Div if r != 0 => l.checked_div(r),
                    _ => None,
                }
            }
            _ => None,
        }
    }

    fn parse_struct_decl(&mut self) -> Result<StructDecl, ShaderCompileError> {
        let kw = self.expect(&TokenKind::Struct, "'struct'")?;
        let (name, _) = self.expect_ident("struct name")?;
        self.expect(&TokenKind::LBrace, "'{' after struct name")?;
        let mut fields = Vec::new();
        while !self.check(&TokenKind::RBrace) && !matches!(self.peek().kind, TokenKind::Eof) {
            let _prec = self.parse_precision();
            let (base_ty, _) = self.parse_base_type()?;
            let ty_with_prefix_arr = self.parse_optional_array_suffix(base_ty)?;
            let (field_name, field_span) = self.expect_ident("struct field name")?;
            let field_ty = if matches!(ty_with_prefix_arr, Type::Array(..)) {
                ty_with_prefix_arr
            } else {
                self.parse_optional_array_suffix(ty_with_prefix_arr)?
            };
            self.expect(&TokenKind::Semi, "';' after struct field")?;
            fields.push(StructField {
                name: field_name,
                ty: field_ty,
                span: field_span,
            });
        }
        self.expect(&TokenKind::RBrace, "'}' closing struct")?;
        self.expect(&TokenKind::Semi, "';' after struct declaration")?;
        if fields.is_empty() {
            return Err(ShaderCompileError::SyntaxError(format!(
                "Empty struct '{name}' is not allowed at {}",
                kw.span
            )));
        }
        Ok(StructDecl {
            name,
            fields,
            span: kw.span,
        })
    }

    fn parse_top_level_const(&mut self) -> Result<Vec<ConstDecl>, ShaderCompileError> {
        let kw = self.expect(&TokenKind::Const, "'const'")?;
        let _prec = self.parse_precision();
        let (base_ty, _) = self.parse_base_type()?;
        let base_ty_arr = self.parse_optional_array_suffix(base_ty.clone())?;
        let mut result = Vec::new();

        loop {
            let (name, span) = self.expect_ident("const name")?;
            let ty = if matches!(base_ty_arr, Type::Array(..)) {
                base_ty_arr.clone()
            } else {
                self.parse_optional_array_suffix(base_ty_arr.clone())?
            };
            self.expect(&TokenKind::Assign, "'=' in const declaration")?;
            let init = self.parse_expr()?;
            if matches!(ty, Type::Int | Type::Uint)
                && let Some(val) = self.eval_const_int(&init)
            {
                self.int_consts.insert(name.clone(), val);
            }
            result.push(ConstDecl {
                name,
                ty,
                init,
                span: Span::new(kw.span.line, span.column, span.offset, span.len),
            });
            if !self.eat(&TokenKind::Comma) {
                break;
            }
        }
        self.expect(&TokenKind::Semi, "';' after const declaration")?;
        Ok(result)
    }

    fn parse_uniform_decl(&mut self) -> Result<UniformDecl, ShaderCompileError> {
        let start_span = self.peek().span;
        let scope = if self.eat(&TokenKind::Global) {
            UniformScope::Global
        } else if self.eat(&TokenKind::Instance) {
            UniformScope::Instance
        } else {
            UniformScope::Material
        };
        self.expect(&TokenKind::Uniform, "'uniform'")?;
        let precision = self.parse_precision();
        let (base_ty, _) = self.parse_base_type()?;
        let ty_prefix_arr = self.parse_optional_array_suffix(base_ty)?;
        let (name, _) = self.expect_ident("uniform name")?;
        let ty = if matches!(ty_prefix_arr, Type::Array(..)) {
            ty_prefix_arr
        } else {
            self.parse_optional_array_suffix(ty_prefix_arr)?
        };

        let mut hints = UniformHints::default();
        if self.eat(&TokenKind::Colon) {
            loop {
                let hint = self.parse_single_hint()?;
                hints.push(hint);
                if !self.eat(&TokenKind::Comma) {
                    break;
                }
            }
        }

        let (default_expr, default_source) = if self.eat(&TokenKind::Assign) {
            let expr_start = self.peek().span.offset;
            let expr = self.parse_expr()?;
            let expr_end = self.peek().span.offset;
            let raw = self
                .source
                .get(expr_start..expr_end)
                .map(|s| s.trim().to_string());
            (Some(expr), raw)
        } else {
            (None, None)
        };

        self.expect(&TokenKind::Semi, "';' after uniform declaration")?;

        Ok(UniformDecl {
            name,
            ty,
            scope,
            precision,
            hints,
            default_expr,
            default_source,
            group: self.current_group.clone(),
            span: start_span,
        })
    }

    fn parse_single_hint(&mut self) -> Result<UniformHint, ShaderCompileError> {
        let (hint_name, span) = self.expect_ident("uniform hint")?;
        match hint_name.as_str() {
            "source_color" => Ok(UniformHint::SourceColor),
            "hint_default_white" => Ok(UniformHint::DefaultWhite),
            "hint_default_black" => Ok(UniformHint::DefaultBlack),
            "hint_default_transparent" => Ok(UniformHint::DefaultTransparent),
            "hint_normal" => Ok(UniformHint::Normal),
            "hint_roughness_r" => Ok(UniformHint::RoughnessR),
            "hint_roughness_g" => Ok(UniformHint::RoughnessG),
            "hint_roughness_b" => Ok(UniformHint::RoughnessB),
            "hint_roughness_a" => Ok(UniformHint::RoughnessA),
            "hint_roughness_normal" => Ok(UniformHint::RoughnessNormal),
            "hint_roughness_gray" => Ok(UniformHint::RoughnessGray),
            "hint_anisotropy" => Ok(UniformHint::Anisotropy),
            "hint_screen_texture" => Ok(UniformHint::ScreenTexture),
            "hint_depth_texture" => Ok(UniformHint::DepthTexture),
            "hint_normal_roughness_texture" => Ok(UniformHint::NormalRoughnessTexture),
            "filter_nearest" => Ok(UniformHint::Filter(SamplerFilter::Nearest)),
            "filter_linear" => Ok(UniformHint::Filter(SamplerFilter::Linear)),
            "filter_nearest_mipmap" => Ok(UniformHint::Filter(SamplerFilter::NearestMipmap)),
            "filter_linear_mipmap" => Ok(UniformHint::Filter(SamplerFilter::LinearMipmap)),
            "filter_nearest_mipmap_anisotropic" => {
                Ok(UniformHint::Filter(SamplerFilter::NearestMipmapAnisotropic))
            }
            "filter_linear_mipmap_anisotropic" => {
                Ok(UniformHint::Filter(SamplerFilter::LinearMipmapAnisotropic))
            }
            "repeat_enable" => Ok(UniformHint::Repeat(SamplerRepeat::Enable)),
            "repeat_disable" => Ok(UniformHint::Repeat(SamplerRepeat::Disable)),
            "hint_range" => {
                self.expect(&TokenKind::LParen, "'(' after hint_range")?;
                let min = self.parse_signed_number("hint_range min")?;
                self.expect(&TokenKind::Comma, "',' in hint_range(min, max)")?;
                let max = self.parse_signed_number("hint_range max")?;
                let mut step = None;
                if self.eat(&TokenKind::Comma) {
                    step = Some(self.parse_signed_number("hint_range step")?);
                }
                // Consume any optional Godot 4 trailing flags like `or_greater`, `exp`, etc.
                while self.eat(&TokenKind::Comma) {
                    let _ = self.advance();
                }
                self.expect(&TokenKind::RParen, "')' closing hint_range")?;
                Ok(UniformHint::Range { min, max, step })
            }
            "instance_index" => {
                self.expect(&TokenKind::LParen, "'(' after instance_index")?;
                let idx_tok = self.advance();
                let idx = match idx_tok.kind {
                    TokenKind::IntLit(v) if v >= 0 => v as u32,
                    TokenKind::UintLit(v) => v as u32,
                    other => {
                        return Err(ShaderCompileError::SyntaxError(format!(
                            "Expected non-negative integer in instance_index at {}, found {:?}",
                            idx_tok.span, other
                        )));
                    }
                };
                self.expect(&TokenKind::RParen, "')' closing instance_index")?;
                Ok(UniformHint::InstanceIndex(idx))
            }
            other => Err(ShaderCompileError::SyntaxError(format!(
                "Unknown uniform hint '{other}' at {span}"
            ))),
        }
    }

    fn parse_signed_number(&mut self, context: &str) -> Result<f32, ShaderCompileError> {
        let sign = if self.eat(&TokenKind::Minus) {
            -1.0_f64
        } else {
            let _ = self.eat(&TokenKind::Plus);
            1.0_f64
        };
        let tok = self.advance();
        match tok.kind {
            TokenKind::FloatLit(v) => Ok((sign * v) as f32),
            TokenKind::IntLit(v) => Ok((sign * v as f64) as f32),
            TokenKind::UintLit(v) => Ok((sign * v as f64) as f32),
            other => Err(ShaderCompileError::SyntaxError(format!(
                "Expected number for {context} at {}, found {:?}",
                tok.span, other
            ))),
        }
    }

    fn parse_varying_decl(&mut self) -> Result<VaryingDecl, ShaderCompileError> {
        let start_span = self.peek().span;
        let interpolation = if self.eat(&TokenKind::Flat) {
            InterpQualifier::Flat
        } else {
            let _ = self.eat(&TokenKind::Smooth);
            InterpQualifier::Smooth
        };
        self.expect(&TokenKind::Varying, "'varying'")?;
        let _prec = self.parse_precision();
        let (base_ty, _) = self.parse_base_type()?;
        let ty_prefix = self.parse_optional_array_suffix(base_ty)?;
        let (name, _) = self.expect_ident("varying name")?;
        let ty = if matches!(ty_prefix, Type::Array(..)) {
            ty_prefix
        } else {
            self.parse_optional_array_suffix(ty_prefix)?
        };
        self.expect(&TokenKind::Semi, "';' after varying declaration")?;
        Ok(VaryingDecl {
            name,
            ty,
            interpolation,
            span: start_span,
        })
    }

    fn parse_function_decl(&mut self) -> Result<FunctionDecl, ShaderCompileError> {
        let start_span = self.peek().span;
        let _prec = self.parse_precision();
        let (base_ret, _) = self.parse_base_type()?;
        let return_ty = self.parse_optional_array_suffix(base_ret)?;
        let (name, _) = self.expect_ident("function name")?;
        self.expect(&TokenKind::LParen, "'(' after function name")?;

        let mut params = Vec::new();
        if !self.check(&TokenKind::RParen) {
            loop {
                let p_span = self.peek().span;
                let mut qualifier = ParamQualifier::In;
                if self.eat(&TokenKind::Const) {
                    qualifier = ParamQualifier::Const;
                }
                if self.eat(&TokenKind::InOut) {
                    qualifier = ParamQualifier::InOut;
                } else if self.eat(&TokenKind::Out) {
                    qualifier = ParamQualifier::Out;
                } else if self.eat(&TokenKind::In) && qualifier != ParamQualifier::Const {
                    qualifier = ParamQualifier::In;
                }
                let _p_prec = self.parse_precision();
                let (p_base, _) = self.parse_base_type()?;
                let p_ty_prefix = self.parse_optional_array_suffix(p_base)?;
                let (p_name, _) = self.expect_ident("parameter name")?;
                let p_ty = if matches!(p_ty_prefix, Type::Array(..)) {
                    p_ty_prefix
                } else {
                    self.parse_optional_array_suffix(p_ty_prefix)?
                };
                params.push(ParamDecl {
                    qualifier,
                    ty: p_ty,
                    name: p_name,
                    span: p_span,
                });
                if !self.eat(&TokenKind::Comma) {
                    break;
                }
            }
        }
        self.expect(&TokenKind::RParen, "')' after function parameters")?;
        let body = self.parse_block_stmts()?;
        Ok(FunctionDecl {
            name,
            return_ty,
            params,
            body,
            span: start_span,
        })
    }

    fn parse_block_stmts(&mut self) -> Result<Vec<Stmt>, ShaderCompileError> {
        let brace = self.expect(&TokenKind::LBrace, "'{' starting block")?;
        self.enter_depth(brace.span)?;
        let mut stmts = Vec::new();
        while !self.check(&TokenKind::RBrace) && !matches!(self.peek().kind, TokenKind::Eof) {
            stmts.push(self.parse_stmt()?);
        }
        self.expect(&TokenKind::RBrace, "'}' closing block")?;
        self.exit_depth();
        Ok(stmts)
    }

    fn parse_stmt(&mut self) -> Result<Stmt, ShaderCompileError> {
        let span = self.peek().span;
        self.enter_depth(span)?;
        let res = match &self.peek().kind {
            TokenKind::LBrace => {
                let stmts = self.parse_block_stmts()?;
                Ok(Stmt::Block(stmts))
            }
            TokenKind::Semi => {
                self.advance();
                Ok(Stmt::Empty)
            }
            TokenKind::If => self.parse_if_stmt(),
            TokenKind::For => self.parse_for_stmt(),
            TokenKind::While => self.parse_while_stmt(),
            TokenKind::Do => self.parse_do_while_stmt(),
            TokenKind::Switch => self.parse_switch_stmt(),
            TokenKind::Return => {
                self.advance();
                let value = if self.check(&TokenKind::Semi) {
                    None
                } else {
                    Some(self.parse_expr()?)
                };
                self.expect(&TokenKind::Semi, "';' after return")?;
                Ok(Stmt::Return { value, span })
            }
            TokenKind::Break => {
                self.advance();
                self.expect(&TokenKind::Semi, "';' after break")?;
                Ok(Stmt::Break(span))
            }
            TokenKind::Continue => {
                self.advance();
                self.expect(&TokenKind::Semi, "';' after continue")?;
                Ok(Stmt::Continue(span))
            }
            TokenKind::Discard => {
                self.advance();
                self.expect(&TokenKind::Semi, "';' after discard")?;
                Ok(Stmt::Discard(span))
            }
            _ => {
                if self.is_var_decl_start() {
                    let decl = self.parse_var_decl_no_semi()?;
                    self.expect(&TokenKind::Semi, "';' after variable declaration")?;
                    Ok(decl)
                } else {
                    let expr = self.parse_expr()?;
                    self.expect(&TokenKind::Semi, "';' after expression")?;
                    Ok(Stmt::Expr { expr, span })
                }
            }
        };
        self.exit_depth();
        res
    }

    /// Lookahead to distinguish a local variable declaration from an expression statement.
    fn is_var_decl_start(&self) -> bool {
        let mut idx = 0;
        if matches!(self.peek_n(idx).kind, TokenKind::Const) {
            return true;
        }
        if matches!(
            self.peek_n(idx).kind,
            TokenKind::Lowp | TokenKind::Mediump | TokenKind::Highp
        ) {
            return true;
        }
        let is_type_name = match &self.peek_n(idx).kind {
            TokenKind::Ident(name) => {
                Type::from_builtin_keyword(name).is_some() || self.known_structs.contains(name)
            }
            _ => false,
        };
        if !is_type_name {
            return false;
        }
        idx += 1;
        // Handle `float[4] arr` vs `float[4](...)`
        if matches!(self.peek_n(idx).kind, TokenKind::LBracket) {
            idx += 1;
            let mut bracket_depth = 1usize;
            while bracket_depth > 0 {
                match self.peek_n(idx).kind {
                    TokenKind::LBracket => bracket_depth += 1,
                    TokenKind::RBracket => bracket_depth -= 1,
                    TokenKind::Eof => return false,
                    _ => {}
                }
                idx += 1;
            }
        }
        matches!(self.peek_n(idx).kind, TokenKind::Ident(_))
    }

    fn parse_var_decl_no_semi(&mut self) -> Result<Stmt, ShaderCompileError> {
        let span = self.peek().span;
        let is_const = self.eat(&TokenKind::Const);
        let _prec = self.parse_precision();
        let (base_ty, _) = self.parse_base_type()?;
        let base_ty_arr = self.parse_optional_array_suffix(base_ty)?;

        let mut decls = Vec::new();
        loop {
            let (name, name_span) = self.expect_ident("variable name")?;
            let ty = if matches!(base_ty_arr, Type::Array(..)) {
                base_ty_arr.clone()
            } else {
                self.parse_optional_array_suffix(base_ty_arr.clone())?
            };
            let init = if self.eat(&TokenKind::Assign) {
                Some(self.parse_expr()?)
            } else {
                None
            };
            if is_const && init.is_none() {
                return Err(ShaderCompileError::SyntaxError(format!(
                    "Local 'const {name}' must have an initializer at {name_span}"
                )));
            }
            decls.push(VarDeclarator {
                name,
                ty,
                init,
                span: name_span,
            });
            if !self.eat(&TokenKind::Comma) {
                break;
            }
        }

        Ok(Stmt::VarDecl {
            is_const,
            decls,
            span,
        })
    }

    fn parse_if_stmt(&mut self) -> Result<Stmt, ShaderCompileError> {
        let kw = self.expect(&TokenKind::If, "'if'")?;
        self.expect(&TokenKind::LParen, "'(' after if")?;
        let cond = self.parse_expr()?;
        self.expect(&TokenKind::RParen, "')' after if condition")?;
        let then_branch = Box::new(self.parse_stmt()?);
        let else_branch = if self.eat(&TokenKind::Else) {
            Some(Box::new(self.parse_stmt()?))
        } else {
            None
        };
        Ok(Stmt::If {
            cond,
            then_branch,
            else_branch,
            span: kw.span,
        })
    }

    fn parse_for_stmt(&mut self) -> Result<Stmt, ShaderCompileError> {
        let kw = self.expect(&TokenKind::For, "'for'")?;
        self.expect(&TokenKind::LParen, "'(' after for")?;
        let init = if self.check(&TokenKind::Semi) {
            None
        } else if self.is_var_decl_start() {
            Some(Box::new(self.parse_var_decl_no_semi()?))
        } else {
            let expr_span = self.peek().span;
            let expr = self.parse_expr()?;
            Some(Box::new(Stmt::Expr {
                expr,
                span: expr_span,
            }))
        };
        self.expect(&TokenKind::Semi, "';' after for-init")?;
        let cond = if self.check(&TokenKind::Semi) {
            None
        } else {
            Some(self.parse_expr()?)
        };
        self.expect(&TokenKind::Semi, "';' after for-condition")?;
        let post = if self.check(&TokenKind::RParen) {
            None
        } else {
            Some(self.parse_expr()?)
        };
        self.expect(&TokenKind::RParen, "')' closing for header")?;
        let body = Box::new(self.parse_stmt()?);
        Ok(Stmt::For {
            init,
            cond,
            post,
            body,
            span: kw.span,
        })
    }

    fn parse_while_stmt(&mut self) -> Result<Stmt, ShaderCompileError> {
        let kw = self.expect(&TokenKind::While, "'while'")?;
        self.expect(&TokenKind::LParen, "'(' after while")?;
        let cond = self.parse_expr()?;
        self.expect(&TokenKind::RParen, "')' after while condition")?;
        let body = Box::new(self.parse_stmt()?);
        Ok(Stmt::While {
            cond,
            body,
            span: kw.span,
        })
    }

    fn parse_do_while_stmt(&mut self) -> Result<Stmt, ShaderCompileError> {
        let kw = self.expect(&TokenKind::Do, "'do'")?;
        let body = Box::new(self.parse_stmt()?);
        self.expect(&TokenKind::While, "'while' after do body")?;
        self.expect(&TokenKind::LParen, "'(' after while")?;
        let cond = self.parse_expr()?;
        self.expect(&TokenKind::RParen, "')' after do-while condition")?;
        self.expect(&TokenKind::Semi, "';' after do-while")?;
        Ok(Stmt::DoWhile {
            body,
            cond,
            span: kw.span,
        })
    }

    fn parse_switch_stmt(&mut self) -> Result<Stmt, ShaderCompileError> {
        let kw = self.expect(&TokenKind::Switch, "'switch'")?;
        self.expect(&TokenKind::LParen, "'(' after switch")?;
        let expr = self.parse_expr()?;
        self.expect(&TokenKind::RParen, "')' after switch expression")?;
        self.expect(&TokenKind::LBrace, "'{' after switch")?;

        let mut cases = Vec::new();
        while !self.check(&TokenKind::RBrace) && !matches!(self.peek().kind, TokenKind::Eof) {
            let case_span = self.peek().span;
            let mut labels = Vec::new();
            while self.check(&TokenKind::Case) || self.check(&TokenKind::Default) {
                if self.eat(&TokenKind::Case) {
                    let sign = if self.eat(&TokenKind::Minus) { -1 } else { 1 };
                    let tok = self.advance();
                    let v = match tok.kind {
                        TokenKind::IntLit(i) => sign * i,
                        TokenKind::UintLit(u) => sign * (u as i64),
                        other => {
                            return Err(ShaderCompileError::SyntaxError(format!(
                                "Expected integer literal in switch case at {}, found {:?}",
                                tok.span, other
                            )));
                        }
                    };
                    self.expect(&TokenKind::Colon, "':' after case label")?;
                    labels.push(Some(v));
                } else if self.eat(&TokenKind::Default) {
                    self.expect(&TokenKind::Colon, "':' after default")?;
                    labels.push(None);
                }
            }
            if labels.is_empty() {
                return Err(ShaderCompileError::SyntaxError(format!(
                    "Expected 'case' or 'default' inside switch at {case_span}"
                )));
            }
            let mut body = Vec::new();
            while !self.check(&TokenKind::Case)
                && !self.check(&TokenKind::Default)
                && !self.check(&TokenKind::RBrace)
                && !matches!(self.peek().kind, TokenKind::Eof)
            {
                body.push(self.parse_stmt()?);
            }
            cases.push(SwitchCase {
                labels,
                body,
                span: case_span,
            });
        }
        self.expect(&TokenKind::RBrace, "'}' closing switch")?;
        Ok(Stmt::Switch {
            expr,
            cases,
            span: kw.span,
        })
    }

    // =========================================================================
    // Expression Parsing (Precedence Climbing)
    // =========================================================================

    fn parse_expr(&mut self) -> Result<Expr, ShaderCompileError> {
        self.parse_assignment()
    }

    fn parse_assignment(&mut self) -> Result<Expr, ShaderCompileError> {
        let span = self.peek().span;
        self.enter_depth(span)?;
        let lhs = self.parse_ternary()?;
        let op = match self.peek().kind {
            TokenKind::Assign => Some(AssignOp::Assign),
            TokenKind::PlusAssign => Some(AssignOp::AddAssign),
            TokenKind::MinusAssign => Some(AssignOp::SubAssign),
            TokenKind::StarAssign => Some(AssignOp::MulAssign),
            TokenKind::SlashAssign => Some(AssignOp::DivAssign),
            TokenKind::PercentAssign => Some(AssignOp::RemAssign),
            TokenKind::ShlAssign => Some(AssignOp::ShlAssign),
            TokenKind::ShrAssign => Some(AssignOp::ShrAssign),
            TokenKind::AndAssign => Some(AssignOp::BitAndAssign),
            TokenKind::OrAssign => Some(AssignOp::BitOrAssign),
            TokenKind::XorAssign => Some(AssignOp::BitXorAssign),
            _ => None,
        };
        let res = if let Some(op) = op {
            self.advance();
            let rhs = self.parse_assignment()?;
            Ok(Expr::new(
                ExprKind::Assign {
                    op,
                    target: Box::new(lhs),
                    value: Box::new(rhs),
                },
                span,
            ))
        } else {
            Ok(lhs)
        };
        self.exit_depth();
        res
    }

    fn parse_ternary(&mut self) -> Result<Expr, ShaderCompileError> {
        let span = self.peek().span;
        let cond = self.parse_binary(1)?;
        if self.eat(&TokenKind::Question) {
            let then_expr = self.parse_expr()?;
            self.expect(&TokenKind::Colon, "':' in ternary expression")?;
            let else_expr = self.parse_ternary()?;
            Ok(Expr::new(
                ExprKind::Ternary {
                    cond: Box::new(cond),
                    then_expr: Box::new(then_expr),
                    else_expr: Box::new(else_expr),
                },
                span,
            ))
        } else {
            Ok(cond)
        }
    }

    fn binary_precedence(kind: &TokenKind) -> Option<(u8, BinaryOp)> {
        match kind {
            TokenKind::OrOr => Some((1, BinaryOp::LogicalOr)),
            TokenKind::AndAnd => Some((2, BinaryOp::LogicalAnd)),
            TokenKind::Pipe => Some((3, BinaryOp::BitOr)),
            TokenKind::Caret => Some((4, BinaryOp::BitXor)),
            TokenKind::Amp => Some((5, BinaryOp::BitAnd)),
            TokenKind::Eq => Some((6, BinaryOp::Eq)),
            TokenKind::Ne => Some((6, BinaryOp::Ne)),
            TokenKind::Lt => Some((7, BinaryOp::Lt)),
            TokenKind::Le => Some((7, BinaryOp::Le)),
            TokenKind::Gt => Some((7, BinaryOp::Gt)),
            TokenKind::Ge => Some((7, BinaryOp::Ge)),
            TokenKind::Shl => Some((8, BinaryOp::Shl)),
            TokenKind::Shr => Some((8, BinaryOp::Shr)),
            TokenKind::Plus => Some((9, BinaryOp::Add)),
            TokenKind::Minus => Some((9, BinaryOp::Sub)),
            TokenKind::Star => Some((10, BinaryOp::Mul)),
            TokenKind::Slash => Some((10, BinaryOp::Div)),
            TokenKind::Percent => Some((10, BinaryOp::Rem)),
            _ => None,
        }
    }

    fn parse_binary(&mut self, min_prec: u8) -> Result<Expr, ShaderCompileError> {
        let mut lhs = self.parse_unary()?;
        while let Some((prec, op)) = Self::binary_precedence(&self.peek().kind) {
            if prec < min_prec {
                break;
            }
            let op_span = self.advance().span;
            let rhs = self.parse_binary(prec + 1)?;
            lhs = Expr::new(
                ExprKind::Binary {
                    op,
                    left: Box::new(lhs),
                    right: Box::new(rhs),
                },
                op_span,
            );
        }
        Ok(lhs)
    }

    fn parse_unary(&mut self) -> Result<Expr, ShaderCompileError> {
        let span = self.peek().span;
        let op = match self.peek().kind {
            TokenKind::Minus => Some(UnaryOp::Neg),
            TokenKind::Plus => Some(UnaryOp::Pos),
            TokenKind::Bang => Some(UnaryOp::LogicalNot),
            TokenKind::Tilde => Some(UnaryOp::BitNot),
            TokenKind::PlusPlus => Some(UnaryOp::PreInc),
            TokenKind::MinusMinus => Some(UnaryOp::PreDec),
            _ => None,
        };
        if let Some(op) = op {
            self.advance();
            self.enter_depth(span)?;
            let inner = self.parse_unary()?;
            self.exit_depth();
            Ok(Expr::new(
                ExprKind::Unary {
                    op,
                    expr: Box::new(inner),
                },
                span,
            ))
        } else {
            self.parse_postfix()
        }
    }

    fn parse_postfix(&mut self) -> Result<Expr, ShaderCompileError> {
        let mut expr = self.parse_primary()?;
        loop {
            match self.peek().kind {
                TokenKind::Dot => {
                    let dot_span = self.advance().span;
                    let (field, _) = self.expect_ident("field or swizzle name")?;
                    if self.eat(&TokenKind::LParen) {
                        let args = self.parse_arg_list()?;
                        expr = Expr::new(
                            ExprKind::MethodCall {
                                object: Box::new(expr),
                                method: field,
                                args,
                            },
                            dot_span,
                        );
                    } else {
                        expr = Expr::new(
                            ExprKind::Member {
                                object: Box::new(expr),
                                field,
                            },
                            dot_span,
                        );
                    }
                }
                TokenKind::LBracket => {
                    let br_span = self.advance().span;
                    let index = self.parse_expr()?;
                    self.expect(&TokenKind::RBracket, "']' closing index")?;
                    expr = Expr::new(
                        ExprKind::Index {
                            object: Box::new(expr),
                            index: Box::new(index),
                        },
                        br_span,
                    );
                }
                TokenKind::PlusPlus => {
                    let sp = self.advance().span;
                    expr = Expr::new(
                        ExprKind::PostfixIncDec {
                            expr: Box::new(expr),
                            inc: true,
                        },
                        sp,
                    );
                }
                TokenKind::MinusMinus => {
                    let sp = self.advance().span;
                    expr = Expr::new(
                        ExprKind::PostfixIncDec {
                            expr: Box::new(expr),
                            inc: false,
                        },
                        sp,
                    );
                }
                _ => break,
            }
        }
        Ok(expr)
    }

    fn parse_arg_list(&mut self) -> Result<Vec<Expr>, ShaderCompileError> {
        let mut args = Vec::new();
        if !self.check(&TokenKind::RParen) {
            loop {
                args.push(self.parse_expr()?);
                if !self.eat(&TokenKind::Comma) {
                    break;
                }
            }
        }
        self.expect(&TokenKind::RParen, "')' closing argument list")?;
        Ok(args)
    }

    fn parse_primary(&mut self) -> Result<Expr, ShaderCompileError> {
        let tok = self.peek().clone();
        match tok.kind {
            TokenKind::True => {
                self.advance();
                Ok(Expr::new(ExprKind::BoolLit(true), tok.span))
            }
            TokenKind::False => {
                self.advance();
                Ok(Expr::new(ExprKind::BoolLit(false), tok.span))
            }
            TokenKind::IntLit(v) => {
                self.advance();
                Ok(Expr::new(ExprKind::IntLit(v), tok.span))
            }
            TokenKind::UintLit(v) => {
                self.advance();
                Ok(Expr::new(ExprKind::UintLit(v), tok.span))
            }
            TokenKind::FloatLit(v) => {
                self.advance();
                Ok(Expr::new(ExprKind::FloatLit(v), tok.span))
            }
            TokenKind::LParen => {
                self.advance();
                self.enter_depth(tok.span)?;
                let inner = self.parse_expr()?;
                self.expect(&TokenKind::RParen, "')' closing parenthesized expression")?;
                self.exit_depth();
                Ok(inner)
            }
            TokenKind::LBrace => {
                self.advance();
                self.enter_depth(tok.span)?;
                let mut items = Vec::new();
                if !self.check(&TokenKind::RBrace) {
                    loop {
                        items.push(self.parse_expr()?);
                        if !self.eat(&TokenKind::Comma) {
                            break;
                        }
                        if self.check(&TokenKind::RBrace) {
                            break;
                        }
                    }
                }
                self.expect(&TokenKind::RBrace, "'}' closing initializer list")?;
                self.exit_depth();
                Ok(Expr::new(ExprKind::ArrayInitList(items), tok.span))
            }
            TokenKind::Ident(ref name) => {
                let name = name.clone();
                // Check for GLSL/Godot array constructor: `float[4](...)` or `vec2[](...)`
                let is_type = Type::from_builtin_keyword(&name).is_some()
                    || self.known_structs.contains(&name);
                if is_type && matches!(self.peek_n(1).kind, TokenKind::LBracket) {
                    // Save position in case this is actually `ident[idx]` (only possible if not a type,
                    // since types cannot be indexed as variables).
                    self.advance(); // type name
                    self.advance(); // '['
                    let elem_ty = Type::from_builtin_keyword(&name)
                        .unwrap_or_else(|| Type::Struct(name.clone()));
                    let explicit_len = if self.check(&TokenKind::RBracket) {
                        None
                    } else {
                        let len_expr = self.parse_expr()?;
                        let v = self.eval_const_int(&len_expr).ok_or_else(|| {
                            ShaderCompileError::SyntaxError(format!(
                                "Array constructor length must be constant integer at {}",
                                tok.span
                            ))
                        })?;
                        if v <= 0 || (v as usize) > MAX_ARRAY_LEN {
                            return Err(ShaderCompileError::SyntaxError(format!(
                                "Array constructor length {v} out of range at {}",
                                tok.span
                            )));
                        }
                        Some(v as usize)
                    };
                    self.expect(&TokenKind::RBracket, "']' in array constructor")?;
                    self.expect(&TokenKind::LParen, "'(' in array constructor")?;
                    let args = self.parse_arg_list()?;
                    let len = explicit_len.unwrap_or(args.len());
                    if len == 0 {
                        return Err(ShaderCompileError::SyntaxError(format!(
                            "Zero-length array constructor at {}",
                            tok.span
                        )));
                    }
                    return Ok(Expr::new(
                        ExprKind::ArrayConstructor { elem_ty, len, args },
                        tok.span,
                    ));
                }

                self.advance();
                if self.eat(&TokenKind::LParen) {
                    self.enter_depth(tok.span)?;
                    let args = self.parse_arg_list()?;
                    self.exit_depth();
                    Ok(Expr::new(ExprKind::Call { callee: name, args }, tok.span))
                } else {
                    Ok(Expr::new(ExprKind::Ident(name), tok.span))
                }
            }
            other => Err(ShaderCompileError::SyntaxError(format!(
                "Unexpected token {:?} in expression at {}",
                other, tok.span
            ))),
        }
    }
}
