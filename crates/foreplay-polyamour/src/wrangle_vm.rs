// SPDX-License-Identifier: MPL-2.0
//! Deterministic VEX-Inspired Wrangle VM, E-Graph Equality Saturation Optimizer (`M-003`),
//! Chunked `PAGE_SIZE=1024` CPU Evaluator, Verified WGSL Emitter, and Reverse-Mode Autodiff
//! (`foreplay-polyamour::wrangle_vm`).
//!
//! Licensed under `MPL-2.0`.

use crate::geo_detail::{AttrColumn, AttrDomain, AttrInterpRule, AttrType, GeoDetail, PAGE_SIZE};
use crate::wrangle_geo::{
    GeoCmd, MAX_ARRAY_CAP, PointGrid, SurfaceIndex, WrangleReport, WrangleRuntime, apply_geo_cmds,
};
use bevy_math::Vec3;
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};
use thiserror::Error;

/// Largest unroll count of a `for` loop.
pub const MAX_UNROLL: usize = 32;

/// Errors returned during wrangle parsing, compilation, or execution.
#[derive(Clone, Debug, Error, PartialEq, Eq)]
pub enum WrangleError {
    #[error("syntax error at token {pos}: {msg}")]
    Syntax { pos: usize, msg: String },
    #[error("unknown function '{0}'")]
    UnknownFunction(String),
    #[error("type/arity error for '{0}': {1}")]
    Arity(String, String),
    #[error("unknown attribute or parameter '{0}'")]
    UnknownSymbol(String),
    #[error("type error: {0}")]
    Type(String),
    #[error("budget exceeded: {what} (limit {limit})")]
    Budget { what: String, limit: usize },
    #[error("invalid {domain} id {id}")]
    InvalidElement { domain: String, id: i64 },
    #[error("unknown field '{0}' (not in the runtime fields or the geometry's VDB attachments)")]
    UnknownField(String),
}

/// Runtime evaluation context passed to [`CompiledWrangle::execute`].
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct WrangleEvalContext {
    pub time: f32,
    pub params: BTreeMap<String, f32>,
    pub seed: i32,
}

/// Type of a VEX-like variable or expression.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum ValType {
    F32,
    I32,
    Vec2,
    Vec3,
    Vec4,
    /// Bounded integer array of capacity `n` (`1..=32`). Lane 0 holds the length, lanes
    /// `1..=n` the elements; unused slots read `-1`. `int[] a = ...` declares one (`n` = 0 in a
    /// declaration means "take the initialiser's capacity").
    IntArray(u8),
}

impl ValType {
    pub fn lanes(self) -> usize {
        match self {
            Self::F32 | Self::I32 => 1,
            Self::Vec2 => 2,
            Self::Vec3 => 3,
            Self::Vec4 => 4,
            Self::IntArray(n) => n as usize + 1,
        }
    }

    pub fn is_array(self) -> bool {
        matches!(self, Self::IntArray(_))
    }
}

/// Built-in attribute reference in AST.
#[derive(Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct AttrRef {
    pub name: String,
    pub type_hint: Option<ValType>,
}

/// AST binary operators.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum BinOp {
    Add,
    Sub,
    Mul,
    Div,
    Lt,
    Le,
    Gt,
    Ge,
    Eq,
    Ne,
    And,
    Or,
}

/// AST expressions.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub enum Expr {
    Float(f32),
    Int(i32),
    Var(String),
    Attr(AttrRef),
    Param(String),
    UnaryNeg(Box<Expr>),
    Binary(BinOp, Box<Expr>, Box<Expr>),
    Swizzle(Box<Expr>, String),
    Call(String, Vec<Expr>),
}

/// AST statements.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub enum Stmt {
    VarDecl {
        ty: ValType,
        name: String,
        init: Expr,
    },
    AssignVar {
        name: String,
        swizzle: Option<String>,
        rhs: Expr,
    },
    AssignAttr {
        attr: AttrRef,
        swizzle: Option<String>,
        rhs: Expr,
    },
    If {
        cond: Expr,
        then_body: Vec<Stmt>,
        else_body: Vec<Stmt>,
    },
    For {
        init: Box<Stmt>,
        cond: Expr,
        step: Box<Stmt>,
        body: Vec<Stmt>,
    },
    ExprStmt(Expr),
}

// ============================================================================
// Lexer & Recursive-Descent Parser
// ============================================================================

#[derive(Clone, Debug, PartialEq)]
enum Tok {
    Ident(String),
    Attr { name: String, hint: Option<ValType> },
    Param(String),
    Float(f32),
    Int(i32),
    Str(String),
    Plus,
    Minus,
    Star,
    Slash,
    Eq,
    PlusEq,
    MinusEq,
    StarEq,
    SlashEq,
    EqEq,
    Ne,
    Lt,
    Le,
    Gt,
    Ge,
    AndAnd,
    OrOr,
    LParen,
    RParen,
    LBrace,
    RBrace,
    LBracket,
    RBracket,
    Comma,
    Semi,
    Dot,
    Eof,
}

fn tokenize(src: &str) -> Result<Vec<Tok>, WrangleError> {
    let bytes = src.as_bytes();
    let mut i = 0;
    let mut out = Vec::new();
    while i < bytes.len() {
        let c = bytes[i] as char;
        if c.is_ascii_whitespace() {
            i += 1;
            continue;
        }
        // Line comments
        if c == '/' && i + 1 < bytes.len() && bytes[i + 1] as char == '/' {
            while i < bytes.len() && bytes[i] as char != '\n' {
                i += 1;
            }
            continue;
        }
        // Block comments
        if c == '/' && i + 1 < bytes.len() && bytes[i + 1] as char == '*' {
            i += 2;
            while i + 1 < bytes.len() && !(bytes[i] as char == '*' && bytes[i + 1] as char == '/') {
                i += 1;
            }
            i = (i + 2).min(bytes.len());
            continue;
        }
        // String literal
        if c == '"' {
            i += 1;
            let start = i;
            while i < bytes.len() && bytes[i] as char != '"' {
                i += 1;
            }
            let s = src[start..i].to_string();
            if i < bytes.len() {
                i += 1;
            }
            out.push(Tok::Str(s));
            continue;
        }
        // Parameter reference `$name`
        if c == '$' {
            i += 1;
            let start = i;
            while i < bytes.len() && (bytes[i] as char).is_ascii_alphanumeric()
                || (i < bytes.len() && bytes[i] as char == '_')
            {
                i += 1;
            }
            out.push(Tok::Param(src[start..i].to_string()));
            continue;
        }
        // Typed attribute prefix: `f@name`, `v@name`, `i@name`, `p@name`, `u@name`, `s@name`
        if matches!(c, 'f' | 'v' | 'i' | 'p' | 'u' | 's')
            && i + 1 < bytes.len()
            && bytes[i + 1] as char == '@'
        {
            let hint = match c {
                'f' => Some(ValType::F32),
                'i' | 'u' => Some(ValType::I32),
                'v' => Some(ValType::Vec3),
                'p' => Some(ValType::Vec4),
                _ => None,
            };
            i += 2;
            let start = i;
            while i < bytes.len()
                && ((bytes[i] as char).is_ascii_alphanumeric() || bytes[i] as char == '_')
            {
                i += 1;
            }
            out.push(Tok::Attr {
                name: src[start..i].to_string(),
                hint,
            });
            continue;
        }
        // Untyped `@name`
        if c == '@' {
            i += 1;
            let start = i;
            while i < bytes.len()
                && ((bytes[i] as char).is_ascii_alphanumeric() || bytes[i] as char == '_')
            {
                i += 1;
            }
            out.push(Tok::Attr {
                name: src[start..i].to_string(),
                hint: None,
            });
            continue;
        }
        // Numbers
        if c.is_ascii_digit()
            || (c == '.' && i + 1 < bytes.len() && (bytes[i + 1] as char).is_ascii_digit())
        {
            let start = i;
            let mut has_dot = c == '.';
            i += 1;
            while i < bytes.len() {
                let ch = bytes[i] as char;
                if ch.is_ascii_digit() {
                    i += 1;
                } else if ch == '.' && !has_dot {
                    has_dot = true;
                    i += 1;
                } else {
                    break;
                }
            }
            let slice = &src[start..i];
            if has_dot {
                let val: f32 = slice.parse().map_err(|_| WrangleError::Syntax {
                    pos: start,
                    msg: format!("invalid float '{slice}'"),
                })?;
                out.push(Tok::Float(val));
            } else {
                let val: i32 = slice.parse().map_err(|_| WrangleError::Syntax {
                    pos: start,
                    msg: format!("invalid int '{slice}'"),
                })?;
                out.push(Tok::Int(val));
            }
            continue;
        }
        // Identifiers
        if c.is_ascii_alphabetic() || c == '_' {
            let start = i;
            i += 1;
            while i < bytes.len()
                && ((bytes[i] as char).is_ascii_alphanumeric() || bytes[i] as char == '_')
            {
                i += 1;
            }
            out.push(Tok::Ident(src[start..i].to_string()));
            continue;
        }
        // Two-char operators
        let two = if i + 1 < bytes.len() {
            &src[i..i + 2]
        } else {
            ""
        };
        let two_tok = match two {
            "+=" => Some(Tok::PlusEq),
            "-=" => Some(Tok::MinusEq),
            "*=" => Some(Tok::StarEq),
            "/=" => Some(Tok::SlashEq),
            "==" => Some(Tok::EqEq),
            "!=" => Some(Tok::Ne),
            "<=" => Some(Tok::Le),
            ">=" => Some(Tok::Ge),
            "&&" => Some(Tok::AndAnd),
            "||" => Some(Tok::OrOr),
            _ => None,
        };
        if let Some(t) = two_tok {
            out.push(t);
            i += 2;
            continue;
        }
        // Single-char operators
        let one_tok = match c {
            '+' => Tok::Plus,
            '-' => Tok::Minus,
            '*' => Tok::Star,
            '/' => Tok::Slash,
            '=' => Tok::Eq,
            '<' => Tok::Lt,
            '>' => Tok::Gt,
            '(' => Tok::LParen,
            ')' => Tok::RParen,
            '{' => Tok::LBrace,
            '}' => Tok::RBrace,
            '[' => Tok::LBracket,
            ']' => Tok::RBracket,
            ',' => Tok::Comma,
            ';' => Tok::Semi,
            '.' => Tok::Dot,
            _ => {
                return Err(WrangleError::Syntax {
                    pos: i,
                    msg: format!("unexpected char '{c}'"),
                });
            }
        };
        out.push(one_tok);
        i += 1;
    }
    out.push(Tok::Eof);
    Ok(out)
}

struct Parser {
    toks: Vec<Tok>,
    pos: usize,
}

impl Parser {
    fn new(toks: Vec<Tok>) -> Self {
        Self { toks, pos: 0 }
    }

    fn peek(&self) -> &Tok {
        self.toks.get(self.pos).unwrap_or(&Tok::Eof)
    }

    fn bump(&mut self) -> Tok {
        let t = self.peek().clone();
        if self.pos < self.toks.len() {
            self.pos += 1;
        }
        t
    }

    fn expect(&mut self, expected: &Tok) -> Result<(), WrangleError> {
        if self.peek() == expected {
            self.bump();
            Ok(())
        } else {
            Err(WrangleError::Syntax {
                pos: self.pos,
                msg: format!("expected {expected:?}, found {:?}", self.peek()),
            })
        }
    }

    fn parse_program(&mut self) -> Result<Vec<Stmt>, WrangleError> {
        let mut stmts = Vec::new();
        while *self.peek() != Tok::Eof {
            stmts.push(self.parse_stmt()?);
        }
        Ok(stmts)
    }

    fn parse_stmt(&mut self) -> Result<Stmt, WrangleError> {
        match self.peek().clone() {
            Tok::Ident(kw) if kw == "if" => {
                self.bump();
                self.expect(&Tok::LParen)?;
                let cond = self.parse_expr()?;
                self.expect(&Tok::RParen)?;
                let then_body = self.parse_block()?;
                let else_body = if matches!(self.peek(), Tok::Ident(e) if e == "else") {
                    self.bump();
                    self.parse_block()?
                } else {
                    Vec::new()
                };
                Ok(Stmt::If {
                    cond,
                    then_body,
                    else_body,
                })
            }
            Tok::Ident(kw) if kw == "for" => {
                self.bump();
                self.expect(&Tok::LParen)?;
                let init = self.parse_simple_stmt()?;
                self.expect(&Tok::Semi)?;
                let cond = self.parse_expr()?;
                self.expect(&Tok::Semi)?;
                let step = self.parse_simple_stmt()?;
                self.expect(&Tok::RParen)?;
                let body = self.parse_block()?;
                Ok(Stmt::For {
                    init: Box::new(init),
                    cond,
                    step: Box::new(step),
                    body,
                })
            }
            _ => {
                let s = self.parse_simple_stmt()?;
                if *self.peek() == Tok::Semi {
                    self.bump();
                }
                Ok(s)
            }
        }
    }

    fn parse_block(&mut self) -> Result<Vec<Stmt>, WrangleError> {
        self.expect(&Tok::LBrace)?;
        let mut out = Vec::new();
        while *self.peek() != Tok::RBrace && *self.peek() != Tok::Eof {
            out.push(self.parse_stmt()?);
        }
        self.expect(&Tok::RBrace)?;
        Ok(out)
    }

    fn parse_simple_stmt(&mut self) -> Result<Stmt, WrangleError> {
        // Variable declaration: `float x = ...` / `vec3 p = ...` / `int k = ...`
        if let Tok::Ident(ty_name) = self.peek().clone()
            && let Some(ty) = match ty_name.as_str() {
                "float" => Some(ValType::F32),
                "int" => Some(ValType::I32),
                "vec2" => Some(ValType::Vec2),
                "vec3" | "vector" => Some(ValType::Vec3),
                "vec4" => Some(ValType::Vec4),
                _ => None,
            }
        {
            self.bump();
            let ty = if ty == ValType::I32 && *self.peek() == Tok::LBracket {
                self.bump();
                self.expect(&Tok::RBracket)?;
                ValType::IntArray(0)
            } else {
                ty
            };
            let name = match self.bump() {
                Tok::Ident(n) => n,
                other => {
                    return Err(WrangleError::Syntax {
                        pos: self.pos,
                        msg: format!("expected variable identifier, got {other:?}"),
                    });
                }
            };
            self.expect(&Tok::Eq)?;
            let init = self.parse_expr()?;
            return Ok(Stmt::VarDecl { ty, name, init });
        }

        // Attribute assignment: `@P = ...` or `@P.y += ...`
        if let Tok::Attr { name, hint } = self.peek().clone() {
            self.bump();
            let swizzle = if *self.peek() == Tok::Dot {
                self.bump();
                match self.bump() {
                    Tok::Ident(sw) => Some(sw),
                    other => {
                        return Err(WrangleError::Syntax {
                            pos: self.pos,
                            msg: format!("expected swizzle after '.', got {other:?}"),
                        });
                    }
                }
            } else {
                None
            };
            let attr = AttrRef {
                name,
                type_hint: hint,
            };
            let lhs_expr = match &swizzle {
                Some(sw) => Expr::Swizzle(Box::new(Expr::Attr(attr.clone())), sw.clone()),
                None => Expr::Attr(attr.clone()),
            };
            let rhs = match self.peek().clone() {
                Tok::Eq => {
                    self.bump();
                    self.parse_expr()?
                }
                Tok::PlusEq => {
                    self.bump();
                    Expr::Binary(BinOp::Add, Box::new(lhs_expr), Box::new(self.parse_expr()?))
                }
                Tok::MinusEq => {
                    self.bump();
                    Expr::Binary(BinOp::Sub, Box::new(lhs_expr), Box::new(self.parse_expr()?))
                }
                Tok::StarEq => {
                    self.bump();
                    Expr::Binary(BinOp::Mul, Box::new(lhs_expr), Box::new(self.parse_expr()?))
                }
                Tok::SlashEq => {
                    self.bump();
                    Expr::Binary(BinOp::Div, Box::new(lhs_expr), Box::new(self.parse_expr()?))
                }
                other => {
                    return Err(WrangleError::Syntax {
                        pos: self.pos,
                        msg: format!("expected assignment operator, got {other:?}"),
                    });
                }
            };
            return Ok(Stmt::AssignAttr { attr, swizzle, rhs });
        }

        // Variable assignment or expression statement
        if let Tok::Ident(name) = self.peek().clone() {
            let saved_pos = self.pos;
            self.bump();
            let swizzle = if *self.peek() == Tok::Dot {
                self.bump();
                match self.bump() {
                    Tok::Ident(sw) => Some(sw),
                    _ => {
                        self.pos = saved_pos;
                        return Ok(Stmt::ExprStmt(self.parse_expr()?));
                    }
                }
            } else {
                None
            };
            let lhs_expr = match &swizzle {
                Some(sw) => Expr::Swizzle(Box::new(Expr::Var(name.clone())), sw.clone()),
                None => Expr::Var(name.clone()),
            };
            match self.peek().clone() {
                Tok::Eq => {
                    self.bump();
                    let rhs = self.parse_expr()?;
                    return Ok(Stmt::AssignVar { name, swizzle, rhs });
                }
                Tok::PlusEq => {
                    self.bump();
                    let rhs =
                        Expr::Binary(BinOp::Add, Box::new(lhs_expr), Box::new(self.parse_expr()?));
                    return Ok(Stmt::AssignVar { name, swizzle, rhs });
                }
                Tok::MinusEq => {
                    self.bump();
                    let rhs =
                        Expr::Binary(BinOp::Sub, Box::new(lhs_expr), Box::new(self.parse_expr()?));
                    return Ok(Stmt::AssignVar { name, swizzle, rhs });
                }
                Tok::StarEq => {
                    self.bump();
                    let rhs =
                        Expr::Binary(BinOp::Mul, Box::new(lhs_expr), Box::new(self.parse_expr()?));
                    return Ok(Stmt::AssignVar { name, swizzle, rhs });
                }
                Tok::SlashEq => {
                    self.bump();
                    let rhs =
                        Expr::Binary(BinOp::Div, Box::new(lhs_expr), Box::new(self.parse_expr()?));
                    return Ok(Stmt::AssignVar { name, swizzle, rhs });
                }
                _ => {
                    self.pos = saved_pos;
                }
            }
        }

        Ok(Stmt::ExprStmt(self.parse_expr()?))
    }

    fn parse_expr(&mut self) -> Result<Expr, WrangleError> {
        self.parse_or()
    }

    fn parse_or(&mut self) -> Result<Expr, WrangleError> {
        let mut lhs = self.parse_and()?;
        while *self.peek() == Tok::OrOr {
            self.bump();
            let rhs = self.parse_and()?;
            lhs = Expr::Binary(BinOp::Or, Box::new(lhs), Box::new(rhs));
        }
        Ok(lhs)
    }

    fn parse_and(&mut self) -> Result<Expr, WrangleError> {
        let mut lhs = self.parse_cmp()?;
        while *self.peek() == Tok::AndAnd {
            self.bump();
            let rhs = self.parse_cmp()?;
            lhs = Expr::Binary(BinOp::And, Box::new(lhs), Box::new(rhs));
        }
        Ok(lhs)
    }

    fn parse_cmp(&mut self) -> Result<Expr, WrangleError> {
        let mut lhs = self.parse_add()?;
        loop {
            let op = match self.peek() {
                Tok::Lt => BinOp::Lt,
                Tok::Le => BinOp::Le,
                Tok::Gt => BinOp::Gt,
                Tok::Ge => BinOp::Ge,
                Tok::EqEq => BinOp::Eq,
                Tok::Ne => BinOp::Ne,
                _ => break,
            };
            self.bump();
            let rhs = self.parse_add()?;
            lhs = Expr::Binary(op, Box::new(lhs), Box::new(rhs));
        }
        Ok(lhs)
    }

    fn parse_add(&mut self) -> Result<Expr, WrangleError> {
        let mut lhs = self.parse_mul()?;
        loop {
            let op = match self.peek() {
                Tok::Plus => BinOp::Add,
                Tok::Minus => BinOp::Sub,
                _ => break,
            };
            self.bump();
            let rhs = self.parse_mul()?;
            lhs = Expr::Binary(op, Box::new(lhs), Box::new(rhs));
        }
        Ok(lhs)
    }

    fn parse_mul(&mut self) -> Result<Expr, WrangleError> {
        let mut lhs = self.parse_unary()?;
        loop {
            let op = match self.peek() {
                Tok::Star => BinOp::Mul,
                Tok::Slash => BinOp::Div,
                _ => break,
            };
            self.bump();
            let rhs = self.parse_unary()?;
            lhs = Expr::Binary(op, Box::new(lhs), Box::new(rhs));
        }
        Ok(lhs)
    }

    fn parse_unary(&mut self) -> Result<Expr, WrangleError> {
        if *self.peek() == Tok::Minus {
            self.bump();
            let inner = self.parse_unary()?;
            return Ok(Expr::UnaryNeg(Box::new(inner)));
        }
        if *self.peek() == Tok::Plus {
            self.bump();
            return self.parse_unary();
        }
        self.parse_postfix()
    }

    fn parse_postfix(&mut self) -> Result<Expr, WrangleError> {
        let mut expr = self.parse_primary()?;
        loop {
            if *self.peek() == Tok::LBracket {
                // `a[i]` is encoded as the call `__index(a, i)` (keeps the AST enum stable).
                self.bump();
                let idx = self.parse_expr()?;
                self.expect(&Tok::RBracket)?;
                expr = Expr::Call("__index".into(), vec![expr, idx]);
                continue;
            }
            if *self.peek() != Tok::Dot {
                break;
            }
            self.bump();
            match self.bump() {
                Tok::Ident(sw) => {
                    expr = Expr::Swizzle(Box::new(expr), sw);
                }
                other => {
                    return Err(WrangleError::Syntax {
                        pos: self.pos,
                        msg: format!("expected swizzle field, got {other:?}"),
                    });
                }
            }
        }
        Ok(expr)
    }

    fn parse_primary(&mut self) -> Result<Expr, WrangleError> {
        match self.bump() {
            Tok::Float(v) => Ok(Expr::Float(v)),
            Tok::Int(v) => Ok(Expr::Int(v)),
            Tok::Attr { name, hint } => Ok(Expr::Attr(AttrRef {
                name,
                type_hint: hint,
            })),
            Tok::Param(name) => Ok(Expr::Param(name)),
            Tok::Ident(name) => {
                if *self.peek() == Tok::LParen {
                    self.bump();
                    let mut args = Vec::new();
                    if *self.peek() != Tok::RParen {
                        loop {
                            args.push(self.parse_expr()?);
                            if *self.peek() == Tok::Comma {
                                self.bump();
                            } else {
                                break;
                            }
                        }
                    }
                    self.expect(&Tok::RParen)?;
                    Ok(Expr::Call(name, args))
                } else {
                    Ok(Expr::Var(name))
                }
            }
            Tok::LParen => {
                let inner = self.parse_expr()?;
                self.expect(&Tok::RParen)?;
                Ok(inner)
            }
            // String literals are encoded as `Var("\"text")`; only intrinsics that take a
            // name accept them.
            Tok::Str(text) => Ok(Expr::Var(format!("\"{text}"))),
            other => Err(WrangleError::Syntax {
                pos: self.pos,
                msg: format!("unexpected token {other:?}"),
            }),
        }
    }
}

pub fn parse_wrangle(src: &str) -> Result<Vec<Stmt>, WrangleError> {
    let toks = tokenize(src)?;
    let mut parser = Parser::new(toks);
    parser.parse_program()
}

// ============================================================================
// E-Graph Equality Saturation Optimizer (M-003)
// ============================================================================

/// Canonical bit-exact float key for hashconsing constants in [`EGraph`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct OrderedF32(pub u32);

impl OrderedF32 {
    pub fn from_f32(v: f32) -> Self {
        // Normalize -0.0 to +0.0 for canonical hashconsing
        let norm = if v == 0.0 { 0.0 } else { v };
        Self(norm.to_bits())
    }

    pub fn to_f32(self) -> f32 {
        f32::from_bits(self.0)
    }
}

/// E-class identifier inside [`EGraph`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct EId(pub u32);

/// Scalar e-node representation for algebraic & trig equality saturation.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum ENode {
    Const(OrderedF32),
    InputAttr {
        name: String,
        lane: u8,
    },
    InputParam(String),
    Builtin(String),
    Add(EId, EId),
    Sub(EId, EId),
    Mul(EId, EId),
    Div(EId, EId),
    Neg(EId),
    Fma(EId, EId, EId),
    Sin(EId),
    Cos(EId),
    Sqrt(EId),
    Abs(EId),
    Min(EId, EId),
    Max(EId, EId),
    Clamp(EId, EId, EId),
    Mix(EId, EId, EId),
    CmpLt(EId, EId),
    Select(EId, EId, EId),
    Noise3(EId, EId, EId),
    Fbm3(EId, EId, EId),
    Curl3(EId, EId, EId, u8),
    XyzDist(EId, EId, EId),
    NearPoints(EId, EId, EId, EId),
    /// CPU-only query against the frozen input snapshot or a runtime field (T14).
    Spatial(SpatialOp, Vec<EId>),
}

/// Spatial / field / foreign-element read intrinsics (CPU only; see [`crate::wrangle_geo`]).
///
/// Each op yields one scalar lane; multi-lane results (arrays, `surf_*` records) are several
/// nodes that share one query through the executor's per-chunk query cache.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum SpatialOp {
    /// `near_ids(p, radius, cap)`; args `[x, y, z, radius]`. Slot 0 = length, slot `k` = the
    /// `k-1`-th nearest id (`-1` when absent). Order: distance², then point id.
    NearIds { cap: u8, slot: u8 },
    /// `knn_ids(p, k)`; args `[x, y, z]`, same slot layout.
    KnnIds { k: u8, slot: u8 },
    /// `surf_*(p[, max_dist])`; args `[x, y, z, max_dist]`. Lanes: 0 distance (`-1` if none),
    /// 1 prim (`-1`), 2 u, 3 v, 4 fan triangle, 5..=7 position.
    Surface { lane: u8 },
    /// `field_sample("name", p)`; args `[x, y, z]`.
    Field { name: String },
    /// `point_attr("name", id)`; args `[id]`. Out-of-range ids read 0.
    PointAttr { name: String, lane: u8 },
}

impl SpatialOp {
    /// Query-cache key: ops with the same key and argument registers share one query.
    fn cache_key(&self) -> Option<(u8, u8)> {
        match self {
            Self::NearIds { cap, .. } => Some((0, *cap)),
            Self::KnnIds { k, .. } => Some((1, *k)),
            Self::Surface { .. } => Some((2, 0)),
            _ => None,
        }
    }
}

impl ENode {
    fn children(&self) -> Vec<EId> {
        if let Self::Spatial(_, args) = self {
            return args.clone();
        }
        match *self {
            Self::Const(_) | Self::InputAttr { .. } | Self::InputParam(_) | Self::Builtin(_) => {
                Vec::new()
            }
            Self::Neg(a) | Self::Sin(a) | Self::Cos(a) | Self::Sqrt(a) | Self::Abs(a) => vec![a],
            Self::Add(a, b)
            | Self::Sub(a, b)
            | Self::Mul(a, b)
            | Self::Div(a, b)
            | Self::Min(a, b)
            | Self::Max(a, b)
            | Self::CmpLt(a, b) => vec![a, b],
            Self::Fma(a, b, c)
            | Self::Clamp(a, b, c)
            | Self::Mix(a, b, c)
            | Self::Select(a, b, c)
            | Self::Noise3(a, b, c)
            | Self::Fbm3(a, b, c)
            | Self::XyzDist(a, b, c) => vec![a, b, c],
            Self::Curl3(a, b, c, _) | Self::NearPoints(a, b, c, _) => vec![a, b, c],
            Self::Spatial(..) => Vec::new(),
        }
    }

    fn map_children(&self, mut f: impl FnMut(EId) -> EId) -> Self {
        match self {
            Self::Const(_) | Self::InputAttr { .. } | Self::InputParam(_) | Self::Builtin(_) => {
                self.clone()
            }
            Self::Neg(a) => Self::Neg(f(*a)),
            Self::Sin(a) => Self::Sin(f(*a)),
            Self::Cos(a) => Self::Cos(f(*a)),
            Self::Sqrt(a) => Self::Sqrt(f(*a)),
            Self::Abs(a) => Self::Abs(f(*a)),
            Self::Add(a, b) => Self::Add(f(*a), f(*b)),
            Self::Sub(a, b) => Self::Sub(f(*a), f(*b)),
            Self::Mul(a, b) => Self::Mul(f(*a), f(*b)),
            Self::Div(a, b) => Self::Div(f(*a), f(*b)),
            Self::Min(a, b) => Self::Min(f(*a), f(*b)),
            Self::Max(a, b) => Self::Max(f(*a), f(*b)),
            Self::CmpLt(a, b) => Self::CmpLt(f(*a), f(*b)),
            Self::Fma(a, b, c) => Self::Fma(f(*a), f(*b), f(*c)),
            Self::Clamp(a, b, c) => Self::Clamp(f(*a), f(*b), f(*c)),
            Self::Mix(a, b, c) => Self::Mix(f(*a), f(*b), f(*c)),
            Self::Select(a, b, c) => Self::Select(f(*a), f(*b), f(*c)),
            Self::Noise3(a, b, c) => Self::Noise3(f(*a), f(*b), f(*c)),
            Self::Fbm3(a, b, c) => Self::Fbm3(f(*a), f(*b), f(*c)),
            Self::XyzDist(a, b, c) => Self::XyzDist(f(*a), f(*b), f(*c)),
            Self::Curl3(a, b, c, lane) => Self::Curl3(f(*a), f(*b), f(*c), *lane),
            Self::NearPoints(a, b, c, d) => Self::NearPoints(f(*a), f(*b), f(*c), f(*d)),
            Self::Spatial(op, args) => {
                Self::Spatial(op.clone(), args.iter().map(|a| f(*a)).collect())
            }
        }
    }

    fn op_cost(&self) -> u32 {
        match self {
            Self::Const(_) | Self::InputAttr { .. } | Self::InputParam(_) | Self::Builtin(_) => 1,
            Self::Neg(_) | Self::Abs(_) | Self::Min(_, _) | Self::Max(_, _) => 2,
            Self::Add(_, _) | Self::Sub(_, _) | Self::Mul(_, _) | Self::CmpLt(_, _) => 3,
            Self::Fma(_, _, _) | Self::Select(_, _, _) | Self::Clamp(_, _, _) => 4,
            Self::Div(_, _) | Self::Mix(_, _, _) => 5,
            Self::Sin(_) | Self::Cos(_) | Self::Sqrt(_) => 8,
            Self::Noise3(_, _, _) | Self::XyzDist(_, _, _) => 16,
            Self::Fbm3(_, _, _) | Self::Curl3(_, _, _, _) | Self::NearPoints(_, _, _, _) => 32,
            Self::Spatial(..) => 32,
        }
    }
}

/// E-class holding equivalent [`ENode`]s plus optional constant-fold lattice value.
#[derive(Clone, Debug)]
pub struct EClass {
    pub id: EId,
    pub nodes: BTreeSet<ENode>,
    pub const_val: Option<f32>,
}

/// Clean pure-Rust equality saturation engine (`egg`-style E-Graph).
#[derive(Clone, Debug, Default)]
pub struct EGraph {
    parents: Vec<u32>,
    classes: BTreeMap<u32, EClass>,
    memo: BTreeMap<ENode, EId>,
    pending: Vec<EId>,
}

impl EGraph {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn class_count(&self) -> usize {
        self.classes.len()
    }

    pub fn find(&self, mut id: EId) -> EId {
        while let Some(&p) = self.parents.get(id.0 as usize) {
            if p == id.0 {
                return id;
            }
            id = EId(p);
        }
        id
    }

    pub fn find_mut(&mut self, id: EId) -> EId {
        let root = self.find(id);
        let mut cur = id.0;
        while cur != root.0 {
            let next = self.parents[cur as usize];
            self.parents[cur as usize] = root.0;
            cur = next;
        }
        root
    }

    pub fn add(&mut self, node: ENode) -> EId {
        let canon = node.map_children(|c| self.find_mut(c));
        if let Some(&existing) = self.memo.get(&canon) {
            return self.find_mut(existing);
        }
        let id = EId(self.parents.len() as u32);
        self.parents.push(id.0);
        let const_val = match &canon {
            ENode::Const(bits) => Some(bits.to_f32()),
            _ => None,
        };
        let mut nodes = BTreeSet::new();
        nodes.insert(canon.clone());
        self.classes.insert(
            id.0,
            EClass {
                id,
                nodes,
                const_val,
            },
        );
        self.memo.insert(canon, id);
        id
    }

    pub fn add_const(&mut self, v: f32) -> EId {
        self.add(ENode::Const(OrderedF32::from_f32(v)))
    }

    pub fn union(&mut self, a: EId, b: EId) -> EId {
        let ra = self.find_mut(a);
        let rb = self.find_mut(b);
        if ra == rb {
            return ra;
        }
        self.parents[rb.0 as usize] = ra.0;
        let class_b = self.classes.remove(&rb.0);
        if let (Some(cb), Some(ca)) = (class_b, self.classes.get_mut(&ra.0)) {
            if ca.const_val.is_none() {
                ca.const_val = cb.const_val;
            }
            for n in cb.nodes {
                ca.nodes.insert(n);
            }
        }
        self.pending.push(ra);
        ra
    }

    fn rebuild(&mut self) {
        while !self.pending.is_empty() {
            self.pending.clear();
            let old_memo: Vec<(ENode, EId)> =
                self.memo.iter().map(|(k, v)| (k.clone(), *v)).collect();
            self.memo.clear();
            for (node, id) in old_memo {
                let canon = node.map_children(|c| self.find_mut(c));
                let target = self.find_mut(id);
                if let Some(&prev) = self.memo.get(&canon) {
                    let prev_root = self.find_mut(prev);
                    if prev_root != target {
                        self.union(prev_root, target);
                    }
                } else {
                    self.memo.insert(canon.clone(), target);
                }
            }
            // Refresh class node sets with canonicalized children & constant folding
            let keys: Vec<u32> = self.classes.keys().copied().collect();
            for k in keys {
                let nodes: Vec<ENode> = self
                    .classes
                    .get(&k)
                    .map(|c| c.nodes.iter().cloned().collect())
                    .unwrap_or_default();
                let mut folded: Option<f32> = self.classes.get(&k).and_then(|c| c.const_val);
                let mut new_set = BTreeSet::new();
                for n in nodes {
                    let cn = n.map_children(|c| self.find_mut(c));
                    if folded.is_none() {
                        folded = self.eval_const_node(&cn);
                    }
                    new_set.insert(cn);
                }
                if let Some(c) = self.classes.get_mut(&k) {
                    c.nodes = new_set;
                    c.const_val = folded;
                }
                if let Some(cv) = folded {
                    let cid = self.add_const(cv);
                    let root = self.find_mut(EId(k));
                    if self.find_mut(cid) != root {
                        self.union(cid, root);
                    }
                }
            }
        }
    }

    fn eval_const_node(&self, node: &ENode) -> Option<f32> {
        let c = |id: EId| -> Option<f32> {
            let r = self.find(id);
            self.classes.get(&r.0).and_then(|cl| cl.const_val)
        };
        let v = match *node {
            ENode::Const(bits) => bits.to_f32(),
            ENode::Neg(a) => -c(a)?,
            ENode::Add(a, b) => c(a)? + c(b)?,
            ENode::Sub(a, b) => c(a)? - c(b)?,
            ENode::Mul(a, b) => c(a)? * c(b)?,
            ENode::Div(a, b) => {
                let denom = c(b)?;
                if denom.abs() < 1e-12 {
                    return None;
                }
                c(a)? / denom
            }
            ENode::Fma(a, b, d) => c(a)?.mul_add(c(b)?, c(d)?),
            ENode::Sin(a) => c(a)?.sin(),
            ENode::Cos(a) => c(a)?.cos(),
            ENode::Sqrt(a) => {
                let x = c(a)?;
                if x < 0.0 {
                    return None;
                }
                x.sqrt()
            }
            ENode::Abs(a) => c(a)?.abs(),
            ENode::Min(a, b) => c(a)?.min(c(b)?),
            ENode::Max(a, b) => c(a)?.max(c(b)?),
            ENode::Clamp(x, lo, hi) => c(x)?.clamp(c(lo)?, c(hi)?),
            ENode::Mix(a, b, t) => {
                let va = c(a)?;
                let vb = c(b)?;
                let vt = c(t)?;
                va + (vb - va) * vt
            }
            _ => return None,
        };
        if v.is_finite() { Some(v) } else { None }
    }

    fn is_zero(&self, id: EId) -> bool {
        let r = self.find(id);
        self.classes
            .get(&r.0)
            .and_then(|c| c.const_val)
            .is_some_and(|v| v == 0.0)
    }

    fn is_one(&self, id: EId) -> bool {
        let r = self.find(id);
        self.classes
            .get(&r.0)
            .and_then(|c| c.const_val)
            .is_some_and(|v| (v - 1.0).abs() <= 1e-7)
    }

    /// Runs equality saturation rewrite rules up to `max_iters` or `node_limit`.
    /// Returns the number of rewrite unions applied.
    pub fn saturate(&mut self, max_iters: usize, node_limit: usize) -> usize {
        let mut total_unions = 0usize;
        for _iter in 0..max_iters {
            if self.parents.len() >= node_limit {
                break;
            }
            let mut merges: Vec<(EId, EId)> = Vec::new();
            let mut new_adds: Vec<(EId, ENode)> = Vec::new();

            let class_snapshot: Vec<(u32, Vec<ENode>)> = self
                .classes
                .iter()
                .map(|(&id, cl)| (id, cl.nodes.iter().cloned().collect()))
                .collect();
            let class_map: BTreeMap<u32, Vec<ENode>> = class_snapshot.iter().cloned().collect();

            for (cid, nodes) in &class_snapshot {
                let class_id = EId(*cid);
                for node in nodes {
                    // Constant folding
                    if let Some(cv) = self.eval_const_node(node) {
                        new_adds.push((class_id, ENode::Const(OrderedF32::from_f32(cv))));
                    }

                    match *node {
                        ENode::Add(a, b) => {
                            if self.is_zero(b) {
                                merges.push((class_id, a));
                            } else if self.is_zero(a) {
                                merges.push((class_id, b));
                            }
                            // Commutativity
                            new_adds.push((class_id, ENode::Add(b, a)));

                            // FMA grouping: (x * y) + b -> fma(x, y, b)
                            if let Some(ca_nodes) = class_map.get(&self.find(a).0) {
                                for sub in ca_nodes {
                                    if let ENode::Mul(x, y) = *sub {
                                        new_adds.push((class_id, ENode::Fma(x, y, b)));
                                    }
                                    // Associativity: (x + y) + b -> x + (y + b)
                                    if let ENode::Add(x, y) = *sub {
                                        let yb = self.add(ENode::Add(y, b));
                                        new_adds.push((class_id, ENode::Add(x, yb)));
                                    }
                                    // Trig Pythagorean: sin(x)*sin(x) + cos(x)*cos(x) -> 1
                                    if let ENode::Mul(s1, s2) = *sub
                                        && self.find(s1) == self.find(s2)
                                        && let Some(cs_nodes) = class_map.get(&self.find(s1).0)
                                        && let Some(sx) = cs_nodes.iter().find_map(|n| match *n {
                                            ENode::Sin(x) => Some(x),
                                            _ => None,
                                        })
                                        && let Some(cb_nodes) = class_map.get(&self.find(b).0)
                                    {
                                        for sub_b in cb_nodes {
                                            if let ENode::Mul(c1, c2) = *sub_b
                                                && self.find(c1) == self.find(c2)
                                                && let Some(cc_nodes) = class_map.get(&self.find(c1).0)
                                                && cc_nodes.iter().any(|n| matches!(*n, ENode::Cos(cx) if self.find(cx) == self.find(sx)))
                                            {
                                                new_adds.push((class_id, ENode::Const(OrderedF32::from_f32(1.0))));
                                            }
                                        }
                                    }
                                }
                            }
                            if let Some(cb_nodes) = class_map.get(&self.find(b).0) {
                                for sub in cb_nodes {
                                    if let ENode::Mul(x, y) = *sub {
                                        new_adds.push((class_id, ENode::Fma(x, y, a)));
                                    }
                                }
                            }
                        }
                        ENode::Sub(a, b) => {
                            if self.is_zero(b) {
                                merges.push((class_id, a));
                            }
                            if self.find(a) == self.find(b) {
                                new_adds.push((class_id, ENode::Const(OrderedF32::from_f32(0.0))));
                            }
                        }
                        ENode::Mul(a, b) => {
                            if self.is_zero(a) || self.is_zero(b) {
                                new_adds.push((class_id, ENode::Const(OrderedF32::from_f32(0.0))));
                            } else if self.is_one(b) {
                                merges.push((class_id, a));
                            } else if self.is_one(a) {
                                merges.push((class_id, b));
                            }
                            // Commutativity
                            new_adds.push((class_id, ENode::Mul(b, a)));
                            // Distributivity: a * (x + y) -> (a * x) + (a * y)
                            if let Some(cb_nodes) = class_map.get(&self.find(b).0) {
                                for sub in cb_nodes {
                                    if let ENode::Add(x, y) = *sub {
                                        let ax = self.add(ENode::Mul(a, x));
                                        let ay = self.add(ENode::Mul(a, y));
                                        new_adds.push((class_id, ENode::Add(ax, ay)));
                                    }
                                    // Associativity: a * (x * y) -> (a * x) * y
                                    if let ENode::Mul(x, y) = *sub {
                                        let ax = self.add(ENode::Mul(a, x));
                                        new_adds.push((class_id, ENode::Mul(ax, y)));
                                    }
                                }
                            }
                        }
                        ENode::Div(a, b) => {
                            if self.is_one(b) {
                                merges.push((class_id, a));
                            } else if self.is_zero(a) && !self.is_zero(b) {
                                new_adds.push((class_id, ENode::Const(OrderedF32::from_f32(0.0))));
                            }
                        }
                        ENode::Neg(a) => {
                            if let Some(ca_nodes) = class_map.get(&self.find(a).0) {
                                for sub in ca_nodes {
                                    if let ENode::Neg(x) = *sub {
                                        merges.push((class_id, x));
                                    }
                                }
                            }
                        }
                        ENode::Abs(a) => {
                            if let Some(ca_nodes) = class_map.get(&self.find(a).0) {
                                for sub in ca_nodes {
                                    if let ENode::Abs(x) = *sub {
                                        let abs_x = self.add(ENode::Abs(x));
                                        merges.push((class_id, abs_x));
                                    }
                                }
                            }
                        }
                        ENode::Mix(a, b, t) => {
                            if self.is_zero(t) {
                                merges.push((class_id, a));
                            } else if self.is_one(t) {
                                merges.push((class_id, b));
                            } else if self.find(a) == self.find(b) {
                                merges.push((class_id, a));
                            } else {
                                // mix(a, b, t) -> fma(b - a, t, a)
                                let diff = self.add(ENode::Sub(b, a));
                                new_adds.push((class_id, ENode::Fma(diff, t, a)));
                            }
                        }
                        ENode::Fma(a, b, c) => {
                            // Horner grouping: fma(a, x, fma(b, x, c)) or (a*x)*x + b*x + c
                            if self.is_zero(a) || self.is_zero(b) {
                                merges.push((class_id, c));
                            } else if self.is_zero(c) {
                                new_adds.push((class_id, ENode::Mul(a, b)));
                            }
                            // Fma(a*x, x, Fma(b, x, c)) -> Fma(x, Fma(a, x, b), c)
                            if let Some(cc_nodes) = class_map.get(&self.find(c).0) {
                                for sub_c in cc_nodes {
                                    if let ENode::Fma(fb, fx, fc) = *sub_c
                                        && self.find(fx) == self.find(b)
                                        && let Some(ca_nodes) = class_map.get(&self.find(a).0)
                                    {
                                        for sub_a in ca_nodes {
                                            if let ENode::Mul(fa, ax) = *sub_a
                                                && self.find(ax) == self.find(b)
                                            {
                                                let inner = self.add(ENode::Fma(fa, b, fb));
                                                new_adds.push((class_id, ENode::Fma(b, inner, fc)));
                                            }
                                        }
                                    }
                                }
                            }
                        }
                        _ => {}
                    }
                }
            }

            let mut changed = 0usize;
            for (target, node) in new_adds {
                if self.parents.len() >= node_limit {
                    break;
                }
                let added = self.add(node);
                if self.find(target) != self.find(added) {
                    self.union(target, added);
                    changed += 1;
                }
            }
            for (a, b) in merges {
                if self.find(a) != self.find(b) {
                    self.union(a, b);
                    changed += 1;
                }
            }
            self.rebuild();
            total_unions += changed;
            if changed == 0 {
                break;
            }
        }
        total_unions
    }

    /// Cost-based bottom-up extraction selecting the lowest-cost [`ENode`] per e-class.
    pub fn extract_best(&self) -> BTreeMap<u32, (u32, ENode)> {
        let mut best: BTreeMap<u32, (u32, ENode)> = BTreeMap::new();
        let mut changed = true;
        while changed {
            changed = false;
            for (&cid, cl) in &self.classes {
                if let Some(cv) = cl.const_val {
                    let cnode = ENode::Const(OrderedF32::from_f32(cv));
                    let cost = 1u32;
                    if best.get(&cid).is_none_or(|&(bc, _)| cost < bc) {
                        best.insert(cid, (cost, cnode));
                        changed = true;
                    }
                    continue;
                }
                for node in &cl.nodes {
                    let mut total_cost = node.op_cost();
                    let mut all_ready = true;
                    for child in node.children() {
                        let r = self.find(child).0;
                        if let Some(&(cc, _)) = best.get(&r) {
                            total_cost = total_cost.saturating_add(cc);
                        } else {
                            all_ready = false;
                            break;
                        }
                    }
                    if all_ready && best.get(&cid).is_none_or(|&(bc, _)| total_cost < bc) {
                        best.insert(cid, (total_cost, node.clone()));
                        changed = true;
                    }
                }
            }
        }
        best
    }
}

// ============================================================================
// Compact Scalar SSA IR (`WrangleIr`) + Compiler + Fuser + DSE
// ============================================================================

/// Scalar SSA instruction emitted by the E-Graph optimizer.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub enum IrInstr {
    Const(f32),
    LoadAttr { name: String, lane: u8 },
    LoadParam(String),
    LoadBuiltin(String),
    Add(usize, usize),
    Sub(usize, usize),
    Mul(usize, usize),
    Div(usize, usize),
    Neg(usize),
    Fma(usize, usize, usize),
    Sin(usize),
    Cos(usize),
    Sqrt(usize),
    Abs(usize),
    Min(usize, usize),
    Max(usize, usize),
    Clamp(usize, usize, usize),
    Mix(usize, usize, usize),
    CmpLt(usize, usize),
    Select(usize, usize, usize),
    Noise3(usize, usize, usize),
    Fbm3(usize, usize, usize),
    Curl3(usize, usize, usize, u8),
    XyzDist(usize, usize, usize),
    NearPoints(usize, usize, usize, usize),
    Spatial { op: SpatialOp, args: Vec<usize> },
}

/// Deferred geometry edit kinds (CPU only).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum GeoOpKind {
    /// `add_point(p)`; args `[x, y, z]`; yields a point handle.
    AddPoint,
    /// `add_prim(a, b, c, ..)` (closed polygon) / `add_line(a, b, ..)` (open polyline); args are
    /// point ids or handles; yields a prim handle.
    AddPrim { closed: bool },
    /// `set_point_attr("name", id, v)` / `set_prim_attr(..)`; args `[id, v0, .., vn]`.
    SetAttr { domain: AttrDomain, name: String },
    /// `remove_point(id)` (also removes prims that use it); args `[id]`.
    RemovePoint,
    /// `remove_prim(id)`; args `[id]`.
    RemovePrim,
}

/// One geometry op in program order. `guard` is the SSA predicate of the enclosing branches /
/// loop iterations (`None` = always). Handles are the constant `-(2 + op index)`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct IrGeoOp {
    pub kind: GeoOpKind,
    pub args: Vec<usize>,
    pub guard: Option<usize>,
}

/// Which attributes and topology a compiled wrangle touches (feeds the operator manifest).
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct WriterSet {
    /// Attributes written, element-wise stores (own domain) and `set_*_attr` targets.
    pub writes: BTreeSet<(AttrDomain, String)>,
    /// Attributes read on the own domain plus `point_attr` reads of other points.
    pub reads: BTreeSet<(AttrDomain, String)>,
    pub adds_points: bool,
    pub adds_prims: bool,
    pub removes_points: bool,
    pub removes_prims: bool,
    /// Spatial index, surface or field queries (non-local halo).
    pub spatial: bool,
}

impl WriterSet {
    pub fn changes_topology(&self) -> bool {
        self.adds_points || self.adds_prims || self.removes_points || self.removes_prims
    }
}

/// Output write into an attribute lane.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct AttrStore {
    pub attr_name: String,
    pub attr_type: AttrType,
    pub lane: u8,
    pub ssa_idx: usize,
}

/// Compact SSA program emitted after equality saturation & dead-store elimination.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct WrangleIr {
    pub domain: Option<AttrDomain>,
    pub instrs: Vec<IrInstr>,
    pub stores: Vec<AttrStore>,
    pub egraph_unions: usize,
    pub uses_spatial_query: bool,
    pub is_pure_elementwise: bool,
    /// Deferred geometry edits in program order (empty for element-wise wrangles).
    #[serde(default)]
    pub geo_ops: Vec<IrGeoOp>,
}

/// Compiled wrangle program ready for CPU, WGSL, or Reverse-Mode Autodiff execution.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct CompiledWrangle {
    pub source: String,
    pub domain: AttrDomain,
    pub ir: WrangleIr,
}

impl CompiledWrangle {
    /// Parses, lowers to SSA, saturates via [`EGraph`], runs dead-store elimination,
    /// and compiles `source` for `domain`.
    pub fn compile(source: &str, domain: AttrDomain) -> Result<Self, WrangleError> {
        let stmts = parse_wrangle(source)?;
        let ir = compile_stmts_to_ir(&[stmts], domain)?;
        Ok(Self {
            source: source.to_string(),
            domain,
            ir,
        })
    }

    /// Fuses multiple sequential wrangles on the same `domain` into a single e-graph-optimized
    /// [`WrangleIr`], forwarding `@attr` stores and eliminating dead intermediate stores.
    pub fn compile_fused(sources: &[&str], domain: AttrDomain) -> Result<Self, WrangleError> {
        let mut parsed = Vec::with_capacity(sources.len());
        for &src in sources {
            parsed.push(parse_wrangle(src)?);
        }
        let ir = compile_stmts_to_ir(&parsed, domain)?;
        Ok(Self {
            source: sources.join("\n// --- fused ---\n"),
            domain,
            ir,
        })
    }

    /// Backend 1: Fast chunked CPU evaluator over `PAGE_SIZE = 1024` [`AttrPage`] slices.
    pub fn execute(
        &self,
        geo: &mut GeoDetail,
        ctx: &WrangleEvalContext,
    ) -> Result<(), WrangleError> {
        self.execute_with(geo, ctx, &WrangleRuntime::default())
            .map(|_| ())
    }

    /// Attributes, topology and halo this program touches (feeds the operator manifest).
    pub fn writer_set(&self) -> WriterSet {
        let mut w = WriterSet {
            spatial: self.ir.uses_spatial_query,
            ..WriterSet::default()
        };
        for st in &self.ir.stores {
            w.writes.insert((self.domain, st.attr_name.clone()));
        }
        for i in &self.ir.instrs {
            match i {
                IrInstr::LoadAttr { name, .. } => {
                    w.reads.insert((self.domain, name.clone()));
                }
                IrInstr::Spatial {
                    op: SpatialOp::PointAttr { name, .. },
                    ..
                } => {
                    w.reads.insert((AttrDomain::Point, name.clone()));
                }
                IrInstr::Spatial { .. } | IrInstr::XyzDist(..) | IrInstr::NearPoints(..) => {
                    w.reads.insert((AttrDomain::Point, "P".into()));
                }
                _ => {}
            }
        }
        for op in &self.ir.geo_ops {
            match &op.kind {
                GeoOpKind::AddPoint => {
                    w.adds_points = true;
                    w.writes.insert((AttrDomain::Point, "P".into()));
                }
                GeoOpKind::AddPrim { .. } => {
                    w.adds_prims = true;
                    for (d, n) in [
                        (AttrDomain::Vertex, "point_ref"),
                        (AttrDomain::Vertex, "N"),
                        (AttrDomain::Primitive, "material_id"),
                        (AttrDomain::Primitive, "smooth"),
                    ] {
                        w.writes.insert((d, n.into()));
                    }
                }
                GeoOpKind::SetAttr { domain, name } => {
                    w.writes.insert((*domain, name.clone()));
                }
                GeoOpKind::RemovePoint => w.removes_points = true,
                GeoOpKind::RemovePrim => w.removes_prims = true,
            }
        }
        w
    }

    /// [`Self::execute`] with host runtime inputs (budgets, named fields). Applies the
    /// program's deferred geometry ops after the element-wise stores and reports them.
    ///
    /// Geometry ops run serially in element order, then op order, so new element ids,
    /// conflicting writes (last wins) and removals are independent of chunking.
    pub fn execute_with(
        &self,
        geo: &mut GeoDetail,
        ctx: &WrangleEvalContext,
        rt: &WrangleRuntime,
    ) -> Result<WrangleReport, WrangleError> {
        let len = geo.domain_len(self.domain);
        let mut report = WrangleReport::default();
        if len == 0 || (self.ir.stores.is_empty() && self.ir.geo_ops.is_empty()) {
            return Ok(report);
        }

        // Ensure target attribute columns exist before chunk evaluation
        let mut attr_types: BTreeMap<String, AttrType> = BTreeMap::new();
        for store in &self.ir.stores {
            let entry = attr_types
                .entry(store.attr_name.clone())
                .or_insert(store.attr_type);
            if store.lane >= 3 {
                *entry = AttrType::Vec4;
            } else if store.lane >= 2 && *entry == AttrType::F32 {
                *entry = AttrType::Vec3;
            } else if store.lane >= 1 && *entry == AttrType::F32 {
                *entry = AttrType::Vec2;
            }
        }
        for (name, ty) in &attr_types {
            let rule = match name.as_str() {
                "N" | "tangent" => AttrInterpRule::RecomputeNormal,
                "fracture_piece_id" | "material_id" => AttrInterpRule::CopyParent,
                _ => AttrInterpRule::Lerp,
            };
            geo.ensure_attr(self.domain, name, *ty, rule);
        }

        // Snapshot read-only inputs for spatial queries / pure chunking
        let snapshot = geo.clone();
        let num_instrs = self.ir.instrs.len();
        let mut chunk_regs = vec![vec![0.0f32; PAGE_SIZE]; num_instrs];
        let grid: std::cell::OnceCell<PointGrid> = std::cell::OnceCell::new();
        let surf: std::cell::OnceCell<SurfaceIndex> = std::cell::OnceCell::new();
        let mut cmds: Vec<GeoCmd> = Vec::new();
        let mut next_pt = snapshot.point_count as u64;
        let mut next_prim = snapshot.prim_count as u64;
        let (mut n_add_pts, mut n_add_prims, mut n_rm, mut n_writes) =
            (0usize, 0usize, 0usize, 0usize);
        let mut handles: Vec<Option<u32>> = vec![None; self.ir.geo_ops.len()];

        let mut start = 0usize;
        while start < len {
            let end = (start + PAGE_SIZE).min(len);
            let count = end - start;
            let mut qcache: BTreeMap<(u8, u8, Vec<usize>), Vec<f32>> = BTreeMap::new();

            for (r_idx, instr) in self.ir.instrs.iter().enumerate() {
                match instr {
                    IrInstr::Const(c) => {
                        chunk_regs[r_idx][..count].fill(*c);
                    }
                    IrInstr::LoadParam(p) => {
                        let v = ctx.params.get(p).copied().unwrap_or(0.0);
                        chunk_regs[r_idx][..count].fill(v);
                    }
                    IrInstr::LoadBuiltin(b) => match b.as_str() {
                        "Time" => chunk_regs[r_idx][..count].fill(ctx.time),
                        "numpt" => chunk_regs[r_idx][..count].fill(len as f32),
                        "ptnum" => {
                            for (k, slot) in chunk_regs[r_idx].iter_mut().enumerate().take(count) {
                                *slot = (start + k) as f32;
                            }
                        }
                        _ => chunk_regs[r_idx][..count].fill(0.0),
                    },
                    IrInstr::LoadAttr { name, lane } => {
                        load_attr_chunk(
                            &snapshot,
                            self.domain,
                            name,
                            *lane,
                            start,
                            count,
                            &mut chunk_regs[r_idx],
                        );
                    }
                    IrInstr::Add(a, b) => {
                        let (a, b) = (*a, *b);
                        let (left, right) = chunk_regs.split_at_mut(r_idx);
                        for (k, d) in right[0].iter_mut().enumerate().take(count) {
                            *d = left[a][k] + left[b][k];
                        }
                    }
                    IrInstr::Sub(a, b) => {
                        let (a, b) = (*a, *b);
                        let (left, right) = chunk_regs.split_at_mut(r_idx);
                        for (k, d) in right[0].iter_mut().enumerate().take(count) {
                            *d = left[a][k] - left[b][k];
                        }
                    }
                    IrInstr::Mul(a, b) => {
                        let (a, b) = (*a, *b);
                        let (left, right) = chunk_regs.split_at_mut(r_idx);
                        for (k, d) in right[0].iter_mut().enumerate().take(count) {
                            *d = left[a][k] * left[b][k];
                        }
                    }
                    IrInstr::Div(a, b) => {
                        let (a, b) = (*a, *b);
                        let (left, right) = chunk_regs.split_at_mut(r_idx);
                        for (k, d) in right[0].iter_mut().enumerate().take(count) {
                            let den = left[b][k];
                            *d = if den.abs() > 1e-12 {
                                left[a][k] / den
                            } else {
                                0.0
                            };
                        }
                    }
                    IrInstr::Neg(a) => {
                        let a = *a;
                        let (left, right) = chunk_regs.split_at_mut(r_idx);
                        for (k, d) in right[0].iter_mut().enumerate().take(count) {
                            *d = -left[a][k];
                        }
                    }
                    IrInstr::Fma(a, b, c) => {
                        let (a, b, c) = (*a, *b, *c);
                        let (left, right) = chunk_regs.split_at_mut(r_idx);
                        for (k, d) in right[0].iter_mut().enumerate().take(count) {
                            *d = left[a][k].mul_add(left[b][k], left[c][k]);
                        }
                    }
                    IrInstr::Sin(a) => {
                        let a = *a;
                        let (left, right) = chunk_regs.split_at_mut(r_idx);
                        for (k, d) in right[0].iter_mut().enumerate().take(count) {
                            *d = left[a][k].sin();
                        }
                    }
                    IrInstr::Cos(a) => {
                        let a = *a;
                        let (left, right) = chunk_regs.split_at_mut(r_idx);
                        for (k, d) in right[0].iter_mut().enumerate().take(count) {
                            *d = left[a][k].cos();
                        }
                    }
                    IrInstr::Sqrt(a) => {
                        let a = *a;
                        let (left, right) = chunk_regs.split_at_mut(r_idx);
                        for (k, d) in right[0].iter_mut().enumerate().take(count) {
                            *d = left[a][k].max(0.0).sqrt();
                        }
                    }
                    IrInstr::Abs(a) => {
                        let a = *a;
                        let (left, right) = chunk_regs.split_at_mut(r_idx);
                        for (k, d) in right[0].iter_mut().enumerate().take(count) {
                            *d = left[a][k].abs();
                        }
                    }
                    IrInstr::Min(a, b) => {
                        let (a, b) = (*a, *b);
                        let (left, right) = chunk_regs.split_at_mut(r_idx);
                        for (k, d) in right[0].iter_mut().enumerate().take(count) {
                            *d = left[a][k].min(left[b][k]);
                        }
                    }
                    IrInstr::Max(a, b) => {
                        let (a, b) = (*a, *b);
                        let (left, right) = chunk_regs.split_at_mut(r_idx);
                        for (k, d) in right[0].iter_mut().enumerate().take(count) {
                            *d = left[a][k].max(left[b][k]);
                        }
                    }
                    IrInstr::Clamp(x, lo, hi) => {
                        let (x, lo, hi) = (*x, *lo, *hi);
                        let (left, right) = chunk_regs.split_at_mut(r_idx);
                        for (k, d) in right[0].iter_mut().enumerate().take(count) {
                            *d = left[x][k].clamp(left[lo][k], left[hi][k]);
                        }
                    }
                    IrInstr::Mix(a, b, t) => {
                        let (a, b, t) = (*a, *b, *t);
                        let (left, right) = chunk_regs.split_at_mut(r_idx);
                        for (k, d) in right[0].iter_mut().enumerate().take(count) {
                            let va = left[a][k];
                            let vb = left[b][k];
                            *d = va + (vb - va) * left[t][k];
                        }
                    }
                    IrInstr::CmpLt(a, b) => {
                        let (a, b) = (*a, *b);
                        let (left, right) = chunk_regs.split_at_mut(r_idx);
                        for (k, d) in right[0].iter_mut().enumerate().take(count) {
                            *d = if left[a][k] < left[b][k] { 1.0 } else { 0.0 };
                        }
                    }
                    IrInstr::Select(cond, t_br, f_br) => {
                        let (cond, t_br, f_br) = (*cond, *t_br, *f_br);
                        let (left, right) = chunk_regs.split_at_mut(r_idx);
                        for (k, d) in right[0].iter_mut().enumerate().take(count) {
                            *d = if left[cond][k] != 0.0 {
                                left[t_br][k]
                            } else {
                                left[f_br][k]
                            };
                        }
                    }
                    IrInstr::Noise3(x, y, z) => {
                        let (x, y, z) = (*x, *y, *z);
                        let (left, right) = chunk_regs.split_at_mut(r_idx);
                        for (k, d) in right[0].iter_mut().enumerate().take(count) {
                            let p = Vec3::new(left[x][k], left[y][k], left[z][k]);
                            *d = eval_noise3(p);
                        }
                    }
                    IrInstr::Fbm3(x, y, z) => {
                        let (x, y, z) = (*x, *y, *z);
                        let (left, right) = chunk_regs.split_at_mut(r_idx);
                        for (k, d) in right[0].iter_mut().enumerate().take(count) {
                            let p = Vec3::new(left[x][k], left[y][k], left[z][k]);
                            *d = eval_fbm3(p, 4);
                        }
                    }
                    IrInstr::Curl3(x, y, z, lane) => {
                        let (x, y, z, lane) = (*x, *y, *z, *lane);
                        let (left, right) = chunk_regs.split_at_mut(r_idx);
                        for (k, d) in right[0].iter_mut().enumerate().take(count) {
                            let p = Vec3::new(left[x][k], left[y][k], left[z][k]);
                            let c = crate::sparse_sdf::curl_noise_3d(p);
                            *d = c[lane as usize];
                        }
                    }
                    IrInstr::XyzDist(x, y, z) => {
                        let (x, y, z) = (*x, *y, *z);
                        let (left, right) = chunk_regs.split_at_mut(r_idx);
                        for (k, d) in right[0].iter_mut().enumerate().take(count) {
                            let p = Vec3::new(left[x][k], left[y][k], left[z][k]);
                            *d = eval_xyzdist(&snapshot, p);
                        }
                    }
                    IrInstr::NearPoints(x, y, z, rad) => {
                        let (x, y, z, rad) = (*x, *y, *z, *rad);
                        let (left, right) = chunk_regs.split_at_mut(r_idx);
                        for (k, d) in right[0].iter_mut().enumerate().take(count) {
                            let p = Vec3::new(left[x][k], left[y][k], left[z][k]);
                            let r = left[rad][k].max(0.0);
                            *d = eval_nearpoints_count(&snapshot, p, r) as f32;
                        }
                    }
                    IrInstr::Spatial { op, args } => {
                        let (left, right) = chunk_regs.split_at_mut(r_idx);
                        if let Some((kind, param)) = op.cache_key() {
                            let key = (kind, param, args.clone());
                            if !qcache.contains_key(&key) {
                                let width = match op {
                                    SpatialOp::Surface { .. } => 8,
                                    _ => param as usize + 1,
                                };
                                let mut rows = vec![0.0f32; count * width];
                                for k in 0..count {
                                    let a: Vec<f32> = args.iter().map(|&i| left[i][k]).collect();
                                    let row = spatial_query_row(&snapshot, op, &a, &grid, &surf);
                                    rows[k * width..(k + 1) * width].copy_from_slice(&row);
                                }
                                qcache.insert(key.clone(), rows);
                            }
                            let rows = &qcache[&key];
                            let width = rows.len() / count.max(1);
                            let lane = match op {
                                SpatialOp::NearIds { slot, .. }
                                | SpatialOp::KnnIds { slot, .. } => *slot,
                                SpatialOp::Surface { lane } => *lane,
                                _ => 0,
                            } as usize;
                            for (k, d) in right[0].iter_mut().enumerate().take(count) {
                                *d = rows[k * width + lane];
                            }
                        } else {
                            for k in 0..count {
                                let a: Vec<f32> = args.iter().map(|&i| left[i][k]).collect();
                                right[0][k] = spatial_scalar(
                                    &snapshot,
                                    rt,
                                    op,
                                    &a,
                                    Some(&grid),
                                    Some(&surf),
                                )?;
                            }
                        }
                    }
                }
            }

            // Deferred geometry ops, element order then op order.
            for k in 0..count {
                handles.fill(None);
                for (oi, op) in self.ir.geo_ops.iter().enumerate() {
                    if let Some(g) = op.guard
                        && chunk_regs[g][k] == 0.0
                    {
                        continue;
                    }
                    let arg = |ai: usize| chunk_regs[op.args[ai]][k];
                    match &op.kind {
                        GeoOpKind::AddPoint => {
                            n_add_pts += 1;
                            if n_add_pts > rt.budget.max_new_points {
                                return Err(WrangleError::Budget {
                                    what: "new points".into(),
                                    limit: rt.budget.max_new_points,
                                });
                            }
                            handles[oi] = Some(next_pt as u32);
                            next_pt += 1;
                            cmds.push(GeoCmd::AddPoint {
                                pos: Vec3::new(arg(0), arg(1), arg(2)),
                            });
                        }
                        GeoOpKind::AddPrim { closed } => {
                            if op.args.len() > rt.budget.max_prim_verts {
                                return Err(WrangleError::Budget {
                                    what: "vertices per primitive".into(),
                                    limit: rt.budget.max_prim_verts,
                                });
                            }
                            let mut pts = Vec::with_capacity(op.args.len());
                            for ai in 0..op.args.len() {
                                match resolve_elem(
                                    arg(ai),
                                    true,
                                    &self.ir.geo_ops,
                                    &handles,
                                    next_pt,
                                )? {
                                    Some(p) => pts.push(p),
                                    None => break,
                                }
                            }
                            if pts.len() != op.args.len() {
                                report.skipped_invalid += 1;
                                continue;
                            }
                            n_add_prims += 1;
                            if n_add_prims > rt.budget.max_new_prims {
                                return Err(WrangleError::Budget {
                                    what: "new primitives".into(),
                                    limit: rt.budget.max_new_prims,
                                });
                            }
                            handles[oi] = Some(next_prim as u32);
                            next_prim += 1;
                            cmds.push(GeoCmd::AddPrim {
                                points: pts,
                                closed: *closed,
                            });
                        }
                        GeoOpKind::SetAttr { domain, name } => {
                            let is_pt = *domain == AttrDomain::Point;
                            let limit = if is_pt { next_pt } else { next_prim };
                            let Some(elem) =
                                resolve_elem(arg(0), is_pt, &self.ir.geo_ops, &handles, limit)?
                            else {
                                report.skipped_invalid += 1;
                                continue;
                            };
                            n_writes += 1;
                            if n_writes > rt.budget.max_attr_writes {
                                return Err(WrangleError::Budget {
                                    what: "attribute writes".into(),
                                    limit: rt.budget.max_attr_writes,
                                });
                            }
                            cmds.push(GeoCmd::SetAttr {
                                domain: *domain,
                                name: name.clone(),
                                elem,
                                values: (1..op.args.len()).map(arg).collect(),
                            });
                        }
                        GeoOpKind::RemovePoint | GeoOpKind::RemovePrim => {
                            let is_pt = op.kind == GeoOpKind::RemovePoint;
                            let limit = if is_pt { next_pt } else { next_prim };
                            let Some(elem) =
                                resolve_elem(arg(0), is_pt, &self.ir.geo_ops, &handles, limit)?
                            else {
                                report.skipped_invalid += 1;
                                continue;
                            };
                            n_rm += 1;
                            if n_rm > rt.budget.max_removals {
                                return Err(WrangleError::Budget {
                                    what: "removals".into(),
                                    limit: rt.budget.max_removals,
                                });
                            }
                            cmds.push(if is_pt {
                                GeoCmd::RemovePoint(elem)
                            } else {
                                GeoCmd::RemovePrim(elem)
                            });
                        }
                    }
                }
            }

            // Write back stored attribute lanes
            for store in &self.ir.stores {
                store_attr_chunk(
                    geo,
                    self.domain,
                    &store.attr_name,
                    store.lane,
                    start,
                    count,
                    &chunk_regs[store.ssa_idx],
                );
            }

            start = end;
        }
        if !self.ir.geo_ops.is_empty() {
            apply_geo_cmds(geo, &cmds, &mut report);
        }
        Ok(report)
    }

    /// Backend 2: Emits a `naga`-verified WGSL compute shader executing this [`WrangleIr`].
    pub fn to_wgsl(&self) -> String {
        let mut s = String::from(
            "// SPDX-License-Identifier: MPL-2.0\n\
             // Foreplay Polyamour WrangleVM E-Graph-Compiled Compute Shader\n\n\
             struct WrangleUniforms {\n\
             \tcount: u32,\n\
             \ttime: f32,\n\
             \tseed: i32,\n\
             \t_pad: u32,\n\
             \tparams: array<vec4<f32>, 4>,\n\
             };\n\n\
             @group(0) @binding(0) var<uniform> u_wrangle: WrangleUniforms;\n\
             @group(0) @binding(1) var<storage, read_write> buf_p: array<vec4<f32>>;\n\
             @group(0) @binding(2) var<storage, read_write> buf_n: array<vec4<f32>>;\n\
             @group(0) @binding(3) var<storage, read_write> buf_v: array<vec4<f32>>;\n\
             @group(0) @binding(4) var<storage, read_write> buf_orient: array<vec4<f32>>;\n\
             @group(0) @binding(5) var<storage, read_write> buf_scalars: array<vec4<f32>>;\n\
             @group(0) @binding(6) var<storage, read_write> buf_extra: array<vec4<f32>>;\n\n\
             fn hash3(p: vec3<i32>) -> f32 {\n\
             \tvar h = u32(p.x) * 374761393u ^ u32(p.y) * 668265263u ^ u32(p.z) * 2147483647u;\n\
             \th = (h ^ (h >> 13u)) * 1274126177u;\n\
             \th = h ^ (h >> 16u);\n\
             \treturn f32(h & 0x00FFFFFFu) / 16777215.0;\n\
             }\n\n\
             fn noise3(p: vec3<f32>) -> f32 {\n\
             \tlet i = floor(p);\n\
             \tlet f = p - i;\n\
             \tlet u = f * f * (vec3<f32>(3.0) - 2.0 * f);\n\
             \tlet ix = i32(i.x); let iy = i32(i.y); let iz = i32(i.z);\n\
             \tlet n00 = mix(hash3(vec3<i32>(ix, iy, iz)), hash3(vec3<i32>(ix + 1, iy, iz)), u.x);\n\
             \tlet n10 = mix(hash3(vec3<i32>(ix, iy + 1, iz)), hash3(vec3<i32>(ix + 1, iy + 1, iz)), u.x);\n\
             \tlet n01 = mix(hash3(vec3<i32>(ix, iy, iz + 1)), hash3(vec3<i32>(ix + 1, iy, iz + 1)), u.x);\n\
             \tlet n11 = mix(hash3(vec3<i32>(ix, iy + 1, iz + 1)), hash3(vec3<i32>(ix + 1, iy + 1, iz + 1)), u.x);\n\
             \tlet ny0 = mix(n00, n10, u.y);\n\
             \tlet ny1 = mix(n01, n11, u.y);\n\
             \treturn mix(ny0, ny1, u.z) * 2.0 - 1.0;\n\
             }\n\n\
             fn fbm3(p_in: vec3<f32>) -> f32 {\n\
             \tvar p = p_in;\n\
             \tvar sum: f32 = 0.0;\n\
             \tvar amp: f32 = 0.5;\n\
             \tfor (var i: i32 = 0; i < 4; i = i + 1) {\n\
             \t\tsum = sum + amp * noise3(p);\n\
             \t\tp = p * 2.03;\n\
             \t\tamp = amp * 0.5;\n\
             \t}\n\
             \treturn sum;\n\
             }\n\n\
             fn curl3(p: vec3<f32>) -> vec3<f32> {\n\
             \tlet e: f32 = 0.01;\n\
             \tlet off_y = vec3<f32>(31.7, 17.3, 47.9);\n\
             \tlet off_z = vec3<f32>(73.1, 59.3, 13.7);\n\
             \tlet dy_z = (noise3(p + vec3<f32>(0.0, e, 0.0) + off_z) - noise3(p - vec3<f32>(0.0, e, 0.0) + off_z)) / (2.0 * e);\n\
             \tlet dz_y = (noise3(p + vec3<f32>(0.0, 0.0, e) + off_y) - noise3(p - vec3<f32>(0.0, 0.0, e) + off_y)) / (2.0 * e);\n\
             \tlet dz_x = (noise3(p + vec3<f32>(0.0, 0.0, e)) - noise3(p - vec3<f32>(0.0, 0.0, e))) / (2.0 * e);\n\
             \tlet dx_z = (noise3(p + vec3<f32>(e, 0.0, 0.0) + off_z) - noise3(p - vec3<f32>(e, 0.0, 0.0) + off_z)) / (2.0 * e);\n\
             \tlet dx_y = (noise3(p + vec3<f32>(e, 0.0, 0.0) + off_y) - noise3(p - vec3<f32>(e, 0.0, 0.0) + off_y)) / (2.0 * e);\n\
             \tlet dy_x = (noise3(p + vec3<f32>(0.0, e, 0.0)) - noise3(p - vec3<f32>(0.0, e, 0.0))) / (2.0 * e);\n\
             \treturn vec3<f32>(dy_z - dz_y, dz_x - dx_z, dx_y - dy_x);\n\
             }\n\n\
             @compute @workgroup_size(64, 1, 1)\n\
             fn cs_wrangle(@builtin(global_invocation_id) gid: vec3<u32>) {\n\
             \tlet idx = gid.x;\n\
             \tif (idx >= u_wrangle.count) { return; }\n",
        );

        let mut param_map: BTreeMap<String, usize> = BTreeMap::new();
        for (i, instr) in self.ir.instrs.iter().enumerate() {
            let expr = match instr {
                // `{:?}` is the shortest text that parses back to the same `f32`.
                IrInstr::Const(v) => format!("{:?}", if v.is_finite() { *v } else { 0.0 }),
                IrInstr::LoadBuiltin(b) => match b.as_str() {
                    "Time" => "u_wrangle.time".to_string(),
                    "ptnum" => "f32(idx)".to_string(),
                    "numpt" => "f32(u_wrangle.count)".to_string(),
                    _ => "0.0".to_string(),
                },
                IrInstr::LoadParam(name) => {
                    let next = param_map.len();
                    let slot = *param_map.entry(name.clone()).or_insert(next);
                    let vec_i = (slot / 4).min(3);
                    let lane_c = ["x", "y", "z", "w"][slot % 4];
                    format!("u_wrangle.params[{vec_i}].{lane_c}")
                }
                IrInstr::LoadAttr { name, lane } => wgsl_load_attr(name, *lane),
                IrInstr::Add(a, b) => format!("(r_{a} + r_{b})"),
                IrInstr::Sub(a, b) => format!("(r_{a} - r_{b})"),
                IrInstr::Mul(a, b) => format!("(r_{a} * r_{b})"),
                IrInstr::Div(a, b) => format!("(r_{a} / select(r_{b}, 1.0, abs(r_{b}) < 1e-12))"),
                IrInstr::Neg(a) => format!("(-r_{a})"),
                IrInstr::Fma(a, b, c) => format!("fma(r_{a}, r_{b}, r_{c})"),
                IrInstr::Sin(a) => format!("sin(r_{a})"),
                IrInstr::Cos(a) => format!("cos(r_{a})"),
                IrInstr::Sqrt(a) => format!("sqrt(max(r_{a}, 0.0))"),
                IrInstr::Abs(a) => format!("abs(r_{a})"),
                IrInstr::Min(a, b) => format!("min(r_{a}, r_{b})"),
                IrInstr::Max(a, b) => format!("max(r_{a}, r_{b})"),
                IrInstr::Clamp(x, lo, hi) => format!("clamp(r_{x}, r_{lo}, r_{hi})"),
                IrInstr::Mix(a, b, t) => format!("mix(r_{a}, r_{b}, r_{t})"),
                IrInstr::CmpLt(a, b) => format!("select(0.0, 1.0, r_{a} < r_{b})"),
                IrInstr::Select(c, t, f) => format!("select(r_{f}, r_{t}, r_{c} != 0.0)"),
                IrInstr::Noise3(x, y, z) => format!("noise3(vec3<f32>(r_{x}, r_{y}, r_{z}))"),
                IrInstr::Fbm3(x, y, z) => format!("fbm3(vec3<f32>(r_{x}, r_{y}, r_{z}))"),
                IrInstr::Curl3(x, y, z, lane) => {
                    let lc = ["x", "y", "z"][(*lane as usize).min(2)];
                    format!("curl3(vec3<f32>(r_{x}, r_{y}, r_{z})).{lc}")
                }
                // CPU-only queries: programs using them are never marked pure/fusible.
                IrInstr::XyzDist(_, _, _)
                | IrInstr::NearPoints(_, _, _, _)
                | IrInstr::Spatial { .. } => "0.0".to_string(),
            };
            s.push_str(&format!("\tlet r_{i}: f32 = {expr};\n"));
        }

        for store in &self.ir.stores {
            let lhs = wgsl_store_attr(&store.attr_name, store.lane);
            s.push_str(&format!("\t{lhs} = r_{};\n", store.ssa_idx));
        }
        s.push_str("}\n");
        s
    }

    /// Backend 3: Reverse-mode Autodiff ("Differentiable VEX") returning `(value, gradients)`
    /// for `target_attr[target_lane]` at `element_idx` with respect to `param_names`.
    #[allow(clippy::too_many_arguments)]
    pub fn eval_with_gradients(
        &self,
        geo: &GeoDetail,
        param_names: &[&str],
        param_values: &[f32],
        target_attr: &str,
        target_lane: u8,
        element_idx: usize,
        time: f32,
    ) -> Result<(f32, Vec<f32>), WrangleError> {
        if param_names.len() != param_values.len() {
            return Err(WrangleError::Arity(
                "eval_with_gradients".into(),
                "param_names and param_values lengths differ".into(),
            ));
        }

        let mut param_map = BTreeMap::new();
        for (&name, &val) in param_names.iter().zip(param_values.iter()) {
            param_map.insert(name.to_string(), val);
        }

        let n = self.ir.instrs.len();
        let mut primal = vec![0.0f32; n];
        let len = geo.domain_len(self.domain).max(1);

        // Forward pass recording primal values on Wengert tape
        for (i, instr) in self.ir.instrs.iter().enumerate() {
            primal[i] = match instr {
                IrInstr::Const(c) => *c,
                IrInstr::LoadParam(p) => param_map.get(p).copied().unwrap_or(0.0),
                IrInstr::LoadBuiltin(b) => match b.as_str() {
                    "Time" => time,
                    "ptnum" => element_idx as f32,
                    "numpt" => len as f32,
                    _ => 0.0,
                },
                IrInstr::LoadAttr { name, lane } => {
                    read_attr_scalar(geo, self.domain, name, *lane, element_idx)
                }
                IrInstr::Add(a, b) => primal[*a] + primal[*b],
                IrInstr::Sub(a, b) => primal[*a] - primal[*b],
                IrInstr::Mul(a, b) => primal[*a] * primal[*b],
                IrInstr::Div(a, b) => {
                    if primal[*b].abs() > 1e-12 {
                        primal[*a] / primal[*b]
                    } else {
                        0.0
                    }
                }
                IrInstr::Neg(a) => -primal[*a],
                IrInstr::Fma(a, b, c) => primal[*a].mul_add(primal[*b], primal[*c]),
                IrInstr::Sin(a) => primal[*a].sin(),
                IrInstr::Cos(a) => primal[*a].cos(),
                IrInstr::Sqrt(a) => primal[*a].max(0.0).sqrt(),
                IrInstr::Abs(a) => primal[*a].abs(),
                IrInstr::Min(a, b) => primal[*a].min(primal[*b]),
                IrInstr::Max(a, b) => primal[*a].max(primal[*b]),
                IrInstr::Clamp(x, lo, hi) => primal[*x].clamp(primal[*lo], primal[*hi]),
                IrInstr::Mix(a, b, t) => primal[*a] + (primal[*b] - primal[*a]) * primal[*t],
                IrInstr::CmpLt(a, b) => {
                    if primal[*a] < primal[*b] {
                        1.0
                    } else {
                        0.0
                    }
                }
                IrInstr::Select(c, t, f) => {
                    if primal[*c] != 0.0 {
                        primal[*t]
                    } else {
                        primal[*f]
                    }
                }
                IrInstr::Noise3(x, y, z) => {
                    eval_noise3(Vec3::new(primal[*x], primal[*y], primal[*z]))
                }
                IrInstr::Fbm3(x, y, z) => {
                    eval_fbm3(Vec3::new(primal[*x], primal[*y], primal[*z]), 4)
                }
                IrInstr::Curl3(x, y, z, lane) => {
                    crate::sparse_sdf::curl_noise_3d(Vec3::new(primal[*x], primal[*y], primal[*z]))
                        [*lane as usize]
                }
                IrInstr::XyzDist(x, y, z) => {
                    eval_xyzdist(geo, Vec3::new(primal[*x], primal[*y], primal[*z]))
                }
                IrInstr::NearPoints(x, y, z, r) => eval_nearpoints_count(
                    geo,
                    Vec3::new(primal[*x], primal[*y], primal[*z]),
                    primal[*r],
                ) as f32,
                // Queries are piecewise constant in their inputs: value only, zero gradient.
                IrInstr::Spatial { op, args } => {
                    let a: Vec<f32> = args.iter().map(|&i| primal[i]).collect();
                    spatial_scalar(geo, &WrangleRuntime::default(), op, &a, None, None)?
                }
            };
        }

        let target_store = self
            .ir
            .stores
            .iter()
            .rfind(|st| st.attr_name == target_attr && st.lane == target_lane)
            .ok_or_else(|| WrangleError::UnknownSymbol(format!("{target_attr}[{target_lane}]")))?;

        let out_val = primal[target_store.ssa_idx];
        let mut adj = vec![0.0f32; n];
        adj[target_store.ssa_idx] = 1.0;

        // Reverse pass (VJP / backpropagation along the SSA tape)
        for (i, instr) in self.ir.instrs.iter().enumerate().rev() {
            let g = adj[i];
            if g == 0.0 {
                continue;
            }
            match *instr {
                IrInstr::Add(a, b) => {
                    adj[a] += g;
                    adj[b] += g;
                }
                IrInstr::Sub(a, b) => {
                    adj[a] += g;
                    adj[b] -= g;
                }
                IrInstr::Mul(a, b) => {
                    adj[a] += g * primal[b];
                    adj[b] += g * primal[a];
                }
                IrInstr::Div(a, b) => {
                    let denom = primal[b];
                    if denom.abs() > 1e-12 {
                        adj[a] += g / denom;
                        adj[b] -= g * primal[a] / (denom * denom);
                    }
                }
                IrInstr::Neg(a) => {
                    adj[a] -= g;
                }
                IrInstr::Fma(a, b, c) => {
                    adj[a] += g * primal[b];
                    adj[b] += g * primal[a];
                    adj[c] += g;
                }
                IrInstr::Sin(a) => {
                    adj[a] += g * primal[a].cos();
                }
                IrInstr::Cos(a) => {
                    adj[a] -= g * primal[a].sin();
                }
                IrInstr::Sqrt(a) => {
                    let x = primal[a];
                    if x > 1e-12 {
                        adj[a] += g * 0.5 / x.sqrt();
                    }
                }
                IrInstr::Abs(a) => {
                    let s = if primal[a] > 0.0 {
                        1.0
                    } else if primal[a] < 0.0 {
                        -1.0
                    } else {
                        0.0
                    };
                    adj[a] += g * s;
                }
                IrInstr::Min(a, b) => {
                    if primal[a] <= primal[b] {
                        adj[a] += g;
                    } else {
                        adj[b] += g;
                    }
                }
                IrInstr::Max(a, b) => {
                    if primal[a] >= primal[b] {
                        adj[a] += g;
                    } else {
                        adj[b] += g;
                    }
                }
                IrInstr::Clamp(x, lo, hi) => {
                    if primal[x] >= primal[lo] && primal[x] <= primal[hi] {
                        adj[x] += g;
                    } else if primal[x] < primal[lo] {
                        adj[lo] += g;
                    } else {
                        adj[hi] += g;
                    }
                }
                IrInstr::Mix(a, b, t) => {
                    let vt = primal[t];
                    adj[a] += g * (1.0 - vt);
                    adj[b] += g * vt;
                    adj[t] += g * (primal[b] - primal[a]);
                }
                IrInstr::Select(c, t, f) => {
                    if primal[c] != 0.0 {
                        adj[t] += g;
                    } else {
                        adj[f] += g;
                    }
                }
                _ => {}
            }
        }

        let mut grads = vec![0.0f32; param_names.len()];
        for (i, instr) in self.ir.instrs.iter().enumerate() {
            if let IrInstr::LoadParam(pname) = instr {
                for (pi, &target_name) in param_names.iter().enumerate() {
                    if pname == target_name {
                        grads[pi] += adj[i];
                    }
                }
            }
        }

        Ok((out_val, grads))
    }
}

fn wgsl_load_attr(name: &str, lane: u8) -> String {
    let lc = ["x", "y", "z", "w"][(lane as usize).min(3)];
    match name {
        "P" => format!("buf_p[idx].{lc}"),
        "N" => format!("buf_n[idx].{lc}"),
        "v" => format!("buf_v[idx].{lc}"),
        "orient" => format!("buf_orient[idx].{lc}"),
        "pscale" => "buf_scalars[idx].x".to_string(),
        "moisture" => "buf_scalars[idx].y".to_string(),
        "scree" => "buf_scalars[idx].z".to_string(),
        "mineral" => "buf_scalars[idx].w".to_string(),
        _ => format!("buf_extra[idx].{lc}"),
    }
}

fn wgsl_store_attr(name: &str, lane: u8) -> String {
    wgsl_load_attr(name, lane)
}

// ============================================================================
// AST -> E-Graph Lowering, Value Forwarding, DSE & Extraction
// ============================================================================

#[derive(Clone, Debug)]
struct LowerVal {
    ty: ValType,
    lanes: Vec<EId>,
}

struct Lowerer {
    eg: EGraph,
    vars: BTreeMap<String, LowerVal>,
    attr_env: BTreeMap<String, LowerVal>,
    written_attrs: BTreeMap<(String, u8), (AttrType, EId)>,
    uses_spatial: bool,
    has_loops_or_branches: bool,
    /// Predicate of the enclosing branches / predicated loop iterations.
    pred: Option<EId>,
    geo_ops: Vec<(GeoOpKind, Vec<EId>, Option<EId>)>,
}

impl Lowerer {
    fn new() -> Self {
        Self {
            eg: EGraph::new(),
            vars: BTreeMap::new(),
            attr_env: BTreeMap::new(),
            written_attrs: BTreeMap::new(),
            uses_spatial: false,
            has_loops_or_branches: false,
            pred: None,
            geo_ops: Vec::new(),
        }
    }

    fn default_attr_type(name: &str, hint: Option<ValType>) -> ValType {
        if let Some(h) = hint {
            return h;
        }
        match name {
            "P" | "N" | "v" => ValType::Vec3,
            "orient" | "tangent" => ValType::Vec4,
            "uv0" | "uv1" => ValType::Vec2,
            "ptnum" | "numpt" | "material_id" | "fracture_piece_id" | "hole_flag" => ValType::I32,
            _ => ValType::F32,
        }
    }

    fn read_attr(&mut self, attr: &AttrRef) -> LowerVal {
        if matches!(attr.name.as_str(), "ptnum" | "numpt" | "Time") {
            let id = self.eg.add(ENode::Builtin(attr.name.clone()));
            return LowerVal {
                ty: Self::default_attr_type(&attr.name, attr.type_hint),
                lanes: vec![id],
            };
        }
        if let Some(existing) = self.attr_env.get(&attr.name) {
            return existing.clone();
        }
        let ty = Self::default_attr_type(&attr.name, attr.type_hint);
        let lanes: Vec<EId> = (0..ty.lanes())
            .map(|l| {
                self.eg.add(ENode::InputAttr {
                    name: attr.name.clone(),
                    lane: l as u8,
                })
            })
            .collect();
        let val = LowerVal { ty, lanes };
        self.attr_env.insert(attr.name.clone(), val.clone());
        val
    }

    fn write_attr(
        &mut self,
        attr: &AttrRef,
        swizzle: Option<&str>,
        rhs: LowerVal,
    ) -> Result<(), WrangleError> {
        let base_ty = Self::default_attr_type(&attr.name, attr.type_hint);
        let mut cur = self.read_attr(attr);
        let dst_attr_ty = match base_ty {
            ValType::Vec2 => AttrType::Vec2,
            ValType::Vec3 => AttrType::Vec3,
            ValType::Vec4 => AttrType::Vec4,
            ValType::I32 | ValType::IntArray(_) => AttrType::I32,
            ValType::F32 => AttrType::F32,
        };
        if rhs.ty.is_array() {
            return Err(WrangleError::Type(format!(
                "cannot store an array in attribute '@{}'",
                attr.name
            )));
        }
        if let Some(sw) = swizzle {
            for (si, ch) in sw.chars().enumerate() {
                if let Some(lane_idx) = swizzle_char_to_lane(ch)
                    && lane_idx < cur.lanes.len()
                {
                    let src = rhs.lanes.get(si).copied().unwrap_or(rhs.lanes[0]);
                    cur.lanes[lane_idx] = src;
                    self.written_attrs
                        .insert((attr.name.clone(), lane_idx as u8), (dst_attr_ty, src));
                }
            }
        } else {
            let n = cur.lanes.len().max(rhs.lanes.len());
            if cur.lanes.len() < n {
                cur.lanes.resize(n, rhs.lanes[0]);
            }
            for i in 0..n {
                let src = rhs.lanes.get(i).copied().unwrap_or(rhs.lanes[0]);
                cur.lanes[i] = src;
                self.written_attrs
                    .insert((attr.name.clone(), i as u8), (dst_attr_ty, src));
            }
        }
        self.attr_env.insert(attr.name.clone(), cur);
        Ok(())
    }

    /// `(yes, no)` 0/1 predicates for a condition value.
    fn truth(&mut self, c: EId) -> (EId, EId) {
        let one = self.eg.add_const(1.0);
        let zero = self.eg.add_const(0.0);
        (
            self.eg.add(ENode::Select(c, one, zero)),
            self.eg.add(ENode::Select(c, zero, one)),
        )
    }

    fn and_pred(&mut self, x: EId) -> EId {
        match self.pred {
            None => x,
            Some(p) => self.eg.add(ENode::Mul(p, x)),
        }
    }

    /// Merges one predicated loop iteration back: `Select(yes, new, old)` per changed lane.
    /// Variables declared inside the iteration go out of scope.
    fn merge_predicated(
        &mut self,
        yes: EId,
        saved_vars: BTreeMap<String, LowerVal>,
        saved_attrs: BTreeMap<String, LowerVal>,
    ) {
        let new_vars = std::mem::take(&mut self.vars);
        let mut merged_vars = saved_vars.clone();
        for (k, old) in &saved_vars {
            if let Some(new) = new_vars.get(k)
                && new.lanes != old.lanes
                && new.lanes.len() == old.lanes.len()
            {
                let lanes = new
                    .lanes
                    .iter()
                    .zip(&old.lanes)
                    .map(|(&n, &o)| self.eg.add(ENode::Select(yes, n, o)))
                    .collect();
                merged_vars.insert(k.clone(), LowerVal { ty: old.ty, lanes });
            }
        }
        self.vars = merged_vars;
        let new_attrs = std::mem::take(&mut self.attr_env);
        let mut merged_attrs = saved_attrs.clone();
        for (k, new) in &new_attrs {
            let old_lanes: Vec<EId> = match saved_attrs.get(k) {
                Some(o) => o.lanes.clone(),
                None => (0..new.lanes.len())
                    .map(|l| {
                        self.eg.add(ENode::InputAttr {
                            name: k.clone(),
                            lane: l as u8,
                        })
                    })
                    .collect(),
            };
            if old_lanes == new.lanes || old_lanes.len() != new.lanes.len() {
                merged_attrs.insert(k.clone(), new.clone());
                continue;
            }
            let lanes: Vec<EId> = new
                .lanes
                .iter()
                .zip(&old_lanes)
                .map(|(&n, &o)| self.eg.add(ENode::Select(yes, n, o)))
                .collect();
            for (li, &lane_id) in lanes.iter().enumerate() {
                if let Some(entry) = self.written_attrs.get_mut(&(k.clone(), li as u8)) {
                    entry.1 = lane_id;
                }
            }
            merged_attrs.insert(k.clone(), LowerVal { ty: new.ty, lanes });
        }
        self.attr_env = merged_attrs;
    }

    /// Constant value of an e-class, folding through every pure node kind (bounded depth).
    fn const_value(&self, id: EId) -> Option<f32> {
        self.const_rec(id, 0)
    }

    fn const_rec(&self, id: EId, depth: u32) -> Option<f32> {
        if depth > 64 {
            return None;
        }
        let r = self.eg.find(id);
        let cl = self.eg.classes.get(&r.0)?;
        if let Some(v) = cl.const_val {
            return Some(v);
        }
        cl.nodes.iter().find_map(|n| self.const_node(n, depth))
    }

    fn const_node(&self, node: &ENode, d: u32) -> Option<f32> {
        let c = |x: EId| self.const_rec(x, d + 1);
        let v = match *node {
            ENode::Const(b) => b.to_f32(),
            ENode::Neg(a) => -c(a)?,
            ENode::Add(a, b) => c(a)? + c(b)?,
            ENode::Sub(a, b) => c(a)? - c(b)?,
            ENode::Mul(a, b) => c(a)? * c(b)?,
            ENode::Div(a, b) => {
                let den = c(b)?;
                if den.abs() <= 1e-12 { 0.0 } else { c(a)? / den }
            }
            ENode::Fma(a, b, e) => c(a)?.mul_add(c(b)?, c(e)?),
            ENode::Abs(a) => c(a)?.abs(),
            ENode::Min(a, b) => c(a)?.min(c(b)?),
            ENode::Max(a, b) => c(a)?.max(c(b)?),
            ENode::Clamp(x, lo, hi) => c(x)?.clamp(c(lo)?, c(hi)?),
            ENode::Mix(a, b, t) => {
                let (va, vb) = (c(a)?, c(b)?);
                va + (vb - va) * c(t)?
            }
            ENode::CmpLt(a, b) => f32::from(u8::from(c(a)? < c(b)?)),
            ENode::Select(k, t, f) => {
                if c(k)? != 0.0 {
                    c(t)?
                } else {
                    c(f)?
                }
            }
            _ => return None,
        };
        v.is_finite().then_some(v)
    }

    fn const_int(&self, v: &LowerVal, what: &str) -> Result<i64, WrangleError> {
        self.const_value(v.lanes[0])
            .filter(|x| x.fract() == 0.0)
            .map(|x| x as i64)
            .ok_or_else(|| WrangleError::Type(format!("{what} must be a constant integer")))
    }

    fn str_arg(arg: Option<&Expr>, func: &str) -> Result<String, WrangleError> {
        match arg {
            Some(Expr::Var(s)) if s.starts_with('"') => Ok(s[1..].to_string()),
            _ => Err(WrangleError::Arity(
                func.into(),
                "expected a string literal name".into(),
            )),
        }
    }

    fn pos3(v: &LowerVal) -> [EId; 3] {
        let x = v.lanes[0];
        [
            x,
            v.lanes.get(1).copied().unwrap_or(x),
            v.lanes.get(2).copied().unwrap_or(x),
        ]
    }

    fn spatial(&mut self, op: SpatialOp, args: Vec<EId>) -> EId {
        self.uses_spatial = true;
        self.eg.add(ENode::Spatial(op, args))
    }

    fn scalar(&self, id: EId, ty: ValType) -> LowerVal {
        LowerVal {
            ty,
            lanes: vec![id],
        }
    }

    fn push_geo_op(&mut self, kind: GeoOpKind, args: Vec<EId>) -> LowerVal {
        let handle = -2.0 - self.geo_ops.len() as f32;
        self.geo_ops.push((kind, args, self.pred));
        let id = self.eg.add_const(handle);
        self.scalar(id, ValType::I32)
    }

    /// T14 intrinsics (our own names, see the module docs). `None` = not an intrinsic.
    fn lower_intrinsic(
        &mut self,
        name: &str,
        args: &[Expr],
    ) -> Result<Option<LowerVal>, WrangleError> {
        let arity = |lo: usize, hi: usize, msg: &str| -> Result<(), WrangleError> {
            if args.len() < lo || args.len() > hi {
                Err(WrangleError::Arity(name.into(), msg.into()))
            } else {
                Ok(())
            }
        };
        let out = match name {
            "near_ids" | "knn_ids" => {
                let near = name == "near_ids";
                if near {
                    arity(3, 3, "expected (pos, radius, cap)")?;
                } else {
                    arity(2, 2, "expected (pos, k)")?;
                }
                let p = self.lower_expr(&args[0])?;
                let cap_v = self.lower_expr(&args[args.len() - 1])?;
                let cap = self.const_int(&cap_v, "array capacity")?;
                if !(1..=MAX_ARRAY_CAP as i64).contains(&cap) {
                    return Err(WrangleError::Budget {
                        what: format!("{name} capacity {cap}"),
                        limit: MAX_ARRAY_CAP,
                    });
                }
                let [x, y, z] = Self::pos3(&p);
                let mut qargs = vec![x, y, z];
                if near {
                    qargs.push(self.lower_expr(&args[1])?.lanes[0]);
                }
                let cap = cap as u8;
                let lanes = (0..=cap)
                    .map(|slot| {
                        let op = if near {
                            SpatialOp::NearIds { cap, slot }
                        } else {
                            SpatialOp::KnnIds { k: cap, slot }
                        };
                        self.spatial(op, qargs.clone())
                    })
                    .collect();
                LowerVal {
                    ty: ValType::IntArray(cap),
                    lanes,
                }
            }
            "len" => {
                arity(1, 1, "expected (array)")?;
                let a = self.lower_expr(&args[0])?;
                if !a.ty.is_array() {
                    return Err(WrangleError::Type("len() needs an array".into()));
                }
                self.scalar(a.lanes[0], ValType::I32)
            }
            "__index" => {
                let a = self.lower_expr(&args[0])?;
                let ValType::IntArray(cap) = a.ty else {
                    return Err(WrangleError::Type("only arrays can be indexed".into()));
                };
                let i = self.lower_expr(&args[1])?;
                if let Some(k) = self.const_value(i.lanes[0]) {
                    let k = k as i64;
                    if k < 0 || k >= i64::from(cap) {
                        return Err(WrangleError::Type(format!(
                            "index {k} outside array capacity {cap}"
                        )));
                    }
                    return Ok(Some(self.scalar(a.lanes[k as usize + 1], ValType::I32)));
                }
                // Dynamic index: bounded select chain; out-of-range reads -1.
                let mut acc = self.eg.add_const(-1.0);
                let half = self.eg.add_const(0.5);
                for k in 0..cap as usize {
                    let kc = self.eg.add_const(k as f32);
                    let d = self.eg.add(ENode::Sub(i.lanes[0], kc));
                    let ad = self.eg.add(ENode::Abs(d));
                    let hit = self.eg.add(ENode::CmpLt(ad, half));
                    acc = self.eg.add(ENode::Select(hit, a.lanes[k + 1], acc));
                }
                self.has_loops_or_branches = true;
                self.scalar(acc, ValType::I32)
            }
            "surf_dist" | "surf_prim" | "surf_uv" | "surf_pos" | "surf_fan" => {
                arity(1, 2, "expected (pos[, max_dist])")?;
                let p = self.lower_expr(&args[0])?;
                let maxd = match args.get(1) {
                    Some(e) => self.lower_expr(e)?.lanes[0],
                    None => self.eg.add_const(-1.0),
                };
                let [x, y, z] = Self::pos3(&p);
                let q = vec![x, y, z, maxd];
                let (ty, lanes): (ValType, &[u8]) = match name {
                    "surf_dist" => (ValType::F32, &[0]),
                    "surf_prim" => (ValType::I32, &[1]),
                    "surf_uv" => (ValType::Vec2, &[2, 3]),
                    "surf_fan" => (ValType::I32, &[4]),
                    _ => (ValType::Vec3, &[5, 6, 7]),
                };
                let lanes = lanes
                    .iter()
                    .map(|&lane| self.spatial(SpatialOp::Surface { lane }, q.clone()))
                    .collect();
                LowerVal { ty, lanes }
            }
            "field_sample" | "field_grad" => {
                arity(2, 3, "expected (\"name\", pos[, step])")?;
                let field = Self::str_arg(args.first(), name)?;
                let p = self.lower_expr(&args[1])?;
                let [x, y, z] = Self::pos3(&p);
                let op = SpatialOp::Field { name: field };
                if name == "field_sample" {
                    let id = self.spatial(op, vec![x, y, z]);
                    self.scalar(id, ValType::F32)
                } else {
                    let h = match args.get(2) {
                        Some(e) => self.lower_expr(e)?.lanes[0],
                        None => self.eg.add_const(0.01),
                    };
                    let two_h = self.eg.add(ENode::Add(h, h));
                    let base = [x, y, z];
                    let mut lanes = Vec::with_capacity(3);
                    for axis in 0..3 {
                        let mut plus = base;
                        let mut minus = base;
                        plus[axis] = self.eg.add(ENode::Add(base[axis], h));
                        minus[axis] = self.eg.add(ENode::Sub(base[axis], h));
                        let fp = self.spatial(op.clone(), plus.to_vec());
                        let fm = self.spatial(op.clone(), minus.to_vec());
                        let d = self.eg.add(ENode::Sub(fp, fm));
                        lanes.push(self.eg.add(ENode::Div(d, two_h)));
                    }
                    LowerVal {
                        ty: ValType::Vec3,
                        lanes,
                    }
                }
            }
            "point_attr" | "point_attr3" => {
                arity(2, 2, "expected (\"name\", point_id)")?;
                let attr = Self::str_arg(args.first(), name)?;
                let id = self.lower_expr(&args[1])?.lanes[0];
                let n = if name == "point_attr" { 1 } else { 3 };
                let lanes = (0..n)
                    .map(|lane| {
                        self.spatial(
                            SpatialOp::PointAttr {
                                name: attr.clone(),
                                lane,
                            },
                            vec![id],
                        )
                    })
                    .collect();
                LowerVal {
                    ty: if n == 1 { ValType::F32 } else { ValType::Vec3 },
                    lanes,
                }
            }
            "add_point" => {
                arity(1, 1, "expected (pos)")?;
                let p = self.lower_expr(&args[0])?;
                let a = Self::pos3(&p).to_vec();
                self.push_geo_op(GeoOpKind::AddPoint, a)
            }
            "add_prim" | "add_line" => {
                let closed = name == "add_prim";
                let lo = if closed { 3 } else { 2 };
                arity(
                    lo,
                    16,
                    "expected 3..16 (add_prim) or 2..16 (add_line) point ids",
                )?;
                let mut a = Vec::with_capacity(args.len());
                for e in args {
                    a.push(self.lower_expr(e)?.lanes[0]);
                }
                self.push_geo_op(GeoOpKind::AddPrim { closed }, a)
            }
            "set_point_attr" | "set_prim_attr" => {
                arity(3, 3, "expected (\"name\", id, value)")?;
                let attr = Self::str_arg(args.first(), name)?;
                let id = self.lower_expr(&args[1])?.lanes[0];
                let v = self.lower_expr(&args[2])?;
                if v.ty.is_array() {
                    return Err(WrangleError::Type(
                        "cannot store an array in an attribute".into(),
                    ));
                }
                let domain = if name == "set_point_attr" {
                    AttrDomain::Point
                } else {
                    AttrDomain::Primitive
                };
                let mut a = vec![id];
                a.extend(v.lanes.iter().copied());
                self.push_geo_op(GeoOpKind::SetAttr { domain, name: attr }, a)
            }
            "remove_point" | "remove_prim" => {
                arity(1, 1, "expected (id)")?;
                let id = self.lower_expr(&args[0])?.lanes[0];
                let kind = if name == "remove_point" {
                    GeoOpKind::RemovePoint
                } else {
                    GeoOpKind::RemovePrim
                };
                self.push_geo_op(kind, vec![id])
            }
            _ => return Ok(None),
        };
        Ok(Some(out))
    }

    fn lower_stmts(&mut self, stmts: &[Stmt]) -> Result<(), WrangleError> {
        for stmt in stmts {
            self.lower_stmt(stmt)?;
        }
        Ok(())
    }

    fn lower_stmt(&mut self, stmt: &Stmt) -> Result<(), WrangleError> {
        match stmt {
            Stmt::VarDecl { ty, name, init } => {
                let mut val = self.lower_expr(init)?;
                if ty.is_array() || val.ty.is_array() {
                    if !(ty.is_array() && val.ty.is_array()) {
                        return Err(WrangleError::Type(format!(
                            "'{name}': arrays are declared as `int[] {name} = ...` and need an array initialiser"
                        )));
                    }
                    self.vars.insert(name.clone(), val);
                    return Ok(());
                }
                if val.lanes.len() < ty.lanes() {
                    let fill = val.lanes[0];
                    val.lanes.resize(ty.lanes(), fill);
                }
                val.ty = *ty;
                self.vars.insert(name.clone(), val);
            }
            Stmt::AssignVar { name, swizzle, rhs } => {
                let rval = self.lower_expr(rhs)?;
                if let Some(sw) = swizzle {
                    let cur = self.vars.get(name).cloned().unwrap_or_else(|| rval.clone());
                    let mut lanes = cur.lanes;
                    for (si, ch) in sw.chars().enumerate() {
                        if let Some(li) = swizzle_char_to_lane(ch)
                            && li < lanes.len()
                        {
                            lanes[li] = rval.lanes.get(si).copied().unwrap_or(rval.lanes[0]);
                        }
                    }
                    self.vars
                        .insert(name.clone(), LowerVal { ty: cur.ty, lanes });
                } else {
                    self.vars.insert(name.clone(), rval);
                }
            }
            Stmt::AssignAttr { attr, swizzle, rhs } => {
                let rval = self.lower_expr(rhs)?;
                self.write_attr(attr, swizzle.as_deref(), rval)?;
            }
            Stmt::If {
                cond,
                then_body,
                else_body,
            } => {
                self.has_loops_or_branches = true;
                let cond_val = self.lower_expr(cond)?;
                let cond_id = cond_val.lanes[0];

                let saved_vars = self.vars.clone();
                let saved_attrs = self.attr_env.clone();
                let saved_pred = self.pred;
                let (yes, no) = self.truth(cond_id);

                self.pred = Some(self.and_pred(yes));
                self.lower_stmts(then_body)?;
                let then_vars = self.vars.clone();
                let then_attrs = self.attr_env.clone();

                self.vars = saved_vars;
                self.attr_env = saved_attrs.clone();
                self.pred = Some(self.and_pred(no));
                self.lower_stmts(else_body)?;
                self.pred = saved_pred;
                let else_vars = self.vars.clone();
                let else_attrs = self.attr_env.clone();

                // Merge written attributes via ENode::Select
                let all_attr_keys: BTreeSet<String> = then_attrs
                    .keys()
                    .chain(else_attrs.keys())
                    .cloned()
                    .collect();
                for k in all_attr_keys {
                    // An attribute first touched in only one branch merges against its
                    // input value on the other side (otherwise the write would leak out of
                    // the branch unconditionally).
                    let input_of = |eg: &mut EGraph, v: &LowerVal| LowerVal {
                        ty: v.ty,
                        lanes: (0..v.lanes.len())
                            .map(|l| {
                                eg.add(ENode::InputAttr {
                                    name: k.clone(),
                                    lane: l as u8,
                                })
                            })
                            .collect(),
                    };
                    let tv = match then_attrs.get(&k) {
                        Some(t) => Some(t.clone()),
                        None => else_attrs.get(&k).map(|e| input_of(&mut self.eg, e)),
                    };
                    let ev = match else_attrs.get(&k) {
                        Some(e) => Some(e.clone()),
                        None => then_attrs.get(&k).map(|t| input_of(&mut self.eg, t)),
                    };
                    if let (Some(t), Some(e)) = (tv.as_ref(), ev.as_ref())
                        && t.lanes != e.lanes
                        && t.lanes.len() == e.lanes.len()
                    {
                        let mut merged = Vec::with_capacity(t.lanes.len());
                        for (tl, el) in t.lanes.iter().zip(e.lanes.iter()) {
                            let s = self.eg.add(ENode::Select(cond_id, *tl, *el));
                            merged.push(s);
                        }
                        let ty = t.ty;
                        let attr_ty = match ty {
                            ValType::Vec2 => AttrType::Vec2,
                            ValType::Vec3 => AttrType::Vec3,
                            ValType::Vec4 => AttrType::Vec4,
                            ValType::I32 | ValType::IntArray(_) => AttrType::I32,
                            ValType::F32 => AttrType::F32,
                        };
                        for (li, &lane_id) in merged.iter().enumerate() {
                            self.written_attrs
                                .insert((k.clone(), li as u8), (attr_ty, lane_id));
                        }
                        self.attr_env.insert(k, LowerVal { ty, lanes: merged });
                    }
                }
                for (k, tv) in then_vars {
                    if let Some(ev) = else_vars.get(&k)
                        && tv.lanes != ev.lanes
                    {
                        let merged: Vec<EId> = tv
                            .lanes
                            .iter()
                            .zip(ev.lanes.iter())
                            .map(|(&tl, &el)| self.eg.add(ENode::Select(cond_id, tl, el)))
                            .collect();
                        self.vars.insert(
                            k,
                            LowerVal {
                                ty: tv.ty,
                                lanes: merged,
                            },
                        );
                    }
                }
            }
            Stmt::For {
                init,
                cond,
                step,
                body,
            } => {
                // Bounded unrolling (at most MAX_UNROLL iterations, else a budget error). A
                // constant condition unrolls plainly; a data-dependent one is predicated: each
                // iteration's variable / attribute updates are merged with `Select(cond, new,
                // old)` and geometry ops inside it are guarded, so the loop runs as many
                // iterations as the condition allows per element (e.g. `k < len(ids)`).
                self.has_loops_or_branches = true;
                self.lower_stmt(init)?;
                let mut finished = false;
                for _ in 0..MAX_UNROLL {
                    let c = self.lower_expr(cond)?;
                    let c_id = c.lanes[0];
                    match self.const_value(c_id) {
                        Some(v) if v == 0.0 => {
                            finished = true;
                            break;
                        }
                        Some(_) => {
                            self.lower_stmts(body)?;
                            self.lower_stmt(step)?;
                        }
                        None => {
                            let saved_vars = self.vars.clone();
                            let saved_attrs = self.attr_env.clone();
                            let saved_pred = self.pred;
                            let (yes, _) = self.truth(c_id);
                            self.pred = Some(self.and_pred(yes));
                            self.lower_stmts(body)?;
                            self.lower_stmt(step)?;
                            self.pred = saved_pred;
                            self.merge_predicated(yes, saved_vars, saved_attrs);
                        }
                    }
                }
                if !finished {
                    // Data-dependent loops end when the bound is reached; constant loops must
                    // terminate inside the bound.
                    let c = self.lower_expr(cond)?;
                    if self.const_value(c.lanes[0]).is_some_and(|v| v != 0.0) {
                        return Err(WrangleError::Budget {
                            what: "loop unroll".into(),
                            limit: MAX_UNROLL,
                        });
                    }
                }
            }
            Stmt::ExprStmt(e) => {
                let _ = self.lower_expr(e)?;
            }
        }
        Ok(())
    }

    fn lower_expr(&mut self, expr: &Expr) -> Result<LowerVal, WrangleError> {
        match expr {
            Expr::Float(v) => Ok(LowerVal {
                ty: ValType::F32,
                lanes: vec![self.eg.add_const(*v)],
            }),
            Expr::Int(v) => Ok(LowerVal {
                ty: ValType::I32,
                lanes: vec![self.eg.add_const(*v as f32)],
            }),
            Expr::Var(name) if name.starts_with('"') => Err(WrangleError::Type(format!(
                "string literal {}\" is only valid as a name argument",
                name
            ))),
            Expr::Var(name) => self
                .vars
                .get(name)
                .cloned()
                .ok_or_else(|| WrangleError::UnknownSymbol(name.clone())),
            Expr::Attr(a) => Ok(self.read_attr(a)),
            Expr::Param(p) => Ok(LowerVal {
                ty: ValType::F32,
                lanes: vec![self.eg.add(ENode::InputParam(p.clone()))],
            }),
            Expr::UnaryNeg(inner) => {
                let v = self.lower_expr(inner)?;
                let lanes = v
                    .lanes
                    .iter()
                    .map(|&id| self.eg.add(ENode::Neg(id)))
                    .collect();
                Ok(LowerVal { ty: v.ty, lanes })
            }
            Expr::Swizzle(base, sw) => {
                let v = self.lower_expr(base)?;
                let mut lanes = Vec::with_capacity(sw.len());
                for ch in sw.chars() {
                    let li = swizzle_char_to_lane(ch).unwrap_or(0);
                    lanes.push(v.lanes.get(li).copied().unwrap_or(v.lanes[0]));
                }
                let ty = match lanes.len() {
                    1 => ValType::F32,
                    2 => ValType::Vec2,
                    3 => ValType::Vec3,
                    _ => ValType::Vec4,
                };
                Ok(LowerVal { ty, lanes })
            }
            Expr::Binary(op, lhs, rhs) => {
                let l = self.lower_expr(lhs)?;
                let r = self.lower_expr(rhs)?;
                if l.ty.is_array() || r.ty.is_array() {
                    return Err(WrangleError::Type(
                        "arithmetic on arrays; index them or use len()".into(),
                    ));
                }
                let n = l.lanes.len().max(r.lanes.len());
                let mut lanes = Vec::with_capacity(n);
                for i in 0..n {
                    let a = l.lanes.get(i).copied().unwrap_or(l.lanes[0]);
                    let b = r.lanes.get(i).copied().unwrap_or(r.lanes[0]);
                    let node = match op {
                        BinOp::Add => ENode::Add(a, b),
                        BinOp::Sub => ENode::Sub(a, b),
                        BinOp::Mul => ENode::Mul(a, b),
                        BinOp::Div => ENode::Div(a, b),
                        BinOp::Lt => ENode::CmpLt(a, b),
                        BinOp::Gt => ENode::CmpLt(b, a),
                        BinOp::Le => {
                            let gt = self.eg.add(ENode::CmpLt(b, a));
                            let zero = self.eg.add_const(0.0);
                            let one = self.eg.add_const(1.0);
                            ENode::Select(gt, zero, one)
                        }
                        BinOp::Ge => {
                            let lt = self.eg.add(ENode::CmpLt(a, b));
                            let zero = self.eg.add_const(0.0);
                            let one = self.eg.add_const(1.0);
                            ENode::Select(lt, zero, one)
                        }
                        BinOp::Eq => {
                            let d = self.eg.add(ENode::Sub(a, b));
                            let ad = self.eg.add(ENode::Abs(d));
                            let eps = self.eg.add_const(1e-6);
                            ENode::CmpLt(ad, eps)
                        }
                        BinOp::Ne => {
                            let d = self.eg.add(ENode::Sub(a, b));
                            let ad = self.eg.add(ENode::Abs(d));
                            let eps = self.eg.add_const(1e-6);
                            ENode::CmpLt(eps, ad)
                        }
                        BinOp::And => ENode::Mul(a, b),
                        BinOp::Or => ENode::Max(a, b),
                    };
                    lanes.push(self.eg.add(node));
                }
                let ty = if n == 1 {
                    ValType::F32
                } else if l.lanes.len() >= r.lanes.len() {
                    l.ty
                } else {
                    r.ty
                };
                Ok(LowerVal { ty, lanes })
            }
            Expr::Call(name, args) => self.lower_call(name, args),
        }
    }

    fn lower_call(&mut self, name: &str, args: &[Expr]) -> Result<LowerVal, WrangleError> {
        if let Some(v) = self.lower_intrinsic(name, args)? {
            return Ok(v);
        }
        let mut eval_args = Vec::with_capacity(args.len());
        for a in args {
            eval_args.push(self.lower_expr(a)?);
        }
        match name {
            "set" | "vec3" | "vector" => {
                if eval_args.len() == 1 {
                    let s = eval_args[0].lanes[0];
                    return Ok(LowerVal {
                        ty: ValType::Vec3,
                        lanes: vec![s, s, s],
                    });
                }
                if eval_args.len() != 3 {
                    return Err(WrangleError::Arity(
                        name.into(),
                        "expected 1 or 3 args".into(),
                    ));
                }
                Ok(LowerVal {
                    ty: ValType::Vec3,
                    lanes: vec![
                        eval_args[0].lanes[0],
                        eval_args[1].lanes[0],
                        eval_args[2].lanes[0],
                    ],
                })
            }
            "vec2" => {
                if eval_args.len() != 2 {
                    return Err(WrangleError::Arity(name.into(), "expected 2 args".into()));
                }
                Ok(LowerVal {
                    ty: ValType::Vec2,
                    lanes: vec![eval_args[0].lanes[0], eval_args[1].lanes[0]],
                })
            }
            "vec4" => {
                if eval_args.len() != 4 {
                    return Err(WrangleError::Arity(name.into(), "expected 4 args".into()));
                }
                Ok(LowerVal {
                    ty: ValType::Vec4,
                    lanes: vec![
                        eval_args[0].lanes[0],
                        eval_args[1].lanes[0],
                        eval_args[2].lanes[0],
                        eval_args[3].lanes[0],
                    ],
                })
            }
            "sin" | "cos" | "sqrt" | "abs" => {
                if eval_args.len() != 1 {
                    return Err(WrangleError::Arity(name.into(), "expected 1 arg".into()));
                }
                let x = &eval_args[0];
                let lanes = x
                    .lanes
                    .iter()
                    .map(|&l| {
                        let node = match name {
                            "sin" => ENode::Sin(l),
                            "cos" => ENode::Cos(l),
                            "sqrt" => ENode::Sqrt(l),
                            _ => ENode::Abs(l),
                        };
                        self.eg.add(node)
                    })
                    .collect();
                Ok(LowerVal { ty: x.ty, lanes })
            }
            "min" | "max" => {
                if eval_args.len() != 2 {
                    return Err(WrangleError::Arity(name.into(), "expected 2 args".into()));
                }
                let a = &eval_args[0];
                let b = &eval_args[1];
                let n = a.lanes.len().max(b.lanes.len());
                let lanes = (0..n)
                    .map(|i| {
                        let la = a.lanes.get(i).copied().unwrap_or(a.lanes[0]);
                        let lb = b.lanes.get(i).copied().unwrap_or(b.lanes[0]);
                        let node = if name == "min" {
                            ENode::Min(la, lb)
                        } else {
                            ENode::Max(la, lb)
                        };
                        self.eg.add(node)
                    })
                    .collect();
                Ok(LowerVal { ty: a.ty, lanes })
            }
            "clamp" => {
                if eval_args.len() != 3 {
                    return Err(WrangleError::Arity(name.into(), "expected 3 args".into()));
                }
                let x = &eval_args[0];
                let lo = &eval_args[1];
                let hi = &eval_args[2];
                let lanes = (0..x.lanes.len())
                    .map(|i| {
                        let lx = x.lanes[i];
                        let llo = lo.lanes.get(i).copied().unwrap_or(lo.lanes[0]);
                        let lhi = hi.lanes.get(i).copied().unwrap_or(hi.lanes[0]);
                        self.eg.add(ENode::Clamp(lx, llo, lhi))
                    })
                    .collect();
                Ok(LowerVal { ty: x.ty, lanes })
            }
            "mix" | "lerp" => {
                if eval_args.len() != 3 {
                    return Err(WrangleError::Arity(name.into(), "expected 3 args".into()));
                }
                let a = &eval_args[0];
                let b = &eval_args[1];
                let t = &eval_args[2];
                let n = a.lanes.len().max(b.lanes.len());
                let lanes = (0..n)
                    .map(|i| {
                        let la = a.lanes.get(i).copied().unwrap_or(a.lanes[0]);
                        let lb = b.lanes.get(i).copied().unwrap_or(b.lanes[0]);
                        let lt = t.lanes.get(i).copied().unwrap_or(t.lanes[0]);
                        self.eg.add(ENode::Mix(la, lb, lt))
                    })
                    .collect();
                Ok(LowerVal { ty: a.ty, lanes })
            }
            "fma" => {
                if eval_args.len() != 3 {
                    return Err(WrangleError::Arity(name.into(), "expected 3 args".into()));
                }
                let a = &eval_args[0];
                let b = &eval_args[1];
                let c = &eval_args[2];
                let n = a.lanes.len().max(b.lanes.len()).max(c.lanes.len());
                let lanes = (0..n)
                    .map(|i| {
                        let la = a.lanes.get(i).copied().unwrap_or(a.lanes[0]);
                        let lb = b.lanes.get(i).copied().unwrap_or(b.lanes[0]);
                        let lc = c.lanes.get(i).copied().unwrap_or(c.lanes[0]);
                        self.eg.add(ENode::Fma(la, lb, lc))
                    })
                    .collect();
                Ok(LowerVal { ty: a.ty, lanes })
            }
            "dot" => {
                if eval_args.len() != 2 {
                    return Err(WrangleError::Arity(name.into(), "expected 2 args".into()));
                }
                let a = &eval_args[0];
                let b = &eval_args[1];
                let n = a.lanes.len().min(b.lanes.len());
                let mut acc = self.eg.add(ENode::Mul(a.lanes[0], b.lanes[0]));
                for i in 1..n {
                    acc = self.eg.add(ENode::Fma(a.lanes[i], b.lanes[i], acc));
                }
                Ok(LowerVal {
                    ty: ValType::F32,
                    lanes: vec![acc],
                })
            }
            "cross" => {
                if eval_args.len() != 2
                    || eval_args[0].lanes.len() < 3
                    || eval_args[1].lanes.len() < 3
                {
                    return Err(WrangleError::Arity(
                        name.into(),
                        "expected two vec3 args".into(),
                    ));
                }
                let a = &eval_args[0].lanes;
                let b = &eval_args[1].lanes;
                let x1 = self.eg.add(ENode::Mul(a[1], b[2]));
                let x2 = self.eg.add(ENode::Mul(a[2], b[1]));
                let rx = self.eg.add(ENode::Sub(x1, x2));
                let y1 = self.eg.add(ENode::Mul(a[2], b[0]));
                let y2 = self.eg.add(ENode::Mul(a[0], b[2]));
                let ry = self.eg.add(ENode::Sub(y1, y2));
                let z1 = self.eg.add(ENode::Mul(a[0], b[1]));
                let z2 = self.eg.add(ENode::Mul(a[1], b[0]));
                let rz = self.eg.add(ENode::Sub(z1, z2));
                Ok(LowerVal {
                    ty: ValType::Vec3,
                    lanes: vec![rx, ry, rz],
                })
            }
            "length" => {
                if eval_args.len() != 1 {
                    return Err(WrangleError::Arity(name.into(), "expected 1 arg".into()));
                }
                let v = &eval_args[0];
                let mut sum = self.eg.add(ENode::Mul(v.lanes[0], v.lanes[0]));
                for &l in &v.lanes[1..] {
                    sum = self.eg.add(ENode::Fma(l, l, sum));
                }
                let len_id = self.eg.add(ENode::Sqrt(sum));
                Ok(LowerVal {
                    ty: ValType::F32,
                    lanes: vec![len_id],
                })
            }
            "normalize" => {
                if eval_args.len() != 1 {
                    return Err(WrangleError::Arity(name.into(), "expected 1 arg".into()));
                }
                let v = &eval_args[0];
                let mut sum = self.eg.add(ENode::Mul(v.lanes[0], v.lanes[0]));
                for &l in &v.lanes[1..] {
                    sum = self.eg.add(ENode::Fma(l, l, sum));
                }
                let len_id = self.eg.add(ENode::Sqrt(sum));
                let lanes = v
                    .lanes
                    .iter()
                    .map(|&l| self.eg.add(ENode::Div(l, len_id)))
                    .collect();
                Ok(LowerVal { ty: v.ty, lanes })
            }
            "noise" | "fbm" => {
                if eval_args.len() != 1 {
                    return Err(WrangleError::Arity(
                        name.into(),
                        "expected 1 vec3/f32 arg".into(),
                    ));
                }
                let p = &eval_args[0];
                let x = p.lanes[0];
                let y = p.lanes.get(1).copied().unwrap_or(x);
                let z = p.lanes.get(2).copied().unwrap_or(x);
                let node = if name == "noise" {
                    ENode::Noise3(x, y, z)
                } else {
                    ENode::Fbm3(x, y, z)
                };
                Ok(LowerVal {
                    ty: ValType::F32,
                    lanes: vec![self.eg.add(node)],
                })
            }
            "curl" => {
                if eval_args.len() != 1 {
                    return Err(WrangleError::Arity(
                        name.into(),
                        "expected 1 vec3 arg".into(),
                    ));
                }
                let p = &eval_args[0];
                let x = p.lanes[0];
                let y = p.lanes.get(1).copied().unwrap_or(x);
                let z = p.lanes.get(2).copied().unwrap_or(x);
                let c0 = self.eg.add(ENode::Curl3(x, y, z, 0));
                let c1 = self.eg.add(ENode::Curl3(x, y, z, 1));
                let c2 = self.eg.add(ENode::Curl3(x, y, z, 2));
                Ok(LowerVal {
                    ty: ValType::Vec3,
                    lanes: vec![c0, c1, c2],
                })
            }
            "xyzdist" => {
                self.uses_spatial = true;
                if eval_args.len() != 1 {
                    return Err(WrangleError::Arity(
                        name.into(),
                        "expected 1 vec3 arg".into(),
                    ));
                }
                let p = &eval_args[0];
                let x = p.lanes[0];
                let y = p.lanes.get(1).copied().unwrap_or(x);
                let z = p.lanes.get(2).copied().unwrap_or(x);
                let id = self.eg.add(ENode::XyzDist(x, y, z));
                Ok(LowerVal {
                    ty: ValType::F32,
                    lanes: vec![id],
                })
            }
            "nearpoints" | "pcfind" => {
                self.uses_spatial = true;
                if eval_args.len() < 2 {
                    return Err(WrangleError::Arity(
                        name.into(),
                        "expected (pos, radius[, maxpts])".into(),
                    ));
                }
                let p = &eval_args[0];
                let x = p.lanes[0];
                let y = p.lanes.get(1).copied().unwrap_or(x);
                let z = p.lanes.get(2).copied().unwrap_or(x);
                let r = eval_args[1].lanes[0];
                let id = self.eg.add(ENode::NearPoints(x, y, z, r));
                Ok(LowerVal {
                    ty: ValType::I32,
                    lanes: vec![id],
                })
            }
            _ => Err(WrangleError::UnknownFunction(name.into())),
        }
    }
}

fn compile_stmts_to_ir(
    programs: &[Vec<Stmt>],
    domain: AttrDomain,
) -> Result<WrangleIr, WrangleError> {
    let mut lowerer = Lowerer::new();
    for stmts in programs {
        lowerer.lower_stmts(stmts)?;
    }

    // Run E-Graph Equality Saturation (M-003)
    let unions = lowerer.eg.saturate(8, 16_384);
    let best_map = lowerer.eg.extract_best();

    // Emit compact SSA only for live written attributes (Dead-Store Elimination + identity skip)
    let mut instrs = Vec::new();
    let mut memo: BTreeMap<u32, usize> = BTreeMap::new();
    let mut stores = Vec::new();

    for ((attr_name, lane), (attr_type, eid)) in &lowerer.written_attrs {
        let root = lowerer.eg.find(*eid);
        // Dead/identity store elimination: if root equals `InputAttr { attr_name, lane }`, skip!
        if let Some((_, best_node)) = best_map.get(&root.0)
            && matches!(best_node, ENode::InputAttr { name, lane: l } if name == attr_name && *l == *lane)
        {
            continue;
        }
        let ssa_idx = emit_ssa_rec(&lowerer.eg, &best_map, root, &mut instrs, &mut memo);
        stores.push(AttrStore {
            attr_name: attr_name.clone(),
            attr_type: *attr_type,
            lane: *lane,
            ssa_idx,
        });
    }

    let mut geo_ops = Vec::with_capacity(lowerer.geo_ops.len());
    for (kind, args, guard) in &lowerer.geo_ops {
        let args = args
            .iter()
            .map(|&a| {
                let root = lowerer.eg.find(a);
                emit_ssa_rec(&lowerer.eg, &best_map, root, &mut instrs, &mut memo)
            })
            .collect();
        let guard = guard.map(|g| {
            let root = lowerer.eg.find(g);
            emit_ssa_rec(&lowerer.eg, &best_map, root, &mut instrs, &mut memo)
        });
        geo_ops.push(IrGeoOp {
            kind: kind.clone(),
            args,
            guard,
        });
    }

    Ok(WrangleIr {
        domain: Some(domain),
        instrs,
        stores,
        egraph_unions: unions,
        uses_spatial_query: lowerer.uses_spatial,
        is_pure_elementwise: !lowerer.uses_spatial
            && !lowerer.has_loops_or_branches
            && lowerer.geo_ops.is_empty(),
        geo_ops,
    })
}

fn emit_ssa_rec(
    eg: &EGraph,
    best_map: &BTreeMap<u32, (u32, ENode)>,
    id: EId,
    instrs: &mut Vec<IrInstr>,
    memo: &mut BTreeMap<u32, usize>,
) -> usize {
    let root = eg.find(id).0;
    if let Some(&ssa) = memo.get(&root) {
        return ssa;
    }
    let Some((_, node)) = best_map.get(&root) else {
        let ssa = instrs.len();
        instrs.push(IrInstr::Const(0.0));
        memo.insert(root, ssa);
        return ssa;
    };
    let instr = match node {
        ENode::Const(bits) => IrInstr::Const(bits.to_f32()),
        ENode::InputAttr { name, lane } => IrInstr::LoadAttr {
            name: name.clone(),
            lane: *lane,
        },
        ENode::InputParam(p) => IrInstr::LoadParam(p.clone()),
        ENode::Builtin(b) => IrInstr::LoadBuiltin(b.clone()),
        ENode::Add(a, b) => {
            let sa = emit_ssa_rec(eg, best_map, *a, instrs, memo);
            let sb = emit_ssa_rec(eg, best_map, *b, instrs, memo);
            IrInstr::Add(sa, sb)
        }
        ENode::Sub(a, b) => {
            let sa = emit_ssa_rec(eg, best_map, *a, instrs, memo);
            let sb = emit_ssa_rec(eg, best_map, *b, instrs, memo);
            IrInstr::Sub(sa, sb)
        }
        ENode::Mul(a, b) => {
            let sa = emit_ssa_rec(eg, best_map, *a, instrs, memo);
            let sb = emit_ssa_rec(eg, best_map, *b, instrs, memo);
            IrInstr::Mul(sa, sb)
        }
        ENode::Div(a, b) => {
            let sa = emit_ssa_rec(eg, best_map, *a, instrs, memo);
            let sb = emit_ssa_rec(eg, best_map, *b, instrs, memo);
            IrInstr::Div(sa, sb)
        }
        ENode::Neg(a) => IrInstr::Neg(emit_ssa_rec(eg, best_map, *a, instrs, memo)),
        ENode::Fma(a, b, c) => {
            let sa = emit_ssa_rec(eg, best_map, *a, instrs, memo);
            let sb = emit_ssa_rec(eg, best_map, *b, instrs, memo);
            let sc = emit_ssa_rec(eg, best_map, *c, instrs, memo);
            IrInstr::Fma(sa, sb, sc)
        }
        ENode::Sin(a) => IrInstr::Sin(emit_ssa_rec(eg, best_map, *a, instrs, memo)),
        ENode::Cos(a) => IrInstr::Cos(emit_ssa_rec(eg, best_map, *a, instrs, memo)),
        ENode::Sqrt(a) => IrInstr::Sqrt(emit_ssa_rec(eg, best_map, *a, instrs, memo)),
        ENode::Abs(a) => IrInstr::Abs(emit_ssa_rec(eg, best_map, *a, instrs, memo)),
        ENode::Min(a, b) => {
            let sa = emit_ssa_rec(eg, best_map, *a, instrs, memo);
            let sb = emit_ssa_rec(eg, best_map, *b, instrs, memo);
            IrInstr::Min(sa, sb)
        }
        ENode::Max(a, b) => {
            let sa = emit_ssa_rec(eg, best_map, *a, instrs, memo);
            let sb = emit_ssa_rec(eg, best_map, *b, instrs, memo);
            IrInstr::Max(sa, sb)
        }
        ENode::Clamp(x, lo, hi) => {
            let sx = emit_ssa_rec(eg, best_map, *x, instrs, memo);
            let slo = emit_ssa_rec(eg, best_map, *lo, instrs, memo);
            let shi = emit_ssa_rec(eg, best_map, *hi, instrs, memo);
            IrInstr::Clamp(sx, slo, shi)
        }
        ENode::Mix(a, b, t) => {
            let sa = emit_ssa_rec(eg, best_map, *a, instrs, memo);
            let sb = emit_ssa_rec(eg, best_map, *b, instrs, memo);
            let st = emit_ssa_rec(eg, best_map, *t, instrs, memo);
            IrInstr::Mix(sa, sb, st)
        }
        ENode::CmpLt(a, b) => {
            let sa = emit_ssa_rec(eg, best_map, *a, instrs, memo);
            let sb = emit_ssa_rec(eg, best_map, *b, instrs, memo);
            IrInstr::CmpLt(sa, sb)
        }
        ENode::Select(c, t, f) => {
            let sc = emit_ssa_rec(eg, best_map, *c, instrs, memo);
            let st = emit_ssa_rec(eg, best_map, *t, instrs, memo);
            let sf = emit_ssa_rec(eg, best_map, *f, instrs, memo);
            IrInstr::Select(sc, st, sf)
        }
        ENode::Noise3(x, y, z) => {
            let sx = emit_ssa_rec(eg, best_map, *x, instrs, memo);
            let sy = emit_ssa_rec(eg, best_map, *y, instrs, memo);
            let sz = emit_ssa_rec(eg, best_map, *z, instrs, memo);
            IrInstr::Noise3(sx, sy, sz)
        }
        ENode::Fbm3(x, y, z) => {
            let sx = emit_ssa_rec(eg, best_map, *x, instrs, memo);
            let sy = emit_ssa_rec(eg, best_map, *y, instrs, memo);
            let sz = emit_ssa_rec(eg, best_map, *z, instrs, memo);
            IrInstr::Fbm3(sx, sy, sz)
        }
        ENode::Curl3(x, y, z, lane) => {
            let sx = emit_ssa_rec(eg, best_map, *x, instrs, memo);
            let sy = emit_ssa_rec(eg, best_map, *y, instrs, memo);
            let sz = emit_ssa_rec(eg, best_map, *z, instrs, memo);
            IrInstr::Curl3(sx, sy, sz, *lane)
        }
        ENode::XyzDist(x, y, z) => {
            let sx = emit_ssa_rec(eg, best_map, *x, instrs, memo);
            let sy = emit_ssa_rec(eg, best_map, *y, instrs, memo);
            let sz = emit_ssa_rec(eg, best_map, *z, instrs, memo);
            IrInstr::XyzDist(sx, sy, sz)
        }
        ENode::NearPoints(x, y, z, r) => {
            let sx = emit_ssa_rec(eg, best_map, *x, instrs, memo);
            let sy = emit_ssa_rec(eg, best_map, *y, instrs, memo);
            let sz = emit_ssa_rec(eg, best_map, *z, instrs, memo);
            let sr = emit_ssa_rec(eg, best_map, *r, instrs, memo);
            IrInstr::NearPoints(sx, sy, sz, sr)
        }
        ENode::Spatial(op, args) => {
            let a = args
                .iter()
                .map(|x| emit_ssa_rec(eg, best_map, *x, instrs, memo))
                .collect();
            IrInstr::Spatial {
                op: op.clone(),
                args: a,
            }
        }
    };
    let ssa = instrs.len();
    instrs.push(instr);
    memo.insert(root, ssa);
    ssa
}

#[inline]
fn swizzle_char_to_lane(ch: char) -> Option<usize> {
    match ch {
        'x' | 'r' => Some(0),
        'y' | 'g' => Some(1),
        'z' | 'b' => Some(2),
        'w' | 'a' => Some(3),
        _ => None,
    }
}

// ============================================================================
// Attribute Chunk Readers / Writers & Spatial / Noise Helpers
// ============================================================================

fn read_attr_scalar(geo: &GeoDetail, domain: AttrDomain, name: &str, lane: u8, idx: usize) -> f32 {
    let Some(col) = geo.domain_attrs(domain).get(name) else {
        return if name == "pscale" { 1.0 } else { 0.0 };
    };
    match col {
        AttrColumn::F32(c) => c.get_or_default(idx),
        AttrColumn::I32(c) => c.get_or_default(idx) as f32,
        AttrColumn::U32(c) => c.get_or_default(idx) as f32,
        AttrColumn::Vec2(c) => c
            .get_or_default(idx)
            .get(lane as usize)
            .copied()
            .unwrap_or(0.0),
        AttrColumn::Vec3(c) => c
            .get_or_default(idx)
            .get(lane as usize)
            .copied()
            .unwrap_or(0.0),
        AttrColumn::Vec4(c) | AttrColumn::Quat(c) => c
            .get_or_default(idx)
            .get(lane as usize)
            .copied()
            .unwrap_or(0.0),
        AttrColumn::Mat4(c) => c
            .get_or_default(idx)
            .get(lane as usize)
            .copied()
            .unwrap_or(0.0),
        AttrColumn::InternedStr(c) => c.get_or_default(idx) as f32,
    }
}

fn load_attr_chunk(
    geo: &GeoDetail,
    domain: AttrDomain,
    name: &str,
    lane: u8,
    start: usize,
    count: usize,
    out: &mut [f32],
) {
    let Some(col) = geo.domain_attrs(domain).get(name) else {
        out[..count].fill(if name == "pscale" { 1.0 } else { 0.0 });
        return;
    };
    let li = lane as usize;
    match col {
        AttrColumn::F32(c) => {
            for (k, slot) in out.iter_mut().enumerate().take(count) {
                *slot = c.get_or_default(start + k);
            }
        }
        AttrColumn::I32(c) => {
            for (k, slot) in out.iter_mut().enumerate().take(count) {
                *slot = c.get_or_default(start + k) as f32;
            }
        }
        AttrColumn::U32(c) => {
            for (k, slot) in out.iter_mut().enumerate().take(count) {
                *slot = c.get_or_default(start + k) as f32;
            }
        }
        AttrColumn::Vec2(c) => {
            for (k, slot) in out.iter_mut().enumerate().take(count) {
                *slot = c.get_or_default(start + k).get(li).copied().unwrap_or(0.0);
            }
        }
        AttrColumn::Vec3(c) => {
            for (k, slot) in out.iter_mut().enumerate().take(count) {
                *slot = c.get_or_default(start + k).get(li).copied().unwrap_or(0.0);
            }
        }
        AttrColumn::Vec4(c) | AttrColumn::Quat(c) => {
            for (k, slot) in out.iter_mut().enumerate().take(count) {
                *slot = c.get_or_default(start + k).get(li).copied().unwrap_or(0.0);
            }
        }
        AttrColumn::Mat4(c) => {
            for (k, slot) in out.iter_mut().enumerate().take(count) {
                *slot = c.get_or_default(start + k).get(li).copied().unwrap_or(0.0);
            }
        }
        AttrColumn::InternedStr(c) => {
            for (k, slot) in out.iter_mut().enumerate().take(count) {
                *slot = c.get_or_default(start + k) as f32;
            }
        }
    }
}

fn store_attr_chunk(
    geo: &mut GeoDetail,
    domain: AttrDomain,
    name: &str,
    lane: u8,
    start: usize,
    count: usize,
    src: &[f32],
) {
    let Some(col) = geo.domain_attrs_mut(domain).get_mut(name) else {
        return;
    };
    let li = lane as usize;
    match col {
        AttrColumn::F32(c) => {
            for (k, &val) in src.iter().enumerate().take(count) {
                c.set(start + k, val);
            }
        }
        AttrColumn::I32(c) => {
            for (k, &val) in src.iter().enumerate().take(count) {
                c.set(start + k, val.round() as i32);
            }
        }
        AttrColumn::U32(c) => {
            for (k, &val) in src.iter().enumerate().take(count) {
                c.set(start + k, val.round().max(0.0) as u32);
            }
        }
        AttrColumn::Vec2(c) if li < 2 => {
            for (k, &val) in src.iter().enumerate().take(count) {
                let mut v = c.get_or_default(start + k);
                v[li] = val;
                c.set(start + k, v);
            }
        }
        AttrColumn::Vec3(c) if li < 3 => {
            for (k, &val) in src.iter().enumerate().take(count) {
                let mut v = c.get_or_default(start + k);
                v[li] = val;
                c.set(start + k, v);
            }
        }
        AttrColumn::Vec4(c) | AttrColumn::Quat(c) if li < 4 => {
            for (k, &val) in src.iter().enumerate().take(count) {
                let mut v = c.get_or_default(start + k);
                v[li] = val;
                c.set(start + k, v);
            }
        }
        _ => {}
    }
}

#[inline]
fn eval_noise3(p: Vec3) -> f32 {
    let i = p.floor();
    let f = p - i;
    let u = f * f * (Vec3::splat(3.0) - 2.0 * f);
    let h3 = |x: i32, y: i32, z: i32| -> f32 {
        let mut h = (x as u32).wrapping_mul(374_761_393)
            ^ (y as u32).wrapping_mul(668_265_263)
            ^ (z as u32).wrapping_mul(2_147_483_647);
        h = (h ^ (h >> 13)).wrapping_mul(1_274_126_177);
        h ^= h >> 16;
        (h & 0x00FF_FFFF) as f32 / 16_777_215.0
    };
    let ix = i.x as i32;
    let iy = i.y as i32;
    let iz = i.z as i32;
    let n00 = h3(ix, iy, iz) + (h3(ix + 1, iy, iz) - h3(ix, iy, iz)) * u.x;
    let n10 = h3(ix, iy + 1, iz) + (h3(ix + 1, iy + 1, iz) - h3(ix, iy + 1, iz)) * u.x;
    let n01 = h3(ix, iy, iz + 1) + (h3(ix + 1, iy, iz + 1) - h3(ix, iy, iz + 1)) * u.x;
    let n11 = h3(ix, iy + 1, iz + 1) + (h3(ix + 1, iy + 1, iz + 1) - h3(ix, iy + 1, iz + 1)) * u.x;
    let ny0 = n00 + (n10 - n00) * u.y;
    let ny1 = n01 + (n11 - n01) * u.y;
    (ny0 + (ny1 - ny0) * u.z) * 2.0 - 1.0
}

#[inline]
fn eval_fbm3(mut p: Vec3, octaves: u32) -> f32 {
    let mut sum = 0.0f32;
    let mut amp = 0.5f32;
    for _ in 0..octaves {
        sum += amp * eval_noise3(p);
        p *= 2.03;
        amp *= 0.5;
    }
    sum
}

/// Evaluates `nearpoints` / `pcfind` returning sorted neighbor indices within `radius`.
pub fn query_nearpoints(geo: &GeoDetail, pos: Vec3, radius: f32, max_pts: usize) -> Vec<u32> {
    let r2 = radius * radius;
    let mut hits: Vec<(f32, u32)> = Vec::new();
    for pt in 0..geo.point_count {
        let d2 = geo.point_position(pt).distance_squared(pos);
        if d2 <= r2 {
            hits.push((d2, pt as u32));
        }
    }
    hits.sort_by(|a, b| a.0.total_cmp(&b.0));
    hits.truncate(max_pts);
    hits.into_iter().map(|(_, idx)| idx).collect()
}

fn eval_nearpoints_count(geo: &GeoDetail, pos: Vec3, radius: f32) -> usize {
    let r2 = radius * radius;
    let mut count = 0usize;
    for pt in 0..geo.point_count {
        if geo.point_position(pt).distance_squared(pos) <= r2 {
            count += 1;
        }
    }
    count
}

fn eval_xyzdist(geo: &GeoDetail, pos: Vec3) -> f32 {
    let mut best = f32::INFINITY;
    for pt in 0..geo.point_count {
        let d2 = geo.point_position(pt).distance_squared(pos);
        if d2 < best {
            best = d2;
        }
    }
    if best.is_finite() { best.sqrt() } else { 0.0 }
}

/// Resolves a point (`want_point`) or primitive id value: `>= 0` is an element id (must be
/// below `limit`, which counts elements created so far), `-1` / NaN / an unresolved handle is
/// `None` (op skipped), `<= -2` is this element's handle `-(2 + op)`.
fn resolve_elem(
    v: f32,
    want_point: bool,
    ops: &[IrGeoOp],
    handles: &[Option<u32>],
    limit: u64,
) -> Result<Option<u32>, WrangleError> {
    let domain = if want_point { "point" } else { "primitive" };
    if !v.is_finite() {
        return Ok(None);
    }
    let r = v.round() as i64;
    if r == -1 {
        return Ok(None);
    }
    if r <= -2 {
        let idx = (-2 - r) as usize;
        let ok_kind = match ops.get(idx).map(|o| &o.kind) {
            Some(GeoOpKind::AddPoint) => want_point,
            Some(GeoOpKind::AddPrim { .. }) => !want_point,
            _ => false,
        };
        if !ok_kind {
            return Err(WrangleError::InvalidElement {
                domain: domain.into(),
                id: r,
            });
        }
        return Ok(handles[idx]);
    }
    if (r as u64) < limit {
        Ok(Some(r as u32))
    } else {
        Err(WrangleError::InvalidElement {
            domain: domain.into(),
            id: r,
        })
    }
}

/// One cached multi-lane query row (`NearIds` / `KnnIds`: `[len, ids.., -1..]`; `Surface`:
/// `[dist, prim, u, v, fan, px, py, pz]` with `dist = prim = -1` when nothing is found).
fn spatial_query_row(
    geo: &GeoDetail,
    op: &SpatialOp,
    a: &[f32],
    grid: &std::cell::OnceCell<PointGrid>,
    surf: &std::cell::OnceCell<SurfaceIndex>,
) -> Vec<f32> {
    let p = Vec3::new(a[0], a[1], a[2]);
    let grid = || {
        grid.get_or_init(|| {
            PointGrid::build(
                (0..geo.point_count)
                    .map(|i| geo.point_position(i))
                    .collect(),
            )
        })
    };
    match op {
        SpatialOp::NearIds { cap, .. } | SpatialOp::KnnIds { k: cap, .. } => {
            let ids = if matches!(op, SpatialOp::NearIds { .. }) {
                grid().near(p, a[3], *cap as usize)
            } else {
                grid().knn(p, *cap as usize)
            };
            let mut row = vec![-1.0f32; *cap as usize + 1];
            row[0] = ids.len() as f32;
            for (i, id) in ids.iter().enumerate() {
                row[i + 1] = *id as f32;
            }
            row
        }
        SpatialOp::Surface { .. } => {
            let s = surf.get_or_init(|| SurfaceIndex::build(geo));
            match s.closest(p, a[3]) {
                Some(h) => vec![
                    h.distance,
                    h.prim as f32,
                    h.u,
                    h.v,
                    h.fan as f32,
                    h.position.x,
                    h.position.y,
                    h.position.z,
                ],
                None => vec![-1.0, -1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            }
        }
        _ => vec![0.0],
    }
}

/// Uncached single-lane queries (fields, foreign point reads) and the reference path used by
/// the gradient evaluator.
fn spatial_scalar(
    geo: &GeoDetail,
    rt: &WrangleRuntime,
    op: &SpatialOp,
    a: &[f32],
    grid: Option<&std::cell::OnceCell<PointGrid>>,
    surf: Option<&std::cell::OnceCell<SurfaceIndex>>,
) -> Result<f32, WrangleError> {
    match op {
        SpatialOp::Field { name } => {
            let p = Vec3::new(a[0], a[1], a[2]);
            if let Some(f) = rt.fields.get(name) {
                return Ok(f.sample(p));
            }
            geo.vdb_volumes
                .iter()
                .find(|v| v.name == *name)
                .map(|v| v.tree.sample_trilinear(p))
                .ok_or_else(|| WrangleError::UnknownField(name.clone()))
        }
        SpatialOp::PointAttr { name, lane } => {
            let id = a[0].round();
            if id >= 0.0 && (id as usize) < geo.point_count {
                Ok(read_attr_scalar(
                    geo,
                    AttrDomain::Point,
                    name,
                    *lane,
                    id as usize,
                ))
            } else {
                Ok(0.0)
            }
        }
        _ => {
            let local_grid = std::cell::OnceCell::new();
            let local_surf = std::cell::OnceCell::new();
            let row = spatial_query_row(
                geo,
                op,
                a,
                grid.unwrap_or(&local_grid),
                surf.unwrap_or(&local_surf),
            );
            let lane = match op {
                SpatialOp::NearIds { slot, .. } | SpatialOp::KnnIds { slot, .. } => *slot,
                SpatialOp::Surface { lane } => *lane,
                _ => 0,
            } as usize;
            Ok(row.get(lane).copied().unwrap_or(0.0))
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::primitives::primitive_cube;

    #[test]
    fn wrangle_egraph_optimizes_algebra_trig_and_fuses_chain() {
        // Test algebraic identities, trig sin^2+cos^2=1, constant folding, and Horner/FMA
        let src = r#"
            float zero_term = @P.x * 0.0;
            float one_term = sin(@P.x) * sin(@P.x) + cos(@P.x) * cos(@P.x);
            @P.y = (@P.y + zero_term) * 1.0 + one_term + sin(0.0);
            @moisture = mix(0.25, 0.75, 0.0) + fma($gain, @P.x, 0.0);
        "#;
        let compiled = CompiledWrangle::compile(src, AttrDomain::Point).expect("compile");
        assert!(compiled.ir.egraph_unions > 0);
        // No Sin/Cos should remain in compiled IR since sin^2+cos^2=1 and sin(0)=0
        assert!(
            !compiled
                .ir
                .instrs
                .iter()
                .any(|i| matches!(i, IrInstr::Sin(_) | IrInstr::Cos(_))),
            "E-graph must simplify sin(0)->0 and sin^2+cos^2->1: {:?}",
            compiled.ir.instrs
        );

        // Execute on cube
        let mut geo = GeoDetail::from_polymesh(&primitive_cube(2.0));
        let mut ctx = WrangleEvalContext::default();
        ctx.params.insert("gain".into(), 0.5);
        compiled.execute(&mut geo, &ctx).expect("execute");

        // Original cube top corners had y=+1 -> should now be +2.0
        assert!((geo.point_position(2).y - 2.0).abs() < 1e-5);

        // Test chained wrangle fusion
        let fused = CompiledWrangle::compile_fused(
            &["@P.y = @P.y + 2.0;", "@P.y = @P.y * 0.5;"],
            AttrDomain::Point,
        )
        .expect("fused");
        let mut geo_fused = GeoDetail::from_polymesh(&primitive_cube(2.0));
        fused.execute(&mut geo_fused, &ctx).expect("exec fused");
        // (1.0 + 2.0) * 0.5 = 1.5
        assert!((geo_fused.point_position(2).y - 1.5).abs() < 1e-5);
    }

    #[test]
    fn wrangle_wgsl_emitter_validates_with_naga() {
        let src = r#"
            @P.y += fbm(@P * 0.5) * $amp + curl(@P).y * 0.1;
            @moisture = clamp(@P.y * 0.5 + 0.5, 0.0, 1.0);
        "#;
        let compiled = CompiledWrangle::compile(src, AttrDomain::Point).expect("compile");
        let wgsl = compiled.to_wgsl();

        use wgpu::naga::{
            front::wgsl as naga_wgsl,
            valid::{Capabilities, ValidationFlags, Validator},
        };
        let module = naga_wgsl::parse_str(&wgsl).unwrap_or_else(|e| {
            panic!(
                "Wrangle WGSL parse failed:\n{}\n--- WGSL ---\n{wgsl}",
                e.emit_to_string(&wgsl)
            );
        });
        Validator::new(ValidationFlags::all(), Capabilities::empty())
            .validate(&module)
            .unwrap_or_else(|e| {
                panic!(
                    "Wrangle WGSL validation failed:\n{}\n--- WGSL ---\n{wgsl}",
                    e.emit_to_string(&wgsl)
                );
            });
    }

    #[test]
    fn wrangle_reverse_mode_autodiff_matches_finite_differences() {
        let src = r#"
            float r = sqrt(@P.x * @P.x + $offset * $offset + 1.0);
            @P.y = mix(sin($freq * @P.x), cos($amp * r), 0.35) + $amp * $freq;
        "#;
        let compiled = CompiledWrangle::compile(src, AttrDomain::Point).expect("compile");
        let geo = GeoDetail::from_polymesh(&primitive_cube(2.0));

        let names = ["freq", "amp", "offset"];
        let vals = [1.3f32, 0.8f32, 0.6f32];
        let (val, grads) = compiled
            .eval_with_gradients(&geo, &names, &vals, "P", 1, 1, 0.0)
            .expect("autodiff");

        let eps = 1e-3f32;
        for i in 0..names.len() {
            let mut vp = vals;
            let mut vm = vals;
            vp[i] += eps;
            vm[i] -= eps;
            let (fp, _) = compiled
                .eval_with_gradients(&geo, &names, &vp, "P", 1, 1, 0.0)
                .unwrap();
            let (fm, _) = compiled
                .eval_with_gradients(&geo, &names, &vm, "P", 1, 1, 0.0)
                .unwrap();
            let fd = (fp - fm) / (2.0 * eps);
            assert!(
                (grads[i] - fd).abs() < 1e-3,
                "param {} gradient mismatch: autodiff={}, fd={} (val={})",
                names[i],
                grads[i],
                fd,
                val
            );
        }
    }

    // ---------------------------------------------------------------------------------------
    // T14: arrays, spatial queries, fields and geometry building
    // ---------------------------------------------------------------------------------------

    use crate::geo_detail::GeoPrimKind;
    use crate::wrangle_geo::{DenseField, WrangleBudget};

    /// Jittered 3D lattice with duplicate points (ties) and a `w` weight per point.
    fn cloud_geo(n_side: usize) -> GeoDetail {
        let mut g = GeoDetail::new();
        let mut s = 0x9e37_79b9u32;
        for k in 0..n_side {
            for j in 0..n_side {
                for i in 0..n_side {
                    s ^= s << 13;
                    s ^= s >> 17;
                    s ^= s << 5;
                    let jit = ((s >> 8) as f32 / 16_777_216.0 - 0.5) * 0.02 * ((i + j) % 2) as f32;
                    g.add_point(Vec3::new(
                        i as f32 * 0.1 + jit,
                        j as f32 * 0.1,
                        k as f32 * 0.1,
                    ));
                }
            }
        }
        let dup = g.point_position(5);
        g.add_point(dup);
        g.ensure_attr(AttrDomain::Point, "w", AttrType::F32, AttrInterpRule::Lerp);
        if let Some(AttrColumn::F32(c)) = g.point_attrs.get_mut("w") {
            for i in 0..g.point_count {
                c.set(i, (i % 7) as f32 + 0.5);
            }
        }
        g
    }

    fn f32_attr(g: &GeoDetail, d: AttrDomain, name: &str, i: usize) -> f32 {
        read_attr_scalar(g, d, name, 0, i)
    }

    fn brute_sorted(g: &GeoDetail, p: Vec3, r2: f32) -> Vec<u32> {
        let mut v: Vec<(u32, u32)> = (0..g.point_count)
            .filter_map(|i| {
                let d2 = g.point_position(i).distance_squared(p);
                (d2 <= r2).then_some((d2.to_bits(), i as u32))
            })
            .collect();
        v.sort_unstable();
        v.into_iter().map(|x| x.1).collect()
    }

    #[test]
    fn t14_conformance_arrays_neighbours_and_predicated_loops() {
        // 16^3 + 1 = 4097 points: spans five PAGE_SIZE chunks.
        let mut g = cloud_geo(16);
        let base = g.clone();
        let code = r#"
            int[] ids = near_ids(@P, 0.15, 8);
            @ncount = len(ids);
            @first = ids[0];
            @third = ids[2];
            float s = 0.0;
            for (int k = 0; k < len(ids); k += 1) {
                s += point_attr("w", ids[k]);
            }
            @wsum = s;
            int[] nn = knn_ids(@P, 5);
            @k4 = nn[4];
        "#;
        let c = CompiledWrangle::compile(code, AttrDomain::Point).expect("compile");
        assert!(c.ir.uses_spatial_query && !c.ir.is_pure_elementwise);
        c.execute(&mut g, &WrangleEvalContext::default())
            .expect("run");
        let ws = c.writer_set();
        assert!(ws.reads.contains(&(AttrDomain::Point, "w".into())));
        assert!(ws.spatial && !ws.changes_topology());
        for i in (0..g.point_count).step_by(13) {
            let p = base.point_position(i);
            let near = brute_sorted(&base, p, 0.15 * 0.15);
            let take: Vec<u32> = near.iter().copied().take(8).collect();
            assert_eq!(
                f32_attr(&g, AttrDomain::Point, "ncount", i) as usize,
                take.len()
            );
            assert_eq!(f32_attr(&g, AttrDomain::Point, "first", i) as u32, take[0]);
            let third = take.get(2).map_or(-1.0, |&x| x as f32);
            assert_eq!(f32_attr(&g, AttrDomain::Point, "third", i), third);
            let wsum: f32 = take.iter().map(|&id| (id % 7) as f32 + 0.5).sum();
            assert!(
                (f32_attr(&g, AttrDomain::Point, "wsum", i) - wsum).abs() < 1e-4,
                "pt {i}"
            );
            let knn = brute_sorted(&base, p, f32::INFINITY);
            assert_eq!(f32_attr(&g, AttrDomain::Point, "k4", i) as u32, knn[4]);
        }
        // The duplicate point and its twin list each other in id order (tie-break by id).
        let dup = g.point_count - 1;
        assert_eq!(f32_attr(&g, AttrDomain::Point, "first", dup) as usize, 5);
        assert_eq!(f32_attr(&g, AttrDomain::Point, "first", 5) as usize, 5);
        // Re-running is bit-identical (order does not depend on chunking or history).
        let mut again = base.clone();
        c.execute(&mut again, &WrangleEvalContext::default())
            .expect("run");
        assert!(again == g);
    }

    #[test]
    fn t14_surface_and_field_queries() {
        let mut g = GeoDetail::from_polymesh(&primitive_cube(2.0));
        g.add_point(Vec3::new(3.0, 0.2, -0.3));
        let code = r#"
            @sd = surf_dist(@P);
            @sp = surf_prim(@P);
            vec3 q = surf_pos(@P);
            @qx = q.x; @qy = q.y; @qz = q.z;
            vec2 uv = surf_uv(@P);
            @uvs = uv.x + uv.y;
            @far = surf_prim(@P, 0.5);
            @f = field_sample("ramp", @P);
            vec3 gr = field_grad("ramp", @P);
            @gx = gr.x; @gy = gr.y; @gz = gr.z;
        "#;
        let c = CompiledWrangle::compile(code, AttrDomain::Point).expect("compile");
        let mut rt = WrangleRuntime::default();
        rt.fields.insert(
            "ramp".into(),
            DenseField::from_fn([-4.0; 3], 0.5, [17, 17, 17], |p| {
                2.0 * p.x - p.y + 0.25 * p.z
            }),
        );
        c.execute_with(&mut g, &WrangleEvalContext::default(), &rt)
            .expect("run");
        let i = g.point_count - 1;
        assert!((f32_attr(&g, AttrDomain::Point, "sd", i) - 2.0).abs() < 1e-5);
        let prim = f32_attr(&g, AttrDomain::Point, "sp", i) as usize;
        // The reported prim is the +X face: all its points have x = +1.
        if let GeoPrimKind::Polygon {
            vert_start,
            vert_count,
        } = g.primitives[prim]
        {
            for v in vert_start..vert_start + vert_count {
                assert!(
                    (g.point_position(g.vertex_point_ref(v as usize) as usize).x - 1.0).abs()
                        < 1e-6
                );
            }
        } else {
            panic!("expected polygon");
        }
        assert!((f32_attr(&g, AttrDomain::Point, "qx", i) - 1.0).abs() < 1e-6);
        assert!((f32_attr(&g, AttrDomain::Point, "qy", i) - 0.2).abs() < 1e-6);
        assert!((f32_attr(&g, AttrDomain::Point, "qz", i) + 0.3).abs() < 1e-6);
        assert!(f32_attr(&g, AttrDomain::Point, "uvs", i) <= 1.0 + 1e-6);
        assert_eq!(
            f32_attr(&g, AttrDomain::Point, "far", i),
            -1.0,
            "max_dist excludes"
        );
        let p = Vec3::new(3.0, 0.2, -0.3);
        assert!(
            (f32_attr(&g, AttrDomain::Point, "f", i) - (2.0 * p.x - p.y + 0.25 * p.z)).abs() < 1e-4
        );
        assert!((f32_attr(&g, AttrDomain::Point, "gx", i) - 2.0).abs() < 1e-2);
        assert!((f32_attr(&g, AttrDomain::Point, "gy", i) + 1.0).abs() < 1e-2);
        assert!((f32_attr(&g, AttrDomain::Point, "gz", i) - 0.25).abs() < 1e-2);
        // Unknown field: typed error.
        let bad = CompiledWrangle::compile("@f = field_sample(\"nope\", @P);", AttrDomain::Point)
            .expect("compile");
        assert_eq!(
            bad.execute(&mut g.clone(), &WrangleEvalContext::default()),
            Err(WrangleError::UnknownField("nope".into()))
        );
    }

    fn line_geo(n: usize) -> GeoDetail {
        let mut g = GeoDetail::new();
        for i in 0..n {
            g.add_point(Vec3::new(i as f32, 0.0, 0.0));
        }
        g
    }

    #[test]
    fn t14_geometry_building_is_ordered_and_reported() {
        let n = 2500; // spans three chunks
        let mut g = line_geo(n);
        let code = r#"
            int p = add_point(@P + vec3(0.0, 1.0, 0.0));
            add_line(@ptnum, p);
            set_point_attr("lift", p, @P.x * 2.0);
            if (@P.x > 2000.5) {
                remove_point(@ptnum);
            }
            if (@P.x < 0.5) {
                set_point_attr("lift", 1, 42.0);
            }
        "#;
        let c = CompiledWrangle::compile(code, AttrDomain::Point).expect("compile");
        let ws = c.writer_set();
        assert!(ws.adds_points && ws.adds_prims && ws.removes_points);
        assert!(ws.writes.contains(&(AttrDomain::Point, "lift".into())));
        let rep = c
            .execute_with(
                &mut g,
                &WrangleEvalContext::default(),
                &WrangleRuntime::default(),
            )
            .expect("run");
        let removed = n - 2001; // x = 2001 ..= 2499
        assert_eq!(rep.added_points, n);
        assert_eq!(rep.added_prims, n);
        assert_eq!(rep.removed_points, removed);
        // Each removed input point also takes its line with it.
        assert_eq!(rep.removed_prims, removed);
        assert_eq!(g.point_count, 2 * n - removed);
        assert_eq!(g.prim_count, n - removed);
        // New point for input i was created in element order: index n + i before compaction,
        // n - removed + i after it; its lift is 2 * i (point 1 is overwritten later: conflict).
        for i in [0usize, 7, 1999, 2000] {
            let new = n - removed + i;
            assert_eq!(g.point_position(new), Vec3::new(i as f32, 1.0, 0.0));
            assert_eq!(f32_attr(&g, AttrDomain::Point, "lift", new), 2.0 * i as f32);
        }
        assert_eq!(f32_attr(&g, AttrDomain::Point, "lift", 1), 42.0);
        assert_eq!(rep.write_conflicts, 0);
        // TopoDelta: removed inputs, surviving inputs keep their index, created points.
        use crate::topo_delta::TopoDomain;
        let d = rep.delta.domain(TopoDomain::Point).expect("point delta");
        assert_eq!(d.removed.len(), removed);
        assert_eq!(d.created.len(), n);
        assert_eq!(rep.delta.map_old(TopoDomain::Point, 2001), None);
        assert_eq!(rep.delta.map_old(TopoDomain::Point, 2000), Some(2000));
        assert!(d.modified.contains(&1));
        // Same program, same input: identical output.
        let mut again = line_geo(n);
        c.execute(&mut again, &WrangleEvalContext::default())
            .expect("run");
        assert!(again == g);
    }

    #[test]
    fn t14_typed_errors_and_budgets() {
        let ctx = WrangleEvalContext::default();
        let compile = |s: &str| CompiledWrangle::compile(s, AttrDomain::Point);
        assert!(matches!(
            compile("@a = near_ids(@P, 1.0, 4);"),
            Err(WrangleError::Type(_))
        ));
        assert!(matches!(
            compile("int[] a = 5;"),
            Err(WrangleError::Type(_))
        ));
        assert!(matches!(
            compile("int[] a = near_ids(@P, 1.0, 64);"),
            Err(WrangleError::Budget { .. })
        ));
        assert!(matches!(
            compile("int[] a = knn_ids(@P, 4); @x = a[4];"),
            Err(WrangleError::Type(_))
        ));
        assert!(matches!(
            compile("int[] a = knn_ids(@P, @n);"),
            Err(WrangleError::Type(_))
        ));
        assert!(matches!(
            compile("@x = field_sample(ramp, @P);"),
            Err(WrangleError::Arity(..))
        ));
        assert!(matches!(
            compile("float s = 0.0; for (int i = 0; i < 100; i += 1) { s += 1.0; } @s = s;"),
            Err(WrangleError::Budget { .. })
        ));
        // Budget overflow at run time is an error, not a panic.
        let c = compile("add_point(@P);").expect("compile");
        let rt = WrangleRuntime {
            budget: WrangleBudget {
                max_new_points: 3,
                ..WrangleBudget::default()
            },
            ..WrangleRuntime::default()
        };
        assert!(matches!(
            c.execute_with(&mut line_geo(10), &ctx, &rt),
            Err(WrangleError::Budget { .. })
        ));
        // Ids past the element count are typed errors; -1 is skipped and counted.
        let c = compile("set_point_attr(\"a\", 99999, 1.0);").expect("compile");
        assert!(matches!(
            c.execute(&mut line_geo(4), &ctx),
            Err(WrangleError::InvalidElement { .. })
        ));
        let c = compile("int[] a = near_ids(@P, 0.01, 2); set_point_attr(\"a\", a[1], 1.0);")
            .expect("compile");
        let rep = c
            .execute_with(&mut line_geo(4), &ctx, &WrangleRuntime::default())
            .expect("run");
        assert_eq!(rep.skipped_invalid, 4);
        // A prim handle used as a point id is rejected.
        let c = compile("int q = add_line(0, 1); set_point_attr(\"a\", q, 1.0);").expect("compile");
        assert!(matches!(
            c.execute(&mut line_geo(2), &ctx),
            Err(WrangleError::InvalidElement { .. })
        ));
        // Constant loops still unroll fully (and stay pure-free of spatial queries).
        let c = compile("float s = 0.0; for (int i = 0; i < 5; i += 1) { s += 2.0; } @s = s;")
            .expect("compile");
        let mut g = line_geo(3);
        c.execute(&mut g, &ctx).expect("run");
        assert_eq!(f32_attr(&g, AttrDomain::Point, "s", 2), 10.0);
        // A write in one branch only stays inside that branch.
        let c = compile("if (@P.x > 0.5) { @flag = 7.0; }").expect("compile");
        let mut g = line_geo(3);
        c.execute(&mut g, &ctx).expect("run");
        assert_eq!(f32_attr(&g, AttrDomain::Point, "flag", 0), 0.0);
        assert_eq!(f32_attr(&g, AttrDomain::Point, "flag", 1), 7.0);
    }

    #[test]
    fn t14_manifest_declares_writer_sets_and_topology() {
        use crate::sop_dag::SopOp;
        use crate::sop_manifest::{AttrAccess, AttrName, Halo, TopologyEffect};
        let op = SopOp::AttrWrangle {
            domain: AttrDomain::Point,
            code: "int p = add_point(@P); set_prim_attr(\"tag\", 0, 1.0); remove_prim(0);".into(),
        };
        let m = op.manifest();
        assert_eq!(m.topology, TopologyEffect::Removes);
        assert!(m.emits_topo_delta);
        assert!(m.writes.contains(&AttrAccess {
            domain: AttrDomain::Primitive,
            name: AttrName::Named("tag".into())
        }));
        assert!(m.writes_attr(AttrDomain::Point, "P"));
        let pure = SopOp::AttrWrangle {
            domain: AttrDomain::Point,
            code: "@P.y += 1.0;".into(),
        };
        let pm = pure.manifest();
        assert_eq!(pm.topology, TopologyEffect::None);
        assert!(!pm.emits_topo_delta);
        assert_eq!(pm.halo, Halo::None);
        let near = SopOp::AttrWrangle {
            domain: AttrDomain::Point,
            code: "int[] a = near_ids(@P, 1.0, 4); @n = len(a);".into(),
        };
        assert_eq!(near.manifest().halo, Halo::Global);
    }
}
