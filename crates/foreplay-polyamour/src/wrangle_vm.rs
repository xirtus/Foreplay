// SPDX-License-Identifier: MPL-2.0
//! Deterministic VEX-Inspired Wrangle VM, E-Graph Equality Saturation Optimizer (`M-003`),
//! Chunked `PAGE_SIZE=1024` CPU Evaluator, Verified WGSL Emitter, and Reverse-Mode Autodiff
//! (`foreplay-polyamour::wrangle_vm`).
//!
//! Licensed under `MPL-2.0`.

use crate::geo_detail::{AttrColumn, AttrDomain, AttrInterpRule, AttrType, GeoDetail, PAGE_SIZE};
use crate::wrangle_exec::{
    BlockPlan, BuiltPageSet, ExecEnv, IrLoop, RegArena, StorePlan, TILE_SIZE, backward, emit_wgsl,
    eval_block_plan, forward,
};
use crate::wrangle_geo::{
    GeoCmd, MAX_ARRAY_CAP, PointGrid, SurfaceIndex, WrangleBudget, WrangleReport, WrangleRuntime,
    apply_geo_cmds,
};
use crate::wrangle_math::{self as wm, Fn1, Fn2};
use bevy_math::Vec3;
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};
use std::sync::OnceLock;
use thiserror::Error;

/// Largest unroll count of a `for` loop. Longer or data-dependent loops run as native loops.
pub const MAX_UNROLL: usize = 32;
/// Largest number of loop bodies that nested unrolling may produce.
const MAX_UNROLL_NESTED: usize = 64;
/// A constant loop longer than this is refused when compiling.
pub const MAX_STATIC_LOOP: usize = 1_000_000;
/// Name of the "returned" flag inside a function or program (`#` cannot appear in source).
const RET: &str = "#ret";
const RETVAL: &str = "#retval";

/// Errors returned during wrangle parsing, compilation, or execution.
#[derive(Clone, Debug, Error, PartialEq, Eq)]
pub enum WrangleError {
    #[error("syntax error at token {pos}: {msg}")]
    Syntax { pos: usize, msg: String },
    #[error("unknown function {0}")]
    UnknownFunction(String),
    #[error("type/arity error for '{0}': {1}")]
    Arity(String, String),
    #[error("unknown attribute or parameter {0}")]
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
    /// Remainder with the sign of the dividend.
    Rem,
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
    /// `for`, `while`, `do` and `foreach` all become this.
    For {
        init: Vec<Stmt>,
        cond: Expr,
        step: Vec<Stmt>,
        body: Vec<Stmt>,
    },
    /// `{ .. }` with its own scope.
    Block(Vec<Stmt>),
    /// Several declarations in one statement (`int i, j = 2;`), no scope of its own.
    Group(Vec<Stmt>),
    Break,
    Continue,
    Return(Option<Expr>),
    /// Function definition; `ret` is `None` for `void`.
    Function {
        name: String,
        params: Vec<(ValType, String)>,
        ret: Option<ValType>,
        body: Vec<Stmt>,
    },
    /// Source position of the next statement, for error messages.
    At {
        line: u32,
        col: u32,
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
    Percent,
    Not,
    Question,
    Colon,
    PlusPlus,
    MinusMinus,
    PercentEq,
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

/// One-based line and column of a byte offset.
fn line_col(src: &str, at: usize) -> (u32, u32) {
    let head = &src.as_bytes()[..at.min(src.len())];
    let line = head.iter().filter(|&&b| b == b'\n').count() + 1;
    let col = head.iter().rev().take_while(|&&b| b != b'\n').count() + 1;
    (line as u32, col as u32)
}

/// Tokens plus the byte offset each one starts at.
fn tokenize(src: &str) -> Result<(Vec<Tok>, Vec<usize>), WrangleError> {
    let bytes = src.as_bytes();
    let mut i = 0;
    let mut out: Vec<Tok> = Vec::new();
    let mut at: Vec<usize> = Vec::new();
    let mut token_start = 0;
    while i < bytes.len() {
        at.resize(out.len(), token_start);
        token_start = i;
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
            // Exponent (`1e-5`) and the optional `f` suffix.
            if i < bytes.len() && matches!(bytes[i], b'e' | b'E') {
                let sign = usize::from(matches!(bytes.get(i + 1), Some(b'+' | b'-')));
                if bytes.get(i + 1 + sign).is_some_and(u8::is_ascii_digit) {
                    has_dot = true;
                    i += 1 + sign;
                    while i < bytes.len() && bytes[i].is_ascii_digit() {
                        i += 1;
                    }
                }
            }
            let slice = &src[start..i];
            if i < bytes.len()
                && bytes[i] == b'f'
                && !bytes
                    .get(i + 1)
                    .is_some_and(|b| b.is_ascii_alphanumeric() || *b == b'_' || *b == b'@')
            {
                has_dot = true;
                i += 1;
            }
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
            "++" => Some(Tok::PlusPlus),
            "--" => Some(Tok::MinusMinus),
            "%=" => Some(Tok::PercentEq),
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
            '%' => Tok::Percent,
            '!' => Tok::Not,
            '?' => Tok::Question,
            ':' => Tok::Colon,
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
            '^' => {
                return Err(WrangleError::Syntax {
                    pos: i,
                    msg: "'^' is not an operator; use pow(a, b)".into(),
                });
            }
            _ => {
                return Err(WrangleError::Syntax {
                    pos: i,
                    msg: format!(
                        "unexpected char '{}'",
                        src.get(i..).and_then(|t| t.chars().next()).unwrap_or(c)
                    ),
                });
            }
        };
        out.push(one_tok);
        i += 1;
    }
    at.resize(out.len(), token_start);
    out.push(Tok::Eof);
    at.push(src.len());
    Ok((out, at))
}

struct Parser {
    toks: Vec<Tok>,
    /// Line and column per token.
    spans: Vec<(u32, u32)>,
    pos: usize,
    /// Counter for compiler-made names.
    temps: usize,
}

impl Parser {
    fn new(toks: Vec<Tok>, spans: Vec<(u32, u32)>) -> Self {
        Self {
            toks,
            spans,
            pos: 0,
            temps: 0,
        }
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

    fn syntax<T>(&self, msg: impl Into<String>) -> Result<T, WrangleError> {
        Err(WrangleError::Syntax {
            pos: self.pos,
            msg: msg.into(),
        })
    }

    fn eat(&mut self, t: &Tok) -> bool {
        let hit = self.peek() == t;
        if hit {
            self.bump();
        }
        hit
    }

    fn eat_word(&mut self, w: &str) -> bool {
        let hit = matches!(self.peek(), Tok::Ident(k) if k == w);
        if hit {
            self.bump();
        }
        hit
    }

    fn ident(&mut self, what: &str) -> Result<String, WrangleError> {
        match self.peek().clone() {
            Tok::Ident(n) => {
                self.bump();
                Ok(n)
            }
            other => self.syntax(format!("expected {what}, got {other:?}")),
        }
    }

    fn temp(&mut self, what: &str) -> String {
        self.temps += 1;
        format!("#{what}{}", self.temps)
    }

    fn marker(&self) -> Stmt {
        let (line, col) = self.spans.get(self.pos).copied().unwrap_or((0, 0));
        Stmt::At { line, col }
    }

    fn parse_program(&mut self) -> Result<Vec<Stmt>, WrangleError> {
        let mut stmts = Vec::new();
        while *self.peek() != Tok::Eof {
            stmts.push(self.marker());
            let saved = self.pos;
            if let Some(f) = self.parse_function()? {
                stmts.push(f);
                continue;
            }
            self.pos = saved;
            stmts.push(self.parse_stmt()?);
        }
        Ok(stmts)
    }

    /// `type name(type a; type b) { .. }`; `None` when the tokens are something else.
    fn parse_function(&mut self) -> Result<Option<Stmt>, WrangleError> {
        self.eat_word("function");
        let ret = if self.eat_word("void") {
            None
        } else {
            match self.parse_type() {
                Some(t) => Some(t),
                None => return Ok(None),
            }
        };
        let Tok::Ident(name) = self.bump() else {
            return Ok(None);
        };
        if !self.eat(&Tok::LParen) {
            return Ok(None);
        }
        let mut params = Vec::new();
        let mut ty = None;
        while !self.eat(&Tok::RParen) {
            // `float a, b; int c`: a name without a type repeats the last one.
            ty = self.parse_type().or(ty);
            let Some(t) = ty else {
                return self.syntax(format!("parameter of '{name}' needs a type"));
            };
            params.push((t, self.ident("a parameter name")?));
            if !self.eat(&Tok::Semi) {
                self.eat(&Tok::Comma);
            }
        }
        let body = self.parse_block()?;
        Ok(Some(Stmt::Function {
            name,
            params,
            ret,
            body,
        }))
    }

    /// A type name (with optional `[]`), consumed only when it is one.
    fn parse_type(&mut self) -> Option<ValType> {
        let Tok::Ident(t) = self.peek() else {
            return None;
        };
        let ty = match t.as_str() {
            "float" => ValType::F32,
            "int" => ValType::I32,
            "vec2" | "vector2" => ValType::Vec2,
            "vec3" | "vector" => ValType::Vec3,
            "vec4" | "vector4" => ValType::Vec4,
            _ => return None,
        };
        let next = |k: usize| self.toks.get(self.pos + k);
        // `int(x)` and `vec3(..)` are calls, not declarations.
        if matches!(next(1), Some(Tok::LParen)) {
            return None;
        }
        let array = ty == ValType::I32
            && matches!(
                (next(1), next(2)),
                (Some(Tok::LBracket), Some(Tok::RBracket))
            );
        self.bump();
        if array {
            self.pos += 2;
            return Some(ValType::IntArray(0));
        }
        Some(ty)
    }

    fn parse_stmt(&mut self) -> Result<Stmt, WrangleError> {
        if *self.peek() == Tok::LBrace {
            return Ok(Stmt::Block(self.parse_block()?));
        }
        if self.eat(&Tok::Semi) {
            return Ok(Stmt::Group(Vec::new()));
        }
        if self.eat_word("if") {
            self.expect(&Tok::LParen)?;
            let cond = self.parse_expr()?;
            self.expect(&Tok::RParen)?;
            let then_body = self.parse_body()?;
            let else_body = if self.eat_word("else") {
                self.parse_body()?
            } else {
                Vec::new()
            };
            return Ok(Stmt::If {
                cond,
                then_body,
                else_body,
            });
        }
        if self.eat_word("for") {
            self.expect(&Tok::LParen)?;
            let init = self.parse_list(&Tok::Semi)?;
            let cond = if *self.peek() == Tok::Semi {
                Expr::Int(1)
            } else {
                self.parse_expr()?
            };
            self.expect(&Tok::Semi)?;
            let step = self.parse_list(&Tok::RParen)?;
            let body = self.parse_body()?;
            return Ok(Stmt::For {
                init,
                cond,
                step,
                body,
            });
        }
        if self.eat_word("while") {
            self.expect(&Tok::LParen)?;
            let cond = self.parse_expr()?;
            self.expect(&Tok::RParen)?;
            let body = self.parse_body()?;
            return Ok(Stmt::For {
                init: Vec::new(),
                cond,
                step: Vec::new(),
                body,
            });
        }
        if self.eat_word("do") {
            let body = self.parse_body()?;
            if !self.eat_word("while") {
                return self.syntax("expected 'while' after a 'do' body");
            }
            self.expect(&Tok::LParen)?;
            let cond = self.parse_expr()?;
            self.expect(&Tok::RParen)?;
            self.eat(&Tok::Semi);
            let first = self.temp("first");
            let var = || Box::new(Expr::Var(first.clone()));
            return Ok(Stmt::For {
                init: vec![Stmt::VarDecl {
                    ty: ValType::I32,
                    name: first.clone(),
                    init: Expr::Int(1),
                }],
                cond: Expr::Binary(BinOp::Or, var(), Box::new(cond)),
                step: vec![Stmt::AssignVar {
                    name: first.clone(),
                    swizzle: None,
                    rhs: Expr::Int(0),
                }],
                body,
            });
        }
        if self.eat_word("foreach") {
            return self.parse_foreach();
        }
        let s = if self.eat_word("break") {
            Stmt::Break
        } else if self.eat_word("continue") {
            Stmt::Continue
        } else if self.eat_word("return") {
            if matches!(self.peek(), Tok::Semi | Tok::RBrace | Tok::Eof) {
                Stmt::Return(None)
            } else {
                Stmt::Return(Some(self.parse_expr()?))
            }
        } else {
            self.parse_simple_stmt()?
        };
        if !self.eat(&Tok::Semi) && !matches!(self.peek(), Tok::RBrace | Tok::Eof) {
            // Statements always end at `;`. Old sources could leave it out before a new
            // statement, which stays legal when the next token cannot continue this one.
            if !matches!(
                self.peek(),
                Tok::Ident(_) | Tok::Attr { .. } | Tok::Param(_)
            ) {
                let got = self.peek().clone();
                return self.syntax(format!("expected ';', got {got:?}"));
            }
        }
        Ok(s)
    }

    /// `foreach (int x; array)` or `foreach (int i; int x; array)`.
    fn parse_foreach(&mut self) -> Result<Stmt, WrangleError> {
        self.expect(&Tok::LParen)?;
        let mut names = Vec::new();
        loop {
            let saved = self.pos;
            self.parse_type();
            if let Tok::Ident(n) = self.bump()
                && matches!(self.peek(), Tok::Semi | Tok::Comma)
                && names.len() < 2
            {
                self.bump();
                names.push(n);
            } else {
                self.pos = saved;
                break;
            }
        }
        let array = self.parse_expr()?;
        self.expect(&Tok::RParen)?;
        let Some(item) = names.pop() else {
            return self.syntax("foreach needs `(int item; array)`");
        };
        let index = names.pop().unwrap_or_else(|| self.temp("i"));
        let arr = self.temp("arr");
        let var = |n: &str| Expr::Var(n.to_string());
        let mut body = vec![Stmt::VarDecl {
            ty: ValType::I32,
            name: item,
            init: Expr::Call("__index".into(), vec![var(&arr), var(&index)]),
        }];
        body.extend(self.parse_body()?);
        Ok(Stmt::For {
            init: vec![
                Stmt::VarDecl {
                    ty: ValType::IntArray(0),
                    name: arr.clone(),
                    init: array,
                },
                Stmt::VarDecl {
                    ty: ValType::I32,
                    name: index.clone(),
                    init: Expr::Int(0),
                },
            ],
            cond: Expr::Binary(
                BinOp::Lt,
                Box::new(var(&index)),
                Box::new(Expr::Call("len".into(), vec![var(&arr)])),
            ),
            step: vec![Stmt::AssignVar {
                name: index.clone(),
                swizzle: None,
                rhs: Expr::Binary(BinOp::Add, Box::new(var(&index)), Box::new(Expr::Int(1))),
            }],
            body,
        })
    }

    /// Comma-separated simple statements up to and including `end`.
    fn parse_list(&mut self, end: &Tok) -> Result<Vec<Stmt>, WrangleError> {
        let mut out = Vec::new();
        while !self.eat(end) {
            out.push(self.parse_simple_stmt()?);
            if !self.eat(&Tok::Comma) {
                self.expect(end)?;
                break;
            }
        }
        Ok(out)
    }

    /// A block, or one statement without braces.
    fn parse_body(&mut self) -> Result<Vec<Stmt>, WrangleError> {
        if *self.peek() == Tok::LBrace {
            return self.parse_block();
        }
        Ok(vec![self.marker(), self.parse_stmt()?])
    }

    fn parse_block(&mut self) -> Result<Vec<Stmt>, WrangleError> {
        self.expect(&Tok::LBrace)?;
        let mut out = Vec::new();
        while *self.peek() != Tok::RBrace && *self.peek() != Tok::Eof {
            out.push(self.marker());
            out.push(self.parse_stmt()?);
        }
        self.expect(&Tok::RBrace)?;
        Ok(out)
    }

    fn parse_simple_stmt(&mut self) -> Result<Stmt, WrangleError> {
        // Declarations: `float x = ..`, `vec3 p`, `int i, j = 2`.
        if let Some(ty) = self.parse_type() {
            let mut decls = Vec::new();
            loop {
                let name = self.ident("a variable name")?;
                let init = if self.eat(&Tok::Eq) {
                    self.parse_expr()?
                } else if ty.is_array() {
                    return self.syntax(format!("array '{name}' needs an initialiser"));
                } else {
                    Expr::Int(0)
                };
                decls.push(Stmt::VarDecl { ty, name, init });
                // `int i, j`: a comma followed by a name (a type would start a new list item).
                if *self.peek() == Tok::Comma
                    && matches!(self.toks.get(self.pos + 1), Some(Tok::Ident(_)))
                {
                    self.bump();
                    continue;
                }
                break;
            }
            return Ok(if decls.len() == 1 {
                decls.remove(0)
            } else {
                Stmt::Group(decls)
            });
        }

        // `++x` / `--x`
        let prefix = match self.peek() {
            Tok::PlusPlus => Some(BinOp::Add),
            Tok::MinusMinus => Some(BinOp::Sub),
            _ => None,
        };
        if prefix.is_some() {
            self.bump();
        }
        let start = self.pos;
        let target = self.peek().clone();
        if matches!(target, Tok::Attr { .. } | Tok::Ident(_)) {
            self.bump();
            let mut swizzle = None;
            if *self.peek() == Tok::Dot {
                self.bump();
                match self.bump() {
                    Tok::Ident(sw) => swizzle = Some(sw),
                    other => return self.syntax(format!("expected a component, got {other:?}")),
                }
            } else if let (Tok::LBracket, Some(Tok::Int(k)), Some(Tok::RBracket)) = (
                self.peek().clone(),
                self.toks.get(self.pos + 1).cloned(),
                self.toks.get(self.pos + 2),
            ) && let Some(c) = usize::try_from(k)
                .ok()
                .and_then(|k| ["x", "y", "z", "w"].get(k))
            {
                self.pos += 3;
                swizzle = Some((*c).to_string());
            }
            let base = match &target {
                Tok::Attr { name, hint } => Expr::Attr(AttrRef {
                    name: name.clone(),
                    type_hint: *hint,
                }),
                Tok::Ident(n) => Expr::Var(n.clone()),
                _ => Expr::Int(0),
            };
            let lhs = match &swizzle {
                Some(sw) => Expr::Swizzle(Box::new(base), sw.clone()),
                None => base,
            };
            let compound = match (prefix, self.peek()) {
                (Some(op), _) => Some((op, true)),
                (_, Tok::PlusPlus) => Some((BinOp::Add, true)),
                (_, Tok::MinusMinus) => Some((BinOp::Sub, true)),
                (_, Tok::PlusEq) => Some((BinOp::Add, false)),
                (_, Tok::MinusEq) => Some((BinOp::Sub, false)),
                (_, Tok::StarEq) => Some((BinOp::Mul, false)),
                (_, Tok::SlashEq) => Some((BinOp::Div, false)),
                (_, Tok::PercentEq) => Some((BinOp::Rem, false)),
                _ => None,
            };
            let rhs = match compound {
                Some((op, one)) => {
                    if prefix.is_none() {
                        self.bump();
                    }
                    let r = if one {
                        Expr::Int(1)
                    } else {
                        self.parse_expr()?
                    };
                    Some(Expr::Binary(op, Box::new(lhs), Box::new(r)))
                }
                None if self.eat(&Tok::Eq) => Some(self.parse_expr()?),
                None => None,
            };
            match (target, rhs) {
                (Tok::Attr { name, hint }, Some(rhs)) => {
                    return Ok(Stmt::AssignAttr {
                        attr: AttrRef {
                            name,
                            type_hint: hint,
                        },
                        swizzle,
                        rhs,
                    });
                }
                (Tok::Ident(name), Some(rhs)) => {
                    return Ok(Stmt::AssignVar { name, swizzle, rhs });
                }
                (Tok::Attr { .. }, None) => {
                    let got = self.peek().clone();
                    return self.syntax(format!("expected an assignment, got {got:?}"));
                }
                _ => self.pos = start,
            }
        } else if prefix.is_some() {
            return self.syntax("'++' and '--' need a variable or attribute");
        }
        Ok(Stmt::ExprStmt(self.parse_expr()?))
    }

    fn parse_expr(&mut self) -> Result<Expr, WrangleError> {
        let c = self.parse_or()?;
        if matches!(self.peek(), Tok::PlusPlus | Tok::MinusMinus) {
            return self.syntax("'++' and '--' are statements; write them on their own line");
        }
        if !self.eat(&Tok::Question) {
            return Ok(c);
        }
        let a = self.parse_expr()?;
        self.expect(&Tok::Colon)?;
        let b = self.parse_expr()?;
        Ok(Expr::Call("__cond".into(), vec![c, a, b]))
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
                Tok::Percent => BinOp::Rem,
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
        if *self.peek() == Tok::Not {
            self.bump();
            let inner = self.parse_unary()?;
            return Ok(Expr::Call("__not".into(), vec![inner]));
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
            // Vector literal `{x, y, z}`.
            Tok::LBrace => {
                let mut args = vec![self.parse_expr()?];
                while *self.peek() == Tok::Comma {
                    self.bump();
                    args.push(self.parse_expr()?);
                }
                self.expect(&Tok::RBrace)?;
                Ok(Expr::Call("__vec".into(), args))
            }
            other => {
                self.pos = self.pos.saturating_sub(1);
                self.syntax(format!("unexpected token {other:?}"))
            }
        }
    }
}

pub fn parse_wrangle(src: &str) -> Result<Vec<Stmt>, WrangleError> {
    let locate = |e: WrangleError, (line, col): (u32, u32)| match e {
        WrangleError::Syntax { pos, msg } => WrangleError::Syntax {
            pos,
            msg: format!("line {line}, column {col}: {msg}"),
        },
        other => other,
    };
    let (toks, at) = tokenize(src).map_err(|e| {
        let pos = match &e {
            WrangleError::Syntax { pos, .. } => *pos,
            _ => 0,
        };
        locate(e, line_col(src, pos))
    })?;
    let spans: Vec<(u32, u32)> = at.iter().map(|&a| line_col(src, a)).collect();
    let mut parser = Parser::new(toks, spans);
    parser.parse_program().map_err(|e| {
        let i = parser.pos.min(parser.spans.len() - 1);
        locate(e, parser.spans[i])
    })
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
    Fn1(Fn1, EId),
    Fn2(Fn2, EId, EId),
    /// One lane of a hash of the seed bits.
    Rand(u8, Vec<EId>),
    /// Value handed to a loop body (carried or captured).
    Slot(u32),
    /// Carried value `lane` after native loop `id`; args are its slots on entry.
    LoopOut {
        id: u32,
        lane: u32,
        args: Vec<EId>,
    },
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
    /// `prim_attr("name", id)`; args `[id]`.
    PrimAttr { name: String, lane: u8 },
    /// `detail_attr("name")`; no args.
    DetailAttr { name: String, lane: u8 },
    /// `prim_points(prim)`; args `[prim]`, slot layout of [`Self::NearIds`].
    PrimPoints { cap: u8, slot: u8 },
    /// `neighbours(point)`: points joined by a polygon edge, ascending; args `[point]`.
    Neighbours { cap: u8, slot: u8 },
}

impl SpatialOp {
    /// Lane of the query row this op reads.
    pub(crate) fn row_lane(&self) -> usize {
        match self {
            Self::NearIds { slot, .. }
            | Self::KnnIds { slot, .. }
            | Self::PrimPoints { slot, .. }
            | Self::Neighbours { slot, .. } => *slot as usize,
            Self::Surface { lane } => *lane as usize,
            _ => 0,
        }
    }

    /// Query-cache key: ops with the same key and argument registers share one query.
    pub(crate) fn cache_key(&self) -> Option<(u8, u8)> {
        match self {
            Self::NearIds { cap, .. } => Some((0, *cap)),
            Self::KnnIds { k, .. } => Some((1, *k)),
            Self::Surface { .. } => Some((2, 0)),
            Self::PrimPoints { cap, .. } => Some((3, *cap)),
            Self::Neighbours { cap, .. } => Some((4, *cap)),
            _ => None,
        }
    }
}

impl ENode {
    fn children(&self) -> Vec<EId> {
        if let Self::Spatial(_, args) | Self::Rand(_, args) | Self::LoopOut { args, .. } = self {
            return args.clone();
        }
        match *self {
            Self::Const(_)
            | Self::InputAttr { .. }
            | Self::InputParam(_)
            | Self::Builtin(_)
            | Self::Slot(_) => Vec::new(),
            Self::Neg(a)
            | Self::Sin(a)
            | Self::Cos(a)
            | Self::Sqrt(a)
            | Self::Abs(a)
            | Self::Fn1(_, a) => vec![a],
            Self::Fn2(_, a, b) => vec![a, b],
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
            Self::Spatial(..) | Self::Rand(..) | Self::LoopOut { .. } => Vec::new(),
        }
    }

    fn map_children(&self, mut f: impl FnMut(EId) -> EId) -> Self {
        match self {
            Self::Const(_)
            | Self::InputAttr { .. }
            | Self::InputParam(_)
            | Self::Builtin(_)
            | Self::Slot(_) => self.clone(),
            Self::Fn1(k, a) => Self::Fn1(*k, f(*a)),
            Self::Fn2(k, a, b) => Self::Fn2(*k, f(*a), f(*b)),
            Self::Rand(lane, args) => Self::Rand(*lane, args.iter().map(|a| f(*a)).collect()),
            Self::LoopOut { id, lane, args } => Self::LoopOut {
                id: *id,
                lane: *lane,
                args: args.iter().map(|a| f(*a)).collect(),
            },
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
            Self::Const(_)
            | Self::InputAttr { .. }
            | Self::InputParam(_)
            | Self::Builtin(_)
            | Self::Slot(_) => 1,
            Self::Fn1(_, _) => 8,
            Self::Fn2(_, _, _) | Self::Rand(..) => 12,
            Self::LoopOut { .. } => 64,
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

    /// Slot number of a class made from [`ENode::Slot`].
    fn slot_of(&self, id: EId) -> Option<u32> {
        let nodes = &self.classes.get(&self.find(id).0)?.nodes;
        nodes.iter().find_map(|n| match n {
            ENode::Slot(s) => Some(*s),
            _ => None,
        })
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
            ENode::Clamp(x, lo, hi) => wm::clamp(c(x)?, c(lo)?, c(hi)?),
            ENode::Fn1(f, a) => f.eval(c(a)?),
            ENode::Fn2(f, a, b) => f.eval(c(a)?, c(b)?),
            ENode::CmpLt(a, b) => f32::from(u8::from(c(a)? < c(b)?)),
            ENode::Select(k, t, f) => {
                if c(k)? != 0.0 {
                    c(t)?
                } else {
                    c(f)?
                }
            }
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

    /// Node limit for [`Self::saturate`]: room to rewrite, in proportion to the program, so that
    /// compile time stays near linear for long wrangles.
    fn node_budget(&self) -> usize {
        (2048 + 4 * self.parents.len()).min(16_384)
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
    LoadAttr {
        name: String,
        lane: u8,
    },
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
    Spatial {
        op: SpatialOp,
        args: Vec<usize>,
    },
    Fn1(Fn1, usize),
    Fn2(Fn2, usize, usize),
    Rand {
        lane: u8,
        seed: Vec<usize>,
    },
    /// Slot read inside a loop body.
    Slot(usize),
    /// Native loop; `args` are the slots on entry (carried first).
    Loop {
        body: Box<IrLoop>,
        args: Vec<usize>,
    },
    /// Carried slot `lane` after the loop in register `of`.
    LoopOut {
        of: usize,
        lane: usize,
    },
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
    /// Reached when an unrolled loop with geometry ops wants more than [`MAX_UNROLL`] rounds.
    LoopLimit { line: u32 },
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
        self.execute_inner(geo, ctx, &WrangleRuntime::default(), false)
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
        let mut todo: Vec<&IrInstr> = self.ir.instrs.iter().collect();
        while let Some(i) = todo.pop() {
            match i {
                IrInstr::Loop { body, .. } => todo.extend(&body.instrs),
                IrInstr::LoadAttr { name, .. } => {
                    w.reads.insert((self.domain, name.clone()));
                }
                IrInstr::Spatial {
                    op: SpatialOp::PointAttr { name, .. },
                    ..
                } => {
                    w.reads.insert((AttrDomain::Point, name.clone()));
                }
                IrInstr::Spatial {
                    op: SpatialOp::PrimAttr { name, .. },
                    ..
                } => {
                    w.reads.insert((AttrDomain::Primitive, name.clone()));
                }
                IrInstr::Spatial {
                    op: SpatialOp::DetailAttr { name, .. },
                    ..
                } => {
                    w.reads.insert((AttrDomain::Detail, name.clone()));
                }
                IrInstr::Spatial {
                    op: SpatialOp::PrimPoints { .. } | SpatialOp::Neighbours { .. },
                    ..
                } => {
                    w.reads.insert((AttrDomain::Vertex, "point_ref".into()));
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
                GeoOpKind::LoopLimit { .. } => {}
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
        self.execute_inner(geo, ctx, rt, true)
    }

    fn execute_inner(
        &self,
        geo: &mut GeoDetail,
        ctx: &WrangleEvalContext,
        rt: &WrangleRuntime,
        collect_report: bool,
    ) -> Result<WrangleReport, WrangleError> {
        let len = geo.domain_len(self.domain);
        let mut report = WrangleReport::default();
        if len == 0 || (self.ir.stores.is_empty() && self.ir.geo_ops.is_empty()) {
            return Ok(report);
        }

        // Ensure target attribute columns exist before chunk evaluation.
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

        // Frozen input: every read sees the state before this wrangle ran.
        let snapshot = geo.clone();
        let env = ExecEnv::new(&snapshot, self.domain, ctx, rt);
        if collect_report {
            report.missing_attrs = self.missing_attrs(&snapshot);
        }

        // Collect all live root SSA registers (stored lanes + deferred geo_ops arguments/guards).
        let mut roots: Vec<usize> = Vec::with_capacity(self.ir.stores.len());
        for st in &self.ir.stores {
            roots.push(st.ssa_idx);
        }
        let mut geo_root_ssa: Vec<usize> = Vec::new();
        let mut geo_root_pos: Vec<usize> = Vec::new();
        if !self.ir.geo_ops.is_empty() {
            geo_root_pos.resize(self.ir.instrs.len(), usize::MAX);
            for op in &self.ir.geo_ops {
                for &r in op.args.iter().chain(&op.guard) {
                    if geo_root_pos[r] == usize::MAX {
                        geo_root_pos[r] = geo_root_ssa.len();
                        geo_root_ssa.push(r);
                        roots.push(r);
                    }
                }
            }
        }

        let plan = BlockPlan::build(&self.ir.instrs, &roots, None, &env);
        let store_plan = StorePlan::build(&self.ir.stores, &plan.phys_of_ssa, &snapshot, self.domain);
        let tile_size = len.clamp(1, TILE_SIZE);
        let num_pages = len.div_ceil(PAGE_SIZE);

        if self.ir.geo_ops.is_empty() {
            // Pure element-wise fast path: evaluate & pack AttrPages in parallel using reusable
            // per-worker L1d-hot RegArenas, then move finalized pages directly into `geo`.
            let eval_page =
                |(arena, steps): &mut (RegArena, Vec<u32>), pi: usize| -> Result<BuiltPageSet, WrangleError> {
                    let page_len = (len - pi * PAGE_SIZE).min(PAGE_SIZE);
                    let mut scratch = store_plan.init_page(pi, page_len);
                    let mut local = 0;
                    while local < page_len {
                        let cnt = tile_size.min(page_len - local);
                        steps[..cnt].fill(0);
                        eval_block_plan(&env, &plan, arena, &[], steps, pi, local, cnt, false)?;
                        store_plan.scatter_tile(&mut scratch, arena, local, cnt);
                        local += cnt;
                    }
                    Ok(store_plan.finalize_page(pi, scratch))
                };

            let built_pages: Vec<BuiltPageSet> = if num_pages == 1 {
                let mut state = (RegArena::new(&plan, tile_size), vec![0u32; tile_size]);
                vec![eval_page(&mut state, 0)?]
            } else {
                // Collect per-page Results first so error selection is deterministic in ascending
                // page order regardless of Rayon thread count.
                let results: Vec<Result<BuiltPageSet, WrangleError>> = (0..num_pages)
                    .into_par_iter()
                    .map_init(
                        || (RegArena::new(&plan, tile_size), vec![0u32; tile_size]),
                        eval_page,
                    )
                    .collect();
                let mut pages = Vec::with_capacity(num_pages);
                for res in results {
                    pages.push(res?);
                }
                pages
            };
            store_plan.commit_pages(geo, self.domain, len, built_pages);
            report.bad_index_reads = env.bad_index.into_inner();
            return Ok(report);
        }

        // Element-wise evaluation + deferred geometry ops (applied in strict element order).
        let geo_root_phys: Vec<usize> = geo_root_ssa
            .iter()
            .map(|&r| plan.phys_of_ssa[r])
            .collect();
        let mut cmds: Vec<GeoCmd> = Vec::new();
        let mut next_pt = snapshot.point_count as u64;
        let mut next_prim = snapshot.prim_count as u64;
        let (mut n_add_pts, mut n_add_prims, mut n_rm, mut n_writes) =
            (0usize, 0usize, 0usize, 0usize);
        let mut handles: Vec<Option<u32>> = vec![None; self.ir.geo_ops.len()];
        let mut all_built_pages: Vec<BuiltPageSet> = Vec::with_capacity(num_pages);

        type GeoPageOut = (BuiltPageSet, Vec<Vec<f32>>);
        let eval_page_geo = |(arena, steps): &mut (RegArena, Vec<u32>),
                             pi: usize|
         -> Result<GeoPageOut, WrangleError> {
            let page_len = (len - pi * PAGE_SIZE).min(PAGE_SIZE);
            let mut scratch = store_plan.init_page(pi, page_len);
            let mut geo_vals: Vec<Vec<f32>> =
                (0..geo_root_phys.len()).map(|_| vec![0.0; page_len]).collect();
            let mut local = 0;
            while local < page_len {
                let cnt = tile_size.min(page_len - local);
                steps[..cnt].fill(0);
                eval_block_plan(&env, &plan, arena, &[], steps, pi, local, cnt, false)?;
                store_plan.scatter_tile(&mut scratch, arena, local, cnt);
                for (gi, &p) in geo_root_phys.iter().enumerate() {
                    geo_vals[gi][local..local + cnt].copy_from_slice(arena.reg_slice(p, cnt));
                }
                local += cnt;
            }
            Ok((store_plan.finalize_page(pi, scratch), geo_vals))
        };

        let page_indices: Vec<usize> = (0..num_pages).collect();
        for batch in page_indices.chunks(64) {
            let done: Vec<Result<GeoPageOut, WrangleError>> = if batch.len() == 1 {
                let mut state = (RegArena::new(&plan, tile_size), vec![0u32; tile_size]);
                vec![eval_page_geo(&mut state, batch[0])]
            } else {
                batch
                    .par_iter()
                    .map_init(
                        || (RegArena::new(&plan, tile_size), vec![0u32; tile_size]),
                        |state, &pi| eval_page_geo(state, pi),
                    )
                    .collect()
            };
            for (&pi, item) in batch.iter().zip(done) {
                let (built, geo_vals) = item?;
                all_built_pages.push(built);
                let start = pi * PAGE_SIZE;
                let count = PAGE_SIZE.min(len - start);

                // Deferred geometry ops, element order then op order.
                #[allow(clippy::needless_range_loop)]
                for k in 0..count {
                    handles.fill(None);
                    for (oi, op) in self.ir.geo_ops.iter().enumerate() {
                        if let Some(g) = op.guard
                            && geo_vals[geo_root_pos[g]][k] == 0.0
                        {
                            continue;
                        }
                        let arg = |ai: usize| geo_vals[geo_root_pos[op.args[ai]]][k];
                        match &op.kind {
                            GeoOpKind::LoopLimit { line } => {
                                return Err(WrangleError::Budget {
                                    what: format!(
                                        "rounds of a loop with geometry ops at line {line}, element \
                                     {}; collect the ids first or split the loop",
                                        start + k
                                    ),
                                    limit: MAX_UNROLL,
                                });
                            }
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
            }
        }
        store_plan.commit_pages(geo, self.domain, len, all_built_pages);
        report.bad_index_reads = env.bad_index.into_inner();
        apply_geo_cmds(geo, &cmds, &mut report);
        Ok(report)
    }

    /// True when the whole program has a WGSL form: no spatial or indexed reads and no geometry
    /// ops. Loops and branches are fine.
    pub fn runs_on_gpu(&self) -> bool {
        !self.ir.uses_spatial_query && self.ir.geo_ops.is_empty()
    }

    /// Attributes read by the program that `geo` does not have (they read as 0).
    fn missing_attrs(&self, geo: &GeoDetail) -> Vec<String> {
        let mut missing: BTreeSet<(AttrDomain, &str)> = BTreeSet::new();
        let mut todo: Vec<&IrInstr> = self.ir.instrs.iter().collect();
        while let Some(i) = todo.pop() {
            let pair = match i {
                IrInstr::Loop { body, .. } => {
                    todo.extend(&body.instrs);
                    continue;
                }
                IrInstr::LoadAttr { name, .. } => (self.domain, name.as_str()),
                IrInstr::Spatial {
                    op: SpatialOp::PointAttr { name, .. },
                    ..
                } => (AttrDomain::Point, name.as_str()),
                IrInstr::Spatial {
                    op: SpatialOp::PrimAttr { name, .. },
                    ..
                } => (AttrDomain::Primitive, name.as_str()),
                IrInstr::Spatial {
                    op: SpatialOp::DetailAttr { name, .. },
                    ..
                } => (AttrDomain::Detail, name.as_str()),
                IrInstr::Spatial {
                    op: SpatialOp::PrimPoints { .. } | SpatialOp::Neighbours { .. },
                    ..
                } => (AttrDomain::Vertex, "point_ref"),
                IrInstr::Spatial { .. } | IrInstr::XyzDist(..) | IrInstr::NearPoints(..) => {
                    (AttrDomain::Point, "P")
                }
                _ => continue,
            };
            if pair.1 != "pscale" && !geo.domain_attrs(pair.0).contains_key(pair.1) {
                missing.insert(pair);
            }
        }
        missing.into_iter().map(|(_, n)| n.to_string()).collect()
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
             var<private> w_steps: u32;\n\n",
        );
        s.push_str(wm::MATH_WGSL);
        s.push_str(
            "@compute @workgroup_size(64, 1, 1)\n\
             fn cs_wrangle(@builtin(global_invocation_id) gid: vec3<u32>) {\n\
             \tlet idx = gid.x;\n\
             \tif (idx >= u_wrangle.count) { return; }\n",
        );

        let limit = WrangleBudget::default().max_loop_steps;
        emit_wgsl(
            &mut s,
            &self.ir.instrs,
            "r_",
            &[],
            &mut BTreeMap::new(),
            limit,
            &wgsl_load_attr,
        );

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

        let ctx = WrangleEvalContext {
            time,
            params: param_names
                .iter()
                .map(|n| (*n).to_string())
                .zip(param_values.iter().copied())
                .collect(),
            seed: 0,
        };
        let rt = WrangleRuntime::default();
        let env = ExecEnv::new(geo, self.domain, &ctx, &rt);
        let tape = forward(&env, &self.ir.instrs, &[], element_idx, &mut 0)?;

        let target_store = self
            .ir
            .stores
            .iter()
            .rfind(|st| st.attr_name == target_attr && st.lane == target_lane)
            .ok_or_else(|| WrangleError::UnknownSymbol(format!("{target_attr}[{target_lane}]")))?;
        let mut adj = vec![0.0f32; self.ir.instrs.len()];
        adj[target_store.ssa_idx] = 1.0;
        let mut grads = BTreeMap::new();
        backward(
            &env,
            &self.ir.instrs,
            &tape,
            &mut adj,
            &mut [],
            &mut grads,
            element_idx,
        )?;
        Ok((
            tape.primal[target_store.ssa_idx],
            param_names
                .iter()
                .map(|&n| grads.get(n).copied().unwrap_or(0.0))
                .collect(),
        ))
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

/// A user function; calls are inlined.
#[derive(Clone, Debug)]
struct UserFn {
    params: Vec<(ValType, String)>,
    ret: Option<ValType>,
    /// Body with early exits already turned into flags.
    body: Vec<Stmt>,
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
    funcs: BTreeMap<String, UserFn>,
    /// Functions being inlined, outermost first.
    inlining: Vec<String>,
    /// Shadowed variables per open scope: name and the value it had before.
    scopes: Vec<Vec<(String, Option<LowerVal>)>>,
    loops: Vec<IrLoop>,
    /// Bodies produced per iteration by the enclosing unrolled loops.
    unrolled: usize,
    /// Position of the statement being lowered.
    at: (u32, u32),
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
            funcs: BTreeMap::new(),
            inlining: Vec::new(),
            scopes: vec![Vec::new()],
            loops: Vec::new(),
            unrolled: 1,
            at: (0, 0),
        }
    }

    fn default_attr_type(name: &str, hint: Option<ValType>) -> ValType {
        if let Some(h) = hint {
            return h;
        }
        match name {
            "P" | "N" | "v" | "Cd" | "color" | "up" | "rest" => ValType::Vec3,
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
            ENode::Clamp(x, lo, hi) => wm::clamp(c(x)?, c(lo)?, c(hi)?),
            ENode::Fn1(f, a) => f.eval(c(a)?),
            ENode::Fn2(f, a, b) => f.eval(c(a)?, c(b)?),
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
                let i = self.lower_expr(&args[1])?;
                let ValType::IntArray(cap) = a.ty else {
                    if a.lanes.len() < 2 {
                        return Err(WrangleError::Type(
                            "only arrays and vectors can be indexed".into(),
                        ));
                    }
                    return Ok(Some(self.vector_component(&a, i.lanes[0])?));
                };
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
            "prim_attr" | "prim_attr3" => {
                arity(2, 2, "expected (\"name\", prim_id)")?;
                let attr = Self::str_arg(args.first(), name)?;
                let id = self.lower_expr(&args[1])?.lanes[0];
                self.indexed_read(name == "prim_attr3", vec![id], |lane| SpatialOp::PrimAttr {
                    name: attr.clone(),
                    lane,
                })
            }
            "detail_attr" | "detail_attr3" => {
                arity(1, 1, "expected (\"name\")")?;
                let attr = Self::str_arg(args.first(), name)?;
                self.indexed_read(name == "detail_attr3", Vec::new(), |lane| {
                    SpatialOp::DetailAttr {
                        name: attr.clone(),
                        lane,
                    }
                })
            }
            "prim_points" | "neighbours" => {
                arity(1, 1, "expected (id)")?;
                let id = self.lower_expr(&args[0])?.lanes[0];
                let cap = MAX_ARRAY_CAP as u8;
                let lanes = (0..=cap)
                    .map(|slot| {
                        let op = if name == "prim_points" {
                            SpatialOp::PrimPoints { cap, slot }
                        } else {
                            SpatialOp::Neighbours { cap, slot }
                        };
                        self.spatial(op, vec![id])
                    })
                    .collect();
                LowerVal {
                    ty: ValType::IntArray(cap),
                    lanes,
                }
            }
            "point_count" | "prim_count" => {
                arity(0, 0, "expected no arguments")?;
                self.uses_spatial = true;
                let b = if name == "point_count" {
                    "ptcount"
                } else {
                    "primcount"
                };
                let id = self.eg.add(ENode::Builtin(b.into()));
                self.scalar(id, ValType::I32)
            }
            "ch" | "chf" | "chi" | "chv" => {
                arity(1, 1, "expected (\"parameter name\")")?;
                let p = Self::str_arg(args.first(), name)?;
                match name {
                    "chv" => {
                        let lanes = ["x", "y", "z"]
                            .iter()
                            .map(|c| self.eg.add(ENode::InputParam(format!("{p}.{c}"))))
                            .collect();
                        LowerVal {
                            ty: ValType::Vec3,
                            lanes,
                        }
                    }
                    _ => {
                        let id = self.eg.add(ENode::InputParam(p));
                        let v = self.scalar(id, ValType::F32);
                        if name == "chi" {
                            self.coerce(v, ValType::I32)?
                        } else {
                            v
                        }
                    }
                }
            }
            "chramp" => {
                return Err(WrangleError::Arity(
                    name.into(),
                    "named ramps are not supported; write the keys: ramp(x, pos0, value0, pos1, \
                     value1, ..)"
                        .into(),
                ));
            }
            "__cond" | "select" => {
                arity(3, 3, "expected (condition, if_true, if_false)")?;
                let c = self.lower_expr(&args[0])?;
                // Geometry ops inside an arm happen only when that arm is taken.
                let saved = self.pred;
                let (yes, no) = self.truth(c.lanes[0]);
                self.pred = Some(self.and_pred(yes));
                let a = self.lower_expr(&args[1])?;
                self.pred = saved;
                self.pred = Some(self.and_pred(no));
                let b = self.lower_expr(&args[2])?;
                self.pred = saved;
                if a.ty.is_array() != b.ty.is_array()
                    || (a.ty.is_array() && a.lanes.len() != b.lanes.len())
                {
                    return Err(WrangleError::Type(
                        "both arms of a condition must be arrays of the same capacity".into(),
                    ));
                }
                let n = a.lanes.len().max(b.lanes.len());
                let lanes = (0..n)
                    .map(|i| {
                        let pick = |v: &LowerVal| v.lanes.get(i).copied().unwrap_or(v.lanes[0]);
                        let ci = if name == "select" && c.lanes.len() == n {
                            c.lanes[i]
                        } else {
                            c.lanes[0]
                        };
                        self.eg.add(ENode::Select(ci, pick(&a), pick(&b)))
                    })
                    .collect();
                LowerVal {
                    ty: wider(&a, &b),
                    lanes,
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

    fn indexed_read(
        &mut self,
        vec3: bool,
        args: Vec<EId>,
        op: impl Fn(u8) -> SpatialOp,
    ) -> LowerVal {
        let lanes = (0..if vec3 { 3 } else { 1 })
            .map(|l| self.spatial(op(l), args.clone()))
            .collect();
        LowerVal {
            ty: if vec3 { ValType::Vec3 } else { ValType::F32 },
            lanes,
        }
    }

    /// `v[i]` on a vector; out of range reads 0.
    fn vector_component(&mut self, v: &LowerVal, i: EId) -> Result<LowerVal, WrangleError> {
        if let Some(k) = self.const_value(i) {
            let lane = (k >= 0.0)
                .then(|| v.lanes.get(k as usize).copied())
                .flatten();
            return lane.map(|l| self.scalar(l, ValType::F32)).ok_or_else(|| {
                WrangleError::Type(format!(
                    "index {k} outside a vector of {} components",
                    v.lanes.len()
                ))
            });
        }
        let half = self.eg.add_const(0.5);
        let mut acc = self.eg.add_const(0.0);
        for (k, &lane) in v.lanes.iter().enumerate() {
            let kc = self.eg.add_const(k as f32);
            let d = self.eg.add(ENode::Sub(i, kc));
            let ad = self.eg.add(ENode::Abs(d));
            let hit = self.eg.add(ENode::CmpLt(ad, half));
            acc = self.eg.add(ENode::Select(hit, lane, acc));
        }
        Ok(self.scalar(acc, ValType::F32))
    }

    /// Converts `v` to declared type `ty`: one lane spreads, missing lanes are 0, extra lanes
    /// are dropped, float to int cuts the fraction.
    fn coerce(&mut self, mut v: LowerVal, ty: ValType) -> Result<LowerVal, WrangleError> {
        if ty.is_array() || v.ty.is_array() {
            let fits = match (ty, v.ty) {
                (ValType::IntArray(0), ValType::IntArray(_)) => true,
                (a, b) => a == b,
            };
            if !fits {
                return Err(WrangleError::Type(format!(
                    "cannot use {:?} as {ty:?}; arrays are declared as `int[] name = ..` and need \
                     an array of the same capacity",
                    v.ty
                )));
            }
            return Ok(v);
        }
        let n = ty.lanes();
        if v.lanes.len() == 1 {
            v.lanes.resize(n, v.lanes[0]);
        } else if v.lanes.len() < n {
            let zero = self.eg.add_const(0.0);
            v.lanes.resize(n, zero);
        } else {
            v.lanes.truncate(n);
        }
        if ty == ValType::I32 && v.ty != ValType::I32 {
            v.lanes[0] = self.eg.add(ENode::Fn1(Fn1::Trunc, v.lanes[0]));
        }
        v.ty = ty;
        Ok(v)
    }

    /// Functions first (they may be used before their definition), then the statements.
    fn lower_program(&mut self, stmts: &[Stmt]) -> Result<(), WrangleError> {
        self.funcs.clear();
        self.vars.clear();
        for s in stmts {
            match s {
                Stmt::At { line, col } => self.at = (*line, *col),
                Stmt::Function {
                    name,
                    params,
                    ret,
                    body,
                } => {
                    let f = UserFn {
                        params: params.clone(),
                        ret: *ret,
                        body: flag_exits(body, 0)?,
                    };
                    if self.funcs.insert(name.clone(), f).is_some() {
                        return Err(WrangleError::Type(format!(
                            "function '{name}' is defined twice"
                        )));
                    }
                }
                _ => {}
            }
        }
        let main = flag_exits(stmts, 0)?;
        let zero = self.eg.add_const(0.0);
        self.vars
            .insert(RET.into(), self.scalar(zero, ValType::I32));
        // `return 0;` is allowed at the top level; the value is not used.
        self.vars
            .insert(RETVAL.into(), self.scalar(zero, ValType::F32));
        self.lower_stmts(&main)
    }

    fn lower_user_call(
        &mut self,
        name: &str,
        f: &UserFn,
        args: &[Expr],
    ) -> Result<LowerVal, WrangleError> {
        if args.len() != f.params.len() {
            return Err(WrangleError::Arity(
                name.into(),
                format!("expected {} args, got {}", f.params.len(), args.len()),
            ));
        }
        if self.inlining.iter().any(|n| n == name) {
            return Err(WrangleError::Type(format!(
                "function '{name}' calls itself; write the recursion as a loop"
            )));
        }
        let mut vars = BTreeMap::new();
        for ((ty, p), a) in f.params.iter().zip(args) {
            let v = self.lower_expr(a)?;
            vars.insert(p.clone(), self.coerce(v, *ty)?);
        }
        let zero = self.eg.add_const(0.0);
        vars.insert(RET.into(), self.scalar(zero, ValType::I32));
        let ret = f.ret.unwrap_or(ValType::F32);
        if ret.is_array() {
            return Err(WrangleError::Type(format!(
                "function '{name}' cannot return an array"
            )));
        }
        let blank = self.scalar(zero, ValType::I32);
        vars.insert(RETVAL.into(), self.coerce(blank, ret)?);
        let caller = std::mem::replace(&mut self.vars, vars);
        self.inlining.push(name.to_string());
        self.scopes.push(Vec::new());
        self.lower_stmts(&f.body)?;
        self.scopes.pop();
        self.inlining.pop();
        let mut vars = std::mem::replace(&mut self.vars, caller);
        vars.remove(RETVAL)
            .ok_or_else(|| WrangleError::Type(format!("function '{name}' lost its result")))
    }

    /// Maths built from the scalar kernels. `None` = unknown name.
    fn lower_math(
        &mut self,
        name: &str,
        args: &[LowerVal],
    ) -> Result<Option<LowerVal>, WrangleError> {
        if args.iter().any(|a| a.ty.is_array()) {
            return Err(WrangleError::Type(format!(
                "'{name}' does not take an array; index it or loop over it"
            )));
        }
        let need = |n: usize, what: &str| {
            if args.len() == n {
                Ok(())
            } else {
                Err(WrangleError::Arity(
                    name.into(),
                    format!("expected ({what}), got {} args", args.len()),
                ))
            }
        };
        let width = args.iter().map(|a| a.lanes.len()).max().unwrap_or(1);
        let at = |i: usize, l: usize| {
            let a = &args[i];
            a.lanes.get(l).copied().unwrap_or(a.lanes[0])
        };
        let shape = args
            .iter()
            .max_by_key(|a| a.lanes.len())
            .map_or(ValType::F32, |a| a.ty);
        let float = if shape == ValType::I32 {
            ValType::F32
        } else {
            shape
        };
        let unary = match name {
            "floor" => Some(Fn1::Floor),
            "ceil" => Some(Fn1::Ceil),
            "rint" | "round" => Some(Fn1::Round),
            "trunc" => Some(Fn1::Trunc),
            "sign" => Some(Fn1::Sign),
            "exp" => Some(Fn1::Exp),
            "log" => Some(Fn1::Log),
            "tan" => Some(Fn1::Tan),
            "asin" => Some(Fn1::Asin),
            "acos" => Some(Fn1::Acos),
            "atan" if args.len() != 2 => Some(Fn1::Atan),
            _ => None,
        };
        if let Some(f) = unary {
            need(1, "x")?;
            let lanes = (0..width)
                .map(|l| self.eg.add(ENode::Fn1(f, at(0, l))))
                .collect();
            return Ok(Some(LowerVal { ty: float, lanes }));
        }
        let each = |me: &mut Self, f: &mut dyn FnMut(&mut Self, usize) -> EId| LowerVal {
            ty: float,
            lanes: (0..width).map(|l| f(me, l)).collect(),
        };
        let out = match name {
            "fract" => {
                need(1, "x")?;
                each(self, &mut |s, l| {
                    let f = s.eg.add(ENode::Fn1(Fn1::Floor, at(0, l)));
                    s.eg.add(ENode::Sub(at(0, l), f))
                })
            }
            "saturate" => {
                need(1, "x")?;
                each(self, &mut |s, l| s.unit(at(0, l)))
            }
            "radians" | "degrees" => {
                need(1, "angle")?;
                let k = if name == "radians" {
                    std::f32::consts::PI / 180.0
                } else {
                    180.0 / std::f32::consts::PI
                };
                each(self, &mut |s, l| {
                    let k = s.eg.add_const(k);
                    s.eg.add(ENode::Mul(at(0, l), k))
                })
            }
            "pow" | "atan2" | "atan" => {
                need(
                    2,
                    if name == "pow" {
                        "base, exponent"
                    } else {
                        "y, x"
                    },
                )?;
                let f = if name == "pow" { Fn2::Pow } else { Fn2::Atan2 };
                each(self, &mut |s, l| {
                    s.eg.add(ENode::Fn2(f, at(0, l), at(1, l)))
                })
            }
            "mod" => {
                // Floored: the result has the sign of the divisor (`%` keeps the dividend's).
                // Reuse exact `Fn2::Rem` (`w_rem`) and shift by `b` when `r` is non-zero with the
                // opposite sign of `b`, so CPU and WGSL stay bit-identical without quotient-rounding
                // drift or large-ratio overflow (and `|b| <= 1e-12` yields `0.0`).
                need(2, "x, period")?;
                each(self, &mut |s, l| {
                    let (a, b) = (at(0, l), at(1, l));
                    let r = s.eg.add(ENode::Fn2(Fn2::Rem, a, b));
                    let zero = s.eg.add_const(0.0);
                    let r_lt = s.eg.add(ENode::CmpLt(r, zero));
                    let r_gt = s.eg.add(ENode::CmpLt(zero, r));
                    let b_lt = s.eg.add(ENode::CmpLt(b, zero));
                    let b_gt = s.eg.add(ENode::CmpLt(zero, b));
                    let neg_pos = s.eg.add(ENode::Mul(r_lt, b_gt));
                    let pos_neg = s.eg.add(ENode::Mul(r_gt, b_lt));
                    let opp = s.eg.add(ENode::Add(neg_pos, pos_neg));
                    let shifted = s.eg.add(ENode::Add(r, b));
                    s.eg.add(ENode::Select(opp, shifted, r))
                })
            }
            "step" => {
                need(2, "edge, x")?;
                each(self, &mut |s, l| {
                    let below = s.eg.add(ENode::CmpLt(at(1, l), at(0, l)));
                    let (zero, one) = (s.eg.add_const(0.0), s.eg.add_const(1.0));
                    s.eg.add(ENode::Select(below, zero, one))
                })
            }
            "smoothstep" => {
                need(3, "edge0, edge1, x")?;
                each(self, &mut |s, l| {
                    let t = s.range01(at(2, l), at(0, l), at(1, l));
                    // t * t * (3 - 2 t)
                    let (three, two) = (s.eg.add_const(3.0), s.eg.add_const(-2.0));
                    let k = s.eg.add(ENode::Fma(two, t, three));
                    let tt = s.eg.add(ENode::Mul(t, t));
                    s.eg.add(ENode::Mul(tt, k))
                })
            }
            "fit" | "remap" => {
                need(5, "x, in_start, in_end, out_start, out_end")?;
                each(self, &mut |s, l| {
                    let t = if name == "fit" {
                        s.range01(at(0, l), at(1, l), at(2, l))
                    } else {
                        s.range(at(0, l), at(1, l), at(2, l))
                    };
                    s.eg.add(ENode::Mix(at(3, l), at(4, l), t))
                })
            }
            "fit01" | "fit11" => {
                need(3, "x, out_start, out_end")?;
                each(self, &mut |s, l| {
                    let t = if name == "fit01" {
                        s.unit(at(0, l))
                    } else {
                        let half = s.eg.add_const(0.5);
                        let t = s.eg.add(ENode::Fma(at(0, l), half, half));
                        s.unit(t)
                    };
                    s.eg.add(ENode::Mix(at(1, l), at(2, l), t))
                })
            }
            "ramp" => {
                // Piecewise linear through (position, value) keys, flat outside.
                if args.len() < 3 || args.len() % 2 == 0 || args.len() > 65 {
                    return Err(WrangleError::Arity(
                        name.into(),
                        "expected (x, pos0, value0, pos1, value1, ..), at most 32 keys".into(),
                    ));
                }
                let keys = (args.len() - 1) / 2;
                let values = args[1..].iter().skip(1).step_by(2);
                let n = values.map(|v| v.lanes.len()).max().unwrap_or(1);
                let mut lanes = Vec::with_capacity(n);
                for l in 0..n {
                    let mut acc = at(2, l);
                    for k in 1..keys {
                        let t = self.range01(at(0, 0), at(2 * k - 1, 0), at(2 * k + 1, 0));
                        acc = self.eg.add(ENode::Mix(acc, at(2 * k + 2, l), t));
                    }
                    lanes.push(acc);
                }
                LowerVal {
                    ty: vec_type(n),
                    lanes,
                }
            }
            "rand" | "rand2" | "rand3" | "rand4" => {
                let seed: Vec<EId> = args.iter().flat_map(|a| a.lanes.iter().copied()).collect();
                if !(1..=4).contains(&seed.len()) {
                    return Err(WrangleError::Arity(
                        name.into(),
                        "expected 1 to 4 seed numbers (a vector counts per component)".into(),
                    ));
                }
                let n = name[4..].parse().unwrap_or(1);
                LowerVal {
                    ty: vec_type(n),
                    lanes: (0..n)
                        .map(|l| self.eg.add(ENode::Rand(l as u8, seed.clone())))
                        .collect(),
                }
            }
            "distance" | "distance2" | "length2" => {
                let v = if name == "length2" {
                    need(1, "v")?;
                    args[0].lanes.clone()
                } else {
                    need(2, "a, b")?;
                    (0..width)
                        .map(|l| self.eg.add(ENode::Sub(at(0, l), at(1, l))))
                        .collect()
                };
                let d2 = self.dot_lanes(&v, &v);
                let id = if name == "distance" {
                    self.eg.add(ENode::Sqrt(d2))
                } else {
                    d2
                };
                self.scalar(id, ValType::F32)
            }
            "sum" | "avg" => {
                let all: Vec<EId> = args.iter().flat_map(|a| a.lanes.iter().copied()).collect();
                let Some((&first, rest)) = all.split_first() else {
                    need(1, "values")?;
                    return Ok(None);
                };
                let mut acc = first;
                for &x in rest {
                    acc = self.eg.add(ENode::Add(acc, x));
                }
                if name == "avg" {
                    let n = self.eg.add_const(all.len() as f32);
                    acc = self.eg.add(ENode::Div(acc, n));
                }
                self.scalar(acc, ValType::F32)
            }
            "any" | "all" => {
                need(1, "v")?;
                let start = f32::from(u8::from(name == "all"));
                let (zero, one) = (self.eg.add_const(0.0), self.eg.add_const(1.0));
                let mut acc = self.eg.add_const(start);
                for &x in &args[0].lanes {
                    acc = self.eg.add(if name == "all" {
                        ENode::Select(x, acc, zero)
                    } else {
                        ENode::Select(x, one, acc)
                    });
                }
                self.scalar(acc, ValType::I32)
            }
            "reflect" | "project" => {
                need(
                    2,
                    if name == "project" {
                        "v, onto"
                    } else {
                        "v, unit_normal"
                    },
                )?;
                let v: Vec<EId> = (0..width).map(|l| at(0, l)).collect();
                let n: Vec<EId> = (0..width).map(|l| at(1, l)).collect();
                let d = self.dot_lanes(&v, &n);
                let k = if name == "project" {
                    let nn = self.dot_lanes(&n, &n);
                    self.eg.add(ENode::Div(d, nn))
                } else {
                    let m2 = self.eg.add_const(-2.0);
                    self.eg.add(ENode::Mul(d, m2))
                };
                each(self, &mut |s, l| {
                    if name == "project" {
                        s.eg.add(ENode::Mul(k, n[l]))
                    } else {
                        s.eg.add(ENode::Fma(k, n[l], v[l]))
                    }
                })
            }
            "int" => {
                need(1, "x")?;
                self.coerce(args[0].clone(), ValType::I32)?
            }
            "float" => {
                need(1, "x")?;
                self.coerce(args[0].clone(), ValType::F32)?
            }
            "__not" => {
                need(1, "x")?;
                let lanes = args[0].lanes.iter().map(|&x| self.truth(x).1).collect();
                LowerVal {
                    ty: if width == 1 { ValType::I32 } else { shape },
                    lanes,
                }
            }
            "__vec" => {
                if !(2..=4).contains(&args.len()) || width != 1 {
                    return Err(WrangleError::Arity(
                        "{..}".into(),
                        "a vector literal has 2 to 4 numbers".into(),
                    ));
                }
                LowerVal {
                    ty: vec_type(args.len()),
                    lanes: args.iter().map(|a| a.lanes[0]).collect(),
                }
            }
            _ => return Ok(None),
        };
        Ok(Some(out))
    }

    fn dot_lanes(&mut self, a: &[EId], b: &[EId]) -> EId {
        let mut acc = self.eg.add(ENode::Mul(a[0], b[0]));
        for (&x, &y) in a.iter().zip(b).skip(1) {
            acc = self.eg.add(ENode::Fma(x, y, acc));
        }
        acc
    }

    /// `(x - a) / (b - a)`, 0 for an empty range.
    fn range(&mut self, x: EId, a: EId, b: EId) -> EId {
        let num = self.eg.add(ENode::Sub(x, a));
        let den = self.eg.add(ENode::Sub(b, a));
        self.eg.add(ENode::Div(num, den))
    }

    fn range01(&mut self, x: EId, a: EId, b: EId) -> EId {
        let t = self.range(x, a, b);
        self.unit(t)
    }

    fn unit(&mut self, x: EId) -> EId {
        let (zero, one) = (self.eg.add_const(0.0), self.eg.add_const(1.0));
        self.eg.add(ENode::Clamp(x, zero, one))
    }

    /// Lowers `stmts` in a scope of their own.
    fn lower_scoped(&mut self, stmts: &[Stmt]) -> Result<(), WrangleError> {
        self.scopes.push(Vec::new());
        self.lower_stmts(stmts)?;
        self.close_scope();
        Ok(())
    }

    fn close_scope(&mut self) {
        for (name, before) in self.scopes.pop().unwrap_or_default().into_iter().rev() {
            match before {
                Some(v) => self.vars.insert(name, v),
                None => self.vars.remove(&name),
            };
        }
    }

    fn lower_stmts(&mut self, stmts: &[Stmt]) -> Result<(), WrangleError> {
        for stmt in stmts {
            self.lower_stmt(stmt)?;
        }
        Ok(())
    }

    fn lower_stmt(&mut self, stmt: &Stmt) -> Result<(), WrangleError> {
        match stmt {
            Stmt::At { line, col } => self.at = (*line, *col),
            Stmt::Function { .. } => {}
            Stmt::Block(b) => self.lower_scoped(b)?,
            Stmt::Group(b) => self.lower_stmts(b)?,
            // `flag_exits` has replaced these.
            Stmt::Break | Stmt::Continue | Stmt::Return(_) => {}
            Stmt::VarDecl { ty, name, init } => {
                // `vector r = rand(seed)` fills every component, not one value spread.
                let val = match init {
                    Expr::Call(f, args)
                        if f == "rand" && ty.lanes() > 1 && !self.funcs.contains_key(f) =>
                    {
                        self.lower_call(&format!("rand{}", ty.lanes()), args)?
                    }
                    _ => self.lower_expr(init)?,
                };
                let val = self.coerce(val, *ty)?;
                let before = self.vars.insert(name.clone(), val);
                if let Some(scope) = self.scopes.last_mut() {
                    scope.push((name.clone(), before));
                }
            }
            Stmt::AssignVar { name, swizzle, rhs } => {
                let rval = self.lower_expr(rhs)?;
                let Some(cur) = self.vars.get(name).cloned() else {
                    let known = self.vars.keys().map(String::as_str);
                    let near = wm::near_names(name, known);
                    return Err(WrangleError::UnknownSymbol(with_hint(name, near)));
                };
                let val = if let Some(sw) = swizzle {
                    let mut lanes = cur.lanes;
                    for (si, ch) in sw.chars().enumerate() {
                        let li = swizzle_char_to_lane(ch).filter(|&l| l < lanes.len());
                        let Some(li) = li else {
                            return Err(WrangleError::Type(format!("'{name}' has no '.{sw}'")));
                        };
                        lanes[li] = rval.lanes.get(si).copied().unwrap_or(rval.lanes[0]);
                    }
                    LowerVal { ty: cur.ty, lanes }
                } else {
                    self.coerce(rval, cur.ty)?
                };
                self.vars.insert(name.clone(), val);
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
                self.lower_scoped(then_body)?;
                let then_vars = self.vars.clone();
                let then_attrs = self.attr_env.clone();

                self.vars = saved_vars;
                self.attr_env = saved_attrs;
                self.pred = saved_pred;
                self.pred = Some(self.and_pred(no));
                self.lower_scoped(else_body)?;
                self.pred = saved_pred;
                self.merge_branches(cond_id, then_vars, then_attrs);
            }
            Stmt::For {
                init,
                cond,
                step,
                body,
            } => {
                self.has_loops_or_branches = true;
                self.scopes.push(Vec::new());
                self.lower_stmts(init)?;
                self.lower_loop(cond, step, body)?;
                self.close_scope();
            }
            Stmt::ExprStmt(e) => {
                let _ = self.lower_expr(e)?;
            }
        }
        Ok(())
    }

    /// Merges the then-branch state with the current (else-branch) state.
    fn merge_branches(
        &mut self,
        cond_id: EId,
        then_vars: BTreeMap<String, LowerVal>,
        then_attrs: BTreeMap<String, LowerVal>,
    ) {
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

    /// Lowers a loop after its init ran. Short constant loops are unrolled (cheapest, and the
    /// optimiser sees through them), loops with geometry ops are unrolled up to [`MAX_UNROLL`]
    /// rounds because handles are per call site, everything else becomes a native loop.
    fn lower_loop(
        &mut self,
        cond: &Expr,
        step: &[Stmt],
        body: &[Stmt],
    ) -> Result<(), WrangleError> {
        let (line, _) = self.at;
        let has_geo = self.edits_geometry(body);
        let trips = self.const_trips(cond, step, body);
        if let Some(n) = trips
            && n > MAX_STATIC_LOOP
        {
            return Err(WrangleError::Budget {
                what: format!("a loop of {n} steps"),
                limit: MAX_STATIC_LOOP,
            });
        }
        let short = trips
            .is_some_and(|n| n <= MAX_UNROLL && n * self.unrolled <= MAX_UNROLL_NESTED && n > 0);
        if !has_geo && !short && trips != Some(0) {
            return self.lower_native_loop(cond, step, body, line);
        }
        let outer = self.unrolled;
        self.unrolled *= trips.unwrap_or(1).max(1);
        for _ in 0..MAX_UNROLL {
            let c = self.lower_expr(cond)?;
            let c_id = c.lanes[0];
            match self.const_value(c_id) {
                Some(v) if v == 0.0 => {
                    self.unrolled = outer;
                    return Ok(());
                }
                Some(_) => {
                    self.lower_scoped(body)?;
                    self.lower_stmts(step)?;
                }
                None => {
                    let saved_vars = self.vars.clone();
                    let saved_attrs = self.attr_env.clone();
                    let saved_pred = self.pred;
                    let (yes, _) = self.truth(c_id);
                    self.pred = Some(self.and_pred(yes));
                    self.lower_scoped(body)?;
                    self.lower_stmts(step)?;
                    self.pred = saved_pred;
                    self.merge_predicated(yes, saved_vars, saved_attrs);
                }
            }
        }
        self.unrolled = outer;
        let c = self.lower_expr(cond)?;
        match self.const_value(c.lanes[0]) {
            Some(v) if v == 0.0 => Ok(()),
            Some(_) => Err(WrangleError::Budget {
                what: "rounds of a loop with geometry ops".into(),
                limit: MAX_UNROLL,
            }),
            None => {
                // Data-dependent: an element that still wants to go on is an error at run time.
                let saved = self.pred;
                let (yes, _) = self.truth(c.lanes[0]);
                self.pred = Some(self.and_pred(yes));
                self.push_geo_op(GeoOpKind::LoopLimit { line }, Vec::new());
                self.pred = saved;
                Ok(())
            }
        }
    }

    /// Builds the loop as its own e-graph over slots (see [`crate::wrangle_exec`]).
    fn lower_native_loop(
        &mut self,
        cond: &Expr,
        step: &[Stmt],
        body: &[Stmt],
        line: u32,
    ) -> Result<(), WrangleError> {
        let mut info = AstInfo::default();
        info.expr(cond);
        info.stmts(step);
        info.stmts(body);
        self.close_over_calls(&mut info);
        for a in &info.attrs {
            self.read_attr(a);
        }

        let mut sub = Lowerer::new();
        sub.funcs = self.funcs.clone();
        sub.inlining = self.inlining.clone();
        sub.at = self.at;
        // Slot table: outer value, and which variable or attribute lane it belongs to.
        let mut slots: Vec<EId> = Vec::new();
        let import =
            |me: &Self, sub: &mut Self, v: &LowerVal, fixed: bool, slots: &mut Vec<EId>| {
                let lanes = v
                    .lanes
                    .iter()
                    .map(|&id| match me.const_value(id) {
                        Some(k) if fixed => sub.eg.add_const(k),
                        _ => {
                            slots.push(id);
                            sub.eg.add(ENode::Slot(slots.len() as u32 - 1))
                        }
                    })
                    .collect();
                LowerVal { ty: v.ty, lanes }
            };
        let outer_vars = self.vars.clone();
        for (name, v) in &outer_vars {
            let fixed = !info.assigned.contains(name);
            let val = import(self, &mut sub, v, fixed, &mut slots);
            sub.vars.insert(name.clone(), val);
        }
        let outer_attrs = self.attr_env.clone();
        for (name, v) in &outer_attrs {
            let val = import(self, &mut sub, v, false, &mut slots);
            sub.attr_env.insert(name.clone(), val);
        }
        let entry_vars = sub.vars.clone();
        let entry_attrs = sub.attr_env.clone();

        // The body is evaluated for finished elements too, so everything inside runs under the
        // loop condition (and the outer branch condition): nested loops then stop at once.
        if let Some(p) = self.pred {
            slots.push(p);
            sub.pred = Some(sub.eg.add(ENode::Slot(slots.len() as u32 - 1)));
        }
        let run = |sub: &mut Self| -> Result<EId, WrangleError> {
            let c = sub.lower_expr(cond)?;
            let (yes, _) = sub.truth(c.lanes[0]);
            let live = sub.and_pred(yes);
            sub.pred = Some(live);
            sub.lower_scoped(body)?;
            sub.lower_stmts(step)?;
            Ok(live)
        };
        let live = run(&mut sub);
        self.at = sub.at;
        let live = live?;
        self.uses_spatial |= sub.uses_spatial;

        // Lanes that change are carried.
        let mut carried: Vec<(usize, EId)> = Vec::new();
        let mut targets: Vec<(bool, String, usize)> = Vec::new();
        for (is_attr, before, after) in [
            (false, &entry_vars, &sub.vars),
            (true, &entry_attrs, &sub.attr_env),
        ] {
            for (name, b) in before {
                let Some(a) = after.get(name) else { continue };
                for (l, (&bl, &al)) in b.lanes.iter().zip(&a.lanes).enumerate() {
                    if sub.eg.find(bl) == sub.eg.find(al) {
                        continue;
                    }
                    if let Some(slot) = sub.eg.slot_of(bl) {
                        carried.push((slot as usize, al));
                        targets.push((is_attr, name.clone(), l));
                    }
                }
            }
        }

        sub.eg.saturate(8, sub.eg.node_budget());
        let best = sub.eg.extract_best();
        let mut instrs = Vec::new();
        let mut memo = EmitMemo::new(&sub.loops);
        let mut emit = |id: EId, instrs: &mut Vec<IrInstr>| {
            emit_ssa_rec(&sub.eg, &best, sub.eg.find(id), instrs, &mut memo)
        };
        let cond_reg = emit(live, &mut instrs);
        let next: Vec<usize> = carried
            .iter()
            .map(|&(_, id)| emit(id, &mut instrs))
            .collect();

        // Renumber: carried slots first, then the captures the body really reads.
        let mut order: Vec<usize> = carried.iter().map(|c| c.0).collect();
        for i in &mut instrs {
            if let IrInstr::Slot(s) = i {
                let at = order.iter().position(|o| o == s).unwrap_or_else(|| {
                    order.push(*s);
                    order.len() - 1
                });
                *s = at;
            }
        }
        let variant = variant_regs(&instrs, carried.len());
        let args: Vec<EId> = order.iter().map(|&s| slots[s]).collect();
        let id = self.loops.len() as u32;
        self.loops.push(IrLoop {
            carry: carried.len(),
            instrs,
            cond: cond_reg,
            next,
            variant,
            line,
        });
        for (j, (is_attr, name, lane)) in targets.into_iter().enumerate() {
            let out = self.eg.add(ENode::LoopOut {
                id,
                lane: j as u32,
                args: args.clone(),
            });
            if is_attr {
                if let Some(v) = self.attr_env.get_mut(&name)
                    && let Some(l) = v.lanes.get_mut(lane)
                {
                    *l = out;
                }
                let key = (name, lane as u8);
                if let Some((ty, _)) = sub.written_attrs.get(&key) {
                    self.written_attrs.insert(key, (*ty, out));
                }
            } else if let Some(v) = self.vars.get_mut(&name) {
                v.lanes[lane] = out;
            }
        }
        // An attribute first seen (or widened) inside the body has no outer lane to carry it.
        if let Some(((name, _), _)) = sub.written_attrs.iter().find(|((n, l), _)| {
            self.attr_env
                .get(n)
                .is_none_or(|v| v.lanes.len() <= *l as usize)
        }) {
            return Err(WrangleError::Type(format!(
                "'@{name}' changes its size inside a loop; give it a type, for example `v@{name}`"
            )));
        }
        Ok(())
    }

    /// Adds what the called user functions touch.
    fn close_over_calls(&self, info: &mut AstInfo) {
        let mut todo: Vec<String> = info.calls.iter().cloned().collect();
        let mut seen = BTreeSet::new();
        while let Some(n) = todo.pop() {
            if let Some(f) = self.funcs.get(&n)
                && seen.insert(n)
            {
                let mut inner = AstInfo::default();
                inner.stmts(&f.body);
                todo.extend(inner.calls.iter().cloned());
                // Function locals are separate; only attributes and calls reach the caller.
                info.attrs.extend(inner.attrs);
                info.calls.extend(inner.calls);
            }
        }
    }

    fn edits_geometry(&self, body: &[Stmt]) -> bool {
        let mut info = AstInfo::default();
        info.stmts(body);
        self.close_over_calls(&mut info);
        info.calls.iter().any(|c| {
            !self.funcs.contains_key(c)
                && matches!(
                    c.as_str(),
                    "add_point"
                        | "add_prim"
                        | "add_line"
                        | "set_point_attr"
                        | "set_prim_attr"
                        | "remove_point"
                        | "remove_prim"
                )
        })
    }

    /// Trip count of `for (i = a; i < b; i += c)` when everything is constant and the body does
    /// not touch `i` or `b`. Counts stop just above [`MAX_STATIC_LOOP`].
    fn const_trips(&mut self, cond: &Expr, step: &[Stmt], body: &[Stmt]) -> Option<usize> {
        let Expr::Binary(op, l, limit) = cond else {
            return None;
        };
        let (Expr::Var(i), [Stmt::AssignVar { name, swizzle, rhs }]) = (l.as_ref(), step) else {
            return None;
        };
        let Expr::Binary(step_op, s, by) = rhs else {
            return None;
        };
        if name != i || swizzle.is_some() || **s != Expr::Var(i.clone()) {
            return None;
        }
        let mut in_body = AstInfo::default();
        in_body.stmts(body);
        let mut used = AstInfo::default();
        used.expr(limit);
        used.expr(by);
        if in_body.assigned.contains(i)
            || used.vars.contains(i)
            || used.vars.iter().any(|v| in_body.assigned.contains(v))
            || !used.attrs.is_empty()
            || !used.calls.is_empty()
        {
            return None;
        }
        let mut value = |e: &Expr| {
            let v = self.lower_expr(e).ok()?;
            self.const_value(v.lanes[0])
        };
        let (mut at, end, by) = (value(l)?, value(limit)?, value(by)?);
        let by = match step_op {
            BinOp::Add => by,
            BinOp::Sub => -by,
            _ => return None,
        };
        let holds = |x: f32| match op {
            BinOp::Lt => Some(x < end),
            BinOp::Le => Some(x <= end),
            BinOp::Gt => Some(x > end),
            BinOp::Ge => Some(x >= end),
            _ => None,
        };
        let mut n = 0;
        while holds(at)? {
            n += 1;
            at += by;
            if n > MAX_STATIC_LOOP {
                break;
            }
        }
        Some(n)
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
            Expr::Var(name) => self.vars.get(name).cloned().ok_or_else(|| {
                let known = self.vars.keys().map(String::as_str);
                WrangleError::UnknownSymbol(with_hint(name, wm::near_names(name, known)))
            }),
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
                    let li = swizzle_char_to_lane(ch).ok_or_else(|| {
                        WrangleError::Type(format!(
                            "'.{sw}' is not a component; use x y z w or r g b a"
                        ))
                    })?;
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
                    if matches!(op, BinOp::And | BinOp::Or) {
                        let (tb, _) = self.truth(b);
                        let k = self.eg.add_const(f32::from(u8::from(*op == BinOp::Or)));
                        let node = if *op == BinOp::And {
                            ENode::Select(a, tb, k)
                        } else {
                            ENode::Select(a, k, tb)
                        };
                        lanes.push(self.eg.add(node));
                        continue;
                    }
                    let both_int = l.ty == ValType::I32 && r.ty == ValType::I32;
                    let node = match op {
                        BinOp::Add => ENode::Add(a, b),
                        BinOp::Sub => ENode::Sub(a, b),
                        BinOp::Mul => ENode::Mul(a, b),
                        BinOp::Div if both_int => {
                            let q = self.eg.add(ENode::Div(a, b));
                            ENode::Fn1(Fn1::Trunc, q)
                        }
                        BinOp::Div => ENode::Div(a, b),
                        BinOp::Rem => ENode::Fn2(Fn2::Rem, a, b),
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
                        BinOp::And | BinOp::Or => continue,
                    };
                    lanes.push(self.eg.add(node));
                }
                let arithmetic = matches!(
                    op,
                    BinOp::Add | BinOp::Sub | BinOp::Mul | BinOp::Div | BinOp::Rem
                );
                let ty = if n == 1 {
                    if !arithmetic || (l.ty == ValType::I32 && r.ty == ValType::I32) {
                        ValType::I32
                    } else {
                        ValType::F32
                    }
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
        if let Some(f) = self.funcs.get(name).cloned() {
            return self.lower_user_call(name, &f, args);
        }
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
            _ => match self.lower_math(name, &eval_args)? {
                Some(v) => Ok(v),
                None => {
                    let known = wm::FUNCTION_NAMES
                        .iter()
                        .copied()
                        .chain(self.funcs.keys().map(String::as_str));
                    Err(WrangleError::UnknownFunction(with_hint(
                        name,
                        wm::near_names(name, known),
                    )))
                }
            },
        }
    }
}

/// `'name'` plus the nearest known names.
fn with_hint(name: &str, near: Vec<&str>) -> String {
    if near.is_empty() {
        format!("'{name}'")
    } else {
        format!("'{name}' (did you mean '{}'?)", near.join("', '"))
    }
}

fn compile_stmts_to_ir(
    programs: &[Vec<Stmt>],
    domain: AttrDomain,
) -> Result<WrangleIr, WrangleError> {
    let mut lowerer = Lowerer::new();
    for stmts in programs {
        lowerer
            .lower_program(stmts)
            .map_err(|e| locate_error(e, lowerer.at))?;
    }

    // Run E-Graph Equality Saturation (M-003)
    let unions = lowerer.eg.saturate(8, lowerer.eg.node_budget());
    let best_map = lowerer.eg.extract_best();

    // Emit compact SSA only for live written attributes (Dead-Store Elimination + identity skip)
    let mut instrs = Vec::new();
    let mut memo = EmitMemo::new(&lowerer.loops);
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

/// Type of a value with `n` float lanes.
fn vec_type(n: usize) -> ValType {
    match n {
        1 => ValType::F32,
        2 => ValType::Vec2,
        3 => ValType::Vec3,
        _ => ValType::Vec4,
    }
}

/// Common type of two values: the wider one; int only when both are int.
fn wider(a: &LowerVal, b: &LowerVal) -> ValType {
    if a.lanes.len() > b.lanes.len() || a.ty == b.ty {
        a.ty
    } else if b.lanes.len() > a.lanes.len() {
        b.ty
    } else {
        vec_type(a.lanes.len())
    }
}

/// Names a piece of source touches.
#[derive(Default)]
struct AstInfo {
    vars: BTreeSet<String>,
    assigned: BTreeSet<String>,
    calls: BTreeSet<String>,
    attrs: Vec<AttrRef>,
}

impl AstInfo {
    fn attr(&mut self, a: &AttrRef) {
        match self.attrs.iter_mut().find(|x| x.name == a.name) {
            Some(x) => x.type_hint = x.type_hint.or(a.type_hint),
            None => self.attrs.push(a.clone()),
        }
    }

    fn expr(&mut self, e: &Expr) {
        match e {
            Expr::Float(_) | Expr::Int(_) | Expr::Param(_) => {}
            Expr::Var(n) => {
                if !n.starts_with('"') {
                    self.vars.insert(n.clone());
                }
            }
            Expr::Attr(a) => self.attr(a),
            Expr::UnaryNeg(x) | Expr::Swizzle(x, _) => self.expr(x),
            Expr::Binary(_, a, b) => {
                self.expr(a);
                self.expr(b);
            }
            Expr::Call(n, args) => {
                if !n.starts_with("__") {
                    self.calls.insert(n.clone());
                }
                args.iter().for_each(|a| self.expr(a));
            }
        }
    }

    fn stmts(&mut self, list: &[Stmt]) {
        for s in list {
            match s {
                Stmt::VarDecl { name, init, .. } => {
                    self.assigned.insert(name.clone());
                    self.expr(init);
                }
                Stmt::AssignVar { name, rhs, .. } => {
                    self.assigned.insert(name.clone());
                    self.expr(rhs);
                }
                Stmt::AssignAttr { attr, rhs, .. } => {
                    self.attr(attr);
                    self.expr(rhs);
                }
                Stmt::If {
                    cond,
                    then_body,
                    else_body,
                } => {
                    self.expr(cond);
                    self.stmts(then_body);
                    self.stmts(else_body);
                }
                Stmt::For {
                    init,
                    cond,
                    step,
                    body,
                } => {
                    self.stmts(init);
                    self.expr(cond);
                    self.stmts(step);
                    self.stmts(body);
                }
                Stmt::Block(b) | Stmt::Group(b) => self.stmts(b),
                Stmt::Return(Some(e)) | Stmt::ExprStmt(e) => self.expr(e),
                Stmt::Function { .. }
                | Stmt::At { .. }
                | Stmt::Break
                | Stmt::Continue
                | Stmt::Return(None) => {}
            }
        }
    }
}

/// Which early exits a statement can take, seen from the list it stands in.
#[derive(Clone, Copy, Default)]
struct Exits {
    brk: bool,
    cont: bool,
    ret: bool,
}

impl Exits {
    fn of(list: &[Stmt]) -> Self {
        let mut e = Self::default();
        for s in list {
            let x = match s {
                Stmt::Break => Self { brk: true, ..e },
                Stmt::Continue => Self { cont: true, ..e },
                Stmt::Return(_) => Self { ret: true, ..e },
                Stmt::Block(b) | Stmt::Group(b) => Self::of(b),
                Stmt::If {
                    then_body,
                    else_body,
                    ..
                } => {
                    let (a, b) = (Self::of(then_body), Self::of(else_body));
                    Self {
                        brk: a.brk || b.brk,
                        cont: a.cont || b.cont,
                        ret: a.ret || b.ret,
                    }
                }
                // A loop catches its own break and continue.
                Stmt::For { body, .. } => Self {
                    ret: Self::of(body).ret,
                    ..Self::default()
                },
                _ => Self::default(),
            };
            e.brk |= x.brk;
            e.cont |= x.cont;
            e.ret |= x.ret;
        }
        e
    }
}

/// Rewrites `break`, `continue` and `return` into flag variables: what follows an exit is
/// wrapped in `if (no flag set)`, and loop conditions test the flags. `depth` numbers the loop
/// the statements belong to (0 = none).
fn flag_exits(list: &[Stmt], depth: usize) -> Result<Vec<Stmt>, WrangleError> {
    let set = |name: String, v: i32| Stmt::AssignVar {
        name,
        swizzle: None,
        rhs: Expr::Int(v),
    };
    let decl = |name: String| Stmt::VarDecl {
        ty: ValType::I32,
        name,
        init: Expr::Int(0),
    };
    let clear = |names: &[String]| {
        names
            .iter()
            .map(|n| Expr::Call("__not".into(), vec![Expr::Var(n.clone())]))
            .reduce(|a, b| Expr::Binary(BinOp::And, Box::new(a), Box::new(b)))
    };
    let (brk, cont) = (format!("#brk{depth}"), format!("#cont{depth}"));
    let mut out = Vec::new();
    for (i, s) in list.iter().enumerate() {
        match s {
            Stmt::Break | Stmt::Continue if depth == 0 => {
                return Err(WrangleError::Type(
                    "'break' and 'continue' belong inside a loop".into(),
                ));
            }
            Stmt::Break => out.push(set(brk.clone(), 1)),
            Stmt::Continue => out.push(set(cont.clone(), 1)),
            Stmt::Return(v) => {
                if let Some(e) = v {
                    out.push(Stmt::AssignVar {
                        name: RETVAL.into(),
                        swizzle: None,
                        rhs: e.clone(),
                    });
                }
                out.push(set(RET.into(), 1));
            }
            Stmt::Block(b) => out.push(Stmt::Block(flag_exits(b, depth)?)),
            Stmt::Group(b) => out.push(Stmt::Group(flag_exits(b, depth)?)),
            Stmt::If {
                cond,
                then_body,
                else_body,
            } => out.push(Stmt::If {
                cond: cond.clone(),
                then_body: flag_exits(then_body, depth)?,
                else_body: flag_exits(else_body, depth)?,
            }),
            Stmt::For {
                init,
                cond,
                step,
                body,
            } => {
                let inner = depth + 1;
                let e = Exits::of(body);
                let mut init = init.clone();
                let mut stmts = Vec::new();
                let mut flags = Vec::new();
                if e.brk {
                    init.push(decl(format!("#brk{inner}")));
                    flags.push(format!("#brk{inner}"));
                }
                if e.ret {
                    flags.push(RET.to_string());
                }
                if e.cont {
                    init.push(decl(format!("#cont{inner}")));
                    stmts.push(set(format!("#cont{inner}"), 0));
                }
                stmts.extend(flag_exits(body, inner)?);
                let (cond, step) = match clear(&flags) {
                    Some(go) => (
                        Expr::Binary(BinOp::And, Box::new(go.clone()), Box::new(cond.clone())),
                        vec![Stmt::If {
                            cond: go,
                            then_body: step.clone(),
                            else_body: Vec::new(),
                        }],
                    ),
                    None => (cond.clone(), step.clone()),
                };
                out.push(Stmt::For {
                    init,
                    cond,
                    step,
                    body: stmts,
                });
            }
            other => out.push(other.clone()),
        }
        let e = Exits::of(std::slice::from_ref(s));
        let mut flags = Vec::new();
        if e.brk {
            flags.push(brk.clone());
        }
        if e.cont {
            flags.push(cont.clone());
        }
        if e.ret {
            flags.push(RET.to_string());
        }
        if let Some(go) = clear(&flags) {
            let rest = flag_exits(&list[i + 1..], depth)?;
            if !rest.is_empty() {
                out.push(Stmt::If {
                    cond: go,
                    then_body: rest,
                    else_body: Vec::new(),
                });
            }
            break;
        }
    }
    Ok(out)
}

/// Marks registers that depend on a carried slot (`< carry`).
fn variant_regs(instrs: &[IrInstr], carry: usize) -> Vec<bool> {
    let mut v = vec![false; instrs.len()];
    for (i, instr) in instrs.iter().enumerate() {
        v[i] = match instr {
            IrInstr::Slot(s) => *s < carry,
            IrInstr::Const(_)
            | IrInstr::LoadAttr { .. }
            | IrInstr::LoadParam(_)
            | IrInstr::LoadBuiltin(_) => false,
            IrInstr::Neg(a)
            | IrInstr::Sin(a)
            | IrInstr::Cos(a)
            | IrInstr::Sqrt(a)
            | IrInstr::Abs(a)
            | IrInstr::Fn1(_, a)
            | IrInstr::LoopOut { of: a, .. } => v[*a],
            IrInstr::Add(a, b)
            | IrInstr::Sub(a, b)
            | IrInstr::Mul(a, b)
            | IrInstr::Div(a, b)
            | IrInstr::Min(a, b)
            | IrInstr::Max(a, b)
            | IrInstr::CmpLt(a, b)
            | IrInstr::Fn2(_, a, b) => v[*a] || v[*b],
            IrInstr::Fma(a, b, c)
            | IrInstr::Clamp(a, b, c)
            | IrInstr::Mix(a, b, c)
            | IrInstr::Select(a, b, c)
            | IrInstr::Noise3(a, b, c)
            | IrInstr::Fbm3(a, b, c)
            | IrInstr::XyzDist(a, b, c)
            | IrInstr::Curl3(a, b, c, _) => v[*a] || v[*b] || v[*c],
            IrInstr::NearPoints(a, b, c, d) => v[*a] || v[*b] || v[*c] || v[*d],
            IrInstr::Spatial { args, .. }
            | IrInstr::Rand { seed: args, .. }
            | IrInstr::Loop { args, .. } => args.iter().any(|&a| v[a]),
        };
    }
    v
}

/// Registers already emitted per e-class and per native loop.
struct EmitMemo<'a> {
    regs: BTreeMap<u32, usize>,
    loop_regs: BTreeMap<u32, usize>,
    loops: &'a [IrLoop],
}

impl<'a> EmitMemo<'a> {
    fn new(loops: &'a [IrLoop]) -> Self {
        Self {
            regs: BTreeMap::new(),
            loop_regs: BTreeMap::new(),
            loops,
        }
    }
}

/// Adds the source position to an error raised while lowering.
fn locate_error(e: WrangleError, (line, col): (u32, u32)) -> WrangleError {
    if line == 0 {
        return e;
    }
    let at = |m: String| format!("{m} (line {line}, column {col})");
    match e {
        WrangleError::Arity(f, m) => WrangleError::Arity(f, at(m)),
        WrangleError::Type(m) => WrangleError::Type(at(m)),
        WrangleError::UnknownFunction(m) => WrangleError::UnknownFunction(at(m)),
        WrangleError::UnknownSymbol(m) => WrangleError::UnknownSymbol(at(m)),
        WrangleError::Budget { what, limit } => WrangleError::Budget {
            what: at(what),
            limit,
        },
        other => other,
    }
}

fn emit_ssa_rec(
    eg: &EGraph,
    best_map: &BTreeMap<u32, (u32, ENode)>,
    id: EId,
    instrs: &mut Vec<IrInstr>,
    memo: &mut EmitMemo<'_>,
) -> usize {
    let root = eg.find(id).0;
    if let Some(&ssa) = memo.regs.get(&root) {
        return ssa;
    }
    let Some((_, node)) = best_map.get(&root) else {
        let ssa = instrs.len();
        instrs.push(IrInstr::Const(0.0));
        memo.regs.insert(root, ssa);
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
        ENode::Fn1(f, a) => IrInstr::Fn1(*f, emit_ssa_rec(eg, best_map, *a, instrs, memo)),
        ENode::Fn2(f, a, b) => {
            let sa = emit_ssa_rec(eg, best_map, *a, instrs, memo);
            let sb = emit_ssa_rec(eg, best_map, *b, instrs, memo);
            IrInstr::Fn2(*f, sa, sb)
        }
        ENode::Rand(lane, args) => IrInstr::Rand {
            lane: *lane,
            seed: args
                .iter()
                .map(|x| emit_ssa_rec(eg, best_map, *x, instrs, memo))
                .collect(),
        },
        ENode::Slot(s) => IrInstr::Slot(*s as usize),
        ENode::LoopOut { id, lane, args } => {
            let of = match memo.loop_regs.get(id) {
                Some(&r) => r,
                None => {
                    let a = args
                        .iter()
                        .map(|x| emit_ssa_rec(eg, best_map, *x, instrs, memo))
                        .collect();
                    let r = instrs.len();
                    instrs.push(IrInstr::Loop {
                        body: Box::new(memo.loops[*id as usize].clone()),
                        args: a,
                    });
                    memo.loop_regs.insert(*id, r);
                    r
                }
            };
            IrInstr::LoopOut {
                of,
                lane: *lane as usize,
            }
        }
    };
    let ssa = instrs.len();
    instrs.push(instr);
    memo.regs.insert(root, ssa);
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

pub(crate) fn read_attr_scalar(
    geo: &GeoDetail,
    domain: AttrDomain,
    name: &str,
    lane: u8,
    idx: usize,
) -> f32 {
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

#[inline]
pub(crate) fn eval_noise3(p: Vec3) -> f32 {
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
    // Wrapping steps: huge coordinates saturate at `i32::MAX` and must not overflow.
    let ix = i.x as i32;
    let iy = i.y as i32;
    let iz = i.z as i32;
    let (ix1, iy1, iz1) = (ix.wrapping_add(1), iy.wrapping_add(1), iz.wrapping_add(1));
    let n00 = h3(ix, iy, iz) + (h3(ix1, iy, iz) - h3(ix, iy, iz)) * u.x;
    let n10 = h3(ix, iy1, iz) + (h3(ix1, iy1, iz) - h3(ix, iy1, iz)) * u.x;
    let n01 = h3(ix, iy, iz1) + (h3(ix1, iy, iz1) - h3(ix, iy, iz1)) * u.x;
    let n11 = h3(ix, iy1, iz1) + (h3(ix1, iy1, iz1) - h3(ix, iy1, iz1)) * u.x;
    let ny0 = n00 + (n10 - n00) * u.y;
    let ny1 = n01 + (n11 - n01) * u.y;
    (ny0 + (ny1 - ny0) * u.z) * 2.0 - 1.0
}

#[inline]
pub(crate) fn eval_fbm3(mut p: Vec3, octaves: u32) -> f32 {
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

pub(crate) fn eval_nearpoints_count(geo: &GeoDetail, pos: Vec3, radius: f32) -> usize {
    let r2 = radius * radius;
    let mut count = 0usize;
    for pt in 0..geo.point_count {
        if geo.point_position(pt).distance_squared(pos) <= r2 {
            count += 1;
        }
    }
    count
}

pub(crate) fn eval_xyzdist(geo: &GeoDetail, pos: Vec3) -> f32 {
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
pub(crate) fn spatial_query_row(
    geo: &GeoDetail,
    op: &SpatialOp,
    a: &[f32],
    grid: &OnceLock<PointGrid>,
    surf: &OnceLock<SurfaceIndex>,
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
            compile("float s = 0.0; for (int i = 0; i < 2000000; i += 1) { s += 1.0; } @s = s;"),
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
