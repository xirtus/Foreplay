//! Clean-room Godot 4 ShaderLanguage Lexer.
//!
//! Mirrors `ShaderLanguage::_get_token` (`servers/rendering/shader_language.cpp`) with
//! exact byte/line/column spans and total, panic-free tokenization.

use super::ast::{ShaderCompileError, Span};

/// Maximum number of tokens allowed per shader compilation unit.
const MAX_TOKENS: usize = 250_000;

/// Single lexical token with source span.
#[derive(Clone, PartialEq, Debug)]
pub struct Token {
    pub kind: TokenKind,
    pub span: Span,
}

/// Token classification for Godot 4 `.gdshader`.
#[derive(Clone, PartialEq, Debug)]
pub enum TokenKind {
    // Literals & Identifiers
    Ident(String),
    IntLit(i64),
    UintLit(u64),
    FloatLit(f64),
    StringLit(String),

    // Keywords
    ShaderType,
    RenderMode,
    GroupUniforms,
    Uniform,
    Global,
    Instance,
    Varying,
    Flat,
    Smooth,
    Const,
    Struct,
    In,
    Out,
    InOut,
    Lowp,
    Mediump,
    Highp,
    If,
    Else,
    For,
    While,
    Do,
    Switch,
    Case,
    Default,
    Break,
    Continue,
    Return,
    Discard,
    True,
    False,

    // Punctuation
    LParen,
    RParen,
    LBrace,
    RBrace,
    LBracket,
    RBracket,
    Semi,
    Comma,
    Colon,
    Dot,
    Question,

    // Operators
    Plus,
    Minus,
    Star,
    Slash,
    Percent,
    PlusPlus,
    MinusMinus,
    Assign,
    PlusAssign,
    MinusAssign,
    StarAssign,
    SlashAssign,
    PercentAssign,
    ShlAssign,
    ShrAssign,
    AndAssign,
    OrAssign,
    XorAssign,
    Eq,
    Ne,
    Lt,
    Le,
    Gt,
    Ge,
    AndAnd,
    OrOr,
    Bang,
    Tilde,
    Amp,
    Pipe,
    Caret,
    Shl,
    Shr,

    Eof,
}

/// Tokenize preprocessed Godot 4 `.gdshader` source code.
pub fn tokenize(source: &str) -> Result<Vec<Token>, ShaderCompileError> {
    let mut tokens = Vec::new();
    let bytes = source.as_bytes();
    let n = bytes.len();
    let mut i = 0;
    let mut line: u32 = 1;
    let mut col: u32 = 1;

    while i < n {
        if tokens.len() >= MAX_TOKENS {
            return Err(ShaderCompileError::SyntaxError(format!(
                "Shader exceeded maximum token limit ({MAX_TOKENS})"
            )));
        }

        let b = bytes[i];

        if b == 0 {
            return Err(ShaderCompileError::SyntaxError(format!(
                "Unexpected NUL byte at {line}:{col}"
            )));
        }

        // Whitespace
        if b == b' ' || b == b'\t' || b == b'\r' {
            i += 1;
            col += 1;
            continue;
        }
        if b == b'\n' {
            i += 1;
            line += 1;
            col = 1;
            continue;
        }

        let start = i;
        let start_col = col;

        // String literal (e.g. inside future attributes/hints)
        if b == b'"' {
            i += 1;
            col += 1;
            let mut value = String::new();
            let mut closed = false;
            while i < n {
                let ch = source[i..].chars().next().unwrap();
                i += ch.len_utf8();
                col += 1;
                if ch == '\\' && i < n {
                    let esc = source[i..].chars().next().unwrap();
                    i += esc.len_utf8();
                    col += 1;
                    match esc {
                        'n' => value.push('\n'),
                        't' => value.push('\t'),
                        'r' => value.push('\r'),
                        '"' => value.push('"'),
                        '\\' => value.push('\\'),
                        other => value.push(other),
                    }
                } else if ch == '"' {
                    closed = true;
                    break;
                } else if ch == '\n' {
                    return Err(ShaderCompileError::SyntaxError(format!(
                        "Unterminated string literal at {line}:{start_col}"
                    )));
                } else {
                    value.push(ch);
                }
            }
            if !closed {
                return Err(ShaderCompileError::SyntaxError(format!(
                    "Unterminated string literal at {line}:{start_col}"
                )));
            }
            tokens.push(Token {
                kind: TokenKind::StringLit(value),
                span: Span::new(line, start_col, start, i - start),
            });
            continue;
        }

        // Identifiers & Keywords
        if b.is_ascii_alphabetic() || b == b'_' {
            while i < n && (bytes[i].is_ascii_alphanumeric() || bytes[i] == b'_') {
                i += 1;
                col += 1;
            }
            let text = &source[start..i];
            let kind = match text {
                "shader_type" => TokenKind::ShaderType,
                "render_mode" => TokenKind::RenderMode,
                "group_uniforms" => TokenKind::GroupUniforms,
                "uniform" => TokenKind::Uniform,
                "global" => TokenKind::Global,
                "instance" => TokenKind::Instance,
                "varying" => TokenKind::Varying,
                "flat" => TokenKind::Flat,
                "smooth" => TokenKind::Smooth,
                "const" => TokenKind::Const,
                "struct" => TokenKind::Struct,
                "in" => TokenKind::In,
                "out" => TokenKind::Out,
                "inout" => TokenKind::InOut,
                "lowp" => TokenKind::Lowp,
                "mediump" => TokenKind::Mediump,
                "highp" => TokenKind::Highp,
                "if" => TokenKind::If,
                "else" => TokenKind::Else,
                "for" => TokenKind::For,
                "while" => TokenKind::While,
                "do" => TokenKind::Do,
                "switch" => TokenKind::Switch,
                "case" => TokenKind::Case,
                "default" => TokenKind::Default,
                "break" => TokenKind::Break,
                "continue" => TokenKind::Continue,
                "return" => TokenKind::Return,
                "discard" => TokenKind::Discard,
                "true" => TokenKind::True,
                "false" => TokenKind::False,
                _ => TokenKind::Ident(text.to_string()),
            };
            tokens.push(Token {
                kind,
                span: Span::new(line, start_col, start, i - start),
            });
            continue;
        }

        // Numeric literals: hex, int, uint, float (including `.5`, `1.`, `1e-5`, `1.0f`)
        if b.is_ascii_digit() || (b == b'.' && i + 1 < n && bytes[i + 1].is_ascii_digit()) {
            let mut is_float = false;

            if b == b'0' && i + 1 < n && (bytes[i + 1] == b'x' || bytes[i + 1] == b'X') {
                i += 2;
                col += 2;
                let hex_start = i;
                while i < n && bytes[i].is_ascii_hexdigit() {
                    i += 1;
                    col += 1;
                }
                if i == hex_start {
                    return Err(ShaderCompileError::SyntaxError(format!(
                        "Invalid hex literal at {line}:{start_col}"
                    )));
                }
                let is_uint = if i < n && (bytes[i] == b'u' || bytes[i] == b'U') {
                    i += 1;
                    col += 1;
                    true
                } else {
                    false
                };
                let hex_str =
                    &source[hex_start..hex_start + (i - hex_start - usize::from(is_uint))];
                let val = u64::from_str_radix(hex_str, 16).map_err(|_| {
                    ShaderCompileError::SyntaxError(format!(
                        "Hex literal overflow at {line}:{start_col}"
                    ))
                })?;
                let kind = if is_uint {
                    TokenKind::UintLit(val)
                } else {
                    TokenKind::IntLit(val as i64)
                };
                tokens.push(Token {
                    kind,
                    span: Span::new(line, start_col, start, i - start),
                });
                continue;
            }

            while i < n && bytes[i].is_ascii_digit() {
                i += 1;
                col += 1;
            }
            if i < n && bytes[i] == b'.' {
                is_float = true;
                i += 1;
                col += 1;
                while i < n && bytes[i].is_ascii_digit() {
                    i += 1;
                    col += 1;
                }
            }
            if i < n && (bytes[i] == b'e' || bytes[i] == b'E') {
                is_float = true;
                i += 1;
                col += 1;
                if i < n && (bytes[i] == b'+' || bytes[i] == b'-') {
                    i += 1;
                    col += 1;
                }
                let exp_start = i;
                while i < n && bytes[i].is_ascii_digit() {
                    i += 1;
                    col += 1;
                }
                if i == exp_start {
                    return Err(ShaderCompileError::SyntaxError(format!(
                        "Invalid float exponent at {line}:{start_col}"
                    )));
                }
            }

            let num_end = i;
            let mut is_uint = false;
            if i < n && (bytes[i] == b'f' || bytes[i] == b'F') {
                is_float = true;
                i += 1;
                col += 1;
            } else if i < n && (bytes[i] == b'u' || bytes[i] == b'U') {
                if is_float {
                    return Err(ShaderCompileError::SyntaxError(format!(
                        "Cannot attach unsigned suffix 'u' to float literal at {line}:{start_col}"
                    )));
                }
                is_uint = true;
                i += 1;
                col += 1;
            }

            let num_slice = &source[start..num_end];
            let kind = if is_float {
                let v = num_slice.parse::<f64>().map_err(|_| {
                    ShaderCompileError::SyntaxError(format!(
                        "Invalid float literal '{num_slice}' at {line}:{start_col}"
                    ))
                })?;
                TokenKind::FloatLit(v)
            } else if is_uint {
                let v = num_slice.parse::<u64>().map_err(|_| {
                    ShaderCompileError::SyntaxError(format!(
                        "Invalid uint literal '{num_slice}' at {line}:{start_col}"
                    ))
                })?;
                TokenKind::UintLit(v)
            } else {
                let v = num_slice.parse::<i64>().map_err(|_| {
                    ShaderCompileError::SyntaxError(format!(
                        "Invalid int literal '{num_slice}' at {line}:{start_col}"
                    ))
                })?;
                TokenKind::IntLit(v)
            };

            tokens.push(Token {
                kind,
                span: Span::new(line, start_col, start, i - start),
            });
            continue;
        }

        // Three-char operators (match raw bytes to avoid UTF-8 boundary panics on multi-byte chars)
        if i + 2 < n {
            let kind3 = match &bytes[i..i + 3] {
                b"<<=" => Some(TokenKind::ShlAssign),
                b">>=" => Some(TokenKind::ShrAssign),
                _ => None,
            };
            if let Some(kind) = kind3 {
                i += 3;
                col += 3;
                tokens.push(Token {
                    kind,
                    span: Span::new(line, start_col, start, 3),
                });
                continue;
            }
        }

        // Two-char operators
        if i + 1 < n {
            let kind2 = match &bytes[i..i + 2] {
                b"++" => Some(TokenKind::PlusPlus),
                b"--" => Some(TokenKind::MinusMinus),
                b"+=" => Some(TokenKind::PlusAssign),
                b"-=" => Some(TokenKind::MinusAssign),
                b"*=" => Some(TokenKind::StarAssign),
                b"/=" => Some(TokenKind::SlashAssign),
                b"%=" => Some(TokenKind::PercentAssign),
                b"&=" => Some(TokenKind::AndAssign),
                b"|=" => Some(TokenKind::OrAssign),
                b"^=" => Some(TokenKind::XorAssign),
                b"==" => Some(TokenKind::Eq),
                b"!=" => Some(TokenKind::Ne),
                b"<=" => Some(TokenKind::Le),
                b">=" => Some(TokenKind::Ge),
                b"&&" => Some(TokenKind::AndAnd),
                b"||" => Some(TokenKind::OrOr),
                b"<<" => Some(TokenKind::Shl),
                b">>" => Some(TokenKind::Shr),
                _ => None,
            };
            if let Some(kind) = kind2 {
                i += 2;
                col += 2;
                tokens.push(Token {
                    kind,
                    span: Span::new(line, start_col, start, 2),
                });
                continue;
            }
        }

        // Single-char operators & punctuation
        let kind1 = match b {
            b'(' => TokenKind::LParen,
            b')' => TokenKind::RParen,
            b'{' => TokenKind::LBrace,
            b'}' => TokenKind::RBrace,
            b'[' => TokenKind::LBracket,
            b']' => TokenKind::RBracket,
            b';' => TokenKind::Semi,
            b',' => TokenKind::Comma,
            b':' => TokenKind::Colon,
            b'.' => TokenKind::Dot,
            b'?' => TokenKind::Question,
            b'+' => TokenKind::Plus,
            b'-' => TokenKind::Minus,
            b'*' => TokenKind::Star,
            b'/' => TokenKind::Slash,
            b'%' => TokenKind::Percent,
            b'=' => TokenKind::Assign,
            b'<' => TokenKind::Lt,
            b'>' => TokenKind::Gt,
            b'!' => TokenKind::Bang,
            b'~' => TokenKind::Tilde,
            b'&' => TokenKind::Amp,
            b'|' => TokenKind::Pipe,
            b'^' => TokenKind::Caret,
            _ => {
                let ch = source[i..].chars().next().unwrap_or('?');
                return Err(ShaderCompileError::SyntaxError(format!(
                    "Unexpected character '{ch}' at {line}:{start_col}"
                )));
            }
        };

        i += 1;
        col += 1;
        tokens.push(Token {
            kind: kind1,
            span: Span::new(line, start_col, start, 1),
        });
    }

    tokens.push(Token {
        kind: TokenKind::Eof,
        span: Span::new(line, col, n, 0),
    });

    Ok(tokens)
}
