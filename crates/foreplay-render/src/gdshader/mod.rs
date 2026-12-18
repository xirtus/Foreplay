//! Godot 4 `.gdshader` AST, Preprocessor, Lexer, Parser, Typechecker, WGSL Emitter,
//! and `VisualShaderGraph` compiler submodules.
//!
//! Mirrors `ShaderLanguage` (`servers/rendering/shader_language.cpp`),
//! `ShaderPreprocessor` (`servers/rendering/shader_preprocessor.cpp`), and
//! `VisualShader` (`scene/resources/visual_shader.cpp`).

pub mod ast;
pub mod lexer;
pub mod parser;
pub mod preprocessor;
pub mod typecheck;
pub mod visual;
pub mod wgsl_emit;

use std::collections::BTreeMap;

use ast::ShaderCompileError;
use preprocessor::{IncludeResolver, NoopIncludeResolver, PreprocessOptions};
use wgsl_emit::CompiledShader;

/// Options for compiling `.gdshader` source (custom `#define`s and `#include` resolver).
#[derive(Debug)]
pub struct CompileOptions<'a> {
    pub defines: BTreeMap<String, String>,
    pub include_resolver: &'a dyn IncludeResolver,
}

impl Default for CompileOptions<'static> {
    fn default() -> Self {
        static NOOP: NoopIncludeResolver = NoopIncludeResolver;
        Self {
            defines: BTreeMap::new(),
            include_resolver: &NOOP,
        }
    }
}

impl<'a> CompileOptions<'a> {
    /// Create compile options backed by a custom `#include` resolver.
    #[must_use]
    pub fn with_resolver(resolver: &'a dyn IncludeResolver) -> Self {
        Self {
            defines: BTreeMap::new(),
            include_resolver: resolver,
        }
    }

    /// Add a preprocessor `#define` symbol.
    #[must_use]
    pub fn define(mut self, name: impl Into<String>, value: impl Into<String>) -> Self {
        self.defines.insert(name.into(), value.into());
        self
    }
}

/// Full compilation pipeline returning WGSL, typed `RenderPipelineState`, uniform/UBO
/// reflection, varyings, entry points, and usage metadata.
pub fn compile_gdshader_with_options(
    source: &str,
    options: &CompileOptions<'_>,
) -> Result<CompiledShader, ShaderCompileError> {
    let pp_opts = PreprocessOptions {
        defines: options.defines.clone(),
        resolver: options.include_resolver,
    };
    let preprocessed = preprocessor::preprocess(source, &pp_opts)?;
    let tokens = lexer::tokenize(&preprocessed)?;
    let ast = parser::parse_tokens(&tokens, &preprocessed)?;
    let checked = typecheck::typecheck(ast)?;
    Ok(wgsl_emit::emit_wgsl_program(&checked))
}

/// Compile `.gdshader` source with default options into a full `CompiledShader` bundle.
pub fn compile_gdshader(source: &str) -> Result<CompiledShader, ShaderCompileError> {
    compile_gdshader_with_options(source, &CompileOptions::default())
}

/// Backward-compatible convenience entry point returning only the compiled WGSL text.
pub fn compile_gdshader_to_wgsl(source: &str) -> Result<String, ShaderCompileError> {
    Ok(compile_gdshader(source)?.wgsl)
}

/// Compile `.gdshader` source with custom preprocessor/include options into WGSL text.
pub fn compile_gdshader_to_wgsl_with_options(
    source: &str,
    options: &CompileOptions<'_>,
) -> Result<String, ShaderCompileError> {
    Ok(compile_gdshader_with_options(source, options)?.wgsl)
}
