//! Safe deterministic GDScript 2.0 execution VM (`GdVm`).
//!
//! Mirrors `GDScriptFunction::call` (`modules/gdscript/gdscript_vm.cpp`) with bounded
//! execution budgets, `IrNode` property binding, `@onready` deferred initialization,
//! `const` type inference & immutability, `static func` dispatch, strict `Array[T]` /
//! `Dictionary[K, V]` runtime enforcement, full structural `match` patterns with `when`
//! guards, multi-emitter `await` + signal graph routing, and `preload()` / `load()`
//! resource resolver hooks.

use crate::builtins_catalog::{
    eval_global_builtin, eval_method, eval_method_ref, eval_node_builtin, ir_as_cow_str,
    join_ir_args,
};
use crate::callable::GdCallable;
use crate::coroutines::{AwaitTarget, CoroutineId, GdCoroutineFrame, GdCoroutineOutcome};
use crate::types::{GdType, map_type_tag};
use crate::{GdScriptModule, parse_gdscript};
use foreplay_ir::{IrNode, IrValue};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::fmt;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

static LAMBDA_COUNTER: AtomicU64 = AtomicU64::new(1);
static EMPTY_LOCALS: BTreeMap<String, IrValue> = BTreeMap::new();
static EMPTY_TYPES: BTreeMap<String, GdType> = BTreeMap::new();

const INLINE_ARG_CAP: usize = 4;

/// Maximum nesting depth allowed when parsing GDScript expressions, values,
/// patterns, and statement blocks (`(((...)))`, `[[[...]]]`, `not not ...`).
pub const MAX_PARSE_DEPTH: usize = 128;

/// Maximum nested user-function call stack depth allowed during VM execution
/// (`func f(): return f()`).
pub const MAX_CALL_DEPTH: usize = 64;

/// Stack-backed argument buffer avoiding heap allocation for calls with `<= 4` arguments.
enum InlineArgs {
    Inline {
        buf: [IrValue; INLINE_ARG_CAP],
        len: usize,
    },
    Heap(Vec<IrValue>),
}

impl InlineArgs {
    #[inline]
    fn with_capacity(cap: usize) -> Self {
        if cap <= INLINE_ARG_CAP {
            Self::Inline {
                buf: [const { IrValue::Nil }; INLINE_ARG_CAP],
                len: 0,
            }
        } else {
            Self::Heap(Vec::with_capacity(cap))
        }
    }

    #[inline]
    fn push(&mut self, val: IrValue) {
        match self {
            Self::Inline { buf, len } if *len < INLINE_ARG_CAP => {
                buf[*len] = val;
                *len += 1;
            }
            Self::Inline { buf, len } => {
                let mut v = Vec::with_capacity(*len + 1);
                for slot in &mut buf[..*len] {
                    v.push(std::mem::replace(slot, IrValue::Nil));
                }
                v.push(val);
                *self = Self::Heap(v);
            }
            Self::Heap(v) => v.push(val),
        }
    }

    #[inline]
    fn as_slice(&self) -> &[IrValue] {
        match self {
            Self::Inline { buf, len } => &buf[..*len],
            Self::Heap(v) => v.as_slice(),
        }
    }

    #[inline]
    fn as_mut_slice(&mut self) -> &mut [IrValue] {
        match self {
            Self::Inline { buf, len } => &mut buf[..*len],
            Self::Heap(v) => v.as_mut_slice(),
        }
    }

    #[inline]
    fn from_slice(args: &[IrValue]) -> Self {
        let mut out = Self::with_capacity(args.len());
        for a in args {
            out.push(a.clone());
        }
        out
    }
}

/// Transparent `Arc<FunctionAst>` + compiled slot-bytecode cache eliminating AST clones
/// and per-call `BTreeMap` / `IrNode` overhead on pure numeric/vector hot paths.
#[derive(Clone, Default, Debug)]
struct CompiledFuncCache {
    asts: BTreeMap<String, Arc<FunctionAst>>,
    slots: BTreeMap<String, Option<Arc<CompiledSlotFunc>>>,
    slot_scratch: Vec<SlotVal>,
    inferred_scratch: Vec<SlotType>,
}

impl PartialEq for CompiledFuncCache {
    fn eq(&self, _other: &Self) -> bool {
        true
    }
}

/// Updates an existing map entry in place without re-allocating the key `String`.
#[inline]
fn set_map_value(map: &mut BTreeMap<String, IrValue>, key: &str, val: IrValue) {
    if let Some(slot) = map.get_mut(key) {
        *slot = val;
    } else {
        map.insert(key.to_owned(), val);
    }
}

#[inline]
fn restore_locals(
    locals: &mut BTreeMap<String, IrValue>,
    prev_bindings: &mut Vec<(String, Option<IrValue>)>,
) {
    while let Some((k, prev)) = prev_bindings.pop() {
        if let Some(old) = prev {
            locals.insert(k, old);
        } else {
            locals.remove(&k);
        }
    }
}

/// Execution errors produced by `GdVm`.
#[derive(Clone, PartialEq, Eq, Debug, thiserror::Error, Serialize, Deserialize)]
pub enum VmError {
    #[error("execution budget exceeded: maximum {budget} steps allowed")]
    BudgetExceeded { budget: usize },
    #[error("call stack depth exceeded: maximum {max_depth} frames allowed")]
    CallDepthExceeded { max_depth: usize },
    #[error("variable '{name}' not found")]
    VariableNotFound { name: String },
    #[error("method '{name}' not found")]
    MethodNotFound { name: String },
    #[error("type error: {message}")]
    TypeError { message: String },
    #[error("division by zero")]
    DivisionByZero,
    #[error("syntax error parsing function body: {message}")]
    ParseError { message: String },
}

/// Execution outcome of a VM function invocation.
#[derive(Clone, PartialEq, Debug, Default, Serialize, Deserialize)]
pub struct VmExecutionResult {
    pub return_value: Option<IrValue>,
    pub emitted_signals: Vec<(String, Vec<IrValue>)>,
    pub logs: Vec<String>,
    pub steps_executed: usize,
}

/// Resource resolver hook powering GDScript `preload(path)` and `load(path)`.
///
/// Allows host runtimes (`foreplay-player`, `foreplay-editor`, `foreplay-assets`) to
/// resolve `.tscn`, `.tres`, `.gd`, and packed resource dependencies deterministically.
pub trait GdResourceResolver: fmt::Debug + Send + Sync {
    /// Load or resolve a resource path (e.g. `"res://scenes/bullet.tscn"`).
    fn load_resource(&self, path: &str) -> Result<IrValue, String>;
}

/// In-memory map-backed `GdResourceResolver` for tests and headless simulation.
#[derive(Clone, Default, Debug)]
pub struct MapResourceResolver {
    resources: BTreeMap<String, IrValue>,
}

impl MapResourceResolver {
    #[must_use]
    pub fn new() -> Self {
        Self {
            resources: BTreeMap::new(),
        }
    }

    /// Insert an arbitrary resource `IrValue` at `path`.
    pub fn insert(&mut self, path: impl Into<String>, value: IrValue) -> &mut Self {
        self.resources.insert(path.into(), value);
        self
    }

    /// Builder-style resource insertion.
    #[must_use]
    pub fn with_resource(mut self, path: impl Into<String>, value: IrValue) -> Self {
        self.insert(path, value);
        self
    }

    /// Register a `PackedScene` descriptor map at `path`.
    #[must_use]
    pub fn with_scene(mut self, path: impl Into<String>, root_name: impl Into<String>) -> Self {
        let p = path.into();
        let mut scene = BTreeMap::new();
        scene.insert("__type__".into(), IrValue::String("PackedScene".into()));
        scene.insert("resource_path".into(), IrValue::String(p.clone()));
        scene.insert("root_name".into(), IrValue::String(root_name.into()));
        self.resources.insert(p, IrValue::Map(scene));
        self
    }
}

impl GdResourceResolver for MapResourceResolver {
    fn load_resource(&self, path: &str) -> Result<IrValue, String> {
        self.resources
            .get(path)
            .cloned()
            .ok_or_else(|| format!("resource not found: '{path}'"))
    }
}

/// Closure-backed `GdResourceResolver`.
pub struct FnResourceResolver<F>(pub F);

impl<F> fmt::Debug for FnResourceResolver<F> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("FnResourceResolver(..)")
    }
}

impl<F> GdResourceResolver for FnResourceResolver<F>
where
    F: Fn(&str) -> Result<IrValue, String> + Send + Sync,
{
    fn load_resource(&self, path: &str) -> Result<IrValue, String> {
        (self.0)(path)
    }
}

/// Cloneable/comparable wrapper holding an optional `GdResourceResolver`.
#[derive(Clone, Default, Debug)]
pub struct ResourceResolverHandle(Option<Arc<dyn GdResourceResolver>>);

impl PartialEq for ResourceResolverHandle {
    fn eq(&self, other: &Self) -> bool {
        match (&self.0, &other.0) {
            (None, None) => true,
            (Some(a), Some(b)) => Arc::ptr_eq(a, b),
            _ => false,
        }
    }
}

/// A connected signal listener registered via `emitter.signal_name.connect(callable)`
/// or `GdVm::connect_signal`.
#[derive(Clone, PartialEq, Debug, Serialize, Deserialize)]
pub struct GdSignalConnection {
    pub emitter: Option<String>,
    pub signal_name: String,
    pub callable: GdCallable,
}

#[derive(Clone, PartialEq, Debug)]
pub enum AssignOp {
    Assign,
    AddAssign,
    SubAssign,
    MulAssign,
    DivAssign,
}

#[derive(Clone, PartialEq, Debug)]
pub enum AssignTarget {
    Variable(String),
    Property { base: String, prop: String },
    Subscript { base: String, index: Box<Expr> },
}

#[derive(Clone, PartialEq, Debug)]
pub enum BinOp {
    Add,
    Sub,
    Mul,
    Div,
    Mod,
    Eq,
    Ne,
    Lt,
    Le,
    Gt,
    Ge,
    And,
    Or,
}

#[derive(Clone, PartialEq, Debug)]
pub enum UnaryOp {
    Neg,
    Not,
}

#[derive(Clone, PartialEq, Debug)]
pub enum GdPattern {
    Wildcard,
    Literal(IrValue),
    /// Constant identifier lookup inside a `match` arm (resolved against `GdVm::constants`).
    Const(String),
    Bind(String),
    Array {
        prefix: Vec<GdPattern>,
        has_rest: bool,
        rest_bind: Option<String>,
        suffix: Vec<GdPattern>,
    },
    Dict {
        pairs: Vec<(String, Option<GdPattern>)>,
        open: bool,
    },
}

#[derive(Clone, PartialEq, Debug)]
pub struct MatchArm {
    pub patterns: Vec<GdPattern>,
    pub guard: Option<Expr>,
    pub body: Vec<Stmt>,
}

#[derive(Clone, PartialEq, Debug)]
pub enum Expr {
    Literal(IrValue),
    Var(String),
    PropAccess {
        base: Box<Expr>,
        prop: String,
    },
    Binary {
        op: BinOp,
        left: Box<Expr>,
        right: Box<Expr>,
    },
    Unary {
        op: UnaryOp,
        expr: Box<Expr>,
    },
    Call {
        func_name: String,
        args: Vec<Expr>,
    },
    MethodCall {
        target: Box<Expr>,
        method: String,
        args: Vec<Expr>,
    },
    Lambda {
        parameters: Vec<(String, Option<IrValue>)>,
        body: Vec<Stmt>,
    },
    SuperCall {
        method: Option<String>,
        args: Vec<Expr>,
    },
    Await(Box<Expr>),
    ArrayLit(Vec<Expr>),
    DictLit(Vec<(Expr, Expr)>),
    Subscript {
        base: Box<Expr>,
        index: Box<Expr>,
    },
}

#[derive(Clone, PartialEq, Debug)]
pub enum Stmt {
    Pass,
    VarDecl {
        name: String,
        type_hint: Option<GdType>,
        inferred: bool,
        init: Option<Expr>,
    },
    Assign {
        target: AssignTarget,
        op: AssignOp,
        expr: Expr,
    },
    If {
        condition: Expr,
        body: Vec<Stmt>,
        elifs: Vec<(Expr, Vec<Stmt>)>,
        else_body: Option<Vec<Stmt>>,
    },
    While {
        condition: Expr,
        body: Vec<Stmt>,
    },
    For {
        var_name: String,
        range_start: Expr,
        range_end: Expr,
        body: Vec<Stmt>,
    },
    ForIn {
        var_name: String,
        collection: Expr,
        body: Vec<Stmt>,
    },
    Match {
        expr: Expr,
        arms: Vec<MatchArm>,
    },
    Call(Expr),
    Return(Option<Expr>),
    Await(Expr),
}

#[derive(Clone, PartialEq, Debug)]
pub struct FunctionAst {
    pub name: String,
    pub parameters: Vec<String>,
    pub default_args: BTreeMap<String, IrValue>,
    pub body: Vec<Stmt>,
    pub is_static: bool,
}

/// Deterministic GDScript 2.0 Virtual Machine executing scripts bound to `IrNode` instances.
#[derive(Clone, PartialEq, Debug)]
pub struct GdVm {
    pub module: GdScriptModule,
    pub member_vars: BTreeMap<String, IrValue>,
    pub constants: BTreeMap<String, IrValue>,
    pub functions: BTreeMap<String, FunctionAst>,
    pub max_step_budget: usize,
    pub suspended_coroutines: BTreeMap<CoroutineId, GdCoroutineFrame>,
    pub next_coroutine_id: CoroutineId,
    pub base_classes: BTreeMap<String, Box<GdVm>>,
    pub var_types: BTreeMap<String, GdType>,
    pub bound_node: Option<IrNode>,
    pub onready_initialized: bool,
    pub signal_connections: Vec<GdSignalConnection>,
    pub preloaded_resources: BTreeMap<String, IrValue>,
    resource_resolver: ResourceResolverHandle,
    compiled_funcs: CompiledFuncCache,
}

impl GdVm {
    pub const DEFAULT_STEP_BUDGET: usize = 10_000;

    /// Compiles GDScript source into a `GdVm` instance.
    pub fn from_source(source: &str) -> Result<Self, VmError> {
        Self::compile_source(source, ResourceResolverHandle(None))
    }

    /// Compiles GDScript source with a `GdResourceResolver` hook for compile-time `preload()`
    /// and runtime `load()` resolution.
    pub fn from_source_with_resolver(
        source: &str,
        resolver: Arc<dyn GdResourceResolver>,
    ) -> Result<Self, VmError> {
        Self::compile_source(source, ResourceResolverHandle(Some(resolver)))
    }

    /// Installs or replaces the runtime `GdResourceResolver` hook on this VM.
    pub fn set_resource_resolver(&mut self, resolver: Arc<dyn GdResourceResolver>) {
        self.resource_resolver = ResourceResolverHandle(Some(resolver));
    }

    fn compile_source(source: &str, resolver: ResourceResolverHandle) -> Result<Self, VmError> {
        let module = parse_gdscript(source).map_err(|e| VmError::ParseError {
            message: e.to_string(),
        })?;

        let functions = parse_source_functions(source)?;
        let compiled_funcs = CompiledFuncCache {
            asts: functions
                .iter()
                .map(|(k, v)| (k.clone(), Arc::new(v.clone())))
                .collect(),
            slots: BTreeMap::new(),
            slot_scratch: Vec::new(),
            inferred_scratch: Vec::new(),
        };

        let mut vm = Self {
            module: module.clone(),
            member_vars: BTreeMap::new(),
            constants: BTreeMap::new(),
            functions,
            max_step_budget: Self::DEFAULT_STEP_BUDGET,
            suspended_coroutines: BTreeMap::new(),
            next_coroutine_id: 1,
            base_classes: BTreeMap::new(),
            var_types: BTreeMap::new(),
            bound_node: None,
            onready_initialized: false,
            signal_connections: Vec::new(),
            preloaded_resources: BTreeMap::new(),
            resource_resolver: resolver,
            compiled_funcs,
        };

        // 1. Pre-evaluate top-level `const` declarations with full expression support & type inference.
        vm.initialize_top_level_consts(source)?;

        // 2. Preload static `preload("...")` paths discovered across functions and initializers.
        vm.warm_preload_cache(source)?;

        // 3. Initialize `@export` member vars (with strict GdType enforcement).
        for export in &module.exports {
            if let Some(hint) = &export.type_hint {
                vm.var_types
                    .insert(export.name.clone(), GdType::parse(hint));
            }
            if let Some(val) = &export.default_value {
                let final_val = if let Some(t) = vm.var_types.get(&export.name) {
                    t.coerce_value(val.clone())
                        .map_err(|e| VmError::TypeError { message: e })?
                } else {
                    val.clone()
                };
                vm.member_vars.insert(export.name.clone(), final_val);
            }
        }

        // 4. Register `@onready` variable types (values deferred until `ready()`!).
        let mut onready_names = std::collections::HashSet::new();
        for onready in &module.onready_vars {
            onready_names.insert(onready.name.clone());
            if let Some(hint) = &onready.type_hint {
                vm.var_types
                    .insert(onready.name.clone(), GdType::parse(hint));
            }
            vm.member_vars
                .entry(onready.name.clone())
                .or_insert(IrValue::Nil);
        }

        // 5. Initialize plain top-level `var` declarations (skipping `@onready` vars).
        let mut prev_was_onready = false;
        for line in source.lines() {
            let trimmed = strip_inline_comment(line).trim();
            let indent = line.len() - line.trim_start().len();
            if trimmed.is_empty() {
                continue;
            }
            if indent > 0 {
                continue;
            }
            if trimmed == "@onready" {
                prev_was_onready = true;
                continue;
            }
            if trimmed.starts_with("@onready ") {
                prev_was_onready = false;
                continue;
            }
            if let Some(rest) = trimmed.strip_prefix("var ") {
                if prev_was_onready {
                    prev_was_onready = false;
                    continue;
                }
                let (name, explicit_type, inferred, expr_str) = parse_var_header(rest);
                if onready_names.contains(name) {
                    continue;
                }
                if let Some(t) = explicit_type {
                    vm.var_types.insert(name.to_string(), GdType::parse(t));
                }
                if let Some(expr_s) = expr_str {
                    let expr = parse_expression(expr_s)?;
                    let mut init_ctx = ExecutionContext::new(500, "<init>", false);
                    let val = vm.eval_expr(&expr, &EMPTY_LOCALS, &mut init_ctx)?;
                    if inferred && !vm.var_types.contains_key(name) {
                        let inf_ty = GdType::infer_from_value(&val);
                        if inf_ty != GdType::Any {
                            vm.var_types.insert(name.to_string(), inf_ty);
                        }
                    }
                    let final_val = if let Some(t) = vm.var_types.get(name) {
                        t.coerce_value(val)
                            .map_err(|e| VmError::TypeError { message: e })?
                    } else {
                        val
                    };
                    vm.member_vars.insert(name.to_string(), final_val);
                } else {
                    vm.member_vars
                        .entry(name.to_string())
                        .or_insert(IrValue::Nil);
                }
            } else {
                prev_was_onready = false;
            }
        }

        Ok(vm)
    }

    fn initialize_top_level_consts(&mut self, source: &str) -> Result<(), VmError> {
        let mut parsed_const_lines = std::collections::HashSet::new();
        for line in source.lines() {
            let indent = line.len() - line.trim_start().len();
            if indent > 0 {
                continue;
            }
            let trimmed = strip_inline_comment(line).trim();
            if let Some(rest) = trimmed.strip_prefix("const ") {
                let (name, explicit_type, _inferred, expr_str) = parse_var_header(rest);
                if let Some(expr_s) = expr_str {
                    let expr = parse_expression(expr_s)?;
                    let mut ctx = ExecutionContext::new(500, "<const>", false);
                    let raw_val = self.eval_expr(&expr, &EMPTY_LOCALS, &mut ctx)?;
                    let (final_ty, final_val) = if let Some(t_str) = explicit_type {
                        let ty = GdType::parse(t_str);
                        let coerced = ty
                            .coerce_value(raw_val)
                            .map_err(|e| VmError::TypeError { message: e })?;
                        (ty, coerced)
                    } else {
                        let ty = GdType::infer_from_value(&raw_val);
                        (ty, raw_val)
                    };
                    self.var_types.insert(name.to_string(), final_ty.clone());
                    self.constants.insert(name.to_string(), final_val.clone());
                    parsed_const_lines.insert(name.to_string());

                    // Sync evaluated value & inferred type back into `module.constants`
                    if let Some(cdef) = self.module.constants.iter_mut().find(|c| c.name == name) {
                        cdef.inferred_type = final_ty;
                        cdef.value = final_val;
                    }
                }
            }
        }

        for c in &self.module.constants {
            if !parsed_const_lines.contains(&c.name) {
                self.var_types
                    .insert(c.name.clone(), c.inferred_type.clone());
                self.constants.insert(c.name.clone(), c.value.clone());
            }
        }
        Ok(())
    }

    fn warm_preload_cache(&mut self, source: &str) -> Result<(), VmError> {
        // Scan all string-literal `preload("...")` invocations so compile-time preload works
        // deterministically via the active resolver before any method runs.
        let mut cursor = source;
        while let Some(pos) = cursor.find("preload(") {
            let after = &cursor[pos + "preload(".len()..];
            if let Some(close) = after.find(')') {
                let inner = after[..close].trim();
                if inner.len() >= 2
                    && ((inner.starts_with('"') && inner.ends_with('"'))
                        || (inner.starts_with('\'') && inner.ends_with('\'')))
                {
                    let path = &inner[1..inner.len() - 1];
                    if !self.preloaded_resources.contains_key(path)
                        && let Some(ref resolver) = self.resource_resolver.0
                    {
                        let loaded = resolver
                            .load_resource(path)
                            .map_err(|e| VmError::TypeError { message: e })?;
                        self.preloaded_resources.insert(path.to_string(), loaded);
                    }
                }
                cursor = &after[close + 1..];
            } else {
                break;
            }
        }
        Ok(())
    }

    /// Registers a base or sibling class VM for `super` and `ClassName.static_func()` dispatch.
    pub fn register_base_class(&mut self, class_name: &str, base_vm: GdVm) {
        self.base_classes
            .insert(class_name.to_string(), Box::new(base_vm));
    }

    /// Connects a `GdCallable` listener to `(emitter, signal_name)`.
    pub fn connect_signal(
        &mut self,
        emitter: Option<String>,
        signal_name: impl Into<String>,
        callable: GdCallable,
    ) {
        let sig = signal_name.into();
        if !self
            .signal_connections
            .iter()
            .any(|c| c.emitter == emitter && c.signal_name == sig && c.callable == callable)
        {
            self.signal_connections.push(GdSignalConnection {
                emitter,
                signal_name: sig,
                callable,
            });
        }
    }

    /// Disconnects a previously registered `GdCallable` listener.
    pub fn disconnect_signal(
        &mut self,
        emitter: Option<&str>,
        signal_name: &str,
        callable: &GdCallable,
    ) -> bool {
        let before = self.signal_connections.len();
        self.signal_connections.retain(|c| {
            !(c.emitter.as_deref() == emitter
                && c.signal_name == signal_name
                && &c.callable == callable)
        });
        self.signal_connections.len() != before
    }

    /// Resolves a function AST via the O(1) `Arc` cache (zero AST cloning on calls).
    #[inline]
    fn resolve_function(&mut self, name: &str) -> Option<Arc<FunctionAst>> {
        if let Some(cached) = self.compiled_funcs.asts.get(name) {
            return Some(Arc::clone(cached));
        }
        let ast = self.functions.get(name)?;
        let arc = Arc::new(ast.clone());
        self.compiled_funcs
            .asts
            .insert(name.to_owned(), Arc::clone(&arc));
        Some(arc)
    }

    #[inline]
    fn resolve_slot_function(&mut self, name: &str, func: &FunctionAst) -> Option<Arc<CompiledSlotFunc>> {
        if let Some(entry) = self.compiled_funcs.slots.get(name) {
            let valid = match entry {
                Some(compiled) => {
                    compiled.const_count == self.constants.len()
                        && compiled.func_is_static == func.is_static
                        && compiled
                            .members
                            .iter()
                            .all(|m| self.var_types.get(&m.name) == m.expected_type.as_ref())
                        && compiled
                            .consts
                            .iter()
                            .all(|c| {
                                self.constants
                                    .get(&c.name)
                                    .is_some_and(|v| std::mem::discriminant(v) == c.expected_disc)
                            })
                }
                None => true,
            };
            if valid {
                return entry.clone();
            }
        }
        let compiled = compile_slot_func(
            func,
            &self.constants,
            &self.var_types,
            &self.member_vars,
            self.module.class_name.as_deref(),
            &self.base_classes,
            &self.module.signals,
        )
        .map(Arc::new);
        self.compiled_funcs
            .slots
            .insert(name.to_owned(), compiled.clone());
        compiled
    }

    fn try_call_slot_method(
        &mut self,
        method_name: &str,
        func: &FunctionAst,
        args: &[IrValue],
        node: Option<&mut IrNode>,
    ) -> Option<Result<VmExecutionResult, VmError>> {
        let compiled = self.resolve_slot_function(method_name, func)?;
        let is_static = func.is_static;

        // First-time sync for a new node preserves full `node.properties <-> member_vars`
        // and `bound_node` parity; steady-state ticks on the same `node.id` skip cloning
        // the `IrNode` and touch only the member slots referenced by the function.
        let mut did_initial_sync = false;
        let node_ref = match node {
            Some(n) => {
                if !n.properties.contains_key("position") {
                    n.properties
                        .insert("position".into(), IrValue::Vec3([0.0, 0.0, 0.0]));
                }
                let same_bound = self.bound_node.as_ref().is_some_and(|b| b.id == n.id);
                if !same_bound {
                    for (k, v) in &n.properties {
                        set_map_value(&mut self.member_vars, k, v.clone());
                    }
                    self.bound_node = Some(n.clone());
                    did_initial_sync = true;
                }
                Some(n)
            }
            None => None,
        };

        let scratch_len = compiled.total_slots;
        if self.compiled_funcs.slot_scratch.len() < scratch_len {
            self.compiled_funcs
                .slot_scratch
                .resize(scratch_len, SlotVal::Nil);
        }
        let inf_len = compiled.inferred_count;
        if self.compiled_funcs.inferred_scratch.len() < inf_len {
            self.compiled_funcs
                .inferred_scratch
                .resize(inf_len, SlotType::Any);
        }

        let regs = &mut self.compiled_funcs.slot_scratch[..scratch_len];
        let inferred = &mut self.compiled_funcs.inferred_scratch[..inf_len];
        inferred.fill(SlotType::Any);

        // Pre-populate immutable literal pool registers.
        let const_base = compiled.literal_base;
        for (i, &lit) in compiled.literals.iter().enumerate() {
            regs[const_base + i] = lit;
        }

        // Load parameters (with defaults).
        for (idx, param_slot) in compiled.param_slots.iter().enumerate() {
            let val = if let Some(a) = args.get(idx) {
                SlotVal::from_ir(a)
            } else if let Some(d) = func.default_args.get(&func.parameters[idx]) {
                SlotVal::from_ir(d)
            } else {
                Some(SlotVal::Nil)
            };
            let sv = val?;
            regs[*param_slot as usize] = sv;
        }

        // Load referenced script constants (checked live against `self.constants`).
        for c in &compiled.consts {
            let val = self.constants.get(&c.name)?;
            let sv = SlotVal::from_ir(val)?;
            regs[c.slot as usize] = sv;
        }

        // Load referenced member slots (node properties take precedence over `member_vars`).
        let mut node_overrides: InlineNodeFlags = InlineNodeFlags::new(compiled.members.len());
        let mut loaded_inline = [SlotVal::Nil; 16];
        let mut loaded_heap: Vec<SlotVal> = if compiled.members.len() > 16 {
            vec![SlotVal::Nil; compiled.members.len()]
        } else {
            Vec::new()
        };
        if !is_static {
            for (mi, m) in compiled.members.iter().enumerate() {
                let (val_opt, from_node) = if let Some(n) = node_ref.as_deref() {
                    if let Some(nv) = n.properties.get(&m.name) {
                        (Some(nv), true)
                    } else {
                        (self.member_vars.get(&m.name), false)
                    }
                } else {
                    (self.member_vars.get(&m.name), false)
                };
                let sv = match val_opt {
                    Some(v) => SlotVal::from_ir(v)?,
                    None => SlotVal::Nil,
                };
                regs[m.slot as usize] = sv;
                if compiled.members.len() <= 16 {
                    loaded_inline[mi] = sv;
                } else {
                    loaded_heap[mi] = sv;
                }
                if from_node {
                    node_overrides.set(mi);
                }
            }
        }

        // Execute flat slot-indexed bytecode with exact step-budget accounting.
        let mut steps = 0usize;
        let max_budget = self.max_step_budget;
        let exec_res = exec_slot_ops(&compiled.ops, regs, inferred, &mut steps, max_budget);

        // Sync modified/overridden members back to `member_vars`, `node.properties`, and `bound_node`
        // on both success and error paths so completed writes match the AST interpreter.
        if !is_static {
            if did_initial_sync {
                for m in &compiled.members {
                    if m.written {
                        set_map_value(
                            &mut self.member_vars,
                            &m.name,
                            regs[m.slot as usize].into_ir(),
                        );
                    }
                }
                if let Some(n) = node_ref {
                    sync_map_into(&self.member_vars, &mut n.properties);
                    if let Some(bound) = &mut self.bound_node {
                        sync_map_into(&self.member_vars, &mut bound.properties);
                    }
                }
            } else if let Some(n) = node_ref {
                for (mi, m) in compiled.members.iter().enumerate() {
                    let cur_sv = regs[m.slot as usize];
                    let orig_sv = if compiled.members.len() <= 16 {
                        loaded_inline[mi]
                    } else {
                        loaded_heap[mi]
                    };
                    if m.written && cur_sv != orig_sv {
                        let ir = cur_sv.into_ir();
                        set_map_value(&mut n.properties, &m.name, ir.clone());
                        if let Some(bound) = &mut self.bound_node {
                            set_map_value(&mut bound.properties, &m.name, ir.clone());
                        }
                        set_map_value(&mut self.member_vars, &m.name, ir);
                    } else if node_overrides.get(mi) {
                        let needs_sync = self
                            .member_vars
                            .get(&m.name)
                            .is_none_or(|old| SlotVal::from_ir(old) != Some(cur_sv));
                        if needs_sync {
                            let ir = cur_sv.into_ir();
                            if let Some(bound) = &mut self.bound_node {
                                set_map_value(&mut bound.properties, &m.name, ir.clone());
                            }
                            set_map_value(&mut self.member_vars, &m.name, ir);
                        }
                    }
                }
            }
        }

        let ret_val = match exec_res {
            Ok(v) => v,
            Err(e) => return Some(Err(e)),
        };

        Some(Ok(VmExecutionResult {
            return_value: ret_val.map(SlotVal::into_ir),
            emitted_signals: Vec::new(),
            logs: Vec::new(),
            steps_executed: steps,
        }))
    }

    /// Evaluates deferred `@onready var` declarations against the bound `IrNode` (idempotent).
    pub fn evaluate_onready_vars(&mut self, node: &mut IrNode) -> Result<(), VmError> {
        if self.onready_initialized {
            return Ok(());
        }
        self.bound_node = Some(node.clone());
        let onready_list = self.module.onready_vars.clone();
        for onready in onready_list {
            let expr = parse_expression(&onready.init_expr)?;
            let mut ctx = ExecutionContext::new(self.max_step_budget, "_ready", false);
            let val = self.eval_expr(&expr, &EMPTY_LOCALS, &mut ctx)?;
            let final_val = if let Some(t) = self.var_types.get(&onready.name) {
                t.coerce_value(val)
                    .map_err(|e| VmError::TypeError { message: e })?
            } else {
                val
            };
            set_map_value(&mut self.member_vars, &onready.name, final_val.clone());
            node.properties.insert(onready.name, final_val);
        }
        self.onready_initialized = true;
        self.bound_node = Some(node.clone());
        Ok(())
    }

    /// Invokes a `static func` declared on this script without requiring a bound `IrNode`.
    pub fn call_static_method(
        &mut self,
        method_name: &str,
        args: &[IrValue],
    ) -> Result<VmExecutionResult, VmError> {
        self.call_static_method_with_depth(method_name, args, 0)
    }

    fn call_static_method_with_depth(
        &mut self,
        method_name: &str,
        args: &[IrValue],
        call_depth: usize,
    ) -> Result<VmExecutionResult, VmError> {
        if call_depth >= MAX_CALL_DEPTH {
            return Err(VmError::CallDepthExceeded {
                max_depth: MAX_CALL_DEPTH,
            });
        }
        let func = self
            .resolve_function(method_name)
            .ok_or_else(|| VmError::MethodNotFound {
                name: method_name.to_string(),
            })?;
        if !func.is_static {
            return Err(VmError::TypeError {
                message: format!("function '{method_name}' is not declared 'static'"),
            });
        }
        if call_depth == 0
            && let Some(fast_res) = self.try_call_slot_method(method_name, &func, args, None)
        {
            return fast_res;
        }
        let mut local_vars = bind_function_args(&func, args);
        let mut local_types = BTreeMap::new();
        let mut ctx =
            ExecutionContext::with_depth(self.max_step_budget, method_name, true, call_depth);
        let outcome = self.execute_block_suspendable(
            &func.body,
            0,
            &mut local_vars,
            &mut local_types,
            &mut ctx,
        )?;
        let return_value = match outcome {
            BlockOutcome::Completed(ret) => ret,
            BlockOutcome::Suspended { .. } => None,
        };
        Ok(VmExecutionResult {
            return_value,
            emitted_signals: ctx.emitted_signals,
            logs: ctx.logs,
            steps_executed: ctx.steps,
        })
    }

    /// Invokes `ClassName.static_func(...)` targeting either this VM's `class_name` or a
    /// registered class in `base_classes`.
    pub fn call_static(
        &mut self,
        class_name: &str,
        method_name: &str,
        args: &[IrValue],
    ) -> Result<VmExecutionResult, VmError> {
        self.call_static_with_depth(class_name, method_name, args, 0)
    }

    fn call_static_with_depth(
        &mut self,
        class_name: &str,
        method_name: &str,
        args: &[IrValue],
        call_depth: usize,
    ) -> Result<VmExecutionResult, VmError> {
        if self.module.class_name.as_deref() == Some(class_name) {
            return self.call_static_method_with_depth(method_name, args, call_depth);
        }
        if let Some(other_vm) = self.base_classes.get_mut(class_name) {
            return other_vm.call_static_method_with_depth(method_name, args, call_depth);
        }
        Err(VmError::MethodNotFound {
            name: format!("{class_name}.{method_name}"),
        })
    }

    /// Invokes `_ready()` on the bound `IrNode` (evaluating `@onready` variables first).
    pub fn ready(&mut self, node: &mut IrNode) -> Result<VmExecutionResult, VmError> {
        self.call_method("_ready", &[], node)
    }

    /// Invokes `_process(delta)` on the bound `IrNode`.
    pub fn step_process(
        &mut self,
        delta: f64,
        node: &mut IrNode,
    ) -> Result<VmExecutionResult, VmError> {
        self.call_method("_process", &[IrValue::F64(delta)], node)
    }

    /// Invokes `_physics_process(delta)` on the bound `IrNode`.
    pub fn step_physics_process(
        &mut self,
        delta: f64,
        node: &mut IrNode,
    ) -> Result<VmExecutionResult, VmError> {
        self.call_method("_physics_process", &[IrValue::F64(delta)], node)
    }

    /// Invokes a named function with arguments on the bound `IrNode`.
    pub fn call_method(
        &mut self,
        method_name: &str,
        args: &[IrValue],
        node: &mut IrNode,
    ) -> Result<VmExecutionResult, VmError> {
        match self.call_or_suspend(method_name, args, node)? {
            GdCoroutineOutcome::Completed(res) => Ok(res),
            GdCoroutineOutcome::Suspended { .. } => Ok(VmExecutionResult::default()),
        }
    }

    /// Invokes a function, either completing or suspending into a coroutine upon reaching an `await`.
    pub fn call_or_suspend(
        &mut self,
        method_name: &str,
        args: &[IrValue],
        node: &mut IrNode,
    ) -> Result<GdCoroutineOutcome, VmError> {
        if !node.properties.contains_key("position") {
            node.properties
                .insert("position".into(), IrValue::Vec3([0.0, 0.0, 0.0]));
        }

        if method_name == "_ready" && !self.onready_initialized {
            for (k, v) in &node.properties {
                set_map_value(&mut self.member_vars, k, v.clone());
            }
            self.evaluate_onready_vars(node)?;
        }

        let func = match self.resolve_function(method_name) {
            Some(f) => f,
            None => {
                for (k, v) in &node.properties {
                    set_map_value(&mut self.member_vars, k, v.clone());
                }
                self.bound_node = Some(node.clone());
                if method_name.starts_with('_') {
                    return Ok(GdCoroutineOutcome::Completed(VmExecutionResult::default()));
                }
                return Err(VmError::MethodNotFound {
                    name: method_name.to_string(),
                });
            }
        };

        if let Some(fast_res) = self.try_call_slot_method(method_name, &func, args, Some(node)) {
            return fast_res.map(GdCoroutineOutcome::Completed);
        }

        for (k, v) in &node.properties {
            set_map_value(&mut self.member_vars, k, v.clone());
        }

        self.bound_node = Some(node.clone());

        let mut local_vars = bind_function_args(&func, args);
        let mut local_types = BTreeMap::new();

        let mut ctx = ExecutionContext::new(self.max_step_budget, method_name, func.is_static);

        let exec_outcome = self.execute_block_suspendable(
            &func.body,
            0,
            &mut local_vars,
            &mut local_types,
            &mut ctx,
        )?;

        sync_map_into(&self.member_vars, &mut node.properties);
        if let Some(bound) = &mut self.bound_node {
            sync_map_into(&self.member_vars, &mut bound.properties);
        }

        match exec_outcome {
            BlockOutcome::Completed(ret_val) => {
                Ok(GdCoroutineOutcome::Completed(VmExecutionResult {
                    return_value: ret_val,
                    emitted_signals: ctx.emitted_signals,
                    logs: ctx.logs,
                    steps_executed: ctx.steps,
                }))
            }
            BlockOutcome::Suspended {
                cursor,
                target,
                result_target,
                result_is_local,
            } => {
                let coroutine_id = self.next_coroutine_id;
                self.next_coroutine_id += 1;
                let frame = GdCoroutineFrame {
                    id: coroutine_id,
                    function_name: method_name.to_string(),
                    statement_cursor: cursor,
                    locals: local_vars,
                    call_stack: Vec::new(),
                    await_target: target.clone(),
                    result_target,
                    result_is_local,
                };
                self.suspended_coroutines.insert(coroutine_id, frame);
                Ok(GdCoroutineOutcome::Suspended {
                    coroutine_id,
                    target,
                })
            }
        }
    }

    /// Advances active timer countdowns on suspended coroutines and resumes any that expired.
    pub fn tick_timers(&mut self, dt: f64) -> Result<Vec<VmExecutionResult>, VmError> {
        let mut expired = Vec::new();
        for (cid, frame) in &mut self.suspended_coroutines {
            if let AwaitTarget::Timer { remaining_sec } = &mut frame.await_target {
                *remaining_sec -= dt;
                if *remaining_sec <= 0.0 {
                    expired.push(*cid);
                }
            }
        }

        let mut results = Vec::new();
        for cid in expired {
            if let Some(frame) = self.suspended_coroutines.remove(&cid) {
                let res = self.resume_coroutine(frame, &[])?;
                if let GdCoroutineOutcome::Completed(r) = res {
                    results.push(r);
                }
            }
        }
        Ok(results)
    }

    /// Resumes any suspended coroutines waiting for `signal_name` (from `self` or unscoped)
    /// and invokes connected signal listeners.
    pub fn emit_signal_resume(
        &mut self,
        signal_name: &str,
        payload: &[IrValue],
    ) -> Result<Vec<VmExecutionResult>, VmError> {
        self.emit_signal_internal(None, signal_name, payload)
    }

    /// Multi-emitter signal routing: emits `(emitter, signal_name)` to connected callbacks and
    /// resumes ONLY coroutines awaiting that specific emitter (or unscoped wildcards).
    pub fn emit_signal_from(
        &mut self,
        emitter: &str,
        signal_name: &str,
        payload: &[IrValue],
    ) -> Result<Vec<VmExecutionResult>, VmError> {
        self.emit_signal_internal(Some(emitter), signal_name, payload)
    }

    fn emit_signal_internal(
        &mut self,
        emitter: Option<&str>,
        signal_name: &str,
        payload: &[IrValue],
    ) -> Result<Vec<VmExecutionResult>, VmError> {
        let mut results = Vec::new();

        // 1. Dispatch connected signal callables
        let listeners: Vec<GdCallable> = self
            .signal_connections
            .iter()
            .filter(|conn| {
                conn.signal_name == signal_name && emitter_matches(conn.emitter.as_deref(), emitter)
            })
            .map(|c| c.callable.clone())
            .collect();

        for callable in listeners {
            let mut ctx = ExecutionContext::new(self.max_step_budget, &callable.method, false);
            let ret = self.invoke_callable(&callable, payload, &mut ctx)?;
            if let Some(node) = &mut self.bound_node {
                sync_map_into(&self.member_vars, &mut node.properties);
            }
            results.push(VmExecutionResult {
                return_value: Some(ret),
                emitted_signals: ctx.emitted_signals,
                logs: ctx.logs,
                steps_executed: ctx.steps,
            });
        }

        // 2. Resume matching suspended coroutines
        let mut matching = Vec::new();
        for (cid, frame) in &self.suspended_coroutines {
            if let AwaitTarget::Signal {
                emitter: wait_emitter,
                signal_name: sig,
            } = &frame.await_target
                && sig == signal_name
                && emitter_matches(wait_emitter.as_deref(), emitter)
            {
                matching.push(*cid);
            }
        }

        for cid in matching {
            if let Some(frame) = self.suspended_coroutines.remove(&cid) {
                let res = self.resume_coroutine(frame, payload)?;
                if let GdCoroutineOutcome::Completed(r) = res {
                    results.push(r);
                }
            }
        }
        Ok(results)
    }

    fn resume_coroutine(
        &mut self,
        mut frame: GdCoroutineFrame,
        payload: &[IrValue],
    ) -> Result<GdCoroutineOutcome, VmError> {
        let func = match self.resolve_function(&frame.function_name) {
            Some(f) => f,
            None => {
                return Err(VmError::MethodNotFound {
                    name: frame.function_name,
                });
            }
        };

        // Store awaited signal payload into `result_target` if captured (`var x = await sig`)
        if let Some(ref target_var) = frame.result_target {
            let payload_val = match payload {
                [] => IrValue::Nil,
                [single] => single.clone(),
                many => IrValue::Array(many.to_vec()),
            };
            let coerced = if let Some(t) = self.var_types.get(target_var) {
                t.coerce_value(payload_val)
                    .map_err(|e| VmError::TypeError { message: e })?
            } else {
                payload_val
            };
            if frame.result_is_local || frame.locals.contains_key(target_var) {
                frame.locals.insert(target_var.clone(), coerced);
            } else {
                self.member_vars.insert(target_var.clone(), coerced);
            }
        }

        let mut ctx =
            ExecutionContext::new(self.max_step_budget, &frame.function_name, func.is_static);
        let mut local_types = BTreeMap::new();

        let outcome = self.execute_block_suspendable(
            &func.body,
            frame.statement_cursor,
            &mut frame.locals,
            &mut local_types,
            &mut ctx,
        )?;

        if let Some(node) = &mut self.bound_node {
            sync_map_into(&self.member_vars, &mut node.properties);
        }

        match outcome {
            BlockOutcome::Completed(ret_val) => {
                Ok(GdCoroutineOutcome::Completed(VmExecutionResult {
                    return_value: ret_val,
                    emitted_signals: ctx.emitted_signals,
                    logs: ctx.logs,
                    steps_executed: ctx.steps,
                }))
            }
            BlockOutcome::Suspended {
                cursor,
                target,
                result_target,
                result_is_local,
            } => {
                let new_cid = self.next_coroutine_id;
                self.next_coroutine_id += 1;
                frame.statement_cursor = cursor;
                frame.await_target = target.clone();
                frame.result_target = result_target;
                frame.result_is_local = result_is_local;
                self.suspended_coroutines.insert(new_cid, frame);
                Ok(GdCoroutineOutcome::Suspended {
                    coroutine_id: new_cid,
                    target,
                })
            }
        }
    }

    #[inline(never)]
    fn exec_var_decl(
        &mut self,
        idx: usize,
        stmt: &Stmt,
        locals: &mut BTreeMap<String, IrValue>,
        local_types: &mut BTreeMap<String, GdType>,
        ctx: &mut ExecutionContext,
    ) -> Result<Option<BlockOutcome>, VmError> {
        let Stmt::VarDecl {
            name,
            type_hint,
            inferred,
            init,
        } = stmt
        else {
            return Ok(None);
        };
        let inferred = *inferred;
        // Support `var res = await emitter.signal_name` suspension!
        if let Some(Expr::Await(inner)) = init {
            if let Some(t) = type_hint {
                local_types.insert(name.to_owned(), t.clone());
            }
            let target_val = self.eval_expr(inner, locals, ctx)?;
            let target = determine_await_target(&target_val);
            return Ok(Some(BlockOutcome::Suspended {
                cursor: idx + 1,
                target,
                result_target: Some(name.to_owned()),
                result_is_local: true,
            }));
        }

        let val = match init {
            Some(expr) => self.eval_expr(expr, locals, ctx)?,
            None => IrValue::Nil,
        };
        if let Some(t) = type_hint {
            local_types.insert(name.to_owned(), t.clone());
        } else if inferred {
            let inf = GdType::infer_from_value(&val);
            if inf != GdType::Any {
                local_types.insert(name.to_owned(), inf);
            }
        }
        let enforced_ty = local_types.get(name).or_else(|| self.var_types.get(name));
        let coerced = if let Some(t) = enforced_ty {
            t.coerce_value(val)
                .map_err(|e| VmError::TypeError { message: e })?
        } else {
            val
        };
        set_map_value(locals, name, coerced);
        Ok(None)
    }

    #[inline(never)]
    fn exec_assign(
        &mut self,
        idx: usize,
        stmt: &Stmt,
        locals: &mut BTreeMap<String, IrValue>,
        local_types: &BTreeMap<String, GdType>,
        ctx: &mut ExecutionContext,
    ) -> Result<Option<BlockOutcome>, VmError> {
        let Stmt::Assign { target, op, expr } = stmt else {
            return Ok(None);
        };
        // Support `x = await emitter.signal_name` suspension!
        if *op == AssignOp::Assign
            && let AssignTarget::Variable(var_name) = target
            && let Expr::Await(inner) = expr
        {
            if self.constants.contains_key(var_name) && !locals.contains_key(var_name) {
                return Err(VmError::TypeError {
                    message: format!("cannot assign to constant '{var_name}'"),
                });
            }
            let target_val = self.eval_expr(inner, locals, ctx)?;
            let await_target = determine_await_target(&target_val);
            let is_local = locals.contains_key(var_name);
            return Ok(Some(BlockOutcome::Suspended {
                cursor: idx + 1,
                target: await_target,
                result_target: Some(var_name.clone()),
                result_is_local: is_local,
            }));
        }

        let rhs = self.eval_expr(expr, locals, ctx)?;
        match target {
            AssignTarget::Variable(var_name) => {
                if let Some(slot) = locals.get_mut(var_name) {
                    let new_val = if *op == AssignOp::Assign {
                        rhs
                    } else {
                        apply_assign_op(slot, &rhs, op)?
                    };
                    let final_val = if let Some(t) = local_types.get(var_name) {
                        t.coerce_value(new_val)
                            .map_err(|e| VmError::TypeError { message: e })?
                    } else {
                        new_val
                    };
                    *slot = final_val;
                } else {
                    if self.constants.contains_key(var_name) {
                        return Err(VmError::TypeError {
                            message: format!("cannot assign to constant '{var_name}'"),
                        });
                    }
                    let new_val = if *op == AssignOp::Assign {
                        rhs
                    } else {
                        let old_ref = self.member_vars.get(var_name).unwrap_or(&IrValue::Nil);
                        apply_assign_op(old_ref, &rhs, op)?
                    };
                    let final_val = if let Some(t) = self.var_types.get(var_name) {
                        t.coerce_value(new_val)
                            .map_err(|e| VmError::TypeError { message: e })?
                    } else {
                        new_val
                    };
                    set_map_value(&mut self.member_vars, var_name, final_val);
                }
            }
            AssignTarget::Property { base, prop } => {
                if let Some(slot) = locals.get_mut(base) {
                    let new_prop = if *op == AssignOp::Assign {
                        rhs
                    } else {
                        let old_prop = get_component_prop(slot, prop)?;
                        apply_assign_op(&old_prop, &rhs, op)?
                    };
                    set_component_prop(slot, prop, new_prop)?;
                } else {
                    if self.constants.contains_key(base) {
                        return Err(VmError::TypeError {
                            message: format!("cannot mutate constant '{base}'"),
                        });
                    }
                    if let Some(slot) = self.member_vars.get_mut(base) {
                        let new_prop = if *op == AssignOp::Assign {
                            rhs
                        } else {
                            let old_prop = get_component_prop(slot, prop)?;
                            apply_assign_op(&old_prop, &rhs, op)?
                        };
                        set_component_prop(slot, prop, new_prop)?;
                    } else {
                        let mut base_val = IrValue::Nil;
                        let old_prop = get_component_prop(&base_val, prop)?;
                        let new_prop = apply_assign_op(&old_prop, &rhs, op)?;
                        set_component_prop(&mut base_val, prop, new_prop)?;
                        self.member_vars.insert(base.clone(), base_val);
                    }
                }
            }
            AssignTarget::Subscript { base, index } => {
                let is_local = locals.contains_key(base);
                if !is_local && self.constants.contains_key(base) {
                    return Err(VmError::TypeError {
                        message: format!("cannot mutate constant '{base}'"),
                    });
                }
                let idx_val = self.eval_expr(index, locals, ctx)?;
                let enforced_ty = if is_local {
                    local_types.get(base)
                } else {
                    self.var_types.get(base)
                };
                let slot = if is_local {
                    locals.get_mut(base)
                } else {
                    self.member_vars.get_mut(base)
                };
                match slot {
                    Some(IrValue::Array(arr)) => {
                        let i = to_i64(&idx_val)?;
                        if i >= 0 && (i as usize) < arr.len() {
                            let idx_u = i as usize;
                            let next_val = if *op == AssignOp::Assign {
                                rhs
                            } else {
                                apply_assign_op(&arr[idx_u], &rhs, op)?
                            };
                            let enforced = if let Some(ty) = enforced_ty {
                                ty.coerce_array_element(next_val)
                                    .map_err(|e| VmError::TypeError { message: e })?
                            } else {
                                next_val
                            };
                            arr[idx_u] = enforced;
                        }
                    }
                    Some(IrValue::Map(m)) => {
                        let next_val = if *op == AssignOp::Assign {
                            rhs
                        } else {
                            let k = ir_as_cow_str(&idx_val);
                            let old_ref = m.get(k.as_ref()).unwrap_or(&IrValue::Nil);
                            apply_assign_op(old_ref, &rhs, op)?
                        };
                        if let Some(ty) = enforced_ty {
                            let (final_key, final_val) = ty
                                .coerce_dict_entry(idx_val, next_val)
                                .map_err(|e| VmError::TypeError { message: e })?;
                            set_map_value(m, &final_key, final_val);
                        } else {
                            let k = ir_as_cow_str(&idx_val);
                            set_map_value(m, k.as_ref(), next_val);
                        }
                    }
                    other => {
                        let shown = other.map(|v| &*v).unwrap_or(&IrValue::Nil);
                        return Err(VmError::TypeError {
                            message: format!("cannot subscript assign {shown:?}"),
                        });
                    }
                }
            }
        }
        Ok(None)
    }

    #[inline(never)]
    fn exec_match(
        &mut self,
        expr: &Expr,
        arms: &[MatchArm],
        locals: &mut BTreeMap<String, IrValue>,
        local_types: &mut BTreeMap<String, GdType>,
        ctx: &mut ExecutionContext,
    ) -> Result<Option<IrValue>, VmError> {
        let val = self.eval_expr(expr, locals, ctx)?;
        let mut bindings: Vec<(String, IrValue)> = Vec::new();
        let mut prev_bindings: Vec<(String, Option<IrValue>)> = Vec::new();
        for arm in arms {
            for pat in &arm.patterns {
                bindings.clear();
                if match_pattern(&val, pat, &self.constants, &mut bindings) {
                    prev_bindings.clear();
                    for (k, v) in bindings.drain(..) {
                        let prev = locals.insert(k.clone(), v);
                        prev_bindings.push((k, prev));
                    }
                    let guard_passed = match &arm.guard {
                        Some(g) => match self.eval_expr(g, locals, ctx) {
                            Ok(v) => is_truthy(&v),
                            Err(e) => {
                                restore_locals(locals, &mut prev_bindings);
                                return Err(e);
                            }
                        },
                        None => true,
                    };
                    if guard_passed {
                        let out = self.execute_block_suspendable(
                            &arm.body,
                            0,
                            locals,
                            local_types,
                            ctx,
                        );
                        restore_locals(locals, &mut prev_bindings);
                        if let BlockOutcome::Completed(Some(r)) = out? {
                            return Ok(Some(r));
                        }
                        return Ok(None);
                    }
                    restore_locals(locals, &mut prev_bindings);
                }
            }
        }
        Ok(None)
    }

    fn execute_block_suspendable(
        &mut self,
        block: &[Stmt],
        start_cursor: usize,
        locals: &mut BTreeMap<String, IrValue>,
        local_types: &mut BTreeMap<String, GdType>,
        ctx: &mut ExecutionContext,
    ) -> Result<BlockOutcome, VmError> {
        let mut idx = start_cursor;
        while idx < block.len() {
            ctx.tick()?;
            let stmt = &block[idx];
            match stmt {
                Stmt::Pass => {
                    idx += 1;
                }
                Stmt::VarDecl { .. } => {
                    if let Some(suspended) =
                        self.exec_var_decl(idx, stmt, locals, local_types, ctx)?
                    {
                        return Ok(suspended);
                    }
                    idx += 1;
                }
                Stmt::Assign { .. } => {
                    if let Some(suspended) =
                        self.exec_assign(idx, stmt, locals, local_types, ctx)?
                    {
                        return Ok(suspended);
                    }
                    idx += 1;
                }
                Stmt::If {
                    condition,
                    body,
                    elifs,
                    else_body,
                } => {
                    let cond_val = self.eval_expr(condition, locals, ctx)?;
                    if is_truthy(&cond_val) {
                        let out =
                            self.execute_block_suspendable(body, 0, locals, local_types, ctx)?;
                        if let BlockOutcome::Completed(Some(r)) = out {
                            return Ok(BlockOutcome::Completed(Some(r)));
                        }
                    } else {
                        let mut executed_elif = false;
                        for (elif_cond, elif_body) in elifs {
                            let v = self.eval_expr(elif_cond, locals, ctx)?;
                            if is_truthy(&v) {
                                executed_elif = true;
                                let out = self.execute_block_suspendable(
                                    elif_body,
                                    0,
                                    locals,
                                    local_types,
                                    ctx,
                                )?;
                                if let BlockOutcome::Completed(Some(r)) = out {
                                    return Ok(BlockOutcome::Completed(Some(r)));
                                }
                                break;
                            }
                        }
                        if !executed_elif && let Some(else_b) = else_body {
                            let out = self.execute_block_suspendable(
                                else_b,
                                0,
                                locals,
                                local_types,
                                ctx,
                            )?;
                            if let BlockOutcome::Completed(Some(r)) = out {
                                return Ok(BlockOutcome::Completed(Some(r)));
                            }
                        }
                    }
                    idx += 1;
                }
                Stmt::While { condition, body } => {
                    while is_truthy(&self.eval_expr(condition, locals, ctx)?) {
                        ctx.tick()?;
                        let out =
                            self.execute_block_suspendable(body, 0, locals, local_types, ctx)?;
                        if let BlockOutcome::Completed(Some(r)) = out {
                            return Ok(BlockOutcome::Completed(Some(r)));
                        }
                    }
                    idx += 1;
                }
                Stmt::For {
                    var_name,
                    range_start,
                    range_end,
                    body,
                } => {
                    let start = to_i64(&self.eval_expr(range_start, locals, ctx)?)?;
                    let end = to_i64(&self.eval_expr(range_end, locals, ctx)?)?;
                    for i in start..end {
                        ctx.tick()?;
                        set_map_value(locals, var_name, IrValue::I64(i));
                        let out =
                            self.execute_block_suspendable(body, 0, locals, local_types, ctx)?;
                        if let BlockOutcome::Completed(Some(r)) = out {
                            return Ok(BlockOutcome::Completed(Some(r)));
                        }
                    }
                    idx += 1;
                }
                Stmt::ForIn {
                    var_name,
                    collection,
                    body,
                } => {
                    let col_val = self.eval_expr(collection, locals, ctx)?;
                    let items = match col_val {
                        IrValue::Array(arr) => arr,
                        IrValue::Map(m) => m.into_keys().map(IrValue::String).collect(),
                        _ => Vec::new(),
                    };
                    for item in items {
                        ctx.tick()?;
                        set_map_value(locals, var_name, item);
                        let out =
                            self.execute_block_suspendable(body, 0, locals, local_types, ctx)?;
                        if let BlockOutcome::Completed(Some(r)) = out {
                            return Ok(BlockOutcome::Completed(Some(r)));
                        }
                    }
                    idx += 1;
                }
                Stmt::Match { expr, arms } => {
                    if let Some(r) = self.exec_match(expr, arms, locals, local_types, ctx)? {
                        return Ok(BlockOutcome::Completed(Some(r)));
                    }
                    idx += 1;
                }
                Stmt::Call(expr) => {
                    self.eval_expr_mutating(expr, locals, local_types, ctx)?;
                    idx += 1;
                }
                Stmt::Return(maybe_expr) => {
                    let val = match maybe_expr {
                        Some(expr) => self.eval_expr(expr, locals, ctx)?,
                        None => IrValue::Nil,
                    };
                    return Ok(BlockOutcome::Completed(Some(val)));
                }
                Stmt::Await(expr) => {
                    let target_val = self.eval_expr(expr, locals, ctx)?;
                    let target = determine_await_target(&target_val);
                    return Ok(BlockOutcome::Suspended {
                        cursor: idx + 1,
                        target,
                        result_target: None,
                        result_is_local: false,
                    });
                }
            }
        }
        Ok(BlockOutcome::Completed(None))
    }

    fn eval_args(
        &mut self,
        args: &[Expr],
        locals: &BTreeMap<String, IrValue>,
        ctx: &mut ExecutionContext,
    ) -> Result<InlineArgs, VmError> {
        let mut evaluated = InlineArgs::with_capacity(args.len());
        for a in args {
            evaluated.push(self.eval_expr(a, locals, ctx)?);
        }
        Ok(evaluated)
    }

    fn eval_expr_mutating(
        &mut self,
        expr: &Expr,
        locals: &mut BTreeMap<String, IrValue>,
        local_types: &BTreeMap<String, GdType>,
        ctx: &mut ExecutionContext,
    ) -> Result<IrValue, VmError> {
        if let Expr::MethodCall {
            target,
            method,
            args,
        } = expr
        {
            let evaluated_args = self.eval_args(args, locals, ctx)?;
            return self.eval_method_call(
                target,
                method,
                evaluated_args.as_slice(),
                LocalScope::Mutable(locals),
                local_types,
                ctx,
            );
        }
        self.eval_expr(expr, locals, ctx)
    }

    #[inline(never)]
    fn eval_var_expr(
        &self,
        name: &str,
        locals: &BTreeMap<String, IrValue>,
        ctx: &ExecutionContext,
    ) -> Result<IrValue, VmError> {
        if name == "self" {
            if ctx.is_static {
                return Err(VmError::TypeError {
                    message: format!(
                        "cannot access 'self' inside static function '{}'",
                        ctx.current_func
                    ),
                });
            }
            let mut map = BTreeMap::new();
            map.insert("__type__".to_string(), IrValue::String("Node".into()));
            map.insert("name".to_string(), IrValue::String("self".into()));
            return Ok(IrValue::Map(map));
        }
        if let Some(v) = locals.get(name) {
            return Ok(v.clone());
        }
        if let Some(v) = self.constants.get(name) {
            return Ok(v.clone());
        }
        if !ctx.is_static
            && let Some(v) = self.member_vars.get(name)
        {
            return Ok(v.clone());
        }
        // Class reference for `ClassName.static_func()` calls
        if self.module.class_name.as_deref() == Some(name) || self.base_classes.contains_key(name) {
            let mut cls = BTreeMap::new();
            cls.insert("__type__".into(), IrValue::String("ClassRef".into()));
            cls.insert("class_name".into(), IrValue::String(name.to_owned()));
            return Ok(IrValue::Map(cls));
        }
        if self.module.signals.iter().any(|s| s.name == name) {
            let mut sig_map = BTreeMap::new();
            sig_map.insert("__type__".into(), IrValue::String("Signal".into()));
            sig_map.insert("signal_name".into(), IrValue::String(name.to_owned()));
            sig_map.insert("emitter".into(), IrValue::String("self".into()));
            return Ok(IrValue::Map(sig_map));
        }
        Ok(IrValue::Nil)
    }

    #[inline(never)]
    fn eval_prop_access_expr(
        &mut self,
        base: &Expr,
        prop: &str,
        locals: &BTreeMap<String, IrValue>,
        ctx: &mut ExecutionContext,
    ) -> Result<IrValue, VmError> {
        // Fast zero-clone borrow for plain locals/constants/members (Vec/Color/Map fields)
        if let Expr::Var(var_name) = base
            && var_name != "self"
            && let Some(slot) = locals
                .get(var_name)
                .or_else(|| self.constants.get(var_name))
                .or_else(|| {
                    (!ctx.is_static)
                        .then(|| self.member_vars.get(var_name))
                        .flatten()
                })
            && !matches!(slot, IrValue::NodePath(_))
            && !matches!(slot, IrValue::Map(m) if map_type_tag(m).is_some())
        {
            return get_component_prop(slot, prop);
        }
        let base_val = self.eval_expr(base, locals, ctx)?;
        if let IrValue::Map(ref m) = base_val {
            match map_type_tag(m) {
                Some("SceneTreeTimer") if prop == "timeout" => {
                    let mut sig_map = BTreeMap::new();
                    sig_map.insert("__type__".into(), IrValue::String("Signal".into()));
                    sig_map.insert("signal_name".into(), IrValue::String("timeout".into()));
                    if let Some(rem) = m.get("remaining_sec") {
                        sig_map.insert("remaining_sec".into(), rem.clone());
                    }
                    return Ok(IrValue::Map(sig_map));
                }
                Some("ClassRef") => {
                    if let Some(IrValue::String(cls_name)) = m.get("class_name") {
                        if self.module.class_name.as_deref() == Some(cls_name.as_str())
                            && let Some(c) = self.constants.get(prop)
                        {
                            return Ok(c.clone());
                        }
                        if let Some(other_vm) = self.base_classes.get(cls_name)
                            && let Some(c) = other_vm.constants.get(prop)
                        {
                            return Ok(c.clone());
                        }
                    }
                }
                Some("Node") => {
                    let emitter_name = match m.get("name") {
                        Some(IrValue::String(s)) => s.as_str(),
                        _ => "self",
                    };
                    if emitter_name == "self"
                        && let Some(val) = self.member_vars.get(prop)
                    {
                        return Ok(val.clone());
                    }
                    if prop != "__type__"
                        && let Some(prop_val) = m.get(prop)
                    {
                        return Ok(prop_val.clone());
                    }
                    let mut sig_map = BTreeMap::new();
                    sig_map.insert("__type__".into(), IrValue::String("Signal".into()));
                    sig_map.insert("signal_name".into(), IrValue::String(prop.to_owned()));
                    sig_map.insert("emitter".into(), IrValue::String(emitter_name.to_owned()));
                    return Ok(IrValue::Map(sig_map));
                }
                _ => {}
            }
        }
        if let IrValue::NodePath(ref node_path) = base_val {
            let emitter_name = node_path
                .rsplit('/')
                .next()
                .unwrap_or(node_path)
                .to_string();
            let mut sig_map = BTreeMap::new();
            sig_map.insert("__type__".into(), IrValue::String("Signal".into()));
            sig_map.insert("signal_name".into(), IrValue::String(prop.to_owned()));
            sig_map.insert("emitter".into(), IrValue::String(emitter_name));
            return Ok(IrValue::Map(sig_map));
        }
        get_component_prop(&base_val, prop)
    }

    #[inline(never)]
    fn eval_lambda_expr(
        &mut self,
        parameters: &[(String, Option<IrValue>)],
        body: &[Stmt],
    ) -> Result<IrValue, VmError> {
        let lambda_id = LAMBDA_COUNTER.fetch_add(1, Ordering::SeqCst);
        let func_name = format!("__lambda_{lambda_id}");
        let mut param_names = Vec::with_capacity(parameters.len());
        let mut default_args = BTreeMap::new();
        for (n, def) in parameters {
            param_names.push(n.clone());
            if let Some(d) = def {
                default_args.insert(n.clone(), d.clone());
            }
        }
        let ast = FunctionAst {
            name: func_name.clone(),
            parameters: param_names,
            default_args,
            body: body.to_vec(),
            is_static: false,
        };
        self.compiled_funcs
            .asts
            .insert(func_name.clone(), Arc::new(ast.clone()));
        self.functions.insert(func_name.clone(), ast);
        let callable = GdCallable::new(Some("self".into()), func_name);
        Ok(callable.to_ir_value())
    }

    fn eval_expr(
        &mut self,
        expr: &Expr,
        locals: &BTreeMap<String, IrValue>,
        ctx: &mut ExecutionContext,
    ) -> Result<IrValue, VmError> {
        match expr {
            Expr::Literal(val) => Ok(val.clone()),
            Expr::Var(name) => self.eval_var_expr(name, locals, ctx),
            Expr::PropAccess { base, prop } => self.eval_prop_access_expr(base, prop, locals, ctx),
            Expr::Subscript { base, index } => {
                let idx = self.eval_expr(index, locals, ctx)?;
                // Fast zero-clone borrow when indexing directly into a local/const/member variable
                if let Expr::Var(var_name) = base.as_ref()
                    && let Some(container) = locals
                        .get(var_name)
                        .or_else(|| self.constants.get(var_name))
                        .or_else(|| {
                            (!ctx.is_static)
                                .then(|| self.member_vars.get(var_name))
                                .flatten()
                        })
                {
                    return index_ir_value(container, &idx);
                }
                let b = self.eval_expr(base, locals, ctx)?;
                index_ir_value(&b, &idx)
            }
            Expr::Unary { op, expr } => {
                let v = self.eval_expr(expr, locals, ctx)?;
                match op {
                    UnaryOp::Neg => match v {
                        IrValue::I64(i) => Ok(IrValue::I64(i.wrapping_neg())),
                        IrValue::F64(f) => Ok(IrValue::F64(-f)),
                        IrValue::Vec2([x, y]) => Ok(IrValue::Vec2([-x, -y])),
                        IrValue::Vec3([x, y, z]) => Ok(IrValue::Vec3([-x, -y, -z])),
                        other => Err(VmError::TypeError {
                            message: format!("cannot negate {other:?}"),
                        }),
                    },
                    UnaryOp::Not => Ok(IrValue::Bool(!is_truthy(&v))),
                }
            }
            Expr::Binary { op, left, right } => {
                let lhs = self.eval_expr(left, locals, ctx)?;
                let rhs = self.eval_expr(right, locals, ctx)?;
                eval_binary_op(&lhs, &rhs, op)
            }
            Expr::Call { func_name, args } => {
                let evaluated_args = self.eval_args(args, locals, ctx)?;
                self.eval_call(func_name, evaluated_args.as_slice(), locals, ctx)
            }
            Expr::MethodCall {
                target,
                method,
                args,
            } => {
                let evaluated_args = self.eval_args(args, locals, ctx)?;
                self.eval_method_call(
                    target,
                    method,
                    evaluated_args.as_slice(),
                    LocalScope::ReadOnly(locals),
                    &EMPTY_TYPES,
                    ctx,
                )
            }
            Expr::Lambda { parameters, body } => self.eval_lambda_expr(parameters, body),
            Expr::SuperCall { method, args } => {
                let evaluated_args = self.eval_args(args, locals, ctx)?;
                let target_method = method.clone().unwrap_or_else(|| ctx.current_func.clone());
                self.eval_super_call(&target_method, evaluated_args.as_slice())
            }
            Expr::Await(inner) => self.eval_expr(inner, locals, ctx),
            Expr::ArrayLit(elements) => {
                let mut items = Vec::with_capacity(elements.len());
                for e in elements {
                    items.push(self.eval_expr(e, locals, ctx)?);
                }
                Ok(IrValue::Array(items))
            }
            Expr::DictLit(pairs) => {
                let mut map = BTreeMap::new();
                for (k_expr, v_expr) in pairs {
                    let k = self.eval_expr(k_expr, locals, ctx)?;
                    let v = self.eval_expr(v_expr, locals, ctx)?;
                    map.insert(ir_as_cow_str(&k).into_owned(), v);
                }
                Ok(IrValue::Map(map))
            }
        }
    }

    #[inline(never)]
    fn eval_special_call(
        &mut self,
        func_name: &str,
        args: &[IrValue],
        ctx: &mut ExecutionContext,
    ) -> Option<Result<IrValue, VmError>> {
        match func_name {
            "print" => {
                ctx.logs.push(join_ir_args(args, " "));
                Some(Ok(IrValue::Nil))
            }
            "preload" => {
                let path = args.first().map(ir_as_cow_str).unwrap_or_default();
                if let Some(cached) = self.preloaded_resources.get(path.as_ref()) {
                    return Some(Ok(cached.clone()));
                }
                if let Some(ref resolver) = self.resource_resolver.0 {
                    let loaded = match resolver.load_resource(path.as_ref()) {
                        Ok(v) => v,
                        Err(e) => return Some(Err(VmError::TypeError { message: e })),
                    };
                    self.preloaded_resources
                        .insert(path.into_owned(), loaded.clone());
                    return Some(Ok(loaded));
                }
                Some(Ok(IrValue::ResourcePath(path.into_owned())))
            }
            "load" => {
                let path = args.first().map(ir_as_cow_str).unwrap_or_default();
                if let Some(ref resolver) = self.resource_resolver.0 {
                    return Some(
                        resolver
                            .load_resource(path.as_ref())
                            .map_err(|e| VmError::TypeError { message: e }),
                    );
                }
                Some(Ok(IrValue::ResourcePath(path.into_owned())))
            }
            "emit_signal" => {
                let sig_name = args
                    .first()
                    .map(|v| ir_as_cow_str(v).into_owned())
                    .unwrap_or_default();
                let sig_args = if args.len() > 1 {
                    args[1..].to_vec()
                } else {
                    Vec::new()
                };
                ctx.emitted_signals.push((sig_name, sig_args));
                Some(Ok(IrValue::Nil))
            }
            "Vector2" => {
                let x = args.first().map_or(0.0, to_f32);
                let y = args.get(1).map_or(0.0, to_f32);
                Some(Ok(IrValue::Vec2([x, y])))
            }
            "Vector3" => {
                let x = args.first().map_or(0.0, to_f32);
                let y = args.get(1).map_or(0.0, to_f32);
                let z = args.get(2).map_or(0.0, to_f32);
                Some(Ok(IrValue::Vec3([x, y, z])))
            }
            "Color" => {
                let r = args.first().map_or(0.0, to_f32);
                let g = args.get(1).map_or(0.0, to_f32);
                let b = args.get(2).map_or(0.0, to_f32);
                let a = args.get(3).map_or(1.0, to_f32);
                Some(Ok(IrValue::Color([r, g, b, a])))
            }
            "Callable" => {
                let target = args.first().map(|v| ir_as_cow_str(v).into_owned());
                let method = args
                    .get(1)
                    .map(|v| ir_as_cow_str(v).into_owned())
                    .unwrap_or_default();
                Some(Ok(GdCallable::new(target, method).to_ir_value()))
            }
            _ => None,
        }
    }

    fn eval_resolved_function(
        &mut self,
        func_name: &str,
        func: &Arc<FunctionAst>,
        args: &[IrValue],
        ctx: &mut ExecutionContext,
    ) -> Result<IrValue, VmError> {
        if ctx.call_depth >= MAX_CALL_DEPTH {
            return Err(VmError::CallDepthExceeded {
                max_depth: MAX_CALL_DEPTH,
            });
        }
        let mut sub_locals = bind_function_args(func, args);
        let mut sub_types = BTreeMap::new();
        let prev_func = std::mem::replace(&mut ctx.current_func, func_name.to_string());
        let prev_static = ctx.is_static;
        ctx.is_static = func.is_static;
        ctx.call_depth += 1;
        let out_res = self.execute_block_suspendable(
            &func.body,
            0,
            &mut sub_locals,
            &mut sub_types,
            ctx,
        );
        ctx.call_depth -= 1;
        ctx.current_func = prev_func;
        ctx.is_static = prev_static;
        match out_res? {
            BlockOutcome::Completed(v) => Ok(v.unwrap_or(IrValue::Nil)),
            BlockOutcome::Suspended { .. } => Ok(IrValue::Nil),
        }
    }

    fn eval_call(
        &mut self,
        func_name: &str,
        args: &[IrValue],
        locals: &BTreeMap<String, IrValue>,
        ctx: &mut ExecutionContext,
    ) -> Result<IrValue, VmError> {
        if let Some(res) = self.eval_special_call(func_name, args, ctx) {
            return res;
        }

        // Global builtins catalog
        if let Some(res) = eval_global_builtin(func_name, args, &mut ctx.logs) {
            return res.map_err(|e| VmError::TypeError { message: e });
        }

        // Node / self builtins
        if !ctx.is_static
            && let Some(node) = &mut self.bound_node
            && let Some(res) = eval_node_builtin(node, func_name, args, &mut ctx.emitted_signals)
        {
            return res.map_err(|e| VmError::TypeError { message: e });
        }

        // User-defined function via Arc cache (zero AST clone!)
        if let Some(func) = self.resolve_function(func_name) {
            if ctx.is_static && !func.is_static {
                return Err(VmError::TypeError {
                    message: format!(
                        "cannot call non-static function '{func_name}' from static function '{}'",
                        ctx.current_func
                    ),
                });
            }
            return self.eval_resolved_function(func_name, &func, args, ctx);
        }

        // Fallback variable Callable invocation
        if let Some(val) = locals
            .get(func_name)
            .or_else(|| self.member_vars.get(func_name))
            && let Some(callable) = GdCallable::from_ir_value(val)
        {
            return self.invoke_callable(&callable, args, ctx);
        }

        Err(VmError::MethodNotFound {
            name: func_name.to_string(),
        })
    }

    fn eval_method_call(
        &mut self,
        target_expr: &Expr,
        method: &str,
        args: &[IrValue],
        mut local_scope: LocalScope<'_>,
        local_types: &BTreeMap<String, GdType>,
        ctx: &mut ExecutionContext,
    ) -> Result<IrValue, VmError> {
        // Fast zero-clone path for built-in methods on variable receivers
        // (turns `for i in range(N): arr.append(i)` from O(N^2) cloning to O(N) in-place,
        // and evaluates read-only methods like `arr.size()` / `dict.has(k)` without cloning!).
        if let Expr::Var(var_name) = target_expr
            && !matches!(
                method,
                "map"
                    | "filter"
                    | "reduce"
                    | "any"
                    | "all"
                    | "connect"
                    | "disconnect"
                    | "emit"
                    | "instantiate"
                    | "call"
                    | "callv"
                    | "bind"
                    | "is_valid"
            )
        {
            if local_scope.as_ref().contains_key(var_name) {
                match &mut local_scope {
                    LocalScope::Mutable(mut_locals) => {
                        if let Some(slot) = mut_locals.get_mut(var_name)
                            && let Some(res) =
                                apply_inplace_method(slot, local_types.get(var_name), method, args)
                        {
                            return res;
                        }
                    }
                    LocalScope::ReadOnly(ro_locals) => {
                        if let Some(slot) = ro_locals.get(var_name)
                            && !is_tagged_map(slot)
                            && let Some(res) = eval_method_ref(slot, method, args)
                        {
                            return res.map_err(|e| VmError::TypeError { message: e });
                        }
                    }
                }
            } else if let Some(slot) = self.constants.get(var_name) {
                if !is_tagged_map(slot)
                    && let Some(res) = eval_method_ref(slot, method, args)
                {
                    return res.map_err(|e| VmError::TypeError { message: e });
                }
            } else if !ctx.is_static
                && let Some(slot) = self.member_vars.get_mut(var_name)
                && let Some(res) =
                    apply_inplace_method(slot, self.var_types.get(var_name), method, args)
            {
                return res;
            }
        }

        let mut target_val = self.eval_expr(target_expr, local_scope.as_ref(), ctx)?;

        // Special tagged maps (`ClassRef`, `Signal`, `PackedScene`)
        if let IrValue::Map(ref m) = target_val {
            match map_type_tag(m) {
                Some("ClassRef") => {
                    if let Some(IrValue::String(cls_name)) = m.get("class_name") {
                        if self.module.class_name.as_deref() == Some(cls_name.as_str()) {
                            let Some(func) = self.resolve_function(method) else {
                                return Err(VmError::MethodNotFound {
                                    name: method.to_string(),
                                });
                            };
                            if !func.is_static {
                                return Err(VmError::TypeError {
                                    message: format!("function '{method}' is not declared 'static'"),
                                });
                            }
                            return self.eval_resolved_function(method, &func, args, ctx);
                        }
                        let res = self.call_static_with_depth(
                            cls_name,
                            method,
                            args,
                            ctx.call_depth + 1,
                        )?;
                        ctx.logs.extend(res.logs);
                        ctx.emitted_signals.extend(res.emitted_signals);
                        return Ok(res.return_value.unwrap_or(IrValue::Nil));
                    }
                }
                Some("Signal") => {
                    let sig_name = match m.get("signal_name") {
                        Some(IrValue::String(s)) => s.clone(),
                        _ => String::new(),
                    };
                    let emitter = match m.get("emitter") {
                        Some(IrValue::String(s)) => Some(s.clone()),
                        _ => None,
                    };
                    match method {
                        "connect" => {
                            let callable = require_callable_arg(args, "Signal.connect")?;
                            self.connect_signal(emitter, sig_name, callable);
                            return Ok(IrValue::I64(0)); // OK
                        }
                        "disconnect" => {
                            let callable = require_callable_arg(args, "Signal.disconnect")?;
                            self.disconnect_signal(emitter.as_deref(), &sig_name, &callable);
                            return Ok(IrValue::Nil);
                        }
                        "emit" => {
                            ctx.emitted_signals.push((sig_name.clone(), args.to_vec()));
                            let listeners: Vec<GdCallable> = self
                                .signal_connections
                                .iter()
                                .filter(|c| {
                                    c.signal_name == sig_name
                                        && emitter_matches(c.emitter.as_deref(), emitter.as_deref())
                                })
                                .map(|c| c.callable.clone())
                                .collect();
                            for callable in listeners {
                                self.invoke_callable(&callable, args, ctx)?;
                            }
                            return Ok(IrValue::Nil);
                        }
                        _ => {}
                    }
                }
                Some("PackedScene") if method == "instantiate" => {
                    let root_name = match m.get("root_name") {
                        Some(IrValue::String(s)) => s.clone(),
                        _ => "InstancedNode".into(),
                    };
                    let mut node_map = BTreeMap::new();
                    node_map.insert("__type__".into(), IrValue::String("Node".into()));
                    node_map.insert("name".into(), IrValue::String(root_name));
                    if let Some(path) = m.get("resource_path") {
                        node_map.insert("scene_file_path".into(), path.clone());
                    }
                    return Ok(IrValue::Map(node_map));
                }
                _ => {}
            }
        }

        // Higher-order Array methods: map, filter, reduce, any, all
        if let IrValue::Array(ref arr) = target_val {
            match method {
                "map" => {
                    let callable = require_callable_arg(args, "map")?;
                    let mut result_items = Vec::with_capacity(arr.len());
                    for it in arr {
                        let res = self.invoke_callable(&callable, std::slice::from_ref(it), ctx)?;
                        result_items.push(res);
                    }
                    return Ok(IrValue::Array(result_items));
                }
                "filter" => {
                    let callable = require_callable_arg(args, "filter")?;
                    let mut result_items = Vec::new();
                    for it in arr {
                        let res = self.invoke_callable(&callable, std::slice::from_ref(it), ctx)?;
                        if is_truthy(&res) {
                            result_items.push(it.clone());
                        }
                    }
                    return Ok(IrValue::Array(result_items));
                }
                "reduce" => {
                    let callable = require_callable_arg(args, "reduce")?;
                    let mut accum = args.get(1).cloned().unwrap_or(IrValue::Nil);
                    for it in arr {
                        accum = self.invoke_callable(&callable, &[accum, it.clone()], ctx)?;
                    }
                    return Ok(accum);
                }
                "any" => {
                    let callable = require_callable_arg(args, "any")?;
                    for it in arr {
                        let res = self.invoke_callable(&callable, std::slice::from_ref(it), ctx)?;
                        if is_truthy(&res) {
                            return Ok(IrValue::Bool(true));
                        }
                    }
                    return Ok(IrValue::Bool(false));
                }
                "all" => {
                    let callable = require_callable_arg(args, "all")?;
                    for it in arr {
                        let res = self.invoke_callable(&callable, std::slice::from_ref(it), ctx)?;
                        if !is_truthy(&res) {
                            return Ok(IrValue::Bool(false));
                        }
                    }
                    return Ok(IrValue::Bool(true));
                }
                _ => {}
            }
        }

        // Callable invocations
        if let Some(callable) = GdCallable::from_ir_value(&target_val) {
            match method {
                "call" => return self.invoke_callable(&callable, args, ctx),
                "callv" => {
                    let callv_args = match args.first() {
                        Some(IrValue::Array(a)) => a.as_slice(),
                        _ => &[],
                    };
                    return self.invoke_callable(&callable, callv_args, ctx);
                }
                "bind" => {
                    let bound = callable.bind(args);
                    return Ok(bound.to_ir_value());
                }
                "is_valid" => return Ok(IrValue::Bool(callable.is_valid())),
                _ => {}
            }
        }

        // Type methods from builtins catalog (fallback for non-variable / read-only targets)
        if let Some(res) = eval_method(&mut target_val, method, args) {
            return res.map_err(|e| VmError::TypeError { message: e });
        }

        // Node methods
        if !ctx.is_static
            && let Some(node) = &mut self.bound_node
            && let Some(res) = eval_node_builtin(node, method, args, &mut ctx.emitted_signals)
        {
            return res.map_err(|e| VmError::TypeError { message: e });
        }

        Err(VmError::MethodNotFound {
            name: method.to_string(),
        })
    }

    fn invoke_callable(
        &mut self,
        callable: &GdCallable,
        args: &[IrValue],
        ctx: &mut ExecutionContext,
    ) -> Result<IrValue, VmError> {
        if callable.bound_args.is_empty() {
            return self.eval_call(&callable.method, args, &EMPTY_LOCALS, ctx);
        }
        let mut combined = InlineArgs::with_capacity(args.len() + callable.bound_args.len());
        for a in args {
            combined.push(a.clone());
        }
        for b in &callable.bound_args {
            combined.push(b.clone());
        }
        self.eval_call(&callable.method, combined.as_slice(), &EMPTY_LOCALS, ctx)
    }

    fn eval_super_call(&mut self, method_name: &str, args: &[IrValue]) -> Result<IrValue, VmError> {
        let extends_name = self.module.extends.clone();
        if let Some(base_vm) = self.base_classes.get_mut(&extends_name) {
            let mut dummy_node = self.bound_node.clone().unwrap_or_else(|| IrNode {
                id: foreplay_ir::NodeId::new(1, 1).unwrap(),
                name: "Base".into(),
                class_name: extends_name.clone(),
                parent: None,
                instance_scene: None,
                properties: self.member_vars.clone(),
                groups: Vec::new(),
            });

            let res = base_vm.call_method(method_name, args, &mut dummy_node)?;
            for (k, v) in base_vm.member_vars.clone() {
                self.member_vars.insert(k, v);
            }
            Ok(res.return_value.unwrap_or(IrValue::Nil))
        } else {
            Ok(IrValue::Nil)
        }
    }
}

enum LocalScope<'a> {
    ReadOnly(&'a BTreeMap<String, IrValue>),
    Mutable(&'a mut BTreeMap<String, IrValue>),
}

impl LocalScope<'_> {
    #[inline]
    fn as_ref(&self) -> &BTreeMap<String, IrValue> {
        match self {
            Self::ReadOnly(m) => m,
            Self::Mutable(m) => m,
        }
    }
}

fn require_callable_arg(args: &[IrValue], op_name: &str) -> Result<GdCallable, VmError> {
    let arg = args.first().ok_or_else(|| VmError::TypeError {
        message: format!("{op_name} requires a Callable argument"),
    })?;
    GdCallable::from_ir_value(arg).ok_or_else(|| VmError::TypeError {
        message: format!("{op_name} expected Callable"),
    })
}

#[inline]
fn needs_collection_arg_coercion(ty: &GdType, method: &str) -> bool {
    matches!(
        (ty, method),
        (
            GdType::Array(_),
            "append" | "push_back" | "push_front" | "fill" | "insert" | "append_array"
        ) | (GdType::Dictionary(_, _), "merge")
    )
}

fn emitter_matches(listener_emitter: Option<&str>, event_emitter: Option<&str>) -> bool {
    match (listener_emitter, event_emitter) {
        (None, _) => true,
        (Some("self"), None) => true,
        (Some(a), Some(b)) => a == b,
        (Some(_), None) => false,
    }
}

fn enforce_collection_method_args(
    ty: &GdType,
    method: &str,
    args: &[IrValue],
) -> Result<InlineArgs, VmError> {
    let mut out = InlineArgs::from_slice(args);
    let slice = out.as_mut_slice();
    match (ty, method) {
        (GdType::Array(_), "append" | "push_back" | "push_front" | "fill") => {
            if let Some(first) = slice.first_mut() {
                let taken = std::mem::replace(first, IrValue::Nil);
                *first = ty
                    .coerce_array_element(taken)
                    .map_err(|e| VmError::TypeError { message: e })?;
            }
        }
        (GdType::Array(_), "insert") => {
            if let Some(second) = slice.get_mut(1) {
                let taken = std::mem::replace(second, IrValue::Nil);
                *second = ty
                    .coerce_array_element(taken)
                    .map_err(|e| VmError::TypeError { message: e })?;
            }
        }
        (GdType::Array(_), "append_array") | (GdType::Dictionary(_, _), "merge") => {
            if let Some(first) = slice.first_mut() {
                let taken = std::mem::replace(first, IrValue::Nil);
                *first = ty
                    .coerce_value(taken)
                    .map_err(|e| VmError::TypeError { message: e })?;
            }
        }
        _ => {}
    }
    Ok(out)
}

#[inline]
fn is_tagged_map(val: &IrValue) -> bool {
    matches!(val, IrValue::Map(m) if map_type_tag(m).is_some())
}

fn apply_inplace_method(
    slot: &mut IrValue,
    enforced_ty: Option<&GdType>,
    method: &str,
    args: &[IrValue],
) -> Option<Result<IrValue, VmError>> {
    if is_tagged_map(slot) {
        return None;
    }
    let coerced_buf = match enforced_ty {
        Some(ty) if needs_collection_arg_coercion(ty, method) => {
            match enforce_collection_method_args(ty, method, args) {
                Ok(buf) => Some(buf),
                Err(e) => return Some(Err(e)),
            }
        }
        _ => None,
    };
    let effective_args = coerced_buf.as_ref().map_or(args, InlineArgs::as_slice);
    let res = eval_method(slot, method, effective_args)?;
    let ret = match res {
        Ok(v) => v,
        Err(e) => return Some(Err(VmError::TypeError { message: e })),
    };
    if let Some(ty) = enforced_ty
        && method == "resize"
    {
        let cur = std::mem::replace(slot, IrValue::Nil);
        match ty.coerce_value(cur) {
            Ok(coerced) => *slot = coerced,
            Err(e) => return Some(Err(VmError::TypeError { message: e })),
        }
    }
    Some(Ok(ret))
}

enum BlockOutcome {
    Completed(Option<IrValue>),
    Suspended {
        cursor: usize,
        target: AwaitTarget,
        result_target: Option<String>,
        result_is_local: bool,
    },
}

struct ExecutionContext {
    steps: usize,
    max_budget: usize,
    emitted_signals: Vec<(String, Vec<IrValue>)>,
    logs: Vec<String>,
    current_func: String,
    is_static: bool,
    call_depth: usize,
}

impl ExecutionContext {
    fn new(max_budget: usize, current_func: &str, is_static: bool) -> Self {
        Self::with_depth(max_budget, current_func, is_static, 0)
    }

    fn with_depth(
        max_budget: usize,
        current_func: &str,
        is_static: bool,
        call_depth: usize,
    ) -> Self {
        Self {
            steps: 0,
            max_budget,
            emitted_signals: Vec::new(),
            logs: Vec::new(),
            current_func: current_func.to_string(),
            is_static,
            call_depth,
        }
    }

    fn tick(&mut self) -> Result<(), VmError> {
        self.steps += 1;
        if self.steps > self.max_budget {
            return Err(VmError::BudgetExceeded {
                budget: self.max_budget,
            });
        }
        Ok(())
    }
}

fn determine_await_target(val: &IrValue) -> AwaitTarget {
    match val {
        IrValue::Map(m) => match map_type_tag(m) {
            Some("SceneTreeTimer") => {
                let rem = match m.get("remaining_sec") {
                    Some(IrValue::F64(f)) => *f,
                    Some(IrValue::I64(i)) => *i as f64,
                    _ => 0.0,
                };
                AwaitTarget::Timer { remaining_sec: rem }
            }
            Some("Signal") => {
                let sig_name = match m.get("signal_name") {
                    Some(IrValue::String(s)) => s.clone(),
                    _ => String::new(),
                };
                if let Some(rem_val) = m.get("remaining_sec") {
                    let rem = match rem_val {
                        IrValue::F64(f) => *f,
                        IrValue::I64(i) => *i as f64,
                        _ => 0.0,
                    };
                    AwaitTarget::Timer { remaining_sec: rem }
                } else {
                    let emitter = match m.get("emitter") {
                        Some(IrValue::String(s)) => Some(s.clone()),
                        _ => None,
                    };
                    AwaitTarget::Signal {
                        emitter,
                        signal_name: sig_name,
                    }
                }
            }
            _ => AwaitTarget::Timer { remaining_sec: 0.0 },
        },
        IrValue::String(s) => AwaitTarget::Signal {
            emitter: None,
            signal_name: s.clone(),
        },
        IrValue::F64(sec) => AwaitTarget::Timer {
            remaining_sec: *sec,
        },
        IrValue::I64(sec) => AwaitTarget::Timer {
            remaining_sec: *sec as f64,
        },
        _ => AwaitTarget::Timer { remaining_sec: 0.0 },
    }
}

fn match_pattern(
    val: &IrValue,
    pat: &GdPattern,
    constants: &BTreeMap<String, IrValue>,
    out: &mut Vec<(String, IrValue)>,
) -> bool {
    match pat {
        GdPattern::Wildcard => true,
        GdPattern::Bind(name) => {
            out.push((name.clone(), val.clone()));
            true
        }
        GdPattern::Const(name) => {
            if let Some(const_val) = constants.get(name) {
                values_match_equal(val, const_val)
            } else {
                matches!(val, IrValue::String(s) if s == name)
            }
        }
        GdPattern::Literal(lit) => values_match_equal(val, lit),
        GdPattern::Array {
            prefix,
            has_rest,
            rest_bind,
            suffix,
        } => {
            let IrValue::Array(items) = val else {
                return false;
            };
            let min_len = prefix.len() + suffix.len();
            if *has_rest {
                if items.len() < min_len {
                    return false;
                }
            } else if items.len() != min_len {
                return false;
            }
            let saved_len = out.len();
            for (i, p) in prefix.iter().enumerate() {
                if !match_pattern(&items[i], p, constants, out) {
                    out.truncate(saved_len);
                    return false;
                }
            }
            let suffix_start = items.len() - suffix.len();
            if let Some(rest_name) = rest_bind {
                let middle = items[prefix.len()..suffix_start].to_vec();
                out.push((rest_name.clone(), IrValue::Array(middle)));
            }
            for (offset, p) in suffix.iter().enumerate() {
                if !match_pattern(&items[suffix_start + offset], p, constants, out) {
                    out.truncate(saved_len);
                    return false;
                }
            }
            true
        }
        GdPattern::Dict { pairs, open } => {
            let IrValue::Map(m) = val else {
                return false;
            };
            if !*open && m.len() != pairs.len() {
                return false;
            }
            let saved_len = out.len();
            for (k, maybe_pat) in pairs {
                let Some(item) = m.get(k) else {
                    out.truncate(saved_len);
                    return false;
                };
                if let Some(p) = maybe_pat
                    && !match_pattern(item, p, constants, out)
                {
                    out.truncate(saved_len);
                    return false;
                }
            }
            true
        }
    }
}

fn values_match_equal(a: &IrValue, b: &IrValue) -> bool {
    match (a, b) {
        (IrValue::I64(x), IrValue::F64(y)) => (*x as f64) == *y,
        (IrValue::F64(x), IrValue::I64(y)) => *x == (*y as f64),
        _ => a == b,
    }
}

fn apply_assign_op(old: &IrValue, rhs: &IrValue, op: &AssignOp) -> Result<IrValue, VmError> {
    match op {
        AssignOp::Assign => Ok(rhs.clone()),
        AssignOp::AddAssign => eval_binary_op(old, rhs, &BinOp::Add),
        AssignOp::SubAssign => eval_binary_op(old, rhs, &BinOp::Sub),
        AssignOp::MulAssign => eval_binary_op(old, rhs, &BinOp::Mul),
        AssignOp::DivAssign => eval_binary_op(old, rhs, &BinOp::Div),
    }
}

fn eval_binary_op(lhs: &IrValue, rhs: &IrValue, op: &BinOp) -> Result<IrValue, VmError> {
    match op {
        BinOp::Add => match (lhs, rhs) {
            (IrValue::I64(a), IrValue::I64(b)) => Ok(IrValue::I64(a.wrapping_add(*b))),
            (IrValue::F64(a), IrValue::F64(b)) => Ok(IrValue::F64(a + b)),
            (IrValue::I64(a), IrValue::F64(b)) => Ok(IrValue::F64(*a as f64 + b)),
            (IrValue::F64(a), IrValue::I64(b)) => Ok(IrValue::F64(a + *b as f64)),
            (IrValue::String(a), IrValue::String(b)) => {
                let mut out = String::with_capacity(a.len() + b.len());
                out.push_str(a);
                out.push_str(b);
                Ok(IrValue::String(out))
            }
            (IrValue::String(a), other) => {
                let b = ir_as_cow_str(other);
                let mut out = String::with_capacity(a.len() + b.len());
                out.push_str(a);
                out.push_str(b.as_ref());
                Ok(IrValue::String(out))
            }
            (other, IrValue::String(b)) => {
                let a = ir_as_cow_str(other);
                let mut out = String::with_capacity(a.len() + b.len());
                out.push_str(a.as_ref());
                out.push_str(b);
                Ok(IrValue::String(out))
            }
            (IrValue::Vec3([x1, y1, z1]), IrValue::Vec3([x2, y2, z2])) => {
                Ok(IrValue::Vec3([x1 + x2, y1 + y2, z1 + z2]))
            }
            (IrValue::Vec2([x1, y1]), IrValue::Vec2([x2, y2])) => {
                Ok(IrValue::Vec2([x1 + x2, y1 + y2]))
            }
            (IrValue::Array(a1), IrValue::Array(a2)) => {
                let mut combined = a1.clone();
                combined.extend(a2.clone());
                Ok(IrValue::Array(combined))
            }
            _ => Err(VmError::TypeError {
                message: format!("cannot add {lhs:?} and {rhs:?}"),
            }),
        },
        BinOp::Sub => match (lhs, rhs) {
            (IrValue::I64(a), IrValue::I64(b)) => Ok(IrValue::I64(a.wrapping_sub(*b))),
            (IrValue::F64(a), IrValue::F64(b)) => Ok(IrValue::F64(a - b)),
            (IrValue::I64(a), IrValue::F64(b)) => Ok(IrValue::F64(*a as f64 - b)),
            (IrValue::F64(a), IrValue::I64(b)) => Ok(IrValue::F64(a - *b as f64)),
            (IrValue::Vec3([x1, y1, z1]), IrValue::Vec3([x2, y2, z2])) => {
                Ok(IrValue::Vec3([x1 - x2, y1 - y2, z1 - z2]))
            }
            (IrValue::Vec2([x1, y1]), IrValue::Vec2([x2, y2])) => {
                Ok(IrValue::Vec2([x1 - x2, y1 - y2]))
            }
            _ => Err(VmError::TypeError {
                message: format!("cannot subtract {rhs:?} from {lhs:?}"),
            }),
        },
        BinOp::Mul => match (lhs, rhs) {
            (IrValue::I64(a), IrValue::I64(b)) => Ok(IrValue::I64(a.wrapping_mul(*b))),
            (IrValue::F64(a), IrValue::F64(b)) => Ok(IrValue::F64(a * b)),
            (IrValue::I64(a), IrValue::F64(b)) => Ok(IrValue::F64(*a as f64 * b)),
            (IrValue::F64(a), IrValue::I64(b)) => Ok(IrValue::F64(a * *b as f64)),
            (IrValue::Vec3([x, y, z]), IrValue::F64(s)) => {
                let sf = *s as f32;
                Ok(IrValue::Vec3([x * sf, y * sf, z * sf]))
            }
            (IrValue::Vec3([x, y, z]), IrValue::I64(s)) => {
                let sf = *s as f32;
                Ok(IrValue::Vec3([x * sf, y * sf, z * sf]))
            }
            (IrValue::Vec2([x, y]), IrValue::F64(s)) => {
                let sf = *s as f32;
                Ok(IrValue::Vec2([x * sf, y * sf]))
            }
            (IrValue::Vec2([x, y]), IrValue::I64(s)) => {
                let sf = *s as f32;
                Ok(IrValue::Vec2([x * sf, y * sf]))
            }
            _ => Err(VmError::TypeError {
                message: format!("cannot multiply {lhs:?} and {rhs:?}"),
            }),
        },
        BinOp::Div => match (lhs, rhs) {
            (IrValue::I64(a), IrValue::I64(b)) => {
                if *b == 0 {
                    return Err(VmError::DivisionByZero);
                }
                Ok(IrValue::I64(a.wrapping_div(*b)))
            }
            (IrValue::F64(a), IrValue::F64(b)) => {
                if *b == 0.0 {
                    return Err(VmError::DivisionByZero);
                }
                Ok(IrValue::F64(a / b))
            }
            (IrValue::F64(a), IrValue::I64(b)) => {
                if *b == 0 {
                    return Err(VmError::DivisionByZero);
                }
                Ok(IrValue::F64(a / *b as f64))
            }
            (IrValue::I64(a), IrValue::F64(b)) => {
                if *b == 0.0 {
                    return Err(VmError::DivisionByZero);
                }
                Ok(IrValue::F64(*a as f64 / b))
            }
            _ => Err(VmError::TypeError {
                message: format!("cannot divide {lhs:?} by {rhs:?}"),
            }),
        },
        BinOp::Mod => match (lhs, rhs) {
            (IrValue::I64(a), IrValue::I64(b)) => {
                if *b == 0 {
                    return Err(VmError::DivisionByZero);
                }
                Ok(IrValue::I64(a.wrapping_rem(*b)))
            }
            _ => Err(VmError::TypeError {
                message: format!("cannot modulo {lhs:?} by {rhs:?}"),
            }),
        },
        BinOp::Eq => Ok(IrValue::Bool(values_match_equal(lhs, rhs))),
        BinOp::Ne => Ok(IrValue::Bool(!values_match_equal(lhs, rhs))),
        BinOp::Lt => Ok(IrValue::Bool(to_f64(lhs)? < to_f64(rhs)?)),
        BinOp::Le => Ok(IrValue::Bool(to_f64(lhs)? <= to_f64(rhs)?)),
        BinOp::Gt => Ok(IrValue::Bool(to_f64(lhs)? > to_f64(rhs)?)),
        BinOp::Ge => Ok(IrValue::Bool(to_f64(lhs)? >= to_f64(rhs)?)),
        BinOp::And => Ok(IrValue::Bool(is_truthy(lhs) && is_truthy(rhs))),
        BinOp::Or => Ok(IrValue::Bool(is_truthy(lhs) || is_truthy(rhs))),
    }
}

fn is_truthy(val: &IrValue) -> bool {
    match val {
        IrValue::Nil => false,
        IrValue::Bool(b) => *b,
        IrValue::I64(i) => *i != 0,
        IrValue::F64(f) => *f != 0.0,
        IrValue::String(s) => !s.is_empty(),
        IrValue::Array(a) => !a.is_empty(),
        IrValue::Map(m) => !m.is_empty(),
        _ => true,
    }
}

fn to_f64(val: &IrValue) -> Result<f64, VmError> {
    match val {
        IrValue::F64(f) => Ok(*f),
        IrValue::I64(i) => Ok(*i as f64),
        other => Err(VmError::TypeError {
            message: format!("expected number, got {other:?}"),
        }),
    }
}

fn to_i64(val: &IrValue) -> Result<i64, VmError> {
    match val {
        IrValue::I64(i) => Ok(*i),
        IrValue::F64(f) => Ok(*f as i64),
        other => Err(VmError::TypeError {
            message: format!("expected integer, got {other:?}"),
        }),
    }
}

fn to_f32(val: &IrValue) -> f32 {
    match val {
        IrValue::F64(f) => *f as f32,
        IrValue::I64(i) => *i as f32,
        _ => 0.0,
    }
}

fn index_ir_value(container: &IrValue, idx: &IrValue) -> Result<IrValue, VmError> {
    match container {
        IrValue::Array(arr) => {
            let i = to_i64(idx)?;
            if i >= 0 && (i as usize) < arr.len() {
                Ok(arr[i as usize].clone())
            } else {
                Ok(IrValue::Nil)
            }
        }
        IrValue::Map(m) => {
            let k = ir_as_cow_str(idx);
            Ok(m.get(k.as_ref()).cloned().unwrap_or(IrValue::Nil))
        }
        other => Err(VmError::TypeError {
            message: format!("cannot index into {other:?}"),
        }),
    }
}

fn get_component_prop(val: &IrValue, prop: &str) -> Result<IrValue, VmError> {
    match (val, prop) {
        (IrValue::Vec3([x, _, _]), "x") => Ok(IrValue::F64(*x as f64)),
        (IrValue::Vec3([_, y, _]), "y") => Ok(IrValue::F64(*y as f64)),
        (IrValue::Vec3([_, _, z]), "z") => Ok(IrValue::F64(*z as f64)),
        (IrValue::Vec2([x, _]), "x") => Ok(IrValue::F64(*x as f64)),
        (IrValue::Vec2([_, y]), "y") => Ok(IrValue::F64(*y as f64)),
        (IrValue::Color([r, _, _, _]), "r") => Ok(IrValue::F64(*r as f64)),
        (IrValue::Color([_, g, _, _]), "g") => Ok(IrValue::F64(*g as f64)),
        (IrValue::Color([_, _, b, _]), "b") => Ok(IrValue::F64(*b as f64)),
        (IrValue::Color([_, _, _, a]), "a") => Ok(IrValue::F64(*a as f64)),
        (IrValue::Map(m), key) => Ok(m.get(key).cloned().unwrap_or(IrValue::Nil)),
        (other, _) => Err(VmError::TypeError {
            message: format!("cannot access property '{prop}' on {other:?}"),
        }),
    }
}

fn set_component_prop(val: &mut IrValue, prop: &str, new_val: IrValue) -> Result<(), VmError> {
    if let IrValue::Map(m) = val {
        set_map_value(m, prop, new_val);
        return Ok(());
    }
    let f = to_f32(&new_val);
    let slot = match (val, prop) {
        (IrValue::Vec3([x, _, _]), "x") | (IrValue::Vec2([x, _]), "x") => x,
        (IrValue::Vec3([_, y, _]), "y") | (IrValue::Vec2([_, y]), "y") => y,
        (IrValue::Vec3([_, _, z]), "z") => z,
        (IrValue::Color([r, _, _, _]), "r") => r,
        (IrValue::Color([_, g, _, _]), "g") => g,
        (IrValue::Color([_, _, b, _]), "b") => b,
        (IrValue::Color([_, _, _, a]), "a") => a,
        (other, _) => {
            return Err(VmError::TypeError {
                message: format!("cannot set property '{prop}' on {other:?}"),
            });
        }
    };
    *slot = f;
    Ok(())
}

fn bind_function_args(func: &FunctionAst, args: &[IrValue]) -> BTreeMap<String, IrValue> {
    let mut locals = BTreeMap::new();
    for (idx, param) in func.parameters.iter().enumerate() {
        let arg_val = args
            .get(idx)
            .cloned()
            .or_else(|| func.default_args.get(param).cloned())
            .unwrap_or(IrValue::Nil);
        locals.insert(param.clone(), arg_val);
    }
    locals
}

fn sync_map_into(src: &BTreeMap<String, IrValue>, dst: &mut BTreeMap<String, IrValue>) {
    for (k, v) in src {
        set_map_value(dst, k, v.clone());
    }
}

/// Walks every unquoted byte in `s`, updating bracket depth (`()`, `[]`, `{}`).
/// Invokes `f(idx, byte, depth_before)` on non-quote bytes; stops early when `f` returns `false`.
/// Returns `true` if bracket depth never went negative and ended at `0` (when not stopped early).
fn scan_unquoted_depth(s: &str, mut f: impl FnMut(usize, u8, usize) -> bool) -> bool {
    let bytes = s.as_bytes();
    let mut depth = 0usize;
    let mut balanced = true;
    let mut in_quote = false;
    let mut quote_char = b'"';
    for (idx, &b) in bytes.iter().enumerate() {
        if (b == b'"' || b == b'\'') && (idx == 0 || bytes[idx - 1] != b'\\') {
            if !in_quote {
                in_quote = true;
                quote_char = b;
            } else if b == quote_char {
                in_quote = false;
            }
            continue;
        }
        if in_quote {
            continue;
        }
        match b {
            b'(' | b'[' | b'{' => depth += 1,
            b')' | b']' | b'}' => {
                if depth == 0 {
                    balanced = false;
                } else {
                    depth -= 1;
                }
            }
            _ => {
                if !f(idx, b, depth) {
                    return balanced && depth == 0;
                }
            }
        }
    }
    balanced && depth == 0
}

fn strip_inline_comment(line: &str) -> &str {
    let mut end = line.len();
    let bytes = line.as_bytes();
    let mut in_quote = false;
    let mut quote_char = b'"';
    for (idx, &b) in bytes.iter().enumerate() {
        if (b == b'"' || b == b'\'') && (idx == 0 || bytes[idx - 1] != b'\\') {
            if !in_quote {
                in_quote = true;
                quote_char = b;
            } else if b == quote_char {
                in_quote = false;
            }
        } else if b == b'#' && !in_quote {
            end = idx;
            break;
        }
    }
    &line[..end]
}

/// Parses `name[: Type] = expr` or `name := expr` into `(name, explicit_type, is_inferred, expr_opt)`.
fn parse_var_header(rest: &str) -> (&str, Option<&str>, bool, Option<&str>) {
    let mut eq_idx = None;
    scan_unquoted_depth(rest, |idx, b, depth| {
        if depth == 0 && b == b'=' {
            eq_idx = Some(idx);
            false
        } else {
            true
        }
    });

    fn split_name_type(s: &str) -> (&str, Option<&str>) {
        if let Some(col) = s.find(':') {
            let t = s[col + 1..].trim();
            (s[..col].trim(), (!t.is_empty()).then_some(t))
        } else {
            (s, None)
        }
    }

    if let Some(eq) = eq_idx {
        let inferred = eq > 0 && rest.as_bytes()[eq - 1] == b':';
        let lhs = rest[..if inferred { eq - 1 } else { eq }].trim();
        let rhs = rest[eq + 1..].trim();
        let (name, explicit_type) = split_name_type(lhs);
        (name, explicit_type, inferred, Some(rhs))
    } else {
        let (name, explicit_type) = split_name_type(rest.trim());
        (name, explicit_type, false, None)
    }
}

/// Parses function bodies (`func` and `static func`) from GDScript source based on indentation.
fn parse_source_functions(source: &str) -> Result<BTreeMap<String, FunctionAst>, VmError> {
    let mut functions = BTreeMap::new();
    let lines: Vec<&str> = source.lines().collect();
    let mut idx = 0;

    while idx < lines.len() {
        let line = lines[idx];
        let indent = line.len() - line.trim_start().len();
        let trimmed = strip_inline_comment(line).trim();

        let func_header = if indent == 0 {
            if let Some(rest) = trimmed.strip_prefix("static func ") {
                Some((rest, true))
            } else {
                trimmed.strip_prefix("func ").map(|rest| (rest, false))
            }
        } else {
            None
        };

        if let Some((rest, is_static)) = func_header {
            let func_decl = rest.trim_end_matches(':').trim();
            let (func_name, params, default_args) = parse_func_signature(func_decl);

            idx += 1;
            let mut body_lines = Vec::new();

            while idx < lines.len() {
                let body_line = lines[idx];
                let body_trimmed = body_line.trim();

                if body_trimmed.is_empty() || body_trimmed.starts_with('#') {
                    idx += 1;
                    continue;
                }

                let body_indent = body_line.len() - body_line.trim_start().len();
                if body_indent == 0 && !body_trimmed.is_empty() {
                    break;
                }

                body_lines.push(body_line);
                idx += 1;
            }

            let body_stmts = parse_statements(&body_lines)?;
            functions.insert(
                func_name.clone(),
                FunctionAst {
                    name: func_name,
                    parameters: params,
                    default_args,
                    body: body_stmts,
                    is_static,
                },
            );
        } else {
            idx += 1;
        }
    }

    Ok(functions)
}

fn parse_func_signature(decl: &str) -> (String, Vec<String>, BTreeMap<String, IrValue>) {
    let clean = if let Some(idx) = decl.find("->") {
        decl[..idx].trim()
    } else {
        decl.trim()
    };

    if let Some(open) = clean.find('(') {
        let name = clean[..open].trim().to_string();
        let close = clean.rfind(')').unwrap_or(clean.len());
        let params_str = clean[open + 1..close].trim();
        let mut params = Vec::new();
        let mut default_args = BTreeMap::new();
        for (p_name, def) in parse_lambda_params_depth(params_str, 0) {
            params.push(p_name.clone());
            if let Some(val) = def {
                default_args.insert(p_name, val);
            }
        }
        (name, params, default_args)
    } else {
        (clean.to_string(), Vec::new(), BTreeMap::new())
    }
}

fn collect_indented_block<'a>(
    lines: &[&'a str],
    i: &mut usize,
    parent_indent: usize,
) -> Vec<&'a str> {
    let mut out = Vec::new();
    while *i < lines.len() {
        let next_raw = lines[*i];
        let next_trimmed = next_raw.trim();
        if next_trimmed.is_empty() || next_trimmed.starts_with('#') {
            *i += 1;
            continue;
        }
        if (next_raw.len() - next_raw.trim_start().len()) <= parent_indent {
            break;
        }
        out.push(next_raw);
        *i += 1;
    }
    out
}

fn parse_statements(lines: &[&str]) -> Result<Vec<Stmt>, VmError> {
    parse_statements_depth(lines, 0)
}

fn parse_statements_depth(lines: &[&str], depth: usize) -> Result<Vec<Stmt>, VmError> {
    if depth > MAX_PARSE_DEPTH {
        return Err(VmError::ParseError {
            message: format!("maximum parse nesting depth ({MAX_PARSE_DEPTH}) exceeded"),
        });
    }
    let mut stmts = Vec::new();
    let mut i = 0;

    while i < lines.len() {
        let raw = lines[i];
        let line = strip_inline_comment(raw).trim();
        if line.is_empty() || line.starts_with('#') {
            i += 1;
            continue;
        }

        let cur_indent = raw.len() - raw.trim_start().len();

        if line == "pass" {
            stmts.push(Stmt::Pass);
            i += 1;
            continue;
        }

        if let Some(rest) = line.strip_prefix("while ")
            && rest.ends_with(':')
        {
            let cond = parse_expression_depth(rest.trim_end_matches(':').trim(), depth)?;
            i += 1;
            let body_lines = collect_indented_block(lines, &mut i, cur_indent);
            stmts.push(Stmt::While {
                condition: cond,
                body: parse_statements_depth(&body_lines, depth + 1)?,
            });
            continue;
        }

        if let Some(rest) = line.strip_prefix("if ")
            && rest.ends_with(':')
        {
            let cond = parse_expression_depth(rest.trim_end_matches(':').trim(), depth)?;
            i += 1;
            let body_lines = collect_indented_block(lines, &mut i, cur_indent);
            let body = parse_statements_depth(&body_lines, depth + 1)?;

            let mut elifs = Vec::new();
            let mut else_body = None;

            while i < lines.len() {
                let check_raw = lines[i];
                let check_trimmed = strip_inline_comment(check_raw).trim();
                if check_trimmed.is_empty() || check_trimmed.starts_with('#') {
                    i += 1;
                    continue;
                }
                if (check_raw.len() - check_raw.trim_start().len()) != cur_indent {
                    break;
                }

                if let Some(elif_rest) = check_trimmed.strip_prefix("elif ")
                    && elif_rest.ends_with(':')
                {
                    let elif_cond =
                        parse_expression_depth(elif_rest.trim_end_matches(':').trim(), depth)?;
                    i += 1;
                    let elif_lines = collect_indented_block(lines, &mut i, cur_indent);
                    elifs.push((elif_cond, parse_statements_depth(&elif_lines, depth + 1)?));
                } else if check_trimmed == "else:" {
                    i += 1;
                    let else_lines = collect_indented_block(lines, &mut i, cur_indent);
                    else_body = Some(parse_statements_depth(&else_lines, depth + 1)?);
                    break;
                } else {
                    break;
                }
            }

            stmts.push(Stmt::If {
                condition: cond,
                body,
                elifs,
                else_body,
            });
            continue;
        }

        if let Some(rest) = line.strip_prefix("for ")
            && rest.ends_with(':')
        {
            let header = rest.trim_end_matches(':').trim();
            if let Some((var_part, col_part)) = header.split_once(" in ") {
                let var_name = var_part.trim().to_string();
                let col_part = col_part.trim();
                i += 1;
                let body_lines = collect_indented_block(lines, &mut i, cur_indent);
                let body = parse_statements_depth(&body_lines, depth + 1)?;

                if let Some(inner) = col_part.strip_prefix("range(")
                    && inner.ends_with(')')
                {
                    let r_args = split_comma_args(&inner[..inner.len() - 1]);
                    let (start_expr, end_expr) = if r_args.len() == 1 {
                        (
                            Expr::Literal(IrValue::I64(0)),
                            parse_expression_depth(r_args[0].trim(), depth)?,
                        )
                    } else if r_args.len() >= 2 {
                        (
                            parse_expression_depth(r_args[0].trim(), depth)?,
                            parse_expression_depth(r_args[1].trim(), depth)?,
                        )
                    } else {
                        (
                            Expr::Literal(IrValue::I64(0)),
                            Expr::Literal(IrValue::I64(0)),
                        )
                    };
                    stmts.push(Stmt::For {
                        var_name,
                        range_start: start_expr,
                        range_end: end_expr,
                        body,
                    });
                } else {
                    stmts.push(Stmt::ForIn {
                        var_name,
                        collection: parse_expression_depth(col_part, depth)?,
                        body,
                    });
                }
                continue;
            }
        }

        // Godot 4 `match` statement
        if let Some(rest) = line.strip_prefix("match ")
            && rest.ends_with(':')
        {
            let match_expr = parse_expression_depth(rest.trim_end_matches(':').trim(), depth)?;
            i += 1;
            let match_lines = collect_indented_block(lines, &mut i, cur_indent);
            let arms = parse_match_arms_depth(&match_lines, depth + 1)?;
            stmts.push(Stmt::Match {
                expr: match_expr,
                arms,
            });
            continue;
        }

        if let Some(rest) = line.strip_prefix("await ") {
            let expr = parse_expression_depth(rest.trim(), depth)?;
            stmts.push(Stmt::Await(expr));
            i += 1;
            continue;
        }

        if let Some(rest) = line.strip_prefix("return") {
            let expr_str = rest.trim();
            if expr_str.is_empty() {
                stmts.push(Stmt::Return(None));
            } else {
                let expr = parse_expression_depth(expr_str, depth)?;
                stmts.push(Stmt::Return(Some(expr)));
            }
            i += 1;
            continue;
        }

        if let Some(rest) = line.strip_prefix("var ") {
            let (name, explicit_type, inferred, expr_opt) = parse_var_header(rest);
            let init = match expr_opt {
                Some(s) => Some(parse_expression_depth(s, depth)?),
                None => None,
            };
            let type_hint = explicit_type.map(GdType::parse);
            stmts.push(Stmt::VarDecl {
                name: name.to_string(),
                type_hint,
                inferred,
                init,
            });
            i += 1;
            continue;
        }

        if let Some((target, op, expr_str)) = split_assignment(line) {
            let expr = parse_expression_depth(expr_str, depth)?;
            stmts.push(Stmt::Assign { target, op, expr });
            i += 1;
            continue;
        }

        // Call expression or await expression statement
        if line.contains('(') || line.starts_with("super") || line.contains('.') {
            let expr = parse_expression_depth(line, depth)?;
            stmts.push(Stmt::Call(expr));
            i += 1;
            continue;
        }

        i += 1;
    }

    Ok(stmts)
}

fn parse_match_arms_depth(lines: &[&str], depth: usize) -> Result<Vec<MatchArm>, VmError> {
    if depth > MAX_PARSE_DEPTH {
        return Err(VmError::ParseError {
            message: format!("maximum parse nesting depth ({MAX_PARSE_DEPTH}) exceeded"),
        });
    }
    let mut arms = Vec::new();
    let mut idx = 0;

    let arm_indent = lines
        .iter()
        .map(|l| l.len() - l.trim_start().len())
        .min()
        .unwrap_or(4);

    while idx < lines.len() {
        let raw = lines[idx];
        let trimmed = strip_inline_comment(raw).trim();
        if trimmed.is_empty() || trimmed.starts_with('#') {
            idx += 1;
            continue;
        }

        let cur_indent = raw.len() - raw.trim_start().len();
        if cur_indent != arm_indent {
            idx += 1;
            continue;
        }

        let header = trimmed.trim_end_matches(':');
        let (pat_str, guard_expr) =
            if let Some(when_idx) = find_top_level_operator(header, " when ") {
                let pat = header[..when_idx].trim();
                let guard = header[when_idx + 6..].trim();
                (pat, Some(parse_expression_depth(guard, depth)?))
            } else {
                (header.trim(), None)
            };

        let patterns = parse_comma_patterns_depth(pat_str, depth)?;

        idx += 1;
        let body_lines = collect_indented_block(lines, &mut idx, arm_indent);
        let body = parse_statements_depth(&body_lines, depth + 1)?;
        arms.push(MatchArm {
            patterns,
            guard: guard_expr,
            body,
        });
    }

    Ok(arms)
}

fn parse_comma_patterns_depth(s: &str, depth: usize) -> Result<Vec<GdPattern>, VmError> {
    let parts = split_comma_args(s);
    let mut patterns = Vec::new();
    for p in parts {
        let clean = p.trim();
        if !clean.is_empty() {
            patterns.push(parse_single_pattern_depth(clean, depth)?);
        }
    }
    Ok(patterns)
}

fn parse_single_pattern_depth(s: &str, depth: usize) -> Result<GdPattern, VmError> {
    if depth > MAX_PARSE_DEPTH {
        return Err(VmError::ParseError {
            message: format!("maximum parse nesting depth ({MAX_PARSE_DEPTH}) exceeded"),
        });
    }
    if s == "_" {
        return Ok(GdPattern::Wildcard);
    }
    if let Some(rest) = s.strip_prefix("var ") {
        return Ok(GdPattern::Bind(rest.trim().to_string()));
    }
    if s.starts_with('[') && s.ends_with(']') {
        let inner = s[1..s.len() - 1].trim();
        if inner.is_empty() {
            return Ok(GdPattern::Array {
                prefix: Vec::new(),
                has_rest: false,
                rest_bind: None,
                suffix: Vec::new(),
            });
        }
        let parts = split_comma_args(inner);
        let mut prefix = Vec::new();
        let mut suffix = Vec::new();
        let mut has_rest = false;
        let mut rest_bind = None;
        for p in parts {
            let clean = p.trim();
            if clean == ".." {
                has_rest = true;
            } else if let Some(after_dots) = clean.strip_prefix("..") {
                has_rest = true;
                let bind_part = after_dots.trim();
                let bind_name = bind_part.strip_prefix("var ").unwrap_or(bind_part).trim();
                if !bind_name.is_empty() {
                    rest_bind = Some(bind_name.to_string());
                }
            } else if !clean.is_empty() {
                let pat = parse_single_pattern_depth(clean, depth + 1)?;
                if has_rest {
                    suffix.push(pat);
                } else {
                    prefix.push(pat);
                }
            }
        }
        return Ok(GdPattern::Array {
            prefix,
            has_rest,
            rest_bind,
            suffix,
        });
    }
    if s.starts_with('{') && s.ends_with('}') {
        let inner = s[1..s.len() - 1].trim();
        let parts = split_comma_args(inner);
        let mut pairs = Vec::new();
        // Godot 4 dict patterns match extra keys unless strictly constrained; `..` is explicitly allowed.
        let mut open = true;
        for p in parts {
            let clean = p.trim();
            if clean.is_empty() {
                continue;
            }
            if clean == ".." {
                open = true;
                continue;
            }
            if let Some(col) = find_top_level_colon(clean) {
                let k_str = clean[..col].trim().trim_matches('"').trim_matches('\'');
                let pat = parse_single_pattern_depth(clean[col + 1..].trim(), depth + 1)?;
                pairs.push((k_str.to_string(), Some(pat)));
            } else {
                // Key-existence pattern `{"key"}`
                let k_str = clean.trim_matches('"').trim_matches('\'');
                pairs.push((k_str.to_string(), None));
            }
        }
        return Ok(GdPattern::Dict { pairs, open });
    }

    if s == "true" {
        return Ok(GdPattern::Literal(IrValue::Bool(true)));
    }
    if s == "false" {
        return Ok(GdPattern::Literal(IrValue::Bool(false)));
    }
    if s == "null" {
        return Ok(GdPattern::Literal(IrValue::Nil));
    }
    if s.len() >= 2
        && ((s.starts_with('"') && s.ends_with('"')) || (s.starts_with('\'') && s.ends_with('\'')))
    {
        return Ok(GdPattern::Literal(IrValue::String(
            s[1..s.len() - 1].to_string(),
        )));
    }
    if let Ok(i) = s.parse::<i64>() {
        return Ok(GdPattern::Literal(IrValue::I64(i)));
    }
    if let Ok(f) = s.parse::<f64>() {
        return Ok(GdPattern::Literal(IrValue::F64(f)));
    }

    // Bare identifier pattern -> constant reference (`const MAX_HP = 100` -> `match x: MAX_HP:`)
    if !s.is_empty()
        && s.chars()
            .next()
            .is_some_and(|c| c.is_ascii_alphabetic() || c == '_')
        && s.chars().all(|c| c.is_ascii_alphanumeric() || c == '_')
    {
        return Ok(GdPattern::Const(s.to_string()));
    }

    Ok(GdPattern::Literal(IrValue::String(
        s.trim_matches('"').trim_matches('\'').to_string(),
    )))
}

fn find_top_level_colon(s: &str) -> Option<usize> {
    let mut found = None;
    scan_unquoted_depth(s, |idx, b, depth| {
        if depth == 0 && b == b':' {
            found = Some(idx);
            false
        } else {
            true
        }
    });
    found
}

fn split_assignment(line: &str) -> Option<(AssignTarget, AssignOp, &str)> {
    let ops = [
        ("+=", AssignOp::AddAssign),
        ("-=", AssignOp::SubAssign),
        ("*=", AssignOp::MulAssign),
        ("/=", AssignOp::DivAssign),
        ("=", AssignOp::Assign),
    ];

    for (op_str, op) in ops {
        if let Some(idx) = find_top_level_operator(line, op_str) {
            if op == AssignOp::Assign
                && (line[..idx].ends_with(['!', '<', '>', '=']) || line[idx + 1..].starts_with('='))
            {
                continue;
            }

            let lhs = line[..idx].trim();
            let rhs = line[idx + op_str.len()..].trim();

            let target = if let Some(b_open) = lhs.find('[')
                && lhs.ends_with(']')
            {
                let base = lhs[..b_open].trim().to_string();
                let inner = &lhs[b_open + 1..lhs.len() - 1];
                let index_expr = parse_expression(inner).ok()?;
                AssignTarget::Subscript {
                    base,
                    index: Box::new(index_expr),
                }
            } else if let Some(dot) = lhs.find('.') {
                AssignTarget::Property {
                    base: lhs[..dot].trim().to_string(),
                    prop: lhs[dot + 1..].trim().to_string(),
                }
            } else {
                AssignTarget::Variable(lhs.to_string())
            };

            return Some((target, op, rhs));
        }
    }
    None
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum TokKind {
    Ident,
    Number,
    Str,
    NodePath,
    True,
    False,
    Null,
    And,
    Or,
    Not,
    Await,
    Func,
    LParen,
    RParen,
    LBracket,
    RBracket,
    LBrace,
    RBrace,
    Comma,
    Colon,
    Dot,
    Plus,
    Minus,
    Star,
    Slash,
    Percent,
    EqEq,
    BangEq,
    Lt,
    LtEq,
    Gt,
    GtEq,
    Bang,
    Eof,
}

impl TokKind {
    #[inline]
    fn is_ident_like(self) -> bool {
        matches!(
            self,
            Self::Ident
                | Self::True
                | Self::False
                | Self::Null
                | Self::And
                | Self::Or
                | Self::Not
                | Self::Await
                | Self::Func
        )
    }

    #[inline]
    fn infix_op(self) -> Option<(BinOp, u8, u8)> {
        match self {
            Self::Or => Some((BinOp::Or, 10, 11)),
            Self::And => Some((BinOp::And, 20, 21)),
            Self::EqEq => Some((BinOp::Eq, 30, 31)),
            Self::BangEq => Some((BinOp::Ne, 30, 31)),
            Self::Lt => Some((BinOp::Lt, 30, 31)),
            Self::LtEq => Some((BinOp::Le, 30, 31)),
            Self::Gt => Some((BinOp::Gt, 30, 31)),
            Self::GtEq => Some((BinOp::Ge, 30, 31)),
            Self::Plus => Some((BinOp::Add, 40, 41)),
            Self::Minus => Some((BinOp::Sub, 40, 41)),
            Self::Star => Some((BinOp::Mul, 50, 51)),
            Self::Slash => Some((BinOp::Div, 50, 51)),
            Self::Percent => Some((BinOp::Mod, 50, 51)),
            _ => None,
        }
    }
}

#[derive(Clone, Copy, Debug)]
struct Token {
    kind: TokKind,
    start: usize,
    end: usize,
}

const PREFIX_NOT_BP: u8 = 25;
const PREFIX_UNARY_BP: u8 = 60;
const POSTFIX_BP: u8 = 70;

#[inline]
fn parse_number_lexeme(raw: &str) -> Result<IrValue, VmError> {
    if let Ok(i) = raw.parse::<i64>() {
        return Ok(IrValue::I64(i));
    }
    if let Ok(f) = raw.parse::<f64>() {
        return Ok(IrValue::F64(f));
    }
    Err(VmError::ParseError {
        message: format!("invalid numeric literal '{raw}'"),
    })
}

/// Zero-allocation single-pass streaming lexer + depth-capped `O(N)` Pratt expression parser.
struct PrattParser<'a> {
    src: &'a str,
    bytes: &'a [u8],
    pos: usize,
    peeked: Option<Token>,
    peeked_next: Option<Token>,
}

impl<'a> PrattParser<'a> {
    #[inline]
    fn new(src: &'a str) -> Self {
        Self {
            src,
            bytes: src.as_bytes(),
            pos: 0,
            peeked: None,
            peeked_next: None,
        }
    }

    #[inline]
    fn lex_next(&mut self) -> Result<Token, VmError> {
        let len = self.bytes.len();
        while self.pos < len && self.bytes[self.pos].is_ascii_whitespace() {
            self.pos += 1;
        }
        if self.pos >= len {
            return Ok(Token {
                kind: TokKind::Eof,
                start: len,
                end: len,
            });
        }
        let start = self.pos;
        let b = self.bytes[start];
        match b {
            b'(' => {
                self.pos += 1;
                Ok(Token { kind: TokKind::LParen, start, end: self.pos })
            }
            b')' => {
                self.pos += 1;
                Ok(Token { kind: TokKind::RParen, start, end: self.pos })
            }
            b'[' => {
                self.pos += 1;
                Ok(Token { kind: TokKind::LBracket, start, end: self.pos })
            }
            b']' => {
                self.pos += 1;
                Ok(Token { kind: TokKind::RBracket, start, end: self.pos })
            }
            b'{' => {
                self.pos += 1;
                Ok(Token { kind: TokKind::LBrace, start, end: self.pos })
            }
            b'}' => {
                self.pos += 1;
                Ok(Token { kind: TokKind::RBrace, start, end: self.pos })
            }
            b',' => {
                self.pos += 1;
                Ok(Token { kind: TokKind::Comma, start, end: self.pos })
            }
            b':' => {
                self.pos += 1;
                Ok(Token { kind: TokKind::Colon, start, end: self.pos })
            }
            b'+' => {
                self.pos += 1;
                Ok(Token { kind: TokKind::Plus, start, end: self.pos })
            }
            b'-' => {
                self.pos += 1;
                Ok(Token { kind: TokKind::Minus, start, end: self.pos })
            }
            b'*' => {
                self.pos += 1;
                Ok(Token { kind: TokKind::Star, start, end: self.pos })
            }
            b'/' => {
                self.pos += 1;
                Ok(Token { kind: TokKind::Slash, start, end: self.pos })
            }
            b'%' => {
                self.pos += 1;
                Ok(Token { kind: TokKind::Percent, start, end: self.pos })
            }
            b'=' => {
                if self.bytes.get(start + 1) == Some(&b'=') {
                    self.pos += 2;
                    Ok(Token { kind: TokKind::EqEq, start, end: self.pos })
                } else {
                    Err(VmError::ParseError {
                        message: "unexpected '=' in expression".into(),
                    })
                }
            }
            b'!' => {
                if self.bytes.get(start + 1) == Some(&b'=') {
                    self.pos += 2;
                    Ok(Token { kind: TokKind::BangEq, start, end: self.pos })
                } else {
                    self.pos += 1;
                    Ok(Token { kind: TokKind::Bang, start, end: self.pos })
                }
            }
            b'<' => {
                if self.bytes.get(start + 1) == Some(&b'=') {
                    self.pos += 2;
                    Ok(Token { kind: TokKind::LtEq, start, end: self.pos })
                } else {
                    self.pos += 1;
                    Ok(Token { kind: TokKind::Lt, start, end: self.pos })
                }
            }
            b'>' => {
                if self.bytes.get(start + 1) == Some(&b'=') {
                    self.pos += 2;
                    Ok(Token { kind: TokKind::GtEq, start, end: self.pos })
                } else {
                    self.pos += 1;
                    Ok(Token { kind: TokKind::Gt, start, end: self.pos })
                }
            }
            b'.' => {
                if self.bytes.get(start + 1).is_some_and(u8::is_ascii_digit) {
                    self.pos += 1;
                    self.scan_number_tail(start, true)
                } else {
                    self.pos += 1;
                    Ok(Token { kind: TokKind::Dot, start, end: self.pos })
                }
            }
            b'"' | b'\'' => self.scan_quoted(b, TokKind::Str),
            b'$' => {
                self.pos += 1;
                while self.pos < len && self.bytes[self.pos].is_ascii_whitespace() {
                    self.pos += 1;
                }
                if self.pos < len && matches!(self.bytes[self.pos], b'"' | b'\'') {
                    let quote = self.bytes[self.pos];
                    self.scan_quoted(quote, TokKind::NodePath)
                } else {
                    let path_start = self.pos;
                    while self.pos < len {
                        let c = self.bytes[self.pos];
                        if c.is_ascii_alphanumeric() || matches!(c, b'_' | b'/' | b'%') {
                            self.pos += 1;
                        } else if c == b'.' && self.bytes.get(self.pos + 1) == Some(&b'.') {
                            self.pos += 2;
                        } else {
                            break;
                        }
                    }
                    Ok(Token {
                        kind: TokKind::NodePath,
                        start: path_start,
                        end: self.pos,
                    })
                }
            }
            b'0'..=b'9' => self.scan_number_tail(start, false),
            b'a'..=b'z' | b'A'..=b'Z' | b'_' => {
                self.pos += 1;
                Ok(self.scan_ident_tail(start))
            }
            _ => {
                let ch = self.src[start..].chars().next().unwrap_or('\0');
                self.pos += ch.len_utf8();
                if ch.is_alphabetic() {
                    Ok(self.scan_ident_tail(start))
                } else {
                    Err(VmError::ParseError {
                        message: format!("unexpected character '{ch}' in expression"),
                    })
                }
            }
        }
    }

    #[inline]
    fn scan_ident_tail(&mut self, start: usize) -> Token {
        let len = self.bytes.len();
        loop {
            while self.pos < len
                && (self.bytes[self.pos].is_ascii_alphanumeric()
                    || self.bytes[self.pos] == b'_')
            {
                self.pos += 1;
            }
            if self.pos < len
                && self.bytes[self.pos] >= 128
                && let Some(ch) = self.src[self.pos..].chars().next()
                && ch.is_alphanumeric()
            {
                self.pos += ch.len_utf8();
                continue;
            }
            break;
        }
        let kind = match &self.src[start..self.pos] {
            "true" => TokKind::True,
            "false" => TokKind::False,
            "null" => TokKind::Null,
            "and" => TokKind::And,
            "or" => TokKind::Or,
            "not" => TokKind::Not,
            "await" => TokKind::Await,
            "func" => TokKind::Func,
            _ => TokKind::Ident,
        };
        Token {
            kind,
            start,
            end: self.pos,
        }
    }

    #[inline]
    fn scan_quoted(&mut self, quote: u8, kind: TokKind) -> Result<Token, VmError> {
        let len = self.bytes.len();
        self.pos += 1;
        let inner_start = self.pos;
        while self.pos < len {
            let b = self.bytes[self.pos];
            if b == b'\\' && self.pos + 1 < len {
                self.pos += 2;
                continue;
            }
            if b == quote {
                let inner_end = self.pos;
                self.pos += 1;
                return Ok(Token {
                    kind,
                    start: inner_start,
                    end: inner_end,
                });
            }
            self.pos += 1;
        }
        Err(VmError::ParseError {
            message: "unterminated string literal".into(),
        })
    }

    #[inline]
    fn has_valid_exponent(&self, exp_pos: usize) -> bool {
        let Some(&e) = self.bytes.get(exp_pos) else {
            return false;
        };
        if e != b'e' && e != b'E' {
            return false;
        }
        let mut p = exp_pos + 1;
        if self.bytes.get(p).is_some_and(|&c| c == b'+' || c == b'-') {
            p += 1;
        }
        self.bytes.get(p).is_some_and(u8::is_ascii_digit)
    }

    #[inline]
    fn scan_number_tail(&mut self, start: usize, seen_dot: bool) -> Result<Token, VmError> {
        let len = self.bytes.len();
        while self.pos < len && self.bytes[self.pos].is_ascii_digit() {
            self.pos += 1;
        }
        if !seen_dot && self.bytes.get(self.pos) == Some(&b'.') {
            let next_pos = self.pos + 1;
            let is_member_or_range = match self.bytes.get(next_pos).copied() {
                Some(b'.') => true,
                Some(b'e' | b'E') => !self.has_valid_exponent(next_pos),
                Some(c) if c.is_ascii_alphabetic() || c == b'_' => true,
                Some(c) if c >= 128 => self.src[next_pos..]
                    .chars()
                    .next()
                    .is_some_and(char::is_alphabetic),
                _ => false,
            };
            if !is_member_or_range {
                self.pos += 1;
                while self.pos < len && self.bytes[self.pos].is_ascii_digit() {
                    self.pos += 1;
                }
            }
        }
        if self
            .bytes
            .get(self.pos)
            .is_some_and(|&c| c == b'e' || c == b'E')
        {
            let exp_pos = self.pos;
            self.pos += 1;
            if self
                .bytes
                .get(self.pos)
                .is_some_and(|&c| c == b'+' || c == b'-')
            {
                self.pos += 1;
            }
            let dig_start = self.pos;
            while self.pos < len && self.bytes[self.pos].is_ascii_digit() {
                self.pos += 1;
            }
            if self.pos == dig_start {
                self.pos = exp_pos;
            }
        }
        Ok(Token {
            kind: TokKind::Number,
            start,
            end: self.pos,
        })
    }

    #[inline]
    fn peek(&mut self) -> Result<Token, VmError> {
        if let Some(t) = self.peeked {
            Ok(t)
        } else {
            let t = self.lex_next()?;
            self.peeked = Some(t);
            Ok(t)
        }
    }

    #[inline]
    fn peek2(&mut self) -> Result<Token, VmError> {
        let _ = self.peek()?;
        if let Some(t) = self.peeked_next {
            Ok(t)
        } else {
            let t = self.lex_next()?;
            self.peeked_next = Some(t);
            Ok(t)
        }
    }

    #[inline]
    fn advance(&mut self) -> Result<Token, VmError> {
        if let Some(t) = self.peeked.take() {
            self.peeked = self.peeked_next.take();
            Ok(t)
        } else {
            self.lex_next()
        }
    }

    #[inline]
    fn expect(&mut self, expected: TokKind, label: &str) -> Result<Token, VmError> {
        let tok = self.advance()?;
        if tok.kind == expected {
            Ok(tok)
        } else {
            Err(VmError::ParseError {
                message: format!("expected '{label}' in expression"),
            })
        }
    }

    fn parse_bp(&mut self, min_bp: u8, depth: usize) -> Result<Expr, VmError> {
        if depth > MAX_PARSE_DEPTH {
            return Err(VmError::ParseError {
                message: format!("maximum parse nesting depth ({MAX_PARSE_DEPTH}) exceeded"),
            });
        }

        let tok = self.advance()?;
        let mut lhs = match tok.kind {
            TokKind::True => Expr::Literal(IrValue::Bool(true)),
            TokKind::False => Expr::Literal(IrValue::Bool(false)),
            TokKind::Null => Expr::Literal(IrValue::Nil),
            TokKind::Str => Expr::Literal(IrValue::String(self.src[tok.start..tok.end].to_owned())),
            TokKind::Number => Expr::Literal(parse_number_lexeme(&self.src[tok.start..tok.end])?),
            TokKind::NodePath => Expr::Call {
                func_name: "get_node".into(),
                args: vec![Expr::Literal(IrValue::String(
                    self.src[tok.start..tok.end].to_owned(),
                ))],
            },
            TokKind::Ident => Expr::Var(self.src[tok.start..tok.end].to_owned()),
            TokKind::Func => {
                if self.peek()?.kind == TokKind::LParen {
                    self.parse_inline_lambda(depth + 1)?
                } else {
                    Expr::Var(self.src[tok.start..tok.end].to_owned())
                }
            }
            TokKind::LParen => {
                let inner = self.parse_bp(0, depth + 1)?;
                self.expect(TokKind::RParen, ")")?;
                inner
            }
            TokKind::LBracket => {
                if depth + 1 > MAX_PARSE_DEPTH {
                    return Err(VmError::ParseError {
                        message: format!(
                            "maximum parse nesting depth ({MAX_PARSE_DEPTH}) exceeded"
                        ),
                    });
                }
                let mut elems = Vec::new();
                while self.peek()?.kind != TokKind::RBracket {
                    elems.push(self.parse_bp(0, depth + 1)?);
                    if self.peek()?.kind == TokKind::Comma {
                        let _ = self.advance()?;
                    } else {
                        break;
                    }
                }
                self.expect(TokKind::RBracket, "]")?;
                Expr::ArrayLit(elems)
            }
            TokKind::LBrace => {
                if depth + 1 > MAX_PARSE_DEPTH {
                    return Err(VmError::ParseError {
                        message: format!(
                            "maximum parse nesting depth ({MAX_PARSE_DEPTH}) exceeded"
                        ),
                    });
                }
                let mut pairs = Vec::new();
                while self.peek()?.kind != TokKind::RBrace {
                    let k = self.parse_bp(0, depth + 1)?;
                    self.expect(TokKind::Colon, ":")?;
                    let v = self.parse_bp(0, depth + 1)?;
                    pairs.push((k, v));
                    if self.peek()?.kind == TokKind::Comma {
                        let _ = self.advance()?;
                    } else {
                        break;
                    }
                }
                self.expect(TokKind::RBrace, "}")?;
                Expr::DictLit(pairs)
            }
            TokKind::Await => {
                let inner = self.parse_bp(PREFIX_UNARY_BP, depth + 1)?;
                Expr::Await(Box::new(inner))
            }
            TokKind::Not => {
                let inner = self.parse_bp(PREFIX_NOT_BP, depth + 1)?;
                Expr::Unary {
                    op: UnaryOp::Not,
                    expr: Box::new(inner),
                }
            }
            TokKind::Bang => {
                let inner = self.parse_bp(PREFIX_UNARY_BP, depth + 1)?;
                Expr::Unary {
                    op: UnaryOp::Not,
                    expr: Box::new(inner),
                }
            }
            TokKind::Minus => {
                let next = self.peek()?;
                if next.kind == TokKind::Number
                    && next.start == tok.end
                    && !matches!(
                        self.peek2()?.kind,
                        TokKind::Dot | TokKind::LParen | TokKind::LBracket
                    )
                {
                    let num_tok = self.advance()?;
                    Expr::Literal(parse_number_lexeme(&self.src[tok.start..num_tok.end])?)
                } else {
                    let inner = self.parse_bp(PREFIX_UNARY_BP, depth + 1)?;
                    Expr::Unary {
                        op: UnaryOp::Neg,
                        expr: Box::new(inner),
                    }
                }
            }
            TokKind::Plus => {
                let next = self.peek()?;
                if next.kind == TokKind::Number && next.start == tok.end {
                    let num_tok = self.advance()?;
                    Expr::Literal(parse_number_lexeme(&self.src[tok.start..num_tok.end])?)
                } else {
                    self.parse_bp(PREFIX_UNARY_BP, depth + 1)?
                }
            }
            TokKind::Eof => {
                return Err(VmError::ParseError {
                    message: "unexpected end of expression".into(),
                });
            }
            _ => {
                return Err(VmError::ParseError {
                    message: format!("unexpected token '{}'", &self.src[tok.start..tok.end]),
                });
            }
        };

        loop {
            let next = self.peek()?;

            // Postfix operators bind tightest (`POSTFIX_BP = 70`).
            if POSTFIX_BP >= min_bp {
                match next.kind {
                    TokKind::Dot => {
                        let _ = self.advance()?;
                        let prop_tok = self.advance()?;
                        if !prop_tok.kind.is_ident_like() {
                            return Err(VmError::ParseError {
                                message: format!(
                                    "expected property name after '.', got '{}'",
                                    &self.src[prop_tok.start..prop_tok.end]
                                ),
                            });
                        }
                        lhs = Expr::PropAccess {
                            base: Box::new(lhs),
                            prop: self.src[prop_tok.start..prop_tok.end].to_owned(),
                        };
                        continue;
                    }
                    TokKind::LParen => {
                        if depth + 1 > MAX_PARSE_DEPTH {
                            return Err(VmError::ParseError {
                                message: format!(
                                    "maximum parse nesting depth ({MAX_PARSE_DEPTH}) exceeded"
                                ),
                            });
                        }
                        let _ = self.advance()?;
                        let mut args = Vec::new();
                        while self.peek()?.kind != TokKind::RParen {
                            args.push(self.parse_bp(0, depth + 1)?);
                            if self.peek()?.kind == TokKind::Comma {
                                let _ = self.advance()?;
                            } else {
                                break;
                            }
                        }
                        self.expect(TokKind::RParen, ")")?;
                        lhs = match lhs {
                            Expr::Var(name) if name == "super" => {
                                Expr::SuperCall { method: None, args }
                            }
                            Expr::Var(func_name) => Expr::Call { func_name, args },
                            Expr::PropAccess { base, prop } => {
                                if matches!(base.as_ref(), Expr::Var(s) if s == "super") {
                                    Expr::SuperCall {
                                        method: Some(prop),
                                        args,
                                    }
                                } else {
                                    Expr::MethodCall {
                                        target: base,
                                        method: prop,
                                        args,
                                    }
                                }
                            }
                            _ => {
                                return Err(VmError::ParseError {
                                    message: "invalid call target in expression".into(),
                                });
                            }
                        };
                        continue;
                    }
                    TokKind::LBracket => {
                        if depth + 1 > MAX_PARSE_DEPTH {
                            return Err(VmError::ParseError {
                                message: format!(
                                    "maximum parse nesting depth ({MAX_PARSE_DEPTH}) exceeded"
                                ),
                            });
                        }
                        let _ = self.advance()?;
                        let idx_expr = self.parse_bp(0, depth + 1)?;
                        self.expect(TokKind::RBracket, "]")?;
                        lhs = Expr::Subscript {
                            base: Box::new(lhs),
                            index: Box::new(idx_expr),
                        };
                        continue;
                    }
                    _ => {}
                }
            }

            // Infix binary operators (iterative left-associative loop -> O(1) recursion depth!).
            let Some((op, l_bp, r_bp)) = next.kind.infix_op() else {
                break;
            };
            if l_bp < min_bp {
                break;
            }
            let _ = self.advance()?;
            let rhs = self.parse_bp(r_bp, depth)?;
            lhs = Expr::Binary {
                op,
                left: Box::new(lhs),
                right: Box::new(rhs),
            };
        }

        Ok(lhs)
    }

    fn parse_inline_lambda(&mut self, depth: usize) -> Result<Expr, VmError> {
        if depth > MAX_PARSE_DEPTH {
            return Err(VmError::ParseError {
                message: format!("maximum parse nesting depth ({MAX_PARSE_DEPTH}) exceeded"),
            });
        }
        let lparen = self.advance()?;
        debug_assert_eq!(lparen.kind, TokKind::LParen);
        // Reset lookahead to exact byte position right after `(`.
        self.peeked = None;
        self.peeked_next = None;
        self.pos = lparen.end;

        let params_start = self.pos;
        let len = self.bytes.len();
        let mut paren_depth = 1usize;
        let mut in_quote = false;
        let mut quote_char = b'"';
        while self.pos < len && paren_depth > 0 {
            let b = self.bytes[self.pos];
            if in_quote {
                if b == b'\\' && self.pos + 1 < len {
                    self.pos += 2;
                    continue;
                }
                if b == quote_char {
                    in_quote = false;
                }
            } else {
                match b {
                    b'"' | b'\'' => {
                        in_quote = true;
                        quote_char = b;
                    }
                    b'(' => paren_depth += 1,
                    b')' => {
                        paren_depth -= 1;
                        if paren_depth == 0 {
                            break;
                        }
                    }
                    _ => {}
                }
            }
            self.pos += 1;
        }
        if paren_depth != 0 {
            return Err(VmError::ParseError {
                message: "unclosed parameter list in inline lambda".into(),
            });
        }
        let params_part = &self.src[params_start..self.pos];
        self.pos += 1; // skip `)`

        while self.pos < len && self.bytes[self.pos].is_ascii_whitespace() {
            self.pos += 1;
        }
        if self.bytes.get(self.pos) != Some(&b':') {
            return Err(VmError::ParseError {
                message: "expected ':' after inline lambda parameters".into(),
            });
        }
        self.pos += 1; // skip `:`

        // Scan body up to enclosing `,`, `)`, `]`, or `}` at relative depth 0.
        let body_start = self.pos;
        let mut bdepth = 0usize;
        in_quote = false;
        while self.pos < len {
            let b = self.bytes[self.pos];
            if in_quote {
                if b == b'\\' && self.pos + 1 < len {
                    self.pos += 2;
                    continue;
                }
                if b == quote_char {
                    in_quote = false;
                }
            } else {
                match b {
                    b'"' | b'\'' => {
                        in_quote = true;
                        quote_char = b;
                    }
                    b'(' | b'[' | b'{' => bdepth += 1,
                    b')' | b']' | b'}' => {
                        if bdepth == 0 {
                            break;
                        }
                        bdepth -= 1;
                    }
                    b',' if bdepth == 0 => break,
                    _ => {}
                }
            }
            self.pos += 1;
        }
        let body_part = self.src[body_start..self.pos].trim();
        let params = parse_lambda_params_depth(params_part, depth);
        let body_stmts = parse_statements_depth(&[body_part], depth)?;
        Ok(Expr::Lambda {
            parameters: params,
            body: body_stmts,
        })
    }
}

/// Parses a GDScript expression string into AST using a single-pass `O(N)`
/// depth-capped Pratt parser.
pub fn parse_expression(expr_str: &str) -> Result<Expr, VmError> {
    parse_expression_depth(expr_str, 0)
}

fn parse_expression_depth(expr_str: &str, depth: usize) -> Result<Expr, VmError> {
    let trimmed = expr_str.trim();
    if trimmed.is_empty() {
        return Err(VmError::ParseError {
            message: "empty expression".into(),
        });
    }
    let mut parser = PrattParser::new(trimmed);
    let expr = parser.parse_bp(0, depth)?;
    let trailing = parser.peek()?;
    if trailing.kind != TokKind::Eof {
        return Err(VmError::ParseError {
            message: format!(
                "unexpected trailing token '{}'",
                &trimmed[trailing.start..trailing.end]
            ),
        });
    }
    Ok(expr)
}

fn parse_lambda_params_depth(p_str: &str, depth: usize) -> Vec<(String, Option<IrValue>)> {
    let mut params = Vec::new();
    for p in split_comma_args(p_str) {
        let clean = p.trim();
        if clean.is_empty() {
            continue;
        }
        if let Some(eq) = clean.find('=') {
            let name_part = clean[..eq].trim();
            let def_part = clean[eq + 1..].trim();
            let clean_name = name_part.split(':').next().unwrap_or(name_part).trim();
            let def_val = if let Ok(Expr::Literal(lit)) = parse_expression_depth(def_part, depth) {
                Some(lit)
            } else {
                None
            };
            params.push((clean_name.to_string(), def_val));
        } else {
            let clean_name = clean.split(':').next().unwrap_or(clean).trim();
            params.push((clean_name.to_string(), None));
        }
    }
    params
}

fn find_top_level_operator(s: &str, op: &str) -> Option<usize> {
    let bytes = s.as_bytes();
    let op_bytes = op.as_bytes();
    let mut found = None;
    scan_unquoted_depth(s, |i, _, depth| {
        if depth == 0
            && i + op_bytes.len() <= bytes.len()
            && &bytes[i..i + op_bytes.len()] == op_bytes
        {
            found = Some(i);
            false
        } else {
            true
        }
    });
    found
}

fn split_comma_args(s: &str) -> Vec<&str> {
    let mut out = Vec::new();
    let mut start = 0;
    scan_unquoted_depth(s, |idx, b, depth| {
        if depth == 0 && b == b',' {
            out.push(&s[start..idx]);
            start = idx + 1;
        }
        true
    });
    if start <= s.len() {
        out.push(&s[start..]);
    }
    out
}

// =========================================================================
// Slot-indexed register bytecode compiler & executor (zero-alloc hot path)
// =========================================================================

const NO_SLOT: u16 = u16::MAX;

/// Inline bitset tracking which referenced member slots came from `node.properties`.
enum InlineNodeFlags {
    Inline(u64),
    Heap(Vec<bool>),
}

impl InlineNodeFlags {
    #[inline]
    fn new(len: usize) -> Self {
        if len <= 64 {
            Self::Inline(0)
        } else {
            Self::Heap(vec![false; len])
        }
    }

    #[inline]
    fn set(&mut self, idx: usize) {
        match self {
            Self::Inline(bits) => *bits |= 1u64 << idx,
            Self::Heap(v) => v[idx] = true,
        }
    }

    #[inline]
    fn get(&self, idx: usize) -> bool {
        match self {
            Self::Inline(bits) => (*bits & (1u64 << idx)) != 0,
            Self::Heap(v) => v[idx],
        }
    }
}

/// Compact `Copy` runtime value covering scalars and fixed-size vectors with zero `Drop`.
#[derive(Clone, Copy, PartialEq, Debug)]
enum SlotVal {
    Nil,
    Bool(bool),
    I64(i64),
    F64(f64),
    Vec2([f32; 2]),
    Vec3([f32; 3]),
    Color([f32; 4]),
}

impl SlotVal {
    #[inline]
    fn from_ir(val: &IrValue) -> Option<Self> {
        match val {
            IrValue::Nil => Some(Self::Nil),
            IrValue::Bool(b) => Some(Self::Bool(*b)),
            IrValue::I64(i) => Some(Self::I64(*i)),
            IrValue::F64(f) => Some(Self::F64(*f)),
            IrValue::Vec2(v) => Some(Self::Vec2(*v)),
            IrValue::Vec3(v) => Some(Self::Vec3(*v)),
            IrValue::Color(c) => Some(Self::Color(*c)),
            _ => None,
        }
    }

    #[inline]
    fn into_ir(self) -> IrValue {
        match self {
            Self::Nil => IrValue::Nil,
            Self::Bool(b) => IrValue::Bool(b),
            Self::I64(i) => IrValue::I64(i),
            Self::F64(f) => IrValue::F64(f),
            Self::Vec2(v) => IrValue::Vec2(v),
            Self::Vec3(v) => IrValue::Vec3(v),
            Self::Color(c) => IrValue::Color(c),
        }
    }

    #[inline]
    fn is_truthy(self) -> bool {
        match self {
            Self::Nil => false,
            Self::Bool(b) => b,
            Self::I64(i) => i != 0,
            Self::F64(f) => f != 0.0,
            Self::Vec2(_) | Self::Vec3(_) | Self::Color(_) => true,
        }
    }

    #[inline]
    fn to_f64(self) -> Result<f64, VmError> {
        match self {
            Self::F64(f) => Ok(f),
            Self::I64(i) => Ok(i as f64),
            other => Err(VmError::TypeError {
                message: format!("expected number, got {:?}", other.into_ir()),
            }),
        }
    }

    #[inline]
    fn to_i64(self) -> Result<i64, VmError> {
        match self {
            Self::I64(i) => Ok(i),
            Self::F64(f) => Ok(f as i64),
            other => Err(VmError::TypeError {
                message: format!("expected integer, got {:?}", other.into_ir()),
            }),
        }
    }

    #[inline]
    fn to_f32_lossy(self) -> f32 {
        match self {
            Self::F64(f) => f as f32,
            Self::I64(i) => i as f32,
            _ => 0.0,
        }
    }

    #[inline]
    fn to_f64_arg(self) -> f64 {
        match self {
            Self::F64(f) => f,
            Self::I64(i) => i as f64,
            _ => 0.0,
        }
    }

    #[inline]
    fn to_i64_arg(self) -> i64 {
        match self {
            Self::I64(i) => i,
            Self::F64(f) => f as i64,
            _ => 0,
        }
    }

    #[inline]
    fn infer_type(self) -> SlotType {
        match self {
            Self::Nil => SlotType::Any,
            Self::Bool(_) => SlotType::Bool,
            Self::I64(_) => SlotType::Int,
            Self::F64(_) => SlotType::Float,
            Self::Vec2(_) => SlotType::Vec2,
            Self::Vec3(_) => SlotType::Vec3,
            Self::Color(_) => SlotType::Color,
        }
    }

    #[inline]
    fn coerce(self, ty: SlotType) -> Result<Self, VmError> {
        match ty {
            SlotType::Any => Ok(self),
            SlotType::Void => Ok(Self::Nil),
            SlotType::Int => match self {
                Self::I64(i) => Ok(Self::I64(i)),
                Self::F64(f) => Ok(Self::I64(f as i64)),
                Self::Bool(b) => Ok(Self::I64(i64::from(b))),
                other => Err(VmError::TypeError {
                    message: format!("expected int, got {:?}", other.into_ir()),
                }),
            },
            SlotType::Float => match self {
                Self::F64(f) => Ok(Self::F64(f)),
                Self::I64(i) => Ok(Self::F64(i as f64)),
                Self::Bool(b) => Ok(Self::F64(if b { 1.0 } else { 0.0 })),
                other => Err(VmError::TypeError {
                    message: format!("expected float, got {:?}", other.into_ir()),
                }),
            },
            SlotType::Bool => Ok(Self::Bool(self.is_truthy())),
            SlotType::Vec2 => match self {
                Self::Vec2(v) => Ok(Self::Vec2(v)),
                other => Err(VmError::TypeError {
                    message: format!("expected Vector2, got {:?}", other.into_ir()),
                }),
            },
            SlotType::Vec3 => match self {
                Self::Vec3(v) => Ok(Self::Vec3(v)),
                other => Err(VmError::TypeError {
                    message: format!("expected Vector3, got {:?}", other.into_ir()),
                }),
            },
            SlotType::Color => match self {
                Self::Color(c) => Ok(Self::Color(c)),
                other => Err(VmError::TypeError {
                    message: format!("expected Color, got {:?}", other.into_ir()),
                }),
            },
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum SlotType {
    Any,
    Void,
    Int,
    Float,
    Bool,
    Vec2,
    Vec3,
    Color,
}

impl SlotType {
    fn from_gd(ty: &GdType) -> Option<Self> {
        match ty {
            GdType::Any => Some(Self::Any),
            GdType::Void => Some(Self::Void),
            GdType::Int => Some(Self::Int),
            GdType::Float => Some(Self::Float),
            GdType::Bool => Some(Self::Bool),
            GdType::Vector2 => Some(Self::Vec2),
            GdType::Vector3 => Some(Self::Vec3),
            GdType::Color => Some(Self::Color),
            _ => None,
        }
    }
}

#[derive(Clone, Copy, Debug)]
enum CompProp {
    X,
    Y,
    Z,
    R,
    G,
    B,
    A,
}

impl CompProp {
    fn parse(s: &str) -> Option<Self> {
        match s {
            "x" => Some(Self::X),
            "y" => Some(Self::Y),
            "z" => Some(Self::Z),
            "r" => Some(Self::R),
            "g" => Some(Self::G),
            "b" => Some(Self::B),
            "a" => Some(Self::A),
            _ => None,
        }
    }

    fn as_str(self) -> &'static str {
        match self {
            Self::X => "x",
            Self::Y => "y",
            Self::Z => "z",
            Self::R => "r",
            Self::G => "g",
            Self::B => "b",
            Self::A => "a",
        }
    }
}

#[derive(Clone, Copy, Debug)]
enum FastBinOp {
    Add,
    Sub,
    Mul,
    Div,
    Mod,
    Eq,
    Ne,
    Lt,
    Le,
    Gt,
    Ge,
    And,
    Or,
}

impl FastBinOp {
    fn from_bin(op: &BinOp) -> Self {
        match op {
            BinOp::Add => Self::Add,
            BinOp::Sub => Self::Sub,
            BinOp::Mul => Self::Mul,
            BinOp::Div => Self::Div,
            BinOp::Mod => Self::Mod,
            BinOp::Eq => Self::Eq,
            BinOp::Ne => Self::Ne,
            BinOp::Lt => Self::Lt,
            BinOp::Le => Self::Le,
            BinOp::Gt => Self::Gt,
            BinOp::Ge => Self::Ge,
            BinOp::And => Self::And,
            BinOp::Or => Self::Or,
        }
    }
}

#[derive(Clone, Copy, Debug)]
enum FastAssignOp {
    Add,
    Sub,
    Mul,
    Div,
}

impl FastAssignOp {
    fn from_assign(op: &AssignOp) -> Option<Self> {
        match op {
            AssignOp::Assign => None,
            AssignOp::AddAssign => Some(Self::Add),
            AssignOp::SubAssign => Some(Self::Sub),
            AssignOp::MulAssign => Some(Self::Mul),
            AssignOp::DivAssign => Some(Self::Div),
        }
    }

    #[inline]
    fn to_bin(self) -> FastBinOp {
        match self {
            Self::Add => FastBinOp::Add,
            Self::Sub => FastBinOp::Sub,
            Self::Mul => FastBinOp::Mul,
            Self::Div => FastBinOp::Div,
        }
    }
}

#[derive(Clone, Copy, Debug)]
enum Math1Op {
    Sin,
    Cos,
    Tan,
    Asin,
    Acos,
    Atan,
    Sinh,
    Cosh,
    Tanh,
    Sqrt,
    Exp,
    Log,
    Abs,
    Sign,
    Floor,
    Ceil,
    Round,
    AbsI,
    SignI,
}

#[derive(Clone, Copy, Debug)]
enum Math2Op {
    Atan2,
    Pow,
    Min,
    Max,
    MinI,
    MaxI,
}

#[derive(Clone, Copy, Debug)]
enum Math3Op {
    Clamp,
    Lerp,
    ClampI,
}

#[derive(Clone, Copy, Debug)]
enum SlotOp {
    Tick,
    Move {
        dst: u16,
        src: u16,
    },
    StoreTyped {
        dst: u16,
        src: u16,
        ty: SlotType,
    },
    StoreInfer {
        dst: u16,
        src: u16,
        ty_idx: u16,
    },
    StoreInferred {
        dst: u16,
        src: u16,
        ty_idx: u16,
    },
    Add {
        dst: u16,
        a: u16,
        b: u16,
    },
    Sub {
        dst: u16,
        a: u16,
        b: u16,
    },
    Mul {
        dst: u16,
        a: u16,
        b: u16,
    },
    Lt {
        dst: u16,
        a: u16,
        b: u16,
    },
    Le {
        dst: u16,
        a: u16,
        b: u16,
    },
    Gt {
        dst: u16,
        a: u16,
        b: u16,
    },
    Ge {
        dst: u16,
        a: u16,
        b: u16,
    },
    Bin {
        op: FastBinOp,
        dst: u16,
        a: u16,
        b: u16,
    },
    Neg {
        dst: u16,
        src: u16,
    },
    Not {
        dst: u16,
        src: u16,
    },
    GetProp {
        dst: u16,
        base: u16,
        prop: CompProp,
    },
    SetProp {
        base: u16,
        src: u16,
        prop: CompProp,
    },
    SetPropOp {
        base: u16,
        rhs: u16,
        prop: CompProp,
        op: FastAssignOp,
    },
    Math1 {
        func: Math1Op,
        dst: u16,
        a: u16,
    },
    Math2 {
        func: Math2Op,
        dst: u16,
        a: u16,
        b: u16,
    },
    Math3 {
        func: Math3Op,
        dst: u16,
        a: u16,
        b: u16,
        c: u16,
    },
    MakeVec2 {
        dst: u16,
        x: u16,
        y: u16,
    },
    MakeVec3 {
        dst: u16,
        x: u16,
        y: u16,
        z: u16,
    },
    MakeColor {
        dst: u16,
        r: u16,
        g: u16,
        b: u16,
        a: u16,
    },
    Jump {
        target: u32,
    },
    JumpIfFalse {
        cond: u16,
        target: u32,
    },
    ForInit {
        var_slot: u16,
        cur_slot: u16,
        end_slot: u16,
        start_reg: u16,
        end_reg: u16,
        exit_target: u32,
    },
    ForStep {
        var_slot: u16,
        cur_slot: u16,
        end_slot: u16,
        loop_target: u32,
    },
    Return {
        src: u16,
    },
}

#[derive(Clone, Debug)]
struct MemberBinding {
    name: String,
    slot: u16,
    written: bool,
    expected_type: Option<GdType>,
}

#[derive(Clone, Debug)]
struct ConstBinding {
    name: String,
    slot: u16,
    expected_disc: std::mem::Discriminant<IrValue>,
}

#[derive(Clone, Debug)]
struct CompiledSlotFunc {
    ops: Vec<SlotOp>,
    literals: Vec<SlotVal>,
    literal_base: usize,
    total_slots: usize,
    inferred_count: usize,
    param_slots: Vec<u16>,
    members: Vec<MemberBinding>,
    consts: Vec<ConstBinding>,
    const_count: usize,
    func_is_static: bool,
}

struct LocalBinding {
    slot: u16,
    /// Enforced type annotation from `var x: T` (`None` for untyped and `for` loop vars).
    ty: Option<SlotType>,
    /// Provably guaranteed runtime value type (includes un-reassigned `for` loop vars).
    known_ty: Option<SlotType>,
    inferred_idx: Option<u16>,
}

struct SlotCompiler<'a> {
    constants: &'a BTreeMap<String, IrValue>,
    var_types: &'a BTreeMap<String, GdType>,
    member_vars: &'a BTreeMap<String, IrValue>,
    class_name: Option<&'a str>,
    base_classes: &'a BTreeMap<String, Box<GdVm>>,
    signals: &'a [crate::GdSignalDef],
    is_static: bool,
    next_slot: u16,
    inferred_count: u16,
    locals: BTreeMap<String, LocalBinding>,
    prescanned_locals: BTreeMap<String, u16>,
    assigned_vars: std::collections::BTreeSet<String>,
    member_map: BTreeMap<String, usize>,
    members: Vec<MemberBinding>,
    const_map: BTreeMap<String, u16>,
    consts: Vec<ConstBinding>,
    literals: Vec<SlotVal>,
    literal_slots: Vec<u16>,
    for_iter_slots: Vec<(u16, u16)>,
    for_iter_cursor: usize,
    prescan_done: bool,
    ops: Vec<SlotOp>,
    branch_depth: usize,
}

impl<'a> SlotCompiler<'a> {
    fn alloc_slot(&mut self) -> Option<u16> {
        debug_assert!(
            !self.prescan_done,
            "permanent slot allocated after prescan; would overlap temp registers"
        );
        let s = self.next_slot;
        if s >= NO_SLOT - 1 {
            return None;
        }
        self.next_slot += 1;
        Some(s)
    }

    fn alloc_inferred(&mut self) -> Option<u16> {
        let idx = self.inferred_count;
        if idx >= NO_SLOT - 1 {
            return None;
        }
        self.inferred_count += 1;
        Some(idx)
    }

    fn intern_literal(&mut self, val: SlotVal) -> Option<u16> {
        if let Some((pos, _)) = self.literals.iter().enumerate().find(|(_, v)| {
            std::mem::discriminant(*v) == std::mem::discriminant(&val)
                && match (**v, val) {
                    (SlotVal::Nil, SlotVal::Nil) => true,
                    (SlotVal::Bool(a), SlotVal::Bool(b)) => a == b,
                    (SlotVal::I64(a), SlotVal::I64(b)) => a == b,
                    (SlotVal::F64(a), SlotVal::F64(b)) => a.to_bits() == b.to_bits(),
                    (SlotVal::Vec2(a), SlotVal::Vec2(b)) => {
                        a[0].to_bits() == b[0].to_bits() && a[1].to_bits() == b[1].to_bits()
                    }
                    (SlotVal::Vec3(a), SlotVal::Vec3(b)) => {
                        a[0].to_bits() == b[0].to_bits()
                            && a[1].to_bits() == b[1].to_bits()
                            && a[2].to_bits() == b[2].to_bits()
                    }
                    (SlotVal::Color(a), SlotVal::Color(b)) => {
                        a[0].to_bits() == b[0].to_bits()
                            && a[1].to_bits() == b[1].to_bits()
                            && a[2].to_bits() == b[2].to_bits()
                            && a[3].to_bits() == b[3].to_bits()
                    }
                    _ => false,
                }
        }) {
            return Some(self.literal_slots[pos]);
        }
        let slot = self.alloc_slot()?;
        self.literals.push(val);
        self.literal_slots.push(slot);
        Some(slot)
    }

    fn intern_member(&mut self, name: &str, written: bool) -> Option<(u16, Option<SlotType>)> {
        let expected_gd = self.var_types.get(name);
        let expected_slot = match expected_gd {
            Some(t) => Some(SlotType::from_gd(t)?),
            None => None,
        };
        if let Some(&idx) = self.member_map.get(name) {
            if written {
                self.members[idx].written = true;
            }
            return Some((self.members[idx].slot, expected_slot));
        }
        let slot = self.alloc_slot()?;
        let idx = self.members.len();
        self.member_map.insert(name.to_owned(), idx);
        self.members.push(MemberBinding {
            name: name.to_owned(),
            slot,
            written,
            expected_type: expected_gd.cloned(),
        });
        Some((slot, expected_slot))
    }

    fn intern_const(&mut self, name: &str) -> Option<u16> {
        if let Some(&slot) = self.const_map.get(name) {
            return Some(slot);
        }
        let val = self.constants.get(name)?;
        SlotVal::from_ir(val)?;
        let slot = self.alloc_slot()?;
        self.const_map.insert(name.to_owned(), slot);
        self.consts.push(ConstBinding {
            name: name.to_owned(),
            slot,
            expected_disc: std::mem::discriminant(val),
        });
        Some(slot)
    }

    fn emit_bin(&mut self, op: FastBinOp, dst: u16, a: u16, b: u16) {
        let inst = match op {
            FastBinOp::Add => SlotOp::Add { dst, a, b },
            FastBinOp::Sub => SlotOp::Sub { dst, a, b },
            FastBinOp::Mul => SlotOp::Mul { dst, a, b },
            FastBinOp::Lt => SlotOp::Lt { dst, a, b },
            FastBinOp::Le => SlotOp::Le { dst, a, b },
            FastBinOp::Gt => SlotOp::Gt { dst, a, b },
            FastBinOp::Ge => SlotOp::Ge { dst, a, b },
            other => SlotOp::Bin {
                op: other,
                dst,
                a,
                b,
            },
        };
        self.emit(inst);
    }

    fn known_expr_type(&self, expr: &Expr) -> Option<SlotType> {
        match expr {
            Expr::Literal(val) => match val {
                IrValue::I64(_) => Some(SlotType::Int),
                IrValue::F64(_) => Some(SlotType::Float),
                IrValue::Bool(_) => Some(SlotType::Bool),
                IrValue::Vec2(_) => Some(SlotType::Vec2),
                IrValue::Vec3(_) => Some(SlotType::Vec3),
                IrValue::Color(_) => Some(SlotType::Color),
                _ => None,
            },
            Expr::Var(name) => {
                if let Some(local) = self.locals.get(name) {
                    return local.known_ty.or(local.ty);
                }
                if let Some(val) = self.constants.get(name) {
                    return match val {
                        IrValue::I64(_) => Some(SlotType::Int),
                        IrValue::F64(_) => Some(SlotType::Float),
                        IrValue::Bool(_) => Some(SlotType::Bool),
                        _ => None,
                    };
                }
                None
            }
            Expr::PropAccess { .. } => Some(SlotType::Float),
            Expr::Unary { op, expr } => match op {
                UnaryOp::Not => Some(SlotType::Bool),
                UnaryOp::Neg => match self.known_expr_type(expr) {
                    Some(SlotType::Int) => Some(SlotType::Int),
                    Some(SlotType::Float) => Some(SlotType::Float),
                    _ => None,
                },
            },
            Expr::Binary { op, left, right } => match op {
                BinOp::Eq
                | BinOp::Ne
                | BinOp::Lt
                | BinOp::Le
                | BinOp::Gt
                | BinOp::Ge
                | BinOp::And
                | BinOp::Or => Some(SlotType::Bool),
                BinOp::Add | BinOp::Sub | BinOp::Mul => {
                    match (self.known_expr_type(left), self.known_expr_type(right)) {
                        (Some(SlotType::Int), Some(SlotType::Int)) => Some(SlotType::Int),
                        (Some(SlotType::Float), Some(SlotType::Float))
                        | (Some(SlotType::Int), Some(SlotType::Float))
                        | (Some(SlotType::Float), Some(SlotType::Int)) => Some(SlotType::Float),
                        _ => None,
                    }
                }
                BinOp::Div | BinOp::Mod => None,
            },
            Expr::Call { func_name, .. } => match func_name.as_str() {
                "sin" | "cos" | "tan" | "asin" | "acos" | "atan" | "sinh" | "cosh" | "tanh"
                | "sqrt" | "exp" | "log" | "abs" | "absf" | "sign" | "signf" | "floor"
                | "floorf" | "ceil" | "ceilf" | "round" | "roundf" | "atan2" | "pow" | "min"
                | "minf" | "max" | "maxf" | "clamp" | "clampf" | "lerp" | "lerpf" => {
                    Some(SlotType::Float)
                }
                "absi" | "signi" | "mini" | "maxi" | "clampi" => Some(SlotType::Int),
                "Vector2" => Some(SlotType::Vec2),
                "Vector3" => Some(SlotType::Vec3),
                "Color" => Some(SlotType::Color),
                _ => None,
            },
            _ => None,
        }
    }

    fn emit(&mut self, op: SlotOp) -> u32 {
        let idx = self.ops.len() as u32;
        self.ops.push(op);
        idx
    }

    fn patch_jump(&mut self, op_idx: u32, target: u32) {
        match &mut self.ops[op_idx as usize] {
            SlotOp::Jump { target: t }
            | SlotOp::JumpIfFalse { target: t, .. }
            | SlotOp::ForInit {
                exit_target: t, ..
            } => *t = target,
            _ => unreachable!("attempted to patch non-jump op"),
        }
    }

    fn compile_block(&mut self, block: &[Stmt], temp_base: u16) -> Option<()> {
        for stmt in block {
            self.emit(SlotOp::Tick);
            match stmt {
                Stmt::Pass => {}
                Stmt::VarDecl {
                    name,
                    type_hint,
                    inferred,
                    init,
                } => {
                    if let Some(Expr::Await(_)) = init {
                        return None;
                    }
                    // Avoid branch-conditional shadowing ambiguity with outer members/constants.
                    if self.branch_depth > 0
                        && !self.locals.contains_key(name)
                        && (self.constants.contains_key(name)
                            || self.var_types.contains_key(name)
                            || self.member_vars.contains_key(name)
                            || self.member_map.contains_key(name))
                    {
                        return None;
                    }
                    let mut next_temp = temp_base;
                    let (slot, prev_ty, prev_inf) = if let Some(existing) = self.locals.get(name) {
                        (existing.slot, existing.ty, existing.inferred_idx)
                    } else {
                        (*self.prescanned_locals.get(name)?, None, None)
                    };
                    let mut new_ty = prev_ty;
                    let mut new_inf = prev_inf;
                    if let Some(t) = type_hint {
                        let st = SlotType::from_gd(t)?;
                        new_ty = Some(st);
                        let known = init.as_ref().and_then(|e| self.known_expr_type(e));
                        if known == Some(st)
                            && let Some(expr) = init
                        {
                            let src = self.compile_expr_into(expr, Some(slot), &mut next_temp)?;
                            if src != slot {
                                self.emit(SlotOp::Move { dst: slot, src });
                            }
                        } else {
                            let src = match init {
                                Some(expr) => self.compile_expr(expr, &mut next_temp)?,
                                None => self.intern_literal(SlotVal::Nil)?,
                            };
                            self.emit(SlotOp::StoreTyped {
                                dst: slot,
                                src,
                                ty: st,
                            });
                        }
                    } else if *inferred {
                        let src = match init {
                            Some(expr) => self.compile_expr(expr, &mut next_temp)?,
                            None => self.intern_literal(SlotVal::Nil)?,
                        };
                        let ty_idx = match prev_inf {
                            Some(i) => i,
                            None => self.alloc_inferred()?,
                        };
                        new_inf = Some(ty_idx);
                        self.emit(SlotOp::StoreInfer {
                            dst: slot,
                            src,
                            ty_idx,
                        });
                    } else if let Some(ty) = prev_ty {
                        let known = init.as_ref().and_then(|e| self.known_expr_type(e));
                        if known == Some(ty)
                            && let Some(expr) = init
                        {
                            let src = self.compile_expr_into(expr, Some(slot), &mut next_temp)?;
                            if src != slot {
                                self.emit(SlotOp::Move { dst: slot, src });
                            }
                        } else {
                            let src = match init {
                                Some(expr) => self.compile_expr(expr, &mut next_temp)?,
                                None => self.intern_literal(SlotVal::Nil)?,
                            };
                            self.emit(SlotOp::StoreTyped { dst: slot, src, ty });
                        }
                    } else if let Some(ty_idx) = prev_inf {
                        let src = match init {
                            Some(expr) => self.compile_expr(expr, &mut next_temp)?,
                            None => self.intern_literal(SlotVal::Nil)?,
                        };
                        self.emit(SlotOp::StoreInferred {
                            dst: slot,
                            src,
                            ty_idx,
                        });
                    } else if let Some(mem_ty) = self.var_types.get(name) {
                        let st = SlotType::from_gd(mem_ty)?;
                        let src = match init {
                            Some(expr) => self.compile_expr(expr, &mut next_temp)?,
                            None => self.intern_literal(SlotVal::Nil)?,
                        };
                        self.emit(SlotOp::StoreTyped {
                            dst: slot,
                            src,
                            ty: st,
                        });
                    } else {
                        let src = match init {
                            Some(expr) => self.compile_expr_into(expr, Some(slot), &mut next_temp)?,
                            None => self.intern_literal(SlotVal::Nil)?,
                        };
                        if slot != src {
                            self.emit(SlotOp::Move { dst: slot, src });
                        }
                    }
                    self.locals.insert(
                        name.clone(),
                        LocalBinding {
                            slot,
                            ty: new_ty,
                            known_ty: new_ty,
                            inferred_idx: new_inf,
                        },
                    );
                }
                Stmt::Assign { target, op, expr } => {
                    if let Expr::Await(_) = expr {
                        return None;
                    }
                    let mut next_temp = temp_base;
                    match target {
                        AssignTarget::Variable(var_name) => {
                            let assign_op = FastAssignOp::from_assign(op);
                            if let Some(local) = self.locals.get(var_name) {
                                let dst = local.slot;
                                let ty = local.ty;
                                let inf_idx = local.inferred_idx;
                                match assign_op {
                                    None => {
                                        let known = self.known_expr_type(expr);
                                        if let Some(t) = ty {
                                            if known == Some(t) {
                                                let r = self.compile_expr_into(
                                                    expr,
                                                    Some(dst),
                                                    &mut next_temp,
                                                )?;
                                                if r != dst {
                                                    self.emit(SlotOp::Move { dst, src: r });
                                                }
                                            } else {
                                                let rhs = self.compile_expr(expr, &mut next_temp)?;
                                                self.emit(SlotOp::StoreTyped {
                                                    dst,
                                                    src: rhs,
                                                    ty: t,
                                                });
                                            }
                                        } else if let Some(idx) = inf_idx {
                                            let rhs = self.compile_expr(expr, &mut next_temp)?;
                                            self.emit(SlotOp::StoreInferred {
                                                dst,
                                                src: rhs,
                                                ty_idx: idx,
                                            });
                                        } else {
                                            let r = self.compile_expr_into(
                                                expr,
                                                Some(dst),
                                                &mut next_temp,
                                            )?;
                                            if r != dst {
                                                self.emit(SlotOp::Move { dst, src: r });
                                            }
                                        }
                                    }
                                    Some(aop) => {
                                        let rhs_known = self.known_expr_type(expr);
                                        let rhs = self.compile_expr(expr, &mut next_temp)?;
                                        let proven_match = match (ty, rhs_known) {
                                            (Some(SlotType::Int), Some(SlotType::Int)) => {
                                                !matches!(aop, FastAssignOp::Div)
                                            }
                                            (
                                                Some(SlotType::Float),
                                                Some(SlotType::Float | SlotType::Int),
                                            ) => !matches!(aop, FastAssignOp::Div),
                                            _ => false,
                                        };
                                        if proven_match || (ty.is_none() && inf_idx.is_none()) {
                                            self.emit_bin(aop.to_bin(), dst, dst, rhs);
                                        } else {
                                            let tmp = self.alloc_temp(&mut next_temp)?;
                                            self.emit_bin(aop.to_bin(), tmp, dst, rhs);
                                            if let Some(t) = ty {
                                                self.emit(SlotOp::StoreTyped {
                                                    dst,
                                                    src: tmp,
                                                    ty: t,
                                                });
                                            } else if let Some(idx) = inf_idx {
                                                self.emit(SlotOp::StoreInferred {
                                                    dst,
                                                    src: tmp,
                                                    ty_idx: idx,
                                                });
                                            }
                                        }
                                    }
                                }
                            } else {
                                if self.constants.contains_key(var_name) || self.is_static {
                                    return None;
                                }
                                let (dst, mem_ty) = self.intern_member(var_name, true)?;
                                let rhs = self.compile_expr(expr, &mut next_temp)?;
                                let val_reg = match assign_op {
                                    None => rhs,
                                    Some(aop) => {
                                        let tmp = self.alloc_temp(&mut next_temp)?;
                                        self.emit_bin(aop.to_bin(), tmp, dst, rhs);
                                        tmp
                                    }
                                };
                                if let Some(t) = mem_ty {
                                    self.emit(SlotOp::StoreTyped {
                                        dst,
                                        src: val_reg,
                                        ty: t,
                                    });
                                } else if dst != val_reg {
                                    self.emit(SlotOp::Move { dst, src: val_reg });
                                }
                            }
                        }
                        AssignTarget::Property { base, prop } => {
                            let comp = CompProp::parse(prop)?;
                            let rhs = self.compile_expr(expr, &mut next_temp)?;
                            let base_slot = if let Some(local) = self.locals.get(base) {
                                local.slot
                            } else {
                                if self.constants.contains_key(base) || self.is_static {
                                    return None;
                                }
                                self.intern_member(base, true)?.0
                            };
                            match FastAssignOp::from_assign(op) {
                                None => {
                                    self.emit(SlotOp::SetProp {
                                        base: base_slot,
                                        src: rhs,
                                        prop: comp,
                                    });
                                }
                                Some(aop) => {
                                    self.emit(SlotOp::SetPropOp {
                                        base: base_slot,
                                        rhs,
                                        prop: comp,
                                        op: aop,
                                    });
                                }
                            }
                        }
                        AssignTarget::Subscript { .. } => return None,
                    }
                }
                Stmt::If {
                    condition,
                    body,
                    elifs,
                    else_body,
                } => {
                    let mut next_temp = temp_base;
                    let cond = self.compile_expr(condition, &mut next_temp)?;
                    let jf = self.emit(SlotOp::JumpIfFalse { cond, target: 0 });
                    self.branch_depth += 1;
                    self.compile_block(body, temp_base)?;
                    self.branch_depth -= 1;
                    let mut end_jumps = Vec::new();
                    if !elifs.is_empty() || else_body.is_some() {
                        end_jumps.push(self.emit(SlotOp::Jump { target: 0 }));
                    }
                    let mut next_target = self.ops.len() as u32;
                    self.patch_jump(jf, next_target);

                    for (elif_cond, elif_body) in elifs {
                        let mut nt = temp_base;
                        let ec = self.compile_expr(elif_cond, &mut nt)?;
                        let ejf = self.emit(SlotOp::JumpIfFalse {
                            cond: ec,
                            target: 0,
                        });
                        self.branch_depth += 1;
                        self.compile_block(elif_body, temp_base)?;
                        self.branch_depth -= 1;
                        end_jumps.push(self.emit(SlotOp::Jump { target: 0 }));
                        next_target = self.ops.len() as u32;
                        self.patch_jump(ejf, next_target);
                    }
                    if let Some(eb) = else_body {
                        self.branch_depth += 1;
                        self.compile_block(eb, temp_base)?;
                        self.branch_depth -= 1;
                    }
                    let end_pc = self.ops.len() as u32;
                    for j in end_jumps {
                        self.patch_jump(j, end_pc);
                    }
                }
                Stmt::While { condition, body } => {
                    let cond_pc = self.ops.len() as u32;
                    let mut next_temp = temp_base;
                    let cond = self.compile_expr(condition, &mut next_temp)?;
                    let jf = self.emit(SlotOp::JumpIfFalse { cond, target: 0 });
                    self.emit(SlotOp::Tick);
                    self.branch_depth += 1;
                    self.compile_block(body, temp_base)?;
                    self.branch_depth -= 1;
                    self.emit(SlotOp::Jump { target: cond_pc });
                    let exit_pc = self.ops.len() as u32;
                    self.patch_jump(jf, exit_pc);
                }
                Stmt::For {
                    var_name,
                    range_start,
                    range_end,
                    body,
                } => {
                    if self.branch_depth > 0
                        && !self.locals.contains_key(var_name)
                        && (self.constants.contains_key(var_name)
                            || self.var_types.contains_key(var_name)
                            || self.member_map.contains_key(var_name))
                    {
                        return None;
                    }
                    let mut next_temp = temp_base;
                    let start_reg = self.compile_expr(range_start, &mut next_temp)?;
                    let end_reg = self.compile_expr(range_end, &mut next_temp)?;
                    let var_slot = if let Some(existing) = self.locals.get(var_name) {
                        if existing
                            .ty
                            .is_some_and(|t| t != SlotType::Int && t != SlotType::Any)
                            || existing.inferred_idx.is_some()
                        {
                            return None;
                        }
                        existing.slot
                    } else {
                        let s = *self.prescanned_locals.get(var_name)?;
                        let loop_known = if !self.assigned_vars.contains(var_name) {
                            Some(SlotType::Int)
                        } else {
                            None
                        };
                        self.locals.insert(
                            var_name.clone(),
                            LocalBinding {
                                slot: s,
                                ty: None,
                                known_ty: loop_known,
                                inferred_idx: None,
                            },
                        );
                        s
                    };
                    let (cur_slot, end_slot) = *self.for_iter_slots.get(self.for_iter_cursor)?;
                    self.for_iter_cursor += 1;
                    let init_pc = self.emit(SlotOp::ForInit {
                        var_slot,
                        cur_slot,
                        end_slot,
                        start_reg,
                        end_reg,
                        exit_target: 0,
                    });
                    let loop_pc = self.ops.len() as u32;
                    self.branch_depth += 1;
                    self.compile_block(body, temp_base)?;
                    self.branch_depth -= 1;
                    self.emit(SlotOp::ForStep {
                        var_slot,
                        cur_slot,
                        end_slot,
                        loop_target: loop_pc,
                    });
                    let exit_pc = self.ops.len() as u32;
                    self.patch_jump(init_pc, exit_pc);
                }
                Stmt::Return(maybe_expr) => {
                    let mut next_temp = temp_base;
                    let src = match maybe_expr {
                        Some(expr) => self.compile_expr(expr, &mut next_temp)?,
                        None => NO_SLOT,
                    };
                    self.emit(SlotOp::Return { src });
                }
                Stmt::ForIn { .. } | Stmt::Match { .. } | Stmt::Call(_) | Stmt::Await(_) => {
                    return None;
                }
            }
        }
        Some(())
    }

    fn alloc_temp(&mut self, next_temp: &mut u16) -> Option<u16> {
        let s = *next_temp;
        if s >= NO_SLOT - 1 {
            return None;
        }
        *next_temp = s + 1;
        if *next_temp > self.next_slot {
            self.next_slot = *next_temp;
        }
        Some(s)
    }

    fn compile_expr(&mut self, expr: &Expr, next_temp: &mut u16) -> Option<u16> {
        self.compile_expr_into(expr, None, next_temp)
    }

    fn compile_expr_into(
        &mut self,
        expr: &Expr,
        dst_hint: Option<u16>,
        next_temp: &mut u16,
    ) -> Option<u16> {
        match expr {
            Expr::Literal(val) => {
                let sv = SlotVal::from_ir(val)?;
                self.intern_literal(sv)
            }
            Expr::Var(name) => {
                if name == "self"
                    || self.class_name == Some(name.as_str())
                    || self.base_classes.contains_key(name)
                    || self.signals.iter().any(|s| &s.name == name)
                {
                    return None;
                }
                if let Some(local) = self.locals.get(name) {
                    return Some(local.slot);
                }
                if self.constants.contains_key(name) {
                    return self.intern_const(name);
                }
                if self.is_static {
                    return self.intern_literal(SlotVal::Nil);
                }
                Some(self.intern_member(name, false)?.0)
            }
            Expr::PropAccess { base, prop } => {
                let comp = CompProp::parse(prop)?;
                let base_reg = self.compile_expr(base, next_temp)?;
                let dst = match dst_hint {
                    Some(d) => d,
                    None => self.alloc_temp(next_temp)?,
                };
                self.emit(SlotOp::GetProp {
                    dst,
                    base: base_reg,
                    prop: comp,
                });
                Some(dst)
            }
            Expr::Unary { op, expr } => {
                let src = self.compile_expr(expr, next_temp)?;
                let dst = match dst_hint {
                    Some(d) => d,
                    None => self.alloc_temp(next_temp)?,
                };
                match op {
                    UnaryOp::Neg => self.emit(SlotOp::Neg { dst, src }),
                    UnaryOp::Not => self.emit(SlotOp::Not { dst, src }),
                };
                Some(dst)
            }
            Expr::Binary { op, left, right } => {
                let a = self.compile_expr(left, next_temp)?;
                let b = self.compile_expr(right, next_temp)?;
                let dst = match dst_hint {
                    Some(d) => d,
                    None => self.alloc_temp(next_temp)?,
                };
                self.emit_bin(FastBinOp::from_bin(op), dst, a, b);
                Some(dst)
            }
            Expr::Call { func_name, args } => {
                let m1 = match func_name.as_str() {
                    "sin" => Some(Math1Op::Sin),
                    "cos" => Some(Math1Op::Cos),
                    "tan" => Some(Math1Op::Tan),
                    "asin" => Some(Math1Op::Asin),
                    "acos" => Some(Math1Op::Acos),
                    "atan" => Some(Math1Op::Atan),
                    "sinh" => Some(Math1Op::Sinh),
                    "cosh" => Some(Math1Op::Cosh),
                    "tanh" => Some(Math1Op::Tanh),
                    "sqrt" => Some(Math1Op::Sqrt),
                    "exp" => Some(Math1Op::Exp),
                    "log" => Some(Math1Op::Log),
                    "abs" | "absf" => Some(Math1Op::Abs),
                    "sign" | "signf" => Some(Math1Op::Sign),
                    "floor" | "floorf" => Some(Math1Op::Floor),
                    "ceil" | "ceilf" => Some(Math1Op::Ceil),
                    "round" | "roundf" => Some(Math1Op::Round),
                    "absi" => Some(Math1Op::AbsI),
                    "signi" => Some(Math1Op::SignI),
                    _ => None,
                };
                if let Some(func) = m1 {
                    let a = if let Some(arg0) = args.first() {
                        self.compile_expr(arg0, next_temp)?
                    } else {
                        self.intern_literal(SlotVal::F64(0.0))?
                    };
                    for extra in args.iter().skip(1) {
                        self.compile_expr(extra, next_temp)?;
                    }
                    let dst = self.alloc_temp(next_temp)?;
                    self.emit(SlotOp::Math1 { func, dst, a });
                    return Some(dst);
                }
                let m2 = match func_name.as_str() {
                    "atan2" => Some(Math2Op::Atan2),
                    "pow" => Some(Math2Op::Pow),
                    "min" | "minf" => Some(Math2Op::Min),
                    "max" | "maxf" => Some(Math2Op::Max),
                    "mini" => Some(Math2Op::MinI),
                    "maxi" => Some(Math2Op::MaxI),
                    _ => None,
                };
                if let Some(func) = m2 {
                    let a = if let Some(e) = args.first() {
                        self.compile_expr(e, next_temp)?
                    } else {
                        self.intern_literal(SlotVal::F64(0.0))?
                    };
                    let b = if let Some(e) = args.get(1) {
                        self.compile_expr(e, next_temp)?
                    } else {
                        self.intern_literal(SlotVal::F64(0.0))?
                    };
                    for extra in args.iter().skip(2) {
                        self.compile_expr(extra, next_temp)?;
                    }
                    let dst = self.alloc_temp(next_temp)?;
                    self.emit(SlotOp::Math2 { func, dst, a, b });
                    return Some(dst);
                }
                let m3 = match func_name.as_str() {
                    "clamp" | "clampf" => Some(Math3Op::Clamp),
                    "lerp" | "lerpf" => Some(Math3Op::Lerp),
                    "clampi" => Some(Math3Op::ClampI),
                    _ => None,
                };
                if let Some(func) = m3 {
                    let a = if let Some(e) = args.first() {
                        self.compile_expr(e, next_temp)?
                    } else {
                        self.intern_literal(SlotVal::F64(0.0))?
                    };
                    let b = if let Some(e) = args.get(1) {
                        self.compile_expr(e, next_temp)?
                    } else {
                        self.intern_literal(SlotVal::F64(0.0))?
                    };
                    let c = if let Some(e) = args.get(2) {
                        self.compile_expr(e, next_temp)?
                    } else {
                        self.intern_literal(SlotVal::F64(0.0))?
                    };
                    for extra in args.iter().skip(3) {
                        self.compile_expr(extra, next_temp)?;
                    }
                    let dst = self.alloc_temp(next_temp)?;
                    self.emit(SlotOp::Math3 { func, dst, a, b, c });
                    return Some(dst);
                }
                match func_name.as_str() {
                    "Vector2" => {
                        let x = match args.first() {
                            Some(e) => self.compile_expr(e, next_temp)?,
                            None => NO_SLOT,
                        };
                        let y = match args.get(1) {
                            Some(e) => self.compile_expr(e, next_temp)?,
                            None => NO_SLOT,
                        };
                        for extra in args.iter().skip(2) {
                            self.compile_expr(extra, next_temp)?;
                        }
                        let dst = self.alloc_temp(next_temp)?;
                        self.emit(SlotOp::MakeVec2 { dst, x, y });
                        Some(dst)
                    }
                    "Vector3" => {
                        let x = match args.first() {
                            Some(e) => self.compile_expr(e, next_temp)?,
                            None => NO_SLOT,
                        };
                        let y = match args.get(1) {
                            Some(e) => self.compile_expr(e, next_temp)?,
                            None => NO_SLOT,
                        };
                        let z = match args.get(2) {
                            Some(e) => self.compile_expr(e, next_temp)?,
                            None => NO_SLOT,
                        };
                        for extra in args.iter().skip(3) {
                            self.compile_expr(extra, next_temp)?;
                        }
                        let dst = self.alloc_temp(next_temp)?;
                        self.emit(SlotOp::MakeVec3 { dst, x, y, z });
                        Some(dst)
                    }
                    "Color" => {
                        let r = match args.first() {
                            Some(e) => self.compile_expr(e, next_temp)?,
                            None => NO_SLOT,
                        };
                        let g = match args.get(1) {
                            Some(e) => self.compile_expr(e, next_temp)?,
                            None => NO_SLOT,
                        };
                        let b = match args.get(2) {
                            Some(e) => self.compile_expr(e, next_temp)?,
                            None => NO_SLOT,
                        };
                        let a = match args.get(3) {
                            Some(e) => self.compile_expr(e, next_temp)?,
                            None => NO_SLOT,
                        };
                        for extra in args.iter().skip(4) {
                            self.compile_expr(extra, next_temp)?;
                        }
                        let dst = self.alloc_temp(next_temp)?;
                        self.emit(SlotOp::MakeColor { dst, r, g, b, a });
                        Some(dst)
                    }
                    _ => None,
                }
            }
            Expr::MethodCall { .. }
            | Expr::Lambda { .. }
            | Expr::SuperCall { .. }
            | Expr::Await(_)
            | Expr::ArrayLit(_)
            | Expr::DictLit(_)
            | Expr::Subscript { .. } => None,
        }
    }
}

fn compile_slot_func(
    func: &FunctionAst,
    constants: &BTreeMap<String, IrValue>,
    var_types: &BTreeMap<String, GdType>,
    member_vars: &BTreeMap<String, IrValue>,
    class_name: Option<&str>,
    base_classes: &BTreeMap<String, Box<GdVm>>,
    signals: &[crate::GdSignalDef],
) -> Option<CompiledSlotFunc> {
    let mut c = SlotCompiler {
        constants,
        var_types,
        member_vars,
        class_name,
        base_classes,
        signals,
        is_static: func.is_static,
        next_slot: 0,
        inferred_count: 0,
        locals: BTreeMap::new(),
        prescanned_locals: BTreeMap::new(),
        assigned_vars: std::collections::BTreeSet::new(),
        member_map: BTreeMap::new(),
        members: Vec::new(),
        const_map: BTreeMap::new(),
        consts: Vec::new(),
        literals: Vec::new(),
        literal_slots: Vec::new(),
        for_iter_slots: Vec::new(),
        for_iter_cursor: 0,
        prescan_done: false,
        ops: Vec::new(),
        branch_depth: 0,
    };

    // Pre-allocate parameter slots first so they stay contiguous at the front of the frame.
    let mut param_slots = Vec::with_capacity(func.parameters.len());
    for param in &func.parameters {
        if let Some(def) = func.default_args.get(param) {
            SlotVal::from_ir(def)?;
        }
        let s = c.alloc_slot()?;
        param_slots.push(s);
        c.locals.insert(
            param.clone(),
            LocalBinding {
                slot: s,
                ty: None,
                known_ty: None,
                inferred_idx: None,
            },
        );
    }

    // Reserve a generous temp region? Better: compile body using a separate high temp space
    // computed cleanly in two steps — or allocate permanent slots monotonically as we encounter
    // locals/literals and assign temp registers starting after a safe offset!
    // Simple exact fix: compile once to discover all permanent slots, wait — permanent slots
    // and temp slots can share `c.next_slot` simply by passing `temp_base = c.next_slot` after
    // pre-scanning all `VarDecl`/`For`/`Member`/`Const`/`Literal` slots up front!
    let mut seen_member_refs = std::collections::BTreeSet::new();
    prescan_perm_slots(&func.body, &mut c, &mut seen_member_refs)?;
    let temp_base = c.next_slot;
    c.prescan_done = true;
    c.compile_block(&func.body, temp_base)?;

    // Pack literal values into a contiguous tail slice at `literal_base`.
    let literal_base = c.next_slot as usize;
    let total_slots = literal_base + c.literals.len();
    if total_slots >= NO_SLOT as usize {
        return None;
    }
    let mut remap: Vec<u16> = (0..literal_base as u16).collect();
    for (idx, &old_slot) in c.literal_slots.iter().enumerate() {
        remap[old_slot as usize] = (literal_base + idx) as u16;
    }
    for op in &mut c.ops {
        remap_slot_op(op, &remap);
    }

    Some(CompiledSlotFunc {
        ops: c.ops,
        literals: c.literals,
        literal_base,
        total_slots,
        inferred_count: c.inferred_count as usize,
        param_slots,
        members: c.members,
        consts: c.consts,
        const_count: constants.len(),
        func_is_static: func.is_static,
    })
}

fn prescan_perm_slots(
    block: &[Stmt],
    c: &mut SlotCompiler<'_>,
    seen_member_refs: &mut std::collections::BTreeSet<String>,
) -> Option<()> {
    for stmt in block {
        match stmt {
            Stmt::Pass => {}
            Stmt::VarDecl { name, init, .. } => {
                match init {
                    Some(e) => prescan_expr_slots(e, c, seen_member_refs)?,
                    None => {
                        c.intern_literal(SlotVal::Nil)?;
                    }
                }
                if seen_member_refs.contains(name) {
                    return None;
                }
                if !c.locals.contains_key(name) && !c.prescanned_locals.contains_key(name) {
                    let s = c.alloc_slot()?;
                    c.prescanned_locals.insert(name.clone(), s);
                }
            }
            Stmt::Assign { target, expr, .. } => {
                prescan_expr_slots(expr, c, seen_member_refs)?;
                match target {
                    AssignTarget::Variable(v) => {
                        c.assigned_vars.insert(v.clone());
                        if !c.locals.contains_key(v)
                            && !c.prescanned_locals.contains_key(v)
                            && !c.constants.contains_key(v)
                            && !c.is_static
                        {
                            seen_member_refs.insert(v.clone());
                            c.intern_member(v, true)?;
                        }
                    }
                    AssignTarget::Property { base, .. } => {
                        c.assigned_vars.insert(base.clone());
                        if !c.locals.contains_key(base)
                            && !c.prescanned_locals.contains_key(base)
                            && !c.constants.contains_key(base)
                            && !c.is_static
                        {
                            seen_member_refs.insert(base.clone());
                            c.intern_member(base, true)?;
                        }
                    }
                    AssignTarget::Subscript { .. } => return None,
                }
            }
            Stmt::If {
                condition,
                body,
                elifs,
                else_body,
            } => {
                prescan_expr_slots(condition, c, seen_member_refs)?;
                prescan_perm_slots(body, c, seen_member_refs)?;
                for (ec, eb) in elifs {
                    prescan_expr_slots(ec, c, seen_member_refs)?;
                    prescan_perm_slots(eb, c, seen_member_refs)?;
                }
                if let Some(eb) = else_body {
                    prescan_perm_slots(eb, c, seen_member_refs)?;
                }
            }
            Stmt::While { condition, body } => {
                prescan_expr_slots(condition, c, seen_member_refs)?;
                prescan_perm_slots(body, c, seen_member_refs)?;
            }
            Stmt::For {
                var_name,
                range_start,
                range_end,
                body,
            } => {
                prescan_expr_slots(range_start, c, seen_member_refs)?;
                prescan_expr_slots(range_end, c, seen_member_refs)?;
                if seen_member_refs.contains(var_name) {
                    return None;
                }
                if !c.locals.contains_key(var_name) && !c.prescanned_locals.contains_key(var_name)
                {
                    let s = c.alloc_slot()?;
                    c.prescanned_locals.insert(var_name.clone(), s);
                }
                // Reserve iterator `cur` + `end` slots up front so temp registers never overlap.
                let cur_slot = c.alloc_slot()?;
                let end_slot = c.alloc_slot()?;
                c.for_iter_slots.push((cur_slot, end_slot));
                prescan_perm_slots(body, c, seen_member_refs)?;
            }
            Stmt::Return(Some(e)) => prescan_expr_slots(e, c, seen_member_refs)?,
            Stmt::Return(None) => {}
            Stmt::ForIn { .. } | Stmt::Match { .. } | Stmt::Call(_) | Stmt::Await(_) => {
                return None;
            }
        }
    }
    Some(())
}

fn prescan_expr_slots(
    expr: &Expr,
    c: &mut SlotCompiler<'_>,
    seen_member_refs: &mut std::collections::BTreeSet<String>,
) -> Option<()> {
    match expr {
        Expr::Literal(val) => {
            c.intern_literal(SlotVal::from_ir(val)?)?;
            Some(())
        }
        Expr::Var(name) => {
            if name == "self"
                || c.class_name == Some(name.as_str())
                || c.base_classes.contains_key(name)
                || c.signals.iter().any(|s| &s.name == name)
            {
                return None;
            }
            if c.locals.contains_key(name) || c.prescanned_locals.contains_key(name) {
                return Some(());
            }
            if c.constants.contains_key(name) {
                c.intern_const(name)?;
                return Some(());
            }
            if c.is_static {
                c.intern_literal(SlotVal::Nil)?;
                return Some(());
            }
            seen_member_refs.insert(name.clone());
            c.intern_member(name, false)?;
            Some(())
        }
        Expr::PropAccess { base, prop } => {
            CompProp::parse(prop)?;
            prescan_expr_slots(base, c, seen_member_refs)
        }
        Expr::Unary { expr, .. } => prescan_expr_slots(expr, c, seen_member_refs),
        Expr::Binary { left, right, .. } => {
            prescan_expr_slots(left, c, seen_member_refs)?;
            prescan_expr_slots(right, c, seen_member_refs)
        }
        Expr::Call { func_name, args } => {
            if matches!(
                func_name.as_str(),
                "sin"
                    | "cos"
                    | "tan"
                    | "asin"
                    | "acos"
                    | "atan"
                    | "sinh"
                    | "cosh"
                    | "tanh"
                    | "sqrt"
                    | "exp"
                    | "log"
                    | "abs"
                    | "absf"
                    | "sign"
                    | "signf"
                    | "floor"
                    | "floorf"
                    | "ceil"
                    | "ceilf"
                    | "round"
                    | "roundf"
                    | "absi"
                    | "signi"
                    | "atan2"
                    | "pow"
                    | "min"
                    | "minf"
                    | "max"
                    | "maxf"
                    | "mini"
                    | "maxi"
                    | "clamp"
                    | "clampf"
                    | "lerp"
                    | "lerpf"
                    | "clampi"
            ) && args.len() < 3
            {
                c.intern_literal(SlotVal::F64(0.0))?;
            }
            for a in args {
                prescan_expr_slots(a, c, seen_member_refs)?;
            }
            Some(())
        }
        _ => None,
    }
}

#[inline]
fn remap_slot(slot: &mut u16, remap: &[u16]) {
    if *slot != NO_SLOT {
        *slot = remap[*slot as usize];
    }
}

fn remap_slot_op(op: &mut SlotOp, remap: &[u16]) {
    match op {
        SlotOp::Tick | SlotOp::Jump { .. } => {}
        SlotOp::Move { dst, src }
        | SlotOp::StoreTyped { dst, src, .. }
        | SlotOp::StoreInfer { dst, src, .. }
        | SlotOp::StoreInferred { dst, src, .. }
        | SlotOp::Neg { dst, src }
        | SlotOp::Not { dst, src }
        | SlotOp::GetProp { dst, base: src, .. }
        | SlotOp::SetProp { base: dst, src, .. }
        | SlotOp::SetPropOp {
            base: dst,
            rhs: src,
            ..
        }
        | SlotOp::Math1 { dst, a: src, .. } => {
            remap_slot(dst, remap);
            remap_slot(src, remap);
        }
        SlotOp::Add { dst, a, b }
        | SlotOp::Sub { dst, a, b }
        | SlotOp::Mul { dst, a, b }
        | SlotOp::Lt { dst, a, b }
        | SlotOp::Le { dst, a, b }
        | SlotOp::Gt { dst, a, b }
        | SlotOp::Ge { dst, a, b }
        | SlotOp::Bin { dst, a, b, .. }
        | SlotOp::Math2 { dst, a, b, .. }
        | SlotOp::MakeVec2 { dst, x: a, y: b } => {
            remap_slot(dst, remap);
            remap_slot(a, remap);
            remap_slot(b, remap);
        }
        SlotOp::Math3 { dst, a, b, c, .. }
        | SlotOp::MakeVec3 {
            dst,
            x: a,
            y: b,
            z: c,
        } => {
            remap_slot(dst, remap);
            remap_slot(a, remap);
            remap_slot(b, remap);
            remap_slot(c, remap);
        }
        SlotOp::MakeColor { dst, r, g, b, a } => {
            remap_slot(dst, remap);
            remap_slot(r, remap);
            remap_slot(g, remap);
            remap_slot(b, remap);
            remap_slot(a, remap);
        }
        SlotOp::JumpIfFalse { cond, .. } | SlotOp::Return { src: cond } => {
            remap_slot(cond, remap);
        }
        SlotOp::ForInit {
            var_slot,
            cur_slot,
            end_slot,
            start_reg,
            end_reg,
            ..
        } => {
            remap_slot(var_slot, remap);
            remap_slot(cur_slot, remap);
            remap_slot(end_slot, remap);
            remap_slot(start_reg, remap);
            remap_slot(end_reg, remap);
        }
        SlotOp::ForStep {
            var_slot,
            cur_slot,
            end_slot,
            ..
        } => {
            remap_slot(var_slot, remap);
            remap_slot(cur_slot, remap);
            remap_slot(end_slot, remap);
        }
    }
}

#[inline]
fn slot_values_equal(a: SlotVal, b: SlotVal) -> bool {
    match (a, b) {
        (SlotVal::I64(x), SlotVal::F64(y)) => (x as f64) == y,
        (SlotVal::F64(x), SlotVal::I64(y)) => x == (y as f64),
        (SlotVal::Nil, SlotVal::Nil) => true,
        (SlotVal::Bool(x), SlotVal::Bool(y)) => x == y,
        (SlotVal::I64(x), SlotVal::I64(y)) => x == y,
        (SlotVal::F64(x), SlotVal::F64(y)) => x == y,
        (SlotVal::Vec2(x), SlotVal::Vec2(y)) => x == y,
        (SlotVal::Vec3(x), SlotVal::Vec3(y)) => x == y,
        (SlotVal::Color(x), SlotVal::Color(y)) => x == y,
        _ => false,
    }
}

#[inline]
fn eval_slot_bin(lhs: SlotVal, rhs: SlotVal, op: FastBinOp) -> Result<SlotVal, VmError> {
    match op {
        FastBinOp::Add => match (lhs, rhs) {
            (SlotVal::I64(a), SlotVal::I64(b)) => Ok(SlotVal::I64(a.wrapping_add(b))),
            (SlotVal::F64(a), SlotVal::F64(b)) => Ok(SlotVal::F64(a + b)),
            (SlotVal::I64(a), SlotVal::F64(b)) => Ok(SlotVal::F64(a as f64 + b)),
            (SlotVal::F64(a), SlotVal::I64(b)) => Ok(SlotVal::F64(a + b as f64)),
            (SlotVal::Vec3([x1, y1, z1]), SlotVal::Vec3([x2, y2, z2])) => {
                Ok(SlotVal::Vec3([x1 + x2, y1 + y2, z1 + z2]))
            }
            (SlotVal::Vec2([x1, y1]), SlotVal::Vec2([x2, y2])) => {
                Ok(SlotVal::Vec2([x1 + x2, y1 + y2]))
            }
            _ => Err(VmError::TypeError {
                message: format!("cannot add {:?} and {:?}", lhs.into_ir(), rhs.into_ir()),
            }),
        },
        FastBinOp::Sub => match (lhs, rhs) {
            (SlotVal::I64(a), SlotVal::I64(b)) => Ok(SlotVal::I64(a.wrapping_sub(b))),
            (SlotVal::F64(a), SlotVal::F64(b)) => Ok(SlotVal::F64(a - b)),
            (SlotVal::I64(a), SlotVal::F64(b)) => Ok(SlotVal::F64(a as f64 - b)),
            (SlotVal::F64(a), SlotVal::I64(b)) => Ok(SlotVal::F64(a - b as f64)),
            (SlotVal::Vec3([x1, y1, z1]), SlotVal::Vec3([x2, y2, z2])) => {
                Ok(SlotVal::Vec3([x1 - x2, y1 - y2, z1 - z2]))
            }
            (SlotVal::Vec2([x1, y1]), SlotVal::Vec2([x2, y2])) => {
                Ok(SlotVal::Vec2([x1 - x2, y1 - y2]))
            }
            _ => Err(VmError::TypeError {
                message: format!(
                    "cannot subtract {:?} from {:?}",
                    rhs.into_ir(),
                    lhs.into_ir()
                ),
            }),
        },
        FastBinOp::Mul => match (lhs, rhs) {
            (SlotVal::I64(a), SlotVal::I64(b)) => Ok(SlotVal::I64(a.wrapping_mul(b))),
            (SlotVal::F64(a), SlotVal::F64(b)) => Ok(SlotVal::F64(a * b)),
            (SlotVal::I64(a), SlotVal::F64(b)) => Ok(SlotVal::F64(a as f64 * b)),
            (SlotVal::F64(a), SlotVal::I64(b)) => Ok(SlotVal::F64(a * b as f64)),
            (SlotVal::Vec3([x, y, z]), SlotVal::F64(s)) => {
                let sf = s as f32;
                Ok(SlotVal::Vec3([x * sf, y * sf, z * sf]))
            }
            (SlotVal::Vec3([x, y, z]), SlotVal::I64(s)) => {
                let sf = s as f32;
                Ok(SlotVal::Vec3([x * sf, y * sf, z * sf]))
            }
            (SlotVal::Vec2([x, y]), SlotVal::F64(s)) => {
                let sf = s as f32;
                Ok(SlotVal::Vec2([x * sf, y * sf]))
            }
            (SlotVal::Vec2([x, y]), SlotVal::I64(s)) => {
                let sf = s as f32;
                Ok(SlotVal::Vec2([x * sf, y * sf]))
            }
            _ => Err(VmError::TypeError {
                message: format!(
                    "cannot multiply {:?} and {:?}",
                    lhs.into_ir(),
                    rhs.into_ir()
                ),
            }),
        },
        FastBinOp::Div => match (lhs, rhs) {
            (SlotVal::I64(a), SlotVal::I64(b)) => {
                if b == 0 {
                    return Err(VmError::DivisionByZero);
                }
                Ok(SlotVal::I64(a.wrapping_div(b)))
            }
            (SlotVal::F64(a), SlotVal::F64(b)) => {
                if b == 0.0 {
                    return Err(VmError::DivisionByZero);
                }
                Ok(SlotVal::F64(a / b))
            }
            (SlotVal::F64(a), SlotVal::I64(b)) => {
                if b == 0 {
                    return Err(VmError::DivisionByZero);
                }
                Ok(SlotVal::F64(a / b as f64))
            }
            (SlotVal::I64(a), SlotVal::F64(b)) => {
                if b == 0.0 {
                    return Err(VmError::DivisionByZero);
                }
                Ok(SlotVal::F64(a as f64 / b))
            }
            _ => Err(VmError::TypeError {
                message: format!("cannot divide {:?} by {:?}", lhs.into_ir(), rhs.into_ir()),
            }),
        },
        FastBinOp::Mod => match (lhs, rhs) {
            (SlotVal::I64(a), SlotVal::I64(b)) => {
                if b == 0 {
                    return Err(VmError::DivisionByZero);
                }
                Ok(SlotVal::I64(a.wrapping_rem(b)))
            }
            _ => Err(VmError::TypeError {
                message: format!("cannot modulo {:?} by {:?}", lhs.into_ir(), rhs.into_ir()),
            }),
        },
        FastBinOp::Eq => Ok(SlotVal::Bool(slot_values_equal(lhs, rhs))),
        FastBinOp::Ne => Ok(SlotVal::Bool(!slot_values_equal(lhs, rhs))),
        FastBinOp::Lt => Ok(SlotVal::Bool(lhs.to_f64()? < rhs.to_f64()?)),
        FastBinOp::Le => Ok(SlotVal::Bool(lhs.to_f64()? <= rhs.to_f64()?)),
        FastBinOp::Gt => Ok(SlotVal::Bool(lhs.to_f64()? > rhs.to_f64()?)),
        FastBinOp::Ge => Ok(SlotVal::Bool(lhs.to_f64()? >= rhs.to_f64()?)),
        FastBinOp::And => Ok(SlotVal::Bool(lhs.is_truthy() && rhs.is_truthy())),
        FastBinOp::Or => Ok(SlotVal::Bool(lhs.is_truthy() || rhs.is_truthy())),
    }
}

#[inline]
fn get_slot_prop(val: SlotVal, prop: CompProp) -> Result<SlotVal, VmError> {
    match (val, prop) {
        (SlotVal::Vec3([x, _, _]), CompProp::X) | (SlotVal::Vec2([x, _]), CompProp::X) => {
            Ok(SlotVal::F64(x as f64))
        }
        (SlotVal::Vec3([_, y, _]), CompProp::Y) | (SlotVal::Vec2([_, y]), CompProp::Y) => {
            Ok(SlotVal::F64(y as f64))
        }
        (SlotVal::Vec3([_, _, z]), CompProp::Z) => Ok(SlotVal::F64(z as f64)),
        (SlotVal::Color([r, _, _, _]), CompProp::R) => Ok(SlotVal::F64(r as f64)),
        (SlotVal::Color([_, g, _, _]), CompProp::G) => Ok(SlotVal::F64(g as f64)),
        (SlotVal::Color([_, _, b, _]), CompProp::B) => Ok(SlotVal::F64(b as f64)),
        (SlotVal::Color([_, _, _, a]), CompProp::A) => Ok(SlotVal::F64(a as f64)),
        (other, p) => Err(VmError::TypeError {
            message: format!(
                "cannot access property '{}' on {:?}",
                p.as_str(),
                other.into_ir()
            ),
        }),
    }
}

#[inline]
fn set_slot_prop(val: &mut SlotVal, prop: CompProp, new_val: SlotVal) -> Result<(), VmError> {
    let f = new_val.to_f32_lossy();
    let slot = match (val, prop) {
        (SlotVal::Vec3([x, _, _]), CompProp::X) | (SlotVal::Vec2([x, _]), CompProp::X) => x,
        (SlotVal::Vec3([_, y, _]), CompProp::Y) | (SlotVal::Vec2([_, y]), CompProp::Y) => y,
        (SlotVal::Vec3([_, _, z]), CompProp::Z) => z,
        (SlotVal::Color([r, _, _, _]), CompProp::R) => r,
        (SlotVal::Color([_, g, _, _]), CompProp::G) => g,
        (SlotVal::Color([_, _, b, _]), CompProp::B) => b,
        (SlotVal::Color([_, _, _, a]), CompProp::A) => a,
        (other, p) => {
            return Err(VmError::TypeError {
                message: format!(
                    "cannot set property '{}' on {:?}",
                    p.as_str(),
                    other.into_ir()
                ),
            });
        }
    };
    *slot = f;
    Ok(())
}

#[inline]
fn exec_slot_ops(
    ops: &[SlotOp],
    regs: &mut [SlotVal],
    inferred: &mut [SlotType],
    steps: &mut usize,
    max_budget: usize,
) -> Result<Option<SlotVal>, VmError> {
    let mut pc = 0usize;
    while pc < ops.len() {
        let op = ops[pc];
        pc += 1;
        match op {
            SlotOp::Tick => {
                *steps += 1;
                if *steps > max_budget {
                    return Err(VmError::BudgetExceeded { budget: max_budget });
                }
            }
            SlotOp::Move { dst, src } => {
                regs[dst as usize] = regs[src as usize];
            }
            SlotOp::StoreTyped { dst, src, ty } => {
                regs[dst as usize] = regs[src as usize].coerce(ty)?;
            }
            SlotOp::StoreInfer { dst, src, ty_idx } => {
                let v = regs[src as usize];
                let inf = v.infer_type();
                if inf != SlotType::Any {
                    inferred[ty_idx as usize] = inf;
                }
                regs[dst as usize] = v.coerce(inferred[ty_idx as usize])?;
            }
            SlotOp::StoreInferred { dst, src, ty_idx } => {
                let ty = inferred[ty_idx as usize];
                regs[dst as usize] = regs[src as usize].coerce(ty)?;
            }
            SlotOp::Add { dst, a, b } => {
                regs[dst as usize] = match (regs[a as usize], regs[b as usize]) {
                    (SlotVal::I64(x), SlotVal::I64(y)) => SlotVal::I64(x.wrapping_add(y)),
                    (SlotVal::F64(x), SlotVal::F64(y)) => SlotVal::F64(x + y),
                    (SlotVal::I64(x), SlotVal::F64(y)) => SlotVal::F64(x as f64 + y),
                    (SlotVal::F64(x), SlotVal::I64(y)) => SlotVal::F64(x + y as f64),
                    (lhs, rhs) => eval_slot_bin(lhs, rhs, FastBinOp::Add)?,
                };
            }
            SlotOp::Sub { dst, a, b } => {
                regs[dst as usize] = match (regs[a as usize], regs[b as usize]) {
                    (SlotVal::I64(x), SlotVal::I64(y)) => SlotVal::I64(x.wrapping_sub(y)),
                    (SlotVal::F64(x), SlotVal::F64(y)) => SlotVal::F64(x - y),
                    (SlotVal::I64(x), SlotVal::F64(y)) => SlotVal::F64(x as f64 - y),
                    (SlotVal::F64(x), SlotVal::I64(y)) => SlotVal::F64(x - y as f64),
                    (lhs, rhs) => eval_slot_bin(lhs, rhs, FastBinOp::Sub)?,
                };
            }
            SlotOp::Mul { dst, a, b } => {
                regs[dst as usize] = match (regs[a as usize], regs[b as usize]) {
                    (SlotVal::I64(x), SlotVal::I64(y)) => SlotVal::I64(x.wrapping_mul(y)),
                    (SlotVal::F64(x), SlotVal::F64(y)) => SlotVal::F64(x * y),
                    (SlotVal::I64(x), SlotVal::F64(y)) => SlotVal::F64(x as f64 * y),
                    (SlotVal::F64(x), SlotVal::I64(y)) => SlotVal::F64(x * y as f64),
                    (lhs, rhs) => eval_slot_bin(lhs, rhs, FastBinOp::Mul)?,
                };
            }
            SlotOp::Lt { dst, a, b } => {
                regs[dst as usize] = match (regs[a as usize], regs[b as usize]) {
                    (SlotVal::I64(x), SlotVal::I64(y)) => SlotVal::Bool(x < y),
                    (SlotVal::F64(x), SlotVal::F64(y)) => SlotVal::Bool(x < y),
                    (lhs, rhs) => SlotVal::Bool(lhs.to_f64()? < rhs.to_f64()?),
                };
            }
            SlotOp::Le { dst, a, b } => {
                regs[dst as usize] = match (regs[a as usize], regs[b as usize]) {
                    (SlotVal::I64(x), SlotVal::I64(y)) => SlotVal::Bool(x <= y),
                    (SlotVal::F64(x), SlotVal::F64(y)) => SlotVal::Bool(x <= y),
                    (lhs, rhs) => SlotVal::Bool(lhs.to_f64()? <= rhs.to_f64()?),
                };
            }
            SlotOp::Gt { dst, a, b } => {
                regs[dst as usize] = match (regs[a as usize], regs[b as usize]) {
                    (SlotVal::I64(x), SlotVal::I64(y)) => SlotVal::Bool(x > y),
                    (SlotVal::F64(x), SlotVal::F64(y)) => SlotVal::Bool(x > y),
                    (lhs, rhs) => SlotVal::Bool(lhs.to_f64()? > rhs.to_f64()?),
                };
            }
            SlotOp::Ge { dst, a, b } => {
                regs[dst as usize] = match (regs[a as usize], regs[b as usize]) {
                    (SlotVal::I64(x), SlotVal::I64(y)) => SlotVal::Bool(x >= y),
                    (SlotVal::F64(x), SlotVal::F64(y)) => SlotVal::Bool(x >= y),
                    (lhs, rhs) => SlotVal::Bool(lhs.to_f64()? >= rhs.to_f64()?),
                };
            }
            SlotOp::Bin { op, dst, a, b } => {
                regs[dst as usize] = eval_slot_bin(regs[a as usize], regs[b as usize], op)?;
            }
            SlotOp::Neg { dst, src } => {
                regs[dst as usize] = match regs[src as usize] {
                    SlotVal::I64(i) => SlotVal::I64(i.wrapping_neg()),
                    SlotVal::F64(f) => SlotVal::F64(-f),
                    SlotVal::Vec2([x, y]) => SlotVal::Vec2([-x, -y]),
                    SlotVal::Vec3([x, y, z]) => SlotVal::Vec3([-x, -y, -z]),
                    other => {
                        return Err(VmError::TypeError {
                            message: format!("cannot negate {:?}", other.into_ir()),
                        });
                    }
                };
            }
            SlotOp::Not { dst, src } => {
                regs[dst as usize] = SlotVal::Bool(!regs[src as usize].is_truthy());
            }
            SlotOp::GetProp { dst, base, prop } => {
                regs[dst as usize] = get_slot_prop(regs[base as usize], prop)?;
            }
            SlotOp::SetProp { base, src, prop } => {
                let v = regs[src as usize];
                set_slot_prop(&mut regs[base as usize], prop, v)?;
            }
            SlotOp::SetPropOp {
                base,
                rhs,
                prop,
                op,
            } => {
                let old = get_slot_prop(regs[base as usize], prop)?;
                let next = eval_slot_bin(old, regs[rhs as usize], op.to_bin())?;
                set_slot_prop(&mut regs[base as usize], prop, next)?;
            }
            SlotOp::Math1 { func, dst, a } => {
                let va = regs[a as usize];
                regs[dst as usize] = match func {
                    Math1Op::Sin => SlotVal::F64(va.to_f64_arg().sin()),
                    Math1Op::Cos => SlotVal::F64(va.to_f64_arg().cos()),
                    Math1Op::Tan => SlotVal::F64(va.to_f64_arg().tan()),
                    Math1Op::Asin => SlotVal::F64(va.to_f64_arg().asin()),
                    Math1Op::Acos => SlotVal::F64(va.to_f64_arg().acos()),
                    Math1Op::Atan => SlotVal::F64(va.to_f64_arg().atan()),
                    Math1Op::Sinh => SlotVal::F64(va.to_f64_arg().sinh()),
                    Math1Op::Cosh => SlotVal::F64(va.to_f64_arg().cosh()),
                    Math1Op::Tanh => SlotVal::F64(va.to_f64_arg().tanh()),
                    Math1Op::Sqrt => SlotVal::F64(va.to_f64_arg().sqrt()),
                    Math1Op::Exp => SlotVal::F64(va.to_f64_arg().exp()),
                    Math1Op::Log => SlotVal::F64(va.to_f64_arg().ln()),
                    Math1Op::Abs => SlotVal::F64(va.to_f64_arg().abs()),
                    Math1Op::Sign => {
                        let v = va.to_f64_arg();
                        SlotVal::F64(if v > 0.0 {
                            1.0
                        } else if v < 0.0 {
                            -1.0
                        } else {
                            0.0
                        })
                    }
                    Math1Op::Floor => SlotVal::F64(va.to_f64_arg().floor()),
                    Math1Op::Ceil => SlotVal::F64(va.to_f64_arg().ceil()),
                    Math1Op::Round => SlotVal::F64(va.to_f64_arg().round()),
                    Math1Op::AbsI => SlotVal::I64(va.to_i64_arg().wrapping_abs()),
                    Math1Op::SignI => SlotVal::I64(va.to_i64_arg().signum()),
                };
            }
            SlotOp::Math2 { func, dst, a, b } => {
                let va = regs[a as usize];
                let vb = regs[b as usize];
                regs[dst as usize] = match func {
                    Math2Op::Atan2 => SlotVal::F64(va.to_f64_arg().atan2(vb.to_f64_arg())),
                    Math2Op::Pow => SlotVal::F64(va.to_f64_arg().powf(vb.to_f64_arg())),
                    Math2Op::Min => SlotVal::F64(va.to_f64_arg().min(vb.to_f64_arg())),
                    Math2Op::Max => SlotVal::F64(va.to_f64_arg().max(vb.to_f64_arg())),
                    Math2Op::MinI => SlotVal::I64(va.to_i64_arg().min(vb.to_i64_arg())),
                    Math2Op::MaxI => SlotVal::I64(va.to_i64_arg().max(vb.to_i64_arg())),
                };
            }
            SlotOp::Math3 { func, dst, a, b, c } => {
                let va = regs[a as usize];
                let vb = regs[b as usize];
                let vc = regs[c as usize];
                regs[dst as usize] = match func {
                    Math3Op::Clamp => {
                        SlotVal::F64(va.to_f64_arg().clamp(vb.to_f64_arg(), vc.to_f64_arg()))
                    }
                    Math3Op::Lerp => {
                        let (fa, fb, ft) = (va.to_f64_arg(), vb.to_f64_arg(), vc.to_f64_arg());
                        SlotVal::F64(fa + (fb - fa) * ft)
                    }
                    Math3Op::ClampI => {
                        SlotVal::I64(va.to_i64_arg().clamp(vb.to_i64_arg(), vc.to_i64_arg()))
                    }
                };
            }
            SlotOp::MakeVec2 { dst, x, y } => {
                let fx = if x == NO_SLOT {
                    0.0
                } else {
                    regs[x as usize].to_f32_lossy()
                };
                let fy = if y == NO_SLOT {
                    0.0
                } else {
                    regs[y as usize].to_f32_lossy()
                };
                regs[dst as usize] = SlotVal::Vec2([fx, fy]);
            }
            SlotOp::MakeVec3 { dst, x, y, z } => {
                let fx = if x == NO_SLOT {
                    0.0
                } else {
                    regs[x as usize].to_f32_lossy()
                };
                let fy = if y == NO_SLOT {
                    0.0
                } else {
                    regs[y as usize].to_f32_lossy()
                };
                let fz = if z == NO_SLOT {
                    0.0
                } else {
                    regs[z as usize].to_f32_lossy()
                };
                regs[dst as usize] = SlotVal::Vec3([fx, fy, fz]);
            }
            SlotOp::MakeColor { dst, r, g, b, a } => {
                let fr = if r == NO_SLOT {
                    0.0
                } else {
                    regs[r as usize].to_f32_lossy()
                };
                let fg = if g == NO_SLOT {
                    0.0
                } else {
                    regs[g as usize].to_f32_lossy()
                };
                let fb = if b == NO_SLOT {
                    0.0
                } else {
                    regs[b as usize].to_f32_lossy()
                };
                let fa = if a == NO_SLOT {
                    1.0
                } else {
                    regs[a as usize].to_f32_lossy()
                };
                regs[dst as usize] = SlotVal::Color([fr, fg, fb, fa]);
            }
            SlotOp::Jump { target } => {
                pc = target as usize;
            }
            SlotOp::JumpIfFalse { cond, target } => {
                if !regs[cond as usize].is_truthy() {
                    pc = target as usize;
                }
            }
            SlotOp::ForInit {
                var_slot,
                cur_slot,
                end_slot,
                start_reg,
                end_reg,
                exit_target,
            } => {
                let start = regs[start_reg as usize].to_i64()?;
                let end = regs[end_reg as usize].to_i64()?;
                if start >= end {
                    pc = exit_target as usize;
                } else {
                    *steps += 1;
                    if *steps > max_budget {
                        return Err(VmError::BudgetExceeded { budget: max_budget });
                    }
                    regs[cur_slot as usize] = SlotVal::I64(start);
                    regs[end_slot as usize] = SlotVal::I64(end);
                    regs[var_slot as usize] = SlotVal::I64(start);
                }
            }
            SlotOp::ForStep {
                var_slot,
                cur_slot,
                end_slot,
                loop_target,
            } => {
                let cur = match regs[cur_slot as usize] {
                    SlotVal::I64(i) => i,
                    _ => unreachable!("ForStep cur_slot must hold I64"),
                };
                let end = match regs[end_slot as usize] {
                    SlotVal::I64(i) => i,
                    _ => unreachable!("ForStep end_slot must hold I64"),
                };
                if let Some(next) = cur.checked_add(1)
                    && next < end
                {
                    *steps += 1;
                    if *steps > max_budget {
                        return Err(VmError::BudgetExceeded { budget: max_budget });
                    }
                    regs[cur_slot as usize] = SlotVal::I64(next);
                    regs[var_slot as usize] = SlotVal::I64(next);
                    pc = loop_target as usize;
                }
            }
            SlotOp::Return { src } => {
                let v = if src == NO_SLOT {
                    SlotVal::Nil
                } else {
                    regs[src as usize]
                };
                return Ok(Some(v));
            }
        }
    }
    Ok(None)
}

#[cfg(test)]
mod tests {
    use super::*;
    use foreplay_ir::NodeId;

    const SKATER_SCRIPT: &str = r#"
class_name SkaterController
extends CharacterBody3D

@export var max_speed: float = 14.5
@export var is_grounded: bool = true
var velocity = Vector3(0.0, 0.0, 0.0)

func _ready() -> void:
    velocity.x = 5.0
    print("Skater ready!")

func _physics_process(delta: float) -> void:
    position.x += max_speed * delta
    if position.x > 10.0:
        emit_signal("trick_landed", "kickflip", 100)
"#;

    #[test]
    fn vm_ready_and_physics_process_lifecycle() {
        let mut vm = GdVm::from_source(SKATER_SCRIPT).expect("vm compilation");
        let mut node = IrNode {
            id: NodeId::new(1, 1).unwrap(),
            name: "Skater".into(),
            class_name: "CharacterBody3D".into(),
            parent: None,
            instance_scene: None,
            properties: BTreeMap::new(),
            groups: Vec::new(),
        };
        node.properties
            .insert("position".into(), IrValue::Vec3([0.0, 0.0, 0.0]));

        let ready_res = vm.ready(&mut node).expect("ready execution");
        assert_eq!(ready_res.logs, vec!["Skater ready!"]);
        assert_eq!(
            node.properties.get("velocity"),
            Some(&IrValue::Vec3([5.0, 0.0, 0.0]))
        );

        let phys_res = vm
            .step_physics_process(1.0, &mut node)
            .expect("physics step");
        assert_eq!(
            node.properties.get("position"),
            Some(&IrValue::Vec3([14.5, 0.0, 0.0]))
        );
        assert_eq!(phys_res.emitted_signals.len(), 1);
        assert_eq!(phys_res.emitted_signals[0].0, "trick_landed");
    }

    fn make_node(id: u32, name: &str) -> IrNode {
        let mut properties = BTreeMap::new();
        properties.insert("position".into(), IrValue::Vec3([0.0, 0.0, 0.0]));
        IrNode {
            id: NodeId::new(id, 1).unwrap(),
            name: name.into(),
            class_name: "Node3D".into(),
            parent: None,
            instance_scene: None,
            properties,
            groups: Vec::new(),
        }
    }

    fn call_ast_reference(
        vm: &mut GdVm,
        method: &str,
        args: &[IrValue],
        node: &mut IrNode,
    ) -> Result<VmExecutionResult, VmError> {
        if !node.properties.contains_key("position") {
            node.properties
                .insert("position".into(), IrValue::Vec3([0.0, 0.0, 0.0]));
        }
        for (k, v) in &node.properties {
            set_map_value(&mut vm.member_vars, k, v.clone());
        }
        vm.bound_node = Some(node.clone());
        let func = vm.resolve_function(method).expect("func exists");
        let mut locals = bind_function_args(&func, args);
        let mut local_types = BTreeMap::new();
        let mut ctx = ExecutionContext::new(vm.max_step_budget, method, func.is_static);
        let out = vm.execute_block_suspendable(&func.body, 0, &mut locals, &mut local_types, &mut ctx)?;
        sync_map_into(&vm.member_vars, &mut node.properties);
        if let Some(bound) = &mut vm.bound_node {
            sync_map_into(&vm.member_vars, &mut bound.properties);
        }
        match out {
            BlockOutcome::Completed(ret_val) => Ok(VmExecutionResult {
                return_value: ret_val,
                emitted_signals: ctx.emitted_signals,
                logs: ctx.logs,
                steps_executed: ctx.steps,
            }),
            BlockOutcome::Suspended { .. } => Ok(VmExecutionResult::default()),
        }
    }

    #[test]
    fn slot_vm_matches_ast_semantics_and_steps_exactly() {
        let src = r#"
extends Node
const SCALE: float = 2.5
var acc: float = 0.0
var count: int = 0
var pos: Vector3 = Vector3(1.0, 2.0, 3.0)

func compute(n: int, dt: float) -> float:
    var total: float = 0.0
    for i in range(0, n):
        var s := sin(i * dt) * SCALE
        total += clamp(s, -1.5, 1.5)
    var k: int = 0
    while k < 4:
        if k == 1:
            total += 0.25
        elif k == 2:
            total -= 0.1
        else:
            total += 0.05
        k += 1
    pos.x += dt * 10.0
    acc = total
    count += 1
    var i = 3.5
    return total + pos.x + i
"#;
        let mut fast_vm = GdVm::from_source(src).unwrap();
        let mut ast_vm = GdVm::from_source(src).unwrap();
        let mut fast_node = make_node(10, "Fast");
        let mut ast_node = make_node(10, "Fast");
        let args = [IrValue::I64(12), IrValue::F64(0.1)];

        for _ in 0..3 {
            let fr = fast_vm.call_method("compute", &args, &mut fast_node).unwrap();
            let ar = call_ast_reference(&mut ast_vm, "compute", &args, &mut ast_node).unwrap();
            assert_eq!(fr.return_value, ar.return_value);
            assert_eq!(fr.steps_executed, ar.steps_executed);
            assert_eq!(fast_node.properties, ast_node.properties);
            assert_eq!(fast_vm.member_vars, ast_vm.member_vars);
            assert_eq!(fast_vm.bound_node, ast_vm.bound_node);
        }

        // Confirm node.properties override wins on steady-state ticks without full clone.
        fast_node.properties.insert("count".into(), IrValue::I64(41));
        ast_node.properties.insert("count".into(), IrValue::I64(41));
        let fr = fast_vm.call_method("compute", &args, &mut fast_node).unwrap();
        let ar = call_ast_reference(&mut ast_vm, "compute", &args, &mut ast_node).unwrap();
        assert_eq!(fr, ar);
        assert_eq!(fast_node.properties.get("count"), Some(&IrValue::I64(42)));
        assert_eq!(fast_vm.member_vars.get("count"), Some(&IrValue::I64(42)));
        assert_eq!(
            fast_vm
                .bound_node
                .as_ref()
                .and_then(|b| b.properties.get("count")),
            Some(&IrValue::I64(42))
        );
    }

    #[test]
    fn slot_vm_errors_and_fallbacks_match_ast() {
        let src = r#"
extends Node
const LIMIT: int = 10
var value: int = 5

func div_by_zero(x: int) -> int:
    return 100 / x

func mutate_const() -> void:
    LIMIT = 20

func spin(n: int) -> int:
    var s: int = 0
    for i in range(0, n):
        s += i
    return s

func return_empty() -> void:
    var x: int = 1
    return

static func add_static(a: int, b: int) -> int:
    return a + b

func shadow_after_member() -> int:
    value = 9
    var value: int = 4
    return value
"#;
        let mut fast_vm = GdVm::from_source(src).unwrap();
        let mut ast_vm = GdVm::from_source(src).unwrap();
        let mut n_fast = make_node(1, "A");
        let mut n_ast = make_node(1, "A");

        assert_eq!(
            fast_vm.call_method("div_by_zero", &[IrValue::I64(0)], &mut n_fast),
            Err(VmError::DivisionByZero)
        );
        assert!(matches!(
            fast_vm.call_method("mutate_const", &[], &mut n_fast),
            Err(VmError::TypeError { .. })
        ));
        fast_vm.max_step_budget = 5;
        ast_vm.max_step_budget = 5;
        assert_eq!(
            fast_vm.call_method("spin", &[IrValue::I64(10)], &mut n_fast),
            call_ast_reference(&mut ast_vm, "spin", &[IrValue::I64(10)], &mut n_ast)
        );
        fast_vm.max_step_budget = 100;
        ast_vm.max_step_budget = 100;
        assert_eq!(
            fast_vm.call_method("return_empty", &[], &mut n_fast).unwrap().return_value,
            call_ast_reference(&mut ast_vm, "return_empty", &[], &mut n_ast)
                .unwrap()
                .return_value
        );
        assert_eq!(
            fast_vm
                .call_static_method("add_static", &[IrValue::I64(7), IrValue::I64(35)])
                .unwrap()
                .return_value,
            Some(IrValue::I64(42))
        );
        let sh_fast = fast_vm
            .call_method("shadow_after_member", &[], &mut n_fast)
            .unwrap();
        let sh_ast =
            call_ast_reference(&mut ast_vm, "shadow_after_member", &[], &mut n_ast).unwrap();
        assert_eq!(sh_fast.return_value, sh_ast.return_value);
        assert_eq!(n_fast.properties.get("value"), n_ast.properties.get("value"));
    }

    #[test]
    fn slot_vm_respects_live_var_types_and_constants_mutation() {
        let src = r#"
extends Node
const BONUS: int = 3
var score: int = 1

func bump(x: int) -> int:
    score = x + BONUS
    return score
"#;
        let mut vm = GdVm::from_source(src).unwrap();
        let mut node = make_node(2, "Live");
        assert_eq!(
            vm.call_method("bump", &[IrValue::I64(4)], &mut node)
                .unwrap()
                .return_value,
            Some(IrValue::I64(7))
        );
        // Mutating a public constant or var_types entry invalidates cleanly.
        vm.constants.insert("BONUS".into(), IrValue::I64(10));
        assert_eq!(
            vm.call_method("bump", &[IrValue::I64(4)], &mut node)
                .unwrap()
                .return_value,
            Some(IrValue::I64(14))
        );
        vm.var_types.insert("score".into(), GdType::Float);
        assert_eq!(
            vm.call_method("bump", &[IrValue::I64(4)], &mut node)
                .unwrap()
                .return_value,
            Some(IrValue::F64(14.0))
        );
    }

    #[test]
    fn slot_vm_for_mutation_of_loop_var_does_not_corrupt_iteration() {
        let src = r#"
extends Node
func loop_mut(n: int) -> int:
    var sum: int = 0
    for i in range(0, n):
        sum += i
        i = 999
    return sum
"#;
        let mut fast_vm = GdVm::from_source(src).unwrap();
        let mut ast_vm = GdVm::from_source(src).unwrap();
        let mut nf = make_node(3, "F");
        let mut na = make_node(3, "F");
        assert_eq!(
            fast_vm
                .call_method("loop_mut", &[IrValue::I64(5)], &mut nf)
                .unwrap(),
            call_ast_reference(&mut ast_vm, "loop_mut", &[IrValue::I64(5)], &mut na).unwrap()
        );
    }

    #[test]
    fn slot_vm_codex_review_regressions() {
        // 1. Node override synced to member_vars even when written slot equals loaded override.
        let src_ov = r#"
extends Node
var value = 1
func assign_ten() -> void:
    value = 10
"#;
        let mut vm = GdVm::from_source(src_ov).unwrap();
        let mut node = make_node(1, "N");
        vm.call_method("assign_ten", &[], &mut node).unwrap();
        node.properties.insert("value".into(), IrValue::I64(10));
        vm.member_vars.insert("value".into(), IrValue::I64(1));
        vm.call_method("assign_ten", &[], &mut node).unwrap();
        assert_eq!(vm.member_vars.get("value"), Some(&IrValue::I64(10)));

        // 2. Conditional shadow of untyped member matches AST interpreter when branch is false.
        let src_sh = r#"
extends Node
var value = 7
func test_shadow(flag: bool):
    if flag:
        var value = 3
    return value
"#;
        let mut vm_fast = GdVm::from_source(src_sh).unwrap();
        let mut vm_ast = GdVm::from_source(src_sh).unwrap();
        let mut nf = make_node(2, "S");
        let mut na = make_node(2, "S");
        assert_eq!(
            vm_fast.call_method("test_shadow", &[IrValue::Bool(false)], &mut nf).unwrap().return_value,
            Some(IrValue::I64(7))
        );
        assert_eq!(
            vm_fast.call_method("test_shadow", &[IrValue::Bool(false)], &mut nf).unwrap(),
            call_ast_reference(&mut vm_ast, "test_shadow", &[IrValue::Bool(false)], &mut na).unwrap()
        );

        // 3. Replacing a constant with a different type invalidates bytecode coercion omission.
        let src_c = r#"
extends Node
const BONUS = 2
func get_bonus() -> int:
    var x: int = BONUS
    return x
"#;
        let mut vmc = GdVm::from_source(src_c).unwrap();
        let mut nc = make_node(3, "C");
        assert_eq!(vmc.call_method("get_bonus", &[], &mut nc).unwrap().return_value, Some(IrValue::I64(2)));
        vmc.constants.insert("BONUS".into(), IrValue::F64(1.5));
        assert_eq!(vmc.call_method("get_bonus", &[], &mut nc).unwrap().return_value, Some(IrValue::I64(1)));

        // 4. Completed member write preserved when execution subsequently errors (div by zero).
        let src_err = r#"
extends Node
var value = 0
func write_then_fail() -> int:
    value = 9
    return 1 / 0
"#;
        let mut vme = GdVm::from_source(src_err).unwrap();
        let mut ne = make_node(4, "E");
        assert!(vme.call_method("write_then_fail", &[], &mut ne).is_err());
        assert_eq!(vme.member_vars.get("value"), Some(&IrValue::I64(9)));
        assert_eq!(ne.properties.get("value"), Some(&IrValue::I64(9)));
    }

    #[test]
    fn wrapping_i64_arithmetic_and_div_by_zero_parity_bytecode_and_ast() {
        let src = r#"
extends Node

func do_add(a: int, b: int) -> int:
    return a + b

func do_sub(a: int, b: int) -> int:
    return a - b

func do_mul(a: int, b: int) -> int:
    return a * b

func do_div(a: int, b: int) -> int:
    return a / b

func do_mod(a: int, b: int) -> int:
    return a % b

func do_neg(a: int) -> int:
    return -a

func do_absi(a: int) -> int:
    return absi(a)
"#;
        let mut fast_vm = GdVm::from_source(src).unwrap();
        let mut ast_vm = GdVm::from_source(src).unwrap();
        let mut nf = make_node(10, "FastMath");
        let mut na = make_node(10, "AstMath");

        let cases: &[(&str, &[IrValue], IrValue)] = &[
            (
                "do_div",
                &[IrValue::I64(i64::MIN), IrValue::I64(-1)],
                IrValue::I64(i64::MIN),
            ),
            (
                "do_mod",
                &[IrValue::I64(i64::MIN), IrValue::I64(-1)],
                IrValue::I64(0),
            ),
            (
                "do_add",
                &[IrValue::I64(i64::MAX), IrValue::I64(1)],
                IrValue::I64(i64::MIN),
            ),
            (
                "do_sub",
                &[IrValue::I64(i64::MIN), IrValue::I64(1)],
                IrValue::I64(i64::MAX),
            ),
            (
                "do_mul",
                &[IrValue::I64(i64::MAX), IrValue::I64(2)],
                IrValue::I64(-2),
            ),
            (
                "do_neg",
                &[IrValue::I64(i64::MIN)],
                IrValue::I64(i64::MIN),
            ),
            (
                "do_absi",
                &[IrValue::I64(i64::MIN)],
                IrValue::I64(i64::MIN),
            ),
        ];

        for &(func, args, ref expected) in cases {
            let fast_res = fast_vm.call_method(func, args, &mut nf).unwrap();
            let ast_res = call_ast_reference(&mut ast_vm, func, args, &mut na).unwrap();
            assert_eq!(
                fast_res.return_value.as_ref(),
                Some(expected),
                "bytecode {func}({args:?}) mismatch"
            );
            assert_eq!(
                ast_res.return_value.as_ref(),
                Some(expected),
                "AST {func}({args:?}) mismatch"
            );
        }

        // Division and modulo by zero still return VmError::DivisionByZero on both VMs.
        for func in ["do_div", "do_mod"] {
            for lhs in [1_i64, i64::MIN] {
                let args = [IrValue::I64(lhs), IrValue::I64(0)];
                assert_eq!(
                    fast_vm.call_method(func, &args, &mut nf),
                    Err(VmError::DivisionByZero),
                    "bytecode {func}({lhs}, 0)"
                );
                assert_eq!(
                    call_ast_reference(&mut ast_vm, func, &args, &mut na),
                    Err(VmError::DivisionByZero),
                    "AST {func}({lhs}, 0)"
                );
            }
        }

        // Direct coverage of eval_slot_bin for all wrapping i64 operators.
        assert_eq!(
            eval_slot_bin(SlotVal::I64(i64::MAX), SlotVal::I64(1), FastBinOp::Add),
            Ok(SlotVal::I64(i64::MIN))
        );
        assert_eq!(
            eval_slot_bin(SlotVal::I64(i64::MIN), SlotVal::I64(1), FastBinOp::Sub),
            Ok(SlotVal::I64(i64::MAX))
        );
        assert_eq!(
            eval_slot_bin(SlotVal::I64(i64::MAX), SlotVal::I64(2), FastBinOp::Mul),
            Ok(SlotVal::I64(-2))
        );
        assert_eq!(
            eval_slot_bin(SlotVal::I64(i64::MIN), SlotVal::I64(-1), FastBinOp::Div),
            Ok(SlotVal::I64(i64::MIN))
        );
        assert_eq!(
            eval_slot_bin(SlotVal::I64(i64::MIN), SlotVal::I64(-1), FastBinOp::Mod),
            Ok(SlotVal::I64(0))
        );
        assert_eq!(
            eval_slot_bin(SlotVal::I64(1), SlotVal::I64(0), FastBinOp::Div),
            Err(VmError::DivisionByZero)
        );
        assert_eq!(
            eval_slot_bin(SlotVal::I64(1), SlotVal::I64(0), FastBinOp::Mod),
            Err(VmError::DivisionByZero)
        );
    }

    #[test]
    fn vm_array_sort_min_max_and_resize_guard_regressions() {
        let src = r#"
extends Node
var words = ["delta", "alpha", "charlie", "bravo"]
var nums = [3.0, 1.0, 2.0]
var mixed = ["b", 2, "a", 1.5, false, null]
var buf = [1, 2, 3]

func sort_words():
    words.sort()
    return [words.min(), words.max()]

func sort_with_nan(n):
    nums.append(n)
    nums.append(n)
    nums.sort()
    return [nums.min(), nums.max()]

func sort_mixed():
    mixed.sort()
    return [mixed.min(), mixed.max()]

func try_resize(n):
    return buf.resize(n)
"#;
        let mut vm = GdVm::from_source(src).unwrap();
        let mut node = make_node(11, "ArrGuard");

        let word_mm = vm.call_method("sort_words", &[], &mut node).unwrap();
        assert_eq!(
            vm.member_vars.get("words"),
            Some(&IrValue::Array(vec![
                IrValue::String("alpha".into()),
                IrValue::String("bravo".into()),
                IrValue::String("charlie".into()),
                IrValue::String("delta".into()),
            ]))
        );
        assert_eq!(
            word_mm.return_value,
            Some(IrValue::Array(vec![
                IrValue::String("alpha".into()),
                IrValue::String("delta".into()),
            ]))
        );

        let nan_mm = vm
            .call_method("sort_with_nan", &[IrValue::F64(f64::NAN)], &mut node)
            .unwrap();
        let Some(IrValue::Array(mm_items)) = nan_mm.return_value else {
            panic!("expected [min, max] array");
        };
        assert_eq!(mm_items[0], IrValue::F64(1.0));
        assert!(matches!(mm_items[1], IrValue::F64(v) if v.is_nan()));

        let mixed_mm = vm.call_method("sort_mixed", &[], &mut node).unwrap();
        assert_eq!(
            vm.member_vars.get("mixed"),
            Some(&IrValue::Array(vec![
                IrValue::Nil,
                IrValue::Bool(false),
                IrValue::F64(1.5),
                IrValue::I64(2),
                IrValue::String("a".into()),
                IrValue::String("b".into()),
            ]))
        );
        assert_eq!(
            mixed_mm.return_value,
            Some(IrValue::Array(vec![
                IrValue::Nil,
                IrValue::String("b".into()),
            ]))
        );

        // Resize rejection returns VmError::TypeError and leaves `buf` intact.
        for bad in [
            IrValue::I64(1_i64 << 40),
            IrValue::I64(-1),
            IrValue::I64((crate::builtins_catalog::MAX_ARRAY_RESIZE_LEN as i64) + 1),
        ] {
            assert!(
                matches!(
                    vm.call_method("try_resize", std::slice::from_ref(&bad), &mut node),
                    Err(VmError::TypeError { .. })
                ),
                "expected VmError::TypeError for resize({bad:?})"
            );
            assert_eq!(
                vm.member_vars.get("buf"),
                Some(&IrValue::Array(vec![
                    IrValue::I64(1),
                    IrValue::I64(2),
                    IrValue::I64(3),
                ]))
            );
        }
    }

    fn make_expr_tokens(target_tokens: usize) -> String {
        assert!(target_tokens >= 8 && target_tokens.is_multiple_of(4));
        let blocks = (target_tokens - 4) / 4;
        let mut s = String::with_capacity(blocks * 10 + 16);
        s.push('1');
        for i in 0..blocks {
            match i % 4 {
                0 => s.push_str(" + a * 2"),
                1 => s.push_str(" - b / 3"),
                2 => s.push_str(" + obj.x"),
                _ => s.push_str(" - c % 5"),
            }
        }
        s.push_str(" + d == 0");
        s
    }

    fn make_realistic_gdscript_module() -> String {
        let mut src = String::from(
            r#"class_name PlayerController
extends CharacterBody3D

const GRAVITY = 9.81
const MAX_SPEED = 14.0
@export var speed: float = 8.0
@export var hp: int = 100
@onready var cam = $CameraRig/Camera3D
signal damaged(amount, source)

"#,
        );
        for i in 0..16 {
            src.push_str(&format!(
                r#"func compute_step_{i}(delta, accel, friction, boost):
    var vel = speed * delta + accel * delta * 0.5
    if vel > MAX_SPEED and not (friction <= 0.0):
        vel = clamp(vel - friction * delta, 0.0, MAX_SPEED)
    elif boost > 0.0 or vel < -MAX_SPEED:
        vel = vel + boost * 1.5 - GRAVITY * delta
    var scores = [10, 20, 30, 40]
    var total = scores[0] + scores[1] * 2 - scores[2] / 2 + scores[3] % 7
    var info = {{"vel": vel, "total": total, "ok": vel != 0.0}}
    var tag = "player_" + str(i)
    return total + int(vel * 10.0) + tag.length()

"#
            ));
        }
        src
    }

    #[test]
    fn bench_pratt_parser_release() {
        use std::hint::black_box;
        use std::time::Instant;

        let e200 = make_expr_tokens(200);
        let e1000 = make_expr_tokens(1_000);
        let e4000 = make_expr_tokens(4_000);
        let realistic = make_realistic_gdscript_module();

        let (iters_small, iters_large) = if cfg!(debug_assertions) {
            (2usize, 1usize)
        } else {
            (40usize, 15usize)
        };

        fn measure(label: &str, iters: usize, mut f: impl FnMut() -> usize) {
            // Warmup
            let mut acc = black_box(f());
            let mut samples = Vec::with_capacity(iters);
            for _ in 0..iters {
                let t0 = Instant::now();
                acc = acc.wrapping_add(black_box(f()));
                samples.push(t0.elapsed().as_nanos() as f64 / 1_000.0);
            }
            samples.sort_by(|a, b| a.total_cmp(b));
            let min = samples[0];
            let p50 = samples[samples.len() / 2];
            let p99 = samples[(samples.len() * 99) / 100];
            eprintln!(
                "[gdscript-parse-bench] {label}: min={min:.2} us, p50={p50:.2} us, p99={p99:.2} us (iters={iters}, acc={acc})"
            );
        }

        measure("expr_200_tokens", iters_small, || {
            let expr = parse_expression(black_box(&e200)).unwrap();
            usize::from(matches!(expr, Expr::Binary { .. }))
        });
        measure("expr_1000_tokens", iters_small, || {
            let expr = parse_expression(black_box(&e1000)).unwrap();
            usize::from(matches!(expr, Expr::Binary { .. }))
        });
        measure("expr_4000_tokens", iters_large, || {
            let expr = parse_expression(black_box(&e4000)).unwrap();
            usize::from(matches!(expr, Expr::Binary { .. }))
        });
        measure("realistic_module_from_source", iters_small, || {
            let vm = GdVm::from_source(black_box(&realistic)).unwrap();
            vm.functions.len()
        });
    }

    #[test]
    fn vm_utf8_string_builtins_and_repeat_oom_guard() {
        let src = r#"
extends Node

func run_utf8():
    var a = "héllo".left(2)
    var b = "日本語".substr(0, 1)
    var c = "🎮🚀".right(1)
    var d = "héllo".find("l")
    var e = "héllo".rfind("l")
    var f = "héllo".length()
    var g = len("🎮🚀")
    var h = "héllo".left(-1)
    var i = "héllo".right(-2)
    return [a, b, c, d, e, f, g, h, i]

func repeat_oom():
    return "a".repeat(1000000000)

func repeat_ok():
    return "hé".repeat(3)
"#;
        let mut vm = GdVm::from_source(src).unwrap();
        let mut node = make_node(201, "Utf8Strings");

        let res = vm.call_method("run_utf8", &[], &mut node).unwrap();
        assert_eq!(
            res.return_value,
            Some(IrValue::Array(vec![
                IrValue::String("hé".into()),
                IrValue::String("日".into()),
                IrValue::String("🚀".into()),
                IrValue::I64(2),
                IrValue::I64(3),
                IrValue::I64(5),
                IrValue::I64(2),
                IrValue::String("héll".into()),
                IrValue::String("llo".into()),
            ]))
        );

        let oom_err = vm.call_method("repeat_oom", &[], &mut node).unwrap_err();
        assert!(
            matches!(oom_err, VmError::TypeError { ref message } if message.contains("exceeds maximum")),
            "expected String.repeat OOM guard TypeError, got {oom_err:?}"
        );

        let ok_rep = vm.call_method("repeat_ok", &[], &mut node).unwrap();
        assert_eq!(ok_rep.return_value, Some(IrValue::String("héhéhé".into())));
    }

    #[test]
    fn parser_rejects_deep_nesting_without_stack_overflow() {
        let deep_brackets = format!("{}{}{}", "[".repeat(1_024), "1", "]".repeat(1_024));
        let deep_parens = format!("{}{}{}", "(".repeat(1_024), "1", ")".repeat(1_024));
        let deep_not = format!("{}true", "not ".repeat(1_024));
        let deep_bang = format!("{}true", "!".repeat(1_024));
        let deep_neg = format!("{}1", "-".repeat(1_024));
        let deep_await = format!("{}1", "await ".repeat(1_024));
        let mut deep_dict = String::from("1");
        for _ in 0..1_024 {
            deep_dict = format!("{{\"k\":{deep_dict}}}");
        }

        for (label, expr) in [
            ("1024-deep brackets", &deep_brackets),
            ("1024-deep parens", &deep_parens),
            ("1024-deep not", &deep_not),
            ("1024-deep bang", &deep_bang),
            ("1024-deep unary neg", &deep_neg),
            ("1024-deep await", &deep_await),
            ("1024-deep dict", &deep_dict),
        ] {
            let err = parse_expression(expr).unwrap_err();
            assert!(
                matches!(err, VmError::ParseError { ref message } if message.contains("depth")),
                "{label}: expected ParseError mentioning depth, got {err:?}"
            );
        }

        // Full module compilation also rejects 1024-deep expression cleanly.
        let src = format!("extends Node\nfunc f():\n    return {deep_parens}\n");
        let vm_err = GdVm::from_source(&src).unwrap_err();
        assert!(matches!(vm_err, VmError::ParseError { .. }));

        // Reasonable nesting within MAX_PARSE_DEPTH succeeds.
        let ok_parens = format!("{}{}{}", "(".repeat(32), "42", ")".repeat(32));
        assert_eq!(
            parse_expression(&ok_parens).unwrap(),
            Expr::Literal(IrValue::I64(42))
        );
    }

    #[test]
    fn vm_call_depth_guard_stops_infinite_recursion_cleanly() {
        let src = r#"
class_name RecTest
extends Node

func inf():
    return inf()

func ping(n):
    return pong(n + 1)

func pong(n):
    return ping(n + 1)

func fact(n):
    if n <= 1:
        return 1
    return n * fact(n - 1)

static func static_inf():
    return RecTest.static_inf()
"#;
        let mut vm = GdVm::from_source(src).unwrap();
        let mut node = make_node(202, "RecGuard");

        // Direct infinite recursion returns CallDepthExceeded.
        assert_eq!(
            vm.call_method("inf", &[], &mut node),
            Err(VmError::CallDepthExceeded {
                max_depth: MAX_CALL_DEPTH,
            })
        );

        // Mutual infinite recursion returns CallDepthExceeded.
        assert_eq!(
            vm.call_method("ping", &[IrValue::I64(0)], &mut node),
            Err(VmError::CallDepthExceeded {
                max_depth: MAX_CALL_DEPTH,
            })
        );

        // Recursive static ClassRef call also respects MAX_CALL_DEPTH.
        assert_eq!(
            vm.call_static_method("static_inf", &[]),
            Err(VmError::CallDepthExceeded {
                max_depth: MAX_CALL_DEPTH,
            })
        );

        // Valid bounded recursion below MAX_CALL_DEPTH succeeds.
        let res = vm.call_method("fact", &[IrValue::I64(10)], &mut node).unwrap();
        assert_eq!(res.return_value, Some(IrValue::I64(3_628_800)));
    }

    #[test]
    fn pratt_parser_precedence_associativity_and_gdscript_constructs() {
        // Left-associativity for subtraction and division.
        let src = r#"
extends Node
func calc():
    var a = 10 - 3 - 2
    var b = 20 / 4 / 2
    var c = 2 + 3 * 4 - 6 / 2
    var d = not false and true
    var e = not 1 == 2
    var f = -5 + 8
    var g = [1, 2, 3].map(func(x): return x * 10)
    var h = [1, 2, 3, 4].reduce(func(acc, x): return acc + x, 0)
    return [a, b, c, d, e, f, g, h]
"#;
        let mut vm = GdVm::from_source(src).unwrap();
        let mut node = make_node(203, "PrattParity");
        let res = vm.call_method("calc", &[], &mut node).unwrap();
        assert_eq!(
            res.return_value,
            Some(IrValue::Array(vec![
                IrValue::I64(5),
                IrValue::I64(2),
                IrValue::I64(11),
                IrValue::Bool(true),
                IrValue::Bool(true),
                IrValue::I64(3),
                IrValue::Array(vec![
                    IrValue::I64(10),
                    IrValue::I64(20),
                    IrValue::I64(30),
                ]),
                IrValue::I64(10),
            ]))
        );

        // NodePath shorthand + postfix property/method chains + i64::MIN literal + sci notation.
        assert_eq!(
            parse_expression("$Player/Camera3D.position").unwrap(),
            Expr::PropAccess {
                base: Box::new(Expr::Call {
                    func_name: "get_node".into(),
                    args: vec![Expr::Literal(IrValue::String("Player/Camera3D".into()))],
                }),
                prop: "position".into(),
            }
        );
        assert_eq!(
            parse_expression("$\"UI/Health Bar\".value").unwrap(),
            Expr::PropAccess {
                base: Box::new(Expr::Call {
                    func_name: "get_node".into(),
                    args: vec![Expr::Literal(IrValue::String("UI/Health Bar".into()))],
                }),
                prop: "value".into(),
            }
        );
        assert_eq!(
            parse_expression("-9223372036854775808").unwrap(),
            Expr::Literal(IrValue::I64(i64::MIN))
        );
        assert_eq!(
            parse_expression("1.5e-3").unwrap(),
            Expr::Literal(IrValue::F64(1.5e-3))
        );
        assert_eq!(
            parse_expression("super.ready(1)").unwrap(),
            Expr::SuperCall {
                method: Some("ready".into()),
                args: vec![Expr::Literal(IrValue::I64(1))],
            }
        );
    }

    #[test]
    fn qualified_static_call_dispatches_to_user_function_over_builtin() {
        let src = r#"
class_name C
extends Node
static func len():
    return 42
static func rec(n):
    if n <= 0:
        return 0
    return 1 + C.rec(n - 1)
static func inf():
    return C.inf()
func test_call():
    return [C.len(), C.rec(5)]
"#;
        let mut vm = GdVm::from_source(src).unwrap();
        let mut node = make_node(204, "StaticBuiltinShadow");
        let res = vm.call_method("test_call", &[], &mut node).unwrap();
        assert_eq!(
            res.return_value,
            Some(IrValue::Array(vec![IrValue::I64(42), IrValue::I64(5)]))
        );
        let err = vm.call_static_method("inf", &[]).unwrap_err();
        assert!(matches!(err, VmError::CallDepthExceeded { .. }));
    }

    #[test]
    fn pratt_parser_supports_unicode_identifiers() {
        let src = r#"
extends Node
func 計算(値):
    return 値 + 1
func test_unicode():
    var café = 1
    var 体力 = 40
    return café + 計算(体力)
"#;
        let mut vm = GdVm::from_source(src).unwrap();
        let mut node = make_node(205, "UnicodeIdent");
        let res = vm.call_method("test_unicode", &[], &mut node).unwrap();
        assert_eq!(res.return_value, Some(IrValue::I64(42)));
        assert_eq!(
            parse_expression("obj.café").unwrap(),
            Expr::PropAccess {
                base: Box::new(Expr::Var("obj".into())),
                prop: "café".into(),
            }
        );
    }

    #[test]
    fn pratt_parser_accepts_trailing_dot_floats_and_preserves_member_access() {
        let src = r#"
extends Node
const ONE = 1.
func test_floats():
    return [1., 0., 1.e3, 1.E-2, 1. + 2., ONE]
"#;
        let mut vm = GdVm::from_source(src).unwrap();
        let mut node = make_node(206, "TrailingDotFloat");
        let res = vm.call_method("test_floats", &[], &mut node).unwrap();
        assert_eq!(
            res.return_value,
            Some(IrValue::Array(vec![
                IrValue::F64(1.0),
                IrValue::F64(0.0),
                IrValue::F64(1000.0),
                IrValue::F64(0.01),
                IrValue::F64(3.0),
                IrValue::F64(1.0),
            ]))
        );
        assert_eq!(
            parse_expression("1.abs()").unwrap(),
            Expr::MethodCall {
                target: Box::new(Expr::Literal(IrValue::I64(1))),
                method: "abs".into(),
                args: vec![],
            }
        );
        assert_eq!(
            parse_expression("1.exp()").unwrap(),
            Expr::MethodCall {
                target: Box::new(Expr::Literal(IrValue::I64(1))),
                method: "exp".into(),
                args: vec![],
            }
        );
        assert_eq!(
            parse_expression("1.café").unwrap(),
            Expr::PropAccess {
                base: Box::new(Expr::Literal(IrValue::I64(1))),
                prop: "café".into(),
            }
        );
        assert_eq!(
            parse_expression("1.体力").unwrap(),
            Expr::PropAccess {
                base: Box::new(Expr::Literal(IrValue::I64(1))),
                prop: "体力".into(),
            }
        );
    }
}
