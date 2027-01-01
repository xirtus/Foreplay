//! Zero-compile TypeScript / JavaScript component runner (`QuickJsComponentRunner`).
//!
//! Evaluates TypeScript/JavaScript game component scripts with bounded execution budgets,
//! mutating `foreplay_ir::IrNode` properties, dispatching lifecycle methods (`onReady`,
//! `onUpdate`, `onPhysicsUpdate`), and integrating with 3JSE feel tuning knobs.
//!
//! Mirrors Godot / QuickJS component evaluation patterns in pure safe Rust.

use crate::godot_ts_api::{GodotTsHost, TsRpcConfig, parse_handle_value, parse_rpc_decorator_args};
use foreplay_ir::{IrNode, IrValue};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::sync::Arc;

pub const DEFAULT_STEP_BUDGET: usize = 10_000;
pub const MAX_PARSE_DEPTH: usize = 128;
pub const MAX_CALL_DEPTH: usize = 64;

/// Errors produced during TypeScript/JavaScript evaluation.
#[derive(Clone, PartialEq, Eq, Debug, thiserror::Error, Serialize, Deserialize)]
pub enum JsEvalError {
    #[error("execution budget exceeded: maximum {budget} steps allowed")]
    BudgetExceeded { budget: usize },
    #[error("variable '{name}' not found")]
    VariableNotFound { name: String },
    #[error("method '{name}' not found")]
    MethodNotFound { name: String },
    #[error("type error: {message}")]
    TypeError { message: String },
    #[error("division by zero")]
    DivisionByZero,
    #[error("syntax parse error: {message}")]
    ParseError { message: String },
    #[error("call stack depth exceeded: maximum {limit} frames allowed")]
    CallDepthExceeded { limit: usize },
}

/// Execution outcome of a JS/TS function invocation.
#[derive(Clone, PartialEq, Debug, Default, Serialize, Deserialize)]
pub struct JsExecutionResult {
    pub return_value: Option<IrValue>,
    pub logs: Vec<String>,
    pub steps_executed: usize,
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
    Property { base: Box<Expr>, prop: String },
    Index { base: Box<Expr>, index: Box<Expr> },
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
pub enum Expr {
    Literal(IrValue),
    Identifier(String),
    Unary {
        op: UnaryOp,
        expr: Box<Expr>,
    },
    Binary {
        left: Box<Expr>,
        op: BinOp,
        right: Box<Expr>,
    },
    PropertyAccess {
        base: Box<Expr>,
        prop: String,
    },
    IndexAccess {
        base: Box<Expr>,
        index: Box<Expr>,
    },
    Call {
        callee: String,
        args: Vec<Expr>,
    },
    MethodCall {
        base: Box<Expr>,
        method: String,
        args: Vec<Expr>,
    },
    Array(Vec<Expr>),
    Object(Vec<(String, Expr)>),
}

#[derive(Clone, PartialEq, Debug)]
pub enum Stmt {
    VarDecl {
        name: String,
        init: Option<Expr>,
    },
    Assign {
        target: AssignTarget,
        op: AssignOp,
        value: Expr,
    },
    Expr(Expr),
    If {
        condition: Expr,
        then_branch: Vec<Stmt>,
        else_branch: Option<Vec<Stmt>>,
    },
    While {
        condition: Expr,
        body: Vec<Stmt>,
    },
    For {
        init: Option<Box<Stmt>>,
        condition: Option<Expr>,
        step: Option<Box<Stmt>>,
        body: Vec<Stmt>,
    },
    Return(Option<Expr>),
}

#[derive(Clone, PartialEq, Debug)]
pub struct JsFunction {
    pub name: String,
    pub params: Vec<String>,
    pub body: Vec<Stmt>,
    pub rpc_config: Option<TsRpcConfig>,
}

/// Zero-compile TypeScript / JavaScript component runner.
#[derive(Clone, PartialEq, Debug)]
pub struct QuickJsComponentRunner {
    pub module_name: String,
    pub script_source: String,
    pub step_budget: usize,
    pub instance_state: BTreeMap<String, IrValue>,
    pub functions: BTreeMap<String, Arc<JsFunction>>,
    pub host: GodotTsHost,
    slot_cache: SlotBytecodeCache,
}

impl QuickJsComponentRunner {
    /// Creates a new runner from TypeScript / JavaScript source code.
    pub fn from_source(module_name: impl Into<String>, source: &str) -> Result<Self, JsEvalError> {
        let module_name = module_name.into();
        let (functions, initial_state) = parse_ts_source(source)?;
        let mut host = GodotTsHost::new();
        for func in functions.values() {
            if let Some(cfg) = func.rpc_config {
                host.multiplayer.register_rpc(func.name.clone(), cfg);
            }
        }
        let slot_cache = SlotBytecodeCache::from_functions(&functions);

        Ok(Self {
            module_name,
            script_source: source.to_string(),
            step_budget: DEFAULT_STEP_BUDGET,
            instance_state: initial_state,
            functions,
            host,
            slot_cache,
        })
    }

    /// Sets the maximum execution step budget.
    pub fn with_step_budget(mut self, budget: usize) -> Self {
        self.step_budget = budget;
        self
    }

    /// Replaces the attached [`GodotTsHost`], preserving any `@rpc` decorators declared in this script.
    pub fn with_host(mut self, mut host: GodotTsHost) -> Self {
        for func in self.functions.values() {
            if let Some(cfg) = func.rpc_config {
                host.multiplayer
                    .rpc_configs
                    .entry(func.name.clone())
                    .or_insert(cfg);
            }
        }
        self.host = host;
        self
    }

    /// Returns a read-only reference to the attached [`GodotTsHost`].
    #[must_use]
    pub fn host(&self) -> &GodotTsHost {
        &self.host
    }

    /// Returns a mutable reference to the attached [`GodotTsHost`].
    pub fn host_mut(&mut self) -> &mut GodotTsHost {
        &mut self.host
    }

    /// Returns all `@rpc` configurations declared via decorators in this script.
    #[must_use]
    pub fn rpc_configs(&self) -> BTreeMap<String, TsRpcConfig> {
        self.functions
            .values()
            .filter_map(|f| f.rpc_config.map(|cfg| (f.name.clone(), cfg)))
            .collect()
    }

    /// Dispatches `onReady(node)` lifecycle hook if defined.
    pub fn call_on_ready(&mut self, node: &mut IrNode) -> Result<JsExecutionResult, JsEvalError> {
        let method = if self.functions.contains_key("onReady") {
            "onReady"
        } else if self.functions.contains_key("ready") {
            "ready"
        } else {
            return Ok(JsExecutionResult::default());
        };

        self.call_method(method, node, &[])
    }

    /// Dispatches `onUpdate(node, dt, feel)` lifecycle hook if defined.
    pub fn call_on_update(
        &mut self,
        node: &mut IrNode,
        dt: f64,
        feel: &BTreeMap<String, f64>,
    ) -> Result<JsExecutionResult, JsEvalError> {
        let method = if self.functions.contains_key("onUpdate") {
            "onUpdate"
        } else if self.functions.contains_key("update") {
            "update"
        } else if self.functions.contains_key("process") {
            "process"
        } else {
            return Ok(JsExecutionResult::default());
        };

        let feel_map = feel
            .iter()
            .map(|(k, &v)| (k.clone(), IrValue::F64(v)))
            .collect();
        let args = vec![IrValue::F64(dt), IrValue::Map(feel_map)];
        self.call_method(method, node, &args)
    }

    /// Dispatches `onPhysicsUpdate(node, dt)` lifecycle hook if defined.
    pub fn call_on_physics_update(
        &mut self,
        node: &mut IrNode,
        dt: f64,
    ) -> Result<JsExecutionResult, JsEvalError> {
        let method = if self.functions.contains_key("onPhysicsUpdate") {
            "onPhysicsUpdate"
        } else if self.functions.contains_key("physicsProcess") {
            "physicsProcess"
        } else if self.functions.contains_key("physics_process") {
            "physics_process"
        } else {
            return Ok(JsExecutionResult::default());
        };

        let args = vec![IrValue::F64(dt)];
        self.call_method(method, node, &args)
    }

    /// Dispatches `onReady(node)` against an external shared [`GodotTsHost`].
    pub fn call_on_ready_with_host(
        &mut self,
        node: &mut IrNode,
        host: &mut GodotTsHost,
    ) -> Result<JsExecutionResult, JsEvalError> {
        let method = if self.functions.contains_key("onReady") {
            "onReady"
        } else if self.functions.contains_key("ready") {
            "ready"
        } else {
            return Ok(JsExecutionResult::default());
        };
        self.call_method_with_host(method, node, &[], host)
    }

    /// Dispatches `onUpdate(node, dt, feel)` against an external shared [`GodotTsHost`].
    pub fn call_on_update_with_host(
        &mut self,
        node: &mut IrNode,
        dt: f64,
        feel: &BTreeMap<String, f64>,
        host: &mut GodotTsHost,
    ) -> Result<JsExecutionResult, JsEvalError> {
        let method = if self.functions.contains_key("onUpdate") {
            "onUpdate"
        } else if self.functions.contains_key("update") {
            "update"
        } else if self.functions.contains_key("process") {
            "process"
        } else {
            return Ok(JsExecutionResult::default());
        };
        let feel_map = feel
            .iter()
            .map(|(k, &v)| (k.clone(), IrValue::F64(v)))
            .collect();
        let args = vec![IrValue::F64(dt), IrValue::Map(feel_map)];
        self.call_method_with_host(method, node, &args, host)
    }

    /// Dispatches `onPhysicsUpdate(node, dt)` against an external shared [`GodotTsHost`].
    pub fn call_on_physics_update_with_host(
        &mut self,
        node: &mut IrNode,
        dt: f64,
        host: &mut GodotTsHost,
    ) -> Result<JsExecutionResult, JsEvalError> {
        let method = if self.functions.contains_key("onPhysicsUpdate") {
            "onPhysicsUpdate"
        } else if self.functions.contains_key("physicsProcess") {
            "physicsProcess"
        } else if self.functions.contains_key("physics_process") {
            "physics_process"
        } else {
            return Ok(JsExecutionResult::default());
        };
        let args = vec![IrValue::F64(dt)];
        self.call_method_with_host(method, node, &args, host)
    }

    /// Dispatches an arbitrary method on the component using the runner's attached [`GodotTsHost`].
    pub fn call_method(
        &mut self,
        method: &str,
        node: &mut IrNode,
        args: &[IrValue],
    ) -> Result<JsExecutionResult, JsEvalError> {
        // Fast path: when no callbacks are queued and `@rpc` decorators are already registered
        // on `self.host`, run the SlotVM directly without `std::mem::take(&mut self.host)`
        // (which would otherwise allocate and drop a throwaway `GodotTsHost::default()` per call).
        if self.host.pending_local_callbacks.is_empty()
            && self.slot_cache.rpc_fn_count == self.functions.len()
            && self.slot_cache.rpc_funcs.is_empty()
            && let Some(fast_res) = self.try_call_slot_method(method, node, args)
        {
            return fast_res;
        }
        let mut host = std::mem::take(&mut self.host);
        let result = self.call_method_with_host(method, node, args, &mut host);
        self.host = host;
        result
    }

    /// Dispatches an arbitrary method on the component against an explicit [`GodotTsHost`].
    pub fn call_method_with_host(
        &mut self,
        method: &str,
        node: &mut IrNode,
        args: &[IrValue],
        host: &mut GodotTsHost,
    ) -> Result<JsExecutionResult, JsEvalError> {
        // Ensure all script `@rpc` decorators are registered on the supplied host.
        if self.slot_cache.rpc_fn_count == self.functions.len() {
            for (name, cfg) in &self.slot_cache.rpc_funcs {
                host.multiplayer
                    .rpc_configs
                    .entry(name.clone())
                    .or_insert(*cfg);
            }
        } else {
            for func in self.functions.values() {
                if let Some(cfg) = func.rpc_config {
                    host.multiplayer
                        .rpc_configs
                        .entry(func.name.clone())
                        .or_insert(cfg);
                }
            }
        }

        if host.pending_local_callbacks.is_empty()
            && let Some(fast_res) = self.try_call_slot_method(method, node, args)
        {
            return fast_res;
        }

        let func =
            self.functions
                .get(method)
                .cloned()
                .ok_or_else(|| JsEvalError::MethodNotFound {
                    name: method.to_string(),
                })?;

        let mut exec = ExecutionContext {
            budget: self.step_budget,
            steps_taken: 0,
            call_depth: 0,
            locals: BTreeMap::new(),
            instance_state: self.instance_state.clone(),
            node_properties: node.properties.clone(),
            node_name: node.name.clone(),
            logs: Vec::new(),
            functions: &self.functions,
            host,
        };

        // Ensure "position" exists in node properties if accessed
        if !exec.node_properties.contains_key("position") {
            exec.node_properties
                .insert("position".into(), IrValue::Vec3([0.0, 0.0, 0.0]));
        }

        exec.bind_function_params(&func, args);
        let ret = exec.run_block(&func.body)?;
        exec.drain_pending_callbacks()?;

        // Synchronize back instance state & node properties
        self.instance_state = exec.instance_state;
        node.properties = exec.node_properties;

        Ok(JsExecutionResult {
            return_value: ret,
            logs: exec.logs,
            steps_executed: exec.steps_taken,
        })
    }

    /// Evaluates a standalone TS/JS expression against a node.
    pub fn eval_expression(&self, expr_str: &str, node: &IrNode) -> Result<IrValue, JsEvalError> {
        let expr = parse_expression(expr_str.trim().trim_end_matches(';'))?;
        let mut temp_host = self.host.clone();
        let mut exec = ExecutionContext {
            budget: self.step_budget,
            steps_taken: 0,
            call_depth: 0,
            locals: BTreeMap::new(),
            instance_state: self.instance_state.clone(),
            node_properties: node.properties.clone(),
            node_name: node.name.clone(),
            logs: Vec::new(),
            functions: &self.functions,
            host: &mut temp_host,
        };
        exec.eval_expr(&expr)
    }

    fn try_call_slot_method(
        &mut self,
        method: &str,
        node: &mut IrNode,
        args: &[IrValue],
    ) -> Option<Result<JsExecutionResult, JsEvalError>> {
        let fn_count = self.functions.len();
        let cache = &mut self.slot_cache;
        if cache.fn_count != fn_count {
            cache.compiled.clear();
            cache.fn_count = fn_count;
        }
        let func = self.functions.get(method)?;
        let cache_valid = cache
            .compiled
            .get(method)
            .is_some_and(|(cached_func, _)| Arc::ptr_eq(cached_func, func) || cached_func == func);
        if !cache_valid {
            let compiled = compile_slot_func(func).map(Arc::new);
            cache
                .compiled
                .insert(method.to_owned(), (Arc::clone(func), compiled));
        }
        let compiled = cache.compiled.get(method)?.1.as_deref()?;
        if !node.properties.contains_key("position") {
            node.properties
                .insert("position".into(), IrValue::Vec3([0.0, 0.0, 0.0]));
        }

        let scratch_len = compiled.total_slots;
        if cache.regs.len() < scratch_len {
            cache.regs.resize(scratch_len, SlotVal::Nil);
        }
        let regs = &mut cache.regs[..scratch_len];

        // Copy immutable literal pool once into tail registers.
        let lit_base = compiled.literal_base;
        for (i, &lit) in compiled.literals.iter().enumerate() {
            regs[lit_base + i] = lit;
        }

        // Bind positional parameters matching `bind_function_params` (skipping leading `node`).
        let mut arg_idx = 0usize;
        for (i, &slot) in compiled.param_slots.iter().enumerate() {
            if i == 0 && compiled.skip_first_param {
                continue;
            }
            let sv = match args.get(arg_idx) {
                Some(v) => SlotVal::from_ir(v)?,
                None => SlotVal::Nil,
            };
            regs[slot as usize] = sv;
            arg_idx += 1;
        }

        // Load referenced `this.<prop>` and `node.<prop>` slots (tracking initial values to skip unchanged writes).
        let this_len = compiled.this_props.len();
        let node_len = compiled.node_props.len();
        let total_props = this_len + node_len;
        let mut orig_inline = [SlotVal::Nil; 16];
        let mut orig_heap: Vec<SlotVal> = if total_props > 16 {
            vec![SlotVal::Nil; total_props]
        } else {
            Vec::new()
        };
        let orig_slice = if total_props <= 16 {
            &mut orig_inline[..total_props]
        } else {
            &mut orig_heap[..total_props]
        };

        let mut this_dirty_inline = [false; 16];
        let mut node_dirty_inline = [false; 16];
        let mut this_dirty_heap: Vec<bool> = if this_len > 16 {
            vec![false; this_len]
        } else {
            Vec::new()
        };
        let mut node_dirty_heap: Vec<bool> = if node_len > 16 {
            vec![false; node_len]
        } else {
            Vec::new()
        };

        for (i, b) in compiled.this_props.iter().enumerate() {
            let sv = match self.instance_state.get(&b.name) {
                Some(v) => SlotVal::from_ir(v)?,
                None => SlotVal::Nil,
            };
            regs[b.slot as usize] = sv;
            orig_slice[i] = sv;
        }
        // Preserve `Nil` for absent `node.<prop>` reads; missing-vector defaults apply only
        // inside `SlotOp::SetProp` / `SlotOp::SetPropOp` when a nested write actually executes.
        for (i, b) in compiled.node_props.iter().enumerate() {
            let sv = match node.properties.get(&b.name) {
                Some(v) => SlotVal::from_ir(v)?,
                None => SlotVal::Nil,
            };
            regs[b.slot as usize] = sv;
            orig_slice[this_len + i] = sv;
        }

        let this_dirty = if this_len <= 16 {
            &mut this_dirty_inline[..this_len]
        } else {
            &mut this_dirty_heap[..this_len]
        };
        let node_dirty = if node_len <= 16 {
            &mut node_dirty_inline[..node_len]
        } else {
            &mut node_dirty_heap[..node_len]
        };

        let mut steps = 0usize;
        let ret = match exec_slot_ops(
            &compiled.ops,
            regs,
            this_dirty,
            node_dirty,
            &mut steps,
            self.step_budget,
        ) {
            Ok(v) => v,
            Err(e) => return Some(Err(e)),
        };

        // Write back only `this.*` and `node.*` properties actually assigned at runtime.
        for (i, b) in compiled.this_props.iter().enumerate() {
            if this_dirty[i] {
                let cur = regs[b.slot as usize];
                if cur != orig_slice[i] || !self.instance_state.contains_key(&b.name) {
                    set_map_value(&mut self.instance_state, &b.name, cur.into_ir());
                }
            }
        }
        for (i, b) in compiled.node_props.iter().enumerate() {
            if node_dirty[i] {
                let cur = regs[b.slot as usize];
                if cur != orig_slice[this_len + i] || !node.properties.contains_key(&b.name) {
                    set_map_value(&mut node.properties, &b.name, cur.into_ir());
                }
            }
        }

        Some(Ok(JsExecutionResult {
            return_value: ret.map(SlotVal::into_ir),
            logs: Vec::new(),
            steps_executed: steps,
        }))
    }
}

#[inline]
fn set_map_value(map: &mut BTreeMap<String, IrValue>, key: &str, val: IrValue) {
    if let Some(slot) = map.get_mut(key) {
        *slot = val;
    } else {
        map.insert(key.to_owned(), val);
    }
}

struct ExecutionContext<'a> {
    budget: usize,
    steps_taken: usize,
    call_depth: usize,
    locals: BTreeMap<String, IrValue>,
    instance_state: BTreeMap<String, IrValue>,
    node_properties: BTreeMap<String, IrValue>,
    node_name: String,
    logs: Vec<String>,
    functions: &'a BTreeMap<String, Arc<JsFunction>>,
    host: &'a mut GodotTsHost,
}

impl ExecutionContext<'_> {
    fn bind_function_params(&mut self, func: &JsFunction, args: &[IrValue]) {
        let mut arg_idx = 0;
        for (i, param) in func.params.iter().enumerate() {
            if i == 0 && (param == "node" || param == "_node") {
                self.locals
                    .insert(param.clone(), IrValue::String(self.node_name.clone()));
            } else if arg_idx < args.len() {
                self.locals.insert(param.clone(), args[arg_idx].clone());
                arg_idx += 1;
            } else {
                self.locals.insert(param.clone(), IrValue::Nil);
            }
        }
    }

    fn invoke_script_function(
        &mut self,
        name: &str,
        args: &[IrValue],
    ) -> Result<IrValue, JsEvalError> {
        self.tick()?;
        if self.call_depth >= MAX_CALL_DEPTH {
            return Err(JsEvalError::CallDepthExceeded {
                limit: MAX_CALL_DEPTH,
            });
        }
        let func =
            self.functions
                .get(name)
                .cloned()
                .ok_or_else(|| JsEvalError::MethodNotFound {
                    name: name.to_owned(),
                })?;
        self.call_depth += 1;
        let saved_locals = std::mem::take(&mut self.locals);
        self.bind_function_params(&func, args);
        let result = self.run_block(&func.body);
        self.locals = saved_locals;
        self.call_depth -= 1;
        let ret = result?.unwrap_or(IrValue::Nil);
        self.drain_pending_callbacks()?;
        Ok(ret)
    }

    fn drain_pending_callbacks(&mut self) -> Result<(), JsEvalError> {
        while !self.host.pending_local_callbacks.is_empty() {
            let queued = std::mem::take(&mut self.host.pending_local_callbacks);
            for (cb_name, cb_args) in queued {
                if self.functions.contains_key(&cb_name) {
                    let _ = self.invoke_script_function(&cb_name, &cb_args)?;
                }
            }
        }
        Ok(())
    }
    fn tick(&mut self) -> Result<(), JsEvalError> {
        self.steps_taken += 1;
        if self.steps_taken > self.budget {
            Err(JsEvalError::BudgetExceeded {
                budget: self.budget,
            })
        } else {
            Ok(())
        }
    }

    fn run_block(&mut self, stmts: &[Stmt]) -> Result<Option<IrValue>, JsEvalError> {
        for stmt in stmts {
            self.tick()?;
            if let Some(val) = self.run_stmt(stmt)? {
                return Ok(Some(val));
            }
        }
        Ok(None)
    }

    fn run_stmt(&mut self, stmt: &Stmt) -> Result<Option<IrValue>, JsEvalError> {
        match stmt {
            Stmt::VarDecl { name, init } => {
                let val = match init {
                    Some(expr) => self.eval_expr(expr)?,
                    None => IrValue::Nil,
                };
                self.locals.insert(name.clone(), val);
                Ok(None)
            }
            Stmt::Assign { target, op, value } => {
                let rhs = self.eval_expr(value)?;
                self.apply_assign(target, op, rhs)?;
                Ok(None)
            }
            Stmt::Expr(expr) => {
                self.eval_expr(expr)?;
                Ok(None)
            }
            Stmt::If {
                condition,
                then_branch,
                else_branch,
            } => {
                let cond_val = self.eval_expr(condition)?;
                if is_truthy(&cond_val) {
                    self.run_block(then_branch)
                } else if let Some(else_b) = else_branch {
                    self.run_block(else_b)
                } else {
                    Ok(None)
                }
            }
            Stmt::While { condition, body } => {
                loop {
                    self.tick()?;
                    let cond_val = self.eval_expr(condition)?;
                    if !is_truthy(&cond_val) {
                        break;
                    }
                    if let Some(ret) = self.run_block(body)? {
                        return Ok(Some(ret));
                    }
                }
                Ok(None)
            }
            Stmt::For {
                init,
                condition,
                step,
                body,
            } => {
                if let Some(init_stmt) = init {
                    self.run_stmt(init_stmt)?;
                }
                loop {
                    self.tick()?;
                    if let Some(cond) = condition {
                        let c = self.eval_expr(cond)?;
                        if !is_truthy(&c) {
                            break;
                        }
                    }
                    if let Some(ret) = self.run_block(body)? {
                        return Ok(Some(ret));
                    }
                    if let Some(step_stmt) = step {
                        self.run_stmt(step_stmt)?;
                    }
                }
                Ok(None)
            }
            Stmt::Return(expr) => {
                let val = match expr {
                    Some(e) => self.eval_expr(e)?,
                    None => IrValue::Nil,
                };
                Ok(Some(val))
            }
        }
    }

    fn apply_assign(
        &mut self,
        target: &AssignTarget,
        op: &AssignOp,
        rhs: IrValue,
    ) -> Result<(), JsEvalError> {
        match target {
            AssignTarget::Variable(name) => {
                let cur = if let Some(v) = self.locals.get(name) {
                    v.clone()
                } else if let Some(v) = self.instance_state.get(name) {
                    v.clone()
                } else if let Some(v) = self.node_properties.get(name) {
                    v.clone()
                } else {
                    IrValue::Nil
                };

                let new_val = self.compute_assign_op(&cur, op, rhs)?;
                if self.locals.contains_key(name) {
                    self.locals.insert(name.clone(), new_val);
                } else if self.instance_state.contains_key(name) {
                    self.instance_state.insert(name.clone(), new_val);
                } else {
                    self.locals.insert(name.clone(), new_val);
                }
            }
            AssignTarget::Property { base, prop } => {
                match &**base {
                    Expr::Identifier(id) if id == "this" => {
                        let cur = self
                            .instance_state
                            .get(prop)
                            .cloned()
                            .unwrap_or(IrValue::Nil);
                        let new_val = self.compute_assign_op(&cur, op, rhs)?;
                        self.instance_state.insert(prop.clone(), new_val);
                    }
                    Expr::Identifier(id) if id == "node" => {
                        let cur = self
                            .node_properties
                            .get(prop)
                            .cloned()
                            .unwrap_or(IrValue::Nil);
                        let new_val = self.compute_assign_op(&cur, op, rhs)?;
                        self.node_properties.insert(prop.clone(), new_val);
                    }
                    Expr::PropertyAccess {
                        base: inner_base,
                        prop: inner_prop,
                    } => {
                        // Nested property access e.g. node.position.x
                        if let Expr::Identifier(id) = &**inner_base
                            && id == "node"
                        {
                            let mut inner_val = self
                                .node_properties
                                .get(inner_prop)
                                .cloned()
                                .unwrap_or(IrValue::Vec3([0.0, 0.0, 0.0]));

                            let sub_val = get_prop_val(&inner_val, prop)?;
                            let calculated = self.compute_assign_op(&sub_val, op, rhs)?;
                            set_prop_val(&mut inner_val, prop, calculated)?;
                            self.node_properties.insert(inner_prop.clone(), inner_val);
                        } else {
                            return Err(JsEvalError::TypeError {
                                message: format!(
                                    "unsupported nested property assignment on {base:?}"
                                ),
                            });
                        }
                    }
                    _ => {
                        // Support assigning properties on live engine object handles
                        // (e.g. `noise.seed = 42`, `body.velocity = Vector3(...)`, `this.agent.target_position = ...`)
                        let base_val = self.eval_expr(base)?;
                        if let Some((kind, id)) = parse_handle_value(&base_val) {
                            let new_val = if matches!(op, AssignOp::Assign) {
                                rhs
                            } else {
                                let cur = self
                                    .host
                                    .get_handle_property(kind, id, prop)
                                    .map_err(|message| JsEvalError::TypeError { message })?;
                                self.compute_assign_op(&cur, op, rhs)?
                            };
                            self.host
                                .set_handle_property(kind, id, prop, new_val)
                                .map_err(|message| JsEvalError::TypeError { message })?;
                        } else {
                            return Err(JsEvalError::TypeError {
                                message: format!("cannot assign property on {base:?}"),
                            });
                        }
                    }
                }
            }
            AssignTarget::Index { base, index } => {
                let idx_val = self.eval_expr(index)?;
                let key_str = match idx_val {
                    IrValue::String(s) => s,
                    IrValue::I64(i) => i.to_string(),
                    _ => {
                        return Err(JsEvalError::TypeError {
                            message: "invalid index type".into(),
                        });
                    }
                };

                match &**base {
                    Expr::PropertyAccess {
                        base: inner_base,
                        prop,
                    } if prop == "properties" => {
                        if let Expr::Identifier(id) = &**inner_base
                            && id == "node"
                        {
                            let cur = self
                                .node_properties
                                .get(&key_str)
                                .cloned()
                                .unwrap_or(IrValue::Nil);
                            let new_val = self.compute_assign_op(&cur, op, rhs)?;
                            self.node_properties.insert(key_str, new_val);
                        }
                    }
                    Expr::Identifier(id) if id == "node" => {
                        let cur = self
                            .node_properties
                            .get(&key_str)
                            .cloned()
                            .unwrap_or(IrValue::Nil);
                        let new_val = self.compute_assign_op(&cur, op, rhs)?;
                        self.node_properties.insert(key_str, new_val);
                    }
                    _ => {
                        return Err(JsEvalError::TypeError {
                            message: "unsupported indexed assignment".into(),
                        });
                    }
                }
            }
        }
        Ok(())
    }

    fn compute_assign_op(
        &self,
        current: &IrValue,
        op: &AssignOp,
        rhs: IrValue,
    ) -> Result<IrValue, JsEvalError> {
        match op {
            AssignOp::Assign => Ok(rhs),
            AssignOp::AddAssign => eval_bin_op(current, &BinOp::Add, &rhs),
            AssignOp::SubAssign => eval_bin_op(current, &BinOp::Sub, &rhs),
            AssignOp::MulAssign => eval_bin_op(current, &BinOp::Mul, &rhs),
            AssignOp::DivAssign => eval_bin_op(current, &BinOp::Div, &rhs),
        }
    }

    fn eval_expr(&mut self, expr: &Expr) -> Result<IrValue, JsEvalError> {
        match expr {
            Expr::Literal(val) => Ok(val.clone()),
            Expr::Identifier(name) => {
                if name == "undefined" || name == "null" {
                    return Ok(IrValue::Nil);
                }
                if name == "true" {
                    return Ok(IrValue::Bool(true));
                }
                if name == "false" {
                    return Ok(IrValue::Bool(false));
                }
                if matches!(
                    name.as_str(),
                    "Math"
                        | "console"
                        | "ResourceLoader"
                        | "AudioServer"
                        | "PhysicsDirectSpaceState3D"
                        | "PhysicsServer3D"
                        | "Multiplayer"
                        | "multiplayer"
                        | "Tween"
                ) {
                    return Ok(IrValue::String(name.clone()));
                }
                if let Some(val) = self.locals.get(name) {
                    return Ok(val.clone());
                }
                if let Some(val) = self.instance_state.get(name) {
                    return Ok(val.clone());
                }
                if let Some(val) = self.node_properties.get(name) {
                    return Ok(val.clone());
                }
                Err(JsEvalError::VariableNotFound { name: name.clone() })
            }
            Expr::Unary { op, expr } => {
                let inner = self.eval_expr(expr)?;
                match op {
                    UnaryOp::Neg => match inner {
                        IrValue::I64(i) => Ok(IrValue::I64(i.wrapping_neg())),
                        IrValue::F64(f) => Ok(IrValue::F64(-f)),
                        _ => Err(JsEvalError::TypeError {
                            message: "unary minus requires numeric value".into(),
                        }),
                    },
                    UnaryOp::Not => Ok(IrValue::Bool(!is_truthy(&inner))),
                }
            }
            Expr::Binary { left, op, right } => {
                let l = self.eval_expr(left)?;
                let r = self.eval_expr(right)?;
                eval_bin_op(&l, op, &r)
            }
            Expr::PropertyAccess { base, prop } => {
                if let Expr::Identifier(id) = &**base {
                    if id == "this" {
                        return Ok(self
                            .instance_state
                            .get(prop)
                            .cloned()
                            .unwrap_or(IrValue::Nil));
                    }
                    if id == "node" {
                        return Ok(self
                            .node_properties
                            .get(prop)
                            .cloned()
                            .unwrap_or(IrValue::Nil));
                    }
                    if id == "Math" && prop == "PI" {
                        return Ok(IrValue::F64(std::f64::consts::PI));
                    }
                }

                let base_val = self.eval_expr(base)?;
                if let Some((kind, id)) = parse_handle_value(&base_val)
                    && let Ok(val) = self.host.get_handle_property(kind, id, prop)
                {
                    return Ok(val);
                }
                get_prop_val(&base_val, prop)
            }
            Expr::IndexAccess { base, index } => {
                let base_val = self.eval_expr(base)?;
                let idx_val = self.eval_expr(index)?;
                match (base_val, idx_val) {
                    (IrValue::Array(arr), IrValue::I64(i)) => Ok(usize::try_from(i)
                        .ok()
                        .and_then(|idx| arr.get(idx))
                        .cloned()
                        .unwrap_or(IrValue::Nil)),
                    (IrValue::Map(map), IrValue::String(k)) => {
                        Ok(map.get(&k).cloned().unwrap_or(IrValue::Nil))
                    }
                    _ => Err(JsEvalError::TypeError {
                        message: "invalid index access".into(),
                    }),
                }
            }
            Expr::Call { callee, args } => {
                let evaluated_args: Vec<IrValue> = args
                    .iter()
                    .map(|a| self.eval_expr(a))
                    .collect::<Result<_, _>>()?;

                self.eval_call(callee, &evaluated_args)
            }
            Expr::MethodCall { base, method, args } => {
                let evaluated_args: Vec<IrValue> = args
                    .iter()
                    .map(|a| self.eval_expr(a))
                    .collect::<Result<_, _>>()?;

                if let Expr::Identifier(id) = &**base {
                    if id == "console" && method == "log" {
                        let log_str = evaluated_args
                            .iter()
                            .map(ir_val_to_display_string)
                            .collect::<Vec<_>>()
                            .join(" ");
                        self.logs.push(log_str);
                        return Ok(IrValue::Nil);
                    }
                    if id == "Math" {
                        return eval_math_func(method, &evaluated_args);
                    }
                    if id == "this" {
                        if self.functions.contains_key(method) {
                            return self.invoke_script_function(method, &evaluated_args);
                        }
                        if let Some(res) = self.host.call_node_method(
                            method,
                            &evaluated_args,
                            &mut self.node_properties,
                        ) {
                            let val = res.map_err(|message| JsEvalError::TypeError { message })?;
                            self.drain_pending_callbacks()?;
                            return Ok(val);
                        }
                    }
                    if let Some(res) = self.host.call_singleton_method(
                        id,
                        method,
                        &evaluated_args,
                        &mut self.node_properties,
                    ) {
                        let val = res.map_err(|message| JsEvalError::TypeError { message })?;
                        self.drain_pending_callbacks()?;
                        return Ok(val);
                    }
                }

                let base_val = self.eval_expr(base)?;
                if let Some((kind, id)) = parse_handle_value(&base_val) {
                    let val = self
                        .host
                        .call_handle_method(
                            kind,
                            id,
                            method,
                            &evaluated_args,
                            &mut self.node_properties,
                        )
                        .map_err(|message| JsEvalError::TypeError { message })?;
                    self.drain_pending_callbacks()?;
                    return Ok(val);
                }
                match method.as_str() {
                    "toString" => Ok(IrValue::String(ir_val_to_display_string(&base_val))),
                    "toFixed" => {
                        let precision = evaluated_args
                            .first()
                            .and_then(|v| match v {
                                IrValue::I64(i) => usize::try_from(*i).ok().map(|p| p.min(100)),
                                _ => None,
                            })
                            .unwrap_or(0);
                        let f = match base_val {
                            IrValue::F64(v) => v,
                            IrValue::I64(v) => v as f64,
                            _ => 0.0,
                        };
                        Ok(IrValue::String(format!("{f:.precision$}")))
                    }
                    _ => Err(JsEvalError::MethodNotFound {
                        name: method.clone(),
                    }),
                }
            }
            Expr::Array(elements) => {
                let vals = elements
                    .iter()
                    .map(|e| self.eval_expr(e))
                    .collect::<Result<Vec<_>, _>>()?;
                Ok(IrValue::Array(vals))
            }
            Expr::Object(entries) => {
                let mut map = BTreeMap::new();
                for (k, v) in entries {
                    map.insert(k.clone(), self.eval_expr(v)?);
                }
                Ok(IrValue::Map(map))
            }
        }
    }

    fn eval_call(&mut self, callee: &str, args: &[IrValue]) -> Result<IrValue, JsEvalError> {
        match callee {
            "Vector2" | "vec2" => {
                let x = args.first().and_then(val_to_f32).unwrap_or(0.0);
                let y = args.get(1).and_then(val_to_f32).unwrap_or(0.0);
                Ok(IrValue::Vec2([x, y]))
            }
            "Vector3" | "vec3" => {
                let x = args.first().and_then(val_to_f32).unwrap_or(0.0);
                let y = args.get(1).and_then(val_to_f32).unwrap_or(0.0);
                let z = args.get(2).and_then(val_to_f32).unwrap_or(0.0);
                Ok(IrValue::Vec3([x, y, z]))
            }
            "clamp" => {
                if args.len() < 3 {
                    return Err(JsEvalError::TypeError {
                        message: "clamp requires 3 arguments (val, min, max)".into(),
                    });
                }
                let val = val_to_f64(&args[0])?;
                let min = val_to_f64(&args[1])?;
                let max = val_to_f64(&args[2])?;
                Ok(IrValue::F64(val.clamp(min, max)))
            }
            "lerp" => {
                if args.len() < 3 {
                    return Err(JsEvalError::TypeError {
                        message: "lerp requires 3 arguments (from, to, weight)".into(),
                    });
                }
                let a = val_to_f64(&args[0])?;
                let b = val_to_f64(&args[1])?;
                let t = val_to_f64(&args[2])?;
                Ok(IrValue::F64(a + (b - a) * t))
            }
            "print" => {
                let log_str = args
                    .iter()
                    .map(ir_val_to_display_string)
                    .collect::<Vec<_>>()
                    .join(" ");
                self.logs.push(log_str);
                Ok(IrValue::Nil)
            }
            _ => {
                if let Some(res) = self
                    .host
                    .call_global(callee, args, &mut self.node_properties)
                {
                    let val = res.map_err(|message| JsEvalError::TypeError { message })?;
                    self.drain_pending_callbacks()?;
                    return Ok(val);
                }
                if self.functions.contains_key(callee) {
                    return self.invoke_script_function(callee, args);
                }
                Err(JsEvalError::MethodNotFound {
                    name: callee.to_string(),
                })
            }
        }
    }
}

fn eval_math_func(method: &str, args: &[IrValue]) -> Result<IrValue, JsEvalError> {
    match method {
        "abs" => {
            let val = val_to_f64(args.first().unwrap_or(&IrValue::F64(0.0)))?;
            Ok(IrValue::F64(val.abs()))
        }
        "sin" => {
            let val = val_to_f64(args.first().unwrap_or(&IrValue::F64(0.0)))?;
            Ok(IrValue::F64(val.sin()))
        }
        "cos" => {
            let val = val_to_f64(args.first().unwrap_or(&IrValue::F64(0.0)))?;
            Ok(IrValue::F64(val.cos()))
        }
        "sqrt" => {
            let val = val_to_f64(args.first().unwrap_or(&IrValue::F64(0.0)))?;
            Ok(IrValue::F64(val.sqrt()))
        }
        "floor" => {
            let val = val_to_f64(args.first().unwrap_or(&IrValue::F64(0.0)))?;
            Ok(IrValue::F64(val.floor()))
        }
        "ceil" => {
            let val = val_to_f64(args.first().unwrap_or(&IrValue::F64(0.0)))?;
            Ok(IrValue::F64(val.ceil()))
        }
        "round" => {
            let val = val_to_f64(args.first().unwrap_or(&IrValue::F64(0.0)))?;
            Ok(IrValue::F64(val.round()))
        }
        "min" => {
            let a = val_to_f64(args.first().unwrap_or(&IrValue::F64(0.0)))?;
            let b = val_to_f64(args.get(1).unwrap_or(&IrValue::F64(0.0)))?;
            Ok(IrValue::F64(a.min(b)))
        }
        "max" => {
            let a = val_to_f64(args.first().unwrap_or(&IrValue::F64(0.0)))?;
            let b = val_to_f64(args.get(1).unwrap_or(&IrValue::F64(0.0)))?;
            Ok(IrValue::F64(a.max(b)))
        }
        _ => Err(JsEvalError::MethodNotFound {
            name: format!("Math.{method}"),
        }),
    }
}

fn get_prop_val(val: &IrValue, prop: &str) -> Result<IrValue, JsEvalError> {
    match val {
        IrValue::Vec2(v) => match prop {
            "x" => Ok(IrValue::F64(v[0] as f64)),
            "y" => Ok(IrValue::F64(v[1] as f64)),
            _ => Err(JsEvalError::TypeError {
                message: format!("Vector2 has no property '{prop}'"),
            }),
        },
        IrValue::Vec3(v) => match prop {
            "x" => Ok(IrValue::F64(v[0] as f64)),
            "y" => Ok(IrValue::F64(v[1] as f64)),
            "z" => Ok(IrValue::F64(v[2] as f64)),
            _ => Err(JsEvalError::TypeError {
                message: format!("Vector3 has no property '{prop}'"),
            }),
        },
        IrValue::Array(arr) => match prop {
            "length" => Ok(IrValue::I64(arr.len() as i64)),
            _ => Err(JsEvalError::TypeError {
                message: format!("Array has no property '{prop}'"),
            }),
        },
        IrValue::String(s) => match prop {
            "length" => Ok(IrValue::I64(s.chars().count() as i64)),
            _ => Err(JsEvalError::TypeError {
                message: format!("String has no property '{prop}'"),
            }),
        },
        IrValue::Map(map) => Ok(map.get(prop).cloned().unwrap_or(IrValue::Nil)),
        _ => Err(JsEvalError::TypeError {
            message: format!("cannot access property '{prop}' on non-object {val:?}"),
        }),
    }
}

fn set_prop_val(target: &mut IrValue, prop: &str, new_val: IrValue) -> Result<(), JsEvalError> {
    let f = val_to_f32(&new_val).unwrap_or(0.0);
    match target {
        IrValue::Vec2(v) => match prop {
            "x" => v[0] = f,
            "y" => v[1] = f,
            _ => {
                return Err(JsEvalError::TypeError {
                    message: format!("cannot set property '{prop}' on Vector2"),
                });
            }
        },
        IrValue::Vec3(v) => match prop {
            "x" => v[0] = f,
            "y" => v[1] = f,
            "z" => v[2] = f,
            _ => {
                return Err(JsEvalError::TypeError {
                    message: format!("cannot set property '{prop}' on Vector3"),
                });
            }
        },
        IrValue::Map(map) => {
            map.insert(prop.to_string(), new_val);
        }
        _ => {
            return Err(JsEvalError::TypeError {
                message: format!("cannot set property '{prop}' on non-object"),
            });
        }
    }
    Ok(())
}

fn val_to_f64(val: &IrValue) -> Result<f64, JsEvalError> {
    match val {
        IrValue::F64(f) => Ok(*f),
        IrValue::I64(i) => Ok(*i as f64),
        _ => Err(JsEvalError::TypeError {
            message: format!("expected number, got {val:?}"),
        }),
    }
}

fn val_to_f32(val: &IrValue) -> Option<f32> {
    match val {
        IrValue::F64(f) => Some(*f as f32),
        IrValue::I64(i) => Some(*i as f32),
        _ => None,
    }
}

fn is_truthy(val: &IrValue) -> bool {
    match val {
        IrValue::Nil => false,
        IrValue::Bool(b) => *b,
        IrValue::I64(i) => *i != 0,
        IrValue::F64(f) => *f != 0.0 && !f.is_nan(),
        IrValue::String(s) => !s.is_empty(),
        _ => true,
    }
}

fn ir_val_to_display_string(val: &IrValue) -> String {
    match val {
        IrValue::Nil => "null".to_string(),
        IrValue::Bool(b) => b.to_string(),
        IrValue::I64(i) => i.to_string(),
        IrValue::F64(f) => f.to_string(),
        IrValue::String(s) => s.clone(),
        IrValue::Vec2(v) => format!("Vector2({}, {})", v[0], v[1]),
        IrValue::Vec3(v) => format!("Vector3({}, {}, {})", v[0], v[1], v[2]),
        IrValue::Quat(q) => format!("Quat({}, {}, {}, {})", q[0], q[1], q[2], q[3]),
        IrValue::Color(c) => format!("Color({}, {}, {}, {})", c[0], c[1], c[2], c[3]),
        IrValue::NodePath(p) => format!("NodePath(\"{p}\")"),
        IrValue::ResourcePath(p) => format!("ResourcePath(\"{p}\")"),
        IrValue::Array(arr) => {
            let inner = arr
                .iter()
                .map(ir_val_to_display_string)
                .collect::<Vec<_>>()
                .join(", ");
            format!("[{inner}]")
        }
        IrValue::Map(map) => {
            let inner = map
                .iter()
                .map(|(k, v)| format!("{k}: {}", ir_val_to_display_string(v)))
                .collect::<Vec<_>>()
                .join(", ");
            format!("{{{inner}}}")
        }
    }
}

fn eval_bin_op(l: &IrValue, op: &BinOp, r: &IrValue) -> Result<IrValue, JsEvalError> {
    match op {
        BinOp::Add => match (l, r) {
            (IrValue::I64(a), IrValue::I64(b)) => Ok(IrValue::I64(a.wrapping_add(*b))),
            (IrValue::I64(a), IrValue::F64(b)) => Ok(IrValue::F64(*a as f64 + b)),
            (IrValue::F64(a), IrValue::I64(b)) => Ok(IrValue::F64(a + *b as f64)),
            (IrValue::F64(a), IrValue::F64(b)) => Ok(IrValue::F64(a + b)),
            (IrValue::String(a), IrValue::String(b)) => Ok(IrValue::String(format!("{a}{b}"))),
            (IrValue::String(a), other) => Ok(IrValue::String(format!(
                "{a}{}",
                ir_val_to_display_string(other)
            ))),
            (other, IrValue::String(b)) => Ok(IrValue::String(format!(
                "{}{b}",
                ir_val_to_display_string(other)
            ))),
            _ => Err(JsEvalError::TypeError {
                message: format!("cannot add {l:?} and {r:?}"),
            }),
        },
        BinOp::Sub => match (l, r) {
            (IrValue::I64(a), IrValue::I64(b)) => Ok(IrValue::I64(a.wrapping_sub(*b))),
            (IrValue::I64(a), IrValue::F64(b)) => Ok(IrValue::F64(*a as f64 - b)),
            (IrValue::F64(a), IrValue::I64(b)) => Ok(IrValue::F64(a - *b as f64)),
            (IrValue::F64(a), IrValue::F64(b)) => Ok(IrValue::F64(a - b)),
            _ => Err(JsEvalError::TypeError {
                message: format!("cannot subtract {l:?} and {r:?}"),
            }),
        },
        BinOp::Mul => match (l, r) {
            (IrValue::I64(a), IrValue::I64(b)) => Ok(IrValue::I64(a.wrapping_mul(*b))),
            (IrValue::I64(a), IrValue::F64(b)) => Ok(IrValue::F64(*a as f64 * b)),
            (IrValue::F64(a), IrValue::I64(b)) => Ok(IrValue::F64(a * *b as f64)),
            (IrValue::F64(a), IrValue::F64(b)) => Ok(IrValue::F64(a * b)),
            _ => Err(JsEvalError::TypeError {
                message: format!("cannot multiply {l:?} and {r:?}"),
            }),
        },
        BinOp::Div => match (l, r) {
            (IrValue::I64(a), IrValue::I64(b)) => {
                if *b == 0 {
                    Err(JsEvalError::DivisionByZero)
                } else {
                    Ok(IrValue::I64(a.wrapping_div(*b)))
                }
            }
            (IrValue::I64(a), IrValue::F64(b)) => {
                if *b == 0.0 {
                    Err(JsEvalError::DivisionByZero)
                } else {
                    Ok(IrValue::F64(*a as f64 / b))
                }
            }
            (IrValue::F64(a), IrValue::I64(b)) => {
                if *b == 0 {
                    Err(JsEvalError::DivisionByZero)
                } else {
                    Ok(IrValue::F64(a / *b as f64))
                }
            }
            (IrValue::F64(a), IrValue::F64(b)) => {
                if *b == 0.0 {
                    Err(JsEvalError::DivisionByZero)
                } else {
                    Ok(IrValue::F64(a / b))
                }
            }
            _ => Err(JsEvalError::TypeError {
                message: format!("cannot divide {l:?} and {r:?}"),
            }),
        },
        BinOp::Mod => match (l, r) {
            (IrValue::I64(a), IrValue::I64(b)) => {
                if *b == 0 {
                    Err(JsEvalError::DivisionByZero)
                } else {
                    Ok(IrValue::I64(a.wrapping_rem(*b)))
                }
            }
            _ => Err(JsEvalError::TypeError {
                message: format!("cannot modulo {l:?} and {r:?}"),
            }),
        },
        BinOp::Eq => Ok(IrValue::Bool(l == r)),
        BinOp::Ne => Ok(IrValue::Bool(l != r)),
        BinOp::Lt => compare_vals(l, r).map(|c| IrValue::Bool(c < 0)),
        BinOp::Le => compare_vals(l, r).map(|c| IrValue::Bool(c <= 0)),
        BinOp::Gt => compare_vals(l, r).map(|c| IrValue::Bool(c > 0)),
        BinOp::Ge => compare_vals(l, r).map(|c| IrValue::Bool(c >= 0)),
        BinOp::And => Ok(IrValue::Bool(is_truthy(l) && is_truthy(r))),
        BinOp::Or => Ok(IrValue::Bool(is_truthy(l) || is_truthy(r))),
    }
}

fn compare_vals(l: &IrValue, r: &IrValue) -> Result<i32, JsEvalError> {
    match (l, r) {
        (IrValue::I64(a), IrValue::I64(b)) => Ok(a.cmp(b) as i32),
        (IrValue::I64(a), IrValue::F64(b)) => {
            let fa = *a as f64;
            if fa < *b {
                Ok(-1)
            } else if fa > *b {
                Ok(1)
            } else {
                Ok(0)
            }
        }
        (IrValue::F64(a), IrValue::I64(b)) => {
            let fb = *b as f64;
            if *a < fb {
                Ok(-1)
            } else if *a > fb {
                Ok(1)
            } else {
                Ok(0)
            }
        }
        (IrValue::F64(a), IrValue::F64(b)) => {
            if *a < *b {
                Ok(-1)
            } else if *a > *b {
                Ok(1)
            } else {
                Ok(0)
            }
        }
        (IrValue::String(a), IrValue::String(b)) => Ok(a.cmp(b) as i32),
        _ => Err(JsEvalError::TypeError {
            message: format!("cannot compare {l:?} and {r:?}"),
        }),
    }
}

// ---------------------------------------------------------------------------
// TypeScript / JavaScript Single-Pass Byte-Slice Lexer & O(N) Pratt Parser
// ---------------------------------------------------------------------------

type ParsedModule = (BTreeMap<String, Arc<JsFunction>>, BTreeMap<String, IrValue>);

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
#[repr(u8)]
enum TokTag {
    Num,
    Str,
    Ident,
    At,
    LParen,
    RParen,
    LBracket,
    RBracket,
    LBrace,
    RBrace,
    Dot,
    Comma,
    Colon,
    Semi,
    Plus,
    Minus,
    Star,
    Slash,
    Percent,
    Bang,
    Eq,
    PlusEq,
    MinusEq,
    StarEq,
    SlashEq,
    EqEq,
    NeEq,
    Lt,
    Le,
    Gt,
    Ge,
    AndAnd,
    OrOr,
    Pipe,
    Question,
    Eof,
}

const TOK_FLAG_FLOAT: u8 = 1 << 0;
const TOK_FLAG_NEWLINE: u8 = 1 << 1;

/// Compact 12-byte token (4x smaller than `&str`-carrying tokens for L1 residency).
#[derive(Clone, Copy, Debug)]
struct CompactTok {
    start: u32,
    end: u32,
    kind: TokTag,
    flags: u8,
}

impl CompactTok {
    #[inline]
    fn is_float(self) -> bool {
        (self.flags & TOK_FLAG_FLOAT) != 0
    }

    #[inline]
    fn newline_before(self) -> bool {
        (self.flags & TOK_FLAG_NEWLINE) != 0
    }
}

/// Single-pass byte-slice lexer producing a compact flat `Vec<CompactTok>`.
fn tokenize_ts(src: &str) -> Result<Vec<CompactTok>, JsEvalError> {
    if src.len() > u32::MAX as usize {
        return Err(JsEvalError::ParseError {
            message: "script exceeds maximum supported byte length".into(),
        });
    }
    let bytes = src.as_bytes();
    let len = bytes.len();
    let mut tokens = Vec::with_capacity((len / 3).max(16));
    let mut pos = 0usize;

    loop {
        let mut flags = 0u8;
        // Skip whitespace and `//` / `/* ... */` comments in one linear scan.
        loop {
            while pos < len {
                match bytes[pos] {
                    b' ' | b'\t' | b'\r' | 0x0b | 0x0c => pos += 1,
                    b'\n' => {
                        flags |= TOK_FLAG_NEWLINE;
                        pos += 1;
                    }
                    _ => break,
                }
            }
            if pos >= len {
                tokens.push(CompactTok {
                    start: pos as u32,
                    end: pos as u32,
                    kind: TokTag::Eof,
                    flags,
                });
                return Ok(tokens);
            }
            let b = bytes[pos];
            if b == b'/' && pos + 1 < len {
                let b1 = bytes[pos + 1];
                if b1 == b'/' {
                    pos += 2;
                    while pos < len && bytes[pos] != b'\n' {
                        pos += 1;
                    }
                    continue;
                }
                if b1 == b'*' {
                    pos += 2;
                    while pos + 1 < len && !(bytes[pos] == b'*' && bytes[pos + 1] == b'/') {
                        if bytes[pos] == b'\n' {
                            flags |= TOK_FLAG_NEWLINE;
                        }
                        pos += 1;
                    }
                    pos = if pos + 1 < len { pos + 2 } else { len };
                    continue;
                }
            }
            if b >= 128
                && let Some(ch) = src[pos..].chars().next()
                && ch.is_whitespace()
            {
                pos += ch.len_utf8();
                continue;
            }
            break;
        }

        let start = pos;
        let b = bytes[pos];

        // Numeric literal: `123`, `1.5`, `1.`, `1.e-5`, `2.5E+3`
        if b.is_ascii_digit() {
            pos += 1;
            while pos < len && bytes[pos].is_ascii_digit() {
                pos += 1;
            }
            if pos < len && bytes[pos] == b'.' {
                flags |= TOK_FLAG_FLOAT;
                pos += 1;
                while pos < len && bytes[pos].is_ascii_digit() {
                    pos += 1;
                }
            }
            if pos < len && matches!(bytes[pos], b'e' | b'E') {
                let mut exp_p = pos + 1;
                if exp_p < len && matches!(bytes[exp_p], b'+' | b'-') {
                    exp_p += 1;
                }
                if exp_p < len && bytes[exp_p].is_ascii_digit() {
                    flags |= TOK_FLAG_FLOAT;
                    pos = exp_p + 1;
                    while pos < len && bytes[pos].is_ascii_digit() {
                        pos += 1;
                    }
                }
            }
            tokens.push(CompactTok {
                start: start as u32,
                end: pos as u32,
                kind: TokTag::Num,
                flags,
            });
            continue;
        }

        // Leading-dot float `.5` / `.5e-2` vs `.`
        if b == b'.' {
            if pos + 1 < len && bytes[pos + 1].is_ascii_digit() {
                pos += 2;
                while pos < len && bytes[pos].is_ascii_digit() {
                    pos += 1;
                }
                if pos < len && matches!(bytes[pos], b'e' | b'E') {
                    let mut exp_p = pos + 1;
                    if exp_p < len && matches!(bytes[exp_p], b'+' | b'-') {
                        exp_p += 1;
                    }
                    if exp_p < len && bytes[exp_p].is_ascii_digit() {
                        pos = exp_p + 1;
                        while pos < len && bytes[pos].is_ascii_digit() {
                            pos += 1;
                        }
                    }
                }
                tokens.push(CompactTok {
                    start: start as u32,
                    end: pos as u32,
                    kind: TokTag::Num,
                    flags: flags | TOK_FLAG_FLOAT,
                });
            } else {
                pos += 1;
                tokens.push(CompactTok {
                    start: start as u32,
                    end: pos as u32,
                    kind: TokTag::Dot,
                    flags,
                });
            }
            continue;
        }

        // Quoted string literal (`"..."`, `'...'`, `` `...` ``) preserving raw inner slice verbatim.
        if matches!(b, b'"' | b'\'' | b'`') {
            let quote = b;
            pos += 1;
            let content_start = pos;
            let mut prev_bs = false;
            let mut closed = false;
            while pos < len {
                let c = bytes[pos];
                if c == quote && !prev_bs {
                    tokens.push(CompactTok {
                        start: content_start as u32,
                        end: pos as u32,
                        kind: TokTag::Str,
                        flags,
                    });
                    pos += 1;
                    closed = true;
                    break;
                }
                prev_bs = c == b'\\' && !prev_bs;
                pos += 1;
            }
            if !closed {
                return Err(JsEvalError::ParseError {
                    message: "unterminated string literal".into(),
                });
            }
            continue;
        }

        // Identifier / keyword (ASCII fast path with Unicode alphabetic fallback).
        if b.is_ascii_alphabetic() || b == b'_' || b == b'$' {
            pos += 1;
            loop {
                while pos < len {
                    let c = bytes[pos];
                    if c.is_ascii_alphanumeric() || c == b'_' || c == b'$' {
                        pos += 1;
                    } else {
                        break;
                    }
                }
                if pos < len
                    && bytes[pos] >= 128
                    && let Some(ch) = src[pos..].chars().next()
                    && ch.is_alphanumeric()
                {
                    pos += ch.len_utf8();
                    continue;
                }
                break;
            }
            tokens.push(CompactTok {
                start: start as u32,
                end: pos as u32,
                kind: TokTag::Ident,
                flags,
            });
            continue;
        }

        if b >= 128
            && let Some(ch) = src[pos..].chars().next()
        {
            if ch.is_alphabetic() {
                pos += ch.len_utf8();
                loop {
                    while pos < len {
                        let c = bytes[pos];
                        if c.is_ascii_alphanumeric() || c == b'_' || c == b'$' {
                            pos += 1;
                        } else {
                            break;
                        }
                    }
                    if pos < len
                        && bytes[pos] >= 128
                        && let Some(next_ch) = src[pos..].chars().next()
                        && next_ch.is_alphanumeric()
                    {
                        pos += next_ch.len_utf8();
                        continue;
                    }
                    break;
                }
                tokens.push(CompactTok {
                    start: start as u32,
                    end: pos as u32,
                    kind: TokTag::Ident,
                    flags,
                });
                continue;
            }
            return Err(JsEvalError::ParseError {
                message: format!("unexpected character '{ch}'"),
            });
        }

        // Operators and punctuation.
        let next = bytes.get(pos + 1).copied();
        let kind = match b {
            b'@' => {
                pos += 1;
                TokTag::At
            }
            b'(' => {
                pos += 1;
                TokTag::LParen
            }
            b')' => {
                pos += 1;
                TokTag::RParen
            }
            b'[' => {
                pos += 1;
                TokTag::LBracket
            }
            b']' => {
                pos += 1;
                TokTag::RBracket
            }
            b'{' => {
                pos += 1;
                TokTag::LBrace
            }
            b'}' => {
                pos += 1;
                TokTag::RBrace
            }
            b',' => {
                pos += 1;
                TokTag::Comma
            }
            b':' => {
                pos += 1;
                TokTag::Colon
            }
            b';' => {
                pos += 1;
                TokTag::Semi
            }
            b'%' => {
                pos += 1;
                TokTag::Percent
            }
            b'?' => {
                pos += 1;
                TokTag::Question
            }
            b'+' => {
                if next == Some(b'=') {
                    pos += 2;
                    TokTag::PlusEq
                } else {
                    pos += 1;
                    TokTag::Plus
                }
            }
            b'-' => {
                if next == Some(b'=') {
                    pos += 2;
                    TokTag::MinusEq
                } else {
                    pos += 1;
                    TokTag::Minus
                }
            }
            b'*' => {
                if next == Some(b'=') {
                    pos += 2;
                    TokTag::StarEq
                } else {
                    pos += 1;
                    TokTag::Star
                }
            }
            b'/' => {
                if next == Some(b'=') {
                    pos += 2;
                    TokTag::SlashEq
                } else {
                    pos += 1;
                    TokTag::Slash
                }
            }
            b'=' => {
                if next == Some(b'=') {
                    if bytes.get(pos + 2) == Some(&b'=') {
                        pos += 3;
                    } else {
                        pos += 2;
                    }
                    TokTag::EqEq
                } else {
                    pos += 1;
                    TokTag::Eq
                }
            }
            b'!' => {
                if next == Some(b'=') {
                    if bytes.get(pos + 2) == Some(&b'=') {
                        pos += 3;
                    } else {
                        pos += 2;
                    }
                    TokTag::NeEq
                } else {
                    pos += 1;
                    TokTag::Bang
                }
            }
            b'<' => {
                if next == Some(b'=') {
                    pos += 2;
                    TokTag::Le
                } else {
                    pos += 1;
                    TokTag::Lt
                }
            }
            b'>' => {
                if next == Some(b'=') {
                    pos += 2;
                    TokTag::Ge
                } else {
                    pos += 1;
                    TokTag::Gt
                }
            }
            b'&' if next == Some(b'&') => {
                pos += 2;
                TokTag::AndAnd
            }
            b'|' => {
                if next == Some(b'|') {
                    pos += 2;
                    TokTag::OrOr
                } else {
                    pos += 1;
                    TokTag::Pipe
                }
            }
            _ => {
                return Err(JsEvalError::ParseError {
                    message: format!("unexpected token '{}'", b as char),
                });
            }
        };

        tokens.push(CompactTok {
            start: start as u32,
            end: pos as u32,
            kind,
            flags,
        });
    }
}

#[inline]
fn parse_num_literal(raw: &str, is_float: bool, negate: bool) -> Result<IrValue, JsEvalError> {
    if is_float {
        let f = raw.parse::<f64>().map_err(|_| JsEvalError::ParseError {
            message: format!("invalid float literal '{raw}'"),
        })?;
        return Ok(IrValue::F64(if negate { -f } else { f }));
    }
    if raw.len() <= 18 {
        let mut acc: i64 = 0;
        for &b in raw.as_bytes() {
            acc = acc * 10 + (b - b'0') as i64;
        }
        return Ok(IrValue::I64(if negate { -acc } else { acc }));
    }
    if negate {
        if raw == "9223372036854775808" {
            return Ok(IrValue::I64(i64::MIN));
        }
        if let Ok(i) = raw.parse::<i64>() {
            return Ok(IrValue::I64(i.wrapping_neg()));
        }
        if let Ok(f) = raw.parse::<f64>() {
            return Ok(IrValue::F64(-f));
        }
    } else {
        if let Ok(i) = raw.parse::<i64>() {
            return Ok(IrValue::I64(i));
        }
        if let Ok(f) = raw.parse::<f64>() {
            return Ok(IrValue::F64(f));
        }
    }
    Err(JsEvalError::ParseError {
        message: format!("invalid numeric literal '{raw}'"),
    })
}

#[inline]
fn infix_binding_power(kind: TokTag) -> Option<(u8, u8, BinOp)> {
    match kind {
        TokTag::OrOr => Some((10, 11, BinOp::Or)),
        TokTag::AndAnd => Some((20, 21, BinOp::And)),
        TokTag::EqEq => Some((30, 31, BinOp::Eq)),
        TokTag::NeEq => Some((30, 31, BinOp::Ne)),
        TokTag::Lt => Some((40, 41, BinOp::Lt)),
        TokTag::Le => Some((40, 41, BinOp::Le)),
        TokTag::Gt => Some((40, 41, BinOp::Gt)),
        TokTag::Ge => Some((40, 41, BinOp::Ge)),
        TokTag::Plus => Some((50, 51, BinOp::Add)),
        TokTag::Minus => Some((50, 51, BinOp::Sub)),
        TokTag::Star => Some((60, 61, BinOp::Mul)),
        TokTag::Slash => Some((60, 61, BinOp::Div)),
        TokTag::Percent => Some((60, 61, BinOp::Mod)),
        _ => None,
    }
}

#[inline]
fn assign_op_from_tok(kind: TokTag) -> Option<AssignOp> {
    match kind {
        TokTag::Eq => Some(AssignOp::Assign),
        TokTag::PlusEq => Some(AssignOp::AddAssign),
        TokTag::MinusEq => Some(AssignOp::SubAssign),
        TokTag::StarEq => Some(AssignOp::MulAssign),
        TokTag::SlashEq => Some(AssignOp::DivAssign),
        _ => None,
    }
}

fn eval_const_initializer(expr: Expr) -> IrValue {
    if let Expr::Literal(val) = expr {
        return val;
    }
    let empty_fns = BTreeMap::new();
    let mut temp_host = GodotTsHost::new();
    let mut exec = ExecutionContext {
        budget: 100,
        steps_taken: 0,
        call_depth: 0,
        locals: BTreeMap::new(),
        instance_state: BTreeMap::new(),
        node_properties: BTreeMap::new(),
        node_name: String::new(),
        logs: Vec::new(),
        functions: &empty_fns,
        host: &mut temp_host,
    };
    exec.eval_expr(&expr).unwrap_or(IrValue::Nil)
}

#[inline]
fn check_parse_depth(depth: usize) -> Result<(), JsEvalError> {
    if depth > MAX_PARSE_DEPTH {
        Err(JsEvalError::ParseError {
            message: format!("maximum parse depth ({MAX_PARSE_DEPTH}) exceeded"),
        })
    } else {
        Ok(())
    }
}

/// Depth-capped O(N) Pratt & statement parser over a compact 12-byte token buffer.
struct TsPrattParser<'a> {
    src: &'a str,
    tokens: Vec<CompactTok>,
    idx: usize,
}

impl<'a> TsPrattParser<'a> {
    fn new(src: &'a str) -> Result<Self, JsEvalError> {
        let tokens = tokenize_ts(src)?;
        Ok(Self {
            src,
            tokens,
            idx: 0,
        })
    }

    #[inline]
    fn cur(&self) -> CompactTok {
        self.tokens[self.idx]
    }

    #[inline]
    fn bump(&mut self) -> CompactTok {
        let tok = self.tokens[self.idx];
        if self.idx + 1 < self.tokens.len() {
            self.idx += 1;
        }
        tok
    }

    #[inline]
    fn slice(&self, tok: CompactTok) -> &'a str {
        &self.src[tok.start as usize..tok.end as usize]
    }

    #[inline]
    fn cur_ident(&self) -> Option<&'a str> {
        let tok = self.cur();
        (tok.kind == TokTag::Ident).then(|| self.slice(tok))
    }

    #[inline]
    fn expect(&mut self, expected: TokTag) -> Result<CompactTok, JsEvalError> {
        let tok = self.cur();
        if tok.kind == expected {
            Ok(self.bump())
        } else {
            Err(JsEvalError::ParseError {
                message: format!("expected {expected:?}, found {:?}", tok.kind),
            })
        }
    }

    #[inline]
    fn eat_semi(&mut self) {
        if self.cur().kind == TokTag::Semi {
            self.bump();
        }
    }

    fn skip_balanced(&mut self, open: TokTag, close: TokTag) {
        let mut depth = 0usize;
        while self.cur().kind != TokTag::Eof {
            let k = self.cur().kind;
            if k == open {
                depth += 1;
            } else if k == close {
                depth = depth.saturating_sub(1);
                self.bump();
                if depth == 0 {
                    return;
                }
                continue;
            }
            self.bump();
        }
    }

    fn skip_ts_type_annotation(&mut self) {
        if self.cur().kind != TokTag::Colon {
            return;
        }
        self.bump();
        loop {
            match self.cur().kind {
                TokTag::Ident => {
                    self.bump();
                }
                TokTag::LBrace => self.skip_balanced(TokTag::LBrace, TokTag::RBrace),
                TokTag::LBracket => self.skip_balanced(TokTag::LBracket, TokTag::RBracket),
                TokTag::LParen => self.skip_balanced(TokTag::LParen, TokTag::RParen),
                _ => break,
            }
            if self.cur().kind == TokTag::Lt {
                self.skip_balanced(TokTag::Lt, TokTag::Gt);
            }
            while self.cur().kind == TokTag::LBracket {
                self.bump();
                if self.cur().kind == TokTag::RBracket {
                    self.bump();
                }
            }
            if self.cur().kind == TokTag::Pipe {
                self.bump();
                continue;
            }
            break;
        }
    }

    fn parse_rpc_decorator(&mut self) -> Result<Option<TsRpcConfig>, JsEvalError> {
        self.expect(TokTag::At)?;
        if self.cur_ident() != Some("rpc") {
            if self.cur().kind == TokTag::Ident {
                self.bump();
            }
            if self.cur().kind == TokTag::LParen {
                self.skip_balanced(TokTag::LParen, TokTag::RParen);
            }
            return Ok(None);
        }
        self.bump();
        if self.cur().kind == TokTag::LParen {
            let open = self.bump();
            let inner_start = open.end as usize;
            let mut depth = 1usize;
            let mut inner_end = inner_start;
            while self.cur().kind != TokTag::Eof {
                match self.cur().kind {
                    TokTag::LParen => {
                        depth += 1;
                        self.bump();
                    }
                    TokTag::RParen => {
                        depth -= 1;
                        let tok = self.bump();
                        if depth == 0 {
                            inner_end = tok.start as usize;
                            break;
                        }
                    }
                    _ => {
                        self.bump();
                    }
                }
            }
            Ok(Some(parse_rpc_decorator_args(
                &self.src[inner_start..inner_end],
            )))
        } else {
            Ok(Some(TsRpcConfig::default()))
        }
    }

    fn parse_param_list(&mut self) -> Result<Vec<String>, JsEvalError> {
        self.expect(TokTag::LParen)?;
        let mut params = Vec::new();
        while self.cur().kind != TokTag::RParen && self.cur().kind != TokTag::Eof {
            if let Some(name) = self.cur_ident() {
                params.push(name.to_owned());
                self.bump();
                if self.cur().kind == TokTag::Question {
                    self.bump();
                }
                self.skip_ts_type_annotation();
                if self.cur().kind == TokTag::Eq {
                    self.bump();
                    let _ = self.parse_expr(0, 1)?;
                }
            } else {
                self.bump();
            }
            if self.cur().kind == TokTag::Comma {
                self.bump();
            } else {
                break;
            }
        }
        self.expect(TokTag::RParen)?;
        Ok(params)
    }

    fn parse_module(&mut self) -> Result<ParsedModule, JsEvalError> {
        let mut functions: BTreeMap<String, Arc<JsFunction>> = BTreeMap::new();
        let mut initial_state: BTreeMap<String, IrValue> = BTreeMap::new();
        let mut pending_rpc: Option<TsRpcConfig> = None;

        while self.cur().kind != TokTag::Eof {
            match self.cur().kind {
                TokTag::Semi => {
                    self.bump();
                }
                TokTag::At => {
                    if let Some(cfg) = self.parse_rpc_decorator()? {
                        pending_rpc = Some(cfg);
                    }
                }
                TokTag::Ident => match self.slice(self.cur()) {
                    "export" => {
                        self.bump();
                        if self.cur_ident() == Some("default") {
                            self.bump();
                        }
                    }
                    "class" => {
                        pending_rpc = None;
                        self.bump();
                        while self.cur().kind != TokTag::LBrace && self.cur().kind != TokTag::Eof {
                            self.bump();
                        }
                        if self.cur().kind == TokTag::LBrace {
                            self.bump();
                            self.parse_class_body(&mut functions, &mut initial_state)?;
                            if self.cur().kind == TokTag::RBrace {
                                self.bump();
                            }
                        }
                    }
                    "function" => {
                        self.bump();
                        let Some(id) = self.cur_ident() else {
                            return Err(JsEvalError::ParseError {
                                message: "expected function name".into(),
                            });
                        };
                        let name = id.to_owned();
                        self.bump();
                        let params = self.parse_param_list()?;
                        self.skip_ts_type_annotation();
                        self.expect(TokTag::LBrace)?;
                        let body = self.parse_block_stmts(0)?;
                        self.expect(TokTag::RBrace)?;
                        let rpc_config = pending_rpc.take();
                        functions.insert(
                            name.clone(),
                            Arc::new(JsFunction {
                                name,
                                params,
                                body,
                                rpc_config,
                            }),
                        );
                    }
                    "let" | "const" | "var" => {
                        pending_rpc = None;
                        self.bump();
                        if let Some(name) = self.cur_ident() {
                            let key = name.to_owned();
                            self.bump();
                            self.skip_ts_type_annotation();
                            if self.cur().kind == TokTag::Eq {
                                self.bump();
                                let val_expr = self.parse_expr(0, 0)?;
                                initial_state.insert(key, eval_const_initializer(val_expr));
                            }
                            self.eat_semi();
                        }
                    }
                    _ => {
                        self.bump();
                    }
                },
                _ => {
                    self.bump();
                }
            }
        }

        Ok((functions, initial_state))
    }

    fn parse_class_body(
        &mut self,
        functions: &mut BTreeMap<String, Arc<JsFunction>>,
        initial_state: &mut BTreeMap<String, IrValue>,
    ) -> Result<(), JsEvalError> {
        let mut pending_rpc: Option<TsRpcConfig> = None;
        while self.cur().kind != TokTag::RBrace && self.cur().kind != TokTag::Eof {
            match self.cur().kind {
                TokTag::Semi => {
                    self.bump();
                }
                TokTag::At => {
                    if let Some(cfg) = self.parse_rpc_decorator()? {
                        pending_rpc = Some(cfg);
                    }
                }
                TokTag::Ident => {
                    let word = self.slice(self.cur());
                    if matches!(
                        word,
                        "public" | "private" | "protected" | "readonly" | "static" | "async"
                    ) {
                        self.bump();
                        continue;
                    }
                    let member = word.to_owned();
                    self.bump();
                    if self.cur().kind == TokTag::Question {
                        self.bump();
                    }
                    if self.cur().kind == TokTag::LParen {
                        let params = self.parse_param_list()?;
                        self.skip_ts_type_annotation();
                        if self.cur().kind == TokTag::LBrace {
                            self.bump();
                            let body = self.parse_block_stmts(0)?;
                            self.expect(TokTag::RBrace)?;
                            let rpc_config = pending_rpc.take();
                            functions.insert(
                                member.clone(),
                                Arc::new(JsFunction {
                                    name: member,
                                    params,
                                    body,
                                    rpc_config,
                                }),
                            );
                        } else {
                            pending_rpc = None;
                            self.eat_semi();
                        }
                    } else {
                        pending_rpc = None;
                        self.skip_ts_type_annotation();
                        if self.cur().kind == TokTag::Eq {
                            self.bump();
                            let val_expr = self.parse_expr(0, 0)?;
                            initial_state.insert(member, eval_const_initializer(val_expr));
                        }
                        self.eat_semi();
                    }
                }
                _ => {
                    self.bump();
                }
            }
        }
        Ok(())
    }

    fn parse_block_stmts(&mut self, depth: usize) -> Result<Vec<Stmt>, JsEvalError> {
        check_parse_depth(depth)?;
        let mut stmts = Vec::new();
        while self.cur().kind != TokTag::RBrace && self.cur().kind != TokTag::Eof {
            while self.cur().kind == TokTag::Semi {
                self.bump();
            }
            if self.cur().kind == TokTag::RBrace || self.cur().kind == TokTag::Eof {
                break;
            }
            if self.cur().kind == TokTag::LBrace {
                self.bump();
                let nested = self.parse_block_stmts(depth + 1)?;
                self.expect(TokTag::RBrace)?;
                stmts.extend(nested);
                continue;
            }
            stmts.push(self.parse_stmt(depth)?);
        }
        Ok(stmts)
    }

    fn parse_block_or_stmt(&mut self, depth: usize) -> Result<Vec<Stmt>, JsEvalError> {
        check_parse_depth(depth)?;
        if self.cur().kind == TokTag::LBrace {
            self.bump();
            let stmts = self.parse_block_stmts(depth + 1)?;
            self.expect(TokTag::RBrace)?;
            Ok(stmts)
        } else if self.cur().kind == TokTag::Eof || self.cur().kind == TokTag::RBrace {
            Ok(Vec::new())
        } else {
            let stmt = self.parse_stmt(depth + 1)?;
            Ok(vec![stmt])
        }
    }

    fn parse_stmt(&mut self, depth: usize) -> Result<Stmt, JsEvalError> {
        check_parse_depth(depth)?;
        if let Some(kw) = self.cur_ident() {
            match kw {
                "if" => return self.parse_if_stmt(depth),
                "while" => return self.parse_while_stmt(depth),
                "for" => return self.parse_for_stmt(depth),
                "return" => {
                    self.bump();
                    if matches!(self.cur().kind, TokTag::Semi | TokTag::RBrace | TokTag::Eof)
                        || self.cur().newline_before()
                    {
                        self.eat_semi();
                        return Ok(Stmt::Return(None));
                    }
                    let expr = self.parse_expr(0, depth + 1)?;
                    self.eat_semi();
                    return Ok(Stmt::Return(Some(expr)));
                }
                "let" | "const" | "var" => {
                    let stmt = self.parse_var_decl_stmt(depth)?;
                    self.eat_semi();
                    return Ok(stmt);
                }
                _ => {}
            }
        }
        let stmt = self.parse_assign_or_expr_stmt(depth)?;
        self.eat_semi();
        Ok(stmt)
    }

    fn parse_var_decl_stmt(&mut self, depth: usize) -> Result<Stmt, JsEvalError> {
        self.bump(); // let / const / var
        let Some(id) = self.cur_ident() else {
            return Err(JsEvalError::ParseError {
                message: "expected variable name in declaration".into(),
            });
        };
        let name = id.to_owned();
        self.bump();
        self.skip_ts_type_annotation();
        let init = if self.cur().kind == TokTag::Eq {
            self.bump();
            Some(self.parse_expr(0, depth + 1)?)
        } else {
            None
        };
        Ok(Stmt::VarDecl { name, init })
    }

    fn parse_assign_or_expr_stmt(&mut self, depth: usize) -> Result<Stmt, JsEvalError> {
        let lhs = self.parse_expr(0, depth + 1)?;
        if let Some(op) = assign_op_from_tok(self.cur().kind) {
            self.bump();
            let target = match lhs {
                Expr::Identifier(id) => AssignTarget::Variable(id),
                Expr::PropertyAccess { base, prop } => AssignTarget::Property { base, prop },
                Expr::IndexAccess { base, index } => AssignTarget::Index { base, index },
                other => {
                    return Err(JsEvalError::ParseError {
                        message: format!("invalid assignment target: {other:?}"),
                    });
                }
            };
            let value = self.parse_expr(0, depth + 1)?;
            Ok(Stmt::Assign { target, op, value })
        } else {
            Ok(Stmt::Expr(lhs))
        }
    }

    fn parse_if_stmt(&mut self, depth: usize) -> Result<Stmt, JsEvalError> {
        check_parse_depth(depth)?;
        self.bump(); // if
        self.expect(TokTag::LParen)?;
        let condition = self.parse_expr(0, depth + 1)?;
        self.expect(TokTag::RParen)?;
        let then_branch = self.parse_block_or_stmt(depth + 1)?;
        let else_branch = if self.cur_ident() == Some("else") {
            self.bump();
            Some(self.parse_block_or_stmt(depth + 1)?)
        } else {
            None
        };
        Ok(Stmt::If {
            condition,
            then_branch,
            else_branch,
        })
    }

    fn parse_while_stmt(&mut self, depth: usize) -> Result<Stmt, JsEvalError> {
        check_parse_depth(depth)?;
        self.bump(); // while
        self.expect(TokTag::LParen)?;
        let condition = self.parse_expr(0, depth + 1)?;
        self.expect(TokTag::RParen)?;
        let body = self.parse_block_or_stmt(depth + 1)?;
        Ok(Stmt::While { condition, body })
    }

    fn parse_for_stmt(&mut self, depth: usize) -> Result<Stmt, JsEvalError> {
        check_parse_depth(depth)?;
        self.bump(); // for
        self.expect(TokTag::LParen)?;
        let init = if self.cur().kind == TokTag::Semi {
            None
        } else if matches!(self.cur_ident(), Some("let" | "const" | "var")) {
            Some(Box::new(self.parse_var_decl_stmt(depth + 1)?))
        } else {
            Some(Box::new(self.parse_assign_or_expr_stmt(depth + 1)?))
        };
        self.expect(TokTag::Semi)?;
        let condition = if self.cur().kind == TokTag::Semi {
            None
        } else {
            Some(self.parse_expr(0, depth + 1)?)
        };
        self.expect(TokTag::Semi)?;
        let step = if self.cur().kind == TokTag::RParen {
            None
        } else {
            Some(Box::new(self.parse_assign_or_expr_stmt(depth + 1)?))
        };
        self.expect(TokTag::RParen)?;
        let body = self.parse_block_or_stmt(depth + 1)?;
        Ok(Stmt::For {
            init,
            condition,
            step,
            body,
        })
    }

    fn parse_call_args(&mut self, depth: usize) -> Result<Vec<Expr>, JsEvalError> {
        check_parse_depth(depth)?;
        self.expect(TokTag::LParen)?;
        let mut args = Vec::new();
        while self.cur().kind != TokTag::RParen && self.cur().kind != TokTag::Eof {
            args.push(self.parse_expr(0, depth)?);
            if self.cur().kind == TokTag::Comma {
                self.bump();
            } else {
                break;
            }
        }
        self.expect(TokTag::RParen)?;
        Ok(args)
    }

    fn parse_expr(&mut self, min_bp: u8, depth: usize) -> Result<Expr, JsEvalError> {
        check_parse_depth(depth)?;

        let tok = self.cur();
        let mut lhs = match tok.kind {
            TokTag::Num => {
                self.bump();
                Expr::Literal(parse_num_literal(self.slice(tok), tok.is_float(), false)?)
            }
            TokTag::Str => {
                self.bump();
                Expr::Literal(IrValue::String(self.slice(tok).to_owned()))
            }
            TokTag::Ident => {
                self.bump();
                match self.slice(tok) {
                    "true" => Expr::Literal(IrValue::Bool(true)),
                    "false" => Expr::Literal(IrValue::Bool(false)),
                    "null" | "undefined" => Expr::Literal(IrValue::Nil),
                    "new" => self.parse_expr(70, depth + 1)?,
                    s => Expr::Identifier(s.to_owned()),
                }
            }
            TokTag::Minus => {
                self.bump();
                let next = self.cur();
                if next.kind == TokTag::Num && next.start == tok.end {
                    self.bump();
                    Expr::Literal(parse_num_literal(self.slice(next), next.is_float(), true)?)
                } else {
                    let inner = self.parse_expr(70, depth + 1)?;
                    Expr::Unary {
                        op: UnaryOp::Neg,
                        expr: Box::new(inner),
                    }
                }
            }
            TokTag::Plus => {
                self.bump();
                self.parse_expr(70, depth + 1)?
            }
            TokTag::Bang => {
                self.bump();
                let inner = self.parse_expr(70, depth + 1)?;
                Expr::Unary {
                    op: UnaryOp::Not,
                    expr: Box::new(inner),
                }
            }
            TokTag::LParen => {
                self.bump();
                let inner = self.parse_expr(0, depth + 1)?;
                self.expect(TokTag::RParen)?;
                inner
            }
            TokTag::LBracket => {
                self.bump();
                let mut items = Vec::new();
                while self.cur().kind != TokTag::RBracket && self.cur().kind != TokTag::Eof {
                    items.push(self.parse_expr(0, depth + 1)?);
                    if self.cur().kind == TokTag::Comma {
                        self.bump();
                    } else {
                        break;
                    }
                }
                self.expect(TokTag::RBracket)?;
                Expr::Array(items)
            }
            TokTag::LBrace => {
                self.bump();
                let mut entries = Vec::new();
                while self.cur().kind != TokTag::RBrace && self.cur().kind != TokTag::Eof {
                    let key_tok = self.cur();
                    let is_ident = match key_tok.kind {
                        TokTag::Ident => true,
                        TokTag::Str | TokTag::Num => false,
                        other => {
                            return Err(JsEvalError::ParseError {
                                message: format!("invalid object literal key: {other:?}"),
                            });
                        }
                    };
                    let key = self.slice(key_tok).to_owned();
                    self.bump();
                    if self.cur().kind == TokTag::Colon {
                        self.bump();
                        let val = self.parse_expr(0, depth + 1)?;
                        entries.push((key, val));
                    } else if is_ident {
                        entries.push((key.clone(), Expr::Identifier(key)));
                    } else {
                        return Err(JsEvalError::ParseError {
                            message: if key_tok.kind == TokTag::Num {
                                "expected ':' after numeric key in object literal".into()
                            } else {
                                "expected ':' after string key in object literal".into()
                            },
                        });
                    }
                    if self.cur().kind == TokTag::Comma {
                        self.bump();
                    } else {
                        break;
                    }
                }
                self.expect(TokTag::RBrace)?;
                Expr::Object(entries)
            }
            other => {
                return Err(JsEvalError::ParseError {
                    message: format!("unexpected token in expression: {other:?}"),
                });
            }
        };

        // Iterative postfix & left-associative infix Pratt loop (O(N) time, O(1) stack on flat chains).
        loop {
            let cur_kind = self.cur().kind;
            if 80 >= min_bp {
                match cur_kind {
                    TokTag::Dot => {
                        self.bump();
                        let Some(prop) = self.cur_ident() else {
                            return Err(JsEvalError::ParseError {
                                message: format!(
                                    "expected property name after '.', found {:?}",
                                    self.cur().kind
                                ),
                            });
                        };
                        let prop = prop.to_owned();
                        self.bump();
                        if self.cur().kind == TokTag::LParen {
                            let args = self.parse_call_args(depth + 1)?;
                            lhs = Expr::MethodCall {
                                base: Box::new(lhs),
                                method: prop,
                                args,
                            };
                        } else {
                            lhs = Expr::PropertyAccess {
                                base: Box::new(lhs),
                                prop,
                            };
                        }
                        continue;
                    }
                    TokTag::LParen => {
                        let args = self.parse_call_args(depth + 1)?;
                        lhs = match lhs {
                            Expr::Identifier(callee) => Expr::Call { callee, args },
                            Expr::PropertyAccess { base, prop } => Expr::MethodCall {
                                base,
                                method: prop,
                                args,
                            },
                            _ => {
                                return Err(JsEvalError::ParseError {
                                    message: "invalid call target".into(),
                                });
                            }
                        };
                        continue;
                    }
                    TokTag::LBracket => {
                        self.bump();
                        let index = self.parse_expr(0, depth + 1)?;
                        self.expect(TokTag::RBracket)?;
                        lhs = Expr::IndexAccess {
                            base: Box::new(lhs),
                            index: Box::new(index),
                        };
                        continue;
                    }
                    _ => {}
                }
            }

            let Some((lbp, rbp, op)) = infix_binding_power(cur_kind) else {
                break;
            };
            if lbp < min_bp {
                break;
            }
            self.bump();
            let rhs = self.parse_expr(rbp, depth + 1)?;
            lhs = Expr::Binary {
                left: Box::new(lhs),
                op,
                right: Box::new(rhs),
            };
        }

        Ok(lhs)
    }
}

fn parse_ts_source(source: &str) -> Result<ParsedModule, JsEvalError> {
    TsPrattParser::new(source)?.parse_module()
}

fn parse_expression(s: &str) -> Result<Expr, JsEvalError> {
    let trimmed = s.trim();
    if trimmed.is_empty() {
        return Err(JsEvalError::ParseError {
            message: "empty expression".into(),
        });
    }
    let mut parser = TsPrattParser::new(trimmed)?;
    let expr = parser.parse_expr(0, 0)?;
    if parser.cur().kind != TokTag::Eof {
        return Err(JsEvalError::ParseError {
            message: format!("unexpected trailing token {:?}", parser.cur().kind),
        });
    }
    Ok(expr)
}

// =========================================================================
// Slot-indexed register bytecode compiler & executor (zero-alloc hot path)
// =========================================================================

const NO_SLOT: u16 = u16::MAX;

#[derive(Clone, Default, Debug)]
struct SlotBytecodeCache {
    compiled: BTreeMap<String, (Arc<JsFunction>, Option<Arc<CompiledSlotFunc>>)>,
    regs: Vec<SlotVal>,
    rpc_funcs: Vec<(String, TsRpcConfig)>,
    rpc_fn_count: usize,
    fn_count: usize,
}

impl SlotBytecodeCache {
    fn from_functions(functions: &BTreeMap<String, Arc<JsFunction>>) -> Self {
        let rpc_funcs = functions
            .values()
            .filter_map(|f| f.rpc_config.map(|cfg| (f.name.clone(), cfg)))
            .collect();
        let count = functions.len();
        Self {
            compiled: BTreeMap::new(),
            regs: Vec::new(),
            rpc_funcs,
            rpc_fn_count: count,
            fn_count: count,
        }
    }
}

impl PartialEq for SlotBytecodeCache {
    fn eq(&self, _other: &Self) -> bool {
        true
    }
}

#[derive(Clone, Copy, PartialEq, Debug)]
enum SlotVal {
    Nil,
    Bool(bool),
    I64(i64),
    F64(f64),
    Vec2([f32; 2]),
    Vec3([f32; 3]),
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
        }
    }

    #[inline]
    fn is_truthy(self) -> bool {
        match self {
            Self::Nil => false,
            Self::Bool(b) => b,
            Self::I64(i) => i != 0,
            Self::F64(f) => f != 0.0 && !f.is_nan(),
            Self::Vec2(_) | Self::Vec3(_) => true,
        }
    }

    #[inline]
    fn to_f64(self) -> Result<f64, JsEvalError> {
        match self {
            Self::F64(f) => Ok(f),
            Self::I64(i) => Ok(i as f64),
            other => Err(JsEvalError::TypeError {
                message: format!("expected number, got {:?}", other.into_ir()),
            }),
        }
    }

    #[inline]
    fn to_f32_opt(self) -> Option<f32> {
        match self {
            Self::F64(f) => Some(f as f32),
            Self::I64(i) => Some(i as f32),
            _ => None,
        }
    }
}

#[derive(Clone, Copy, Debug)]
enum VecProp {
    X,
    Y,
    Z,
}

impl VecProp {
    fn parse(s: &str) -> Option<Self> {
        match s {
            "x" => Some(Self::X),
            "y" => Some(Self::Y),
            "z" => Some(Self::Z),
            _ => None,
        }
    }

    fn as_str(self) -> &'static str {
        match self {
            Self::X => "x",
            Self::Y => "y",
            Self::Z => "z",
        }
    }
}

#[derive(Clone, Copy, Debug)]
enum FastBinOp {
    Div,
    Mod,
    Eq,
    Ne,
    And,
    Or,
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
}

#[derive(Clone, Copy, Debug)]
enum Math1Op {
    Abs,
    Sin,
    Cos,
    Sqrt,
    Floor,
    Ceil,
    Round,
}

#[derive(Clone, Copy, Debug)]
enum Math2Op {
    Min,
    Max,
}

#[derive(Clone, Copy, Debug)]
enum Math3Op {
    Clamp,
    Lerp,
}

#[derive(Clone, Copy, Debug)]
enum SlotOp {
    Tick,
    Move { dst: u16, src: u16 },
    Add { dst: u16, a: u16, b: u16 },
    Sub { dst: u16, a: u16, b: u16 },
    Mul { dst: u16, a: u16, b: u16 },
    Lt { dst: u16, a: u16, b: u16 },
    Le { dst: u16, a: u16, b: u16 },
    Gt { dst: u16, a: u16, b: u16 },
    Ge { dst: u16, a: u16, b: u16 },
    Bin { op: FastBinOp, dst: u16, a: u16, b: u16 },
    Neg { dst: u16, src: u16 },
    Not { dst: u16, src: u16 },
    GetProp { dst: u16, base: u16, prop: VecProp },
    SetProp { base: u16, src: u16, prop: VecProp },
    SetPropOp { base: u16, rhs: u16, prop: VecProp, op: FastAssignOp },
    MarkDirty { is_node: bool, idx: u16 },
    Math1 { func: Math1Op, dst: u16, a: u16 },
    Math2 { func: Math2Op, dst: u16, a: u16, b: u16 },
    Math3 { func: Math3Op, dst: u16, a: u16, b: u16, c: u16 },
    MakeVec2 { dst: u16, x: u16, y: u16 },
    MakeVec3 { dst: u16, x: u16, y: u16, z: u16 },
    Jump { target: u32 },
    JumpIfFalse { cond: u16, target: u32 },
    JumpIfNotLtTick { a: u16, b: u16, target: u32 },
    JumpIfNotLeTick { a: u16, b: u16, target: u32 },
    JumpIfLtTick { a: u16, b: u16, target: u32 },
    JumpIfLeTick { a: u16, b: u16, target: u32 },
    Return { src: u16 },
}

#[derive(Clone, Debug)]
struct PropBinding {
    name: String,
    slot: u16,
}

#[derive(Clone, Debug)]
struct CompiledSlotFunc {
    ops: Vec<SlotOp>,
    literals: Vec<SlotVal>,
    literal_base: usize,
    total_slots: usize,
    param_slots: Vec<u16>,
    skip_first_param: bool,
    this_props: Vec<PropBinding>,
    node_props: Vec<PropBinding>,
}

struct SlotCompiler {
    next_slot: u16,
    prescanned_locals: BTreeMap<String, u16>,
    locals: BTreeMap<String, u16>,
    this_map: BTreeMap<String, usize>,
    this_props: Vec<PropBinding>,
    node_map: BTreeMap<String, usize>,
    node_props: Vec<PropBinding>,
    literals: Vec<SlotVal>,
    literal_slots: Vec<u16>,
    prescan_done: bool,
    ops: Vec<SlotOp>,
}

impl SlotCompiler {
    fn alloc_slot(&mut self) -> Option<u16> {
        debug_assert!(!self.prescan_done, "permanent slot allocated after prescan");
        let s = self.next_slot;
        if s >= NO_SLOT - 1 {
            return None;
        }
        self.next_slot += 1;
        Some(s)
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

    fn intern_prop(
        map: &mut BTreeMap<String, usize>,
        props: &mut Vec<PropBinding>,
        next_slot: &mut u16,
        prescan_done: bool,
        name: &str,
    ) -> Option<u16> {
        if let Some(&idx) = map.get(name) {
            return Some(props[idx].slot);
        }
        debug_assert!(!prescan_done, "property slot allocated after prescan");
        let slot = *next_slot;
        if slot >= NO_SLOT - 1 {
            return None;
        }
        *next_slot += 1;
        let idx = props.len();
        map.insert(name.to_owned(), idx);
        props.push(PropBinding {
            name: name.to_owned(),
            slot,
        });
        Some(slot)
    }

    fn emit(&mut self, op: SlotOp) -> u32 {
        let idx = self.ops.len() as u32;
        self.ops.push(op);
        idx
    }

    fn emit_bin(&mut self, op: &BinOp, dst: u16, a: u16, b: u16) {
        let inst = match op {
            BinOp::Add => SlotOp::Add { dst, a, b },
            BinOp::Sub => SlotOp::Sub { dst, a, b },
            BinOp::Mul => SlotOp::Mul { dst, a, b },
            BinOp::Lt => SlotOp::Lt { dst, a, b },
            BinOp::Le => SlotOp::Le { dst, a, b },
            BinOp::Gt => SlotOp::Gt { dst, a, b },
            BinOp::Ge => SlotOp::Ge { dst, a, b },
            BinOp::Div => SlotOp::Bin { op: FastBinOp::Div, dst, a, b },
            BinOp::Mod => SlotOp::Bin { op: FastBinOp::Mod, dst, a, b },
            BinOp::Eq => SlotOp::Bin { op: FastBinOp::Eq, dst, a, b },
            BinOp::Ne => SlotOp::Bin { op: FastBinOp::Ne, dst, a, b },
            BinOp::And => SlotOp::Bin { op: FastBinOp::And, dst, a, b },
            BinOp::Or => SlotOp::Bin { op: FastBinOp::Or, dst, a, b },
        };
        self.emit(inst);
    }

    fn patch_jump(&mut self, op_idx: u32, target: u32) {
        match &mut self.ops[op_idx as usize] {
            SlotOp::Jump { target: t }
            | SlotOp::JumpIfFalse { target: t, .. }
            | SlotOp::JumpIfNotLtTick { target: t, .. }
            | SlotOp::JumpIfNotLeTick { target: t, .. }
            | SlotOp::JumpIfLtTick { target: t, .. }
            | SlotOp::JumpIfLeTick { target: t, .. } => *t = target,
            _ => unreachable!("attempted to patch non-jump op"),
        }
    }

    fn compile_block(&mut self, stmts: &[Stmt], temp_base: u16) -> Option<()> {
        for stmt in stmts {
            self.emit(SlotOp::Tick);
            self.compile_stmt(stmt, temp_base)?;
        }
        Some(())
    }

    fn compile_stmt(&mut self, stmt: &Stmt, temp_base: u16) -> Option<()> {
        let mut nt = temp_base;
        match stmt {
            Stmt::VarDecl { name, init } => {
                let slot = *self.prescanned_locals.get(name)?;
                match init {
                    Some(expr) => {
                        let r = self.compile_expr_into(expr, Some(slot), &mut nt)?;
                        if r != slot {
                            self.emit(SlotOp::Move { dst: slot, src: r });
                        }
                    }
                    None => {
                        let nil = self.intern_literal(SlotVal::Nil)?;
                        self.emit(SlotOp::Move { dst: slot, src: nil });
                    }
                }
                self.locals.insert(name.clone(), slot);
                Some(())
            }
            Stmt::Assign { target, op, value } => {
                let assign_op = FastAssignOp::from_assign(op);
                match target {
                    AssignTarget::Variable(name) => {
                        let slot = *self.locals.get(name)?;
                        match assign_op {
                            None => {
                                let r = self.compile_expr_into(value, Some(slot), &mut nt)?;
                                if r != slot {
                                    self.emit(SlotOp::Move { dst: slot, src: r });
                                }
                            }
                            Some(aop) => {
                                let rhs = self.compile_expr(value, &mut nt)?;
                                self.emit_assign_bin(aop, slot, rhs);
                            }
                        }
                        Some(())
                    }
                    AssignTarget::Property { base, prop } => match base.as_ref() {
                        Expr::Identifier(id) if id == "this" || id == "node" => {
                            let is_node = id == "node";
                            let (prop_idx, slot) = if !is_node {
                                let idx = *self.this_map.get(prop)?;
                                (idx, self.this_props[idx].slot)
                            } else {
                                let idx = *self.node_map.get(prop)?;
                                (idx, self.node_props[idx].slot)
                            };
                            match assign_op {
                                None => {
                                    let r = self.compile_expr_into(value, Some(slot), &mut nt)?;
                                    if r != slot {
                                        self.emit(SlotOp::Move { dst: slot, src: r });
                                    }
                                }
                                Some(aop) => {
                                    let rhs = self.compile_expr(value, &mut nt)?;
                                    self.emit_assign_bin(aop, slot, rhs);
                                }
                            }
                            self.emit(SlotOp::MarkDirty {
                                is_node,
                                idx: u16::try_from(prop_idx).ok()?,
                            });
                            Some(())
                        }
                        Expr::PropertyAccess { base: inner, prop: inner_prop } => {
                            let Expr::Identifier(id) = inner.as_ref() else {
                                return None;
                            };
                            if id != "node" {
                                return None;
                            }
                            let comp = VecProp::parse(prop)?;
                            let prop_idx = *self.node_map.get(inner_prop)?;
                            let base_slot = self.node_props[prop_idx].slot;
                            let rhs = self.compile_expr(value, &mut nt)?;
                            match assign_op {
                                None => self.emit(SlotOp::SetProp { base: base_slot, src: rhs, prop: comp }),
                                Some(aop) => self.emit(SlotOp::SetPropOp { base: base_slot, rhs, prop: comp, op: aop }),
                            };
                            self.emit(SlotOp::MarkDirty {
                                is_node: true,
                                idx: u16::try_from(prop_idx).ok()?,
                            });
                            Some(())
                        }
                        _ => None,
                    },
                    AssignTarget::Index { .. } => None,
                }
            }
            Stmt::Expr(expr) => {
                self.compile_expr(expr, &mut nt)?;
                Some(())
            }
            Stmt::If { condition, then_branch, else_branch } => {
                let cond = self.compile_expr(condition, &mut nt)?;
                let jf = self.emit(SlotOp::JumpIfFalse { cond, target: 0 });
                self.compile_block(then_branch, temp_base)?;
                if let Some(eb) = else_branch {
                    let je = self.emit(SlotOp::Jump { target: 0 });
                    self.patch_jump(jf, self.ops.len() as u32);
                    self.compile_block(eb, temp_base)?;
                    self.patch_jump(je, self.ops.len() as u32);
                } else {
                    self.patch_jump(jf, self.ops.len() as u32);
                }
                Some(())
            }
            Stmt::While { condition, body } => {
                if let Expr::Binary { left, op: op @ (BinOp::Lt | BinOp::Le), right } = condition {
                    let a = self.compile_expr(left, &mut nt)?;
                    let b = self.compile_expr(right, &mut nt)?;
                    let entry_op = match op {
                        BinOp::Lt => SlotOp::JumpIfNotLtTick { a, b, target: 0 },
                        BinOp::Le => SlotOp::JumpIfNotLeTick { a, b, target: 0 },
                        _ => unreachable!(),
                    };
                    let jf = self.emit(entry_op);
                    let body_pc = self.ops.len() as u32;
                    self.compile_block(body, temp_base)?;
                    let mut back_nt = temp_base;
                    let ba = self.compile_expr(left, &mut back_nt)?;
                    let bb = self.compile_expr(right, &mut back_nt)?;
                    let back_op = match op {
                        BinOp::Lt => SlotOp::JumpIfLtTick { a: ba, b: bb, target: body_pc },
                        BinOp::Le => SlotOp::JumpIfLeTick { a: ba, b: bb, target: body_pc },
                        _ => unreachable!(),
                    };
                    self.emit(back_op);
                    self.patch_jump(jf, self.ops.len() as u32);
                    return Some(());
                }
                let cond_pc = self.ops.len() as u32;
                let jf = self.emit_cond_jump_tick(condition, &mut nt)?;
                self.compile_block(body, temp_base)?;
                self.emit(SlotOp::Jump { target: cond_pc });
                self.patch_jump(jf, self.ops.len() as u32);
                Some(())
            }
            Stmt::For { init, condition, step, body } => {
                if let Some(init_stmt) = init {
                    self.compile_stmt(init_stmt, temp_base)?;
                }
                if let Some(Expr::Binary { left, op: op @ (BinOp::Lt | BinOp::Le), right }) = condition {
                    let a = self.compile_expr(left, &mut nt)?;
                    let b = self.compile_expr(right, &mut nt)?;
                    let entry_op = match op {
                        BinOp::Lt => SlotOp::JumpIfNotLtTick { a, b, target: 0 },
                        BinOp::Le => SlotOp::JumpIfNotLeTick { a, b, target: 0 },
                        _ => unreachable!(),
                    };
                    let jf = self.emit(entry_op);
                    let body_pc = self.ops.len() as u32;
                    self.compile_block(body, temp_base)?;
                    if let Some(step_stmt) = step {
                        self.compile_stmt(step_stmt, temp_base)?;
                    }
                    let mut back_nt = temp_base;
                    let ba = self.compile_expr(left, &mut back_nt)?;
                    let bb = self.compile_expr(right, &mut back_nt)?;
                    let back_op = match op {
                        BinOp::Lt => SlotOp::JumpIfLtTick { a: ba, b: bb, target: body_pc },
                        BinOp::Le => SlotOp::JumpIfLeTick { a: ba, b: bb, target: body_pc },
                        _ => unreachable!(),
                    };
                    self.emit(back_op);
                    self.patch_jump(jf, self.ops.len() as u32);
                    return Some(());
                }
                let cond_pc = self.ops.len() as u32;
                let jf = match condition {
                    Some(cond) => Some(self.emit_cond_jump_tick(cond, &mut nt)?),
                    None => {
                        self.emit(SlotOp::Tick);
                        None
                    }
                };
                self.compile_block(body, temp_base)?;
                if let Some(step_stmt) = step {
                    self.compile_stmt(step_stmt, temp_base)?;
                }
                self.emit(SlotOp::Jump { target: cond_pc });
                if let Some(j) = jf {
                    self.patch_jump(j, self.ops.len() as u32);
                }
                Some(())
            }
            Stmt::Return(expr) => {
                let src = match expr {
                    Some(e) => self.compile_expr(e, &mut nt)?,
                    None => NO_SLOT,
                };
                self.emit(SlotOp::Return { src });
                Some(())
            }
        }
    }

    fn emit_cond_jump_tick(&mut self, cond: &Expr, nt: &mut u16) -> Option<u32> {
        if let Expr::Binary { left, op: op @ (BinOp::Lt | BinOp::Le), right } = cond {
            let a = self.compile_expr(left, nt)?;
            let b = self.compile_expr(right, nt)?;
            let inst = match op {
                BinOp::Lt => SlotOp::JumpIfNotLtTick { a, b, target: 0 },
                BinOp::Le => SlotOp::JumpIfNotLeTick { a, b, target: 0 },
                _ => unreachable!(),
            };
            return Some(self.emit(inst));
        }
        self.emit(SlotOp::Tick);
        let c = self.compile_expr(cond, nt)?;
        Some(self.emit(SlotOp::JumpIfFalse { cond: c, target: 0 }))
    }

    fn emit_assign_bin(&mut self, aop: FastAssignOp, slot: u16, rhs: u16) {
        let inst = match aop {
            FastAssignOp::Add => SlotOp::Add { dst: slot, a: slot, b: rhs },
            FastAssignOp::Sub => SlotOp::Sub { dst: slot, a: slot, b: rhs },
            FastAssignOp::Mul => SlotOp::Mul { dst: slot, a: slot, b: rhs },
            FastAssignOp::Div => SlotOp::Bin { op: FastBinOp::Div, dst: slot, a: slot, b: rhs },
        };
        self.emit(inst);
    }

    fn compile_expr(&mut self, expr: &Expr, nt: &mut u16) -> Option<u16> {
        self.compile_expr_into(expr, None, nt)
    }

    fn compile_expr_into(&mut self, expr: &Expr, dst_hint: Option<u16>, nt: &mut u16) -> Option<u16> {
        match expr {
            Expr::Literal(val) => self.intern_literal(SlotVal::from_ir(val)?),
            Expr::Identifier(name) => match name.as_str() {
                "undefined" | "null" => self.intern_literal(SlotVal::Nil),
                "true" => self.intern_literal(SlotVal::Bool(true)),
                "false" => self.intern_literal(SlotVal::Bool(false)),
                _ => self.locals.get(name).copied(),
            },
            Expr::Unary { op, expr } => {
                let src = self.compile_expr(expr, nt)?;
                let dst = match dst_hint {
                    Some(d) => d,
                    None => self.alloc_temp(nt)?,
                };
                match op {
                    UnaryOp::Neg => self.emit(SlotOp::Neg { dst, src }),
                    UnaryOp::Not => self.emit(SlotOp::Not { dst, src }),
                };
                Some(dst)
            }
            Expr::Binary { left, op, right } => {
                let a = self.compile_expr(left, nt)?;
                let b = self.compile_expr(right, nt)?;
                let dst = match dst_hint {
                    Some(d) => d,
                    None => self.alloc_temp(nt)?,
                };
                self.emit_bin(op, dst, a, b);
                Some(dst)
            }
            Expr::PropertyAccess { base, prop } => {
                if let Expr::Identifier(id) = base.as_ref() {
                    if id == "this" {
                        return Some(self.this_props[*self.this_map.get(prop)?].slot);
                    }
                    if id == "node" {
                        return Some(self.node_props[*self.node_map.get(prop)?].slot);
                    }
                    if id == "Math" && prop == "PI" {
                        return self.intern_literal(SlotVal::F64(std::f64::consts::PI));
                    }
                }
                let comp = VecProp::parse(prop)?;
                let base_reg = self.compile_expr(base, nt)?;
                let dst = match dst_hint {
                    Some(d) => d,
                    None => self.alloc_temp(nt)?,
                };
                self.emit(SlotOp::GetProp { dst, base: base_reg, prop: comp });
                Some(dst)
            }
            Expr::Call { callee, args } => match callee.as_str() {
                "clamp" | "lerp" if args.len() >= 3 => {
                    let a = self.compile_expr(&args[0], nt)?;
                    let b = self.compile_expr(&args[1], nt)?;
                    let c = self.compile_expr(&args[2], nt)?;
                    for extra in args.iter().skip(3) {
                        self.compile_expr(extra, nt)?;
                    }
                    let dst = match dst_hint {
                        Some(d) => d,
                        None => self.alloc_temp(nt)?,
                    };
                    let func = if callee == "clamp" { Math3Op::Clamp } else { Math3Op::Lerp };
                    self.emit(SlotOp::Math3 { func, dst, a, b, c });
                    Some(dst)
                }
                "Vector2" | "vec2" => {
                    let x = match args.first() {
                        Some(e) => self.compile_expr(e, nt)?,
                        None => NO_SLOT,
                    };
                    let y = match args.get(1) {
                        Some(e) => self.compile_expr(e, nt)?,
                        None => NO_SLOT,
                    };
                    for extra in args.iter().skip(2) {
                        self.compile_expr(extra, nt)?;
                    }
                    let dst = match dst_hint {
                        Some(d) => d,
                        None => self.alloc_temp(nt)?,
                    };
                    self.emit(SlotOp::MakeVec2 { dst, x, y });
                    Some(dst)
                }
                "Vector3" | "vec3" => {
                    let x = match args.first() {
                        Some(e) => self.compile_expr(e, nt)?,
                        None => NO_SLOT,
                    };
                    let y = match args.get(1) {
                        Some(e) => self.compile_expr(e, nt)?,
                        None => NO_SLOT,
                    };
                    let z = match args.get(2) {
                        Some(e) => self.compile_expr(e, nt)?,
                        None => NO_SLOT,
                    };
                    for extra in args.iter().skip(3) {
                        self.compile_expr(extra, nt)?;
                    }
                    let dst = match dst_hint {
                        Some(d) => d,
                        None => self.alloc_temp(nt)?,
                    };
                    self.emit(SlotOp::MakeVec3 { dst, x, y, z });
                    Some(dst)
                }
                _ => None,
            },
            Expr::MethodCall { base, method, args } => {
                let Expr::Identifier(id) = base.as_ref() else {
                    return None;
                };
                if id != "Math" {
                    return None;
                }
                let m1 = match method.as_str() {
                    "abs" => Some(Math1Op::Abs),
                    "sin" => Some(Math1Op::Sin),
                    "cos" => Some(Math1Op::Cos),
                    "sqrt" => Some(Math1Op::Sqrt),
                    "floor" => Some(Math1Op::Floor),
                    "ceil" => Some(Math1Op::Ceil),
                    "round" => Some(Math1Op::Round),
                    _ => None,
                };
                if let Some(func) = m1 {
                    let a = match args.first() {
                        Some(e) => self.compile_expr(e, nt)?,
                        None => self.intern_literal(SlotVal::F64(0.0))?,
                    };
                    for extra in args.iter().skip(1) {
                        self.compile_expr(extra, nt)?;
                    }
                    let dst = match dst_hint {
                        Some(d) => d,
                        None => self.alloc_temp(nt)?,
                    };
                    self.emit(SlotOp::Math1 { func, dst, a });
                    return Some(dst);
                }
                let m2 = match method.as_str() {
                    "min" => Some(Math2Op::Min),
                    "max" => Some(Math2Op::Max),
                    _ => None,
                };
                if let Some(func) = m2 {
                    let a = match args.first() {
                        Some(e) => self.compile_expr(e, nt)?,
                        None => self.intern_literal(SlotVal::F64(0.0))?,
                    };
                    let b = match args.get(1) {
                        Some(e) => self.compile_expr(e, nt)?,
                        None => self.intern_literal(SlotVal::F64(0.0))?,
                    };
                    for extra in args.iter().skip(2) {
                        self.compile_expr(extra, nt)?;
                    }
                    let dst = match dst_hint {
                        Some(d) => d,
                        None => self.alloc_temp(nt)?,
                    };
                    self.emit(SlotOp::Math2 { func, dst, a, b });
                    return Some(dst);
                }
                None
            }
            Expr::IndexAccess { .. } | Expr::Array(_) | Expr::Object(_) => None,
        }
    }
}

fn compile_slot_func(func: &JsFunction) -> Option<CompiledSlotFunc> {
    let mut c = SlotCompiler {
        next_slot: 0,
        prescanned_locals: BTreeMap::new(),
        locals: BTreeMap::new(),
        this_map: BTreeMap::new(),
        this_props: Vec::new(),
        node_map: BTreeMap::new(),
        node_props: Vec::new(),
        literals: Vec::new(),
        literal_slots: Vec::new(),
        prescan_done: false,
        ops: Vec::new(),
    };

    let skip_first_param = func
        .params
        .first()
        .is_some_and(|p| p == "node" || p == "_node");
    let mut param_slots = Vec::with_capacity(func.params.len());
    for (i, param) in func.params.iter().enumerate() {
        let s = c.alloc_slot()?;
        param_slots.push(s);
        if i == 0 && skip_first_param {
            continue;
        }
        c.prescanned_locals.insert(param.clone(), s);
        c.locals.insert(param.clone(), s);
    }

    prescan_block(&func.body, &mut c)?;
    let temp_base = c.next_slot;
    c.prescan_done = true;
    c.compile_block(&func.body, temp_base)?;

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
        param_slots,
        skip_first_param,
        this_props: c.this_props,
        node_props: c.node_props,
    })
}

fn prescan_block(stmts: &[Stmt], c: &mut SlotCompiler) -> Option<()> {
    for stmt in stmts {
        prescan_stmt(stmt, c)?;
    }
    Some(())
}

fn prescan_stmt(stmt: &Stmt, c: &mut SlotCompiler) -> Option<()> {
    match stmt {
        Stmt::VarDecl { name, init } => {
            match init {
                Some(e) => prescan_expr(e, c)?,
                None => {
                    c.intern_literal(SlotVal::Nil)?;
                }
            }
            if !c.prescanned_locals.contains_key(name) {
                let s = c.alloc_slot()?;
                c.prescanned_locals.insert(name.clone(), s);
            }
            Some(())
        }
        Stmt::Assign { target, value, .. } => {
            prescan_expr(value, c)?;
            match target {
                AssignTarget::Variable(name) => {
                    c.prescanned_locals.contains_key(name).then_some(())
                }
                AssignTarget::Property { base, prop } => match base.as_ref() {
                    Expr::Identifier(id) if id == "this" => {
                        SlotCompiler::intern_prop(
                            &mut c.this_map,
                            &mut c.this_props,
                            &mut c.next_slot,
                            c.prescan_done,
                            prop,
                        )?;
                        Some(())
                    }
                    Expr::Identifier(id) if id == "node" => {
                        SlotCompiler::intern_prop(
                            &mut c.node_map,
                            &mut c.node_props,
                            &mut c.next_slot,
                            c.prescan_done,
                            prop,
                        )?;
                        Some(())
                    }
                    Expr::PropertyAccess { base: inner, prop: inner_prop } => {
                        let Expr::Identifier(id) = inner.as_ref() else {
                            return None;
                        };
                        if id != "node" {
                            return None;
                        }
                        VecProp::parse(prop)?;
                        SlotCompiler::intern_prop(
                            &mut c.node_map,
                            &mut c.node_props,
                            &mut c.next_slot,
                            c.prescan_done,
                            inner_prop,
                        )?;
                        Some(())
                    }
                    _ => None,
                },
                AssignTarget::Index { .. } => None,
            }
        }
        Stmt::Expr(expr) => prescan_expr(expr, c),
        Stmt::If { condition, then_branch, else_branch } => {
            prescan_expr(condition, c)?;
            prescan_block(then_branch, c)?;
            if let Some(eb) = else_branch {
                prescan_block(eb, c)?;
            }
            Some(())
        }
        Stmt::While { condition, body } => {
            prescan_expr(condition, c)?;
            prescan_block(body, c)
        }
        Stmt::For { init, condition, step, body } => {
            if let Some(s) = init {
                prescan_stmt(s, c)?;
            }
            if let Some(cond) = condition {
                prescan_expr(cond, c)?;
            }
            prescan_block(body, c)?;
            if let Some(s) = step {
                prescan_stmt(s, c)?;
            }
            Some(())
        }
        Stmt::Return(Some(e)) => prescan_expr(e, c),
        Stmt::Return(None) => Some(()),
    }
}

fn prescan_expr(expr: &Expr, c: &mut SlotCompiler) -> Option<()> {
    match expr {
        Expr::Literal(val) => {
            c.intern_literal(SlotVal::from_ir(val)?)?;
            Some(())
        }
        Expr::Identifier(name) => match name.as_str() {
            "undefined" | "null" => {
                c.intern_literal(SlotVal::Nil)?;
                Some(())
            }
            "true" => {
                c.intern_literal(SlotVal::Bool(true))?;
                Some(())
            }
            "false" => {
                c.intern_literal(SlotVal::Bool(false))?;
                Some(())
            }
            _ => c.prescanned_locals.contains_key(name).then_some(()),
        },
        Expr::Unary { expr, .. } => prescan_expr(expr, c),
        Expr::Binary { left, right, .. } => {
            prescan_expr(left, c)?;
            prescan_expr(right, c)
        }
        Expr::PropertyAccess { base, prop } => {
            if let Expr::Identifier(id) = base.as_ref() {
                if id == "this" {
                    SlotCompiler::intern_prop(
                        &mut c.this_map,
                        &mut c.this_props,
                        &mut c.next_slot,
                        c.prescan_done,
                        prop,
                    )?;
                    return Some(());
                }
                if id == "node" {
                    SlotCompiler::intern_prop(
                        &mut c.node_map,
                        &mut c.node_props,
                        &mut c.next_slot,
                        c.prescan_done,
                        prop,
                    )?;
                    return Some(());
                }
                if id == "Math" && prop == "PI" {
                    c.intern_literal(SlotVal::F64(std::f64::consts::PI))?;
                    return Some(());
                }
            }
            VecProp::parse(prop)?;
            prescan_expr(base, c)
        }
        Expr::Call { callee, args } => match callee.as_str() {
            "clamp" | "lerp" if args.len() >= 3 => {
                for a in args {
                    prescan_expr(a, c)?;
                }
                Some(())
            }
            "Vector2" | "vec2" | "Vector3" | "vec3" => {
                for a in args {
                    prescan_expr(a, c)?;
                }
                Some(())
            }
            _ => None,
        },
        Expr::MethodCall { base, method, args } => {
            let Expr::Identifier(id) = base.as_ref() else {
                return None;
            };
            if id != "Math" {
                return None;
            }
            match method.as_str() {
                "abs" | "sin" | "cos" | "sqrt" | "floor" | "ceil" | "round" => {
                    if args.is_empty() {
                        c.intern_literal(SlotVal::F64(0.0))?;
                    }
                }
                "min" | "max" => {
                    if args.len() < 2 {
                        c.intern_literal(SlotVal::F64(0.0))?;
                    }
                }
                _ => return None,
            }
            for a in args {
                prescan_expr(a, c)?;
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
        SlotOp::Tick | SlotOp::Jump { .. } | SlotOp::MarkDirty { .. } => {}
        SlotOp::Move { dst, src }
        | SlotOp::Neg { dst, src }
        | SlotOp::Not { dst, src }
        | SlotOp::GetProp { dst, base: src, .. }
        | SlotOp::SetProp { base: dst, src, .. }
        | SlotOp::SetPropOp { base: dst, rhs: src, .. }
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
        | SlotOp::MakeVec3 { dst, x: a, y: b, z: c } => {
            remap_slot(dst, remap);
            remap_slot(a, remap);
            remap_slot(b, remap);
            remap_slot(c, remap);
        }
        SlotOp::JumpIfFalse { cond, .. } | SlotOp::Return { src: cond } => remap_slot(cond, remap),
        SlotOp::JumpIfNotLtTick { a, b, .. }
        | SlotOp::JumpIfNotLeTick { a, b, .. }
        | SlotOp::JumpIfLtTick { a, b, .. }
        | SlotOp::JumpIfLeTick { a, b, .. } => {
            remap_slot(a, remap);
            remap_slot(b, remap);
        }
    }
}

#[inline]
fn eval_slot_bin(lhs: SlotVal, rhs: SlotVal, op: FastBinOp) -> Result<SlotVal, JsEvalError> {
    match op {
        FastBinOp::Div => match (lhs, rhs) {
            (SlotVal::I64(a), SlotVal::I64(b)) => {
                if b == 0 {
                    Err(JsEvalError::DivisionByZero)
                } else {
                    Ok(SlotVal::I64(a.wrapping_div(b)))
                }
            }
            (SlotVal::I64(a), SlotVal::F64(b)) => {
                if b == 0.0 {
                    Err(JsEvalError::DivisionByZero)
                } else {
                    Ok(SlotVal::F64(a as f64 / b))
                }
            }
            (SlotVal::F64(a), SlotVal::I64(b)) => {
                if b == 0 {
                    Err(JsEvalError::DivisionByZero)
                } else {
                    Ok(SlotVal::F64(a / b as f64))
                }
            }
            (SlotVal::F64(a), SlotVal::F64(b)) => {
                if b == 0.0 {
                    Err(JsEvalError::DivisionByZero)
                } else {
                    Ok(SlotVal::F64(a / b))
                }
            }
            _ => Err(JsEvalError::TypeError {
                message: format!("cannot divide {:?} and {:?}", lhs.into_ir(), rhs.into_ir()),
            }),
        },
        FastBinOp::Mod => match (lhs, rhs) {
            (SlotVal::I64(a), SlotVal::I64(b)) => {
                if b == 0 {
                    Err(JsEvalError::DivisionByZero)
                } else {
                    Ok(SlotVal::I64(a.wrapping_rem(b)))
                }
            }
            _ => Err(JsEvalError::TypeError {
                message: format!("cannot modulo {:?} and {:?}", lhs.into_ir(), rhs.into_ir()),
            }),
        },
        FastBinOp::Eq => Ok(SlotVal::Bool(lhs == rhs)),
        FastBinOp::Ne => Ok(SlotVal::Bool(lhs != rhs)),
        FastBinOp::And => Ok(SlotVal::Bool(lhs.is_truthy() && rhs.is_truthy())),
        FastBinOp::Or => Ok(SlotVal::Bool(lhs.is_truthy() || rhs.is_truthy())),
    }
}

#[inline]
fn eval_slot_arith(lhs: SlotVal, rhs: SlotVal, op: FastAssignOp) -> Result<SlotVal, JsEvalError> {
    match op {
        FastAssignOp::Add => match (lhs, rhs) {
            (SlotVal::I64(a), SlotVal::I64(b)) => Ok(SlotVal::I64(a.wrapping_add(b))),
            (SlotVal::F64(a), SlotVal::F64(b)) => Ok(SlotVal::F64(a + b)),
            (SlotVal::I64(a), SlotVal::F64(b)) => Ok(SlotVal::F64(a as f64 + b)),
            (SlotVal::F64(a), SlotVal::I64(b)) => Ok(SlotVal::F64(a + b as f64)),
            _ => Err(JsEvalError::TypeError {
                message: format!("cannot add {:?} and {:?}", lhs.into_ir(), rhs.into_ir()),
            }),
        },
        FastAssignOp::Sub => match (lhs, rhs) {
            (SlotVal::I64(a), SlotVal::I64(b)) => Ok(SlotVal::I64(a.wrapping_sub(b))),
            (SlotVal::F64(a), SlotVal::F64(b)) => Ok(SlotVal::F64(a - b)),
            (SlotVal::I64(a), SlotVal::F64(b)) => Ok(SlotVal::F64(a as f64 - b)),
            (SlotVal::F64(a), SlotVal::I64(b)) => Ok(SlotVal::F64(a - b as f64)),
            _ => Err(JsEvalError::TypeError {
                message: format!("cannot subtract {:?} and {:?}", lhs.into_ir(), rhs.into_ir()),
            }),
        },
        FastAssignOp::Mul => match (lhs, rhs) {
            (SlotVal::I64(a), SlotVal::I64(b)) => Ok(SlotVal::I64(a.wrapping_mul(b))),
            (SlotVal::F64(a), SlotVal::F64(b)) => Ok(SlotVal::F64(a * b)),
            (SlotVal::I64(a), SlotVal::F64(b)) => Ok(SlotVal::F64(a as f64 * b)),
            (SlotVal::F64(a), SlotVal::I64(b)) => Ok(SlotVal::F64(a * b as f64)),
            _ => Err(JsEvalError::TypeError {
                message: format!("cannot multiply {:?} and {:?}", lhs.into_ir(), rhs.into_ir()),
            }),
        },
        FastAssignOp::Div => eval_slot_bin(lhs, rhs, FastBinOp::Div),
    }
}

#[inline]
fn get_slot_prop(val: SlotVal, prop: VecProp) -> Result<SlotVal, JsEvalError> {
    match (val, prop) {
        (SlotVal::Vec2(v), VecProp::X) => Ok(SlotVal::F64(v[0] as f64)),
        (SlotVal::Vec2(v), VecProp::Y) => Ok(SlotVal::F64(v[1] as f64)),
        (SlotVal::Vec3(v), VecProp::X) => Ok(SlotVal::F64(v[0] as f64)),
        (SlotVal::Vec3(v), VecProp::Y) => Ok(SlotVal::F64(v[1] as f64)),
        (SlotVal::Vec3(v), VecProp::Z) => Ok(SlotVal::F64(v[2] as f64)),
        (other, p) => Err(JsEvalError::TypeError {
            message: format!("cannot access property '{}' on {:?}", p.as_str(), other.into_ir()),
        }),
    }
}

#[inline]
fn set_slot_prop(target: &mut SlotVal, prop: VecProp, new_val: SlotVal) -> Result<(), JsEvalError> {
    let f = new_val.to_f32_opt().unwrap_or(0.0);
    match (target, prop) {
        (SlotVal::Vec2(v), VecProp::X) => v[0] = f,
        (SlotVal::Vec2(v), VecProp::Y) => v[1] = f,
        (SlotVal::Vec3(v), VecProp::X) => v[0] = f,
        (SlotVal::Vec3(v), VecProp::Y) => v[1] = f,
        (SlotVal::Vec3(v), VecProp::Z) => v[2] = f,
        (other, p) => {
            return Err(JsEvalError::TypeError {
                message: format!("cannot set property '{}' on {:?}", p.as_str(), other.into_ir()),
            });
        }
    }
    Ok(())
}

#[inline]
fn exec_slot_ops(
    ops: &[SlotOp],
    regs: &mut [SlotVal],
    this_dirty: &mut [bool],
    node_dirty: &mut [bool],
    steps: &mut usize,
    max_budget: usize,
) -> Result<Option<SlotVal>, JsEvalError> {
    let mut pc = 0usize;
    while pc < ops.len() {
        let op = ops[pc];
        pc += 1;
        match op {
            SlotOp::Tick => {
                *steps += 1;
                if *steps > max_budget {
                    return Err(JsEvalError::BudgetExceeded { budget: max_budget });
                }
            }
            SlotOp::Move { dst, src } => regs[dst as usize] = regs[src as usize],
            SlotOp::Add { dst, a, b } => {
                regs[dst as usize] = match (regs[a as usize], regs[b as usize]) {
                    (SlotVal::I64(x), SlotVal::I64(y)) => SlotVal::I64(x.wrapping_add(y)),
                    (SlotVal::F64(x), SlotVal::F64(y)) => SlotVal::F64(x + y),
                    (SlotVal::I64(x), SlotVal::F64(y)) => SlotVal::F64(x as f64 + y),
                    (SlotVal::F64(x), SlotVal::I64(y)) => SlotVal::F64(x + y as f64),
                    (lhs, rhs) => eval_slot_arith(lhs, rhs, FastAssignOp::Add)?,
                };
            }
            SlotOp::Sub { dst, a, b } => {
                regs[dst as usize] = match (regs[a as usize], regs[b as usize]) {
                    (SlotVal::I64(x), SlotVal::I64(y)) => SlotVal::I64(x.wrapping_sub(y)),
                    (SlotVal::F64(x), SlotVal::F64(y)) => SlotVal::F64(x - y),
                    (SlotVal::I64(x), SlotVal::F64(y)) => SlotVal::F64(x as f64 - y),
                    (SlotVal::F64(x), SlotVal::I64(y)) => SlotVal::F64(x - y as f64),
                    (lhs, rhs) => eval_slot_arith(lhs, rhs, FastAssignOp::Sub)?,
                };
            }
            SlotOp::Mul { dst, a, b } => {
                regs[dst as usize] = match (regs[a as usize], regs[b as usize]) {
                    (SlotVal::I64(x), SlotVal::I64(y)) => SlotVal::I64(x.wrapping_mul(y)),
                    (SlotVal::F64(x), SlotVal::F64(y)) => SlotVal::F64(x * y),
                    (SlotVal::I64(x), SlotVal::F64(y)) => SlotVal::F64(x as f64 * y),
                    (SlotVal::F64(x), SlotVal::I64(y)) => SlotVal::F64(x * y as f64),
                    (lhs, rhs) => eval_slot_arith(lhs, rhs, FastAssignOp::Mul)?,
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
                    _ => {
                        return Err(JsEvalError::TypeError {
                            message: "unary minus requires numeric value".into(),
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
                if matches!(regs[base as usize], SlotVal::Nil) {
                    regs[base as usize] = SlotVal::Vec3([0.0, 0.0, 0.0]);
                }
                let v = regs[src as usize];
                set_slot_prop(&mut regs[base as usize], prop, v)?;
            }
            SlotOp::SetPropOp { base, rhs, prop, op } => {
                if matches!(regs[base as usize], SlotVal::Nil) {
                    regs[base as usize] = SlotVal::Vec3([0.0, 0.0, 0.0]);
                }
                let old = get_slot_prop(regs[base as usize], prop)?;
                let next = eval_slot_arith(old, regs[rhs as usize], op)?;
                set_slot_prop(&mut regs[base as usize], prop, next)?;
            }
            SlotOp::MarkDirty { is_node, idx } => {
                if is_node {
                    node_dirty[idx as usize] = true;
                } else {
                    this_dirty[idx as usize] = true;
                }
            }
            SlotOp::Math1 { func, dst, a } => {
                let v = regs[a as usize].to_f64()?;
                regs[dst as usize] = SlotVal::F64(match func {
                    Math1Op::Abs => v.abs(),
                    Math1Op::Sin => v.sin(),
                    Math1Op::Cos => v.cos(),
                    Math1Op::Sqrt => v.sqrt(),
                    Math1Op::Floor => v.floor(),
                    Math1Op::Ceil => v.ceil(),
                    Math1Op::Round => v.round(),
                });
            }
            SlotOp::Math2 { func, dst, a, b } => {
                let va = regs[a as usize].to_f64()?;
                let vb = regs[b as usize].to_f64()?;
                regs[dst as usize] = SlotVal::F64(match func {
                    Math2Op::Min => va.min(vb),
                    Math2Op::Max => va.max(vb),
                });
            }
            SlotOp::Math3 { func, dst, a, b, c } => {
                let va = regs[a as usize].to_f64()?;
                let vb = regs[b as usize].to_f64()?;
                let vc = regs[c as usize].to_f64()?;
                regs[dst as usize] = SlotVal::F64(match func {
                    Math3Op::Clamp => va.clamp(vb, vc),
                    Math3Op::Lerp => va + (vb - va) * vc,
                });
            }
            SlotOp::MakeVec2 { dst, x, y } => {
                let fx = if x == NO_SLOT { 0.0 } else { regs[x as usize].to_f32_opt().unwrap_or(0.0) };
                let fy = if y == NO_SLOT { 0.0 } else { regs[y as usize].to_f32_opt().unwrap_or(0.0) };
                regs[dst as usize] = SlotVal::Vec2([fx, fy]);
            }
            SlotOp::MakeVec3 { dst, x, y, z } => {
                let fx = if x == NO_SLOT { 0.0 } else { regs[x as usize].to_f32_opt().unwrap_or(0.0) };
                let fy = if y == NO_SLOT { 0.0 } else { regs[y as usize].to_f32_opt().unwrap_or(0.0) };
                let fz = if z == NO_SLOT { 0.0 } else { regs[z as usize].to_f32_opt().unwrap_or(0.0) };
                regs[dst as usize] = SlotVal::Vec3([fx, fy, fz]);
            }
            SlotOp::Jump { target } => pc = target as usize,
            SlotOp::JumpIfFalse { cond, target } => {
                if !regs[cond as usize].is_truthy() {
                    pc = target as usize;
                }
            }
            SlotOp::JumpIfNotLtTick { a, b, target } => {
                *steps += 1;
                if *steps > max_budget {
                    return Err(JsEvalError::BudgetExceeded { budget: max_budget });
                }
                let ok = match (regs[a as usize], regs[b as usize]) {
                    (SlotVal::I64(x), SlotVal::I64(y)) => x < y,
                    (SlotVal::F64(x), SlotVal::F64(y)) => x < y,
                    (lhs, rhs) => lhs.to_f64()? < rhs.to_f64()?,
                };
                if !ok {
                    pc = target as usize;
                }
            }
            SlotOp::JumpIfNotLeTick { a, b, target } => {
                *steps += 1;
                if *steps > max_budget {
                    return Err(JsEvalError::BudgetExceeded { budget: max_budget });
                }
                let ok = match (regs[a as usize], regs[b as usize]) {
                    (SlotVal::I64(x), SlotVal::I64(y)) => x <= y,
                    (SlotVal::F64(x), SlotVal::F64(y)) => x <= y,
                    (lhs, rhs) => lhs.to_f64()? <= rhs.to_f64()?,
                };
                if !ok {
                    pc = target as usize;
                }
            }
            SlotOp::JumpIfLtTick { a, b, target } => {
                *steps += 1;
                if *steps > max_budget {
                    return Err(JsEvalError::BudgetExceeded { budget: max_budget });
                }
                let ok = match (regs[a as usize], regs[b as usize]) {
                    (SlotVal::I64(x), SlotVal::I64(y)) => x < y,
                    (SlotVal::F64(x), SlotVal::F64(y)) => x < y,
                    (lhs, rhs) => lhs.to_f64()? < rhs.to_f64()?,
                };
                if ok {
                    pc = target as usize;
                }
            }
            SlotOp::JumpIfLeTick { a, b, target } => {
                *steps += 1;
                if *steps > max_budget {
                    return Err(JsEvalError::BudgetExceeded { budget: max_budget });
                }
                let ok = match (regs[a as usize], regs[b as usize]) {
                    (SlotVal::I64(x), SlotVal::I64(y)) => x <= y,
                    (SlotVal::F64(x), SlotVal::F64(y)) => x <= y,
                    (lhs, rhs) => lhs.to_f64()? <= rhs.to_f64()?,
                };
                if ok {
                    pc = target as usize;
                }
            }
            SlotOp::Return { src } => {
                return Ok(Some(if src == NO_SLOT { SlotVal::Nil } else { regs[src as usize] }));
            }
        }
    }
    Ok(None)
}

#[cfg(test)]
mod tests {
    use super::*;
    use foreplay_ir::NodeId;
    use std::num::NonZeroU32;

    fn make_test_node() -> IrNode {
        let mut props = BTreeMap::new();
        props.insert("speed".into(), IrValue::F64(10.0));
        props.insert("position".into(), IrValue::Vec3([0.0, 0.0, 0.0]));
        IrNode {
            id: NodeId {
                index: 1,
                generation: NonZeroU32::new(1).unwrap(),
            },
            name: "Player".into(),
            class_name: "CharacterBody3D".into(),
            parent: None,
            instance_scene: None,
            properties: props,
            groups: vec!["players".into()],
        }
    }

    #[test]
    fn ts_eval_class_lifecycle_ready_and_physics() {
        let ts_code = r#"
export class PlayerController {
    max_jump: number = 8.5;

    onReady(node: any) {
        node.health = 100;
        node.is_alive = true;
    }

    onPhysicsUpdate(node: any, dt: number) {
        node.position.y += 5.0 * dt;
        node.position.x += 2.0 * dt;
    }
}
"#;
        let mut runner = QuickJsComponentRunner::from_source("player_controller", ts_code).unwrap();
        let mut node = make_test_node();

        // Check initial state
        assert_eq!(
            runner.instance_state.get("max_jump"),
            Some(&IrValue::F64(8.5))
        );

        // Run onReady
        let res_ready = runner.call_on_ready(&mut node).unwrap();
        assert!(res_ready.steps_executed > 0);
        assert_eq!(node.properties.get("health"), Some(&IrValue::I64(100)));
        assert_eq!(node.properties.get("is_alive"), Some(&IrValue::Bool(true)));

        // Run onPhysicsUpdate
        let res_physics = runner.call_on_physics_update(&mut node, 0.1).unwrap();
        assert!(res_physics.steps_executed > 0);

        if let Some(IrValue::Vec3(pos)) = node.properties.get("position") {
            assert!((pos[0] - 0.2).abs() < 1e-4);
            assert!((pos[1] - 0.5).abs() < 1e-4);
        } else {
            panic!("expected Vec3 position");
        }
    }

    #[test]
    fn ts_eval_feel_knob_interop_in_update() {
        let ts_code = r#"
function onUpdate(node, dt, feel) {
    let accel = feel.skate_acceleration * dt;
    node.position.x += accel;
    console.log("Updated position x by", accel);
}
"#;
        let mut runner = QuickJsComponentRunner::from_source("feel_test", ts_code).unwrap();
        let mut node = make_test_node();

        let mut feel = BTreeMap::new();
        feel.insert("skate_acceleration".into(), 12.0);

        let res = runner.call_on_update(&mut node, 0.05, &feel).unwrap();
        assert_eq!(res.logs.len(), 1);
        assert!(res.logs[0].contains("Updated position x by 0.6"));

        if let Some(IrValue::Vec3(pos)) = node.properties.get("position") {
            assert!((pos[0] - 0.6).abs() < 1e-4);
        } else {
            panic!("expected Vec3 position");
        }
    }

    #[test]
    fn ts_eval_math_builtins_and_expressions() {
        let ts_code = r#"
function compute(node) {
    let s = Math.sin(0.0);
    let c = Math.cos(0.0);
    let m = Math.max(10, 20);
    return s + c + m;
}
"#;
        let mut runner = QuickJsComponentRunner::from_source("math_test", ts_code).unwrap();
        let mut node = make_test_node();

        let res = runner.call_method("compute", &mut node, &[]).unwrap();
        assert_eq!(res.return_value, Some(IrValue::F64(21.0)));

        // Evaluate expression directly
        let expr_res = runner
            .eval_expression("Math.min(100, 50) + 5", &node)
            .unwrap();
        assert_eq!(expr_res, IrValue::F64(55.0));
    }

    #[test]
    fn ts_eval_budget_guard_prevents_infinite_loops() {
        let ts_code = r#"
function loopForever(node) {
    let x = 0;
    while (true) {
        x += 1;
    }
}
"#;
        let mut runner = QuickJsComponentRunner::from_source("loop_test", ts_code)
            .unwrap()
            .with_step_budget(50);
        let mut node = make_test_node();

        let err = runner
            .call_method("loopForever", &mut node, &[])
            .unwrap_err();
        assert!(matches!(err, JsEvalError::BudgetExceeded { budget: 50 }));
    }

    fn call_ast_reference(
        runner: &mut QuickJsComponentRunner,
        method: &str,
        node: &mut IrNode,
        args: &[IrValue],
    ) -> Result<JsExecutionResult, JsEvalError> {
        let func = runner
            .functions
            .get(method)
            .cloned()
            .ok_or_else(|| JsEvalError::MethodNotFound {
                name: method.to_string(),
            })?;
        let mut host = std::mem::take(&mut runner.host);
        let res = (|| {
            let mut exec = ExecutionContext {
                budget: runner.step_budget,
                steps_taken: 0,
                call_depth: 0,
                locals: BTreeMap::new(),
                instance_state: runner.instance_state.clone(),
                node_properties: node.properties.clone(),
                node_name: node.name.clone(),
                logs: Vec::new(),
                functions: &runner.functions,
                host: &mut host,
            };
            if !exec.node_properties.contains_key("position") {
                exec.node_properties
                    .insert("position".into(), IrValue::Vec3([0.0, 0.0, 0.0]));
            }
            exec.bind_function_params(&func, args);
            let ret = exec.run_block(&func.body)?;
            exec.drain_pending_callbacks()?;
            runner.instance_state = exec.instance_state;
            node.properties = exec.node_properties;
            Ok(JsExecutionResult {
                return_value: ret,
                logs: exec.logs,
                steps_executed: exec.steps_taken,
            })
        })();
        runner.host = host;
        res
    }

    #[test]
    fn slot_vm_matches_ast_semantics_and_steps_exactly() {
        let ts_code = r#"
export class PhysicsComp {
    vel: number = 1.5;
    phase: number = 0.0;
    ticks: number = 0;

    step(node: any, n: number, dt: number): number {
        let sum: number = 0.0;
        for (let i = 0; i < n; i += 1) {
            this.phase += dt;
            let f: number = Math.sin(this.phase * Math.PI) * 2.0;
            this.vel = clamp(this.vel + (f * dt), -10.0, 10.0);
            sum += Math.max(0.0, Math.abs(Math.cos(this.phase)));
        }
        let k: number = 0;
        while (k < 4) {
            if (k == 2) {
                sum += lerp(1.0, 3.0, 0.25);
            } else {
                sum += 0.1;
            }
            k += 1;
        }
        node.position.x += this.vel * dt;
        node.position.y = Math.min(5.0, node.position.y + 0.25);
        this.ticks += 1;
        return sum + node.position.x;
    }
}
"#;
        let mut fast = QuickJsComponentRunner::from_source("fast", ts_code).unwrap();
        let mut ast = QuickJsComponentRunner::from_source("ast", ts_code).unwrap();
        let mut nf = make_test_node();
        let mut na = make_test_node();
        let args = [IrValue::I64(8), IrValue::F64(0.05)];

        for _ in 0..3 {
            let fr = fast.call_method("step", &mut nf, &args).unwrap();
            let ar = call_ast_reference(&mut ast, "step", &mut na, &args).unwrap();
            assert_eq!(fr, ar);
            assert_eq!(fast.instance_state, ast.instance_state);
            assert_eq!(nf.properties, na.properties);
        }
    }

    #[test]
    fn slot_vm_errors_budget_and_edge_cases_match_ast() {
        let ts_code = r#"
export class EdgeComp {
    divZero(node: any, x: number): number {
        return 10 / x;
    }

    spin(node: any, n: number): number {
        let acc: number = 0;
        for (let i = 0; i < n; i += 1) {
            acc += i;
        }
        return acc;
    }

    strictEq(node: any, a: any, b: any): boolean {
        return a == b;
    }

    nanTruthy(node: any, x: number): number {
        let v: number = x / 1.0;
        if (v) {
            return 1;
        }
        return 2;
    }

    emptyRet(node: any) {
        let x = 1;
        return;
    }

    badMath(node: any): number {
        return Math.sin("oops");
    }

    nestedDefault(node: any): number {
        node.offset.x += 2.5;
        return node.offset.x;
    }
}
"#;
        let mut fast = QuickJsComponentRunner::from_source("edge_fast", ts_code).unwrap();
        let mut ast = QuickJsComponentRunner::from_source("edge_ast", ts_code).unwrap();
        let mut nf = make_test_node();
        let mut na = make_test_node();

        assert_eq!(
            fast.call_method("divZero", &mut nf, &[IrValue::I64(0)]),
            Err(JsEvalError::DivisionByZero)
        );
        fast.step_budget = 6;
        ast.step_budget = 6;
        assert_eq!(
            fast.call_method("spin", &mut nf, &[IrValue::I64(10)]),
            call_ast_reference(&mut ast, "spin", &mut na, &[IrValue::I64(10)])
        );
        fast.step_budget = DEFAULT_STEP_BUDGET;
        ast.step_budget = DEFAULT_STEP_BUDGET;
        assert_eq!(
            fast.call_method("strictEq", &mut nf, &[IrValue::I64(1), IrValue::F64(1.0)])
                .unwrap()
                .return_value,
            Some(IrValue::Bool(false))
        );
        assert_eq!(
            fast.call_method("nanTruthy", &mut nf, &[IrValue::F64(f64::NAN)])
                .unwrap()
                .return_value,
            Some(IrValue::I64(2))
        );
        assert_eq!(
            fast.call_method("emptyRet", &mut nf, &[]).unwrap(),
            call_ast_reference(&mut ast, "emptyRet", &mut na, &[]).unwrap()
        );
        assert!(matches!(
            fast.call_method("badMath", &mut nf, &[]),
            Err(JsEvalError::TypeError { .. })
        ));
        assert_eq!(
            fast.call_method("nestedDefault", &mut nf, &[]).unwrap(),
            call_ast_reference(&mut ast, "nestedDefault", &mut na, &[]).unwrap()
        );
        assert_eq!(nf.properties.get("offset"), na.properties.get("offset"));
    }

    #[test]
    fn slot_vm_tracks_dynamic_this_and_node_updates_and_fn_count() {
        let ts_code = r#"
export class Dyn {
    score: number = 1;
    bump(node: any, x: number): number {
        this.score += x;
        node.extra = this.score;
        return this.score;
    }
}
"#;
        let mut runner = QuickJsComponentRunner::from_source("dyn", ts_code).unwrap();
        let mut node = make_test_node();
        assert_eq!(
            runner
                .call_method("bump", &mut node, &[IrValue::I64(4)])
                .unwrap()
                .return_value,
            Some(IrValue::I64(5))
        );
        assert_eq!(node.properties.get("extra"), Some(&IrValue::I64(5)));
        runner.instance_state.insert("score".into(), IrValue::I64(10));
        assert_eq!(
            runner
                .call_method("bump", &mut node, &[IrValue::I64(3)])
                .unwrap()
                .return_value,
            Some(IrValue::I64(13))
        );
        assert_eq!(runner.instance_state.get("score"), Some(&IrValue::I64(13)));
    }

    #[test]
    fn slot_vm_codex_review_regressions() {
        // 1. Defer missing-vector defaults until nested assignment executes.
        let ts_vec = r#"
export class VecDefault {
    run(node: any): number {
        if (node.offset == null) {
            node.offset.x = 1;
        }
        return node.offset.x;
    }
}
"#;
        let mut r_vec = QuickJsComponentRunner::from_source("vec", ts_vec).unwrap();
        let mut n_vec = make_test_node();
        assert_eq!(
            r_vec.call_method("run", &mut n_vec, &[]).unwrap().return_value,
            Some(IrValue::F64(1.0))
        );

        // 2. Track executed property writes rather than statically possible writes.
        let ts_dirty = r#"
export class DirtyCheck {
    run(node: any): number {
        if (false) {
            node.enabled = true;
            this.ghost = 9;
        }
        return 42;
    }
}
"#;
        let mut r_dirty = QuickJsComponentRunner::from_source("dirty", ts_dirty).unwrap();
        let mut n_dirty = make_test_node();
        assert_eq!(
            r_dirty.call_method("run", &mut n_dirty, &[]).unwrap().return_value,
            Some(IrValue::I64(42))
        );
        assert!(!n_dirty.properties.contains_key("enabled"));
        assert!(!r_dirty.instance_state.contains_key("ghost"));

        // 3. Replacing an existing function entry invalidates cached bytecode.
        let ts_fn = r#"
export class MutFn {
    val(): number {
        return 1;
    }
}
"#;
        let mut r_fn = QuickJsComponentRunner::from_source("mutfn", ts_fn).unwrap();
        let mut n_fn = make_test_node();
        assert_eq!(
            r_fn.call_method("val", &mut n_fn, &[]).unwrap().return_value,
            Some(IrValue::I64(1))
        );
        Arc::make_mut(r_fn.functions.get_mut("val").unwrap()).body =
            vec![Stmt::Return(Some(Expr::Literal(IrValue::I64(2))))];
        assert_eq!(
            r_fn.call_method("val", &mut n_fn, &[]).unwrap().return_value,
            Some(IrValue::I64(2))
        );
    }

    #[test]
    fn ts_eval_binary_subtraction_unary_minus_and_scientific_notation() {
        let ts_code = r#"
export class MathExpr {
    subVars(node: any, x: number, y: number): number {
        return x - y;
    }

    subChain(node: any, a: number, b: number, c: number): number {
        return a - b - c;
    }

    subNeg(node: any, x: number, y: number): number {
        return x - -y;
    }

    subGroups(node: any, a: number, b: number, c: number, d: number): number {
        return (a + b) - (c + d);
    }

    negReturn(node: any, x: number): number {
        return -x;
    }

    sciMix(node: any): number {
        return 2.5E-3 - 1e-5;
    }
}
"#;
        let mut runner = QuickJsComponentRunner::from_source("math_expr", ts_code).unwrap();
        let mut node = make_test_node();
        node.properties.insert("$foo".into(), IrValue::I64(9));
        node.properties.insert("angle".into(), IrValue::I64(10));
        node.properties.insert("v1e".into(), IrValue::I64(12));

        assert_eq!(runner.eval_expression("10 - 3", &node).unwrap(), IrValue::I64(7));
        assert_eq!(runner.eval_expression("(10) - 1", &node).unwrap(), IrValue::I64(9));
        assert_eq!(runner.eval_expression("$foo - 1", &node).unwrap(), IrValue::I64(8));
        assert_eq!(runner.eval_expression("10 - 3 - 2", &node).unwrap(), IrValue::I64(5));
        assert_eq!(runner.eval_expression("10 + -3", &node).unwrap(), IrValue::I64(7));
        assert_eq!(runner.eval_expression("(-7)", &node).unwrap(), IrValue::I64(-7));
        assert_eq!(runner.eval_expression("10 * -2", &node).unwrap(), IrValue::I64(-20));
        assert_eq!(runner.eval_expression("1e-5", &node).unwrap(), IrValue::F64(1e-5));
        assert_eq!(runner.eval_expression("2.5E-3", &node).unwrap(), IrValue::F64(2.5e-3));
        assert_eq!(runner.eval_expression("-1e-5", &node).unwrap(), IrValue::F64(-1e-5));
        assert_eq!(runner.eval_expression("1e+5", &node).unwrap(), IrValue::F64(1e5));
        assert_eq!(runner.eval_expression("1.e-5", &node).unwrap(), IrValue::F64(1e-5));
        assert_eq!(runner.eval_expression("1. + 2", &node).unwrap(), IrValue::F64(3.0));
        assert_eq!(runner.eval_expression("1. - 2", &node).unwrap(), IrValue::F64(-1.0));
        assert_eq!(runner.eval_expression("10. - 3.", &node).unwrap(), IrValue::F64(7.0));
        assert_eq!(runner.eval_expression("(1.) - 2", &node).unwrap(), IrValue::F64(-1.0));
        assert_eq!(runner.eval_expression("1. * 3", &node).unwrap(), IrValue::F64(3.0));
        assert_eq!(runner.eval_expression("-.5", &node).unwrap(), IrValue::F64(-0.5));
        assert_eq!(runner.eval_expression("1. - -.5", &node).unwrap(), IrValue::F64(1.5));
        assert!(matches!(
            runner.eval_expression("foo. + 2", &node),
            Err(JsEvalError::ParseError { .. })
        ));
        assert!(matches!(
            runner.eval_expression("v1. + 2", &node),
            Err(JsEvalError::ParseError { .. })
        ));
        assert_eq!(runner.eval_expression("angle-1", &node).unwrap(), IrValue::I64(9));
        assert_eq!(runner.eval_expression("v1e-1", &node).unwrap(), IrValue::I64(11));

        // `"a" - 1` must parse as BinOp::Sub (yielding TypeError at eval, not ParseError).
        assert!(matches!(
            runner.eval_expression("\"a\" - 1", &node),
            Err(JsEvalError::TypeError { .. })
        ));

        let mut ast = QuickJsComponentRunner::from_source("math_expr_ast", ts_code).unwrap();
        let mut na = make_test_node();

        let cases: &[(&str, &[IrValue], IrValue)] = &[
            ("subVars", &[IrValue::I64(10), IrValue::I64(3)], IrValue::I64(7)),
            (
                "subChain",
                &[IrValue::I64(10), IrValue::I64(3), IrValue::I64(2)],
                IrValue::I64(5),
            ),
            ("subNeg", &[IrValue::I64(5), IrValue::I64(3)], IrValue::I64(8)),
            (
                "subGroups",
                &[IrValue::I64(10), IrValue::I64(5), IrValue::I64(3), IrValue::I64(4)],
                IrValue::I64(8),
            ),
            ("negReturn", &[IrValue::I64(42)], IrValue::I64(-42)),
        ];
        for (method, args, expected) in cases {
            let fr = runner.call_method(method, &mut node, args).unwrap();
            let ar = call_ast_reference(&mut ast, method, &mut na, args).unwrap();
            assert_eq!(fr, ar, "slot VM vs AST mismatch for {method}");
            assert_eq!(fr.return_value.as_ref(), Some(expected), "wrong value for {method}");
        }

        let sci_res = runner.call_method("sciMix", &mut node, &[]).unwrap();
        let sci_ast = call_ast_reference(&mut ast, "sciMix", &mut na, &[]).unwrap();
        assert_eq!(sci_res, sci_ast);
        let Some(IrValue::F64(v)) = sci_res.return_value else {
            panic!("expected F64 from sciMix, got {:?}", sci_res.return_value);
        };
        assert!((v - (2.5e-3 - 1e-5)).abs() < 1e-12);
    }

    #[test]
    fn ts_eval_utf8_strings_and_escaped_quotes_around_operators() {
        let ts_code = r#"
export class Utf8Comp {
    msg: string = "café";
    check(node: any): string {
        if ("α" === "α") {
            return "café" + "!";
        }
        return "fail";
    }

    nested(node: any): string {
        if (("α" === "α") && ((10 - 3) === 7)) {
            return "é" + (10 - 3);
        }
        return "fail";
    }
}
"#;
        let mut runner = QuickJsComponentRunner::from_source("utf8", ts_code).unwrap();
        let mut node = make_test_node();

        assert_eq!(runner.instance_state.get("msg"), Some(&IrValue::String("café".into())));
        assert_eq!(
            runner.eval_expression("\"café\" + \"!\"", &node).unwrap(),
            IrValue::String("café!".into())
        );
        assert_eq!(
            runner.eval_expression("\"α\" === \"α\"", &node).unwrap(),
            IrValue::Bool(true)
        );
        assert_eq!(
            runner.eval_expression("\"é\" + (10 - 3)", &node).unwrap(),
            IrValue::String("é7".into())
        );
        assert_eq!(
            runner.eval_expression("\"αβγ\" + \"δ\"", &node).unwrap(),
            IrValue::String("αβγδ".into())
        );
        assert_eq!(
            runner.eval_expression("\"café\\\\\" + \"!\"", &node).unwrap(),
            IrValue::String("café\\\\!".into())
        );
        assert_eq!(
            runner.eval_expression("(\"café\" == \"café\")", &node).unwrap(),
            IrValue::Bool(true)
        );
        assert_eq!(
            runner.call_method("check", &mut node, &[]).unwrap().return_value,
            Some(IrValue::String("café!".into()))
        );
        assert_eq!(
            runner.call_method("nested", &mut node, &[]).unwrap().return_value,
            Some(IrValue::String("é7".into()))
        );
    }

    fn gen_ts_script_with_ops(target_ops: usize) -> String {
        // Each statement contributes ~10 ops/tokens (let/assign + binary ops + Math call).
        let stmt_count = (target_ops / 10).max(1);
        let mut s = String::with_capacity(stmt_count * 72 + 256);
        s.push_str("export class BenchComp {\n");
        s.push_str("    vel: number = 1.5;\n");
        s.push_str("    acc: number = 0.0;\n");
        s.push_str("    step(node: any, dt: number): number {\n");
        s.push_str("        let sum: number = 0.0;\n");
        for i in 0..stmt_count {
            let k = (i % 7) + 1;
            if i % 5 == 0 {
                s.push_str(&format!(
                    "        if (sum < {}.0 && dt > 0.0) {{ sum += (this.vel * dt + {}.5) * {}.0 - {}.25; }}\n",
                    (i + 1) * 10,
                    k,
                    k + 1,
                    k
                ));
            } else {
                s.push_str(&format!(
                    "        sum += (this.vel * dt + {}.0) * {}.5 - Math.abs(dt - {}.1);\n",
                    k,
                    k + 1,
                    k
                ));
            }
        }
        s.push_str("        this.acc = sum;\n");
        s.push_str("        node.position.x += sum * dt;\n");
        s.push_str("        return sum;\n");
        s.push_str("    }\n}\n");
        s
    }

    fn gen_flat_expr(num_ops: usize) -> String {
        let mut s = String::with_capacity(num_ops * 8 + 16);
        s.push('1');
        for i in 1..=num_ops {
            let op = match i % 4 {
                0 => " + ",
                1 => " - ",
                2 => " + ",
                _ => " * ",
            };
            s.push_str(op);
            s.push_str(&format!("{}", (i % 9) + 1));
        }
        s
    }

    fn bench_us(iters: usize, mut f: impl FnMut()) -> (f64, f64, f64) {
        // Warmup
        for _ in 0..2 {
            f();
        }
        let mut samples = Vec::with_capacity(iters);
        for _ in 0..iters {
            let t0 = std::time::Instant::now();
            f();
            samples.push(t0.elapsed().as_secs_f64() * 1e6);
        }
        samples.sort_by(f64::total_cmp);
        let min = samples[0];
        let p50 = samples[samples.len() / 2];
        let p99 = samples[(samples.len() * 99) / 100];
        (min, p50, p99)
    }

    #[test]
    #[ignore]
    fn bench_ts_parser_and_runtime() {
        use std::hint::black_box;

        let s200 = gen_ts_script_with_ops(200);
        let s1000 = gen_ts_script_with_ops(1_000);
        let s5000 = gen_ts_script_with_ops(5_000);
        let e200 = gen_flat_expr(200);
        let e1000 = gen_flat_expr(1_000);
        let e5000 = gen_flat_expr(5_000);

        let (min, p50, p99) = bench_us(200, || {
            let r = QuickJsComponentRunner::from_source("b200", black_box(&s200)).unwrap();
            black_box(r.functions.len());
        });
        println!("parse_script_200   ({} B): min={min:.2} us  p50={p50:.2} us  p99={p99:.2} us", s200.len());

        let (min, p50, p99) = bench_us(80, || {
            let r = QuickJsComponentRunner::from_source("b1000", black_box(&s1000)).unwrap();
            black_box(r.functions.len());
        });
        println!("parse_script_1000  ({} B): min={min:.2} us  p50={p50:.2} us  p99={p99:.2} us", s1000.len());

        let (min, p50, p99) = bench_us(20, || {
            let r = QuickJsComponentRunner::from_source("b5000", black_box(&s5000)).unwrap();
            black_box(r.functions.len());
        });
        println!("parse_script_5000  ({} B): min={min:.2} us  p50={p50:.2} us  p99={p99:.2} us", s5000.len());

        let (min, p50, p99) = bench_us(200, || {
            let e = parse_expression(black_box(&e200)).unwrap();
            black_box(e);
        });
        println!("parse_expr_200     ({} B): min={min:.2} us  p50={p50:.2} us  p99={p99:.2} us", e200.len());

        let (min, p50, p99) = bench_us(50, || {
            let e = parse_expression(black_box(&e1000)).unwrap();
            black_box(e);
        });
        println!("parse_expr_1000    ({} B): min={min:.2} us  p50={p50:.2} us  p99={p99:.2} us", e1000.len());

        let (min, p50, p99) = bench_us(30, || {
            let e = parse_expression(black_box(&e5000)).unwrap();
            black_box(e);
        });
        println!("parse_expr_5000    ({} B): min={min:.2} us  p50={p50:.2} us  p99={p99:.2} us", e5000.len());

        // SlotVM hot call benchmark
        let hot_ts = r#"
export class HotComp {
    vel: number = 1.5;
    step(node: any, dt: number): number {
        this.vel = clamp(this.vel + dt * 2.0, -10.0, 10.0);
        node.position.x += this.vel * dt;
        return this.vel;
    }
}
"#;
        let mut hot_runner = QuickJsComponentRunner::from_source("hot", hot_ts).unwrap();
        let mut hot_node = make_test_node();
        let (min, p50, p99) = bench_us(50, || {
            for _ in 0..1000 {
                let res = hot_runner
                    .call_method("step", &mut hot_node, black_box(&[IrValue::F64(0.016)]))
                    .unwrap();
                black_box(res.steps_executed);
            }
        });
        println!("slot_vm_1000_calls:         min={min:.2} us  p50={p50:.2} us  p99={p99:.2} us");

        // Script-to-script helper call benchmark (exercises Arc<JsFunction> zero-clone)
        let helper_ts = r#"
export class CallComp {
    helper(x: number): number {
        let a = x + 1;
        let b = a * 2;
        let c = b - 3;
        let d = c + 4;
        return d;
    }
    driver(node: any, n: number): number {
        let acc = 0;
        for (let i = 0; i < n; i += 1) {
            acc += this.helper(i);
        }
        return acc;
    }
}
"#;
        let mut call_runner = QuickJsComponentRunner::from_source("call", helper_ts).unwrap();
        let mut call_node = make_test_node();
        let (min, p50, p99) = bench_us(30, || {
            let res = call_runner
                .call_method("driver", &mut call_node, black_box(&[IrValue::I64(200)]))
                .unwrap();
            black_box(res.return_value);
        });
        println!("ast_200_helper_calls:       min={min:.2} us  p50={p50:.2} us  p99={p99:.2} us");
    }

    #[test]
    fn ts_eval_wrapping_i64_no_sigfpe_in_ast_and_slot_vm() {
        let ts_code = r#"
export class WrapMath {
    divOp(node: any, a: number, b: number): number {
        return a / b;
    }
    modOp(node: any, a: number, b: number): number {
        return a % b;
    }
    negOp(node: any, a: number): number {
        return -a;
    }
    addOp(node: any, a: number, b: number): number {
        return a + b;
    }
    subOp(node: any, a: number, b: number): number {
        return a - b;
    }
    mulOp(node: any, a: number, b: number): number {
        return a * b;
    }
    compoundOps(node: any, a: number, b: number): number {
        let x = a;
        x += b;
        x -= b;
        x *= 1;
        x /= -1;
        return x;
    }
}
"#;
        let mut slot = QuickJsComponentRunner::from_source("wrap_slot", ts_code).unwrap();
        let mut ast = QuickJsComponentRunner::from_source("wrap_ast", ts_code).unwrap();
        let mut ns = make_test_node();
        let mut na = make_test_node();

        let cases: &[(&str, &[IrValue], IrValue)] = &[
            ("divOp", &[IrValue::I64(i64::MIN), IrValue::I64(-1)], IrValue::I64(i64::MIN)),
            ("modOp", &[IrValue::I64(i64::MIN), IrValue::I64(-1)], IrValue::I64(0)),
            ("negOp", &[IrValue::I64(i64::MIN)], IrValue::I64(i64::MIN)),
            ("addOp", &[IrValue::I64(i64::MAX), IrValue::I64(1)], IrValue::I64(i64::MIN)),
            ("subOp", &[IrValue::I64(i64::MIN), IrValue::I64(1)], IrValue::I64(i64::MAX)),
            ("mulOp", &[IrValue::I64(i64::MAX), IrValue::I64(2)], IrValue::I64(-2)),
            ("compoundOps", &[IrValue::I64(i64::MIN), IrValue::I64(0)], IrValue::I64(i64::MIN)),
        ];

        for (method, args, expected) in cases {
            let sr = slot.call_method(method, &mut ns, args).unwrap();
            let ar = call_ast_reference(&mut ast, method, &mut na, args).unwrap();
            assert_eq!(sr, ar, "SlotVM vs AST mismatch on {method}");
            assert_eq!(sr.return_value.as_ref(), Some(expected), "wrong wrapping result for {method}");
        }

        // Division/modulo by zero still errors cleanly in both paths.
        for method in ["divOp", "modOp"] {
            let sr = slot.call_method(method, &mut ns, &[IrValue::I64(i64::MIN), IrValue::I64(0)]);
            let ar = call_ast_reference(&mut ast, method, &mut na, &[IrValue::I64(i64::MIN), IrValue::I64(0)]);
            assert_eq!(sr, Err(JsEvalError::DivisionByZero));
            assert_eq!(ar, Err(JsEvalError::DivisionByZero));
        }

        // Direct expression evaluator also wraps cleanly and parses i64::MIN literal verbatim.
        assert_eq!(
            slot.eval_expression("-9223372036854775808 / -1", &ns).unwrap(),
            IrValue::I64(i64::MIN)
        );
        assert_eq!(
            slot.eval_expression("-9223372036854775808 % -1", &ns).unwrap(),
            IrValue::I64(0)
        );
        assert_eq!(
            slot.eval_expression("-(-9223372036854775808)", &ns).unwrap(),
            IrValue::I64(i64::MIN)
        );
        assert_eq!(
            slot.eval_expression("9223372036854775807 + 1", &ns).unwrap(),
            IrValue::I64(i64::MIN)
        );
    }

    #[test]
    fn ts_eval_parse_depth_cap_blocks_deep_nesting_without_stack_overflow() {
        let deep_parens = format!("{}1{}", "(".repeat(1024), ")".repeat(1024));
        assert!(matches!(
            parse_expression(&deep_parens),
            Err(JsEvalError::ParseError { .. })
        ));

        let deep_unary = format!("{}1", "-".repeat(1024));
        assert!(matches!(
            parse_expression(&deep_unary),
            Err(JsEvalError::ParseError { .. })
        ));

        let deep_arrays = format!("{}1{}", "[".repeat(1024), "]".repeat(1024));
        assert!(matches!(
            parse_expression(&deep_arrays),
            Err(JsEvalError::ParseError { .. })
        ));

        let deep_ifs = format!(
            "function f() {{ {}return 1;{} }}",
            "if (true) { ".repeat(1024),
            " }".repeat(1024)
        );
        assert!(matches!(
            QuickJsComponentRunner::from_source("deep_ifs", &deep_ifs),
            Err(JsEvalError::ParseError { .. })
        ));

        let deep_braceless_ifs = format!(
            "function f() {{ {}return 1; }}",
            "if (true) ".repeat(1024)
        );
        assert!(matches!(
            QuickJsComponentRunner::from_source("deep_braceless", &deep_braceless_ifs),
            Err(JsEvalError::ParseError { .. })
        ));

        let deep_braces = format!(
            "function f() {{ {}return 1;{} }}",
            "{".repeat(1024),
            "}".repeat(1024)
        );
        assert!(matches!(
            QuickJsComponentRunner::from_source("deep_braces", &deep_braces),
            Err(JsEvalError::ParseError { .. })
        ));

        // Flat 5,000-op left-associative expression must parse and drop cleanly with O(1) stack.
        let flat_5000 = gen_flat_expr(5_000);
        let parsed = parse_expression(&flat_5000).expect("flat 5,000-op expr must succeed");
        drop(parsed);
    }

    #[test]
    fn ts_eval_call_depth_cap_and_arc_zero_clone_functions() {
        let inf_rec = r#"
export class InfRec {
    f(node: any): number {
        return this.f();
    }
    fact(node: any, n: number): number {
        if (n <= 1) {
            return 1;
        }
        return n * this.fact(n - 1);
    }
}
"#;
        let mut runner = QuickJsComponentRunner::from_source("inf_rec", inf_rec)
            .unwrap()
            .with_step_budget(100_000);
        let mut node = make_test_node();

        // Infinite recursion must trip MAX_CALL_DEPTH (64), NOT overflow stack or exhaust 100k step budget.
        let err = runner.call_method("f", &mut node, &[]).unwrap_err();
        assert_eq!(err, JsEvalError::CallDepthExceeded { limit: MAX_CALL_DEPTH });

        // Valid bounded recursion succeeds and restores call_depth cleanly across repeated calls.
        let f_arc_before = Arc::clone(runner.functions.get("fact").unwrap());
        let res = runner
            .call_method("fact", &mut node, &[IrValue::I64(10)])
            .unwrap();
        assert_eq!(res.return_value, Some(IrValue::I64(3_628_800)));
        assert!(Arc::ptr_eq(&f_arc_before, runner.functions.get("fact").unwrap()));
        // 1 in runner.functions + 1 in slot_cache.compiled + 1 in f_arc_before (zero AST clones).
        let refs_after_first = Arc::strong_count(&f_arc_before);
        assert_eq!(refs_after_first, 3);
        let res2 = runner
            .call_method("fact", &mut node, &[IrValue::I64(10)])
            .unwrap();
        assert_eq!(res2.return_value, Some(IrValue::I64(3_628_800)));
        assert_eq!(Arc::strong_count(&f_arc_before), refs_after_first);
    }

    #[test]
    fn ts_eval_numeric_object_literal_keys() {
        let src = r#"
export class LookupTable {
    lookup(node: any, k: string): any {
        const table = { 1: 7, 0: "zero", 1.5: "half", foo: 3, };
        return table[k];
    }
    inline_hit(node: any): any {
        return ({ 1: 7 })["1"];
    }
}
"#;
        let mut runner = QuickJsComponentRunner::from_source("lookup_table", src).unwrap();
        let mut node = make_test_node();
        assert_eq!(
            runner.call_method("inline_hit", &mut node, &[]).unwrap().return_value,
            Some(IrValue::I64(7))
        );
        assert_eq!(
            runner
                .call_method("lookup", &mut node, &[IrValue::String("1".into())])
                .unwrap()
                .return_value,
            Some(IrValue::I64(7))
        );
        assert_eq!(
            runner
                .call_method("lookup", &mut node, &[IrValue::String("0".into())])
                .unwrap()
                .return_value,
            Some(IrValue::String("zero".into()))
        );
        assert_eq!(
            runner
                .call_method("lookup", &mut node, &[IrValue::String("1.5".into())])
                .unwrap()
                .return_value,
            Some(IrValue::String("half".into()))
        );
        assert_eq!(
            runner
                .call_method("lookup", &mut node, &[IrValue::String("foo".into())])
                .unwrap()
                .return_value,
            Some(IrValue::I64(3))
        );

        // Numeric keys cannot use shorthand syntax without ':'.
        assert!(matches!(
            parse_expression("({1})"),
            Err(JsEvalError::ParseError { .. })
        ));
    }

}
