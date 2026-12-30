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

pub const DEFAULT_STEP_BUDGET: usize = 10_000;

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
    pub functions: BTreeMap<String, JsFunction>,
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

        if !self.functions.contains_key(method) {
            return Err(JsEvalError::MethodNotFound {
                name: method.to_string(),
            });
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
        let cleaned = strip_ts_types(expr_str.trim().trim_end_matches(';'));
        let expr = parse_expression(&cleaned)?;
        let mut temp_host = self.host.clone();
        let mut exec = ExecutionContext {
            budget: self.step_budget,
            steps_taken: 0,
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

    fn resolve_slot_func(&mut self, method: &str) -> Option<std::sync::Arc<CompiledSlotFunc>> {
        let fn_count = self.functions.len();
        if self.slot_cache.fn_count != fn_count {
            self.slot_cache.compiled.clear();
            self.slot_cache.fn_count = fn_count;
        }
        let func = self.functions.get(method)?;
        if let Some((cached_func, entry)) = self.slot_cache.compiled.get(method)
            && cached_func == func
        {
            return entry.clone();
        }
        let compiled = compile_slot_func(func).map(std::sync::Arc::new);
        self.slot_cache
            .compiled
            .insert(method.to_owned(), (func.clone(), compiled.clone()));
        compiled
    }

    fn try_call_slot_method(
        &mut self,
        method: &str,
        node: &mut IrNode,
        args: &[IrValue],
    ) -> Option<Result<JsExecutionResult, JsEvalError>> {
        let compiled = self.resolve_slot_func(method)?;
        if !node.properties.contains_key("position") {
            node.properties
                .insert("position".into(), IrValue::Vec3([0.0, 0.0, 0.0]));
        }

        let scratch_len = compiled.total_slots;
        if self.slot_cache.regs.len() < scratch_len {
            self.slot_cache.regs.resize(scratch_len, SlotVal::Nil);
        }
        let regs = &mut self.slot_cache.regs[..scratch_len];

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
    locals: BTreeMap<String, IrValue>,
    instance_state: BTreeMap<String, IrValue>,
    node_properties: BTreeMap<String, IrValue>,
    node_name: String,
    logs: Vec<String>,
    functions: &'a BTreeMap<String, JsFunction>,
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
        let func =
            self.functions
                .get(name)
                .cloned()
                .ok_or_else(|| JsEvalError::MethodNotFound {
                    name: name.to_owned(),
                })?;
        let saved_locals = std::mem::take(&mut self.locals);
        self.bind_function_params(&func, args);
        let result = self.run_block(&func.body);
        self.locals = saved_locals;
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
                        IrValue::I64(i) => Ok(IrValue::I64(-i)),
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
                    (IrValue::Array(arr), IrValue::I64(i)) => {
                        let idx = i as usize;
                        Ok(arr.get(idx).cloned().unwrap_or(IrValue::Nil))
                    }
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
                                IrValue::I64(i) => Some(*i as usize),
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
            (IrValue::I64(a), IrValue::I64(b)) => Ok(IrValue::I64(a + b)),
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
            (IrValue::I64(a), IrValue::I64(b)) => Ok(IrValue::I64(a - b)),
            (IrValue::I64(a), IrValue::F64(b)) => Ok(IrValue::F64(*a as f64 - b)),
            (IrValue::F64(a), IrValue::I64(b)) => Ok(IrValue::F64(a - *b as f64)),
            (IrValue::F64(a), IrValue::F64(b)) => Ok(IrValue::F64(a - b)),
            _ => Err(JsEvalError::TypeError {
                message: format!("cannot subtract {l:?} and {r:?}"),
            }),
        },
        BinOp::Mul => match (l, r) {
            (IrValue::I64(a), IrValue::I64(b)) => Ok(IrValue::I64(a * b)),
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
                    Ok(IrValue::I64(a / b))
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
                    Ok(IrValue::I64(a % b))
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
// TypeScript / JavaScript Parser
// ---------------------------------------------------------------------------

fn strip_ts_types(line: &str) -> String {
    // Basic type annotation cleaner: replaces `: Type` with empty when not in strings or object literals
    // e.g. "let x: number = 5;" -> "let x = 5;"
    // e.g. "speed: number = 10;" -> "speed = 10;"
    // e.g. "onUpdate(node: IrNode, dt: number)" -> "onUpdate(node, dt)"
    let mut out = String::with_capacity(line.len());
    let mut in_str: Option<char> = None;
    let mut prev_bs = false;
    let mut brace_depth = 0i32;
    let mut skip_until = 0usize;

    for (byte_idx, c) in line.char_indices() {
        if byte_idx < skip_until {
            continue;
        }
        if let Some(q) = in_str {
            if c == q && !prev_bs {
                in_str = None;
            }
            prev_bs = c == '\\' && !prev_bs;
            out.push(c);
            continue;
        }

        if c == '\'' || c == '"' || c == '`' {
            in_str = Some(c);
            prev_bs = false;
            out.push(c);
            continue;
        }

        if c == '{' {
            brace_depth += 1;
            out.push(c);
            continue;
        }
        if c == '}' {
            brace_depth = (brace_depth - 1).max(0);
            out.push(c);
            continue;
        }

        // Check for `: type` (never strip inside object literals `{ k: val }` or before function calls `Type(...)`)
        if c == ':' && brace_depth == 0 {
            let after_colon = &line[byte_idx + 1..];
            let ws_len = after_colon.len() - after_colon.trim_start().len();
            let rest = &after_colon[ws_len..];
            let type_len = rest
                .find(|ch: char| {
                    !(ch.is_alphanumeric() || matches!(ch, '_' | '[' | ']' | '<' | '>'))
                })
                .unwrap_or(rest.len());
            let type_token = &rest[..type_len];
            let after_type = rest[type_len..].trim_start();
            let followed_by_call_or_member =
                after_type.starts_with('(') || after_type.starts_with('.');
            // If recognized TS primitive or common type followed by '=', ',', ')', ';', '{', or EOF
            let is_type = !followed_by_call_or_member
                && (matches!(
                    type_token,
                    "number"
                        | "string"
                        | "boolean"
                        | "any"
                        | "void"
                        | "IrNode"
                        | "Record"
                        | "number[]"
                        | "string[]"
                        | "Vector2"
                        | "Vector3"
                        | "Tween"
                        | "Curve3D"
                        | "FastNoiseLite"
                        | "CharacterBody3D"
                        | "PhysicsDirectSpaceState3D"
                        | "NavigationAgent3D"
                        | "MultiplayerSynchronizer"
                        | "RayHit3D"
                ) || type_token.ends_with("[]"));

            if is_type {
                skip_until = byte_idx + 1 + ws_len + type_len;
                continue;
            }
        }

        out.push(c);
    }
    out
}

type ParsedModule = (BTreeMap<String, JsFunction>, BTreeMap<String, IrValue>);

/// Splits an expression/block starting immediately after an opening `{` at its matching `}`,
/// ignoring braces inside string literals. Returns `(body_slice, bytes_consumed_including_close)`.
fn split_matching_brace_body(after_open: &str) -> (&str, usize) {
    let mut depth = 1i32;
    let found = scan_expr_chars(after_open, |byte_idx, c, _, _| {
        if c == '{' {
            depth += 1;
        } else if c == '}' {
            depth -= 1;
            if depth == 0 {
                return std::ops::ControlFlow::Break(byte_idx);
            }
        }
        std::ops::ControlFlow::Continue(())
    });
    match found {
        Some(close_idx) => (&after_open[..close_idx], close_idx + 1),
        None => (after_open, after_open.len()),
    }
}

/// Finds the first `(` and its matching `)` in `s`, respecting strings and nested parens.
fn find_paren_span(s: &str) -> Option<(usize, usize)> {
    let open = s.find('(')?;
    let after_open = &s[open + 1..];
    let mut depth = 1i32;
    let rel_close = scan_expr_chars(after_open, |byte_idx, c, _, _| {
        if c == '(' {
            depth += 1;
        } else if c == ')' {
            depth -= 1;
            if depth == 0 {
                return std::ops::ControlFlow::Break(byte_idx);
            }
        }
        std::ops::ControlFlow::Continue(())
    })?;
    Some((open, open + 1 + rel_close))
}

fn parse_ts_source(source: &str) -> Result<ParsedModule, JsEvalError> {
    let mut functions = BTreeMap::new();
    let mut initial_state = BTreeMap::new();

    // Remove comments
    let lines: Vec<&str> = source.lines().collect();
    let mut clean_lines = Vec::new();
    let mut in_multiline_comment = false;

    for line in lines {
        let trimmed = line.trim();
        if in_multiline_comment {
            if let Some(pos) = trimmed.find("*/") {
                in_multiline_comment = false;
                clean_lines.push(&trimmed[pos + 2..]);
            }
            continue;
        }
        if trimmed.starts_with("/*") {
            if !trimmed.contains("*/") {
                in_multiline_comment = true;
            }
            continue;
        }
        if trimmed.starts_with("//") {
            continue;
        }
        // Remove trailing // comment outside string literals (preserving `"res://..."` and `'uid://...'`).
        let clean = strip_line_comment(trimmed).trim();
        if !clean.is_empty() {
            clean_lines.push(clean);
        }
    }

    let code = clean_lines.join("\n");

    // Scan for class body or top-level functions and variables using UTF-8 byte offsets.
    let mut cursor = 0usize;
    let mut pending_rpc: Option<TsRpcConfig> = None;

    while cursor < code.len() {
        let ws = code[cursor..].len() - code[cursor..].trim_start().len();
        cursor += ws;
        if cursor >= code.len() {
            break;
        }

        let remaining = &code[cursor..];

        // Check for `@rpc` or `@rpc(...)` decorator
        if remaining.starts_with("@rpc") {
            let (cfg, consumed) = parse_rpc_decorator_at(remaining);
            pending_rpc = Some(cfg);
            cursor += consumed;
            continue;
        }

        // Check for export class Foo { ... } or class Foo { ... }
        if remaining.starts_with("export default class")
            || remaining.starts_with("export class")
            || remaining.starts_with("class")
        {
            pending_rpc = None;
            if let Some(brace_pos) = remaining.find('{') {
                let (class_body, consumed) =
                    split_matching_brace_body(&remaining[brace_pos + 1..]);
                parse_class_body(class_body, &mut functions, &mut initial_state)?;
                cursor += brace_pos + 1 + consumed;
                continue;
            }
        }

        // Check for top-level function e.g. function foo(args) { ... } or export function
        if remaining.starts_with("function ")
            || remaining.starts_with("export function ")
            || remaining.starts_with("export const ")
        {
            let (func, consumed) = parse_single_function(remaining, pending_rpc.take())?;
            if let Some(f) = func {
                functions.insert(f.name.clone(), f);
            }
            cursor += consumed;
            continue;
        }

        // Top level property/variable: let/const/var x = ...;
        if (remaining.starts_with("let ")
            || remaining.starts_with("const ")
            || remaining.starts_with("var "))
            && let Some(semi) = find_top_level_char(remaining, ';')
        {
            let decl_str = &remaining[..semi];
            let cleaned = strip_ts_types(decl_str);
            if let Some((k, v)) = parse_var_declaration(&cleaned)? {
                initial_state.insert(k, v);
            }
            cursor += semi + 1;
            continue;
        }

        cursor += remaining.chars().next().map_or(1, char::len_utf8);
    }

    Ok((functions, initial_state))
}

fn parse_class_body(
    body: &str,
    functions: &mut BTreeMap<String, JsFunction>,
    initial_state: &mut BTreeMap<String, IrValue>,
) -> Result<(), JsEvalError> {
    let mut cursor = 0usize;
    let mut pending_rpc: Option<TsRpcConfig> = None;

    while cursor < body.len() {
        let ws = body[cursor..].len() - body[cursor..].trim_start().len();
        cursor += ws;
        if cursor >= body.len() {
            break;
        }

        let remaining = &body[cursor..];

        // Parse `@rpc` or `@rpc(...)` method decorator
        if remaining.starts_with("@rpc") {
            let (cfg, consumed) = parse_rpc_decorator_at(remaining);
            pending_rpc = Some(cfg);
            cursor += consumed;
            continue;
        }

        // Check for class property declaration first if semicolon precedes opening parenthesis
        let semi_pos = find_top_level_char(remaining, ';');
        let paren_pos = find_top_level_char(remaining, '(');

        if let Some(semi) = semi_pos
            && paren_pos.is_none_or(|p| semi < p)
        {
            pending_rpc = None;
            let decl_str = &remaining[..semi];
            let cleaned = strip_ts_types(decl_str);
            if let Some((k, v)) = parse_var_declaration(&cleaned)? {
                initial_state.insert(k, v);
            }
            cursor += semi + 1;
            continue;
        }

        // Check for class method e.g. "onReady(node) {" or "public onUpdate(node, dt) {"
        if let Some((open_paren, close_paren)) = find_paren_span(remaining) {
            let prefix = remaining[..open_paren].trim();
            // Prefix should be method name or optional keyword + method name
            let tokens: Vec<&str> = prefix.split_whitespace().collect();
            let method_name = tokens.last().copied().unwrap_or("");
            if is_valid_ident(method_name) && !tokens.contains(&"if") && !tokens.contains(&"while")
            {
                let params_str = &remaining[open_paren + 1..close_paren];
                let params = parse_param_list(params_str);

                // Find opening '{' of method
                if let Some(open_brace) = remaining[close_paren + 1..].find('{') {
                    let body_start = close_paren + 1 + open_brace + 1;
                    let (method_body_str, consumed) =
                        split_matching_brace_body(&remaining[body_start..]);
                    let body_stmts = parse_statements(method_body_str)?;
                    functions.insert(
                        method_name.to_string(),
                        JsFunction {
                            name: method_name.to_string(),
                            params,
                            body: body_stmts,
                            rpc_config: pending_rpc.take(),
                        },
                    );
                    cursor += body_start + consumed;
                    continue;
                }
            }
        }

        cursor += remaining.chars().next().map_or(1, char::len_utf8);
    }

    Ok(())
}

fn parse_single_function(
    remaining: &str,
    rpc_config: Option<TsRpcConfig>,
) -> Result<(Option<JsFunction>, usize), JsEvalError> {
    let fn_keyword = if remaining.starts_with("export function ") {
        "export function "
    } else if remaining.starts_with("function ") {
        "function "
    } else {
        let step = remaining.chars().next().map_or(1, char::len_utf8);
        return Ok((None, step));
    };

    let after_kw_offset = fn_keyword.len();
    let after_kw = &remaining[after_kw_offset..];
    let (paren_pos, close_paren) =
        find_paren_span(after_kw).ok_or_else(|| JsEvalError::ParseError {
            message: "expected '(' and ')' in function declaration".into(),
        })?;
    let name = after_kw[..paren_pos].trim().to_string();
    let params_str = &after_kw[paren_pos + 1..close_paren];
    let params = parse_param_list(params_str);

    let after_paren_offset = after_kw_offset + close_paren + 1;
    let open_brace = remaining[after_paren_offset..]
        .find('{')
        .ok_or_else(|| JsEvalError::ParseError {
            message: "expected '{' starting function body".into(),
        })?;

    let body_start = after_paren_offset + open_brace + 1;
    let (body_str, consumed) = split_matching_brace_body(&remaining[body_start..]);
    let body = parse_statements(body_str)?;

    Ok((
        Some(JsFunction {
            name,
            params,
            body,
            rpc_config,
        }),
        body_start + consumed,
    ))
}

fn strip_line_comment(line: &str) -> &str {
    let mut in_str: Option<char> = None;
    let mut prev_backslash = false;
    let bytes = line.as_bytes();
    for (idx, ch) in line.char_indices() {
        if let Some(quote) = in_str {
            if ch == quote && !prev_backslash {
                in_str = None;
            }
            prev_backslash = ch == '\\' && !prev_backslash;
            continue;
        }
        if ch == '\'' || ch == '"' || ch == '`' {
            in_str = Some(ch);
            prev_backslash = false;
            continue;
        }
        if ch == '/' && idx + 1 < bytes.len() && bytes[idx + 1] == b'/' {
            return &line[..idx];
        }
    }
    line
}

fn parse_rpc_decorator_at(remaining: &str) -> (TsRpcConfig, usize) {
    let after_tag = &remaining[4..]; // skip "@rpc"
    let ws = after_tag.len() - after_tag.trim_start().len();
    let rest = &after_tag[ws..];
    if rest.starts_with('(')
        && let Some((open, close)) = find_paren_span(rest)
    {
        let inner = &rest[open + 1..close];
        return (parse_rpc_decorator_args(inner), 4 + ws + close + 1);
    }
    (TsRpcConfig::default(), 4 + ws)
}

fn parse_param_list(params_str: &str) -> Vec<String> {
    let cleaned = strip_ts_types(params_str);
    cleaned
        .split(',')
        .map(|p| p.trim().to_string())
        .filter(|p| !p.is_empty())
        .collect()
}

fn parse_var_declaration(decl: &str) -> Result<Option<(String, IrValue)>, JsEvalError> {
    let trimmed = decl
        .trim()
        .trim_start_matches("export ")
        .trim_start_matches("public ")
        .trim_start_matches("let ")
        .trim_start_matches("const ")
        .trim_start_matches("var ")
        .trim();

    if let Some((left, right)) = trimmed.split_once('=') {
        let name = left.trim();
        let val_expr = parse_expression(right.trim())?;
        let empty_fns = BTreeMap::new();
        let mut temp_host = GodotTsHost::new();
        let mut exec = ExecutionContext {
            budget: 100,
            steps_taken: 0,
            locals: BTreeMap::new(),
            instance_state: BTreeMap::new(),
            node_properties: BTreeMap::new(),
            node_name: String::new(),
            logs: Vec::new(),
            functions: &empty_fns,
            host: &mut temp_host,
        };
        let evaluated = exec.eval_expr(&val_expr).unwrap_or(IrValue::Nil);
        if is_valid_ident(name) {
            return Ok(Some((name.to_string(), evaluated)));
        }
    }
    Ok(None)
}

fn parse_statements(body: &str) -> Result<Vec<Stmt>, JsEvalError> {
    let mut stmts = Vec::new();
    let mut cursor = 0usize;

    while cursor < body.len() {
        let rest = body[cursor..].trim_start_matches(|c: char| c.is_whitespace() || c == ';');
        cursor = body.len() - rest.len();
        if cursor >= body.len() {
            break;
        }

        let remaining = &body[cursor..];

        // If statement: if (...) { ... } else { ... }
        if remaining.starts_with("if")
            && remaining[2..].starts_with(|c: char| c.is_whitespace() || c == '(')
        {
            let (if_stmt, consumed) = parse_if_stmt(remaining)?;
            stmts.push(if_stmt);
            cursor += consumed;
            continue;
        }

        // While loop: while (...) { ... }
        if remaining.starts_with("while")
            && remaining[5..].starts_with(|c: char| c.is_whitespace() || c == '(')
        {
            let (while_stmt, consumed) = parse_while_stmt(remaining)?;
            stmts.push(while_stmt);
            cursor += consumed;
            continue;
        }

        // For loop: for (...) { ... }
        if remaining.starts_with("for")
            && remaining[3..].starts_with(|c: char| c.is_whitespace() || c == '(')
        {
            let (for_stmt, consumed) = parse_for_stmt(remaining)?;
            stmts.push(for_stmt);
            cursor += consumed;
            continue;
        }

        // Single statement ending with ';' or unmatched '}'
        let end = scan_expr_chars(remaining, |byte_idx, c, depth, _| {
            if depth == 0 && (c == ';' || c == '}') {
                std::ops::ControlFlow::Break(byte_idx)
            } else {
                std::ops::ControlFlow::Continue(())
            }
        })
        .unwrap_or(remaining.len());

        let trimmed = remaining[..end].trim();
        if !trimmed.is_empty() {
            let stmt = parse_single_stmt(trimmed)?;
            stmts.push(stmt);
        }

        cursor += end;
        if body.as_bytes().get(cursor) == Some(&b';') {
            cursor += 1;
        }
    }

    Ok(stmts)
}

fn parse_if_stmt(remaining: &str) -> Result<(Stmt, usize), JsEvalError> {
    let (paren_open, paren_close) =
        find_paren_span(remaining).ok_or_else(|| JsEvalError::ParseError {
            message: "expected '(' and ')' in if condition".into(),
        })?;
    let cond_str = &remaining[paren_open + 1..paren_close];
    let condition = parse_expression(cond_str.trim())?;

    let after_paren = paren_close + 1;
    let (then_branch, then_consumed) = parse_block_or_stmt(&remaining[after_paren..])?;
    let after_then = after_paren + then_consumed;

    // Check for 'else'
    let tail = &remaining[after_then..];
    let ws = tail.len() - tail.trim_start().len();
    let mut else_branch = None;
    let mut total_consumed = after_then;
    if tail[ws..].starts_with("else")
        && tail[ws + 4..].starts_with(|c: char| c.is_whitespace() || c == '{')
    {
        let after_else_kw = after_then + ws + 4;
        let (else_b, else_consumed) = parse_block_or_stmt(&remaining[after_else_kw..])?;
        else_branch = Some(else_b);
        total_consumed = after_else_kw + else_consumed;
    }

    Ok((
        Stmt::If {
            condition,
            then_branch,
            else_branch,
        },
        total_consumed,
    ))
}

fn parse_while_stmt(remaining: &str) -> Result<(Stmt, usize), JsEvalError> {
    let (paren_open, paren_close) =
        find_paren_span(remaining).ok_or_else(|| JsEvalError::ParseError {
            message: "expected '(' and ')' in while condition".into(),
        })?;
    let cond_str = &remaining[paren_open + 1..paren_close];
    let condition = parse_expression(cond_str.trim())?;

    let after_paren = paren_close + 1;
    let (body, body_consumed) = parse_block_or_stmt(&remaining[after_paren..])?;

    Ok((Stmt::While { condition, body }, after_paren + body_consumed))
}

fn parse_for_stmt(remaining: &str) -> Result<(Stmt, usize), JsEvalError> {
    let (paren_open, paren_close) =
        find_paren_span(remaining).ok_or_else(|| JsEvalError::ParseError {
            message: "expected '(' and ')' in for loop".into(),
        })?;
    let header_str = &remaining[paren_open + 1..paren_close];
    let parts: Vec<&str> = header_str.split(';').collect();

    let init = if !parts.is_empty() && !parts[0].trim().is_empty() {
        Some(Box::new(parse_single_stmt(parts[0].trim())?))
    } else {
        None
    };

    let condition = if parts.len() > 1 && !parts[1].trim().is_empty() {
        Some(parse_expression(parts[1].trim())?)
    } else {
        None
    };

    let step = if parts.len() > 2 && !parts[2].trim().is_empty() {
        Some(Box::new(parse_single_stmt(parts[2].trim())?))
    } else {
        None
    };

    let after_paren = paren_close + 1;
    let (body, body_consumed) = parse_block_or_stmt(&remaining[after_paren..])?;

    Ok((
        Stmt::For {
            init,
            condition,
            step,
            body,
        },
        after_paren + body_consumed,
    ))
}

fn parse_block_or_stmt(s: &str) -> Result<(Vec<Stmt>, usize), JsEvalError> {
    let ws = s.len() - s.trim_start().len();
    let rest = &s[ws..];
    if rest.is_empty() {
        return Ok((Vec::new(), ws));
    }

    if let Some(after_brace) = rest.strip_prefix('{') {
        let (block_str, consumed) = split_matching_brace_body(after_brace);
        let stmts = parse_statements(block_str)?;
        Ok((stmts, ws + 1 + consumed))
    } else {
        let end = scan_expr_chars(rest, |byte_idx, c, depth, _| {
            if depth == 0 && (c == ';' || c == '}') {
                std::ops::ControlFlow::Break(byte_idx)
            } else {
                std::ops::ControlFlow::Continue(())
            }
        })
        .unwrap_or(rest.len());
        let stmt = parse_single_stmt(rest[..end].trim())?;
        let semi = usize::from(rest.as_bytes().get(end) == Some(&b';'));
        Ok((vec![stmt], ws + end + semi))
    }
}

fn parse_single_stmt(s: &str) -> Result<Stmt, JsEvalError> {
    let cleaned = strip_ts_types(s.trim());

    if cleaned.starts_with("return")
        && (cleaned.len() == 6 || cleaned[6..].starts_with(char::is_whitespace))
    {
        let rest = cleaned[6..].trim();
        if rest.is_empty() {
            return Ok(Stmt::Return(None));
        }
        return Ok(Stmt::Return(Some(parse_expression(rest)?)));
    }

    if cleaned.starts_with("let ") || cleaned.starts_with("const ") || cleaned.starts_with("var ") {
        let decl = cleaned
            .trim_start_matches("let ")
            .trim_start_matches("const ")
            .trim_start_matches("var ")
            .trim();
        if let Some((left, right)) = decl.split_once('=') {
            let name = left.trim().to_string();
            let init = Some(parse_expression(right.trim())?);
            return Ok(Stmt::VarDecl { name, init });
        } else {
            return Ok(Stmt::VarDecl {
                name: decl.to_string(),
                init: None,
            });
        }
    }

    // Check for assignment: +=, -=, *=, /=, =
    // (Be careful not to confuse with == or <= or >=)
    let ops = [
        ("+=", AssignOp::AddAssign),
        ("-=", AssignOp::SubAssign),
        ("*=", AssignOp::MulAssign),
        ("/=", AssignOp::DivAssign),
        ("=", AssignOp::Assign),
    ];

    for (op_str, op_enum) in ops {
        if let Some(pos) = find_assign_op(&cleaned, op_str) {
            let left = cleaned[..pos].trim();
            let right = cleaned[pos + op_str.len()..].trim();
            let target = parse_assign_target(left)?;
            let value = parse_expression(right)?;
            return Ok(Stmt::Assign {
                target,
                op: op_enum,
                value,
            });
        }
    }

    // Otherwise it is an expression statement
    let expr = parse_expression(&cleaned)?;
    Ok(Stmt::Expr(expr))
}

fn find_assign_op(s: &str, op: &str) -> Option<usize> {
    let bytes = s.as_bytes();
    scan_expr_chars(s, |byte_idx, _, depth, _| {
        if depth == 0 && s[byte_idx..].starts_with(op) {
            if op == "=" {
                let prev_b = byte_idx.checked_sub(1).map(|i| bytes[i]);
                let next_b = bytes.get(byte_idx + 1).copied();
                if matches!(prev_b, Some(b'=' | b'!' | b'<' | b'>'))
                    || matches!(next_b, Some(b'=' | b'>'))
                {
                    return std::ops::ControlFlow::Continue(());
                }
            }
            return std::ops::ControlFlow::Break(byte_idx);
        }
        std::ops::ControlFlow::Continue(())
    })
}

fn parse_assign_target(s: &str) -> Result<AssignTarget, JsEvalError> {
    let expr = parse_expression(s)?;
    match expr {
        Expr::Identifier(id) => Ok(AssignTarget::Variable(id)),
        Expr::PropertyAccess { base, prop } => Ok(AssignTarget::Property { base, prop }),
        Expr::IndexAccess { base, index } => Ok(AssignTarget::Index { base, index }),
        _ => Err(JsEvalError::ParseError {
            message: format!("invalid assignment target: {s}"),
        }),
    }
}

// ---------------------------------------------------------------------------
// Expression Parser
// ---------------------------------------------------------------------------

fn parse_expression(s: &str) -> Result<Expr, JsEvalError> {
    let trimmed = s.trim();
    if trimmed.is_empty() {
        return Err(JsEvalError::ParseError {
            message: "empty expression".into(),
        });
    }

    // Binary Logical OR
    if let Some(pos) = find_binary_split(trimmed, "||") {
        return Ok(Expr::Binary {
            left: Box::new(parse_expression(&trimmed[..pos])?),
            op: BinOp::Or,
            right: Box::new(parse_expression(&trimmed[pos + 2..])?),
        });
    }

    // Binary Logical AND
    if let Some(pos) = find_binary_split(trimmed, "&&") {
        return Ok(Expr::Binary {
            left: Box::new(parse_expression(&trimmed[..pos])?),
            op: BinOp::And,
            right: Box::new(parse_expression(&trimmed[pos + 2..])?),
        });
    }

    // Comparisons: ===, !==, ==, !=, <=, >=, <, >
    for (op_str, op) in [
        ("===", BinOp::Eq),
        ("!==", BinOp::Ne),
        ("==", BinOp::Eq),
        ("!=", BinOp::Ne),
        ("<=", BinOp::Le),
        (">=", BinOp::Ge),
        ("<", BinOp::Lt),
        (">", BinOp::Gt),
    ] {
        if let Some(pos) = find_binary_split(trimmed, op_str) {
            return Ok(Expr::Binary {
                left: Box::new(parse_expression(&trimmed[..pos])?),
                op,
                right: Box::new(parse_expression(&trimmed[pos + op_str.len()..])?),
            });
        }
    }

    // Binary Add / Sub (UTF-8 byte-safe forward scan, rightmost top-level split for left-associativity)
    if let Some((pos, split_op)) = find_add_sub_split(trimmed) {
        return Ok(Expr::Binary {
            left: Box::new(parse_expression(&trimmed[..pos])?),
            op: split_op,
            right: Box::new(parse_expression(&trimmed[pos + 1..])?),
        });
    }

    // Binary Mul / Div / Mod
    if let Some((pos, split_op)) = find_mul_div_mod_split(trimmed) {
        return Ok(Expr::Binary {
            left: Box::new(parse_expression(&trimmed[..pos])?),
            op: split_op,
            right: Box::new(parse_expression(&trimmed[pos + 1..])?),
        });
    }

    // Unary prefix: -, !
    if let Some(rest) = trimmed.strip_prefix('!') {
        return Ok(Expr::Unary {
            op: UnaryOp::Not,
            expr: Box::new(parse_expression(rest)?),
        });
    }
    if !is_numeric_literal(trimmed)
        && let Some(rest) = trimmed.strip_prefix('-')
    {
        return Ok(Expr::Unary {
            op: UnaryOp::Neg,
            expr: Box::new(parse_expression(rest)?),
        });
    }

    // Parentheses (expr)
    if trimmed.starts_with('(') && trimmed.ends_with(')') {
        let inner = &trimmed[1..trimmed.len() - 1];
        if has_balanced_parens(inner) {
            return parse_expression(inner);
        }
    }

    // Object literal: { key: value, ... }
    if trimmed.starts_with('{')
        && trimmed.ends_with('}')
        && has_balanced_braces(&trimmed[1..trimmed.len() - 1])
    {
        let inner = &trimmed[1..trimmed.len() - 1];
        if inner.trim().is_empty() {
            return Ok(Expr::Object(Vec::new()));
        }
        let items = split_by_comma(inner)?;
        let mut entries = Vec::with_capacity(items.len());
        for item in items {
            let trimmed_item = item.trim();
            if trimmed_item.is_empty() {
                continue;
            }
            if let Some(colon) = find_top_level_char(trimmed_item, ':') {
                let raw_key = trimmed_item[..colon].trim();
                let key = raw_key
                    .trim_matches(|c| c == '"' || c == '\'' || c == '`')
                    .to_owned();
                let val_str = trimmed_item[colon + 1..].trim();
                entries.push((key, parse_expression(val_str)?));
            } else if is_valid_ident(trimmed_item) {
                // JS shorthand `{ x }` -> `{ x: x }`
                entries.push((
                    trimmed_item.to_owned(),
                    Expr::Identifier(trimmed_item.to_owned()),
                ));
            } else {
                return Err(JsEvalError::ParseError {
                    message: format!("invalid object literal entry: `{trimmed_item}`"),
                });
            }
        }
        return Ok(Expr::Object(entries));
    }

    // `new ClassName(...)` constructor syntax
    if let Some(rest) = trimmed.strip_prefix("new ") {
        let after_new = rest.trim();
        if !after_new.is_empty() {
            return parse_expression(after_new);
        }
    }

    // Array literal: [ ... ]
    if trimmed.starts_with('[')
        && trimmed.ends_with(']')
        && has_balanced_delims(&trimmed[1..trimmed.len() - 1], '[', ']')
    {
        let inner = &trimmed[1..trimmed.len() - 1];
        if inner.trim().is_empty() {
            return Ok(Expr::Array(Vec::new()));
        }
        let items = split_by_comma(inner)?;
        let exprs = items
            .iter()
            .map(|s| parse_expression(s))
            .collect::<Result<_, _>>()?;
        return Ok(Expr::Array(exprs));
    }

    // Parse numeric literal before dot / property check
    if is_numeric_literal(trimmed) {
        if trimmed.contains(['.', 'e', 'E']) {
            if let Ok(f) = trimmed.parse::<f64>() {
                return Ok(Expr::Literal(IrValue::F64(f)));
            }
        } else if let Ok(i) = trimmed.parse::<i64>() {
            return Ok(Expr::Literal(IrValue::I64(i)));
        } else if let Ok(f) = trimmed.parse::<f64>() {
            return Ok(Expr::Literal(IrValue::F64(f)));
        }
    }

    // String literal: '...' or "..." or `...`
    if trimmed.len() >= 2
        && ((trimmed.starts_with('"') && trimmed.ends_with('"'))
            || (trimmed.starts_with('\'') && trimmed.ends_with('\''))
            || (trimmed.starts_with('`') && trimmed.ends_with('`')))
    {
        let content = &trimmed[1..trimmed.len() - 1];
        return Ok(Expr::Literal(IrValue::String(content.to_string())));
    }

    // Boolean / Null literals
    if trimmed == "true" {
        return Ok(Expr::Literal(IrValue::Bool(true)));
    }
    if trimmed == "false" {
        return Ok(Expr::Literal(IrValue::Bool(false)));
    }
    if trimmed == "null" || trimmed == "undefined" {
        return Ok(Expr::Literal(IrValue::Nil));
    }

    // Postfix operations: index access a[b] or method call a.foo(b) or prop access a.b
    if trimmed.ends_with(']')
        && let Some(pos) = find_matching_open_delim(trimmed, '[', ']')
        && pos > 0
    {
        let base = &trimmed[..pos];
        let idx = &trimmed[pos + 1..trimmed.len() - 1];
        return Ok(Expr::IndexAccess {
            base: Box::new(parse_expression(base)?),
            index: Box::new(parse_expression(idx)?),
        });
    }

    if trimmed.ends_with(')')
        && let Some(pos) = find_matching_open_delim(trimmed, '(', ')')
    {
        let callee_part = trimmed[..pos].trim();
        let args_part = &trimmed[pos + 1..trimmed.len() - 1];
        let raw_args = if args_part.trim().is_empty() {
            Vec::new()
        } else {
            split_by_comma(args_part)?
        };
        let args = raw_args
            .iter()
            .map(|s| parse_expression(s))
            .collect::<Result<Vec<_>, _>>()?;

        if let Some(dot_idx) = rfind_top_level_dot(callee_part) {
            let base_str = &callee_part[..dot_idx];
            let method = &callee_part[dot_idx + 1..];
            if is_valid_ident(method) {
                return Ok(Expr::MethodCall {
                    base: Box::new(parse_expression(base_str)?),
                    method: method.to_string(),
                    args,
                });
            }
        } else if is_valid_ident(callee_part) {
            return Ok(Expr::Call {
                callee: callee_part.to_string(),
                args,
            });
        }
    }

    // Property access: a.b (make sure 'b' is a valid identifier and 'a' is not a number)
    if let Some(dot_idx) = rfind_top_level_dot(trimmed) {
        let prop = &trimmed[dot_idx + 1..];
        let base_str = &trimmed[..dot_idx];
        if is_valid_ident(prop) && !base_str.chars().all(|c| c.is_ascii_digit()) {
            return Ok(Expr::PropertyAccess {
                base: Box::new(parse_expression(base_str)?),
                prop: prop.to_string(),
            });
        }
    }

    // Plain Identifier
    if is_valid_ident(trimmed) {
        return Ok(Expr::Identifier(trimmed.to_string()));
    }

    Err(JsEvalError::ParseError {
        message: format!("unrecognized expression: '{trimmed}'"),
    })
}

/// Scans `s` forward by UTF-8 `char_indices()`, skipping quoted string contents with
/// accurate backslash-escape tracking and reporting `(byte_idx, char, depth_before, prev_non_ws)`.
fn scan_expr_chars<T>(
    s: &str,
    mut on_char: impl FnMut(usize, char, i32, Option<(usize, char)>) -> std::ops::ControlFlow<T>,
) -> Option<T> {
    let mut depth = 0i32;
    let mut in_str: Option<char> = None;
    let mut prev_bs = false;
    let mut prev_non_ws: Option<(usize, char)> = None;

    for (byte_idx, c) in s.char_indices() {
        if let Some(q) = in_str {
            if c == q && !prev_bs {
                in_str = None;
                prev_non_ws = Some((byte_idx, q));
            }
            prev_bs = c == '\\' && !prev_bs;
            continue;
        }
        if c == '\'' || c == '"' || c == '`' {
            in_str = Some(c);
            prev_bs = false;
            continue;
        }
        if let std::ops::ControlFlow::Break(val) = on_char(byte_idx, c, depth, prev_non_ws) {
            return Some(val);
        }
        if c == '(' || c == '[' || c == '{' {
            depth += 1;
        } else if c == ')' || c == ']' || c == '}' {
            depth -= 1;
        }
        if !c.is_whitespace() {
            prev_non_ws = Some((byte_idx, c));
        }
    }
    None
}

fn is_trailing_dot_number_at(s: &str, dot_idx: usize) -> bool {
    let bytes = s.as_bytes();
    if dot_idx == 0 || bytes[dot_idx] != b'.' {
        return false;
    }
    let mut i = dot_idx;
    while i > 0 && bytes[i - 1].is_ascii_digit() {
        i -= 1;
    }
    if i == dot_idx {
        return false;
    }
    if i > 0
        && let Some(before) = s[..i].chars().next_back()
        && (before.is_alphanumeric() || matches!(before, '_' | '$' | '.'))
    {
        return false;
    }
    true
}

#[inline]
fn is_operand_end(s: &str, prev: Option<(usize, char)>) -> bool {
    let Some((prev_idx, c)) = prev else {
        return false;
    };
    if c.is_alphanumeric() || matches!(c, '_' | '$' | ')' | ']' | '}' | '"' | '\'' | '`') {
        return true;
    }
    c == '.' && is_trailing_dot_number_at(s, prev_idx)
}

/// Returns true when `+`/`-` at `byte_idx` is the exponent sign of a numeric literal
/// such as `1e-5`, `2.5E-3`, or `1e+5` (and false for identifiers like `angle-1` or `v1e-1`).
fn is_scientific_exponent_sign(s: &str, byte_idx: usize) -> bool {
    let bytes = s.as_bytes();
    if byte_idx == 0 || !matches!(bytes[byte_idx - 1], b'e' | b'E') {
        return false;
    }
    if !bytes.get(byte_idx + 1).is_some_and(|b| b.is_ascii_digit()) {
        return false;
    }
    let mut i = byte_idx - 1;
    let mut has_digit = false;
    let mut dot_seen = false;
    while i > 0 {
        let b = bytes[i - 1];
        if b.is_ascii_digit() {
            has_digit = true;
            i -= 1;
        } else if b == b'.' && !dot_seen {
            dot_seen = true;
            i -= 1;
        } else {
            break;
        }
    }
    if !has_digit {
        return false;
    }
    if i > 0
        && let Some(before) = s[..i].chars().next_back()
        && (before.is_alphanumeric() || before == '_' || before == '$')
    {
        return false;
    }
    true
}

fn find_add_sub_split(s: &str) -> Option<(usize, BinOp)> {
    let mut split = None;
    scan_expr_chars(s, |byte_idx, c, depth, prev_non_ws| {
        if depth == 0
            && (c == '+' || c == '-')
            && is_operand_end(s, prev_non_ws)
            && !is_scientific_exponent_sign(s, byte_idx)
        {
            let op = if c == '+' { BinOp::Add } else { BinOp::Sub };
            split = Some((byte_idx, op));
        }
        std::ops::ControlFlow::<()>::Continue(())
    });
    split
}

fn find_mul_div_mod_split(s: &str) -> Option<(usize, BinOp)> {
    let mut split = None;
    scan_expr_chars(s, |byte_idx, c, depth, _| {
        if depth == 0 && matches!(c, '*' | '/' | '%') {
            let op = match c {
                '*' => BinOp::Mul,
                '/' => BinOp::Div,
                _ => BinOp::Mod,
            };
            split = Some((byte_idx, op));
        }
        std::ops::ControlFlow::<()>::Continue(())
    });
    split
}

fn find_matching_open_delim(s: &str, open: char, close: char) -> Option<usize> {
    let last_byte = s.len().checked_sub(close.len_utf8())?;
    let mut candidate = None;
    scan_expr_chars(s, |byte_idx, c, depth, _| {
        if depth == 0 && c == open {
            candidate = Some(byte_idx);
        } else if depth == 1 && c == close {
            if byte_idx == last_byte {
                return std::ops::ControlFlow::Break(candidate);
            }
            candidate = None;
        }
        std::ops::ControlFlow::Continue(())
    })
    .flatten()
}

fn find_binary_split(s: &str, op: &str) -> Option<usize> {
    scan_expr_chars(s, |byte_idx, _, depth, _| {
        if depth == 0 && s[byte_idx..].starts_with(op) {
            std::ops::ControlFlow::Break(byte_idx)
        } else {
            std::ops::ControlFlow::Continue(())
        }
    })
}

fn split_by_comma(s: &str) -> Result<Vec<&str>, JsEvalError> {
    let mut result = Vec::new();
    let mut start = 0usize;
    scan_expr_chars(s, |byte_idx, c, depth, _| {
        if depth == 0 && c == ',' {
            result.push(s[start..byte_idx].trim());
            start = byte_idx + 1;
        }
        std::ops::ControlFlow::<()>::Continue(())
    });
    if start < s.len() {
        result.push(s[start..].trim());
    }
    Ok(result)
}

fn has_balanced_delims(s: &str, open: char, close: char) -> bool {
    let mut depth = 0i32;
    let underflow = scan_expr_chars(s, |_, c, _, _| {
        if c == open {
            depth += 1;
        } else if c == close {
            depth -= 1;
            if depth < 0 {
                return std::ops::ControlFlow::Break(());
            }
        }
        std::ops::ControlFlow::Continue(())
    });
    underflow.is_none() && depth == 0
}

fn has_balanced_parens(s: &str) -> bool {
    has_balanced_delims(s, '(', ')')
}

fn has_balanced_braces(s: &str) -> bool {
    has_balanced_delims(s, '{', '}')
}

fn find_top_level_char(s: &str, target: char) -> Option<usize> {
    scan_expr_chars(s, |idx, c, depth, _| {
        if depth == 0 && c == target {
            std::ops::ControlFlow::Break(idx)
        } else {
            std::ops::ControlFlow::Continue(())
        }
    })
}

fn rfind_top_level_dot(s: &str) -> Option<usize> {
    let mut last_dot = None;
    scan_expr_chars(s, |idx, c, depth, _| {
        if depth == 0 && c == '.' {
            last_dot = Some(idx);
        }
        std::ops::ControlFlow::<()>::Continue(())
    });
    last_dot
}

fn is_valid_ident(s: &str) -> bool {
    if s.is_empty() {
        return false;
    }
    let mut chars = s.chars();
    let first = chars.next().unwrap();
    if !first.is_alphabetic() && first != '_' && first != '$' {
        return false;
    }
    chars.all(|c| c.is_alphanumeric() || c == '_' || c == '$')
}

fn is_numeric_literal(s: &str) -> bool {
    let trimmed = s.trim();
    let body = trimmed
        .strip_prefix('-')
        .or_else(|| trimmed.strip_prefix('+'))
        .unwrap_or(trimmed);
    if body.is_empty() {
        return false;
    }
    let (mantissa, exp_opt) = match body.find(['e', 'E']) {
        Some(idx) => (&body[..idx], Some(&body[idx + 1..])),
        None => (body, None),
    };
    let mut dot_seen = false;
    let mut has_digit = false;
    for c in mantissa.chars() {
        if c == '.' {
            if dot_seen {
                return false;
            }
            dot_seen = true;
        } else if c.is_ascii_digit() {
            has_digit = true;
        } else {
            return false;
        }
    }
    if !has_digit {
        return false;
    }
    if let Some(exp) = exp_opt {
        let exp_digits = exp
            .strip_prefix('+')
            .or_else(|| exp.strip_prefix('-'))
            .unwrap_or(exp);
        return !exp_digits.is_empty() && exp_digits.chars().all(|c| c.is_ascii_digit());
    }
    true
}

// =========================================================================
// Slot-indexed register bytecode compiler & executor (zero-alloc hot path)
// =========================================================================

const NO_SLOT: u16 = u16::MAX;

#[derive(Clone, Default, Debug)]
struct SlotBytecodeCache {
    compiled: BTreeMap<String, (JsFunction, Option<std::sync::Arc<CompiledSlotFunc>>)>,
    regs: Vec<SlotVal>,
    rpc_funcs: Vec<(String, TsRpcConfig)>,
    rpc_fn_count: usize,
    fn_count: usize,
}

impl SlotBytecodeCache {
    fn from_functions(functions: &BTreeMap<String, JsFunction>) -> Self {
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
                    Ok(SlotVal::I64(a / b))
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
                    Ok(SlotVal::I64(a % b))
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
            (SlotVal::I64(a), SlotVal::I64(b)) => Ok(SlotVal::I64(a + b)),
            (SlotVal::F64(a), SlotVal::F64(b)) => Ok(SlotVal::F64(a + b)),
            (SlotVal::I64(a), SlotVal::F64(b)) => Ok(SlotVal::F64(a as f64 + b)),
            (SlotVal::F64(a), SlotVal::I64(b)) => Ok(SlotVal::F64(a + b as f64)),
            _ => Err(JsEvalError::TypeError {
                message: format!("cannot add {:?} and {:?}", lhs.into_ir(), rhs.into_ir()),
            }),
        },
        FastAssignOp::Sub => match (lhs, rhs) {
            (SlotVal::I64(a), SlotVal::I64(b)) => Ok(SlotVal::I64(a - b)),
            (SlotVal::F64(a), SlotVal::F64(b)) => Ok(SlotVal::F64(a - b)),
            (SlotVal::I64(a), SlotVal::F64(b)) => Ok(SlotVal::F64(a as f64 - b)),
            (SlotVal::F64(a), SlotVal::I64(b)) => Ok(SlotVal::F64(a - b as f64)),
            _ => Err(JsEvalError::TypeError {
                message: format!("cannot subtract {:?} and {:?}", lhs.into_ir(), rhs.into_ir()),
            }),
        },
        FastAssignOp::Mul => match (lhs, rhs) {
            (SlotVal::I64(a), SlotVal::I64(b)) => Ok(SlotVal::I64(a * b)),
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
                    (SlotVal::I64(x), SlotVal::I64(y)) => SlotVal::I64(x + y),
                    (SlotVal::F64(x), SlotVal::F64(y)) => SlotVal::F64(x + y),
                    (SlotVal::I64(x), SlotVal::F64(y)) => SlotVal::F64(x as f64 + y),
                    (SlotVal::F64(x), SlotVal::I64(y)) => SlotVal::F64(x + y as f64),
                    (lhs, rhs) => eval_slot_arith(lhs, rhs, FastAssignOp::Add)?,
                };
            }
            SlotOp::Sub { dst, a, b } => {
                regs[dst as usize] = match (regs[a as usize], regs[b as usize]) {
                    (SlotVal::I64(x), SlotVal::I64(y)) => SlotVal::I64(x - y),
                    (SlotVal::F64(x), SlotVal::F64(y)) => SlotVal::F64(x - y),
                    (SlotVal::I64(x), SlotVal::F64(y)) => SlotVal::F64(x as f64 - y),
                    (SlotVal::F64(x), SlotVal::I64(y)) => SlotVal::F64(x - y as f64),
                    (lhs, rhs) => eval_slot_arith(lhs, rhs, FastAssignOp::Sub)?,
                };
            }
            SlotOp::Mul { dst, a, b } => {
                regs[dst as usize] = match (regs[a as usize], regs[b as usize]) {
                    (SlotVal::I64(x), SlotVal::I64(y)) => SlotVal::I64(x * y),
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
                    SlotVal::I64(i) => SlotVal::I64(-i),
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
        r_fn.functions.get_mut("val").unwrap().body = vec![Stmt::Return(Some(Expr::Literal(IrValue::I64(2))))];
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
}
