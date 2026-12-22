// SPDX-License-Identifier: MPL-2.0
//! The cook loop of [`TopScheduler`]: one shared job queue, per-item failure, retries, time
//! limits and cancel.
//!
//! The calling thread owns the graph. It plans items as soon as their inputs are done and hands
//! them to workers that take jobs one by one from a shared queue. Items of a mapping node are
//! planned in upstream order, because an item may fan out and its followers' indices must not
//! depend on timing; partitions wait for all their inputs. Work item ids come from
//! the content hash, so they stay the same between cooks and when siblings are added.

use super::{
    ExpandedUpstreamItem, MerkleHash, MerkleHasher, TopAttrValue, TopCookHandler, TopCookStats,
    TopDiskCache, TopError, TopNodeId, TopNodeKind, TopScheduler, TopWorkOutput, TopWorkPayload,
    WorkItem, WorkItemId, WorkItemState, builtin_work_digest, builtin_work_payload,
    execute_work_item, work_output_hash,
};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{Receiver, RecvTimeoutError, Sender, channel};
use std::sync::{Arc, Condvar, Mutex, PoisonError};
use std::time::{Duration, Instant};

/// Shared flag that stops a running cook. Clones refer to the same cook.
#[derive(Clone, Debug, Default)]
pub struct TopCancel(Arc<AtomicBool>);

impl TopCancel {
    pub fn cancel(&self) {
        self.0.store(true, Ordering::Relaxed);
    }

    #[must_use]
    pub fn is_cancelled(&self) -> bool {
        self.0.load(Ordering::Relaxed)
    }
}

/// What a running task can ask about its own attempt.
#[derive(Clone, Debug)]
pub struct TopTaskContext {
    /// 1 for the first try.
    pub attempt: u32,
    deadline: Option<Instant>,
    cancel: TopCancel,
}

impl TopTaskContext {
    /// True once the time limit has passed or the cook was cancelled. Long tasks poll this and
    /// return early (any error text will do; the cause is recorded by the scheduler).
    #[must_use]
    pub fn should_stop(&self) -> bool {
        self.cancel.is_cancelled() || self.deadline.is_some_and(|d| Instant::now() >= d)
    }
}

/// Task executor that also receives its [`TopTaskContext`].
pub type TopTaskHandler = Arc<
    dyn Fn(
            &TopTaskContext,
            &TopNodeKind,
            &WorkItem,
            &[&WorkItem],
        ) -> Result<Vec<TopWorkOutput>, String>
        + Send
        + Sync,
>;

/// What happens when an item has used up its attempts.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub enum TopOnFailure {
    /// The item fails and its dependants are blocked.
    #[default]
    Fail,
    /// The item counts as cooked with an empty result, and the report carries a warning.
    AcceptWithWarning,
}

/// Failure handling of one node.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct TopNodePolicy {
    /// Extra attempts after the first.
    pub retries: u32,
    /// Limit per attempt. Tasks stop early by polling [`TopTaskContext::should_stop`]; one that
    /// does not poll is failed when it returns, because a thread cannot be killed safely.
    pub time_limit: Option<Duration>,
    pub on_failure: TopOnFailure,
    /// Build this node from the upstream items that worked and leave out the failed ones.
    pub ignore_failed_inputs: bool,
    /// Turns on the disk cache for a custom handler. The text names the handler's behaviour:
    /// change it when the code changes, or old results are served.
    pub cache_version: Option<String>,
}

/// Cause of a [`TopFailure`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum TopFailureKind {
    Error,
    Panic,
    TimeLimit,
}

/// One failed item, with what is needed to run it again alone.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct TopFailure {
    pub node: TopNodeId,
    pub node_name: String,
    pub item: WorkItemId,
    pub index: usize,
    pub kind: TopFailureKind,
    pub message: String,
    pub attempts: u32,
    pub attributes: BTreeMap<String, TopAttrValue>,
    pub parents: Vec<WorkItemId>,
    pub input_hash: MerkleHash,
}

/// Result of [`TopScheduler::cook`].
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct TopCookReport {
    pub stats: TopCookStats,
    /// In node order, then item index.
    pub failures: Vec<TopFailure>,
    /// Failures that were accepted by policy.
    pub warnings: Vec<TopFailure>,
    /// Items that did not run because something upstream failed.
    pub blocked: Vec<WorkItemId>,
    pub cancelled: bool,
}

/// Options of [`TopScheduler::cook`].
#[derive(Clone, Debug, Default)]
pub struct TopCookOptions {
    /// Worker threads, 1 to 32 (0 counts as 1).
    pub max_workers: usize,
    pub cancel: TopCancel,
    pub disk_cache: Option<TopDiskCache>,
}

/// What workers need to know about a node.
struct NodeExec {
    kind: TopNodeKind,
    handler: Option<TopCookHandler>,
    task: Option<TopTaskHandler>,
    policy: TopNodePolicy,
}

struct Job {
    item: WorkItem,
    parents: Vec<WorkItem>,
}

type Output = (TopWorkPayload, Vec<TopWorkOutput>);

struct Done {
    id: WorkItemId,
    node: usize,
    attempts: u32,
    from_disk: bool,
    /// `None` when the cook was cancelled while the task ran.
    result: Option<Result<Output, (TopFailureKind, String)>>,
}

#[derive(Default)]
struct Queue {
    jobs: VecDeque<Job>,
    closed: bool,
}

struct Shared {
    queue: Mutex<Queue>,
    wake: Condvar,
}

/// Planning state of one node during a cook.
#[derive(Default)]
struct NodeRun {
    ids: Vec<WorkItemId>,
    /// Items planned but not finished.
    open: usize,
    planned: bool,
    clean: bool,
    /// Next upstream item: position in `inputs`, then in that node's items.
    cursor: (usize, usize),
    /// Upstream views consumed so far (index of the next planned item for one-to-one nodes).
    next_index: usize,
    any_upstream: bool,
    /// How often each input hash occurred, for ids of identical items.
    seen: BTreeMap<MerkleHash, u32>,
}

impl NodeRun {
    fn done(&self) -> bool {
        self.planned && self.open == 0
    }
}

fn disk_key(version: &str, item: &WorkItem) -> MerkleHash {
    let mut h = MerkleHasher::new(b"top-disk-v1");
    h.write_str(version);
    h.write_hash(item.input_hash);
    h.finish()
}

fn run_job(exec: &NodeExec, job: &Job, cancel: &TopCancel, disk: Option<&TopDiskCache>) -> Done {
    let item = &job.item;
    let mut done = Done {
        id: item.id,
        node: item.node_id.0 as usize,
        attempts: 0,
        from_disk: false,
        result: None,
    };
    let custom = exec.handler.is_some() || exec.task.is_some();
    let key = match (&exec.policy.cache_version, disk) {
        (Some(v), Some(d)) if custom => Some((d, disk_key(v, item))),
        _ => None,
    };
    if let Some((d, k)) = &key
        && let Some(hit) = d.load(*k)
    {
        done.attempts = 1;
        done.from_disk = true;
        done.result = Some(Ok(hit));
        return done;
    }
    let parents: Vec<&WorkItem> = job.parents.iter().collect();
    loop {
        if cancel.is_cancelled() {
            return done;
        }
        done.attempts += 1;
        let start = Instant::now();
        let ctx = TopTaskContext {
            attempt: done.attempts,
            deadline: exec.policy.time_limit.map(|l| start + l),
            cancel: cancel.clone(),
        };
        let run = catch_unwind(AssertUnwindSafe(|| match &exec.task {
            Some(task) => {
                let bound: TopCookHandler = {
                    let task = Arc::clone(task);
                    let ctx = ctx.clone();
                    Arc::new(move |k, i, p| task(&ctx, k, i, p))
                };
                execute_work_item(&exec.kind, item, &parents, Some(&bound))
            }
            None => execute_work_item(&exec.kind, item, &parents, exec.handler.as_ref()),
        }));
        let late = exec.policy.time_limit.filter(|l| start.elapsed() > *l);
        let failure = match (run, late) {
            // A task that stopped because of the cancel has no result to report.
            (Ok(Err(_)), _) if cancel.is_cancelled() => return done,
            (_, Some(limit)) => (
                TopFailureKind::TimeLimit,
                format!(
                    "ran {} ms, over the limit of {} ms; raise `time_limit` or poll `should_stop`",
                    start.elapsed().as_millis(),
                    limit.as_millis()
                ),
            ),
            (Ok(Ok(out)), None) => {
                if let Some((d, k)) = &key {
                    // A full or read-only disk only costs the speed-up.
                    let _ = d.store(*k, &out.0, &out.1);
                }
                done.result = Some(Ok(out));
                return done;
            }
            (Ok(Err(msg)), None) => (TopFailureKind::Error, msg),
            (Err(panic), None) => {
                let msg = panic
                    .downcast_ref::<&str>()
                    .map(|s| (*s).to_string())
                    .or_else(|| panic.downcast_ref::<String>().cloned())
                    .unwrap_or_else(|| "panic without a message".into());
                (TopFailureKind::Panic, msg)
            }
        };
        if done.attempts > exec.policy.retries {
            done.result = Some(Err(failure));
            return done;
        }
    }
}

fn worker(
    shared: &Shared,
    execs: &[NodeExec],
    cancel: &TopCancel,
    disk: Option<&TopDiskCache>,
    workers: usize,
    results: &Sender<Done>,
) {
    let builtin = |job: &Job| {
        let e = &execs[job.item.node_id.0 as usize];
        e.handler.is_none() && e.task.is_none()
    };
    let mut batch: Vec<Job> = Vec::new();
    loop {
        {
            let mut q = shared.queue.lock().unwrap_or_else(PoisonError::into_inner);
            while q.jobs.is_empty() && !q.closed {
                q = shared.wake.wait(q).unwrap_or_else(PoisonError::into_inner);
            }
            // Built-in tasks only hash, so they are taken several at a time. Custom tasks are
            // taken one by one: any of them may be long, and nothing may wait behind it.
            let most = (q.jobs.len() / (2 * workers)).clamp(1, 32);
            while batch.len() < most
                && q.jobs
                    .front()
                    .is_some_and(|j| batch.is_empty() || builtin(j))
                && batch.last().is_none_or(builtin)
            {
                batch.extend(q.jobs.pop_front());
            }
            if batch.is_empty() {
                return;
            }
        }
        for job in batch.drain(..) {
            let done = run_job(&execs[job.item.node_id.0 as usize], &job, cancel, disk);
            if results.send(done).is_err() {
                return;
            }
        }
    }
}

/// Graph-side half of a cook.
struct Driver<'a> {
    graph: &'a mut TopScheduler,
    order: Vec<TopNodeId>,
    runs: Vec<NodeRun>,
    report: TopCookReport,
    ready: Vec<Job>,
    in_flight: usize,
}

impl Driver<'_> {
    /// Plans everything whose inputs are ready.
    fn pump(&mut self) {
        loop {
            let mut moved = false;
            for k in 0..self.order.len() {
                let n = self.order[k].0 as usize;
                if !self.runs[n].planned {
                    moved |= self.plan(n);
                }
            }
            if !moved {
                return;
            }
        }
    }

    /// Plans what it can of node `n`; true when anything changed.
    fn plan(&mut self, n: usize) -> bool {
        let id = TopNodeId(n as u32);
        let node = &self.graph.nodes[n];
        let inputs = node.inputs.clone();
        let one_to_one = !matches!(
            node.kind,
            TopNodeKind::PartitionByAttribute { .. }
                | TopNodeKind::DynamicPartition { .. }
                | TopNodeKind::PackFpck { .. }
        );
        let skip_failed = node.policy.ignore_failed_inputs;
        let up_done = |runs: &[NodeRun]| inputs.iter().all(|u| runs[u.0 as usize].done());

        if self.runs[n].cursor == (0, 0) && !self.runs[n].any_upstream && up_done(&self.runs) {
            let node = &self.graph.nodes[n];
            let clean = !node.dirty
                && !node.work_items.is_empty()
                && inputs.iter().all(|u| self.runs[u.0 as usize].clean)
                && node.work_items.iter().all(|i| {
                    self.graph
                        .work_items
                        .get(i)
                        .is_some_and(|w| w.state == WorkItemState::Cooked)
                });
            if clean {
                self.report.stats.items_cached += node.work_items.len();
                self.runs[n] = NodeRun {
                    ids: node.work_items.clone(),
                    planned: true,
                    clean: true,
                    ..NodeRun::default()
                };
                return true;
            }
        }
        if !one_to_one {
            if !up_done(&self.runs) {
                return false;
            }
            let mut views = Vec::new();
            for u in &inputs {
                for &i in &self.runs[u.0 as usize].ids {
                    self.graph.expand_item(i, &mut views);
                }
            }
            if skip_failed {
                views.retain(|v| !v.failed);
            }
            let planned = self.graph.plan_node_work_items(id, &views, 0);
            self.runs[n].planned = true;
            self.graph_evaluated(n);
            self.admit(n, planned);
            return true;
        }

        let mut moved = false;
        loop {
            let (k, i) = self.runs[n].cursor;
            let Some(u) = inputs.get(k).map(|u| u.0 as usize) else {
                // Every upstream item was seen. Without any, the node cooks one root item.
                if !self.runs[n].any_upstream {
                    let planned = self.graph.plan_node_work_items(id, &[], 0);
                    self.admit(n, planned);
                }
                self.runs[n].planned = true;
                self.graph_evaluated(n);
                return true;
            };
            let Some(&item) = self.runs[u].ids.get(i) else {
                if !self.runs[u].planned {
                    return moved;
                }
                self.runs[n].cursor = (k + 1, 0);
                moved = true;
                continue;
            };
            let state = self.graph.work_items.get(&item).map(|w| &w.state);
            if matches!(state, Some(WorkItemState::Cooking | WorkItemState::Dirty)) {
                return moved;
            }
            self.runs[n].cursor = (k, i + 1);
            moved = true;
            let mut views: Vec<ExpandedUpstreamItem> = Vec::new();
            self.graph.expand_item(item, &mut views);
            if skip_failed {
                views.retain(|v| !v.failed);
            }
            self.runs[n].any_upstream = true;
            if views.is_empty() {
                continue;
            }
            let base = self.runs[n].next_index;
            let planned = self.graph.plan_node_work_items(id, &views, base);
            self.runs[n].next_index = base + planned.len();
            self.admit(n, planned);
        }
    }

    fn graph_evaluated(&mut self, n: usize) {
        self.report.stats.nodes_evaluated += 1;
        self.graph.nodes[n].dirty = false;
    }

    /// Gives planned items their ids, then reuses, blocks or queues them.
    fn admit(&mut self, n: usize, planned: Vec<WorkItem>) {
        for mut item in planned {
            let copy = self.runs[n].seen.entry(item.input_hash).or_default();
            let mut h = MerkleHasher::new(b"top-item-id-v1");
            h.write_u32(n as u32);
            h.write_hash(item.input_hash);
            h.write_u32(*copy);
            *copy += 1;
            item.id = WorkItemId(h.finish().0[0]);
            self.runs[n].ids.push(item.id);

            let graph = &mut *self.graph;
            if let Some(old) = graph.work_items.get_mut(&item.id)
                && old.state == WorkItemState::Cooked
                && old.input_hash == item.input_hash
            {
                old.index = item.index;
                old.parent_ids = item.parent_ids;
                self.report.stats.items_cached += 1;
                self.report.stats.dynamic_items_emitted += old.dynamic_outputs.len();
                continue;
            }
            let broken = item.parent_ids.iter().find(|p| {
                !graph
                    .work_items
                    .get(p)
                    .is_some_and(|w| w.state == WorkItemState::Cooked)
            });
            if let Some(p) = broken {
                // Name the item that failed, not one that was itself blocked by it.
                let cause = match graph.work_items.get(p).map(|w| &w.state) {
                    Some(WorkItemState::Blocked(why)) => why.clone(),
                    _ => format!("upstream item {} failed", p.0),
                };
                item.state = WorkItemState::Blocked(cause);
                self.report.blocked.push(item.id);
                graph.work_items.insert(item.id, item);
                continue;
            }
            let node = &graph.nodes[n];
            if node.custom_handler.is_none()
                && node.task_handler.is_none()
                && let Some(&digest) = graph
                    .restored_builtins
                    .get(&(item.node_id, item.input_hash))
                && digest
                    == builtin_work_digest(
                        &node.kind,
                        &item,
                        item.parent_ids
                            .iter()
                            .filter_map(|id| graph.work_items.get(id)),
                    )
            {
                item.output_hash = Some(work_output_hash(digest, &[]));
                item.payload = Some(builtin_work_payload(&item, digest));
                item.state = WorkItemState::Cooked;
                item.attempts = 1;
                self.report.stats.items_cached += 1;
                graph.work_items.insert(item.id, item);
                continue;
            }
            item.state = WorkItemState::Cooking;
            let parents = item
                .parent_ids
                .iter()
                .filter_map(|p| graph.work_items.get(p).cloned())
                .collect();
            graph.work_items.insert(item.id, item.clone());
            self.runs[n].open += 1;
            self.in_flight += 1;
            self.ready.push(Job { item, parents });
        }
    }

    fn finish(&mut self, done: Done) {
        self.in_flight -= 1;
        self.runs[done.node].open -= 1;
        let node = &self.graph.nodes[done.node];
        let Some(slot) = self.graph.work_items.get_mut(&done.id) else {
            return;
        };
        slot.attempts = done.attempts;
        match done.result {
            None => slot.state = WorkItemState::Dirty,
            Some(Ok((payload, outputs))) => {
                if done.from_disk {
                    self.report.stats.items_cached += 1;
                } else {
                    self.report.stats.items_cooked += 1;
                }
                self.report.stats.dynamic_items_emitted += outputs.len();
                slot.output_hash = Some(work_output_hash(payload.digest, &outputs));
                slot.payload = Some(payload);
                slot.dynamic_outputs = outputs;
                slot.state = WorkItemState::Cooked;
            }
            Some(Err((kind, message))) => {
                let failure = TopFailure {
                    node: slot.node_id,
                    node_name: node.name.clone(),
                    item: slot.id,
                    index: slot.index,
                    kind,
                    message: message.clone(),
                    attempts: done.attempts,
                    attributes: slot.attributes.clone(),
                    parents: slot.parent_ids.clone(),
                    input_hash: slot.input_hash,
                };
                if node.policy.on_failure == TopOnFailure::AcceptWithWarning {
                    let mut h = MerkleHasher::new(b"top-accepted-v1");
                    h.write_hash(slot.input_hash);
                    let payload = TopWorkPayload {
                        digest: h.finish(),
                        bytes: Vec::new(),
                        tags: slot.attributes.clone(),
                    };
                    slot.output_hash = Some(work_output_hash(payload.digest, &[]));
                    slot.payload = Some(payload);
                    slot.state = WorkItemState::Cooked;
                    self.report.stats.items_cooked += 1;
                    self.report.warnings.push(failure);
                } else {
                    slot.state = WorkItemState::Failed(message);
                    self.report.failures.push(failure);
                }
            }
        }
    }
}

impl TopScheduler {
    /// Cooks everything that is not cached. A failed item blocks only its dependants; the rest
    /// of the graph goes on, and the next cook runs only what failed or was blocked.
    ///
    /// # Errors
    /// Only for a broken graph (cycle or unknown node). Failed items are in the report.
    pub fn cook(&mut self, options: &TopCookOptions) -> Result<TopCookReport, TopError> {
        let order = self.topological_order()?;
        let workers = options.max_workers.clamp(1, 32);
        let execs: Vec<NodeExec> = self
            .nodes
            .iter()
            .map(|n| NodeExec {
                kind: n.kind.clone(),
                handler: n.custom_handler.clone(),
                task: n.task_handler.clone(),
                policy: n.policy.clone(),
            })
            .collect();
        let shared = Shared {
            queue: Mutex::default(),
            wake: Condvar::new(),
        };
        let runs = (0..self.nodes.len()).map(|_| NodeRun::default()).collect();
        let mut d = Driver {
            graph: self,
            order,
            runs,
            report: TopCookReport::default(),
            ready: Vec::new(),
            in_flight: 0,
        };
        d.report.stats.max_workers_used = workers;
        let cancel = &options.cancel;
        let (tx, rx): (Sender<Done>, Receiver<Done>) = channel();
        std::thread::scope(|scope| {
            let mut spawned = 0;
            loop {
                if !cancel.is_cancelled() {
                    d.pump();
                }
                if !d.ready.is_empty() {
                    while spawned < workers.min(d.in_flight) {
                        spawned += 1;
                        let (shared, execs, tx) = (&shared, &execs, tx.clone());
                        let disk = options.disk_cache.as_ref();
                        scope.spawn(move || worker(shared, execs, cancel, disk, workers, &tx));
                    }
                    let mut q = shared.queue.lock().unwrap_or_else(PoisonError::into_inner);
                    q.jobs.extend(d.ready.drain(..));
                    drop(q);
                    shared.wake.notify_all();
                }
                if d.in_flight == 0 {
                    break;
                }
                if cancel.is_cancelled() {
                    // Jobs nobody started go back to dirty; running ones are waited for.
                    let mut q = shared.queue.lock().unwrap_or_else(PoisonError::into_inner);
                    let dropped: Vec<Job> = q.jobs.drain(..).collect();
                    drop(q);
                    for job in dropped {
                        d.finish(Done {
                            id: job.item.id,
                            node: job.item.node_id.0 as usize,
                            attempts: 0,
                            from_disk: false,
                            result: None,
                        });
                    }
                    if d.in_flight == 0 {
                        break;
                    }
                }
                match rx.recv_timeout(Duration::from_millis(10)) {
                    Ok(done) => {
                        d.finish(done);
                        while let Ok(more) = rx.try_recv() {
                            d.finish(more);
                        }
                    }
                    Err(RecvTimeoutError::Timeout) => {}
                    Err(RecvTimeoutError::Disconnected) => break,
                }
            }
            shared
                .queue
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .closed = true;
            shared.wake.notify_all();
        });

        let Driver {
            graph,
            runs,
            mut report,
            order,
            ..
        } = d;
        report.cancelled = runs.iter().any(|r| !r.planned)
            || graph
                .work_items
                .values()
                .any(|w| w.state == WorkItemState::Dirty);
        for (n, run) in runs.into_iter().enumerate() {
            let node = &mut graph.nodes[n];
            let keep: BTreeSet<WorkItemId> = run.ids.iter().copied().collect();
            let old = std::mem::replace(&mut node.work_items, run.ids);
            for id in old {
                if keep.contains(&id) {
                    continue;
                }
                if run.planned {
                    graph.work_items.remove(&id);
                } else {
                    // Cancelled before this node was planned: earlier results stay usable.
                    node.work_items.push(id);
                }
            }
            node.dirty |= !run.planned;
        }
        if !report.cancelled {
            graph.restored_builtins.clear();
        }
        let mut rank = vec![0; order.len()];
        for (r, id) in order.iter().enumerate() {
            rank[id.0 as usize] = r;
        }
        let by_place = |f: &TopFailure| (rank[f.node.0 as usize], f.index, f.item);
        report.failures.sort_by_key(by_place);
        report.warnings.sort_by_key(by_place);
        report.blocked.sort_by_key(|id| {
            let w = graph.work_items.get(id);
            (
                w.map_or(0, |w| rank[w.node_id.0 as usize]),
                w.map_or(0, |w| w.index),
                *id,
            )
        });
        Ok(report)
    }

    /// [`Self::cook`] for callers that treat any failure as an error. The error is returned
    /// after everything that could cook has cooked.
    pub fn cook_all(&mut self, max_workers: usize) -> Result<TopCookStats, TopError> {
        let report = self.cook(&TopCookOptions {
            max_workers,
            ..TopCookOptions::default()
        })?;
        match report.failures.first() {
            None => Ok(report.stats),
            Some(f) => Err(TopError::CookFailed(format!(
                "{} failed, {} blocked; first: '{}' item {}: {}",
                report.failures.len(),
                report.blocked.len(),
                f.node_name,
                f.index,
                f.message
            ))),
        }
    }

    /// Sets how failures of `node` are handled.
    pub fn set_policy(&mut self, node: TopNodeId, policy: TopNodePolicy) -> Result<(), TopError> {
        let n = self
            .nodes
            .get_mut(node.0 as usize)
            .ok_or(TopError::UnknownNode(node))?;
        // Leaving failed inputs out (or not) changes the planned items.
        n.dirty |= n.policy.ignore_failed_inputs != policy.ignore_failed_inputs;
        n.policy = policy;
        Ok(())
    }

    /// Like [`Self::set_custom_handler`], for tasks that watch their time limit and cancel.
    pub fn set_task_handler(
        &mut self,
        node: TopNodeId,
        handler: TopTaskHandler,
    ) -> Result<(), TopError> {
        let n = self
            .nodes
            .get_mut(node.0 as usize)
            .ok_or(TopError::UnknownNode(node))?;
        n.task_handler = Some(handler);
        n.dirty = true;
        self.restored_builtins.clear();
        self.recompute_merkle_and_dirty();
        Ok(())
    }
}
