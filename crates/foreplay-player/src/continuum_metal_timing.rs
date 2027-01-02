// SPDX-License-Identifier: MPL-2.0
//! Native Metal command-buffer timing — proof-side, macOS only.
//!
//! **Wave J G4i (GPU timing native).** wgpu `QueryType::Timestamp` pass-boundary samples go
//! stale/inverted on this Apple M5 / macOS 27.0.1 host (see
//! `docs/design/continuum-gpu-timing-v1` and `continuum-gpu-timing-v2`). This module escapes the
//! wgpu query path entirely: it asks Metal itself how long the *actual* command buffers wgpu
//! submitted took, via `MTLCommandBuffer.GPUStartTime` / `GPUEndTime`.
//!
//! How it works:
//!
//! 1. `wgpu::Queue::as_hal::<wgpu::hal::api::Metal>()` gives us the `wgpu-hal` Metal queue and
//!    from it the raw `MTLCommandQueue` pointer (`wgpu::hal::metal::Queue::as_raw`).
//! 2. Objective-C method interposition replaces `-[MTLCommandQueue commandBuffer]` and
//!    `-[MTLCommandQueue commandBufferWithUnretainedReferences]` (the two entry points
//!    `wgpu-hal` uses to create its command buffers) with a shim that calls the original IMP and
//!    then records the freshly-created `MTLCommandBuffer` object. The shim adds a
//!    `addCompletedHandler:` block to it (in addition to wgpu-hal's own handler).
//! 3. When Metal calls the completion handler, the block reads the documented completion-time
//!    fields `GPUStartTime`, `GPUEndTime`, `kernelStartTime`, `kernelEndTime`, the final
//!    `status`, `label` and `error` and stores them in a process-global table. The labels are
//!    the wgpu pass/encoder labels (e.g. `unified_gdshader_particle_pass`), because wgpu 30
//!    encodes each compute/render pass into its own hal command buffer.
//! 4. The proof takes a sequence boundary before each frame, waits for wgpu completion, then
//!    reads the `CPU -> GPU` records for that frame with [`take_since`].
//!
//! Nothing here touches `foreplay-render`: it is a diagnostic hook installed on one queue by one
//! proof binary in its own process. It must be installed **once** and before the measured work.
//! It must not be used in production: interposing a system framework method is a debugging tool.
//!
//! Reference: <https://developer.apple.com/documentation/metal/mtlcommandbuffer/gpustarttime>
//! (`GPUStartTime`/`GPUEndTime` — "host time in seconds", "usually can be called in command
//! buffer completion handler"). See also `MTLCommandBufferStatus`.

use std::sync::atomic::{AtomicPtr, AtomicU64, Ordering};
use std::sync::{Mutex, OnceLock};
use std::time::{Duration, Instant};

use objc2::rc::Retained;
use objc2::runtime::{AnyObject, Imp, ProtocolObject, Sel};
use objc2::sel;
use objc2_metal::{MTLCommandBuffer, MTLCommandBufferStatus, MTLCommandQueue};

/// One recorded Metal command buffer.
///
/// Timing fields are the raw host-time values reported by Metal (seconds, as `f64`). They are
/// only filled in by the completion handler; before completion we also record what the same
/// getters returned at creation time (Metal documents 0 for "not started"), which the proof uses
/// to show the values are fresh and not stale from an older submission.
#[derive(Clone, Debug)]
pub struct CommandBufferTiming {
    /// Global creation sequence number (monotonically assigned in interposition order).
    pub seq: u64,
    /// Label observed when the completion handler ran (wgpu sets the label *after* creating the
    /// command buffer, so this is the useful one). Empty when the label is nil.
    pub label: String,
    /// Label observed at creation time (expected empty: wgpu labels after the factory call).
    pub label_at_creation: String,
    pub creation_gpu_start_s: f64,
    pub creation_gpu_end_s: f64,
    pub creation_kernel_start_s: f64,
    pub creation_kernel_end_s: f64,
    pub creation_status: String,
    /// `MTLCommandBuffer.GPUStartTime()` read in the completion handler.
    pub gpu_start_s: f64,
    pub gpu_end_s: f64,
    pub kernel_start_s: f64,
    pub kernel_end_s: f64,
    pub final_status: String,
    pub status_was_completed: bool,
    pub completed_callback: bool,
    pub error: Option<String>,
}

impl CommandBufferTiming {
    /// GPU execution duration in milliseconds: `(GPUEndTime - GPUStartTime) * 1000`.
    pub fn gpu_duration_ms(&self) -> f64 {
        (self.gpu_end_s - self.gpu_start_s) * 1000.0
    }

    /// Kernel-only duration in milliseconds (`kernelEndTime - kernelStartTime`).
    pub fn kernel_duration_ms(&self) -> f64 {
        (self.kernel_end_s - self.kernel_start_s) * 1000.0
    }

    /// True when the completion handler ran and Metal reported a completed command buffer.
    pub fn is_completed(&self) -> bool {
        self.completed_callback && self.status_was_completed
    }
}

/// Installation facts returned to the proof so they can be written into the receipt.
#[derive(Clone, Debug)]
pub struct MetalTimingInstallInfo {
    pub queue_class: String,
    pub command_buffer_imp_before: usize,
    pub command_buffer_imp_after: usize,
    pub unretained_imp_before: usize,
    pub unretained_imp_after: usize,
    pub hooked_selectors: Vec<String>,
}

type CommandBufferFn = unsafe extern "C-unwind" fn(*mut AnyObject, Sel) -> *mut AnyObject;

static ORIGINAL_COMMAND_BUFFER: AtomicPtr<()> = AtomicPtr::new(std::ptr::null_mut());
static ORIGINAL_COMMAND_BUFFER_UNRETAINED: AtomicPtr<()> = AtomicPtr::new(std::ptr::null_mut());
static NEXT_SEQ: AtomicU64 = AtomicU64::new(1);
static INSTALLED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

fn records() -> &'static Mutex<Vec<CommandBufferTiming>> {
    static RECORDS: OnceLock<Mutex<Vec<CommandBufferTiming>>> = OnceLock::new();
    RECORDS.get_or_init(|| Mutex::new(Vec::new()))
}

fn lock_records() -> std::sync::MutexGuard<'static, Vec<CommandBufferTiming>> {
    records().lock().unwrap_or_else(|poisoned| poisoned.into_inner())
}

/// Install the command-buffer timing interposition on `queue`'s real `MTLCommandQueue`.
///
/// Call exactly once per process, before timed work starts. Returns the class/method identity
/// data for the receipt. Returns `Err` (and leaves Metal untouched) if the queue is not a Metal
/// queue, the class does not expose the expected selectors, or the hook was already installed.
pub fn install_metal_command_buffer_timing(
    queue: &wgpu::Queue,
) -> Result<MetalTimingInstallInfo, String> {
    if INSTALLED.swap(true, Ordering::SeqCst) {
        return Err("native Metal command-buffer timing is already installed in this process".into());
    }
    match install_inner(queue) {
        Ok(info) => Ok(info),
        Err(err) => {
            INSTALLED.store(false, Ordering::SeqCst);
            Err(err)
        }
    }
}

fn install_inner(queue: &wgpu::Queue) -> Result<MetalTimingInstallInfo, String> {
    // SAFETY: the guard only exposes the wgpu-hal Metal queue while it is alive; we use it
    // immediately to read the raw MTLCommandQueue pointer (an owned reference owned by wgpu-hal).
    let hal_queue = unsafe { queue.as_hal::<wgpu::hal::api::Metal>() }
        .ok_or_else(|| "queue is not a Metal wgpu-hal queue".to_string())?;
    let raw_queue: &ProtocolObject<dyn MTLCommandQueue> = hal_queue.as_raw();
    // `ProtocolObject` is #[repr(C)] with AnyObject as its only field; this is the object pointer.
    let any_ptr: *const AnyObject = raw_queue as *const ProtocolObject<dyn MTLCommandQueue>
        as *const AnyObject;
    // SAFETY: any_ptr is a valid Objective-C object for the lifetime of wgpu-hal's queue.
    let class = unsafe { &*any_ptr }.class();
    let queue_class = class.name().to_string_lossy().into_owned();

    let command_buffer_method = class
        .instance_method(sel!(commandBuffer))
        .ok_or_else(|| format!("class {queue_class} has no -commandBuffer instance method"))?;
    let unretained_method = class
        .instance_method(sel!(commandBufferWithUnretainedReferences))
        .ok_or_else(|| {
            format!(
                "class {queue_class} has no -commandBufferWithUnretainedReferences instance method"
            )
        })?;

    // Guard against double-hooking the same selector (would recurse into our own shim).
    let before_cb = command_buffer_method.implementation();
    let before_unretained = unretained_method.implementation();
    if before_cb as *const () as usize == hooked_command_buffer as *const () as usize
        || before_unretained as *const () as usize
            == hooked_command_buffer_unretained as *const () as usize
    {
        return Err(format!(
            "class {queue_class} already has the timing shim installed (use one process per run)"
        ));
    }

    ORIGINAL_COMMAND_BUFFER.store(before_cb as *const () as *mut (), Ordering::SeqCst);
    ORIGINAL_COMMAND_BUFFER_UNRETAINED.store(
        before_unretained as *const () as *mut (),
        Ordering::SeqCst,
    );

    // Install both. If the second fails we put the first back before returning.
    // SAFETY: both methods have the same Objective-C signature `- (id)commandBuffer` /
    // `- (id)commandBufferWithUnretainedReferences` (no args, object return), matching
    // `CommandBufferFn`; the shims call the original IMP and then return its result unchanged.
    // `Imp` is the erased `unsafe extern "C-unwind" fn()` form, so the typed shim pointer is
    // transmuted into it (fn-pointer signatures cannot be `as`-cast when argument counts differ).
    let command_buffer_hook: Imp = unsafe {
        std::mem::transmute::<CommandBufferFn, Imp>(hooked_command_buffer as CommandBufferFn)
    };
    // SAFETY: same signature and ABI invariants as `command_buffer_hook` above for
    // `- (id)commandBufferWithUnretainedReferences`.
    let unretained_hook: Imp = unsafe {
        std::mem::transmute::<CommandBufferFn, Imp>(
            hooked_command_buffer_unretained as CommandBufferFn,
        )
    };
    // SAFETY: see above; the shim has the exact signature of the selector's original IMP.
    unsafe {
        command_buffer_method.set_implementation(command_buffer_hook);
    }
    // SAFETY: same as above for the second selector.
    let hook_result = unsafe {
        let replaced = unretained_method.set_implementation(unretained_hook);
        if replaced as usize != before_unretained as usize {
            // Extremely unlikely: another interposer changed the IMP between read and write.
            // Put back what we replaced and fail the install.
            let _ = command_buffer_method.set_implementation(before_cb);
            return Err(
                "commandBufferWithUnretainedReferences was changed concurrently during install"
                    .into(),
            );
        }
        replaced
    };
    let _ = hook_result;

    Ok(MetalTimingInstallInfo {
        queue_class,
        command_buffer_imp_before: before_cb as usize,
        command_buffer_imp_after: hooked_command_buffer as *const () as usize,
        unretained_imp_before: before_unretained as usize,
        unretained_imp_after: hooked_command_buffer_unretained as *const () as usize,
        hooked_selectors: vec![
            "-[MTLCommandQueue commandBuffer]".to_string(),
            "-[MTLCommandQueue commandBufferWithUnretainedReferences]".to_string(),
        ],
    })
}

unsafe extern "C-unwind" fn hooked_command_buffer(
    this: *mut AnyObject,
    selector: Sel,
) -> *mut AnyObject {
    // SAFETY: the stored IMP is the original implementation for this exact selector/signature.
    let original: CommandBufferFn = unsafe {
        std::mem::transmute::<*mut (), CommandBufferFn>(
            ORIGINAL_COMMAND_BUFFER.load(Ordering::SeqCst),
        )
    };
    // SAFETY: Objective-C invokes an IMP with the receiver pointer and the selector.
    let result = unsafe { original(this, selector) };
    // SAFETY: result is the object returned by the original implementation (or null).
    unsafe { record_created_command_buffer(result) };
    result
}

unsafe extern "C-unwind" fn hooked_command_buffer_unretained(
    this: *mut AnyObject,
    selector: Sel,
) -> *mut AnyObject {
    // SAFETY: the stored IMP is the original implementation for this exact selector/signature.
    let original: CommandBufferFn = unsafe {
        std::mem::transmute::<*mut (), CommandBufferFn>(
            ORIGINAL_COMMAND_BUFFER_UNRETAINED.load(Ordering::SeqCst),
        )
    };
    // SAFETY: Objective-C invokes an IMP with the receiver pointer and the selector.
    let result = unsafe { original(this, selector) };
    // SAFETY: result is the object returned by the original implementation (or null).
    unsafe { record_created_command_buffer(result) };
    result
}

/// Record the object returned by the intercepted factory. Called from the shim with the raw
/// object pointer; the object is still owned by the caller/autorelease pool (we do not take a
/// reference ourselves — the completion handler block gets the same object from Metal).
unsafe fn record_created_command_buffer(ptr: *mut AnyObject) {
    if ptr.is_null() {
        return;
    }
    // SAFETY: ptr is an MTLCommandBuffer returned by -[MTLCommandQueue commandBuffer...].
    let cb: &ProtocolObject<dyn MTLCommandBuffer> =
        unsafe { &*(ptr as *const ProtocolObject<dyn MTLCommandBuffer>) };

    let label_at_creation = cb.label().map(|s| s.to_string()).unwrap_or_default();
    let creation_gpu_start_s = cb.GPUStartTime();
    let creation_gpu_end_s = cb.GPUEndTime();
    let creation_kernel_start_s = cb.kernelStartTime();
    let creation_kernel_end_s = cb.kernelEndTime();
    let creation_status = format!("{:?}", cb.status());

    let seq = NEXT_SEQ.fetch_add(1, Ordering::SeqCst);
    lock_records().push(CommandBufferTiming {
        seq,
        label: String::new(),
        label_at_creation,
        creation_gpu_start_s,
        creation_gpu_end_s,
        creation_kernel_start_s,
        creation_kernel_end_s,
        creation_status,
        gpu_start_s: 0.0,
        gpu_end_s: 0.0,
        kernel_start_s: 0.0,
        kernel_end_s: 0.0,
        final_status: "not completed".to_string(),
        status_was_completed: false,
        completed_callback: false,
        error: None,
    });

    let block = block2::RcBlock::new(
        move |completed: std::ptr::NonNull<ProtocolObject<dyn MTLCommandBuffer>>| {
            // SAFETY: Metal passes a valid MTLCommandBuffer to the completion handler.
            let cb = unsafe { completed.as_ref() };
            let label = cb.label().map(|s| s.to_string()).unwrap_or_default();
            let gpu_start_s = cb.GPUStartTime();
            let gpu_end_s = cb.GPUEndTime();
            let kernel_start_s = cb.kernelStartTime();
            let kernel_end_s = cb.kernelEndTime();
            let status = cb.status();
            let status_was_completed = status == MTLCommandBufferStatus::Completed;
            let final_status = format!("{status:?}");
            let error = cb.error().map(|e| e.to_string());

            let mut guard = lock_records();
            if let Some(record) = guard.iter_mut().find(|r| r.seq == seq) {
                record.label = label;
                record.gpu_start_s = gpu_start_s;
                record.gpu_end_s = gpu_end_s;
                record.kernel_start_s = kernel_start_s;
                record.kernel_end_s = kernel_end_s;
                record.final_status = final_status;
                record.status_was_completed = status_was_completed;
                record.completed_callback = true;
                record.error = error;
            }
        },
    );
    // SAFETY: block is a valid block2 block with the MTLCommandBufferHandler signature; Metal
    // copies the block when registering the completion handler.
    unsafe { cb.addCompletedHandler(block2::RcBlock::as_ptr(&block)) };
}

/// Current global creation sequence number. Records created after this point have
/// `seq >= start_boundary`.
pub fn mark() -> u64 {
    NEXT_SEQ.load(Ordering::SeqCst)
}

/// Drain and return every record with `seq >= boundary`, removing them from the global table.
/// Records below the boundary are left alone (another consumer could hold them).
pub fn take_since(boundary: u64) -> Vec<CommandBufferTiming> {
    let mut guard = lock_records();
    let mut taken = Vec::new();
    let mut retained = Vec::with_capacity(guard.len());
    for record in guard.drain(..) {
        if record.seq >= boundary {
            taken.push(record);
        } else {
            retained.push(record);
        }
    }
    *guard = retained;
    taken.sort_by_key(|r| r.seq);
    taken
}

/// Snapshot (without removing) every record with `seq >= boundary`.
pub fn snapshot_since(boundary: u64) -> Vec<CommandBufferTiming> {
    let guard = lock_records();
    let mut taken: Vec<_> = guard
        .iter()
        .filter(|record| record.seq >= boundary)
        .cloned()
        .collect();
    taken.sort_by_key(|r| r.seq);
    taken
}

/// How many records at/after `boundary` have not had their completion handler run yet.
pub fn incomplete_since(boundary: u64) -> usize {
    let guard = lock_records();
    guard
        .iter()
        .filter(|record| record.seq >= boundary && !record.completed_callback)
        .count()
}

/// True when there is at least one record in `[start_boundary, end_boundary)` and every record
/// there has run its completion handler with final status `Completed`.
///
/// This is a lock-only predicate: it never calls `Device::poll`, so a pipelined harness can use
/// it to retire an oldest frame while later frames' command buffers are still in flight.
pub fn all_completed_in_range(start_boundary: u64, end_boundary: u64) -> bool {
    let guard = lock_records();
    let mut any = false;
    for record in guard
        .iter()
        .filter(|record| record.seq >= start_boundary && record.seq < end_boundary)
    {
        any = true;
        if !record.completed_callback || !record.status_was_completed {
            return false;
        }
    }
    any
}

/// After a frame: wait (via `Device::poll(PollType::wait_indefinitely())` and then a short
/// spin on the completion-handler flag) until every intercepted command buffer at/after
/// `boundary` has run its completion handler, bounded by `timeout`.
///
/// Returns `false` on timeout (the caller must treat that as an incomplete measurement, not
/// silently drop the records).
pub fn wait_complete_since(device: &wgpu::Device, boundary: u64, timeout: Duration) -> bool {
    let deadline = Instant::now() + timeout;
    loop {
        if incomplete_since(boundary) == 0 {
            return true;
        }
        // Drive wgpu's completion processing too (the handler is invoked by the Metal driver
        // when the command buffer finishes; poll makes sure wgpu has had a chance to observe it).
        let _ = device.poll(wgpu::PollType::wait_indefinitely());
        if incomplete_since(boundary) == 0 {
            return true;
        }
        if Instant::now() >= deadline {
            return false;
        }
        std::thread::sleep(Duration::from_millis(1));
    }
}

/// Look up a record by sequence number (diagnostics only).
#[allow(dead_code)]
pub fn find_record(seq: u64) -> Option<CommandBufferTiming> {
    lock_records()
        .iter()
        .find(|record| record.seq == seq)
        .cloned()
}

/// The value Metal documents as "not started" for GPU timing fields.
pub const NOT_STARTED_TIME: f64 = 0.0;

// Retained is imported only for documentation/tests of the returned-type contract above.
#[allow(dead_code)]
fn _retained_is_available(_: Retained<AnyObject>) {}
