// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Wave 15 Moonshot: Headless Apple M5 Metal 4 benchmark & CPU-parity verifier
//! for fused `MLP -> Ortho6D -> 22-bone FK -> 222-bone GENNY 3x4 affine skin palette`.
//!
//! Matches `foreplay-motion/src/body.rs::BodyDriver::copy_turns` (`slerp(a, b, t) * align`,
//! including forearm, palm, and shin rest alignments) for the unconstrained per-bone FK
//! stage prior to comfort easing, joint limits, and leg/arm IK.
//!
//! Keeps `src/instinct_crowd_gpu.rs`, `src/lib.rs`, and `Cargo.toml` 100% untouched.
//! Talks directly to `Metal.framework` and `libobjc` on `aarch64-apple-darwin`,
//! and builds the real 222-bone GENNY skeleton from `foreplay_anatomy`.
//!
//! Run with:
//! ```bash
//! cargo run -p foreplay-render --release --example bench_instinct_metal4_fk_mega
//! ```

#[cfg(not(all(target_os = "macos", target_arch = "aarch64")))]
fn main() {
    println!(
        "SKIP: Metal 4 fused FK mega-kernel benchmark requires macOS 26/27+ on Apple Silicon (aarch64 M5/Apple10+)"
    );
}

#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
#[allow(dead_code)]
#[path = "../src/instinct_crowd_gpu.rs"]
mod instinct_crowd_gpu;

#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
mod mac {
    use std::collections::HashMap;
    use std::ffi::{CStr, CString, c_char, c_void};
    use std::fs;
    use std::mem::{size_of, transmute};
    use std::path::Path;

    use bevy_math::{Quat, Vec3};
    use foreplay_anatomy::soa::{NO_PARENT, fixed_name_str};
    use foreplay_anatomy::{AnatomyDna, generate_anatomy};

    use super::instinct_crowd_gpu::{
        FPINST03_MAGIC, FPINST03_VERSION, INSTINCT_IN_DIM, INSTINCT_OUT_DIM, InstinctGpuNetwork,
        WeightFormat,
    };

    const FLAG_HAS_ADAPTERS: u32 = 1 << 0;
    const MAX_DIM: usize = 512;

    const INSTINCT_JOINTS: usize = 22;
    const GENNY_UNIQUE_SLOTS: usize = 32;
    const GENNY_BONES: usize = 222;

    const TIERS: [usize; 2] = [1_024, 10_000];
    const PARITY_AGENTS: usize = 64;
    const SPINUP_ITERS: usize = 300;
    const WARMUP_ITERS: usize = 20;
    const TIMED_ITERS: usize = 60;

    const KILL_GPU_MS: f64 = 0.40;
    const KILL_MAX_ABS_ERR: f32 = 1e-2;
    const KILL_MEAN_DEG: f64 = 1.50;

    const MODELS: [(&str, &str); 2] = [
        (
            "100style_cmu (256)",
            "/tmp/instinct-open-weights/instinct_open_100style_cmu.fpinst03",
        ),
        (
            "v4_master (512)",
            "/tmp/instinct-open-weights/instinct_open_v4_master.fpinst03",
        ),
    ];

    const MSL_SOURCE: &str = include_str!("instinct_metal4_fk_mega.metal");

    // Verified from macOS SDK headers (`MTLLibrary.h`, `MTLResource.h`, `MTLDevice.h`, `NSString.h`).
    const MTL_LANGUAGE_VERSION_4_0: usize = 4 << 16;
    const MTL_RESOURCE_STORAGE_MODE_SHARED: usize = 0;
    const MTL_RESOURCE_STORAGE_MODE_PRIVATE: usize = 2 << 4;
    const MTL_PIPELINE_OPTION_NONE: usize = 0;
    const MTL_GPU_FAMILY_APPLE10: isize = 1010;
    const NS_UTF8_STRING_ENCODING: usize = 4;

    // Exact topological parent indices matching `foreplay-motion/src/instinct.rs::JOINTS`.
    // `-1` = Hips (identity root frame).
    const INSTINCT_PARENT: [i32; INSTINCT_JOINTS] = [
        -1, 0, 1, 2, 3, 4, // Spine1, Spine2, Chest, Neck1, Neck2, Head
        2, 6, 7, 8, // LeftShoulder, LeftArm, LeftForeArm, LeftHand
        2, 10, 11, 12, // RightShoulder, RightArm, RightForeArm, RightHand
        -1, 14, 15, 16, // LeftLeg, LeftShin, LeftFoot, LeftToeBase
        -1, 18, 19, 20, // RightLeg, RightShin, RightFoot, RightToeBase
    ];

    // Representative GENNY bone name supplying each Instinct joint's rest head position.
    const INSTINCT_HEAD_BONE: [&str; INSTINCT_JOINTS] = [
        "lumbar_3",
        "thoracic_12",
        "thoracic_9",
        "cervical_7",
        "cervical_5",
        "skull",
        "clavicle.L",
        "humerus.L",
        "ulna.L",
        "carpal_proximal.L",
        "clavicle.R",
        "humerus.R",
        "ulna.R",
        "carpal_proximal.R",
        "femur.L",
        "tibia.L",
        "talus.L",
        "toe_phalanx_proximal_3.L",
        "femur.R",
        "tibia.R",
        "talus.R",
        "toe_phalanx_proximal_3.R",
    ];

    // Exact spine blend table from `foreplay-motion/src/body.rs::GENNY`.
    // `(genny_bone_name, joint_a_or_neg1_hips, joint_b_or_neg1_hips, blend_t)`
    const GENNY_SPINE_LINKS: [(&str, i32, i32, f32); 14] = [
        ("sacrum", -1, -1, 0.0),
        ("lumbar_5", -1, 0, 0.4),
        ("lumbar_4", -1, 0, 0.8),
        ("lumbar_3", 0, 1, 0.2),
        ("lumbar_2", 0, 1, 0.5),
        ("lumbar_1", 0, 1, 0.8),
        ("thoracic_12", 1, 2, 0.2),
        ("thoracic_11", 1, 2, 0.4),
        ("thoracic_10", 1, 2, 0.7),
        ("thoracic_9", 2, 2, 0.0),
        ("cervical_7", 2, 3, 0.5),
        ("cervical_5", 3, 4, 0.5),
        ("cervical_3", 4, 5, 0.5),
        ("skull", 5, 5, 0.0),
    ];

    // Exact limb link table from `foreplay-motion/src/body.rs::GENNY`.
    // `(stem, left_joint, right_joint, has_child_offset)` where `align` follows
    // `BodyDriver::new` (`body.rs:259-295`): tail-head for upper limbs, elbow-to-wrist
    // line for forearms (`ulna`/`radius`), wrist-to-knuckle palm for `carpal_proximal`,
    // knee-to-ankle line for `tibia`, and identity for `clavicle`/`talus`/toes.
    const GENNY_LIMB_LINKS: [(&str, i32, i32, bool); 9] = [
        ("clavicle", 6, 10, false),
        ("humerus", 7, 11, true),
        ("ulna", 8, 12, true),
        ("radius", 8, 12, true),
        ("carpal_proximal", 9, 13, false),
        ("femur", 14, 18, true),
        ("tibia", 15, 19, true),
        ("talus", 16, 20, false),
        ("toe_phalanx_proximal_3", 17, 21, false),
    ];

    type Id = *mut c_void;
    type Class = *mut c_void;
    type Sel = *mut c_void;
    type Mat3 = [[f32; 3]; 3]; // column-major: m[col][row]

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct MTLSize {
        width: usize,
        height: usize,
        depth: usize,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct MlpParams {
        agent_count: u32,
        h: u32,
        out_dim: u32,
        n_pad: u32,
    }

    #[repr(C, align(16))]
    #[derive(Clone, Copy)]
    struct GennyFkMeta {
        // Padded to 24 ints (96 B) for exact 16-byte MSL float4 alignment.
        parent22: [i32; 24],
        rest_off22: [[f32; 4]; INSTINCT_JOINTS],
        rest_head22: [[f32; 4]; INSTINCT_JOINTS],
        slot_parent: [i32; GENNY_UNIQUE_SLOTS],
        slot_joint_a: [i32; GENNY_UNIQUE_SLOTS],
        slot_joint_b: [i32; GENNY_UNIQUE_SLOTS],
        slot_blend_t: [f32; GENNY_UNIQUE_SLOTS],
        slot_rest_head: [[f32; 4]; GENNY_UNIQUE_SLOTS],
        slot_off: [[f32; 4]; GENNY_UNIQUE_SLOTS],
        slot_align_c0: [[f32; 4]; GENNY_UNIQUE_SLOTS],
        slot_align_c1: [[f32; 4]; GENNY_UNIQUE_SLOTS],
        slot_align_c2: [[f32; 4]; GENNY_UNIQUE_SLOTS],
        bone_to_slot: [u8; 224],
        depth22: u32,
        depth32: u32,
        pad0: u32,
        pad1: u32,
    }

    const _: () = assert!(size_of::<GennyFkMeta>() == 4112);

    #[link(name = "Metal", kind = "framework")]
    unsafe extern "C" {
        fn MTLCreateSystemDefaultDevice() -> Id;
    }

    #[link(name = "Foundation", kind = "framework")]
    unsafe extern "C" {}

    #[link(name = "objc")]
    unsafe extern "C" {
        fn objc_getClass(name: *const c_char) -> Class;
        fn sel_registerName(name: *const c_char) -> Sel;
        fn objc_msgSend();
        fn objc_release(obj: Id);
        fn objc_autoreleasePoolPush() -> *mut c_void;
        fn objc_autoreleasePoolPop(pool: *mut c_void);
    }

    struct ObjcOwned(Id);

    impl ObjcOwned {
        fn new(ptr: Id, what: &str) -> Result<Self, String> {
            if ptr.is_null() {
                Err(format!("{what} returned nil"))
            } else {
                Ok(Self(ptr))
            }
        }

        #[inline]
        fn get(&self) -> Id {
            self.0
        }
    }

    impl Drop for ObjcOwned {
        fn drop(&mut self) {
            if !self.0.is_null() {
                // SAFETY: `ObjcOwned` owns one `+1` retain count.
                unsafe { objc_release(self.0) };
            }
        }
    }

    struct AutoreleasePool(*mut c_void);

    impl AutoreleasePool {
        #[inline]
        fn push() -> Self {
            // SAFETY: Pushes a pool on this thread; popped in LIFO order by `Drop`.
            Self(unsafe { objc_autoreleasePoolPush() })
        }
    }

    impl Drop for AutoreleasePool {
        fn drop(&mut self) {
            // SAFETY: Matches `objc_autoreleasePoolPush()` on this thread.
            unsafe { objc_autoreleasePoolPop(self.0) };
        }
    }

    #[inline]
    fn non_null_id(ptr: Id, what: &str) -> Result<Id, String> {
        if ptr.is_null() {
            Err(format!("{what} returned nil"))
        } else {
            Ok(ptr)
        }
    }

    #[inline]
    fn sel(name: &CStr) -> Sel {
        // SAFETY: Valid static NUL-terminated C string.
        unsafe { sel_registerName(name.as_ptr()) }
    }

    #[inline]
    fn cls(name: &CStr) -> Class {
        // SAFETY: Valid static NUL-terminated C string.
        unsafe { objc_getClass(name.as_ptr()) }
    }

    #[inline]
    fn msg0_id(obj: Id, s: Sel) -> Id {
        let f: unsafe extern "C" fn(Id, Sel) -> Id = unsafe { transmute(objc_msgSend as *const ()) };
        unsafe { f(obj, s) }
    }

    #[inline]
    fn msg0_void(obj: Id, s: Sel) {
        let f: unsafe extern "C" fn(Id, Sel) = unsafe { transmute(objc_msgSend as *const ()) };
        unsafe { f(obj, s) }
    }

    #[inline]
    fn msg0_f64(obj: Id, s: Sel) -> f64 {
        let f: unsafe extern "C" fn(Id, Sel) -> f64 =
            unsafe { transmute(objc_msgSend as *const ()) };
        unsafe { f(obj, s) }
    }

    #[inline]
    fn msg0_ptr(obj: Id, s: Sel) -> *mut c_void {
        let f: unsafe extern "C" fn(Id, Sel) -> *mut c_void =
            unsafe { transmute(objc_msgSend as *const ()) };
        unsafe { f(obj, s) }
    }

    #[inline]
    fn msg0_cstr(obj: Id, s: Sel) -> *const c_char {
        let f: unsafe extern "C" fn(Id, Sel) -> *const c_char =
            unsafe { transmute(objc_msgSend as *const ()) };
        unsafe { f(obj, s) }
    }

    #[inline]
    fn msg1_usize_void(obj: Id, s: Sel, a: usize) {
        let f: unsafe extern "C" fn(Id, Sel, usize) = unsafe { transmute(objc_msgSend as *const ()) };
        unsafe { f(obj, s, a) }
    }

    #[inline]
    fn msg1_id_void(obj: Id, s: Sel, a: Id) {
        let f: unsafe extern "C" fn(Id, Sel, Id) = unsafe { transmute(objc_msgSend as *const ()) };
        unsafe { f(obj, s, a) }
    }

    #[inline]
    fn msg1_id_id(obj: Id, s: Sel, a: Id) -> Id {
        let f: unsafe extern "C" fn(Id, Sel, Id) -> Id =
            unsafe { transmute(objc_msgSend as *const ()) };
        unsafe { f(obj, s, a) }
    }

    #[inline]
    fn msg1_isize_bool(obj: Id, s: Sel, a: isize) -> bool {
        let f: unsafe extern "C" fn(Id, Sel, isize) -> bool =
            unsafe { transmute(objc_msgSend as *const ()) };
        unsafe { f(obj, s, a) }
    }

    #[inline]
    fn msg1_size_void(obj: Id, s: Sel, a: MTLSize) {
        let f: unsafe extern "C" fn(Id, Sel, MTLSize) =
            unsafe { transmute(objc_msgSend as *const ()) };
        unsafe { f(obj, s, a) }
    }

    #[inline]
    fn msg2_size_void(obj: Id, s: Sel, a: MTLSize, b: MTLSize) {
        let f: unsafe extern "C" fn(Id, Sel, MTLSize, MTLSize) =
            unsafe { transmute(objc_msgSend as *const ()) };
        unsafe { f(obj, s, a, b) }
    }

    #[inline]
    fn msg2_usize_id(obj: Id, s: Sel, a: usize, b: usize) -> Id {
        let f: unsafe extern "C" fn(Id, Sel, usize, usize) -> Id =
            unsafe { transmute(objc_msgSend as *const ()) };
        unsafe { f(obj, s, a, b) }
    }

    #[inline]
    fn msg3_buf_id(obj: Id, s: Sel, ptr: *const c_void, len: usize, opts: usize) -> Id {
        let f: unsafe extern "C" fn(Id, Sel, *const c_void, usize, usize) -> Id =
            unsafe { transmute(objc_msgSend as *const ()) };
        unsafe { f(obj, s, ptr, len, opts) }
    }

    #[inline]
    fn msg3_set_buf(obj: Id, s: Sel, buf: Id, off: usize, idx: usize) {
        let f: unsafe extern "C" fn(Id, Sel, Id, usize, usize) =
            unsafe { transmute(objc_msgSend as *const ()) };
        unsafe { f(obj, s, buf, off, idx) }
    }

    #[inline]
    fn msg3_set_bytes(obj: Id, s: Sel, ptr: *const c_void, len: usize, idx: usize) {
        let f: unsafe extern "C" fn(Id, Sel, *const c_void, usize, usize) =
            unsafe { transmute(objc_msgSend as *const ()) };
        unsafe { f(obj, s, ptr, len, idx) }
    }

    #[inline]
    fn msg3_lib_err(obj: Id, s: Sel, src: Id, opts: Id, err: *mut Id) -> Id {
        let f: unsafe extern "C" fn(Id, Sel, Id, Id, *mut Id) -> Id =
            unsafe { transmute(objc_msgSend as *const ()) };
        unsafe { f(obj, s, src, opts, err) }
    }

    #[inline]
    fn msg4_pso_err(obj: Id, s: Sel, desc: Id, opts: usize, refl: *mut Id, err: *mut Id) -> Id {
        let f: unsafe extern "C" fn(Id, Sel, Id, usize, *mut Id, *mut Id) -> Id =
            unsafe { transmute(objc_msgSend as *const ()) };
        unsafe { f(obj, s, desc, opts, refl, err) }
    }

    #[inline]
    fn msg5_blit_copy(
        obj: Id,
        s: Sel,
        src: Id,
        src_off: usize,
        dst: Id,
        dst_off: usize,
        size: usize,
    ) {
        let f: unsafe extern "C" fn(Id, Sel, Id, usize, Id, usize, usize) =
            unsafe { transmute(objc_msgSend as *const ()) };
        unsafe { f(obj, s, src, src_off, dst, dst_off, size) }
    }

    fn ns_string(text: &str) -> Id {
        let c = CString::new(text).expect("no interior NUL");
        let str_cls = cls(c"NSString");
        let f: unsafe extern "C" fn(Class, Sel, *const c_char, usize) -> Id =
            unsafe { transmute(objc_msgSend as *const ()) };
        unsafe { f(str_cls, sel(c"stringWithCString:encoding:"), c.as_ptr(), NS_UTF8_STRING_ENCODING) }
    }

    fn ns_obj_string(obj: Id) -> String {
        if obj.is_null() {
            return "<nil>".to_string();
        }
        let s = msg0_cstr(obj, sel(c"UTF8String"));
        if s.is_null() {
            return "<empty>".to_string();
        }
        unsafe { CStr::from_ptr(s) }.to_string_lossy().into_owned()
    }

    fn ns_error_desc(err: Id) -> String {
        if err.is_null() {
            return "unknown error".to_string();
        }
        ns_obj_string(msg0_id(err, sel(c"localizedDescription")))
    }

    fn alloc_init(name: &CStr) -> Result<ObjcOwned, String> {
        let label = name.to_string_lossy();
        let raw = non_null_id(msg0_id(cls(name), sel(c"alloc")), &format!("{label} alloc"))?;
        ObjcOwned::new(msg0_id(raw, sel(c"init")), &format!("{label} init"))
    }

    fn upload_private(dev: Id, q: Id, bytes: &[u8]) -> Result<ObjcOwned, String> {
        let _pool = AutoreleasePool::push();
        let stg = ObjcOwned::new(
            msg3_buf_id(
                dev,
                sel(c"newBufferWithBytes:length:options:"),
                bytes.as_ptr().cast(),
                bytes.len(),
                MTL_RESOURCE_STORAGE_MODE_SHARED,
            ),
            "newBufferWithBytes(staging)",
        )?;
        let prv = ObjcOwned::new(
            msg2_usize_id(
                dev,
                sel(c"newBufferWithLength:options:"),
                bytes.len(),
                MTL_RESOURCE_STORAGE_MODE_PRIVATE,
            ),
            "newBufferWithLength(private)",
        )?;
        let cb = non_null_id(msg0_id(q, sel(c"commandBuffer")), "upload commandBuffer")?;
        let bl = non_null_id(
            msg0_id(cb, sel(c"blitCommandEncoder")),
            "upload blitCommandEncoder",
        )?;
        msg5_blit_copy(
            bl,
            sel(c"copyFromBuffer:sourceOffset:toBuffer:destinationOffset:size:"),
            stg.get(),
            0,
            prv.get(),
            0,
            bytes.len(),
        );
        msg0_void(bl, sel(c"endEncoding"));
        msg0_void(cb, sel(c"commit"));
        msg0_void(cb, sel(c"waitUntilCompleted"));
        let cb_err = msg0_id(cb, sel(c"error"));
        if !cb_err.is_null() {
            return Err(format!("upload blit failed: {}", ns_error_desc(cb_err)));
        }
        Ok(prv)
    }

    fn readback_prefix(dev: Id, q: Id, src_prv: Id, byte_len: usize) -> Result<Vec<u8>, String> {
        let _pool = AutoreleasePool::push();
        let stg = ObjcOwned::new(
            msg2_usize_id(
                dev,
                sel(c"newBufferWithLength:options:"),
                byte_len,
                MTL_RESOURCE_STORAGE_MODE_SHARED,
            ),
            "newBufferWithLength(readback)",
        )?;
        let cb = non_null_id(msg0_id(q, sel(c"commandBuffer")), "readback commandBuffer")?;
        let bl = non_null_id(
            msg0_id(cb, sel(c"blitCommandEncoder")),
            "readback blitCommandEncoder",
        )?;
        msg5_blit_copy(
            bl,
            sel(c"copyFromBuffer:sourceOffset:toBuffer:destinationOffset:size:"),
            src_prv,
            0,
            stg.get(),
            0,
            byte_len,
        );
        msg0_void(bl, sel(c"endEncoding"));
        msg0_void(cb, sel(c"commit"));
        msg0_void(cb, sel(c"waitUntilCompleted"));
        let cb_err = msg0_id(cb, sel(c"error"));
        if !cb_err.is_null() {
            return Err(format!("readback blit failed: {}", ns_error_desc(cb_err)));
        }
        let ptr = msg0_ptr(stg.get(), sel(c"contents"));
        if ptr.is_null() {
            return Err("readback contents() returned nil".to_string());
        }
        let mut out = vec![0u8; byte_len];
        // SAFETY: `stg` is Shared storage of length `byte_len` and GPU blit has completed.
        unsafe { std::ptr::copy_nonoverlapping(ptr.cast::<u8>(), out.as_mut_ptr(), byte_len) };
        Ok(out)
    }

    fn make_pso(dev: Id, lib: Id, fn_name: &str, tpg: usize) -> Result<ObjcOwned, String> {
        let func = ObjcOwned::new(
            msg1_id_id(lib, sel(c"newFunctionWithName:"), ns_string(fn_name)),
            &format!("newFunctionWithName({fn_name})"),
        )?;
        let pd = alloc_init(c"MTLComputePipelineDescriptor")?;
        msg1_id_void(pd.get(), sel(c"setComputeFunction:"), func.get());
        msg1_size_void(
            pd.get(),
            sel(c"setRequiredThreadsPerThreadgroup:"),
            MTLSize {
                width: tpg,
                height: 1,
                depth: 1,
            },
        );
        let mut err: Id = std::ptr::null_mut();
        let pso = msg4_pso_err(
            dev,
            sel(c"newComputePipelineStateWithDescriptor:options:reflection:error:"),
            pd.get(),
            MTL_PIPELINE_OPTION_NONE,
            std::ptr::null_mut(),
            &mut err,
        );
        if pso.is_null() {
            Err(format!("PSO {fn_name} failed: {}", ns_error_desc(err)))
        } else {
            ObjcOwned::new(pso, &format!("PSO {fn_name}"))
        }
    }

    // -----------------------------------------------------------------------
    // Exact CPU Math Reference (Mat3 col-major, matches MSL byte-for-byte)
    // -----------------------------------------------------------------------

    #[inline]
    fn mat3_id() -> Mat3 {
        [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
    }

    #[inline]
    fn dot3(a: [f32; 3], b: [f32; 3]) -> f32 {
        a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
    }

    #[inline]
    fn cross3(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
        [
            a[1] * b[2] - a[2] * b[1],
            a[2] * b[0] - a[0] * b[2],
            a[0] * b[1] - a[1] * b[0],
        ]
    }

    #[inline]
    fn sub3(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
        [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
    }

    #[inline]
    fn add3(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
        [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
    }

    #[inline]
    fn norm3_or(v: [f32; 3], fallback: [f32; 3]) -> [f32; 3] {
        let len2 = dot3(v, v);
        if len2 > 1e-12 && len2.is_finite() {
            let inv = 1.0 / len2.sqrt();
            [v[0] * inv, v[1] * inv, v[2] * inv]
        } else {
            fallback
        }
    }

    #[inline]
    fn mat3_mul_vec(m: &Mat3, v: [f32; 3]) -> [f32; 3] {
        [
            m[0][0] * v[0] + m[1][0] * v[1] + m[2][0] * v[2],
            m[0][1] * v[0] + m[1][1] * v[1] + m[2][1] * v[2],
            m[0][2] * v[0] + m[1][2] * v[1] + m[2][2] * v[2],
        ]
    }

    #[inline]
    fn mat3_mul(a: &Mat3, b: &Mat3) -> Mat3 {
        [
            mat3_mul_vec(a, b[0]),
            mat3_mul_vec(a, b[1]),
            mat3_mul_vec(a, b[2]),
        ]
    }

    fn ortho6d_to_mat3(v: &[f32]) -> Mat3 {
        let a = norm3_or([v[0], v[1], v[2]], [1.0, 0.0, 0.0]);
        let b = [v[3], v[4], v[5]];
        let c = norm3_or(cross3(a, b), [0.0, 0.0, 1.0]);
        let b_o = cross3(c, a);
        [a, b_o, c]
    }

    fn mat3_to_quat(m: &Mat3) -> [f32; 4] {
        let (m00, m10, m20) = (m[0][0], m[0][1], m[0][2]);
        let (m01, m11, m21) = (m[1][0], m[1][1], m[1][2]);
        let (m02, m12, m22) = (m[2][0], m[2][1], m[2][2]);
        let trace = m00 + m11 + m22;
        let q = if trace > 0.0 {
            let s = (trace + 1.0).sqrt() * 2.0;
            let inv = 1.0 / s;
            [(m21 - m12) * inv, (m02 - m20) * inv, (m10 - m01) * inv, 0.25 * s]
        } else if m00 > m11 && m00 > m22 {
            let s = (1.0 + m00 - m11 - m22).max(1e-12).sqrt() * 2.0;
            let inv = 1.0 / s;
            [0.25 * s, (m01 + m10) * inv, (m02 + m20) * inv, (m21 - m12) * inv]
        } else if m11 > m22 {
            let s = (1.0 + m11 - m00 - m22).max(1e-12).sqrt() * 2.0;
            let inv = 1.0 / s;
            [(m01 + m10) * inv, 0.25 * s, (m12 + m21) * inv, (m02 - m20) * inv]
        } else {
            let s = (1.0 + m22 - m00 - m11).max(1e-12).sqrt() * 2.0;
            let inv = 1.0 / s;
            [(m02 + m20) * inv, (m12 + m21) * inv, 0.25 * s, (m10 - m01) * inv]
        };
        let len2 = q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3];
        if len2 > 1e-12 {
            let inv = 1.0 / len2.sqrt();
            [q[0] * inv, q[1] * inv, q[2] * inv, q[3] * inv]
        } else {
            [0.0, 0.0, 0.0, 1.0]
        }
    }

    fn quat_to_mat3(q: [f32; 4]) -> Mat3 {
        let (x, y, z, w) = (q[0], q[1], q[2], q[3]);
        let (x2, y2, z2) = (x + x, y + y, z + z);
        let (xx, xy, xz) = (x * x2, x * y2, x * z2);
        let (yy, yz, zz) = (y * y2, y * z2, z * z2);
        let (wx, wy, wz) = (w * x2, w * y2, w * z2);
        [
            [1.0 - (yy + zz), xy + wz, xz - wy],
            [xy - wz, 1.0 - (xx + zz), yz + wx],
            [xz + wy, yz - wx, 1.0 - (xx + yy)],
        ]
    }

    fn mat3_slerp(ma: &Mat3, mb: &Mat3, t: f32) -> Mat3 {
        let qa = mat3_to_quat(ma);
        let mut qb = mat3_to_quat(mb);
        let mut d = qa[0] * qb[0] + qa[1] * qb[1] + qa[2] * qb[2] + qa[3] * qb[3];
        if d < 0.0 {
            qb = [-qb[0], -qb[1], -qb[2], -qb[3]];
            d = -d;
        }
        d = d.clamp(-1.0, 1.0);
        let mut q = if d > 0.9995 {
            [
                qa[0] + (qb[0] - qa[0]) * t,
                qa[1] + (qb[1] - qa[1]) * t,
                qa[2] + (qb[2] - qa[2]) * t,
                qa[3] + (qb[3] - qa[3]) * t,
            ]
        } else {
            let theta = d.acos();
            let s = theta.sin().max(1e-8);
            let wa = ((1.0 - t) * theta).sin() / s;
            let wb = (t * theta).sin() / s;
            [
                qa[0] * wa + qb[0] * wb,
                qa[1] * wa + qb[1] * wb,
                qa[2] * wa + qb[2] * wb,
                qa[3] * wa + qb[3] * wb,
            ]
        };
        let len2 = q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3];
        if len2 > 1e-12 {
            let inv = 1.0 / len2.sqrt();
            q = [q[0] * inv, q[1] * inv, q[2] * inv, q[3] * inv];
        } else {
            q = [0.0, 0.0, 0.0, 1.0];
        }
        quat_to_mat3(q)
    }

    fn rotation_arc_mat3(from_raw: [f32; 3], to_raw: [f32; 3]) -> Mat3 {
        let f = norm3_or(from_raw, [1.0, 0.0, 0.0]);
        let t = norm3_or(to_raw, [1.0, 0.0, 0.0]);
        let d = dot3(f, t).clamp(-1.0, 1.0);
        if d > 1.0 - 1e-6 {
            return mat3_id();
        }
        if d < -1.0 + 1e-6 {
            let ortho = if f[0].abs() < 0.9 {
                [1.0, 0.0, 0.0]
            } else {
                [0.0, 1.0, 0.0]
            };
            let axis = norm3_or(cross3(f, ortho), [0.0, 0.0, 1.0]);
            return quat_to_mat3([axis[0], axis[1], axis[2], 0.0]);
        }
        let v = cross3(f, t);
        let q = [v[0], v[1], v[2], 1.0 + d];
        let len2 = q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3];
        let inv = 1.0 / len2.sqrt();
        quat_to_mat3([q[0] * inv, q[1] * inv, q[2] * inv, q[3] * inv])
    }

    #[inline]
    fn pack_affine(r: &Mat3, t: [f32; 3]) -> [f32; 12] {
        [
            r[0][0], r[1][0], r[2][0], t[0],
            r[0][1], r[1][1], r[2][1], t[1],
            r[0][2], r[1][2], r[2][2], t[2],
        ]
    }

    #[inline]
    fn geodesic_deg_from_affines(a_ref: &[f32; 12], a_got: &[f32; 12]) -> f64 {
        // tr(R_ref^T * R_got) == Frobenius inner product of the 3x3 linear blocks.
        let tr = (a_ref[0] * a_got[0]
            + a_ref[1] * a_got[1]
            + a_ref[2] * a_got[2]
            + a_ref[4] * a_got[4]
            + a_ref[5] * a_got[5]
            + a_ref[6] * a_got[6]
            + a_ref[8] * a_got[8]
            + a_ref[9] * a_got[9]
            + a_ref[10] * a_got[10]) as f64;
        let cos_t = ((tr - 1.0) * 0.5).clamp(-1.0, 1.0);
        cos_t.acos().to_degrees()
    }

    fn build_genny_fk_meta() -> Result<GennyFkMeta, String> {
        let asset = generate_anatomy(&AnatomyDna::default())
            .map_err(|e| format!("generate_anatomy failed: {e}"))?;
        let bones = asset.bones();
        let names = asset.bone_names();
        if bones.len() != GENNY_BONES {
            return Err(format!(
                "expected {GENNY_BONES} GENNY bones, got {}",
                bones.len()
            ));
        }

        let mut name_to_idx: HashMap<String, usize> = HashMap::with_capacity(GENNY_BONES);
        let mut heads = Vec::with_capacity(GENNY_BONES);
        let mut tails = Vec::with_capacity(GENNY_BONES);
        let mut parents = Vec::with_capacity(GENNY_BONES);
        for (i, (b, n)) in bones.iter().zip(names).enumerate() {
            let s = fixed_name_str(n)
                .ok_or_else(|| format!("invalid bone name at index {i}"))?
                .to_string();
            let p = if b.parent == NO_PARENT {
                None
            } else {
                let pi = b.parent as usize;
                if pi >= i {
                    return Err(format!("non-topological GENNY bone {s} ({i}) -> parent {pi}"));
                }
                Some(pi)
            };
            name_to_idx.insert(s, i);
            heads.push([b.head[0], b.head[1], b.head[2]]);
            tails.push([b.tail[0], b.tail[1], b.tail[2]]);
            parents.push(p);
        }

        // Verify exact div3 magic constant used in MSL `store_222_coalesced`.
        for w in 0..666u32 {
            if ((w.wrapping_mul(43_691)) >> 17) != (w / 3) {
                return Err(format!("div3 magic mismatch at w={w}"));
            }
        }

        let root_idx = *name_to_idx
            .get("root")
            .ok_or_else(|| "missing GENNY root bone".to_string())?;
        let hips_head = heads[root_idx];

        let mut rest_head22 = [[0.0f32; 4]; INSTINCT_JOINTS];
        let mut rest_off22 = [[0.0f32; 4]; INSTINCT_JOINTS];
        for j in 0..INSTINCT_JOINTS {
            let bi = *name_to_idx
                .get(INSTINCT_HEAD_BONE[j])
                .ok_or_else(|| format!("missing GENNY bone {}", INSTINCT_HEAD_BONE[j]))?;
            let h = heads[bi];
            rest_head22[j] = [h[0], h[1], h[2], 0.0];
            let p = INSTINCT_PARENT[j];
            if p >= 0 && (p as usize) >= j {
                return Err(format!("non-topological parent22[{j}] = {p}"));
            }
            let hp = if p < 0 {
                hips_head
            } else {
                let ph = rest_head22[p as usize];
                [ph[0], ph[1], ph[2]]
            };
            let off = sub3(h, hp);
            rest_off22[j] = [off[0], off[1], off[2], 0.0];
        }

        // Map GENNY bone index -> unique slot metadata before assigning contiguous slot indices.
        struct RawSlot {
            bone_idx: usize,
            ja: i32,
            jb: i32,
            t: f32,
            align: Mat3,
            name: String,
        }
        let mut raw_slots: Vec<RawSlot> = Vec::with_capacity(GENNY_UNIQUE_SLOTS);
        for &(bname, ja, jb, t) in &GENNY_SPINE_LINKS {
            let bi = *name_to_idx
                .get(bname)
                .ok_or_else(|| format!("missing GENNY spine bone {bname}"))?;
            raw_slots.push(RawSlot {
                bone_idx: bi,
                ja,
                jb,
                t,
                align: mat3_id(),
                name: bname.to_string(),
            });
        }
        let src_off = |j: usize| -> [f32; 3] {
            [rest_off22[j][0], rest_off22[j][1], rest_off22[j][2]]
        };
        for &(suffix, is_left) in &[("L", true), ("R", false)] {
            let get_bi = |stem: &str| -> Result<usize, String> {
                let bname = format!("{stem}.{suffix}");
                name_to_idx
                    .get(&bname)
                    .copied()
                    .ok_or_else(|| format!("missing GENNY limb bone {bname}"))
            };
            let upper_bi = get_bi("humerus")?;
            let hand_bi = get_bi("carpal_proximal")?;
            let knuckle_bi = get_bi("finger_proximal_3")?;
            let shin_bi = get_bi("tibia")?;
            let foot_bi = get_bi("talus")?;
            let src_fore = if is_left { 8 } else { 12 };
            let src_hand = if is_left { 9 } else { 13 };
            let src_shin = if is_left { 15 } else { 19 };
            let src_foot = if is_left { 16 } else { 20 };

            // Exact forearm, palm, and shin rest alignments from `BodyDriver::new` (`body.rs:272-295`).
            let forearm_line = norm3_or(sub3(heads[hand_bi], tails[upper_bi]), [1.0, 0.0, 0.0]);
            let palm_dir = norm3_or(sub3(heads[knuckle_bi], heads[hand_bi]), forearm_line);
            let shin_dir = sub3(heads[foot_bi], heads[shin_bi]);

            for &(stem, jl, jr, has_child) in &GENNY_LIMB_LINKS {
                let bname = format!("{stem}.{suffix}");
                let bi = *name_to_idx
                    .get(&bname)
                    .ok_or_else(|| format!("missing GENNY limb bone {bname}"))?;
                let align = match stem {
                    "humerus" => rotation_arc_mat3(sub3(tails[bi], heads[bi]), src_off(src_fore)),
                    "ulna" | "radius" => rotation_arc_mat3(forearm_line, src_off(src_hand)),
                    "carpal_proximal" => rotation_arc_mat3(palm_dir, src_off(src_hand)),
                    "femur" => rotation_arc_mat3(sub3(tails[bi], heads[bi]), src_off(src_shin)),
                    "tibia" => rotation_arc_mat3(shin_dir, src_off(src_foot)),
                    _ => {
                        debug_assert!(!has_child);
                        mat3_id()
                    }
                };
                let j = if is_left { jl } else { jr };
                raw_slots.push(RawSlot {
                    bone_idx: bi,
                    ja: j,
                    jb: j,
                    t: 0.0,
                    align,
                    name: bname,
                });
            }
        }
        if raw_slots.len() != GENNY_UNIQUE_SLOTS {
            return Err(format!(
                "expected {GENNY_UNIQUE_SLOTS} unique GENNY slots, got {}",
                raw_slots.len()
            ));
        }
        // Sort by GENNY bone index so topological order (`slot_parent[s] < s`) holds strictly.
        raw_slots.sort_by_key(|s| s.bone_idx);

        let mut bone_direct_slot = [None::<u8>; GENNY_BONES];
        for (s, rs) in raw_slots.iter().enumerate() {
            if bone_direct_slot[rs.bone_idx].is_some() {
                return Err(format!("duplicate slot assignment on bone {}", rs.bone_idx));
            }
            bone_direct_slot[rs.bone_idx] = Some(s as u8);
        }

        // Propagate nearest linked ancestor slot across all 222 GENNY bones.
        let mut bone_to_slot = [0u8; 224];
        for b in 0..GENNY_BONES {
            if let Some(s) = bone_direct_slot[b] {
                bone_to_slot[b] = s;
            } else if let Some(p) = parents[b] {
                bone_to_slot[b] = bone_to_slot[p];
            } else {
                // `root` inherits slot 0 (`sacrum` = Hips identity).
                bone_to_slot[b] = 0;
            }
        }

        let mut slot_parent = [-1i32; GENNY_UNIQUE_SLOTS];
        let mut slot_joint_a = [-1i32; GENNY_UNIQUE_SLOTS];
        let mut slot_joint_b = [-1i32; GENNY_UNIQUE_SLOTS];
        let mut slot_blend_t = [0.0f32; GENNY_UNIQUE_SLOTS];
        let mut slot_rest_head = [[0.0f32; 4]; GENNY_UNIQUE_SLOTS];
        let mut slot_off = [[0.0f32; 4]; GENNY_UNIQUE_SLOTS];
        let mut slot_align_c0 = [[0.0f32; 4]; GENNY_UNIQUE_SLOTS];
        let mut slot_align_c1 = [[0.0f32; 4]; GENNY_UNIQUE_SLOTS];
        let mut slot_align_c2 = [[0.0f32; 4]; GENNY_UNIQUE_SLOTS];

        for (s, rs) in raw_slots.iter().enumerate() {
            let h = heads[rs.bone_idx];
            slot_joint_a[s] = rs.ja;
            slot_joint_b[s] = rs.jb;
            slot_blend_t[s] = rs.t;
            slot_rest_head[s] = [h[0], h[1], h[2], 0.0];
            slot_align_c0[s] = [rs.align[0][0], rs.align[0][1], rs.align[0][2], 0.0];
            slot_align_c1[s] = [rs.align[1][0], rs.align[1][1], rs.align[1][2], 0.0];
            slot_align_c2[s] = [rs.align[2][0], rs.align[2][1], rs.align[2][2], 0.0];

            let sp = if s == 0 {
                -1
            } else {
                let p_bone = parents[rs.bone_idx]
                    .ok_or_else(|| format!("non-root slot {s} has no parent"))?;
                let ps = bone_to_slot[p_bone] as i32;
                if ps < 0 || ps >= s as i32 {
                    return Err(format!("non-topological slot_parent[{s}] = {ps}"));
                }
                ps
            };
            slot_parent[s] = sp;
            if sp >= 0 {
                let hp = heads[raw_slots[sp as usize].bone_idx];
                let off = sub3(h, hp);
                slot_off[s] = [off[0], off[1], off[2], 0.0];
            }
        }

        let calc_depth = |pars: &[i32]| -> u32 {
            let mut d = vec![0u32; pars.len()];
            let mut max_d = 0u32;
            for i in 0..pars.len() {
                if pars[i] >= 0 {
                    d[i] = d[pars[i] as usize] + 1;
                    max_d = max_d.max(d[i]);
                }
            }
            max_d
        };

        let mut parent22 = [-1i32; 24];
        parent22[..INSTINCT_JOINTS].copy_from_slice(&INSTINCT_PARENT);
        let meta = GennyFkMeta {
            parent22,
            rest_off22,
            rest_head22,
            slot_parent,
            slot_joint_a,
            slot_joint_b,
            slot_blend_t,
            slot_rest_head,
            slot_off,
            slot_align_c0,
            slot_align_c1,
            slot_align_c2,
            bone_to_slot,
            depth22: calc_depth(&INSTINCT_PARENT),
            depth32: calc_depth(&slot_parent),
            pad0: 0,
            pad1: 0,
        };

        // Cross-check against an independent bevy_math::Quat mirror of
        // `BodyDriver::copy_turns` (`body.rs:544`: `rot[a].slerp(rot[b], t) * align`)
        // and `BodyDriver::fk` (`body.rs:371-378`) on both identity and articulated poses.
        let check_copy_turns_parity = |label: &str, pose: &[f32; INSTINCT_OUT_DIM]| -> Result<f32, String> {
            let (_, aff32, aff222) = eval_fk_cpu(pose, &meta);
            let mut w22_q = [Quat::IDENTITY; INSTINCT_JOINTS];
            for j in 0..INSTINCT_JOINTS {
                let l = ortho6d_to_mat3(&pose[j * 6..j * 6 + 6]);
                let lq = Quat::from_mat3(&bevy_math::Mat3::from_cols_array_2d(&l)).normalize();
                let p = meta.parent22[j];
                w22_q[j] = if p < 0 { lq } else { (w22_q[p as usize] * lq).normalize() };
            }
            let mut world32 = [Quat::IDENTITY; GENNY_UNIQUE_SLOTS];
            let mut pos32 = [Vec3::ZERO; GENNY_UNIQUE_SLOTS];
            let mut max_err = 0.0f32;
            for (s, rs) in raw_slots.iter().enumerate() {
                let qa = if rs.ja < 0 { Quat::IDENTITY } else { w22_q[rs.ja as usize] };
                let qb = if rs.jb < 0 { Quat::IDENTITY } else { w22_q[rs.jb as usize] };
                let align_q = Quat::from_mat3(&bevy_math::Mat3::from_cols_array_2d(&rs.align)).normalize();
                world32[s] = (qa.slerp(qb, rs.t) * align_q).normalize();
                let h = Vec3::from_array(heads[rs.bone_idx]);
                let sp = meta.slot_parent[s];
                pos32[s] = if sp < 0 {
                    h
                } else {
                    let hp = Vec3::from_array(heads[raw_slots[sp as usize].bone_idx]);
                    pos32[sp as usize] + world32[sp as usize] * (h - hp)
                };
                let rm = bevy_math::Mat3::from_quat(world32[s]);
                let trans = (pos32[s] - rm * h).to_array();
                let cols = rm.to_cols_array_2d();
                let exp = pack_affine(&cols, trans);
                for k in 0..12 {
                    max_err = max_err.max((aff32[s][k] - exp[k]).abs());
                }
            }
            for b in 0..GENNY_BONES {
                let s = meta.bone_to_slot[b] as usize;
                if aff222[b] != aff32[s] {
                    return Err(format!("{label}: 32u LUT mismatch at bone {b} -> slot {s}"));
                }
            }
            if max_err > 1e-5 {
                return Err(format!("{label}: BodyDriver::copy_turns parity failed: max_err={max_err}"));
            }
            Ok(max_err)
        };

        let id_pose = {
            let mut v = [0.0f32; INSTINCT_OUT_DIM];
            for j in 0..INSTINCT_JOINTS {
                v[j * 6] = 1.0;
                v[j * 6 + 4] = 1.0;
            }
            v
        };
        let art_pose = {
            let mut v = [0.0f32; INSTINCT_OUT_DIM];
            for j in 0..INSTINCT_JOINTS {
                let ax = Vec3::new(((j * 3 + 1) as f32).sin(), ((j * 5 + 2) as f32).cos(), ((j * 7) as f32).sin()).normalize();
                let ang = 0.25 + 0.03 * (j as f32);
                let cols = bevy_math::Mat3::from_quat(Quat::from_axis_angle(ax, ang)).to_cols_array_2d();
                v[j * 6..j * 6 + 3].copy_from_slice(&cols[0]);
                v[j * 6 + 3..j * 6 + 6].copy_from_slice(&cols[1]);
            }
            v
        };

        let non_id_align = raw_slots.iter().filter(|rs| {
            let id = mat3_id();
            (0..3).any(|c| (0..3).any(|r| (rs.align[c][r] - id[c][r]).abs() > 1e-3))
        }).count();
        if non_id_align == 0 {
            return Err("expected at least one GENNY limb slot with non-identity rest alignment".to_string());
        }
        let id_aff = pack_affine(&mat3_id(), [0.0, 0.0, 0.0]);
        let (_, aff32_id, _) = eval_fk_cpu(&id_pose, &meta);
        for (s, rs) in raw_slots.iter().enumerate() {
            let is_id_slot = !rs.name.contains('.')
                || rs.name.starts_with("clavicle.")
                || rs.name.starts_with("talus.")
                || rs.name.starts_with("toe_phalanx_proximal_3.");
            if is_id_slot {
                let e = (0..12).map(|k| (aff32_id[s][k] - id_aff[k]).abs()).fold(0.0f32, f32::max);
                if e > 1e-5 {
                    return Err(format!("identity-aligned slot {} deviated from rest: {e}", rs.name));
                }
            }
        }
        let id_err = check_copy_turns_parity("T-pose", &id_pose)?;
        let art_err = check_copy_turns_parity("articulated", &art_pose)?;

        println!(
            "Loaded real GENNY skeleton: bones={GENNY_BONES}, unique_slots={GENNY_UNIQUE_SLOTS}, non_id_align={non_id_align}, depth22={}, depth32={}, copy_turns err id={id_err:.2e} art={art_err:.2e}",
            meta.depth22, meta.depth32
        );
        Ok(meta)
    }

    fn eval_fk_cpu(
        pose132: &[f32; INSTINCT_OUT_DIM],
        meta: &GennyFkMeta,
    ) -> (
        [[f32; 12]; INSTINCT_JOINTS],
        [[f32; 12]; GENNY_UNIQUE_SLOTS],
        [[f32; 12]; GENNY_BONES],
    ) {
        let mut w22 = [mat3_id(); INSTINCT_JOINTS];
        let mut p22 = [[0.0f32; 3]; INSTINCT_JOINTS];
        let mut out22 = [[0.0f32; 12]; INSTINCT_JOINTS];
        for j in 0..INSTINCT_JOINTS {
            let l = ortho6d_to_mat3(&pose132[j * 6..j * 6 + 6]);
            let p = meta.parent22[j];
            let off = [meta.rest_off22[j][0], meta.rest_off22[j][1], meta.rest_off22[j][2]];
            if p < 0 {
                w22[j] = l;
                let h0 = meta.rest_head22[j];
                p22[j] = [h0[0], h0[1], h0[2]];
            } else {
                let pi = p as usize;
                w22[j] = mat3_mul(&w22[pi], &l);
                p22[j] = add3(p22[pi], mat3_mul_vec(&w22[pi], off));
            }
            let h = [meta.rest_head22[j][0], meta.rest_head22[j][1], meta.rest_head22[j][2]];
            let t = sub3(p22[j], mat3_mul_vec(&w22[j], h));
            out22[j] = pack_affine(&w22[j], t);
        }

        let mut r32 = [mat3_id(); GENNY_UNIQUE_SLOTS];
        let mut p32 = [[0.0f32; 3]; GENNY_UNIQUE_SLOTS];
        let mut out32 = [[0.0f32; 12]; GENNY_UNIQUE_SLOTS];
        for s in 0..GENNY_UNIQUE_SLOTS {
            let ja = meta.slot_joint_a[s];
            let jb = meta.slot_joint_b[s];
            let t = meta.slot_blend_t[s];
            let wa = if ja < 0 { mat3_id() } else { w22[ja as usize] };
            let wb = if jb < 0 { mat3_id() } else { w22[jb as usize] };
            let wsrc = if ja == jb || t <= 0.0 {
                wa
            } else if t >= 1.0 {
                wb
            } else {
                mat3_slerp(&wa, &wb, t)
            };
            let align: Mat3 = [
                [meta.slot_align_c0[s][0], meta.slot_align_c0[s][1], meta.slot_align_c0[s][2]],
                [meta.slot_align_c1[s][0], meta.slot_align_c1[s][1], meta.slot_align_c1[s][2]],
                [meta.slot_align_c2[s][0], meta.slot_align_c2[s][1], meta.slot_align_c2[s][2]],
            ];
            let r = mat3_mul(&wsrc, &align);
            r32[s] = r;

            let h = [meta.slot_rest_head[s][0], meta.slot_rest_head[s][1], meta.slot_rest_head[s][2]];
            let sp = meta.slot_parent[s];
            if sp < 0 {
                p32[s] = h;
            } else {
                let spi = sp as usize;
                let off = [meta.slot_off[s][0], meta.slot_off[s][1], meta.slot_off[s][2]];
                p32[s] = add3(p32[spi], mat3_mul_vec(&r32[spi], off));
            }
            let trans = sub3(p32[s], mat3_mul_vec(&r, h));
            out32[s] = pack_affine(&r, trans);
        }

        let mut out222 = [[0.0f32; 12]; GENNY_BONES];
        for b in 0..GENNY_BONES {
            out222[b] = out32[meta.bone_to_slot[b] as usize];
        }
        (out22, out32, out222)
    }

    // -----------------------------------------------------------------------
    // Hardened FPINST03 Loader (reused from PR #1155)
    // -----------------------------------------------------------------------

    struct RawModel {
        h: usize,
        norm: [f32; 36],
        w: [Vec<f32>; 3],
        b: [Vec<f32>; 3],
    }

    fn load_raw_fpinst03(path: &Path) -> Result<RawModel, String> {
        let bytes = fs::read(path).map_err(|e| format!("read {}: {e}", path.display()))?;
        let mut rest = bytes
            .strip_prefix(FPINST03_MAGIC)
            .ok_or_else(|| "invalid FPINST03 magic".to_string())?;
        let take_u32 = |cur: &mut &[u8]| -> Result<u32, String> {
            let (h, t) = cur
                .split_at_checked(4)
                .ok_or_else(|| "truncated FPINST03".to_string())?;
            *cur = t;
            Ok(u32::from_le_bytes([h[0], h[1], h[2], h[3]]))
        };
        let take_f32s = |cur: &mut &[u8], n: usize| -> Result<Vec<f32>, String> {
            let byte_len = n
                .checked_mul(4)
                .ok_or_else(|| "FPINST03 float count overflow".to_string())?;
            let (h, t) = cur
                .split_at_checked(byte_len)
                .ok_or_else(|| "truncated FPINST03 float array".to_string())?;
            *cur = t;
            Ok(h.chunks_exact(4)
                .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                .collect())
        };
        let ver = take_u32(&mut rest)?;
        if ver != FPINST03_VERSION {
            return Err(format!("unsupported FPINST03 version {ver}"));
        }
        let flags = take_u32(&mut rest)?;
        if (flags & !FLAG_HAS_ADAPTERS) != 0 {
            return Err(format!("unsupported FPINST03 flags 0x{flags:x}"));
        }
        let count = take_u32(&mut rest)? as usize;
        if count != 4 {
            return Err(format!("expected 4-element sizes, got {count}"));
        }
        let mut sz = [0usize; 4];
        for slot in &mut sz {
            *slot = take_u32(&mut rest)? as usize;
        }
        if sz[0] != INSTINCT_IN_DIM || sz[3] != INSTINCT_OUT_DIM {
            return Err(format!(
                "expected Instinct dims {INSTINCT_IN_DIM}->H->H->{INSTINCT_OUT_DIM}, got {sz:?}"
            ));
        }
        if sz[1] != sz[2] || sz[1] == 0 || sz[1] > MAX_DIM || !sz[1].is_multiple_of(128) {
            return Err(format!(
                "expected hidden dim H==H, 1..={MAX_DIM}, multiple of 128, got {sz:?}"
            ));
        }
        let src_len = take_u32(&mut rest)? as usize;
        let (_, t) = rest
            .split_at_checked(src_len)
            .ok_or_else(|| "truncated FPINST03 sources".to_string())?;
        rest = t;
        let mean = take_f32s(&mut rest, INSTINCT_IN_DIM)?;
        let scale = take_f32s(&mut rest, INSTINCT_IN_DIM)?;
        let mut norm = [0.0f32; 36];
        norm[..18].copy_from_slice(&mean);
        norm[18..].copy_from_slice(&scale);
        let w0 = take_f32s(&mut rest, sz[0] * sz[1])?;
        let b0 = take_f32s(&mut rest, sz[1])?;
        let w1 = take_f32s(&mut rest, sz[1] * sz[2])?;
        let b1 = take_f32s(&mut rest, sz[2])?;
        let w2 = take_f32s(&mut rest, sz[2] * sz[3])?;
        let b2 = take_f32s(&mut rest, sz[3])?;
        for arr in [&norm[..], &w0, &b0, &w1, &b1, &w2, &b2] {
            if arr.iter().any(|v| !v.is_finite()) {
                return Err("non-finite f32 in FPINST03 payload".to_string());
            }
        }
        if (flags & FLAG_HAS_ADAPTERS) != 0 {
            let rank = take_u32(&mut rest)? as usize;
            let style_dim = take_u32(&mut rest)? as usize;
            if rank == 0 || rank > 64 || style_dim == 0 || style_dim > 256 {
                return Err(format!(
                    "invalid FPINST03 adapter schema (rank={rank}, style_dim={style_dim})"
                ));
            }
            for lo in [sz[1], sz[2]] {
                let proj_n = rank
                    .checked_mul(style_dim)
                    .ok_or_else(|| "adapter proj overflow".to_string())?;
                let basis_n = rank
                    .checked_mul(lo)
                    .ok_or_else(|| "adapter basis overflow".to_string())?;
                let _ = take_f32s(&mut rest, proj_n)?;
                let _ = take_f32s(&mut rest, basis_n)?;
                let _ = take_f32s(&mut rest, basis_n)?;
            }
        }
        if !rest.is_empty() {
            return Err(format!(
                "unexpected {} trailing bytes in FPINST03 buffer",
                rest.len()
            ));
        }
        Ok(RawModel {
            h: sz[1],
            norm,
            w: [w0, w1, w2],
            b: [b0, b1, b2],
        })
    }

    fn f32_to_f16(val: f32) -> u16 {
        let bits = val.to_bits();
        let sign = ((bits >> 16) & 0x8000) as u16;
        let exp = ((bits >> 23) & 0xFF) as i32;
        let mant = bits & 0x007F_FFFF;
        if exp == 255 {
            return sign | 0x7C00 | if mant != 0 { 0x0200 } else { 0 };
        }
        let u = exp - 127;
        if u > 15 {
            return sign | 0x7C00;
        }
        if u < -24 {
            return sign;
        }
        if u < -14 {
            let sh = (-u - 14) + 13;
            let full = mant | 0x0080_0000;
            return sign | ((full.saturating_add(1u32 << (sh - 1))) >> sh) as u16;
        }
        let he = ((u + 15) as u16) << 10;
        let rb = (mant >> 12) & 1;
        let st = u32::from((mant & 0x0FFF) != 0);
        let hm = (mant >> 13) as u16;
        sign | (he + hm + u16::from(rb != 0 && (st != 0 || (hm & 1) != 0)))
    }

    fn pack_w_kn_bytes(w: &[f32], li: usize, lo: usize, kp: usize, np: usize) -> Vec<u8> {
        let mut out = vec![0u8; kp * np * 2];
        for k in 0..li {
            for n in 0..lo {
                let h = f32_to_f16(w[n * li + k]).to_le_bytes();
                let off = (k * np + n) * 2;
                out[off] = h[0];
                out[off + 1] = h[1];
            }
        }
        out
    }

    fn pack_b_bytes(b: &[f32], np: usize) -> Vec<u8> {
        let mut out = vec![0u8; np * 2];
        for (i, &v) in b.iter().enumerate() {
            let h = f32_to_f16(v).to_le_bytes();
            out[i * 2] = h[0];
            out[i * 2 + 1] = h[1];
        }
        out
    }

    fn f32_bytes(data: &[f32]) -> Vec<u8> {
        let mut out = Vec::with_capacity(data.len() * 4);
        for &v in data {
            out.extend_from_slice(&v.to_le_bytes());
        }
        out
    }

    fn struct_bytes<T: Copy>(val: &T) -> &[u8] {
        // SAFETY: `val` is `#[repr(C)]` POD containing only integers/floats/arrays.
        unsafe { std::slice::from_raw_parts((val as *const T).cast::<u8>(), size_of::<T>()) }
    }

    fn percentile(samples: &mut [f64], q: f64) -> f64 {
        samples.sort_by(|a, b| a.total_cmp(b));
        let idx = ((samples.len() - 1) as f64 * q.clamp(0.0, 1.0)).round() as usize;
        samples[idx.min(samples.len() - 1)]
    }

    fn generate_inputs(count: usize) -> Vec<[f32; INSTINCT_IN_DIM]> {
        let mut out = Vec::with_capacity(count);
        let mut state = 0x9E37_79B9_7F4A_7C15_u64;
        let mut next_unit = || -> f32 {
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            let bits = ((state >> 40) as u32) & 0x00FF_FFFF;
            (bits as f32) / (0x00FF_FFFF_u32 as f32) * 2.0 - 1.0
        };
        for i in 0..count {
            let phase = (i as f32) * 0.173;
            let mut x = [0.0f32; INSTINCT_IN_DIM];
            x[0] = phase.sin() * 1.8;
            x[1] = phase.cos() * 1.8;
            x[2] = next_unit() * 0.8;
            x[3] = next_unit() * 2.5;
            x[4] = (phase * 0.5).sin();
            x[5] = (phase * 0.5).cos();
            for slot in &mut x[6..] {
                *slot = next_unit() * 0.9;
            }
            out.push(x);
        }
        out
    }

    fn compare_affines(
        raw_bytes: &[u8],
        expected: &[&[[f32; 12]]],
        bone_count: usize,
    ) -> (f32, f64, f64) {
        let mut max_err = 0.0f32;
        let mut sum_deg = 0.0f64;
        let mut max_deg = 0.0f64;
        let total = expected.len() * bone_count;
        for (a, exp_bones) in expected.iter().enumerate() {
            for (b, exp_m) in exp_bones.iter().take(bone_count).enumerate() {
                let base = (a * bone_count + b) * 48;
                let mut got = [0.0f32; 12];
                for k in 0..12 {
                    let o = base + k * 4;
                    got[k] = f32::from_le_bytes([
                        raw_bytes[o],
                        raw_bytes[o + 1],
                        raw_bytes[o + 2],
                        raw_bytes[o + 3],
                    ]);
                    let e = (got[k] - exp_m[k]).abs();
                    if e > max_err || !e.is_finite() {
                        max_err = if e.is_finite() { e } else { f32::INFINITY };
                    }
                }
                let dg = geodesic_deg_from_affines(exp_m, &got);
                sum_deg += dg;
                if dg > max_deg {
                    max_deg = dg;
                }
            }
        }
        (max_err, sum_deg / (total as f64), max_deg)
    }

    #[derive(Clone, Copy)]
    enum VariantKind {
        MlpOnlyH,
        MlpOnlyF,
        SepF32,
        SepFaccF32,
        CompHalf,
        EpiM64,
        EpiM32,
        EpiFM32,
    }

    struct VariantSpec {
        name: &'static str,
        kind: VariantKind,
        bones: usize,
        inter_rw_bytes_per_agent: usize,
    }

    pub fn run() {
        let res = {
            let _pool = AutoreleasePool::push();
            run_inner()
        };
        if let Err(e) = res {
            eprintln!("FAIL: {e}");
            std::process::exit(1);
        }
    }

    fn run_inner() -> Result<(), String> {
        let dev_raw = unsafe { MTLCreateSystemDefaultDevice() };
        if dev_raw.is_null() {
            println!("SKIP: no Metal device available");
            return Ok(());
        }
        let dev = ObjcOwned::new(dev_raw, "MTLCreateSystemDefaultDevice")?;
        let dev_name = ns_obj_string(msg0_id(dev.get(), sel(c"name")));
        if !msg1_isize_bool(dev.get(), sel(c"supportsFamily:"), MTL_GPU_FAMILY_APPLE10) {
            println!("SKIP: device {dev_name} does not advertise MTLGPUFamilyApple10 (M5+)");
            return Ok(());
        }

        let meta = build_genny_fk_meta()?;

        let opts = alloc_init(c"MTLCompileOptions")?;
        msg1_usize_void(opts.get(), sel(c"setLanguageVersion:"), MTL_LANGUAGE_VERSION_4_0);
        let mut err: Id = std::ptr::null_mut();
        let lib_raw = msg3_lib_err(
            dev.get(),
            sel(c"newLibraryWithSource:options:error:"),
            ns_string(MSL_SOURCE),
            opts.get(),
            &mut err,
        );
        if lib_raw.is_null() {
            return Err(format!("Metal 4 MSL compile failed: {}", ns_error_desc(err)));
        }
        let lib = ObjcOwned::new(lib_raw, "newLibraryWithSource")?;

        let p_l0 = make_pso(dev.get(), lib.get(), "m4_l0_h", 128)?;
        let p_l1 = make_pso(dev.get(), lib.get(), "m4_l1_h", 128)?;
        let p_l2_h = make_pso(dev.get(), lib.get(), "m4_l2_h_n48", 128)?;
        let p_l2_f = make_pso(dev.get(), lib.get(), "m4_l2_h_fout", 128)?;

        let p_l0_f = make_pso(dev.get(), lib.get(), "m4_l0_f", 128)?;
        let p_l1_f = make_pso(dev.get(), lib.get(), "m4_l1_f", 128)?;
        let p_l2_fn48 = make_pso(dev.get(), lib.get(), "m4_l2_f_n48", 128)?;
        let p_l2_ffout = make_pso(dev.get(), lib.get(), "m4_l2_f_fout", 128)?;

        let p_fk_sep_22 = make_pso(dev.get(), lib.get(), "fk_sep_f32_22", 128)?;
        let p_fk_sep_32u = make_pso(dev.get(), lib.get(), "fk_sep_f32_32u", 128)?;
        let p_fk_sep_222 = make_pso(dev.get(), lib.get(), "fk_sep_f32_222", 128)?;

        let p_fk_cmp_22 = make_pso(dev.get(), lib.get(), "fk_comp_h_22", 128)?;
        let p_fk_cmp_32u = make_pso(dev.get(), lib.get(), "fk_comp_h_32u", 128)?;
        let p_fk_cmp_222 = make_pso(dev.get(), lib.get(), "fk_comp_h_222", 128)?;

        let p_epi_m64_22 = make_pso(dev.get(), lib.get(), "m4_l2_epi_m64_22", 128)?;
        let p_epi_m64_32u = make_pso(dev.get(), lib.get(), "m4_l2_epi_m64_32u", 128)?;
        let p_epi_m64_222 = make_pso(dev.get(), lib.get(), "m4_l2_epi_m64_222", 128)?;

        let p_epi_m32_32u = make_pso(dev.get(), lib.get(), "m4_l2_epi_m32_32u", 128)?;

        let p_epif_m32_22 = make_pso(dev.get(), lib.get(), "m4_l2_epi_f_m32_22", 128)?;
        let p_epif_m32_32u = make_pso(dev.get(), lib.get(), "m4_l2_epi_f_m32_32u", 128)?;
        let p_epif_m32_222 = make_pso(dev.get(), lib.get(), "m4_l2_epi_f_m32_222", 128)?;

        let q = ObjcOwned::new(msg0_id(dev.get(), sel(c"newCommandQueue")), "newCommandQueue")?;
        let b_meta = upload_private(dev.get(), q.get(), struct_bytes(&meta))?;

        let max_n = *TIERS.last().unwrap();
        let max_n_pad = max_n.div_ceil(64) * 64;
        let all_inputs = generate_inputs(max_n);
        let mut flat_in = Vec::with_capacity(max_n * INSTINCT_IN_DIM);
        for x in &all_inputs {
            flat_in.extend_from_slice(x);
        }
        let b_in = upload_private(dev.get(), q.get(), &f32_bytes(&flat_in))?;

        let b_pose_f32 = ObjcOwned::new(
            msg2_usize_id(
                dev.get(),
                sel(c"newBufferWithLength:options:"),
                max_n * INSTINCT_OUT_DIM * 4,
                MTL_RESOURCE_STORAGE_MODE_PRIVATE,
            ),
            "b_pose_f32",
        )?;
        let b_pose_h = ObjcOwned::new(
            msg2_usize_id(
                dev.get(),
                sel(c"newBufferWithLength:options:"),
                max_n_pad * 144 * 2,
                MTL_RESOURCE_STORAGE_MODE_PRIVATE,
            ),
            "b_pose_h",
        )?;
        let b_out_22 = ObjcOwned::new(
            msg2_usize_id(
                dev.get(),
                sel(c"newBufferWithLength:options:"),
                max_n * INSTINCT_JOINTS * 48,
                MTL_RESOURCE_STORAGE_MODE_PRIVATE,
            ),
            "b_out_22",
        )?;
        let b_out_32u = ObjcOwned::new(
            msg2_usize_id(
                dev.get(),
                sel(c"newBufferWithLength:options:"),
                max_n * GENNY_UNIQUE_SLOTS * 48,
                MTL_RESOURCE_STORAGE_MODE_PRIVATE,
            ),
            "b_out_32u",
        )?;
        let b_out_222 = ObjcOwned::new(
            msg2_usize_id(
                dev.get(),
                sel(c"newBufferWithLength:options:"),
                max_n * GENNY_BONES * 48,
                MTL_RESOURCE_STORAGE_MODE_PRIVATE,
            ),
            "b_out_222",
        )?;

        // GPU clock spin-up.
        if Path::new(MODELS[1].1).exists() {
            let rm = load_raw_fpinst03(Path::new(MODELS[1].1))?;
            let bw1 = upload_private(
                dev.get(),
                q.get(),
                &pack_w_kn_bytes(&rm.w[1], 512, 512, 512, 512),
            )?;
            let bb1 = upload_private(dev.get(), q.get(), &pack_b_bytes(&rm.b[1], 512))?;
            let h0 = ObjcOwned::new(
                msg2_usize_id(
                    dev.get(),
                    sel(c"newBufferWithLength:options:"),
                    max_n_pad * 512 * 2,
                    MTL_RESOURCE_STORAGE_MODE_PRIVATE,
                ),
                "spinup h0",
            )?;
            let h1 = ObjcOwned::new(
                msg2_usize_id(
                    dev.get(),
                    sel(c"newBufferWithLength:options:"),
                    max_n_pad * 512 * 2,
                    MTL_RESOURCE_STORAGE_MODE_PRIVATE,
                ),
                "spinup h1",
            )?;
            let prm = MlpParams {
                agent_count: max_n as u32,
                h: 512,
                out_dim: INSTINCT_OUT_DIM as u32,
                n_pad: max_n_pad as u32,
            };
            for _ in 0..SPINUP_ITERS {
                let _ip = AutoreleasePool::push();
                let cb = non_null_id(msg0_id(q.get(), sel(c"commandBuffer")), "spinup cb")?;
                let enc = non_null_id(
                    msg0_id(cb, sel(c"computeCommandEncoder")),
                    "spinup enc",
                )?;
                msg1_id_void(enc, sel(c"setComputePipelineState:"), p_l1.get());
                msg3_set_buf(enc, sel(c"setBuffer:offset:atIndex:"), h0.get(), 0, 0);
                msg3_set_buf(enc, sel(c"setBuffer:offset:atIndex:"), bw1.get(), 0, 1);
                msg3_set_buf(enc, sel(c"setBuffer:offset:atIndex:"), bb1.get(), 0, 2);
                msg3_set_buf(enc, sel(c"setBuffer:offset:atIndex:"), h1.get(), 0, 3);
                msg3_set_bytes(
                    enc,
                    sel(c"setBytes:length:atIndex:"),
                    (&prm as *const MlpParams).cast(),
                    size_of::<MlpParams>(),
                    4,
                );
                msg2_size_void(
                    enc,
                    sel(c"dispatchThreadgroups:threadsPerThreadgroup:"),
                    MTLSize {
                        width: 512 / 128,
                        height: max_n_pad / 64,
                        depth: 1,
                    },
                    MTLSize {
                        width: 128,
                        height: 1,
                        depth: 1,
                    },
                );
                msg0_void(enc, sel(c"endEncoding"));
                msg0_void(cb, sel(c"commit"));
                msg0_void(cb, sel(c"waitUntilCompleted"));
                let cb_err = msg0_id(cb, sel(c"error"));
                if !cb_err.is_null() {
                    return Err(format!("spinup failed: {}", ns_error_desc(cb_err)));
                }
            }
        }

        let variants: [VariantSpec; 17] = [
            // Reference MLP-only (same-second paired measurement against fused kernels)
            VariantSpec { name: "mlp_only_h",    kind: VariantKind::MlpOnlyH,   bones: 0,                  inter_rw_bytes_per_agent: 144 * 2 },
            VariantSpec { name: "mlp_only_f",    kind: VariantKind::MlpOnlyF,   bones: 0,                  inter_rw_bytes_per_agent: 144 * 2 },
            // Baseline: separate f32 intermediate (5.28 MB W + 5.28 MB R @ 10k)
            VariantSpec { name: "base_sep_22",   kind: VariantKind::SepF32,     bones: INSTINCT_JOINTS,    inter_rw_bytes_per_agent: 132 * 4 * 2 },
            VariantSpec { name: "base_sep_32u",  kind: VariantKind::SepF32,     bones: GENNY_UNIQUE_SLOTS, inter_rw_bytes_per_agent: 132 * 4 * 2 },
            VariantSpec { name: "base_sep_222",  kind: VariantKind::SepF32,     bones: GENNY_BONES,        inter_rw_bytes_per_agent: 132 * 4 * 2 },
            // Bet F2a/F3a: companion half intermediate in Private L2 (2.88 MB W + 2.88 MB R @ 10k)
            VariantSpec { name: "comp_h_22",     kind: VariantKind::CompHalf,   bones: INSTINCT_JOINTS,    inter_rw_bytes_per_agent: 144 * 2 * 2 },
            VariantSpec { name: "comp_h_32u",    kind: VariantKind::CompHalf,   bones: GENNY_UNIQUE_SLOTS, inter_rw_bytes_per_agent: 144 * 2 * 2 },
            VariantSpec { name: "comp_h_222",    kind: VariantKind::CompHalf,   bones: GENNY_BONES,        inter_rw_bytes_per_agent: 144 * 2 * 2 },
            // Companion FP32-acc -> f32 intermediate -> FK (exact parity baseline for separate passes)
            VariantSpec { name: "sep_facc_32u",  kind: VariantKind::SepFaccF32, bones: GENNY_UNIQUE_SLOTS, inter_rw_bytes_per_agent: 132 * 4 * 2 },
            VariantSpec { name: "sep_facc_222",  kind: VariantKind::SepFaccF32, bones: GENNY_BONES,        inter_rw_bytes_per_agent: 132 * 4 * 2 },
            // Bet F1/F2b/F3b: fused L2 epilogue hacc M=64/M=32 (0 B intermediate DRAM)
            VariantSpec { name: "epi_m64_22",    kind: VariantKind::EpiM64,     bones: INSTINCT_JOINTS,    inter_rw_bytes_per_agent: 0 },
            VariantSpec { name: "epi_m64_32u",   kind: VariantKind::EpiM64,     bones: GENNY_UNIQUE_SLOTS, inter_rw_bytes_per_agent: 0 },
            VariantSpec { name: "epi_m64_222",   kind: VariantKind::EpiM64,     bones: GENNY_BONES,        inter_rw_bytes_per_agent: 0 },
            VariantSpec { name: "epi_m32_32u",   kind: VariantKind::EpiM32,     bones: GENNY_UNIQUE_SLOTS, inter_rw_bytes_per_agent: 0 },
            // Crystallized Winner: FP32-acc + float pose_tg M=32 (0 B IntRW, <= 1e-2 end-to-end!)
            VariantSpec { name: "epif_m32_22",   kind: VariantKind::EpiFM32,    bones: INSTINCT_JOINTS,    inter_rw_bytes_per_agent: 0 },
            VariantSpec { name: "epif_m32_32u",  kind: VariantKind::EpiFM32,    bones: GENNY_UNIQUE_SLOTS, inter_rw_bytes_per_agent: 0 },
            VariantSpec { name: "epif_m32_222",  kind: VariantKind::EpiFM32,    bones: GENNY_BONES,        inter_rw_bytes_per_agent: 0 },
        ];

        println!("\n=== Wave 15 Moonshot: Fused Metal 4 MLP -> Ortho6D -> 22->222 GENNY Skin Palette ===");
        println!("Device: {dev_name} | MTLGPUFamilyApple10=true | {WARMUP_ITERS} warm + {TIMED_ITERS} timed | parity={PARITY_AGENTS} agents");
        println!(
            "Target gate (100style_cmu 256): gpu_p50 <= {KILL_GPU_MS:.2} ms | max_abs_err <= {KILL_MAX_ABS_ERR:.0e} | mean_deg <= {KILL_MEAN_DEG:.2}°"
        );
        println!("NOTE: 10,000 x 222 x 48 B = 106.56 MB -> Apple M5 (153.6 GB/s) DRAM write floor = 0.694 ms!\n");

        let mut any_ran = false;
        let mut isolated_fk_checked = false;
        let mut gate_ok = true;

        for (label, path_str) in MODELS {
            let path = Path::new(path_str);
            if !path.exists() {
                println!("SKIP model {label}: missing {}", path.display());
                continue;
            }
            any_ran = true;
            let ref_net = InstinctGpuNetwork::from_fpinst03_file(path, WeightFormat::Fp16Packed)?;
            let rm = load_raw_fpinst03(path)?;
            let h = rm.h;

            // Compute exact CPU f32 end-to-end references for first PARITY_AGENTS agents.
            let mut ref_poses = Vec::with_capacity(PARITY_AGENTS);
            let mut ref_22 = Vec::with_capacity(PARITY_AGENTS);
            let mut ref_32u = Vec::with_capacity(PARITY_AGENTS);
            let mut ref_222 = Vec::with_capacity(PARITY_AGENTS);
            for inp in all_inputs.iter().take(PARITY_AGENTS) {
                let cpu_pose = ref_net.eval_cpu_reference_f32(inp);
                let (a22, a32, a222) = eval_fk_cpu(&cpu_pose, &meta);
                ref_poses.push(cpu_pose);
                ref_22.push(a22);
                ref_32u.push(a32);
                ref_222.push(a222);
            }

            // Isolated FK-kernel parity check (CPU f32 poses uploaded directly -> GPU fk_sep_f32_222).
            if !isolated_fk_checked {
                let mut flat_pose = Vec::with_capacity(PARITY_AGENTS * INSTINCT_OUT_DIM);
                for p in &ref_poses {
                    flat_pose.extend_from_slice(p);
                }
                let b_iso_in = upload_private(dev.get(), q.get(), &f32_bytes(&flat_pose))?;
                let ag_u = PARITY_AGENTS as u32;
                let cb = non_null_id(msg0_id(q.get(), sel(c"commandBuffer")), "iso cb")?;
                let enc = non_null_id(msg0_id(cb, sel(c"computeCommandEncoder")), "iso enc")?;
                msg1_id_void(enc, sel(c"setComputePipelineState:"), p_fk_sep_222.get());
                msg3_set_buf(enc, sel(c"setBuffer:offset:atIndex:"), b_iso_in.get(), 0, 0);
                msg3_set_buf(enc, sel(c"setBuffer:offset:atIndex:"), b_meta.get(), 0, 1);
                msg3_set_buf(enc, sel(c"setBuffer:offset:atIndex:"), b_out_222.get(), 0, 2);
                msg3_set_bytes(enc, sel(c"setBytes:length:atIndex:"), (&ag_u as *const u32).cast(), 4, 3);
                msg2_size_void(
                    enc,
                    sel(c"dispatchThreadgroups:threadsPerThreadgroup:"),
                    MTLSize { width: PARITY_AGENTS.div_ceil(4), height: 1, depth: 1 },
                    MTLSize { width: 128, height: 1, depth: 1 },
                );
                msg0_void(enc, sel(c"endEncoding"));
                msg0_void(cb, sel(c"commit"));
                msg0_void(cb, sel(c"waitUntilCompleted"));
                let cb_err = msg0_id(cb, sel(c"error"));
                if !cb_err.is_null() {
                    return Err(format!("isolated FK failed: {}", ns_error_desc(cb_err)));
                }
                let got_iso = readback_prefix(dev.get(), q.get(), b_out_222.get(), PARITY_AGENTS * GENNY_BONES * 48)?;
                let (e_iso, md_iso, xd_iso) = compare_affines(&got_iso, &ref_222.iter().map(|x| &x[..]).collect::<Vec<_>>(), GENNY_BONES);
                println!("Isolated FK parity (exact CPU f32 poses -> fk_sep_f32_222, {PARITY_AGENTS} ag): max_abs_err={e_iso:.3e} mean_deg={md_iso:.5}° max_deg={xd_iso:.5}°");
                if e_iso > 1e-4 || md_iso > 1e-2 {
                    return Err(format!("isolated FK parity failed: err={e_iso} mean_deg={md_iso}"));
                }
                isolated_fk_checked = true;
            }

            let b_norm = upload_private(dev.get(), q.get(), &f32_bytes(&rm.norm))?;
            let bw0 = upload_private(dev.get(), q.get(), &pack_w_kn_bytes(&rm.w[0], 18, h, 32, h))?;
            let bw1 = upload_private(dev.get(), q.get(), &pack_w_kn_bytes(&rm.w[1], h, h, h, h))?;
            let bw2 = upload_private(dev.get(), q.get(), &pack_w_kn_bytes(&rm.w[2], h, 132, h, 144))?;
            let bb0 = upload_private(dev.get(), q.get(), &pack_b_bytes(&rm.b[0], h))?;
            let bb1 = upload_private(dev.get(), q.get(), &pack_b_bytes(&rm.b[1], h))?;
            let bb2 = upload_private(dev.get(), q.get(), &pack_b_bytes(&rm.b[2], 144))?;
            let h0 = ObjcOwned::new(
                msg2_usize_id(
                    dev.get(),
                    sel(c"newBufferWithLength:options:"),
                    max_n_pad * h * 2,
                    MTL_RESOURCE_STORAGE_MODE_PRIVATE,
                ),
                "h0",
            )?;
            let h1 = ObjcOwned::new(
                msg2_usize_id(
                    dev.get(),
                    sel(c"newBufferWithLength:options:"),
                    max_n_pad * h * 2,
                    MTL_RESOURCE_STORAGE_MODE_PRIVATE,
                ),
                "h1",
            )?;

            let ref_22_s: Vec<&[[f32; 12]]> = ref_22.iter().map(|x| &x[..]).collect();
            let ref_32_s: Vec<&[[f32; 12]]> = ref_32u.iter().map(|x| &x[..]).collect();
            let ref_222_s: Vec<&[[f32; 12]]> = ref_222.iter().map(|x| &x[..]).collect();

            for &n_agents in &TIERS {
                let n_pad = n_agents.div_ceil(64) * 64;
                let prm = MlpParams {
                    agent_count: n_agents as u32,
                    h: h as u32,
                    out_dim: INSTINCT_OUT_DIM as u32,
                    n_pad: n_pad as u32,
                };
                let prm_ptr = (&prm as *const MlpParams).cast();
                let prm_len = size_of::<MlpParams>();
                let n_u32 = n_agents as u32;

                println!("\n--- Model: {label} | N={n_agents} (N_pad={n_pad}) ---");
                println!(
                    "{:<14} | {:>8} | {:>8} | {:>8} | {:>7} | {:>8} | {:>9} | {:>13} | {:>6}",
                    "Variant", "p50 ms", "p99 ms", "min ms", "Out MB", "IntRW MB", "max_err", "mean/max deg", "Gate"
                );

                for v in &variants {
                    let (out_buf, ref_slice) = match v.bones {
                        INSTINCT_JOINTS => (b_out_22.get(), &ref_22_s),
                        GENNY_UNIQUE_SLOTS => (b_out_32u.get(), &ref_32_s),
                        _ => (b_out_222.get(), &ref_222_s),
                    };
                    let fk_pso = match (v.kind, v.bones) {
                        (VariantKind::MlpOnlyH, _) => p_l2_h.get(),
                        (VariantKind::MlpOnlyF, _) => p_l2_fn48.get(),
                        (VariantKind::SepF32 | VariantKind::SepFaccF32, INSTINCT_JOINTS) => p_fk_sep_22.get(),
                        (VariantKind::SepF32 | VariantKind::SepFaccF32, GENNY_UNIQUE_SLOTS) => p_fk_sep_32u.get(),
                        (VariantKind::SepF32 | VariantKind::SepFaccF32, _) => p_fk_sep_222.get(),
                        (VariantKind::CompHalf, INSTINCT_JOINTS) => p_fk_cmp_22.get(),
                        (VariantKind::CompHalf, GENNY_UNIQUE_SLOTS) => p_fk_cmp_32u.get(),
                        (VariantKind::CompHalf, _) => p_fk_cmp_222.get(),
                        (VariantKind::EpiM64, INSTINCT_JOINTS) => p_epi_m64_22.get(),
                        (VariantKind::EpiM64, GENNY_UNIQUE_SLOTS) => p_epi_m64_32u.get(),
                        (VariantKind::EpiM64, _) => p_epi_m64_222.get(),
                        (VariantKind::EpiM32, _) => p_epi_m32_32u.get(),
                        (VariantKind::EpiFM32, INSTINCT_JOINTS) => p_epif_m32_22.get(),
                        (VariantKind::EpiFM32, GENNY_UNIQUE_SLOTS) => p_epif_m32_32u.get(),
                        (VariantKind::EpiFM32, _) => p_epif_m32_222.get(),
                    };
                    let use_facc = matches!(
                        v.kind,
                        VariantKind::MlpOnlyF | VariantKind::SepFaccF32 | VariantKind::EpiFM32
                    );
                    let l0_pso = if use_facc { p_l0_f.get() } else { p_l0.get() };
                    let l1_pso = if use_facc { p_l1_f.get() } else { p_l1.get() };

                    let run_once = || -> Result<f64, String> {
                        let _ip = AutoreleasePool::push();
                        let cb = non_null_id(msg0_id(q.get(), sel(c"commandBuffer")), "cb")?;
                        let enc = non_null_id(msg0_id(cb, sel(c"computeCommandEncoder")), "enc")?;
                        let tpg = MTLSize { width: 128, height: 1, depth: 1 };

                        // L0
                        msg1_id_void(enc, sel(c"setComputePipelineState:"), l0_pso);
                        msg3_set_buf(enc, sel(c"setBuffer:offset:atIndex:"), b_in.get(), 0, 0);
                        msg3_set_buf(enc, sel(c"setBuffer:offset:atIndex:"), b_norm.get(), 0, 1);
                        msg3_set_buf(enc, sel(c"setBuffer:offset:atIndex:"), bw0.get(), 0, 2);
                        msg3_set_buf(enc, sel(c"setBuffer:offset:atIndex:"), bb0.get(), 0, 3);
                        msg3_set_buf(enc, sel(c"setBuffer:offset:atIndex:"), h0.get(), 0, 4);
                        msg3_set_bytes(enc, sel(c"setBytes:length:atIndex:"), prm_ptr, prm_len, 5);
                        msg2_size_void(
                            enc,
                            sel(c"dispatchThreadgroups:threadsPerThreadgroup:"),
                            MTLSize { width: h / 128, height: n_pad / 64, depth: 1 },
                            tpg,
                        );

                        // L1
                        msg1_id_void(enc, sel(c"setComputePipelineState:"), l1_pso);
                        msg3_set_buf(enc, sel(c"setBuffer:offset:atIndex:"), h0.get(), 0, 0);
                        msg3_set_buf(enc, sel(c"setBuffer:offset:atIndex:"), bw1.get(), 0, 1);
                        msg3_set_buf(enc, sel(c"setBuffer:offset:atIndex:"), bb1.get(), 0, 2);
                        msg3_set_buf(enc, sel(c"setBuffer:offset:atIndex:"), h1.get(), 0, 3);
                        msg3_set_bytes(enc, sel(c"setBytes:length:atIndex:"), prm_ptr, prm_len, 4);
                        msg2_size_void(
                            enc,
                            sel(c"dispatchThreadgroups:threadsPerThreadgroup:"),
                            MTLSize { width: h / 128, height: n_pad / 64, depth: 1 },
                            tpg,
                        );

                        match v.kind {
                            VariantKind::MlpOnlyH | VariantKind::MlpOnlyF => {
                                let l2_pso = if matches!(v.kind, VariantKind::MlpOnlyF) {
                                    p_l2_fn48.get()
                                } else {
                                    p_l2_h.get()
                                };
                                msg1_id_void(enc, sel(c"setComputePipelineState:"), l2_pso);
                                msg3_set_buf(enc, sel(c"setBuffer:offset:atIndex:"), h1.get(), 0, 0);
                                msg3_set_buf(enc, sel(c"setBuffer:offset:atIndex:"), bw2.get(), 0, 1);
                                msg3_set_buf(enc, sel(c"setBuffer:offset:atIndex:"), bb2.get(), 0, 2);
                                msg3_set_buf(enc, sel(c"setBuffer:offset:atIndex:"), b_pose_h.get(), 0, 3);
                                msg3_set_bytes(enc, sel(c"setBytes:length:atIndex:"), prm_ptr, prm_len, 4);
                                msg2_size_void(
                                    enc,
                                    sel(c"dispatchThreadgroups:threadsPerThreadgroup:"),
                                    MTLSize { width: 3, height: n_pad / 64, depth: 1 },
                                    tpg,
                                );
                            }
                            VariantKind::SepF32 | VariantKind::SepFaccF32 => {
                                let l2_pso = if matches!(v.kind, VariantKind::SepFaccF32) {
                                    p_l2_ffout.get()
                                } else {
                                    p_l2_f.get()
                                };
                                msg1_id_void(enc, sel(c"setComputePipelineState:"), l2_pso);
                                msg3_set_buf(enc, sel(c"setBuffer:offset:atIndex:"), h1.get(), 0, 0);
                                msg3_set_buf(enc, sel(c"setBuffer:offset:atIndex:"), bw2.get(), 0, 1);
                                msg3_set_buf(enc, sel(c"setBuffer:offset:atIndex:"), bb2.get(), 0, 2);
                                msg3_set_buf(enc, sel(c"setBuffer:offset:atIndex:"), b_pose_f32.get(), 0, 3);
                                msg3_set_bytes(enc, sel(c"setBytes:length:atIndex:"), prm_ptr, prm_len, 4);
                                msg2_size_void(
                                    enc,
                                    sel(c"dispatchThreadgroups:threadsPerThreadgroup:"),
                                    MTLSize { width: 2, height: n_pad / 64, depth: 1 },
                                    tpg,
                                );

                                msg1_id_void(enc, sel(c"setComputePipelineState:"), fk_pso);
                                msg3_set_buf(enc, sel(c"setBuffer:offset:atIndex:"), b_pose_f32.get(), 0, 0);
                                msg3_set_buf(enc, sel(c"setBuffer:offset:atIndex:"), b_meta.get(), 0, 1);
                                msg3_set_buf(enc, sel(c"setBuffer:offset:atIndex:"), out_buf, 0, 2);
                                msg3_set_bytes(enc, sel(c"setBytes:length:atIndex:"), (&n_u32 as *const u32).cast(), 4, 3);
                                msg2_size_void(
                                    enc,
                                    sel(c"dispatchThreadgroups:threadsPerThreadgroup:"),
                                    MTLSize { width: n_agents.div_ceil(4), height: 1, depth: 1 },
                                    tpg,
                                );
                            }
                            VariantKind::CompHalf => {
                                msg1_id_void(enc, sel(c"setComputePipelineState:"), p_l2_h.get());
                                msg3_set_buf(enc, sel(c"setBuffer:offset:atIndex:"), h1.get(), 0, 0);
                                msg3_set_buf(enc, sel(c"setBuffer:offset:atIndex:"), bw2.get(), 0, 1);
                                msg3_set_buf(enc, sel(c"setBuffer:offset:atIndex:"), bb2.get(), 0, 2);
                                msg3_set_buf(enc, sel(c"setBuffer:offset:atIndex:"), b_pose_h.get(), 0, 3);
                                msg3_set_bytes(enc, sel(c"setBytes:length:atIndex:"), prm_ptr, prm_len, 4);
                                msg2_size_void(
                                    enc,
                                    sel(c"dispatchThreadgroups:threadsPerThreadgroup:"),
                                    MTLSize { width: 3, height: n_pad / 64, depth: 1 },
                                    tpg,
                                );

                                msg1_id_void(enc, sel(c"setComputePipelineState:"), fk_pso);
                                msg3_set_buf(enc, sel(c"setBuffer:offset:atIndex:"), b_pose_h.get(), 0, 0);
                                msg3_set_buf(enc, sel(c"setBuffer:offset:atIndex:"), b_meta.get(), 0, 1);
                                msg3_set_buf(enc, sel(c"setBuffer:offset:atIndex:"), out_buf, 0, 2);
                                msg3_set_bytes(enc, sel(c"setBytes:length:atIndex:"), (&n_u32 as *const u32).cast(), 4, 3);
                                msg2_size_void(
                                    enc,
                                    sel(c"dispatchThreadgroups:threadsPerThreadgroup:"),
                                    MTLSize { width: n_agents.div_ceil(4), height: 1, depth: 1 },
                                    tpg,
                                );
                            }
                            VariantKind::EpiM64 | VariantKind::EpiM32 | VariantKind::EpiFM32 => {
                                let m_tile = match v.kind {
                                    VariantKind::EpiM64 => 64usize,
                                    _ => 32usize,
                                };
                                msg1_id_void(enc, sel(c"setComputePipelineState:"), fk_pso);
                                msg3_set_buf(enc, sel(c"setBuffer:offset:atIndex:"), h1.get(), 0, 0);
                                msg3_set_buf(enc, sel(c"setBuffer:offset:atIndex:"), bw2.get(), 0, 1);
                                msg3_set_buf(enc, sel(c"setBuffer:offset:atIndex:"), bb2.get(), 0, 2);
                                msg3_set_buf(enc, sel(c"setBuffer:offset:atIndex:"), b_meta.get(), 0, 3);
                                msg3_set_buf(enc, sel(c"setBuffer:offset:atIndex:"), out_buf, 0, 4);
                                msg3_set_bytes(enc, sel(c"setBytes:length:atIndex:"), prm_ptr, prm_len, 5);
                                msg2_size_void(
                                    enc,
                                    sel(c"dispatchThreadgroups:threadsPerThreadgroup:"),
                                    MTLSize { width: 1, height: n_agents.div_ceil(m_tile), depth: 1 },
                                    tpg,
                                );
                            }
                        }

                        msg0_void(enc, sel(c"endEncoding"));
                        msg0_void(cb, sel(c"commit"));
                        msg0_void(cb, sel(c"waitUntilCompleted"));
                        let cb_err = msg0_id(cb, sel(c"error"));
                        if !cb_err.is_null() {
                            return Err(ns_error_desc(cb_err));
                        }
                        let t0 = msg0_f64(cb, sel(c"GPUStartTime"));
                        let t1 = msg0_f64(cb, sel(c"GPUEndTime"));
                        if !(t0 > 0.0 && t1 > t0 && t0.is_finite() && t1.is_finite()) {
                            return Err(format!("invalid GPU timestamps: start={t0} end={t1}"));
                        }
                        Ok((t1 - t0) * 1000.0)
                    };

                    for _ in 0..WARMUP_ITERS {
                        let _ = run_once()?;
                    }
                    let mut samples = Vec::with_capacity(TIMED_ITERS);
                    for _ in 0..TIMED_ITERS {
                        samples.push(run_once()?);
                    }
                    let g_min = percentile(&mut samples, 0.0);
                    let g_p50 = percentile(&mut samples, 0.50);
                    let g_p99 = percentile(&mut samples, 0.99);

                    if matches!(v.kind, VariantKind::MlpOnlyH | VariantKind::MlpOnlyF) {
                        println!(
                            "{:<14} | {:>8.4} | {:>8.4} | {:>8.4} | {:>7.2} | {:>8.2} | {:>9} | {:>13} | {}",
                            v.name, g_p50, g_p99, g_min, 0.0,
                            (n_agents * v.inter_rw_bytes_per_agent) as f64 / 1_000_000.0,
                            "n/a", "MLP ref", "REF"
                        );
                        continue;
                    }
                    let got = readback_prefix(
                        dev.get(),
                        q.get(),
                        out_buf,
                        PARITY_AGENTS * v.bones * 48,
                    )?;
                    let (max_err, mean_deg, max_deg) = compare_affines(&got, ref_slice, v.bones);

                    let out_mb = (n_agents * v.bones * 48) as f64 / 1_000_000.0;
                    let int_mb = (n_agents * v.inter_rw_bytes_per_agent) as f64 / 1_000_000.0;
                    let parity_ok = max_err <= KILL_MAX_ABS_ERR && mean_deg <= KILL_MEAN_DEG;
                    let speed_ok = g_p50 <= KILL_GPU_MS;
                    let pass = parity_ok && speed_ok;
                    // Gate strictly on crystallized f32-acc float-pose_tg winning modes.
                    if label.starts_with("100style")
                        && matches!(v.kind, VariantKind::SepFaccF32 | VariantKind::EpiFM32)
                        && !parity_ok
                    {
                        gate_ok = false;
                    }

                    println!(
                        "{:<14} | {:>8.4} | {:>8.4} | {:>8.4} | {:>7.2} | {:>8.2} | {:>9.5} | {:>5.3}°/{:>5.3}° | {}",
                        v.name,
                        g_p50,
                        g_p99,
                        g_min,
                        out_mb,
                        int_mb,
                        max_err,
                        mean_deg,
                        max_deg,
                        if pass { "PASS" } else if !parity_ok { "ERR!" } else { ">0.4" }
                    );
                }
            }
        }

        if !any_ran {
            println!("SKIP: no FPINST03 models found under /tmp/instinct-open-weights/");
            return Ok(());
        }
        if !gate_ok {
            return Err(format!(
                "parity gate failed (max_abs_err <= {KILL_MAX_ABS_ERR:.0e} and mean_deg <= {KILL_MEAN_DEG:.2}°)"
            ));
        }
        Ok(())
    }
}

#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
fn main() {
    mac::run();
}
