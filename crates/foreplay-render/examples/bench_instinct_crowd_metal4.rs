// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Headless Apple M5 Metal 4 (`mpp::tensor_ops::matmul2d`) benchmark & CPU-parity
//! verifier for 10,000-agent Instinct crowd MLP inference.
//!
//! Keeps `src/instinct_crowd_gpu.rs` 100% `#![forbid(unsafe_code)]` and zero-edit;
//! requires no `Cargo.toml` changes by talking directly to `Metal.framework` and
//! `libobjc` on `aarch64-apple-darwin`.
//!
//! Run with:
//! ```bash
//! cargo run -p foreplay-render --release --example bench_instinct_crowd_metal4
//! ```

#[cfg(not(all(target_os = "macos", target_arch = "aarch64")))]
fn main() {
    println!(
        "SKIP: Metal 4 matmul2d benchmark requires macOS 26/27+ on Apple Silicon (aarch64 M5/Apple10+)"
    );
}

#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
#[allow(dead_code)]
#[path = "../src/instinct_crowd_gpu.rs"]
mod instinct_crowd_gpu;

#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
mod mac {
    use std::ffi::{CStr, CString, c_char, c_void};
    use std::fs;
    use std::mem::transmute;
    use std::path::Path;

    use super::instinct_crowd_gpu::{
        FPINST03_MAGIC, FPINST03_VERSION, INSTINCT_IN_DIM, INSTINCT_OUT_DIM, InstinctGpuNetwork,
        WeightFormat, pose_joint_deg_error,
    };

    const FLAG_HAS_ADAPTERS: u32 = 1 << 0;
    const MAX_DIM: usize = 512;

    const AGENT_COUNT: usize = 10_000;
    const PARITY_AGENTS: usize = 64;
    const PARITY_EXTENDED: usize = 256;
    const SPINUP_ITERS: usize = 300;
    const WARMUP_ITERS: usize = 20;
    const TIMED_ITERS: usize = 60;

    const KILL_GPU_MS: f64 = 0.60;
    const KILL_MEAN_DEG: f64 = 1.50;

    const MODELS: [(&str, &str); 3] = [
        (
            "100style_cmu (256)",
            "/tmp/instinct-open-weights/instinct_open_100style_cmu.fpinst03",
        ),
        (
            "v4_master (512)",
            "/tmp/instinct-open-weights/instinct_open_v4_master.fpinst03",
        ),
        (
            "v6_apex (512)",
            "/tmp/instinct-open-weights/instinct_open_v6_apex.fpinst03",
        ),
    ];

    const MSL_SOURCE: &str = include_str!("instinct_crowd_metal4.metal");

    // Verified from macOS SDK headers (`MTLLibrary.h`, `MTLResource.h`, `MTLDevice.h`, `NSString.h`).
    const MTL_LANGUAGE_VERSION_4_0: usize = 4 << 16;
    const MTL_RESOURCE_STORAGE_MODE_SHARED: usize = 0;
    const MTL_RESOURCE_STORAGE_MODE_PRIVATE: usize = 2 << 4;
    const MTL_PIPELINE_OPTION_NONE: usize = 0;
    const MTL_GPU_FAMILY_APPLE10: isize = 1010;
    const NS_UTF8_STRING_ENCODING: usize = 4;

    type Id = *mut c_void;
    type Class = *mut c_void;
    type Sel = *mut c_void;

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct MTLSize {
        width: usize,
        height: usize,
        depth: usize,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct Params {
        agent_count: u32,
        h: u32,
        out_dim: u32,
        n_pad: u32,
    }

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

    /// RAII guard for an owned Objective-C object (`+1` retain count).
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
                // SAFETY: `ObjcOwned` holds exclusive ownership of one `+1` retain count.
                unsafe { objc_release(self.0) };
            }
        }
    }

    /// RAII guard for a scoped Objective-C autorelease pool.
    struct AutoreleasePool(*mut c_void);

    impl AutoreleasePool {
        #[inline]
        fn push() -> Self {
            // SAFETY: Pushes a new pool on the current thread; popped in LIFO order by `Drop`.
            Self(unsafe { objc_autoreleasePoolPush() })
        }
    }

    impl Drop for AutoreleasePool {
        fn drop(&mut self) {
            // SAFETY: Matches `objc_autoreleasePoolPush()` on the same thread.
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
        // SAFETY: `name` is a valid NUL-terminated static C string.
        unsafe { sel_registerName(name.as_ptr()) }
    }

    #[inline]
    fn cls(name: &CStr) -> Class {
        // SAFETY: `name` is a valid NUL-terminated static C string.
        unsafe { objc_getClass(name.as_ptr()) }
    }

    #[inline]
    fn msg0_id(obj: Id, s: Sel) -> Id {
        // SAFETY: Caller supplies a valid Objective-C receiver and matching selector.
        let f: unsafe extern "C" fn(Id, Sel) -> Id = unsafe { transmute(objc_msgSend as *const ()) };
        // SAFETY: Signature matches `(id, SEL) -> id` on arm64/x86_64 Apple ABI.
        unsafe { f(obj, s) }
    }

    #[inline]
    fn msg0_void(obj: Id, s: Sel) {
        // SAFETY: Caller supplies a valid receiver and void-returning selector.
        let f: unsafe extern "C" fn(Id, Sel) = unsafe { transmute(objc_msgSend as *const ()) };
        // SAFETY: Signature matches `(id, SEL) -> void`.
        unsafe { f(obj, s) }
    }

    #[inline]
    fn msg0_f64(obj: Id, s: Sel) -> f64 {
        // SAFETY: Caller supplies a valid receiver and double-returning selector.
        let f: unsafe extern "C" fn(Id, Sel) -> f64 =
            unsafe { transmute(objc_msgSend as *const ()) };
        // SAFETY: Signature matches `(id, SEL) -> double` on arm64/x86_64 Apple ABI.
        unsafe { f(obj, s) }
    }

    #[inline]
    fn msg0_ptr(obj: Id, s: Sel) -> *mut c_void {
        // SAFETY: Caller supplies a valid receiver and pointer-returning selector.
        let f: unsafe extern "C" fn(Id, Sel) -> *mut c_void =
            unsafe { transmute(objc_msgSend as *const ()) };
        // SAFETY: Signature matches `(id, SEL) -> void*`.
        unsafe { f(obj, s) }
    }

    #[inline]
    fn msg0_cstr(obj: Id, s: Sel) -> *const c_char {
        // SAFETY: Caller supplies a valid receiver and `const char*`-returning selector.
        let f: unsafe extern "C" fn(Id, Sel) -> *const c_char =
            unsafe { transmute(objc_msgSend as *const ()) };
        // SAFETY: Signature matches `(id, SEL) -> const char*`.
        unsafe { f(obj, s) }
    }

    #[inline]
    fn msg1_usize_void(obj: Id, s: Sel, a: usize) {
        // SAFETY: Caller supplies a valid receiver and `(NSUInteger) -> void` selector.
        let f: unsafe extern "C" fn(Id, Sel, usize) = unsafe { transmute(objc_msgSend as *const ()) };
        // SAFETY: Signature matches `(id, SEL, NSUInteger) -> void`.
        unsafe { f(obj, s, a) }
    }

    #[inline]
    fn msg1_id_void(obj: Id, s: Sel, a: Id) {
        // SAFETY: Caller supplies a valid receiver and `(id) -> void` selector.
        let f: unsafe extern "C" fn(Id, Sel, Id) = unsafe { transmute(objc_msgSend as *const ()) };
        // SAFETY: Signature matches `(id, SEL, id) -> void`.
        unsafe { f(obj, s, a) }
    }

    #[inline]
    fn msg1_id_id(obj: Id, s: Sel, a: Id) -> Id {
        // SAFETY: Caller supplies a valid receiver and `(id) -> id` selector.
        let f: unsafe extern "C" fn(Id, Sel, Id) -> Id =
            unsafe { transmute(objc_msgSend as *const ()) };
        // SAFETY: Signature matches `(id, SEL, id) -> id`.
        unsafe { f(obj, s, a) }
    }

    #[inline]
    fn msg1_isize_bool(obj: Id, s: Sel, a: isize) -> bool {
        // SAFETY: Caller supplies a valid receiver and `(NSInteger) -> BOOL` selector.
        let f: unsafe extern "C" fn(Id, Sel, isize) -> bool =
            unsafe { transmute(objc_msgSend as *const ()) };
        // SAFETY: Signature matches `(id, SEL, NSInteger) -> BOOL`.
        unsafe { f(obj, s, a) }
    }

    #[inline]
    fn msg1_size_void(obj: Id, s: Sel, a: MTLSize) {
        // SAFETY: Caller supplies a valid receiver and `(MTLSize) -> void` selector.
        let f: unsafe extern "C" fn(Id, Sel, MTLSize) =
            unsafe { transmute(objc_msgSend as *const ()) };
        // SAFETY: Signature matches `(id, SEL, MTLSize) -> void`.
        unsafe { f(obj, s, a) }
    }

    #[inline]
    fn msg2_size_void(obj: Id, s: Sel, a: MTLSize, b: MTLSize) {
        // SAFETY: Caller supplies a valid receiver and `(MTLSize, MTLSize) -> void` selector.
        let f: unsafe extern "C" fn(Id, Sel, MTLSize, MTLSize) =
            unsafe { transmute(objc_msgSend as *const ()) };
        // SAFETY: Signature matches `(id, SEL, MTLSize, MTLSize) -> void`.
        unsafe { f(obj, s, a, b) }
    }

    #[inline]
    fn msg2_usize_id(obj: Id, s: Sel, a: usize, b: usize) -> Id {
        // SAFETY: Caller supplies a valid receiver and `(NSUInteger, NSUInteger) -> id` selector.
        let f: unsafe extern "C" fn(Id, Sel, usize, usize) -> Id =
            unsafe { transmute(objc_msgSend as *const ()) };
        // SAFETY: Signature matches `(id, SEL, NSUInteger, NSUInteger) -> id`.
        unsafe { f(obj, s, a, b) }
    }

    #[inline]
    fn msg3_buf_id(obj: Id, s: Sel, ptr: *const c_void, len: usize, opts: usize) -> Id {
        // SAFETY: Caller supplies valid pointer/len and `(const void*, NSUInteger, NSUInteger) -> id`.
        let f: unsafe extern "C" fn(Id, Sel, *const c_void, usize, usize) -> Id =
            unsafe { transmute(objc_msgSend as *const ()) };
        // SAFETY: Signature matches `newBufferWithBytes:length:options:`.
        unsafe { f(obj, s, ptr, len, opts) }
    }

    #[inline]
    fn msg3_set_buf(obj: Id, s: Sel, buf: Id, off: usize, idx: usize) {
        // SAFETY: Caller supplies valid encoder, buffer, offset, and index.
        let f: unsafe extern "C" fn(Id, Sel, Id, usize, usize) =
            unsafe { transmute(objc_msgSend as *const ()) };
        // SAFETY: Signature matches `setBuffer:offset:atIndex:`.
        unsafe { f(obj, s, buf, off, idx) }
    }

    #[inline]
    fn msg3_set_bytes(obj: Id, s: Sel, ptr: *const c_void, len: usize, idx: usize) {
        // SAFETY: Caller supplies valid pointer/length and binding index.
        let f: unsafe extern "C" fn(Id, Sel, *const c_void, usize, usize) =
            unsafe { transmute(objc_msgSend as *const ()) };
        // SAFETY: Signature matches `setBytes:length:atIndex:`.
        unsafe { f(obj, s, ptr, len, idx) }
    }

    #[inline]
    fn msg3_lib_err(obj: Id, s: Sel, src: Id, opts: Id, err: *mut Id) -> Id {
        // SAFETY: Caller supplies valid device, NSString source, options, and NSError out-ptr.
        let f: unsafe extern "C" fn(Id, Sel, Id, Id, *mut Id) -> Id =
            unsafe { transmute(objc_msgSend as *const ()) };
        // SAFETY: Signature matches `newLibraryWithSource:options:error:`.
        unsafe { f(obj, s, src, opts, err) }
    }

    #[inline]
    fn msg4_pso_err(
        obj: Id,
        s: Sel,
        desc: Id,
        opts: usize,
        refl: *mut Id,
        err: *mut Id,
    ) -> Id {
        // SAFETY: Caller supplies valid device, pipeline descriptor, options, and out-ptrs.
        let f: unsafe extern "C" fn(Id, Sel, Id, usize, *mut Id, *mut Id) -> Id =
            unsafe { transmute(objc_msgSend as *const ()) };
        // SAFETY: Signature matches `newComputePipelineStateWithDescriptor:options:reflection:error:`.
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
        // SAFETY: Caller supplies valid blit encoder, buffers, offsets, and byte count.
        let f: unsafe extern "C" fn(Id, Sel, Id, usize, Id, usize, usize) =
            unsafe { transmute(objc_msgSend as *const ()) };
        // SAFETY: Signature matches `copyFromBuffer:sourceOffset:toBuffer:destinationOffset:size:`.
        unsafe { f(obj, s, src, src_off, dst, dst_off, size) }
    }

    fn ns_string(text: &str) -> Id {
        let c = CString::new(text).expect("no interior NUL");
        let str_cls = cls(c"NSString");
        // SAFETY: `c` is valid UTF-8 NUL-terminated bytes for `stringWithCString:encoding:`.
        let f: unsafe extern "C" fn(Class, Sel, *const c_char, usize) -> Id =
            unsafe { transmute(objc_msgSend as *const ()) };
        // SAFETY: Signature matches `+[NSString stringWithCString:encoding:]`.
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
        // SAFETY: `UTF8String` returns a valid NUL-terminated C string valid for the pool lifetime.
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
                "expected hidden dim H==H, 1..={MAX_DIM}, multiple of 128 for Metal 4 tiles, got {sz:?}"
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
                return Err("non-finite f32 encountered in FPINST03 payload".to_string());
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

    fn f16_to_f32(bits: u16) -> f32 {
        let sign = u32::from(bits >> 15) << 31;
        let exp = u32::from((bits >> 10) & 0x1F);
        let mant = u32::from(bits & 0x03FF);
        let out = if exp == 0 {
            if mant == 0 {
                sign
            } else {
                let mut m = mant;
                let mut e: i32 = -14;
                while (m & 0x0400) == 0 {
                    m <<= 1;
                    e -= 1;
                }
                sign | (((e + 127) as u32) << 23) | ((m & 0x03FF) << 13)
            }
        } else if exp == 31 {
            sign | 0x7F80_0000 | (mant << 13)
        } else {
            sign | ((exp + 112) << 23) | (mant << 13)
        };
        f32::from_bits(out)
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
        // SAFETY: Returns an owned (`+1`) system default Metal device, or null if unavailable.
        let dev_raw = unsafe { MTLCreateSystemDefaultDevice() };
        if dev_raw.is_null() {
            println!("SKIP: no Metal device available");
            return Ok(());
        }
        let dev = ObjcOwned::new(dev_raw, "MTLCreateSystemDefaultDevice")?;
        let name = ns_obj_string(msg0_id(dev.get(), sel(c"name")));
        let apple10 = msg1_isize_bool(dev.get(), sel(c"supportsFamily:"), MTL_GPU_FAMILY_APPLE10);
        if !apple10 {
            println!("SKIP: device {name} does not advertise MTLGPUFamilyApple10 (M5+)");
            return Ok(());
        }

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
            return Err(format!(
                "Metal 4 MSL compile failed: {}",
                ns_error_desc(err)
            ));
        }
        let lib = ObjcOwned::new(lib_raw, "newLibraryWithSource")?;

        let p_l0 = make_pso(dev.get(), lib.get(), "m4_l0_h", 128)?;
        let p_l1 = make_pso(dev.get(), lib.get(), "m4_l1_h", 128)?;
        let p_l2_h = make_pso(dev.get(), lib.get(), "m4_l2_h_n48", 128)?;
        let p_l2_f = make_pso(dev.get(), lib.get(), "m4_l2_h_fout", 128)?;
        let q = ObjcOwned::new(msg0_id(dev.get(), sel(c"newCommandQueue")), "newCommandQueue")?;

        let n_pad = AGENT_COUNT.div_ceil(64) * 64;
        let inputs = generate_inputs(AGENT_COUNT);
        let mut flat_in = Vec::with_capacity(AGENT_COUNT * INSTINCT_IN_DIM);
        for x in &inputs {
            flat_in.extend_from_slice(x);
        }
        let in_bytes = f32_bytes(&flat_in);
        let b_in = ObjcOwned::new(
            msg3_buf_id(
                dev.get(),
                sel(c"newBufferWithBytes:length:options:"),
                in_bytes.as_ptr().cast(),
                in_bytes.len(),
                MTL_RESOURCE_STORAGE_MODE_SHARED,
            ),
            "newBufferWithBytes(b_in)",
        )?;
        let b_out_h = ObjcOwned::new(
            msg2_usize_id(
                dev.get(),
                sel(c"newBufferWithLength:options:"),
                n_pad * 144 * 2,
                MTL_RESOURCE_STORAGE_MODE_SHARED,
            ),
            "newBufferWithLength(b_out_h)",
        )?;
        let b_out_f = ObjcOwned::new(
            msg2_usize_id(
                dev.get(),
                sel(c"newBufferWithLength:options:"),
                AGENT_COUNT * INSTINCT_OUT_DIM * 4,
                MTL_RESOURCE_STORAGE_MODE_SHARED,
            ),
            "newBufferWithLength(b_out_f)",
        )?;

        // GPU clock spin-up so steady-state numbers reflect boosted Apple M5 GPU clocks.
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
                    n_pad * 512 * 2,
                    MTL_RESOURCE_STORAGE_MODE_PRIVATE,
                ),
                "newBufferWithLength(spinup h0)",
            )?;
            let h1 = ObjcOwned::new(
                msg2_usize_id(
                    dev.get(),
                    sel(c"newBufferWithLength:options:"),
                    n_pad * 512 * 2,
                    MTL_RESOURCE_STORAGE_MODE_PRIVATE,
                ),
                "newBufferWithLength(spinup h1)",
            )?;
            let prm = Params {
                agent_count: AGENT_COUNT as u32,
                h: 512,
                out_dim: INSTINCT_OUT_DIM as u32,
                n_pad: n_pad as u32,
            };
            for _ in 0..SPINUP_ITERS {
                let _iter_pool = AutoreleasePool::push();
                let cb = non_null_id(msg0_id(q.get(), sel(c"commandBuffer")), "spinup commandBuffer")?;
                let enc = non_null_id(
                    msg0_id(cb, sel(c"computeCommandEncoder")),
                    "spinup computeCommandEncoder",
                )?;
                msg1_id_void(enc, sel(c"setComputePipelineState:"), p_l1.get());
                msg3_set_buf(enc, sel(c"setBuffer:offset:atIndex:"), h0.get(), 0, 0);
                msg3_set_buf(enc, sel(c"setBuffer:offset:atIndex:"), bw1.get(), 0, 1);
                msg3_set_buf(enc, sel(c"setBuffer:offset:atIndex:"), bb1.get(), 0, 2);
                msg3_set_buf(enc, sel(c"setBuffer:offset:atIndex:"), h1.get(), 0, 3);
                msg3_set_bytes(
                    enc,
                    sel(c"setBytes:length:atIndex:"),
                    (&prm as *const Params).cast(),
                    std::mem::size_of::<Params>(),
                    4,
                );
                msg2_size_void(
                    enc,
                    sel(c"dispatchThreadgroups:threadsPerThreadgroup:"),
                    MTLSize {
                        width: 512 / 128,
                        height: n_pad / 64,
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

        println!("=== Instinct 10k-Agent Metal 4 Neural Accelerator Benchmark ===");
        println!(
            "Device: {name} | MTLGPUFamilyApple10=true | N={AGENT_COUNT} (N_pad={n_pad}) | {WARMUP_ITERS} warm + {TIMED_ITERS} timed"
        );
        println!("Kill criterion: gpu_p50 <= {KILL_GPU_MS:.2} ms AND mean_deg <= {KILL_MEAN_DEG:.2}°");
        println!();

        let mut all_passed = true;
        let mut ran_any = false;

        for (label, path_str) in MODELS {
            let path = Path::new(path_str);
            if !path.exists() {
                println!("SKIP model {label}: missing {}", path.display());
                continue;
            }
            ran_any = true;
            let ref_net = InstinctGpuNetwork::from_fpinst03_file(path, WeightFormat::Fp16Packed)?;
            let rm = load_raw_fpinst03(path)?;
            let h = rm.h;
            let prm = Params {
                agent_count: AGENT_COUNT as u32,
                h: h as u32,
                out_dim: INSTINCT_OUT_DIM as u32,
                n_pad: n_pad as u32,
            };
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
                    n_pad * h * 2,
                    MTL_RESOURCE_STORAGE_MODE_PRIVATE,
                ),
                "newBufferWithLength(h0)",
            )?;
            let h1 = ObjcOwned::new(
                msg2_usize_id(
                    dev.get(),
                    sel(c"newBufferWithLength:options:"),
                    n_pad * h * 2,
                    MTL_RESOURCE_STORAGE_MODE_PRIVATE,
                ),
                "newBufferWithLength(h1)",
            )?;

            for (mode, p_l2, n2, out_buf, is_f16, out_stride) in [
                ("f16_out", p_l2_h.get(), 48usize, b_out_h.get(), true, 144usize),
                ("f32_out", p_l2_f.get(), 72usize, b_out_f.get(), false, 132usize),
            ] {
                let run_once = || -> Result<f64, String> {
                    let _iter_pool = AutoreleasePool::push();
                    let cb = non_null_id(msg0_id(q.get(), sel(c"commandBuffer")), "commandBuffer")?;
                    let enc = non_null_id(
                        msg0_id(cb, sel(c"computeCommandEncoder")),
                        "computeCommandEncoder",
                    )?;
                    let tpg = MTLSize {
                        width: 128,
                        height: 1,
                        depth: 1,
                    };
                    let prm_ptr = (&prm as *const Params).cast();
                    let prm_len = std::mem::size_of::<Params>();

                    msg1_id_void(enc, sel(c"setComputePipelineState:"), p_l0.get());
                    msg3_set_buf(enc, sel(c"setBuffer:offset:atIndex:"), b_in.get(), 0, 0);
                    msg3_set_buf(enc, sel(c"setBuffer:offset:atIndex:"), b_norm.get(), 0, 1);
                    msg3_set_buf(enc, sel(c"setBuffer:offset:atIndex:"), bw0.get(), 0, 2);
                    msg3_set_buf(enc, sel(c"setBuffer:offset:atIndex:"), bb0.get(), 0, 3);
                    msg3_set_buf(enc, sel(c"setBuffer:offset:atIndex:"), h0.get(), 0, 4);
                    msg3_set_bytes(enc, sel(c"setBytes:length:atIndex:"), prm_ptr, prm_len, 5);
                    msg2_size_void(
                        enc,
                        sel(c"dispatchThreadgroups:threadsPerThreadgroup:"),
                        MTLSize {
                            width: h / 128,
                            height: n_pad / 64,
                            depth: 1,
                        },
                        tpg,
                    );

                    msg1_id_void(enc, sel(c"setComputePipelineState:"), p_l1.get());
                    msg3_set_buf(enc, sel(c"setBuffer:offset:atIndex:"), h0.get(), 0, 0);
                    msg3_set_buf(enc, sel(c"setBuffer:offset:atIndex:"), bw1.get(), 0, 1);
                    msg3_set_buf(enc, sel(c"setBuffer:offset:atIndex:"), bb1.get(), 0, 2);
                    msg3_set_buf(enc, sel(c"setBuffer:offset:atIndex:"), h1.get(), 0, 3);
                    msg3_set_bytes(enc, sel(c"setBytes:length:atIndex:"), prm_ptr, prm_len, 4);
                    msg2_size_void(
                        enc,
                        sel(c"dispatchThreadgroups:threadsPerThreadgroup:"),
                        MTLSize {
                            width: h / 128,
                            height: n_pad / 64,
                            depth: 1,
                        },
                        tpg,
                    );

                    msg1_id_void(enc, sel(c"setComputePipelineState:"), p_l2);
                    msg3_set_buf(enc, sel(c"setBuffer:offset:atIndex:"), h1.get(), 0, 0);
                    msg3_set_buf(enc, sel(c"setBuffer:offset:atIndex:"), bw2.get(), 0, 1);
                    msg3_set_buf(enc, sel(c"setBuffer:offset:atIndex:"), bb2.get(), 0, 2);
                    msg3_set_buf(enc, sel(c"setBuffer:offset:atIndex:"), out_buf, 0, 3);
                    msg3_set_bytes(enc, sel(c"setBytes:length:atIndex:"), prm_ptr, prm_len, 4);
                    msg2_size_void(
                        enc,
                        sel(c"dispatchThreadgroups:threadsPerThreadgroup:"),
                        MTLSize {
                            width: 144 / n2,
                            height: n_pad / 64,
                            depth: 1,
                        },
                        tpg,
                    );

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

                let ptr = msg0_ptr(out_buf, sel(c"contents"));
                if ptr.is_null() {
                    return Err(format!("output buffer contents() returned nil for {label} {mode}"));
                }
                let mut max_err64 = 0.0f32;
                let mut sum_md64 = 0.0f64;
                let mut max_xd64 = 0.0f64;
                let mut sum_md256 = 0.0f64;
                let mut max_xd256 = 0.0f64;
                for (a, inp) in inputs.iter().take(PARITY_EXTENDED).enumerate() {
                    let cpu = ref_net.eval_cpu_reference_f32(inp);
                    let mut got = [0.0f32; INSTINCT_OUT_DIM];
                    for (k, dst) in got.iter_mut().enumerate() {
                        let idx = a * out_stride + k;
                        *dst = if is_f16 {
                            // SAFETY: `out_buf` is non-null Shared storage sized for `n_pad * 144`
                            // `u16` elements and the GPU command buffer has completed.
                            f16_to_f32(unsafe { *ptr.cast::<u16>().add(idx) })
                        } else {
                            // SAFETY: `out_buf` is non-null Shared storage sized for `AGENT_COUNT * 132`
                            // `f32` elements and the GPU command buffer has completed.
                            unsafe { *ptr.cast::<f32>().add(idx) }
                        };
                        if a < PARITY_AGENTS {
                            let e = (*dst - cpu[k]).abs();
                            if e > max_err64 || !e.is_finite() {
                                max_err64 = if e.is_finite() { e } else { f32::INFINITY };
                            }
                        }
                    }
                    let (md, xd) = pose_joint_deg_error(&cpu, &got);
                    sum_md256 += md;
                    if xd > max_xd256 {
                        max_xd256 = xd;
                    }
                    if a < PARITY_AGENTS {
                        sum_md64 += md;
                        if xd > max_xd64 {
                            max_xd64 = xd;
                        }
                    }
                }
                let mean64 = sum_md64 / (PARITY_AGENTS as f64);
                let mean256 = sum_md256 / (PARITY_EXTENDED as f64);
                let pass = g_p50 <= KILL_GPU_MS && mean64 <= KILL_MEAN_DEG;
                if label.starts_with("100style") && !pass {
                    all_passed = false;
                }
                println!(
                    "[{label:<18} | {mode}] gpu_min={g_min:.4}ms gpu_p50={g_p50:.4}ms gpu_p99={g_p99:.4}ms | 64ag: err={max_err64:.5} mean={mean64:.3}° max={max_xd64:.3}° | 256ag: mean={mean256:.3}° max={max_xd256:.3}° | KILL(<=0.60ms): {}",
                    if pass { "PASS" } else { "FAIL" }
                );
            }
            println!();
        }

        if !ran_any {
            println!("SKIP: no FPINST03 models found under /tmp/instinct-open-weights/");
            return Ok(());
        }
        println!(
            "100style_cmu (256) KILL GATE: {}",
            if all_passed { "PASS" } else { "FAIL" }
        );
        if !all_passed {
            return Err("100style_cmu (256) failed kill gate (<= 0.60 ms and <= 1.50°)".to_string());
        }
        Ok(())
    }
}

#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
fn main() {
    mac::run();
}
