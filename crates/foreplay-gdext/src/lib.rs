//! Godot 4.4 `GDExtension` C ABI compatibility layer for Foreplay Game Engine.

pub mod c_abi;
pub mod host;
pub mod manifest;
pub mod servers_abi;

pub use c_abi::*;
pub use host::*;
pub use manifest::*;
pub use servers_abi::*;

/// Version triple matching Godot 4.4 GDExtension ABI compatibility.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GdExtVersion {
    pub major: u32,
    pub minor: u32,
    pub patch: u32,
}

impl Default for GdExtVersion {
    fn default() -> Self {
        Self {
            major: 4,
            minor: 4,
            patch: 0,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use foreplay_ir::IrValue;
    use std::ffi::{CStr, c_char};

    // The sample registers the same class in the process-wide ABI registry
    // for both hosts. One test must not unload it during the other's call.
    static SKATE_SAMPLE: std::sync::Mutex<()> = std::sync::Mutex::new(());

    #[test]
    fn test_supported_proc_names_exceeds_60_entries() {
        let procs = supported_proc_names();
        assert!(
            procs.len() >= 60,
            "Expected at least 60 interface functions, found {}",
            procs.len()
        );
        assert!(procs.contains(&"get_godot_version"));
        assert!(procs.contains(&"mem_alloc"));
        assert!(procs.contains(&"variant_new_nil"));
        assert!(procs.contains(&"classdb_register_extension_class3"));
        assert!(procs.contains(&"classdb_register_extension_class_method"));
    }

    #[test]
    fn test_gdext_get_proc_address_resolves_all_supported_names() {
        for &name in supported_proc_names() {
            let c_name = std::ffi::CString::new(name).unwrap();
            // SAFETY: c_name is a valid null-terminated C string.
            let ptr = unsafe { gdext_get_proc_address(c_name.as_ptr()) };
            assert!(
                ptr.is_some(),
                "Failed to resolve supported proc name: '{name}'"
            );
        }

        // Unknown function resolves to None
        let dummy = std::ffi::CString::new("non_existent_function_name").unwrap();
        // SAFETY: dummy is a valid null-terminated C string.
        let unknown = unsafe { gdext_get_proc_address(dummy.as_ptr()) };
        assert!(unknown.is_none());
    }

    #[test]
    fn test_gdext_get_godot_version() {
        let mut ver = GDExtensionGodotVersion {
            major: 0,
            minor: 0,
            patch: 0,
            string: core::ptr::null(),
        };
        // SAFETY: ver is a valid mutable reference to GDExtensionGodotVersion.
        unsafe {
            gdext_get_godot_version(&mut ver);
        }
        assert_eq!(ver.major, 4);
        assert_eq!(ver.minor, 4);
        assert_eq!(ver.patch, 0);
        assert!(!ver.string.is_null());
        // SAFETY: ver.string is guaranteed to point to static null-terminated version string.
        let s = unsafe { CStr::from_ptr(ver.string).to_str().unwrap() };
        assert!(s.contains("4.4.0"));
    }

    #[test]
    fn test_mem_alloc_realloc_free() {
        // SAFETY: Allocating 64 bytes via C ABI allocator.
        let ptr = unsafe { gdext_mem_alloc(64) };
        assert!(!ptr.is_null());
        assert_eq!((ptr as usize) % 16, 0, "Pointer must be 16-byte aligned");

        // SAFETY: Writing into allocated memory.
        unsafe {
            let slice = std::slice::from_raw_parts_mut(ptr as *mut u8, 64);
            slice.fill(0xAA);
        }

        // SAFETY: Reallocating buffer to 128 bytes.
        let realloc_ptr = unsafe { gdext_mem_realloc(ptr, 128) };
        assert!(!realloc_ptr.is_null());
        assert_eq!((realloc_ptr as usize) % 16, 0);

        // Verify preserved prefix
        // SAFETY: Verifying copied data.
        unsafe {
            let slice = std::slice::from_raw_parts(realloc_ptr as *const u8, 64);
            assert!(slice.iter().all(|&b| b == 0xAA));
        }

        // SAFETY: Freeing reallocated memory.
        unsafe {
            gdext_mem_free(realloc_ptr);
        }
    }

    #[test]
    fn test_variant_nil_and_copy() {
        let mut v1 = std::mem::MaybeUninit::<AbiVariant>::uninit();
        let mut v2 = std::mem::MaybeUninit::<AbiVariant>::uninit();

        // SAFETY: Initializing v1 as Nil.
        unsafe {
            gdext_variant_new_nil(v1.as_mut_ptr() as GDExtensionVariantPtr);
        }
        // SAFETY: v1 is initialized with Nil AbiVariant.
        let v1_ref = unsafe { &*v1.as_ptr() };
        assert_eq!(v1_ref.to_ir_value(), IrValue::Nil);

        // SAFETY: Copying v1 into v2.
        unsafe {
            gdext_variant_new_copy(
                v2.as_mut_ptr() as GDExtensionVariantPtr,
                v1.as_ptr() as GDExtensionConstVariantPtr,
            );
        }
        // SAFETY: v2 is initialized via variant_new_copy.
        let v2_ref = unsafe { &*v2.as_ptr() };
        assert_eq!(v2_ref.to_ir_value(), IrValue::Nil);

        // SAFETY: Destroying variants.
        unsafe {
            gdext_variant_destroy(v1.as_mut_ptr() as GDExtensionVariantPtr);
            gdext_variant_destroy(v2.as_mut_ptr() as GDExtensionVariantPtr);
        }
    }

    #[test]
    fn test_variant_bool_conversions() {
        let mut v = std::mem::MaybeUninit::<AbiVariant>::uninit();
        // SAFETY: Initializing variant from bool.
        unsafe {
            gdext_variant_from_bool(v.as_mut_ptr() as GDExtensionVariantPtr, 1);
        }
        // SAFETY: v was initialized with Bool AbiVariant.
        let v_ref = unsafe { &*v.as_ptr() };
        assert_eq!(v_ref.to_ir_value(), IrValue::Bool(true));

        let mut out_b: GDExtensionBool = 0;
        // SAFETY: Extracting bool from variant.
        unsafe {
            gdext_bool_from_variant(&mut out_b, v.as_ptr() as GDExtensionConstVariantPtr);
        }
        assert_eq!(out_b, 1);

        // SAFETY: Destroying variant.
        unsafe {
            gdext_variant_destroy(v.as_mut_ptr() as GDExtensionVariantPtr);
        }
    }

    #[test]
    fn test_variant_int_conversions() {
        let mut v = std::mem::MaybeUninit::<AbiVariant>::uninit();
        // SAFETY: Initializing variant from int.
        unsafe {
            gdext_variant_from_int(v.as_mut_ptr() as GDExtensionVariantPtr, 42069);
        }
        // SAFETY: v was initialized with I64 AbiVariant.
        let v_ref = unsafe { &*v.as_ptr() };
        assert_eq!(v_ref.to_ir_value(), IrValue::I64(42069));

        let mut out_i: GDExtensionInt = 0;
        // SAFETY: Extracting int from variant.
        unsafe {
            gdext_int_from_variant(&mut out_i, v.as_ptr() as GDExtensionConstVariantPtr);
        }
        assert_eq!(out_i, 42069);

        // SAFETY: Destroying variant.
        unsafe {
            gdext_variant_destroy(v.as_mut_ptr() as GDExtensionVariantPtr);
        }
    }

    #[test]
    fn test_variant_float_conversions() {
        let mut v = std::mem::MaybeUninit::<AbiVariant>::uninit();
        // SAFETY: Initializing variant from float.
        unsafe {
            gdext_variant_from_float(v.as_mut_ptr() as GDExtensionVariantPtr, 42.125);
        }
        // SAFETY: v was initialized with F64 AbiVariant.
        let v_ref = unsafe { &*v.as_ptr() };
        assert_eq!(v_ref.to_ir_value(), IrValue::F64(42.125));

        let mut out_f: f64 = 0.0;
        // SAFETY: Extracting float from variant.
        unsafe {
            gdext_float_from_variant(&mut out_f, v.as_ptr() as GDExtensionConstVariantPtr);
        }
        assert!((out_f - 42.125).abs() < 1e-6);

        // SAFETY: Destroying variant.
        unsafe {
            gdext_variant_destroy(v.as_mut_ptr() as GDExtensionVariantPtr);
        }
    }

    #[test]
    fn test_variant_type_and_stringify() {
        let mut v = std::mem::MaybeUninit::<AbiVariant>::uninit();
        // SAFETY: Initializing variant with int.
        unsafe {
            gdext_variant_from_int(v.as_mut_ptr() as GDExtensionVariantPtr, 777);
        }

        // SAFETY: Querying variant type.
        let t = unsafe { gdext_variant_get_type(v.as_ptr() as GDExtensionConstVariantPtr) };
        assert_eq!(t, GDExtensionVariantType::Int);

        let mut s = std::mem::MaybeUninit::<AbiString>::uninit();
        // SAFETY: Stringifying variant.
        unsafe {
            gdext_variant_stringify(
                v.as_ptr() as GDExtensionConstVariantPtr,
                s.as_mut_ptr() as GDExtensionStringPtr,
            );
        }
        // SAFETY: s was initialized with AbiString.
        let s_ref = unsafe { &*s.as_ptr() };
        assert!(s_ref.as_str().contains("777"));

        // SAFETY: Destroying variant and string.
        unsafe {
            gdext_variant_destroy(v.as_mut_ptr() as GDExtensionVariantPtr);
            gdext_string_destroy(s.as_mut_ptr() as GDExtensionStringPtr);
        }
    }

    #[test]
    fn test_string_conversions_and_lifecycle() {
        let mut s = std::mem::MaybeUninit::<AbiString>::uninit();
        let text = c"Foreplay Game Engine";
        // SAFETY: Initializing string with utf8 chars.
        unsafe {
            gdext_string_new_with_utf8_chars(
                s.as_mut_ptr() as GDExtensionUninitializedStringPtr,
                text.as_ptr(),
            );
        }
        // SAFETY: s was initialized with AbiString.
        let s_ref = unsafe { &*s.as_ptr() };
        assert_eq!(s_ref.as_str(), "Foreplay Game Engine");

        let mut buffer = [0u8; 64];
        // SAFETY: Querying utf8 bytes.
        let written = unsafe {
            gdext_string_to_utf8_chars(
                s.as_ptr() as GDExtensionConstStringPtr,
                buffer.as_mut_ptr() as *mut c_char,
                64,
            )
        };
        assert_eq!(written, 20);
        let extracted = std::str::from_utf8(&buffer[..written as usize]).unwrap();
        assert_eq!(extracted, "Foreplay Game Engine");

        // SAFETY: Destroying string.
        unsafe {
            gdext_string_destroy(s.as_mut_ptr() as GDExtensionStringPtr);
        }
    }

    #[test]
    fn test_string_name_lifecycle() {
        let mut sn = std::mem::MaybeUninit::<AbiStringName>::uninit();
        let text = c"SkatePhysicsExtensionNode";
        // SAFETY: Initializing StringName.
        unsafe {
            gdext_string_name_new_with_utf8_chars(
                sn.as_mut_ptr() as GDExtensionUninitializedStringNamePtr,
                text.as_ptr(),
            );
        }
        // SAFETY: sn was initialized with AbiStringName.
        let sn_ref = unsafe { &*sn.as_ptr() };
        assert_eq!(sn_ref.as_str(), "SkatePhysicsExtensionNode");

        // SAFETY: Destroying StringName.
        unsafe {
            gdext_string_name_destroy(sn.as_mut_ptr() as GDExtensionStringNamePtr);
        }
    }

    #[test]
    fn test_array_and_dictionary_c_abi() {
        let mut arr = std::mem::MaybeUninit::<AbiArray>::uninit();
        // SAFETY: Initializing 8-byte AbiArray handle.
        unsafe {
            gdext_array_new(arr.as_mut_ptr() as GDExtensionTypePtr);
        }
        // SAFETY: Querying array size.
        let size = unsafe { gdext_array_size(arr.as_ptr() as GDExtensionConstTypePtr) };
        assert_eq!(size, 0);

        let mut dict = std::mem::MaybeUninit::<AbiDictionary>::uninit();
        // SAFETY: Initializing 8-byte AbiDictionary handle.
        unsafe {
            gdext_dictionary_new(dict.as_mut_ptr() as GDExtensionTypePtr);
        }
        // SAFETY: Querying dictionary size.
        let dsize = unsafe { gdext_dictionary_size(dict.as_ptr() as GDExtensionConstTypePtr) };
        assert_eq!(dsize, 0);

        // SAFETY: Destroying container handles.
        unsafe {
            gdext_array_destroy(arr.as_mut_ptr() as GDExtensionTypePtr);
            gdext_dictionary_destroy(dict.as_mut_ptr() as GDExtensionTypePtr);
        }
    }

    #[test]
    fn test_manifest_parse_valid() {
        let raw = r#"
# Sample GDExtension Manifest
[configuration]
entry_symbol = "skate_extension_init"
compatibility_minimum = "4.2"
reloadable = true

[libraries]
macos.debug = "res://bin/libskate.macos.debug.dylib"
macos.release = "res://bin/libskate.macos.release.dylib"
windows.debug.x86_64 = "res://bin/libskate.windows.debug.x86_64.dll"
linux.release.x86_64 = "res://bin/libskate.linux.release.x86_64.so"

[dependencies]
macos.debug = ["res://bin/libphysics.dylib"]
"#;

        let manifest = parse_gdextension_manifest(raw).expect("manifest should parse");
        assert_eq!(manifest.configuration.entry_symbol, "skate_extension_init");
        assert_eq!(manifest.configuration.compatibility_minimum, "4.2");
        assert!(manifest.configuration.reloadable);
        assert_eq!(manifest.libraries.len(), 4);
        assert_eq!(
            manifest.libraries.get("macos.debug").unwrap(),
            "res://bin/libskate.macos.debug.dylib"
        );
        assert_eq!(manifest.dependencies.len(), 1);
    }

    #[test]
    fn test_manifest_missing_entry_symbol() {
        let raw = r#"
[configuration]
compatibility_minimum = "4.2"
"#;
        let res = parse_gdextension_manifest(raw);
        assert!(matches!(res, Err(ManifestError::MissingField(_))));
    }

    #[test]
    fn test_manifest_serialization_roundtrip() {
        let manifest = GdExtensionManifest::new("custom_plugin_entry")
            .with_compatibility_minimum("4.4")
            .with_library("macos.debug", "res://bin/libcustom.dylib")
            .with_dependency("macos.debug", "res://bin/libdep.dylib");

        let serialized = emit_gdextension_manifest(&manifest);
        assert!(serialized.contains("entry_symbol = \"custom_plugin_entry\""));
        assert!(serialized.contains("compatibility_minimum = \"4.4\""));
        assert!(serialized.contains("macos.debug = \"res://bin/libcustom.dylib\""));

        let reparsed = parse_gdextension_manifest(&serialized).expect("reparse must succeed");
        assert_eq!(manifest, reparsed);
    }

    #[test]
    fn test_resolve_library_for_host_platform() {
        let manifest = GdExtensionManifest::new("entry")
            .with_library("macos.debug.arm64", "res://bin/lib_macos_debug_arm64.dylib")
            .with_library("macos.release", "res://bin/lib_macos_release.dylib")
            .with_library("linux.release.x86_64", "res://bin/lib_linux_release.so")
            .with_library("windows.debug.x86_64", "res://bin/lib_win_debug.dll");

        // Exact match on macOS arm64 debug
        let p1 = resolve_library_for_host(&manifest, "macos", "arm64", true);
        assert_eq!(p1.as_deref(), Some("res://bin/lib_macos_debug_arm64.dylib"));

        // Fallback to release when debug arm64 is missing
        let p2 = resolve_library_for_host(&manifest, "darwin", "x86_64", false);
        assert_eq!(p2.as_deref(), Some("res://bin/lib_macos_release.dylib"));

        // Linux exact match
        let p3 = resolve_library_for_host(&manifest, "linux", "amd64", false);
        assert_eq!(p3.as_deref(), Some("res://bin/lib_linux_release.so"));

        // Unknown platform returns None
        let p4 = resolve_library_for_host(&manifest, "android", "arm64", true);
        assert!(p4.is_none());
    }

    #[test]
    fn test_host_initialization_with_builtin_classdb() {
        let host = GdExtensionHost::new();
        // ClassDb must contain genuine Godot classes
        assert!(host.class_db.class_count() >= 265);
        assert!(host.class_db.inherits("CharacterBody3D", "Node3D"));
        assert!(host.class_db.inherits("Node3D", "Node"));
    }

    #[test]
    fn test_end_to_end_c_abi_sample_plugin_roundtrip() {
        let _sample = SKATE_SAMPLE.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        let mut host = GdExtensionHost::new();

        // Load sample extension via C-ABI entry function
        host.load_plugin_from_entry("skate_plugin", sample_rust_gdextension_entry)
            .expect("plugin load must succeed");

        // Execute all 4 initialization levels: Core -> Servers -> Scene -> Editor
        host.initialize_all();

        // 1. Verify ClassDb synchronization: SkatePhysicsExtensionNode inherits Node3D
        assert!(
            host.class_db
                .inherits("SkatePhysicsExtensionNode", "Node3D"),
            "SkatePhysicsExtensionNode must inherit Node3D in ClassDb"
        );

        let class_info = host
            .class_db
            .get("SkatePhysicsExtensionNode")
            .expect("class info must be registered in ClassDb");
        assert!(class_info.signals.contains(&"trick_landed".to_string()));

        // 2. Instantiate and invoke C-ABI method: apply_kickflip(impulse: 20.0) -> 20.0 * 1.5 + 100.0 = 130.0
        let instance_id = host
            .instantiate_class("SkatePhysicsExtensionNode")
            .expect("must instantiate extension class");

        let result = host
            .invoke_extension_method(
                "SkatePhysicsExtensionNode",
                instance_id,
                "apply_kickflip",
                &[IrValue::F64(20.0)],
            )
            .expect("method invocation must succeed");

        assert_eq!(result, IrValue::F64(130.0));

        // 3. Deinitialize all levels
        host.deinitialize_all();
    }

    #[test]
    fn test_godot44_class4_method_bind_ptrcall_cast_and_bindings() {
        use core::ffi::c_void;
        use std::ffi::CString;
        use std::sync::atomic::{AtomicBool, AtomicI64, Ordering};

        static CREATED_V4: AtomicBool = AtomicBool::new(false);
        static FREED_V4: AtomicBool = AtomicBool::new(false);
        static BINDING_FREED: AtomicBool = AtomicBool::new(false);
        static STORED_SCORE: AtomicI64 = AtomicI64::new(0);

        struct DummyInstance {
            multiplier: i64,
        }

        unsafe extern "C" fn create_v4(
            _userdata: *mut c_void,
            p_notify_postinit: GDExtensionBool,
        ) -> GDExtensionObjectPtr {
            CREATED_V4.store(p_notify_postinit != 0, Ordering::SeqCst);
            let cls = AbiStringName::new("TestGdextV4Body");
            // SAFETY: Allocates backing AbiObject via public classdb helper or Box fallback:
            let obj = Box::into_raw(Box::new(AbiObject {
                class_name: "TestGdextV4Body".to_owned(),
                instance_id: 99_001,
                extension_instance: core::ptr::null_mut(),
                extension_userdata: core::ptr::null_mut(),
            })) as GDExtensionObjectPtr;
            let inst = Box::into_raw(Box::new(DummyInstance { multiplier: 3 })) as *mut c_void;
            // SAFETY: Setting extension instance pointer on freshly created AbiObject.
            unsafe {
                gdext_object_set_instance(
                    obj,
                    (&cls as *const AbiStringName) as *const c_void,
                    inst,
                );
            }
            obj
        }

        unsafe extern "C" fn free_v4(
            _userdata: *mut c_void,
            p_instance: GDExtensionClassInstancePtr,
        ) {
            FREED_V4.store(true, Ordering::SeqCst);
            if !p_instance.is_null() {
                // SAFETY: p_instance was allocated by Box::into_raw in create_v4.
                unsafe { drop(Box::from_raw(p_instance as *mut DummyInstance)) };
            }
        }

        unsafe extern "C" fn binding_create(
            _token: *mut c_void,
            _instance: *mut c_void,
        ) -> *mut c_void {
            Box::into_raw(Box::new(77i64)) as *mut c_void
        }

        unsafe extern "C" fn binding_free(
            _token: *mut c_void,
            _instance: *mut c_void,
            p_binding: *mut c_void,
        ) {
            BINDING_FREED.store(true, Ordering::SeqCst);
            if !p_binding.is_null() {
                // SAFETY: Allocated via Box::into_raw in binding_create.
                unsafe { drop(Box::from_raw(p_binding as *mut i64)) };
            }
        }

        unsafe extern "C" fn compute_call(
            _userdata: *mut c_void,
            p_instance: GDExtensionClassInstancePtr,
            p_args: *const GDExtensionConstVariantPtr,
            p_argument_count: GDExtensionInt,
            r_return: GDExtensionVariantPtr,
            r_error: *mut GDExtensionCallError,
        ) {
            let mult = if p_instance.is_null() {
                1
            } else {
                // SAFETY: p_instance points to DummyInstance.
                unsafe { (&*(p_instance as *const DummyInstance)).multiplier }
            };
            let input = if p_argument_count >= 1 && !p_args.is_null() {
                // SAFETY: p_args has at least 1 entry.
                let arg0 = unsafe { *p_args };
                let mut tmp = 0i64;
                // SAFETY: Reading i64 from AbiVariant.
                unsafe {
                    gdext_int_from_variant(&mut tmp, arg0);
                }
                tmp
            } else {
                0
            };
            let val = input * mult + 10;
            STORED_SCORE.store(val, Ordering::SeqCst);
            if !r_return.is_null() {
                // SAFETY: Writing AbiVariant i64 output.
                unsafe { gdext_variant_from_int(r_return, val) };
            }
            if !r_error.is_null() {
                // SAFETY: r_error is valid output pointer.
                unsafe { *r_error = GDExtensionCallError::default() };
            }
        }

        unsafe extern "C" fn compute_ptrcall(
            _userdata: *mut c_void,
            p_instance: GDExtensionClassInstancePtr,
            p_args: *const GDExtensionConstTypePtr,
            r_ret: GDExtensionTypePtr,
        ) {
            // SAFETY: Pointers verified non-null by caller.
            unsafe {
                let mult = (&*(p_instance as *const DummyInstance)).multiplier;
                let input = *((*p_args) as *const i64);
                *(r_ret as *mut i64) = input * mult + 10;
            }
        }

        let cls = AbiStringName::new("TestGdextV4Body");
        let parent = AbiStringName::new("CharacterBody3D");
        let info4 = GDExtensionClassCreationInfo4 {
            is_exposed: 1,
            create_instance_func: Some(create_v4),
            free_instance_func: Some(free_v4),
            ..Default::default()
        };

        let mname = AbiStringName::new("compute_score");
        let minfo = GDExtensionClassMethodInfo {
            name: (&mname as *const AbiStringName) as *mut c_void,
            call_func: Some(compute_call),
            ptrcall_func: Some(compute_ptrcall),
            has_return_value: 1,
            argument_count: 1,
            ..Default::default()
        };

        let lib = 0xDEAD_usize as *mut c_void;
        // SAFETY: Stack structs live through registration and dispatch inside test scope.
        unsafe {
            gdext_classdb_register_extension_class4(
                lib,
                (&cls as *const AbiStringName) as *const c_void,
                (&parent as *const AbiStringName) as *const c_void,
                &info4,
            );
            gdext_classdb_register_extension_class_method(
                lib,
                (&cls as *const AbiStringName) as *const c_void,
                &minfo,
            );

            let obj =
                gdext_classdb_construct_object2((&cls as *const AbiStringName) as *const c_void);
            assert!(!obj.is_null());
            assert!(CREATED_V4.load(Ordering::SeqCst));

            // Cast checks against builtin Godot 4.4 hierarchy:
            let node3d = AbiStringName::new("Node3D");
            let audio = AbiStringName::new("AudioStreamPlayer");
            let tag_node3d =
                gdext_classdb_get_class_tag((&node3d as *const AbiStringName) as *const c_void);
            let tag_audio =
                gdext_classdb_get_class_tag((&audio as *const AbiStringName) as *const c_void);
            assert_eq!(gdext_object_cast_to(obj, tag_node3d), obj);
            assert!(gdext_object_cast_to(obj, tag_audio).is_null());

            // MethodBind variant + ptrcall dispatch:
            let bind = gdext_classdb_get_method_bind(
                (&cls as *const AbiStringName) as *const c_void,
                (&mname as *const AbiStringName) as *const c_void,
                12345,
            );
            assert!(!bind.is_null());

            let arg = AbiVariant::new(IrValue::I64(7));
            let arg_ptrs = [(&arg as *const AbiVariant) as GDExtensionConstVariantPtr];
            let mut ret = AbiVariant::new(IrValue::Nil);
            let mut err = GDExtensionCallError::default();
            gdext_object_method_bind_call(
                bind,
                obj,
                arg_ptrs.as_ptr(),
                1,
                (&mut ret as *mut AbiVariant) as *mut c_void,
                &mut err,
            );
            assert_eq!(err.error, GDExtensionCallErrorType::Ok);
            assert_eq!(ret.to_ir_value(), IrValue::I64(31));

            let raw_in = 11i64;
            let mut raw_out = 0i64;
            let raw_args = [(&raw_in as *const i64) as *const c_void];
            gdext_object_method_bind_ptrcall(
                bind,
                obj,
                raw_args.as_ptr(),
                (&mut raw_out as *mut i64) as *mut c_void,
            );
            assert_eq!(raw_out, 43);

            // Instance bindings lifecycle + destruction cleanup:
            let token = 0xCAFE_usize as *mut c_void;
            let cbs = GDExtensionInstanceBindingCallbacks {
                create_callback: Some(binding_create),
                free_callback: Some(binding_free),
                reference_callback: None,
            };
            let bptr = gdext_object_get_instance_binding(obj, token, &cbs);
            assert!(!bptr.is_null());
            assert_eq!(*(bptr as *const i64), 77);

            // Verify class4 proc lookup resolves cleanly:
            let cname = CString::new("classdb_register_extension_class4").unwrap();
            assert!(gdext_get_proc_address(cname.as_ptr()).is_some());

            gdext_object_destroy(obj);
            assert!(FREED_V4.load(Ordering::SeqCst));
            assert!(BINDING_FREED.load(Ordering::SeqCst));
        }
    }

    #[test]
    fn test_variant_constructors_operators_and_builtins() {
        use core::ffi::c_void;
        // SAFETY: Valid local stack storage across type constructors & operators.
        unsafe {
            let from_v3 = gdext_get_variant_from_type_constructor(GDExtensionVariantType::Vector3)
                .expect("Vector3 variant constructor must exist");
            let to_v3 = gdext_get_variant_to_type_constructor(GDExtensionVariantType::Vector3)
                .expect("Vector3 extractor must exist");

            let mut va = AbiVariant::new(IrValue::Nil);
            let mut vb = AbiVariant::new(IrValue::Nil);
            let raw_a = [1.0f32, 2.0, 2.0];
            let raw_b = [3.0f32, 0.0, 4.0];
            from_v3(
                (&mut va as *mut AbiVariant) as *mut c_void,
                raw_a.as_ptr() as *mut c_void,
            );
            from_v3(
                (&mut vb as *mut AbiVariant) as *mut c_void,
                raw_b.as_ptr() as *mut c_void,
            );

            let mut sum = AbiVariant::new(IrValue::Nil);
            let mut valid = 0u8;
            gdext_variant_evaluate(
                GDExtensionVariantOperator::Add as u32,
                (&va as *const AbiVariant) as *const c_void,
                (&vb as *const AbiVariant) as *const c_void,
                (&mut sum as *mut AbiVariant) as *mut c_void,
                &mut valid,
            );
            assert_eq!(valid, 1);

            let mut out_v3 = [0.0f32; 3];
            to_v3(
                out_v3.as_mut_ptr() as *mut c_void,
                (&mut sum as *mut AbiVariant) as *mut c_void,
            );
            assert_eq!(out_v3, [4.0, 2.0, 6.0]);

            // Builtin method dispatch (`Vector3::length` on va -> 3.0)
            let m_len = AbiStringName::new("length");
            let mut len_ret = AbiVariant::new(IrValue::Nil);
            let mut err = GDExtensionCallError::default();
            gdext_variant_call(
                (&mut va as *mut AbiVariant) as *mut c_void,
                (&m_len as *const AbiStringName) as *const c_void,
                core::ptr::null(),
                0,
                (&mut len_ret as *mut AbiVariant) as *mut c_void,
                &mut err,
            );
            assert_eq!(err.error, GDExtensionCallErrorType::Ok);
            assert_eq!(len_ret.to_ir_value(), IrValue::F64(3.0));

            // Named component read/write (`va.y = 5.0`)
            let prop_y = AbiStringName::new("y");
            let val_5 = AbiVariant::new(IrValue::F64(5.0));
            gdext_variant_set_named(
                (&mut va as *mut AbiVariant) as *mut c_void,
                (&prop_y as *const AbiStringName) as *const c_void,
                (&val_5 as *const AbiVariant) as *const c_void,
                &mut valid,
            );
            assert_eq!(valid, 1);
            assert_eq!(va.to_ir_value(), IrValue::Vec3([1.0, 5.0, 2.0]));

            gdext_variant_destroy((&mut va as *mut AbiVariant) as *mut c_void);
            gdext_variant_destroy((&mut vb as *mut AbiVariant) as *mut c_void);
            gdext_variant_destroy((&mut sum as *mut AbiVariant) as *mut c_void);
            gdext_variant_destroy((&mut len_ret as *mut AbiVariant) as *mut c_void);
        }
    }

    #[test]
    fn test_c_abi_servers_rendering_physics_navigation_roundtrip() {
        use std::ffi::CString;
        // SAFETY: Valid C-ABI server proc lookups and POD arguments.
        unsafe {
            assert!(supported_proc_names().len() >= 140);
            for singleton in [
                "RenderingServer",
                "PhysicsServer3D",
                "NavigationServer3D",
                "AudioServer",
                "XRServer",
            ] {
                let sn = AbiStringName::new(singleton);
                assert!(
                    !gdext_global_get_singleton(
                        (&sn as *const AbiStringName) as *const core::ffi::c_void
                    )
                    .is_null(),
                    "singleton {singleton} must resolve"
                );
            }
            for proc_name in [
                "rendering_server_viewport_create",
                "physics_server_3d_space_create",
                "navigation_server_3d_map_get_path",
            ] {
                let cname = CString::new(proc_name).unwrap();
                assert!(gdext_get_proc_address(cname.as_ptr()).is_some());
            }

            // RenderingServer roundtrip
            let vp = gdext_rendering_server_viewport_create();
            let cam = gdext_rendering_server_camera_create();
            let mesh = gdext_rendering_server_mesh_create();
            let inst = gdext_rendering_server_instance_create();
            gdext_rendering_server_viewport_set_size(vp, 1280, 720);
            gdext_rendering_server_viewport_attach_camera(vp, cam);
            gdext_rendering_server_instance_set_base(inst, mesh);
            assert!(gdext_rendering_server_free_rid(inst) != 0);
            assert!(gdext_rendering_server_free_rid(vp) != 0);

            // PhysicsServer3D roundtrip
            let space = gdext_physics_server_3d_space_create();
            gdext_physics_server_3d_space_set_active(space, 1);
            let shape = gdext_physics_server_3d_box_shape_create(&[1.0f32, 1.0, 1.0]);
            let body = gdext_physics_server_3d_body_create();
            gdext_physics_server_3d_body_set_space(body, space);
            gdext_physics_server_3d_body_set_mode(body, 2); // Rigid
            gdext_physics_server_3d_body_add_shape(body, shape);
            gdext_physics_server_3d_body_set_position(body, &[0.0f32, 2.0, 0.0]);
            gdext_physics_server_3d_body_apply_central_impulse(body, &[5.0f32, 0.0, 0.0]);
            gdext_physics_server_3d_space_step(space, 0.1);
            let mut pos = [0.0f32; 3];
            assert!(gdext_physics_server_3d_body_get_position(body, &mut pos) != 0);
            assert!(
                pos[0] > 0.0,
                "expected positive impulse motion along X, got {pos:?}"
            );

            let mut hit_pos = [0.0f32; 3];
            let mut hit_norm = [0.0f32; 3];
            let mut hit_rid = 0u64;
            let hit = gdext_physics_server_3d_space_intersect_ray(
                space,
                &[0.5f32, 10.0, 0.0],
                &[0.5f32, -10.0, 0.0],
                u32::MAX,
                &mut hit_pos,
                &mut hit_norm,
                &mut hit_rid,
            );
            assert_eq!(hit, 1);
            assert_eq!(hit_rid, body);
            assert!(gdext_physics_server_3d_free_rid(body) != 0);
            assert!(gdext_physics_server_3d_free_rid(space) != 0);

            // NavigationServer3D roundtrip
            let map = gdext_navigation_server_3d_map_create();
            gdext_navigation_server_3d_map_set_active(map, 1);
            let region = gdext_navigation_server_3d_region_create();
            gdext_navigation_server_3d_region_set_map(region, map);
            let tri = [[0.0f32, 0.0, 0.0], [10.0, 0.0, 0.0], [0.0, 0.0, 10.0]];
            assert_eq!(
                gdext_navigation_server_3d_region_add_polygon(region, tri.as_ptr(), 3),
                0
            );

            // Also verify dynamic singleton MethodBind invocation on RenderingServer:
            let rs_sn = AbiStringName::new("RenderingServer");
            let rs_obj = gdext_global_get_singleton(
                (&rs_sn as *const AbiStringName) as *const core::ffi::c_void,
            );
            let vp_create = AbiStringName::new("viewport_create");
            let rs_bind = gdext_classdb_get_method_bind(
                (&rs_sn as *const AbiStringName) as *const core::ffi::c_void,
                (&vp_create as *const AbiStringName) as *const core::ffi::c_void,
                0,
            );
            let mut rs_ret = AbiVariant::new(IrValue::Nil);
            let mut rs_err = GDExtensionCallError::default();
            gdext_object_method_bind_call(
                rs_bind,
                rs_obj,
                core::ptr::null(),
                0,
                (&mut rs_ret as *mut AbiVariant) as *mut core::ffi::c_void,
                &mut rs_err,
            );
            assert_eq!(rs_err.error, GDExtensionCallErrorType::Ok);
            assert!(matches!(rs_ret.to_ir_value(), IrValue::I64(rid) if rid > 0));

            let mut path_buf = [[0.0f32; 3]; 10];
            let wp_count = gdext_navigation_server_3d_map_get_path(
                map,
                &[1.0f32, 0.0, 1.0],
                &[4.0f32, 0.0, 2.0],
                path_buf.as_mut_ptr(),
                10,
            );
            assert!(wp_count >= 2);

            let agent = gdext_navigation_server_3d_agent_create();
            gdext_navigation_server_3d_agent_set_map(agent, map);
            gdext_navigation_server_3d_agent_set_position(agent, &[1.0f32, 0.0, 1.0]);
            gdext_navigation_server_3d_agent_set_velocity(agent, &[2.0f32, 0.0, 0.0]);
            gdext_navigation_server_3d_map_step(map, 0.5);
            let mut apos = [0.0f32; 3];
            assert_eq!(
                gdext_navigation_server_3d_agent_get_position(agent, &mut apos),
                1
            );
            assert!((apos[0] - 2.0).abs() < 1e-4);
            assert!(gdext_navigation_server_3d_free_rid(agent) != 0);
            assert!(gdext_navigation_server_3d_free_rid(map) != 0);
        }
    }

    #[test]
    fn test_host_property_roundtrip_diagnostics_and_unload() {
        let _sample = SKATE_SAMPLE.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        let mut host = GdExtensionHost::new();
        host.load_plugin_from_entry_with_path(
            "skate_path_plugin",
            "res://addons/skate/libskate.dylib",
            sample_rust_gdextension_entry,
        )
        .expect("plugin load with path must succeed");
        host.initialize_all();

        let id = host.instantiate_class("SkatePhysicsExtensionNode").unwrap();
        host.set_property(id, "board_mass", IrValue::F64(4.5))
            .unwrap();
        assert_eq!(
            host.get_property(id, "board_mass").unwrap(),
            IrValue::F64(4.5)
        );

        let msg = std::ffi::CString::new("test diag").unwrap();
        let detail = std::ffi::CString::new("detail line").unwrap();
        // SAFETY: Valid null-terminated static test strings.
        unsafe {
            gdext_print_error_with_message(
                msg.as_ptr(),
                detail.as_ptr(),
                core::ptr::null(),
                core::ptr::null(),
                42,
                0,
            );
        }
        assert!(
            host.diagnostics()
                .iter()
                .any(|d| d.description == "test diag" && d.line == 42)
        );

        host.free_instance(id).unwrap();
        host.unload_plugin("skate_path_plugin").unwrap();
    }

    #[repr(C, align(8))]
    struct CanarySlot<const N: usize> {
        head: [u8; 16],
        slot: [u8; N],
        tail: [u8; 16],
    }

    impl<const N: usize> CanarySlot<N> {
        fn new_poisoned() -> Self {
            Self {
                head: [0xAA; 16],
                slot: [0x55; N],
                tail: [0xAA; 16],
            }
        }

        fn as_mut_ptr(&mut self) -> *mut core::ffi::c_void {
            self.slot.as_mut_ptr() as *mut core::ffi::c_void
        }

        fn as_ptr(&self) -> *const core::ffi::c_void {
            self.slot.as_ptr() as *const core::ffi::c_void
        }

        fn assert_canaries_intact(&self, label: &str) {
            assert_eq!(
                self.head, [0xAA; 16],
                "{label}: leading canary bytes corrupted (stack underflow)"
            );
            assert_eq!(
                self.tail, [0xAA; 16],
                "{label}: trailing canary bytes corrupted (stack overflow)"
            );
        }
    }

    #[test]
    fn test_c_abi_exact_layout_sizes_and_alignments() {
        const { assert!(std::mem::size_of::<AbiString>() == 8) };
        const { assert!(std::mem::align_of::<AbiString>() == 8) };
        const { assert!(std::mem::size_of::<AbiStringName>() == 8) };
        const { assert!(std::mem::align_of::<AbiStringName>() == 8) };
        const { assert!(std::mem::size_of::<AbiVariant>() == 24) };
        const { assert!(std::mem::align_of::<AbiVariant>() == 8) };

        assert_eq!(std::mem::size_of::<AbiString>(), 8);
        assert_eq!(std::mem::size_of::<AbiStringName>(), 8);
        assert_eq!(std::mem::size_of::<AbiVariant>(), 24);
        assert_eq!(std::mem::size_of::<AbiNodePath>(), 8);
        assert_eq!(std::mem::size_of::<AbiArray>(), 8);
        assert_eq!(std::mem::size_of::<AbiDictionary>(), 8);
        assert_eq!(std::mem::size_of::<AbiPackedByteArray>(), 16);
        assert_eq!(std::mem::size_of::<AbiPackedStringArray>(), 16);
        assert_eq!(std::mem::size_of::<AbiCallable>(), 16);
    }

    #[test]
    fn test_stack_canary_8b_string_and_string_name_roundtrip() {
        let mut s_slot = CanarySlot::<8>::new_poisoned();
        let mut sn_slot = CanarySlot::<8>::new_poisoned();
        let mut np_slot = CanarySlot::<8>::new_poisoned();
        let mut arr_slot = CanarySlot::<8>::new_poisoned();
        let mut dict_slot = CanarySlot::<8>::new_poisoned();
        let mut pba_slot = CanarySlot::<16>::new_poisoned();
        let mut psa_slot = CanarySlot::<16>::new_poisoned();
        let mut call_slot = CanarySlot::<16>::new_poisoned();

        // SAFETY: Each CanarySlot provides properly 8-byte-aligned caller-sized storage matching
        // Godot 4.4 C ABI (`String`/`StringName`/`NodePath`/`Array`/`Dictionary` = 8B,
        // `Packed*Array`/`Callable` = 16B).
        unsafe {
            gdext_string_new_with_utf8_chars(s_slot.as_mut_ptr(), c"kintsugi_8b_string".as_ptr());
            s_slot.assert_canaries_intact("AbiString after utf8 ctor");

            let mut out = [0u8; 64];
            let len = gdext_string_to_utf8_chars(
                s_slot.as_ptr(),
                out.as_mut_ptr() as *mut c_char,
                out.len() as GDExtensionInt,
            );
            assert_eq!(len, 18);
            assert_eq!(&out[..18], b"kintsugi_8b_string");

            // Double-destroy and null-destroy must be idempotent and safe.
            gdext_string_destroy(s_slot.as_mut_ptr());
            gdext_string_destroy(s_slot.as_mut_ptr());
            gdext_string_destroy(core::ptr::null_mut());
            s_slot.assert_canaries_intact("AbiString after double destroy");

            gdext_string_name_new_with_utf8_chars(sn_slot.as_mut_ptr(), c"AudioFrame".as_ptr());
            sn_slot.assert_canaries_intact("AbiStringName after utf8 ctor");
            assert_eq!(gdext_get_native_struct_size(sn_slot.as_ptr()), 8);
            gdext_string_name_destroy(sn_slot.as_mut_ptr());
            gdext_string_name_destroy(sn_slot.as_mut_ptr());
            gdext_string_name_destroy(core::ptr::null_mut());
            sn_slot.assert_canaries_intact("AbiStringName after double destroy");

            gdext_node_path_new_with_utf8_chars(np_slot.as_mut_ptr(), c"/root/Main".as_ptr());
            np_slot.assert_canaries_intact("AbiNodePath after ctor");
            gdext_node_path_destroy(np_slot.as_mut_ptr());
            gdext_node_path_destroy(np_slot.as_mut_ptr());
            np_slot.assert_canaries_intact("AbiNodePath after double destroy");

            gdext_array_new(arr_slot.as_mut_ptr());
            assert_eq!(gdext_array_size(arr_slot.as_ptr()), 0);
            arr_slot.assert_canaries_intact("AbiArray after new");
            gdext_array_destroy(arr_slot.as_mut_ptr());
            gdext_array_destroy(arr_slot.as_mut_ptr());
            arr_slot.assert_canaries_intact("AbiArray after double destroy");

            gdext_dictionary_new(dict_slot.as_mut_ptr());
            assert_eq!(gdext_dictionary_size(dict_slot.as_ptr()), 0);
            dict_slot.assert_canaries_intact("AbiDictionary after new");
            gdext_dictionary_destroy(dict_slot.as_mut_ptr());
            gdext_dictionary_destroy(dict_slot.as_mut_ptr());
            dict_slot.assert_canaries_intact("AbiDictionary after double destroy");

            gdext_packed_byte_array_new(pba_slot.as_mut_ptr());
            assert_eq!(gdext_packed_byte_array_size(pba_slot.as_ptr()), 0);
            pba_slot.assert_canaries_intact("AbiPackedByteArray after new");
            gdext_packed_byte_array_destroy(pba_slot.as_mut_ptr());
            gdext_packed_byte_array_destroy(pba_slot.as_mut_ptr());
            pba_slot.assert_canaries_intact("AbiPackedByteArray after double destroy");

            gdext_packed_string_array_new(psa_slot.as_mut_ptr());
            assert_eq!(gdext_packed_string_array_size(psa_slot.as_ptr()), 0);
            psa_slot.assert_canaries_intact("AbiPackedStringArray after new");
            gdext_packed_string_array_destroy(psa_slot.as_mut_ptr());
            gdext_packed_string_array_destroy(psa_slot.as_mut_ptr());
            psa_slot.assert_canaries_intact("AbiPackedStringArray after double destroy");

            let info = GDExtensionCallableCustomInfo2 {
                callable_userdata: 0x1234_usize as *mut core::ffi::c_void,
                object_id: 99,
                ..Default::default()
            };
            gdext_callable_custom_create2(call_slot.as_mut_ptr(), &info);
            call_slot.assert_canaries_intact("AbiCallable after create2");
            assert_eq!(
                gdext_callable_custom_get_userdata(call_slot.as_ptr(), core::ptr::null_mut()),
                0x1234_usize as *mut core::ffi::c_void
            );
        }
    }

    #[test]
    fn test_stack_canary_24b_variant_inline_and_boxed_roundtrip() {
        let mut v_inline = CanarySlot::<24>::new_poisoned();
        let mut v_boxed = CanarySlot::<24>::new_poisoned();
        let mut v_copy = CanarySlot::<24>::new_poisoned();
        let mut s_in = CanarySlot::<8>::new_poisoned();
        let mut s_out = CanarySlot::<8>::new_poisoned();
        let mut s_type = CanarySlot::<8>::new_poisoned();

        // SAFETY: All CanarySlots provide exact Godot 4.4 C-ABI 24B Variant and 8B String slots.
        unsafe {
            // 1. Inline variant lifecycle (Nil -> destroy -> Int -> Vector3)
            gdext_variant_new_nil(v_inline.as_mut_ptr());
            v_inline.assert_canaries_intact("AbiVariant Nil");
            assert_eq!(
                gdext_variant_get_type(v_inline.as_ptr()),
                GDExtensionVariantType::Nil
            );
            gdext_variant_destroy(v_inline.as_mut_ptr());

            gdext_variant_from_int(v_inline.as_mut_ptr(), -123_456);
            v_inline.assert_canaries_intact("AbiVariant Int");
            let mut out_i: GDExtensionInt = 0;
            gdext_int_from_variant(&mut out_i, v_inline.as_ptr());
            assert_eq!(out_i, -123_456);
            gdext_variant_destroy(v_inline.as_mut_ptr());
            gdext_variant_destroy(v_inline.as_mut_ptr());
            v_inline.assert_canaries_intact("AbiVariant Int double destroy");

            // 2. Boxed String variant lifecycle + independent deep copy + double-destroy safety
            gdext_string_new_with_utf8_chars(
                s_in.as_mut_ptr(),
                c"boxed_variant_payload_must_not_smash_stack".as_ptr(),
            );
            gdext_variant_from_string(v_boxed.as_mut_ptr(), s_in.as_mut_ptr());
            s_in.assert_canaries_intact("input AbiString");
            v_boxed.assert_canaries_intact("boxed AbiVariant String");
            assert_eq!(
                gdext_variant_get_type(v_boxed.as_ptr()),
                GDExtensionVariantType::String
            );

            gdext_variant_new_copy(v_copy.as_mut_ptr(), v_boxed.as_ptr());
            v_copy.assert_canaries_intact("copied boxed AbiVariant");
            // Self-copy must be a no-op and preserve the boxed payload.
            gdext_variant_new_copy(v_copy.as_mut_ptr(), v_copy.as_ptr());
            assert_eq!(gdext_variant_hash_compare(v_boxed.as_ptr(), v_copy.as_ptr()), 1);

            // Destroy original twice + destroy input string; copy must remain intact.
            gdext_variant_destroy(v_boxed.as_mut_ptr());
            gdext_variant_destroy(v_boxed.as_mut_ptr());
            gdext_variant_destroy(core::ptr::null_mut());
            gdext_string_destroy(s_in.as_mut_ptr());
            v_boxed.assert_canaries_intact("destroyed boxed AbiVariant");

            gdext_string_from_variant(s_out.as_mut_ptr(), v_copy.as_mut_ptr());
            s_out.assert_canaries_intact("extracted AbiString from copy");
            let mut buf = [0u8; 64];
            let n = gdext_string_to_utf8_chars(
                s_out.as_ptr(),
                buf.as_mut_ptr() as *mut c_char,
                buf.len() as GDExtensionInt,
            );
            assert_eq!(
                &buf[..n as usize],
                b"boxed_variant_payload_must_not_smash_stack"
            );

            gdext_variant_get_type_name(GDExtensionVariantType::String, s_type.as_mut_ptr());
            s_type.assert_canaries_intact("variant_get_type_name 8B slot");

            gdext_string_destroy(s_type.as_mut_ptr());
            gdext_string_destroy(s_out.as_mut_ptr());
            gdext_variant_destroy(v_copy.as_mut_ptr());
            gdext_variant_destroy(v_copy.as_mut_ptr());
            v_copy.assert_canaries_intact("destroyed copied AbiVariant");
        }
    }

    #[test]
    fn test_mem_alloc_and_realloc_overflow_guards() {
        // SAFETY: Testing overflow/invalid-size rejection and valid realloc fallback.
        unsafe {
            assert!(gdext_mem_alloc(0).is_null());
            assert!(gdext_mem_alloc(usize::MAX).is_null());
            assert!(gdext_mem_alloc(usize::MAX - 8).is_null());
            assert!(gdext_mem_alloc(usize::MAX - 15).is_null());
            assert!(gdext_mem_alloc(usize::MAX - 16).is_null());
            assert!(gdext_mem_alloc(isize::MAX as usize).is_null());
            assert!(gdext_mem_alloc2(usize::MAX - 8, 1).is_null());
            assert!(gdext_mem_realloc(core::ptr::null_mut(), usize::MAX).is_null());
            assert!(gdext_mem_realloc(core::ptr::null_mut(), usize::MAX - 8).is_null());

            let ptr = gdext_mem_alloc(32);
            assert!(!ptr.is_null());
            std::slice::from_raw_parts_mut(ptr as *mut u8, 32).fill(0x5A);

            // Failed overflowing realloc must return null and leave original allocation intact.
            assert!(gdext_mem_realloc(ptr, usize::MAX - 8).is_null());
            assert!(gdext_mem_realloc(ptr, usize::MAX).is_null());
            assert!(
                std::slice::from_raw_parts(ptr as *const u8, 32)
                    .iter()
                    .all(|&b| b == 0x5A)
            );

            gdext_mem_free(ptr);
            gdext_mem_free(core::ptr::null_mut());
        }
    }

    #[test]
    fn test_extern_c_panic_and_aliasing_guards() {
        // SAFETY: Exercising hostile edge cases across extern "C" entrypoints without unwinding.
        unsafe {
            // 1. i64::MIN / -1 and i64::MIN % -1 must not panic across FFI.
            let min_var = AbiVariant::new(IrValue::I64(i64::MIN));
            let neg_one = AbiVariant::new(IrValue::I64(-1));
            let mut out = CanarySlot::<24>::new_poisoned();
            let mut valid = 1u8;

            gdext_variant_evaluate(
                GDExtensionVariantOperator::Divide as u32,
                (&min_var as *const AbiVariant) as GDExtensionConstVariantPtr,
                (&neg_one as *const AbiVariant) as GDExtensionConstVariantPtr,
                out.as_mut_ptr(),
                &mut valid,
            );
            assert_eq!(valid, 0);
            out.assert_canaries_intact("Divide overflow out");
            gdext_variant_destroy(out.as_mut_ptr());

            valid = 1;
            gdext_variant_evaluate(
                GDExtensionVariantOperator::Module as u32,
                (&min_var as *const AbiVariant) as GDExtensionConstVariantPtr,
                (&neg_one as *const AbiVariant) as GDExtensionConstVariantPtr,
                out.as_mut_ptr(),
                &mut valid,
            );
            assert_eq!(valid, 0);
            out.assert_canaries_intact("Module overflow out");
            gdext_variant_destroy(out.as_mut_ptr());

            // 2. Indexed access with i64::MIN must report OOB without overflow/panic.
            let mut arr_var = AbiVariant::new(IrValue::Array(vec![IrValue::I64(10)]));
            let mut oob = 0u8;
            valid = 1;
            gdext_variant_get_indexed(
                (&arr_var as *const AbiVariant) as GDExtensionConstVariantPtr,
                i64::MIN,
                out.as_mut_ptr(),
                &mut valid,
                &mut oob,
            );
            assert_eq!(valid, 0);
            assert_eq!(oob, 1);
            gdext_variant_destroy(out.as_mut_ptr());

            oob = 0;
            valid = 1;
            gdext_variant_set_indexed(
                (&mut arr_var as *mut AbiVariant) as GDExtensionVariantPtr,
                i64::MIN,
                (&neg_one as *const AbiVariant) as GDExtensionConstVariantPtr,
                &mut valid,
                &mut oob,
            );
            assert_eq!(valid, 0);
            assert_eq!(oob, 1);

            // 3. Negative / huge lengths to utf8_chars_and_len must not panic.
            let mut s_slot = CanarySlot::<8>::new_poisoned();
            gdext_string_new_with_utf8_chars_and_len(s_slot.as_mut_ptr(), c"abc".as_ptr(), -5);
            assert_eq!(
                gdext_string_to_utf8_chars(s_slot.as_ptr(), core::ptr::null_mut(), 0),
                0
            );
            gdext_string_destroy(s_slot.as_mut_ptr());
            s_slot.assert_canaries_intact("negative len string");

            // 4. Shared-reference gdext_variant_get_named must read without mutable aliasing.
            let v3 = AbiVariant::new(IrValue::Vec3([3.0, 4.0, 5.0]));
            let key_z = AbiStringName::new("z");
            let mut z_out = CanarySlot::<24>::new_poisoned();
            valid = 0;
            gdext_variant_get_named(
                (&v3 as *const AbiVariant) as GDExtensionConstVariantPtr,
                (&key_z as *const AbiStringName) as GDExtensionConstStringNamePtr,
                z_out.as_mut_ptr(),
                &mut valid,
            );
            assert_eq!(valid, 1);
            let mut z_f = 0.0f64;
            gdext_float_from_variant(&mut z_f, z_out.as_ptr());
            assert!((z_f - 5.0).abs() < 1e-6);
            z_out.assert_canaries_intact("get_named z out");
            gdext_variant_destroy(z_out.as_mut_ptr());

            // 5. Self-aliasing FFI mutations & calls (must not create simultaneous &mut + & UB):
            // 5a. vec.dot(vec) where p_args[0] == p_self
            let mut v_self = AbiVariant::new(IrValue::Vec3([3.0, 4.0, 0.0]));
            let v_self_ptr = (&mut v_self as *mut AbiVariant) as GDExtensionVariantPtr;
            let dot_args = [v_self_ptr as GDExtensionConstVariantPtr];
            let m_dot = AbiStringName::new("dot");
            let mut dot_out = CanarySlot::<24>::new_poisoned();
            let mut call_err = GDExtensionCallError::default();
            gdext_variant_call(
                v_self_ptr,
                (&m_dot as *const AbiStringName) as GDExtensionConstStringNamePtr,
                dot_args.as_ptr(),
                1,
                dot_out.as_mut_ptr(),
                &mut call_err,
            );
            assert_eq!(call_err.error, GDExtensionCallErrorType::Ok);
            let mut dot_val = 0.0f64;
            gdext_float_from_variant(&mut dot_val, dot_out.as_ptr());
            assert!((dot_val - 25.0).abs() < 1e-6);
            dot_out.assert_canaries_intact("self-alias vec.dot(vec)");
            gdext_variant_destroy(dot_out.as_mut_ptr());

            // 5b. arr.push_back(arr) where p_args[0] == p_self
            let mut arr_self = AbiVariant::new(IrValue::Array(vec![IrValue::I64(1)]));
            let arr_self_ptr = (&mut arr_self as *mut AbiVariant) as GDExtensionVariantPtr;
            let push_args = [arr_self_ptr as GDExtensionConstVariantPtr];
            let m_push = AbiStringName::new("push_back");
            let mut push_out = CanarySlot::<24>::new_poisoned();
            gdext_variant_call(
                arr_self_ptr,
                (&m_push as *const AbiStringName) as GDExtensionConstStringNamePtr,
                push_args.as_ptr(),
                1,
                push_out.as_mut_ptr(),
                &mut call_err,
            );
            assert_eq!(call_err.error, GDExtensionCallErrorType::Ok);
            push_out.assert_canaries_intact("self-alias arr.push_back(arr)");
            gdext_variant_destroy(push_out.as_mut_ptr());
            assert_eq!(
                arr_self.to_ir_value(),
                IrValue::Array(vec![IrValue::I64(1), IrValue::Array(vec![IrValue::I64(1)])])
            );

            // 5c. arr[0] = arr where p_value == p_self
            let mut arr_idx = AbiVariant::new(IrValue::Array(vec![IrValue::I64(7)]));
            let arr_idx_ptr = (&mut arr_idx as *mut AbiVariant) as GDExtensionVariantPtr;
            valid = 0;
            oob = 1;
            gdext_variant_set_indexed(
                arr_idx_ptr,
                0,
                arr_idx_ptr as GDExtensionConstVariantPtr,
                &mut valid,
                &mut oob,
            );
            assert_eq!(valid, 1);
            assert_eq!(oob, 0);
            assert_eq!(
                arr_idx.to_ir_value(),
                IrValue::Array(vec![IrValue::Array(vec![IrValue::I64(7)])])
            );

            // 5d. dict["k"] = dict where p_value == p_self
            let mut dict_k = AbiVariant::new(IrValue::Map(std::collections::BTreeMap::from([(
                "seed".to_string(),
                IrValue::I64(9),
            )])));
            let dict_k_ptr = (&mut dict_k as *mut AbiVariant) as GDExtensionVariantPtr;
            let key_k_var = AbiVariant::new(IrValue::String("k".to_string()));
            valid = 0;
            gdext_variant_set_keyed(
                dict_k_ptr,
                (&key_k_var as *const AbiVariant) as GDExtensionConstVariantPtr,
                dict_k_ptr as GDExtensionConstVariantPtr,
                &mut valid,
            );
            assert_eq!(valid, 1);
            assert!(matches!(
                dict_k.to_ir_value(),
                IrValue::Map(ref m) if matches!(m.get("k"), Some(IrValue::Map(inner)) if inner.get("seed") == Some(&IrValue::I64(9)))
            ));

            // 5e. dict.k = dict where p_value == p_self
            let mut dict_named = AbiVariant::new(IrValue::Map(std::collections::BTreeMap::from([(
                "seed".to_string(),
                IrValue::I64(11),
            )])));
            let dict_named_ptr = (&mut dict_named as *mut AbiVariant) as GDExtensionVariantPtr;
            let key_k_sn = AbiStringName::new("k");
            valid = 0;
            gdext_variant_set_named(
                dict_named_ptr,
                (&key_k_sn as *const AbiStringName) as GDExtensionConstStringNamePtr,
                dict_named_ptr as GDExtensionConstVariantPtr,
                &mut valid,
            );
            assert_eq!(valid, 1);
            assert!(matches!(
                dict_named.to_ir_value(),
                IrValue::Map(ref m) if matches!(m.get("k"), Some(IrValue::Map(inner)) if inner.get("seed") == Some(&IrValue::I64(11)))
            ));
        }
    }
}
