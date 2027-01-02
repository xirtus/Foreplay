//! Godot 4.4 `GDExtensionHost` runtime bridge and plugin lifecycle manager.
//!
//! Orchestrates plugin loading, multi-level initialization (`Core -> Servers -> Scene -> Editor`),
//! automatic ClassDB synchronization, and runtime C-ABI method dispatching.

use crate::c_abi::{
    AbiStringName, AbiVariant, DiagnosticEntry, GDExtensionBool, GDExtensionCallError,
    GDExtensionCallErrorType, GDExtensionClassCreationInfo3, GDExtensionClassInstancePtr,
    GDExtensionClassLibraryPtr, GDExtensionClassMethodInfo, GDExtensionConstStringNamePtr,
    GDExtensionConstTypePtr, GDExtensionConstVariantPtr, GDExtensionInitialization,
    GDExtensionInitializationLevel, GDExtensionInt, GDExtensionInterfaceGetProcAddress,
    GDExtensionObjectPtr, GDExtensionPropertyInfo, GDExtensionTypePtr, GDExtensionVariantPtr,
    GDExtensionVariantType, access_registry, gdext_float_from_variant, gdext_get_proc_address,
    gdext_variant_from_float,
};
use foreplay_core::classdb::{ClassDb, ClassInfo};
use foreplay_ir::IrValue;
use std::collections::HashMap;
use std::ffi::{c_char, c_void};
use std::sync::atomic::{AtomicUsize, Ordering};
use thiserror::Error;

/// Process-global allocator for GDExtension library keys stored in the global registry.
static NEXT_LIBRARY_KEY: AtomicUsize = AtomicUsize::new(0x1000);

fn alloc_library_key() -> usize {
    NEXT_LIBRARY_KEY
        .fetch_update(Ordering::Relaxed, Ordering::Relaxed, |cur| {
            let next = cur.wrapping_add(0x100);
            Some(if next < 0x1000 { 0x1000 } else { next })
        })
        .unwrap_or_else(|x| x)
}

/// Errors produced during GDExtension host operations or method dispatches.
#[derive(Debug, Error, Clone, PartialEq, Eq)]
pub enum GdExtError {
    #[error("plugin initialization returned false: {0}")]
    PluginInitFailed(String),
    #[error("class not found: {0}")]
    ClassNotFound(String),
    #[error("method not found: {0}")]
    MethodNotFound(String),
    #[error("instance not found: {0}")]
    InstanceNotFound(u64),
    #[error("call error during extension execution: {0}")]
    CallError(String),
    #[error("invalid argument: {0}")]
    InvalidArgument(String),
}

/// Dynamic plugin entry point function pointer matching Godot 4.4 C-ABI.
pub type GDExtensionInitializationFunction = unsafe extern "C" fn(
    p_get_proc_address: GDExtensionInterfaceGetProcAddress,
    p_library: GDExtensionClassLibraryPtr,
    r_initialization: *mut GDExtensionInitialization,
) -> GDExtensionBool;

/// Tracks a loaded GDExtension plugin.
#[derive(Debug)]
pub struct GdExtensionPlugin {
    pub name: String,
    pub initialization: GDExtensionInitialization,
    pub current_level: Option<GDExtensionInitializationLevel>,
}

/// Tracks an instantiated extension object instance.
#[derive(Debug)]
pub struct GdExtensionInstance {
    pub instance_id: u64,
    pub class_name: String,
    pub instance_ptr: GDExtensionClassInstancePtr,
    pub userdata: *mut c_void,
    pub properties: HashMap<String, IrValue>,
}

// SAFETY: Instance pointers are managed by host lifecycle and confined to host execution.
unsafe impl Send for GdExtensionInstance {}
// SAFETY: Instance pointers are managed by host lifecycle and protected by host borrowing.
unsafe impl Sync for GdExtensionInstance {}

/// Central runtime host for Godot 4.4 GDExtensions.
#[derive(Debug)]
pub struct GdExtensionHost {
    pub class_db: ClassDb,
    pub plugins: HashMap<String, GdExtensionPlugin>,
    pub instances: HashMap<u64, GdExtensionInstance>,
    next_instance_id: u64,
    plugin_library_keys: HashMap<String, usize>,
}

impl Default for GdExtensionHost {
    fn default() -> Self {
        Self {
            class_db: ClassDb::global_godot44().clone(),
            plugins: HashMap::new(),
            instances: HashMap::new(),
            next_instance_id: 1,
            plugin_library_keys: HashMap::new(),
        }
    }
}

impl Drop for GdExtensionHost {
    fn drop(&mut self) {
        if self.plugin_library_keys.is_empty() {
            return;
        }
        let own_keys: Vec<usize> = self.plugin_library_keys.drain().map(|(_, k)| k).collect();
        // Destroy live instances belonging to this host's classes BEFORE unregistering those classes
        // from the global registry so `free_instance_func` resolves and runs without leaking.
        let owned_classes: Vec<String> = access_registry(|reg| {
            reg.classes
                .iter()
                .filter_map(|(cname, cls)| {
                    if own_keys.contains(&cls.library_key) {
                        Some(cname.clone())
                    } else {
                        None
                    }
                })
                .collect()
        });
        let mut ids_to_free: Vec<u64> = self
            .instances
            .iter()
            .filter_map(|(&id, inst)| {
                if owned_classes.contains(&inst.class_name) {
                    Some(id)
                } else {
                    None
                }
            })
            .collect();
        ids_to_free.sort_unstable_by(|a, b| b.cmp(a));
        for id in ids_to_free {
            let _ = self.free_instance(id);
        }

        access_registry(|reg| {
            for key in &own_keys {
                reg.library_paths.remove(key);
            }
            reg.classes
                .retain(|_, cls| !own_keys.contains(&cls.library_key));
        });
    }
}

impl GdExtensionHost {
    /// Creates a new `GdExtensionHost` pre-populated with canonical Godot 4.4 classes.
    pub fn new() -> Self {
        Self::default()
    }

    /// Loads a plugin directly from an entry point function.
    pub fn load_plugin_from_entry(
        &mut self,
        name: impl Into<String>,
        entry_func: GDExtensionInitializationFunction,
    ) -> Result<(), GdExtError> {
        self.load_plugin_from_entry_with_path(name, "", entry_func)
    }

    /// Loads a plugin from an entry point function while recording its library path for `get_library_path`.
    pub fn load_plugin_from_entry_with_path(
        &mut self,
        name: impl Into<String>,
        library_path: impl Into<String>,
        entry_func: GDExtensionInitializationFunction,
    ) -> Result<(), GdExtError> {
        let name_str = name.into();
        let path_str = library_path.into();
        let mut init = GDExtensionInitialization::default();
        let library_key = alloc_library_key();
        let library_ptr = library_key as GDExtensionClassLibraryPtr;

        access_registry(|reg| {
            reg.library_paths.insert(library_key, path_str);
        });

        // SAFETY: Calling entry_func with real gdext_get_proc_address and valid pointer to init struct.
        let ok = unsafe { entry_func(gdext_get_proc_address, library_ptr, &mut init) };
        if ok == 0 {
            access_registry(|reg| {
                reg.library_paths.remove(&library_key);
            });
            return Err(GdExtError::PluginInitFailed(name_str));
        }

        self.plugin_library_keys
            .insert(name_str.clone(), library_key);
        self.plugins.insert(
            name_str.clone(),
            GdExtensionPlugin {
                name: name_str,
                initialization: init,
                current_level: None,
            },
        );

        Ok(())
    }

    /// Unloads a plugin by destroying all live instances of its classes first, then running
    /// reverse deinitialization callbacks, and finally unregistering its classes and library path.
    pub fn unload_plugin(&mut self, name: &str) -> Result<(), GdExtError> {
        let plugin = self
            .plugins
            .remove(name)
            .ok_or_else(|| GdExtError::ClassNotFound(name.to_string()))?;
        let lib_key = self.plugin_library_keys.remove(name);

        // 1. Reclaim every live instance belonging to this plugin's classes BEFORE running
        //    plugin deinitialization or unregistering classes from the registry, so each
        //    instance's `free_instance_func` resolves and runs against live class/plugin state.
        if let Some(lib_key) = lib_key {
            let owned_classes: Vec<String> = access_registry(|reg| {
                reg.classes
                    .iter()
                    .filter_map(|(cname, cls)| {
                        if cls.library_key == lib_key {
                            Some(cname.clone())
                        } else {
                            None
                        }
                    })
                    .collect()
            });
            let mut ids_to_free: Vec<u64> = self
                .instances
                .iter()
                .filter_map(|(&id, inst)| {
                    if owned_classes.contains(&inst.class_name) {
                        Some(id)
                    } else {
                        None
                    }
                })
                .collect();
            // Deterministic LIFO teardown order.
            ids_to_free.sort_unstable_by(|a, b| b.cmp(a));
            for id in ids_to_free {
                let _ = self.free_instance(id);
            }
        }

        // 2. Run reverse deinitialization sequence once no live instances remain.
        for level in [
            GDExtensionInitializationLevel::Editor,
            GDExtensionInitializationLevel::Scene,
            GDExtensionInitializationLevel::Servers,
            GDExtensionInitializationLevel::Core,
        ] {
            if level as u32 >= plugin.initialization.minimum_initialization_level as u32
                && let Some(deinit_fn) = plugin.initialization.deinitialize
            {
                // SAFETY: Calling registered plugin deinitialize callback in reverse order.
                unsafe {
                    deinit_fn(plugin.initialization.userdata, level);
                }
            }
        }

        // 3. Remove the plugin's classes and library metadata from the global registry.
        if let Some(lib_key) = lib_key {
            access_registry(|reg| {
                reg.library_paths.remove(&lib_key);
                reg.classes.retain(|_, cls| cls.library_key != lib_key);
            });
        }

        Ok(())
    }

    /// Steps a specific initialization level across all loaded plugins.
    pub fn initialize_level(&mut self, level: GDExtensionInitializationLevel) {
        for plugin in self.plugins.values_mut() {
            if level as u32 >= plugin.initialization.minimum_initialization_level as u32 {
                if let Some(init_fn) = plugin.initialization.initialize {
                    // SAFETY: Invoking plugin initialize callback with provided userdata.
                    unsafe {
                        init_fn(plugin.initialization.userdata, level);
                    }
                }
                plugin.current_level = Some(level);
            }
        }
        self.sync_classes_to_classdb();
    }

    /// Executes full initialization through all four levels in standard order:
    /// `Core -> Servers -> Scene -> Editor`.
    pub fn initialize_all(&mut self) {
        self.initialize_level(GDExtensionInitializationLevel::Core);
        self.initialize_level(GDExtensionInitializationLevel::Servers);
        self.initialize_level(GDExtensionInitializationLevel::Scene);
        self.initialize_level(GDExtensionInitializationLevel::Editor);
    }

    /// Steps a specific deinitialization level across all loaded plugins.
    pub fn deinitialize_level(&mut self, level: GDExtensionInitializationLevel) {
        for plugin in self.plugins.values_mut() {
            if let Some(deinit_fn) = plugin.initialization.deinitialize {
                // SAFETY: Invoking plugin deinitialize callback with provided userdata.
                unsafe {
                    deinit_fn(plugin.initialization.userdata, level);
                }
            }
        }
    }

    /// Executes full deinitialization in reverse order:
    /// `Editor -> Scene -> Servers -> Core`.
    pub fn deinitialize_all(&mut self) {
        self.deinitialize_level(GDExtensionInitializationLevel::Editor);
        self.deinitialize_level(GDExtensionInitializationLevel::Scene);
        self.deinitialize_level(GDExtensionInitializationLevel::Servers);
        self.deinitialize_level(GDExtensionInitializationLevel::Core);
    }

    /// Synchronizes all dynamically registered extension classes into the host's `ClassDb`.
    pub fn sync_classes_to_classdb(&mut self) {
        access_registry(|reg| {
            for class in reg.classes.values() {
                let mut info =
                    ClassInfo::new(&class.name, Some(&class.parent_name), !class.is_abstract);
                for prop_name in class.properties.keys() {
                    info = info.with_property(prop_name, IrValue::Nil);
                }
                for sig_name in class.signals.keys() {
                    info = info.with_signal(sig_name);
                }
                let _ = self.class_db.register_extension_class(info);
            }
        });
    }

    fn create_native_instance_ptr(
        class_name: &str,
    ) -> Result<(GDExtensionClassInstancePtr, *mut c_void), GdExtError> {
        let (create4, create3, class_userdata) = access_registry(|reg| {
            reg.classes.get(class_name).map(|c| {
                (
                    c.creation_info4.and_then(|i| i.create_instance_func),
                    c.creation_info.create_instance_func,
                    c.creation_info.class_userdata,
                )
            })
        })
        .ok_or_else(|| GdExtError::ClassNotFound(class_name.to_string()))?;

        let instance_ptr = if let Some(create2) = create4 {
            // SAFETY: Calling Godot 4.4 create_instance_func2 with class_userdata and notify_postinitialize=1.
            unsafe { create2(class_userdata, 1) }
        } else if let Some(create) = create3 {
            // SAFETY: Calling extension create_instance_func with class_userdata.
            unsafe { create(class_userdata) }
        } else {
            core::ptr::null_mut()
        };

        Ok((instance_ptr, class_userdata))
    }

    /// Instantiates an extension class and registers it in the instance map.
    pub fn instantiate_class(&mut self, class_name: &str) -> Result<u64, GdExtError> {
        let (instance_ptr, class_userdata) = Self::create_native_instance_ptr(class_name)?;

        let id = self.next_instance_id;
        self.next_instance_id += 1;

        self.instances.insert(
            id,
            GdExtensionInstance {
                instance_id: id,
                class_name: class_name.to_string(),
                instance_ptr,
                userdata: class_userdata,
                properties: HashMap::new(),
            },
        );

        Ok(id)
    }

    /// Destroys a managed extension instance and invokes its registered `free_instance_func`.
    pub fn free_instance(&mut self, instance_id: u64) -> Result<(), GdExtError> {
        let inst = self
            .instances
            .remove(&instance_id)
            .ok_or(GdExtError::InstanceNotFound(instance_id))?;

        let (free_fn, userdata) = access_registry(|reg| {
            reg.classes
                .get(&inst.class_name)
                .map(|c| {
                    (
                        c.creation_info.free_instance_func,
                        c.creation_info.class_userdata,
                    )
                })
                .unwrap_or((None, core::ptr::null_mut()))
        });

        if let Some(free_cb) = free_fn
            && !inst.instance_ptr.is_null()
        {
            // SAFETY: Invoking registered free_instance_func once on instance removal.
            unsafe { free_cb(userdata, inst.instance_ptr) };
        }
        Ok(())
    }

    /// Sets a property on an instance via registered C-ABI `set_func`, updating local cache too.
    pub fn set_property(
        &mut self,
        instance_id: u64,
        prop_name: &str,
        value: IrValue,
    ) -> Result<(), GdExtError> {
        let (class_name, instance_ptr) = {
            let inst = self
                .instances
                .get_mut(&instance_id)
                .ok_or(GdExtError::InstanceNotFound(instance_id))?;
            inst.properties.insert(prop_name.to_string(), value.clone());
            (inst.class_name.clone(), inst.instance_ptr)
        };

        let set_fn = access_registry(|reg| {
            reg.classes
                .get(&class_name)
                .and_then(|c| c.creation_info.set_func)
        });
        if let Some(cb) = set_fn
            && !instance_ptr.is_null()
        {
            let sn = AbiStringName::new(prop_name);
            let var = AbiVariant::new(value);
            // SAFETY: Invoking registered C-ABI property setter callback with stack ABI values.
            unsafe {
                cb(
                    instance_ptr,
                    (&sn as *const AbiStringName) as GDExtensionConstStringNamePtr,
                    (&var as *const AbiVariant) as GDExtensionConstVariantPtr,
                );
            }
        }
        Ok(())
    }

    /// Gets a property on an instance via registered C-ABI `get_func` or cached property storage.
    pub fn get_property(&self, instance_id: u64, prop_name: &str) -> Result<IrValue, GdExtError> {
        let inst = self
            .instances
            .get(&instance_id)
            .ok_or(GdExtError::InstanceNotFound(instance_id))?;
        let get_fn = access_registry(|reg| {
            reg.classes
                .get(&inst.class_name)
                .and_then(|c| c.creation_info.get_func)
        });
        if let Some(cb) = get_fn
            && !inst.instance_ptr.is_null()
        {
            let sn = AbiStringName::new(prop_name);
            let mut out = AbiVariant::new(IrValue::Nil);
            // SAFETY: Invoking registered C-ABI property getter callback with valid output variant.
            let handled = unsafe {
                cb(
                    inst.instance_ptr,
                    (&sn as *const AbiStringName) as GDExtensionConstStringNamePtr,
                    (&mut out as *mut AbiVariant) as GDExtensionVariantPtr,
                )
            };
            if handled != 0 {
                return Ok(out.to_ir_value());
            }
        }
        Ok(inst
            .properties
            .get(prop_name)
            .cloned()
            .unwrap_or(IrValue::Nil))
    }

    /// Invokes a Godot 4 virtual override callback (supporting both v3 and v4 virtual slots).
    ///
    /// # Safety
    /// Caller must supply valid `p_args` and `r_ret` pointers matching the target virtual signature.
    pub unsafe fn call_virtual_method(
        &self,
        class_name: &str,
        instance_id: u64,
        method_name: &str,
        p_args: *const GDExtensionConstTypePtr,
        r_ret: GDExtensionTypePtr,
    ) -> Result<bool, GdExtError> {
        let inst = self
            .instances
            .get(&instance_id)
            .ok_or(GdExtError::InstanceNotFound(instance_id))?;
        if inst.instance_ptr.is_null() {
            return Ok(false);
        }

        let sn = AbiStringName::new(method_name);
        let sn_ptr = (&sn as *const AbiStringName) as GDExtensionConstStringNamePtr;

        let (info4, info3) = access_registry(|reg| {
            reg.classes
                .get(class_name)
                .map(|c| (c.creation_info4, c.creation_info))
                .ok_or_else(|| GdExtError::ClassNotFound(class_name.to_string()))
        })?;

        if let Some(v4) = info4 {
            if let (Some(get_data), Some(call_data)) = (
                v4.get_virtual_call_data_func,
                v4.call_virtual_with_data_func,
            ) {
                // SAFETY: Calling Godot 4.4 virtual call-data resolver.
                let data = unsafe { get_data(v4.class_userdata, sn_ptr, 0) };
                if !data.is_null() {
                    // SAFETY: Invoking v4 call_virtual_with_data_func.
                    unsafe { call_data(inst.instance_ptr, sn_ptr, data, p_args, r_ret) };
                    return Ok(true);
                }
            }
            if let Some(get_v) = v4.get_virtual_func {
                // SAFETY: Calling Godot 4.4 get_virtual_func2.
                if let Some(call_v) = unsafe { get_v(v4.class_userdata, sn_ptr, 0) } {
                    // SAFETY: Calling resolved virtual callback.
                    unsafe { call_v(inst.instance_ptr, p_args, r_ret) };
                    return Ok(true);
                }
            }
        }

        if let (Some(get_data), Some(call_data)) = (
            info3.get_virtual_call_data_func,
            info3.call_virtual_with_data_func,
        ) {
            // SAFETY: Calling v2/v3 get_virtual_call_data_func.
            let data = unsafe { get_data(info3.class_userdata, sn_ptr) };
            if !data.is_null() {
                // SAFETY: Calling v2/v3 call_virtual_with_data_func.
                unsafe { call_data(inst.instance_ptr, sn_ptr, data, p_args, r_ret) };
                return Ok(true);
            }
        }

        if let Some(get_v) = info3.get_virtual_func {
            // SAFETY: Calling v2/v3 get_virtual_func.
            if let Some(call_v) = unsafe { get_v(info3.class_userdata, sn_ptr) } {
                // SAFETY: Calling resolved virtual callback.
                unsafe { call_v(inst.instance_ptr, p_args, r_ret) };
                return Ok(true);
            }
        }

        Ok(false)
    }

    /// Returns a snapshot of captured C-ABI engine error/warning diagnostics.
    #[must_use]
    pub fn diagnostics(&self) -> Vec<DiagnosticEntry> {
        access_registry(|reg| reg.diagnostics.clone())
    }

    /// Invokes a registered GDExtension C-ABI method on an instance.
    pub fn invoke_extension_method(
        &mut self,
        class_name: &str,
        instance_id: u64,
        method_name: &str,
        args: &[IrValue],
    ) -> Result<IrValue, GdExtError> {
        // Ensure instance exists; instantiate if needed.
        if let std::collections::hash_map::Entry::Vacant(e) = self.instances.entry(instance_id) {
            let (instance_ptr, class_userdata) = Self::create_native_instance_ptr(class_name)?;
            e.insert(GdExtensionInstance {
                instance_id,
                class_name: class_name.to_string(),
                instance_ptr,
                userdata: class_userdata,
                properties: HashMap::new(),
            });
        }

        let instance = self
            .instances
            .get(&instance_id)
            .ok_or(GdExtError::InstanceNotFound(instance_id))?;
        let instance_ptr = instance.instance_ptr;

        let (call_func, method_userdata) = access_registry(|reg| {
            let class = reg.classes.get(class_name)?;
            let method = class.methods.get(method_name)?;
            Some((method.call_func, method.userdata))
        })
        .ok_or_else(|| GdExtError::MethodNotFound(format!("{class_name}::{method_name}")))?;

        let Some(call) = call_func else {
            return Err(GdExtError::MethodNotFound(format!(
                "method '{method_name}' has no call_func pointer"
            )));
        };

        // Convert arguments to AbiVariant pointers.
        let mut abi_args: Vec<AbiVariant> = args.iter().cloned().map(AbiVariant::new).collect();
        let arg_ptrs: Vec<GDExtensionConstVariantPtr> = abi_args
            .iter_mut()
            .map(|v| v as *mut AbiVariant as GDExtensionConstVariantPtr)
            .collect();

        let mut ret_variant = AbiVariant::new(IrValue::Nil);
        let ret_ptr = &mut ret_variant as *mut AbiVariant as GDExtensionVariantPtr;
        let mut call_error = GDExtensionCallError::default();

        // SAFETY: Calling registered C-ABI method with properly formatted argument array.
        unsafe {
            call(
                method_userdata,
                instance_ptr,
                arg_ptrs.as_ptr(),
                args.len() as GDExtensionInt,
                ret_ptr,
                &mut call_error,
            );
        }

        if call_error.error != GDExtensionCallErrorType::Ok {
            return Err(GdExtError::CallError(format!("{:?}", call_error.error)));
        }

        Ok(ret_variant.to_ir_value())
    }
}

// ---------------------------------------------------------------------------
// Sample GDExtension Plugin: SkatePhysicsExtensionNode
// ---------------------------------------------------------------------------

struct SamplePluginState {
    library: GDExtensionClassLibraryPtr,
    get_proc_address: GDExtensionInterfaceGetProcAddress,
}

/// Genuine Godot 4.4 GDExtension C-ABI entry point for the sample `SkatePhysicsExtensionNode` plugin.
///
/// # Safety
/// Pointers must be valid per GDExtension initialization ABI.
pub unsafe extern "C" fn sample_rust_gdextension_entry(
    p_get_proc_address: GDExtensionInterfaceGetProcAddress,
    p_library: GDExtensionClassLibraryPtr,
    r_initialization: *mut GDExtensionInitialization,
) -> GDExtensionBool {
    if r_initialization.is_null() {
        return 0;
    }

    let state = Box::new(SamplePluginState {
        library: p_library,
        get_proc_address: p_get_proc_address,
    });

    // SAFETY: r_initialization is non-null and valid for writing GDExtensionInitialization.
    unsafe {
        (*r_initialization).minimum_initialization_level = GDExtensionInitializationLevel::Scene;
        (*r_initialization).userdata = Box::into_raw(state) as *mut c_void;
        (*r_initialization).initialize = Some(sample_initialize);
        (*r_initialization).deinitialize = Some(sample_deinitialize);
    }

    1
}

type FnClassdbRegisterExtensionClass3 = unsafe extern "C" fn(
    p_library: GDExtensionClassLibraryPtr,
    p_class_name: GDExtensionConstStringNamePtr,
    p_parent_class_name: GDExtensionConstStringNamePtr,
    p_extension_funcs: *const GDExtensionClassCreationInfo3,
);

type FnClassdbRegisterExtensionClassMethod = unsafe extern "C" fn(
    p_library: GDExtensionClassLibraryPtr,
    p_class_name: GDExtensionConstStringNamePtr,
    p_method_info: *const GDExtensionClassMethodInfo,
);

type FnClassdbRegisterExtensionClassProperty = unsafe extern "C" fn(
    p_library: GDExtensionClassLibraryPtr,
    p_class_name: GDExtensionConstStringNamePtr,
    p_info: *const GDExtensionPropertyInfo,
    p_setter: GDExtensionConstStringNamePtr,
    p_getter: GDExtensionConstStringNamePtr,
);

type FnClassdbRegisterExtensionClassSignal = unsafe extern "C" fn(
    p_library: GDExtensionClassLibraryPtr,
    p_class_name: GDExtensionConstStringNamePtr,
    p_signal_name: GDExtensionConstStringNamePtr,
    p_args: *const GDExtensionPropertyInfo,
    p_argument_count: GDExtensionInt,
);

type FnStringNameNewWithUtf8Chars =
    unsafe extern "C" fn(r_dest: *mut c_void, p_contents: *const c_char);

type FnStringNameDestroy = unsafe extern "C" fn(p_self: *mut c_void);

unsafe extern "C" fn sample_initialize(
    userdata: *mut c_void,
    level: GDExtensionInitializationLevel,
) {
    if level != GDExtensionInitializationLevel::Scene || userdata.is_null() {
        return;
    }

    // SAFETY: userdata is valid pointer to SamplePluginState.
    let state = unsafe { &*(userdata as *const SamplePluginState) };
    let get_proc = state.get_proc_address;

    // Resolve function pointers via p_get_proc_address
    // SAFETY: Transmuting resolved interface function pointer to FnClassdbRegisterExtensionClass3.
    let fn_reg_class = unsafe {
        let p = get_proc(c"classdb_register_extension_class3".as_ptr());
        std::mem::transmute::<
            Option<unsafe extern "C" fn()>,
            Option<FnClassdbRegisterExtensionClass3>,
        >(p)
    };
    // SAFETY: Transmuting resolved interface function pointer to FnClassdbRegisterExtensionClassMethod.
    let fn_reg_method = unsafe {
        let p = get_proc(c"classdb_register_extension_class_method".as_ptr());
        std::mem::transmute::<
            Option<unsafe extern "C" fn()>,
            Option<FnClassdbRegisterExtensionClassMethod>,
        >(p)
    };
    // SAFETY: Transmuting resolved interface function pointer to FnClassdbRegisterExtensionClassProperty.
    let fn_reg_prop = unsafe {
        let p = get_proc(c"classdb_register_extension_class_property".as_ptr());
        std::mem::transmute::<
            Option<unsafe extern "C" fn()>,
            Option<FnClassdbRegisterExtensionClassProperty>,
        >(p)
    };
    // SAFETY: Transmuting resolved interface function pointer to FnClassdbRegisterExtensionClassSignal.
    let fn_reg_sig = unsafe {
        let p = get_proc(c"classdb_register_extension_class_signal".as_ptr());
        std::mem::transmute::<
            Option<unsafe extern "C" fn()>,
            Option<FnClassdbRegisterExtensionClassSignal>,
        >(p)
    };
    // SAFETY: Transmuting resolved interface function pointer to FnStringNameNewWithUtf8Chars.
    let fn_str_name = unsafe {
        let p = get_proc(c"string_name_new_with_utf8_chars".as_ptr());
        std::mem::transmute::<Option<unsafe extern "C" fn()>, Option<FnStringNameNewWithUtf8Chars>>(
            p,
        )
    };
    // SAFETY: Transmuting resolved interface function pointer to FnStringNameDestroy.
    let fn_str_name_destroy = unsafe {
        let p = get_proc(c"string_name_destroy".as_ptr());
        std::mem::transmute::<Option<unsafe extern "C" fn()>, Option<FnStringNameDestroy>>(p)
    };

    let Some(reg_class) = fn_reg_class else {
        return;
    };
    let Some(reg_method) = fn_reg_method else {
        return;
    };
    let Some(reg_prop) = fn_reg_prop else { return };
    let Some(reg_sig) = fn_reg_sig else { return };
    let Some(str_name_ctor) = fn_str_name else {
        return;
    };
    let Some(str_name_dtor) = fn_str_name_destroy else {
        return;
    };

    // Register class SkatePhysicsExtensionNode inheriting Node3D
    let mut class_name = std::mem::MaybeUninit::<AbiStringName>::uninit();
    let mut parent_name = std::mem::MaybeUninit::<AbiStringName>::uninit();
    // SAFETY: Constructing StringNames for class and parent.
    unsafe {
        str_name_ctor(
            class_name.as_mut_ptr() as *mut c_void,
            c"SkatePhysicsExtensionNode".as_ptr(),
        );
        str_name_ctor(parent_name.as_mut_ptr() as *mut c_void, c"Node3D".as_ptr());
    }

    let creation_info = GDExtensionClassCreationInfo3 {
        is_virtual: 0,
        is_abstract: 0,
        is_exposed: 1,
        is_runtime: 1,
        create_instance_func: Some(sample_create_instance),
        free_instance_func: Some(sample_free_instance),
        ..Default::default()
    };

    // SAFETY: Calling classdb_register_extension_class3 with valid pointers.
    unsafe {
        reg_class(
            state.library,
            class_name.as_ptr() as GDExtensionConstStringNamePtr,
            parent_name.as_ptr() as GDExtensionConstStringNamePtr,
            &creation_info,
        );
    }

    // Register property 'friction'
    let mut prop_name = std::mem::MaybeUninit::<AbiStringName>::uninit();
    let mut setter_name = std::mem::MaybeUninit::<AbiStringName>::uninit();
    let mut getter_name = std::mem::MaybeUninit::<AbiStringName>::uninit();
    // SAFETY: Constructing StringNames for property registration.
    unsafe {
        str_name_ctor(prop_name.as_mut_ptr() as *mut c_void, c"friction".as_ptr());
        str_name_ctor(
            setter_name.as_mut_ptr() as *mut c_void,
            c"set_friction".as_ptr(),
        );
        str_name_ctor(
            getter_name.as_mut_ptr() as *mut c_void,
            c"get_friction".as_ptr(),
        );
    }
    let prop_info = GDExtensionPropertyInfo {
        r#type: GDExtensionVariantType::Float,
        name: prop_name.as_mut_ptr() as *mut c_void,
        class_name: class_name.as_mut_ptr() as *mut c_void,
        hint: 0,
        hint_string: core::ptr::null_mut(),
        usage: 7,
    };
    // SAFETY: Calling classdb_register_extension_class_property.
    unsafe {
        reg_prop(
            state.library,
            class_name.as_ptr() as GDExtensionConstStringNamePtr,
            &prop_info,
            setter_name.as_ptr() as GDExtensionConstStringNamePtr,
            getter_name.as_ptr() as GDExtensionConstStringNamePtr,
        );
    }

    // Register signal 'trick_landed'
    let mut sig_name = std::mem::MaybeUninit::<AbiStringName>::uninit();
    let mut arg_name = std::mem::MaybeUninit::<AbiStringName>::uninit();
    // SAFETY: Constructing StringNames for signal registration.
    unsafe {
        str_name_ctor(
            sig_name.as_mut_ptr() as *mut c_void,
            c"trick_landed".as_ptr(),
        );
        str_name_ctor(arg_name.as_mut_ptr() as *mut c_void, c"points".as_ptr());
    }
    let sig_arg = GDExtensionPropertyInfo {
        r#type: GDExtensionVariantType::Float,
        name: arg_name.as_mut_ptr() as *mut c_void,
        ..Default::default()
    };
    // SAFETY: Calling classdb_register_extension_class_signal.
    unsafe {
        reg_sig(
            state.library,
            class_name.as_ptr() as GDExtensionConstStringNamePtr,
            sig_name.as_ptr() as GDExtensionConstStringNamePtr,
            &sig_arg,
            1,
        );
    }

    // Register callable C-ABI method 'apply_kickflip(impulse: f64) -> f64'
    let mut method_name = std::mem::MaybeUninit::<AbiStringName>::uninit();
    // SAFETY: Constructing StringName for method.
    unsafe {
        str_name_ctor(
            method_name.as_mut_ptr() as *mut c_void,
            c"apply_kickflip".as_ptr(),
        );
    }
    let method_info = GDExtensionClassMethodInfo {
        name: method_name.as_mut_ptr() as *mut c_void,
        method_userdata: 0x42_usize as *mut c_void,
        call_func: Some(sample_apply_kickflip),
        ptrcall_func: None,
        method_flags: 1,
        has_return_value: 1,
        argument_count: 1,
        ..Default::default()
    };
    // SAFETY: Calling classdb_register_extension_class_method.
    unsafe {
        reg_method(
            state.library,
            class_name.as_ptr() as GDExtensionConstStringNamePtr,
            &method_info,
        );
    }

    // SAFETY: Reclaiming all stack-allocated `AbiStringName` handles created above.
    unsafe {
        str_name_dtor(method_name.as_mut_ptr() as *mut c_void);
        str_name_dtor(arg_name.as_mut_ptr() as *mut c_void);
        str_name_dtor(sig_name.as_mut_ptr() as *mut c_void);
        str_name_dtor(getter_name.as_mut_ptr() as *mut c_void);
        str_name_dtor(setter_name.as_mut_ptr() as *mut c_void);
        str_name_dtor(prop_name.as_mut_ptr() as *mut c_void);
        str_name_dtor(parent_name.as_mut_ptr() as *mut c_void);
        str_name_dtor(class_name.as_mut_ptr() as *mut c_void);
    }
}

/// # Safety
/// Method invocation handler following C-ABI method call conventions.
pub unsafe extern "C" fn sample_apply_kickflip(
    _method_userdata: *mut c_void,
    _p_instance: GDExtensionClassInstancePtr,
    p_args: *const GDExtensionConstVariantPtr,
    p_argument_count: GDExtensionInt,
    r_return: GDExtensionVariantPtr,
    r_error: *mut GDExtensionCallError,
) {
    if !r_error.is_null() {
        // SAFETY: Initializing error status to Ok.
        unsafe {
            *r_error = GDExtensionCallError::default();
        }
    }
    if p_argument_count < 1 || p_args.is_null() {
        if !r_error.is_null() {
            // SAFETY: Reporting missing argument.
            unsafe {
                (*r_error).error = GDExtensionCallErrorType::TooFewArguments;
            }
        }
        return;
    }
    // SAFETY: Dereferencing first argument pointer.
    let arg0_ptr = unsafe { *p_args };
    let mut impulse = 0.0f64;
    // SAFETY: Extracting float from variant.
    unsafe {
        gdext_float_from_variant(&mut impulse, arg0_ptr);
    }

    let points = impulse * 1.5 + 100.0;

    if !r_return.is_null() {
        // SAFETY: Writing float result to return variant.
        unsafe {
            gdext_variant_from_float(r_return, points);
        }
    }
}

/// # Safety
/// Creates dummy instance pointer.
pub unsafe extern "C" fn sample_create_instance(
    _class_userdata: *mut c_void,
) -> GDExtensionObjectPtr {
    let dummy = Box::new(42u64);
    Box::into_raw(dummy) as GDExtensionObjectPtr
}

/// # Safety
/// Frees dummy instance pointer.
pub unsafe extern "C" fn sample_free_instance(
    _class_userdata: *mut c_void,
    p_instance: GDExtensionClassInstancePtr,
) {
    if !p_instance.is_null() {
        // SAFETY: Dropping boxed instance.
        unsafe {
            let _ = Box::from_raw(p_instance as *mut u64);
        }
    }
}

/// # Safety
/// Cleans up plugin state.
pub unsafe extern "C" fn sample_deinitialize(
    userdata: *mut c_void,
    level: GDExtensionInitializationLevel,
) {
    if level == GDExtensionInitializationLevel::Scene && !userdata.is_null() {
        // SAFETY: Freeing SamplePluginState.
        unsafe {
            let _ = Box::from_raw(userdata as *mut SamplePluginState);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::c_abi::RegisteredExtensionClass;

    #[test]
    fn concurrent_hosts_allocate_disjoint_library_keys_and_isolate_cleanup() {
        let mut host_a = GdExtensionHost::new();
        let mut host_b = GdExtensionHost::new();

        host_a
            .load_plugin_from_entry_with_path(
                "disjoint_plugin_a",
                "res://addons/disjoint_a/liba.dylib",
                sample_rust_gdextension_entry,
            )
            .expect("host_a plugin load must succeed");
        host_b
            .load_plugin_from_entry_with_path(
                "disjoint_plugin_b",
                "res://addons/disjoint_b/libb.dylib",
                sample_rust_gdextension_entry,
            )
            .expect("host_b plugin load must succeed");

        let key_a = *host_a
            .plugin_library_keys
            .get("disjoint_plugin_a")
            .expect("host_a must record key");
        let key_b = *host_b
            .plugin_library_keys
            .get("disjoint_plugin_b")
            .expect("host_b must record key");

        assert!(key_a >= 0x1000);
        assert!(key_b >= 0x1000);
        assert_ne!(key_a, key_b);

        let class_a = "DisjointHostTestClassA";
        let class_b = "DisjointHostTestClassB";
        access_registry(|reg| {
            reg.classes.insert(
                class_a.to_string(),
                RegisteredExtensionClass {
                    name: class_a.to_string(),
                    library_key: key_a,
                    ..Default::default()
                },
            );
            reg.classes.insert(
                class_b.to_string(),
                RegisteredExtensionClass {
                    name: class_b.to_string(),
                    library_key: key_b,
                    ..Default::default()
                },
            );
        });

        // Deinitialize Scene state first so dropping host_a tests Drop registry cleanup cleanly
        // without double-freeing SamplePluginState.
        host_a.deinitialize_level(GDExtensionInitializationLevel::Scene);
        drop(host_a);

        access_registry(|reg| {
            assert!(!reg.library_paths.contains_key(&key_a));
            assert!(!reg.classes.contains_key(class_a));
            assert_eq!(
                reg.library_paths.get(&key_b).map(String::as_str),
                Some("res://addons/disjoint_b/libb.dylib")
            );
            assert!(reg.classes.contains_key(class_b));
        });

        host_b
            .unload_plugin("disjoint_plugin_b")
            .expect("host_b unload must succeed");

        access_registry(|reg| {
            assert!(!reg.library_paths.contains_key(&key_b));
            assert!(!reg.classes.contains_key(class_b));
        });
    }

    #[test]
    fn unload_plugin_destroys_live_instances_before_deinit_and_class_removal() {
        use std::sync::{Arc, Mutex};

        struct TeardownPluginData {
            library_key: usize,
            class_name: &'static str,
            events: Arc<Mutex<Vec<String>>>,
        }

        const TEST_CLASS: &str = "TeardownOrderRegressionClass";
        const OTHER_CLASS: &str = "TeardownOrderSurvivorClass";

        unsafe extern "C" fn test_create_instance(
            class_userdata: *mut c_void,
        ) -> GDExtensionObjectPtr {
            let events = if class_userdata.is_null() {
                None
            } else {
                // SAFETY: `class_userdata` is an `Arc::into_raw` pointer owned by the test until cleanup.
                let arc = unsafe { Arc::<Mutex<Vec<String>>>::from_raw(class_userdata as *const _) };
                let cloned = Arc::clone(&arc);
                let _ = Arc::into_raw(arc);
                Some(cloned)
            };
            let inst = Box::new(events);
            Box::into_raw(inst) as GDExtensionObjectPtr
        }

        unsafe extern "C" fn test_free_instance(
            _class_userdata: *mut c_void,
            p_instance: GDExtensionClassInstancePtr,
        ) {
            if p_instance.is_null() {
                return;
            }
            // SAFETY: `p_instance` was allocated via `Box::into_raw` in `test_create_instance`.
            let inst = unsafe { Box::from_raw(p_instance as *mut Option<Arc<Mutex<Vec<String>>>>) };
            let class_still_registered =
                access_registry(|reg| reg.classes.contains_key(TEST_CLASS));
            if let Some(events) = *inst {
                events.lock().unwrap().push(format!(
                    "free_instance:class_registered={class_still_registered}"
                ));
            }
        }

        unsafe extern "C" fn test_deinitialize(
            userdata: *mut c_void,
            level: GDExtensionInitializationLevel,
        ) {
            if level == GDExtensionInitializationLevel::Scene && !userdata.is_null() {
                // SAFETY: `userdata` was allocated via `Box::into_raw` in `test_entry`.
                let data = unsafe { Box::from_raw(userdata as *mut TeardownPluginData) };
                let class_still_registered =
                    access_registry(|reg| reg.classes.contains_key(data.class_name));
                data.events.lock().unwrap().push(format!(
                    "deinit_scene:lib={}:class_registered={class_still_registered}",
                    data.library_key
                ));
            }
        }

        static TEST_EVENTS: std::sync::Mutex<Option<Arc<Mutex<Vec<String>>>>> =
            std::sync::Mutex::new(None);

        unsafe extern "C" fn test_entry(
            _p_get_proc_address: GDExtensionInterfaceGetProcAddress,
            p_library: GDExtensionClassLibraryPtr,
            r_initialization: *mut GDExtensionInitialization,
        ) -> GDExtensionBool {
            let events = TEST_EVENTS.lock().unwrap().clone().unwrap();
            let data = Box::new(TeardownPluginData {
                library_key: p_library as usize,
                class_name: TEST_CLASS,
                events,
            });
            // SAFETY: `r_initialization` is provided by `GdExtensionHost::load_plugin_from_entry_with_path`.
            unsafe {
                (*r_initialization).minimum_initialization_level =
                    GDExtensionInitializationLevel::Scene;
                (*r_initialization).userdata = Box::into_raw(data) as *mut c_void;
                (*r_initialization).initialize = None;
                (*r_initialization).deinitialize = Some(test_deinitialize);
            }
            1
        }

        let events = Arc::new(Mutex::new(Vec::<String>::new()));
        *TEST_EVENTS.lock().unwrap() = Some(Arc::clone(&events));
        let class_ud = Arc::into_raw(Arc::clone(&events)) as *mut c_void;

        let mut host = GdExtensionHost::new();
        host.load_plugin_from_entry_with_path(
            "teardown_order_plugin",
            "res://addons/teardown_order/lib.dylib",
            test_entry,
        )
        .expect("teardown plugin load must succeed");
        host.load_plugin_from_entry_with_path(
            "survivor_plugin",
            "res://addons/survivor/lib.dylib",
            sample_rust_gdextension_entry,
        )
        .expect("survivor plugin load must succeed");

        let key = *host.plugin_library_keys.get("teardown_order_plugin").unwrap();
        let survivor_key = *host.plugin_library_keys.get("survivor_plugin").unwrap();

        access_registry(|reg| {
            reg.classes.insert(
                TEST_CLASS.to_string(),
                RegisteredExtensionClass {
                    name: TEST_CLASS.to_string(),
                    library_key: key,
                    creation_info: GDExtensionClassCreationInfo3 {
                        class_userdata: class_ud,
                        create_instance_func: Some(test_create_instance),
                        free_instance_func: Some(test_free_instance),
                        ..Default::default()
                    },
                    ..Default::default()
                },
            );
            reg.classes.insert(
                OTHER_CLASS.to_string(),
                RegisteredExtensionClass {
                    name: OTHER_CLASS.to_string(),
                    library_key: survivor_key,
                    creation_info: GDExtensionClassCreationInfo3 {
                        create_instance_func: Some(sample_create_instance),
                        free_instance_func: Some(sample_free_instance),
                        ..Default::default()
                    },
                    ..Default::default()
                },
            );
        });

        let id1 = host.instantiate_class(TEST_CLASS).unwrap();
        let id2 = host.instantiate_class(TEST_CLASS).unwrap();
        let survivor_id = host.instantiate_class(OTHER_CLASS).unwrap();
        assert_eq!(host.instances.len(), 3);

        host.unload_plugin("teardown_order_plugin")
            .expect("unload_plugin must succeed");

        let log = events.lock().unwrap().clone();
        assert_eq!(
            log.len(),
            3,
            "both live instances must be freed and deinit must run once: {log:?}"
        );
        assert_eq!(log[0], "free_instance:class_registered=true");
        assert_eq!(log[1], "free_instance:class_registered=true");
        assert!(
            log[2].starts_with("deinit_scene:"),
            "deinit must run strictly AFTER all instances are freed: {log:?}"
        );

        assert!(!host.instances.contains_key(&id1));
        assert!(!host.instances.contains_key(&id2));
        assert!(
            host.instances.contains_key(&survivor_id),
            "unrelated plugin instances must survive"
        );
        access_registry(|reg| {
            assert!(!reg.classes.contains_key(TEST_CLASS));
            assert!(!reg.library_paths.contains_key(&key));
            assert!(reg.classes.contains_key(OTHER_CLASS));
        });

        host.unload_plugin("survivor_plugin")
            .expect("survivor unload must succeed");
        assert!(host.instances.is_empty());

        // Reclaim the extra Arc reference handed to `class_userdata`.
        // SAFETY: `class_ud` was created via `Arc::into_raw` above and is no longer referenced.
        unsafe {
            let _ = Arc::from_raw(class_ud as *const Mutex<Vec<String>>);
        }
        *TEST_EVENTS.lock().unwrap() = None;
    }
}
