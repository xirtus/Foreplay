// SPDX-License-Identifier: MPL-2.0
//! Godot 4.4 `GDExtension` C ABI Compatibility Layer.
//!
//! Provides `#[repr(C)]` types, constants, function signatures, Variant/ClassDB/Object
//! lifecycle & dispatch hooks, server singletons (`RenderingServer`, `PhysicsServer3D`,
//! `NavigationServer3D`), and `gdext_get_proc_address` resolving 150+ genuine Godot 4.4
//! C ABI interface functions conforming to `gdextension_interface.h`.

use crate::servers_abi::{
    access_servers, gdext_navigation_server_3d_agent_create,
    gdext_navigation_server_3d_agent_get_position, gdext_navigation_server_3d_agent_set_map,
    gdext_navigation_server_3d_agent_set_position, gdext_navigation_server_3d_agent_set_velocity,
    gdext_navigation_server_3d_free_rid, gdext_navigation_server_3d_map_create,
    gdext_navigation_server_3d_map_get_closest_point, gdext_navigation_server_3d_map_get_path,
    gdext_navigation_server_3d_map_set_active, gdext_navigation_server_3d_map_step,
    gdext_navigation_server_3d_region_add_polygon, gdext_navigation_server_3d_region_create,
    gdext_navigation_server_3d_region_set_map, gdext_physics_server_3d_body_add_shape,
    gdext_physics_server_3d_body_apply_central_impulse, gdext_physics_server_3d_body_create,
    gdext_physics_server_3d_body_get_position, gdext_physics_server_3d_body_set_mode,
    gdext_physics_server_3d_body_set_position, gdext_physics_server_3d_body_set_space,
    gdext_physics_server_3d_box_shape_create, gdext_physics_server_3d_free_rid,
    gdext_physics_server_3d_space_create, gdext_physics_server_3d_space_intersect_ray,
    gdext_physics_server_3d_space_set_active, gdext_physics_server_3d_space_step,
    gdext_physics_server_3d_sphere_shape_create, gdext_rendering_server_camera_create,
    gdext_rendering_server_directional_light_create, gdext_rendering_server_free_rid,
    gdext_rendering_server_instance_create, gdext_rendering_server_instance_set_base,
    gdext_rendering_server_instance_set_transform, gdext_rendering_server_material_create,
    gdext_rendering_server_mesh_create, gdext_rendering_server_viewport_attach_camera,
    gdext_rendering_server_viewport_create, gdext_rendering_server_viewport_set_clear_color,
    gdext_rendering_server_viewport_set_size,
};
use foreplay_core::classdb::ClassDb;
use foreplay_ir::IrValue;
use std::collections::{BTreeMap, HashMap};
use std::ffi::{CStr, c_char, c_void};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{LazyLock, RwLock};

// ---------------------------------------------------------------------------
// 1. Primitive Pointer & Scalar Aliases
// ---------------------------------------------------------------------------

pub type GDExtensionVariantPtr = *mut c_void;
pub type GDExtensionConstVariantPtr = *const c_void;
pub type GDExtensionUninitializedVariantPtr = *mut c_void;

pub type GDExtensionStringNamePtr = *mut c_void;
pub type GDExtensionConstStringNamePtr = *const c_void;
pub type GDExtensionUninitializedStringNamePtr = *mut c_void;

pub type GDExtensionStringPtr = *mut c_void;
pub type GDExtensionConstStringPtr = *const c_void;
pub type GDExtensionUninitializedStringPtr = *mut c_void;

pub type GDExtensionObjectPtr = *mut c_void;
pub type GDExtensionConstObjectPtr = *const c_void;

pub type GDExtensionTypePtr = *mut c_void;
pub type GDExtensionConstTypePtr = *const c_void;
pub type GDExtensionUninitializedTypePtr = *mut c_void;

pub type GDExtensionClassLibraryPtr = *mut c_void;
pub type GDExtensionClassInstancePtr = *mut core::ffi::c_void;
pub type GDExtensionMethodBindPtr = *mut c_void;

pub type GDExtensionBool = u8;
pub type GDExtensionInt = i64;

pub type GDExtensionInterfaceFunctionPtr = Option<unsafe extern "C" fn()>;
pub type GDExtensionInterfaceGetProcAddress =
    unsafe extern "C" fn(p_function_name: *const c_char) -> GDExtensionInterfaceFunctionPtr;

pub type GDExtensionVariantFromTypeConstructorFunc = Option<
    unsafe extern "C" fn(
        r_variant: GDExtensionUninitializedVariantPtr,
        p_type_ptr: GDExtensionTypePtr,
    ),
>;

pub type GDExtensionTypeFromVariantConstructorFunc = Option<
    unsafe extern "C" fn(
        r_type_ptr: GDExtensionUninitializedTypePtr,
        p_variant: GDExtensionVariantPtr,
    ),
>;

pub type GDExtensionPtrOperatorEvaluator = Option<
    unsafe extern "C" fn(
        p_left: GDExtensionConstTypePtr,
        p_right: GDExtensionConstTypePtr,
        r_result: GDExtensionTypePtr,
    ),
>;

pub type GDExtensionPtrBuiltInMethod = Option<
    unsafe extern "C" fn(
        p_base: GDExtensionTypePtr,
        p_args: *const GDExtensionConstTypePtr,
        r_return: GDExtensionTypePtr,
        p_argument_count: i32,
    ),
>;

pub type GDExtensionPtrConstructor = Option<
    unsafe extern "C" fn(
        p_base: GDExtensionUninitializedTypePtr,
        p_args: *const GDExtensionConstTypePtr,
    ),
>;

pub type GDExtensionPtrDestructor = Option<unsafe extern "C" fn(p_base: GDExtensionTypePtr)>;

pub type GDExtensionPtrUtilityFunction = Option<
    unsafe extern "C" fn(
        r_return: GDExtensionTypePtr,
        p_args: *const GDExtensionConstTypePtr,
        p_argument_count: i32,
    ),
>;

// ---------------------------------------------------------------------------
// 2. Enums
// ---------------------------------------------------------------------------

/// Variant types matching Godot 4.4 `GDExtensionVariantType`.
#[repr(u32)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Default)]
pub enum GDExtensionVariantType {
    #[default]
    Nil = 0,
    Bool = 1,
    Int = 2,
    Float = 3,
    String = 4,
    Vector2 = 5,
    Vector2i = 6,
    Rect2 = 7,
    Rect2i = 8,
    Vector3 = 9,
    Vector3i = 10,
    Transform2D = 11,
    Vector4 = 12,
    Vector4i = 13,
    Plane = 14,
    Quaternion = 15,
    Aabb = 16,
    Basis = 17,
    Transform3D = 18,
    Projection = 19,
    Color = 20,
    StringName = 21,
    NodePath = 22,
    Rid = 23,
    Object = 24,
    Callable = 25,
    Signal = 26,
    Dictionary = 27,
    Array = 28,
    PackedByteArray = 29,
    PackedInt32Array = 30,
    PackedInt64Array = 31,
    PackedFloat32Array = 32,
    PackedFloat64Array = 33,
    PackedStringArray = 34,
    PackedVector2Array = 35,
    PackedVector3Array = 36,
    PackedColorArray = 37,
    PackedVector4Array = 38,
    VariantMax = 39,
}

impl GDExtensionVariantType {
    /// Converts a raw `u32` type tag to [`GDExtensionVariantType`], if in range.
    #[must_use]
    pub fn from_u32(raw: u32) -> Option<Self> {
        use GDExtensionVariantType as V;
        const ALL: [GDExtensionVariantType; 39] = [
            V::Nil,
            V::Bool,
            V::Int,
            V::Float,
            V::String,
            V::Vector2,
            V::Vector2i,
            V::Rect2,
            V::Rect2i,
            V::Vector3,
            V::Vector3i,
            V::Transform2D,
            V::Vector4,
            V::Vector4i,
            V::Plane,
            V::Quaternion,
            V::Aabb,
            V::Basis,
            V::Transform3D,
            V::Projection,
            V::Color,
            V::StringName,
            V::NodePath,
            V::Rid,
            V::Object,
            V::Callable,
            V::Signal,
            V::Dictionary,
            V::Array,
            V::PackedByteArray,
            V::PackedInt32Array,
            V::PackedInt64Array,
            V::PackedFloat32Array,
            V::PackedFloat64Array,
            V::PackedStringArray,
            V::PackedVector2Array,
            V::PackedVector3Array,
            V::PackedColorArray,
            V::PackedVector4Array,
        ];
        ALL.get(raw as usize).copied()
    }
}

/// Variant operators matching Godot 4.4 `GDExtensionVariantOperator`.
#[repr(u32)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Default)]
pub enum GDExtensionVariantOperator {
    #[default]
    Equal = 0,
    NotEqual = 1,
    Less = 2,
    LessEqual = 3,
    Greater = 4,
    GreaterEqual = 5,
    Add = 6,
    Subtract = 7,
    Multiply = 8,
    Divide = 9,
    Negate = 10,
    Positive = 11,
    Module = 12,
    Power = 13,
    ShiftLeft = 14,
    ShiftRight = 15,
    BitAnd = 16,
    BitOr = 17,
    BitXor = 18,
    BitNegate = 19,
    And = 20,
    Or = 21,
    Xor = 22,
    Not = 23,
    In = 24,
}

impl GDExtensionVariantOperator {
    fn from_u32(raw: u32) -> Option<Self> {
        use GDExtensionVariantOperator as O;
        const ALL: [GDExtensionVariantOperator; 25] = [
            O::Equal,
            O::NotEqual,
            O::Less,
            O::LessEqual,
            O::Greater,
            O::GreaterEqual,
            O::Add,
            O::Subtract,
            O::Multiply,
            O::Divide,
            O::Negate,
            O::Positive,
            O::Module,
            O::Power,
            O::ShiftLeft,
            O::ShiftRight,
            O::BitAnd,
            O::BitOr,
            O::BitXor,
            O::BitNegate,
            O::And,
            O::Or,
            O::Xor,
            O::Not,
            O::In,
        ];
        ALL.get(raw as usize).copied()
    }
}

/// GDExtension initialization levels matching Godot 4.4 `GDExtensionInitializationLevel`.
#[repr(u32)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Default)]
pub enum GDExtensionInitializationLevel {
    #[default]
    Core = 0,
    Servers = 1,
    Scene = 2,
    Editor = 3,
}

/// Call error status codes matching Godot 4.4 `GDExtensionCallErrorType`.
#[repr(u32)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Default)]
pub enum GDExtensionCallErrorType {
    #[default]
    Ok = 0,
    InvalidMethod = 1,
    InvalidArgument = 2,
    TooManyArguments = 3,
    TooFewArguments = 4,
    InstanceIsNull = 5,
    MethodNotConst = 6,
}

// ---------------------------------------------------------------------------
// 3. ABI Structs
// ---------------------------------------------------------------------------

/// Call error payload populated during C-ABI method calls.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct GDExtensionCallError {
    pub error: GDExtensionCallErrorType,
    pub argument: i32,
    pub expected: i32,
}

/// Godot engine version information passed to extensions.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GDExtensionGodotVersion {
    pub major: u32,
    pub minor: u32,
    pub patch: u32,
    pub string: *const c_char,
}

/// Extended Godot 4.3/4.4 engine version descriptor (`get_godot_version2`).
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GDExtensionGodotVersion2 {
    pub major: u32,
    pub minor: u32,
    pub patch: u32,
    pub hex: u32,
    pub status: *const c_char,
    pub build: *const c_char,
    pub hash: *const c_char,
    pub timestamp: u64,
    pub string: *const c_char,
}

/// Extension initialization descriptor populated by plugin entry point.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct GDExtensionInitialization {
    pub minimum_initialization_level: GDExtensionInitializationLevel,
    pub userdata: *mut c_void,
    pub initialize:
        Option<unsafe extern "C" fn(userdata: *mut c_void, level: GDExtensionInitializationLevel)>,
    pub deinitialize:
        Option<unsafe extern "C" fn(userdata: *mut c_void, level: GDExtensionInitializationLevel)>,
}

impl Default for GDExtensionInitialization {
    fn default() -> Self {
        Self {
            minimum_initialization_level: GDExtensionInitializationLevel::Core,
            userdata: core::ptr::null_mut(),
            initialize: None,
            deinitialize: None,
        }
    }
}

/// Instance binding lifecycle callbacks (`object_get_instance_binding` / `set_instance_binding`).
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct GDExtensionInstanceBindingCallbacks {
    pub create_callback:
        Option<unsafe extern "C" fn(p_token: *mut c_void, p_instance: *mut c_void) -> *mut c_void>,
    pub free_callback: Option<
        unsafe extern "C" fn(p_token: *mut c_void, p_instance: *mut c_void, p_binding: *mut c_void),
    >,
    pub reference_callback: Option<
        unsafe extern "C" fn(
            p_token: *mut c_void,
            p_binding: *mut c_void,
            p_reference: GDExtensionBool,
        ) -> GDExtensionBool,
    >,
}

pub type GDExtensionClassSet = Option<
    unsafe extern "C" fn(
        p_instance: GDExtensionClassInstancePtr,
        p_name: GDExtensionConstStringNamePtr,
        p_value: GDExtensionConstVariantPtr,
    ) -> GDExtensionBool,
>;

pub type GDExtensionClassGet = Option<
    unsafe extern "C" fn(
        p_instance: GDExtensionClassInstancePtr,
        p_name: GDExtensionConstStringNamePtr,
        r_ret: GDExtensionVariantPtr,
    ) -> GDExtensionBool,
>;

pub type GDExtensionClassGetPropertyList = Option<
    unsafe extern "C" fn(
        p_instance: GDExtensionClassInstancePtr,
        r_count: *mut u32,
    ) -> *const GDExtensionPropertyInfo,
>;

pub type GDExtensionClassFreePropertyList = Option<
    unsafe extern "C" fn(
        p_instance: GDExtensionClassInstancePtr,
        p_property_list: *const GDExtensionPropertyInfo,
    ),
>;

pub type GDExtensionClassNotification =
    Option<unsafe extern "C" fn(p_instance: GDExtensionClassInstancePtr, p_what: i32)>;

pub type GDExtensionClassNotification2 = Option<
    unsafe extern "C" fn(
        p_instance: GDExtensionClassInstancePtr,
        p_what: i32,
        p_reversed: GDExtensionBool,
    ),
>;

pub type GDExtensionClassToString = Option<
    unsafe extern "C" fn(
        p_instance: GDExtensionClassInstancePtr,
        r_is_valid: *mut GDExtensionBool,
        p_out: GDExtensionStringPtr,
    ),
>;

pub type GDExtensionClassReference =
    Option<unsafe extern "C" fn(p_instance: GDExtensionClassInstancePtr)>;
pub type GDExtensionClassUnreference =
    Option<unsafe extern "C" fn(p_instance: GDExtensionClassInstancePtr)>;

pub type GDExtensionClassCreateInstance =
    Option<unsafe extern "C" fn(p_class_userdata: *mut c_void) -> GDExtensionObjectPtr>;

pub type GDExtensionClassCreateInstance2 = Option<
    unsafe extern "C" fn(
        p_class_userdata: *mut c_void,
        p_notify_postinitialize: GDExtensionBool,
    ) -> GDExtensionObjectPtr,
>;

pub type GDExtensionClassFreeInstance = Option<
    unsafe extern "C" fn(p_class_userdata: *mut c_void, p_instance: GDExtensionClassInstancePtr),
>;

pub type GDExtensionClassRecreateInstance = Option<
    unsafe extern "C" fn(
        p_class_userdata: *mut c_void,
        p_object: GDExtensionObjectPtr,
    ) -> GDExtensionClassInstancePtr,
>;

pub type GDExtensionClassCallVirtual = Option<
    unsafe extern "C" fn(
        p_instance: GDExtensionClassInstancePtr,
        p_args: *const GDExtensionConstTypePtr,
        r_ret: GDExtensionTypePtr,
    ),
>;

pub type GDExtensionClassGetVirtual = Option<
    unsafe extern "C" fn(
        p_class_userdata: *mut c_void,
        p_name: GDExtensionConstStringNamePtr,
    ) -> GDExtensionClassCallVirtual,
>;

pub type GDExtensionClassGetVirtual2 = Option<
    unsafe extern "C" fn(
        p_class_userdata: *mut c_void,
        p_name: GDExtensionConstStringNamePtr,
        p_hash: u32,
    ) -> GDExtensionClassCallVirtual,
>;

/// Property metadata struct passed during property registration.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct GDExtensionPropertyInfo {
    pub r#type: GDExtensionVariantType,
    pub name: GDExtensionStringNamePtr,
    pub class_name: GDExtensionStringNamePtr,
    pub hint: u32,
    pub hint_string: GDExtensionStringPtr,
    pub usage: u32,
}

impl Default for GDExtensionPropertyInfo {
    fn default() -> Self {
        Self {
            r#type: GDExtensionVariantType::Nil,
            name: core::ptr::null_mut(),
            class_name: core::ptr::null_mut(),
            hint: 0,
            hint_string: core::ptr::null_mut(),
            usage: 7, // PROPERTY_USAGE_DEFAULT
        }
    }
}

/// Class creation info (Godot 4.2+).
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct GDExtensionClassCreationInfo2 {
    pub is_virtual: GDExtensionBool,
    pub is_abstract: GDExtensionBool,
    pub is_exposed: GDExtensionBool,
    pub set_func: GDExtensionClassSet,
    pub get_func: GDExtensionClassGet,
    pub get_property_list_func: GDExtensionClassGetPropertyList,
    pub free_property_list_func: GDExtensionClassFreePropertyList,
    pub property_can_revert_func: Option<
        unsafe extern "C" fn(
            p_instance: GDExtensionClassInstancePtr,
            p_name: GDExtensionConstStringNamePtr,
        ) -> GDExtensionBool,
    >,
    pub property_get_revert_func: Option<
        unsafe extern "C" fn(
            p_instance: GDExtensionClassInstancePtr,
            p_name: GDExtensionConstStringNamePtr,
            r_ret: GDExtensionVariantPtr,
        ) -> GDExtensionBool,
    >,
    pub notification_func: GDExtensionClassNotification,
    pub to_string_func: GDExtensionClassToString,
    pub reference_func: GDExtensionClassReference,
    pub unreference_func: GDExtensionClassUnreference,
    pub create_instance_func: GDExtensionClassCreateInstance,
    pub free_instance_func: GDExtensionClassFreeInstance,
    pub recreate_instance_func: GDExtensionClassRecreateInstance,
    pub get_virtual_func: GDExtensionClassGetVirtual,
    pub get_virtual_call_data_func: Option<
        unsafe extern "C" fn(
            p_class_userdata: *mut c_void,
            p_name: GDExtensionConstStringNamePtr,
        ) -> *mut c_void,
    >,
    pub call_virtual_with_data_func: Option<
        unsafe extern "C" fn(
            p_instance: GDExtensionClassInstancePtr,
            p_name: GDExtensionConstStringNamePtr,
            p_virtual_call_data: *mut c_void,
            p_args: *const GDExtensionConstTypePtr,
            r_ret: GDExtensionTypePtr,
        ),
    >,
    pub class_userdata: *mut c_void,
}

/// Class creation info (Godot 4.3).
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct GDExtensionClassCreationInfo3 {
    pub is_virtual: GDExtensionBool,
    pub is_abstract: GDExtensionBool,
    pub is_exposed: GDExtensionBool,
    pub is_runtime: GDExtensionBool,
    pub set_func: GDExtensionClassSet,
    pub get_func: GDExtensionClassGet,
    pub get_property_list_func: GDExtensionClassGetPropertyList,
    pub free_property_list_func: GDExtensionClassFreePropertyList,
    pub property_can_revert_func: Option<
        unsafe extern "C" fn(
            p_instance: GDExtensionClassInstancePtr,
            p_name: GDExtensionConstStringNamePtr,
        ) -> GDExtensionBool,
    >,
    pub property_get_revert_func: Option<
        unsafe extern "C" fn(
            p_instance: GDExtensionClassInstancePtr,
            p_name: GDExtensionConstStringNamePtr,
            r_ret: GDExtensionVariantPtr,
        ) -> GDExtensionBool,
    >,
    pub validate_property_func: Option<
        unsafe extern "C" fn(
            p_instance: GDExtensionClassInstancePtr,
            p_property: *mut GDExtensionPropertyInfo,
        ) -> GDExtensionBool,
    >,
    pub notification_func: GDExtensionClassNotification,
    pub to_string_func: GDExtensionClassToString,
    pub reference_func: GDExtensionClassReference,
    pub unreference_func: GDExtensionClassUnreference,
    pub create_instance_func: GDExtensionClassCreateInstance,
    pub free_instance_func: GDExtensionClassFreeInstance,
    pub recreate_instance_func: GDExtensionClassRecreateInstance,
    pub get_virtual_func: GDExtensionClassGetVirtual,
    pub get_virtual_call_data_func: Option<
        unsafe extern "C" fn(
            p_class_userdata: *mut c_void,
            p_name: GDExtensionConstStringNamePtr,
        ) -> *mut c_void,
    >,
    pub call_virtual_with_data_func: Option<
        unsafe extern "C" fn(
            p_instance: GDExtensionClassInstancePtr,
            p_name: GDExtensionConstStringNamePtr,
            p_virtual_call_data: *mut c_void,
            p_args: *const GDExtensionConstTypePtr,
            r_ret: GDExtensionTypePtr,
        ),
    >,
    pub class_userdata: *mut c_void,
}

/// Class creation info (Godot 4.4, `classdb_register_extension_class4`).
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct GDExtensionClassCreationInfo4 {
    pub is_virtual: GDExtensionBool,
    pub is_abstract: GDExtensionBool,
    pub is_exposed: GDExtensionBool,
    pub is_runtime: GDExtensionBool,
    pub icon_path: GDExtensionConstStringPtr,
    pub set_func: GDExtensionClassSet,
    pub get_func: GDExtensionClassGet,
    pub get_property_list_func: GDExtensionClassGetPropertyList,
    pub free_property_list_func: GDExtensionClassFreePropertyList,
    pub property_can_revert_func: Option<
        unsafe extern "C" fn(
            p_instance: GDExtensionClassInstancePtr,
            p_name: GDExtensionConstStringNamePtr,
        ) -> GDExtensionBool,
    >,
    pub property_get_revert_func: Option<
        unsafe extern "C" fn(
            p_instance: GDExtensionClassInstancePtr,
            p_name: GDExtensionConstStringNamePtr,
            r_ret: GDExtensionVariantPtr,
        ) -> GDExtensionBool,
    >,
    pub validate_property_func: Option<
        unsafe extern "C" fn(
            p_instance: GDExtensionClassInstancePtr,
            p_property: *mut GDExtensionPropertyInfo,
        ) -> GDExtensionBool,
    >,
    pub notification_func: GDExtensionClassNotification2,
    pub to_string_func: GDExtensionClassToString,
    pub reference_func: GDExtensionClassReference,
    pub unreference_func: GDExtensionClassUnreference,
    pub create_instance_func: GDExtensionClassCreateInstance2,
    pub free_instance_func: GDExtensionClassFreeInstance,
    pub recreate_instance_func: GDExtensionClassRecreateInstance,
    pub get_virtual_func: GDExtensionClassGetVirtual2,
    pub get_virtual_call_data_func: Option<
        unsafe extern "C" fn(
            p_class_userdata: *mut c_void,
            p_name: GDExtensionConstStringNamePtr,
            p_hash: u32,
        ) -> *mut c_void,
    >,
    pub call_virtual_with_data_func: Option<
        unsafe extern "C" fn(
            p_instance: GDExtensionClassInstancePtr,
            p_name: GDExtensionConstStringNamePtr,
            p_virtual_call_data: *mut c_void,
            p_args: *const GDExtensionConstTypePtr,
            r_ret: GDExtensionTypePtr,
        ),
    >,
    pub class_userdata: *mut c_void,
}

/// Virtual method declaration struct (`classdb_register_extension_class_virtual_method`).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct GDExtensionClassVirtualMethodInfo {
    pub name: GDExtensionStringNamePtr,
    pub method_flags: u32,
    pub return_value: GDExtensionPropertyInfo,
    pub return_value_metadata: u32,
    pub argument_count: u32,
    pub arguments: *const GDExtensionPropertyInfo,
    pub arguments_metadata: *const u32,
}

impl Default for GDExtensionClassVirtualMethodInfo {
    fn default() -> Self {
        Self {
            name: core::ptr::null_mut(),
            method_flags: 1,
            return_value: GDExtensionPropertyInfo::default(),
            return_value_metadata: 0,
            argument_count: 0,
            arguments: core::ptr::null(),
            arguments_metadata: core::ptr::null(),
        }
    }
}

pub type GDExtensionClassMethodCall = Option<
    unsafe extern "C" fn(
        method_userdata: *mut c_void,
        p_instance: GDExtensionClassInstancePtr,
        p_args: *const GDExtensionConstVariantPtr,
        p_argument_count: GDExtensionInt,
        r_return: GDExtensionVariantPtr,
        r_error: *mut GDExtensionCallError,
    ),
>;

pub type GDExtensionClassMethodPtrCall = Option<
    unsafe extern "C" fn(
        method_userdata: *mut c_void,
        p_instance: GDExtensionClassInstancePtr,
        p_args: *const GDExtensionConstTypePtr,
        r_ret: GDExtensionTypePtr,
    ),
>;

/// Method registration metadata descriptor.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct GDExtensionClassMethodInfo {
    pub name: GDExtensionStringNamePtr,
    pub method_userdata: *mut c_void,
    pub call_func: GDExtensionClassMethodCall,
    pub ptrcall_func: GDExtensionClassMethodPtrCall,
    pub method_flags: u32,
    pub has_return_value: GDExtensionBool,
    pub return_value_info: *const GDExtensionPropertyInfo,
    pub return_value_metadata: u32,
    pub argument_count: u32,
    pub arguments_info: *const GDExtensionPropertyInfo,
    pub arguments_metadata: *const u32,
    pub default_argument_count: u32,
    pub default_arguments: *mut GDExtensionVariantPtr,
}

impl Default for GDExtensionClassMethodInfo {
    fn default() -> Self {
        Self {
            name: core::ptr::null_mut(),
            method_userdata: core::ptr::null_mut(),
            call_func: None,
            ptrcall_func: None,
            method_flags: 1,
            has_return_value: 0,
            return_value_info: core::ptr::null(),
            return_value_metadata: 0,
            argument_count: 0,
            arguments_info: core::ptr::null(),
            arguments_metadata: core::ptr::null(),
            default_argument_count: 0,
            default_arguments: core::ptr::null_mut(),
        }
    }
}

/// Custom callable metadata (`callable_custom_create2`).
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct GDExtensionCallableCustomInfo2 {
    pub callable_userdata: *mut c_void,
    pub token: *mut c_void,
    pub object_id: u64,
    pub call_func: *mut c_void,
    pub is_valid_func: *mut c_void,
    pub free_func: Option<unsafe extern "C" fn(p_userdata: *mut c_void)>,
    pub hash_func: *mut c_void,
    pub equal_func: *mut c_void,
    pub less_than_func: *mut c_void,
    pub to_string_func: *mut c_void,
    pub get_argument_count_func: *mut c_void,
}

// ---------------------------------------------------------------------------
// 4. Internal ABI Backing Data Types
// ---------------------------------------------------------------------------

/// Extended variant storage for Godot 4.4 types beyond [`IrValue`] primitives.
#[derive(Debug, Clone, PartialEq, Default)]
pub enum VariantExt {
    #[default]
    None,
    StringName(String),
    Vector2i([i32; 2]),
    Vector3i([i32; 3]),
    Vector4([f32; 4]),
    Vector4i([i32; 4]),
    Rect2([f32; 4]),
    Rect2i([i32; 4]),
    Plane([f32; 4]),
    Aabb([f32; 6]),
    Transform2D([f32; 6]),
    Basis([f32; 9]),
    Transform3D([f32; 12]),
    Projection([f32; 16]),
    Rid(u64),
    Object(u64),
    Callable {
        object_id: u64,
        method: String,
        userdata: usize,
    },
    Signal {
        object_id: u64,
        name: String,
    },
    PackedByteArray(Vec<u8>),
    PackedInt32Array(Vec<i32>),
    PackedInt64Array(Vec<i64>),
    PackedFloat32Array(Vec<f32>),
    PackedFloat64Array(Vec<f64>),
    PackedStringArray(Vec<String>),
    PackedVector2Array(Vec<[f32; 2]>),
    PackedVector3Array(Vec<[f32; 3]>),
    PackedColorArray(Vec<[f32; 4]>),
    PackedVector4Array(Vec<[f32; 4]>),
}

const ABI_VARIANT_FLAG_INLINE: u32 = 0;
const ABI_VARIANT_FLAG_BOXED: u32 = 1;

#[inline]
fn pack_f32_2(v: [f32; 2]) -> [u64; 2] {
    let lo = u64::from(v[0].to_bits()) | (u64::from(v[1].to_bits()) << 32);
    [lo, 0]
}

#[inline]
fn unpack_f32_2(p: [u64; 2]) -> [f32; 2] {
    [
        f32::from_bits(p[0] as u32),
        f32::from_bits((p[0] >> 32) as u32),
    ]
}

#[inline]
fn pack_i32_2(v: [i32; 2]) -> [u64; 2] {
    let lo = u64::from(v[0] as u32) | (u64::from(v[1] as u32) << 32);
    [lo, 0]
}

#[inline]
fn unpack_i32_2(p: [u64; 2]) -> [i32; 2] {
    [(p[0] as u32) as i32, ((p[0] >> 32) as u32) as i32]
}

#[inline]
fn pack_f32_3(v: [f32; 3]) -> [u64; 2] {
    let lo = u64::from(v[0].to_bits()) | (u64::from(v[1].to_bits()) << 32);
    let hi = u64::from(v[2].to_bits());
    [lo, hi]
}

#[inline]
fn unpack_f32_3(p: [u64; 2]) -> [f32; 3] {
    [
        f32::from_bits(p[0] as u32),
        f32::from_bits((p[0] >> 32) as u32),
        f32::from_bits(p[1] as u32),
    ]
}

#[inline]
fn pack_i32_3(v: [i32; 3]) -> [u64; 2] {
    let lo = u64::from(v[0] as u32) | (u64::from(v[1] as u32) << 32);
    let hi = u64::from(v[2] as u32);
    [lo, hi]
}

#[inline]
fn unpack_i32_3(p: [u64; 2]) -> [i32; 3] {
    [
        (p[0] as u32) as i32,
        ((p[0] >> 32) as u32) as i32,
        (p[1] as u32) as i32,
    ]
}

#[inline]
fn pack_f32_4(v: [f32; 4]) -> [u64; 2] {
    let lo = u64::from(v[0].to_bits()) | (u64::from(v[1].to_bits()) << 32);
    let hi = u64::from(v[2].to_bits()) | (u64::from(v[3].to_bits()) << 32);
    [lo, hi]
}

#[inline]
fn unpack_f32_4(p: [u64; 2]) -> [f32; 4] {
    [
        f32::from_bits(p[0] as u32),
        f32::from_bits((p[0] >> 32) as u32),
        f32::from_bits(p[1] as u32),
        f32::from_bits((p[1] >> 32) as u32),
    ]
}

#[inline]
fn pack_i32_4(v: [i32; 4]) -> [u64; 2] {
    let lo = u64::from(v[0] as u32) | (u64::from(v[1] as u32) << 32);
    let hi = u64::from(v[2] as u32) | (u64::from(v[3] as u32) << 32);
    [lo, hi]
}

#[inline]
fn unpack_i32_4(p: [u64; 2]) -> [i32; 4] {
    [
        (p[0] as u32) as i32,
        ((p[0] >> 32) as u32) as i32,
        (p[1] as u32) as i32,
        ((p[1] >> 32) as u32) as i32,
    ]
}

/// Heap-allocated backing storage for dynamic or >16-byte `AbiVariant` payloads.
#[derive(Debug, Clone, PartialEq)]
struct AbiVariantBox {
    val: IrValue,
    ext: VariantExt,
}

/// Exact 24-byte Godot 4.4 C-ABI `Variant` value (`GDExtensionVariantPtr`).
///
/// Matches Godot 4.4's `sizeof(Variant) == 24`, `alignof(Variant) == 8` on 64-bit targets:
/// - `tag` (offset 0, 4 bytes): `GDExtensionVariantType` discriminant.
/// - `flags` (offset 4, 4 bytes): `0` = inline POD payload in `payload`,
///   `1` = `payload[0]` holds an owned `*mut AbiVariantBox`.
/// - `payload` (offset 8, 16 bytes): inline POD value or owned heap pointer.
#[repr(C)]
#[derive(Debug)]
pub struct AbiVariant {
    tag: u32,
    flags: u32,
    payload: [u64; 2],
}

const _: () = assert!(std::mem::size_of::<AbiVariant>() == 24);
const _: () = assert!(std::mem::align_of::<AbiVariant>() == 8);

// SAFETY: `AbiVariant` uniquely owns its boxed `AbiVariantBox` (when `flags == 1`) and
// `AbiVariantBox` contains only `Send + Sync` Rust types (`IrValue`, `VariantExt`).
unsafe impl Send for AbiVariant {}
// SAFETY: Shared `&AbiVariant` references only perform immutable reads of inline data
// or the uniquely owned `AbiVariantBox`, which is `Sync`.
unsafe impl Sync for AbiVariant {}

impl Default for AbiVariant {
    fn default() -> Self {
        Self::new(IrValue::Nil)
    }
}

impl Drop for AbiVariant {
    fn drop(&mut self) {
        self.destroy_in_place();
    }
}

impl Clone for AbiVariant {
    fn clone(&self) -> Self {
        if self.flags == ABI_VARIANT_FLAG_BOXED {
            if let Some(boxed) = self.boxed_ref() {
                let raw = Box::into_raw(Box::new(boxed.clone())) as u64;
                Self {
                    tag: self.tag,
                    flags: ABI_VARIANT_FLAG_BOXED,
                    payload: [raw, 0],
                }
            } else {
                Self::new(IrValue::Nil)
            }
        } else {
            Self {
                tag: self.tag,
                flags: ABI_VARIANT_FLAG_INLINE,
                payload: self.payload,
            }
        }
    }
}

impl PartialEq for AbiVariant {
    fn eq(&self, other: &Self) -> bool {
        if self.effective_type() != other.effective_type() {
            return false;
        }
        if self.flags == ABI_VARIANT_FLAG_BOXED || other.flags == ABI_VARIANT_FLAG_BOXED {
            return self.to_boxed_view() == other.to_boxed_view();
        }
        use GDExtensionVariantType as V;
        match self.effective_type() {
            V::Nil => true,
            V::Bool => (self.payload[0] != 0) == (other.payload[0] != 0),
            V::Int | V::Rid | V::Object => self.payload[0] == other.payload[0],
            V::Float => f64::from_bits(self.payload[0]) == f64::from_bits(other.payload[0]),
            V::Vector2 => unpack_f32_2(self.payload) == unpack_f32_2(other.payload),
            V::Vector2i => unpack_i32_2(self.payload) == unpack_i32_2(other.payload),
            V::Vector3 => unpack_f32_3(self.payload) == unpack_f32_3(other.payload),
            V::Vector3i => unpack_i32_3(self.payload) == unpack_i32_3(other.payload),
            V::Vector4 | V::Rect2 | V::Plane | V::Quaternion | V::Color => {
                unpack_f32_4(self.payload) == unpack_f32_4(other.payload)
            }
            V::Vector4i | V::Rect2i => unpack_i32_4(self.payload) == unpack_i32_4(other.payload),
            _ => self.payload == other.payload,
        }
    }
}

impl AbiVariant {
    #[inline]
    fn from_inline(ty: GDExtensionVariantType, payload: [u64; 2]) -> Self {
        Self {
            tag: ty as u32,
            flags: ABI_VARIANT_FLAG_INLINE,
            payload,
        }
    }

    fn from_boxed(ty: GDExtensionVariantType, val: IrValue, ext: VariantExt) -> Self {
        let raw = Box::into_raw(Box::new(AbiVariantBox { val, ext })) as u64;
        Self {
            tag: ty as u32,
            flags: ABI_VARIANT_FLAG_BOXED,
            payload: [raw, 0],
        }
    }

    fn boxed_ref(&self) -> Option<&AbiVariantBox> {
        if self.flags != ABI_VARIANT_FLAG_BOXED {
            return None;
        }
        let ptr = self.payload[0] as *const AbiVariantBox;
        if ptr.is_null() {
            None
        } else {
            // SAFETY: `self.flags == ABI_VARIANT_FLAG_BOXED` and `ptr` is non-null, so it
            // was created by `Box::into_raw(Box::new(AbiVariantBox))` and remains alive
            // until `destroy_in_place` / `Drop`.
            Some(unsafe { &*ptr })
        }
    }

    fn boxed_mut(&mut self) -> Option<&mut AbiVariantBox> {
        if self.flags != ABI_VARIANT_FLAG_BOXED {
            return None;
        }
        let ptr = self.payload[0] as *mut AbiVariantBox;
        if ptr.is_null() {
            None
        } else {
            // SAFETY: `self` is uniquely borrowed (`&mut self`), `self.flags == BOXED`, and
            // `ptr` is a non-null `Box::into_raw` allocation owned exclusively by `self`.
            Some(unsafe { &mut *ptr })
        }
    }

    fn to_boxed_view(&self) -> AbiVariantBox {
        if let Some(b) = self.boxed_ref() {
            return b.clone();
        }
        AbiVariantBox {
            val: self.to_ir_value(),
            ext: self.to_ext(),
        }
    }

    /// Reclaims any heap payload and resets this 24-byte slot to inline `Nil`.
    ///
    /// Safe to invoke repeatedly (idempotent) and before Rust `Drop`.
    pub fn destroy_in_place(&mut self) {
        let was_boxed = self.flags == ABI_VARIANT_FLAG_BOXED;
        let ptr = self.payload[0] as *mut AbiVariantBox;
        self.tag = GDExtensionVariantType::Nil as u32;
        self.flags = ABI_VARIANT_FLAG_INLINE;
        self.payload = [0, 0];
        if was_boxed && !ptr.is_null() {
            // SAFETY: `ptr` was allocated via `Box::into_raw(Box::new(AbiVariantBox))`
            // and `self.flags`/`self.payload` were already cleared above, preventing any
            // double-free on subsequent destroy or `Drop`.
            unsafe { drop(Box::from_raw(ptr)) };
        }
    }

    pub fn new(val: IrValue) -> Self {
        use GDExtensionVariantType as V;
        match val {
            IrValue::Nil => Self::from_inline(V::Nil, [0, 0]),
            IrValue::Bool(b) => Self::from_inline(V::Bool, [u64::from(b), 0]),
            IrValue::I64(i) => Self::from_inline(V::Int, [i as u64, 0]),
            IrValue::F64(f) => Self::from_inline(V::Float, [f.to_bits(), 0]),
            IrValue::Vec2(v) => Self::from_inline(V::Vector2, pack_f32_2(v)),
            IrValue::Vec3(v) => Self::from_inline(V::Vector3, pack_f32_3(v)),
            IrValue::Quat(q) => Self::from_inline(V::Quaternion, pack_f32_4(q)),
            IrValue::Color(c) => Self::from_inline(V::Color, pack_f32_4(c)),
            IrValue::String(_) | IrValue::ResourcePath(_) => {
                Self::from_boxed(V::String, val, VariantExt::None)
            }
            IrValue::NodePath(_) => Self::from_boxed(V::NodePath, val, VariantExt::None),
            IrValue::Array(_) => Self::from_boxed(V::Array, val, VariantExt::None),
            IrValue::Map(_) => Self::from_boxed(V::Dictionary, val, VariantExt::None),
        }
    }

    pub fn from_ext(ext: VariantExt) -> Self {
        use GDExtensionVariantType as V;
        match ext {
            VariantExt::None => Self::new(IrValue::Nil),
            VariantExt::Vector2i(v) => Self::from_inline(V::Vector2i, pack_i32_2(v)),
            VariantExt::Vector3i(v) => Self::from_inline(V::Vector3i, pack_i32_3(v)),
            VariantExt::Vector4(v) => Self::from_inline(V::Vector4, pack_f32_4(v)),
            VariantExt::Vector4i(v) => Self::from_inline(V::Vector4i, pack_i32_4(v)),
            VariantExt::Rect2(v) => Self::from_inline(V::Rect2, pack_f32_4(v)),
            VariantExt::Rect2i(v) => Self::from_inline(V::Rect2i, pack_i32_4(v)),
            VariantExt::Plane(v) => Self::from_inline(V::Plane, pack_f32_4(v)),
            VariantExt::Rid(r) => Self::from_inline(V::Rid, [r, 0]),
            VariantExt::Object(id) => Self::from_inline(V::Object, [id, 0]),
            VariantExt::StringName(s) => Self::from_boxed(
                V::StringName,
                IrValue::String(s.clone()),
                VariantExt::StringName(s),
            ),
            VariantExt::Transform3D(m) => Self::from_boxed(
                V::Transform3D,
                IrValue::Vec3([m[9], m[10], m[11]]),
                VariantExt::Transform3D(m),
            ),
            other => {
                let ty = match &other {
                    VariantExt::Aabb(_) => V::Aabb,
                    VariantExt::Transform2D(_) => V::Transform2D,
                    VariantExt::Basis(_) => V::Basis,
                    VariantExt::Projection(_) => V::Projection,
                    VariantExt::Callable { .. } => V::Callable,
                    VariantExt::Signal { .. } => V::Signal,
                    VariantExt::PackedByteArray(_) => V::PackedByteArray,
                    VariantExt::PackedInt32Array(_) => V::PackedInt32Array,
                    VariantExt::PackedInt64Array(_) => V::PackedInt64Array,
                    VariantExt::PackedFloat32Array(_) => V::PackedFloat32Array,
                    VariantExt::PackedFloat64Array(_) => V::PackedFloat64Array,
                    VariantExt::PackedStringArray(_) => V::PackedStringArray,
                    VariantExt::PackedVector2Array(_) => V::PackedVector2Array,
                    VariantExt::PackedVector3Array(_) => V::PackedVector3Array,
                    VariantExt::PackedColorArray(_) => V::PackedColorArray,
                    VariantExt::PackedVector4Array(_) => V::PackedVector4Array,
                    _ => V::Nil,
                };
                Self::from_boxed(ty, IrValue::Nil, other)
            }
        }
    }

    pub fn effective_type(&self) -> GDExtensionVariantType {
        GDExtensionVariantType::from_u32(self.tag).unwrap_or(GDExtensionVariantType::Nil)
    }

    /// Converts this ABI variant into an owned [`IrValue`].
    #[must_use]
    pub fn to_ir_value(&self) -> IrValue {
        if self.flags == ABI_VARIANT_FLAG_BOXED {
            return self
                .boxed_ref()
                .map(|b| b.val.clone())
                .unwrap_or(IrValue::Nil);
        }
        use GDExtensionVariantType as V;
        match self.effective_type() {
            V::Nil => IrValue::Nil,
            V::Bool => IrValue::Bool(self.payload[0] != 0),
            V::Int | V::Rid | V::Object => IrValue::I64(self.payload[0] as i64),
            V::Float => IrValue::F64(f64::from_bits(self.payload[0])),
            V::Vector2 => IrValue::Vec2(unpack_f32_2(self.payload)),
            V::Vector3 => IrValue::Vec3(unpack_f32_3(self.payload)),
            V::Quaternion => IrValue::Quat(unpack_f32_4(self.payload)),
            V::Color => IrValue::Color(unpack_f32_4(self.payload)),
            _ => IrValue::Nil,
        }
    }

    /// Converts this ABI variant into its [`VariantExt`] representation, if any.
    #[must_use]
    pub fn to_ext(&self) -> VariantExt {
        if self.flags == ABI_VARIANT_FLAG_BOXED {
            return self
                .boxed_ref()
                .map(|b| b.ext.clone())
                .unwrap_or(VariantExt::None);
        }
        use GDExtensionVariantType as V;
        match self.effective_type() {
            V::Vector2i => VariantExt::Vector2i(unpack_i32_2(self.payload)),
            V::Vector3i => VariantExt::Vector3i(unpack_i32_3(self.payload)),
            V::Vector4 => VariantExt::Vector4(unpack_f32_4(self.payload)),
            V::Vector4i => VariantExt::Vector4i(unpack_i32_4(self.payload)),
            V::Rect2 => VariantExt::Rect2(unpack_f32_4(self.payload)),
            V::Rect2i => VariantExt::Rect2i(unpack_i32_4(self.payload)),
            V::Plane => VariantExt::Plane(unpack_f32_4(self.payload)),
            V::Rid => VariantExt::Rid(self.payload[0]),
            V::Object => VariantExt::Object(self.payload[0]),
            _ => VariantExt::None,
        }
    }

    fn as_str(&self) -> Option<&str> {
        let boxed = self.boxed_ref()?;
        match (&boxed.ext, &boxed.val) {
            (VariantExt::StringName(s), _) => Some(s.as_str()),
            (_, IrValue::String(s) | IrValue::NodePath(s) | IrValue::ResourcePath(s)) => {
                Some(s.as_str())
            }
            _ => None,
        }
    }

    fn as_vec2(&self) -> Option<[f32; 2]> {
        (self.flags == ABI_VARIANT_FLAG_INLINE
            && self.effective_type() == GDExtensionVariantType::Vector2)
            .then(|| unpack_f32_2(self.payload))
    }

    fn as_vec3(&self) -> Option<[f32; 3]> {
        (self.flags == ABI_VARIANT_FLAG_INLINE
            && self.effective_type() == GDExtensionVariantType::Vector3)
            .then(|| unpack_f32_3(self.payload))
    }

    fn as_quat(&self) -> Option<[f32; 4]> {
        (self.flags == ABI_VARIANT_FLAG_INLINE
            && self.effective_type() == GDExtensionVariantType::Quaternion)
            .then(|| unpack_f32_4(self.payload))
    }

    fn as_color(&self) -> Option<[f32; 4]> {
        (self.flags == ABI_VARIANT_FLAG_INLINE
            && self.effective_type() == GDExtensionVariantType::Color)
            .then(|| unpack_f32_4(self.payload))
    }

    fn as_transform3d(&self) -> Option<[f32; 12]> {
        match self.boxed_ref().map(|b| &b.ext) {
            Some(VariantExt::Transform3D(t)) => Some(*t),
            _ => None,
        }
    }

    fn as_rid(&self) -> Option<u64> {
        (self.flags == ABI_VARIANT_FLAG_INLINE
            && self.effective_type() == GDExtensionVariantType::Rid)
            .then_some(self.payload[0])
    }

    fn as_object_id(&self) -> Option<u64> {
        (self.flags == ABI_VARIANT_FLAG_INLINE
            && self.effective_type() == GDExtensionVariantType::Object)
            .then_some(self.payload[0])
    }

    fn get_named_scalar(&self, field: &str) -> Option<f32> {
        if let Some(v) = self.as_vec2() {
            return match field {
                "x" => Some(v[0]),
                "y" => Some(v[1]),
                _ => None,
            };
        }
        if let Some(v) = self.as_vec3() {
            return match field {
                "x" => Some(v[0]),
                "y" => Some(v[1]),
                "z" => Some(v[2]),
                _ => None,
            };
        }
        if let Some(c) = self.as_color() {
            return match field {
                "r" => Some(c[0]),
                "g" => Some(c[1]),
                "b" => Some(c[2]),
                "a" => Some(c[3]),
                _ => None,
            };
        }
        None
    }

    fn set_named_scalar(&mut self, field: &str, value: f32) -> bool {
        if let Some(mut v) = self.as_vec2() {
            match field {
                "x" => v[0] = value,
                "y" => v[1] = value,
                _ => return false,
            }
            self.payload = pack_f32_2(v);
            return true;
        }
        if let Some(mut v) = self.as_vec3() {
            match field {
                "x" => v[0] = value,
                "y" => v[1] = value,
                "z" => v[2] = value,
                _ => return false,
            }
            self.payload = pack_f32_3(v);
            return true;
        }
        if let Some(mut c) = self.as_color() {
            match field {
                "r" => c[0] = value,
                "g" => c[1] = value,
                "b" => c[2] = value,
                "a" => c[3] = value,
                _ => return false,
            }
            self.payload = pack_f32_4(c);
            return true;
        }
        false
    }

    fn stringify_repr(&self) -> String {
        if let Some(b) = self.boxed_ref() {
            return match &b.ext {
                VariantExt::None => format!("{:?}", b.val),
                other => format!("{other:?}"),
            };
        }
        match self.to_ext() {
            VariantExt::None => format!("{:?}", self.to_ir_value()),
            other => format!("{other:?}"),
        }
    }
}

/// Exact 8-byte opaque Godot 4.4 C-ABI `String` handle (`GDExtensionStringPtr`).
///
/// Stores an owned heap `*mut String` (or null for the empty string), matching
/// Godot 4.4's `sizeof(String) == 8` on 64-bit targets.
#[repr(C)]
#[derive(Debug)]
pub struct AbiString {
    ptr: *mut String,
}

const _: () = assert!(std::mem::size_of::<AbiString>() == 8);
const _: () = assert!(std::mem::align_of::<AbiString>() == 8);

// SAFETY: `AbiString` uniquely owns its heap `String` (like `Option<Box<String>>`).
unsafe impl Send for AbiString {}
// SAFETY: Shared `&AbiString` references only read the owned immutable `String`.
unsafe impl Sync for AbiString {}

impl Default for AbiString {
    fn default() -> Self {
        Self {
            ptr: core::ptr::null_mut(),
        }
    }
}

impl Drop for AbiString {
    fn drop(&mut self) {
        self.destroy_in_place();
    }
}

impl Clone for AbiString {
    fn clone(&self) -> Self {
        Self::new(self.as_str())
    }
}

impl PartialEq for AbiString {
    fn eq(&self, other: &Self) -> bool {
        self.as_str() == other.as_str()
    }
}

impl Eq for AbiString {}

impl AbiString {
    pub fn new(text: impl Into<String>) -> Self {
        let s = text.into();
        if s.is_empty() {
            Self::default()
        } else {
            Self {
                ptr: Box::into_raw(Box::new(s)),
            }
        }
    }

    #[must_use]
    pub fn as_str(&self) -> &str {
        if self.ptr.is_null() {
            ""
        } else {
            // SAFETY: Non-null `self.ptr` was allocated via `Box::into_raw(Box::new(String))`
            // in `AbiString::new` and stays valid until `destroy_in_place` / `Drop`.
            unsafe { (&*self.ptr).as_str() }
        }
    }

    /// Reclaims the owned heap `String` (if non-null) and clears the handle to null.
    ///
    /// Idempotent and double-free safe.
    pub fn destroy_in_place(&mut self) {
        let ptr = core::mem::replace(&mut self.ptr, core::ptr::null_mut());
        if !ptr.is_null() {
            // SAFETY: `ptr` was created via `Box::into_raw(Box::new(String))` and was just
            // cleared from `self.ptr`, preventing any double-free.
            unsafe { drop(Box::from_raw(ptr)) };
        }
    }
}

/// Exact 8-byte opaque Godot 4.4 C-ABI `StringName` handle (`GDExtensionStringNamePtr`).
///
/// Stores an owned heap `*mut String` (or null for the empty name), matching
/// Godot 4.4's `sizeof(StringName) == 8` on 64-bit targets.
#[repr(C)]
#[derive(Debug)]
pub struct AbiStringName {
    ptr: *mut String,
}

const _: () = assert!(std::mem::size_of::<AbiStringName>() == 8);
const _: () = assert!(std::mem::align_of::<AbiStringName>() == 8);

// SAFETY: `AbiStringName` uniquely owns its heap `String` (like `Option<Box<String>>`).
unsafe impl Send for AbiStringName {}
// SAFETY: Shared `&AbiStringName` references only read the owned immutable `String`.
unsafe impl Sync for AbiStringName {}

impl Default for AbiStringName {
    fn default() -> Self {
        Self {
            ptr: core::ptr::null_mut(),
        }
    }
}

impl Drop for AbiStringName {
    fn drop(&mut self) {
        self.destroy_in_place();
    }
}

impl Clone for AbiStringName {
    fn clone(&self) -> Self {
        Self::new(self.as_str())
    }
}

impl PartialEq for AbiStringName {
    fn eq(&self, other: &Self) -> bool {
        self.as_str() == other.as_str()
    }
}

impl Eq for AbiStringName {}

impl AbiStringName {
    pub fn new(name: impl Into<String>) -> Self {
        let s = name.into();
        if s.is_empty() {
            Self::default()
        } else {
            Self {
                ptr: Box::into_raw(Box::new(s)),
            }
        }
    }

    #[must_use]
    pub fn as_str(&self) -> &str {
        if self.ptr.is_null() {
            ""
        } else {
            // SAFETY: Non-null `self.ptr` was allocated via `Box::into_raw(Box::new(String))`
            // in `AbiStringName::new` and stays valid until `destroy_in_place` / `Drop`.
            unsafe { (&*self.ptr).as_str() }
        }
    }

    /// Reclaims the owned heap `String` (if non-null) and clears the handle to null.
    ///
    /// Idempotent and double-free safe.
    pub fn destroy_in_place(&mut self) {
        let ptr = core::mem::replace(&mut self.ptr, core::ptr::null_mut());
        if !ptr.is_null() {
            // SAFETY: `ptr` was created via `Box::into_raw(Box::new(String))` and was just
            // cleared from `self.ptr`, preventing any double-free.
            unsafe { drop(Box::from_raw(ptr)) };
        }
    }
}

/// Backing data for an allocated C-ABI `Object`.
#[repr(C)]
#[derive(Debug, Clone)]
pub struct AbiObject {
    pub class_name: String,
    pub instance_id: u64,
    pub extension_instance: GDExtensionClassInstancePtr,
    pub extension_userdata: *mut c_void,
}

// ---------------------------------------------------------------------------
// 5. Memory Allocation Wrappers (Custom 16-byte Aligned Allocator)
// ---------------------------------------------------------------------------

#[repr(C)]
#[derive(Debug)]
struct AllocHeader {
    size: usize,
    align: usize,
}

const ALLOC_ALIGN: usize = 16;
const ALLOC_HEADER_SIZE: usize = std::mem::size_of::<AllocHeader>();
const _: () = assert!(ALLOC_HEADER_SIZE == 16);
const _: () = assert!(std::mem::align_of::<AllocHeader>() <= ALLOC_ALIGN);

fn alloc_layout(p_bytes: usize) -> Option<std::alloc::Layout> {
    let total_bytes = ALLOC_HEADER_SIZE.checked_add(p_bytes)?;
    std::alloc::Layout::from_size_align(total_bytes, ALLOC_ALIGN).ok()
}

/// # Safety
/// Caller must ensure pointer returned is freed with `gdext_mem_free`.
pub unsafe extern "C" fn gdext_mem_alloc(p_bytes: usize) -> *mut c_void {
    if p_bytes == 0 {
        return core::ptr::null_mut();
    }
    let Some(layout) = alloc_layout(p_bytes) else {
        return core::ptr::null_mut();
    };
    // SAFETY: `layout` has non-zero size (`ALLOC_HEADER_SIZE + p_bytes <= isize::MAX - 15`)
    // and valid power-of-two alignment (`ALLOC_ALIGN == 16`).
    let raw = unsafe { std::alloc::alloc(layout) };
    if raw.is_null() {
        return core::ptr::null_mut();
    }
    // SAFETY: `raw` is non-null, 16-byte aligned, and spans `ALLOC_HEADER_SIZE + p_bytes`
    // bytes, so writing `AllocHeader` at offset 0 and returning `raw.add(ALLOC_HEADER_SIZE)`
    // stays strictly within the allocated object.
    unsafe {
        let header = raw as *mut AllocHeader;
        (*header).size = p_bytes;
        (*header).align = ALLOC_ALIGN;
        raw.add(ALLOC_HEADER_SIZE) as *mut c_void
    }
}

/// # Safety
/// Godot 4.3/4.4 `mem_alloc2` entrypoint.
pub unsafe extern "C" fn gdext_mem_alloc2(
    p_bytes: usize,
    _p_pad_align: GDExtensionBool,
) -> *mut c_void {
    // SAFETY: Delegating to 16-byte aligned allocator.
    unsafe { gdext_mem_alloc(p_bytes) }
}

/// # Safety
/// `p_ptr` must be a pointer returned by `gdext_mem_alloc` or null.
pub unsafe extern "C" fn gdext_mem_free(p_ptr: *mut c_void) {
    if p_ptr.is_null() {
        return;
    }
    // SAFETY: `p_ptr` is non-null and preceded by `AllocHeader` written in `gdext_mem_alloc`.
    unsafe {
        let raw = (p_ptr as *mut u8).sub(ALLOC_HEADER_SIZE);
        let header = raw as *mut AllocHeader;
        let size = (*header).size;
        let align = (*header).align;
        let Some(total_bytes) = ALLOC_HEADER_SIZE.checked_add(size) else {
            return;
        };
        if let Ok(layout) = std::alloc::Layout::from_size_align(total_bytes, align) {
            std::alloc::dealloc(raw, layout);
        }
    }
}

/// # Safety
/// Godot 4.3/4.4 `mem_free2` entrypoint.
pub unsafe extern "C" fn gdext_mem_free2(p_ptr: *mut c_void, _p_pad_align: GDExtensionBool) {
    // SAFETY: Delegating to gdext_mem_free.
    unsafe { gdext_mem_free(p_ptr) }
}

/// # Safety
/// `p_ptr` must be a pointer returned by `gdext_mem_alloc` or null.
pub unsafe extern "C" fn gdext_mem_realloc(p_ptr: *mut c_void, p_bytes: usize) -> *mut c_void {
    if p_ptr.is_null() {
        // SAFETY: Pointer is null, delegating to mem_alloc.
        return unsafe { gdext_mem_alloc(p_bytes) };
    }
    if p_bytes == 0 {
        // SAFETY: Delegating to mem_free for zero byte allocation.
        unsafe { gdext_mem_free(p_ptr) };
        return core::ptr::null_mut();
    }
    if alloc_layout(p_bytes).is_none() {
        return core::ptr::null_mut();
    }
    // SAFETY: Reading `AllocHeader` written immediately before `p_ptr` during `gdext_mem_alloc`.
    let old_size = unsafe {
        let raw = (p_ptr as *mut u8).sub(ALLOC_HEADER_SIZE);
        let header = raw as *mut AllocHeader;
        (*header).size
    };
    // SAFETY: Allocating new memory buffer for resized allocation.
    let new_ptr = unsafe { gdext_mem_alloc(p_bytes) };
    if new_ptr.is_null() {
        return core::ptr::null_mut();
    }
    let copy_len = old_size.min(p_bytes);
    // SAFETY: Both `p_ptr` and `new_ptr` are distinct, non-null allocations valid for at least
    // `copy_len` bytes, and `p_ptr` is freed after copying.
    unsafe {
        core::ptr::copy_nonoverlapping(p_ptr as *const u8, new_ptr as *mut u8, copy_len);
        gdext_mem_free(p_ptr);
    }
    new_ptr
}

/// # Safety
/// Godot 4.3/4.4 `mem_realloc2` entrypoint.
pub unsafe extern "C" fn gdext_mem_realloc2(
    p_ptr: *mut c_void,
    p_bytes: usize,
    _p_pad_align: GDExtensionBool,
) -> *mut c_void {
    // SAFETY: Delegating to gdext_mem_realloc.
    unsafe { gdext_mem_realloc(p_ptr, p_bytes) }
}

// ---------------------------------------------------------------------------
// 6. Global Extension Class Registry & Diagnostics
// ---------------------------------------------------------------------------

static NEXT_OBJECT_INSTANCE_ID: AtomicU64 = AtomicU64::new(1000);

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DiagnosticEntry {
    pub level: &'static str,
    pub description: String,
    pub message: String,
    pub function: String,
    pub file: String,
    pub line: i32,
    pub editor_notify: bool,
}

#[derive(Debug, Default)]
pub struct RegisteredMethod {
    pub name: String,
    pub userdata: *mut c_void,
    pub call_func: GDExtensionClassMethodCall,
    pub ptrcall_func: GDExtensionClassMethodPtrCall,
    pub flags: u32,
    pub has_return_value: bool,
}

// SAFETY: Function pointers and raw userdata are managed by host lifecycle.
unsafe impl Send for RegisteredMethod {}
// SAFETY: Function pointers and raw userdata are managed by host lifecycle across threads.
unsafe impl Sync for RegisteredMethod {}

#[derive(Debug, Default)]
pub struct RegisteredProperty {
    pub name: String,
    pub property_type: GDExtensionVariantType,
    pub hint: u32,
    pub hint_string: String,
    pub usage: u32,
    pub setter: String,
    pub getter: String,
}

#[derive(Debug, Default)]
pub struct RegisteredSignal {
    pub name: String,
    pub argument_names: Vec<String>,
}

#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct RegisteredVirtualMethod {
    pub name: String,
    pub flags: u32,
    pub argument_count: u32,
}

#[derive(Debug, Default)]
pub struct RegisteredExtensionClass {
    pub name: String,
    pub parent_name: String,
    pub library_key: usize,
    pub is_virtual: bool,
    pub is_abstract: bool,
    pub is_exposed: bool,
    pub is_runtime: bool,
    pub creation_info: GDExtensionClassCreationInfo3,
    pub creation_info4: Option<GDExtensionClassCreationInfo4>,
    pub methods: HashMap<String, RegisteredMethod>,
    pub virtual_methods: HashMap<String, RegisteredVirtualMethod>,
    pub properties: HashMap<String, RegisteredProperty>,
    pub property_groups: Vec<(String, String)>,
    pub signals: HashMap<String, RegisteredSignal>,
    pub integer_constants: HashMap<String, i64>,
}

// SAFETY: Internal raw pointers in creation_info are managed by the host.
unsafe impl Send for RegisteredExtensionClass {}
// SAFETY: Internal raw pointers in creation_info are read-only across threads.
unsafe impl Sync for RegisteredExtensionClass {}

#[derive(Debug)]
struct MethodBindEntry {
    class_name: String,
    method_name: String,
    #[allow(dead_code)]
    hash: i64,
}

#[derive(Debug)]
struct InstanceBindingEntry {
    binding: *mut c_void,
    free_callback: Option<
        unsafe extern "C" fn(p_token: *mut c_void, p_instance: *mut c_void, p_binding: *mut c_void),
    >,
}

// SAFETY: Instance binding pointers are host-managed per extension token.
unsafe impl Send for InstanceBindingEntry {}
// SAFETY: Instance binding pointers are host-managed per extension token.
unsafe impl Sync for InstanceBindingEntry {}

#[derive(Debug, Default)]
pub struct GlobalExtensionRegistry {
    pub classes: HashMap<String, RegisteredExtensionClass>,
    pub singletons: HashMap<String, *mut c_void>,
    pub library_paths: HashMap<usize, String>,
    pub diagnostics: Vec<DiagnosticEntry>,
    objects: HashMap<u64, *mut c_void>,
    class_tags: HashMap<String, *mut c_void>,
    method_binds: HashMap<(String, String), *mut c_void>,
    instance_bindings: HashMap<(usize, usize), InstanceBindingEntry>,
}

// SAFETY: Pointers are protected behind RwLock.
unsafe impl Send for GlobalExtensionRegistry {}
// SAFETY: Pointers are protected behind RwLock across threads.
unsafe impl Sync for GlobalExtensionRegistry {}

static BUILTIN_SINGLETON_NAMES: &[&str] = &[
    "RenderingServer",
    "PhysicsServer3D",
    "PhysicsServer2D",
    "NavigationServer3D",
    "NavigationServer2D",
    "AudioServer",
    "Input",
    "InputMap",
    "DisplayServer",
    "Engine",
    "Time",
    "ResourceLoader",
    "XRServer",
    "Performance",
];

static REGISTRY: LazyLock<RwLock<GlobalExtensionRegistry>> = LazyLock::new(|| {
    let mut reg = GlobalExtensionRegistry::default();
    for &singleton_name in BUILTIN_SINGLETON_NAMES {
        let id = NEXT_OBJECT_INSTANCE_ID.fetch_add(1, Ordering::Relaxed);
        let obj = Box::into_raw(Box::new(AbiObject {
            class_name: singleton_name.to_owned(),
            instance_id: id,
            extension_instance: core::ptr::null_mut(),
            extension_userdata: core::ptr::null_mut(),
        }));
        reg.objects.insert(id, obj as *mut c_void);
        reg.singletons
            .insert(singleton_name.to_owned(), obj as *mut c_void);
    }
    RwLock::new(reg)
});

pub fn access_registry<R>(f: impl FnOnce(&mut GlobalExtensionRegistry) -> R) -> R {
    let mut lock = REGISTRY
        .write()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    f(&mut lock)
}

// ---------------------------------------------------------------------------
// 7. C-ABI Interface Implementations
// ---------------------------------------------------------------------------

static VERSION_STR: &[u8] = b"4.4.0.stable.Foreplay\0";
static VERSION_STATUS: &[u8] = b"stable\0";
static VERSION_BUILD: &[u8] = b"Foreplay\0";
static VERSION_HASH: &[u8] = b"foreplay-godot44\0";

/// # Safety
/// `r_godot_version` must be valid for writing.
pub unsafe extern "C" fn gdext_get_godot_version(r_godot_version: *mut GDExtensionGodotVersion) {
    if !r_godot_version.is_null() {
        // SAFETY: r_godot_version is non-null and valid for writing GDExtensionGodotVersion.
        unsafe {
            *r_godot_version = GDExtensionGodotVersion {
                major: 4,
                minor: 4,
                patch: 0,
                string: VERSION_STR.as_ptr() as *const c_char,
            };
        }
    }
}

/// # Safety
/// `r_godot_version` must be valid for writing.
pub unsafe extern "C" fn gdext_get_godot_version2(r_godot_version: *mut GDExtensionGodotVersion2) {
    if !r_godot_version.is_null() {
        // SAFETY: r_godot_version is non-null and valid for writing GDExtensionGodotVersion2.
        unsafe {
            *r_godot_version = GDExtensionGodotVersion2 {
                major: 4,
                minor: 4,
                patch: 0,
                hex: 0x0004_0400,
                status: VERSION_STATUS.as_ptr() as *const c_char,
                build: VERSION_BUILD.as_ptr() as *const c_char,
                hash: VERSION_HASH.as_ptr() as *const c_char,
                timestamp: 0,
                string: VERSION_STR.as_ptr() as *const c_char,
            };
        }
    }
}

fn cstr_or_empty(ptr: *const c_char) -> String {
    if ptr.is_null() {
        String::new()
    } else {
        // SAFETY: Caller passes valid null-terminated C string when non-null.
        unsafe { CStr::from_ptr(ptr).to_string_lossy().into_owned() }
    }
}

fn push_diagnostic(
    level: &'static str,
    p_description: *const c_char,
    p_message: *const c_char,
    p_function: *const c_char,
    p_file: *const c_char,
    p_line: i32,
    p_editor_notify: GDExtensionBool,
) {
    let entry = DiagnosticEntry {
        level,
        description: cstr_or_empty(p_description),
        message: cstr_or_empty(p_message),
        function: cstr_or_empty(p_function),
        file: cstr_or_empty(p_file),
        line: p_line,
        editor_notify: p_editor_notify != 0,
    };
    access_registry(|reg| {
        if reg.diagnostics.len() >= 256 {
            reg.diagnostics.remove(0);
        }
        reg.diagnostics.push(entry);
    });
}

macro_rules! define_diag_fns {
    ($(($basic:ident, $with_msg:ident, $level:literal)),* $(,)?) => {
        $(
            /// # Safety
            /// Pointers must be valid C strings or null.
            pub unsafe extern "C" fn $basic(
                p_description: *const c_char,
                p_function: *const c_char,
                p_file: *const c_char,
                p_line: i32,
                p_editor_notify: GDExtensionBool,
            ) {
                push_diagnostic($level, p_description, core::ptr::null(), p_function, p_file, p_line, p_editor_notify);
            }

            /// # Safety
            /// Pointers must be valid C strings or null.
            pub unsafe extern "C" fn $with_msg(
                p_description: *const c_char,
                p_message: *const c_char,
                p_function: *const c_char,
                p_file: *const c_char,
                p_line: i32,
                p_editor_notify: GDExtensionBool,
            ) {
                push_diagnostic($level, p_description, p_message, p_function, p_file, p_line, p_editor_notify);
            }
        )*
    };
}

define_diag_fns! {
    (gdext_print_error, gdext_print_error_with_message, "error"),
    (gdext_print_warning, gdext_print_warning_with_message, "warning"),
    (gdext_print_script_error, gdext_print_script_error_with_message, "script_error"),
}

/// # Safety
/// `p_name` must point to a valid `AbiStringName` or be null.
pub unsafe extern "C" fn gdext_get_native_struct_size(
    p_name: GDExtensionConstStringNamePtr,
) -> u64 {
    if p_name.is_null() {
        return 0;
    }
    // SAFETY: `p_name` is non-null and points to an initialized 8-byte `AbiStringName`.
    let name = unsafe { (&*(p_name as *const AbiStringName)).as_str() };
    match name {
        "ObjectID" | "AudioFrame" => 8,
        "ScriptLanguageExtensionProfilingInfo" => 32,
        "CaretInfo" => 36,
        "Glyph" => 40,
        "PhysicsServer3DExtensionRayResult" | "PhysicsServer2DExtensionRayResult" => 48,
        "PhysicsServer2DExtensionMotionResult" | "PhysicsServer3DExtensionMotionCollision" => 64,
        "PhysicsServer3DExtensionMotionResult" => 128,
        _ => 0,
    }
}

/// # Safety
/// `r_dest` must be aligned and valid for writing `AbiVariant`.
pub unsafe extern "C" fn gdext_variant_new_nil(r_dest: GDExtensionVariantPtr) {
    if !r_dest.is_null() {
        // SAFETY: r_dest is non-null and valid for writing an AbiVariant.
        unsafe {
            core::ptr::write(r_dest as *mut AbiVariant, AbiVariant::new(IrValue::Nil));
        }
    }
}

/// # Safety
/// `r_dest` must be valid for writing, `p_src` must point to valid `AbiVariant`.
pub unsafe extern "C" fn gdext_variant_new_copy(
    r_dest: GDExtensionVariantPtr,
    p_src: GDExtensionConstVariantPtr,
) {
    if !r_dest.is_null() && !p_src.is_null() && !core::ptr::eq(r_dest, p_src) {
        // SAFETY: Both pointers are distinct, non-null, 8-byte aligned 24-byte `AbiVariant`
        // slots; `p_src` is initialized and `r_dest` is valid uninitialized storage.
        unsafe {
            let src = &*(p_src as *const AbiVariant);
            core::ptr::write(r_dest as *mut AbiVariant, src.clone());
        }
    }
}

/// # Safety
/// `p_self` must point to initialized `AbiVariant` or be null.
pub unsafe extern "C" fn gdext_variant_destroy(p_self: GDExtensionVariantPtr) {
    if !p_self.is_null() {
        // SAFETY: `p_self` is non-null and points to an initialized 24-byte `AbiVariant`.
        // `destroy_in_place` reclaims any boxed payload and resets the slot to inline `Nil`,
        // making repeated destroy or subsequent Rust `Drop` idempotent and double-free safe.
        unsafe {
            (&mut *(p_self as *mut AbiVariant)).destroy_in_place();
        }
    }
}

/// # Safety
/// `p_self` must point to initialized `AbiVariant`.
pub unsafe extern "C" fn gdext_variant_get_type(
    p_self: GDExtensionConstVariantPtr,
) -> GDExtensionVariantType {
    if p_self.is_null() {
        return GDExtensionVariantType::Nil;
    }
    // SAFETY: p_self is non-null, points to valid AbiVariant.
    let var = unsafe { &*(p_self as *const AbiVariant) };
    var.effective_type()
}

/// # Safety
/// Pointers must be valid.
pub unsafe extern "C" fn gdext_variant_get_type_name(
    p_type: GDExtensionVariantType,
    r_name: GDExtensionStringPtr,
) {
    if !r_name.is_null() {
        let s = format!("{p_type:?}");
        // SAFETY: r_name is valid for writing AbiString.
        unsafe {
            core::ptr::write(r_name as *mut AbiString, AbiString::new(s));
        }
    }
}

/// # Safety
/// Valid `AbiVariant` and `AbiString` storage.
pub unsafe extern "C" fn gdext_variant_stringify(
    p_self: GDExtensionConstVariantPtr,
    r_dest: GDExtensionStringPtr,
) {
    if !r_dest.is_null() {
        let s = if p_self.is_null() {
            "null".to_string()
        } else {
            // SAFETY: `p_self` points to an initialized 24-byte `AbiVariant`.
            let var = unsafe { &*(p_self as *const AbiVariant) };
            var.stringify_repr()
        };
        // SAFETY: `r_dest` is non-null and valid for writing an 8-byte `AbiString`.
        unsafe {
            core::ptr::write(r_dest as *mut AbiString, AbiString::new(s));
        }
    }
}

/// # Safety
/// Valid `AbiVariant` storage and argument array.
pub unsafe extern "C" fn gdext_variant_call(
    p_self: GDExtensionVariantPtr,
    p_method: GDExtensionConstStringNamePtr,
    p_args: *const GDExtensionConstVariantPtr,
    p_argument_count: GDExtensionInt,
    r_return: GDExtensionVariantPtr,
    r_error: *mut GDExtensionCallError,
) {
    let mut err = GDExtensionCallError::default();
    let mut ret_var = AbiVariant::new(IrValue::Nil);

    if p_self.is_null() || p_method.is_null() {
        err.error = GDExtensionCallErrorType::InstanceIsNull;
    } else {
        // SAFETY: Read `p_method` and `p_args` via shared references FIRST so aliasing
        // cases like `vec.dot(vec)` or `arr.push_back(arr)` (`p_args[i] == p_self`) never
        // create simultaneous `&mut` and `&` borrows of `p_self`.
        let (method_name, args) = unsafe {
            let m = (&*(p_method as *const AbiStringName)).as_str().to_owned();
            let a = collect_variant_args(p_args, p_argument_count);
            (m, a)
        };
        // SAFETY: All shared reads of `p_args` have ended; `p_self` is non-null and initialized.
        let target = unsafe { &mut *(p_self as *mut AbiVariant) };
        match dispatch_variant_builtin_method(target, &method_name, &args) {
            Ok(out) => ret_var = out,
            Err(call_err) => err = call_err,
        }
    }

    if !r_return.is_null() {
        if !p_self.is_null() && core::ptr::eq(r_return, p_self) {
            // SAFETY: `r_return` aliases the initialized `p_self` and the earlier `&mut`
            // borrow has ended; assigning drops any prior boxed payload without leaking.
            unsafe { *(r_return as *mut AbiVariant) = ret_var };
        } else {
            // SAFETY: `r_return` is non-null uninitialized 24-byte `AbiVariant` storage.
            unsafe { core::ptr::write(r_return as *mut AbiVariant, ret_var) };
        }
    }
    if !r_error.is_null() {
        // SAFETY: r_error verified non-null.
        unsafe {
            *r_error = err;
        }
    }
}

/// # Safety
/// Valid `AbiVariant` storage and argument array.
pub unsafe extern "C" fn gdext_variant_call_static(
    p_type: GDExtensionVariantType,
    p_method: GDExtensionConstStringNamePtr,
    p_args: *const GDExtensionConstVariantPtr,
    p_argument_count: GDExtensionInt,
    r_return: GDExtensionVariantPtr,
    r_error: *mut GDExtensionCallError,
) {
    let mut dummy = AbiVariant::new(match p_type {
        GDExtensionVariantType::String => IrValue::String(String::new()),
        GDExtensionVariantType::Vector2 => IrValue::Vec2([0.0, 0.0]),
        GDExtensionVariantType::Vector3 => IrValue::Vec3([0.0, 0.0, 0.0]),
        _ => IrValue::Nil,
    });
    // SAFETY: Forwarding to gdext_variant_call with initialized temporary receiver.
    unsafe {
        gdext_variant_call(
            (&mut dummy as *mut AbiVariant) as GDExtensionVariantPtr,
            p_method,
            p_args,
            p_argument_count,
            r_return,
            r_error,
        );
    }
}

/// # Safety
/// Valid `AbiVariant` storage.
pub unsafe extern "C" fn gdext_variant_evaluate(
    p_op: u32,
    p_a: GDExtensionConstVariantPtr,
    p_b: GDExtensionConstVariantPtr,
    r_dest: GDExtensionVariantPtr,
    r_valid: *mut GDExtensionBool,
) {
    let mut valid = 0u8;
    let mut result = AbiVariant::new(IrValue::Nil);

    if let Some(op) = GDExtensionVariantOperator::from_u32(p_op)
        && !p_a.is_null()
    {
        // SAFETY: p_a verified non-null.
        let a = unsafe { &*(p_a as *const AbiVariant) };
        let b_opt = if p_b.is_null() {
            None
        } else {
            Some({
                // SAFETY: p_b checked non-null above.
                unsafe { &*(p_b as *const AbiVariant) }
            })
        };
        if let Some(res) = evaluate_variant_operator(op, a, b_opt) {
            result = res;
            valid = 1;
        }
    }

    if !r_dest.is_null() {
        // SAFETY: r_dest verified non-null.
        unsafe {
            core::ptr::write(r_dest as *mut AbiVariant, result);
        }
    }
    if !r_valid.is_null() {
        // SAFETY: r_valid verified non-null.
        unsafe {
            *r_valid = valid;
        }
    }
}

/// # Safety
/// Valid `AbiVariant` pointer.
pub unsafe extern "C" fn gdext_variant_booleanize(
    p_self: GDExtensionConstVariantPtr,
) -> GDExtensionBool {
    if p_self.is_null() {
        return 0;
    }
    // SAFETY: `p_self` is non-null and points to an initialized 24-byte `AbiVariant`.
    let var = unsafe { &*(p_self as *const AbiVariant) };
    u8::from(variant_truthy(var))
}

/// # Safety
/// Valid `AbiVariant` pointers.
pub unsafe extern "C" fn gdext_variant_duplicate(
    p_self: GDExtensionConstVariantPtr,
    r_dest: GDExtensionVariantPtr,
    _p_deep: GDExtensionBool,
) {
    // SAFETY: Delegating to variant_new_copy.
    unsafe {
        gdext_variant_new_copy(r_dest, p_self);
    }
}

fn fnv1a_step(mut hash: u64, bytes: &[u8]) -> u64 {
    for &b in bytes {
        hash ^= u64::from(b);
        hash = hash.wrapping_mul(0x0100_0000_01b3);
    }
    hash
}

/// # Safety
/// Valid `AbiVariant` pointer.
pub unsafe extern "C" fn gdext_variant_hash(p_self: GDExtensionConstVariantPtr) -> i64 {
    if p_self.is_null() {
        return 0;
    }
    // SAFETY: `p_self` is non-null and points to an initialized 24-byte `AbiVariant`.
    let var = unsafe { &*(p_self as *const AbiVariant) };
    let mut out = 0xcbf2_9ce4_8422_2325_u64;
    out = fnv1a_step(out, &(var.effective_type() as u32).to_le_bytes());
    if let Some(boxed) = var.boxed_ref() {
        match &boxed.ext {
            VariantExt::None => match &boxed.val {
                IrValue::String(s) | IrValue::NodePath(s) | IrValue::ResourcePath(s) => {
                    out = fnv1a_step(out, s.as_bytes());
                }
                IrValue::Array(arr) => out = fnv1a_step(out, &(arr.len() as u64).to_le_bytes()),
                IrValue::Map(map) => out = fnv1a_step(out, &(map.len() as u64).to_le_bytes()),
                _ => {}
            },
            VariantExt::StringName(s) => out = fnv1a_step(out, s.as_bytes()),
            VariantExt::PackedByteArray(v) => out = fnv1a_step(out, v),
            other => {
                let dbg = format!("{other:?}");
                out = fnv1a_step(out, dbg.as_bytes());
            }
        }
    } else {
        use GDExtensionVariantType as V;
        match var.effective_type() {
            V::Nil => {}
            V::Bool => out = fnv1a_step(out, &[u8::from(var.payload[0] != 0)]),
            V::Int | V::Rid | V::Object => out = fnv1a_step(out, &var.payload[0].to_le_bytes()),
            V::Float => out = fnv1a_step(out, &var.payload[0].to_le_bytes()),
            V::Vector2 => {
                for c in unpack_f32_2(var.payload) {
                    out = fnv1a_step(out, &c.to_bits().to_le_bytes());
                }
            }
            V::Vector3 => {
                for c in unpack_f32_3(var.payload) {
                    out = fnv1a_step(out, &c.to_bits().to_le_bytes());
                }
            }
            V::Quaternion | V::Color => {
                for c in unpack_f32_4(var.payload) {
                    out = fnv1a_step(out, &c.to_bits().to_le_bytes());
                }
            }
            _ => {
                let dbg = format!("{:?}", var.to_ext());
                out = fnv1a_step(out, dbg.as_bytes());
            }
        }
    }
    out as i64
}

/// # Safety
/// Valid `AbiVariant` pointers.
pub unsafe extern "C" fn gdext_variant_hash_compare(
    p_self: GDExtensionConstVariantPtr,
    p_other: GDExtensionConstVariantPtr,
) -> GDExtensionBool {
    if p_self.is_null() || p_other.is_null() {
        return u8::from(p_self.is_null() && p_other.is_null());
    }
    // SAFETY: Both pointers verified non-null.
    let (a, b) = unsafe {
        (
            &*(p_self as *const AbiVariant),
            &*(p_other as *const AbiVariant),
        )
    };
    u8::from(a == b)
}

/// # Safety
/// Valid variant type checking.
pub unsafe extern "C" fn gdext_variant_can_convert(
    p_from: GDExtensionVariantType,
    p_to: GDExtensionVariantType,
) -> GDExtensionBool {
    if p_from == p_to || p_to == GDExtensionVariantType::VariantMax {
        return 1;
    }
    use GDExtensionVariantType as V;
    let ok = matches!(
        (p_from, p_to),
        (V::Bool, V::Int | V::Float | V::String)
            | (V::Int, V::Bool | V::Float | V::String)
            | (V::Float, V::Bool | V::Int | V::String)
            | (V::String, V::StringName | V::NodePath)
            | (V::StringName, V::String | V::NodePath)
            | (V::NodePath, V::String | V::StringName)
            | (V::Vector2, V::Vector2i)
            | (V::Vector2i, V::Vector2)
            | (V::Vector3, V::Vector3i)
            | (V::Vector3i, V::Vector3)
            | (V::Vector4, V::Vector4i)
            | (V::Vector4i, V::Vector4)
            | (V::Basis, V::Quaternion | V::Transform3D)
            | (V::Quaternion, V::Basis)
            | (
                V::Array,
                V::PackedByteArray
                    | V::PackedInt32Array
                    | V::PackedFloat32Array
                    | V::PackedStringArray
                    | V::PackedVector3Array
            )
            | (
                V::PackedByteArray
                    | V::PackedInt32Array
                    | V::PackedFloat32Array
                    | V::PackedStringArray
                    | V::PackedVector3Array,
                V::Array
            )
            | (V::Nil, V::Object)
    );
    u8::from(ok)
}

/// # Safety
/// Valid strict variant type checking.
pub unsafe extern "C" fn gdext_variant_can_convert_strict(
    p_from: GDExtensionVariantType,
    p_to: GDExtensionVariantType,
) -> GDExtensionBool {
    if p_from == p_to {
        return 1;
    }
    use GDExtensionVariantType as V;
    let ok = matches!(
        (p_from, p_to),
        (V::Int, V::Float)
            | (V::String, V::StringName | V::NodePath)
            | (V::StringName, V::String)
            | (V::Vector2i, V::Vector2)
            | (V::Vector3i, V::Vector3)
            | (V::Vector4i, V::Vector4)
            | (V::Nil, V::Object)
    );
    u8::from(ok)
}

unsafe fn collect_variant_args(
    p_args: *const GDExtensionConstVariantPtr,
    p_argument_count: GDExtensionInt,
) -> Vec<AbiVariant> {
    let Ok(count) = usize::try_from(p_argument_count) else {
        return Vec::new();
    };
    if p_args.is_null()
        || count == 0
        || count
            .checked_mul(core::mem::size_of::<GDExtensionConstVariantPtr>())
            .is_none_or(|bytes| bytes > isize::MAX as usize)
    {
        return Vec::new();
    }
    // SAFETY: `p_args` is non-null, `count * size_of::<GDExtensionConstVariantPtr>() <= isize::MAX`,
    // and caller guarantees `p_args` points to `count` initialized variant pointer entries.
    let slice = unsafe { core::slice::from_raw_parts(p_args, count) };
    slice
        .iter()
        .map(|&ptr| {
            if ptr.is_null() {
                AbiVariant::new(IrValue::Nil)
            } else {
                // SAFETY: Non-null entry points to an initialized 24-byte `AbiVariant`.
                unsafe { (&*(ptr as *const AbiVariant)).clone() }
            }
        })
        .collect()
}

fn variant_as_f64(v: &AbiVariant) -> Option<f64> {
    if v.flags != ABI_VARIANT_FLAG_INLINE {
        return None;
    }
    use GDExtensionVariantType as V;
    match v.effective_type() {
        V::Float => Some(f64::from_bits(v.payload[0])),
        V::Int => Some((v.payload[0] as i64) as f64),
        V::Bool => Some(if v.payload[0] != 0 { 1.0 } else { 0.0 }),
        _ => None,
    }
}

fn variant_as_i64(v: &AbiVariant) -> Option<i64> {
    if v.flags != ABI_VARIANT_FLAG_INLINE {
        return None;
    }
    use GDExtensionVariantType as V;
    match v.effective_type() {
        V::Int => Some(v.payload[0] as i64),
        V::Bool => Some(i64::from(v.payload[0] != 0)),
        _ => None,
    }
}

fn variant_truthy(v: &AbiVariant) -> bool {
    if let Some(boxed) = v.boxed_ref() {
        return match &boxed.ext {
            VariantExt::None => match &boxed.val {
                IrValue::String(s) => !s.is_empty(),
                IrValue::Array(a) => !a.is_empty(),
                IrValue::Map(m) => !m.is_empty(),
                _ => true,
            },
            VariantExt::StringName(s) => !s.is_empty(),
            VariantExt::PackedByteArray(p) => !p.is_empty(),
            VariantExt::PackedInt32Array(p) => !p.is_empty(),
            VariantExt::PackedInt64Array(p) => !p.is_empty(),
            VariantExt::PackedFloat32Array(p) => !p.is_empty(),
            VariantExt::PackedFloat64Array(p) => !p.is_empty(),
            VariantExt::PackedStringArray(p) => !p.is_empty(),
            VariantExt::PackedVector2Array(p) => !p.is_empty(),
            VariantExt::PackedVector3Array(p) => !p.is_empty(),
            VariantExt::PackedColorArray(p) => !p.is_empty(),
            VariantExt::PackedVector4Array(p) => !p.is_empty(),
            _ => true,
        };
    }
    use GDExtensionVariantType as V;
    match v.effective_type() {
        V::Nil => false,
        V::Bool => v.payload[0] != 0,
        V::Int => (v.payload[0] as i64) != 0,
        V::Float => f64::from_bits(v.payload[0]) != 0.0,
        V::Rid | V::Object => v.payload[0] != 0,
        _ => true,
    }
}

fn abi_to_ir(v: &AbiVariant) -> IrValue {
    if let Some(boxed) = v.boxed_ref() {
        return match &boxed.ext {
            VariantExt::None => boxed.val.clone(),
            VariantExt::StringName(s) => IrValue::String(s.clone()),
            _ => boxed.val.clone(),
        };
    }
    use GDExtensionVariantType as V;
    match v.effective_type() {
        V::Vector4 | V::Rect2 | V::Plane => IrValue::Color(unpack_f32_4(v.payload)),
        _ => v.to_ir_value(),
    }
}

fn cmp_partial<T: PartialOrd>(op: GDExtensionVariantOperator, a: &T, b: &T) -> Option<bool> {
    use GDExtensionVariantOperator as Op;
    Some(match op {
        Op::Less => a < b,
        Op::LessEqual => a <= b,
        Op::Greater => a > b,
        Op::GreaterEqual => a >= b,
        _ => return None,
    })
}

fn evaluate_variant_operator(
    op: GDExtensionVariantOperator,
    a: &AbiVariant,
    b_opt: Option<&AbiVariant>,
) -> Option<AbiVariant> {
    use GDExtensionVariantOperator as Op;
    match op {
        Op::Positive => return Some(a.clone()),
        Op::Negate => {
            if a.flags != ABI_VARIANT_FLAG_INLINE {
                return None;
            }
            return match a.effective_type() {
                GDExtensionVariantType::Int => {
                    Some(AbiVariant::new(IrValue::I64((a.payload[0] as i64).wrapping_neg())))
                }
                GDExtensionVariantType::Float => {
                    Some(AbiVariant::new(IrValue::F64(-f64::from_bits(a.payload[0]))))
                }
                GDExtensionVariantType::Vector2 => {
                    let v = unpack_f32_2(a.payload);
                    Some(AbiVariant::new(IrValue::Vec2([-v[0], -v[1]])))
                }
                GDExtensionVariantType::Vector3 => {
                    let v = unpack_f32_3(a.payload);
                    Some(AbiVariant::new(IrValue::Vec3([-v[0], -v[1], -v[2]])))
                }
                _ => None,
            };
        }
        Op::BitNegate => return variant_as_i64(a).map(|i| AbiVariant::new(IrValue::I64(!i))),
        Op::Not => return Some(AbiVariant::new(IrValue::Bool(!variant_truthy(a)))),
        _ => {}
    }

    let b = b_opt?;
    match op {
        Op::Equal => Some(AbiVariant::new(IrValue::Bool(a == b))),
        Op::NotEqual => Some(AbiVariant::new(IrValue::Bool(a != b))),
        Op::And => Some(AbiVariant::new(IrValue::Bool(
            variant_truthy(a) && variant_truthy(b),
        ))),
        Op::Or => Some(AbiVariant::new(IrValue::Bool(
            variant_truthy(a) || variant_truthy(b),
        ))),
        Op::Xor => Some(AbiVariant::new(IrValue::Bool(
            variant_truthy(a) ^ variant_truthy(b),
        ))),
        Op::Less | Op::LessEqual | Op::Greater | Op::GreaterEqual => {
            let res = if let (Some(ia), Some(ib)) = (variant_as_i64(a), variant_as_i64(b)) {
                cmp_partial(op, &ia, &ib)?
            } else if let (Some(fa), Some(fb)) = (variant_as_f64(a), variant_as_f64(b)) {
                cmp_partial(op, &fa, &fb)?
            } else if let (Some(sa), Some(sb)) = (a.as_str(), b.as_str()) {
                cmp_partial(op, &sa, &sb)?
            } else {
                return None;
            };
            Some(AbiVariant::new(IrValue::Bool(res)))
        }
        Op::Add | Op::Subtract | Op::Multiply | Op::Divide => {
            use GDExtensionVariantType as V;
            match (a.effective_type(), b.effective_type()) {
                (V::Int, V::Int) => {
                    let (x, y) = (a.payload[0] as i64, b.payload[0] as i64);
                    match op {
                        Op::Add => Some(AbiVariant::new(IrValue::I64(x.wrapping_add(y)))),
                        Op::Subtract => Some(AbiVariant::new(IrValue::I64(x.wrapping_sub(y)))),
                        Op::Multiply => Some(AbiVariant::new(IrValue::I64(x.wrapping_mul(y)))),
                        Op::Divide => x.checked_div(y).map(|q| AbiVariant::new(IrValue::I64(q))),
                        _ => None,
                    }
                }
                (V::Float, _) | (_, V::Float) => {
                    let (fa, fb) = (variant_as_f64(a)?, variant_as_f64(b)?);
                    match op {
                        Op::Add => Some(AbiVariant::new(IrValue::F64(fa + fb))),
                        Op::Subtract => Some(AbiVariant::new(IrValue::F64(fa - fb))),
                        Op::Multiply => Some(AbiVariant::new(IrValue::F64(fa * fb))),
                        Op::Divide if fb != 0.0 => Some(AbiVariant::new(IrValue::F64(fa / fb))),
                        _ => None,
                    }
                }
                (V::String, V::String) if op == Op::Add => {
                    let (x, y) = (a.as_str()?, b.as_str()?);
                    Some(AbiVariant::new(IrValue::String(format!("{x}{y}"))))
                }
                (V::Vector2, V::Vector2) => {
                    let (x, y) = (unpack_f32_2(a.payload), unpack_f32_2(b.payload));
                    Some(AbiVariant::new(IrValue::Vec2(match op {
                        Op::Add => [x[0] + y[0], x[1] + y[1]],
                        Op::Subtract => [x[0] - y[0], x[1] - y[1]],
                        Op::Multiply => [x[0] * y[0], x[1] * y[1]],
                        Op::Divide if y[0] != 0.0 && y[1] != 0.0 => [x[0] / y[0], x[1] / y[1]],
                        _ => return None,
                    })))
                }
                (V::Vector3, V::Vector3) => {
                    let (x, y) = (unpack_f32_3(a.payload), unpack_f32_3(b.payload));
                    Some(AbiVariant::new(IrValue::Vec3(match op {
                        Op::Add => [x[0] + y[0], x[1] + y[1], x[2] + y[2]],
                        Op::Subtract => [x[0] - y[0], x[1] - y[1], x[2] - y[2]],
                        Op::Multiply => [x[0] * y[0], x[1] * y[1], x[2] * y[2]],
                        Op::Divide if y[0] != 0.0 && y[1] != 0.0 && y[2] != 0.0 => {
                            [x[0] / y[0], x[1] / y[1], x[2] / y[2]]
                        }
                        _ => return None,
                    })))
                }
                (V::Color, V::Color) if op == Op::Add => {
                    let (x, y) = (unpack_f32_4(a.payload), unpack_f32_4(b.payload));
                    Some(AbiVariant::new(IrValue::Color([
                        x[0] + y[0],
                        x[1] + y[1],
                        x[2] + y[2],
                        x[3] + y[3],
                    ])))
                }
                _ => None,
            }
        }
        Op::Power => Some(AbiVariant::new(IrValue::F64(
            variant_as_f64(a)?.powf(variant_as_f64(b)?),
        ))),
        Op::Module | Op::ShiftLeft | Op::ShiftRight | Op::BitAnd | Op::BitOr | Op::BitXor => {
            let (ia, ib) = (variant_as_i64(a)?, variant_as_i64(b)?);
            let out = match op {
                Op::Module => ia.checked_rem(ib)?,
                Op::ShiftLeft => ia.wrapping_shl(ib as u32),
                Op::ShiftRight => ia.wrapping_shr(ib as u32),
                Op::BitAnd => ia & ib,
                Op::BitOr => ia | ib,
                Op::BitXor => ia ^ ib,
                _ => return None,
            };
            Some(AbiVariant::new(IrValue::I64(out)))
        }
        Op::In => {
            let boxed = b.boxed_ref()?;
            let found = match &boxed.val {
                IrValue::Array(arr) => arr.contains(&abi_to_ir(a)),
                IrValue::Map(map) => matches!(a.as_str(), Some(k) if map.contains_key(k)),
                IrValue::String(h) => matches!(a.as_str(), Some(n) if h.contains(n)),
                _ => return None,
            };
            Some(AbiVariant::new(IrValue::Bool(found)))
        }
        _ => None,
    }
}

fn dispatch_variant_builtin_method(
    target: &mut AbiVariant,
    method: &str,
    args: &[AbiVariant],
) -> Result<AbiVariant, GDExtensionCallError> {
    let invalid = || GDExtensionCallError {
        error: GDExtensionCallErrorType::InvalidMethod,
        argument: 0,
        expected: 0,
    };
    let few = || GDExtensionCallError {
        error: GDExtensionCallErrorType::TooFewArguments,
        argument: args.len() as i32,
        expected: 1,
    };
    let str_arg = |i: usize| args.get(i).and_then(AbiVariant::as_str);

    if let Some(v) = target.as_vec2() {
        return Ok(AbiVariant::new(match method {
            "length_squared" => IrValue::F64(f64::from(v[0] * v[0] + v[1] * v[1])),
            "length" => IrValue::F64(f64::from((v[0] * v[0] + v[1] * v[1]).sqrt())),
            "normalized" => {
                let len = (v[0] * v[0] + v[1] * v[1]).sqrt();
                IrValue::Vec2(if len > 1e-6 {
                    [v[0] / len, v[1] / len]
                } else {
                    [0.0; 2]
                })
            }
            "dot" => {
                let Some(o) = args.first().and_then(AbiVariant::as_vec2) else {
                    return Err(few());
                };
                IrValue::F64(f64::from(v[0] * o[0] + v[1] * o[1]))
            }
            _ => return Err(invalid()),
        }));
    }

    if let Some(v) = target.as_vec3() {
        return Ok(AbiVariant::new(match method {
            "length_squared" => IrValue::F64(f64::from(v[0] * v[0] + v[1] * v[1] + v[2] * v[2])),
            "length" => IrValue::F64(f64::from((v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt())),
            "normalized" => {
                let len = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
                IrValue::Vec3(if len > 1e-6 {
                    [v[0] / len, v[1] / len, v[2] / len]
                } else {
                    [0.0; 3]
                })
            }
            "dot" => {
                let Some(o) = args.first().and_then(AbiVariant::as_vec3) else {
                    return Err(few());
                };
                IrValue::F64(f64::from(v[0] * o[0] + v[1] * o[1] + v[2] * o[2]))
            }
            "cross" => {
                let Some(o) = args.first().and_then(AbiVariant::as_vec3) else {
                    return Err(few());
                };
                IrValue::Vec3([
                    v[1] * o[2] - v[2] * o[1],
                    v[2] * o[0] - v[0] * o[2],
                    v[0] * o[1] - v[1] * o[0],
                ])
            }
            _ => return Err(invalid()),
        }));
    }

    let Some(boxed) = target.boxed_mut() else {
        return Err(invalid());
    };
    match (&mut boxed.ext, &mut boxed.val) {
        (VariantExt::None, IrValue::String(s)) => Ok(AbiVariant::new(match method {
            "length" => IrValue::I64(s.chars().count() as i64),
            "is_empty" => IrValue::Bool(s.is_empty()),
            "to_upper" => IrValue::String(s.to_uppercase()),
            "to_lower" => IrValue::String(s.to_lowercase()),
            "contains" => IrValue::Bool(s.contains(str_arg(0).ok_or_else(few)?)),
            "begins_with" => IrValue::Bool(s.starts_with(str_arg(0).ok_or_else(few)?)),
            "ends_with" => IrValue::Bool(s.ends_with(str_arg(0).ok_or_else(few)?)),
            _ => return Err(invalid()),
        })),
        (VariantExt::None, IrValue::Array(arr)) => Ok(AbiVariant::new(match method {
            "size" => IrValue::I64(arr.len() as i64),
            "is_empty" => IrValue::Bool(arr.is_empty()),
            "push_back" | "append" => {
                arr.push(abi_to_ir(args.first().ok_or_else(few)?));
                IrValue::Nil
            }
            "clear" => {
                arr.clear();
                IrValue::Nil
            }
            "has" => IrValue::Bool(arr.contains(&abi_to_ir(args.first().ok_or_else(few)?))),
            _ => return Err(invalid()),
        })),
        (VariantExt::None, IrValue::Map(map)) => Ok(AbiVariant::new(match method {
            "size" => IrValue::I64(map.len() as i64),
            "is_empty" => IrValue::Bool(map.is_empty()),
            "clear" => {
                map.clear();
                IrValue::Nil
            }
            "has" => IrValue::Bool(map.contains_key(str_arg(0).ok_or_else(few)?)),
            "keys" => IrValue::Array(map.keys().cloned().map(IrValue::String).collect()),
            _ => return Err(invalid()),
        })),
        _ => Err(invalid()),
    }
}

// ---------------------------------------------------------------------------
// 7b. Typed Variant <-> Native Type Constructors & Element Indexing
// ---------------------------------------------------------------------------

/// # Safety
/// `r_dest` and `p_src` must be valid.
pub unsafe extern "C" fn gdext_bool_from_variant(
    r_dest: *mut GDExtensionBool,
    p_src: GDExtensionConstVariantPtr,
) {
    if !r_dest.is_null() {
        // SAFETY: Variant booleanize checks null and reads valid AbiVariant.
        let val = unsafe { gdext_variant_booleanize(p_src) };
        // SAFETY: r_dest points to GDExtensionBool storage.
        unsafe { *r_dest = val };
    }
}

/// # Safety
/// `r_dest` must be valid for writing `AbiVariant`.
pub unsafe extern "C" fn gdext_variant_from_bool(
    r_dest: GDExtensionUninitializedVariantPtr,
    p_val: GDExtensionBool,
) {
    if !r_dest.is_null() {
        // SAFETY: r_dest is valid uninitialized AbiVariant storage.
        unsafe {
            core::ptr::write(
                r_dest as *mut AbiVariant,
                AbiVariant::new(IrValue::Bool(p_val != 0)),
            )
        };
    }
}

/// # Safety
/// `r_dest` and `p_src` must be valid.
pub unsafe extern "C" fn gdext_int_from_variant(
    r_dest: *mut GDExtensionInt,
    p_src: GDExtensionConstVariantPtr,
) {
    if !r_dest.is_null() {
        let out = if p_src.is_null() {
            0
        } else {
            // SAFETY: `p_src` was checked non-null; caller guarantees it is properly aligned
            // and points to an initialized `AbiVariant` valid for the duration of this call.
            let src = unsafe { &*(p_src as *const AbiVariant) };
            variant_as_i64(src).unwrap_or_else(|| {
                if src.flags == ABI_VARIANT_FLAG_INLINE
                    && src.effective_type() == GDExtensionVariantType::Float
                {
                    f64::from_bits(src.payload[0]) as i64
                } else {
                    0
                }
            })
        };
        // SAFETY: `r_dest` was checked non-null; caller guarantees valid aligned `i64` storage.
        unsafe { *r_dest = out };
    }
}

/// # Safety
/// `r_dest` must be valid for writing `AbiVariant`.
pub unsafe extern "C" fn gdext_variant_from_int(
    r_dest: GDExtensionUninitializedVariantPtr,
    p_val: GDExtensionInt,
) {
    if !r_dest.is_null() {
        // SAFETY: r_dest is valid uninitialized AbiVariant storage.
        unsafe {
            core::ptr::write(
                r_dest as *mut AbiVariant,
                AbiVariant::new(IrValue::I64(p_val)),
            )
        };
    }
}

/// # Safety
/// `r_dest` and `p_src` must be valid.
pub unsafe extern "C" fn gdext_float_from_variant(
    r_dest: *mut f64,
    p_src: GDExtensionConstVariantPtr,
) {
    if !r_dest.is_null() {
        let out = if p_src.is_null() {
            0.0
        } else {
            // SAFETY: `p_src` was checked non-null; caller guarantees it is properly aligned
            // and points to an initialized `AbiVariant` valid for the duration of this call.
            let src = unsafe { &*(p_src as *const AbiVariant) };
            variant_as_f64(src).unwrap_or(0.0)
        };
        // SAFETY: `r_dest` was checked non-null; caller guarantees valid aligned `f64` storage.
        unsafe { *r_dest = out };
    }
}

/// # Safety
/// `r_dest` must be valid for writing `AbiVariant`.
pub unsafe extern "C" fn gdext_variant_from_float(
    r_dest: GDExtensionUninitializedVariantPtr,
    p_val: f64,
) {
    if !r_dest.is_null() {
        // SAFETY: r_dest is valid uninitialized AbiVariant storage.
        unsafe {
            core::ptr::write(
                r_dest as *mut AbiVariant,
                AbiVariant::new(IrValue::F64(p_val)),
            )
        };
    }
}

macro_rules! define_ptr_scalar_conv {
    ($(($ptr_from:ident, $ptr_to:ident, $scalar_from:ident, $scalar_to:ident, $ty:ty, $zero:expr)),* $(,)?) => {
        $(
            /// # Safety
            /// `r_type_ptr` and `p_variant` must be valid per `GDExtensionTypeFromVariantConstructorFunc`.
            pub unsafe extern "C" fn $ptr_from(r_type_ptr: GDExtensionUninitializedTypePtr, p_variant: GDExtensionVariantPtr) {
                // SAFETY: Delegating to matching scalar extractor.
                unsafe { $scalar_from(r_type_ptr as *mut $ty, p_variant) };
            }

            /// # Safety
            /// `r_variant` and `p_type_ptr` must be valid per `GDExtensionVariantFromTypeConstructorFunc`.
            pub unsafe extern "C" fn $ptr_to(r_variant: GDExtensionUninitializedVariantPtr, p_type_ptr: GDExtensionTypePtr) {
                // SAFETY: Non-null p_type_ptr holds initialized $ty.
                let val = if p_type_ptr.is_null() { $zero } else { unsafe { *(p_type_ptr as *const $ty) } };
                // SAFETY: Delegating to matching scalar constructor.
                unsafe { $scalar_to(r_variant, val) };
            }
        )*
    };
}

define_ptr_scalar_conv! {
    (gdext_ptr_bool_from_variant, gdext_variant_from_ptr_bool, gdext_bool_from_variant, gdext_variant_from_bool, GDExtensionBool, 0),
    (gdext_ptr_int_from_variant, gdext_variant_from_ptr_int, gdext_int_from_variant, gdext_variant_from_int, GDExtensionInt, 0),
    (gdext_ptr_float_from_variant, gdext_variant_from_ptr_float, gdext_float_from_variant, gdext_variant_from_float, f64, 0.0),
}

macro_rules! define_pod_variant_conv {
    ($(($from_fn:ident, $to_fn:ident, $ty:ty, $default:expr, |$var:ident| $extract:expr, |$val:ident| $pack:expr)),* $(,)?) => {
        $(
            /// # Safety
            /// `r_type_ptr` and `p_variant` must be valid storage pointers.
            pub unsafe extern "C" fn $from_fn(r_type_ptr: GDExtensionUninitializedTypePtr, p_variant: GDExtensionVariantPtr) {
                if !r_type_ptr.is_null() {
                    let out: $ty = if p_variant.is_null() {
                        $default
                    } else {
                        // SAFETY: Non-null p_variant points to valid AbiVariant.
                        let $var = unsafe { &*(p_variant as *const AbiVariant) };
                        $extract
                    };
                    // SAFETY: r_type_ptr is valid uninitialized/writable storage for `$ty`.
                    unsafe { core::ptr::write(r_type_ptr as *mut $ty, out) };
                }
            }

            /// # Safety
            /// `r_variant` and `p_type_ptr` must be valid storage pointers.
            pub unsafe extern "C" fn $to_fn(r_variant: GDExtensionUninitializedVariantPtr, p_type_ptr: GDExtensionTypePtr) {
                if !r_variant.is_null() {
                    let packed = if p_type_ptr.is_null() {
                        let tmp: $ty = $default;
                        let $val = &tmp;
                        $pack
                    } else {
                        // SAFETY: Non-null p_type_ptr points to valid `$ty`.
                        let $val = unsafe { &*(p_type_ptr as *const $ty) };
                        $pack
                    };
                    // SAFETY: r_variant is valid uninitialized AbiVariant storage.
                    unsafe { core::ptr::write(r_variant as *mut AbiVariant, packed) };
                }
            }
        )*
    };
}

define_pod_variant_conv! {
    (
        gdext_string_from_variant,
        gdext_variant_from_string,
        AbiString,
        AbiString::new(String::new()),
        |v| AbiString::new(match v.as_str() {
            Some(s) => s.to_owned(),
            None => v.stringify_repr(),
        }),
        |s| AbiVariant::new(IrValue::String(s.as_str().to_owned()))
    ),
    (
        gdext_string_name_from_variant,
        gdext_variant_from_string_name,
        AbiStringName,
        AbiStringName::new(String::new()),
        |v| AbiStringName::new(v.as_str().unwrap_or_default().to_owned()),
        |s| AbiVariant::from_ext(VariantExt::StringName(s.as_str().to_owned()))
    ),
    (
        gdext_vector2_from_variant,
        gdext_variant_from_vector2,
        [f32; 2],
        [0.0; 2],
        |v| v.as_vec2().unwrap_or([0.0; 2]),
        |x| AbiVariant::new(IrValue::Vec2(*x))
    ),
    (
        gdext_vector3_from_variant,
        gdext_variant_from_vector3,
        [f32; 3],
        [0.0; 3],
        |v| v.as_vec3().unwrap_or([0.0; 3]),
        |x| AbiVariant::new(IrValue::Vec3(*x))
    ),
    (
        gdext_color_from_variant,
        gdext_variant_from_color,
        [f32; 4],
        [0.0; 4],
        |v| v.as_color().unwrap_or([0.0; 4]),
        |x| AbiVariant::new(IrValue::Color(*x))
    ),
    (
        gdext_quaternion_from_variant,
        gdext_variant_from_quaternion,
        [f32; 4],
        [0.0, 0.0, 0.0, 1.0],
        |v| v.as_quat().unwrap_or([0.0, 0.0, 0.0, 1.0]),
        |x| AbiVariant::new(IrValue::Quat(*x))
    ),
    (
        gdext_transform3d_from_variant,
        gdext_variant_from_transform3d,
        [f32; 12],
        [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0],
        |v| v.as_transform3d().unwrap_or([1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0]),
        |t| AbiVariant::from_ext(VariantExt::Transform3D(*t))
    ),
    (
        gdext_rid_from_variant,
        gdext_variant_from_rid,
        u64,
        0u64,
        |v| v.as_rid().unwrap_or(0),
        |r| AbiVariant::from_ext(VariantExt::Rid(*r))
    ),
}

/// # Safety
/// `r_type_ptr` and `p_variant` must be valid.
pub unsafe extern "C" fn gdext_object_from_variant(
    r_type_ptr: GDExtensionUninitializedTypePtr,
    p_variant: GDExtensionVariantPtr,
) {
    if !r_type_ptr.is_null() {
        let ptr = if p_variant.is_null() {
            core::ptr::null_mut()
        } else {
            // SAFETY: `p_variant` was checked non-null and points to an initialized `AbiVariant`.
            match unsafe { (&*(p_variant as *const AbiVariant)).as_object_id() } {
                Some(id) => access_registry(|reg| {
                    reg.objects
                        .get(&id)
                        .copied()
                        .unwrap_or(core::ptr::null_mut())
                }),
                None => core::ptr::null_mut(),
            }
        };
        // SAFETY: r_type_ptr holds GDExtensionObjectPtr.
        unsafe { *(r_type_ptr as *mut GDExtensionObjectPtr) = ptr };
    }
}

/// # Safety
/// `r_variant` and `p_type_ptr` must be valid.
pub unsafe extern "C" fn gdext_variant_from_object(
    r_variant: GDExtensionUninitializedVariantPtr,
    p_type_ptr: GDExtensionTypePtr,
) {
    if !r_variant.is_null() {
        let id = if p_type_ptr.is_null() {
            0
        } else {
            // SAFETY: p_type_ptr holds GDExtensionObjectPtr passed to null-safe id reader.
            unsafe { gdext_object_get_instance_id(*(p_type_ptr as *const GDExtensionObjectPtr)) }
        };
        // SAFETY: r_variant is valid uninitialized AbiVariant.
        unsafe {
            core::ptr::write(
                r_variant as *mut AbiVariant,
                AbiVariant::from_ext(VariantExt::Object(id)),
            )
        };
    }
}

/// # Safety
/// Returns typed constructor for Godot 4.4 `get_variant_from_type_constructor`.
pub unsafe extern "C" fn gdext_get_variant_from_type_constructor(
    p_type: GDExtensionVariantType,
) -> GDExtensionVariantFromTypeConstructorFunc {
    use GDExtensionVariantType as V;
    match p_type {
        V::Bool => Some(gdext_variant_from_ptr_bool),
        V::Int => Some(gdext_variant_from_ptr_int),
        V::Float => Some(gdext_variant_from_ptr_float),
        V::String => Some(gdext_variant_from_string),
        V::StringName => Some(gdext_variant_from_string_name),
        V::Vector2 => Some(gdext_variant_from_vector2),
        V::Vector3 => Some(gdext_variant_from_vector3),
        V::Quaternion => Some(gdext_variant_from_quaternion),
        V::Transform3D => Some(gdext_variant_from_transform3d),
        V::Color => Some(gdext_variant_from_color),
        V::Rid => Some(gdext_variant_from_rid),
        V::Object => Some(gdext_variant_from_object),
        _ => None,
    }
}

/// # Safety
/// Returns typed extractor for Godot 4.4 `get_variant_to_type_constructor`.
pub unsafe extern "C" fn gdext_get_variant_to_type_constructor(
    p_type: GDExtensionVariantType,
) -> GDExtensionTypeFromVariantConstructorFunc {
    use GDExtensionVariantType as V;
    match p_type {
        V::Bool => Some(gdext_ptr_bool_from_variant),
        V::Int => Some(gdext_ptr_int_from_variant),
        V::Float => Some(gdext_ptr_float_from_variant),
        V::String => Some(gdext_string_from_variant),
        V::StringName => Some(gdext_string_name_from_variant),
        V::Vector2 => Some(gdext_vector2_from_variant),
        V::Vector3 => Some(gdext_vector3_from_variant),
        V::Quaternion => Some(gdext_quaternion_from_variant),
        V::Transform3D => Some(gdext_transform3d_from_variant),
        V::Color => Some(gdext_color_from_variant),
        V::Rid => Some(gdext_rid_from_variant),
        V::Object => Some(gdext_object_from_variant),
        _ => None,
    }
}

fn key_as_string(v: &AbiVariant) -> String {
    match v.as_str() {
        Some(s) => s.to_owned(),
        None => v.stringify_repr(),
    }
}

fn resolve_checked_array_index(len: usize, p_index: GDExtensionInt) -> Option<usize> {
    if p_index < 0 {
        isize::try_from(p_index)
            .ok()
            .and_then(|neg| len.checked_add_signed(neg))
    } else {
        usize::try_from(p_index).ok()
    }
    .filter(|&idx| idx < len)
}

/// # Safety
/// Variant keyed assignment (`variant_set_keyed`).
pub unsafe extern "C" fn gdext_variant_set_keyed(
    p_self: GDExtensionVariantPtr,
    p_key: GDExtensionConstVariantPtr,
    p_value: GDExtensionConstVariantPtr,
    r_valid: *mut GDExtensionBool,
) {
    let mut valid = 0u8;
    if !p_self.is_null() && !p_key.is_null() && !p_value.is_null() {
        // SAFETY: Read `p_key` and `p_value` via shared references FIRST so aliasing
        // (`p_self == p_value` or `p_self == p_key`, e.g. `dict["k"] = dict`) never
        // creates simultaneous `&mut` and `&` borrows of `p_self`.
        let (key_str, ir_val) = unsafe {
            let key = &*(p_key as *const AbiVariant);
            let val = &*(p_value as *const AbiVariant);
            (key_as_string(key), abi_to_ir(val))
        };
        // SAFETY: Shared reads above have ended; `p_self` is non-null and initialized.
        let target = unsafe { &mut *(p_self as *mut AbiVariant) };
        if let Some(boxed) = target.boxed_mut()
            && let IrValue::Map(map) = &mut boxed.val
        {
            map.insert(key_str, ir_val);
            valid = 1;
        }
    }
    if !r_valid.is_null() {
        // SAFETY: r_valid checked non-null.
        unsafe { *r_valid = valid };
    }
}

/// # Safety
/// Variant keyed lookup (`variant_get_keyed`).
pub unsafe extern "C" fn gdext_variant_get_keyed(
    p_self: GDExtensionConstVariantPtr,
    p_key: GDExtensionConstVariantPtr,
    r_ret: GDExtensionVariantPtr,
    r_valid: *mut GDExtensionBool,
) {
    let (mut valid, mut out) = (0u8, AbiVariant::new(IrValue::Nil));
    if !p_self.is_null() && !p_key.is_null() {
        // SAFETY: Pointers checked non-null and refer to initialized 24-byte `AbiVariant`s.
        let (target, key) = unsafe {
            (
                &*(p_self as *const AbiVariant),
                &*(p_key as *const AbiVariant),
            )
        };
        if let Some(boxed) = target.boxed_ref()
            && let IrValue::Map(map) = &boxed.val
            && let Some(found) = map.get(&key_as_string(key))
        {
            out = AbiVariant::new(found.clone());
            valid = 1;
        }
    }
    if !r_ret.is_null() {
        // SAFETY: r_ret checked non-null.
        unsafe { core::ptr::write(r_ret as *mut AbiVariant, out) };
    }
    if !r_valid.is_null() {
        // SAFETY: r_valid checked non-null.
        unsafe { *r_valid = valid };
    }
}

/// # Safety
/// Variant indexed assignment (`variant_set_indexed`).
pub unsafe extern "C" fn gdext_variant_set_indexed(
    p_self: GDExtensionVariantPtr,
    p_index: GDExtensionInt,
    p_value: GDExtensionConstVariantPtr,
    r_valid: *mut GDExtensionBool,
    r_oob: *mut GDExtensionBool,
) {
    let (mut valid, mut oob) = (0u8, 0u8);
    if !p_self.is_null() && !p_value.is_null() {
        // SAFETY: Read `p_value` via shared reference FIRST so aliasing (`p_self == p_value`,
        // e.g. `arr[0] = arr`) never creates simultaneous `&mut` and `&` borrows of `p_self`.
        let ir_val = unsafe { abi_to_ir(&*(p_value as *const AbiVariant)) };
        // SAFETY: Shared read above has ended; `p_self` is non-null and initialized.
        let target = unsafe { &mut *(p_self as *mut AbiVariant) };
        if let Some(boxed) = target.boxed_mut()
            && let IrValue::Array(arr) = &mut boxed.val
        {
            if let Some(idx) = resolve_checked_array_index(arr.len(), p_index) {
                arr[idx] = ir_val;
                valid = 1;
            } else {
                oob = 1;
            }
        }
    }
    if !r_valid.is_null() {
        // SAFETY: r_valid checked non-null.
        unsafe { *r_valid = valid };
    }
    if !r_oob.is_null() {
        // SAFETY: r_oob checked non-null.
        unsafe { *r_oob = oob };
    }
}

/// # Safety
/// Variant indexed lookup (`variant_get_indexed`).
pub unsafe extern "C" fn gdext_variant_get_indexed(
    p_self: GDExtensionConstVariantPtr,
    p_index: GDExtensionInt,
    r_ret: GDExtensionVariantPtr,
    r_valid: *mut GDExtensionBool,
    r_oob: *mut GDExtensionBool,
) {
    let (mut valid, mut oob, mut out) = (0u8, 0u8, AbiVariant::new(IrValue::Nil));
    if !p_self.is_null() {
        // SAFETY: p_self checked non-null and refers to an initialized 24-byte `AbiVariant`.
        let target = unsafe { &*(p_self as *const AbiVariant) };
        if let Some(boxed) = target.boxed_ref()
            && let IrValue::Array(arr) = &boxed.val
        {
            if let Some(idx) = resolve_checked_array_index(arr.len(), p_index) {
                out = AbiVariant::new(arr[idx].clone());
                valid = 1;
            } else {
                oob = 1;
            }
        }
    }
    if !r_ret.is_null() {
        // SAFETY: r_ret checked non-null.
        unsafe { core::ptr::write(r_ret as *mut AbiVariant, out) };
    }
    if !r_valid.is_null() {
        // SAFETY: r_valid checked non-null.
        unsafe { *r_valid = valid };
    }
    if !r_oob.is_null() {
        // SAFETY: r_oob checked non-null.
        unsafe { *r_oob = oob };
    }
}

/// # Safety
/// Variant generic property/key setter (`variant_set`).
pub unsafe extern "C" fn gdext_variant_set(
    p_self: GDExtensionVariantPtr,
    p_key: GDExtensionConstVariantPtr,
    p_value: GDExtensionConstVariantPtr,
    r_valid: *mut GDExtensionBool,
) {
    let int_index = if p_key.is_null() {
        None
    } else {
        // SAFETY: `p_key` was checked non-null; read its tag/payload via shared reference
        // and end the borrow before calling `gdext_variant_set_indexed` (in case `p_key == p_self`).
        unsafe {
            let key = &*(p_key as *const AbiVariant);
            (key.flags == ABI_VARIANT_FLAG_INLINE
                && key.effective_type() == GDExtensionVariantType::Int)
                .then_some(key.payload[0] as i64)
        }
    };
    if let Some(idx) = int_index {
        let mut oob = 0u8;
        // SAFETY: Forwarding extracted integer index and caller-provided pointers to
        // `variant_set_indexed`; `oob` is a valid local stack byte.
        unsafe { gdext_variant_set_indexed(p_self, idx, p_value, r_valid, &mut oob) };
        return;
    }
    // SAFETY: Forwarding non-int key to variant_set_keyed.
    unsafe { gdext_variant_set_keyed(p_self, p_key, p_value, r_valid) };
}

/// # Safety
/// Variant generic property/key getter (`variant_get`).
pub unsafe extern "C" fn gdext_variant_get(
    p_self: GDExtensionConstVariantPtr,
    p_key: GDExtensionConstVariantPtr,
    r_ret: GDExtensionVariantPtr,
    r_valid: *mut GDExtensionBool,
) {
    let int_index = if p_key.is_null() {
        None
    } else {
        // SAFETY: `p_key` was checked non-null; extract integer index and end borrow first.
        unsafe {
            let key = &*(p_key as *const AbiVariant);
            (key.flags == ABI_VARIANT_FLAG_INLINE
                && key.effective_type() == GDExtensionVariantType::Int)
                .then_some(key.payload[0] as i64)
        }
    };
    if let Some(idx) = int_index {
        let mut oob = 0u8;
        // SAFETY: Forwarding extracted integer index and caller-provided pointers to
        // `variant_get_indexed`; `oob` is a valid local stack byte.
        unsafe { gdext_variant_get_indexed(p_self, idx, r_ret, r_valid, &mut oob) };
        return;
    }
    // SAFETY: Forwarding non-int key to variant_get_keyed.
    unsafe { gdext_variant_get_keyed(p_self, p_key, r_ret, r_valid) };
}

/// # Safety
/// Variant named property setter (`variant_set_named`).
pub unsafe extern "C" fn gdext_variant_set_named(
    p_self: GDExtensionVariantPtr,
    p_key: GDExtensionConstStringNamePtr,
    p_value: GDExtensionConstVariantPtr,
    r_valid: *mut GDExtensionBool,
) {
    let mut valid = 0u8;
    if !p_self.is_null() && !p_key.is_null() && !p_value.is_null() {
        // SAFETY: Read `p_key` and `p_value` via shared references FIRST so aliasing
        // (`p_self == p_value`, e.g. `dict.k = dict`) never creates simultaneous `&mut`
        // and `&` borrows of `p_self`.
        let (field, scalar_val, ir_val) = unsafe {
            let key = &*(p_key as *const AbiStringName);
            let val = &*(p_value as *const AbiVariant);
            (
                key.as_str().to_owned(),
                variant_as_f64(val).unwrap_or(0.0) as f32,
                abi_to_ir(val),
            )
        };
        // SAFETY: Shared reads above have ended; `p_self` is non-null and initialized.
        let target = unsafe { &mut *(p_self as *mut AbiVariant) };
        if target.set_named_scalar(&field, scalar_val) {
            valid = 1;
        } else if let Some(boxed) = target.boxed_mut()
            && let IrValue::Map(m) = &mut boxed.val
        {
            m.insert(field, ir_val);
            valid = 1;
        }
    }
    if !r_valid.is_null() {
        // SAFETY: r_valid checked non-null.
        unsafe { *r_valid = valid };
    }
}

/// # Safety
/// Variant named property getter (`variant_get_named`).
pub unsafe extern "C" fn gdext_variant_get_named(
    p_self: GDExtensionConstVariantPtr,
    p_key: GDExtensionConstStringNamePtr,
    r_ret: GDExtensionVariantPtr,
    r_valid: *mut GDExtensionBool,
) {
    let (mut valid, mut out) = (0u8, AbiVariant::new(IrValue::Nil));
    if !p_self.is_null() && !p_key.is_null() {
        // SAFETY: Both pointers are non-null and only read through shared references.
        let (target, field) = unsafe {
            (
                &*(p_self as *const AbiVariant),
                (&*(p_key as *const AbiStringName)).as_str(),
            )
        };
        if let Some(slot) = target.get_named_scalar(field) {
            out = AbiVariant::new(IrValue::F64(f64::from(slot)));
            valid = 1;
        } else if let Some(boxed) = target.boxed_ref()
            && let IrValue::Map(m) = &boxed.val
            && let Some(found) = m.get(field)
        {
            out = AbiVariant::new(found.clone());
            valid = 1;
        }
    }
    if !r_ret.is_null() {
        // SAFETY: r_ret checked non-null.
        unsafe { core::ptr::write(r_ret as *mut AbiVariant, out) };
    }
    if !r_valid.is_null() {
        // SAFETY: r_valid checked non-null.
        unsafe { *r_valid = valid };
    }
}

/// # Safety
/// Returns non-zero if variant exposes requested member name.
pub unsafe extern "C" fn gdext_variant_has_member(
    p_type: GDExtensionVariantType,
    p_member: GDExtensionConstStringNamePtr,
) -> GDExtensionBool {
    if p_member.is_null() {
        return 0;
    }
    // SAFETY: p_member checked non-null and points to an initialized 8-byte `AbiStringName`.
    let name = unsafe { (&*(p_member as *const AbiStringName)).as_str() };
    use GDExtensionVariantType as V;
    u8::from(match p_type {
        V::Vector2 | V::Vector2i => matches!(name, "x" | "y"),
        V::Vector3 | V::Vector3i => matches!(name, "x" | "y" | "z"),
        V::Vector4 | V::Vector4i | V::Quaternion => matches!(name, "x" | "y" | "z" | "w"),
        V::Color => matches!(name, "r" | "g" | "b" | "a"),
        _ => false,
    })
}

/// # Safety
/// Returns non-zero if variant responds to built-in method name.
pub unsafe extern "C" fn gdext_variant_has_method(
    p_self: GDExtensionConstVariantPtr,
    p_method: GDExtensionConstStringNamePtr,
) -> GDExtensionBool {
    if p_self.is_null() || p_method.is_null() {
        return 0;
    }
    // SAFETY: Pointers checked non-null and refer to initialized ABI values.
    let (var, method) = unsafe {
        (
            &*(p_self as *const AbiVariant),
            (&*(p_method as *const AbiStringName)).as_str(),
        )
    };
    let mut clone = var.clone();
    use GDExtensionVariantType as V;
    u8::from(
        dispatch_variant_builtin_method(&mut clone, method, &[]).is_ok()
            || matches!(
                (var.effective_type(), method),
                (V::String, "contains" | "begins_with" | "ends_with")
                    | (V::Vector2, "dot")
                    | (V::Vector3, "dot" | "cross")
                    | (V::Array, "push_back" | "append" | "has")
                    | (V::Dictionary, "has")
            ),
    )
}

/// # Safety
/// Returns non-zero if dictionary variant contains `p_key`.
pub unsafe extern "C" fn gdext_variant_has_key(
    p_self: GDExtensionConstVariantPtr,
    p_key: GDExtensionConstVariantPtr,
    r_valid: *mut GDExtensionBool,
) -> GDExtensionBool {
    if !r_valid.is_null() {
        // SAFETY: r_valid checked non-null.
        unsafe { *r_valid = 1 };
    }
    if p_self.is_null() || p_key.is_null() {
        return 0;
    }
    // SAFETY: Pointers checked non-null.
    let (target, key) = unsafe {
        (
            &*(p_self as *const AbiVariant),
            &*(p_key as *const AbiVariant),
        )
    };
    match target.boxed_ref().map(|b| &b.val) {
        Some(IrValue::Map(m)) => u8::from(m.contains_key(&key_as_string(key))),
        _ => 0,
    }
}

/// # Safety
/// Returns object instance ID stored in variant, or 0.
pub unsafe extern "C" fn gdext_variant_get_object_instance_id(
    p_self: GDExtensionConstVariantPtr,
) -> u64 {
    if p_self.is_null() {
        0
    } else {
        // SAFETY: p_self verified non-null `AbiVariant`.
        unsafe { (&*(p_self as *const AbiVariant)).as_object_id().unwrap_or(0) }
    }
}

macro_rules! define_ptr_lookup_stubs {
    ($($fn_name:ident($($arg:ident: $ty:ty),*) -> $ret:ty),* $(,)?) => {
        $(
            /// # Safety
            /// Standard C-ABI lookup stub returning `None` for non-AOT ptrcall slots.
            pub unsafe extern "C" fn $fn_name($($arg: $ty),*) -> $ret {
                None
            }
        )*
    };
}

define_ptr_lookup_stubs! {
    gdext_variant_get_ptr_operator_evaluator(_p_op: u32, _p_a: GDExtensionVariantType, _p_b: GDExtensionVariantType) -> GDExtensionPtrOperatorEvaluator,
    gdext_variant_get_ptr_builtin_method(_p_type: GDExtensionVariantType, _p_method: GDExtensionConstStringNamePtr, _p_hash: GDExtensionInt) -> GDExtensionPtrBuiltInMethod,
    gdext_variant_get_ptr_constructor(_p_type: GDExtensionVariantType, _p_ctor: i32) -> GDExtensionPtrConstructor,
    gdext_variant_get_ptr_destructor(_p_type: GDExtensionVariantType) -> GDExtensionPtrDestructor,
    gdext_variant_get_ptr_utility_function(_p_fn: GDExtensionConstStringNamePtr, _p_hash: GDExtensionInt) -> GDExtensionPtrUtilityFunction,
}

/// # Safety
/// Constructs a default or copy `AbiVariant` of `p_type`.
pub unsafe extern "C" fn gdext_variant_construct(
    p_type: GDExtensionVariantType,
    r_base: GDExtensionUninitializedVariantPtr,
    p_args: *const GDExtensionConstVariantPtr,
    p_argument_count: i32,
    r_error: *mut GDExtensionCallError,
) {
    if !r_error.is_null() {
        // SAFETY: r_error checked non-null.
        unsafe { *r_error = GDExtensionCallError::default() };
    }
    if r_base.is_null() {
        return;
    }
    if p_argument_count == 1 && !p_args.is_null() {
        // SAFETY: p_args has 1 entry.
        let arg0 = unsafe { *p_args };
        if !arg0.is_null() {
            // SAFETY: Copying existing variant when argument provided.
            unsafe { gdext_variant_new_copy(r_base, arg0) };
            return;
        }
    }
    use GDExtensionVariantType as V;
    let default_var = match p_type {
        V::Bool => AbiVariant::new(IrValue::Bool(false)),
        V::Int => AbiVariant::new(IrValue::I64(0)),
        V::Float => AbiVariant::new(IrValue::F64(0.0)),
        V::String => AbiVariant::new(IrValue::String(String::new())),
        V::Vector2 => AbiVariant::new(IrValue::Vec2([0.0; 2])),
        V::Vector3 => AbiVariant::new(IrValue::Vec3([0.0; 3])),
        V::Quaternion => AbiVariant::new(IrValue::Quat([0.0, 0.0, 0.0, 1.0])),
        V::Color => AbiVariant::new(IrValue::Color([0.0, 0.0, 0.0, 1.0])),
        V::StringName => AbiVariant::from_ext(VariantExt::StringName(String::new())),
        V::Array => AbiVariant::new(IrValue::Array(Vec::new())),
        V::Dictionary => AbiVariant::new(IrValue::Map(BTreeMap::new())),
        _ => AbiVariant::new(IrValue::Nil),
    };
    // SAFETY: r_base points to uninitialized AbiVariant storage.
    unsafe { core::ptr::write(r_base as *mut AbiVariant, default_var) };
}

// ---------------------------------------------------------------------------
// 8. String, StringName, NodePath, Array, Dictionary & Packed Arrays
// ---------------------------------------------------------------------------

/// Exact 8-byte opaque Godot 4.4 C-ABI `NodePath` handle.
#[repr(C)]
#[derive(Debug)]
pub struct AbiNodePath {
    ptr: *mut String,
}

const _: () = assert!(std::mem::size_of::<AbiNodePath>() == 8);

impl Default for AbiNodePath {
    fn default() -> Self {
        Self {
            ptr: core::ptr::null_mut(),
        }
    }
}

impl Drop for AbiNodePath {
    fn drop(&mut self) {
        self.destroy_in_place();
    }
}

impl Clone for AbiNodePath {
    fn clone(&self) -> Self {
        Self::new(self.as_str())
    }
}

impl PartialEq for AbiNodePath {
    fn eq(&self, other: &Self) -> bool {
        self.as_str() == other.as_str()
    }
}

impl Eq for AbiNodePath {}

impl AbiNodePath {
    pub fn new(path: impl Into<String>) -> Self {
        let s = path.into();
        if s.is_empty() {
            Self::default()
        } else {
            Self {
                ptr: Box::into_raw(Box::new(s)),
            }
        }
    }

    #[must_use]
    pub fn as_str(&self) -> &str {
        if self.ptr.is_null() {
            ""
        } else {
            // SAFETY: Non-null `self.ptr` was allocated via `Box::into_raw(Box::new(String))`.
            unsafe { (&*self.ptr).as_str() }
        }
    }

    pub fn destroy_in_place(&mut self) {
        let ptr = core::mem::replace(&mut self.ptr, core::ptr::null_mut());
        if !ptr.is_null() {
            // SAFETY: `ptr` was created via `Box::into_raw(Box::new(String))` and just cleared.
            unsafe { drop(Box::from_raw(ptr)) };
        }
    }
}

/// Exact 8-byte opaque Godot 4.4 C-ABI `Array` handle.
#[repr(C)]
#[derive(Debug)]
pub struct AbiArray {
    ptr: *mut Vec<AbiVariant>,
}

const _: () = assert!(std::mem::size_of::<AbiArray>() == 8);

impl Default for AbiArray {
    fn default() -> Self {
        Self {
            ptr: core::ptr::null_mut(),
        }
    }
}

impl Drop for AbiArray {
    fn drop(&mut self) {
        self.destroy_in_place();
    }
}

impl Clone for AbiArray {
    fn clone(&self) -> Self {
        let items = self.as_slice().to_vec();
        if items.is_empty() {
            Self::default()
        } else {
            Self {
                ptr: Box::into_raw(Box::new(items)),
            }
        }
    }
}

impl PartialEq for AbiArray {
    fn eq(&self, other: &Self) -> bool {
        self.as_slice() == other.as_slice()
    }
}

impl AbiArray {
    #[must_use]
    pub fn len(&self) -> usize {
        self.as_slice().len()
    }

    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    #[must_use]
    pub fn as_slice(&self) -> &[AbiVariant] {
        if self.ptr.is_null() {
            &[]
        } else {
            // SAFETY: Non-null `self.ptr` was allocated via `Box::into_raw(Box::new(Vec<AbiVariant>))`.
            unsafe { (&*self.ptr).as_slice() }
        }
    }

    fn as_mut_slice(&mut self) -> &mut [AbiVariant] {
        if self.ptr.is_null() {
            &mut []
        } else {
            // SAFETY: Unique `&mut self` borrow of `Box::into_raw` vector.
            unsafe { (&mut *self.ptr).as_mut_slice() }
        }
    }

    pub fn destroy_in_place(&mut self) {
        let ptr = core::mem::replace(&mut self.ptr, core::ptr::null_mut());
        if !ptr.is_null() {
            // SAFETY: `ptr` was allocated via `Box::into_raw` and just cleared.
            unsafe { drop(Box::from_raw(ptr)) };
        }
    }
}

/// Exact 8-byte opaque Godot 4.4 C-ABI `Dictionary` handle.
#[repr(C)]
#[derive(Debug)]
pub struct AbiDictionary {
    ptr: *mut BTreeMap<String, AbiVariant>,
}

const _: () = assert!(std::mem::size_of::<AbiDictionary>() == 8);

impl Default for AbiDictionary {
    fn default() -> Self {
        Self {
            ptr: core::ptr::null_mut(),
        }
    }
}

impl Drop for AbiDictionary {
    fn drop(&mut self) {
        self.destroy_in_place();
    }
}

impl Clone for AbiDictionary {
    fn clone(&self) -> Self {
        if self.ptr.is_null() {
            Self::default()
        } else {
            // SAFETY: Non-null `self.ptr` was allocated via `Box::into_raw`.
            let cloned = unsafe { (&*self.ptr).clone() };
            Self {
                ptr: Box::into_raw(Box::new(cloned)),
            }
        }
    }
}

impl PartialEq for AbiDictionary {
    fn eq(&self, other: &Self) -> bool {
        match (self.ptr.is_null(), other.ptr.is_null()) {
            (true, true) => true,
            (true, false) => {
                // SAFETY: `other.ptr` checked non-null.
                unsafe { (&*other.ptr).is_empty() }
            }
            (false, true) => {
                // SAFETY: `self.ptr` checked non-null.
                unsafe { (&*self.ptr).is_empty() }
            }
            (false, false) => {
                // SAFETY: Both pointers checked non-null.
                unsafe { *self.ptr == *other.ptr }
            }
        }
    }
}

impl AbiDictionary {
    #[must_use]
    pub fn len(&self) -> usize {
        if self.ptr.is_null() {
            0
        } else {
            // SAFETY: Non-null `self.ptr` was allocated via `Box::into_raw`.
            unsafe { (&*self.ptr).len() }
        }
    }

    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    pub fn destroy_in_place(&mut self) {
        let ptr = core::mem::replace(&mut self.ptr, core::ptr::null_mut());
        if !ptr.is_null() {
            // SAFETY: `ptr` was allocated via `Box::into_raw` and just cleared.
            unsafe { drop(Box::from_raw(ptr)) };
        }
    }
}

/// Exact 16-byte opaque Godot 4.4 C-ABI `PackedByteArray` handle.
#[repr(C)]
#[derive(Debug)]
pub struct AbiPackedByteArray {
    ptr: *mut Vec<u8>,
    _reserved: usize,
}

const _: () = assert!(std::mem::size_of::<AbiPackedByteArray>() == 16);

impl Default for AbiPackedByteArray {
    fn default() -> Self {
        Self {
            ptr: core::ptr::null_mut(),
            _reserved: 0,
        }
    }
}

impl Drop for AbiPackedByteArray {
    fn drop(&mut self) {
        self.destroy_in_place();
    }
}

impl Clone for AbiPackedByteArray {
    fn clone(&self) -> Self {
        let items = self.as_slice().to_vec();
        if items.is_empty() {
            Self::default()
        } else {
            Self {
                ptr: Box::into_raw(Box::new(items)),
                _reserved: 0,
            }
        }
    }
}

impl PartialEq for AbiPackedByteArray {
    fn eq(&self, other: &Self) -> bool {
        self.as_slice() == other.as_slice()
    }
}

impl Eq for AbiPackedByteArray {}

impl AbiPackedByteArray {
    #[must_use]
    pub fn len(&self) -> usize {
        self.as_slice().len()
    }

    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    #[must_use]
    pub fn as_slice(&self) -> &[u8] {
        if self.ptr.is_null() {
            &[]
        } else {
            // SAFETY: Non-null `self.ptr` was allocated via `Box::into_raw`.
            unsafe { (&*self.ptr).as_slice() }
        }
    }

    fn as_mut_slice(&mut self) -> &mut [u8] {
        if self.ptr.is_null() {
            &mut []
        } else {
            // SAFETY: Unique `&mut self` borrow of `Box::into_raw` vector.
            unsafe { (&mut *self.ptr).as_mut_slice() }
        }
    }

    pub fn destroy_in_place(&mut self) {
        let ptr = core::mem::replace(&mut self.ptr, core::ptr::null_mut());
        self._reserved = 0;
        if !ptr.is_null() {
            // SAFETY: `ptr` was allocated via `Box::into_raw` and just cleared.
            unsafe { drop(Box::from_raw(ptr)) };
        }
    }
}

/// Exact 16-byte opaque Godot 4.4 C-ABI `PackedStringArray` handle.
#[repr(C)]
#[derive(Debug)]
pub struct AbiPackedStringArray {
    ptr: *mut Vec<String>,
    _reserved: usize,
}

const _: () = assert!(std::mem::size_of::<AbiPackedStringArray>() == 16);

impl Default for AbiPackedStringArray {
    fn default() -> Self {
        Self {
            ptr: core::ptr::null_mut(),
            _reserved: 0,
        }
    }
}

impl Drop for AbiPackedStringArray {
    fn drop(&mut self) {
        self.destroy_in_place();
    }
}

impl Clone for AbiPackedStringArray {
    fn clone(&self) -> Self {
        let items = self.as_slice().to_vec();
        if items.is_empty() {
            Self::default()
        } else {
            Self {
                ptr: Box::into_raw(Box::new(items)),
                _reserved: 0,
            }
        }
    }
}

impl PartialEq for AbiPackedStringArray {
    fn eq(&self, other: &Self) -> bool {
        self.as_slice() == other.as_slice()
    }
}

impl Eq for AbiPackedStringArray {}

impl AbiPackedStringArray {
    #[must_use]
    pub fn len(&self) -> usize {
        self.as_slice().len()
    }

    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    #[must_use]
    pub fn as_slice(&self) -> &[String] {
        if self.ptr.is_null() {
            &[]
        } else {
            // SAFETY: Non-null `self.ptr` was allocated via `Box::into_raw`.
            unsafe { (&*self.ptr).as_slice() }
        }
    }

    pub fn destroy_in_place(&mut self) {
        let ptr = core::mem::replace(&mut self.ptr, core::ptr::null_mut());
        self._reserved = 0;
        if !ptr.is_null() {
            // SAFETY: `ptr` was allocated via `Box::into_raw` and just cleared.
            unsafe { drop(Box::from_raw(ptr)) };
        }
    }
}

/// Exact 16-byte Godot 4.4 C-ABI `Callable` value (`callable_custom_create2`).
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AbiCallable {
    pub object_id: u64,
    pub userdata: *mut c_void,
}

const _: () = assert!(std::mem::size_of::<AbiCallable>() == 16);

impl Default for AbiCallable {
    fn default() -> Self {
        Self {
            object_id: 0,
            userdata: core::ptr::null_mut(),
        }
    }
}

macro_rules! define_drop_fn {
    ($(($name:ident, $ptr_ty:ty, $val_ty:ty)),* $(,)?) => {
        $(
            /// # Safety
            /// `p_self` must point to an initialized target struct or be null.
            pub unsafe extern "C" fn $name(p_self: $ptr_ty) {
                if !p_self.is_null() {
                    // SAFETY: `p_self` is non-null and points to an initialized `$val_ty`.
                    // `destroy_in_place` frees the owned allocation and zeroes the handle,
                    // making repeated destroy or subsequent Rust `Drop` idempotent.
                    unsafe { (&mut *(p_self as *mut $val_ty)).destroy_in_place() };
                }
            }
        )*
    };
}

define_drop_fn! {
    (gdext_string_destroy, GDExtensionStringPtr, AbiString),
    (gdext_string_name_destroy, GDExtensionStringNamePtr, AbiStringName),
    (gdext_node_path_destroy, GDExtensionTypePtr, AbiNodePath),
}

macro_rules! define_abi_container {
    ($(($ty:ty, $new_fn:ident, $destroy_fn:ident, $size_fn:ident)),* $(,)?) => {
        $(
            /// # Safety
            /// `r_dest` must be valid uninitialized storage for target container.
            pub unsafe extern "C" fn $new_fn(r_dest: GDExtensionUninitializedTypePtr) {
                if !r_dest.is_null() {
                    // SAFETY: Writing default initialized opaque handle into `r_dest`.
                    unsafe { core::ptr::write(r_dest as *mut $ty, <$ty>::default()) };
                }
            }

            /// # Safety
            /// `p_self` must point to initialized target container or be null.
            pub unsafe extern "C" fn $destroy_fn(p_self: GDExtensionTypePtr) {
                if !p_self.is_null() {
                    // SAFETY: Reclaiming owned heap storage and zeroing handle in place.
                    unsafe { (&mut *(p_self as *mut $ty)).destroy_in_place() };
                }
            }

            /// # Safety
            /// `p_self` must point to initialized target container or be null.
            pub unsafe extern "C" fn $size_fn(p_self: GDExtensionConstTypePtr) -> GDExtensionInt {
                if p_self.is_null() { 0 } else {
                    // SAFETY: Reading initialized container length through shared reference.
                    unsafe { (&*(p_self as *const $ty)).len() as GDExtensionInt }
                }
            }
        )*
    };
}

define_abi_container! {
    (AbiArray, gdext_array_new, gdext_array_destroy, gdext_array_size),
    (AbiDictionary, gdext_dictionary_new, gdext_dictionary_destroy, gdext_dictionary_size),
    (AbiPackedByteArray, gdext_packed_byte_array_new, gdext_packed_byte_array_destroy, gdext_packed_byte_array_size),
    (AbiPackedStringArray, gdext_packed_string_array_new, gdext_packed_string_array_destroy, gdext_packed_string_array_size),
}

unsafe fn utf8_slice_or_empty(p_contents: *const c_char, p_size: GDExtensionInt) -> String {
    let Ok(len) = usize::try_from(p_size) else {
        return String::new();
    };
    if p_contents.is_null() || len == 0 || len > isize::MAX as usize {
        String::new()
    } else {
        // SAFETY: `p_contents` is non-null, `len <= isize::MAX`, and caller guarantees
        // `p_contents` points to `len` readable bytes.
        let bytes = unsafe { core::slice::from_raw_parts(p_contents as *const u8, len) };
        String::from_utf8_lossy(bytes).into_owned()
    }
}

/// # Safety
/// `r_dest` must be valid for writing `AbiString`; `p_contents` must be valid C string or null.
pub unsafe extern "C" fn gdext_string_new_with_latin1_chars(
    r_dest: GDExtensionUninitializedStringPtr,
    p_contents: *const c_char,
) {
    if !r_dest.is_null() {
        // SAFETY: Writing AbiString into r_dest.
        unsafe {
            core::ptr::write(
                r_dest as *mut AbiString,
                AbiString::new(cstr_or_empty(p_contents)),
            )
        };
    }
}

/// # Safety
/// `r_dest` must be valid for writing `AbiString`; `p_contents` valid C string or null.
pub unsafe extern "C" fn gdext_string_new_with_utf8_chars(
    r_dest: GDExtensionUninitializedStringPtr,
    p_contents: *const c_char,
) {
    // SAFETY: Delegating to latin1/utf8 writer.
    unsafe { gdext_string_new_with_latin1_chars(r_dest, p_contents) };
}

/// # Safety
/// `r_dest` must be valid for writing `AbiString`.
pub unsafe extern "C" fn gdext_string_new_with_utf8_chars_and_len(
    r_dest: GDExtensionUninitializedStringPtr,
    p_contents: *const c_char,
    p_size: GDExtensionInt,
) {
    if !r_dest.is_null() {
        // SAFETY: Extracting p_size bytes into r_dest AbiString.
        let s = unsafe { utf8_slice_or_empty(p_contents, p_size) };
        // SAFETY: Writing AbiString into r_dest.
        unsafe { core::ptr::write(r_dest as *mut AbiString, AbiString::new(s)) };
    }
}

/// # Safety
/// Godot 4.3/4.4 UTF-8 string constructor returning error code (`0` = OK).
pub unsafe extern "C" fn gdext_string_new_with_utf8_chars_and_len2(
    r_dest: GDExtensionUninitializedStringPtr,
    p_contents: *const c_char,
    p_size: GDExtensionInt,
) -> GDExtensionInt {
    // SAFETY: Delegating to gdext_string_new_with_utf8_chars_and_len.
    unsafe { gdext_string_new_with_utf8_chars_and_len(r_dest, p_contents, p_size) };
    0
}

/// # Safety
/// `p_self` points to `AbiString`, `r_text` points to writable buffer if non-null.
pub unsafe extern "C" fn gdext_string_to_utf8_chars(
    p_self: GDExtensionConstStringPtr,
    r_text: *mut c_char,
    p_max_write_length: GDExtensionInt,
) -> GDExtensionInt {
    if p_self.is_null() {
        return 0;
    }
    // SAFETY: `p_self` is non-null and points to an initialized 8-byte `AbiString`.
    let bytes = unsafe { (&*(p_self as *const AbiString)).as_str() }.as_bytes();
    if !r_text.is_null() && p_max_write_length > 0 {
        let max = (p_max_write_length as usize).min(bytes.len());
        // SAFETY: r_text holds at least p_max_write_length writable bytes.
        unsafe {
            core::ptr::copy_nonoverlapping(bytes.as_ptr(), r_text as *mut u8, max);
            if max < p_max_write_length as usize {
                *(r_text.add(max)) = 0;
            }
        }
    }
    bytes.len() as GDExtensionInt
}

/// # Safety
/// `p_self` points to `AbiString`, `r_text` points to writable buffer if non-null.
pub unsafe extern "C" fn gdext_string_to_latin1_chars(
    p_self: GDExtensionConstStringPtr,
    r_text: *mut c_char,
    p_max_write_length: GDExtensionInt,
) -> GDExtensionInt {
    // SAFETY: Delegating to UTF-8 char extraction.
    unsafe { gdext_string_to_utf8_chars(p_self, r_text, p_max_write_length) }
}

/// # Safety
/// `r_dest` must be valid for writing `AbiStringName`.
pub unsafe extern "C" fn gdext_string_name_new_with_latin1_chars(
    r_dest: GDExtensionUninitializedStringNamePtr,
    p_contents: *const c_char,
    _p_is_static: GDExtensionBool,
) {
    if !r_dest.is_null() {
        // SAFETY: Writing AbiStringName into r_dest.
        unsafe {
            core::ptr::write(
                r_dest as *mut AbiStringName,
                AbiStringName::new(cstr_or_empty(p_contents)),
            )
        };
    }
}

/// # Safety
/// `r_dest` must be valid for writing `AbiStringName`.
pub unsafe extern "C" fn gdext_string_name_new_with_utf8_chars(
    r_dest: GDExtensionUninitializedStringNamePtr,
    p_contents: *const c_char,
) {
    // SAFETY: Delegating to latin1 string_name constructor.
    unsafe { gdext_string_name_new_with_latin1_chars(r_dest, p_contents, 0) };
}

/// # Safety
/// `r_dest` must be valid for writing `AbiStringName`.
pub unsafe extern "C" fn gdext_string_name_new_with_utf8_chars_and_len(
    r_dest: GDExtensionUninitializedStringNamePtr,
    p_contents: *const c_char,
    p_size: GDExtensionInt,
) {
    if !r_dest.is_null() {
        // SAFETY: Reading p_size bytes into AbiStringName.
        let s = unsafe { utf8_slice_or_empty(p_contents, p_size) };
        // SAFETY: Writing AbiStringName into r_dest.
        unsafe { core::ptr::write(r_dest as *mut AbiStringName, AbiStringName::new(s)) };
    }
}

/// # Safety
/// `r_dest` points to `AbiNodePath`.
pub unsafe extern "C" fn gdext_node_path_new_with_utf8_chars(
    r_dest: GDExtensionUninitializedTypePtr,
    p_contents: *const c_char,
) {
    if !r_dest.is_null() {
        // SAFETY: Writing 8-byte `AbiNodePath` handle into `r_dest`.
        unsafe {
            core::ptr::write(
                r_dest as *mut AbiNodePath,
                AbiNodePath::new(cstr_or_empty(p_contents)),
            )
        };
    }
}

/// # Safety
/// `p_self` points to `AbiArray`.
pub unsafe extern "C" fn gdext_array_operator_index(
    p_self: GDExtensionTypePtr,
    p_index: GDExtensionInt,
) -> GDExtensionVariantPtr {
    let Ok(idx) = usize::try_from(p_index) else {
        return core::ptr::null_mut();
    };
    if p_self.is_null() {
        return core::ptr::null_mut();
    }
    // SAFETY: `p_self` is non-null and points to a mutable initialized `AbiArray`.
    match unsafe { (&mut *(p_self as *mut AbiArray)).as_mut_slice().get_mut(idx) } {
        Some(item) => (item as *mut AbiVariant) as GDExtensionVariantPtr,
        None => core::ptr::null_mut(),
    }
}

/// # Safety
/// `p_self` points to `AbiArray`.
pub unsafe extern "C" fn gdext_array_operator_index_const(
    p_self: GDExtensionConstTypePtr,
    p_index: GDExtensionInt,
) -> GDExtensionVariantPtr {
    let Ok(idx) = usize::try_from(p_index) else {
        return core::ptr::null_mut();
    };
    if p_self.is_null() {
        return core::ptr::null_mut();
    }
    // SAFETY: `p_self` is non-null and read through a shared `&AbiArray` reference.
    match unsafe { (&*(p_self as *const AbiArray)).as_slice().get(idx) } {
        Some(item) => (item as *const AbiVariant) as GDExtensionVariantPtr,
        None => core::ptr::null_mut(),
    }
}

/// # Safety
/// Godot 4 `array_set_typed` metadata hook.
pub unsafe extern "C" fn gdext_array_set_typed(
    _p_self: GDExtensionTypePtr,
    _p_type: GDExtensionVariantType,
    _p_class_name: GDExtensionConstStringNamePtr,
    _p_script: GDExtensionConstVariantPtr,
) {
}

/// # Safety
/// `p_self` points to `AbiPackedByteArray`.
pub unsafe extern "C" fn gdext_packed_byte_array_operator_index(
    p_self: GDExtensionTypePtr,
    p_index: GDExtensionInt,
) -> *mut u8 {
    let Ok(idx) = usize::try_from(p_index) else {
        return core::ptr::null_mut();
    };
    if p_self.is_null() {
        return core::ptr::null_mut();
    }
    // SAFETY: `p_self` is non-null and points to a mutable initialized `AbiPackedByteArray`.
    match unsafe {
        (&mut *(p_self as *mut AbiPackedByteArray))
            .as_mut_slice()
            .get_mut(idx)
    } {
        Some(b) => b as *mut u8,
        None => core::ptr::null_mut(),
    }
}

/// # Safety
/// `p_self` points to `AbiPackedByteArray`.
pub unsafe extern "C" fn gdext_packed_byte_array_operator_index_const(
    p_self: GDExtensionConstTypePtr,
    p_index: GDExtensionInt,
) -> *const u8 {
    let Ok(idx) = usize::try_from(p_index) else {
        return core::ptr::null();
    };
    if p_self.is_null() {
        return core::ptr::null();
    }
    // SAFETY: `p_self` is non-null and read through a shared `&AbiPackedByteArray` reference.
    match unsafe { (&*(p_self as *const AbiPackedByteArray)).as_slice().get(idx) } {
        Some(b) => b as *const u8,
        None => core::ptr::null(),
    }
}

// ---------------------------------------------------------------------------
// 9. ClassDB Registration, Method Binds & Object Lifecycle
// ---------------------------------------------------------------------------

unsafe fn read_string_name(ptr: GDExtensionConstStringNamePtr) -> String {
    if ptr.is_null() {
        String::new()
    } else {
        // SAFETY: Non-null caller-supplied 8-byte `AbiStringName` pointer.
        unsafe { (&*(ptr as *const AbiStringName)).as_str().to_owned() }
    }
}

unsafe fn register_class_common(
    p_library: GDExtensionClassLibraryPtr,
    p_class_name: GDExtensionConstStringNamePtr,
    p_parent_class_name: GDExtensionConstStringNamePtr,
    info: GDExtensionClassCreationInfo3,
    info4: Option<GDExtensionClassCreationInfo4>,
) {
    if p_class_name.is_null() {
        return;
    }
    // SAFETY: StringName pointers checked inside helper.
    let (class_name, parent_name) = unsafe {
        (
            read_string_name(p_class_name),
            read_string_name(p_parent_class_name),
        )
    };
    access_registry(|reg| {
        let entry =
            reg.classes
                .entry(class_name.clone())
                .or_insert_with(|| RegisteredExtensionClass {
                    name: class_name,
                    ..Default::default()
                });
        entry.parent_name = parent_name;
        entry.library_key = p_library as usize;
        entry.is_virtual = info.is_virtual != 0;
        entry.is_abstract = info.is_abstract != 0;
        entry.is_exposed = info.is_exposed != 0;
        entry.is_runtime = info.is_runtime != 0;
        entry.creation_info = info;
        if info4.is_some() {
            entry.creation_info4 = info4;
        }
    });
}

fn lookup_class_method<R>(
    class_name: &str,
    method_name: &str,
    f: impl FnOnce(&RegisteredMethod) -> R,
) -> Option<R> {
    access_registry(|reg| {
        let mut cursor = class_name;
        for _ in 0..16 {
            let cls = reg.classes.get(cursor)?;
            if let Some(m) = cls.methods.get(method_name) {
                return Some(f(m));
            }
            cursor = cls.parent_name.as_str();
        }
        None
    })
}

/// # Safety
/// `p_class_name`, `p_parent_class_name`, and `p_extension_funcs` must point to valid structs.
pub unsafe extern "C" fn gdext_classdb_register_extension_class3(
    p_library: GDExtensionClassLibraryPtr,
    p_class_name: GDExtensionConstStringNamePtr,
    p_parent_class_name: GDExtensionConstStringNamePtr,
    p_extension_funcs: *const GDExtensionClassCreationInfo3,
) {
    if !p_extension_funcs.is_null() {
        // SAFETY: Pointers checked non-null before delegating registration.
        unsafe {
            register_class_common(
                p_library,
                p_class_name,
                p_parent_class_name,
                *p_extension_funcs,
                None,
            )
        };
    }
}

/// # Safety
/// `p_class_name`, `p_parent_class_name`, and `p_extension_funcs` must point to valid structs.
pub unsafe extern "C" fn gdext_classdb_register_extension_class2(
    p_library: GDExtensionClassLibraryPtr,
    p_class_name: GDExtensionConstStringNamePtr,
    p_parent_class_name: GDExtensionConstStringNamePtr,
    p_extension_funcs: *const GDExtensionClassCreationInfo2,
) {
    if p_extension_funcs.is_null() {
        return;
    }
    // SAFETY: p_extension_funcs checked non-null.
    let v2 = unsafe { *p_extension_funcs };
    let v3 = GDExtensionClassCreationInfo3 {
        is_virtual: v2.is_virtual,
        is_abstract: v2.is_abstract,
        is_exposed: v2.is_exposed,
        is_runtime: 0,
        set_func: v2.set_func,
        get_func: v2.get_func,
        get_property_list_func: v2.get_property_list_func,
        free_property_list_func: v2.free_property_list_func,
        property_can_revert_func: v2.property_can_revert_func,
        property_get_revert_func: v2.property_get_revert_func,
        validate_property_func: None,
        notification_func: v2.notification_func,
        to_string_func: v2.to_string_func,
        reference_func: v2.reference_func,
        unreference_func: v2.unreference_func,
        create_instance_func: v2.create_instance_func,
        free_instance_func: v2.free_instance_func,
        recreate_instance_func: v2.recreate_instance_func,
        get_virtual_func: v2.get_virtual_func,
        get_virtual_call_data_func: v2.get_virtual_call_data_func,
        call_virtual_with_data_func: v2.call_virtual_with_data_func,
        class_userdata: v2.class_userdata,
    };
    // SAFETY: Delegating converted CreationInfo3 struct.
    unsafe { register_class_common(p_library, p_class_name, p_parent_class_name, v3, None) };
}

/// # Safety
/// Alias for Godot 4.0 `classdb_register_extension_class`.
pub unsafe extern "C" fn gdext_classdb_register_extension_class(
    p_library: GDExtensionClassLibraryPtr,
    p_class_name: GDExtensionConstStringNamePtr,
    p_parent_class_name: GDExtensionConstStringNamePtr,
    p_extension_funcs: *const GDExtensionClassCreationInfo2,
) {
    // SAFETY: Delegating to register_extension_class2.
    unsafe {
        gdext_classdb_register_extension_class2(
            p_library,
            p_class_name,
            p_parent_class_name,
            p_extension_funcs,
        )
    };
}

/// # Safety
/// `p_class_name`, `p_parent_class_name`, and `p_extension_funcs` (Godot 4.4 `CreationInfo4`) must be valid.
pub unsafe extern "C" fn gdext_classdb_register_extension_class4(
    p_library: GDExtensionClassLibraryPtr,
    p_class_name: GDExtensionConstStringNamePtr,
    p_parent_class_name: GDExtensionConstStringNamePtr,
    p_extension_funcs: *const GDExtensionClassCreationInfo4,
) {
    if p_extension_funcs.is_null() {
        return;
    }
    // SAFETY: p_extension_funcs checked non-null.
    let v4 = unsafe { *p_extension_funcs };
    let v3 = GDExtensionClassCreationInfo3 {
        is_virtual: v4.is_virtual,
        is_abstract: v4.is_abstract,
        is_exposed: v4.is_exposed,
        is_runtime: v4.is_runtime,
        set_func: v4.set_func,
        get_func: v4.get_func,
        get_property_list_func: v4.get_property_list_func,
        free_property_list_func: v4.free_property_list_func,
        property_can_revert_func: v4.property_can_revert_func,
        property_get_revert_func: v4.property_get_revert_func,
        validate_property_func: v4.validate_property_func,
        to_string_func: v4.to_string_func,
        reference_func: v4.reference_func,
        unreference_func: v4.unreference_func,
        free_instance_func: v4.free_instance_func,
        recreate_instance_func: v4.recreate_instance_func,
        class_userdata: v4.class_userdata,
        ..Default::default()
    };
    // SAFETY: Registering class with v4 CreationInfo preserved.
    unsafe { register_class_common(p_library, p_class_name, p_parent_class_name, v3, Some(v4)) };
}

/// # Safety
/// `p_class_name` and `p_method_info` must point to valid structs.
pub unsafe extern "C" fn gdext_classdb_register_extension_class_method(
    _p_library: GDExtensionClassLibraryPtr,
    p_class_name: GDExtensionConstStringNamePtr,
    p_method_info: *const GDExtensionClassMethodInfo,
) {
    if p_class_name.is_null() || p_method_info.is_null() {
        return;
    }
    // SAFETY: Pointers checked non-null.
    let (class_name, info) = unsafe { (read_string_name(p_class_name), *p_method_info) };
    if info.name.is_null() {
        return;
    }
    // SAFETY: info.name checked non-null.
    let method_name = unsafe { read_string_name(info.name as GDExtensionConstStringNamePtr) };
    access_registry(|reg| {
        if let Some(cls) = reg.classes.get_mut(&class_name) {
            cls.methods.insert(
                method_name.clone(),
                RegisteredMethod {
                    name: method_name,
                    userdata: info.method_userdata,
                    call_func: info.call_func,
                    ptrcall_func: info.ptrcall_func,
                    flags: info.method_flags,
                    has_return_value: info.has_return_value != 0,
                },
            );
        }
    });
}

/// # Safety
/// `p_class_name` and `p_method_info` must point to valid structs.
pub unsafe extern "C" fn gdext_classdb_register_extension_class_virtual_method(
    _p_library: GDExtensionClassLibraryPtr,
    p_class_name: GDExtensionConstStringNamePtr,
    p_method_info: *const GDExtensionClassVirtualMethodInfo,
) {
    if p_class_name.is_null() || p_method_info.is_null() {
        return;
    }
    // SAFETY: Pointers checked non-null.
    let (class_name, info) = unsafe { (read_string_name(p_class_name), *p_method_info) };
    if info.name.is_null() {
        return;
    }
    // SAFETY: info.name checked non-null.
    let name = unsafe { read_string_name(info.name as GDExtensionConstStringNamePtr) };
    access_registry(|reg| {
        if let Some(cls) = reg.classes.get_mut(&class_name) {
            cls.virtual_methods.insert(
                name.clone(),
                RegisteredVirtualMethod {
                    name,
                    flags: info.method_flags,
                    argument_count: info.argument_count,
                },
            );
        }
    });
}

/// # Safety
/// `p_class_name` and `p_info` must point to valid structs.
pub unsafe extern "C" fn gdext_classdb_register_extension_class_property_indexed(
    _p_library: GDExtensionClassLibraryPtr,
    p_class_name: GDExtensionConstStringNamePtr,
    p_info: *const GDExtensionPropertyInfo,
    p_setter: GDExtensionConstStringNamePtr,
    p_getter: GDExtensionConstStringNamePtr,
    _p_index: GDExtensionInt,
) {
    if p_class_name.is_null() || p_info.is_null() {
        return;
    }
    // SAFETY: Pointers checked non-null.
    let (class_name, info, setter, getter) = unsafe {
        (
            read_string_name(p_class_name),
            *p_info,
            read_string_name(p_setter),
            read_string_name(p_getter),
        )
    };
    // SAFETY: Null-safe StringName/AbiString dereference.
    let (prop_name, hint_string) = unsafe {
        (
            read_string_name(info.name as GDExtensionConstStringNamePtr),
            if info.hint_string.is_null() {
                String::new()
            } else {
                (&*(info.hint_string as *const AbiString))
                    .as_str()
                    .to_owned()
            },
        )
    };
    access_registry(|reg| {
        if let Some(cls) = reg.classes.get_mut(&class_name) {
            cls.properties.insert(
                prop_name.clone(),
                RegisteredProperty {
                    name: prop_name,
                    property_type: info.r#type,
                    hint: info.hint,
                    hint_string,
                    usage: info.usage,
                    setter,
                    getter,
                },
            );
        }
    });
}

/// # Safety
/// `p_class_name` and `p_info` must point to valid structs.
pub unsafe extern "C" fn gdext_classdb_register_extension_class_property(
    p_library: GDExtensionClassLibraryPtr,
    p_class_name: GDExtensionConstStringNamePtr,
    p_info: *const GDExtensionPropertyInfo,
    p_setter: GDExtensionConstStringNamePtr,
    p_getter: GDExtensionConstStringNamePtr,
) {
    // SAFETY: Delegating to indexed property hook.
    unsafe {
        gdext_classdb_register_extension_class_property_indexed(
            p_library,
            p_class_name,
            p_info,
            p_setter,
            p_getter,
            -1,
        )
    };
}

/// # Safety
/// `p_class_name`, `p_group_name`, and `p_prefix` must be valid string pointers.
pub unsafe extern "C" fn gdext_classdb_register_extension_class_property_group(
    _p_library: GDExtensionClassLibraryPtr,
    p_class_name: GDExtensionConstStringNamePtr,
    p_group_name: GDExtensionConstStringPtr,
    p_prefix: GDExtensionConstStringPtr,
) {
    if p_class_name.is_null() {
        return;
    }
    // SAFETY: Non-null pointers reference initialized AbiStringName / AbiString.
    let (class_name, group, prefix) = unsafe {
        (
            read_string_name(p_class_name),
            if p_group_name.is_null() {
                String::new()
            } else {
                (&*(p_group_name as *const AbiString)).as_str().to_owned()
            },
            if p_prefix.is_null() {
                String::new()
            } else {
                (&*(p_prefix as *const AbiString)).as_str().to_owned()
            },
        )
    };
    access_registry(|reg| {
        if let Some(cls) = reg.classes.get_mut(&class_name) {
            cls.property_groups.push((group, prefix));
        }
    });
}

/// # Safety
/// `p_class_name`, `p_subgroup_name`, and `p_prefix` must be valid string pointers.
pub unsafe extern "C" fn gdext_classdb_register_extension_class_property_subgroup(
    p_library: GDExtensionClassLibraryPtr,
    p_class_name: GDExtensionConstStringNamePtr,
    p_subgroup_name: GDExtensionConstStringPtr,
    p_prefix: GDExtensionConstStringPtr,
) {
    // SAFETY: Forwarding subgroup to property_group table.
    unsafe {
        gdext_classdb_register_extension_class_property_group(
            p_library,
            p_class_name,
            p_subgroup_name,
            p_prefix,
        )
    };
}

/// # Safety
/// `p_class_name`, `p_signal_name`, and `p_argument_info` must be valid.
pub unsafe extern "C" fn gdext_classdb_register_extension_class_signal(
    _p_library: GDExtensionClassLibraryPtr,
    p_class_name: GDExtensionConstStringNamePtr,
    p_signal_name: GDExtensionConstStringNamePtr,
    p_argument_info: *const GDExtensionPropertyInfo,
    p_argument_count: GDExtensionInt,
) {
    if p_class_name.is_null() || p_signal_name.is_null() {
        return;
    }
    // SAFETY: Pointers checked non-null.
    let (class_name, signal_name) = unsafe {
        (
            read_string_name(p_class_name),
            read_string_name(p_signal_name),
        )
    };
    let mut arg_names = Vec::new();
    if !p_argument_info.is_null()
        && let Ok(count) = usize::try_from(p_argument_count)
        && count > 0
        && count
            .checked_mul(core::mem::size_of::<GDExtensionPropertyInfo>())
            .is_some_and(|bytes| bytes <= isize::MAX as usize)
    {
        // SAFETY: `p_argument_info` was checked non-null and `count * size_of::<GDExtensionPropertyInfo>() <= isize::MAX`.
        // Caller guarantees `p_argument_info` is properly aligned and points to `count` initialized
        // `GDExtensionPropertyInfo` entries within a single allocation, immutable for this loop.
        let props = unsafe { core::slice::from_raw_parts(p_argument_info, count) };
        for prop in props {
            // SAFETY: `prop.name` is checked inside `read_string_name`.
            arg_names.push(unsafe { read_string_name(prop.name as GDExtensionConstStringNamePtr) });
        }
    }
    access_registry(|reg| {
        if let Some(cls) = reg.classes.get_mut(&class_name) {
            cls.signals.insert(
                signal_name.clone(),
                RegisteredSignal {
                    name: signal_name,
                    argument_names: arg_names,
                },
            );
        }
    });
}

/// # Safety
/// `p_class_name`, `p_enum_name`, and `p_constant_name` must be valid.
pub unsafe extern "C" fn gdext_classdb_register_extension_class_integer_constant(
    _p_library: GDExtensionClassLibraryPtr,
    p_class_name: GDExtensionConstStringNamePtr,
    _p_enum_name: GDExtensionConstStringNamePtr,
    p_constant_name: GDExtensionConstStringNamePtr,
    p_constant_value: GDExtensionInt,
    _p_is_bitfield: GDExtensionBool,
) {
    if p_class_name.is_null() || p_constant_name.is_null() {
        return;
    }
    // SAFETY: Pointers checked non-null.
    let (class_name, const_name) = unsafe {
        (
            read_string_name(p_class_name),
            read_string_name(p_constant_name),
        )
    };
    access_registry(|reg| {
        if let Some(cls) = reg.classes.get_mut(&class_name) {
            cls.integer_constants.insert(const_name, p_constant_value);
        }
    });
}

/// # Safety
/// `p_class_name` must be valid.
pub unsafe extern "C" fn gdext_classdb_unregister_extension_class(
    _p_library: GDExtensionClassLibraryPtr,
    p_class_name: GDExtensionConstStringNamePtr,
) {
    if !p_class_name.is_null() {
        // SAFETY: p_class_name verified non-null.
        let class_name = unsafe { read_string_name(p_class_name) };
        access_registry(|reg| {
            reg.classes.remove(&class_name);
        });
    }
}

/// # Safety
/// `p_classname` must point to a valid `AbiStringName`.
pub unsafe extern "C" fn gdext_classdb_construct_object2(
    p_classname: GDExtensionConstStringNamePtr,
) -> GDExtensionObjectPtr {
    if p_classname.is_null() {
        return core::ptr::null_mut();
    }
    // SAFETY: p_classname verified non-null.
    let class_name = unsafe { read_string_name(p_classname) };
    let (create4, create3, userdata) = access_registry(|reg| {
        reg.classes
            .get(&class_name)
            .map(|c| {
                (
                    c.creation_info4.and_then(|i| i.create_instance_func),
                    c.creation_info.create_instance_func,
                    c.creation_info.class_userdata,
                )
            })
            .unwrap_or((None, None, core::ptr::null_mut()))
    });
    if let Some(f4) = create4 {
        // SAFETY: Calling Godot 4.4 create_instance_func2.
        let obj = unsafe { f4(userdata, 1) };
        if !obj.is_null() {
            return obj;
        }
    } else if let Some(f3) = create3 {
        // SAFETY: Calling Godot 4.2/4.3 create_instance_func.
        let obj = unsafe { f3(userdata) };
        if !obj.is_null() {
            return obj;
        }
    }
    let id = NEXT_OBJECT_INSTANCE_ID.fetch_add(1, Ordering::Relaxed);
    let obj = Box::into_raw(Box::new(AbiObject {
        class_name,
        instance_id: id,
        extension_instance: core::ptr::null_mut(),
        extension_userdata: core::ptr::null_mut(),
    })) as *mut c_void;
    access_registry(|reg| {
        reg.objects.insert(id, obj);
    });
    obj
}

/// # Safety
/// `p_classname` must point to a valid `AbiStringName`.
pub unsafe extern "C" fn gdext_classdb_construct_object(
    p_classname: GDExtensionConstStringNamePtr,
) -> GDExtensionObjectPtr {
    // SAFETY: Delegating to construct_object2.
    unsafe { gdext_classdb_construct_object2(p_classname) }
}

/// # Safety
/// `p_classname` must point to a valid `AbiStringName`.
pub unsafe extern "C" fn gdext_classdb_get_class_tag(
    p_classname: GDExtensionConstStringNamePtr,
) -> *mut c_void {
    if p_classname.is_null() {
        return core::ptr::null_mut();
    }
    // SAFETY: p_classname verified non-null.
    let class_name = unsafe { read_string_name(p_classname) };
    access_registry(|reg| {
        if let Some(&tag) = reg.class_tags.get(&class_name) {
            return tag;
        }
        let tag = Box::into_raw(Box::new(class_name.clone())) as *mut c_void;
        reg.class_tags.insert(class_name, tag);
        tag
    })
}

/// # Safety
/// `p_classname` and `p_methodname` must point to valid `AbiStringName`.
pub unsafe extern "C" fn gdext_classdb_get_method_bind(
    p_classname: GDExtensionConstStringNamePtr,
    p_methodname: GDExtensionConstStringNamePtr,
    p_hash: GDExtensionInt,
) -> GDExtensionMethodBindPtr {
    if p_classname.is_null() || p_methodname.is_null() {
        return core::ptr::null_mut();
    }
    // SAFETY: Pointers verified non-null.
    let (class_name, method_name) = unsafe {
        (
            read_string_name(p_classname),
            read_string_name(p_methodname),
        )
    };
    access_registry(|reg| {
        let key = (class_name.clone(), method_name.clone());
        if let Some(&bind) = reg.method_binds.get(&key) {
            return bind;
        }
        let ptr = Box::into_raw(Box::new(MethodBindEntry {
            class_name,
            method_name,
            hash: p_hash,
        })) as *mut c_void;
        reg.method_binds.insert(key, ptr);
        ptr
    })
}

/// # Safety
/// `p_o`, `p_classname`, and `p_instance` must be valid.
pub unsafe extern "C" fn gdext_object_set_instance(
    p_o: GDExtensionObjectPtr,
    p_classname: GDExtensionConstStringNamePtr,
    p_instance: GDExtensionClassInstancePtr,
) {
    if p_o.is_null() {
        return;
    }
    let new_class_name = if p_classname.is_null() {
        None
    } else {
        // SAFETY: Read `p_classname` before creating `&mut AbiObject` to avoid any aliasing.
        Some(unsafe { read_string_name(p_classname) })
    };
    // SAFETY: Shared read above has ended; `p_o` points to a valid `AbiObject`.
    let obj = unsafe { &mut *(p_o as *mut AbiObject) };
    if let Some(name) = new_class_name {
        obj.class_name = name;
    }
    obj.extension_instance = p_instance;
}

/// # Safety
/// `p_o` and `p_token` identify the object/extension binding.
pub unsafe extern "C" fn gdext_object_set_instance_binding(
    p_o: GDExtensionObjectPtr,
    p_token: *mut c_void,
    p_binding: *mut c_void,
    p_callbacks: *const GDExtensionInstanceBindingCallbacks,
) {
    if p_o.is_null() {
        return;
    }
    let free_callback = if p_callbacks.is_null() {
        None
    } else {
        // SAFETY: `p_callbacks` was checked non-null; caller guarantees it is properly aligned
        // and points to an initialized `GDExtensionInstanceBindingCallbacks` valid for this call.
        unsafe { (*p_callbacks).free_callback }
    };
    access_registry(|reg| {
        reg.instance_bindings.insert(
            (p_o as usize, p_token as usize),
            InstanceBindingEntry {
                binding: p_binding,
                free_callback,
            },
        );
    });
}

/// # Safety
/// `p_o` and `p_token` identify the object/extension binding.
pub unsafe extern "C" fn gdext_object_get_instance_binding(
    p_o: GDExtensionObjectPtr,
    p_token: *mut c_void,
    p_callbacks: *const GDExtensionInstanceBindingCallbacks,
) -> *mut c_void {
    if p_o.is_null() {
        return core::ptr::null_mut();
    }
    if let Some(ptr) = access_registry(|reg| {
        reg.instance_bindings
            .get(&(p_o as usize, p_token as usize))
            .map(|e| e.binding)
    }) {
        return ptr;
    }
    if !p_callbacks.is_null() {
        // SAFETY: p_callbacks checked non-null.
        let cbs = unsafe { *p_callbacks };
        if let Some(create_cb) = cbs.create_callback {
            // SAFETY: Invoking registered instance-binding create_callback.
            let binding = unsafe { create_cb(p_token, p_o) };
            access_registry(|reg| {
                reg.instance_bindings.insert(
                    (p_o as usize, p_token as usize),
                    InstanceBindingEntry {
                        binding,
                        free_callback: cbs.free_callback,
                    },
                );
            });
            return binding;
        }
    }
    core::ptr::null_mut()
}

/// # Safety
/// `p_o` and `p_token` identify the binding to free.
pub unsafe extern "C" fn gdext_object_free_instance_binding(
    p_o: GDExtensionObjectPtr,
    p_token: *mut c_void,
) {
    if p_o.is_null() {
        return;
    }
    if let Some(entry) = access_registry(|reg| {
        reg.instance_bindings
            .remove(&(p_o as usize, p_token as usize))
    }) && let Some(free_cb) = entry.free_callback
    {
        // SAFETY: Invoking stored free_callback for removed binding.
        unsafe { free_cb(p_token, p_o, entry.binding) };
    }
}

/// # Safety
/// `p_o` points to `AbiObject`; `r_classname` is uninitialized `AbiStringName`.
pub unsafe extern "C" fn gdext_object_get_class_name(
    p_o: GDExtensionConstObjectPtr,
    _p_library: GDExtensionClassLibraryPtr,
    r_classname: GDExtensionUninitializedStringNamePtr,
) -> GDExtensionBool {
    if p_o.is_null() || r_classname.is_null() {
        return 0;
    }
    // SAFETY: Pointers checked non-null.
    let name = unsafe { (&*(p_o as *const AbiObject)).class_name.clone() };
    // SAFETY: Writing AbiStringName into r_classname.
    unsafe { core::ptr::write(r_classname as *mut AbiStringName, AbiStringName::new(name)) };
    1
}

/// # Safety
/// `p_object` and `p_class_tag` must be valid.
pub unsafe extern "C" fn gdext_object_cast_to(
    p_object: GDExtensionConstObjectPtr,
    p_class_tag: *mut c_void,
) -> GDExtensionObjectPtr {
    if p_object.is_null() || p_class_tag.is_null() {
        return core::ptr::null_mut();
    }
    // SAFETY: p_object checked non-null.
    let mut cursor = unsafe { (&*(p_object as *const AbiObject)).class_name.clone() };
    let Some(target) = access_registry(|reg| {
        reg.class_tags.iter().find_map(|(name, &tag)| {
            if tag == p_class_tag {
                Some(name.clone())
            } else {
                None
            }
        })
    }) else {
        return core::ptr::null_mut();
    };
    let builtin_db = ClassDb::global_godot44();
    for _ in 0..32 {
        if cursor == target {
            return p_object as GDExtensionObjectPtr;
        }
        if let Some(parent) =
            access_registry(|reg| reg.classes.get(&cursor).map(|c| c.parent_name.clone()))
        {
            cursor = parent;
        } else if builtin_db.inherits(&cursor, &target) {
            return p_object as GDExtensionObjectPtr;
        } else {
            break;
        }
    }
    core::ptr::null_mut()
}

/// # Safety
/// `p_o` points to `AbiObject` or null.
pub unsafe extern "C" fn gdext_object_get_instance_id(p_o: GDExtensionConstObjectPtr) -> u64 {
    if p_o.is_null() {
        0
    } else {
        // SAFETY: p_o points to valid AbiObject.
        unsafe { (&*(p_o as *const AbiObject)).instance_id }
    }
}

/// # Safety
/// Looks up live `AbiObject` by numeric ID.
pub unsafe extern "C" fn gdext_object_get_instance_from_id(
    p_instance_id: u64,
) -> GDExtensionObjectPtr {
    access_registry(|reg| {
        reg.objects
            .get(&p_instance_id)
            .copied()
            .unwrap_or(core::ptr::null_mut())
    })
}

/// # Safety
/// `p_object` and `p_method` must be valid.
pub unsafe extern "C" fn gdext_object_has_script_method(
    p_object: GDExtensionConstObjectPtr,
    p_method: GDExtensionConstStringNamePtr,
) -> GDExtensionBool {
    if p_object.is_null() || p_method.is_null() {
        return 0;
    }
    // SAFETY: Pointers checked non-null.
    let (cls, m) = unsafe {
        (
            (&*(p_object as *const AbiObject)).class_name.as_str(),
            read_string_name(p_method),
        )
    };
    u8::from(lookup_class_method(cls, &m, |_| ()).is_some())
}

/// # Safety
/// `p_object`, `p_method`, and argument/return pointers must be valid.
pub unsafe extern "C" fn gdext_object_call_script_method(
    p_object: GDExtensionObjectPtr,
    p_method: GDExtensionConstStringNamePtr,
    p_args: *const GDExtensionConstVariantPtr,
    p_argument_count: GDExtensionInt,
    r_return: GDExtensionVariantPtr,
    r_error: *mut GDExtensionCallError,
) {
    if p_object.is_null() || p_method.is_null() {
        if !r_error.is_null() {
            // SAFETY: r_error checked non-null.
            unsafe {
                *r_error = GDExtensionCallError {
                    error: GDExtensionCallErrorType::InstanceIsNull,
                    argument: 0,
                    expected: 0,
                }
            };
        }
        return;
    }
    // SAFETY: Pointers checked non-null.
    let (obj, method_name) =
        unsafe { (&*(p_object as *const AbiObject), read_string_name(p_method)) };
    if let Some((userdata, Some(call_fn))) =
        lookup_class_method(&obj.class_name, &method_name, |m| (m.userdata, m.call_func))
    {
        // SAFETY: Registered extension method `call_func` invoked with stored userdata & instance.
        unsafe {
            call_fn(
                userdata,
                obj.extension_instance,
                p_args,
                p_argument_count,
                r_return,
                r_error,
            )
        };
        return;
    }
    if !r_error.is_null() {
        // SAFETY: r_error checked non-null.
        unsafe {
            *r_error = GDExtensionCallError {
                error: GDExtensionCallErrorType::InvalidMethod,
                argument: 0,
                expected: 0,
            }
        };
    }
}

/// # Safety
/// Dispatches a `MethodBind` dynamically via Variant arguments.
pub unsafe extern "C" fn gdext_object_method_bind_call(
    p_method_bind: GDExtensionMethodBindPtr,
    p_instance: GDExtensionObjectPtr,
    p_args: *const GDExtensionConstVariantPtr,
    p_argument_count: GDExtensionInt,
    r_ret: GDExtensionUninitializedVariantPtr,
    r_error: *mut GDExtensionCallError,
) {
    if p_method_bind.is_null() || p_instance.is_null() {
        if !r_error.is_null() {
            // SAFETY: r_error checked non-null.
            unsafe {
                *r_error = GDExtensionCallError {
                    error: GDExtensionCallErrorType::InvalidMethod,
                    argument: 0,
                    expected: 0,
                }
            };
        }
        return;
    }
    // SAFETY: `p_method_bind` and `p_instance` come from registry constructors.
    let (entry, obj) = unsafe {
        (
            &*(p_method_bind as *const MethodBindEntry),
            &*(p_instance as *const AbiObject),
        )
    };

    if let Some((userdata, Some(call_fn))) =
        lookup_class_method(&entry.class_name, &entry.method_name, |m| {
            (m.userdata, m.call_func)
        })
    {
        // SAFETY: Calling registered extension method through method bind.
        unsafe {
            call_fn(
                userdata,
                obj.extension_instance,
                p_args,
                p_argument_count,
                r_ret,
                r_error,
            )
        };
        return;
    }
    if !r_error.is_null() {
        // SAFETY: r_error checked non-null.
        unsafe { *r_error = GDExtensionCallError::default() };
    }

    let server_name = if matches!(
        obj.class_name.as_str(),
        "RenderingServer" | "PhysicsServer3D" | "NavigationServer3D"
    ) {
        Some(obj.class_name.as_str())
    } else if matches!(
        entry.class_name.as_str(),
        "RenderingServer" | "PhysicsServer3D" | "NavigationServer3D"
    ) {
        Some(entry.class_name.as_str())
    } else {
        None
    };

    // SAFETY: Reading variant argument slice for singleton or Object fallback dispatch.
    let args_abi = unsafe { collect_variant_args(p_args, p_argument_count) };
    if let Some(srv) = server_name {
        let ir_args: Vec<IrValue> = args_abi.iter().map(abi_to_ir).collect();
        if let Some(res_val) = access_servers(|s| match srv {
            "RenderingServer" => s.rendering.dispatch(&entry.method_name, &ir_args),
            "PhysicsServer3D" => s.physics3d.dispatch(&entry.method_name, &ir_args),
            "NavigationServer3D" => s.navigation3d.dispatch(&entry.method_name, &ir_args),
            _ => None,
        }) {
            if !r_ret.is_null() {
                // SAFETY: r_ret checked non-null.
                unsafe { core::ptr::write(r_ret as *mut AbiVariant, AbiVariant::new(res_val)) };
            }
            return;
        }
    }

    if !r_ret.is_null() {
        let fallback = match entry.method_name.as_str() {
            "get_class" => AbiVariant::new(IrValue::String(obj.class_name.clone())),
            "get_instance_id" => AbiVariant::new(IrValue::I64(obj.instance_id as i64)),
            "is_class" => {
                let target = args_abi.first().and_then(AbiVariant::as_str).unwrap_or("");
                AbiVariant::new(IrValue::Bool(target == obj.class_name))
            }
            _ => AbiVariant::new(IrValue::Nil),
        };
        // SAFETY: r_ret checked non-null.
        unsafe { core::ptr::write(r_ret as *mut AbiVariant, fallback) };
    }
}

/// # Safety
/// Dispatches a `MethodBind` via raw typed pointer arguments.
pub unsafe extern "C" fn gdext_object_method_bind_ptrcall(
    p_method_bind: GDExtensionMethodBindPtr,
    p_instance: GDExtensionObjectPtr,
    p_args: *const GDExtensionConstTypePtr,
    r_ret: GDExtensionTypePtr,
) {
    if p_method_bind.is_null() || p_instance.is_null() {
        return;
    }
    // SAFETY: `p_method_bind` and `p_instance` come from registry constructors.
    let (entry, obj) = unsafe {
        (
            &*(p_method_bind as *const MethodBindEntry),
            &*(p_instance as *const AbiObject),
        )
    };
    if let Some((userdata, Some(ptrcall_fn))) =
        lookup_class_method(&entry.class_name, &entry.method_name, |m| {
            (m.userdata, m.ptrcall_func)
        })
    {
        // SAFETY: Invoking registered method `ptrcall_func` with valid instance pointer.
        unsafe { ptrcall_fn(userdata, obj.extension_instance, p_args, r_ret) };
    }
}

/// # Safety
/// Destroys an `AbiObject`, invokes extension `free_instance_func` & binding `free_callback`, and removes it.
pub unsafe extern "C" fn gdext_object_destroy(p_o: GDExtensionObjectPtr) {
    if p_o.is_null() {
        return;
    }
    // SAFETY: Reading AbiObject metadata prior to cleanup.
    let (id, class_name, ext_inst) = unsafe {
        let o = &*(p_o as *const AbiObject);
        (o.instance_id, o.class_name.clone(), o.extension_instance)
    };
    let (free_fn, userdata, removed_bindings) = access_registry(|reg| {
        reg.objects.remove(&id);
        let free_tuple = reg
            .classes
            .get(&class_name)
            .map(|c| {
                (
                    c.creation_info.free_instance_func,
                    c.creation_info.class_userdata,
                )
            })
            .unwrap_or((None, core::ptr::null_mut()));
        let key_prefix = p_o as usize;
        let keys: Vec<(usize, usize)> = reg
            .instance_bindings
            .keys()
            .filter(|(obj, _)| *obj == key_prefix)
            .copied()
            .collect();
        let bindings = keys
            .into_iter()
            .filter_map(|k| {
                reg.instance_bindings
                    .remove(&k)
                    .map(|b| (k.1 as *mut c_void, b))
            })
            .collect::<Vec<_>>();
        (free_tuple.0, free_tuple.1, bindings)
    });
    for (token, entry) in removed_bindings {
        if let Some(cb) = entry.free_callback {
            // SAFETY: Calling binding free callback before object destruction.
            unsafe { cb(token, p_o, entry.binding) };
        }
    }
    if let Some(f) = free_fn
        && !ext_inst.is_null()
    {
        // SAFETY: Invoking extension free_instance_func before freeing wrapper.
        unsafe { f(userdata, ext_inst) };
    }
    // SAFETY: `p_o` was allocated via Box::into_raw in construct_object/singleton init.
    unsafe { drop(Box::from_raw(p_o as *mut AbiObject)) };
}

/// # Safety
/// `p_name` must point to a valid `AbiStringName`.
pub unsafe extern "C" fn gdext_global_get_singleton(
    p_name: GDExtensionConstStringNamePtr,
) -> GDExtensionObjectPtr {
    if p_name.is_null() {
        return core::ptr::null_mut();
    }
    // SAFETY: p_name verified non-null.
    let name = unsafe { read_string_name(p_name) };
    access_registry(|reg| {
        reg.singletons
            .get(&name)
            .copied()
            .unwrap_or(core::ptr::null_mut())
    })
}

/// # Safety
/// `r_callable` (16-byte `AbiCallable`) and `p_callable_custom_info` must be valid.
pub unsafe extern "C" fn gdext_callable_custom_create2(
    r_callable: GDExtensionUninitializedTypePtr,
    p_callable_custom_info: *const GDExtensionCallableCustomInfo2,
) {
    if r_callable.is_null() || p_callable_custom_info.is_null() {
        return;
    }
    // SAFETY: Pointers checked non-null.
    let info = unsafe { *p_callable_custom_info };
    let callable = AbiCallable {
        object_id: info.object_id,
        userdata: info.callable_userdata,
    };
    // SAFETY: Writing 16-byte `AbiCallable` into `r_callable`.
    unsafe { core::ptr::write(r_callable as *mut AbiCallable, callable) };
}

/// # Safety
/// Alias for `callable_custom_create`.
pub unsafe extern "C" fn gdext_callable_custom_create(
    r_callable: GDExtensionUninitializedTypePtr,
    p_callable_custom_info: *const GDExtensionCallableCustomInfo2,
) {
    // SAFETY: Delegating to callable_custom_create2.
    unsafe { gdext_callable_custom_create2(r_callable, p_callable_custom_info) };
}

/// # Safety
/// Returns custom callable userdata stored inside 16-byte `AbiCallable`.
pub unsafe extern "C" fn gdext_callable_custom_get_userdata(
    p_callable: GDExtensionConstTypePtr,
    _p_token: *mut c_void,
) -> *mut c_void {
    if p_callable.is_null() {
        core::ptr::null_mut()
    } else {
        // SAFETY: `p_callable` is non-null and points to an initialized 16-byte `AbiCallable`.
        unsafe { (&*(p_callable as *const AbiCallable)).userdata }
    }
}

/// # Safety
/// `p_ref` points to a pointer slot storing `GDExtensionObjectPtr`.
pub unsafe extern "C" fn gdext_ref_get_object(
    p_ref: GDExtensionConstTypePtr,
) -> GDExtensionObjectPtr {
    if p_ref.is_null() {
        core::ptr::null_mut()
    } else {
        // SAFETY: p_ref points to readable GDExtensionObjectPtr slot.
        unsafe { *(p_ref as *const GDExtensionObjectPtr) }
    }
}

/// # Safety
/// `p_ref` points to writable `GDExtensionObjectPtr` slot.
pub unsafe extern "C" fn gdext_ref_set_object(
    p_ref: GDExtensionTypePtr,
    p_object: GDExtensionObjectPtr,
) {
    if !p_ref.is_null() {
        // SAFETY: p_ref points to writable GDExtensionObjectPtr slot.
        unsafe { *(p_ref as *mut GDExtensionObjectPtr) = p_object };
    }
}

/// # Safety
/// `r_path` points to uninitialized `AbiString`.
pub unsafe extern "C" fn gdext_get_library_path(
    p_library: GDExtensionClassLibraryPtr,
    r_path: GDExtensionUninitializedStringPtr,
) {
    if !r_path.is_null() {
        let path = access_registry(|reg| {
            reg.library_paths
                .get(&(p_library as usize))
                .cloned()
                .unwrap_or_default()
        });
        // SAFETY: Writing AbiString into r_path.
        unsafe { core::ptr::write(r_path as *mut AbiString, AbiString::new(path)) };
    }
}

// ---------------------------------------------------------------------------
// 10. Unified Proc Address Table (150+ Genuine Godot 4.4 + Server C-ABI Hooks)
// ---------------------------------------------------------------------------

macro_rules! define_proc_table {
    ($($name:literal => $func:path),* $(,)?) => {
        static SUPPORTED_PROC_NAMES: &[&str] = &[$($name),*];

        /// Returns all Godot 4.4 C-ABI procedure names resolvable by `gdext_get_proc_address`.
        #[must_use]
        pub fn supported_proc_names() -> &'static [&'static str] {
            SUPPORTED_PROC_NAMES
        }

        /// Resolves a Godot 4.4 GDExtension C-ABI function pointer by name.
        ///
        /// # Safety
        /// Caller must pass a valid null-terminated C string in `p_function_name` and cast
        /// any returned function pointer strictly to its corresponding `gdext_*` signature.
        pub unsafe extern "C" fn gdext_get_proc_address(
            p_function_name: *const c_char,
        ) -> GDExtensionInterfaceFunctionPtr {
            if p_function_name.is_null() {
                return None;
            }
            // SAFETY: p_function_name verified non-null null-terminated C string.
            let Ok(name) = unsafe { CStr::from_ptr(p_function_name) }.to_str() else {
                return None;
            };
            match name {
                $(
                    $name => {
                        let ptr = $func as *const ();
                        // SAFETY: Function pointer transmutes losslessly to type-erased C callback; caller recovers exact ABI type.
                        Some(unsafe { core::mem::transmute::<*const (), unsafe extern "C" fn()>(ptr) })
                    }
                )*
                _ => None,
            }
        }
    };
}

define_proc_table! {
    "get_godot_version" => gdext_get_godot_version,
    "get_godot_version2" => gdext_get_godot_version2,
    "mem_alloc" => gdext_mem_alloc,
    "mem_alloc2" => gdext_mem_alloc2,
    "mem_realloc" => gdext_mem_realloc,
    "mem_realloc2" => gdext_mem_realloc2,
    "mem_free" => gdext_mem_free,
    "mem_free2" => gdext_mem_free2,
    "print_error" => gdext_print_error,
    "print_error_with_message" => gdext_print_error_with_message,
    "print_warning" => gdext_print_warning,
    "print_warning_with_message" => gdext_print_warning_with_message,
    "print_script_error" => gdext_print_script_error,
    "print_script_error_with_message" => gdext_print_script_error_with_message,
    "get_native_struct_size" => gdext_get_native_struct_size,
    "variant_new_nil" => gdext_variant_new_nil,
    "variant_new_copy" => gdext_variant_new_copy,
    "variant_destroy" => gdext_variant_destroy,
    "variant_call" => gdext_variant_call,
    "variant_call_static" => gdext_variant_call_static,
    "variant_evaluate" => gdext_variant_evaluate,
    "variant_set" => gdext_variant_set,
    "variant_set_named" => gdext_variant_set_named,
    "variant_set_keyed" => gdext_variant_set_keyed,
    "variant_set_indexed" => gdext_variant_set_indexed,
    "variant_get" => gdext_variant_get,
    "variant_get_named" => gdext_variant_get_named,
    "variant_get_keyed" => gdext_variant_get_keyed,
    "variant_get_indexed" => gdext_variant_get_indexed,
    "variant_has_method" => gdext_variant_has_method,
    "variant_has_member" => gdext_variant_has_member,
    "variant_has_key" => gdext_variant_has_key,
    "variant_get_object_instance_id" => gdext_variant_get_object_instance_id,
    "variant_duplicate" => gdext_variant_duplicate,
    "variant_stringify" => gdext_variant_stringify,
    "variant_get_type" => gdext_variant_get_type,
    "variant_get_type_name" => gdext_variant_get_type_name,
    "variant_booleanize" => gdext_variant_booleanize,
    "variant_hash" => gdext_variant_hash,
    "variant_hash_compare" => gdext_variant_hash_compare,
    "variant_can_convert" => gdext_variant_can_convert,
    "variant_can_convert_strict" => gdext_variant_can_convert_strict,
    "variant_construct" => gdext_variant_construct,
    "get_variant_from_type_constructor" => gdext_get_variant_from_type_constructor,
    "get_variant_to_type_constructor" => gdext_get_variant_to_type_constructor,
    "variant_get_ptr_operator_evaluator" => gdext_variant_get_ptr_operator_evaluator,
    "variant_get_ptr_builtin_method" => gdext_variant_get_ptr_builtin_method,
    "variant_get_ptr_constructor" => gdext_variant_get_ptr_constructor,
    "variant_get_ptr_destructor" => gdext_variant_get_ptr_destructor,
    "variant_get_ptr_utility_function" => gdext_variant_get_ptr_utility_function,
    "string_new_with_latin1_chars" => gdext_string_new_with_latin1_chars,
    "string_new_with_utf8_chars" => gdext_string_new_with_utf8_chars,
    "string_new_with_utf8_chars_and_len" => gdext_string_new_with_utf8_chars_and_len,
    "string_new_with_utf8_chars_and_len2" => gdext_string_new_with_utf8_chars_and_len2,
    "string_to_latin1_chars" => gdext_string_to_latin1_chars,
    "string_to_utf8_chars" => gdext_string_to_utf8_chars,
    "string_destroy" => gdext_string_destroy,
    "string_name_new_with_latin1_chars" => gdext_string_name_new_with_latin1_chars,
    "string_name_new_with_utf8_chars" => gdext_string_name_new_with_utf8_chars,
    "string_name_new_with_utf8_chars_and_len" => gdext_string_name_new_with_utf8_chars_and_len,
    "string_name_destroy" => gdext_string_name_destroy,
    "node_path_new_with_utf8_chars" => gdext_node_path_new_with_utf8_chars,
    "node_path_destroy" => gdext_node_path_destroy,
    "array_new" => gdext_array_new,
    "array_destroy" => gdext_array_destroy,
    "array_size" => gdext_array_size,
    "array_operator_index" => gdext_array_operator_index,
    "array_operator_index_const" => gdext_array_operator_index_const,
    "array_set_typed" => gdext_array_set_typed,
    "dictionary_new" => gdext_dictionary_new,
    "dictionary_destroy" => gdext_dictionary_destroy,
    "dictionary_size" => gdext_dictionary_size,
    "packed_byte_array_new" => gdext_packed_byte_array_new,
    "packed_byte_array_destroy" => gdext_packed_byte_array_destroy,
    "packed_byte_array_size" => gdext_packed_byte_array_size,
    "packed_byte_array_operator_index" => gdext_packed_byte_array_operator_index,
    "packed_byte_array_operator_index_const" => gdext_packed_byte_array_operator_index_const,
    "packed_string_array_new" => gdext_packed_string_array_new,
    "packed_string_array_destroy" => gdext_packed_string_array_destroy,
    "packed_string_array_size" => gdext_packed_string_array_size,
    "global_get_singleton" => gdext_global_get_singleton,
    "classdb_register_extension_class" => gdext_classdb_register_extension_class,
    "classdb_register_extension_class2" => gdext_classdb_register_extension_class2,
    "classdb_register_extension_class3" => gdext_classdb_register_extension_class3,
    "classdb_register_extension_class4" => gdext_classdb_register_extension_class4,
    "classdb_register_extension_class_method" => gdext_classdb_register_extension_class_method,
    "classdb_register_extension_class_virtual_method" => gdext_classdb_register_extension_class_virtual_method,
    "classdb_register_extension_class_property" => gdext_classdb_register_extension_class_property,
    "classdb_register_extension_class_property_indexed" => gdext_classdb_register_extension_class_property_indexed,
    "classdb_register_extension_class_property_group" => gdext_classdb_register_extension_class_property_group,
    "classdb_register_extension_class_property_subgroup" => gdext_classdb_register_extension_class_property_subgroup,
    "classdb_register_extension_class_signal" => gdext_classdb_register_extension_class_signal,
    "classdb_register_extension_class_integer_constant" => gdext_classdb_register_extension_class_integer_constant,
    "classdb_unregister_extension_class" => gdext_classdb_unregister_extension_class,
    "classdb_construct_object" => gdext_classdb_construct_object,
    "classdb_construct_object2" => gdext_classdb_construct_object2,
    "classdb_get_class_tag" => gdext_classdb_get_class_tag,
    "classdb_get_method_bind" => gdext_classdb_get_method_bind,
    "object_set_instance" => gdext_object_set_instance,
    "object_set_instance_binding" => gdext_object_set_instance_binding,
    "object_get_instance_binding" => gdext_object_get_instance_binding,
    "object_free_instance_binding" => gdext_object_free_instance_binding,
    "object_get_class_name" => gdext_object_get_class_name,
    "object_cast_to" => gdext_object_cast_to,
    "object_get_instance_id" => gdext_object_get_instance_id,
    "object_get_instance_from_id" => gdext_object_get_instance_from_id,
    "object_has_script_method" => gdext_object_has_script_method,
    "object_call_script_method" => gdext_object_call_script_method,
    "object_method_bind_call" => gdext_object_method_bind_call,
    "object_method_bind_ptrcall" => gdext_object_method_bind_ptrcall,
    "object_destroy" => gdext_object_destroy,
    "callable_custom_create" => gdext_callable_custom_create,
    "callable_custom_create2" => gdext_callable_custom_create2,
    "callable_custom_get_userdata" => gdext_callable_custom_get_userdata,
    "ref_get_object" => gdext_ref_get_object,
    "ref_set_object" => gdext_ref_set_object,
    "get_library_path" => gdext_get_library_path,
    // Server Singletons C-ABI Hooks (RenderingServer / PhysicsServer3D / NavigationServer3D)
    "rendering_server_viewport_create" => gdext_rendering_server_viewport_create,
    "rendering_server_viewport_set_size" => gdext_rendering_server_viewport_set_size,
    "rendering_server_viewport_set_clear_color" => gdext_rendering_server_viewport_set_clear_color,
    "rendering_server_camera_create" => gdext_rendering_server_camera_create,
    "rendering_server_viewport_attach_camera" => gdext_rendering_server_viewport_attach_camera,
    "rendering_server_mesh_create" => gdext_rendering_server_mesh_create,
    "rendering_server_material_create" => gdext_rendering_server_material_create,
    "rendering_server_directional_light_create" => gdext_rendering_server_directional_light_create,
    "rendering_server_instance_create" => gdext_rendering_server_instance_create,
    "rendering_server_instance_set_base" => gdext_rendering_server_instance_set_base,
    "rendering_server_instance_set_transform" => gdext_rendering_server_instance_set_transform,
    "rendering_server_free_rid" => gdext_rendering_server_free_rid,
    "physics_server_3d_space_create" => gdext_physics_server_3d_space_create,
    "physics_server_3d_space_set_active" => gdext_physics_server_3d_space_set_active,
    "physics_server_3d_space_step" => gdext_physics_server_3d_space_step,
    "physics_server_3d_box_shape_create" => gdext_physics_server_3d_box_shape_create,
    "physics_server_3d_sphere_shape_create" => gdext_physics_server_3d_sphere_shape_create,
    "physics_server_3d_body_create" => gdext_physics_server_3d_body_create,
    "physics_server_3d_body_set_space" => gdext_physics_server_3d_body_set_space,
    "physics_server_3d_body_set_mode" => gdext_physics_server_3d_body_set_mode,
    "physics_server_3d_body_add_shape" => gdext_physics_server_3d_body_add_shape,
    "physics_server_3d_body_set_position" => gdext_physics_server_3d_body_set_position,
    "physics_server_3d_body_get_position" => gdext_physics_server_3d_body_get_position,
    "physics_server_3d_body_apply_central_impulse" => gdext_physics_server_3d_body_apply_central_impulse,
    "physics_server_3d_space_intersect_ray" => gdext_physics_server_3d_space_intersect_ray,
    "physics_server_3d_free_rid" => gdext_physics_server_3d_free_rid,
    "navigation_server_3d_map_create" => gdext_navigation_server_3d_map_create,
    "navigation_server_3d_map_set_active" => gdext_navigation_server_3d_map_set_active,
    "navigation_server_3d_region_create" => gdext_navigation_server_3d_region_create,
    "navigation_server_3d_region_set_map" => gdext_navigation_server_3d_region_set_map,
    "navigation_server_3d_region_add_polygon" => gdext_navigation_server_3d_region_add_polygon,
    "navigation_server_3d_map_get_closest_point" => gdext_navigation_server_3d_map_get_closest_point,
    "navigation_server_3d_map_get_path" => gdext_navigation_server_3d_map_get_path,
    "navigation_server_3d_agent_create" => gdext_navigation_server_3d_agent_create,
    "navigation_server_3d_agent_set_map" => gdext_navigation_server_3d_agent_set_map,
    "navigation_server_3d_agent_set_position" => gdext_navigation_server_3d_agent_set_position,
    "navigation_server_3d_agent_get_position" => gdext_navigation_server_3d_agent_get_position,
    "navigation_server_3d_agent_set_velocity" => gdext_navigation_server_3d_agent_set_velocity,
    "navigation_server_3d_map_step" => gdext_navigation_server_3d_map_step,
    "navigation_server_3d_free_rid" => gdext_navigation_server_3d_free_rid,
}
