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

/// Backing data for an allocated C-ABI `Variant`.
#[repr(C)]
#[derive(Debug, Clone, PartialEq)]
pub struct AbiVariant {
    pub val: IrValue,
    pub ext: VariantExt,
}

impl AbiVariant {
    pub fn new(val: IrValue) -> Self {
        Self {
            val,
            ext: VariantExt::None,
        }
    }

    pub fn from_ext(ext: VariantExt) -> Self {
        let val = match &ext {
            VariantExt::StringName(s) => IrValue::String(s.clone()),
            VariantExt::Rid(r) => IrValue::I64(*r as i64),
            VariantExt::Object(id) => IrValue::I64(*id as i64),
            VariantExt::Transform3D(m) => IrValue::Vec3([m[9], m[10], m[11]]),
            _ => IrValue::Nil,
        };
        Self { val, ext }
    }

    pub fn effective_type(&self) -> GDExtensionVariantType {
        match &self.ext {
            VariantExt::None => match &self.val {
                IrValue::Nil => GDExtensionVariantType::Nil,
                IrValue::Bool(_) => GDExtensionVariantType::Bool,
                IrValue::I64(_) => GDExtensionVariantType::Int,
                IrValue::F64(_) => GDExtensionVariantType::Float,
                IrValue::String(_) => GDExtensionVariantType::String,
                IrValue::Vec2(_) => GDExtensionVariantType::Vector2,
                IrValue::Vec3(_) => GDExtensionVariantType::Vector3,
                IrValue::Quat(_) => GDExtensionVariantType::Quaternion,
                IrValue::Color(_) => GDExtensionVariantType::Color,
                IrValue::NodePath(_) => GDExtensionVariantType::NodePath,
                IrValue::ResourcePath(_) => GDExtensionVariantType::String,
                IrValue::Array(_) => GDExtensionVariantType::Array,
                IrValue::Map(_) => GDExtensionVariantType::Dictionary,
            },
            VariantExt::StringName(_) => GDExtensionVariantType::StringName,
            VariantExt::Vector2i(_) => GDExtensionVariantType::Vector2i,
            VariantExt::Vector3i(_) => GDExtensionVariantType::Vector3i,
            VariantExt::Vector4(_) => GDExtensionVariantType::Vector4,
            VariantExt::Vector4i(_) => GDExtensionVariantType::Vector4i,
            VariantExt::Rect2(_) => GDExtensionVariantType::Rect2,
            VariantExt::Rect2i(_) => GDExtensionVariantType::Rect2i,
            VariantExt::Plane(_) => GDExtensionVariantType::Plane,
            VariantExt::Aabb(_) => GDExtensionVariantType::Aabb,
            VariantExt::Transform2D(_) => GDExtensionVariantType::Transform2D,
            VariantExt::Basis(_) => GDExtensionVariantType::Basis,
            VariantExt::Transform3D(_) => GDExtensionVariantType::Transform3D,
            VariantExt::Projection(_) => GDExtensionVariantType::Projection,
            VariantExt::Rid(_) => GDExtensionVariantType::Rid,
            VariantExt::Object(_) => GDExtensionVariantType::Object,
            VariantExt::Callable { .. } => GDExtensionVariantType::Callable,
            VariantExt::Signal { .. } => GDExtensionVariantType::Signal,
            VariantExt::PackedByteArray(_) => GDExtensionVariantType::PackedByteArray,
            VariantExt::PackedInt32Array(_) => GDExtensionVariantType::PackedInt32Array,
            VariantExt::PackedInt64Array(_) => GDExtensionVariantType::PackedInt64Array,
            VariantExt::PackedFloat32Array(_) => GDExtensionVariantType::PackedFloat32Array,
            VariantExt::PackedFloat64Array(_) => GDExtensionVariantType::PackedFloat64Array,
            VariantExt::PackedStringArray(_) => GDExtensionVariantType::PackedStringArray,
            VariantExt::PackedVector2Array(_) => GDExtensionVariantType::PackedVector2Array,
            VariantExt::PackedVector3Array(_) => GDExtensionVariantType::PackedVector3Array,
            VariantExt::PackedColorArray(_) => GDExtensionVariantType::PackedColorArray,
            VariantExt::PackedVector4Array(_) => GDExtensionVariantType::PackedVector4Array,
        }
    }
}

/// Backing data for an allocated C-ABI `String`.
#[repr(C)]
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AbiString {
    pub text: String,
}

impl AbiString {
    pub fn new(text: impl Into<String>) -> Self {
        Self { text: text.into() }
    }
}

/// Backing data for an allocated C-ABI `StringName`.
#[repr(C)]
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AbiStringName {
    pub name: String,
}

impl AbiStringName {
    pub fn new(name: impl Into<String>) -> Self {
        Self { name: name.into() }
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

/// # Safety
/// Caller must ensure pointer returned is freed with `gdext_mem_free`.
pub unsafe extern "C" fn gdext_mem_alloc(p_bytes: usize) -> *mut c_void {
    if p_bytes == 0 {
        return core::ptr::null_mut();
    }
    let align = 16;
    let header_size = std::mem::size_of::<AllocHeader>();
    let total_bytes = header_size + p_bytes;
    let Ok(layout) = std::alloc::Layout::from_size_align(total_bytes, align) else {
        return core::ptr::null_mut();
    };
    // SAFETY: Layout was validated to have valid size and power-of-two alignment.
    let raw = unsafe { std::alloc::alloc(layout) };
    if raw.is_null() {
        return core::ptr::null_mut();
    }
    // SAFETY: raw is non-null and aligned to 16 bytes, valid for AllocHeader.
    unsafe {
        let header = raw as *mut AllocHeader;
        (*header).size = p_bytes;
        (*header).align = align;
        raw.add(header_size) as *mut c_void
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
    let header_size = std::mem::size_of::<AllocHeader>();
    // SAFETY: p_ptr is non-null and preceded by AllocHeader written in gdext_mem_alloc.
    unsafe {
        let raw = (p_ptr as *mut u8).sub(header_size);
        let header = raw as *mut AllocHeader;
        let size = (*header).size;
        let align = (*header).align;
        let total_bytes = header_size + size;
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
    let header_size = std::mem::size_of::<AllocHeader>();
    // SAFETY: Reading header written during initial allocation.
    let old_size = unsafe {
        let raw = (p_ptr as *mut u8).sub(header_size);
        let header = raw as *mut AllocHeader;
        (*header).size
    };
    // SAFETY: Allocating new memory buffer for resized allocation.
    let new_ptr = unsafe { gdext_mem_alloc(p_bytes) };
    if new_ptr.is_null() {
        return core::ptr::null_mut();
    }
    let copy_len = old_size.min(p_bytes);
    // SAFETY: Both p_ptr and new_ptr are valid for at least copy_len bytes.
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
    // SAFETY: p_name verified non-null AbiStringName.
    let name = unsafe { (&*(p_name as *const AbiStringName)).name.as_str() };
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
    if !r_dest.is_null() && !p_src.is_null() {
        // SAFETY: Both pointers are non-null and point to valid AbiVariant storage.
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
        // SAFETY: p_self points to valid initialized AbiVariant to drop in place.
        unsafe {
            core::ptr::drop_in_place(p_self as *mut AbiVariant);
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
            // SAFETY: p_self points to valid initialized AbiVariant.
            let var = unsafe { &*(p_self as *const AbiVariant) };
            match &var.ext {
                VariantExt::None => format!("{:?}", var.val),
                other => format!("{other:?}"),
            }
        };
        // SAFETY: r_dest points to uninitialized or initialized AbiString.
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
        // SAFETY: Pointers verified non-null.
        let (target, method_name, args) = unsafe {
            let t = &mut *(p_self as *mut AbiVariant);
            let m = (&*(p_method as *const AbiStringName)).name.clone();
            let a = collect_variant_args(p_args, p_argument_count);
            (t, m, a)
        };
        match dispatch_variant_builtin_method(target, &method_name, &args) {
            Ok(out) => ret_var = out,
            Err(call_err) => err = call_err,
        }
    }

    if !r_return.is_null() {
        // SAFETY: r_return verified non-null.
        unsafe {
            core::ptr::write(r_return as *mut AbiVariant, ret_var);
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
    // SAFETY: Reading initialized AbiVariant.
    let var = unsafe { &*(p_self as *const AbiVariant) };
    match &var.ext {
        VariantExt::None => match &var.val {
            IrValue::Nil => 0,
            IrValue::Bool(b) => u8::from(*b),
            IrValue::I64(i) => u8::from(*i != 0),
            IrValue::F64(f) => u8::from(*f != 0.0),
            IrValue::String(s) => u8::from(!s.is_empty()),
            IrValue::Array(a) => u8::from(!a.is_empty()),
            IrValue::Map(m) => u8::from(!m.is_empty()),
            _ => 1,
        },
        VariantExt::StringName(s) => u8::from(!s.is_empty()),
        VariantExt::Rid(r) => u8::from(*r != 0),
        VariantExt::Object(id) => u8::from(*id != 0),
        VariantExt::PackedByteArray(v) => u8::from(!v.is_empty()),
        VariantExt::PackedInt32Array(v) => u8::from(!v.is_empty()),
        VariantExt::PackedInt64Array(v) => u8::from(!v.is_empty()),
        VariantExt::PackedFloat32Array(v) => u8::from(!v.is_empty()),
        VariantExt::PackedFloat64Array(v) => u8::from(!v.is_empty()),
        VariantExt::PackedStringArray(v) => u8::from(!v.is_empty()),
        VariantExt::PackedVector2Array(v) => u8::from(!v.is_empty()),
        VariantExt::PackedVector3Array(v) => u8::from(!v.is_empty()),
        VariantExt::PackedColorArray(v) => u8::from(!v.is_empty()),
        VariantExt::PackedVector4Array(v) => u8::from(!v.is_empty()),
        _ => 1,
    }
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
    // SAFETY: Reading initialized AbiVariant.
    let var = unsafe { &*(p_self as *const AbiVariant) };
    let mut out = 0xcbf2_9ce4_8422_2325_u64;
    out = fnv1a_step(out, &(var.effective_type() as u32).to_le_bytes());
    match &var.ext {
        VariantExt::None => match &var.val {
            IrValue::Nil => {}
            IrValue::Bool(b) => out = fnv1a_step(out, &[u8::from(*b)]),
            IrValue::I64(i) => out = fnv1a_step(out, &i.to_le_bytes()),
            IrValue::F64(f) => out = fnv1a_step(out, &f.to_bits().to_le_bytes()),
            IrValue::String(s) | IrValue::NodePath(s) | IrValue::ResourcePath(s) => {
                out = fnv1a_step(out, s.as_bytes());
            }
            IrValue::Vec2(v) => {
                for c in v {
                    out = fnv1a_step(out, &c.to_bits().to_le_bytes());
                }
            }
            IrValue::Vec3(v) => {
                for c in v {
                    out = fnv1a_step(out, &c.to_bits().to_le_bytes());
                }
            }
            IrValue::Quat(v) | IrValue::Color(v) => {
                for c in v {
                    out = fnv1a_step(out, &c.to_bits().to_le_bytes());
                }
            }
            IrValue::Array(arr) => out = fnv1a_step(out, &(arr.len() as u64).to_le_bytes()),
            IrValue::Map(map) => out = fnv1a_step(out, &(map.len() as u64).to_le_bytes()),
        },
        VariantExt::StringName(s) => out = fnv1a_step(out, s.as_bytes()),
        VariantExt::Rid(r) | VariantExt::Object(r) => out = fnv1a_step(out, &r.to_le_bytes()),
        VariantExt::PackedByteArray(v) => out = fnv1a_step(out, v),
        other => {
            let dbg = format!("{other:?}");
            out = fnv1a_step(out, dbg.as_bytes());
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
    if p_args.is_null() || p_argument_count <= 0 {
        return Vec::new();
    }
    // SAFETY: Caller passes p_args pointing to p_argument_count ConstVariantPtr entries.
    let slice = unsafe { core::slice::from_raw_parts(p_args, p_argument_count as usize) };
    slice
        .iter()
        .map(|&ptr| {
            if ptr.is_null() {
                AbiVariant::new(IrValue::Nil)
            } else {
                // SAFETY: Non-null entry points to initialized AbiVariant.
                unsafe { (&*(ptr as *const AbiVariant)).clone() }
            }
        })
        .collect()
}

fn variant_as_f64(v: &AbiVariant) -> Option<f64> {
    match (&v.ext, &v.val) {
        (VariantExt::None, IrValue::F64(f)) => Some(*f),
        (VariantExt::None, IrValue::I64(i)) => Some(*i as f64),
        (VariantExt::None, IrValue::Bool(b)) => Some(if *b { 1.0 } else { 0.0 }),
        _ => None,
    }
}

fn variant_as_i64(v: &AbiVariant) -> Option<i64> {
    match (&v.ext, &v.val) {
        (VariantExt::None, IrValue::I64(i)) => Some(*i),
        (VariantExt::None, IrValue::Bool(b)) => Some(i64::from(*b)),
        _ => None,
    }
}

fn variant_truthy(v: &AbiVariant) -> bool {
    match (&v.ext, &v.val) {
        (VariantExt::None, IrValue::Nil) => false,
        (VariantExt::None, IrValue::Bool(b)) => *b,
        (VariantExt::None, IrValue::I64(i)) => *i != 0,
        (VariantExt::None, IrValue::F64(f)) => *f != 0.0,
        (VariantExt::None, IrValue::String(s)) => !s.is_empty(),
        (VariantExt::None, IrValue::Array(a)) => !a.is_empty(),
        (VariantExt::None, IrValue::Map(m)) => !m.is_empty(),
        (VariantExt::Object(id) | VariantExt::Rid(id), _) => *id != 0,
        _ => true,
    }
}

fn abi_to_ir(v: &AbiVariant) -> IrValue {
    match &v.ext {
        VariantExt::None => v.val.clone(),
        VariantExt::StringName(s) => IrValue::String(s.clone()),
        VariantExt::Rid(r) | VariantExt::Object(r) => IrValue::I64(*r as i64),
        VariantExt::Vector4(q) | VariantExt::Rect2(q) | VariantExt::Plane(q) => IrValue::Color(*q),
        _ => v.val.clone(),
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
            return match (&a.ext, &a.val) {
                (VariantExt::None, IrValue::I64(i)) => {
                    Some(AbiVariant::new(IrValue::I64(i.wrapping_neg())))
                }
                (VariantExt::None, IrValue::F64(f)) => Some(AbiVariant::new(IrValue::F64(-*f))),
                (VariantExt::None, IrValue::Vec2(v)) => {
                    Some(AbiVariant::new(IrValue::Vec2([-v[0], -v[1]])))
                }
                (VariantExt::None, IrValue::Vec3(v)) => {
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
            } else if let (IrValue::String(sa), IrValue::String(sb)) = (&a.val, &b.val) {
                cmp_partial(op, sa, sb)?
            } else {
                return None;
            };
            Some(AbiVariant::new(IrValue::Bool(res)))
        }
        Op::Add | Op::Subtract | Op::Multiply | Op::Divide => match (&a.val, &b.val) {
            (IrValue::I64(x), IrValue::I64(y)) => match op {
                Op::Add => Some(AbiVariant::new(IrValue::I64(x.wrapping_add(*y)))),
                Op::Subtract => Some(AbiVariant::new(IrValue::I64(x.wrapping_sub(*y)))),
                Op::Multiply => Some(AbiVariant::new(IrValue::I64(x.wrapping_mul(*y)))),
                Op::Divide if *y != 0 => Some(AbiVariant::new(IrValue::I64(x / y))),
                _ => None,
            },
            (IrValue::F64(_), _) | (_, IrValue::F64(_)) => {
                let (fa, fb) = (variant_as_f64(a)?, variant_as_f64(b)?);
                match op {
                    Op::Add => Some(AbiVariant::new(IrValue::F64(fa + fb))),
                    Op::Subtract => Some(AbiVariant::new(IrValue::F64(fa - fb))),
                    Op::Multiply => Some(AbiVariant::new(IrValue::F64(fa * fb))),
                    Op::Divide if fb != 0.0 => Some(AbiVariant::new(IrValue::F64(fa / fb))),
                    _ => None,
                }
            }
            (IrValue::String(x), IrValue::String(y)) if op == Op::Add => {
                Some(AbiVariant::new(IrValue::String(format!("{x}{y}"))))
            }
            (IrValue::Vec2(x), IrValue::Vec2(y)) => {
                Some(AbiVariant::new(IrValue::Vec2(match op {
                    Op::Add => [x[0] + y[0], x[1] + y[1]],
                    Op::Subtract => [x[0] - y[0], x[1] - y[1]],
                    Op::Multiply => [x[0] * y[0], x[1] * y[1]],
                    Op::Divide if y[0] != 0.0 && y[1] != 0.0 => [x[0] / y[0], x[1] / y[1]],
                    _ => return None,
                })))
            }
            (IrValue::Vec3(x), IrValue::Vec3(y)) => {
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
            (IrValue::Color(x), IrValue::Color(y)) if op == Op::Add => {
                Some(AbiVariant::new(IrValue::Color([
                    x[0] + y[0],
                    x[1] + y[1],
                    x[2] + y[2],
                    x[3] + y[3],
                ])))
            }
            _ => None,
        },
        Op::Power => Some(AbiVariant::new(IrValue::F64(
            variant_as_f64(a)?.powf(variant_as_f64(b)?),
        ))),
        Op::Module | Op::ShiftLeft | Op::ShiftRight | Op::BitAnd | Op::BitOr | Op::BitXor => {
            let (ia, ib) = (variant_as_i64(a)?, variant_as_i64(b)?);
            Some(AbiVariant::new(IrValue::I64(match op {
                Op::Module if ib != 0 => ia % ib,
                Op::ShiftLeft => ia.wrapping_shl(ib as u32),
                Op::ShiftRight => ia.wrapping_shr(ib as u32),
                Op::BitAnd => ia & ib,
                Op::BitOr => ia | ib,
                Op::BitXor => ia ^ ib,
                _ => return None,
            })))
        }
        Op::In => {
            let found = match &b.val {
                IrValue::Array(arr) => arr.contains(&abi_to_ir(a)),
                IrValue::Map(map) => {
                    matches!(&a.val, IrValue::String(k) if map.contains_key(k.as_str()))
                }
                IrValue::String(h) => {
                    matches!(&a.val, IrValue::String(n) if h.contains(n.as_str()))
                }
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
    let str_arg = |i: usize| {
        args.get(i).and_then(|v| match &v.val {
            IrValue::String(s) => Some(s.as_str()),
            _ => None,
        })
    };

    match (&mut target.ext, &mut target.val) {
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
        (VariantExt::None, IrValue::Vec2(v)) => Ok(AbiVariant::new(match method {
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
                let Some(IrValue::Vec2(o)) = args.first().map(|a| &a.val) else {
                    return Err(few());
                };
                IrValue::F64(f64::from(v[0] * o[0] + v[1] * o[1]))
            }
            _ => return Err(invalid()),
        })),
        (VariantExt::None, IrValue::Vec3(v)) => Ok(AbiVariant::new(match method {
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
                let Some(IrValue::Vec3(o)) = args.first().map(|a| &a.val) else {
                    return Err(few());
                };
                IrValue::F64(f64::from(v[0] * o[0] + v[1] * o[1] + v[2] * o[2]))
            }
            "cross" => {
                let Some(IrValue::Vec3(o)) = args.first().map(|a| &a.val) else {
                    return Err(few());
                };
                IrValue::Vec3([
                    v[1] * o[2] - v[2] * o[1],
                    v[2] * o[0] - v[0] * o[2],
                    v[0] * o[1] - v[1] * o[0],
                ])
            }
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
            variant_as_i64(src).unwrap_or_else(|| match src.val {
                IrValue::F64(f) => f as i64,
                _ => 0,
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
        |v| AbiString::new(match (&v.ext, &v.val) {
            (_, IrValue::String(s) | IrValue::NodePath(s) | IrValue::ResourcePath(s)) => s.clone(),
            (VariantExt::StringName(s), _) => s.clone(),
            _ => format!("{:?}", v.val),
        }),
        |s| AbiVariant::new(IrValue::String(s.text.clone()))
    ),
    (
        gdext_string_name_from_variant,
        gdext_variant_from_string_name,
        AbiStringName,
        AbiStringName::new(String::new()),
        |v| AbiStringName::new(match (&v.ext, &v.val) {
            (VariantExt::StringName(s), _) | (_, IrValue::String(s)) => s.clone(),
            _ => String::new(),
        }),
        |s| AbiVariant::from_ext(VariantExt::StringName(s.name.clone()))
    ),
    (
        gdext_vector2_from_variant,
        gdext_variant_from_vector2,
        [f32; 2],
        [0.0; 2],
        |v| match v.val { IrValue::Vec2(x) => x, _ => [0.0; 2] },
        |x| AbiVariant::new(IrValue::Vec2(*x))
    ),
    (
        gdext_vector3_from_variant,
        gdext_variant_from_vector3,
        [f32; 3],
        [0.0; 3],
        |v| match v.val { IrValue::Vec3(x) => x, _ => [0.0; 3] },
        |x| AbiVariant::new(IrValue::Vec3(*x))
    ),
    (
        gdext_color_from_variant,
        gdext_variant_from_color,
        [f32; 4],
        [0.0; 4],
        |v| match v.val { IrValue::Color(x) => x, _ => [0.0; 4] },
        |x| AbiVariant::new(IrValue::Color(*x))
    ),
    (
        gdext_quaternion_from_variant,
        gdext_variant_from_quaternion,
        [f32; 4],
        [0.0, 0.0, 0.0, 1.0],
        |v| match v.val { IrValue::Quat(x) => x, _ => [0.0, 0.0, 0.0, 1.0] },
        |x| AbiVariant::new(IrValue::Quat(*x))
    ),
    (
        gdext_transform3d_from_variant,
        gdext_variant_from_transform3d,
        [f32; 12],
        [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0],
        |v| match v.ext { VariantExt::Transform3D(t) => t, _ => [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0] },
        |t| AbiVariant::from_ext(VariantExt::Transform3D(*t))
    ),
    (
        gdext_rid_from_variant,
        gdext_variant_from_rid,
        u64,
        0u64,
        |v| match v.ext { VariantExt::Rid(r) => r, _ => 0 },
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
            // SAFETY: p_variant verified non-null AbiVariant.
            match unsafe { &(&*(p_variant as *const AbiVariant)).ext } {
                VariantExt::Object(id) => access_registry(|reg| {
                    reg.objects
                        .get(id)
                        .copied()
                        .unwrap_or(core::ptr::null_mut())
                }),
                _ => core::ptr::null_mut(),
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
    match &v.val {
        IrValue::String(s) => s.clone(),
        other => format!("{other:?}"),
    }
}

fn variant_named_scalar_mut<'a>(val: &'a mut IrValue, field: &str) -> Option<&'a mut f32> {
    match val {
        IrValue::Vec2(v) => match field {
            "x" => Some(&mut v[0]),
            "y" => Some(&mut v[1]),
            _ => None,
        },
        IrValue::Vec3(v) => match field {
            "x" => Some(&mut v[0]),
            "y" => Some(&mut v[1]),
            "z" => Some(&mut v[2]),
            _ => None,
        },
        IrValue::Color(c) => match field {
            "r" => Some(&mut c[0]),
            "g" => Some(&mut c[1]),
            "b" => Some(&mut c[2]),
            "a" => Some(&mut c[3]),
            _ => None,
        },
        _ => None,
    }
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
        // SAFETY: Pointers checked non-null.
        let (target, key, val) = unsafe {
            (
                &mut *(p_self as *mut AbiVariant),
                &*(p_key as *const AbiVariant),
                &*(p_value as *const AbiVariant),
            )
        };
        if let IrValue::Map(map) = &mut target.val {
            map.insert(key_as_string(key), abi_to_ir(val));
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
        // SAFETY: Pointers checked non-null.
        let (target, key) = unsafe {
            (
                &*(p_self as *const AbiVariant),
                &*(p_key as *const AbiVariant),
            )
        };
        if let IrValue::Map(map) = &target.val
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
        // SAFETY: Pointers checked non-null.
        let (target, val) = unsafe {
            (
                &mut *(p_self as *mut AbiVariant),
                &*(p_value as *const AbiVariant),
            )
        };
        if let IrValue::Array(arr) = &mut target.val {
            let idx = if p_index < 0 {
                (arr.len() as isize + p_index as isize) as usize
            } else {
                p_index as usize
            };
            if idx < arr.len() {
                arr[idx] = abi_to_ir(val);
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
        // SAFETY: p_self checked non-null.
        let target = unsafe { &*(p_self as *const AbiVariant) };
        if let IrValue::Array(arr) = &target.val {
            let idx = if p_index < 0 {
                (arr.len() as isize + p_index as isize) as usize
            } else {
                p_index as usize
            };
            if let Some(found) = arr.get(idx) {
                out = AbiVariant::new(found.clone());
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
    if !p_key.is_null() {
        // SAFETY: `p_key` was checked non-null; caller guarantees it is properly aligned
        // and points to an initialized `AbiVariant` valid for the duration of this call.
        let key = unsafe { &*(p_key as *const AbiVariant) };
        if let IrValue::I64(idx) = &key.val {
            let mut oob = 0u8;
            // SAFETY: Forwarding integer index and caller-provided pointers to `variant_set_indexed`;
            // `oob` is a valid local stack byte.
            unsafe { gdext_variant_set_indexed(p_self, *idx, p_value, r_valid, &mut oob) };
            return;
        }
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
    if !p_key.is_null() {
        // SAFETY: `p_key` was checked non-null; caller guarantees it is properly aligned
        // and points to an initialized `AbiVariant` valid for the duration of this call.
        let key = unsafe { &*(p_key as *const AbiVariant) };
        if let IrValue::I64(idx) = &key.val {
            let mut oob = 0u8;
            // SAFETY: Forwarding integer index and caller-provided pointers to `variant_get_indexed`;
            // `oob` is a valid local stack byte.
            unsafe { gdext_variant_get_indexed(p_self, *idx, r_ret, r_valid, &mut oob) };
            return;
        }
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
        // SAFETY: Pointers verified non-null.
        let (target, field, val) = unsafe {
            (
                &mut *(p_self as *mut AbiVariant),
                (&*(p_key as *const AbiStringName)).name.as_str(),
                &*(p_value as *const AbiVariant),
            )
        };
        if let Some(slot) = variant_named_scalar_mut(&mut target.val, field) {
            *slot = variant_as_f64(val).unwrap_or(0.0) as f32;
            valid = 1;
        } else if let IrValue::Map(m) = &mut target.val {
            m.insert(field.to_owned(), abi_to_ir(val));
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
        // SAFETY: Pointers checked non-null.
        let (target, field) = unsafe {
            (
                &mut *(p_self as *mut AbiVariant),
                (&*(p_key as *const AbiStringName)).name.as_str(),
            )
        };
        if let Some(slot) = variant_named_scalar_mut(&mut target.val, field) {
            out = AbiVariant::new(IrValue::F64(f64::from(*slot)));
            valid = 1;
        } else if let IrValue::Map(m) = &target.val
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
    // SAFETY: p_member checked non-null.
    let name = unsafe { (&*(p_member as *const AbiStringName)).name.as_str() };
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
    // SAFETY: Pointers checked non-null.
    let (var, method) = unsafe {
        (
            &*(p_self as *const AbiVariant),
            (&*(p_method as *const AbiStringName)).name.as_str(),
        )
    };
    let mut clone = var.clone();
    u8::from(
        dispatch_variant_builtin_method(&mut clone, method, &[]).is_ok()
            || matches!(
                (&var.val, method),
                (IrValue::String(_), "contains" | "begins_with" | "ends_with")
                    | (IrValue::Vec2(_), "dot")
                    | (IrValue::Vec3(_), "dot" | "cross")
                    | (IrValue::Array(_), "push_back" | "append" | "has")
                    | (IrValue::Map(_), "has")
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
    match &target.val {
        IrValue::Map(m) => u8::from(m.contains_key(&key_as_string(key))),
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
        // SAFETY: p_self verified non-null AbiVariant.
        match unsafe { &(&*(p_self as *const AbiVariant)).ext } {
            VariantExt::Object(id) => *id,
            _ => 0,
        }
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

#[repr(C)]
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct AbiNodePath {
    pub path: String,
}

#[repr(C)]
#[derive(Debug, Clone, PartialEq, Default)]
pub struct AbiArray {
    pub items: Vec<AbiVariant>,
}

#[repr(C)]
#[derive(Debug, Clone, PartialEq, Default)]
pub struct AbiDictionary {
    pub entries: BTreeMap<String, AbiVariant>,
}

#[repr(C)]
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct AbiPackedByteArray {
    pub data: Vec<u8>,
}

#[repr(C)]
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct AbiPackedStringArray {
    pub data: Vec<String>,
}

macro_rules! define_drop_fn {
    ($(($name:ident, $ptr_ty:ty, $val_ty:ty)),* $(,)?) => {
        $(
            /// # Safety
            /// `p_self` must point to an initialized target struct or be null.
            pub unsafe extern "C" fn $name(p_self: $ptr_ty) {
                if !p_self.is_null() {
                    // SAFETY: `p_self` points to initialized value to drop in place.
                    unsafe { core::ptr::drop_in_place(p_self as *mut $val_ty) };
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
    ($(($ty:ty, $new_fn:ident, $destroy_fn:ident, $size_fn:ident, $field:ident)),* $(,)?) => {
        $(
            /// # Safety
            /// `r_dest` must be valid uninitialized storage for target container.
            pub unsafe extern "C" fn $new_fn(r_dest: GDExtensionUninitializedTypePtr) {
                if !r_dest.is_null() {
                    // SAFETY: Writing default initialized container into `r_dest`.
                    unsafe { core::ptr::write(r_dest as *mut $ty, <$ty>::default()) };
                }
            }

            /// # Safety
            /// `p_self` must point to initialized target container or be null.
            pub unsafe extern "C" fn $destroy_fn(p_self: GDExtensionTypePtr) {
                if !p_self.is_null() {
                    // SAFETY: Dropping initialized container in place.
                    unsafe { core::ptr::drop_in_place(p_self as *mut $ty) };
                }
            }

            /// # Safety
            /// `p_self` must point to initialized target container or be null.
            pub unsafe extern "C" fn $size_fn(p_self: GDExtensionConstTypePtr) -> GDExtensionInt {
                if p_self.is_null() { 0 } else {
                    // SAFETY: Reading initialized container length.
                    unsafe { (&*(p_self as *const $ty)).$field.len() as GDExtensionInt }
                }
            }
        )*
    };
}

define_abi_container! {
    (AbiArray, gdext_array_new, gdext_array_destroy, gdext_array_size, items),
    (AbiDictionary, gdext_dictionary_new, gdext_dictionary_destroy, gdext_dictionary_size, entries),
    (AbiPackedByteArray, gdext_packed_byte_array_new, gdext_packed_byte_array_destroy, gdext_packed_byte_array_size, data),
    (AbiPackedStringArray, gdext_packed_string_array_new, gdext_packed_string_array_destroy, gdext_packed_string_array_size, data),
}

unsafe fn utf8_slice_or_empty(p_contents: *const c_char, p_size: GDExtensionInt) -> String {
    if p_contents.is_null() || p_size <= 0 {
        String::new()
    } else {
        // SAFETY: Caller passes valid byte slice of length p_size.
        let bytes =
            unsafe { core::slice::from_raw_parts(p_contents as *const u8, p_size as usize) };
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
    // SAFETY: p_self points to initialized AbiString.
    let bytes = unsafe { &(*(p_self as *const AbiString)).text }.as_bytes();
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
        // SAFETY: Writing AbiNodePath into r_dest.
        unsafe {
            core::ptr::write(
                r_dest as *mut AbiNodePath,
                AbiNodePath {
                    path: cstr_or_empty(p_contents),
                },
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
    if p_self.is_null() || p_index < 0 {
        return core::ptr::null_mut();
    }
    // SAFETY: p_self points to mutable AbiArray.
    match unsafe { &mut *(p_self as *mut AbiArray) }
        .items
        .get_mut(p_index as usize)
    {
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
    // SAFETY: Forwarding immutable element pointer cleanly for C-ABI read.
    unsafe { gdext_array_operator_index(p_self as GDExtensionTypePtr, p_index) }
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
    if p_self.is_null() || p_index < 0 {
        return core::ptr::null_mut();
    }
    // SAFETY: p_self points to mutable AbiPackedByteArray.
    match unsafe { &mut *(p_self as *mut AbiPackedByteArray) }
        .data
        .get_mut(p_index as usize)
    {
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
    // SAFETY: Forwarding immutable byte slice index.
    unsafe { gdext_packed_byte_array_operator_index(p_self as GDExtensionTypePtr, p_index) }
}

// ---------------------------------------------------------------------------
// 9. ClassDB Registration, Method Binds & Object Lifecycle
// ---------------------------------------------------------------------------

unsafe fn read_string_name(ptr: GDExtensionConstStringNamePtr) -> String {
    if ptr.is_null() {
        String::new()
    } else {
        // SAFETY: Non-null caller-supplied AbiStringName pointer.
        unsafe { (&*(ptr as *const AbiStringName)).name.clone() }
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
                (&*(info.hint_string as *const AbiString)).text.clone()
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
                (&*(p_group_name as *const AbiString)).text.clone()
            },
            if p_prefix.is_null() {
                String::new()
            } else {
                (&*(p_prefix as *const AbiString)).text.clone()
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
    // SAFETY: p_o points to valid AbiObject.
    let obj = unsafe { &mut *(p_o as *mut AbiObject) };
    if !p_classname.is_null() {
        // SAFETY: p_classname verified non-null.
        obj.class_name = unsafe { read_string_name(p_classname) };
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
                let target = match args_abi.first().map(|a| &a.val) {
                    Some(IrValue::String(s)) => s.as_str(),
                    _ => "",
                };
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
/// `r_callable` and `p_callable_custom_info` must be valid.
pub unsafe extern "C" fn gdext_callable_custom_create2(
    r_callable: GDExtensionUninitializedTypePtr,
    p_callable_custom_info: *const GDExtensionCallableCustomInfo2,
) {
    if r_callable.is_null() || p_callable_custom_info.is_null() {
        return;
    }
    // SAFETY: Pointers checked non-null.
    let info = unsafe { *p_callable_custom_info };
    let var = AbiVariant::from_ext(VariantExt::Callable {
        object_id: info.object_id,
        method: String::new(),
        userdata: info.callable_userdata as usize,
    });
    // SAFETY: Writing AbiVariant into r_callable.
    unsafe { core::ptr::write(r_callable as *mut AbiVariant, var) };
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
/// Returns custom callable userdata stored inside variant callable slot.
pub unsafe extern "C" fn gdext_callable_custom_get_userdata(
    p_callable: GDExtensionConstTypePtr,
    _p_token: *mut c_void,
) -> *mut c_void {
    if p_callable.is_null() {
        core::ptr::null_mut()
    } else {
        // SAFETY: p_callable points to initialized AbiVariant.
        match unsafe { &(&*(p_callable as *const AbiVariant)).ext } {
            VariantExt::Callable { userdata, .. } => *userdata as *mut c_void,
            _ => core::ptr::null_mut(),
        }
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
