use super::{call_method_handle_target, invoke_handle};
use crate::bounds;
use crate::java::lang::class::get_class_name;
use crate::java::lang::invoke::methodhandlenatives::MemberNameFlags;
use crate::mh_profile::{self, Phase};
use ristretto_classfile::{FieldType, JavaStr, MethodAccessFlags, ReferenceKind};
use ristretto_classloader::Value;
use ristretto_macros::async_method;
use ristretto_types::Error::InternalError;
use ristretto_types::{JavaObject, Parameters, Result, Thread};
use ahash::AHashMap;
use parking_lot::RwLock as ParkingRwLock;
use ristretto_types::VM;
use std::sync::{Arc, OnceLock, RwLock};

const LF_CACHE_SHARDS: usize = 16;
const LF_CACHE_MAX_PER_SHARD: usize = 1024;

#[derive(Clone, Copy)]
enum LfIntrinsicKind {
    None,
    Identity,
    Zero(u8), // 0=null/obj, 1=int, 2=long, 3=float, 4=double
}

#[derive(Clone, Copy)]
enum CachedLfArg {
    Local(usize),
    Const { arg_idx: usize, unbox_prim: bool },
}

struct CachedLfStep {
    intrinsic: LfIntrinsicKind,
    expected_object_return: bool,
    args: Box<[CachedLfArg]>,
}

struct CachedLfPlan {
    arity: usize,
    steps: Box<[Option<CachedLfStep>]>,
}

struct LambdaFormPlanCache {
    shards: [ParkingRwLock<AHashMap<i64, (i64, usize, usize, Arc<CachedLfPlan>)>>; LF_CACHE_SHARDS],
}

impl LambdaFormPlanCache {
    fn new() -> Self {
        Self {
            shards: std::array::from_fn(|_| ParkingRwLock::new(AHashMap::new())),
        }
    }

    #[inline]
    fn shard_idx(id: i64) -> usize {
        ((id.cast_unsigned() >> 4) as usize) & (LF_CACHE_SHARDS - 1)
    }

    #[inline]
    fn get(
        &self,
        form_id: i64,
        names_id: i64,
        names_len: usize,
        arity: usize,
    ) -> Option<Arc<CachedLfPlan>> {
        let shard = self.shards[Self::shard_idx(form_id)].read();
        let (cached_names_id, cached_len, cached_arity, plan) = shard.get(&form_id)?;
        if *cached_names_id == names_id && *cached_len == names_len && *cached_arity == arity {
            Some(Arc::clone(plan))
        } else {
            None
        }
    }

    fn insert(
        &self,
        form_id: i64,
        names_id: i64,
        names_len: usize,
        arity: usize,
        plan: Arc<CachedLfPlan>,
    ) {
        let mut shard = self.shards[Self::shard_idx(form_id)].write();
        if shard.len() < LF_CACHE_MAX_PER_SHARD || shard.contains_key(&form_id) {
            shard.insert(form_id, (names_id, names_len, arity, plan));
        }
    }
}

#[inline]
fn value_obj_id(v: &Value) -> Option<i64> {
    match v {
        Value::Object(Some(obj)) => Some(obj.identity().to_i64()),
        _ => None,
    }
}

fn zero_kind_from_type(type_val: Option<&Value>) -> u8 {
    let Some(tv) = type_val else {
        return 0;
    };
    if tv.is_null() {
        return 0;
    }
    if let Ok(bt) = tv.as_i32() {
        return match bt {
            1 => 1,
            2 => 2,
            3 => 3,
            4 => 4,
            _ => 0,
        };
    }
    if let Ok(obj_ref) = tv.as_object_ref()
        && obj_ref.class().name() == "java/lang/invoke/LambdaForm$BasicType"
        && let Ok(ord) = obj_ref.value("ordinal").and_then(|v| v.as_i32())
    {
        return match ord {
            1 => 1,
            2 => 2,
            3 => 3,
            4 => 4,
            _ => 0,
        };
    }
    0
}

#[inline]
fn value_from_zero_kind(kind: u8) -> Value {
    match kind {
        1 => Value::Int(0),
        2 => Value::Long(0),
        3 => Value::Float(0.0),
        4 => Value::Double(0.0),
        _ => Value::Object(None),
    }
}

fn build_lf_plan(arity: usize, names: &Value, names_len: usize) -> Result<Arc<CachedLfPlan>> {
    let mut steps = Vec::with_capacity(names_len.saturating_sub(arity));
    for index in arity..names_len {
        let name = {
            let guard = names.as_reference()?;
            let ristretto_classloader::FlatReference::Array(array) = &*guard else {
                return Err(InternalError("LambdaForm names must be a reference array".into()));
            };
            array.get(index).unwrap_or(Value::Object(None))
        };
        if name.is_null() {
            steps.push(None);
            continue;
        }
        let (args_val, function, type_val_opt) = {
            let name_ref = name.as_object_ref()?;
            (
                name_ref.value("arguments")?,
                name_ref.value("function")?,
                name_ref.value("type").ok(),
            )
        };
        let args_elements = get_object_array_elements(&args_val)?;
        let (intrinsic_name, param_is_primitive) = {
            let function_ref = function.as_object_ref()?;
            let intrinsic_name = if let Ok(intrinsic_name_val) = function_ref.value("intrinsicName")
                && !intrinsic_name_val.is_null()
            {
                intrinsic_name_val
                    .as_object_ref()
                    .and_then(|obj| obj.value("name"))
                    .and_then(|v| v.as_string())
                    .ok()
            } else {
                None
            };
            let member = function_ref.value("member")?;
            let resolved_handle = function_ref.value("resolvedHandle").ok();
            let param_is_primitive = named_function_param_is_primitive_cached(
                &function,
                &member,
                resolved_handle.as_ref(),
                intrinsic_name.as_deref(),
                type_val_opt.as_ref(),
            );
            (intrinsic_name, param_is_primitive)
        };
        let intrinsic = match intrinsic_name.as_deref() {
            Some("IDENTITY") => LfIntrinsicKind::Identity,
            Some("ZERO") => LfIntrinsicKind::Zero(zero_kind_from_type(type_val_opt.as_ref())),
            _ => LfIntrinsicKind::None,
        };
        let expected_object_return = type_val_opt.as_ref().is_some_and(is_object_type);
        let mut arg_plans = Vec::with_capacity(args_elements.len());
        for (arg_idx, arg_val) in args_elements.iter().enumerate() {
            if !arg_val.is_null()
                && let Ok(arg_ref) = arg_val.as_object_ref()
                && arg_ref.class().name() == "java/lang/invoke/LambdaForm$Name"
            {
                let local_idx = usize::try_from(arg_ref.value("index")?.as_i32()?)?;
                arg_plans.push(CachedLfArg::Local(local_idx));
            } else {
                let unbox_prim = param_is_primitive
                    .as_ref()
                    .and_then(|flags| flags.get(arg_idx))
                    .copied()
                    .unwrap_or(false);
                arg_plans.push(CachedLfArg::Const { arg_idx, unbox_prim });
            }
        }
        steps.push(Some(CachedLfStep {
            intrinsic,
            expected_object_return,
            args: arg_plans.into_boxed_slice(),
        }));
    }
    Ok(Arc::new(CachedLfPlan {
        arity,
        steps: steps.into_boxed_slice(),
    }))
}

/// Interpret a `LambdaForm` by executing its names array.
/// This is an alternative to dispatching through Holder methods, which avoids the argument layout
/// issues that occur with compiled `LambdaForm`s.
#[async_method]
pub(super) async fn interpret_lambda_form<T: Thread + 'static>(
    thread: Arc<T>,
    form: &Value,
    input_args: Vec<Value>,
) -> Result<Value> {
    interpret_lambda_form_slice(thread, form, &input_args).await
}

pub(super) async fn interpret_lambda_form_slice<T: Thread + 'static>(
    thread: Arc<T>,
    form: &Value,
    input_args: &[Value],
) -> Result<Value> {
    mh_profile::count_entry(mh_profile::COUNT_LAMBDA_FORM_ENTRY);
    let mh_header = mh_profile::enter(Phase::LambdaHeader);
    let (arity, result_index, names, names_len) = {
        let form_ref = form.as_object_ref()?;
        let arity = usize::try_from(form_ref.value("arity")?.as_i32()?)?;
        let result_index = form_ref.value("result")?.as_i32()?;
        let names = form_ref.value("names")?;
        let names_len = {
            let guard = names.as_reference()?;
            let ristretto_classloader::FlatReference::Array(array) = &*guard else {
                return Err(InternalError("LambdaForm names must be a reference array".into()));
            };
            array.len()
        };
        (arity, result_index, names, names_len)
    };

    let vm = thread.vm()?;
    let lf_cache = vm.resource_manager().get_or_init(LambdaFormPlanCache::new)?;
    let form_id = value_obj_id(form);
    let names_id = value_obj_id(&names);
    let plan = if let (Some(fid), Some(nid)) = (form_id, names_id) {
        if let Some(cached) = lf_cache.get(fid, nid, names_len, arity) {
            cached
        } else {
            let built = build_lf_plan(arity, &names, names_len)?;
            lf_cache.insert(fid, nid, names_len, arity, Arc::clone(&built));
            built
        }
    } else {
        build_lf_plan(arity, &names, names_len)?
    };

    // Create the values array initialized with input arguments
    let mut values: Vec<Value> = Vec::with_capacity(names_len);
    for (i, arg) in input_args.iter().cloned().enumerate() {
        if i >= plan.arity {
            break;
        }
        values.push(arg);
    }
    while values.len() < plan.arity {
        values.push(Value::Object(None));
    }
    drop(mh_header);

    // Execute each pre-decoded Name step beyond the input parameters
    let mh_loop = mh_profile::enter(Phase::LambdaNameLoop);
    for (step_offset, step_opt) in plan.steps.iter().enumerate() {
        let Some(step) = step_opt else {
            values.push(Value::Object(None));
            continue;
        };
        let index = plan.arity + step_offset;
        mh_profile::count_entry(mh_profile::COUNT_NAME_ENTRY);

        let result = match step.intrinsic {
            LfIntrinsicKind::Zero(zero_kind) => value_from_zero_kind(zero_kind),
            LfIntrinsicKind::Identity => {
                if let Some(&first_arg) = step.args.first() {
                    match first_arg {
                        CachedLfArg::Local(idx) => {
                            bounds::index(&values, idx, "LambdaForm name")?.clone()
                        }
                        CachedLfArg::Const { arg_idx, unbox_prim } => {
                            let name = {
                                let guard = names.as_reference()?;
                                let ristretto_classloader::FlatReference::Array(array) = &*guard else {
                                    return Err(InternalError("LambdaForm names must be a reference array".into()));
                                };
                                array.get(index).unwrap_or(Value::Object(None))
                            };
                            let args_val = name.as_object_ref()?.value("arguments")?;
                            let guard = args_val.as_reference()?;
                            let ristretto_classloader::FlatReference::Array(arr) = &*guard else {
                                return Err(InternalError("Name arguments must be array".into()));
                            };
                            let raw = arr.get(arg_idx).unwrap_or(Value::Object(None));
                            if unbox_prim && !raw.is_null() {
                                unbox_if_wrapper(&raw)?
                            } else {
                                raw
                            }
                        }
                    }
                } else {
                    Value::Object(None)
                }
            }
            LfIntrinsicKind::None => {
                let mh_decode = mh_profile::enter(Phase::NameDecode);
                let name = {
                    let guard = names.as_reference()?;
                    let ristretto_classloader::FlatReference::Array(array) = &*guard else {
                        return Err(InternalError("LambdaForm names must be a reference array".into()));
                    };
                    array.get(index).unwrap_or(Value::Object(None))
                };
                let (member, resolved_handle, const_args_arr) = {
                    let name_ref = name.as_object_ref()?;
                    let function = name_ref.value("function")?;
                    let function_ref = function.as_object_ref()?;
                    let member = function_ref.value("member")?;
                    let resolved_handle = if member.is_null() {
                        function_ref.value("resolvedHandle").ok()
                    } else {
                        None
                    };
                    let has_const = step
                        .args
                        .iter()
                        .any(|a| matches!(a, CachedLfArg::Const { .. }));
                    let const_args_arr = if has_const {
                        Some(name_ref.value("arguments")?)
                    } else {
                        None
                    };
                    (member, resolved_handle, const_args_arr)
                };
                drop(mh_decode);

                let mh_resolve = mh_profile::enter(Phase::NameResolveArgs);
                let mut resolved_args: Vec<Value> = Vec::with_capacity(step.args.len());
                for &arg_plan in step.args.iter() {
                    match arg_plan {
                        CachedLfArg::Local(idx) => {
                            resolved_args
                                .push(bounds::index(&values, idx, "LambdaForm name")?.clone());
                        }
                        CachedLfArg::Const {
                            arg_idx,
                            unbox_prim,
                        } => {
                            let raw = if let Some(arr_val) = &const_args_arr {
                                let guard = arr_val.as_reference()?;
                                let ristretto_classloader::FlatReference::Array(arr) = &*guard else {
                                    return Err(InternalError("Name arguments must be array".into()));
                                };
                                arr.get(arg_idx).unwrap_or(Value::Object(None))
                            } else {
                                Value::Object(None)
                            };
                            if unbox_prim && !raw.is_null() {
                                resolved_args.push(unbox_if_wrapper(&raw)?);
                            } else {
                                resolved_args.push(raw);
                            }
                        }
                    }
                }
                drop(mh_resolve);

                let mh_invoke = mh_profile::enter(Phase::NameInvoke);
                let invoked = if !member.is_null() {
                    call_method_handle_target(thread.clone(), &member, resolved_args).await?
                } else if let Some(handle) = resolved_handle.filter(|v| !v.is_null()) {
                    let mut call_args = Vec::with_capacity(resolved_args.len() + 1);
                    call_args.push(handle);
                    call_args.extend(resolved_args);
                    invoke_handle(thread.clone(), Parameters::new(call_args), "invokeBasic")
                        .await?
                        .unwrap_or_else(Value::null)
                } else {
                    return Err(InternalError(
                        "NamedFunction has neither member nor resolvedHandle - cannot invoke"
                            .to_string(),
                    ));
                };
                drop(mh_invoke);

                if step.expected_object_return && is_primitive(&invoked) {
                    let _mh_box = mh_profile::enter(Phase::NameBox);
                    box_primitive(&thread, invoked).await?
                } else {
                    invoked
                }
            }
        };
        values.push(result);
    }
    drop(mh_loop);

    // Return the result (always use live `result_index` read from `form` in case it was mutated)
    let _mh_result = mh_profile::enter(Phase::LambdaResult);
    if result_index < 0 {
        Ok(Value::Object(None))
    } else {
        let result_idx = usize::try_from(result_index)?;
        if result_idx < values.len() {
            Ok(bounds::index(&values, result_idx, "LambdaForm result")?.clone())
        } else {
            Err(InternalError(format!(
                "LambdaForm result index {} out of bounds (values len={})",
                result_index,
                values.len()
            )))
        }
    }
}

/// Get elements from an object array Value
fn get_object_array_elements(value: &Value) -> Result<Vec<Value>> {
    let ref_guard = value.as_reference()?;
    let (_, elements) = ref_guard.as_class_vec_ref()?;
    Ok(elements)
}

/// Returns `true` if `value` is a `java.lang.Class` mirror representing a primitive type.
pub(super) fn is_primitive_class_mirror(value: &Value) -> bool {
    let Ok(class_obj) = value.as_object_ref() else {
        return false;
    };
    get_class_name(&class_obj).is_ok_and(|name| {
        matches!(
            name.as_str(),
            "boolean" | "byte" | "char" | "short" | "int" | "long" | "float" | "double"
        )
    })
}

/// Extract per-parameter primitive flags from a `java.lang.invoke.MethodType`.
pub(super) fn method_type_param_is_primitive(method_type: &Value) -> Option<Vec<bool>> {
    let mt_ref = method_type.as_object_ref().ok()?;
    if mt_ref.class().name() != "java/lang/invoke/MethodType" {
        return None;
    }
    let ptypes = mt_ref.value("ptypes").ok()?;
    if ptypes.is_null() {
        return Some(Vec::new());
    }
    let elements = get_object_array_elements(&ptypes).ok()?;
    Some(elements.iter().map(is_primitive_class_mirror).collect())
}

/// Extract per-parameter primitive flags from a `java.lang.invoke.MemberName`, matching
/// `MemberName.getInvocationType()`.
pub(super) fn member_name_param_is_primitive(member: &Value) -> Option<Vec<bool>> {
    let member_ref = member.as_object_ref().ok()?;
    let flags = member_ref.value("flags").ok()?.as_i32().ok()?;
    let is_field = (flags & MemberNameFlags::IS_FIELD.bits()) != 0;
    let is_constructor = (flags & MemberNameFlags::IS_CONSTRUCTOR.bits()) != 0;
    let is_static = (flags & i32::from(MethodAccessFlags::STATIC.bits())) != 0;
    let ref_kind_bits = (flags
        & (MemberNameFlags::REFERENCE_KIND_MASK.bits()
            << MemberNameFlags::REFERENCE_KIND_SHIFT.bits()))
        >> MemberNameFlags::REFERENCE_KIND_SHIFT.bits();
    let ref_kind = u8::try_from(ref_kind_bits)
        .ok()
        .and_then(|v| ReferenceKind::try_from(v).ok());

    let member_type = member_ref.value("type").ok().filter(|v| !v.is_null());
    let member_descriptor = member_ref
        .value("descriptor")
        .ok()
        .filter(|v| !v.is_null())
        .and_then(|v| v.as_string().ok());

    if is_field {
        let field_is_primitive = if let Some(type_val) = &member_type {
            if get_object_class_name(type_val).as_deref() == Some("java/lang/String") {
                type_val
                    .as_string()
                    .ok()
                    .and_then(|desc| FieldType::parse(&desc).ok())
                    .is_some_and(|ft| matches!(ft, FieldType::Base(_)))
            } else {
                is_primitive_class_mirror(type_val)
            }
        } else if let Some(desc) = &member_descriptor {
            FieldType::parse(desc).is_ok_and(|ft| matches!(ft, FieldType::Base(_)))
        } else {
            return None;
        };

        return match ref_kind {
            Some(ReferenceKind::GetStatic) => Some(Vec::new()),
            Some(ReferenceKind::PutStatic) => Some(vec![field_is_primitive]),
            Some(ReferenceKind::GetField) => Some(vec![false]),
            Some(ReferenceKind::PutField) => Some(vec![false, field_is_primitive]),
            _ => None,
        };
    }

    let mut params = if let Some(type_val) = &member_type {
        if let Some(ptypes) = method_type_param_is_primitive(type_val) {
            ptypes
        } else if get_object_class_name(type_val).as_deref() == Some("java/lang/String") {
            let desc = type_val.as_string().ok()?;
            let (parsed_params, _) =
                FieldType::parse_method_descriptor(&JavaStr::cow_from_str(&desc)).ok()?;
            parsed_params
                .iter()
                .map(|ft| matches!(ft, FieldType::Base(_)))
                .collect()
        } else if let Ok(elements) = get_object_array_elements(type_val) {
            // OpenJDK lazily stores either `Object[] { rtype, ptypes[] }` or `Class[] { rtype, p0, ... }`.
            if elements.len() == 2
                && let Some(second) = elements.get(1)
                && let Ok(ptypes) = get_object_array_elements(second)
            {
                ptypes.iter().map(is_primitive_class_mirror).collect()
            } else if !elements.is_empty() {
                elements
                    .iter()
                    .skip(1)
                    .map(is_primitive_class_mirror)
                    .collect()
            } else {
                return None;
            }
        } else {
            return None;
        }
    } else if let Some(desc) = &member_descriptor {
        let (parsed_params, _) =
            FieldType::parse_method_descriptor(&JavaStr::cow_from_str(desc)).ok()?;
        parsed_params
            .iter()
            .map(|ft| matches!(ft, FieldType::Base(_)))
            .collect()
    } else {
        return None;
    };

    // Match MemberName.getInvocationType(): non-static methods and non-NewInvokeSpecial
    // constructors take the declaring class receiver as parameter 0 (always a reference).
    let is_new_invoke_special =
        is_constructor && matches!(ref_kind, Some(ReferenceKind::NewInvokeSpecial));
    if !is_new_invoke_special && !is_static {
        params.insert(0, false);
    }

    Some(params)
}

/// Determine for each parameter index of a `LambdaForm$NamedFunction` whether the target
/// parameter expects a primitive type (as opposed to an `Object` / reference type).
pub(super) fn named_function_param_is_primitive(
    function: &Value,
    member: &Value,
    resolved_handle: Option<&Value>,
    intrinsic_name: Option<&str>,
    name_type: Option<&Value>,
) -> Option<Vec<bool>> {
    if let Ok(function_ref) = function.as_object_ref()
        && let Ok(fn_type) = function_ref.value("type")
        && !fn_type.is_null()
        && let Some(params) = method_type_param_is_primitive(&fn_type)
    {
        return Some(params);
    }

    if let Some(handle) = resolved_handle.filter(|v| !v.is_null())
        && let Ok(handle_ref) = handle.as_object_ref()
        && let Ok(handle_type) = handle_ref.value("type")
        && !handle_type.is_null()
        && let Some(params) = method_type_param_is_primitive(&handle_type)
    {
        return Some(params);
    }

    if !member.is_null()
        && let Some(params) = member_name_param_is_primitive(member)
    {
        return Some(params);
    }

    if intrinsic_name == Some("IDENTITY")
        && let Some(type_val) = name_type.filter(|v| !v.is_null())
    {
        return Some(vec![is_primitive_basic_type(type_val)]);
    }

    None
}

/// Process-wide cache of a NamedFunction's per-parameter primitive flags.
///
/// The result depends only on the immutable `function` object and, for the IDENTITY fallback,
/// the Name's type value. Both are keyed by object identity (or a tagged scalar value).
static NAMED_FUNCTION_PARAM_CACHE: OnceLock<RwLock<AHashMap<(u64, u64), Arc<[bool]>>>> =
    OnceLock::new();

fn named_function_key(value: &Value) -> u64 {
    match value {
        Value::Object(Some(obj)) => {
            let id = obj.identity().to_i64();
            u64::from_ne_bytes(id.to_ne_bytes())
        }
        Value::Object(None) => 0,
        Value::Int(v) => 0x8000_0000_0000_0000 | u64::from(*v as u32),
        Value::Long(v) => 0x9000_0000_0000_0000 | u64::from_ne_bytes(v.to_ne_bytes()),
        Value::Float(v) => 0xA000_0000_0000_0000 | u64::from(v.to_bits()),
        Value::Double(v) => 0xB000_0000_0000_0000 | v.to_bits(),
        Value::Unused => u64::MAX,
    }
}

fn named_function_param_is_primitive_cached(
    function: &Value,
    member: &Value,
    resolved_handle: Option<&Value>,
    intrinsic_name: Option<&str>,
    name_type: Option<&Value>,
) -> Option<Arc<[bool]>> {
    let key = (
        named_function_key(function),
        name_type.map_or(0, named_function_key),
    );
    let cache = NAMED_FUNCTION_PARAM_CACHE.get_or_init(|| RwLock::new(AHashMap::new()));
    if let Some(hit) = cache
        .read()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .get(&key)
        .cloned()
    {
        return Some(hit);
    }
    let computed =
        named_function_param_is_primitive(function, member, resolved_handle, intrinsic_name, name_type)?;
    let computed: Arc<[bool]> = computed.into();
    cache
        .write()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .insert(key, Arc::clone(&computed));
    Some(computed)
}

/// Check if a `BasicType` value indicates a primitive type (`I_TYPE`=1..=`D_TYPE`=4).
pub(super) fn is_primitive_basic_type(type_val: &Value) -> bool {
    if let Ok(basic_type) = type_val.as_i32() {
        return matches!(basic_type, 1..=4);
    }
    if let Ok(obj_ref) = type_val.as_object_ref()
        && obj_ref.class().name() == "java/lang/invoke/LambdaForm$BasicType"
        && let Ok(ordinal) = obj_ref.value("ordinal").and_then(|v| v.as_i32())
    {
        return matches!(ordinal, 1..=4);
    }
    false
}

/// Resolve a `LambdaForm` argument; if it's a `Name`, look up its value.
/// Wrapper constants in `Name.arguments` are only unboxed when `expects_primitive` is `true`,
/// preserving boxed objects (such as `Integer` or `Boolean`) for `Object` / reference parameters.
pub(super) fn resolve_lambda_form_argument(
    arg_val: &Value,
    values: &[Value],
    expects_primitive: bool,
) -> Result<Value> {
    if arg_val.is_null() {
        return Ok(arg_val.clone());
    }

    // Check if this is a Name (index reference to earlier value) without allocating a String.
    if let Ok(arg_ref) = arg_val.as_object_ref() {
        if arg_ref.class().name() == "java/lang/invoke/LambdaForm$Name" {
            let index = usize::try_from(arg_ref.value("index")?.as_i32()?)?;
            return Ok(bounds::index(values, index, "LambdaForm name")?.clone());
        }
        // It's a constant value; only unbox primitive wrappers when the target expects a primitive.
        if expects_primitive {
            return unbox_if_wrapper(arg_val);
        }
    }

    Ok(arg_val.clone())
}

/// Get the class name of an object Value, or None if not an object
pub(super) fn get_object_class_name(value: &Value) -> Option<String> {
    value
        .as_object_ref()
        .ok()
        .map(|obj| obj.class().name().to_string())
}

/// Unbox a primitive wrapper to its value
fn unbox_if_wrapper(value: &Value) -> Result<Value> {
    let Ok(obj_ref) = value.as_object_ref() else {
        return Ok(value.clone());
    };

    let class_name = obj_ref.class().name();

    match class_name {
        "java/lang/Integer"
        | "java/lang/Boolean"
        | "java/lang/Byte"
        | "java/lang/Short"
        | "java/lang/Character" => {
            let v = obj_ref.value("value")?.as_i32()?;
            Ok(Value::Int(v))
        }
        "java/lang/Long" => {
            let v = obj_ref.value("value")?.as_i64()?;
            Ok(Value::Long(v))
        }
        "java/lang/Float" => {
            let v = obj_ref.value("value")?.as_f32()?;
            Ok(Value::Float(v))
        }
        "java/lang/Double" => {
            let v = obj_ref.value("value")?.as_f64()?;
            Ok(Value::Double(v))
        }
        _ => Ok(value.clone()),
    }
}

/// Get a zero value for the given type.
/// Used by the `ZERO` intrinsic in `LambdaForm` interpretation.
pub(super) fn get_zero_value(type_val: &Value) -> Value {
    // The type field in Name is a BasicType byte
    // BasicType: L=0 (object), I=1 (int), J=2 (long), F=3 (float), D=4 (double), V=5 (void)
    if let Ok(basic_type) = type_val.as_i32() {
        return match basic_type {
            1 => Value::Int(0),      // I_TYPE = int
            2 => Value::Long(0),     // J_TYPE = long
            3 => Value::Float(0.0),  // F_TYPE = float
            4 => Value::Double(0.0), // D_TYPE = double
            // L_TYPE (0), V_TYPE (5), and others default to null
            _ => Value::Object(None),
        };
    }

    // Try to get BasicType from its ordinal if it's an enum
    if let Ok(obj_ref) = type_val.as_object_ref()
        && obj_ref.class().name() == "java/lang/invoke/LambdaForm$BasicType"
        && let Ok(ordinal) = obj_ref.value("ordinal").and_then(|v| v.as_i32())
    {
        return match ordinal {
            1 => Value::Int(0),      // I_TYPE
            2 => Value::Long(0),     // J_TYPE
            3 => Value::Float(0.0),  // F_TYPE
            4 => Value::Double(0.0), // D_TYPE
            // L_TYPE (0), V_TYPE (5), and others default to null
            _ => Value::Object(None),
        };
    }

    // Default to null object
    Value::Object(None)
}

/// Check if a `BasicType` value indicates an object type (`L_TYPE` = 0).
pub(super) fn is_object_type(type_val: &Value) -> bool {
    // BasicType: L_TYPE=0 (object), I_TYPE=1 (int), J_TYPE=2 (long), etc.
    if let Ok(basic_type) = type_val.as_i32() {
        return basic_type == 0; // L_TYPE
    }

    // Try to get BasicType from its ordinal if it's an enum
    if let Ok(obj_ref) = type_val.as_object_ref()
        && obj_ref.class().name() == "java/lang/invoke/LambdaForm$BasicType"
        && let Ok(ordinal) = obj_ref.value("ordinal").and_then(|v| v.as_i32())
    {
        return ordinal == 0; // L_TYPE
    }

    false
}

/// Check if a Value is a primitive type.
fn is_primitive(value: &Value) -> bool {
    matches!(
        value,
        Value::Int(_) | Value::Long(_) | Value::Float(_) | Value::Double(_)
    )
}

/// Box a primitive value into its wrapper object.
pub(super) async fn box_primitive<T: Thread + 'static>(thread: &T, value: Value) -> Result<Value> {
    match value {
        Value::Int(v) => v.to_object(thread).await,
        Value::Long(v) => v.to_object(thread).await,
        Value::Float(v) => v.to_object(thread).await,
        Value::Double(v) => v.to_object(thread).await,
        other => Ok(other), // Not a primitive, return as-is
    }
}
