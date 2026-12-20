use crate::java::lang::class::get_class_no_init;
use ristretto_classfile::BaseType;
use ristretto_classfile::VersionSpecification::Any;
use ristretto_classloader::{BorrowedReturn, BorrowedValue, Class, GcObject, Value};
use ristretto_gc::{
    GarbageCollector, HEADER_SIZE, TYPE_ID_BOOLEAN_ARRAY, TYPE_ID_BYTE_ARRAY, TYPE_ID_CHAR_ARRAY,
    TYPE_ID_DOUBLE_ARRAY, TYPE_ID_FLOAT_ARRAY, TYPE_ID_INT_ARRAY, TYPE_ID_LONG_ARRAY,
    TYPE_ID_SHORT_ARRAY,
};
use ristretto_macros::intrinsic_method;
use ristretto_types::Error::InternalError;
use ristretto_types::JavaError::{
    IllegalArgumentException, NegativeArraySizeException, NullPointerException,
};
use ristretto_types::array::{
    ArrayNodeBudget, allocate_null_reference_array_in_async, allocate_primitive_array_in_async,
};
use ristretto_types::{ClassRegistry, Parameters, Result, Thread, VM};
use std::sync::Arc;

#[intrinsic_method(
    "java/lang/reflect/Array.multiNewArray(Ljava/lang/Class;[I)Ljava/lang/Object;",
    Any
)]
pub async fn multi_new_array<T: Thread + 'static>(
    thread: Arc<T>,
    mut parameters: Parameters,
) -> Result<Option<Value>> {
    let dimensions = parameters.pop()?;
    if dimensions.is_null() {
        return Err(NullPointerException(None).into());
    }
    let dimensions = {
        let dimensions = dimensions.as_int_vec_ref()?;
        dimensions.to_vec()
    };
    let class_object = parameters.pop()?;
    if class_object.is_null() {
        return Err(NullPointerException(None).into());
    }
    let class = get_class_no_init(&thread, &class_object).await?;

    if dimensions.is_empty() {
        return Err(
            IllegalArgumentException("Dimensions array cannot be empty".to_string()).into(),
        );
    }

    let array = create_multi_dimensional_array(&thread, &class, &dimensions).await?;
    Ok(Some(array))
}

pub(super) enum ArrayKind {
    Primitive(BaseType),
    Reference(Arc<Class>),
}

/// Resolve each allocated dimension once; publish parents before allocating children.
pub(super) async fn create_multi_dimensional_array<T: Thread + 'static>(
    thread: &T,
    component: &Arc<Class>,
    dimensions: &[i32],
) -> Result<Value> {
    let Some((&first_length, remaining_dimensions)) = dimensions.split_first() else {
        return Err(
            IllegalArgumentException("Dimensions array cannot be empty".to_string()).into(),
        );
    };

    // Validate even dimensions beyond an empty outer array before allocating anything.
    if let Some(dimension) = dimensions.iter().find(|&&dimension| dimension < 0) {
        return Err(NegativeArraySizeException(dimension.to_string()).into());
    }

    if component.name() == "void" || dimensions.len() > 255 - component.array_dimensions() {
        return Err(
            IllegalArgumentException("Invalid array component or dimensions".to_string()).into(),
        );
    }
    let primitive = match component.name() {
        "boolean" => Some(BaseType::Boolean),
        "byte" => Some(BaseType::Byte),
        "char" => Some(BaseType::Char),
        "float" => Some(BaseType::Float),
        "double" => Some(BaseType::Double),
        "int" => Some(BaseType::Int),
        "long" => Some(BaseType::Long),
        "short" => Some(BaseType::Short),
        _ => None,
    };
    if remaining_dimensions.is_empty()
        && let Some(primitive) = &primitive
    {
        let vm = thread.vm()?;
        let collector = vm.garbage_collector();
        let reference =
            allocate_primitive_array_in_async(collector, primitive, usize::try_from(first_length)?)
                .await?;
        return Ok(Value::try_new_object_async(collector, reference).await?);
    }

    let vm = thread.vm()?;
    let loader = vm.class_loader().read().await.clone();
    if first_length == 0 || remaining_dimensions.is_empty() {
        let class = loader.array_class(component, dimensions.len()).await?;
        let class = thread.resolve_class(&class, false).await?;
        let collector = vm.garbage_collector();
        let reference = allocate_null_reference_array_in_async(
            collector,
            class,
            usize::try_from(first_length)?,
        )
        .await?;
        return Ok(Value::try_new_object_async(collector, reference).await?);
    }

    let mut levels = Vec::with_capacity(dimensions.len());
    for (depth, &dimension) in dimensions.iter().enumerate() {
        let length = usize::try_from(dimension)?;
        let kind = if depth + 1 == dimensions.len()
            && let Some(primitive) = &primitive
        {
            ArrayKind::Primitive(*primitive)
        } else {
            let class = loader
                .array_class(component, dimensions.len() - depth)
                .await?;
            ArrayKind::Reference(thread.resolve_class(&class, false).await?)
        };
        levels.push((length, kind));
        if length == 0 {
            break;
        }
    }
    allocate_array_dimensions(thread.vm()?.garbage_collector(), &levels).await
}

pub(super) async fn allocate_array_dimensions(
    collector: &Arc<GarbageCollector>,
    levels: &[(usize, ArrayKind)],
) -> Result<Value> {
    allocate_array_nodes(collector, levels, &mut ArrayNodeBudget::default()).await
}

async fn allocate_array_nodes(
    collector: &Arc<GarbageCollector>,
    levels: &[(usize, ArrayKind)],
    budget: &mut ArrayNodeBudget,
) -> Result<Value> {
    budget.next_node().await;
    let Some(((length, kind), remaining)) = levels.split_first() else {
        return Err(InternalError("Missing array dimension".to_string()));
    };
    let class = match kind {
        ArrayKind::Primitive(primitive) => {
            let reference =
                allocate_primitive_array_in_async(collector, primitive, *length).await?;
            return Ok(Value::try_new_object_async(collector, reference).await?);
        }
        ArrayKind::Reference(class) => class,
    };
    let reference =
        allocate_null_reference_array_in_async(collector, Arc::clone(class), *length).await?;
    let parent = Value::try_new_object_async(collector, reference).await?;
    if !remaining.is_empty() {
        for index in 0..*length {
            let child = Box::pin(allocate_array_nodes(collector, remaining, budget)).await?;
            // No managed guard crosses recovery or a recursive await.
            parent
                .as_reference_mut()?
                .set_array_element(index, child)
                .map_err(|_| InternalError("Missing array slot".into()))?;
        }
    }
    Ok(parent)
}

/// Zero-async TLAB fast path for `java/lang/reflect/Array.newArray(Class, int)`.
///
/// Allocates primitive arrays and already-loaded reference arrays directly from the current
/// thread's TLAB; falls back to async `new_array` on uncached array classes, TLAB miss, or
/// large arrays (>16 KiB).
pub fn new_array_fast<T: Thread + 'static>(
    thread: &Arc<T>,
    args: &[BorrowedValue<'_>],
) -> Result<Option<BorrowedReturn>> {
    let [BorrowedValue::Object(comp_opt), BorrowedValue::Int(length_i32)] = args else {
        return Ok(None);
    };
    if *length_i32 < 0 {
        return Err(NegativeArraySizeException(length_i32.to_string()).into());
    }
    let Some(comp_obj) = comp_opt else {
        return Err(NullPointerException(None).into());
    };
    #[expect(clippy::cast_sign_loss)]
    let length = *length_i32 as usize;
    let Ok(length_u32) = u32::try_from(length) else {
        return Ok(None);
    };
    let vm = thread.vm()?;
    let Some(component) = ClassRegistry::for_vm(&*vm)?.class_by_identity(comp_obj.identity())
    else {
        return Ok(None);
    };
    if component.name() == "void" || component.array_dimensions() == 255 {
        return Err(
            IllegalArgumentException("Invalid array component or dimensions".to_string()).into(),
        );
    }
    let gc = vm.garbage_collector();
    let (type_id, elem_size) = match component.name() {
        "boolean" => (TYPE_ID_BOOLEAN_ARRAY, 1usize),
        "byte" => (TYPE_ID_BYTE_ARRAY, 1usize),
        "char" => (TYPE_ID_CHAR_ARRAY, 2usize),
        "short" => (TYPE_ID_SHORT_ARRAY, 2usize),
        "int" => (TYPE_ID_INT_ARRAY, 4usize),
        "float" => (TYPE_ID_FLOAT_ARRAY, 4usize),
        "long" => (TYPE_ID_LONG_ARRAY, 8usize),
        "double" => (TYPE_ID_DOUBLE_ARRAY, 8usize),
        _ => {
            let class_loader_lock = vm.class_loader();
            let Ok(loader_guard) = class_loader_lock.try_read() else {
                return Ok(None);
            };
            let Some(arr_class) = loader_guard.try_cached_array_class(&component) else {
                return Ok(None);
            };
            drop(loader_guard);
            // Ensure the cached array class has already been resolved (`parent == Object`).
            if arr_class.parent().ok().flatten().is_none() {
                return Ok(None);
            }
            let Ok(tid) = arr_class.gc_type_id(gc) else {
                return Ok(None);
            };
            (tid, size_of::<usize>())
        }
    };
    let Some(payload_bytes) = length.checked_mul(elem_size) else {
        return Ok(None);
    };
    let Some(total_size) = HEADER_SIZE.checked_add(payload_bytes) else {
        return Ok(None);
    };
    let Some(href) = gc.try_alloc_flat_fast_unrooted(total_size, type_id, length_u32, 0) else {
        return Ok(None);
    };
    Ok(Some(BorrowedReturn::Object(
        GcObject::from_live_header_rooted(gc, href.0),
    )))
}

#[intrinsic_method(
    "java/lang/reflect/Array.newArray(Ljava/lang/Class;I)Ljava/lang/Object;",
    Any,
    fast_sync = new_array_fast
)]
pub async fn new_array<T: Thread + 'static>(
    thread: Arc<T>,
    mut parameters: Parameters,
) -> Result<Option<Value>> {
    let length_i32 = parameters.pop_int()?;
    if length_i32 < 0 {
        return Err(NegativeArraySizeException(length_i32.to_string()).into());
    }
    #[expect(clippy::cast_sign_loss)]
    let length = length_i32 as usize;
    let class_object = parameters.pop()?;
    if class_object.is_null() {
        return Err(NullPointerException(None).into());
    }
    let component = get_class_no_init(&thread, &class_object).await?;
    if component.name() == "void" || component.array_dimensions() == 255 {
        return Err(
            IllegalArgumentException("Invalid array component or dimensions".to_string()).into(),
        );
    }

    let vm = thread.vm()?;
    let collector = vm.garbage_collector();
    let array = match component.name() {
        "boolean" => {
            Value::try_new_object_async(
                collector,
                allocate_primitive_array_in_async(collector, &BaseType::Boolean, length).await?,
            )
            .await?
        }
        "byte" => {
            Value::try_new_object_async(
                collector,
                allocate_primitive_array_in_async(collector, &BaseType::Byte, length).await?,
            )
            .await?
        }
        "char" => {
            Value::try_new_object_async(
                collector,
                allocate_primitive_array_in_async(collector, &BaseType::Char, length).await?,
            )
            .await?
        }
        "float" => {
            Value::try_new_object_async(
                collector,
                allocate_primitive_array_in_async(collector, &BaseType::Float, length).await?,
            )
            .await?
        }
        "double" => {
            Value::try_new_object_async(
                collector,
                allocate_primitive_array_in_async(collector, &BaseType::Double, length).await?,
            )
            .await?
        }
        "int" => {
            Value::try_new_object_async(
                collector,
                allocate_primitive_array_in_async(collector, &BaseType::Int, length).await?,
            )
            .await?
        }
        "long" => {
            Value::try_new_object_async(
                collector,
                allocate_primitive_array_in_async(collector, &BaseType::Long, length).await?,
            )
            .await?
        }
        "short" => {
            Value::try_new_object_async(
                collector,
                allocate_primitive_array_in_async(collector, &BaseType::Short, length).await?,
            )
            .await?
        }
        _ => {
            let loader = vm.class_loader().read().await.clone();
            let class = loader.array_class(&component, 1).await?;
            let class = thread.resolve_class(&class, false).await?;
            let reference =
                allocate_null_reference_array_in_async(collector, class, length).await?;
            Value::try_new_object_async(collector, reference).await?
        }
    };

    Ok(Some(array))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn test_multi_new_array_null_and_empty_dimensions() -> Result<()> {
        let (_vm, thread) = crate::test::thread().await?;
        let class = thread.class("java/lang/Object").await?;
        let parameters = Parameters::new(vec![Value::Object(None), Value::Object(None)]);
        assert!(multi_new_array(thread.clone(), parameters).await.is_err());
        assert!(
            create_multi_dimensional_array(&*thread, &class, &[])
                .await
                .is_err()
        );
        Ok(())
    }
}
