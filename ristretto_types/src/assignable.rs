use crate::Result;
use crate::Thread;
use ristretto_classfile::JavaStr;
use ristretto_classloader::Class;
use std::sync::Arc;

/// Attempts a synchronous, allocation-free Java subtype check (`target.isAssignableFrom(other)`).
///
/// Returns `Some(result)` for all non-array classes, interfaces, primitive arrays, different-rank
/// arrays, and same-rank reference arrays whose base element classes are already resolved. Returns
/// `None` only when a same-rank reference array's base class has not been cached yet (callers fall
/// back to the async [`Assignable::is_assignable_from`] path).
#[must_use]
pub fn try_is_assignable_from_sync(target: &Class, other: &Class) -> Option<bool> {
    if std::ptr::eq(target, other) {
        return Some(true);
    }

    if target.is_primitive() || other.is_primitive() {
        return Some(target.name() == other.name());
    }

    let target_name = target.name();
    if target_name == "java/lang/Object" {
        return Some(true);
    }

    let target_is_array = target.is_array();
    let other_is_array = other.is_array();
    if other_is_array {
        if !target_is_array {
            return Some(matches!(
                target_name,
                "java/lang/Cloneable" | "java/io/Serializable"
            ));
        }
        let target_dims = target.array_dimensions();
        let other_dims = other.array_dimensions();
        if target_dims == other_dims {
            let other_name = other.name();
            let target_is_prim = !target_name.ends_with(';');
            let other_is_prim = !other_name.ends_with(';');
            if target_is_prim && other_is_prim {
                return Some(target_name == other_name);
            }
            if target_is_prim != other_is_prim {
                return Some(false);
            }
            let target_base = target.array_base_class()?;
            let other_base = other.array_base_class()?;
            return try_is_assignable_from_sync(target_base, other_base);
        }
        if target_dims < other_dims {
            return Some(matches!(
                target.array_base_element_type(),
                "java/lang/Object" | "java/lang/Cloneable" | "java/io/Serializable"
            ));
        }
        return Some(false);
    }

    if target_is_array {
        return Some(false);
    }

    // Both `target` and `other` are non-array, non-primitive reference types.
    // Walk `other`'s superclass chain first, then interfaces (matching `Assignable::is_assignable_from`).
    // If any traversed class has not yet had its superclass or interfaces linked by
    // `resolve_class`, return `None` so callers fall back to the async resolving path rather
    // than observing a false negative.
    fn checked_parent(cls: &Class) -> Option<Option<Arc<Class>>> {
        let parent = cls.parent().ok()?;
        if parent.is_none() && cls.class_file().super_class != 0 {
            return None;
        }
        Some(parent)
    }

    fn checked_interfaces(cls: &Class) -> Option<Vec<Arc<Class>>> {
        let ifaces = cls.interfaces().ok()?;
        if ifaces.len() < cls.class_file().interfaces.len() {
            return None;
        }
        Some(ifaces)
    }

    fn implements_interface(target: &Class, cls: &Class) -> Option<bool> {
        for iface in checked_interfaces(cls)? {
            if std::ptr::eq(target, iface.as_ref()) {
                return Some(true);
            }
            if implements_interface(target, &iface)? {
                return Some(true);
            }
        }
        Some(false)
    }

    if !target.is_interface() {
        let mut cursor = checked_parent(other)?;
        while let Some(parent) = cursor {
            if std::ptr::eq(target, parent.as_ref()) {
                return Some(true);
            }
            cursor = checked_parent(&parent)?;
        }
    }

    if implements_interface(target, other)? {
        return Some(true);
    }
    let mut cursor = checked_parent(other)?;
    while let Some(parent) = cursor {
        if implements_interface(target, &parent)? {
            return Some(true);
        }
        cursor = checked_parent(&parent)?;
    }
    Some(false)
}

/// Trait for checking type assignability between Java classes.
pub trait Assignable<T: Thread> {
    /// Returns true if the value can be assigned to the given type.
    ///
    /// # Errors
    /// Returns an error if the assignability check fails.
    fn is_assignable_from<'a>(
        &'a self,
        thread: &'a T,
        other: &'a Arc<Class>,
    ) -> crate::BoxFuture<'a, Result<bool>>;
}

impl<T: Thread + 'static> Assignable<T> for Arc<Class> {
    fn is_assignable_from<'a>(
        &'a self,
        thread: &'a T,
        other: &'a Arc<Class>,
    ) -> crate::BoxFuture<'a, Result<bool>> {
        let this = self.clone();
        let other = other.clone();
        Box::pin(async move {
            if Self::ptr_eq(&this, &other) {
                return Ok(true);
            }

            let self_name = this.name();
            if self_name == "java/lang/Object" {
                return Ok(true);
            }

            // Handle array types
            if other.is_array() && this.is_array() {
                let self_dimensions = this.array_dimensions();
                let other_dimensions = other.array_dimensions();

                if self_dimensions == other_dimensions {
                    let other_name = other.name();
                    let self_is_primitive = !self_name.ends_with(';');
                    let other_is_primitive = !other_name.ends_with(';');

                    if self_is_primitive && other_is_primitive {
                        return Ok(self_name == other_name);
                    }

                    if self_is_primitive != other_is_primitive {
                        return Ok(false);
                    }

                    // Equal ranks reduce to the reference base types. Keep the resolved
                    // definitions for hidden classes and classes from different loaders.
                    let target = reference_base(thread, &this).await?;
                    let source = reference_base(thread, &other).await?;
                    return target.is_assignable_from(thread, &source).await;
                } else if self_dimensions < other_dimensions {
                    // At the target's innermost dimension the source component is still an array.
                    return Ok(matches!(
                        this.array_base_element_type(),
                        "java/lang/Object" | "java/lang/Cloneable" | "java/io/Serializable"
                    ));
                }

                return Ok(false);
            }

            // Check inheritance hierarchy
            if let Some(parent) = other.parent()?
                && this.is_assignable_from(thread, &parent).await?
            {
                return Ok(true);
            }

            // Check interfaces
            for interface in other.interfaces()? {
                if this.is_assignable_from(thread, &interface).await? {
                    return Ok(true);
                }
            }

            Ok(false)
        })
    }
}

async fn reference_base<T: Thread + 'static>(thread: &T, array: &Arc<Class>) -> Result<Arc<Class>> {
    if let Some(base) = array.array_base_class() {
        return thread.resolve_class(base, false).await;
    }
    thread
        .load_referenced_class(
            array,
            &JavaStr::cow_from_str(array.array_base_element_type()),
        )
        .await
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_utils;
    use ristretto_classfile::JAVA_17;

    #[tokio::test]
    async fn test_assignable_identity_object_arrays_parents_and_interfaces() -> Result<()> {
        let vm = test_utils::MockVm::new(JAVA_17);
        let thread = test_utils::MockThread::new(vm);

        let object = thread.class("java/lang/Object").await?;
        let string = thread.class("java/lang/String").await?;
        assert!(string.is_assignable_from(&*thread, &string).await?);
        assert!(object.is_assignable_from(&*thread, &string).await?);

        let int_array = test_utils::class("[I", &[])?;
        let other_int_array = test_utils::class("[I", &[])?;
        let long_array = test_utils::class("[J", &[])?;
        assert!(
            int_array
                .is_assignable_from(&*thread, &other_int_array)
                .await?
        );
        assert!(!int_array.is_assignable_from(&*thread, &long_array).await?);

        let string_array = test_utils::class("[Ljava/lang/String;", &[])?;
        let object_array = test_utils::class("[Ljava/lang/Object;", &[])?;
        assert!(
            object_array
                .is_assignable_from(&*thread, &string_array)
                .await?
        );
        assert!(
            !int_array
                .is_assignable_from(&*thread, &string_array)
                .await?
        );

        let two_dimensional_string_array = test_utils::class("[[Ljava/lang/String;", &[])?;
        assert!(
            object_array
                .is_assignable_from(&*thread, &two_dimensional_string_array)
                .await?
        );
        assert!(
            !string_array
                .is_assignable_from(&*thread, &two_dimensional_string_array)
                .await?
        );

        let parent = test_utils::class("example/Parent", &[])?;
        let child = test_utils::class("example/Child", &[])?;
        child.set_parent(Some(parent.clone()))?;
        assert!(parent.is_assignable_from(&*thread, &child).await?);

        let interface = test_utils::class("example/Interface", &[])?;
        let implementation = test_utils::class("example/Implementation", &[])?;
        implementation.set_interfaces(vec![interface.clone()])?;
        assert!(
            interface
                .is_assignable_from(&*thread, &implementation)
                .await?
        );
        let unrelated_interface = test_utils::class("example/UnrelatedInterface", &[])?;
        let unrelated_implementation = test_utils::class("example/UnrelatedImplementation", &[])?;
        unrelated_implementation.set_interfaces(vec![unrelated_interface])?;
        assert!(
            !interface
                .is_assignable_from(&*thread, &unrelated_implementation)
                .await?
        );
        assert!(
            !implementation
                .is_assignable_from(&*thread, &interface)
                .await?
        );

        // Verify synchronous fast-path matches async `is_assignable_from` across all shapes.
        assert_eq!(try_is_assignable_from_sync(&string, &string), Some(true));
        assert_eq!(try_is_assignable_from_sync(&object, &string), Some(true));
        assert_eq!(try_is_assignable_from_sync(&int_array, &other_int_array), Some(true));
        assert_eq!(try_is_assignable_from_sync(&int_array, &long_array), Some(false));
        assert_eq!(try_is_assignable_from_sync(&int_array, &string_array), Some(false));
        assert_eq!(
            try_is_assignable_from_sync(&object_array, &two_dimensional_string_array),
            Some(true)
        );
        assert_eq!(
            try_is_assignable_from_sync(&string_array, &two_dimensional_string_array),
            Some(false)
        );
        assert_eq!(try_is_assignable_from_sync(&parent, &child), Some(true));
        assert_eq!(try_is_assignable_from_sync(&child, &parent), Some(false));
        assert_eq!(
            try_is_assignable_from_sync(&interface, &implementation),
            Some(true)
        );
        assert_eq!(
            try_is_assignable_from_sync(&interface, &unrelated_implementation),
            Some(false)
        );
        assert_eq!(
            try_is_assignable_from_sync(&implementation, &interface),
            Some(false)
        );
        Ok(())
    }
}
