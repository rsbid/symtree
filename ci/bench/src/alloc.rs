//! A counting global allocator.
//!
//! The benchmark needs to prove that a scalar prediction does not allocate and
//! that a batch allocates only its result vector. A multiclass prediction also
//! allocates one result vector, which the report shows. A wrapper around the system
//! allocator is enough; the counters are read outside the timed region.

use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::atomic::{AtomicU64, Ordering};

/// Counts allocation events and requested bytes since the last reset.
pub struct Counting;

static ALLOCATIONS: AtomicU64 = AtomicU64::new(0);
static BYTES: AtomicU64 = AtomicU64::new(0);

/// Allocation counters captured after an operation.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Snapshot {
    /// Number of allocation events (including reallocations).
    pub allocations: u64,
    /// Sum of the requested bytes.
    pub bytes: u64,
}

/// Runs an operation with the counters reset and returns its allocation cost.
pub fn measure<T>(operation: impl FnOnce() -> T) -> (T, Snapshot) {
    reset();
    let value = operation();
    (value, snapshot())
}

fn reset() {
    ALLOCATIONS.store(0, Ordering::Relaxed);
    BYTES.store(0, Ordering::Relaxed);
}

fn snapshot() -> Snapshot {
    Snapshot {
        allocations: ALLOCATIONS.load(Ordering::Relaxed),
        bytes: BYTES.load(Ordering::Relaxed),
    }
}

fn record(layout: Layout) {
    let _ = ALLOCATIONS.fetch_add(1, Ordering::Relaxed);
    let _ = BYTES.fetch_add(u64::try_from(layout.size()).unwrap_or(u64::MAX), Ordering::Relaxed);
}

// SAFETY: every method forwards to `System` with the same layout and only
// updates atomic counters. The counters do not allocate, so there is no
// recursion through the global allocator.
unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        record(layout);
        // SAFETY: `layout` came from the caller of the global allocator.
        unsafe { System.alloc(layout) }
    }

    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        record(layout);
        // SAFETY: `layout` came from the caller of the global allocator.
        unsafe { System.alloc_zeroed(layout) }
    }

    unsafe fn dealloc(&self, pointer: *mut u8, layout: Layout) {
        // SAFETY: the pointer and layout came from a matching allocation.
        unsafe { System.dealloc(pointer, layout) }
    }

    unsafe fn realloc(&self, pointer: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        let _ = ALLOCATIONS.fetch_add(1, Ordering::Relaxed);
        let _ = BYTES.fetch_add(u64::try_from(new_size).unwrap_or(u64::MAX), Ordering::Relaxed);
        // SAFETY: the pointer, layout and size are exactly the caller's.
        unsafe { System.realloc(pointer, layout, new_size) }
    }
}
