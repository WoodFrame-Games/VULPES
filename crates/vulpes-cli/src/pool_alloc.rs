//! Pooled global allocator (std-only): caches freed blocks in size classes as
//! intrusive linked lists, so repeated per-sample activation/gradient
//! allocations are reused resident instead of re-faulted from the OS each time.

use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::Mutex;

const MIN_CLASS: usize = 16;
const MAX_CLASS: usize = 1 << 24; // 16 MB max cached block class
const CLASSES: usize = 21; // 16 B .. 16 MB
const MAX_FREE_PER_CLASS: usize = 64;

struct PoolState {
    heads: [usize; CLASSES],
    counts: [u32; CLASSES],
}

static POOL: Mutex<PoolState> =
    Mutex::new(PoolState { heads: [0; CLASSES], counts: [0; CLASSES] });

#[inline]
fn class_of(size: usize, align: usize) -> Option<(usize, usize)> {
    if align > 16 || size == 0 || size > MAX_CLASS {
        return None;
    }
    let mut c = MIN_CLASS;
    let mut idx = 0usize;
    while c < size {
        c <<= 1;
        idx += 1;
    }
    Some((idx, c))
}

pub struct PoolAlloc;

unsafe impl GlobalAlloc for PoolAlloc {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        if let Some((idx, csize)) = class_of(layout.size(), layout.align()) {
            let mut st = POOL.lock().unwrap_or_else(|e| e.into_inner());
            let head = st.heads[idx];
            if head != 0 {
                st.heads[idx] = *(head as *const usize);
                st.counts[idx] -= 1;
                return head as *mut u8;
            }
            drop(st);
            return System.alloc(Layout::from_size_align_unchecked(csize, 16));
        }
        System.alloc(layout)
    }

    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        if let Some((idx, csize)) = class_of(layout.size(), layout.align()) {
            let p = self.alloc(layout);
            if !p.is_null() {
                std::ptr::write_bytes(p, 0, layout.size().min(csize));
            }
            return p;
        }
        System.alloc_zeroed(layout)
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        if let Some((idx, csize)) = class_of(layout.size(), layout.align()) {
            let mut st = POOL.lock().unwrap_or_else(|e| e.into_inner());
            if (st.counts[idx] as usize) < MAX_FREE_PER_CLASS {
                *(ptr as *mut usize) = st.heads[idx];
                st.heads[idx] = ptr as usize;
                st.counts[idx] += 1;
                return;
            }
            drop(st);
            System.dealloc(ptr, Layout::from_size_align_unchecked(csize, 16));
            return;
        }
        System.dealloc(ptr, layout)
    }
}
