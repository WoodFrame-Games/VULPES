//! Read-only memory mapping of token files (Windows). On other platforms
//! `Dataset::load_ids` falls back to reading the file into a `Vec<u32>`.

#[cfg(windows)]
mod imp {
    use std::ffi::c_void;
    use std::fs::File;
    use std::io;
    use std::os::windows::io::AsRawHandle;
    use std::path::Path;
    use std::ptr;

    type Handle = *mut c_void;

    #[link(name = "kernel32")]
    extern "system" {
        fn CreateFileMappingW(
            h: Handle,
            sa: *mut c_void,
            protect: u32,
            max_high: u32,
            max_low: u32,
            name: *const u16,
        ) -> Handle;
        fn MapViewOfFile(
            mapping: Handle,
            access: u32,
            off_high: u32,
            off_low: u32,
            bytes: usize,
        ) -> *mut c_void;
        fn UnmapViewOfFile(addr: *const c_void) -> i32;
        fn CloseHandle(h: Handle) -> i32;
    }

    const PAGE_READONLY: u32 = 0x02;
    const FILE_MAP_READ: u32 = 0x0004;

    pub struct Mapping {
        ptr: *mut u8,
        len: usize,
        mapping: Handle,
        _file: File,
    }

    // Safety: the view is read-only and immutable for the lifetime of `Mapping`.
    unsafe impl Send for Mapping {}
    unsafe impl Sync for Mapping {}

    impl Mapping {
        pub fn open(path: &Path) -> io::Result<Self> {
            let file = File::open(path)?;
            let len = file.metadata()?.len() as usize;
            if len == 0 {
                return Ok(Self { ptr: ptr::null_mut(), len: 0, mapping: ptr::null_mut(), _file: file });
            }
            let h = file.as_raw_handle() as Handle;
            let mapping = unsafe { CreateFileMappingW(h, ptr::null_mut(), PAGE_READONLY, 0, 0, ptr::null()) };
            if mapping.is_null() {
                return Err(io::Error::last_os_error());
            }
            let ptr = unsafe { MapViewOfFile(mapping, FILE_MAP_READ, 0, 0, 0) } as *mut u8;
            if ptr.is_null() {
                let e = io::Error::last_os_error();
                unsafe { CloseHandle(mapping) };
                return Err(e);
            }
            Ok(Self { ptr, len, mapping, _file: file })
        }

        pub fn bytes(&self) -> &[u8] {
            if self.len == 0 {
                &[]
            } else {
                unsafe { std::slice::from_raw_parts(self.ptr, self.len) }
            }
        }

        pub fn len(&self) -> usize {
            self.len
        }

        pub fn is_empty(&self) -> bool {
            self.len == 0
        }
    }

    impl Drop for Mapping {
        fn drop(&mut self) {
            if !self.ptr.is_null() {
                unsafe { UnmapViewOfFile(self.ptr as *const c_void) };
            }
            if !self.mapping.is_null() {
                unsafe { CloseHandle(self.mapping) };
            }
        }
    }
}

#[cfg(windows)]
pub use imp::Mapping;
