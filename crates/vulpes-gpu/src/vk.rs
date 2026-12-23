//! Minimal Vulkan 1.0/1.1 compute wrapper. Loads `vulkan-1.dll` dynamically at
//! runtime (no build-time Vulkan SDK dependency) and exposes just enough for
//! storage-buffer compute dispatches: device, buffers (device-local + staging
//! upload/download), pipelines with push constants, and one recording command
//! buffer per submit.

use std::ffi::{c_char, c_void, CStr, CString};
use std::sync::Arc;

type VkResult = i32;
const VK_SUCCESS: VkResult = 0;

// ---- structure types (verified against vulkan_core.h) ----------------------
const ST_APPLICATION_INFO: u32 = 0;
const ST_INSTANCE_CREATE_INFO: u32 = 1;
const ST_DEVICE_QUEUE_CREATE_INFO: u32 = 2;
const ST_DEVICE_CREATE_INFO: u32 = 3;
const ST_SUBMIT_INFO: u32 = 4;
const ST_MEMORY_ALLOCATE_INFO: u32 = 5;
const ST_BUFFER_CREATE_INFO: u32 = 12;
const ST_SHADER_MODULE_CREATE_INFO: u32 = 16;
const ST_PIPELINE_SHADER_STAGE_CREATE_INFO: u32 = 18;
const ST_COMPUTE_PIPELINE_CREATE_INFO: u32 = 29;
const ST_PIPELINE_LAYOUT_CREATE_INFO: u32 = 30;
const ST_DESCRIPTOR_SET_LAYOUT_CREATE_INFO: u32 = 32;
const ST_DESCRIPTOR_POOL_CREATE_INFO: u32 = 33;
const ST_DESCRIPTOR_SET_ALLOCATE_INFO: u32 = 34;
const ST_WRITE_DESCRIPTOR_SET: u32 = 35;
const ST_COMMAND_POOL_CREATE_INFO: u32 = 39;
const ST_COMMAND_BUFFER_ALLOCATE_INFO: u32 = 40;
const ST_COMMAND_BUFFER_BEGIN_INFO: u32 = 42;
const ST_MEMORY_BARRIER: u32 = 46;

// usage / flags
const BUFFER_USAGE_TRANSFER_SRC: u32 = 1;
const BUFFER_USAGE_TRANSFER_DST: u32 = 2;
const BUFFER_USAGE_STORAGE: u32 = 0x20;
const SHARING_EXCLUSIVE: u32 = 0;
const MEMORY_PROPERTY_DEVICE_LOCAL: u32 = 1;
const MEMORY_PROPERTY_HOST_VISIBLE: u32 = 2;
const MEMORY_PROPERTY_HOST_COHERENT: u32 = 4;
const QUEUE_COMPUTE: u32 = 2;
const PIPELINE_BIND_POINT_COMPUTE: u32 = 1;
const SHADER_STAGE_COMPUTE: u32 = 0x20;
const DESCRIPTOR_TYPE_STORAGE_BUFFER: u32 = 7;
const PIPELINE_STAGE_COMPUTE: u32 = 0x800;
const ACCESS_SHADER_WRITE: u32 = 0x40;
const ACCESS_SHADER_READ: u32 = 0x20;
const COMMAND_POOL_RESET_COMMAND_BUFFER: u32 = 2;
const COMMAND_BUFFER_ONE_TIME_SUBMIT: u32 = 1;
const DESCRIPTOR_POOL_FREE_DESCRIPTOR_SET: u32 = 1;
const VK_WHOLE_SIZE: u64 = u64::MAX;
const MAX_BINDINGS: usize = 16;
const MAX_SETS: usize = 8192;

// ---- raw structs -----------------------------------------------------------
#[repr(C)]
struct ApplicationInfo {
    s_type: u32,
    p_next: *const c_void,
    p_application_name: *const c_char,
    application_version: u32,
    p_engine_name: *const c_char,
    engine_version: u32,
    api_version: u32,
}

#[repr(C)]
struct InstanceCreateInfo {
    s_type: u32,
    p_next: *const c_void,
    flags: u32,
    p_application_info: *const ApplicationInfo,
    enabled_layer_count: u32,
    pp_enabled_layer_names: *const *const c_char,
    enabled_extension_count: u32,
    pp_enabled_extension_names: *const *const c_char,
}

#[repr(C)]
struct DeviceQueueCreateInfo {
    s_type: u32,
    p_next: *const c_void,
    flags: u32,
    queue_family_index: u32,
    queue_count: u32,
    p_queue_priorities: *const f32,
}

#[repr(C)]
struct DeviceCreateInfo {
    s_type: u32,
    p_next: *const c_void,
    flags: u32,
    queue_create_info_count: u32,
    p_queue_create_infos: *const DeviceQueueCreateInfo,
    enabled_layer_count: u32,
    pp_enabled_layer_names: *const *const c_char,
    enabled_extension_count: u32,
    pp_enabled_extension_names: *const *const c_char,
    p_enabled_features: *const c_void,
}

#[repr(C)]
struct SubmitInfo {
    s_type: u32,
    p_next: *const c_void,
    wait_semaphore_count: u32,
    p_wait_semaphores: *const usize,
    p_wait_dst_stage_mask: *const u32,
    command_buffer_count: u32,
    p_command_buffers: *const usize,
    signal_semaphore_count: u32,
    p_signal_semaphores: *const usize,
}

#[repr(C)]
struct MemoryAllocateInfo {
    s_type: u32,
    p_next: *const c_void,
    allocation_size: u64,
    memory_type_index: u32,
}

#[repr(C)]
struct BufferCreateInfo {
    s_type: u32,
    p_next: *const c_void,
    flags: u32,
    size: u64,
    usage: u32,
    sharing_mode: u32,
    queue_family_index_count: u32,
    p_queue_family_indices: *const u32,
}

#[repr(C)]
#[derive(Default)]
pub struct MemoryRequirements {
    pub size: u64,
    pub alignment: u64,
    pub memory_type_bits: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct MemoryType {
    property_flags: u32,
    heap_index: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct MemoryHeap {
    size: u64,
    flags: u32,
}

#[repr(C)]
struct PhysicalDeviceMemoryProperties {
    memory_type_count: u32,
    memory_types: [MemoryType; 32],
    memory_heap_count: u32,
    memory_heaps: [MemoryHeap; 16],
}

#[repr(C)]
struct ShaderModuleCreateInfo {
    s_type: u32,
    p_next: *const c_void,
    flags: u32,
    code_size: usize,
    p_code: *const u32,
}

#[repr(C)]
struct PipelineShaderStageCreateInfo {
    s_type: u32,
    p_next: *const c_void,
    flags: u32,
    stage: u32,
    module: usize,
    p_name: *const c_char,
    p_specialization_info: *const c_void,
}

#[repr(C)]
struct ComputePipelineCreateInfo {
    s_type: u32,
    p_next: *const c_void,
    flags: u32,
    stage: PipelineShaderStageCreateInfo,
    layout: usize,
    base_pipeline_handle: usize,
    base_pipeline_index: i32,
}

#[repr(C)]
struct PushConstantRange {
    stage_flags: u32,
    offset: u32,
    size: u32,
}

#[repr(C)]
struct PipelineLayoutCreateInfo {
    s_type: u32,
    p_next: *const c_void,
    flags: u32,
    set_layout_count: u32,
    p_set_layouts: *const usize,
    push_constant_range_count: u32,
    p_push_constant_ranges: *const PushConstantRange,
}

#[repr(C)]
struct DescriptorSetLayoutBinding {
    binding: u32,
    descriptor_type: u32,
    descriptor_count: u32,
    stage_flags: u32,
    p_immutable_samplers: *const c_void,
}

#[repr(C)]
struct DescriptorSetLayoutCreateInfo {
    s_type: u32,
    p_next: *const c_void,
    flags: u32,
    binding_count: u32,
    p_bindings: *const DescriptorSetLayoutBinding,
}

#[repr(C)]
struct DescriptorPoolSize {
    ty: u32,
    descriptor_count: u32,
}

#[repr(C)]
struct DescriptorPoolCreateInfo {
    s_type: u32,
    p_next: *const c_void,
    flags: u32,
    max_sets: u32,
    pool_size_count: u32,
    p_pool_sizes: *const DescriptorPoolSize,
}

#[repr(C)]
struct DescriptorSetAllocateInfo {
    s_type: u32,
    p_next: *const c_void,
    descriptor_pool: usize,
    descriptor_set_count: u32,
    p_set_layouts: *const usize,
}

#[repr(C)]
struct DescriptorBufferInfo {
    buffer: usize,
    offset: u64,
    range: u64,
}

#[repr(C)]
struct WriteDescriptorSet {
    s_type: u32,
    p_next: *const c_void,
    dst_set: usize,
    dst_binding: u32,
    dst_array_element: u32,
    descriptor_count: u32,
    descriptor_type: u32,
    p_image_info: *const c_void,
    p_buffer_info: *const DescriptorBufferInfo,
    p_texel_buffer_view: *const c_void,
}

#[repr(C)]
struct CommandPoolCreateInfo {
    s_type: u32,
    p_next: *const c_void,
    flags: u32,
    queue_family_index: u32,
}

#[repr(C)]
struct CommandBufferAllocateInfo {
    s_type: u32,
    p_next: *const c_void,
    command_pool: usize,
    level: u32,
    command_buffer_count: u32,
}

#[repr(C)]
struct CommandBufferBeginInfo {
    s_type: u32,
    p_next: *const c_void,
    flags: u32,
    p_inheritance_info: *const c_void,
}

#[repr(C)]
struct MemoryBarrier {
    s_type: u32,
    p_next: *const c_void,
    src_access_mask: u32,
    dst_access_mask: u32,
}

#[repr(C)]
struct BufferCopy {
    src_offset: u64,
    dst_offset: u64,
    size: u64,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct ExtensionProperties {
    extension_name: [c_char; 256],
    spec_version: u32,
}

#[repr(C)]
struct PhysicalDeviceFeatures2 {
    s_type: u32,
    p_next: *const c_void,
    features: [u32; 56],
}

#[repr(C)]
struct PhysicalDeviceShaderFloat16Int8Features {
    s_type: u32,
    p_next: *const c_void,
    shader_float16: u32,
    shader_int8: u32,
}

#[repr(C)]
struct PhysicalDevice16BitStorageFeatures {
    s_type: u32,
    p_next: *const c_void,
    storage_buffer_16bit_access: u32,
    uniform_and_storage_buffer_16bit_access: u32,
    storage_push_constant_16: u32,
    storage_input_output_16: u32,
}

#[repr(C)]
struct PhysicalDeviceCooperativeMatrixFeaturesKHR {
    s_type: u32,
    p_next: *const c_void,
    cooperative_matrix: u32,
    cooperative_matrix_robust_buffer_access: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct QueueFamilyProperties {
    queue_flags: u32,
    queue_count: u32,
    timestamp_valid_bits: u32,
    min_image_transfer_granularity: [u32; 3],
}

// ---- function pointers -----------------------------------------------------
macro_rules! pfn {
    ($name:ident, ($($arg:ty),*) => $ret:ty) => {
        type $name = unsafe extern "system" fn($($arg),*) -> $ret;
    };
}

pfn!(PfnCreateInstance, (*const InstanceCreateInfo, *const c_void, *mut usize) => VkResult);
pfn!(PfnDestroyInstance, (usize, *const c_void) => ());
pfn!(PfnEnumeratePhysicalDevices, (usize, *mut u32, *mut usize) => VkResult);
pfn!(PfnEnumerateDeviceExtensionProperties, (usize, *const c_char, *mut u32, *mut ExtensionProperties) => VkResult);
pfn!(PfnGetPhysicalDeviceQueueFamilyProperties, (usize, *mut u32, *mut QueueFamilyProperties) => ());
pfn!(PfnGetPhysicalDeviceMemoryProperties, (usize, *mut PhysicalDeviceMemoryProperties) => ());
pfn!(PfnGetPhysicalDeviceProperties, (usize, *mut u8) => ());
pfn!(PfnCreateDevice, (usize, *const DeviceCreateInfo, *const c_void, *mut usize) => VkResult);
pfn!(PfnDestroyDevice, (usize, *const c_void) => ());
pfn!(PfnGetDeviceQueue, (usize, u32, u32, *mut usize) => ());
pfn!(PfnDeviceWaitIdle, (usize) => VkResult);
pfn!(PfnQueueSubmit, (usize, u32, *const SubmitInfo, usize) => VkResult);
pfn!(PfnQueueWaitIdle, (usize) => VkResult);
pfn!(PfnCreateBuffer, (usize, *const BufferCreateInfo, *const c_void, *mut usize) => VkResult);
pfn!(PfnDestroyBuffer, (usize, usize, *const c_void) => ());
pfn!(PfnGetBufferMemoryRequirements, (usize, usize, *mut MemoryRequirements) => ());
pfn!(PfnAllocateMemory, (usize, *const MemoryAllocateInfo, *const c_void, *mut usize) => VkResult);
pfn!(PfnFreeMemory, (usize, usize, *const c_void) => ());
pfn!(PfnBindBufferMemory, (usize, usize, usize, u64) => VkResult);
pfn!(PfnMapMemory, (usize, usize, u64, u64, u32, *mut *mut c_void) => VkResult);
pfn!(PfnUnmapMemory, (usize, usize) => ());
pfn!(PfnCreateShaderModule, (usize, *const ShaderModuleCreateInfo, *const c_void, *mut usize) => VkResult);
pfn!(PfnDestroyShaderModule, (usize, usize, *const c_void) => ());
pfn!(PfnCreateDescriptorSetLayout, (usize, *const DescriptorSetLayoutCreateInfo, *const c_void, *mut usize) => VkResult);
pfn!(PfnDestroyDescriptorSetLayout, (usize, usize, *const c_void) => ());
pfn!(PfnCreateDescriptorPool, (usize, *const DescriptorPoolCreateInfo, *const c_void, *mut usize) => VkResult);
pfn!(PfnDestroyDescriptorPool, (usize, usize, *const c_void) => ());
pfn!(PfnAllocateDescriptorSets, (usize, *const DescriptorSetAllocateInfo, *mut usize) => VkResult);
pfn!(PfnResetDescriptorPool, (usize, usize, u32) => VkResult);
pfn!(PfnUpdateDescriptorSets, (usize, u32, *const WriteDescriptorSet, u32, *const c_void) => ());
pfn!(PfnCreatePipelineLayout, (usize, *const PipelineLayoutCreateInfo, *const c_void, *mut usize) => VkResult);
pfn!(PfnDestroyPipelineLayout, (usize, usize, *const c_void) => ());
pfn!(PfnCreateComputePipelines, (usize, usize, u32, *const ComputePipelineCreateInfo, *const c_void, *mut usize) => VkResult);
pfn!(PfnDestroyPipeline, (usize, usize, *const c_void) => ());
pfn!(PfnCreateCommandPool, (usize, *const CommandPoolCreateInfo, *const c_void, *mut usize) => VkResult);
pfn!(PfnDestroyCommandPool, (usize, usize, *const c_void) => ());
pfn!(PfnAllocateCommandBuffers, (usize, *const CommandBufferAllocateInfo, *mut usize) => VkResult);
pfn!(PfnResetCommandBuffer, (usize, u32) => VkResult);
pfn!(PfnBeginCommandBuffer, (usize, *const CommandBufferBeginInfo) => VkResult);
pfn!(PfnEndCommandBuffer, (usize) => VkResult);
pfn!(PfnCmdBindPipeline, (usize, u32, usize) => ());
pfn!(PfnCmdBindDescriptorSets, (usize, u32, usize, u32, u32, *const usize, u32, *const u32) => ());
pfn!(PfnCmdPushConstants, (usize, usize, u32, u32, u32, *const c_void) => ());
pfn!(PfnCmdDispatch, (usize, u32, u32, u32) => ());
pfn!(PfnCmdCopyBuffer, (usize, usize, usize, u32, *const BufferCopy) => ());
pfn!(PfnCmdFillBuffer, (usize, usize, u64, u64, u32) => ());
pfn!(PfnCmdPipelineBarrier, (usize, u32, u32, u32, u32, *const MemoryBarrier, u32, *const c_void, u32, *const c_void) => ());

extern "system" {
    fn LoadLibraryW(name: *const u16) -> *mut c_void;
    fn GetProcAddress(lib: *mut c_void, name: *const c_char) -> *const c_void;
}

struct Fns {
    create_instance: PfnCreateInstance,
    destroy_instance: PfnDestroyInstance,
    enumerate_physical_devices: PfnEnumeratePhysicalDevices,
    enumerate_device_extensions: PfnEnumerateDeviceExtensionProperties,
    get_queue_family_properties: PfnGetPhysicalDeviceQueueFamilyProperties,
    get_memory_properties: PfnGetPhysicalDeviceMemoryProperties,
    get_properties: PfnGetPhysicalDeviceProperties,
    create_device: PfnCreateDevice,
    destroy_device: PfnDestroyDevice,
    get_device_queue: PfnGetDeviceQueue,
    device_wait_idle: PfnDeviceWaitIdle,
    queue_submit: PfnQueueSubmit,
    queue_wait_idle: PfnQueueWaitIdle,
    create_buffer: PfnCreateBuffer,
    destroy_buffer: PfnDestroyBuffer,
    get_buffer_memory_requirements: PfnGetBufferMemoryRequirements,
    allocate_memory: PfnAllocateMemory,
    free_memory: PfnFreeMemory,
    bind_buffer_memory: PfnBindBufferMemory,
    map_memory: PfnMapMemory,
    unmap_memory: PfnUnmapMemory,
    create_shader_module: PfnCreateShaderModule,
    destroy_shader_module: PfnDestroyShaderModule,
    create_descriptor_set_layout: PfnCreateDescriptorSetLayout,
    destroy_descriptor_set_layout: PfnDestroyDescriptorSetLayout,
    create_descriptor_pool: PfnCreateDescriptorPool,
    destroy_descriptor_pool: PfnDestroyDescriptorPool,
    allocate_descriptor_sets: PfnAllocateDescriptorSets,
    reset_descriptor_pool: PfnResetDescriptorPool,
    update_descriptor_sets: PfnUpdateDescriptorSets,
    create_pipeline_layout: PfnCreatePipelineLayout,
    destroy_pipeline_layout: PfnDestroyPipelineLayout,
    create_compute_pipelines: PfnCreateComputePipelines,
    destroy_pipeline: PfnDestroyPipeline,
    create_command_pool: PfnCreateCommandPool,
    destroy_command_pool: PfnDestroyCommandPool,
    allocate_command_buffers: PfnAllocateCommandBuffers,
    reset_command_buffer: PfnResetCommandBuffer,
    begin_command_buffer: PfnBeginCommandBuffer,
    end_command_buffer: PfnEndCommandBuffer,
    cmd_bind_pipeline: PfnCmdBindPipeline,
    cmd_bind_descriptor_sets: PfnCmdBindDescriptorSets,
    cmd_push_constants: PfnCmdPushConstants,
    cmd_dispatch: PfnCmdDispatch,
    cmd_copy_buffer: PfnCmdCopyBuffer,
    cmd_fill_buffer: PfnCmdFillBuffer,
    cmd_pipeline_barrier: PfnCmdPipelineBarrier,
}

unsafe fn load_sym<T: Copy>(lib: *mut c_void, name: &str) -> Result<T, String> {
    let c = CString::new(name).unwrap();
    let p = GetProcAddress(lib, c.as_ptr());
    if p.is_null() {
        return Err(format!("vulkan: symbol {} not found", name));
    }
    let mut out = std::mem::MaybeUninit::<T>::uninit();
    std::ptr::copy_nonoverlapping(&p as *const *const c_void as *const u8, out.as_mut_ptr() as *mut u8, std::mem::size_of::<T>());
    Ok(out.assume_init())
}

impl Fns {
    unsafe fn load(lib: *mut c_void) -> Result<Fns, String> {
        Ok(Fns {
            create_instance: load_sym(lib, "vkCreateInstance")?,
            destroy_instance: load_sym(lib, "vkDestroyInstance")?,
            enumerate_physical_devices: load_sym(lib, "vkEnumeratePhysicalDevices")?,
            enumerate_device_extensions: load_sym(lib, "vkEnumerateDeviceExtensionProperties")?,
            get_queue_family_properties: load_sym(lib, "vkGetPhysicalDeviceQueueFamilyProperties")?,
            get_memory_properties: load_sym(lib, "vkGetPhysicalDeviceMemoryProperties")?,
            get_properties: load_sym(lib, "vkGetPhysicalDeviceProperties")?,
            create_device: load_sym(lib, "vkCreateDevice")?,
            destroy_device: load_sym(lib, "vkDestroyDevice")?,
            get_device_queue: load_sym(lib, "vkGetDeviceQueue")?,
            device_wait_idle: load_sym(lib, "vkDeviceWaitIdle")?,
            queue_submit: load_sym(lib, "vkQueueSubmit")?,
            queue_wait_idle: load_sym(lib, "vkQueueWaitIdle")?,
            create_buffer: load_sym(lib, "vkCreateBuffer")?,
            destroy_buffer: load_sym(lib, "vkDestroyBuffer")?,
            get_buffer_memory_requirements: load_sym(lib, "vkGetBufferMemoryRequirements")?,
            allocate_memory: load_sym(lib, "vkAllocateMemory")?,
            free_memory: load_sym(lib, "vkFreeMemory")?,
            bind_buffer_memory: load_sym(lib, "vkBindBufferMemory")?,
            map_memory: load_sym(lib, "vkMapMemory")?,
            unmap_memory: load_sym(lib, "vkUnmapMemory")?,
            create_shader_module: load_sym(lib, "vkCreateShaderModule")?,
            destroy_shader_module: load_sym(lib, "vkDestroyShaderModule")?,
            create_descriptor_set_layout: load_sym(lib, "vkCreateDescriptorSetLayout")?,
            destroy_descriptor_set_layout: load_sym(lib, "vkDestroyDescriptorSetLayout")?,
            create_descriptor_pool: load_sym(lib, "vkCreateDescriptorPool")?,
            destroy_descriptor_pool: load_sym(lib, "vkDestroyDescriptorPool")?,
            allocate_descriptor_sets: load_sym(lib, "vkAllocateDescriptorSets")?,
            reset_descriptor_pool: load_sym(lib, "vkResetDescriptorPool")?,
            update_descriptor_sets: load_sym(lib, "vkUpdateDescriptorSets")?,
            create_pipeline_layout: load_sym(lib, "vkCreatePipelineLayout")?,
            destroy_pipeline_layout: load_sym(lib, "vkDestroyPipelineLayout")?,
            create_compute_pipelines: load_sym(lib, "vkCreateComputePipelines")?,
            destroy_pipeline: load_sym(lib, "vkDestroyPipeline")?,
            create_command_pool: load_sym(lib, "vkCreateCommandPool")?,
            destroy_command_pool: load_sym(lib, "vkDestroyCommandPool")?,
            allocate_command_buffers: load_sym(lib, "vkAllocateCommandBuffers")?,
            reset_command_buffer: load_sym(lib, "vkResetCommandBuffer")?,
            begin_command_buffer: load_sym(lib, "vkBeginCommandBuffer")?,
            end_command_buffer: load_sym(lib, "vkEndCommandBuffer")?,
            cmd_bind_pipeline: load_sym(lib, "vkCmdBindPipeline")?,
            cmd_bind_descriptor_sets: load_sym(lib, "vkCmdBindDescriptorSets")?,
            cmd_push_constants: load_sym(lib, "vkCmdPushConstants")?,
            cmd_dispatch: load_sym(lib, "vkCmdDispatch")?,
            cmd_copy_buffer: load_sym(lib, "vkCmdCopyBuffer")?,
            cmd_fill_buffer: load_sym(lib, "vkCmdFillBuffer")?,
            cmd_pipeline_barrier: load_sym(lib, "vkCmdPipelineBarrier")?,
        })
    }
}

struct Inner {
    lib: *mut c_void,
    fns: Fns,
    instance: usize,
    physical: usize,
    device: usize,
    queue: usize,
    queue_family: u32,
    mem_props: PhysicalDeviceMemoryProperties,
    device_local_type: u32,
    host_visible_type: u32,
    device_name: String,
    coop: bool,
}

unsafe impl Send for Inner {}
unsafe impl Sync for Inner {}

impl Drop for Inner {
    fn drop(&mut self) {
        unsafe {
            (self.fns.device_wait_idle)(self.device);
            (self.fns.destroy_device)(self.device, std::ptr::null());
            (self.fns.destroy_instance)(self.instance, std::ptr::null());
        }
    }
}

pub struct Buffer {
    inner: Arc<Inner>,
    handle: usize,
    memory: usize,
    pub size_bytes: u64,
}

impl Buffer {
    pub fn handle(&self) -> usize {
        self.handle
    }
    pub fn raw(&self) -> (usize, usize) {
        (self.handle, self.memory)
    }
    pub fn len_f32(&self) -> usize {
        (self.size_bytes / 4) as usize
    }
}

impl Drop for Buffer {
    fn drop(&mut self) {
        unsafe {
            let i = &self.inner;
            (i.fns.destroy_buffer)(i.device, self.handle, std::ptr::null());
            (i.fns.free_memory)(i.device, self.memory, std::ptr::null());
        }
    }
}

pub struct Pipeline {
    inner: Arc<Inner>,
    handle: usize,
    layout: usize,
}

impl Pipeline {
    pub fn raw_handle(&self) -> usize {
        self.handle
    }
}

impl Drop for Pipeline {
    fn drop(&mut self) {
        unsafe {
            (self.inner.fns.destroy_pipeline)(self.inner.device, self.handle, std::ptr::null());
            (self.inner.fns.destroy_pipeline_layout)(self.inner.device, self.layout, std::ptr::null());
        }
    }
}

pub struct Gpu {
    inner: Arc<Inner>,
    cmd_pool: usize,
    cmd: usize,
    desc_pool: usize,
    desc_layout: usize,
    recording: bool,
    /// Debug: submit + wait after every dispatch (finds the failing kernel).
    debug_sync: usize,
    /// Host-visible staging buffers referenced by recorded copies; freed on submit.
    pending_staging: Vec<Buffer>,
    pub dispatches_total: u64,
}

fn mem_type_index(bits: u32, props: &PhysicalDeviceMemoryProperties, want: u32, avoid: u32) -> Option<u32> {
    let mut fallback = None;
    for i in 0..props.memory_type_count as usize {
        let flags = props.memory_types[i].property_flags;
        if bits & (1 << i) == 0 {
            continue;
        }
        if flags & want == want && flags & avoid == 0 {
            return Some(i as u32);
        }
        if fallback.is_none() && flags & want == want {
            fallback = Some(i as u32);
        }
    }
    fallback
}

impl Gpu {
    /// Creates a compute device (prefers a discrete GPU).
    pub fn new() -> Result<Gpu, String> {
        unsafe {
            let lib_name: Vec<u16> = "vulkan-1.dll".encode_utf16().chain(std::iter::once(0)).collect();
            let lib = LoadLibraryW(lib_name.as_ptr());
            if lib.is_null() {
                return Err("vulkan-1.dll not found".into());
            }
            let fns = Fns::load(lib)?;

            let app_name = CString::new("vulpes").unwrap();
            let app = ApplicationInfo {
                s_type: ST_APPLICATION_INFO,
                p_next: std::ptr::null(),
                p_application_name: app_name.as_ptr(),
                application_version: 1,
                p_engine_name: app_name.as_ptr(),
                engine_version: 1,
                api_version: (1 << 22) | (3 << 12), // Vulkan 1.3 (cooperative matrix SPIR-V)
            };
            let ici = InstanceCreateInfo {
                s_type: ST_INSTANCE_CREATE_INFO,
                p_next: std::ptr::null(),
                flags: 0,
                p_application_info: &app,
                enabled_layer_count: 0,
                pp_enabled_layer_names: std::ptr::null(),
                enabled_extension_count: 0,
                pp_enabled_extension_names: std::ptr::null(),
            };
            let mut instance = 0usize;
            let r = (fns.create_instance)(&ici, std::ptr::null(), &mut instance);
            if r != VK_SUCCESS {
                return Err(format!("vkCreateInstance failed: {}", r));
            }

            let mut count = 0u32;
            let r = (fns.enumerate_physical_devices)(instance, &mut count, std::ptr::null_mut());
            if r != VK_SUCCESS || count == 0 {
                (fns.destroy_instance)(instance, std::ptr::null());
                return Err(format!("no Vulkan physical devices (result {}, count {})", r, count));
            }
            let mut phys_devs = vec![0usize; count as usize];
            (fns.enumerate_physical_devices)(instance, &mut count, phys_devs.as_mut_ptr());

            // Pick the best device with a compute queue (discrete GPU preferred).
            let mut chosen: Option<(usize, u32, String, PhysicalDeviceMemoryProperties)> = None;
            let mut best_score = -1i32;
            for &pd in &phys_devs {
                let mut n = 0u32;
                (fns.get_queue_family_properties)(pd, &mut n, std::ptr::null_mut());
                let mut qf = vec![QueueFamilyProperties::default(); n as usize];
                (fns.get_queue_family_properties)(pd, &mut n, qf.as_mut_ptr());
                let qidx = qf.iter().position(|q| q.queue_flags & QUEUE_COMPUTE != 0 && q.queue_count > 0);
                let Some(qidx) = qidx else { continue };
                let mut raw = [0u8; 1024];
                (fns.get_properties)(pd, raw.as_mut_ptr());
                // deviceType at offset 16, deviceName char[256] at offset 20
                let dtype = u32::from_ne_bytes(raw[16..20].try_into().unwrap());
                let name_bytes = &raw[20..276];
                let end = name_bytes.iter().position(|&b| b == 0).unwrap_or(name_bytes.len());
                let name = String::from_utf8_lossy(&name_bytes[..end]).into_owned();
                let mut mp: PhysicalDeviceMemoryProperties = std::mem::zeroed();
                (fns.get_memory_properties)(pd, &mut mp);
                let score = if dtype == 2 { 2 } else { 1 }; // VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU
                if score > best_score {
                    best_score = score;
                    chosen = Some((pd, qidx as u32, name, mp));
                }
            }
            let Some((physical, queue_family, device_name, mem_props)) = chosen else {
                (fns.destroy_instance)(instance, std::ptr::null());
                return Err("no Vulkan device with a compute queue".into());
            };

            let prio = 1.0f32;
            let dqci = DeviceQueueCreateInfo {
                s_type: ST_DEVICE_QUEUE_CREATE_INFO,
                p_next: std::ptr::null(),
                flags: 0,
                queue_family_index: queue_family,
                queue_count: 1,
                p_queue_priorities: &prio,
            };
            // Enable cooperative matrix + fp16 arithmetic if the device exposes them.
            let mut ext_count = 0u32;
            let mut have_coop = false;
            if (fns.enumerate_device_extensions)(physical, std::ptr::null(), &mut ext_count, std::ptr::null_mut()) == VK_SUCCESS && ext_count > 0 {
                let mut exts = vec![ExtensionProperties { extension_name: [0; 256], spec_version: 0 }; ext_count as usize];
                if (fns.enumerate_device_extensions)(physical, std::ptr::null(), &mut ext_count, exts.as_mut_ptr()) == VK_SUCCESS {
                    let has = |name: &str| exts.iter().any(|e| {
                        let bytes: Vec<u8> = e.extension_name.iter().take_while(|&&c| c != 0).map(|&c| c as u8).collect();
                        bytes == name.as_bytes()
                    });
                    have_coop = has("VK_KHR_cooperative_matrix") && has("VK_KHR_shader_float16_int8");
                }
            }
            let ext_names: [CString; 2] = [
                CString::new("VK_KHR_shader_float16_int8").unwrap(),
                CString::new("VK_KHR_cooperative_matrix").unwrap(),
            ];
            let ext_ptrs: [*const c_char; 2] = [ext_names[0].as_ptr(), ext_names[1].as_ptr()];
            let storage16_feat = PhysicalDevice16BitStorageFeatures {
                s_type: 1000083000,
                p_next: std::ptr::null(),
                storage_buffer_16bit_access: 1,
                uniform_and_storage_buffer_16bit_access: 0,
                storage_push_constant_16: 0,
                storage_input_output_16: 0,
            };
            let f16_feat = PhysicalDeviceShaderFloat16Int8Features {
                s_type: 1000082000,
                p_next: &storage16_feat as *const _ as *const c_void,
                shader_float16: 1,
                shader_int8: 0,
            };
            let coop_feat = PhysicalDeviceCooperativeMatrixFeaturesKHR {
                s_type: 1000506000,
                p_next: &f16_feat as *const _ as *const c_void,
                cooperative_matrix: 1,
                cooperative_matrix_robust_buffer_access: 0,
            };
            let features2 = PhysicalDeviceFeatures2 {
                s_type: 1000059000,
                p_next: &coop_feat as *const _ as *const c_void,
                features: [0; 56],
            };
            let make_dci = |coop: bool| DeviceCreateInfo {
                s_type: ST_DEVICE_CREATE_INFO,
                p_next: if coop { &features2 as *const _ as *const c_void } else { std::ptr::null() },
                flags: 0,
                queue_create_info_count: 1,
                p_queue_create_infos: &dqci,
                enabled_layer_count: 0,
                pp_enabled_layer_names: std::ptr::null(),
                enabled_extension_count: if coop { 2 } else { 0 },
                pp_enabled_extension_names: if coop { ext_ptrs.as_ptr() } else { std::ptr::null() },
                p_enabled_features: std::ptr::null(),
            };
            let mut device = 0usize;
            let mut coop = false;
            let mut r = VK_SUCCESS;
            let dbg = std::env::var("VULPES_VK_DEBUG").is_ok();
            if have_coop {
                let dci = make_dci(true);
                r = (fns.create_device)(physical, &dci, std::ptr::null(), &mut device);
                if dbg { eprintln!("[vk] create_device(coop) -> {} device={}", r, device); }
                if r == VK_SUCCESS {
                    coop = true;
                }
            } else if dbg {
                eprintln!("[vk] cooperative matrix extensions not found (ext_count={})", ext_count);
            }
            if !coop {
                let dci = make_dci(false);
                r = (fns.create_device)(physical, &dci, std::ptr::null(), &mut device);
            }
            if r != VK_SUCCESS || device == 0 {
                (fns.destroy_instance)(instance, std::ptr::null());
                return Err(format!("vkCreateDevice failed: {}", r));
            }
            let mut queue = 0usize;
            (fns.get_device_queue)(device, queue_family, 0, &mut queue);

            // Find memory types: device-local (prefer not host-visible) and host-visible coherent.
            let mut device_local_type = None;
            for i in 0..mem_props.memory_type_count as usize {
                let flags = mem_props.memory_types[i].property_flags;
                if flags & MEMORY_PROPERTY_DEVICE_LOCAL != 0 && flags & MEMORY_PROPERTY_HOST_VISIBLE == 0 {
                    device_local_type = Some(i as u32);
                    break;
                }
            }
            let device_local_type = device_local_type.unwrap_or(0);
            let mut host_visible_type = None;
            for i in 0..mem_props.memory_type_count as usize {
                let flags = mem_props.memory_types[i].property_flags;
                if flags & (MEMORY_PROPERTY_HOST_VISIBLE | MEMORY_PROPERTY_HOST_COHERENT)
                    == (MEMORY_PROPERTY_HOST_VISIBLE | MEMORY_PROPERTY_HOST_COHERENT)
                {
                    host_visible_type = Some(i as u32);
                    break;
                }
            }
            let host_visible_type = host_visible_type.ok_or_else(|| "no host-visible memory type".to_string())?;

            let inner = Arc::new(Inner {
                lib,
                fns,
                instance,
                physical,
                device,
                queue,
                queue_family,
                mem_props,
                device_local_type,
                host_visible_type,
                device_name,
                coop,
            });

            // Command pool + one command buffer.
            let cpci = CommandPoolCreateInfo {
                s_type: ST_COMMAND_POOL_CREATE_INFO,
                p_next: std::ptr::null(),
                flags: COMMAND_POOL_RESET_COMMAND_BUFFER,
                queue_family_index: queue_family,
            };
            let mut cmd_pool = 0usize;
            let r = (inner.fns.create_command_pool)(device, &cpci, std::ptr::null(), &mut cmd_pool);
            if r != VK_SUCCESS {
                return Err(format!("vkCreateCommandPool failed: {}", r));
            }
            let cbai = CommandBufferAllocateInfo {
                s_type: ST_COMMAND_BUFFER_ALLOCATE_INFO,
                p_next: std::ptr::null(),
                command_pool: cmd_pool,
                level: 0,
                command_buffer_count: 1,
            };
            let mut cmd = 0usize;
            let r = (inner.fns.allocate_command_buffers)(device, &cbai, &mut cmd);
            if r != VK_SUCCESS {
                return Err(format!("vkAllocateCommandBuffers failed: {}", r));
            }

            // Shared descriptor set layout: 16 storage buffers, compute stage.
            let bindings: [DescriptorSetLayoutBinding; MAX_BINDINGS] = std::array::from_fn(|i| DescriptorSetLayoutBinding {
                binding: i as u32,
                descriptor_type: DESCRIPTOR_TYPE_STORAGE_BUFFER,
                descriptor_count: 1,
                stage_flags: SHADER_STAGE_COMPUTE,
                p_immutable_samplers: std::ptr::null(),
            });
            let dslci = DescriptorSetLayoutCreateInfo {
                s_type: ST_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
                p_next: std::ptr::null(),
                flags: 0,
                binding_count: MAX_BINDINGS as u32,
                p_bindings: bindings.as_ptr(),
            };
            let mut desc_layout = 0usize;
            let r = (inner.fns.create_descriptor_set_layout)(device, &dslci, std::ptr::null(), &mut desc_layout);
            if r != VK_SUCCESS {
                return Err(format!("vkCreateDescriptorSetLayout failed: {}", r));
            }

            let pool_size = DescriptorPoolSize {
                ty: DESCRIPTOR_TYPE_STORAGE_BUFFER,
                descriptor_count: (MAX_BINDINGS * MAX_SETS) as u32,
            };
            let dpci = DescriptorPoolCreateInfo {
                s_type: ST_DESCRIPTOR_POOL_CREATE_INFO,
                p_next: std::ptr::null(),
                flags: DESCRIPTOR_POOL_FREE_DESCRIPTOR_SET,
                max_sets: MAX_SETS as u32,
                pool_size_count: 1,
                p_pool_sizes: &pool_size,
            };
            let mut desc_pool = 0usize;
            let r = (inner.fns.create_descriptor_pool)(device, &dpci, std::ptr::null(), &mut desc_pool);
            if r != VK_SUCCESS {
                return Err(format!("vkCreateDescriptorPool failed: {}", r));
            }

            Ok(Gpu {
                inner,
                cmd_pool,
                cmd,
                desc_pool,
                desc_layout,
                recording: false,
                debug_sync: std::env::var("VULPES_VK_SYNC").ok().and_then(|v| v.parse::<usize>().ok()).unwrap_or(0),
                pending_staging: Vec::new(),
                dispatches_total: 0,
            })
        }
    }

    pub fn name(&self) -> &str {
        &self.inner.device_name
    }

    /// True if VK_KHR_cooperative_matrix + fp16 arithmetic are enabled.
    pub fn has_coop(&self) -> bool {
        self.inner.coop
    }
    pub fn raw_cmd(&self) -> usize {
        self.cmd
    }
    pub fn raw_device(&self) -> usize {
        self.inner.device
    }

    fn check(&self, r: VkResult, what: &str) -> Result<(), String> {
        if r == VK_SUCCESS {
            Ok(())
        } else {
            Err(format!("{} failed: VkResult {}", what, r))
        }
    }

    /// Allocates a device-local storage buffer (size rounded up to 4 bytes).
    pub fn alloc(&self, size_bytes: usize) -> Result<Buffer, String> {
        let size = ((size_bytes.max(4) + 3) / 4 * 4) as u64;
        unsafe {
            let i = &self.inner;
            let bci = BufferCreateInfo {
                s_type: ST_BUFFER_CREATE_INFO,
                p_next: std::ptr::null(),
                flags: 0,
                size,
                usage: BUFFER_USAGE_STORAGE | BUFFER_USAGE_TRANSFER_SRC | BUFFER_USAGE_TRANSFER_DST,
                sharing_mode: SHARING_EXCLUSIVE,
                queue_family_index_count: 0,
                p_queue_family_indices: std::ptr::null(),
            };
            let mut handle = 0usize;
            self.check((i.fns.create_buffer)(i.device, &bci, std::ptr::null(), &mut handle), "vkCreateBuffer")?;
            let mut req = MemoryRequirements::default();
            (i.fns.get_buffer_memory_requirements)(i.device, handle, &mut req);
            let ty = mem_type_index(req.memory_type_bits, &i.mem_props, MEMORY_PROPERTY_DEVICE_LOCAL, MEMORY_PROPERTY_HOST_VISIBLE)
                .ok_or_else(|| "no device-local memory type for buffer".to_string())?;
            let mai = MemoryAllocateInfo {
                s_type: ST_MEMORY_ALLOCATE_INFO,
                p_next: std::ptr::null(),
                allocation_size: req.size,
                memory_type_index: ty,
            };
            let mut memory = 0usize;
            let r = (i.fns.allocate_memory)(i.device, &mai, std::ptr::null(), &mut memory);
            if r != VK_SUCCESS {
                (i.fns.destroy_buffer)(i.device, handle, std::ptr::null());
                return Err(format!("vkAllocateMemory failed: {}", r));
            }
            let r = (i.fns.bind_buffer_memory)(i.device, handle, memory, 0);
            if r != VK_SUCCESS {
                (i.fns.free_memory)(i.device, memory, std::ptr::null());
                (i.fns.destroy_buffer)(i.device, handle, std::ptr::null());
                return Err(format!("vkBindBufferMemory failed: {}", r));
            }
            Ok(Buffer { inner: i.clone(), handle, memory, size_bytes: size })
        }
    }

    pub fn alloc_f32(&self, len: usize) -> Result<Buffer, String> {
        self.alloc(len * 4)
    }

    /// Begins recording a command batch (many dispatches, one submit).
    pub fn begin(&mut self) -> Result<(), String> {
        if self.recording {
            return Err("begin called while recording".into());
        }
        unsafe {
            let i = &self.inner;
            self.check((i.fns.reset_command_buffer)(self.cmd, 0), "vkResetCommandBuffer")?;
            let bi = CommandBufferBeginInfo {
                s_type: ST_COMMAND_BUFFER_BEGIN_INFO,
                p_next: std::ptr::null(),
                flags: COMMAND_BUFFER_ONE_TIME_SUBMIT,
                p_inheritance_info: std::ptr::null(),
            };
            self.check((i.fns.begin_command_buffer)(self.cmd, &bi), "vkBeginCommandBuffer")?;
        }
        self.recording = true;
        Ok(())
    }

    /// Ends recording and waits for the queue to finish all recorded work.
    pub fn submit(&mut self) -> Result<(), String> {
        if !self.recording {
            return Ok(());
        }
        unsafe {
            let i = &self.inner;
            self.check((i.fns.end_command_buffer)(self.cmd), "vkEndCommandBuffer")?;
            let submit = SubmitInfo {
                s_type: ST_SUBMIT_INFO,
                p_next: std::ptr::null(),
                wait_semaphore_count: 0,
                p_wait_semaphores: std::ptr::null(),
                p_wait_dst_stage_mask: std::ptr::null(),
                command_buffer_count: 1,
                p_command_buffers: &self.cmd,
                signal_semaphore_count: 0,
                p_signal_semaphores: std::ptr::null(),
            };
            self.check((i.fns.queue_submit)(i.queue, 1, &submit, 0), "vkQueueSubmit")?;
            self.check((i.fns.queue_wait_idle)(i.queue), "vkQueueWaitIdle")?;
            // Descriptor sets and staging buffers from this batch are no longer in use.
            (i.fns.reset_descriptor_pool)(i.device, self.desc_pool, 0);
        }
        self.recording = false;
        self.pending_staging.clear();
        Ok(())
    }

    /// Runs `f` inside begin()..submit() (or directly if already recording).
    pub fn batch<F: FnOnce(&mut Gpu) -> Result<(), String>>(&mut self, f: F) -> Result<(), String> {
        if self.recording {
            f(self)
        } else {
            self.begin()?;
            let r = f(self);
            let s = self.submit();
            r.and(s)
        }
    }

    unsafe fn memory_barrier(&self) {
        let i = &self.inner;
        let mb = MemoryBarrier {
            s_type: ST_MEMORY_BARRIER,
            p_next: std::ptr::null(),
            src_access_mask: ACCESS_SHADER_WRITE,
            dst_access_mask: ACCESS_SHADER_READ | ACCESS_SHADER_WRITE,
        };
        (i.fns.cmd_pipeline_barrier)(
            self.cmd,
            PIPELINE_STAGE_COMPUTE,
            PIPELINE_STAGE_COMPUTE,
            0,
            1,
            &mb,
            0,
            std::ptr::null(),
            0,
            std::ptr::null(),
        );
    }

    fn ensure_recording(&mut self) -> Result<(), String> {
        if self.recording {
            Ok(())
        } else {
            self.begin()
        }
    }

    unsafe fn transfer_barrier(&self) {
        let i = &self.inner;
        let mb = MemoryBarrier {
            s_type: ST_MEMORY_BARRIER,
            p_next: std::ptr::null(),
            src_access_mask: 0x1000 | 0x8000 | ACCESS_SHADER_WRITE, // TRANSFER_WRITE | SHADER_WRITE
            dst_access_mask: ACCESS_SHADER_READ | ACCESS_SHADER_WRITE | 0x1000 | 0x2000,
        };
        (i.fns.cmd_pipeline_barrier)(
            self.cmd,
            0x1000 | 0x800, // TRANSFER | COMPUTE
            0x1000 | 0x800,
            0,
            1,
            &mb,
            0,
            std::ptr::null(),
            0,
            std::ptr::null(),
        );
    }

    /// Records a fill of `value` into the whole buffer.
    pub fn fill(&mut self, buf: &Buffer, value: u32) -> Result<(), String> {
        self.ensure_recording()?;
        unsafe {
            let i = &self.inner;
            (i.fns.cmd_fill_buffer)(self.cmd, buf.handle, 0, VK_WHOLE_SIZE, value);
            self.transfer_barrier();
        }
        Ok(())
    }

    /// Records a device-to-device copy of raw bytes (handles).
    fn copy_handles(&mut self, src: usize, dst: usize, bytes: u64) -> Result<(), String> {
        self.ensure_recording()?;
        unsafe {
            let i = &self.inner;
            let bc = BufferCopy { src_offset: 0, dst_offset: 0, size: bytes };
            (i.fns.cmd_copy_buffer)(self.cmd, src, dst, 1, &bc);
            let mb = MemoryBarrier {
                s_type: ST_MEMORY_BARRIER,
                p_next: std::ptr::null(),
                src_access_mask: 0x1000 | 0x8000, // TRANSFER_WRITE | SHADER_WRITE
                dst_access_mask: ACCESS_SHADER_READ | ACCESS_SHADER_WRITE | 0x1000 | 0x2000,
            };
            (i.fns.cmd_pipeline_barrier)(
                self.cmd,
                0x1000 | 0x8000, // TRANSFER | COMPUTE
                0x1000 | 0x800,  // TRANSFER | COMPUTE
                0,
                1,
                &mb,
                0,
                std::ptr::null(),
                0,
                std::ptr::null(),
            );
        }
        Ok(())
    }

    /// Records a device-to-device copy of raw bytes.
    pub fn copy_bytes(&mut self, src: &Buffer, dst: &Buffer, bytes: u64) -> Result<(), String> {
        self.copy_handles(src.handle, dst.handle, bytes)
    }

    /// Uploads f32 data into a device-local buffer (staging copy via command batch).
    pub fn write_f32(&mut self, dst: &Buffer, data: &[f32]) -> Result<(), String> {
        self.write_bytes(dst, unsafe { std::slice::from_raw_parts(data.as_ptr() as *const u8, data.len() * 4) })
    }

    pub fn write_bytes(&mut self, dst: &Buffer, data: &[u8]) -> Result<(), String> {
        if data.len() as u64 > dst.size_bytes {
            return Err(format!("write_bytes: {} > buffer {}", data.len(), dst.size_bytes));
        }
        if data.is_empty() {
            return Ok(());
        }
        let staging = self.host_buffer(data.len())?;
        unsafe {
            let mut ptr: *mut c_void = std::ptr::null_mut();
            let i = &self.inner;
            self.check((i.fns.map_memory)(i.device, staging.memory, 0, data.len() as u64, 0, &mut ptr), "vkMapMemory")?;
            std::ptr::copy_nonoverlapping(data.as_ptr(), ptr as *mut u8, data.len());
            (i.fns.unmap_memory)(i.device, staging.memory);
        }
        let src_handle = staging.handle;
        let dst_handle = dst.handle;
        // Keep staging alive until the copy is submitted (may be an outer batch).
        self.pending_staging.push(staging);
        if self.recording {
            self.copy_handles(src_handle, dst_handle, data.len() as u64)
        } else {
            self.begin()?;
            let r = self.copy_handles(src_handle, dst_handle, data.len() as u64);
            let s = self.submit();
            r.and(s)
        }
    }

    pub fn read_f32(&mut self, src: &Buffer, out: &mut [f32]) -> Result<(), String> {
        let bytes = (out.len() * 4) as u64;
        if bytes > src.size_bytes {
            return Err(format!("read_f32: {} > buffer {}", bytes, src.size_bytes));
        }
        let staging = self.host_buffer(bytes as usize)?;
        self.batch(|g| g.copy_bytes(src, &staging, bytes))?;
        let i = self.inner.clone();
        unsafe {
            let mut ptr: *mut c_void = std::ptr::null_mut();
            self.check((i.fns.map_memory)(i.device, staging.memory, 0, bytes, 0, &mut ptr), "vkMapMemory")?;
            std::ptr::copy_nonoverlapping(ptr as *const u8, out.as_mut_ptr() as *mut u8, bytes as usize);
            (i.fns.unmap_memory)(i.device, staging.memory);
        }
        Ok(())
    }

    fn host_buffer(&self, size: usize) -> Result<Buffer, String> {
        let size64 = ((size.max(4) + 3) / 4 * 4) as u64;
        unsafe {
            let i = &self.inner;
            let bci = BufferCreateInfo {
                s_type: ST_BUFFER_CREATE_INFO,
                p_next: std::ptr::null(),
                flags: 0,
                size: size64,
                usage: BUFFER_USAGE_TRANSFER_SRC | BUFFER_USAGE_TRANSFER_DST,
                sharing_mode: SHARING_EXCLUSIVE,
                queue_family_index_count: 0,
                p_queue_family_indices: std::ptr::null(),
            };
            let mut handle = 0usize;
            self.check((i.fns.create_buffer)(i.device, &bci, std::ptr::null(), &mut handle), "vkCreateBuffer(staging)")?;
            let mut req = MemoryRequirements::default();
            (i.fns.get_buffer_memory_requirements)(i.device, handle, &mut req);
            let ty = mem_type_index(
                req.memory_type_bits,
                &i.mem_props,
                MEMORY_PROPERTY_HOST_VISIBLE | MEMORY_PROPERTY_HOST_COHERENT,
                0,
            )
            .ok_or_else(|| "no host-visible memory type".to_string())?;
            let mai = MemoryAllocateInfo {
                s_type: ST_MEMORY_ALLOCATE_INFO,
                p_next: std::ptr::null(),
                allocation_size: req.size,
                memory_type_index: ty,
            };
            let mut memory = 0usize;
            let r = (i.fns.allocate_memory)(i.device, &mai, std::ptr::null(), &mut memory);
            if r != VK_SUCCESS {
                (i.fns.destroy_buffer)(i.device, handle, std::ptr::null());
                return Err(format!("vkAllocateMemory(staging) failed: {}", r));
            }
            let r = (i.fns.bind_buffer_memory)(i.device, handle, memory, 0);
            if r != VK_SUCCESS {
                (i.fns.free_memory)(i.device, memory, std::ptr::null());
                (i.fns.destroy_buffer)(i.device, handle, std::ptr::null());
                return Err(format!("vkBindBufferMemory(staging) failed: {}", r));
            }
            Ok(Buffer { inner: i.clone(), handle, memory, size_bytes: size64 })
        }
    }

    /// Creates a compute pipeline from SPIR-V with a push-constant block of
    /// `push_size` bytes (0 = none).
    pub fn pipeline(&self, spv: &[u8], push_size: u32) -> Result<Pipeline, String> {
        unsafe {
            let i = &self.inner;
            if spv.len() % 4 != 0 {
                return Err("SPIR-V length not a multiple of 4".into());
            }
            // include_bytes! has alignment 1; copy into u32 words for a 4-aligned pointer.
            let words: Vec<u32> = spv
                .chunks_exact(4)
                .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                .collect();
            let smci = ShaderModuleCreateInfo {
                s_type: ST_SHADER_MODULE_CREATE_INFO,
                p_next: std::ptr::null(),
                flags: 0,
                code_size: words.len() * 4,
                p_code: words.as_ptr(),
            };
            let mut module = 0usize;
            self.check((i.fns.create_shader_module)(i.device, &smci, std::ptr::null(), &mut module), "vkCreateShaderModule")?;
            let entry = CString::new("main").unwrap();
            let mut pcr = PushConstantRange {
                stage_flags: SHADER_STAGE_COMPUTE,
                offset: 0,
                size: push_size.max(4),
            };
            let plci = PipelineLayoutCreateInfo {
                s_type: ST_PIPELINE_LAYOUT_CREATE_INFO,
                p_next: std::ptr::null(),
                flags: 0,
                set_layout_count: 1,
                p_set_layouts: &self.desc_layout,
                push_constant_range_count: if push_size > 0 { 1 } else { 0 },
                p_push_constant_ranges: if push_size > 0 { &pcr } else { std::ptr::null() },
            };
            let _ = &mut pcr;
            let mut layout = 0usize;
            let r = (i.fns.create_pipeline_layout)(i.device, &plci, std::ptr::null(), &mut layout);
            if r != VK_SUCCESS {
                (i.fns.destroy_shader_module)(i.device, module, std::ptr::null());
                return Err(format!("vkCreatePipelineLayout failed: {}", r));
            }
            let stage = PipelineShaderStageCreateInfo {
                s_type: ST_PIPELINE_SHADER_STAGE_CREATE_INFO,
                p_next: std::ptr::null(),
                flags: 0,
                stage: SHADER_STAGE_COMPUTE,
                module,
                p_name: entry.as_ptr(),
                p_specialization_info: std::ptr::null(),
            };
            let cpci = ComputePipelineCreateInfo {
                s_type: ST_COMPUTE_PIPELINE_CREATE_INFO,
                p_next: std::ptr::null(),
                flags: 0,
                stage,
                layout,
                base_pipeline_handle: 0,
                base_pipeline_index: 0,
            };
            let mut handle = 0usize;
            let r = (i.fns.create_compute_pipelines)(i.device, 0, 1, &cpci, std::ptr::null(), &mut handle);
            (i.fns.destroy_shader_module)(i.device, module, std::ptr::null());
            if r != VK_SUCCESS {
                (i.fns.destroy_pipeline_layout)(i.device, layout, std::ptr::null());
                return Err(format!("vkCreateComputePipelines failed: {}", r));
            }
            Ok(Pipeline { inner: i.clone(), handle, layout })
        }
    }

    /// Records one compute dispatch with up to 16 storage-buffer bindings and
    /// raw push-constant bytes, followed by a compute barrier.
    pub fn dispatch(
        &mut self,
        pipe: &Pipeline,
        buffers: &[&Buffer],
        push: &[u8],
        groups: [u32; 3],
    ) -> Result<(), String> {
        if buffers.len() > MAX_BINDINGS {
            return Err(format!("too many buffers ({})", buffers.len()));
        }
        if push.len() % 4 != 0 || push.len() > 128 {
            return Err(format!("bad push constant size {}", push.len()));
        }
        self.ensure_recording()?;
        unsafe {
            let i = &self.inner;
            let mut set = 0usize;
            let dsai = DescriptorSetAllocateInfo {
                s_type: ST_DESCRIPTOR_SET_ALLOCATE_INFO,
                p_next: std::ptr::null(),
                descriptor_pool: self.desc_pool,
                descriptor_set_count: 1,
                p_set_layouts: &self.desc_layout,
            };
            let r = (i.fns.allocate_descriptor_sets)(i.device, &dsai, &mut set);
            if r != VK_SUCCESS {
                return Err(format!("vkAllocateDescriptorSets failed: {}", r));
            }
            let infos: Vec<DescriptorBufferInfo> = buffers
                .iter()
                .map(|b| DescriptorBufferInfo { buffer: b.handle, offset: 0, range: b.size_bytes })
                .collect();
            let writes: Vec<WriteDescriptorSet> = infos
                .iter()
                .enumerate()
                .map(|(k, info)| WriteDescriptorSet {
                    s_type: ST_WRITE_DESCRIPTOR_SET,
                    p_next: std::ptr::null(),
                    dst_set: set,
                    dst_binding: k as u32,
                    dst_array_element: 0,
                    descriptor_count: 1,
                    descriptor_type: DESCRIPTOR_TYPE_STORAGE_BUFFER,
                    p_image_info: std::ptr::null(),
                    p_buffer_info: info as *const DescriptorBufferInfo,
                    p_texel_buffer_view: std::ptr::null(),
                })
                .collect();
            if !writes.is_empty() {
                (i.fns.update_descriptor_sets)(i.device, writes.len() as u32, writes.as_ptr(), 0, std::ptr::null());
            }
            (i.fns.cmd_bind_pipeline)(self.cmd, PIPELINE_BIND_POINT_COMPUTE, pipe.handle);
            (i.fns.cmd_bind_descriptor_sets)(self.cmd, PIPELINE_BIND_POINT_COMPUTE, pipe.layout, 0, 1, &set, 0, std::ptr::null());
            if !push.is_empty() {
                (i.fns.cmd_push_constants)(self.cmd, pipe.layout, SHADER_STAGE_COMPUTE, 0, push.len() as u32, push.as_ptr() as *const c_void);
            }
            (i.fns.cmd_dispatch)(self.cmd, groups[0].max(1), groups[1].max(1), groups[2].max(1));
            self.memory_barrier();
        }
        self.dispatches_total += 1;
        if self.debug_sync > 0 && self.dispatches_total % self.debug_sync as u64 == 0 {
            self.submit()?;
            self.begin()?;
        }
        Ok(())
    }
}

impl Drop for Gpu {
    fn drop(&mut self) {
        unsafe {
            let i = &self.inner;
            (i.fns.device_wait_idle)(i.device);
            (i.fns.destroy_command_pool)(i.device, self.cmd_pool, std::ptr::null());
            (i.fns.destroy_descriptor_pool)(i.device, self.desc_pool, std::ptr::null());
            (i.fns.destroy_descriptor_set_layout)(i.device, self.desc_layout, std::ptr::null());
        }
    }
}

pub fn device_name_hint() -> String {
    // Debug helper: env override for tests.
    std::env::var("VULPES_GPU").unwrap_or_else(|_| "auto".into())
}

#[allow(dead_code)]
fn _unused(_: &CStr) {}


#[cfg(test)]
mod layout_tests {
    use super::*;
    use std::mem::{offset_of, size_of};

    #[test]
    fn struct_layout_matches_vulkan_c() {
        assert_eq!(size_of::<ApplicationInfo>(), 48);
        assert_eq!(size_of::<InstanceCreateInfo>(), 64);
        assert_eq!(size_of::<DeviceQueueCreateInfo>(), 40);
        assert_eq!(size_of::<DeviceCreateInfo>(), 72);
        assert_eq!(size_of::<SubmitInfo>(), 72);
        assert_eq!(size_of::<MemoryAllocateInfo>(), 32);
        assert_eq!(size_of::<BufferCreateInfo>(), 56);
        assert_eq!(size_of::<ShaderModuleCreateInfo>(), 40);
        assert_eq!(size_of::<PipelineShaderStageCreateInfo>(), 48);
        assert_eq!(size_of::<ComputePipelineCreateInfo>(), 96);
        assert_eq!(size_of::<PipelineLayoutCreateInfo>(), 48);
        assert_eq!(size_of::<DescriptorSetLayoutCreateInfo>(), 32);
        assert_eq!(size_of::<DescriptorPoolCreateInfo>(), 40);
        assert_eq!(size_of::<DescriptorSetAllocateInfo>(), 40);
        assert_eq!(size_of::<WriteDescriptorSet>(), 64);
        assert_eq!(size_of::<CommandPoolCreateInfo>(), 24);
        assert_eq!(size_of::<CommandBufferAllocateInfo>(), 32);
        assert_eq!(size_of::<CommandBufferBeginInfo>(), 32);
        assert_eq!(size_of::<MemoryBarrier>(), 24);
        assert_eq!(size_of::<MemoryRequirements>(), 24);
        assert_eq!(size_of::<PhysicalDeviceMemoryProperties>(), 520);
        assert_eq!(size_of::<BufferCopy>(), 24);
        assert_eq!(size_of::<DescriptorBufferInfo>(), 24);
        assert_eq!(size_of::<DescriptorPoolSize>(), 8);
        assert_eq!(size_of::<PushConstantRange>(), 12);

        assert_eq!(offset_of!(WriteDescriptorSet, dst_set), 16);
        assert_eq!(offset_of!(WriteDescriptorSet, dst_binding), 24);
        assert_eq!(offset_of!(WriteDescriptorSet, dst_array_element), 28);
        assert_eq!(offset_of!(WriteDescriptorSet, descriptor_count), 32);
        assert_eq!(offset_of!(WriteDescriptorSet, descriptor_type), 36);
        assert_eq!(offset_of!(WriteDescriptorSet, p_buffer_info), 48);
        assert_eq!(offset_of!(SubmitInfo, wait_semaphore_count), 16);
        assert_eq!(offset_of!(SubmitInfo, p_wait_semaphores), 24);
        assert_eq!(offset_of!(SubmitInfo, command_buffer_count), 40);
        assert_eq!(offset_of!(SubmitInfo, p_command_buffers), 48);
        assert_eq!(offset_of!(InstanceCreateInfo, p_application_info), 24);
        assert_eq!(offset_of!(InstanceCreateInfo, enabled_layer_count), 32);
        assert_eq!(offset_of!(InstanceCreateInfo, pp_enabled_layer_names), 40);
        assert_eq!(offset_of!(InstanceCreateInfo, enabled_extension_count), 48);
        assert_eq!(offset_of!(InstanceCreateInfo, pp_enabled_extension_names), 56);
        assert_eq!(offset_of!(DeviceCreateInfo, queue_create_info_count), 20);
        assert_eq!(offset_of!(DeviceCreateInfo, p_queue_create_infos), 24);
        assert_eq!(offset_of!(DeviceCreateInfo, enabled_layer_count), 32);
        assert_eq!(offset_of!(DeviceCreateInfo, enabled_extension_count), 48);
        assert_eq!(offset_of!(DeviceCreateInfo, p_enabled_features), 64);
    }
}
