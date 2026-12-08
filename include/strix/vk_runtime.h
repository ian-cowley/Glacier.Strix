#pragma once

#include <vulkan/vulkan.h>

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace strix {

// Handle to a GPU buffer (standalone or sub-allocated from a 2 MiB-aligned mega-buffer).
// All shaders address buffers directly via 64-bit VK_KHR_buffer_device_address (bda),
// eliminating descriptor set updates and binding overhead on the hot path.
struct VkBufferRef {
    VkBuffer       buffer       = VK_NULL_HANDLE;
    VkDeviceMemory memory       = VK_NULL_HANDLE;
    uint64_t       bda          = 0;        // 64-bit GPU virtual address (base + offset)
    void*          host_ptr     = nullptr;  // Persistently mapped CPU pointer (UMA zero-copy)
    size_t         size         = 0;
    size_t         offset       = 0;        // Offset within slab when is_suballoc == true
    uint32_t       mem_type_idx = 0;
    bool           is_suballoc  = false;

    bool valid() const { return buffer != VK_NULL_HANDLE && bda != 0; }
};

// Pipeline specialization constant entry.
struct VkSpecEntry {
    uint32_t id    = 0;
    uint32_t value = 0;
};

struct VkComputePipeline {
    VkPipeline       pipeline = VK_NULL_HANDLE;
    VkPipelineLayout layout   = VK_NULL_HANDLE;
    VkShaderModule   module   = VK_NULL_HANDLE;
    uint32_t         push_constant_bytes = 0;
    std::string      name;

    bool valid() const { return pipeline != VK_NULL_HANDLE; }
};

class VkRuntime;

// Sub-allocator over 2 MiB-aligned HOST_VISIBLE | DEVICE_LOCAL Vulkan mega-buffers.
// Prevents GTT/VRAM page-table fragmentation on RDNA 3.5 unified UMA (RADV STRIX1).
class VkMegaArena {
public:
    VkMegaArena() = default;
    ~VkMegaArena();

    VkMegaArena(const VkMegaArena&) = delete;
    VkMegaArena& operator=(const VkMegaArena&) = delete;
    VkMegaArena(VkMegaArena&& other) noexcept;
    VkMegaArena& operator=(VkMegaArena&& other) noexcept;

    void init(VkRuntime* rt, size_t default_slab_bytes = 1024ULL * 1024ULL * 1024ULL, bool host_cached = false);
    void destroy();

    // Sub-allocate bytes with alignment (default 256 B, guaranteed >= 64 B for BDA + uvec4 loads).
    VkBufferRef alloc(size_t bytes, size_t align = 256);

    // Sub-allocate and memcpy from host memory directly into persistently mapped UMA memory.
    VkBufferRef alloc_copy(const void* src, size_t bytes, size_t align = 256);

    // Sub-allocate and zero-initialize.
    VkBufferRef alloc_zeroed(size_t bytes, size_t align = 256);

    size_t total_allocated_bytes() const { return total_allocated_; }
    size_t total_slab_bytes() const { return total_slab_bytes_; }
    size_t slab_count() const { return slabs_.size(); }

private:
    struct Slab {
        VkBufferRef ref;
        size_t      cursor = 0;
    };

    bool add_slab(size_t min_bytes);

    VkRuntime*        rt_                 = nullptr;
    size_t            default_slab_bytes_ = 1024ULL * 1024ULL * 1024ULL;
    bool              host_cached_        = false;
    std::vector<Slab> slabs_;
    size_t            total_allocated_    = 0;
    size_t            total_slab_bytes_   = 0;
};

struct VkCapabilities {
    std::string device_name;
    uint32_t    api_version            = 0;
    uint32_t    subgroup_size          = 64;
    uint32_t    min_subgroup_size      = 32;
    uint32_t    max_subgroup_size      = 64;
    uint32_t    max_push_constant_size = 128;
    uint64_t    max_storage_buf_range  = 0;
    uint64_t    device_local_bytes     = 0;
    bool        is_unified_memory      = false;
    bool        has_bda                = false;
    bool        has_dp4a               = false;
    bool        has_f16                = false;
    bool        has_i8                 = false;
    bool        has_subgroup_size_ctrl = false;
    bool        has_coop_matrix        = false;
    bool        has_coop_matrix_f16    = false;
    bool        has_coop_matrix_i8     = false;
    bool        has_timeline_semaphore = false;
};

// Bare-metal Vulkan 1.4/1.3 compute runtime targeting AMD Radeon 890M (gfx1150, RADV STRIX1).
class VkRuntime {
public:
    VkRuntime() = default;
    ~VkRuntime();

    VkRuntime(const VkRuntime&) = delete;
    VkRuntime& operator=(const VkRuntime&) = delete;

    // Initialize Vulkan instance, physical device, compute queue, command pool, and fences.
    bool init(int device_ordinal = 0, std::string* err = nullptr);
    void destroy();

    const VkCapabilities& caps() const { return caps_; }
    VkInstance       instance() const { return instance_; }
    VkPhysicalDevice physical_device() const { return phys_dev_; }
    VkDevice         device() const { return device_; }
    VkQueue          compute_queue() const { return queue_; }
    uint32_t         compute_queue_family() const { return queue_family_; }
    VkCommandPool    command_pool() const { return cmd_pool_; }
    VkPipelineCache  pipeline_cache() const { return pipe_cache_; }

    // Allocate a standalone persistently mapped GPU buffer (2 MiB aligned when size >= 2 MiB).
    VkBufferRef alloc_buffer(size_t bytes, bool host_cached = false);
    void        free_buffer(VkBufferRef& ref);

    // Load SPIR-V compute shader with push-constant-only BDA layout (zero descriptor sets!).
    // Set required_subgroup_size = 32 for RDNA 3.5 Wave32 kernels (0 = driver default).
    VkComputePipeline create_pipeline_from_file(const std::string& spv_path,
                                                uint32_t push_constant_bytes,
                                                uint32_t required_subgroup_size = 32,
                                                const std::vector<VkSpecEntry>& specs = {},
                                                std::string* err = nullptr);

    VkComputePipeline create_pipeline_from_spv(const uint32_t* spv_words,
                                               size_t word_count,
                                               const std::string& name,
                                               uint32_t push_constant_bytes,
                                               uint32_t required_subgroup_size = 32,
                                               const std::vector<VkSpecEntry>& specs = {},
                                               std::string* err = nullptr);

    void destroy_pipeline(VkComputePipeline& p);

    // Command buffer & sync management.
    VkCommandBuffer alloc_command_buffer();
    void            free_command_buffer(VkCommandBuffer cb);
    VkFence         create_fence(bool signaled = false);
    void            destroy_fence(VkFence fence);
    VkSemaphore     create_timeline_semaphore(uint64_t initial_value = 0);
    void            destroy_semaphore(VkSemaphore sem);

    void begin_cmd(VkCommandBuffer cb, bool one_time_submit = true);
    void end_cmd(VkCommandBuffer cb);

    // Lightweight compute -> compute global memory barrier.
    void cmd_barrier_compute(VkCommandBuffer cb);
    // Compute + Transfer -> Compute + Transfer + Host read visibility barrier.
    void cmd_barrier_host_read(VkCommandBuffer cb);
    // Transfer write -> Compute read barrier (for host->GPU / indirect buffer updates).
    void cmd_barrier_transfer_to_compute(VkCommandBuffer cb);

    // Push constants + dispatch (BDA pipelines have zero descriptor sets!).
    void cmd_dispatch(VkCommandBuffer cb,
                      const VkComputePipeline& p,
                      const void* push_data,
                      uint32_t push_bytes,
                      uint32_t gx, uint32_t gy = 1, uint32_t gz = 1);

    // Indirect dispatch (for MoE token-grouped experts reading groupMeta[0] on GPU!).
    void cmd_dispatch_indirect(VkCommandBuffer cb,
                               const VkComputePipeline& p,
                               const void* push_data,
                               uint32_t push_bytes,
                               VkBuffer indirect_buf,
                               VkDeviceSize indirect_offset = 0);

    // Submit a recorded CB and wait synchronously on fence. Returns GPU execution time in ms.
    double submit_and_wait(VkCommandBuffer cb, VkFence fence = VK_NULL_HANDLE);

    // Asynchronous submit / wait for pipelined CPU+GPU overlap.
    void submit_async(VkCommandBuffer cb, VkFence fence);
    void wait_fence(VkFence fence, uint64_t timeout_ns = UINT64_MAX);
    void wait_idle();

    // Active user-space fence spin-wait window in microseconds (0 = legacy vkWaitForFences).
    // Initialized in init() from STRIX_FENCE_SPIN_US (default: 1500 us).
    uint64_t fence_spin_us() const { return fence_spin_ns_ / 1000ULL; }
    void     set_fence_spin_us(uint64_t us);

    // Helper for memory type lookup (exposed for VkMegaArena).
    uint32_t find_memory_type(uint32_t type_filter, VkMemoryPropertyFlags required, VkMemoryPropertyFlags preferred, VkMemoryPropertyFlags avoid = 0) const;

private:
    VkInstance                       instance_   = VK_NULL_HANDLE;
    VkPhysicalDevice                 phys_dev_   = VK_NULL_HANDLE;
    VkDevice                         device_     = VK_NULL_HANDLE;
    VkQueue                          queue_      = VK_NULL_HANDLE;
    uint32_t                         queue_family_ = 0;
    VkCommandPool                    cmd_pool_   = VK_NULL_HANDLE;
    VkPipelineCache                  pipe_cache_ = VK_NULL_HANDLE;
    VkFence                          default_fence_ = VK_NULL_HANDLE;
    VkPhysicalDeviceMemoryProperties mem_props_{};
    VkCapabilities                   caps_{};
    PFN_vkGetBufferDeviceAddress     pfn_get_bda_          = nullptr;
    PFN_vkGetFenceStatus             pfn_get_fence_status_ = nullptr;
    uint64_t                         fence_spin_ns_        = 1500ULL * 1000ULL;
};

} // namespace strix
