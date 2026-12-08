#include "strix/vk_runtime.h"

#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <sstream>

#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#endif

namespace strix {

namespace {

constexpr size_t   kHugePageAlign        = 2ULL * 1024ULL * 1024ULL; // 2 MiB alignment for UMA/GTT hugepages
constexpr uint64_t kDefaultFenceSpinUs   = 1500ULL;
constexpr uint64_t kMaxFenceSpinUs       = 60ULL * 1000ULL * 1000ULL; // 60 s upper bound (avoids ns overflow)

inline void cpu_relax() noexcept {
#if defined(__x86_64__) || defined(_M_X64)
    _mm_pause();
#elif defined(__aarch64__)
    asm volatile("yield" ::: "memory");
#endif
}

uint64_t parse_fence_spin_us_env() {
    const char* env = std::getenv("STRIX_FENCE_SPIN_US");
    if (!env || env[0] == '\0') {
        return kDefaultFenceSpinUs;
    }
    if (env[0] == '-') {
        return 0ULL;
    }
    char* end = nullptr;
    const unsigned long long val = std::strtoull(env, &end, 10);
    if (end == env) {
        return kDefaultFenceSpinUs;
    }
    return std::min<uint64_t>(static_cast<uint64_t>(val), kMaxFenceSpinUs);
}

size_t align_up(size_t v, size_t a) {
    return (v + a - 1) & ~(a - 1);
}

bool is_software_device(const VkPhysicalDeviceProperties& props) {
    if (props.deviceType == VK_PHYSICAL_DEVICE_TYPE_CPU) return true;
    std::string name(props.deviceName);
    for (char& c : name) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    return name.find("llvmpipe") != std::string::npos ||
           name.find("lavapipe") != std::string::npos ||
           name.find("swiftshader") != std::string::npos;
}

std::string vk_err_str(const char* what, VkResult res) {
    std::ostringstream oss;
    oss << what << " failed (VkResult=" << static_cast<int>(res) << ")";
    return oss.str();
}

} // namespace

// ============================================================================
// VkMegaArena
// ============================================================================
VkMegaArena::~VkMegaArena() {
    destroy();
}

VkMegaArena::VkMegaArena(VkMegaArena&& other) noexcept
    : rt_(other.rt_),
      default_slab_bytes_(other.default_slab_bytes_),
      host_cached_(other.host_cached_),
      slabs_(std::move(other.slabs_)),
      total_allocated_(other.total_allocated_),
      total_slab_bytes_(other.total_slab_bytes_) {
    other.rt_ = nullptr;
    other.total_allocated_ = 0;
    other.total_slab_bytes_ = 0;
}

VkMegaArena& VkMegaArena::operator=(VkMegaArena&& other) noexcept {
    if (this != &other) {
        destroy();
        rt_ = other.rt_;
        default_slab_bytes_ = other.default_slab_bytes_;
        host_cached_ = other.host_cached_;
        slabs_ = std::move(other.slabs_);
        total_allocated_ = other.total_allocated_;
        total_slab_bytes_ = other.total_slab_bytes_;
        other.rt_ = nullptr;
        other.total_allocated_ = 0;
        other.total_slab_bytes_ = 0;
    }
    return *this;
}

void VkMegaArena::init(VkRuntime* rt, size_t default_slab_bytes, bool host_cached) {
    destroy();
    rt_ = rt;
    default_slab_bytes_ = align_up(std::max<size_t>(default_slab_bytes, 64ULL * 1024ULL * 1024ULL), kHugePageAlign);
    host_cached_ = host_cached;
}

void VkMegaArena::destroy() {
    if (rt_) {
        for (auto& s : slabs_) {
            rt_->free_buffer(s.ref);
        }
    }
    slabs_.clear();
    total_allocated_ = 0;
    total_slab_bytes_ = 0;
}

bool VkMegaArena::add_slab(size_t min_bytes) {
    if (!rt_) return false;
    size_t slab_sz = align_up(std::max(default_slab_bytes_, min_bytes), kHugePageAlign);
    // Respect maxStorageBufferRange (e.g. 4 GiB - 1 on RADV)
    const uint64_t max_range = rt_->caps().max_storage_buf_range;
    if (max_range > 0 && slab_sz > max_range) {
        slab_sz = align_up(std::min<size_t>(min_bytes, max_range & ~(kHugePageAlign - 1)), kHugePageAlign);
    }
    VkBufferRef ref = rt_->alloc_buffer(slab_sz, host_cached_);
    if (!ref.valid()) return false;
    total_slab_bytes_ += ref.size;
    slabs_.push_back(Slab{ref, 0});
    return true;
}

VkBufferRef VkMegaArena::alloc(size_t bytes, size_t align) {
    if (!rt_) return {};
    const size_t req_align = std::max<size_t>(align, 64);
    const size_t req_bytes = std::max<size_t>(bytes, 16);

    for (auto& slab : slabs_) {
        size_t off = align_up(slab.cursor, req_align);
        if (off + req_bytes <= slab.ref.size) {
            slab.cursor = off + req_bytes;
            total_allocated_ += req_bytes;
            VkBufferRef out{};
            out.buffer       = slab.ref.buffer;
            out.memory       = slab.ref.memory;
            out.bda          = slab.ref.bda + off;
            out.host_ptr     = slab.ref.host_ptr ? static_cast<uint8_t*>(slab.ref.host_ptr) + off : nullptr;
            out.size         = req_bytes;
            out.offset       = off;
            out.mem_type_idx = slab.ref.mem_type_idx;
            out.is_suballoc  = true;
            return out;
        }
    }

    if (!add_slab(req_bytes + req_align)) {
        return {};
    }
    auto& slab = slabs_.back();
    size_t off = align_up(slab.cursor, req_align);
    slab.cursor = off + req_bytes;
    total_allocated_ += req_bytes;
    VkBufferRef out{};
    out.buffer       = slab.ref.buffer;
    out.memory       = slab.ref.memory;
    out.bda          = slab.ref.bda + off;
    out.host_ptr     = slab.ref.host_ptr ? static_cast<uint8_t*>(slab.ref.host_ptr) + off : nullptr;
    out.size         = req_bytes;
    out.offset       = off;
    out.mem_type_idx = slab.ref.mem_type_idx;
    out.is_suballoc  = true;
    return out;
}

VkBufferRef VkMegaArena::alloc_copy(const void* src, size_t bytes, size_t align) {
    VkBufferRef ref = alloc(bytes, align);
    if (ref.valid() && ref.host_ptr && src && bytes > 0) {
        std::memcpy(ref.host_ptr, src, bytes);
    }
    return ref;
}

VkBufferRef VkMegaArena::alloc_zeroed(size_t bytes, size_t align) {
    VkBufferRef ref = alloc(bytes, align);
    if (ref.valid() && ref.host_ptr && bytes > 0) {
        std::memset(ref.host_ptr, 0, bytes);
    }
    return ref;
}

// ============================================================================
// VkRuntime
// ============================================================================
VkRuntime::~VkRuntime() {
    destroy();
}

bool VkRuntime::init(int device_ordinal, std::string* err) {
    destroy();

    uint32_t loader_api = VK_API_VERSION_1_1;
    if (vkEnumerateInstanceVersion(&loader_api) != VK_SUCCESS) {
        loader_api = VK_API_VERSION_1_1;
    }
    uint32_t target_api = std::min(loader_api, VK_MAKE_API_VERSION(0, 1, 4, 0));
    if (target_api < VK_API_VERSION_1_3) {
        target_api = VK_API_VERSION_1_3;
    }

    VkApplicationInfo app_info{};
    app_info.sType              = VK_STRUCTURE_TYPE_APPLICATION_INFO;
    app_info.pApplicationName   = "Glacier.Strix";
    app_info.applicationVersion = VK_MAKE_VERSION(1, 0, 0);
    app_info.pEngineName        = "GlacierStrix";
    app_info.engineVersion      = VK_MAKE_VERSION(1, 0, 0);
    app_info.apiVersion         = target_api;

    VkInstanceCreateInfo inst_ci{};
    inst_ci.sType            = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO;
    inst_ci.pApplicationInfo = &app_info;

    VkResult res = vkCreateInstance(&inst_ci, nullptr, &instance_);
    if (res != VK_SUCCESS) {
        if (err) *err = vk_err_str("vkCreateInstance", res);
        return false;
    }

    uint32_t dev_count = 0;
    vkEnumeratePhysicalDevices(instance_, &dev_count, nullptr);
    if (dev_count == 0) {
        if (err) *err = "No Vulkan physical devices found";
        destroy();
        return false;
    }
    std::vector<VkPhysicalDevice> all_devs(dev_count);
    vkEnumeratePhysicalDevices(instance_, &dev_count, all_devs.data());

    std::vector<VkPhysicalDevice> hw_devs;
    for (VkPhysicalDevice pd : all_devs) {
        VkPhysicalDeviceProperties props{};
        vkGetPhysicalDeviceProperties(pd, &props);
        if (!is_software_device(props)) {
            hw_devs.push_back(pd);
        }
    }
    if (hw_devs.empty()) {
        if (err) *err = "No hardware Vulkan GPU found (software rasterizers skipped)";
        destroy();
        return false;
    }
    if (device_ordinal < 0 || device_ordinal >= static_cast<int>(hw_devs.size())) {
        device_ordinal = 0;
    }
    phys_dev_ = hw_devs[device_ordinal];

    // Query device properties + subgroup size control properties
    VkPhysicalDeviceSubgroupSizeControlProperties sg_ctrl_props{};
    sg_ctrl_props.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_SIZE_CONTROL_PROPERTIES;

    VkPhysicalDeviceSubgroupProperties sg_props{};
    sg_props.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_PROPERTIES;
    sg_props.pNext = &sg_ctrl_props;

    VkPhysicalDeviceProperties2 props2{};
    props2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2;
    props2.pNext = &sg_props;
    vkGetPhysicalDeviceProperties2(phys_dev_, &props2);

    caps_.device_name            = props2.properties.deviceName;
    caps_.api_version            = props2.properties.apiVersion;
    caps_.subgroup_size          = sg_props.subgroupSize;
    caps_.min_subgroup_size      = sg_ctrl_props.minSubgroupSize ? sg_ctrl_props.minSubgroupSize : sg_props.subgroupSize;
    caps_.max_subgroup_size      = sg_ctrl_props.maxSubgroupSize ? sg_ctrl_props.maxSubgroupSize : sg_props.subgroupSize;
    caps_.max_push_constant_size = props2.properties.limits.maxPushConstantsSize;
    caps_.max_storage_buf_range  = props2.properties.limits.maxStorageBufferRange;
    caps_.is_unified_memory      = (props2.properties.deviceType == VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU);

    vkGetPhysicalDeviceMemoryProperties(phys_dev_, &mem_props_);
    for (uint32_t h = 0; h < mem_props_.memoryHeapCount; ++h) {
        if (mem_props_.memoryHeaps[h].flags & VK_MEMORY_HEAP_DEVICE_LOCAL_BIT) {
            caps_.device_local_bytes = std::max(caps_.device_local_bytes, mem_props_.memoryHeaps[h].size);
        }
    }

    // Check available device extensions
    uint32_t ext_count = 0;
    vkEnumerateDeviceExtensionProperties(phys_dev_, nullptr, &ext_count, nullptr);
    std::vector<VkExtensionProperties> avail_exts(ext_count);
    vkEnumerateDeviceExtensionProperties(phys_dev_, nullptr, &ext_count, avail_exts.data());
    auto has_ext = [&](const char* name) {
        for (const auto& e : avail_exts) {
            if (std::strcmp(e.extensionName, name) == 0) return true;
        }
        return false;
    };

    const bool ext_coop_mat = has_ext(VK_KHR_COOPERATIVE_MATRIX_EXTENSION_NAME);

    // Query Vulkan 1.2 + 1.3 + Cooperative Matrix features
    VkPhysicalDeviceCooperativeMatrixFeaturesKHR cm_feat{};
    cm_feat.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_FEATURES_KHR;

    VkPhysicalDeviceVulkan13Features feat13{};
    feat13.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES;
    feat13.pNext = ext_coop_mat ? &cm_feat : nullptr;

    VkPhysicalDeviceVulkan12Features feat12{};
    feat12.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES;
    feat12.pNext = &feat13;

    VkPhysicalDeviceVulkan11Features feat11{};
    feat11.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES;
    feat11.pNext = &feat12;

    VkPhysicalDeviceFeatures2 feat2{};
    feat2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
    feat2.pNext = &feat11;
    vkGetPhysicalDeviceFeatures2(phys_dev_, &feat2);

    if (!feat12.bufferDeviceAddress) {
        if (err) *err = "Vulkan device does not support bufferDeviceAddress (required by Glacier.Strix)";
        destroy();
        return false;
    }

    // Find best compute queue family (prefer dedicated compute if available, else compute+graphics)
    uint32_t qf_count = 0;
    vkGetPhysicalDeviceQueueFamilyProperties(phys_dev_, &qf_count, nullptr);
    std::vector<VkQueueFamilyProperties> qfs(qf_count);
    vkGetPhysicalDeviceQueueFamilyProperties(phys_dev_, &qf_count, qfs.data());

    uint32_t chosen_qf = UINT32_MAX;
    for (uint32_t i = 0; i < qf_count; ++i) {
        if ((qfs[i].queueFlags & VK_QUEUE_COMPUTE_BIT) && !(qfs[i].queueFlags & VK_QUEUE_GRAPHICS_BIT)) {
            chosen_qf = i;
            break;
        }
    }
    if (chosen_qf == UINT32_MAX) {
        for (uint32_t i = 0; i < qf_count; ++i) {
            if (qfs[i].queueFlags & VK_QUEUE_COMPUTE_BIT) {
                chosen_qf = i;
                break;
            }
        }
    }
    if (chosen_qf == UINT32_MAX) {
        if (err) *err = "No compute-capable Vulkan queue family found";
        destroy();
        return false;
    }
    queue_family_ = chosen_qf;

    // Enable features cleanly
    VkPhysicalDeviceCooperativeMatrixFeaturesKHR en_cm{};
    en_cm.sType             = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_FEATURES_KHR;
    en_cm.cooperativeMatrix = (ext_coop_mat && cm_feat.cooperativeMatrix) ? VK_TRUE : VK_FALSE;

    VkPhysicalDeviceVulkan13Features en13{};
    en13.sType                    = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES;
    en13.pNext                    = en_cm.cooperativeMatrix ? &en_cm : nullptr;
    en13.shaderIntegerDotProduct  = feat13.shaderIntegerDotProduct;
    en13.subgroupSizeControl      = feat13.subgroupSizeControl;
    en13.computeFullSubgroups     = feat13.computeFullSubgroups;
    en13.synchronization2         = feat13.synchronization2;
    en13.maintenance4             = feat13.maintenance4;

    VkPhysicalDeviceVulkan12Features en12{};
    en12.sType                                  = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES;
    en12.pNext                                  = &en13;
    en12.bufferDeviceAddress                    = VK_TRUE;
    en12.shaderFloat16                          = feat12.shaderFloat16;
    en12.shaderInt8                             = feat12.shaderInt8;
    en12.storageBuffer8BitAccess                = feat12.storageBuffer8BitAccess;
    en12.uniformAndStorageBuffer8BitAccess      = feat12.uniformAndStorageBuffer8BitAccess;
    en12.shaderSubgroupExtendedTypes            = feat12.shaderSubgroupExtendedTypes;
    en12.timelineSemaphore                      = feat12.timelineSemaphore;
    en12.scalarBlockLayout                      = feat12.scalarBlockLayout;

    VkPhysicalDeviceVulkan11Features en11{};
    en11.sType                    = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES;
    en11.pNext                    = &en12;
    en11.storageBuffer16BitAccess = feat11.storageBuffer16BitAccess;

    VkPhysicalDeviceFeatures2 en_feat2{};
    en_feat2.sType                     = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
    en_feat2.pNext                     = &en11;
    en_feat2.features.shaderInt64      = feat2.features.shaderInt64;
    en_feat2.features.shaderInt16      = feat2.features.shaderInt16;

    std::vector<const char*> enabled_exts;
    if (en_cm.cooperativeMatrix) {
        enabled_exts.push_back(VK_KHR_COOPERATIVE_MATRIX_EXTENSION_NAME);
    }

    float q_prio = 1.0f;
    VkDeviceQueueCreateInfo q_ci{};
    q_ci.sType            = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO;
    q_ci.queueFamilyIndex = queue_family_;
    q_ci.queueCount       = 1;
    q_ci.pQueuePriorities = &q_prio;

    VkDeviceCreateInfo dev_ci{};
    dev_ci.sType                   = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO;
    dev_ci.pNext                   = &en_feat2;
    dev_ci.queueCreateInfoCount    = 1;
    dev_ci.pQueueCreateInfos       = &q_ci;
    dev_ci.enabledExtensionCount   = static_cast<uint32_t>(enabled_exts.size());
    dev_ci.ppEnabledExtensionNames = enabled_exts.empty() ? nullptr : enabled_exts.data();

    res = vkCreateDevice(phys_dev_, &dev_ci, nullptr, &device_);
    if (res != VK_SUCCESS) {
        if (err) *err = vk_err_str("vkCreateDevice", res);
        destroy();
        return false;
    }

    caps_.has_bda                = true;
    caps_.has_dp4a               = (en13.shaderIntegerDotProduct == VK_TRUE);
    caps_.has_f16                = (en12.shaderFloat16 == VK_TRUE && en11.storageBuffer16BitAccess == VK_TRUE);
    caps_.has_i8                 = (en12.shaderInt8 == VK_TRUE && en12.storageBuffer8BitAccess == VK_TRUE);
    caps_.has_subgroup_size_ctrl = (en13.subgroupSizeControl == VK_TRUE && en13.computeFullSubgroups == VK_TRUE);
    caps_.has_coop_matrix        = (en_cm.cooperativeMatrix == VK_TRUE);
    caps_.has_timeline_semaphore = (en12.timelineSemaphore == VK_TRUE);

    // Inspect cooperative matrix properties for FP16 / INT8 16x16x16 support on RDNA3.5
    if (caps_.has_coop_matrix) {
        auto pfn_cm_props = reinterpret_cast<PFN_vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR>(
            vkGetInstanceProcAddr(instance_, "vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR"));
        if (pfn_cm_props) {
            uint32_t cm_cnt = 0;
            if (pfn_cm_props(phys_dev_, &cm_cnt, nullptr) == VK_SUCCESS && cm_cnt > 0) {
                std::vector<VkCooperativeMatrixPropertiesKHR> cm_props(cm_cnt);
                for (auto& p : cm_props) p.sType = VK_STRUCTURE_TYPE_COOPERATIVE_MATRIX_PROPERTIES_KHR;
                if (pfn_cm_props(phys_dev_, &cm_cnt, cm_props.data()) == VK_SUCCESS) {
                    for (const auto& p : cm_props) {
                        if (p.scope == VK_SCOPE_SUBGROUP_KHR && p.MSize == 16 && p.NSize == 16 && p.KSize == 16) {
                            if (p.AType == VK_COMPONENT_TYPE_FLOAT16_KHR && p.BType == VK_COMPONENT_TYPE_FLOAT16_KHR)
                                caps_.has_coop_matrix_f16 = true;
                            if (p.AType == VK_COMPONENT_TYPE_SINT8_KHR && p.BType == VK_COMPONENT_TYPE_SINT8_KHR)
                                caps_.has_coop_matrix_i8 = true;
                        }
                    }
                }
            }
        }
    }

    pfn_get_bda_ = reinterpret_cast<PFN_vkGetBufferDeviceAddress>(
        vkGetDeviceProcAddr(device_, "vkGetBufferDeviceAddress"));
    if (!pfn_get_bda_) {
        pfn_get_bda_ = vkGetBufferDeviceAddress;
    }

    pfn_get_fence_status_ = reinterpret_cast<PFN_vkGetFenceStatus>(
        vkGetDeviceProcAddr(device_, "vkGetFenceStatus"));
    if (!pfn_get_fence_status_) {
        pfn_get_fence_status_ = vkGetFenceStatus;
    }

    set_fence_spin_us(parse_fence_spin_us_env());

    vkGetDeviceQueue(device_, queue_family_, 0, &queue_);

    VkCommandPoolCreateInfo pool_ci{};
    pool_ci.sType            = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
    pool_ci.queueFamilyIndex = queue_family_;
    pool_ci.flags            = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
    res = vkCreateCommandPool(device_, &pool_ci, nullptr, &cmd_pool_);
    if (res != VK_SUCCESS) {
        if (err) *err = vk_err_str("vkCreateCommandPool", res);
        destroy();
        return false;
    }

    VkPipelineCacheCreateInfo cache_ci{};
    cache_ci.sType = VK_STRUCTURE_TYPE_PIPELINE_CACHE_CREATE_INFO;
    vkCreatePipelineCache(device_, &cache_ci, nullptr, &pipe_cache_);

    default_fence_ = create_fence(false);
    return true;
}

void VkRuntime::destroy() {
    if (device_ != VK_NULL_HANDLE) {
        vkDeviceWaitIdle(device_);
        if (default_fence_ != VK_NULL_HANDLE) {
            vkDestroyFence(device_, default_fence_, nullptr);
            default_fence_ = VK_NULL_HANDLE;
        }
        if (pipe_cache_ != VK_NULL_HANDLE) {
            vkDestroyPipelineCache(device_, pipe_cache_, nullptr);
            pipe_cache_ = VK_NULL_HANDLE;
        }
        if (cmd_pool_ != VK_NULL_HANDLE) {
            vkDestroyCommandPool(device_, cmd_pool_, nullptr);
            cmd_pool_ = VK_NULL_HANDLE;
        }
        vkDestroyDevice(device_, nullptr);
        device_ = VK_NULL_HANDLE;
    }
    if (instance_ != VK_NULL_HANDLE) {
        vkDestroyInstance(instance_, nullptr);
        instance_ = VK_NULL_HANDLE;
    }
    phys_dev_ = VK_NULL_HANDLE;
    queue_ = VK_NULL_HANDLE;
    pfn_get_bda_ = nullptr;
    pfn_get_fence_status_ = nullptr;
}

uint32_t VkRuntime::find_memory_type(uint32_t type_filter,
                                     VkMemoryPropertyFlags required,
                                     VkMemoryPropertyFlags preferred,
                                     VkMemoryPropertyFlags avoid) const {
    // Pass 1: required + preferred, without avoid
    for (uint32_t i = 0; i < mem_props_.memoryTypeCount; ++i) {
        if ((type_filter & (1u << i)) == 0) continue;
        VkMemoryPropertyFlags f = mem_props_.memoryTypes[i].propertyFlags;
        if ((f & (required | preferred)) == (required | preferred) && (f & avoid) == 0) {
            return i;
        }
    }
    // Pass 2: required, without avoid
    for (uint32_t i = 0; i < mem_props_.memoryTypeCount; ++i) {
        if ((type_filter & (1u << i)) == 0) continue;
        VkMemoryPropertyFlags f = mem_props_.memoryTypes[i].propertyFlags;
        if ((f & required) == required && (f & avoid) == 0) {
            return i;
        }
    }
    // Pass 3: required only
    for (uint32_t i = 0; i < mem_props_.memoryTypeCount; ++i) {
        if ((type_filter & (1u << i)) == 0) continue;
        VkMemoryPropertyFlags f = mem_props_.memoryTypes[i].propertyFlags;
        if ((f & required) == required) {
            return i;
        }
    }
    return UINT32_MAX;
}

VkBufferRef VkRuntime::alloc_buffer(size_t bytes, bool host_cached) {
    VkBufferRef ref{};
    if (device_ == VK_NULL_HANDLE || bytes == 0) return ref;

    size_t alloc_sz = (bytes >= kHugePageAlign) ? align_up(bytes, kHugePageAlign) : align_up(bytes, 256);

    VkBufferCreateInfo bci{};
    bci.sType       = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
    bci.size        = alloc_sz;
    bci.usage       = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT |
                      VK_BUFFER_USAGE_TRANSFER_SRC_BIT |
                      VK_BUFFER_USAGE_TRANSFER_DST_BIT |
                      VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT |
                      VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT;
    bci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;

    if (vkCreateBuffer(device_, &bci, nullptr, &ref.buffer) != VK_SUCCESS) {
        return {};
    }

    VkMemoryRequirements req{};
    vkGetBufferMemoryRequirements(device_, ref.buffer, &req);

    const VkMemoryPropertyFlags base_req = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
    const VkMemoryPropertyFlags pref = VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT |
                                       (host_cached ? static_cast<VkMemoryPropertyFlags>(VK_MEMORY_PROPERTY_HOST_CACHED_BIT) : 0u);
    const VkMemoryPropertyFlags avoid = host_cached ? 0u : static_cast<VkMemoryPropertyFlags>(VK_MEMORY_PROPERTY_DEVICE_UNCACHED_BIT_AMD);

    uint32_t mem_idx = find_memory_type(req.memoryTypeBits, base_req, pref, avoid);
    if (mem_idx == UINT32_MAX) {
        mem_idx = find_memory_type(req.memoryTypeBits, base_req, 0, 0);
    }
    if (mem_idx == UINT32_MAX) {
        vkDestroyBuffer(device_, ref.buffer, nullptr);
        return {};
    }

    VkMemoryAllocateFlagsInfo flags_info{};
    flags_info.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO;
    flags_info.flags = VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT;

    VkMemoryAllocateInfo mai{};
    mai.sType           = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
    mai.pNext           = &flags_info;
    mai.allocationSize  = req.size;
    mai.memoryTypeIndex = mem_idx;

    if (vkAllocateMemory(device_, &mai, nullptr, &ref.memory) != VK_SUCCESS) {
        vkDestroyBuffer(device_, ref.buffer, nullptr);
        return {};
    }

    if (vkBindBufferMemory(device_, ref.buffer, ref.memory, 0) != VK_SUCCESS) {
        vkFreeMemory(device_, ref.memory, nullptr);
        vkDestroyBuffer(device_, ref.buffer, nullptr);
        return {};
    }

    if (vkMapMemory(device_, ref.memory, 0, VK_WHOLE_SIZE, 0, &ref.host_ptr) != VK_SUCCESS) {
        vkFreeMemory(device_, ref.memory, nullptr);
        vkDestroyBuffer(device_, ref.buffer, nullptr);
        return {};
    }

    VkBufferDeviceAddressInfo bda_info{};
    bda_info.sType  = VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO;
    bda_info.buffer = ref.buffer;
    ref.bda          = pfn_get_bda_(device_, &bda_info);
    ref.size         = alloc_sz;
    ref.offset       = 0;
    ref.mem_type_idx = mem_idx;
    ref.is_suballoc  = false;
    return ref;
}

void VkRuntime::free_buffer(VkBufferRef& ref) {
    if (device_ == VK_NULL_HANDLE || ref.is_suballoc) {
        ref = {};
        return;
    }
    if (ref.memory != VK_NULL_HANDLE) {
        if (ref.host_ptr) {
            vkUnmapMemory(device_, ref.memory);
        }
        vkFreeMemory(device_, ref.memory, nullptr);
    }
    if (ref.buffer != VK_NULL_HANDLE) {
        vkDestroyBuffer(device_, ref.buffer, nullptr);
    }
    ref = {};
}

VkComputePipeline VkRuntime::create_pipeline_from_file(const std::string& spv_path,
                                                       uint32_t push_constant_bytes,
                                                       uint32_t required_subgroup_size,
                                                       const std::vector<VkSpecEntry>& specs,
                                                       std::string* err) {
    std::ifstream ifs(spv_path, std::ios::binary | std::ios::ate);
    if (!ifs) {
        if (err) *err = "Failed to open SPIR-V file: " + spv_path;
        return {};
    }
    const std::streamsize byte_len = ifs.tellg();
    if (byte_len <= 0 || (byte_len % 4) != 0) {
        if (err) *err = "Invalid SPIR-V file size: " + spv_path;
        return {};
    }
    ifs.seekg(0, std::ios::beg);
    std::vector<uint32_t> words(static_cast<size_t>(byte_len) / 4);
    if (!ifs.read(reinterpret_cast<char*>(words.data()), byte_len)) {
        if (err) *err = "Failed to read SPIR-V file: " + spv_path;
        return {};
    }
    return create_pipeline_from_spv(words.data(), words.size(), spv_path, push_constant_bytes, required_subgroup_size, specs, err);
}

VkComputePipeline VkRuntime::create_pipeline_from_spv(const uint32_t* spv_words,
                                                      size_t word_count,
                                                      const std::string& name,
                                                      uint32_t push_constant_bytes,
                                                      uint32_t required_subgroup_size,
                                                      const std::vector<VkSpecEntry>& specs,
                                                      std::string* err) {
    VkComputePipeline out{};
    out.name = name;
    out.push_constant_bytes = push_constant_bytes;

    VkShaderModuleCreateInfo sm_ci{};
    sm_ci.sType    = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
    sm_ci.codeSize = word_count * sizeof(uint32_t);
    sm_ci.pCode    = spv_words;
    VkResult res = vkCreateShaderModule(device_, &sm_ci, nullptr, &out.module);
    if (res != VK_SUCCESS) {
        if (err) *err = vk_err_str("vkCreateShaderModule", res);
        return {};
    }

    VkPushConstantRange pc_range{};
    pc_range.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
    pc_range.offset     = 0;
    pc_range.size       = push_constant_bytes;

    VkPipelineLayoutCreateInfo pl_ci{};
    pl_ci.sType                  = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
    pl_ci.setLayoutCount         = 0;
    pl_ci.pSetLayouts            = nullptr;
    pl_ci.pushConstantRangeCount = push_constant_bytes > 0 ? 1u : 0u;
    pl_ci.pPushConstantRanges    = push_constant_bytes > 0 ? &pc_range : nullptr;
    res = vkCreatePipelineLayout(device_, &pl_ci, nullptr, &out.layout);
    if (res != VK_SUCCESS) {
        vkDestroyShaderModule(device_, out.module, nullptr);
        if (err) *err = vk_err_str("vkCreatePipelineLayout", res);
        return {};
    }

    std::vector<VkSpecializationMapEntry> map_entries;
    std::vector<uint32_t> spec_vals;
    VkSpecializationInfo spec_info{};
    if (!specs.empty()) {
        map_entries.reserve(specs.size());
        spec_vals.reserve(specs.size());
        for (size_t i = 0; i < specs.size(); ++i) {
            VkSpecializationMapEntry e{};
            e.constantID = specs[i].id;
            e.offset     = static_cast<uint32_t>(i * sizeof(uint32_t));
            e.size       = sizeof(uint32_t);
            map_entries.push_back(e);
            spec_vals.push_back(specs[i].value);
        }
        spec_info.mapEntryCount = static_cast<uint32_t>(map_entries.size());
        spec_info.pMapEntries   = map_entries.data();
        spec_info.dataSize      = spec_vals.size() * sizeof(uint32_t);
        spec_info.pData         = spec_vals.data();
    }

    VkPipelineShaderStageRequiredSubgroupSizeCreateInfo req_sg{};
    req_sg.sType                = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_REQUIRED_SUBGROUP_SIZE_CREATE_INFO;
    req_sg.requiredSubgroupSize = required_subgroup_size;

    const bool use_req_sg = (required_subgroup_size > 0 &&
                             caps_.has_subgroup_size_ctrl &&
                             required_subgroup_size >= caps_.min_subgroup_size &&
                             required_subgroup_size <= caps_.max_subgroup_size);

    VkPipelineShaderStageCreateInfo stage_ci{};
    stage_ci.sType               = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    stage_ci.pNext               = use_req_sg ? &req_sg : nullptr;
    stage_ci.flags               = use_req_sg ? static_cast<VkPipelineShaderStageCreateFlags>(VK_PIPELINE_SHADER_STAGE_CREATE_REQUIRE_FULL_SUBGROUPS_BIT) : 0u;
    stage_ci.stage               = VK_SHADER_STAGE_COMPUTE_BIT;
    stage_ci.module              = out.module;
    stage_ci.pName               = "main";
    stage_ci.pSpecializationInfo = specs.empty() ? nullptr : &spec_info;

    VkComputePipelineCreateInfo cp_ci{};
    cp_ci.sType  = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
    cp_ci.stage  = stage_ci;
    cp_ci.layout = out.layout;

    res = vkCreateComputePipelines(device_, pipe_cache_, 1, &cp_ci, nullptr, &out.pipeline);
    if (res != VK_SUCCESS) {
        vkDestroyPipelineLayout(device_, out.layout, nullptr);
        vkDestroyShaderModule(device_, out.module, nullptr);
        if (err) *err = vk_err_str(("vkCreateComputePipelines(" + name + ")").c_str(), res);
        return {};
    }
    return out;
}

void VkRuntime::destroy_pipeline(VkComputePipeline& p) {
    if (device_ != VK_NULL_HANDLE) {
        if (p.pipeline != VK_NULL_HANDLE) vkDestroyPipeline(device_, p.pipeline, nullptr);
        if (p.layout != VK_NULL_HANDLE)   vkDestroyPipelineLayout(device_, p.layout, nullptr);
        if (p.module != VK_NULL_HANDLE)   vkDestroyShaderModule(device_, p.module, nullptr);
    }
    p = {};
}

VkCommandBuffer VkRuntime::alloc_command_buffer() {
    VkCommandBufferAllocateInfo ai{};
    ai.sType              = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
    ai.commandPool        = cmd_pool_;
    ai.level              = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    ai.commandBufferCount = 1;
    VkCommandBuffer cb = VK_NULL_HANDLE;
    vkAllocateCommandBuffers(device_, &ai, &cb);
    return cb;
}

void VkRuntime::free_command_buffer(VkCommandBuffer cb) {
    if (device_ != VK_NULL_HANDLE && cmd_pool_ != VK_NULL_HANDLE && cb != VK_NULL_HANDLE) {
        vkFreeCommandBuffers(device_, cmd_pool_, 1, &cb);
    }
}

VkFence VkRuntime::create_fence(bool signaled) {
    VkFenceCreateInfo fi{};
    fi.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO;
    fi.flags = signaled ? static_cast<VkFenceCreateFlags>(VK_FENCE_CREATE_SIGNALED_BIT) : 0u;
    VkFence f = VK_NULL_HANDLE;
    vkCreateFence(device_, &fi, nullptr, &f);
    return f;
}

void VkRuntime::destroy_fence(VkFence fence) {
    if (device_ != VK_NULL_HANDLE && fence != VK_NULL_HANDLE) {
        vkDestroyFence(device_, fence, nullptr);
    }
}

VkSemaphore VkRuntime::create_timeline_semaphore(uint64_t initial_value) {
    VkSemaphoreTypeCreateInfo type_ci{};
    type_ci.sType         = VK_STRUCTURE_TYPE_SEMAPHORE_TYPE_CREATE_INFO;
    type_ci.semaphoreType = VK_SEMAPHORE_TYPE_TIMELINE;
    type_ci.initialValue  = initial_value;

    VkSemaphoreCreateInfo ci{};
    ci.sType = VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO;
    ci.pNext = &type_ci;

    VkSemaphore sem = VK_NULL_HANDLE;
    vkCreateSemaphore(device_, &ci, nullptr, &sem);
    return sem;
}

void VkRuntime::destroy_semaphore(VkSemaphore sem) {
    if (device_ != VK_NULL_HANDLE && sem != VK_NULL_HANDLE) {
        vkDestroySemaphore(device_, sem, nullptr);
    }
}

void VkRuntime::begin_cmd(VkCommandBuffer cb, bool one_time_submit) {
    vkResetCommandBuffer(cb, 0);
    VkCommandBufferBeginInfo bi{};
    bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
    bi.flags = one_time_submit ? static_cast<VkCommandBufferUsageFlags>(VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT) : 0u;
    vkBeginCommandBuffer(cb, &bi);
}

void VkRuntime::end_cmd(VkCommandBuffer cb) {
    vkEndCommandBuffer(cb);
}

void VkRuntime::cmd_barrier_compute(VkCommandBuffer cb) {
    VkMemoryBarrier mb{};
    mb.sType         = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
    mb.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
    mb.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_INDIRECT_COMMAND_READ_BIT;
    vkCmdPipelineBarrier(
        cb,
        VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
        VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_DRAW_INDIRECT_BIT,
        0, 1, &mb, 0, nullptr, 0, nullptr);
}

void VkRuntime::cmd_barrier_host_read(VkCommandBuffer cb) {
    VkMemoryBarrier mb{};
    mb.sType         = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
    mb.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT;
    mb.dstAccessMask = VK_ACCESS_HOST_READ_BIT | VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
    vkCmdPipelineBarrier(
        cb,
        VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT,
        VK_PIPELINE_STAGE_HOST_BIT | VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
        0, 1, &mb, 0, nullptr, 0, nullptr);
}

void VkRuntime::cmd_barrier_transfer_to_compute(VkCommandBuffer cb) {
    VkMemoryBarrier mb{};
    mb.sType         = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
    mb.srcAccessMask = VK_ACCESS_HOST_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT;
    mb.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_INDIRECT_COMMAND_READ_BIT;
    vkCmdPipelineBarrier(
        cb,
        VK_PIPELINE_STAGE_HOST_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT,
        VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_DRAW_INDIRECT_BIT,
        0, 1, &mb, 0, nullptr, 0, nullptr);
}

void VkRuntime::cmd_dispatch(VkCommandBuffer cb,
                             const VkComputePipeline& p,
                             const void* push_data,
                             uint32_t push_bytes,
                             uint32_t gx, uint32_t gy, uint32_t gz) {
    vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, p.pipeline);
    if (push_data && push_bytes > 0) {
        vkCmdPushConstants(cb, p.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, push_bytes, push_data);
    }
    vkCmdDispatch(cb, gx, gy, gz);
}

void VkRuntime::cmd_dispatch_indirect(VkCommandBuffer cb,
                                      const VkComputePipeline& p,
                                      const void* push_data,
                                      uint32_t push_bytes,
                                      VkBuffer indirect_buf,
                                      VkDeviceSize indirect_offset) {
    vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, p.pipeline);
    if (push_data && push_bytes > 0) {
        vkCmdPushConstants(cb, p.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, push_bytes, push_data);
    }
    vkCmdDispatchIndirect(cb, indirect_buf, indirect_offset);
}

void VkRuntime::set_fence_spin_us(uint64_t us) {
    const uint64_t clamped = std::min<uint64_t>(us, kMaxFenceSpinUs);
    fence_spin_ns_ = clamped * 1000ULL;
}

double VkRuntime::submit_and_wait(VkCommandBuffer cb, VkFence fence) {
    VkFence f = (fence != VK_NULL_HANDLE) ? fence : default_fence_;
    vkResetFences(device_, 1, &f);

    VkSubmitInfo si{};
    si.sType              = VK_STRUCTURE_TYPE_SUBMIT_INFO;
    si.commandBufferCount = 1;
    si.pCommandBuffers    = &cb;

    auto t0 = std::chrono::steady_clock::now();
    vkQueueSubmit(queue_, 1, &si, f);
    wait_fence(f, UINT64_MAX);
    auto t1 = std::chrono::steady_clock::now();
    return std::chrono::duration<double, std::milli>(t1 - t0).count();
}

void VkRuntime::submit_async(VkCommandBuffer cb, VkFence fence) {
    vkResetFences(device_, 1, &fence);
    VkSubmitInfo si{};
    si.sType              = VK_STRUCTURE_TYPE_SUBMIT_INFO;
    si.commandBufferCount = 1;
    si.pCommandBuffers    = &cb;
    vkQueueSubmit(queue_, 1, &si, fence);
}

void VkRuntime::wait_fence(VkFence fence, uint64_t timeout_ns) {
    if (device_ == VK_NULL_HANDLE || fence == VK_NULL_HANDLE) {
        return;
    }

    // Legacy kernel-sleep path when STRIX_FENCE_SPIN_US=0 or zero timeout.
    if (fence_spin_ns_ == 0ULL || timeout_ns == 0ULL) {
        vkWaitForFences(device_, 1, &fence, VK_TRUE, timeout_ns);
        return;
    }

    PFN_vkGetFenceStatus get_status = pfn_get_fence_status_ ? pfn_get_fence_status_ : vkGetFenceStatus;

    // Fast path: check once before reading the clock.
    VkResult st = get_status(device_, fence);
    if (st == VK_SUCCESS || st != VK_NOT_READY) {
        return;
    }

    // Hybrid user-space spin-then-sleep (AMD Loom completion_spin_ns technique):
    // Poll vkGetFenceStatus with _mm_pause() up to fence_spin_ns_ to avoid Linux
    // drm_syncobj IRQ + scheduler wakeup latency on short decode submits, then
    // fall back to vkWaitForFences so long prefill CBs do not burn CPU/APU TDP.
    const uint64_t spin_ns = std::min<uint64_t>(fence_spin_ns_, timeout_ns);
    const auto spin_start = std::chrono::steady_clock::now();
    const auto spin_deadline = spin_start + std::chrono::nanoseconds(static_cast<int64_t>(spin_ns));

    while (true) {
        cpu_relax();
        cpu_relax();
        cpu_relax();
        cpu_relax();

        st = get_status(device_, fence);
        if (st == VK_SUCCESS || st != VK_NOT_READY) {
            return;
        }

        const auto now = std::chrono::steady_clock::now();
        if (now >= spin_deadline) {
            if (timeout_ns == UINT64_MAX) {
                vkWaitForFences(device_, 1, &fence, VK_TRUE, UINT64_MAX);
            } else {
                const auto elapsed_ns = std::chrono::duration_cast<std::chrono::nanoseconds>(now - spin_start).count();
                if (elapsed_ns < 0) {
                    vkWaitForFences(device_, 1, &fence, VK_TRUE, timeout_ns);
                } else if (static_cast<uint64_t>(elapsed_ns) < timeout_ns) {
                    vkWaitForFences(device_, 1, &fence, VK_TRUE, timeout_ns - static_cast<uint64_t>(elapsed_ns));
                }
            }
            return;
        }
    }
}

void VkRuntime::wait_idle() {
    if (device_ != VK_NULL_HANDLE) {
        vkDeviceWaitIdle(device_);
    }
}

} // namespace strix
