// SPDX-License-Identifier: MIT
// PS5 Direct-Vulkan (RADV gfx1013 Wave64) & Linux RADV UMA Compute Backend for PS5-MAGI-2 (Title PPSA99196).
// Honors Shared PS5 Driver Integration Contract:
//   - Links directly to RADV's vk_icdGetInstanceProcAddr without a Vulkan loader on PS5
//   - Sets isolated RADV_PS5_PROFILE_CACHE_ID ("c9a47e21b6084f3d91e52a70c48b19f6") before Vulkan init
//   - Prefers non-graphics compute queue family (queue_family_index != 0) for GL2 retention
//   - Suballocates Direct-RAM / UMA banks strictly <= 1.987 GiB (MAGI2_MAX_BANK_BYTES)
//   - Validates every SPIR-V shader < 32,768 B (32 KiB RDNA 2 SQC I-cache ceiling)
#pragma once

#include "magi2_format.h"

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>

#if defined(MAGI2_ENABLE_VULKAN) && MAGI2_ENABLE_VULKAN
#if defined(__PROSPERO__) || defined(MAGI2_STATIC_RADV_ICD)
#define VK_NO_PROTOTYPES
#endif
#include <vulkan/vulkan.h>
#include "magi2_embedded_spirv.h"

#if defined(__PROSPERO__) || defined(MAGI2_STATIC_RADV_ICD)
extern "C" VKAPI_ATTR PFN_vkVoidFunction VKAPI_CALL vk_icdGetInstanceProcAddr(VkInstance instance, const char * name);
#endif
#endif

namespace magi2 {

static constexpr const char * kMagi2RadvProfileCacheId = "c9a47e21b6084f3d91e52a70c48b19f6";

enum Magi2PipeId : std::uint32_t {
    kPipeMhc         = 0, // ps5_magi2_rmsnorm_mhc.comp (7 bindings, 32 B push)
    kPipeAttn        = 1, // ps5_magi2_rope_sink_gqa.comp (13 bindings, 32 B push)
    kPipeLinear      = 2, // ps5_magi2_swiglu7_iq4.comp (6 bindings, 32 B push)
    kPipeMoe         = 3, // ps5_magi2_moe_iq2.comp (6 bindings, 32 B push)
    kPipeV3UnpackRot = 4, // ps5_magi2_v3_unpack_rot.comp (6 bindings, 32 B push)
    kPipeV3Gemm      = 5, // ps5_magi2_v3_gemm.comp (6 bindings, 32 B push)
    kPipeV3Attn      = 6, // ps5_magi2_v3_flash_attn.comp (13 bindings, 32 B push)
    kPipeV3Comm      = 7, // ps5_magi2_v3_tp_comm.comp (6 bindings, 32 B push)
    kPipeV3GemmFast  = 8, // ps5_magi2_v3_gemm_fast.comp (6 bindings, 32 B push)
    kPipeCount       = 9,
};

struct PushMhc {
    std::uint32_t num_rows;
    std::uint32_t hidden_size;
    std::uint32_t num_modality;
    std::uint32_t mode;
    float         rms_eps;
    float         sinkhorn_eps;
    std::uint32_t has_weight;
    std::uint32_t bf16_round;
};

struct PushAttn {
    std::uint32_t seq_total;
    std::uint32_t seq_valid;
    std::uint32_t num_heads_q;
    std::uint32_t num_heads_kv;
    std::uint32_t num_modality;
    std::uint32_t pass_mode;
    float         rms_eps;
    float         softmax_scale;
};

struct PushLinear {
    std::uint32_t num_rows;
    std::uint32_t in_features;
    std::uint32_t out_features;
    std::uint32_t num_modality;
    std::uint32_t weight_dtype;
    std::uint32_t op_mode;
    std::uint32_t has_bias;
    std::uint32_t bf16_round;
};

struct PushMoe {
    std::uint32_t num_tiles_or_elems;
    std::uint32_t tok_ids_u32_off;
    std::uint32_t head_idx;
    std::uint32_t num_heads;
    std::uint32_t d_head;
    std::uint32_t expert_interm;
    std::uint32_t expert_stride_bytes;
    std::uint32_t mode_and_gu_off;
};

struct PushV3Util {
    std::uint32_t op_mode;
    std::uint32_t rows_or_tokens;
    std::uint32_t cols_or_dim;
    std::uint32_t param_a;
    std::uint32_t param_b;
    std::uint32_t param_c;
    std::uint32_t param_d;
    std::uint32_t param_e;
};

struct PushV3Gemm {
    std::uint32_t num_rows;
    std::uint32_t in_features;
    std::uint32_t out_features;
    std::uint32_t num_modality;
    std::uint32_t weight_dtype;
    std::uint32_t op_mode;
    std::uint32_t flags;
    std::uint32_t moe_rows_per_expert;
};

static_assert(sizeof(PushMhc) == 32, "PushMhc must be 32 bytes");
static_assert(sizeof(PushAttn) == 32, "PushAttn must be 32 bytes");
static_assert(sizeof(PushLinear) == 32, "PushLinear must be 32 bytes");
static_assert(sizeof(PushMoe) == 32, "PushMoe must be 32 bytes");
static_assert(sizeof(PushV3Util) == 32, "PushV3Util must be 32 bytes");
static_assert(sizeof(PushV3Gemm) == 32, "PushV3Gemm must be 32 bytes");

struct VulkanDeviceInfo {
    bool          initialized        = false;
    char          device_name[256]   = {};
    std::uint32_t queue_family_index = 0;
    bool          non_gfx_compute_q  = false;
    std::uint32_t subgroup_size      = 0;
    bool          shader_fp16        = false;
    bool          shader_int8        = false;
    bool          gpu_timestamps     = false;
    float         timestamp_period_ns= 0.0f;
};

enum GpuProfCat : std::uint32_t {
    kGpuCatAttn         = 0u,
    kGpuCatMoeGemm      = 1u,
    kGpuCatTrunkGemm    = 2u,
    kGpuCatMoeUnpack    = 3u,
    kGpuCatTrunkUnpack  = 4u,
    kGpuCatMhcNormRot   = 5u,
    kGpuCatRouterMisc   = 6u,
    kGpuCatWireComm     = 7u,
    kGpuCatCount        = 8u,
};

enum GpuProfSubCat : std::uint32_t {
    kGpuSubNone         = 0u,
    kGpuSubTrkQkv       = 1u,
    kGpuSubTrkAttnPrj   = 2u,
    kGpuSubTrkSplit     = 3u,
    kGpuSubTrkMerge     = 4u,
    kGpuSubTrkSharedGu  = 5u,
    kGpuSubTrkSharedDn  = 6u,
    kGpuSubTrkModGu     = 7u,
    kGpuSubTrkModDn     = 8u,
    kGpuSubTrkDenseGu   = 9u,
    kGpuSubTrkDenseDn   = 10u,
    kGpuSubTrkRouterGate= 11u,
    kGpuSubMoeGu        = 12u,
    kGpuSubMoeDn        = 13u,
    kGpuSubAttnPass0    = 14u,
    kGpuSubAttnMain     = 15u,
    kGpuSubCount        = 16u,
};

struct GpuStepTimestampProfile {
    std::uint64_t cb_active_us        = 0u;
    std::uint64_t kernel_sum_us       = 0u;
    std::uint64_t barrier_ovh_us      = 0u;
    std::uint64_t inter_cb_gap_us     = 0u;
    std::uint64_t cat_us[kGpuCatCount]{};
    std::uint64_t sub_us[kGpuSubCount]{};
    std::uint32_t cb_submits          = 0u;
    std::uint32_t dispatches          = 0u;
};

#if defined(MAGI2_ENABLE_VULKAN) && MAGI2_ENABLE_VULKAN

struct UmaBuffer {
    VkBuffer       buffer = VK_NULL_HANDLE;
    VkDeviceMemory memory = VK_NULL_HANDLE;
    std::uint8_t * mapped = nullptr;
    std::size_t    size   = 0;
};

struct BufferSpan {
    VkBuffer       buffer = VK_NULL_HANDLE;
    VkDeviceSize   offset = 0;
    VkDeviceSize   range  = 0;
    std::uint8_t * ptr    = nullptr;
};

inline BufferSpan make_span(const UmaBuffer & b, std::size_t off = 0, std::size_t len = 0) noexcept {
    const std::size_t actual_len = (len == 0 && b.size > off) ? (b.size - off) : len;
    return BufferSpan{
        b.buffer,
        static_cast<VkDeviceSize>(off),
        static_cast<VkDeviceSize>(actual_len > 0 ? actual_len : 4u),
        b.mapped ? (b.mapped + off) : nullptr,
    };
}

class Magi2VulkanContext {
public:
    static constexpr std::uint32_t kMaxSetsPerPipe    = 256u;
    static constexpr std::uint32_t kMaxDispsTimedSlot = 510u;
    static constexpr std::uint32_t kMaxQueriesPerSlot = 2u + 2u * kMaxDispsTimedSlot; // 1022 queries/slot
    static constexpr std::uint32_t kPipeBindings[kPipeCount] = {7u, 13u, 6u, 6u, 6u, 6u, 13u, 6u, 6u};

    Magi2VulkanContext() noexcept = default;
    ~Magi2VulkanContext() noexcept { shutdown(); }

    Magi2VulkanContext(const Magi2VulkanContext &) = delete;
    Magi2VulkanContext & operator=(const Magi2VulkanContext &) = delete;

    bool init() noexcept {
        if (info_.initialized) return true;

        ::setenv("RADV_PS5_PROFILE_CACHE_ID", kMagi2RadvProfileCacheId, 1);

        if (sizeof(kSpvPs5Magi2RmsnormMhc) >= MAGI2_MAX_SPIRV_BYTES ||
            sizeof(kSpvPs5Magi2RopeSinkGqa) >= MAGI2_MAX_SPIRV_BYTES ||
            sizeof(kSpvPs5Magi2Swiglu7Iq4) >= MAGI2_MAX_SPIRV_BYTES ||
            sizeof(kSpvPs5Magi2MoeIq2) >= MAGI2_MAX_SPIRV_BYTES ||
            sizeof(kSpvPs5Magi2V3UnpackRot) >= MAGI2_MAX_SPIRV_BYTES ||
            sizeof(kSpvPs5Magi2V3Gemm) >= MAGI2_MAX_SPIRV_BYTES ||
            sizeof(kSpvPs5Magi2V3FlashAttn) >= MAGI2_MAX_SPIRV_BYTES ||
            sizeof(kSpvPs5Magi2V3TpComm) >= MAGI2_MAX_SPIRV_BYTES ||
            sizeof(kSpvPs5Magi2V3GemmFast) >= MAGI2_MAX_SPIRV_BYTES) {
            return false;
        }

#if defined(__PROSPERO__) || defined(MAGI2_STATIC_RADV_ICD)
        pfn_create_instance_ = reinterpret_cast<PFN_vkCreateInstance>(
            vk_icdGetInstanceProcAddr(VK_NULL_HANDLE, "vkCreateInstance"));
        if (!pfn_create_instance_) return false;
#else
        pfn_create_instance_ = &vkCreateInstance;
#endif

        VkApplicationInfo app_info{};
        app_info.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO;
        app_info.pApplicationName = "PS5-MAGI-2-PPSA99196";
        app_info.applicationVersion = VK_MAKE_VERSION(1, 0, 0);
        app_info.pEngineName = "PS5-MAGI-2-Wave64";
        app_info.engineVersion = VK_MAKE_VERSION(1, 0, 0);
        app_info.apiVersion = VK_API_VERSION_1_2;

        VkInstanceCreateInfo ici{};
        ici.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO;
        ici.pApplicationInfo = &app_info;
        if (pfn_create_instance_(&ici, nullptr, &instance_) != VK_SUCCESS) {
            return false;
        }

        if (!resolve_instance_dispatch()) {
            shutdown();
            return false;
        }

        std::uint32_t gpu_count = 0;
        if (pfn_enum_phys_(instance_, &gpu_count, nullptr) != VK_SUCCESS || gpu_count == 0) {
            shutdown();
            return false;
        }
        VkPhysicalDevice gpus[4]{};
        if (gpu_count > 4) gpu_count = 4;
        pfn_enum_phys_(instance_, &gpu_count, gpus);
        phys_ = gpus[0];

        VkPhysicalDeviceSubgroupProperties sg_props{};
        sg_props.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_PROPERTIES;
        VkPhysicalDeviceProperties2 props2{};
        props2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2;
        props2.pNext = &sg_props;
        pfn_get_props2_(phys_, &props2);
        std::strncpy(info_.device_name, props2.properties.deviceName, sizeof(info_.device_name) - 1);
        info_.subgroup_size       = sg_props.subgroupSize;
        info_.timestamp_period_ns = props2.properties.limits.timestampPeriod;
        pfn_get_mem_props_(phys_, &mem_props_);

        std::uint32_t qf_count = 0;
        pfn_get_qf_props_(phys_, &qf_count, nullptr);
        VkQueueFamilyProperties qfs[16]{};
        if (qf_count > 16) qf_count = 16;
        pfn_get_qf_props_(phys_, &qf_count, qfs);

        std::uint32_t chosen_qf = UINT32_MAX;
        for (std::uint32_t i = 0; i < qf_count; ++i) {
            if ((qfs[i].queueFlags & VK_QUEUE_COMPUTE_BIT) && !(qfs[i].queueFlags & VK_QUEUE_GRAPHICS_BIT)) {
                chosen_qf = i;
                info_.non_gfx_compute_q = true;
                break;
            }
        }
        if (chosen_qf == UINT32_MAX) {
            for (std::uint32_t i = 0; i < qf_count; ++i) {
                if (qfs[i].queueFlags & VK_QUEUE_COMPUTE_BIT) {
                    chosen_qf = i;
                    break;
                }
            }
        }
        if (chosen_qf == UINT32_MAX) {
            shutdown();
            return false;
        }
        info_.queue_family_index = chosen_qf;
        const std::uint32_t ts_valid_bits = qfs[chosen_qf].timestampValidBits;
        ts_valid_mask_ = (ts_valid_bits >= 64u)
                             ? ~static_cast<std::uint64_t>(0u)
                             : ((ts_valid_bits > 0u) ? ((static_cast<std::uint64_t>(1u) << ts_valid_bits) - 1u) : 0u);

        VkPhysicalDeviceVulkan12Features feat12_avail{};
        feat12_avail.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES;
        VkPhysicalDeviceFeatures2 feat2{};
        feat2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
        feat2.pNext = &feat12_avail;
        if (pfn_get_features2_) {
            pfn_get_features2_(phys_, &feat2);
        }
        VkPhysicalDeviceVulkan12Features feat12_en{};
        feat12_en.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES;
        if (feat12_avail.shaderFloat16) {
            feat12_en.shaderFloat16 = VK_TRUE;
            info_.shader_fp16 = true;
        }
        if (feat12_avail.shaderInt8) {
            feat12_en.shaderInt8 = VK_TRUE;
            info_.shader_int8 = true;
        }

        const float q_prio = 1.0f;
        VkDeviceQueueCreateInfo dqci{};
        dqci.sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO;
        dqci.queueFamilyIndex = chosen_qf;
        dqci.queueCount = 1;
        dqci.pQueuePriorities = &q_prio;

        VkDeviceCreateInfo dci{};
        dci.sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO;
        dci.pNext = (info_.shader_fp16 || info_.shader_int8) ? &feat12_en : nullptr;
        dci.queueCreateInfoCount = 1;
        dci.pQueueCreateInfos = &dqci;
        if (pfn_create_device_(phys_, &dci, nullptr, &device_) != VK_SUCCESS) {
            shutdown();
            return false;
        }
        if (!resolve_device_dispatch()) {
            shutdown();
            return false;
        }
        pfn_get_device_queue_(device_, chosen_qf, 0, &queue_);

        const std::uint32_t * spv_codes[kPipeCount] = {
            kSpvPs5Magi2RmsnormMhc,
            kSpvPs5Magi2RopeSinkGqa,
            kSpvPs5Magi2Swiglu7Iq4,
            kSpvPs5Magi2MoeIq2,
            kSpvPs5Magi2V3UnpackRot,
            kSpvPs5Magi2V3Gemm,
            kSpvPs5Magi2V3FlashAttn,
            kSpvPs5Magi2V3TpComm,
            kSpvPs5Magi2V3GemmFast,
        };
        const std::size_t spv_sizes[kPipeCount] = {
            sizeof(kSpvPs5Magi2RmsnormMhc),
            sizeof(kSpvPs5Magi2RopeSinkGqa),
            sizeof(kSpvPs5Magi2Swiglu7Iq4),
            sizeof(kSpvPs5Magi2MoeIq2),
            sizeof(kSpvPs5Magi2V3UnpackRot),
            sizeof(kSpvPs5Magi2V3Gemm),
            sizeof(kSpvPs5Magi2V3FlashAttn),
            sizeof(kSpvPs5Magi2V3TpComm),
            sizeof(kSpvPs5Magi2V3GemmFast),
        };

        const std::uint32_t v3_first_pipe = info_.shader_fp16 ? kPipeCount : 4u;
        for (std::uint32_t p = 0; p < v3_first_pipe; ++p) {
            if (!create_shader_module(spv_codes[p], spv_sizes[p], &shaders_[p]) ||
                !create_compute_pipeline(p, shaders_[p])) {
                shutdown();
                return false;
            }
        }

        // Pre-allocate 2-bank double-buffered descriptor pool + command pools + fences (v12 A-5: zero CPU<->GPU fence drain)
        VkDescriptorPoolSize pool_sz{};
        pool_sz.type = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        pool_sz.descriptorCount = 2u * kMaxSetsPerPipe * (7u + 13u + 6u + 6u + 6u + 6u + 13u + 6u + 6u);

        VkDescriptorPoolCreateInfo dpci{};
        dpci.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
        dpci.maxSets = 2u * kMaxSetsPerPipe * kPipeCount;
        dpci.poolSizeCount = 1;
        dpci.pPoolSizes = &pool_sz;
        if (pfn_create_desc_pool_(device_, &dpci, nullptr, &desc_pool_) != VK_SUCCESS) {
            shutdown();
            return false;
        }

        for (std::uint32_t s = 0; s < 2u; ++s) {
            for (std::uint32_t p = 0; p < v3_first_pipe; ++p) {
                VkDescriptorSetLayout layouts[kMaxSetsPerPipe];
                for (std::uint32_t i = 0; i < kMaxSetsPerPipe; ++i) layouts[i] = ds_layouts_[p];
                VkDescriptorSetAllocateInfo dsai{};
                dsai.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
                dsai.descriptorPool = desc_pool_;
                dsai.descriptorSetCount = kMaxSetsPerPipe;
                dsai.pSetLayouts = layouts;
                if (pfn_alloc_desc_sets_(device_, &dsai, desc_sets_[s][p]) != VK_SUCCESS) {
                    shutdown();
                    return false;
                }
            }

            VkCommandPoolCreateInfo cpci{};
            cpci.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
            cpci.queueFamilyIndex = chosen_qf;
            if (pfn_create_cmd_pool_(device_, &cpci, nullptr, &cmd_pools_[s]) != VK_SUCCESS) {
                shutdown();
                return false;
            }

            VkCommandBufferAllocateInfo cbai{};
            cbai.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
            cbai.commandPool = cmd_pools_[s];
            cbai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
            cbai.commandBufferCount = 1;
            if (pfn_alloc_cmd_bufs_(device_, &cbai, &cmds_[s]) != VK_SUCCESS) {
                shutdown();
                return false;
            }

            VkFenceCreateInfo fci{};
            fci.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO;
            if (pfn_create_fence_(device_, &fci, nullptr, &fences_[s]) != VK_SUCCESS) {
                shutdown();
                return false;
            }
            slot_submitted_[s] = false;
            slot_disp_count_[s] = 0u;
            slot_q_valid_[s]    = false;
        }
        ts_enabled_ = false;
        if (ts_valid_mask_ != 0u && info_.timestamp_period_ns > 0.0f &&
            pfn_create_query_pool_ && pfn_destroy_query_pool_ &&
            pfn_cmd_reset_query_pool_ && pfn_cmd_write_ts_ && pfn_get_query_results_) {
            VkQueryPoolCreateInfo qpci{};
            qpci.sType      = VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO;
            qpci.queryType  = VK_QUERY_TYPE_TIMESTAMP;
            qpci.queryCount = kMaxQueriesPerSlot;
            if (pfn_create_query_pool_(device_, &qpci, nullptr, &query_pools_[0]) == VK_SUCCESS &&
                pfn_create_query_pool_(device_, &qpci, nullptr, &query_pools_[1]) == VK_SUCCESS) {
                ts_enabled_          = true;
                info_.gpu_timestamps = true;
            } else {
                for (std::uint32_t s = 0u; s < 2u; ++s) {
                    if (query_pools_[s] != VK_NULL_HANDLE) {
                        pfn_destroy_query_pool_(device_, query_pools_[s], nullptr);
                        query_pools_[s] = VK_NULL_HANDLE;
                    }
                }
            }
        }
        reset_step_gpu_profile();
        cur_slot_  = 0u;
        recording_ = false;

        info_.initialized = true;
        return true;
    }

    void shutdown() noexcept {
        if (device_ != VK_NULL_HANDLE) {
            if (pfn_device_wait_idle_) pfn_device_wait_idle_(device_);
            for (std::uint32_t s = 0; s < 2u; ++s) {
                if (query_pools_[s] != VK_NULL_HANDLE && pfn_destroy_query_pool_) {
                    pfn_destroy_query_pool_(device_, query_pools_[s], nullptr);
                    query_pools_[s] = VK_NULL_HANDLE;
                }
                if (fences_[s] != VK_NULL_HANDLE && pfn_destroy_fence_) {
                    pfn_destroy_fence_(device_, fences_[s], nullptr);
                    fences_[s] = VK_NULL_HANDLE;
                }
                if (cmd_pools_[s] != VK_NULL_HANDLE && pfn_destroy_cmd_pool_) {
                    pfn_destroy_cmd_pool_(device_, cmd_pools_[s], nullptr);
                    cmd_pools_[s] = VK_NULL_HANDLE;
                    cmds_[s] = VK_NULL_HANDLE;
                }
                slot_submitted_[s] = false;
            }
            if (desc_pool_ != VK_NULL_HANDLE && pfn_destroy_desc_pool_) {
                pfn_destroy_desc_pool_(device_, desc_pool_, nullptr);
                desc_pool_ = VK_NULL_HANDLE;
            }
            for (std::uint32_t p = 0; p < kPipeCount; ++p) {
                if (pipelines_[p] != VK_NULL_HANDLE && pfn_destroy_pipeline_) {
                    pfn_destroy_pipeline_(device_, pipelines_[p], nullptr);
                }
                if (pipe_layouts_[p] != VK_NULL_HANDLE && pfn_destroy_pipe_layout_) {
                    pfn_destroy_pipe_layout_(device_, pipe_layouts_[p], nullptr);
                }
                if (ds_layouts_[p] != VK_NULL_HANDLE && pfn_destroy_ds_layout_) {
                    pfn_destroy_ds_layout_(device_, ds_layouts_[p], nullptr);
                }
                if (shaders_[p] != VK_NULL_HANDLE && pfn_destroy_shader_) {
                    pfn_destroy_shader_(device_, shaders_[p], nullptr);
                }
                pipelines_[p] = VK_NULL_HANDLE;
                pipe_layouts_[p] = VK_NULL_HANDLE;
                ds_layouts_[p] = VK_NULL_HANDLE;
                shaders_[p] = VK_NULL_HANDLE;
            }
            if (pfn_destroy_device_) pfn_destroy_device_(device_, nullptr);
            device_ = VK_NULL_HANDLE;
        }
        if (instance_ != VK_NULL_HANDLE) {
            if (pfn_destroy_instance_) pfn_destroy_instance_(instance_, nullptr);
            instance_ = VK_NULL_HANDLE;
        }
        recording_ = false;
        cur_slot_  = 0u;
        slot_submitted_[0] = false;
        slot_submitted_[1] = false;
        ts_enabled_ = false;
        info_ = VulkanDeviceInfo{};
    }

    bool                     is_ready() const noexcept { return info_.initialized; }
    const VulkanDeviceInfo & info() const noexcept { return info_; }
    const char *             last_error() const noexcept { return last_err_; }

    std::uint64_t device_local_heap_bytes() const noexcept {
        std::uint64_t best = 0;
        for (std::uint32_t i = 0; i < mem_props_.memoryHeapCount; ++i) {
            if ((mem_props_.memoryHeaps[i].flags & VK_MEMORY_HEAP_DEVICE_LOCAL_BIT) != 0u) {
                if (mem_props_.memoryHeaps[i].size > best) best = mem_props_.memoryHeaps[i].size;
            }
        }
        return best;
    }

    bool alloc_uma_buffer(std::size_t nbytes, UmaBuffer & out, bool prefer_host_cached = false) noexcept {
        free_uma_buffer(out);
        if (!info_.initialized || nbytes == 0) return false;
        const std::size_t aligned = (nbytes + MAGI2_PS5_PAGE_ALIGN - 1u) & ~static_cast<std::size_t>(MAGI2_PS5_PAGE_ALIGN - 1u);
        if (aligned > MAGI2_MAX_BANK_BYTES) return false;

        VkBufferCreateInfo bci{};
        bci.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
        bci.size = static_cast<VkDeviceSize>(aligned);
        bci.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;
        bci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
        if (pfn_create_buffer_(device_, &bci, nullptr, &out.buffer) != VK_SUCCESS) {
            return false;
        }

        VkMemoryRequirements reqs{};
        pfn_get_buf_reqs_(device_, out.buffer, &reqs);
        if (reqs.size > MAGI2_MAX_BANK_BYTES) {
            pfn_destroy_buffer_(device_, out.buffer, nullptr);
            out.buffer = VK_NULL_HANDLE;
            return false;
        }

        // v12 A-1: When prefer_host_cached is true (e.g. 1GbE TCP wire TX/RX & CPU router/adapter readback buffers),
        // prefer PS5 RADV Onion WB HOST_CACHED coherent memory (20+ GB/s CPU reads vs ~300 MB/s uncached WC!).
        VkMemoryPropertyFlags wants[4]{};
        int n_passes = 0;
        if (prefer_host_cached) {
            wants[n_passes++] = VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT | VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                                VK_MEMORY_PROPERTY_HOST_COHERENT_BIT | VK_MEMORY_PROPERTY_HOST_CACHED_BIT;
            wants[n_passes++] = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT |
                                VK_MEMORY_PROPERTY_HOST_CACHED_BIT;
        }
        wants[n_passes++] = VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT | VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                            VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
        wants[n_passes++] = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;

        bool allocated = false;
        for (int pass = 0; pass < n_passes && !allocated; ++pass) {
            for (std::uint32_t i = 0; i < mem_props_.memoryTypeCount; ++i) {
                if ((reqs.memoryTypeBits & (1u << i)) == 0u) continue;
                const auto flags = mem_props_.memoryTypes[i].propertyFlags;
                if ((flags & wants[pass]) != wants[pass]) continue;
                const auto heap_sz = mem_props_.memoryHeaps[mem_props_.memoryTypes[i].heapIndex].size;
                if (heap_sz < reqs.size + (64ull << 20)) continue;

                VkMemoryAllocateInfo mai{};
                mai.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
                mai.allocationSize = reqs.size;
                mai.memoryTypeIndex = i;
                if (pfn_alloc_mem_(device_, &mai, nullptr, &out.memory) == VK_SUCCESS) {
                    allocated = true;
                    break;
                }
            }
        }
        if (!allocated) {
            std::snprintf(last_err_, sizeof(last_err_), "vkAllocateMemory_failed(%zu_MiB)", aligned >> 20u);
            pfn_destroy_buffer_(device_, out.buffer, nullptr);
            out.buffer = VK_NULL_HANDLE;
            return false;
        }
        if (pfn_bind_buf_mem_(device_, out.buffer, out.memory, 0) != VK_SUCCESS) {
            free_uma_buffer(out);
            return false;
        }
        void * ptr = nullptr;
        if (pfn_map_mem_(device_, out.memory, 0, static_cast<VkDeviceSize>(aligned), 0, &ptr) != VK_SUCCESS || !ptr) {
            free_uma_buffer(out);
            return false;
        }
        std::memset(ptr, 0, aligned);
        out.mapped = static_cast<std::uint8_t *>(ptr);
        out.size = aligned;
        return true;
    }

    void free_uma_buffer(UmaBuffer & buf) noexcept {
        if (device_ == VK_NULL_HANDLE) {
            buf = UmaBuffer{};
            return;
        }
        if (buf.mapped && buf.memory != VK_NULL_HANDLE && pfn_unmap_mem_) {
            pfn_unmap_mem_(device_, buf.memory);
        }
        if (buf.buffer != VK_NULL_HANDLE && pfn_destroy_buffer_) {
            pfn_destroy_buffer_(device_, buf.buffer, nullptr);
        }
        if (buf.memory != VK_NULL_HANDLE && pfn_free_mem_) {
            pfn_free_mem_(device_, buf.memory, nullptr);
        }
        buf = UmaBuffer{};
    }

    bool wait_slot(std::uint32_t s) noexcept {
        if (!slot_submitted_[s]) return true;
        // Avoid UINT64_MAX -> signed int64_t(-1) overflow on FreeBSD/PS5 winsys; poll in safe 2s windows up to 180s
        VkResult r = VK_TIMEOUT;
        for (int tries = 0; tries < 90 && r == VK_TIMEOUT; ++tries) {
            r = pfn_wait_fences_(device_, 1, &fences_[s], VK_TRUE, 2000000000ull);
        }
        slot_submitted_[s] = false;
        if (r != VK_SUCCESS) {
            std::snprintf(last_err_, sizeof(last_err_), "vkWaitForFences=%d", static_cast<int>(r));
            slot_q_valid_[s] = false;
            return false;
        }
        if (ts_enabled_ && slot_q_valid_[s]) {
            harvest_slot_timestamps(s);
            slot_q_valid_[s] = false;
        }
        return true;
    }

    void set_detail_kernels(bool enable) noexcept {
        (void)wait_submitted();
        ts_detail_kernels_ = enable;
    }

    void reset_step_gpu_profile(bool detail_kernels = false) noexcept {
        (void)wait_submitted();
        ts_detail_kernels_       = detail_kernels;
        prof_cb_active_ticks_    = 0u;
        prof_inter_cb_gap_ticks_ = 0u;
        prof_prev_cb_end_tick_   = 0u;
        prof_has_prev_cb_end_    = false;
        for (std::uint32_t c = 0u; c < kGpuCatCount; ++c) prof_cat_ticks_[c] = 0u;
        for (std::uint32_t sc = 0u; sc < kGpuSubCount; ++sc) prof_sub_ticks_[sc] = 0u;
        prof_cb_submits_         = 0u;
        prof_dispatches_         = 0u;
    }

    GpuStepTimestampProfile snapshot_step_gpu_profile() const noexcept {
        GpuStepTimestampProfile out{};
        const double ns_per_tick = static_cast<double>(info_.timestamp_period_ns);
        auto ticks_to_us = [&](std::uint64_t t) noexcept -> std::uint64_t {
            if (!ts_enabled_ || ns_per_tick <= 0.0) return 0u;
            return static_cast<std::uint64_t>((static_cast<double>(t) * ns_per_tick + 500.0) / 1000.0);
        };
        out.cb_active_us    = ticks_to_us(prof_cb_active_ticks_);
        out.inter_cb_gap_us = ticks_to_us(prof_inter_cb_gap_ticks_);
        std::uint64_t ksum_ticks = 0u;
        for (std::uint32_t c = 0u; c < kGpuCatCount; ++c) {
            ksum_ticks    += prof_cat_ticks_[c];
            out.cat_us[c]  = ticks_to_us(prof_cat_ticks_[c]);
        }
        for (std::uint32_t sc = 0u; sc < kGpuSubCount; ++sc) {
            out.sub_us[sc] = ticks_to_us(prof_sub_ticks_[sc]);
        }
        out.kernel_sum_us  = ticks_to_us(ksum_ticks);
        out.barrier_ovh_us = (ts_detail_kernels_ && prof_cb_active_ticks_ > ksum_ticks)
                                 ? ticks_to_us(prof_cb_active_ticks_ - ksum_ticks)
                                 : 0u;
        out.cb_submits     = prof_cb_submits_;
        out.dispatches     = prof_dispatches_;
        return out;
    }

    bool begin_batch() noexcept {
        if (!info_.initialized) return false;
        if (recording_) return true;
        const std::uint32_t s = cur_slot_;
        if (slot_submitted_[s] && !wait_slot(s)) return false;
        if (pfn_reset_cmd_pool_(device_, cmd_pools_[s], 0) != VK_SUCCESS) return false;
        VkCommandBufferBeginInfo cbbi{};
        cbbi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
        cbbi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
        if (pfn_begin_cmd_(cmds_[s], &cbbi) != VK_SUCCESS) return false;
        for (std::uint32_t p = 0; p < kPipeCount; ++p) set_cursor_[p] = 0;
        slot_disp_count_[s] = 0u;
        slot_raw_disps_[s]  = 0u;
        slot_q_valid_[s]    = false;
        recording_ = true;
        if (ts_enabled_) {
            const std::uint32_t q_rst = ts_detail_kernels_ ? kMaxQueriesPerSlot : 2u;
            slot_reset_queries_[s] = q_rst;
            pfn_cmd_reset_query_pool_(cmds_[s], query_pools_[s], 0u, q_rst);
            pfn_cmd_write_ts_(cmds_[s], VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, query_pools_[s], 0u);
        }
        // Synchronize memory visibility across back-to-back async command buffers on the same VkQueue
        if (slot_submitted_[s ^ 1u]) {
            cmd_compute_barrier();
        }
        return true;
    }

    void cmd_compute_barrier() noexcept {
        if (!recording_) return;
        VkMemoryBarrier mb{};
        mb.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
        mb.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
        mb.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
        pfn_cmd_barrier_(
            cmds_[cur_slot_],
            VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
            VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
            0,
            1, &mb,
            0, nullptr,
            0, nullptr);
    }

    bool bind_pipeline_and_descriptors(
        Magi2PipeId        pid,
        const BufferSpan * spans,
        std::uint32_t      num_spans
    ) noexcept {
        if (!recording_ && !begin_batch()) return false;
        if (num_spans != kPipeBindings[pid]) return false;
        if (set_cursor_[pid] >= kMaxSetsPerPipe) {
            if (!submit_async() || !begin_batch()) return false;
        }
        const std::uint32_t s = cur_slot_;
        VkDescriptorSet ds = desc_sets_[s][pid][set_cursor_[pid]++];
        VkDescriptorBufferInfo dbis[16]{};
        VkWriteDescriptorSet writes[16]{};
        for (std::uint32_t i = 0; i < num_spans; ++i) {
            dbis[i].buffer = spans[i].buffer;
            dbis[i].offset = spans[i].offset;
            dbis[i].range  = spans[i].range;
            writes[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
            writes[i].dstSet = ds;
            writes[i].dstBinding = i;
            writes[i].descriptorCount = 1;
            writes[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
            writes[i].pBufferInfo = &dbis[i];
        }
        pfn_update_desc_sets_(device_, num_spans, writes, 0, nullptr);
        pfn_cmd_bind_pipe_(cmds_[s], VK_PIPELINE_BIND_POINT_COMPUTE, pipelines_[pid]);
        pfn_cmd_bind_ds_(cmds_[s], VK_PIPELINE_BIND_POINT_COMPUTE, pipe_layouts_[pid], 0, 1, &ds, 0, nullptr);
        return true;
    }

    void cmd_push_and_dispatch(
        Magi2PipeId   pid,
        const void *  push_data,
        std::uint32_t push_bytes,
        std::uint32_t gx,
        std::uint32_t gy = 1u,
        std::uint32_t gz = 1u
    ) noexcept {
        if (!recording_ || gx == 0 || gy == 0 || gz == 0) return;
        const VkCommandBuffer cb = cmds_[cur_slot_];
        pfn_cmd_push_(cb, pipe_layouts_[pid], VK_SHADER_STAGE_COMPUTE_BIT, 0, push_bytes, push_data);
        pfn_cmd_dispatch_(cb, gx, gy, gz);
    }

    static GpuProfCat classify_dispatch(Magi2PipeId pid, const void * push_data, std::uint32_t push_bytes) noexcept {
        switch (pid) {
            case kPipeV3Attn:
            case kPipeAttn:
                return kGpuCatAttn;
            case kPipeV3Gemm:
            case kPipeV3GemmFast: {
                if (push_data && push_bytes >= sizeof(PushV3Gemm)) {
                    const auto * gp = static_cast<const PushV3Gemm *>(push_data);
                    return (gp->op_mode >= 2u) ? kGpuCatMoeGemm : kGpuCatTrunkGemm;
                }
                return kGpuCatTrunkGemm;
            }
            case kPipeMoe:
                return kGpuCatMoeGemm;
            case kPipeLinear:
                return kGpuCatTrunkGemm;
            case kPipeV3UnpackRot: {
                if (push_data && push_bytes >= sizeof(std::uint32_t)) {
                    std::uint32_t op = 0u;
                    std::memcpy(&op, push_data, sizeof(std::uint32_t));
                    if (op == 1u) return kGpuCatMoeUnpack;
                    if (op == 0u) return kGpuCatTrunkUnpack;
                    if (op == 2u) return kGpuCatMhcNormRot;
                }
                return kGpuCatRouterMisc;
            }
            case kPipeMhc:
                return kGpuCatMhcNormRot;
            case kPipeV3Comm:
            default:
                return kGpuCatWireComm;
        }
    }

    static GpuProfSubCat classify_sub_dispatch(
        Magi2PipeId   pid,
        const void *  push_data,
        std::uint32_t push_bytes,
        GpuProfSubCat sub_hint
    ) noexcept {
        if (sub_hint != kGpuSubNone) return sub_hint;
        if ((pid == kPipeV3Attn || pid == kPipeAttn) && push_data && push_bytes >= sizeof(PushAttn)) {
            const auto * ap = static_cast<const PushAttn *>(push_data);
            return ((ap->pass_mode & 0xFFu) == 0u) ? kGpuSubAttnPass0 : kGpuSubAttnMain;
        }
        if ((pid == kPipeV3Gemm || pid == kPipeV3GemmFast) && push_data && push_bytes >= sizeof(PushV3Gemm)) {
            const auto * gp = static_cast<const PushV3Gemm *>(push_data);
            if (gp->op_mode == 2u) return kGpuSubMoeGu;
            if (gp->op_mode == 3u) return kGpuSubMoeDn;
            if (gp->op_mode == 1u) return kGpuSubTrkDenseGu;
            if (gp->in_features >= 8192u && gp->out_features == 6144u) return kGpuSubTrkDenseDn;
            return kGpuSubTrkRouterGate;
        }
        return kGpuSubNone;
    }

    bool record_dispatch(
        Magi2PipeId        pid,
        const BufferSpan * spans,
        std::uint32_t      num_spans,
        const void *       push_data,
        std::uint32_t      push_bytes,
        std::uint32_t      gx,
        std::uint32_t      gy = 1u,
        std::uint32_t      gz = 1u,
        bool               barrier_before = true,
        GpuProfSubCat      sub_hint = kGpuSubNone
    ) noexcept {
        if (!recording_ && !begin_batch()) return false;
        const bool want_detail_ts = ts_enabled_ && ts_detail_kernels_ && (gx > 0u && gy > 0u && gz > 0u);
        if (barrier_before || want_detail_ts) cmd_compute_barrier();
        if (!bind_pipeline_and_descriptors(pid, spans, num_spans)) return false;
        const std::uint32_t s = cur_slot_;
        if (gx > 0u && gy > 0u && gz > 0u) ++slot_raw_disps_[s];
        const bool time_this = ts_enabled_ && ts_detail_kernels_ && (gx > 0u && gy > 0u && gz > 0u) &&
                               (2u + 2u * slot_disp_count_[s] + 2u <= slot_reset_queries_[s]) &&
                               (slot_disp_count_[s] < kMaxDispsTimedSlot);
        std::uint32_t q0 = 0u;
        if (time_this) {
            const std::uint32_t di = slot_disp_count_[s]++;
            slot_disp_cats_[s][di] = static_cast<std::uint8_t>(classify_dispatch(pid, push_data, push_bytes));
            slot_disp_subs_[s][di] = static_cast<std::uint8_t>(classify_sub_dispatch(pid, push_data, push_bytes, sub_hint));
            q0 = 2u + 2u * di;
            pfn_cmd_write_ts_(cmds_[s], VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, query_pools_[s], q0);
        }
        cmd_push_and_dispatch(pid, push_data, push_bytes, gx, gy, gz);
        if (time_this) {
            pfn_cmd_write_ts_(cmds_[s], VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, query_pools_[s], q0 + 1u);
        }
        return true;
    }

    bool submit_async() noexcept {
        if (!recording_) return true;
        const std::uint32_t s = cur_slot_;
        if (slot_submitted_[s] && !wait_slot(s)) return false;
        if (ts_enabled_) {
            pfn_cmd_write_ts_(cmds_[s], VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, query_pools_[s], 1u);
            slot_q_valid_[s] = true;
        }
        recording_ = false;
        VkResult r = pfn_end_cmd_(cmds_[s]);
        if (r != VK_SUCCESS) {
            std::snprintf(last_err_, sizeof(last_err_), "vkEndCommandBuffer=%d", static_cast<int>(r));
            return false;
        }
        r = pfn_reset_fences_(device_, 1, &fences_[s]);
        if (r != VK_SUCCESS) {
            std::snprintf(last_err_, sizeof(last_err_), "vkResetFences=%d", static_cast<int>(r));
            return false;
        }
        VkSubmitInfo si{};
        si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
        si.commandBufferCount = 1;
        si.pCommandBuffers = &cmds_[s];
        r = pfn_queue_submit_(queue_, 1, &si, fences_[s]);
        if (r != VK_SUCCESS) {
            std::snprintf(last_err_, sizeof(last_err_), "vkQueueSubmit=%d", static_cast<int>(r));
            return false;
        }
        slot_submitted_[s] = true;
        cur_slot_ = s ^ 1u;
        return true;
    }

    bool wait_submitted() noexcept {
        const std::uint32_t prev = cur_slot_ ^ 1u;
        // Wait in FIFO submission order: older slot (cur_slot_) first if both are in flight, then most recent (prev)
        if (slot_submitted_[cur_slot_] && !wait_slot(cur_slot_)) return false;
        if (slot_submitted_[prev] && !wait_slot(prev)) return false;
        return true;
    }

    bool has_in_flight() const noexcept {
        return slot_submitted_[0] || slot_submitted_[1];
    }

    bool is_current_slot_busy() const noexcept {
        return slot_submitted_[cur_slot_];
    }

    bool wait_current_slot() noexcept {
        return slot_submitted_[cur_slot_] ? wait_slot(cur_slot_) : true;
    }

    bool is_gpu_busy() const noexcept {
        for (std::uint32_t s = 0u; s < 2u; ++s) {
            if (slot_submitted_[s] &&
                pfn_wait_fences_(device_, 1, &fences_[s], VK_TRUE, 0ull) == VK_TIMEOUT) {
                return true;
            }
        }
        return false;
    }

    bool submit_and_wait() noexcept {
        if (recording_ && !submit_async()) return false;
        return wait_submitted();
    }

private:
    template <typename Fn>
    Fn lookup_inst_proc(const char * name) noexcept {
#if defined(__PROSPERO__) || defined(MAGI2_STATIC_RADV_ICD)
        return reinterpret_cast<Fn>(vk_icdGetInstanceProcAddr(instance_, name));
#else
        return reinterpret_cast<Fn>(vkGetInstanceProcAddr(instance_, name));
#endif
    }

    template <typename Fn>
    Fn lookup_dev_proc(const char * name) noexcept {
        if (pfn_get_dev_proc_) {
            if (auto fn = pfn_get_dev_proc_(device_, name)) {
                return reinterpret_cast<Fn>(fn);
            }
        }
        return lookup_inst_proc<Fn>(name);
    }

    bool resolve_instance_dispatch() noexcept {
        pfn_destroy_instance_ = lookup_inst_proc<PFN_vkDestroyInstance>("vkDestroyInstance");
        pfn_enum_phys_        = lookup_inst_proc<PFN_vkEnumeratePhysicalDevices>("vkEnumeratePhysicalDevices");
        pfn_get_props2_       = lookup_inst_proc<PFN_vkGetPhysicalDeviceProperties2>("vkGetPhysicalDeviceProperties2");
        pfn_get_features2_    = lookup_inst_proc<PFN_vkGetPhysicalDeviceFeatures2>("vkGetPhysicalDeviceFeatures2");
        pfn_get_qf_props_     = lookup_inst_proc<PFN_vkGetPhysicalDeviceQueueFamilyProperties>("vkGetPhysicalDeviceQueueFamilyProperties");
        pfn_get_mem_props_    = lookup_inst_proc<PFN_vkGetPhysicalDeviceMemoryProperties>("vkGetPhysicalDeviceMemoryProperties");
        pfn_create_device_    = lookup_inst_proc<PFN_vkCreateDevice>("vkCreateDevice");
        pfn_get_dev_proc_     = lookup_inst_proc<PFN_vkGetDeviceProcAddr>("vkGetDeviceProcAddr");
        return pfn_destroy_instance_ && pfn_enum_phys_ && pfn_get_props2_ && pfn_get_qf_props_ &&
               pfn_get_mem_props_ && pfn_create_device_;
    }

    bool resolve_device_dispatch() noexcept {
        pfn_destroy_device_     = lookup_dev_proc<PFN_vkDestroyDevice>("vkDestroyDevice");
        pfn_get_device_queue_   = lookup_dev_proc<PFN_vkGetDeviceQueue>("vkGetDeviceQueue");
        pfn_device_wait_idle_   = lookup_dev_proc<PFN_vkDeviceWaitIdle>("vkDeviceWaitIdle");
        pfn_create_shader_      = lookup_dev_proc<PFN_vkCreateShaderModule>("vkCreateShaderModule");
        pfn_destroy_shader_     = lookup_dev_proc<PFN_vkDestroyShaderModule>("vkDestroyShaderModule");
        pfn_create_buffer_      = lookup_dev_proc<PFN_vkCreateBuffer>("vkCreateBuffer");
        pfn_destroy_buffer_     = lookup_dev_proc<PFN_vkDestroyBuffer>("vkDestroyBuffer");
        pfn_get_buf_reqs_       = lookup_dev_proc<PFN_vkGetBufferMemoryRequirements>("vkGetBufferMemoryRequirements");
        pfn_alloc_mem_          = lookup_dev_proc<PFN_vkAllocateMemory>("vkAllocateMemory");
        pfn_free_mem_           = lookup_dev_proc<PFN_vkFreeMemory>("vkFreeMemory");
        pfn_bind_buf_mem_       = lookup_dev_proc<PFN_vkBindBufferMemory>("vkBindBufferMemory");
        pfn_map_mem_            = lookup_dev_proc<PFN_vkMapMemory>("vkMapMemory");
        pfn_unmap_mem_          = lookup_dev_proc<PFN_vkUnmapMemory>("vkUnmapMemory");
        pfn_create_ds_layout_   = lookup_dev_proc<PFN_vkCreateDescriptorSetLayout>("vkCreateDescriptorSetLayout");
        pfn_destroy_ds_layout_  = lookup_dev_proc<PFN_vkDestroyDescriptorSetLayout>("vkDestroyDescriptorSetLayout");
        pfn_create_pipe_layout_ = lookup_dev_proc<PFN_vkCreatePipelineLayout>("vkCreatePipelineLayout");
        pfn_destroy_pipe_layout_= lookup_dev_proc<PFN_vkDestroyPipelineLayout>("vkDestroyPipelineLayout");
        pfn_create_pipelines_   = lookup_dev_proc<PFN_vkCreateComputePipelines>("vkCreateComputePipelines");
        pfn_destroy_pipeline_   = lookup_dev_proc<PFN_vkDestroyPipeline>("vkDestroyPipeline");
        pfn_create_desc_pool_   = lookup_dev_proc<PFN_vkCreateDescriptorPool>("vkCreateDescriptorPool");
        pfn_destroy_desc_pool_  = lookup_dev_proc<PFN_vkDestroyDescriptorPool>("vkDestroyDescriptorPool");
        pfn_alloc_desc_sets_    = lookup_dev_proc<PFN_vkAllocateDescriptorSets>("vkAllocateDescriptorSets");
        pfn_update_desc_sets_   = lookup_dev_proc<PFN_vkUpdateDescriptorSets>("vkUpdateDescriptorSets");
        pfn_create_cmd_pool_    = lookup_dev_proc<PFN_vkCreateCommandPool>("vkCreateCommandPool");
        pfn_destroy_cmd_pool_   = lookup_dev_proc<PFN_vkDestroyCommandPool>("vkDestroyCommandPool");
        pfn_reset_cmd_pool_     = lookup_dev_proc<PFN_vkResetCommandPool>("vkResetCommandPool");
        pfn_alloc_cmd_bufs_     = lookup_dev_proc<PFN_vkAllocateCommandBuffers>("vkAllocateCommandBuffers");
        pfn_begin_cmd_          = lookup_dev_proc<PFN_vkBeginCommandBuffer>("vkBeginCommandBuffer");
        pfn_end_cmd_            = lookup_dev_proc<PFN_vkEndCommandBuffer>("vkEndCommandBuffer");
        pfn_cmd_bind_pipe_      = lookup_dev_proc<PFN_vkCmdBindPipeline>("vkCmdBindPipeline");
        pfn_cmd_bind_ds_        = lookup_dev_proc<PFN_vkCmdBindDescriptorSets>("vkCmdBindDescriptorSets");
        pfn_cmd_push_           = lookup_dev_proc<PFN_vkCmdPushConstants>("vkCmdPushConstants");
        pfn_cmd_dispatch_       = lookup_dev_proc<PFN_vkCmdDispatch>("vkCmdDispatch");
        pfn_cmd_barrier_        = lookup_dev_proc<PFN_vkCmdPipelineBarrier>("vkCmdPipelineBarrier");
        pfn_create_fence_       = lookup_dev_proc<PFN_vkCreateFence>("vkCreateFence");
        pfn_destroy_fence_      = lookup_dev_proc<PFN_vkDestroyFence>("vkDestroyFence");
        pfn_reset_fences_       = lookup_dev_proc<PFN_vkResetFences>("vkResetFences");
        pfn_wait_fences_        = lookup_dev_proc<PFN_vkWaitForFences>("vkWaitForFences");
        pfn_queue_submit_       = lookup_dev_proc<PFN_vkQueueSubmit>("vkQueueSubmit");
        pfn_create_query_pool_  = lookup_dev_proc<PFN_vkCreateQueryPool>("vkCreateQueryPool");
        pfn_destroy_query_pool_ = lookup_dev_proc<PFN_vkDestroyQueryPool>("vkDestroyQueryPool");
        pfn_cmd_reset_query_pool_ = lookup_dev_proc<PFN_vkCmdResetQueryPool>("vkCmdResetQueryPool");
        pfn_cmd_write_ts_       = lookup_dev_proc<PFN_vkCmdWriteTimestamp>("vkCmdWriteTimestamp");
        pfn_get_query_results_  = lookup_dev_proc<PFN_vkGetQueryPoolResults>("vkGetQueryPoolResults");

        return pfn_destroy_device_ && pfn_get_device_queue_ && pfn_device_wait_idle_ &&
               pfn_create_shader_ && pfn_destroy_shader_ && pfn_create_buffer_ && pfn_destroy_buffer_ &&
               pfn_get_buf_reqs_ && pfn_alloc_mem_ && pfn_free_mem_ && pfn_bind_buf_mem_ &&
               pfn_map_mem_ && pfn_unmap_mem_ && pfn_create_ds_layout_ && pfn_destroy_ds_layout_ &&
               pfn_create_pipe_layout_ && pfn_destroy_pipe_layout_ && pfn_create_pipelines_ &&
               pfn_destroy_pipeline_ && pfn_create_desc_pool_ && pfn_destroy_desc_pool_ &&
               pfn_alloc_desc_sets_ && pfn_update_desc_sets_ && pfn_create_cmd_pool_ &&
               pfn_destroy_cmd_pool_ && pfn_reset_cmd_pool_ && pfn_alloc_cmd_bufs_ &&
               pfn_begin_cmd_ && pfn_end_cmd_ && pfn_cmd_bind_pipe_ && pfn_cmd_bind_ds_ &&
               pfn_cmd_push_ && pfn_cmd_dispatch_ && pfn_cmd_barrier_ && pfn_create_fence_ &&
               pfn_destroy_fence_ && pfn_reset_fences_ && pfn_wait_fences_ && pfn_queue_submit_;
    }

    bool create_shader_module(const std::uint32_t * code, std::size_t bytes, VkShaderModule * out) noexcept {
        if (bytes == 0 || bytes >= MAGI2_MAX_SPIRV_BYTES) return false;
        VkShaderModuleCreateInfo smci{};
        smci.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
        smci.codeSize = bytes;
        smci.pCode = code;
        return pfn_create_shader_(device_, &smci, nullptr, out) == VK_SUCCESS;
    }

    bool create_compute_pipeline(std::uint32_t pid, VkShaderModule mod) noexcept {
        const std::uint32_t nb = kPipeBindings[pid];
        VkDescriptorSetLayoutBinding bindings[16]{};
        for (std::uint32_t i = 0; i < nb; ++i) {
            bindings[i].binding = i;
            bindings[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
            bindings[i].descriptorCount = 1;
            bindings[i].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
        }
        VkDescriptorSetLayoutCreateInfo dslci{};
        dslci.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
        dslci.bindingCount = nb;
        dslci.pBindings = bindings;
        if (pfn_create_ds_layout_(device_, &dslci, nullptr, &ds_layouts_[pid]) != VK_SUCCESS) {
            return false;
        }

        VkPushConstantRange pcr{};
        pcr.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
        pcr.offset = 0;
        pcr.size = 32u;

        VkPipelineLayoutCreateInfo plci{};
        plci.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
        plci.setLayoutCount = 1;
        plci.pSetLayouts = &ds_layouts_[pid];
        plci.pushConstantRangeCount = 1;
        plci.pPushConstantRanges = &pcr;
        if (pfn_create_pipe_layout_(device_, &plci, nullptr, &pipe_layouts_[pid]) != VK_SUCCESS) {
            return false;
        }

        VkComputePipelineCreateInfo cpci{};
        cpci.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
        cpci.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
        cpci.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
        cpci.stage.module = mod;
        cpci.stage.pName = "main";
        cpci.layout = pipe_layouts_[pid];
        return pfn_create_pipelines_(device_, VK_NULL_HANDLE, 1, &cpci, nullptr, &pipelines_[pid]) == VK_SUCCESS;
    }

    void harvest_slot_timestamps(std::uint32_t s) noexcept {
        const std::uint32_t nd = slot_disp_count_[s];
        const std::uint32_t nq = std::min<std::uint32_t>(2u + 2u * nd, slot_reset_queries_[s]);
        if (nq < 2u) return;
        const VkResult qr = pfn_get_query_results_(
            device_,
            query_pools_[s],
            0u,
            nq,
            static_cast<std::size_t>(nq) * sizeof(std::uint64_t),
            ts_harvest_buf_,
            sizeof(std::uint64_t),
            VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT);
        if (qr != VK_SUCCESS) return;
        const std::uint64_t cb0 = ts_harvest_buf_[0] & ts_valid_mask_;
        const std::uint64_t cb1 = ts_harvest_buf_[1] & ts_valid_mask_;
        if (cb1 >= cb0) {
            prof_cb_active_ticks_ += (cb1 - cb0);
        }
        if (prof_has_prev_cb_end_ && cb0 > prof_prev_cb_end_tick_) {
            prof_inter_cb_gap_ticks_ += (cb0 - prof_prev_cb_end_tick_);
        }
        if (!prof_has_prev_cb_end_ || cb1 > prof_prev_cb_end_tick_) {
            prof_prev_cb_end_tick_ = cb1;
            prof_has_prev_cb_end_  = true;
        }
        for (std::uint32_t d = 0u; d < nd && (2u + 2u * d + 1u) < nq; ++d) {
            const std::uint64_t t0 = ts_harvest_buf_[2u + 2u * d] & ts_valid_mask_;
            const std::uint64_t t1 = ts_harvest_buf_[2u + 2u * d + 1u] & ts_valid_mask_;
            if (t1 >= t0) {
                const std::uint32_t cat = slot_disp_cats_[s][d];
                const std::uint32_t sub = slot_disp_subs_[s][d];
                if (cat < kGpuCatCount) prof_cat_ticks_[cat] += (t1 - t0);
                if (sub > kGpuSubNone && sub < kGpuSubCount) prof_sub_ticks_[sub] += (t1 - t0);
            }
        }
        prof_cb_submits_ += 1u;
        prof_dispatches_ += slot_raw_disps_[s];
    }

    PFN_vkCreateInstance                         pfn_create_instance_    = nullptr;
    PFN_vkDestroyInstance                        pfn_destroy_instance_   = nullptr;
    PFN_vkEnumeratePhysicalDevices               pfn_enum_phys_          = nullptr;
    PFN_vkGetPhysicalDeviceProperties2           pfn_get_props2_         = nullptr;
    PFN_vkGetPhysicalDeviceFeatures2             pfn_get_features2_      = nullptr;
    PFN_vkGetPhysicalDeviceQueueFamilyProperties pfn_get_qf_props_       = nullptr;
    PFN_vkGetPhysicalDeviceMemoryProperties      pfn_get_mem_props_      = nullptr;
    PFN_vkCreateDevice                           pfn_create_device_      = nullptr;
    PFN_vkGetDeviceProcAddr                      pfn_get_dev_proc_       = nullptr;
    PFN_vkDestroyDevice                          pfn_destroy_device_     = nullptr;
    PFN_vkGetDeviceQueue                         pfn_get_device_queue_   = nullptr;
    PFN_vkDeviceWaitIdle                         pfn_device_wait_idle_   = nullptr;
    PFN_vkCreateShaderModule                     pfn_create_shader_      = nullptr;
    PFN_vkDestroyShaderModule                    pfn_destroy_shader_     = nullptr;
    PFN_vkCreateBuffer                           pfn_create_buffer_      = nullptr;
    PFN_vkDestroyBuffer                          pfn_destroy_buffer_     = nullptr;
    PFN_vkGetBufferMemoryRequirements            pfn_get_buf_reqs_       = nullptr;
    PFN_vkAllocateMemory                         pfn_alloc_mem_          = nullptr;
    PFN_vkFreeMemory                             pfn_free_mem_           = nullptr;
    PFN_vkBindBufferMemory                       pfn_bind_buf_mem_       = nullptr;
    PFN_vkMapMemory                              pfn_map_mem_            = nullptr;
    PFN_vkUnmapMemory                            pfn_unmap_mem_          = nullptr;
    PFN_vkCreateDescriptorSetLayout              pfn_create_ds_layout_   = nullptr;
    PFN_vkDestroyDescriptorSetLayout             pfn_destroy_ds_layout_  = nullptr;
    PFN_vkCreatePipelineLayout                   pfn_create_pipe_layout_ = nullptr;
    PFN_vkDestroyPipelineLayout                  pfn_destroy_pipe_layout_= nullptr;
    PFN_vkCreateComputePipelines                 pfn_create_pipelines_   = nullptr;
    PFN_vkDestroyPipeline                        pfn_destroy_pipeline_   = nullptr;
    PFN_vkCreateDescriptorPool                   pfn_create_desc_pool_   = nullptr;
    PFN_vkDestroyDescriptorPool                  pfn_destroy_desc_pool_  = nullptr;
    PFN_vkAllocateDescriptorSets                 pfn_alloc_desc_sets_    = nullptr;
    PFN_vkUpdateDescriptorSets                   pfn_update_desc_sets_   = nullptr;
    PFN_vkCreateCommandPool                      pfn_create_cmd_pool_    = nullptr;
    PFN_vkDestroyCommandPool                     pfn_destroy_cmd_pool_   = nullptr;
    PFN_vkResetCommandPool                       pfn_reset_cmd_pool_     = nullptr;
    PFN_vkAllocateCommandBuffers                 pfn_alloc_cmd_bufs_     = nullptr;
    PFN_vkBeginCommandBuffer                     pfn_begin_cmd_          = nullptr;
    PFN_vkEndCommandBuffer                       pfn_end_cmd_            = nullptr;
    PFN_vkCmdBindPipeline                        pfn_cmd_bind_pipe_      = nullptr;
    PFN_vkCmdBindDescriptorSets                  pfn_cmd_bind_ds_        = nullptr;
    PFN_vkCmdPushConstants                       pfn_cmd_push_           = nullptr;
    PFN_vkCmdDispatch                            pfn_cmd_dispatch_       = nullptr;
    PFN_vkCmdPipelineBarrier                     pfn_cmd_barrier_        = nullptr;
    PFN_vkCreateFence                            pfn_create_fence_       = nullptr;
    PFN_vkDestroyFence                           pfn_destroy_fence_      = nullptr;
    PFN_vkResetFences                            pfn_reset_fences_       = nullptr;
    PFN_vkWaitForFences                          pfn_wait_fences_          = nullptr;
    PFN_vkQueueSubmit                            pfn_queue_submit_         = nullptr;
    PFN_vkCreateQueryPool                        pfn_create_query_pool_    = nullptr;
    PFN_vkDestroyQueryPool                       pfn_destroy_query_pool_   = nullptr;
    PFN_vkCmdResetQueryPool                      pfn_cmd_reset_query_pool_ = nullptr;
    PFN_vkCmdWriteTimestamp                      pfn_cmd_write_ts_         = nullptr;
    PFN_vkGetQueryPoolResults                    pfn_get_query_results_    = nullptr;

    VkInstance                              instance_                  = VK_NULL_HANDLE;
    VkPhysicalDevice                        phys_                      = VK_NULL_HANDLE;
    VkPhysicalDeviceMemoryProperties        mem_props_{};
    VkDevice                                device_                    = VK_NULL_HANDLE;
    VkQueue                                 queue_                     = VK_NULL_HANDLE;
    VkShaderModule                          shaders_[kPipeCount]{};
    VkDescriptorSetLayout                   ds_layouts_[kPipeCount]{};
    VkPipelineLayout                        pipe_layouts_[kPipeCount]{};
    VkPipeline                              pipelines_[kPipeCount]{};
    VkDescriptorPool                        desc_pool_                 = VK_NULL_HANDLE;
    VkDescriptorSet                         desc_sets_[2][kPipeCount][kMaxSetsPerPipe]{};
    std::uint32_t                           set_cursor_[kPipeCount]{};
    VkCommandPool                           cmd_pools_[2]{};
    VkCommandBuffer                         cmds_[2]{};
    VkFence                                 fences_[2]{};
    VkQueryPool                             query_pools_[2]{};
    bool                                    slot_submitted_[2]{};
    bool                                    slot_q_valid_[2]{};
    std::uint32_t                           slot_disp_count_[2]{};
    std::uint32_t                           slot_raw_disps_[2]{};
    std::uint32_t                           slot_reset_queries_[2]{};
    std::uint8_t                            slot_disp_cats_[2][kMaxDispsTimedSlot]{};
    std::uint8_t                            slot_disp_subs_[2][kMaxDispsTimedSlot]{};
    std::uint64_t                           ts_harvest_buf_[kMaxQueriesPerSlot]{};
    bool                                    ts_enabled_                = false;
    bool                                    ts_detail_kernels_         = false;
    std::uint64_t                           ts_valid_mask_             = 0u;
    std::uint64_t                           prof_cb_active_ticks_      = 0u;
    std::uint64_t                           prof_inter_cb_gap_ticks_   = 0u;
    std::uint64_t                           prof_prev_cb_end_tick_     = 0u;
    bool                                    prof_has_prev_cb_end_      = false;
    std::uint64_t                           prof_cat_ticks_[kGpuCatCount]{};
    std::uint64_t                           prof_sub_ticks_[kGpuSubCount]{};
    std::uint32_t                           prof_cb_submits_           = 0u;
    std::uint32_t                           prof_dispatches_           = 0u;
    std::uint32_t                           cur_slot_                  = 0u;
    bool                                    recording_                 = false;
    char                                    last_err_[128]             = {};
    VulkanDeviceInfo                        info_{};
};

#else

struct UmaBuffer {
    std::uint8_t * mapped = nullptr;
    std::size_t    size   = 0;
};

struct BufferSpan {
    std::uint8_t * ptr = nullptr;
};

class Magi2VulkanContext {
public:
    bool init() noexcept { return false; }
    void shutdown() noexcept {}
    bool is_ready() const noexcept { return false; }
    const VulkanDeviceInfo & info() const noexcept { return info_; }
    const char * last_error() const noexcept { return ""; }
private:
    VulkanDeviceInfo info_{};
};

#endif

} // namespace magi2
