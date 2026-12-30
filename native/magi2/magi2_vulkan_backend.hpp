// SPDX-License-Identifier: MIT
// PS5 Direct-Vulkan (RADV gfx1013 Wave64) Compute Backend for PS5-MAGI-2 (Title PPSA99196).
// Honors Shared PS5 Driver Integration Contract:
//   - Links directly to RADV's vk_icdGetInstanceProcAddr without a Vulkan loader on PS5
//   - Sets isolated RADV_PS5_PROFILE_CACHE_ID ("c9a47e21b6084f3d91e52a70c48b19f6") before Vulkan init
//   - Prefers non-graphics compute queue family (queue_family_index != 0) for GL2 retention
//   - Suballocates Direct-RAM banks strictly <= 1.987 GiB (MAGI2_MAX_BANK_BYTES)
//   - Validates every SPIR-V shader < 32,768 B (32 KiB RDNA 2 SQC I-cache ceiling)
#pragma once

#include "magi2_format.h"

#include <cstddef>
#include <cstdint>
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

struct VulkanDeviceInfo {
    bool          initialized        = false;
    char          device_name[256]   = {};
    std::uint32_t queue_family_index = 0;
    bool          non_gfx_compute_q  = false;
    std::uint32_t subgroup_size      = 0;
};

#if defined(MAGI2_ENABLE_VULKAN) && MAGI2_ENABLE_VULKAN

class Magi2VulkanContext {
public:
    Magi2VulkanContext() noexcept = default;
    ~Magi2VulkanContext() noexcept { shutdown(); }

    Magi2VulkanContext(const Magi2VulkanContext &) = delete;
    Magi2VulkanContext & operator=(const Magi2VulkanContext &) = delete;

    bool init() noexcept {
        if (info_.initialized) return true;

        // Lock persistent pipeline/disk cache UUID to Title PPSA99196 before RADV initializes
        ::setenv("RADV_PS5_PROFILE_CACHE_ID", kMagi2RadvProfileCacheId, 1);

        if (sizeof(kSpvPs5Magi2RmsnormMhc) >= MAGI2_MAX_SPIRV_BYTES ||
            sizeof(kSpvPs5Magi2RopeSinkGqa) >= MAGI2_MAX_SPIRV_BYTES ||
            sizeof(kSpvPs5Magi2Swiglu7Iq4) >= MAGI2_MAX_SPIRV_BYTES ||
            sizeof(kSpvPs5Magi2MoeIq2) >= MAGI2_MAX_SPIRV_BYTES) {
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

        if (!resolve_dispatch()) {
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
        info_.subgroup_size = sg_props.subgroupSize;

        std::uint32_t qf_count = 0;
        pfn_get_qf_props_(phys_, &qf_count, nullptr);
        VkQueueFamilyProperties qfs[16]{};
        if (qf_count > 16) qf_count = 16;
        pfn_get_qf_props_(phys_, &qf_count, qfs);

        // Prefer non-graphics compute queue (queue_family_index != 0) per cumulative-compute-gl2 contract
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

        const float q_prio = 1.0f;
        VkDeviceQueueCreateInfo dqci{};
        dqci.sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO;
        dqci.queueFamilyIndex = chosen_qf;
        dqci.queueCount = 1;
        dqci.pQueuePriorities = &q_prio;

        VkDeviceCreateInfo dci{};
        dci.sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO;
        dci.queueCreateInfoCount = 1;
        dci.pQueueCreateInfos = &dqci;
        if (pfn_create_device_(phys_, &dci, nullptr, &device_) != VK_SUCCESS) {
            shutdown();
            return false;
        }
        pfn_get_device_queue_(device_, chosen_qf, 0, &queue_);

        if (!create_shader_module(kSpvPs5Magi2RmsnormMhc, sizeof(kSpvPs5Magi2RmsnormMhc), &mod_mhc_) ||
            !create_shader_module(kSpvPs5Magi2RopeSinkGqa, sizeof(kSpvPs5Magi2RopeSinkGqa), &mod_attn_) ||
            !create_shader_module(kSpvPs5Magi2Swiglu7Iq4, sizeof(kSpvPs5Magi2Swiglu7Iq4), &mod_iq4_) ||
            !create_shader_module(kSpvPs5Magi2MoeIq2, sizeof(kSpvPs5Magi2MoeIq2), &mod_iq2_)) {
            shutdown();
            return false;
        }

        info_.initialized = true;
        return true;
    }

    void shutdown() noexcept {
        if (device_ != VK_NULL_HANDLE) {
            if (pfn_device_wait_idle_) pfn_device_wait_idle_(device_);
            if (pfn_destroy_shader_) {
                if (mod_mhc_ != VK_NULL_HANDLE)  pfn_destroy_shader_(device_, mod_mhc_, nullptr);
                if (mod_attn_ != VK_NULL_HANDLE) pfn_destroy_shader_(device_, mod_attn_, nullptr);
                if (mod_iq4_ != VK_NULL_HANDLE)  pfn_destroy_shader_(device_, mod_iq4_, nullptr);
                if (mod_iq2_ != VK_NULL_HANDLE)  pfn_destroy_shader_(device_, mod_iq2_, nullptr);
            }
            mod_mhc_ = mod_attn_ = mod_iq4_ = mod_iq2_ = VK_NULL_HANDLE;
            if (pfn_destroy_device_) pfn_destroy_device_(device_, nullptr);
            device_ = VK_NULL_HANDLE;
        }
        if (instance_ != VK_NULL_HANDLE) {
            if (pfn_destroy_instance_) pfn_destroy_instance_(instance_, nullptr);
            instance_ = VK_NULL_HANDLE;
        }
        info_ = VulkanDeviceInfo{};
    }

    const VulkanDeviceInfo & info() const noexcept { return info_; }

private:
    template <typename Fn>
    Fn lookup_proc(const char * name) noexcept {
#if defined(__PROSPERO__) || defined(MAGI2_STATIC_RADV_ICD)
        return reinterpret_cast<Fn>(vk_icdGetInstanceProcAddr(instance_, name));
#else
        return reinterpret_cast<Fn>(vkGetInstanceProcAddr(instance_, name));
#endif
    }

    bool resolve_dispatch() noexcept {
        pfn_destroy_instance_ = lookup_proc<PFN_vkDestroyInstance>("vkDestroyInstance");
        pfn_enum_phys_        = lookup_proc<PFN_vkEnumeratePhysicalDevices>("vkEnumeratePhysicalDevices");
        pfn_get_props2_       = lookup_proc<PFN_vkGetPhysicalDeviceProperties2>("vkGetPhysicalDeviceProperties2");
        pfn_get_qf_props_     = lookup_proc<PFN_vkGetPhysicalDeviceQueueFamilyProperties>("vkGetPhysicalDeviceQueueFamilyProperties");
        pfn_create_device_    = lookup_proc<PFN_vkCreateDevice>("vkCreateDevice");
        pfn_destroy_device_   = lookup_proc<PFN_vkDestroyDevice>("vkDestroyDevice");
        pfn_get_device_queue_ = lookup_proc<PFN_vkGetDeviceQueue>("vkGetDeviceQueue");
        pfn_device_wait_idle_ = lookup_proc<PFN_vkDeviceWaitIdle>("vkDeviceWaitIdle");
        pfn_create_shader_    = lookup_proc<PFN_vkCreateShaderModule>("vkCreateShaderModule");
        pfn_destroy_shader_   = lookup_proc<PFN_vkDestroyShaderModule>("vkDestroyShaderModule");
        return pfn_destroy_instance_ && pfn_enum_phys_ && pfn_get_props2_ && pfn_get_qf_props_ &&
               pfn_create_device_ && pfn_destroy_device_ && pfn_get_device_queue_ &&
               pfn_device_wait_idle_ && pfn_create_shader_ && pfn_destroy_shader_;
    }

    bool create_shader_module(const std::uint32_t * code, std::size_t bytes, VkShaderModule * out) noexcept {
        if (bytes == 0 || bytes >= MAGI2_MAX_SPIRV_BYTES || !pfn_create_shader_) return false;
        VkShaderModuleCreateInfo smci{};
        smci.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
        smci.codeSize = bytes;
        smci.pCode = code;
        return pfn_create_shader_(device_, &smci, nullptr, out) == VK_SUCCESS;
    }

    PFN_vkCreateInstance                        pfn_create_instance_  = nullptr;
    PFN_vkDestroyInstance                       pfn_destroy_instance_ = nullptr;
    PFN_vkEnumeratePhysicalDevices              pfn_enum_phys_        = nullptr;
    PFN_vkGetPhysicalDeviceProperties2          pfn_get_props2_       = nullptr;
    PFN_vkGetPhysicalDeviceQueueFamilyProperties pfn_get_qf_props_    = nullptr;
    PFN_vkCreateDevice                          pfn_create_device_    = nullptr;
    PFN_vkDestroyDevice                         pfn_destroy_device_   = nullptr;
    PFN_vkGetDeviceQueue                        pfn_get_device_queue_ = nullptr;
    PFN_vkDeviceWaitIdle                        pfn_device_wait_idle_ = nullptr;
    PFN_vkCreateShaderModule                    pfn_create_shader_    = nullptr;
    PFN_vkDestroyShaderModule                   pfn_destroy_shader_   = nullptr;

    VkInstance       instance_ = VK_NULL_HANDLE;
    VkPhysicalDevice phys_     = VK_NULL_HANDLE;
    VkDevice         device_   = VK_NULL_HANDLE;
    VkQueue          queue_    = VK_NULL_HANDLE;
    VkShaderModule   mod_mhc_  = VK_NULL_HANDLE;
    VkShaderModule   mod_attn_ = VK_NULL_HANDLE;
    VkShaderModule   mod_iq4_  = VK_NULL_HANDLE;
    VkShaderModule   mod_iq2_  = VK_NULL_HANDLE;
    VulkanDeviceInfo info_{};
};

#else

class Magi2VulkanContext {
public:
    bool init() noexcept { return false; }
    void shutdown() noexcept {}
    const VulkanDeviceInfo & info() const noexcept { return info_; }
private:
    VulkanDeviceInfo info_{};
};

#endif

} // namespace magi2
