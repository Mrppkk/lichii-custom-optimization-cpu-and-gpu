// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#include <cstring>

#include "common/cityhash.h"
#include "common/logging/log.h"
#include "video_core/renderer_vulkan/vk_gpl_cache.h"
#include "video_core/vulkan_common/vulkan_device.h"

namespace Vulkan {
namespace {

template <typename T>
void HashBytes(size_t& seed, const T& value) noexcept {
    const u64 h = Common::CityHash64(reinterpret_cast<const char*>(&value), sizeof(T));
    seed ^= static_cast<size_t>(h) + 0x9e3779b97f4a7c15ULL + (seed << 6) + (seed >> 2);
}

template <typename T>
void HashSpan(size_t& seed, const std::vector<T>& items) noexcept {
    HashBytes(seed, items.size());
    if (!items.empty()) {
        const u64 h = Common::CityHash64(reinterpret_cast<const char*>(items.data()),
                                         items.size() * sizeof(T));
        seed ^= static_cast<size_t>(h) + 0x9e3779b97f4a7c15ULL + (seed << 6) + (seed >> 2);
    }
}

template <typename T>
bool SpanEqual(const std::vector<T>& lhs, const std::vector<T>& rhs) noexcept {
    return lhs.size() == rhs.size() &&
           (lhs.empty() || std::memcmp(lhs.data(), rhs.data(), lhs.size() * sizeof(T)) == 0);
}

} // Anonymous namespace

size_t GplPartAKey::Hash() const noexcept {
    size_t seed = 0;
    HashBytes(seed, pipeline_flags);
    HashBytes(seed, topology);
    HashBytes(seed, primitive_restart);
    HashSpan(seed, vertex_bindings);
    HashSpan(seed, vertex_binding_divisors);
    HashSpan(seed, vertex_attributes);
    HashSpan(seed, dynamic_states);
    return seed;
}

bool GplPartAKey::operator==(const GplPartAKey& rhs) const noexcept {
    return pipeline_flags == rhs.pipeline_flags && topology == rhs.topology &&
           primitive_restart == rhs.primitive_restart &&
           SpanEqual(vertex_bindings, rhs.vertex_bindings) &&
           SpanEqual(vertex_binding_divisors, rhs.vertex_binding_divisors) &&
           SpanEqual(vertex_attributes, rhs.vertex_attributes) &&
           SpanEqual(dynamic_states, rhs.dynamic_states);
}

size_t GplPartBCKey::Hash() const noexcept {
    return static_cast<size_t>(Common::CityHash64(reinterpret_cast<const char*>(this), sizeof(*this)));
}

size_t GplPartDKey::Hash() const noexcept {
    size_t seed = 0;
    HashBytes(seed, pipeline_flags);
    HashBytes(seed, color_formats);
    HashBytes(seed, color_attachment_count);
    HashBytes(seed, depth_format);
    HashBytes(seed, stencil_format);
    HashBytes(seed, rasterization_samples);
    HashBytes(seed, sample_shading_enable);
    HashBytes(seed, min_sample_shading);
    HashBytes(seed, alpha_to_coverage);
    HashBytes(seed, alpha_to_one);
    HashBytes(seed, logic_op_enable);
    HashBytes(seed, logic_op);
    HashSpan(seed, attachments);
    HashSpan(seed, dynamic_states);
    return seed;
}

bool GplPartDKey::operator==(const GplPartDKey& rhs) const noexcept {
    return pipeline_flags == rhs.pipeline_flags && color_formats == rhs.color_formats &&
           color_attachment_count == rhs.color_attachment_count &&
           depth_format == rhs.depth_format && stencil_format == rhs.stencil_format &&
           rasterization_samples == rhs.rasterization_samples &&
           sample_shading_enable == rhs.sample_shading_enable &&
           min_sample_shading == rhs.min_sample_shading &&
           alpha_to_coverage == rhs.alpha_to_coverage && alpha_to_one == rhs.alpha_to_one &&
           logic_op_enable == rhs.logic_op_enable && logic_op == rhs.logic_op &&
           SpanEqual(attachments, rhs.attachments) && SpanEqual(dynamic_states, rhs.dynamic_states);
}

GplCache::GplCache(const Device& device_) : device{device_} {}

GplCache::~GplCache() {
    LogStats("on shutdown");
}

std::shared_ptr<const GplLibraryHandle> GplCache::FindPartBC(const GplPartBCKey& key) {
    std::scoped_lock lock{bc_mutex};
    const auto it = bc_map.find(key);
    if (it == bc_map.end()) {
        bc_misses.fetch_add(1, std::memory_order_relaxed);
        return nullptr;
    }
    bc_hits.fetch_add(1, std::memory_order_relaxed);
    bc_lru.splice(bc_lru.begin(), bc_lru, it->second);
    return it->second->second;
}

bool GplCache::ContainsPartBC(const GplPartBCKey& key) const {
    std::scoped_lock lock{bc_mutex};
    return bc_map.contains(key);
}

std::shared_ptr<const GplLibraryHandle> GplCache::StorePartBC(const GplPartBCKey& key,
                                                              vk::Pipeline pipeline) {
    if (!pipeline) {
        return nullptr;
    }
    auto handle = std::make_shared<const GplLibraryHandle>(std::move(pipeline));
    std::vector<std::shared_ptr<const GplLibraryHandle>> evicted;
    {
        std::scoped_lock lock{bc_mutex};
        if (const auto it = bc_map.find(key); it != bc_map.end()) {
            bc_lru.splice(bc_lru.begin(), bc_lru, it->second);
            return it->second->second;
        }
        bc_lru.emplace_front(key, handle);
        bc_map.emplace(key, bc_lru.begin());
        bc_stored.fetch_add(1, std::memory_order_relaxed);
        while (bc_map.size() > MaxPartBLibraries) {
            auto& back = bc_lru.back();
            evicted.push_back(std::move(back.second));
            bc_map.erase(back.first);
            bc_lru.pop_back();
            bc_evictions.fetch_add(1, std::memory_order_relaxed);
        }
    }
    // Destroy evicted handles outside bc_mutex.
    evicted.clear();
    return handle;
}

std::shared_ptr<const GplLibraryHandle> GplCache::GetOrCreatePartA(const GplPartAKey& key,
                                                                   vk::PipelineCache& pipeline_cache) {
    {
        std::scoped_lock lock{part_a_mutex};
        if (const auto it = part_a_map.find(key); it != part_a_map.end()) {
            part_a_lru.splice(part_a_lru.begin(), part_a_lru, it->second);
            return it->second->second;
        }
    }

    const VkGraphicsPipelineLibraryCreateInfoEXT gpl_ci{
        .sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_LIBRARY_CREATE_INFO_EXT,
        .pNext = nullptr,
        .flags = VK_GRAPHICS_PIPELINE_LIBRARY_VERTEX_INPUT_INTERFACE_BIT_EXT,
    };
    VkPipelineVertexInputStateCreateInfo vertex_input_ci{
        .sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO,
        .pNext = nullptr,
        .flags = 0,
        .vertexBindingDescriptionCount = static_cast<u32>(key.vertex_bindings.size()),
        .pVertexBindingDescriptions = key.vertex_bindings.data(),
        .vertexAttributeDescriptionCount = static_cast<u32>(key.vertex_attributes.size()),
        .pVertexAttributeDescriptions = key.vertex_attributes.data(),
    };
    const VkPipelineVertexInputDivisorStateCreateInfoEXT input_divisor_ci{
        .sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_DIVISOR_STATE_CREATE_INFO_EXT,
        .pNext = nullptr,
        .vertexBindingDivisorCount = static_cast<u32>(key.vertex_binding_divisors.size()),
        .pVertexBindingDivisors = key.vertex_binding_divisors.data(),
    };
    if (!key.vertex_binding_divisors.empty()) {
        vertex_input_ci.pNext = &input_divisor_ci;
    }
    const VkPipelineInputAssemblyStateCreateInfo input_assembly_ci{
        .sType = VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO,
        .pNext = nullptr,
        .flags = 0,
        .topology = key.topology,
        .primitiveRestartEnable = key.primitive_restart,
    };
    const VkPipelineDynamicStateCreateInfo dynamic_state_ci{
        .sType = VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO,
        .pNext = nullptr,
        .flags = 0,
        .dynamicStateCount = static_cast<u32>(key.dynamic_states.size()),
        .pDynamicStates = key.dynamic_states.data(),
    };
    const VkGraphicsPipelineCreateInfo pipeline_ci{
        .sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO,
        .pNext = &gpl_ci,
        .flags = VK_PIPELINE_CREATE_LIBRARY_BIT_KHR | key.pipeline_flags,
        .stageCount = 0,
        .pStages = nullptr,
        .pVertexInputState = &vertex_input_ci,
        .pInputAssemblyState = &input_assembly_ci,
        .pTessellationState = nullptr,
        .pViewportState = nullptr,
        .pRasterizationState = nullptr,
        .pMultisampleState = nullptr,
        .pDepthStencilState = nullptr,
        .pColorBlendState = nullptr,
        .pDynamicState = key.dynamic_states.empty() ? nullptr : &dynamic_state_ci,
        .layout = VK_NULL_HANDLE,
        .renderPass = VK_NULL_HANDLE,
        .subpass = 0,
        .basePipelineHandle = nullptr,
        .basePipelineIndex = 0,
    };
    vk::Pipeline created = device.GetLogical().CreateGraphicsPipeline(pipeline_ci, *pipeline_cache);
    auto handle = std::make_shared<const GplLibraryHandle>(std::move(created));

    std::vector<std::shared_ptr<const GplLibraryHandle>> evicted;
    {
        std::scoped_lock lock{part_a_mutex};
        if (const auto it = part_a_map.find(key); it != part_a_map.end()) {
            part_a_lru.splice(part_a_lru.begin(), part_a_lru, it->second);
            return it->second->second;
        }
        part_a_lru.emplace_front(key, handle);
        part_a_map.emplace(key, part_a_lru.begin());
        while (part_a_map.size() > MaxMicroCacheLibraries) {
            auto& back = part_a_lru.back();
            evicted.push_back(std::move(back.second));
            part_a_map.erase(back.first);
            part_a_lru.pop_back();
        }
    }
    evicted.clear();
    return handle;
}

std::shared_ptr<const GplLibraryHandle> GplCache::GetOrCreatePartD(const GplPartDKey& key,
                                                                   vk::PipelineCache& pipeline_cache) {
    {
        std::scoped_lock lock{part_d_mutex};
        if (const auto it = part_d_map.find(key); it != part_d_map.end()) {
            part_d_lru.splice(part_d_lru.begin(), part_d_lru, it->second);
            return it->second->second;
        }
    }

    const VkPipelineRenderingCreateInfo rendering_ci{
        .sType = VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO,
        .pNext = nullptr,
        .viewMask = 0,
        .colorAttachmentCount = key.color_attachment_count,
        .pColorAttachmentFormats =
            key.color_attachment_count != 0 ? key.color_formats.data() : nullptr,
        .depthAttachmentFormat = key.depth_format,
        .stencilAttachmentFormat = key.stencil_format,
    };
    const VkGraphicsPipelineLibraryCreateInfoEXT gpl_ci{
        .sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_LIBRARY_CREATE_INFO_EXT,
        .pNext = &rendering_ci,
        .flags = VK_GRAPHICS_PIPELINE_LIBRARY_FRAGMENT_OUTPUT_INTERFACE_BIT_EXT,
    };
    const VkPipelineMultisampleStateCreateInfo multisample_ci{
        .sType = VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO,
        .pNext = nullptr,
        .flags = 0,
        .rasterizationSamples = key.rasterization_samples,
        .sampleShadingEnable = key.sample_shading_enable,
        .minSampleShading = key.min_sample_shading,
        .pSampleMask = nullptr,
        .alphaToCoverageEnable = key.alpha_to_coverage,
        .alphaToOneEnable = key.alpha_to_one,
    };
    const VkPipelineColorBlendStateCreateInfo color_blend_ci{
        .sType = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO,
        .pNext = nullptr,
        .flags = 0,
        .logicOpEnable = key.logic_op_enable,
        .logicOp = key.logic_op,
        .attachmentCount = static_cast<u32>(key.attachments.size()),
        .pAttachments = key.attachments.data(),
        .blendConstants = {},
    };
    const VkPipelineDynamicStateCreateInfo dynamic_state_ci{
        .sType = VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO,
        .pNext = nullptr,
        .flags = 0,
        .dynamicStateCount = static_cast<u32>(key.dynamic_states.size()),
        .pDynamicStates = key.dynamic_states.data(),
    };
    const VkGraphicsPipelineCreateInfo pipeline_ci{
        .sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO,
        .pNext = &gpl_ci,
        .flags = VK_PIPELINE_CREATE_LIBRARY_BIT_KHR | key.pipeline_flags,
        .stageCount = 0,
        .pStages = nullptr,
        .pVertexInputState = nullptr,
        .pInputAssemblyState = nullptr,
        .pTessellationState = nullptr,
        .pViewportState = nullptr,
        .pRasterizationState = nullptr,
        .pMultisampleState = &multisample_ci,
        .pDepthStencilState = nullptr,
        .pColorBlendState = &color_blend_ci,
        .pDynamicState = key.dynamic_states.empty() ? nullptr : &dynamic_state_ci,
        .layout = VK_NULL_HANDLE,
        .renderPass = VK_NULL_HANDLE,
        .subpass = 0,
        .basePipelineHandle = nullptr,
        .basePipelineIndex = 0,
    };
    vk::Pipeline created = device.GetLogical().CreateGraphicsPipeline(pipeline_ci, *pipeline_cache);
    auto handle = std::make_shared<const GplLibraryHandle>(std::move(created));

    std::vector<std::shared_ptr<const GplLibraryHandle>> evicted;
    {
        std::scoped_lock lock{part_d_mutex};
        if (const auto it = part_d_map.find(key); it != part_d_map.end()) {
            part_d_lru.splice(part_d_lru.begin(), part_d_lru, it->second);
            return it->second->second;
        }
        part_d_lru.emplace_front(key, handle);
        part_d_map.emplace(key, part_d_lru.begin());
        while (part_d_map.size() > MaxMicroCacheLibraries) {
            auto& back = part_d_lru.back();
            evicted.push_back(std::move(back.second));
            part_d_map.erase(back.first);
            part_d_lru.pop_back();
        }
    }
    evicted.clear();
    return handle;
}

void GplCache::RecordFastLink(bool from_precache, double fast_link_ms) noexcept {
    fast_links.fetch_add(1, std::memory_order_relaxed);
    if (from_precache) {
        fast_link_precache_hits.fetch_add(1, std::memory_order_relaxed);
    }
    const u64 us = static_cast<u64>(fast_link_ms * 1000.0);
    fast_link_us_total.fetch_add(us, std::memory_order_relaxed);
}

void GplCache::RecordFallback() noexcept {
    fallbacks.fetch_add(1, std::memory_order_relaxed);
}

void GplCache::LogStats(const char* when) const {
    const u64 links = fast_links.load(std::memory_order_relaxed);
    const u64 pre_hits = fast_link_precache_hits.load(std::memory_order_relaxed);
    const u64 hits = bc_hits.load(std::memory_order_relaxed);
    const u64 misses = bc_misses.load(std::memory_order_relaxed);
    const u64 stored = bc_stored.load(std::memory_order_relaxed);
    const u64 evictions = bc_evictions.load(std::memory_order_relaxed);
    const u64 fallback_count = fallbacks.load(std::memory_order_relaxed);
    const double avg_link_ms =
        links != 0 ? (static_cast<double>(fast_link_us_total.load(std::memory_order_relaxed)) /
                      static_cast<double>(links) / 1000.0)
                   : 0.0;
    size_t a_size{};
    size_t bc_size{};
    size_t d_size{};
    {
        std::scoped_lock lock{part_a_mutex};
        a_size = part_a_map.size();
    }
    {
        std::scoped_lock lock{bc_mutex};
        bc_size = bc_map.size();
    }
    {
        std::scoped_lock lock{part_d_mutex};
        d_size = part_d_map.size();
    }
    LOG_INFO(Render_Vulkan,
             "[GPL Stats {}] B+C: stored={} live={}/{} hits={} misses={} evictions={} | "
             "MicroCaches: PartA={} PartD={} | FastLinks: total={} (from_cache={}) avg={:.3f}ms "
             "| Fallbacks={}",
             when, stored, bc_size, MaxPartBLibraries, hits, misses, evictions, a_size, d_size,
             links, pre_hits, avg_link_ms, fallback_count);
}

size_t GplCache::PartBCCount() const {
    std::scoped_lock lock{bc_mutex};
    return bc_map.size();
}

} // namespace Vulkan
