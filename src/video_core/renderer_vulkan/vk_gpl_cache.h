// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include <array>
#include <atomic>
#include <cstdint>
#include <list>
#include <memory>
#include <mutex>
#include <unordered_map>
#include <vector>

#include "common/common_types.h"
#include "video_core/engines/maxwell_3d.h"
#include "video_core/vulkan_common/vulkan_wrapper.h"

namespace Vulkan {

class Device;

struct GplLibraryHandle {
    explicit GplLibraryHandle(vk::Pipeline pipeline_) : pipeline{std::move(pipeline_)} {}

    [[nodiscard]] VkPipeline Handle() const noexcept {
        return *pipeline;
    }

    vk::Pipeline pipeline;
};

struct GplPartAKey {
    VkPipelineCreateFlags pipeline_flags{};
    VkPrimitiveTopology topology{VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST};
    VkBool32 primitive_restart{VK_FALSE};
    std::vector<VkVertexInputBindingDescription> vertex_bindings;
    std::vector<VkVertexInputBindingDivisorDescriptionEXT> vertex_binding_divisors;
    std::vector<VkVertexInputAttributeDescription> vertex_attributes;
    std::vector<VkDynamicState> dynamic_states;

    [[nodiscard]] size_t Hash() const noexcept;
    [[nodiscard]] bool operator==(const GplPartAKey& rhs) const noexcept;
};

struct GplPartBCKey {
    u64 vs_hash{};
    u64 ps_hash{};
    u64 vs_spirv_hash{};
    u64 ps_spirv_hash{};
    u64 state_variant_hash{};
    uintptr_t pipeline_layout{};

    [[nodiscard]] size_t Hash() const noexcept;
    [[nodiscard]] bool operator==(const GplPartBCKey& rhs) const noexcept = default;
};

struct GplPartDKey {
    VkPipelineCreateFlags pipeline_flags{};
    std::array<VkFormat, Tegra::Engines::Maxwell3D::Regs::NumRenderTargets> color_formats{};
    u32 color_attachment_count{};
    VkFormat depth_format{VK_FORMAT_UNDEFINED};
    VkFormat stencil_format{VK_FORMAT_UNDEFINED};
    VkSampleCountFlagBits rasterization_samples{VK_SAMPLE_COUNT_1_BIT};
    VkBool32 sample_shading_enable{VK_FALSE};
    f32 min_sample_shading{0.0f};
    VkBool32 alpha_to_coverage{VK_FALSE};
    VkBool32 alpha_to_one{VK_FALSE};
    VkBool32 logic_op_enable{VK_FALSE};
    VkLogicOp logic_op{VK_LOGIC_OP_COPY};
    std::vector<VkPipelineColorBlendAttachmentState> attachments;
    std::vector<VkDynamicState> dynamic_states;

    [[nodiscard]] size_t Hash() const noexcept;
    [[nodiscard]] bool operator==(const GplPartDKey& rhs) const noexcept;
};

struct GplPartAKeyHash {
    size_t operator()(const GplPartAKey& k) const noexcept {
        return k.Hash();
    }
};

struct GplPartBCKeyHash {
    size_t operator()(const GplPartBCKey& k) const noexcept {
        return k.Hash();
    }
};

struct GplPartDKeyHash {
    size_t operator()(const GplPartDKey& k) const noexcept {
        return k.Hash();
    }
};

/// Thread-safe cache for VK_EXT_graphics_pipeline_library subsets:
/// - Part A (Vertex Input Interface) micro-cache
/// - Part B+C (Pre-Rasterization + Fragment Shaders) LRU-bounded library cache (cap 5,000)
/// - Part D (Fragment Output Interface with Dynamic Rendering formats) micro-cache
class GplCache {
public:
    static constexpr size_t MaxPartBLibraries = 5000;
    static constexpr size_t MaxMicroCacheLibraries = 2048;

    explicit GplCache(const Device& device_);
    ~GplCache();

    GplCache(const GplCache&) = delete;
    GplCache& operator=(const GplCache&) = delete;

    [[nodiscard]] std::shared_ptr<const GplLibraryHandle> FindPartBC(const GplPartBCKey& key);
    [[nodiscard]] bool ContainsPartBC(const GplPartBCKey& key) const;
    std::shared_ptr<const GplLibraryHandle> StorePartBC(const GplPartBCKey& key,
                                                        vk::Pipeline pipeline);

    [[nodiscard]] std::shared_ptr<const GplLibraryHandle> GetOrCreatePartA(
        const GplPartAKey& key, vk::PipelineCache& pipeline_cache);

    [[nodiscard]] std::shared_ptr<const GplLibraryHandle> GetOrCreatePartD(
        const GplPartDKey& key, vk::PipelineCache& pipeline_cache);

    void RecordFastLink(bool from_precache, double fast_link_ms) noexcept;
    void RecordFallback() noexcept;
    void LogStats(const char* when) const;

    [[nodiscard]] size_t PartBCCount() const;

private:
    const Device& device;

    using PartBCList = std::list<std::pair<GplPartBCKey, std::shared_ptr<const GplLibraryHandle>>>;
    mutable std::mutex bc_mutex;
    PartBCList bc_lru;
    std::unordered_map<GplPartBCKey, PartBCList::iterator, GplPartBCKeyHash> bc_map;

    using PartAList = std::list<std::pair<GplPartAKey, std::shared_ptr<const GplLibraryHandle>>>;
    mutable std::mutex part_a_mutex;
    PartAList part_a_lru;
    std::unordered_map<GplPartAKey, PartAList::iterator, GplPartAKeyHash> part_a_map;

    using PartDList = std::list<std::pair<GplPartDKey, std::shared_ptr<const GplLibraryHandle>>>;
    mutable std::mutex part_d_mutex;
    PartDList part_d_lru;
    std::unordered_map<GplPartDKey, PartDList::iterator, GplPartDKeyHash> part_d_map;

    std::atomic<u64> bc_stored{0};
    std::atomic<u64> bc_hits{0};
    std::atomic<u64> bc_misses{0};
    std::atomic<u64> bc_evictions{0};
    std::atomic<u64> fast_links{0};
    std::atomic<u64> fast_link_precache_hits{0};
    std::atomic<u64> fallbacks{0};
    std::atomic<u64> fast_link_us_total{0};
};

} // namespace Vulkan
