// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include <array>
#include <concepts>
#include <cstddef>
#include <cstdlib>
#include <cstring>
#include <span>
#include <type_traits>

#include "common/cityhash.h"
#include "common/common_types.h"
#include "common/settings.h"

namespace VideoCommon {

/// What a buffer cache runtime offers for stream uniform reuse.
///  - StreamUniformRef: a small trivially copyable description of one stream allocation (the
///    host buffer, its offset and whatever else the runtime needs to add it to a descriptor
///    payload again, e.g. the device address of the descriptor buffer path).
///  - LastStreamUniformRef(): the allocation made by the latest BindMappedUniformBuffer call.
///  - RebindStreamUniform(ref, size): adds `ref` to the descriptor payload exactly as
///    BindMappedUniformBuffer added the allocation the first time.
template <class R>
concept StreamUniformReusable = requires(R& runtime, u32 size) {
    typename R::StreamUniformRef;
    requires std::is_trivially_copyable_v<typename R::StreamUniformRef>;
    { runtime.LastStreamUniformRef() } -> std::same_as<typename R::StreamUniformRef>;
    runtime.RebindStreamUniform(runtime.LastStreamUniformRef(), size);
    { runtime.CurrentTick() } -> std::convertible_to<u64>;
};

/// EDEN_NX2_UBOREUSE=0 turns the reuse off (every small uniform buffer is copied, as before).
[[nodiscard]] inline bool UniformStreamReuseEnabled() noexcept {
    static const bool enabled = [] {
        const char* const value = std::getenv("EDEN_NX2_UBOREUSE");
        return value == nullptr || value[0] != '0';
    }();
    return enabled;
}

template <class Ref>
class UniformStreamReuse {
public:
    static constexpr u32 MaxBytes = 4096; // BufferCache's DEFAULT_SKIP_CACHE_SIZE
    static constexpr size_t NumStages = 5;
    static constexpr size_t NumSlots = 18; // Maxwell constant buffers per stage
    /// Higher miss tolerance to prevent premature cache deactivation during multi-kart pack rendering
    static constexpr u16 MissStreak = 32;
    static constexpr u16 DirectBinds = 16;
    /// Multi-entry associative history per slot to allow round-robin reuse across 12+ karts
    static constexpr size_t HistoryWays = 16;

    struct HistoryMeta {
        Ref ref{};
        u64 tick{};
        u64 device_addr{};
        u64 hash{};
        u32 size{};
    };

    struct Slot {
        Ref ref{};
        u64 tick{};
        u64 device_addr{}; ///< Where `bytes` were last read
        u32 size{};        // 0: nothing streamed yet
        u16 misses{};      ///< Binds in a row whose bytes differed from the slot's last
        u16 direct{};      ///< Binds left that copy without comparing
        u64 hash{};
        u8 history_next{};
        std::array<u8, MaxBytes> bytes{};
        std::array<HistoryMeta, HistoryWays> history_meta{};
        std::array<std::array<u8, MaxBytes>, HistoryWays> history_bytes{};
    };

    void Reset() noexcept {
        for (auto& stage : slots) {
            for (Slot& slot : stage) {
                slot.size = 0;
                slot.tick = 0;
                slot.misses = 0;
                slot.direct = 0;
                slot.hash = 0;
                slot.history_next = 0;
                for (auto& h : slot.history_meta) {
                    h.size = 0;
                    h.tick = 0;
                    h.device_addr = 0;
                    h.hash = 0;
                }
            }
        }
    }

    std::array<std::array<Slot, NumSlots>, NumStages> slots{};
    std::array<u8, MaxBytes> scratch{};
};

template <class Ref>
[[nodiscard]] inline UniformStreamReuse<Ref>& UniformStreamReuseState() noexcept {
    static UniformStreamReuse<Ref> state;
    return state;
}

/// Forgets every slot. Call it when a buffer cache (and so its runtime, scheduler and stream
/// buffer) is created: ticks restart with a new scheduler and the old references are dead.
template <class Runtime>
inline void ResetUniformStreamReuse() noexcept {
    if constexpr (StreamUniformReusable<Runtime>) {
        UniformStreamReuseState<typename Runtime::StreamUniformRef>().Reset();
    }
}

/// Binds the small uniform buffer at `device_addr` for (stage, cbuf `index`) through the stream
/// buffer, reusing the slot's previous allocation when the bytes and the command buffer are the
/// same. Returns false (nothing bound) when the buffer does not qualify, so the caller binds it
/// the classic way.
template <class Runtime, class DeviceMemory>
[[nodiscard]] bool BindSmallUniformReusing(Runtime& runtime, DeviceMemory& device_memory,
                                           size_t stage, u32 index, u32 binding_index,
                                           u64 device_addr, u32 size) {
    using Reuse = UniformStreamReuse<typename Runtime::StreamUniformRef>;
    if (size == 0 || size > Reuse::MaxBytes || stage >= Reuse::NumStages ||
        index >= Reuse::NumSlots) {
        return false;
    }
    Reuse& reuse = UniformStreamReuseState<typename Runtime::StreamUniformRef>();
    typename Reuse::Slot& slot = reuse.slots[stage][index];
    slot.device_addr = device_addr;
    const bool fast_ops = Settings::values.fast_buffer_cache_ops.GetValue();
    if (slot.direct != 0) {
        // A slot whose bytes change every bind: read straight into its bytes, no compare (from
        // skolvolt 9267908a3d). The bytes stay the last bind's, for keeps and their verify.
        --slot.direct;
        if (fast_ops) {
            const std::span<u8> span = runtime.BindMappedUniformBuffer(stage, binding_index, size);
            device_memory.ReadBlockUnsafe(device_addr, span.data(), size);
            slot.size = size;
            slot.ref = runtime.LastStreamUniformRef();
            slot.tick = runtime.CurrentTick();
            return true;
        }
        device_memory.ReadBlockUnsafe(device_addr, slot.bytes.data(), size);
        slot.size = size;
        slot.hash = Common::CityHash64(reinterpret_cast<const char*>(slot.bytes.data()), size);
        const std::span<u8> span = runtime.BindMappedUniformBuffer(stage, binding_index, size);
        std::memcpy(span.data(), slot.bytes.data(), size);
        slot.ref = runtime.LastStreamUniformRef();
        slot.tick = runtime.CurrentTick();
        return true;
    }
    const u8* src_ptr = nullptr;
    if (fast_ops && (device_addr & 0xFFFULL) + size <= 0x1000ULL) {
        src_ptr = device_memory.template GetPointer<u8>(device_addr);
    }
    if (src_ptr == nullptr) {
        u8* const scratch = reuse.scratch.data();
        device_memory.ReadBlockUnsafe(device_addr, scratch, size);
        src_ptr = scratch;
    }
    const u64 current_tick = runtime.CurrentTick();
    const u64 hash = Common::CityHash64(reinterpret_cast<const char*>(src_ptr), size);

    // 1. Check immediate previous bind
    const bool same_bytes =
        slot.size == size && slot.device_addr == device_addr && slot.hash == hash &&
        std::memcmp(slot.bytes.data(), src_ptr, size) == 0;
    if (same_bytes && slot.tick == current_tick) {
        slot.misses = 0;
        runtime.RebindStreamUniform(slot.ref, size);
        return true;
    }

    // 2. Check multi-entry associative history by device_addr (e.g. 12 karts in a race)
    for (size_t i = 0; i < Reuse::HistoryWays; ++i) {
        auto& h = slot.history_meta[i];
        if (h.size == size && h.device_addr == device_addr && h.tick == current_tick) {
            auto& h_bytes = slot.history_bytes[i];
            if (h.hash == hash && std::memcmp(h_bytes.data(), src_ptr, size) == 0) {
                // CACHE HIT: Rebind previous allocation for this device_addr
                slot.misses = 0;
                slot.ref = h.ref;
                slot.tick = current_tick;
                slot.device_addr = device_addr;
                slot.size = size;
                slot.hash = hash;
                std::memcpy(slot.bytes.data(), src_ptr, size);
                runtime.RebindStreamUniform(h.ref, size);
                return true;
            }
            // Same device_addr but bytes changed: update this entry directly
            const std::span<u8> span = runtime.BindMappedUniformBuffer(stage, binding_index, size);
            std::memcpy(span.data(), src_ptr, size);
            const auto new_ref = runtime.LastStreamUniformRef();
            slot.ref = new_ref;
            slot.tick = current_tick;
            slot.device_addr = device_addr;
            slot.size = size;
            slot.hash = hash;
            std::memcpy(slot.bytes.data(), src_ptr, size);

            h.ref = new_ref;
            h.tick = current_tick;
            h.hash = hash;
            std::memcpy(h_bytes.data(), src_ptr, size);

            if (++slot.misses >= Reuse::MissStreak) {
                slot.misses = 0;
                slot.direct = Reuse::DirectBinds;
            }
            return true;
        }
    }

    // 3. New device_addr: allocate from stream buffer
    const std::span<u8> span = runtime.BindMappedUniformBuffer(stage, binding_index, size);
    std::memcpy(span.data(), src_ptr, size);
    const auto ref = runtime.LastStreamUniformRef();

    slot.ref = ref;
    slot.tick = current_tick;
    slot.device_addr = device_addr;
    slot.size = size;
    slot.hash = hash;
    std::memcpy(slot.bytes.data(), src_ptr, size);

    // Record into round-robin history slot
    const u8 next_idx = slot.history_next;
    auto& h = slot.history_meta[next_idx];
    slot.history_next = static_cast<u8>((next_idx + 1) % Reuse::HistoryWays);
    h.ref = ref;
    h.tick = current_tick;
    h.device_addr = device_addr;
    h.size = size;
    h.hash = hash;
    std::memcpy(slot.history_bytes[next_idx].data(), src_ptr, size);

    if (++slot.misses >= Reuse::MissStreak) {
        slot.misses = 0;
        slot.direct = Reuse::DirectBinds;
    }
    return true;
}

/// Whether RebindKeptUniform binds the slot's last allocation again for this range: the slot's
/// last bind read the same range in the command buffer that is current now.
template <class Runtime>
[[nodiscard]] bool KeptUniformMatches(Runtime& runtime, size_t stage, u32 index, u64 device_addr,
                                      u32 size) {
    using Reuse = UniformStreamReuse<typename Runtime::StreamUniformRef>;
    if (size == 0 || size > Reuse::MaxBytes || stage >= Reuse::NumStages ||
        index >= Reuse::NumSlots) {
        return false;
    }
    const typename Reuse::Slot& slot =
        UniformStreamReuseState<typename Runtime::StreamUniformRef>().slots[stage][index];
    return slot.size == size && slot.device_addr == device_addr &&
           slot.tick == runtime.CurrentTick();
}

/// Uniform keeps: binds the slot's last allocation again without reading guest memory,
/// when that bind read the same range in this command buffer. The caller guarantees that nothing
/// ordered before this draw wrote the range since that bind (the previous draw's). Returns false
/// (nothing bound) otherwise.
template <class Runtime>
[[nodiscard]] bool RebindKeptUniform(Runtime& runtime, size_t stage, u32 index, u64 device_addr,
                                     u32 size) {
    if (!KeptUniformMatches(runtime, stage, index, device_addr, size)) {
        return false;
    }
    using Reuse = UniformStreamReuse<typename Runtime::StreamUniformRef>;
    const typename Reuse::Slot& slot =
        UniformStreamReuseState<typename Runtime::StreamUniformRef>().slots[stage][index];
    runtime.RebindStreamUniform(slot.ref, size);
    return true;
}

/// EDEN_NX2_UBO_KEEP_VERIFY: whether guest memory still holds the bytes the slot's last
/// bind read from the range RebindKeptUniform would reuse.
template <class Runtime, class DeviceMemory>
[[nodiscard]] bool KeptUniformHolds(DeviceMemory& device_memory, size_t stage, u32 index,
                                    u64 device_addr, u32 size) {
    using Reuse = UniformStreamReuse<typename Runtime::StreamUniformRef>;
    if (size == 0 || size > Reuse::MaxBytes || stage >= Reuse::NumStages ||
        index >= Reuse::NumSlots) {
        return false;
    }
    Reuse& reuse = UniformStreamReuseState<typename Runtime::StreamUniformRef>();
    const typename Reuse::Slot& slot = reuse.slots[stage][index];
    if (slot.size != size || slot.device_addr != device_addr) {
        return false;
    }
    device_memory.ReadBlockUnsafe(device_addr, reuse.scratch.data(), size);
    return std::memcmp(slot.bytes.data(), reuse.scratch.data(), size) == 0;
}

} // namespace VideoCommon
