#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <stdexcept>
#include <vector>

// Logical shard -> physical slot; -1 means CPU resident. Hits do not reorder FIFO.
// Transfer callbacks finish before ownership is published. Caller serializes access.
class YCSBFifoCache {
public:
    std::vector<int32_t> slot;
    std::deque<uint32_t> fifo;
    std::vector<int32_t> free_slots;
    size_t loads{0}, evictions{0}, hits{0}, fallbacks{0};

    YCSBFifoCache(size_t shards, size_t capacity) : slot(shards, -1) {
        if (!capacity || capacity > shards) throw std::invalid_argument("invalid YCSB cache capacity");
        for (size_t i = capacity; i > 0; --i) free_slots.push_back(static_cast<int32_t>(i - 1));
    }

    template<class Store>
    void remove(uint32_t shard, Store store) {
        if (slot.at(shard) < 0) return;
        store(shard, slot[shard]);
        free_slots.push_back(slot[shard]);
        slot[shard] = -1;
        fifo.erase(std::find(fifo.begin(), fifo.end(), shard));
        ++evictions;
    }

    // Protect every requested resident shard before admitting any missing shard.
    // Recycle only idle shards, oldest first. Once no eligible slot remains,
    // execute missing shards on the CPU instead of starting another GPU wave.
    // Requested shards are unique. Hits do not refresh FIFO order.
    template<class Store, class Load>
    size_t prepare_batch(const std::vector<uint32_t>& requested, Store store, Load load) {
        std::vector<uint8_t> needed(slot.size(), 0);
        for (auto shard : requested) needed.at(shard) = 1;
        std::vector<uint32_t> eligible;
        for (auto shard : fifo) if (!needed[shard]) eligible.push_back(shard);
        size_t victim_index = 0, cpu_shards = 0;
        for (auto shard : requested) {
            if (slot.at(shard) >= 0) { ++hits; continue; }
            if (free_slots.empty()) {
                if (victim_index == eligible.size()) {
                    ++cpu_shards;
                    ++fallbacks;
                    continue;
                }
                remove(eligible[victim_index++], store);
            }
            const auto physical = free_slots.back();
            load(shard, physical);
            free_slots.pop_back();
            slot[shard] = physical;
            fifo.push_back(shard);
            ++loads;
        }
        return cpu_shards;
    }
};
