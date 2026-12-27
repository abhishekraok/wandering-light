#pragma once

#include <bit>
#include <cstdint>
#include <vector>

namespace {

// Single-use, append-only indexes. One allocation per growth step, no walk
// over the keys to free a finished search. -1 is a valid integer key and a
// failed transition is a valid result, so neither is an empty-slot marker.
class IdTable {
public:
    struct Entry {
        std::uint64_t key;
        std::uint32_t second;
        bool used;
    };

    std::size_t size() const { return count; }
    std::size_t storage_bytes() const { return slots.capacity() * sizeof(Entry); }
    static const Entry* end() { return nullptr; }

    // A column fingerprint is a hint only. The caller must also check all
    // the values associated with a matching fingerprint.
    const Entry* find(std::uint64_t key, auto matches) const {
        if (slots.empty()) return end();
        const auto mask = slots.size() - 1;
        for (auto i = mix(key) & mask; slots[i].used; i = (i + 1) & mask) {
            if (slots[i].key == key && matches(slots[i].second)) return &slots[i];
        }
        return end();
    }

    const Entry* find(std::uint64_t key) const {
        return find(key, [](std::uint32_t) { return true; });
    }

    void reserve(std::size_t capacity) {
        if (capacity <= slots.size()) return;
        std::vector<Entry> next(std::bit_ceil(capacity));
        for (const auto& item : slots) {
            if (item.used) insert(next, item);
        }
        slots.swap(next);
    }

    // Each caller has already checked for an equivalent entry.
    void emplace(std::uint64_t key, std::uint32_t result) {
        if (count * 3 >= slots.size() * 2) reserve(slots.empty() ? 512 : 2 * slots.size());
        insert(slots, {key, result, true});
        ++count;
    }

private:
    static std::uint64_t mix(std::uint64_t key) {
        // Interned pairs often differ only in their upper bits.
        key ^= key >> 29;
        key *= 0x9e3779b97f4a7c15ULL;
        return key ^ (key >> 32);
    }

    static void insert(std::vector<Entry>& table, Entry item) {
        const auto mask = table.size() - 1;
        auto i = mix(item.key) & mask;
        while (table[i].used) i = (i + 1) & mask;
        table[i] = item;
    }

    std::vector<Entry> slots;
    std::size_t count = 0;
};

}  // namespace
