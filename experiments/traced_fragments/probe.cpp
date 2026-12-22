#include "../learned_words/vm.hpp"
#include "table.hpp"

namespace {
using ProbeVM = StackVM<true, ValueArena<IdTable, IdTable, 1024>>;

void write_value(const ProbeVM& vm, Id id, std::int64_t*& out) {
    const auto& value = vm.values[id];
    switch (value.kind) {
    case Kind::integer: *out++ = 0; *out++ = value.number; break;
    case Kind::boolean: *out++ = 1; *out++ = value.number; break;
    case Kind::list:
        *out++ = 2; *out++ = value.length;
        for (auto i = id; i != Values::empty_list; i = vm.values[i].tail)
            write_value(vm, vm.values[i].head, out);
        break;
    case Kind::symbol: *out++ = 3; *out++ = value.number; break;
    case Kind::mark: *out++ = 4; break;
    }
}
}

extern "C" const char* probe_opcode(unsigned index) {
    return index < words.size() ? words[index] : nullptr;
}

extern "C" void traced_probe_v1(
        const std::uint8_t* body, std::size_t length, const std::int64_t* wire,
        std::size_t wire_count, const std::uint32_t* offsets, unsigned count, std::uint32_t* results,
        std::int64_t* output, std::uint32_t capacity) {
    if (count > max_examples || !results) return;
    std::fill_n(results, count, bad);
    if (!body || !wire || !offsets || !output || length > max_expanded_tokens ||
        std::any_of(body, body + length, [](auto op) { return op >= words.size(); })) return;
    try {
        Deadline deadline(Clock::time_point::max());
        ProbeVM vm;
        WordVM runner(vm, deadline);
        const auto prepared = runner.prepare(Action(body, length));
        auto* next = output;
        for (unsigned i = 0; i < count; ++i) {
            if (offsets[i] >= offsets[i + 1] || offsets[i + 1] > wire_count) continue;
            vm.stacks.reset();
            try {
                WireReader reader(wire + offsets[i], offsets[i + 1] - offsets[i], vm, deadline);
                const auto input = reader.stack();
                if (!reader.finished()) continue;
                const auto stack = runner.run(prepared, input);
                if (stack == bad || vm.stacks[stack].height != 1) continue;
                const Id id = vm.stacks[stack].value;
                const auto& value = vm.values[id];
                if (value.kind != Kind::integer && value.kind != Kind::list) continue;
                if (2 * value.size > capacity - (next - output)) continue;
                results[i] = next - output;
                write_value(vm, id, next);
            } catch (const UnsupportedExamples&) {
                continue;
            } catch (const std::invalid_argument&) {
                continue;
            }
        }
    } catch (const ArenaFull&) {
        return;
    } catch (const std::exception&) {
        return;
    }
}
