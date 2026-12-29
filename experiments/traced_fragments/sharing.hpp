// Optional batch search. Included by search.cpp to use its exact action menu,
// wire format and stack VM. Inputs are in bottom-to-top order followed by the
// shown output columns of independently answered questions.
#pragma once

extern "C" int fragment_shared_v1(
        const std::uint8_t* data, std::size_t size, const Spec* specs, unsigned nw,
        const std::int64_t* wire, std::size_t length, unsigned n, unsigned donors,
        unsigned (*matches)[3], unsigned capacity, std::uint64_t* stats) {
    if (!n || n > max_examples || !donors || nw > max_actions ||
        !data || !specs || !wire || !stats || !matches) return -1;
    try {
        Deadline deadline(Clock::time_point::max());
        FragmentVM vm;
        WordVM run(vm, deadline);
        WireReader reader(wire, length, vm, deadline);
        std::array<Column, max_stack_height> columns{};
        Column target{};
        unsigned width = 0;
        for (unsigned i = 0; i < n; ++i) {
            Id stack = reader.stack();
            if (!i) width = vm.stacks[stack].height;
            if (width <= donors || vm.stacks[stack].height != width) return 0;
            for (unsigned j = width; j; --j) {
                columns[j-1][i] = vm.stacks[stack].value;
                stack = vm.stacks[stack].rest;
            }
            Id goal = reader.stack();
            if (vm.stacks[goal].height != 1) return 0;
            target[i] = vm.stacks[goal].value;
        }
        if (!reader.finished()) return -1;
        const auto height = width - donors;
        stats[2] = height;
        std::array<std::vector<unsigned>, 3> slots;
        slots[0].push_back(width);  // Missing right argument of a unary word.
        for (unsigned j = 0; j < width; ++j) {
            if (columns[j] == target) continue;
            const auto kind = vm.values[columns[j][0]].kind;
            if (kind != Kind::integer && kind != Kind::list) continue;
            bool same = true;
            for (unsigned i = 1; i < n; ++i)
                if (vm.values[columns[j][i]].kind != kind) same = false;
            if (same) slots[kind == Kind::integer ? 1 : 2].push_back(j);
        }
        for (std::size_t i = 0; i < size; ++i) if (data[i] >= words.size()) return -1;
        unsigned found = 0;
        for (unsigned w = 0; w < nw; ++w) {
            const auto& s = specs[w];
            if (s.start > size || !s.count || s.count > size-s.start ||
                s.left > 2 || s.right > 2) return -1;
            if (!s.left || slots[s.left].empty() || slots[s.right].empty()) continue;
            const auto op = run.prepare(Action(data + s.start, s.count));
            for (auto a : slots[s.left]) for (auto b : slots[s.right]) {
                if (a < height && (b < height || b == width)) continue;
                ++stats[0];
                unsigned i = 0;
                for (; i < n; ++i) {
                    vm.stacks.reset();
                    Id args = vm.stacks.push(0, columns[a][i]);
                    if (b < width) args = vm.stacks.push(args, columns[b][i]);
                    ++stats[1];
                    const Id result = run.run(op, args);
                    if (result == bad || vm.stacks[result].height != 1 ||
                        vm.stacks[result].value != target[i]) break;
                }
                if (i != n) continue;
                if (found < capacity) {
                    matches[found][0] = w;
                    matches[found][1] = a;
                    matches[found][2] = b;
                }
                ++found;
            }
        }
        return found;
    } catch (const UnsupportedExamples&) { return 0; }
      catch (const ArenaFull&) { return 0; }
      catch (const std::exception&) { return -1; }
}
