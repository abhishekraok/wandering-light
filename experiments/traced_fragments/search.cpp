// Search mark-28 programs that leave the inputs untouched below one new value.
// A word can use the top zero, one or two temporaries. Cache their effects on
// every shown stack, so appending a program never replays its prefix.
#include "../learned_words/vm.hpp"

#include <deque>

namespace {
constexpr unsigned max_cost = 160;
constexpr unsigned path_limit = 128;

struct Spec {
    unsigned start, count, left, right, commutes;
};
struct Move {
    PackedAction body;
    unsigned left, right, commutes;
};
using Column = std::array<Id, max_examples>;

struct Hash {
    std::size_t operator()(const Column& values) const {
        std::size_t hash = 0;
        for (Id v : values) hash = (hash ^ v) * 0x100000001b3ULL;
        return hash;
    }
};

struct Fragment {
    Column values;
    const Fragment* prefix;
    const Fragment* suffix;
    unsigned word;
    unsigned ordinal;
};

unsigned emit(const Fragment& f, unsigned* out, unsigned capacity) {
    unsigned n = 0;
    if (f.prefix) n = emit(*f.prefix, out, capacity);
    if (f.suffix) n += emit(*f.suffix, out+n, capacity-n);
    if (n >= capacity) throw std::length_error("program overflow");
    out[n] = f.word;
    return n+1;
}

// Index 1 is an integer, 2 a list. Only retain homogeneous effects.
using Layer = std::array<std::vector<const Fragment*>, 3>;
struct Stats {
    std::uint64_t attempts = 0, retained = 0, cost = 0, executions = 0;
};

class Search {
public:
    Search(VM& vm, Deadline& deadline, unsigned n, std::uint64_t budget, Stats& stats)
        : vm(vm), deadline(deadline), run(vm, deadline), n(n), budget(budget), stats(stats) {}

    int solve(Reader& reader, unsigned nw, const Spec* specs,
              Action data, const unsigned* costs, unsigned* out) {
        std::array<Column, max_stack_height> inputs{};
        unsigned height = 0;
        for (unsigned i = 0; i < n; ++i) {
            Id stack = reader.stack();
            if (!i) height = vm.stacks[stack].height;
            if (!height || vm.stacks[stack].height != height) throw UnsupportedExamples{};
            for (unsigned j = 0; j < height; ++j) {
                inputs[j][i] = vm.stacks[stack].value;
                stack = vm.stacks[stack].rest;
            }
            Id goal = reader.stack();
            if (vm.stacks[goal].height != 1) throw UnsupportedExamples{};
            target[i] = vm.stacks[goal].value;
        }
        if (!reader.finished()) throw std::invalid_argument("extra examples");
        for (unsigned i = 0; i < nw; ++i) {
            const auto& s = specs[i];
            if (s.start > data.size() || !s.count || s.count > data.size()-s.start ||
                s.left > 2 || s.right > 2 || (!s.left && s.right) ||
                !costs[i] || costs[i] > max_cost) return -2;
            moves.push_back({run.prepare(data.subspan(s.start, s.count)),
                             s.left, s.right, s.commutes});
        }
        // Copying an input costs three units, independently of its position.
        current = 3;
        for (unsigned i = 0; i < height; ++i) {
            if (record(inputs[i], nullptr, nullptr, nw+i)) return emit(winner, out, path_limit);
        }
        for (current = 1; current <= max_cost; ++current) {
            stats.cost = current;
            for (unsigned w = 0; w < nw; ++w) {
                if (costs[w] > current) continue;
                const unsigned rest = current - costs[w];
                const auto& m = moves[w];
                if (!m.left) {
                    if (rest == 0 && apply(w, nullptr, nullptr)) return emit(winner, out, path_limit);
                } else if (!m.right) {
                    for (auto a : layers[rest][m.left]) {
                        if (apply(w, a, nullptr)) return emit(winner, out, path_limit);
                    }
                } else {
                    for (unsigned k = 1; k < rest; ++k) {
                        const auto& rhs = layers[rest-k][m.right];
                        if (rhs.empty()) continue;
                        for (auto a : layers[k][m.left]) {
                            for (auto b : rhs) {
                                if (m.commutes && a->ordinal > b->ordinal) continue;
                                if (apply(w, a, b)) return emit(winner, out, path_limit);
                            }
                        }
                    }
                }
            }
        }
        return -1;
    }

private:
    bool record(const Column& values, const Fragment* a, const Fragment* b, unsigned w) {
        Fragment fragment{values, a, b, w, static_cast<unsigned>(bank.size())};
        if (values == target) {
            winner = fragment;
            return true;
        }
        auto kind = vm.values[values[0]].kind;
        if (kind != Kind::integer && kind != Kind::list) return false;
        bool varies = false;
        for (unsigned i = 0; i < n; ++i) {
            const Value& v = vm.values[values[i]];
            if (v.kind != kind || v.depth > 2) return false;
            varies |= values[i] != values[0];
        }
        // Avoid filling the chart with constant functions. Keep input copies
        // and literal pushes even when their observed results are constant.
        if (a && !varies && n > 1) return false;
        if (!seen.insert(values).second) return false;
        bank.push_back(fragment);
        ++stats.retained;
        layers[current][kind == Kind::integer ? 1 : 2].push_back(&bank.back());
        return false;
    }

    bool apply(unsigned w, const Fragment* a, const Fragment* b) {
        deadline.tick();
        if (stats.attempts == budget) throw BudgetSpent{};
        ++stats.attempts;
        Column values{};
        for (unsigned i = 0; i < n; ++i) {
            Id args = 0;
            if (a) args = vm.stacks.push(0, a->values[i]);
            if (b) args = vm.stacks.push(args, b->values[i]);
            const auto k = key(w, args);
            auto found = memo.find(k);
            Id value;
            if (found != memo.end()) {
                value = found->second;
            } else {
                ++stats.executions;
                Id stack = run.run(moves[w].body, args);
                value = stack == bad || vm.stacks[stack].height != 1
                    ? bad : vm.stacks[stack].value;
                if (memo.size() < transition_capacity) memo.emplace(k, value);
            }
            if (value == bad) return false;
            values[i] = value;
        }
        return record(values, a, b, w);
    }

    VM& vm;
    Deadline& deadline;
    AuthorVM run;
    unsigned n;
    std::uint64_t budget;
    Stats& stats;
    unsigned current = 0;
    Column target{};
    Fragment winner{};
    std::vector<Move> moves;
    std::deque<Fragment> bank;
    std::array<Layer, max_cost+1> layers;
    std::unordered_set<Column, Hash> seen;
    std::unordered_map<std::uint64_t, Id> memo;
};
}  // namespace

extern "C" const char* fragment_opcode(unsigned index) {
    return index < words.size() ? words[index] : nullptr;
}

extern "C" int fragment_search(const std::int64_t* wire, std::size_t length, unsigned n,
        unsigned nw, const Spec* specs, const std::uint8_t* data, std::size_t size,
        const unsigned* costs, std::uint64_t budget, unsigned timeout_ms,
        unsigned* program, Stats* stats) {
    if (!wire || !n || n > max_examples || !nw || nw > max_actions ||
        !specs || !data || !program || !stats || !costs) return -2;
    try {
        Deadline deadline(Clock::now() + std::chrono::milliseconds(timeout_ms));
        for (std::size_t i=0; i<size; ++i) if (data[i] >= words.size()) return -2;
        VM vm;
        Reader reader(wire, length, vm, deadline);
        Search search(vm, deadline, n, budget, *stats);
        return search.solve(reader, nw, specs, Action(data, size), costs, program);
    } catch (const DeadlineReached&) { return -3; }
      catch (const UnsupportedExamples&) { return -4; }
      catch (const ArenaFull&) { return -5; }
      catch (const BudgetSpent&) { return -6; }
      catch (const std::exception&) { return -2; }
}
