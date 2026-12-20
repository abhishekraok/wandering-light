// Search mark-28 programs that leave the inputs untouched below one new value.
// A word can use the top zero, one or two temporaries. Cache their effects on
// every shown stack, so appending a program never replays its prefix.
#include "effect.hpp"

#include <deque>

namespace {
constexpr unsigned max_cost = 160;
constexpr unsigned path_limit = 128;
constexpr unsigned max_fits = 64;
constexpr unsigned max_contrasts = 128;
constexpr unsigned value_bits = std::bit_width(arena_capacity - 1);
static_assert(2 * value_bits + std::bit_width(max_actions - 1) <= 64);

using FragmentVM = StackVM<true>;

struct Spec {
    unsigned start, count, left, right, commutes;
};
enum class Inverse { none, sum, difference, product, concatenate, pair };

struct Move {
    PackedAction body;
    unsigned left, right, commutes;
    Inverse inverse;
};

Inverse inverse_for(Action body, const Spec& s) {
    if (s.left == 2 && s.right == 2 && body.size() == 1 && body[0] == cat) {
        return Inverse::concatenate;
    }
    if (s.left != 1 || s.right != 1) return Inverse::none;
    if (body.size() == 1) {
        switch (body[0]) {
        case add: return Inverse::sum;
        case sub: return Inverse::difference;
        case mul: return Inverse::product;
        }
    }
    if (std::ranges::equal(body, std::array{nil, swap, cons, swap, cons})) {
        return Inverse::pair;
    }
    return Inverse::none;
}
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
    unsigned ordinal, cost, length;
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
    std::uint64_t join_attempts = 0, joined = 0, fits = 0, contrasts = 0;
};

struct Fit {
    unsigned path[path_limit];
    unsigned length, cost;
    std::uint64_t attempts;
};

class Search {
public:
    Search(FragmentVM& vm, Deadline& deadline, unsigned n, std::uint64_t budget,
           std::uint64_t reserved, Stats& stats, std::span<Fit> fits,
           const double* effect, Contrast* contrasts, Clock::time_point join_after)
        : vm(vm), deadline(deadline), run(vm, deadline), n(n), limit(budget-reserved),
          reserved(reserved), stats(stats), fits(fits), effect(effect), contrasts(contrasts),
          join_after(join_after) {}

    int solve(WireReader<FragmentVM>& reader, unsigned nw, const Spec* specs,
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
            const auto body = data.subspan(s.start, s.count);
            moves.push_back({run.prepare(body), s.left, s.right, s.commutes,
                             reserved ? inverse_for(body, s) : Inverse::none});
        }
        // Copying an input costs three units, independently of its position.
        current = 3;
        for (unsigned i = 0; i < height; ++i) {
            if (record(inputs[i], nullptr, nullptr, nw+i)) return complete(out);
        }
        bool spent = false;
        try {
            if (forward(costs)) return complete(out);
        } catch (const BudgetSpent&) {
            if (!reserved) throw;
            spent = true;
        }
        if (reserved && !stats.fits) {
            limit = stats.attempts + reserved;
            if (finish(costs, spent)) return complete(out);
        }
        return spent ? -6 : -1;
    }

private:
    int complete(unsigned* out) {
        const auto length = emit(winner, out, path_limit);
        if (contrasts) trace_winner();
        return length;
    }

    void trace_winner() {
        constexpr unsigned window = 24;
        constexpr unsigned alternatives = 12;
        std::array<const Fragment*, path_limit> nodes;
        unsigned count = 0;
        auto visit = [&](auto&& self, const Fragment* fragment) -> void {
            if (!fragment || std::find(nodes.begin(), nodes.begin() + count, fragment)
                             != nodes.begin() + count) return;
            nodes[count++] = fragment;
            self(self, fragment->prefix);
            self(self, fragment->suffix);
        };
        visit(visit, winner.prefix);
        visit(visit, winner.suffix);
        auto distance = [](unsigned a, unsigned b) { return a > b ? a - b : b - a; };
        for (unsigned j = 0; j < count && stats.contrasts < max_contrasts; ++j) {
            const auto& positive = *nodes[j];
            if (!positive.prefix) continue;  // Ignore input copies and literals.
            const unsigned ordinal = positive.ordinal;
            const auto kind = vm.values[positive.values[0]].kind;
            std::array<const Fragment*, 2 * window + 1> nearby;
            unsigned size = 0;
            for (unsigned i = ordinal > window ? ordinal - window : 0;
                 i < bank.size() && i <= ordinal + window; ++i) {
                const auto& other = bank[i];
                if (other.prefix && vm.values[other.values[0]].kind == kind &&
                    std::find(nodes.begin(), nodes.begin() + count, &other) == nodes.begin() + count) {
                    nearby[size++] = &other;
                }
            }
            if (!size) continue;
            auto rank = [&](const Fragment* fragment) {
                return std::tuple{distance(positive.cost, fragment->cost),
                                  distance(ordinal, fragment->ordinal), fragment->ordinal};
            };
            std::sort(nearby.begin(), nearby.begin() + size,
                      [&](auto a, auto b) { return rank(a) < rank(b); });
            const auto preferred = describe_effect(vm.values, positive.values, target, n);
            for (unsigned i = 0; i < std::min(size, alternatives) &&
                                 stats.contrasts < max_contrasts; ++i) {
                contrasts[stats.contrasts++] = {
                    preferred, describe_effect(vm.values, nearby[i]->values, target, n)
                };
            }
        }
    }

    unsigned effect_penalty(const Column& values) const {
        const auto features = describe_effect(vm.values, values, target, n);
        long double score = effect[effect_count];
        for (unsigned i = 0; i < effect_count; ++i) {
            score += static_cast<long double>(effect[i]) * features[i];
        }
        return static_cast<unsigned>(std::round(std::clamp(score, 0.0L, 12.0L)));
    }

    bool forward(const unsigned* costs) {
        for (current = 1; current <= max_cost; ++current) {
            stats.cost = current;
            for (unsigned w = 0; w < moves.size(); ++w) {
                if (costs[w] > current) continue;
                const unsigned rest = current - costs[w];
                const auto& m = moves[w];
                if (!m.left) {
                    if (rest == 0 && apply(w, nullptr, nullptr)) return true;
                } else if (!m.right) {
                    for (auto a : layers[rest][m.left]) {
                        if (apply(w, a, nullptr)) return true;
                    }
                } else {
                    for (unsigned k = 1; k < rest; ++k) {
                        const auto& rhs = layers[rest-k][m.right];
                        if (rhs.empty()) continue;
                        for (auto a : layers[k][m.left]) {
                            for (auto b : rhs) {
                                if (m.commutes && a->ordinal > b->ordinal) continue;
                                if (apply(w, a, b)) return true;
                            }
                        }
                    }
                }
            }
        }
        return false;
    }

    const Fragment* lookup(const Column& values) const {
        auto found = seen.find(values);
        return found == seen.end() ? nullptr : found->second;
    }

    static bool invert_number(Inverse inverse, std::int64_t goal, std::int64_t left,
                              std::int64_t& right) {
        switch (inverse) {
        case Inverse::sum: return !__builtin_sub_overflow(goal, left, &right);
        case Inverse::difference: return !__builtin_sub_overflow(left, goal, &right);
        case Inverse::product:
            // A zero left argument has no unique inverse even for a zero goal.
            if (!left || (goal == std::numeric_limits<std::int64_t>::min() && left == -1)
                || goal % left) return false;
            right = goal / left;
            return true;
        default: return false;
        }
    }

    const Fragment* right_operand(Inverse inverse, const Fragment& a) {
        Column right{};
        for (unsigned i = 0; i < n; ++i) {
            if (inverse == Inverse::concatenate) {
                Id prefix = a.values[i];
                Id rest = target[i];
                while (prefix != Values::empty_list) {
                    if (rest == Values::empty_list || vm.values[prefix].head != vm.values[rest].head)
                        return nullptr;
                    prefix = vm.values[prefix].tail;
                    rest = vm.values[rest].tail;
                }
                right[i] = rest;
            } else {
                std::int64_t value;
                if (!invert_number(inverse, vm.values[target[i]].number,
                                   vm.values[a.values[i]].number, value)) return nullptr;
                right[i] = vm.values.integer(value);
            }
        }
        return lookup(right);
    }

    bool finish(const unsigned* costs, bool& spent) {
        const auto kind = vm.values[target[0]].kind;
        if (kind != Kind::integer && kind != Kind::list) return false;
        for (unsigned i = 1; i < n; ++i) {
            if (vm.values[target[i]].kind != kind) return false;
        }

        Fragment best{};
        best.cost = std::numeric_limits<unsigned>::max();
        auto consider = [&](unsigned w, const Fragment* a, const Fragment* b) {
            if (!a || !b || a->length + b->length >= path_limit) return;
            const unsigned cost = a->cost + b->cost + costs[w];
            if (cost < best.cost) best = Fragment{target, a, b, w, 0, cost, 0};
        };
        auto probe = [&]() {
            // Save the last attempt for checking the best join in the VM.
            if (limit - stats.attempts <= 1) {
                spent = true;
                return false;
            }
            deadline.tick();
            ++stats.attempts;
            ++stats.join_attempts;
            return true;
        };

        const unsigned args = kind == Kind::integer ? 1 : 2;
        std::vector<unsigned> inverse_words;
        for (unsigned w = 0; w < moves.size(); ++w) {
            auto inverse = moves[w].inverse;
            if (inverse == Inverse::pair && kind == Kind::list) {
                if (!probe()) break;
                Column left{}, right{};
                for (unsigned i = 0; i < n; ++i) {
                    const auto& pair = vm.values[target[i]];
                    if (pair.length != 2 || vm.values[pair.head].kind != Kind::integer ||
                        vm.values[vm.values[pair.tail].head].kind != Kind::integer) break;
                    left[i] = pair.head;
                    right[i] = vm.values[pair.tail].head;
                    if (i + 1 == n) consider(w, lookup(left), lookup(right));
                }
            } else if (inverse != Inverse::none && inverse != Inverse::pair &&
                       moves[w].left == args) {
                inverse_words.push_back(w);
            }
        }

        if (inverse_words.empty() && !best.prefix) return false;
        bool exhausted = false;
        // Enumerate one known operand by partial cost, and hash-lookup its complement.
        for (unsigned cost = 2; cost <= 2 * max_cost && cost < best.cost && !exhausted; ++cost) {
            for (unsigned w : inverse_words) {
                if (cost <= costs[w] || cost - costs[w] > max_cost) continue;
                for (auto a : layers[cost-costs[w]][args]) {
                    if (!probe()) {
                        exhausted = true;
                        break;
                    }
                    consider(w, a, right_operand(moves[w].inverse, *a));
                }
                if (exhausted) break;
            }
        }
        if (!best.prefix) return false;
        current = best.cost;
        stats.cost = current;
        stats.joined = apply(best.word, best.prefix, best.suffix, true);
        return stats.joined;
    }

    bool record(const Column& values, const Fragment* a, const Fragment* b, unsigned w,
                bool terminal = false) {
        const unsigned length = 1 + (a ? a->length : 0) + (b ? b->length : 0);
        Fragment fragment{values, a, b, w, static_cast<unsigned>(bank.size()), current, length};
        if (values == target) {
            if (!terminal && !fits.empty()) {
                if (length > path_limit) return false;
                auto& fit = fits[stats.fits++];
                fit.length = emit(fragment, fit.path, path_limit);
                fit.cost = current;
                fit.attempts = stats.attempts;
                // With a forward fit, the reserved work goes to collecting further fits.
                if (stats.fits == 1) limit += reserved;
            }
            if (terminal || stats.fits == fits.size()) {
                winner = fragment;
                return true;
            }
            // The goal can occur inside another fitting program too.
            // Keep the first such effect in the chart while looking for more.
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
        auto [entry, added] = seen.try_emplace(values, nullptr);
        if (!added) return false;
        if (effect && a) {
            fragment.cost += effect_penalty(values);
            if (fragment.cost > max_cost) {
                seen.erase(entry);
                return false;
            }
        }
        bank.push_back(fragment);
        entry->second = &bank.back();
        ++stats.retained;
        layers[fragment.cost][kind == Kind::integer ? 1 : 2].push_back(&bank.back());
        return false;
    }

    bool apply(unsigned w, const Fragment* a, const Fragment* b, bool terminal = false) {
        deadline.tick();
        // Reaching either forward cap transfers control to finish(). The
        // absolute deadline still applies during inverse lookup and replay.
        if (stats.attempts == limit ||
            (join_after != Clock::time_point::max() && !terminal && !stats.fits &&
             stats.attempts % 16 == 0 && Clock::now() >= join_after)) throw BudgetSpent{};
        ++stats.attempts;
        stats.join_attempts += terminal;
        Column values{};
        for (unsigned i = 0; i < n; ++i) {
            const Id left = a ? a->values[i] : 0;
            const Id right = b ? b->values[i] : 0;
            // A word has fixed arity, so zero can fill unused slots.
            const auto k = (std::uint64_t{w} << (2 * value_bits)) |
                           (std::uint64_t{left} << value_bits) | right;
            auto found = memo.find(k);
            Id value;
            if (found != memo.end()) {
                value = found->second;
            } else {
                ++stats.executions;
                vm.stacks.reset();
                Id args = 0;
                if (a) args = vm.stacks.push(0, left);
                if (b) args = vm.stacks.push(args, right);
                Id stack = run.run(moves[w].body, args);
                value = stack == bad || vm.stacks[stack].height != 1
                    ? bad : vm.stacks[stack].value;
                if (memo.size() < transition_capacity) memo.emplace(k, value);
            }
            if (value == bad) return false;
            values[i] = value;
        }
        return (!terminal || values == target) && record(values, a, b, w, terminal);
    }

    FragmentVM& vm;
    Deadline& deadline;
    WordVM<FragmentVM> run;
    unsigned n;
    std::uint64_t limit;
    const std::uint64_t reserved;
    Stats& stats;
    std::span<Fit> fits;
    const double* effect;
    Contrast* contrasts;
    Clock::time_point join_after;
    unsigned current = 0;
    Column target{};
    Fragment winner{};
    std::vector<Move> moves;
    std::deque<Fragment> bank;
    std::array<Layer, max_cost+1> layers;
    std::unordered_map<Column, const Fragment*, Hash> seen;
    std::unordered_map<std::uint64_t, Id> memo;
};
}  // namespace

extern "C" const char* fragment_opcode(unsigned index) {
    return index < words.size() ? words[index] : nullptr;
}

extern "C" int fragment_search(const std::int64_t* wire, std::size_t length, unsigned n,
        unsigned nw, const Spec* specs, const std::uint8_t* data, std::size_t size,
        const unsigned* costs, std::uint64_t budget, std::uint64_t reserved, std::int64_t timeout_ns,
        unsigned* program, Stats* stats, Fit* fits, unsigned fit_capacity,
        const double* effect, Contrast* contrasts, std::int64_t join_after_ns) {
    if (!wire || !n || n > max_examples || !nw || nw > max_actions ||
        !specs || !data || !program || !stats || !costs || reserved > budget ||
        fit_capacity > max_fits || (fit_capacity && (!fits || contrasts))) return -2;
    try {
        const auto start = Clock::now();
        Deadline deadline(start + std::chrono::nanoseconds(timeout_ns));
        const auto join_after = reserved && join_after_ns >= 0
            ? start + std::chrono::nanoseconds(join_after_ns) : Clock::time_point::max();
        for (std::size_t i=0; i<size; ++i) if (data[i] >= words.size()) return -2;
        FragmentVM vm;
        WireReader reader(wire, length, vm, deadline);
        Search search(vm, deadline, n, budget, reserved, *stats, {fits, fit_capacity},
                      effect, contrasts, join_after);
        return search.solve(reader, nw, specs, Action(data, size), costs, program);
    } catch (const DeadlineReached&) { return -3; }
      catch (const UnsupportedExamples&) { return -4; }
      catch (const ArenaFull&) { return -5; }
      catch (const BudgetSpent&) { return -6; }
      catch (const std::exception&) { return -2; }
}
