// Search mark-28 programs that leave the inputs untouched below one new value.
// A word can use the top zero, one or two temporaries. Cache their effects on
// every shown stack, so appending a program never replays its prefix.
#include "effect.hpp"
#include "loops.hpp"
#include "table.hpp"

#include <deque>
#include <memory>
#include <numeric>
#include <optional>
#include <ranges>
#include <unordered_map>

namespace {
constexpr unsigned max_cost = 160;
constexpr unsigned input_cost = 3;
constexpr unsigned path_limit = 128;
constexpr unsigned max_fits = 64;
constexpr unsigned max_contrasts = 128;
constexpr unsigned value_bits = std::bit_width(arena_capacity - 1);

using FragmentVM = StackVM<true, ValueArena<IdTable, IdTable, 1024>>;
// Second-pass words may all be new. Key space must fit two entire disjoint menus.
static_assert(2 * value_bits + std::bit_width(2 * max_actions - 1) <= 64);

struct Retained {
    FragmentVM vm;
    IdTable memo;
    unsigned runs = 0;
};

struct Spec {
    unsigned start, count, left, right, commutes;
};
// Nullable array in fragment_search_v14, in the same order as the wire pairs.
// left is the deepest argument; right is zero for unary sites.
struct CallSite {
    const std::uint8_t* before;
    unsigned before_length;
    const std::uint8_t* after;
    unsigned after_length;
    unsigned left, right;
};
struct InverseSpec {
    unsigned word, argument, left, right, cost, start, count;
};
enum class Inverse { none, sum, difference, product, concatenate, pair };

struct Move {
    PackedAction body;
    unsigned left, right, commutes;
    Inverse inverse;
    unsigned code;  // Menu-independent identity for the retained transition table.
    unsigned delayed;  // Predicted result kind for a deferred group, or zero.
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

struct Pending {
    const Fragment* prefix;
    const Fragment* suffix;
    unsigned word;
    Id first;  // bad marks a whole product, identified by its first operands.
    unsigned cost;
    bool completed = false;
    Pending* next = nullptr;
    const Fragment* retained = nullptr;
};
using PendingLayers = std::array<std::vector<Pending>, max_cost+1>;

unsigned emit(const Fragment& f, unsigned* out, unsigned capacity) {
    unsigned n = 0;
    if (f.prefix) n = emit(*f.prefix, out, capacity);
    if (f.suffix) n += emit(*f.suffix, out+n, capacity-n);
    if (n >= capacity) throw std::length_error("program overflow");
    out[n] = f.word;
    return n+1;
}

#include "affine.hpp"

// Index 1 is an integer, 2 a list. Only retain homogeneous effects.
using Layer = std::array<std::vector<const Fragment*>, 3>;
struct Extension {
    std::uint64_t forward, reserved, max_executions;
};

struct Stats {
    std::uint64_t attempts = 0, retained = 0, cost = 0, executions = 0;
    std::uint64_t join_attempts = 0, joined = 0, fits = 0, contrasts = 0, skipped = 0;
    std::uint64_t inverse_rule = 0;  // One-based index into the supplied inverses.
    std::uint64_t early_join_attempts = 0, early_joined = 0;
    std::uint64_t checked_extension = 0, prefix_executions = 0, extended = 0;
    std::uint64_t repair_scans = 0, repair_attempts = 0, repaired = 0;
};

struct Fit {
    unsigned path[path_limit];
    unsigned length, cost;
    std::uint64_t attempts;
};

using Accept = int (*)(const unsigned*, unsigned);
using CompleteEarly = int (*)(const OutputFit*);

class Search {
public:
    Search(Retained& state, Deadline& deadline, unsigned n, std::uint64_t budget,
           std::uint64_t reserved, const Extension* extension, Stats& stats, std::span<Fit> fits,
           const double* effect, Contrast* contrasts, Clock::time_point join_after,
           bool lazy, unsigned loop_options, bool refine, const std::uint8_t* blocked, std::uint64_t* work,
           bool synthesized, std::span<const InverseSpec> inverses, Action inverse_data,
           Accept accept, CompleteEarly complete_early)
        : vm(state.vm), deadline(deadline), run(vm, deadline, loop_options & 1, LoopCompiler(loop_options & 2)),
          n(n), limit(budget-reserved),
          reserved(reserved), extension(extension), stats(stats), fits(fits), effect(effect), contrasts(contrasts),
          join_after(join_after), blocked(blocked), work(work),
          synthesized(synthesized), inverses(inverses), inverse_data(inverse_data),
          pending(lazy ? std::make_unique<PendingLayers>() : nullptr), refine_joins(refine), memo(state.memo),
          accept(accept), complete_early(complete_early) {}

    void fit_output(OutputFit& fit) const { Affine(vm, n, fit).fit(target, bank); }

    int solve(WireReader<FragmentVM>& reader, unsigned nw, const Spec* specs,
              Action data, const unsigned* costs, unsigned* out, bool early_joins, const unsigned* ids,
              const CallSite* sites, bool delay_by_type, std::uint64_t repair_budget,
              const std::uint8_t* predictions) {
        const auto ordinary = limit + reserved;
        std::array<Column, max_stack_height> inputs{};
        unsigned height = 0;
        if (sites) callers.reserve(n);
        for (unsigned i = 0; i < n; ++i) {
            Id stack = reader.stack();
            if (sites) {
                const auto& site = sites[i];
                if (!site.left || site.left > 2 || site.right > 2 ||
                    site.left != sites[0].left || site.right != sites[0].right)
                    throw UnsupportedExamples{};
                height = site.right ? 2 : 1;
                enter(site, stack, i, inputs);
            } else {
                if (!i) height = vm.stacks[stack].height;
                if (!height || vm.stacks[stack].height != height) throw UnsupportedExamples{};
                for (unsigned j = 0; j < height; ++j) {
                    inputs[j][i] = vm.stacks[stack].value;
                    stack = vm.stacks[stack].rest;
                }
            }
            Id goal = reader.stack();
            if (vm.stacks[goal].height != 1) throw UnsupportedExamples{};
            target[i] = vm.stacks[goal].value;
        }
        if (!reader.finished()) throw std::invalid_argument("extra examples");
        if (sites && !limit) return -6;  // Validate a cached invocation only.
        const unsigned need = predictions ? needed_kind() : 0;
        for (unsigned i = 0; i < nw; ++i) {
            const auto& s = specs[i];
            const unsigned guess = need && s.left ? predictions[i] : 0;
            if (s.start > data.size() || !s.count || s.count > data.size()-s.start ||
                s.left > 2 || s.right > 2 || (!s.left && s.right) ||
                !costs[i] || costs[i] > max_cost) return -2;
            const auto body = data.subspan(s.start, s.count);
            const auto code = ids ? ids[i] : i;
            if (code >= 2 * max_actions) return -2;
            moves.push_back({run.prepare(body), s.left, s.right, s.commutes,
                             reserved && !synthesized ? inverse_for(body, s) : Inverse::none,
                             code, guess != need ? guess : 0});
        }
        for (const auto& spec : inverses) if (!valid_inverse(spec)) return -2;
        if (early_joins && reserved / 5 >= 2) {
            checkpoint = limit / 5;
            prices = costs;
        }
        // Copying an input costs three units, independently of its position.
        current = input_cost;
        for (unsigned i = 0; i < height; ++i) {
            if (record(inputs[i], nullptr, nullptr, nw+i)) return complete(out);
        }
        bool spent = false;
        try {
            if (forward(costs, delay_by_type)) return completed_early ? -7 : complete(out);
        } catch (const BudgetSpent&) {
            if (!reserved && !repair_budget) throw;
            spent = true;
        }
        if (reserved && !stats.fits) {
            limit = stats.attempts + (reserved - stats.join_attempts);
            if (join(costs, spent)) return complete(out);
        }
        if (repair_budget) {
            if (auto size = repair(out, ordinary, repair_budget)) return size;
        }
        return spent ? -6 : -1;
    }

private:
    // Look for a change at one position in a partial answer. For one
    // occurrence of a subtree, its surrounding program is a function of
    // that subtree's value. Preserve it on successes and require it to
    // change on failures. Neither condition requires another VM call.
    unsigned repair(unsigned* out, std::uint64_t ordinary, std::uint64_t allowance) {
        struct Partial {
            const Fragment* root;
            unsigned mask;
        };
        std::vector<Partial> roots;
        for (const auto& f : bank) {
            if (!f.prefix || vm.values[f.values[0]].kind != vm.values[target[0]].kind) continue;
            unsigned mask = 0;
            for (unsigned i = 0; i < n; ++i)
                if (f.values[i] == target[i]) mask |= 1u << i;
            if (mask) roots.push_back({&f, mask});
        }
        const auto count = std::min<std::size_t>(roots.size(), 128);
        std::partial_sort(roots.begin(), roots.begin() + count, roots.end(), [](Partial a, Partial b) {
            const auto x = std::popcount(a.mask), y = std::popcount(b.mask);
            if (x != y) return x > y;
            return std::tie(a.root->cost, a.root->ordinal) < std::tie(b.root->cost, b.root->ordinal);
        });
        roots.resize(count);

        struct Edge {
            const Fragment* parent;
            bool left;
        };
        std::vector<Edge> path;
        // Bound cheap comparisons even when no replacement qualifies.
        auto done = [&] {
            return stats.repair_attempts == allowance || stats.repair_scans / 32 >= ordinary;
        };
        for (auto [root, mask] : roots) {
            auto fits = [&](const Fragment& donor) {
                for (unsigned i = 0; i < n; ++i) {
                    if (mask & (1u << i)) continue;
                    // Only position i is read by evaluate. Other branches
                    // keep their original values throughout the replay.
                    Fragment arg;
                    arg.values[i] = donor.values[i];
                    for (auto step = path.rbegin(); step != path.rend(); ++step) {
                        const auto& p = *step->parent;
                        arg.values[i] = evaluate(p.word, step->left ? &arg : p.prefix,
                                                step->left ? p.suffix : &arg, i);
                        if (arg.values[i] == bad) return false;
                    }
                    if (arg.values[i] != target[i]) return false;
                }
                return true;
            };
            auto replace = [&](const Fragment& slot) -> unsigned {
                const auto anchor = std::countr_zero(mask);
                for (const auto& donor : bank) {
                    if (done()) return 0;
                    deadline.tick();
                    ++stats.repair_scans;
                    if (donor.values[anchor] != slot.values[anchor] ||
                        root->length - slot.length + donor.length > path_limit) continue;
                    unsigned i = 0;
                    for (; i < n; ++i)
                        if ((donor.values[i] == slot.values[i]) != bool(mask & (1u << i))) break;
                    if (i != n) continue;
                    ++stats.attempts;
                    ++stats.repair_attempts;
                    if (!fits(donor)) continue;

                    // Rebuild only the ancestors of this occurrence. The
                    // same subtree may still occur elsewhere in the answer.
                    const Fragment* child = &donor;
                    std::vector<Fragment> result;
                    result.reserve(path.size());
                    for (auto step = path.rbegin(); step != path.rend(); ++step) {
                        auto& p = result.emplace_back(*step->parent);
                        (step->left ? p.prefix : p.suffix) = child;
                        child = &p;
                    }
                    stats.cost = root->cost - slot.cost + donor.cost;
                    stats.repaired = 1;
                    return emit(*child, out, path_limit);
                }
                return 0;
            };
            auto walk = [&](auto&& self, const Fragment& parent) -> unsigned {
                for (bool left : {true, false}) {
                    const auto* child = left ? parent.prefix : parent.suffix;
                    if (!child) continue;
                    path.push_back({&parent, left});
                    if (auto size = replace(*child)) return size;
                    if (auto size = self(self, *child)) return size;
                    path.pop_back();
                    if (done()) return 0;
                }
                return 0;
            };
            if (auto size = walk(walk, *root)) return size;
            if (done()) break;
        }
        return 0;
    }

    bool join(const unsigned* costs, bool& spent) {
        return synthesized ? finish_synthesized(costs, spent) : finish(costs, spent);
    }

    bool early_join() {
        // Joins append to the bank and seen, but never to forward layers.
        // Snapshot lazy completion flags and complement links too. Pending
        // fragments refer to stable deque entries. Keep the VM and memo warm.
        const auto boundary = bank.size();
        auto saved_pending = std::make_unique<PendingLayers>(*pending);
        auto saved_seen = seen;
        const auto forward_limit = limit;
        const auto layer = current;
        limit = stats.attempts + reserved / 5;
        bool spent = false;
        try {
            stats.early_joined = join(prices, spent);
        } catch (...) {
            stats.early_join_attempts = stats.join_attempts;
            throw;
        }
        stats.early_join_attempts = stats.join_attempts;
        if (stats.early_joined) {
            if (!accept) return true;
            unsigned path[path_limit];
            const auto length = emit(winner, path, path_limit);
            if (accept(path, length)) return true;
            // Resume as for a miss, charging all probes including this hit.
            stats.early_joined = stats.joined = stats.fits = 0;
            winner = Fragment{};
        }

        buckets.clear();
        branches.clear();
        edges = IdTable{};
        pending.swap(saved_pending);
        seen = std::move(saved_seen);
        while (bank.size() > boundary) bank.pop_back();
        current = layer;
        stats.cost = layer;
        stats.retained = boundary;
        // Probe and replay attempts count against the reverse reserve only.
        limit = forward_limit + stats.join_attempts;
        if (complete_early) {
            // Only use expressions from the restored forward search. The
            // caller may also solve a subquestion using a separate reserve.
            OutputFit proposal{};
            Affine(vm, n, proposal).fit(target, bank, false);
            completed_early = complete_early(&proposal);
        }
        return completed_early;
    }

    bool valid_inverse(const InverseSpec& spec) const {
        if (spec.word >= moves.size() || spec.argument > 1 ||
            !spec.left || spec.left > 2 || spec.right > 2 ||
            !spec.cost || spec.cost > max_cost || !spec.count || spec.count > max_action_tokens ||
            spec.start > inverse_data.size() || spec.count > inverse_data.size() - spec.start)
            return false;
        const auto& move = moves[spec.word];
        if (!move.left) return false;
        if (!spec.right) return !spec.argument && (!move.right || move.left == move.right);
        return move.right && spec.right == (spec.argument ? move.left : move.right);
    }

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

    // A price-p result cannot be used before p plus the price of
    // a consumer and, for a binary consumer, its other argument.
    // Every expression contains an input copy or a nullary move.
    std::array<unsigned, 3> first_use(const unsigned* costs, bool by_type) const {
        unsigned leaf = input_cost;
        if (by_type) {
            for (unsigned i = 0; i < moves.size(); ++i) {
                const auto& m = moves[i];
                if (!m.left) leaf = std::min(leaf, costs[i]);
                // A custom commutative move could compare ordinals across kinds.
                if (m.commutes && m.right && m.left != m.right) by_type = false;
            }
        }
        // Index 0 records the ordinary promotion boundary for budget accounting.
        std::array<unsigned, 3> delay{max_cost, max_cost, max_cost};
        for (unsigned i = 0; i < moves.size(); ++i) {
            const auto& m = moves[i];
            if (!m.left) continue;
            delay[0] = std::min(delay[0], costs[i]);
            const unsigned price = costs[i] + (by_type && m.right ? leaf : 0);
            delay[m.left] = std::min(delay[m.left], price);
            if (m.right) delay[m.right] = std::min(delay[m.right], price);
        }
        if (!by_type) delay[1] = delay[2] = delay[0];
        return delay;
    }

    // Check at the original handoff to backward search. Both forward
    // cutoffs must see the same memo, and a join cannot buy another pass.
    bool extend() {
        if (!extension || stats.checked_extension) return false;
        stats.checked_extension = 1;
        stats.prefix_executions = stats.executions;
        if (stats.executions > extension->max_executions) return false;
        limit = extension->forward;
        reserved = extension->reserved;
        stats.extended = 1;
        return true;
    }

    // A backward query for an integer pair can still ask for integers.
    // Stay eager if the targets disagree or both kinds could finish a join.
    unsigned needed_kind() const {
        unsigned kind = 0;
        bool pair = reserved;
        for (unsigned i = 0; i < n; ++i) {
            const auto& v = vm.values[target[i]];
            unsigned k = v.kind == Kind::integer ? 1 : v.kind == Kind::list ? 2 : 0;
            if (!k || (i && k != kind)) return 0;
            kind = k;
            if (pair && (k != 2 || v.length != 2 || vm.values[v.head].kind != Kind::integer ||
                         vm.values[vm.values[v.tail].head].kind != Kind::integer)) pair = false;
        }
        return pair ? 0 : kind;
    }

    // The first elements identify complete operand layers. By the time a
    // consumer sees a layer, all its operands of that kind have been promoted.
    // Charge the ordinary attempts now, even if no consumer ever appears.
    bool postpone(unsigned w, unsigned left, unsigned right = 0) {
        const auto& m = moves[w];
        const auto& xs = layers[left][m.left];
        if (xs.empty()) return true;
        std::uint64_t count = xs.size();
        const Fragment* b = nullptr;
        if (right) {
            const auto& ys = layers[right][m.right];
            if (ys.empty()) return true;
            b = ys.front();
            if (!m.commutes) count *= ys.size();
            else if (&xs == &ys) count = count * (count + 1) / 2;
            else if (xs.front()->ordinal > ys.back()->ordinal) return true;
            else if (xs.back()->ordinal < b->ordinal) count *= ys.size();
            else return false;  // Interleaved ordinals need the ordinary loop.
        }
        // Visit the early join at exactly its ordinary attempt boundary.
        if (stats.attempts < checkpoint && count >= checkpoint - stats.attempts) return false;
        deadline.tick();
        const auto paid = std::min(limit - stats.attempts, count);
        stats.attempts += paid;
        if (paid < count) throw BudgetSpent{};
        (*pending)[current].push_back({xs.front(), b, w, bad, current});
        return true;
    }

    void expand_group(const Pending& group) {
        const auto& m = moves[group.word];
        auto complete_one = [&](const Fragment* a, const Fragment* b) {
            deadline.tick();
            auto p = group;
            p.prefix = a;
            p.suffix = b;
            p.first = evaluate(p.word, a, b, 0);
            if (p.first == bad) return;
            // A surprise of the other kind missed its own promotion boundary.
            // Never append it to a layer that could have been consumed already.
            const auto& v = vm.values[p.first];
            const auto kind = m.delayed == 1 ? Kind::integer : Kind::list;
            if (v.kind == kind && v.depth <= 2) materialize(p, false);
        };
        for (auto a : layers[group.prefix->cost][m.left]) {
            if (!group.suffix) complete_one(a, nullptr);
            else for (auto b : layers[group.suffix->cost][m.right]) {
                if (!m.commutes || a->ordinal <= b->ordinal) complete_one(a, b);
            }
        }
    }

    bool forward(const unsigned* costs, bool delay_by_type) {
        const auto delay = first_use(costs, delay_by_type);
        const auto fast = std::min(delay[1], delay[2]);
        const auto slow = std::max(delay[1], delay[2]);
        const auto first_kind = delay[1] < delay[2] ? Kind::integer : Kind::list;
        for (current = 1; current <= max_cost; ++current) {
            stats.cost = current;
            // Keep "budget" vs "exhausted" and the reported cost stable.
            // At its ordinary boundary no part of this layer has moved yet.
            if (pending && stats.attempts == limit && current > delay[0] &&
                !(*pending)[current - delay[0]].empty() && !extend()) throw BudgetSpent{};
            if (pending && current > fast) {
                if (current > slow) promote(current - slow);
                if (fast != slow) promote(current - fast, first_kind);
            }
            for (unsigned w = 0; w < moves.size(); ++w) {
                if (costs[w] > current) continue;
                const unsigned rest = current - costs[w];
                const auto& m = moves[w];
                if (!m.left) {
                    if (rest == 0 && apply(w, nullptr, nullptr)) return true;
                } else if (!m.right) {
                    if (m.delayed && postpone(w, rest)) continue;
                    for (auto a : layers[rest][m.left]) {
                        if (apply(w, a, nullptr)) return true;
                    }
                } else {
                    for (unsigned k = 1; k < rest; ++k) {
                        const auto& rhs = layers[rest-k][m.right];
                        if (rhs.empty()) continue;
                        if (m.delayed && postpone(w, k, rest-k)) continue;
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
        auto found = seen.find(Hash{}(values), [&](Id i) { return bank[i].values == values; });
        return found == seen.end() ? nullptr : &bank[found->second];
    }

    // Keep a reserved join clock for probing the already complete chart.
    bool can_complete_pending() const {
        return pending && join_after == Clock::time_point::max();
    }

    // A split stores only proposals that disagreed with a previous query
    // here. Earlier proposals may have moved deeper into this same branch.
    // Append at the tail so each queue stays in original proposal order.
    struct Queue {
        Pending* head = nullptr;
        Pending* tail = nullptr;
        void push(Pending& p) {
            p.next = nullptr;
            if (head) tail->next = &p;
            else head = &p;
            tail = &p;
        }
    };

    Id split(Id parent, Id value) {
        const auto edge = key(parent, value);
        if (auto found = edges.find(edge)) return found->second;
        // First-level queues already use VM value IDs.
        if (branches.size() >= bad - arena_capacity) throw ArenaFull{};
        Id id = arena_capacity + static_cast<Id>(branches.size());
        branches.emplace_back();
        edges.emplace(edge, id);
        return id;
    }

    const Fragment* refine(const Column& values) {
        // path[k] names the queue matching the first k results. Keep IDs,
        // not references into branches, since split() can move the vector.
        std::array<Id, max_examples + 1> path;
        path[1] = values[0];
        unsigned known = 1;
        while (known < n) {
            auto link = edges.find(key(path[known], values[known]));
            if (!link) break;
            path[++known] = link->second;
        }
        // Visit older proposals first. A known operand may already have
        // been completed separately. lookup() has checked those results.
        for (unsigned k = known; k; --k) {
            auto head = [&]() -> Pending*& {
                return k == 1 ? buckets[path[k]] : branches[path[k] - arena_capacity].head;
            };
            while (auto* proposal = head()) {
                deadline.tick();
                auto& p = *proposal;
                head() = p.next;
                if (p.completed) continue;
                unsigned i = k;
                for (; i < n; ++i) {
                    Id v = evaluate(p.word, p.prefix, p.suffix, i);
                    if (v == bad) {
                        p.completed = true;
                        break;
                    }
                    if (v != values[i]) {
                        const Id child = split(path[i], v);
                        branches[child - arena_capacity].push(p);
                        break;
                    }
                    if (i == known && i + 1 < n) {
                        path[i + 1] = split(path[i], v);
                        ++known;
                    }
                }
                if (i == n) {
                    // Every position matched a real execution.
                    p.completed = true;
                    if (auto hit = keep(p, values, true)) return hit;
                }
            }
        }
        return nullptr;
    }

    // A missing complement may have been screened but never needed by
    // forward search. Group these proposals by their first result once,
    // preserving cost and proposal order inside each bucket.
    const Fragment* complement(const Column& values) {
        auto hit = lookup(values);
        if (hit || !can_complete_pending()) return hit;
        if (buckets.empty()) {
            buckets.resize(1);
            for (auto& layer : std::views::reverse(*pending)) {
                for (auto& p : std::views::reverse(layer)) {
                    deadline.tick();
                    if (p.first == bad) continue;
                    if (p.first >= buckets.size()) buckets.resize(p.first + 1);
                    p.next = buckets[p.first];
                    buckets[p.first] = &p;
                }
            }
        }
        if (values[0] >= buckets.size()) return nullptr;
        if (refine_joins) return refine(values);
        auto& head = buckets[values[0]];
        while (head) {
            deadline.tick();
            auto& p = *head;
            head = p.next;
            const auto* candidate = materialize(p, true);
            if (candidate && candidate->values == values) return candidate;
        }
        return nullptr;
    }

    bool finish_synthesized(const unsigned* costs, bool& spent) {
        if (inverses.empty()) return false;
        const auto kind = vm.values[target[0]].kind;
        if (kind != Kind::integer && kind != Kind::list) return false;
        for (unsigned i = 1; i < n; ++i) if (vm.values[target[i]].kind != kind) return false;
        const unsigned target_type = kind == Kind::integer ? 1 : 2;
        const Fragment goal{target, nullptr, nullptr, 0, 0, 0, 0};
        struct Rule {
            unsigned id, word, argument, other_type, price;
            PackedAction body;
        };
        std::vector<Rule> rules;
        rules.reserve(inverses.size());
        unsigned first_cost = 3 * max_cost, last_cost = 0;
        for (unsigned i = 0; i < inverses.size(); ++i) {
            deadline.tick();
            const auto& spec = inverses[i];
            if (spec.left != target_type) continue;
            const auto price = costs[spec.word] + spec.cost;
            first_cost = std::min(first_cost, price + (spec.right != 0));
            last_cost = std::max(last_cost, price + (spec.right ? max_cost : 0));
            const auto body = inverse_data.subspan(spec.start, spec.count);
            for (auto op : body) if (op >= words.size()) throw std::invalid_argument("inverse opcode");
            rules.push_back({i, spec.word, spec.argument, spec.right, price,
                             run.prepare(body)});
        }

        // Include delayed columns because a matching complement may still need materialization.
        std::vector<bool> possible_first;
        auto allows_first = [&](Id value) {
            if (n == 1) return true;
            if (possible_first.empty()) {
                auto mark = [&](Id first) {
                    deadline.tick();
                    if (first >= possible_first.size()) possible_first.resize(first + 1);
                    possible_first[first] = true;
                };
                for (const auto& fragment : bank) mark(fragment.values[0]);
                if (can_complete_pending()) {
                    for (const auto& layer : *pending)
                        for (const auto& proposal : layer) mark(proposal.first);
                }
            }
            return value < possible_first.size() && possible_first[value];
        };

        IdTable inverse_memo;
        bool stopped = false;
        auto probe = [&](const Rule& rule, const Fragment* known) {
            deadline.tick();
            // Keep a verification attempt available before guessing an operand.
            if (limit - stats.attempts < 2) {
                spent = stopped = true;
                return false;
            }
            ++stats.attempts;
            ++stats.join_attempts;
            const auto& move = moves[rule.word];
            const auto wanted = (rule.argument ? move.right : move.left) == 1
                ? Kind::integer : Kind::list;
            Column guess{};
            for (unsigned i = 0; i < n; ++i) {
                const auto value = evaluate_call(inverse_memo, rule.id, rule.body, &goal, known, i);
                if (value == bad || vm.values[value].kind != wanted || (!i && !allows_first(value)))
                    return false;
                guess[i] = value;
            }
            const auto* unknown = complement(guess);
            if (!unknown) return false;
            // A unary inverse of a binary word can recover the shared argument of f(x, x).
            const auto* other = known ? known : (move.right ? unknown : nullptr);
            const auto* a = rule.argument ? other : unknown;
            const auto* b = rule.argument ? unknown : other;
            if (a->length + (b ? b->length : 0) >= path_limit) return false;
            current = a->cost + (b ? b->cost : 0) + costs[rule.word];
            stats.cost = current;
            if (!apply(rule.word, a, b, true)) return false;
            stats.joined = 1;
            stats.inverse_rule = rule.id + 1;
            return true;
        };

        // The unknown operand has no price yet. Rank by the inverse, the
        // forward word and the known operand. Preserve menu order on ties.
        for (unsigned total = first_cost; total <= last_cost && !stopped; ++total) {
            deadline.tick();
            for (const auto& rule : rules) {
                deadline.tick();
                if (!rule.other_type) {
                    if (total == rule.price && probe(rule, nullptr)) return true;
                } else if (total > rule.price && total - rule.price <= max_cost) {
                    const auto layer = total - rule.price;
                    for (const auto* known : layers[layer][rule.other_type]) {
                        if (probe(rule, known)) return true;
                        if (stopped) break;
                    }
                    if (!stopped && can_complete_pending()) {
                        const auto wanted = rule.other_type == 1 ? Kind::integer : Kind::list;
                        for (auto& proposal : (*pending)[layer]) {
                            deadline.tick();
                            if (vm.values[proposal.first].kind != wanted) continue;
                            if (const auto* known = materialize(proposal, true);
                                known && probe(rule, known)) return true;
                            if (stopped) break;
                        }
                    }
                }
                if (stopped) break;
            }
        }
        return false;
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
        return complement(right);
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
                    if (i + 1 == n) {
                        if (auto a = complement(left)) consider(w, a, complement(right));
                    }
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
                const auto layer = cost - costs[w];
                auto visit = [&](const Fragment* a) {
                    if (!probe()) exhausted = true;
                    else consider(w, a, right_operand(moves[w].inverse, *a));
                };
                for (auto a : layers[layer][args]) {
                    visit(a);
                    if (exhausted) break;
                }
                // Pending left operands follow the same order as in eager
                // search. A previous complement lookup may have filled one.
                if (!exhausted && can_complete_pending()) {
                    for (auto& p : (*pending)[layer]) {
                        deadline.tick();
                        if (p.first == bad || vm.values[p.first].kind != kind) continue;
                        if (auto a = materialize(p, true)) visit(a);
                        if (exhausted) break;
                    }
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

    struct Caller {
        std::vector<Id> lower;
        PackedAction after;
        IdTable accepts;
    };

    PackedAction caller_part(const std::uint8_t* code, unsigned length) {
        if (!length) return {};
        if (!code) throw std::invalid_argument("null caller body");
        if (length > max_expanded_tokens) throw UnsupportedExamples{};
        const Action body(code, length);
        for (auto op : body) if (op >= words.size()) throw UnsupportedExamples{};
        auto packed = run.prepare(body);
        // The hole is an invocation, not a token inside a quotation. Valid
        // literal quotations are packed into a single captured step.
        for (const auto& step : packed) {
            if (step.captured == bad && (step.op == open_mark || step.op == close_mark))
                throw UnsupportedExamples{};
        }
        return packed;
    }

    void enter(const CallSite& site, Id stack, unsigned i, std::span<Column> inputs) {
        auto before = caller_part(site.before, site.before_length);
        if (!before.empty()) {
            ++stats.executions;
            stack = run.run(before, stack);
        }
        if (stack == bad || vm.stacks[stack].marked) throw UnsupportedExamples{};
        auto take = [&](unsigned type) {
            if (!stack) throw UnsupportedExamples{};
            const auto cell = vm.stacks[stack];
            if (vm.values[cell.value].kind != (type == 1 ? Kind::integer : Kind::list))
                throw UnsupportedExamples{};
            stack = cell.rest;
            return cell.value;
        };
        // Input copies count from the top, opposite the order in a signature.
        if (site.right) inputs[0][i] = take(site.right);
        inputs[site.right != 0][i] = take(site.left);

        auto& c = callers.emplace_back();
        c.lower.resize(vm.stacks[stack].height);
        while (stack) {
            const auto& cell = vm.stacks[stack];
            c.lower[cell.height-1] = cell.value;
            stack = cell.rest;
        }
        c.after = caller_part(site.after, site.after_length);
        vm.stacks.reset();  // Keep interned values, never scratch stack IDs.
    }

    bool resume(const Caller& c, Id value, Id goal) {
        // Only the caller's final output must be an integer or a list.
        // A suffix may, for example, consume a predicate result directly.
        if (c.after.empty()) return c.lower.empty() && value == goal;
        vm.stacks.reset();
        Id stack = 0;
        for (auto id : c.lower) stack = vm.stacks.push(stack, id);
        stack = vm.stacks.push(stack, value);
        ++stats.executions;
        stack = run.run(c.after, stack);
        return stack != bad && vm.stacks[stack].height == 1 && vm.stacks[stack].value == goal;
    }

    // Each part gets its own bounded VM invocation. Replay the full, expanded
    // program before submission to enforce the shared fuel and stack limits.
    bool matches(const Column& values) {
        if (callers.empty()) return values == target;
        for (unsigned i = 0; i < n; ++i) {
            auto& c = callers[i];
            const Id value = values[i];
            if (const auto* hit = c.accepts.find(value)) {
                if (!hit->second) return false;
            } else {
                const bool ok = resume(c, value, target[i]);
                c.accepts.emplace(value, ok);
                if (!ok) return false;
            }
        }
        return true;
    }

    bool record(const Column& values, const Fragment* a, const Fragment* b, unsigned w,
                bool terminal = false) {
        auto fragment = make_fragment(values, a, b, w, current);
        if (matches(values)) {
            if (!terminal && !fits.empty()) {
                if (fragment.length > path_limit) return false;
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
        retain(fragment);
        return false;
    }

    Fragment make_fragment(const Column& values, const Fragment* a, const Fragment* b,
                           unsigned w, unsigned cost) const {
        if (bank.size() >= bad) throw ArenaFull{};
        const unsigned length = 1 + (a ? a->length : 0) + (b ? b->length : 0);
        return {values, a, b, w, static_cast<unsigned>(bank.size()), cost, length};
    }

    const Fragment* retain(Fragment& fragment, bool join_only = false) {
        const auto& values = fragment.values;
        auto kind = vm.values[values[0]].kind;
        if (kind != Kind::integer && kind != Kind::list) return nullptr;
        bool varies = false;
        for (unsigned i = 0; i < n; ++i) {
            const Value& v = vm.values[values[i]];
            if (v.kind != kind || v.depth > 2) return nullptr;
            varies |= values[i] != values[0];
        }
        // Avoid filling the chart with constant functions. Keep input copies
        // and literal pushes even when their observed results are constant.
        if (fragment.prefix && !varies && n > 1) return nullptr;
        if (lookup(values)) return nullptr;
        if (effect && fragment.prefix) {
            fragment.cost += effect_penalty(values);
            if (fragment.cost > max_cost) return nullptr;
        }
        bank.push_back(fragment);
        seen.emplace(Hash{}(values), fragment.ordinal);
        ++stats.retained;
        // finish() may still be iterating a layer.
        if (!join_only) {
            layers[fragment.cost][kind == Kind::integer ? 1 : 2].push_back(&bank.back());
        }
        return &bank.back();
    }

    Id evaluate_call(IdTable& calls, unsigned w, const PackedAction& body,
                     const Fragment* a, const Fragment* b, unsigned i, unsigned* fuel = nullptr) {
        const Id left = a ? a->values[i] : 0;
        const Id right = b ? b->values[i] : 0;
        // A word has fixed arity, so zero can fill unused slots.
        const auto k = (std::uint64_t{w} << (2 * value_bits)) |
                       (std::uint64_t{left} << value_bits) | right;
        if (auto found = calls.find(k); found != calls.end()) return found->second;
        ++stats.executions;
        vm.stacks.reset();
        Id args = 0;
        if (a) args = vm.stacks.push(0, left);
        if (b) args = vm.stacks.push(args, right);
        Id stack = run.run(body, args, fuel);
        const Id value = stack == bad || vm.stacks[stack].height != 1
            ? bad : vm.stacks[stack].value;
        if (calls.size() < transition_capacity) calls.emplace(k, value);
        return value;
    }

    Id evaluate(unsigned w, const Fragment* a, const Fragment* b, unsigned i,
                unsigned* fuel = nullptr) {
        return evaluate_call(memo, moves[w].code, moves[w].body, a, b, i, fuel);
    }

    // A proposal is charged once at screening. Every VM miss is charged
    // where it runs, including the work deferred to a later cost layer.
    bool screen(unsigned w, const Fragment* a, const Fragment* b, unsigned* fuel = nullptr) {
        const Id first = evaluate(w, a, b, 0, fuel);
        if (first == bad) return false;
        if (first == target[0]) {
            unsigned i = 1;
            for (; i < n; ++i) {
                Id result = evaluate(w, a, b, i, fuel);
                if (result == bad) return false;
                if (result != target[i]) break;
            }
            if (i == n) return record(target, a, b, w);
        }
        const auto& value = vm.values[first];
        if (value.depth <= 2 && (value.kind == Kind::integer || value.kind == Kind::list)) {
            (*pending)[current].push_back({a, b, w, first, current});
        }
        return false;
    }

    const Fragment* materialize(Pending& p, bool join_only) {
        if (p.completed) return p.retained;
        p.completed = true;
        Column values{};
        values[0] = p.first;
        for (unsigned i = 1; i < n; ++i) {
            values[i] = evaluate(p.word, p.prefix, p.suffix, i);
            if (values[i] == bad) return nullptr;
        }
        return keep(p, values, join_only);
    }

    const Fragment* keep(Pending& p, const Column& values, bool join_only) {
        auto fragment = make_fragment(values, p.prefix, p.suffix, p.word, p.cost);
        p.retained = retain(fragment, join_only);
        return p.retained;
    }

    void promote(unsigned cost, std::optional<Kind> only = {}) {
        // Keep the original order within each kind. The remaining proposals
        // stay available to backward queries, even on the last forward layer.
        auto& proposals = (*pending)[cost];
        if (proposals.empty()) return;
        std::size_t remaining = 0;
        for (std::size_t j = 0; j < proposals.size(); ++j) {
            deadline.tick();
            if (j % 16 == 0 && join_after != Clock::time_point::max() &&
                Clock::now() >= join_after) throw BudgetSpent{};
            auto& p = proposals[j];
            const bool grouped = p.first == bad;
            const auto kind = grouped ? (moves[p.word].delayed == 1 ? Kind::integer : Kind::list)
                                      : vm.values[p.first].kind;
            if (only && kind != *only) {
                if (j != remaining) proposals[remaining] = p;
                ++remaining;
            } else if (grouped) {
                expand_group(p);
            } else {
                materialize(p, false);
            }
        }
        if (remaining) proposals.resize(remaining);
        else std::vector<Pending>().swap(proposals);
        if (join_after != Clock::time_point::max() && Clock::now() >= join_after) throw BudgetSpent{};
    }

    bool apply(unsigned w, const Fragment* a, const Fragment* b, bool terminal = false) {
        deadline.tick();
        // Reaching either forward cap transfers control to finish(). The
        // absolute deadline still applies during inverse lookup and replay.
        if ((stats.attempts == limit && (terminal || !extend())) ||
            (join_after != Clock::time_point::max() && !terminal && !stats.fits &&
             (stats.attempts + stats.skipped) % 16 == 0 && Clock::now() >= join_after))
            throw BudgetSpent{};
        // Only forward applications of one word to another have learned edges.
        // Reads have indices >= nw. Neither the final join nor its probes are filtered.
        const auto nw = moves.size();
        const auto row = 2 * w * nw;
        if (blocked && !terminal && a &&
            ((a->word < nw && blocked[row + a->word]) ||
             (b && b->word < nw && blocked[row + nw + b->word]))) {
            ++stats.skipped;
            return false;
        }
        ++stats.attempts;
        stats.join_attempts += terminal;
        if (pending && !terminal) {
            if (!work || !a) {
                if (screen(w, a, b)) return true;
                return stats.attempts == checkpoint && early_join();
            }
            // Each operand sees one proposal (16 units) plus the immediate
            // VM fuel on misses. Completion of a deferred column is separate.
            unsigned fuel = 0;
            bool hit = screen(w, a, b, &fuel);
            if (a->word < nw) work[row + a->word] += 16 + fuel;
            if (b && b->word < nw) work[row + nw + b->word] += 16 + fuel;
            return hit || (stats.attempts == checkpoint && early_join());
        }
        Column values{};
        for (unsigned i = 0; i < n; ++i) {
            const Id value = evaluate(w, a, b, i);
            if (value == bad) return false;
            values[i] = value;
        }
        return (!terminal || values == target) && record(values, a, b, w, terminal);
    }

    FragmentVM& vm;
    Deadline& deadline;
    WordVM<FragmentVM, LoopCompiler> run;
    unsigned n;
    std::uint64_t limit;
    std::uint64_t reserved;
    const Extension* extension;
    Stats& stats;
    std::span<Fit> fits;
    const double* effect;
    Contrast* contrasts;
    Clock::time_point join_after;
    const std::uint8_t* blocked;
    std::uint64_t* work;
    bool synthesized;
    std::span<const InverseSpec> inverses;
    Action inverse_data;
    std::unique_ptr<PendingLayers> pending;
    std::vector<Pending*> buckets;
    bool refine_joins;
    std::vector<Queue> branches;
    IdTable edges;
    std::uint64_t checkpoint = 0;
    const unsigned* prices = nullptr;
    unsigned current = 0;
    Column target{};
    Fragment winner{};
    std::vector<Move> moves;
    std::deque<Fragment> bank;
    std::array<Layer, max_cost+1> layers;
    IdTable seen;
    IdTable& memo;
    Accept accept;
    CompleteEarly complete_early;
    bool completed_early = false;
    std::vector<Caller> callers;
};
}  // namespace

extern "C" const char* fragment_opcode(unsigned index) {
    return index < words.size() ? words[index] : nullptr;
}

extern "C" Retained* fragment_memory_new() noexcept {
    try { return new Retained{}; } catch (...) { return nullptr; }
}

extern "C" void fragment_memory_delete(Retained* p) noexcept { delete p; }

extern "C" void fragment_memory_info(const Retained* p, std::uint64_t* result) noexcept {
    result[0] = p->vm.values.size();
    result[1] = p->memo.size();
    result[2] = p->vm.values.storage_bytes() + p->memo.storage_bytes();
}

extern "C" int fragment_search_v14(const std::int64_t* wire, std::size_t length, unsigned n,
        unsigned nw, const Spec* specs, const std::uint8_t* data, std::size_t size,
        const unsigned* costs, std::uint64_t budget, std::uint64_t reserved, std::int64_t timeout_ns,
        unsigned* program, Stats* stats, Fit* fits, unsigned fit_capacity,
        const double* effect, Contrast* contrasts, unsigned lazy, unsigned loop_options,
        unsigned synthesized, const InverseSpec* inverses, std::size_t inverse_count,
        const std::uint8_t* inverse_data, std::size_t inverse_size,
        Retained* state, const unsigned* ids,
        unsigned early_joins, unsigned refine_joins, const Extension* extension,
        std::int64_t join_after_ns, const std::uint8_t* blocked,
        std::uint64_t* work, const CallSite* sites, unsigned site_count, std::uint64_t repair_budget,
        OutputFit* fit, const std::uint8_t* predictions, Accept accept, CompleteEarly complete_early) {
    // Loop options: bit 0 caches results, bit 1 compiles shared code.
    if (loop_options > 3) return -2;
    if ((accept || complete_early) && !early_joins) return -2;
    if (predictions && (!lazy || extension || blocked || synthesized || work ||
                        repair_budget || join_after_ns >= 0)) return -2;
    if (repair_budget && (!lazy || extension || join_after_ns >= 0 || budget > UINT64_MAX - repair_budget))
        return -2;
    // lazy = 0 eager, 1 common delay, 2 per-kind delay.
    if (lazy > 2 || (lazy == 2 && join_after_ns >= 0)) return -2;
    if (site_count != (sites ? n : 0)) return -2;
    if (sites && (lazy || reserved || early_joins || refine_joins || join_after_ns >= 0 ||
                  synthesized || inverse_count || inverse_size || effect || contrasts || state || ids))
        return -2;
    if (!wire || !n || n > max_examples || !nw || nw > max_actions ||
        !specs || !data || !program || !stats || !costs || reserved > budget ||
        inverse_count > max_actions || inverse_size > max_actions * max_action_tokens ||
        (inverse_count && (!synthesized || !inverses || !inverse_data)) ||
        (inverse_size && !inverse_data) ||
        ((early_joins || refine_joins) && (!lazy || join_after_ns >= 0)) ||
        (extension && (!lazy || early_joins || join_after_ns >= 0 ||
                       extension->forward <= budget - reserved ||
                       bool(extension->reserved) != bool(reserved) ||
                       extension->reserved > UINT64_MAX - extension->forward)) ||
        fit_capacity > max_fits || (fit_capacity && (!fits || contrasts)) ||
        (lazy && (fit_capacity || effect || contrasts))) return -2;
    try {
        const auto start = Clock::now();
        Deadline deadline(start + std::chrono::nanoseconds(timeout_ns));
        const auto join_after = reserved && join_after_ns >= 0
            ? start + std::chrono::nanoseconds(join_after_ns) : Clock::time_point::max();
        for (std::size_t i=0; i<size; ++i) if (data[i] >= words.size()) return -2;
        // Only immutable value IDs and word/value transitions cross the boundary.
        // Search, inverse probes, packed actions, chart and inner call cache are fresh.
        std::optional<Retained> cold;
        if (!state) {
            state = &cold.emplace();
        } else {
            if (state->runs >= 2 || (state->runs && !ids)) return -2;
            if (state->runs++) state->vm.stacks.reset();
        }
        WireReader reader(wire, length, state->vm, deadline);
        Search search(*state, deadline, n, budget, reserved, extension, *stats, {fits, fit_capacity},
                      effect, contrasts, join_after, lazy, loop_options, refine_joins, blocked, work,
                      synthesized, {inverses, inverse_count}, {inverse_data, inverse_size}, accept, complete_early);
        int status = search.solve(reader, nw, specs, Action(data, size), costs, program,
                                  early_joins, ids, sites, lazy == 2, repair_budget, predictions);
        if (fit && (status == -1 || status == -6)) search.fit_output(*fit);
        return status;
    } catch (const DeadlineReached&) { return -3; }
      catch (const UnsupportedExamples&) { return -4; }
      catch (const ArenaFull&) { return -5; }
      catch (const BudgetSpent&) { return -6; }
      catch (const std::exception&) { return -2; }
}

#include "sharing.hpp"
