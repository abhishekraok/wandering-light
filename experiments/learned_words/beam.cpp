// An interned mark-28 VM and a semantic beam over a caller-supplied word list.
// Copied from experiments/traced_expert_train/beam.cpp at 9688538 (branch
// codex/traced-policy-paired), itself adapted from traced_stack_native.cpp at
// 0302e3a. Changes: the word count is a runtime argument and the policy costs
// are gone, so every arm runs the policy-off beam.
// A bounded search approximation. The standard interpreter grades the returned program.
#include "vm.hpp"

namespace {

using Probes = std::array<Id, max_probes>;
using Examples = std::array<Id, max_examples>;

unsigned distance(const VM& vm, const Probes& state, const Probes& goal, unsigned n_probes) {
    unsigned total = 0;
    for (unsigned example = 0; example < n_probes; ++example) {
        if (state[example] == goal[example]) continue;
        const Cell observed = vm.stacks[state[example]];
        const Cell expected = vm.stacks[goal[example]];
        const auto diff = observed.height > expected.height ?
            observed.height - expected.height : expected.height - observed.height;
        total += 4 + 3 * diff + (observed.marked ? 3 : 0);
        if (observed.height && expected.height) {
            const auto& left = vm.values[observed.value];
            const auto& right = vm.values[expected.value];
            total += left.kind != right.kind ? 3 : 0;
            if (left.kind == Kind::list && right.kind == Kind::list) {
                const auto width = left.length > right.length ?
                    left.length - right.length : right.length - left.length;
                total += std::min<unsigned>(3, width);
            }
        }
    }
    return total;
}

struct ListSample {
    std::array<Id, 4> first{};
    std::array<Id, 3> last{};
    unsigned first_count = 0;
    unsigned last_count = 0;
};

ListSample list_sample(const VM& vm, Id id) {
    ListSample sample;
    const unsigned width = vm.values[id].length;
    unsigned index = 0;
    while (id != Values::empty_list) {
        const Value item = vm.values[id];
        if (index < sample.first.size()) sample.first[sample.first_count++] = item.head;
        if (width <= 24 && index + sample.last.size() >= width) {
            sample.last[sample.last_count++] = item.head;
        }
        ++index;
        id = item.tail;
        if (width > 24 && index == sample.first.size()) break;
    }
    return sample;
}

unsigned list_distance(const VM& vm, Id left, Id right) {
    const auto a = list_sample(vm, left);
    const auto b = list_sample(vm, right);
    const auto width_a = vm.values[left].length;
    const auto width_b = vm.values[right].length;
    const unsigned diff = width_a > width_b ? width_a - width_b : width_b - width_a;
    const unsigned first = std::min(a.first_count, b.first_count);
    const unsigned last = std::min(a.last_count, b.last_count);
    unsigned prefix = 0;
    while (prefix < first && a.first[prefix] == b.first[prefix]) ++prefix;
    unsigned suffix = 0;
    while (suffix < last && a.last[a.last_count - suffix - 1] ==
                            b.last[b.last_count - suffix - 1]) ++suffix;
    unsigned missing = 0;
    for (unsigned i = 0; i < b.first_count; ++i) {
        bool found = false;
        for (unsigned j = 0; j < a.first_count; ++j) found |= b.first[i] == a.first[j];
        for (unsigned j = 0; j < a.last_count; ++j) found |= b.first[i] == a.last[j];
        missing += !found;
    }
    return 2 + std::min(20U, 2 * diff) + 2 * (first - prefix) + (last - suffix) + missing;
}

unsigned value_distance(const VM& vm, Id left, Id right) {
    if (left == right) return 0;
    const auto& a = vm.values[left];
    const auto& b = vm.values[right];
    if (a.kind != b.kind) return 32;
    if (a.kind == Kind::list) return list_distance(vm, left, right);
    if (a.kind != Kind::integer) return 11;
    const auto x = static_cast<std::uint64_t>(a.number);
    const auto y = static_cast<std::uint64_t>(b.number);
    // The mathematical unsigned difference fits even across INT64_MIN and MAX.
    const auto delta = a.number > b.number ? x - y : y - x;
    return 2 + std::min<unsigned>(24, std::bit_width(delta)) +
           4 * ((a.number < 0) != (b.number < 0));
}

unsigned semantic_distance(const VM& vm, const Probes& state, const Probes& goal, unsigned n_probes) {
    unsigned width = 4;
    unsigned height_cost = 0;
    Probes cursor = state;
    std::array<Id, max_probes> answers{};
    for (unsigned row = 0; row < n_probes; ++row) {
        const auto& actual = vm.stacks[state[row]];
        const auto& target = vm.stacks[goal[row]];
        if (target.height != 1 || actual.height == 0 || actual.marked) {
            return 16 + 2 * distance(vm, state, goal, n_probes);
        }
        width = std::min(width, actual.height);
        height_cost += 2 * (actual.height - 1);
        answers[row] = target.value;
    }
    unsigned best = std::numeric_limits<unsigned>::max();
    for (unsigned slot = 0; slot < width; ++slot) {
        unsigned score = height_cost + 3 * slot * n_probes;
        std::array<std::int64_t, max_probes> predicted{}, expected{};
        bool integers = true;
        for (unsigned row = 0; row < n_probes; ++row) {
            const Cell cell = vm.stacks[cursor[row]];
            const auto& actual = vm.values[cell.value];
            const auto& target = vm.values[answers[row]];
            score += value_distance(vm, cell.value, answers[row]);
            integers &= actual.kind == Kind::integer && target.kind == Kind::integer;
            predicted[row] = actual.number;
            expected[row] = target.number;
            cursor[row] = cell.rest;
        }
        if (integers) {
            for (unsigned i = 0; i < n_probes; ++i) {
                for (unsigned j = i + 1; j < n_probes; ++j) {
                    const int lhs = (predicted[i] > predicted[j]) - (predicted[i] < predicted[j]);
                    const int rhs = (expected[i] > expected[j]) - (expected[i] < expected[j]);
                    score += lhs == rhs ? 0 : 2;
                    score += (lhs == 0) != (rhs == 0);
                }
            }
        }
        best = std::min(best, score);
    }
    return best;
}

std::uint64_t mix(std::uint64_t value) {
    value = (value ^ (value >> 30)) * 0xbf58476d1ce4e5b9ULL;
    value = (value ^ (value >> 27)) * 0x94d049bb133111ebULL;
    return value ^ (value >> 31);
}

struct StateHash {
    std::size_t operator()(const Probes& state) const noexcept {
        std::uint64_t hash = 0xcbf29ce484222325ULL;
        for (const Id id : state) hash = (hash ^ id) * 0x100000001b3ULL;
        return static_cast<std::size_t>(mix(hash));
    }
};

struct Node {
    Probes state;
    unsigned previous;
    Id parent;
    unsigned tokens;
    std::uint64_t sample;
};

struct Candidate {
    Node node;
    double semantic;
};

struct Stats {
    std::uint64_t attempts = 0;
    unsigned depth = 0;
};

class Search {
public:
    Search(VM& vm, Deadline& deadline, const Examples& inputs, const Examples& goals,
           unsigned n_examples, unsigned n_probes, Stats& stats)
        : vm_(vm), deadline_(deadline), runner_(vm, deadline), inputs_(inputs), goals_(goals),
          n_examples_(n_examples), n_probes_(n_probes), stats_(stats) {
        std::copy_n(goals.begin(), n_probes, target_.begin());
    }

    void prepare(unsigned n_actions, const std::uint32_t* offsets, const std::uint8_t* data,
                 std::size_t data_size) {
        if (!n_actions || n_actions > max_actions || offsets[0] ||
            offsets[n_actions] != data_size || data_size > n_actions * max_action_tokens) {
            throw std::invalid_argument("invalid authoring vocabulary");
        }
        n_actions_ = n_actions;
        actions_.resize(n_actions);
        lengths_.resize(n_actions);
        for (unsigned i = 0; i < n_actions; ++i) {
            const auto begin = offsets[i];
            const auto end = offsets[i + 1];
            if (end <= begin || end > data_size || end - begin > max_action_tokens) {
                throw std::invalid_argument("invalid authoring word length");
            }
            const Action action(data + begin, end - begin);
            for (const auto op : action) {
                if (op >= words.size()) throw std::invalid_argument("unknown opcode");
            }
            actions_[i] = runner_.prepare(action);
            lengths_[i] = end - begin;
        }
    }

    int run(unsigned max_depth, unsigned width, std::uint64_t seed, std::uint64_t max_attempts,
            std::uint16_t* program) {
        deadline_.check();
        if (inputs_ == goals_) return 0;
        Probes initial{};
        std::copy_n(inputs_.begin(), n_probes_, initial.begin());

        const unsigned retained_limit = 1 + width * max_depth;
        nodes_.reserve(retained_limit);
        nodes_.push_back(Node{initial, n_actions_, bad, 0, mix(seed)});
        transitions_.reserve(32768);
        std::unordered_set<Probes, StateHash> retained;
        retained.reserve(retained_limit);
        retained.insert(initial);
        std::unordered_map<Probes, std::size_t, StateHash> layer;
        std::vector<Candidate> candidates;

        Id first = 0;
        for (unsigned depth = 1; depth <= max_depth && first < nodes_.size(); ++depth) {
            deadline_.check();
            stats_.depth = depth;
            const auto end = static_cast<Id>(nodes_.size());
            candidates.clear();
            layer.clear();
            if (depth < max_depth) {
                const auto capacity = std::size_t{end - first} * n_actions_;
                candidates.reserve(capacity);
                layer.reserve(capacity);
            }
            for (Id index = first; index < end; ++index) {
                const Node& source = nodes_[index];
                for (unsigned action = 0; action < n_actions_; ++action) {
                    deadline_.tick();
                    // A work budget in attempts makes the search independent of load.
                    if (stats_.attempts >= max_attempts) throw BudgetSpent{};
                    ++stats_.attempts;
                    const auto tokens = source.tokens + lengths_[action];
                    if (tokens > max_expanded_tokens) continue;

                    Probes state{};
                    if (!advance(source.state, action, state)) continue;
                    const Node node{state, action, index, tokens,
                                    mix(source.sample + action + 0x9e3779b97f4a7c15ULL)};
                    if (state == target_ && verify(node, depth, program)) {
                        return static_cast<int>(depth);
                    }
                    if (depth == max_depth || retained.contains(state)) continue;

                    // Reserve at most one slot per tuple of stacks.
                    const auto [slot, inserted] = layer.try_emplace(state, candidates.size());
                    if (inserted) {
                        const double semantic = semantic_distance(vm_, state, target_, n_probes_)
                            / static_cast<double>(n_probes_);
                        candidates.push_back(Candidate{node, semantic});
                    } else {
                        auto& old = candidates[slot->second];
                        if (std::tie(node.tokens, node.sample) <
                            std::tie(old.node.tokens, old.node.sample)) {
                            old.node = node;
                        }
                    }
                }
            }

            select(candidates, width);
            first = end;
            for (const auto& candidate : candidates) {
                deadline_.tick();
                retained.insert(candidate.node.state);
                nodes_.push_back(candidate.node);
            }
        }
        deadline_.check();
        return -1;
    }

private:
    Id transition(unsigned action, Id stack) {
        const auto identity = key(stack, action);
        if (const auto found = transitions_.find(identity); found != transitions_.end()) {
            return found->second;
        }
        const Id next = runner_.run(actions_[action], stack);
        if (transitions_.size() < transition_capacity) transitions_.emplace(identity, next);
        return next;
    }

    bool advance(const Probes& from, unsigned action, Probes& to) {
        for (unsigned i = 0; i < n_probes_; ++i) {
            const Id next = transition(action, from[i]);
            if (next == bad) return false;
            to[i] = next;
        }
        return true;
    }

    bool verify(const Node& node, unsigned depth, std::uint16_t* program) {
        deadline_.check();
        std::array<std::uint16_t, max_depth_limit> path;
        const Node* cursor = &node;
        for (unsigned i = depth; i > 0; --i) {
            path[i - 1] = static_cast<std::uint16_t>(cursor->previous);
            cursor = &nodes_[cursor->parent];
        }
        for (unsigned i = n_probes_; i < n_examples_; ++i) {
            Id stack = inputs_[i];
            for (unsigned j = 0; j < depth; ++j) {
                deadline_.tick();
                stack = transition(path[j], stack);
                if (stack == bad) return false;
            }
            if (stack != goals_[i]) return false;
        }
        deadline_.check();
        std::copy_n(path.begin(), depth, program);
        return true;
    }

    void select(std::vector<Candidate>& candidates, unsigned width) {
        const auto by_priority = [this](const Candidate& a, const Candidate& b) {
            deadline_.tick();
            return std::tie(a.semantic, a.node.tokens, a.node.sample) <
                   std::tie(b.semantic, b.node.tokens, b.node.sample);
        };
        if (candidates.size() > width) {
            // A seeded path hash picks the diverse eighth.
            const unsigned diverse = width / 8;
            const auto split = candidates.begin() + (width - diverse);
            std::nth_element(candidates.begin(), split, candidates.end(), by_priority);
            if (diverse) {
                const auto by_sample = [this](const Candidate& a, const Candidate& b) {
                    deadline_.tick();
                    return a.node.sample < b.node.sample;
                };
                std::nth_element(split, candidates.begin() + width, candidates.end(), by_sample);
            }
            candidates.resize(width);
        }
        std::sort(candidates.begin(), candidates.end(), by_priority);
    }

    VM& vm_;
    Deadline& deadline_;
    AuthorVM runner_;
    const Examples& inputs_;
    const Examples& goals_;
    unsigned n_examples_;
    unsigned n_probes_;
    Stats& stats_;
    Probes target_{};
    unsigned n_actions_ = 0;
    std::vector<PackedAction> actions_;
    std::vector<unsigned> lengths_;
    std::unordered_map<std::uint64_t, Id> transitions_;
    std::vector<Node> nodes_;
};

}  // namespace

extern "C" const char* traced_beam_opcode(unsigned index) {
    return index < words.size() ? words[index] : nullptr;
}

// The caller provides n_actions + 1 offsets into the opcode data.
// Returns the winning word count, -1 on exhaustion, -2 on invalid arguments
// or a runtime error, -3 on timeout, -4 on unsupported input, -5 on arena limit,
// -6 when max_attempts is spent.
extern "C" int traced_beam(
    const std::int64_t* wire, std::size_t wire_len, unsigned n_examples, unsigned n_probes,
    unsigned n_actions, const std::uint32_t* offsets, const std::uint8_t* data,
    std::size_t data_size, unsigned max_depth, unsigned beam_width, unsigned timeout_ms,
    std::uint64_t seed, std::uint64_t max_attempts, std::uint16_t* program, std::uint64_t* stats
) {
    const auto start = Clock::now();
    Deadline deadline(start + std::chrono::milliseconds(timeout_ms));
    Stats counts;
    int status = -2;
    try {
        if (wire && offsets && data && program && n_examples && n_examples <= max_examples &&
            n_probes && n_probes <= n_examples && n_probes <= max_probes &&
            max_depth <= max_depth_limit && beam_width && beam_width <= max_beam_width && timeout_ms) {
            VM vm;
            Reader reader(wire, wire_len, vm, deadline);
            Examples inputs{}, goals{};
            for (unsigned i = 0; i < n_examples; ++i) {
                inputs[i] = reader.stack();
                goals[i] = reader.stack();
            }
            if (!reader.finished()) throw std::invalid_argument("extra data after examples");
            Search search(vm, deadline, inputs, goals, n_examples, n_probes, counts);
            search.prepare(n_actions, offsets, data, data_size);
            status = search.run(max_depth, beam_width, seed, max_attempts, program);
        }
    } catch (const DeadlineReached&) {
        status = -3;
    } catch (const BudgetSpent&) {
        status = -6;
    } catch (const ArenaFull&) {
        status = -5;
    } catch (const UnsupportedExamples&) {
        status = -4;
    } catch (const std::exception&) {
        status = -2;
    }
    if (stats) {
        stats[0] = counts.attempts;
        stats[1] = counts.depth;
    }
    return status;
}
