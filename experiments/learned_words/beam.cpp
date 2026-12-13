// An interned mark-28 VM and a semantic beam over a caller-supplied word list.
// Copied from experiments/traced_expert_train/beam.cpp at 9688538 (branch
// codex/traced-policy-paired), itself adapted from traced_stack_native.cpp at
// 0302e3a. Changes: the word count is a runtime argument and the policy costs
// are gone, so every arm runs the policy-off beam.
// A bounded search approximation. The standard interpreter grades the returned program.
#include <algorithm>
#include <array>
#include <bit>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <span>
#include <stdexcept>
#include <tuple>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace {

using Id = std::uint32_t;
using Clock = std::chrono::steady_clock;

constexpr Id bad = std::numeric_limits<Id>::max();
constexpr unsigned max_examples = 16;
constexpr unsigned max_probes = 4;
constexpr unsigned max_depth_limit = 64;
constexpr unsigned max_beam_width = 16384;
constexpr unsigned max_actions = 1024;
constexpr unsigned max_action_tokens = 1024;
constexpr unsigned max_expanded_tokens = 2048;
constexpr unsigned max_call_depth = 12;
constexpr unsigned word_fuel = 2048;
// Bound the interned VM state independently of beam width and wall time.
constexpr unsigned arena_capacity = 12'000'000;
constexpr unsigned transition_capacity = 350000;
constexpr unsigned max_stack_height = 32;
constexpr unsigned max_list_length = 192;
constexpr unsigned max_list_depth = 12;
constexpr unsigned max_list_size = 1024;
constexpr unsigned max_partials = 16;  // best kept nodes reported on a miss

struct DeadlineReached {};
struct UnsupportedExamples {};
struct ArenaFull {};
struct BudgetSpent {};

class Deadline {
public:
    explicit Deadline(Clock::time_point end) : end_(end) {}

    void check() const {
        if (Clock::now() >= end_) throw DeadlineReached{};
    }

    void tick() {
        if (--until_check_ == 0) {
            check();
            until_check_ = 128;
        }
    }

private:
    Clock::time_point end_;
    unsigned until_check_ = 128;
};

enum Word : std::uint8_t {
    zero, one, nil, yes, no, dup, swap, drop, over, cons, uncons, null,
    add, sub, mul, div, eq, lt, quote, cat, dip, execute, map, filter, fold, ifte,
    open_mark, close_mark,
};
constexpr std::array words{
    "0", "1", "nil", "true", "false", "dup", "swap", "drop", "over",
    "cons", "uncons", "null?", "add", "sub", "mul", "div", "eq?", "lt?",
    "quote", "cat", "dip", "i", "map", "filter", "fold", "ifte", "[", "]",
};
static_assert(words.size() == close_mark + 1);
constexpr unsigned primitive_words = cat + 1;

std::uint64_t key(Id first, Id second) {
    return (std::uint64_t{first} << 32) | second;
}

enum class Kind : std::uint8_t { integer, boolean, list, symbol, mark };

struct Value {
    Kind kind;
    std::int64_t number = 0;
    Id head = bad;
    Id tail = bad;
    unsigned length = 0;
    unsigned depth = 0;
    unsigned size = 1;
};

class Values {
public:
    Values() {
        constexpr unsigned reserve = 32768;
        values_.reserve(reserve);
        ints_.reserve(reserve);
        lists_.reserve(reserve);
        values_.push_back(Value{.kind = Kind::list, .depth = 1});
        values_.push_back(Value{.kind = Kind::boolean});
        values_.push_back(Value{.kind = Kind::boolean, .number = 1});
        values_.push_back(Value{.kind = Kind::mark});
        for (unsigned op = 0; op < words.size(); ++op) {
            values_.push_back(Value{.kind = Kind::symbol, .number = op});
        }
    }

    static constexpr Id empty_list = 0;
    static constexpr Id marker = 3;
    static Id symbol(unsigned op) { return 4 + op; }
    static Id boolean(bool value) { return value ? 2 : 1; }

    const Value& operator[](Id id) const { return values_[id]; }

    Id integer(std::int64_t value) {
        if (const auto found = ints_.find(value); found != ints_.end()) {
            return found->second;
        }
        if (values_.size() >= arena_capacity) throw ArenaFull{};
        const auto id = static_cast<Id>(values_.size());
        ints_.emplace(value, id);
        values_.push_back(Value{.kind = Kind::integer, .number = value});
        return id;
    }

    Id prepend(Id tail, Id head) {
        if (tail == bad || head == bad) {
            return bad;
        }
        const auto pair = key(tail, head);
        if (const auto found = lists_.find(pair); found != lists_.end()) {
            return found->second;
        }
        const auto& rest = values_[tail];
        const auto& item = values_[head];
        const unsigned length = rest.length + 1;
        const unsigned depth = std::max(rest.depth, item.depth + 1);
        const unsigned size = rest.size + item.size;
        if (length > max_list_length || depth > max_list_depth || size > max_list_size) {
            return bad;
        }
        if (values_.size() >= arena_capacity) throw ArenaFull{};
        const auto id = static_cast<Id>(values_.size());
        lists_.emplace(pair, id);
        values_.push_back(Value{.kind = Kind::list, .head = head, .tail = tail,
                                .length = length, .depth = depth, .size = size});
        return id;
    }

    Id concat(Id left, Id right) {
        if (values_[left].length + values_[right].length > max_list_length) {
            return bad;
        }
        std::array<Id, max_list_length> items;
        unsigned length = 0;
        while (left != empty_list) {
            items[length++] = values_[left].head;
            left = values_[left].tail;
        }
        while (length > 0 && right != bad) {
            right = prepend(right, items[--length]);
        }
        return right;
    }

private:
    std::vector<Value> values_;
    std::unordered_map<std::int64_t, Id> ints_;
    std::unordered_map<std::uint64_t, Id> lists_;
};

struct Cell {
    Id value;
    Id rest;
    unsigned height;
    bool marked;
};

class Stacks {
public:
    Stacks() {
        constexpr unsigned reserve = 32768;
        cells_.reserve(reserve);
        interned_.reserve(reserve);
        cells_.push_back(Cell{bad, 0, 0, false});
    }

    const Cell& operator[](Id id) const { return cells_[id]; }

    Id push(Id rest, Id value) {
        if (rest == bad || value == bad || cells_[rest].height == max_stack_height) {
            return bad;
        }
        const auto pair = key(rest, value);
        if (const auto found = interned_.find(pair); found != interned_.end()) {
            return found->second;
        }
        if (cells_.size() >= arena_capacity) throw ArenaFull{};
        const auto id = static_cast<Id>(cells_.size());
        const unsigned height = cells_[rest].height + 1;
        interned_.emplace(pair, id);
        const bool marked = cells_[rest].marked || value == Values::marker;
        cells_.push_back(Cell{value, rest, height, marked});
        return id;
    }

private:
    std::vector<Cell> cells_;
    std::unordered_map<std::uint64_t, Id> interned_;
};

class VM {
public:
    VM() : zero_(values.integer(0)), one_(values.integer(1)) {}

    Id apply(Word word, Id stack) {
        switch (word) {
        case zero: return stacks.push(stack, zero_);
        case one: return stacks.push(stack, one_);
        case nil: return stacks.push(stack, Values::empty_list);
        case yes: return stacks.push(stack, Values::boolean(true));
        case no: return stacks.push(stack, Values::boolean(false));
        default: break;
        }
        if (stack == 0) {
            return bad;
        }

        const Cell top = stacks[stack];
        switch (word) {
        case dup: return stacks.push(stack, top.value);
        case drop: return top.rest;
        case quote: return stacks.push(top.rest, values.prepend(Values::empty_list, top.value));
        case null:
            if (values[top.value].kind != Kind::list) {
                return bad;
            }
            return stacks.push(top.rest, Values::boolean(top.value == Values::empty_list));
        case uncons: {
            const auto& value = values[top.value];
            if (value.kind != Kind::list || top.value == Values::empty_list) {
                return bad;
            }
            return stacks.push(stacks.push(top.rest, value.tail), value.head);
        }
        default: break;
        }
        if (top.rest == 0) {
            return bad;
        }

        const Cell second = stacks[top.rest];
        switch (word) {
        case swap: return stacks.push(stacks.push(second.rest, top.value), second.value);
        case over: return stacks.push(stack, second.value);
        case cons:
            if (values[second.value].kind != Kind::list) {
                return bad;
            }
            return stacks.push(second.rest, values.prepend(second.value, top.value));
        case cat:
            if (values[second.value].kind != Kind::list || values[top.value].kind != Kind::list) {
                return bad;
            }
            return stacks.push(second.rest, values.concat(second.value, top.value));
        case eq: return stacks.push(second.rest, Values::boolean(second.value == top.value));
        default: break;
        }

        const auto& left = values[second.value];
        const auto& right = values[top.value];
        if (left.kind != Kind::integer || right.kind != Kind::integer) {
            return bad;
        }
        const auto a = left.number;
        const auto b = right.number;
        std::int64_t number = 0;
        switch (word) {
        case add:
            if (__builtin_add_overflow(a, b, &number)) return bad;
            break;
        case sub:
            if (__builtin_sub_overflow(a, b, &number)) return bad;
            break;
        case mul:
            if (__builtin_mul_overflow(a, b, &number)) return bad;
            break;
        case div:
            if (!b || (a == std::numeric_limits<std::int64_t>::min() && b == -1)) {
                return bad;
            }
            number = a / b;
            if (a % b && ((a < 0) != (b < 0))) {
                --number;  // Python div rounds toward negative infinity.
            }
            break;
        case lt: return stacks.push(second.rest, Values::boolean(a < b));
        default: return bad;
        }
        return stacks.push(second.rest, values.integer(number));
    }

    Values values;
    Stacks stacks;

private:
    Id zero_;
    Id one_;
};

// An int64 wire stream holds each stack's length, followed by tagged values.
// Tags 0 and 1 carry an integer and Boolean. Tag 2 carries a list length and items.
class Reader {
public:
    Reader(const std::int64_t* wire, std::size_t length, VM& vm, Deadline& deadline)
        : wire_(wire), length_(length), vm_(vm), deadline_(deadline) {}

    Id stack() {
        const unsigned length = count(max_stack_height);
        Id result = 0;
        for (unsigned i = 0; i < length; ++i) {
            result = vm_.stacks.push(result, value(0));
        }
        return checked(result);
    }

    bool finished() const { return length_ == 0; }

private:
    std::int64_t next() {
        if (!length_) throw std::invalid_argument("short wire stream");
        deadline_.tick();
        --length_;
        return *wire_++;
    }

    unsigned count(unsigned limit) {
        const auto value = next();
        if (value < 0) throw std::invalid_argument("negative wire count");
        if (value > limit) throw UnsupportedExamples{};
        return static_cast<unsigned>(value);
    }

    static Id checked(Id value) {
        if (value == bad) {
            throw UnsupportedExamples{};
        }
        return value;
    }

    Id value(unsigned depth) {
        if (depth > max_list_depth) {
            throw UnsupportedExamples{};
        }
        switch (next()) {
        case 0: return checked(vm_.values.integer(next()));
        case 1: return Values::boolean(count(1) != 0);
        case 2: {
            const unsigned length = count(max_list_length);
            std::array<Id, max_list_length> items;
            for (unsigned i = 0; i < length; ++i) {
                items[i] = value(depth + 1);
            }
            Id list = Values::empty_list;
            for (unsigned i = length; i > 0; --i) {
                list = checked(vm_.values.prepend(list, items[i - 1]));
            }
            return list;
        }
        case 3: return Values::symbol(count(words.size() - 1));
        case 4: return Values::marker;
        default: throw std::invalid_argument("unknown wire tag");
        }
    }

    const std::int64_t* wire_;
    std::size_t length_;
    VM& vm_;
    Deadline& deadline_;
};

using Action = std::span<const std::uint8_t>;

struct PackedStep {
    Word op;
    Id captured;
    unsigned cost;
};
using PackedAction = std::vector<PackedStep>;

class AuthorVM {
public:
    AuthorVM(VM& vm, Deadline& deadline) : vm_(vm), deadline_(deadline) {}

    Id run(const PackedAction& action, Id stack) {
        unsigned fuel = word_fuel;
        for (const auto& op : action) {
            if (op.captured == bad) {
                stack = step(op.op, stack, fuel, 0);
            } else if (op.cost <= fuel) {
                deadline_.tick();
                fuel -= op.cost;
                stack = vm_.stacks.push(stack, op.captured);
            } else {
                fuel = 0;
                stack = bad;
            }
            if (stack == bad) break;
        }
        return stack;
    }

    PackedAction prepare(Action action) {
        PackedAction packed;
        packed.reserve(action.size());
        for (std::size_t index = 0; index < action.size();) {
            deadline_.tick();
            const auto op = static_cast<Word>(action[index]);
            if (op == open_mark) {
                auto end = index;
                const Id captured = capture(action, end, 1);
                if (captured != bad) {
                    packed.push_back(PackedStep{op, captured, static_cast<unsigned>(end - index)});
                    index = end;
                    continue;
                }
            }
            packed.push_back(PackedStep{op, bad, 1});
            ++index;
        }
        return packed;
    }

private:
    Id capture(Action action, std::size_t& index, unsigned depth) {
        if (depth > max_list_depth) return bad;
        ++index;  // Opening marker.
        std::array<Id, max_list_length> items;
        unsigned count = 0;
        while (index < action.size()) {
            deadline_.tick();
            const auto op = static_cast<Word>(action[index]);
            if (op == close_mark) {
                ++index;
                Id list = Values::empty_list;
                while (count && list != bad) list = vm_.values.prepend(list, items[--count]);
                return list;
            }
            if (count == max_list_length) return bad;
            Id value = bad;
            if (op == open_mark) {
                value = capture(action, index, depth + 1);
            } else {
                ++index;
                switch (op) {
                case zero: value = vm_.values.integer(0); break;
                case one: value = vm_.values.integer(1); break;
                case nil: value = Values::empty_list; break;
                case yes: value = Values::boolean(true); break;
                case no: value = Values::boolean(false); break;
                default: value = Values::symbol(op); break;
                }
            }
            if (value == bad) return bad;
            items[count++] = value;
        }
        return bad;
    }

    bool is_list(Id value) const {
        return vm_.values[value].kind == Kind::list;
    }

    Id step(Word op, Id stack, unsigned& fuel, unsigned depth) {
        if (!fuel) return bad;
        --fuel;
        deadline_.tick();
        if (op == open_mark) return vm_.stacks.push(stack, Values::marker);
        if (op == close_mark) return close(stack);
        if (op > no && vm_.stacks[stack].marked) {
            return vm_.stacks.push(stack, Values::symbol(op));
        }
        if (op < primitive_words) return vm_.apply(op, stack);
        return control(op, stack, fuel, depth + 1);
    }

    Id close(Id stack) {
        if (!vm_.stacks[stack].marked) return bad;
        Id quote_list = Values::empty_list;
        while (vm_.stacks[stack].value != Values::marker) {
            const Cell item = vm_.stacks[stack];
            quote_list = vm_.values.prepend(quote_list, item.value);
            if (quote_list == bad) return bad;
            stack = item.rest;
        }
        return vm_.stacks.push(vm_.stacks[stack].rest, quote_list);
    }

    Id body(Id quotation, Id stack, unsigned& fuel, unsigned depth) {
        if (stack == bad || depth > max_call_depth) return bad;
        while (quotation != Values::empty_list) {
            const Value cell = vm_.values[quotation];
            const Value item = vm_.values[cell.head];
            if (item.kind == Kind::symbol) {
                stack = step(static_cast<Word>(item.number), stack, fuel, depth);
            } else {
                if (!fuel) return bad;
                --fuel;
                deadline_.tick();
                stack = vm_.stacks.push(stack, cell.head);
            }
            if (stack == bad) return bad;
            quotation = cell.tail;
        }
        return stack;
    }

    Id control(Word op, Id stack, unsigned& fuel, unsigned depth) {
        if (stack == 0 || !is_list(vm_.stacks[stack].value)) return bad;
        const Cell top = vm_.stacks[stack];
        if (op == execute) return body(top.value, top.rest, fuel, depth);
        if (top.rest == 0) return bad;
        const Cell second = vm_.stacks[top.rest];
        if (op == dip) {
            return vm_.stacks.push(body(top.value, second.rest, fuel, depth), second.value);
        }
        if (op == ifte) {
            if (second.rest == 0 || !is_list(second.value)) return bad;
            const Cell third = vm_.stacks[second.rest];
            if (!is_list(third.value)) return bad;
            const Id tested = body(third.value, third.rest, fuel, depth);
            if (tested == bad || tested == 0) return bad;
            const Value result = vm_.values[vm_.stacks[tested].value];
            if (result.kind != Kind::boolean) return bad;
            return body(result.number ? second.value : top.value, third.rest, fuel, depth);
        }

        if (op == fold) {
            if (second.rest == 0) return bad;
            const Cell source = vm_.stacks[second.rest];
            if (!is_list(source.value)) return bad;
            Id accumulator = second.value;
            Id cursor = source.value;
            while (cursor != Values::empty_list) {
                deadline_.tick();
                const Value item = vm_.values[cursor];
                const Id args = vm_.stacks.push(vm_.stacks.push(0, accumulator), item.head);
                const Id result = body(top.value, args, fuel, depth);
                if (result == bad || vm_.stacks[result].height != 1) return bad;
                accumulator = vm_.stacks[result].value;
                cursor = item.tail;
            }
            return vm_.stacks.push(source.rest, accumulator);
        }

        if ((op != map && op != filter) || !is_list(second.value)) return bad;
        std::array<Id, max_list_length> items;
        unsigned size = 1;
        unsigned count = 0;
        Id cursor = second.value;
        while (cursor != Values::empty_list) {
            deadline_.tick();
            const Value cell = vm_.values[cursor];
            const Id result = body(top.value, vm_.stacks.push(0, cell.head), fuel, depth);
            if (result == bad || vm_.stacks[result].height != 1) return bad;
            const Id value = vm_.stacks[result].value;
            if (op == filter && vm_.values[value].kind != Kind::boolean) return bad;
            if (op == map || vm_.values[value].number) {
                const Id retained = op == map ? value : cell.head;
                size += vm_.values[retained].size;
                if (size > max_list_size) return bad;
                items[count++] = retained;
            }
            cursor = cell.tail;
        }
        Id list = Values::empty_list;
        while (count && list != bad) {
            list = vm_.values.prepend(list, items[--count]);
        }
        return vm_.stacks.push(second.rest, list);
    }

    VM& vm_;
    Deadline& deadline_;
};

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

// Each missing or extra item costs as much as two values of different kinds.
constexpr unsigned item_penalty = 32;

// A goal of several items: value_distance position by position from the top,
// plus item_penalty for each item one stack has and the other lacks.
unsigned stack_distance(const VM& vm, const Probes& state, const Probes& goal, unsigned n_probes) {
    unsigned total = 0;
    for (unsigned row = 0; row < n_probes; ++row) {
        Id actual = state[row];
        Id target = goal[row];
        while (actual && target) {
            total += value_distance(vm, vm.stacks[actual].value, vm.stacks[target].value);
            actual = vm.stacks[actual].rest;
            target = vm.stacks[target].rest;
        }
        total += item_penalty * (vm.stacks[actual].height + vm.stacks[target].height);
    }
    return total;
}

unsigned semantic_distance(const VM& vm, const Probes& state, const Probes& goal, unsigned n_probes) {
    // A one-item goal on every probe keeps the original scoring below, unchanged.
    for (unsigned row = 0; row < n_probes; ++row) {
        if (vm.stacks[goal[row]].height != 1) return stack_distance(vm, state, goal, n_probes);
    }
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
            // Only now are this layer's nodes stored: remember the best kept so
            // far, by the beam's own ranking (candidates are sorted best first).
            const auto keep = std::min<std::size_t>(candidates.size(), max_partials);
            for (std::size_t i = 0; i < keep; ++i) {
                const auto& c = candidates[i];
                best_.push_back({std::tuple(c.semantic, c.node.tokens, c.node.sample),
                                 static_cast<Id>(end + i)});
            }
            std::sort(best_.begin(), best_.end());
            if (best_.size() > max_partials) best_.resize(max_partials);
        }
        deadline_.check();
        return -1;
    }

    // The best kept nodes, best first, each as its actions from the root;
    // writes one path per max_depth slots and returns how many.
    int partials(std::uint16_t* paths, int* lengths, unsigned max_depth) const {
        for (std::size_t k = 0; k < best_.size(); ++k) {
            std::array<std::uint16_t, max_depth_limit> path;
            unsigned length = 0;
            for (Id index = best_[k].index; index; index = nodes_[index].parent) {
                path[length++] = static_cast<std::uint16_t>(nodes_[index].previous);
            }
            std::reverse_copy(path.begin(), path.begin() + length, paths + k * max_depth);
            lengths[k] = static_cast<int>(length);
        }
        return static_cast<int>(best_.size());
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
    struct Kept {
        std::tuple<double, unsigned, std::uint64_t> rank;
        Id index;  // into nodes_, stored before it is listed here
        bool operator<(const Kept& other) const { return rank < other.rank; }
    };
    std::vector<Kept> best_;  // at most max_partials, best first
};

}  // namespace

// For tests: the beam's score of each state stack against its goal stack, on
// a wire of (state, goal) pairs read like the search's examples.
extern "C" long traced_beam_score(const std::int64_t* wire, std::size_t wire_len, unsigned n) {
    try {
        if (!wire || !n || n > max_probes) return -1;
        Deadline deadline(Clock::now() + std::chrono::seconds(10));
        VM vm;
        Reader reader(wire, wire_len, vm, deadline);
        Probes state{}, goal{};
        for (unsigned i = 0; i < n; ++i) {
            state[i] = reader.stack();
            goal[i] = reader.stack();
        }
        return reader.finished() ? static_cast<long>(semantic_distance(vm, state, goal, n)) : -1;
    } catch (...) {
        return -1;
    }
}

// The input limits the search reads examples under: stack height, list length,
// list nesting depth and list size (items counted through every level).
extern "C" void traced_beam_limits(unsigned* out) {
    out[0] = max_stack_height;
    out[1] = max_list_length;
    out[2] = max_list_depth;
    out[3] = max_list_size;
}

// 1 if every stack on the wire (each a length, then tagged values) is within
// the limits the search reads its examples under, else 0; -1 on a bad wire.
extern "C" int traced_beam_readable(const std::int64_t* wire, std::size_t wire_len, unsigned n) {
    try {
        Deadline deadline(Clock::now() + std::chrono::seconds(10));
        VM vm;
        Reader reader(wire, wire_len, vm, deadline);
        for (unsigned i = 0; i < n; ++i) reader.stack();
        return reader.finished() ? 1 : -1;
    } catch (const UnsupportedExamples&) {
        return 0;
    } catch (...) {
        return -1;
    }
}

extern "C" const char* traced_beam_opcode(unsigned index) {
    return index < words.size() ? words[index] : nullptr;
}

// The caller provides n_actions + 1 offsets into the opcode data.
// Returns the winning word count, -1 on exhaustion, -2 on invalid arguments
// or a runtime error, -3 on timeout, -4 on unsupported input, -5 on arena limit,
// -6 when max_attempts is spent. Unless the program is found, partials receives
// up to max_partials of the best nodes the beam kept (its own ranking, over all
// depths), best first, one per max_depth slots, with their word counts in
// partial_lengths and their number in n_partials (0 when no node was kept).
extern "C" int traced_beam(
    const std::int64_t* wire, std::size_t wire_len, unsigned n_examples, unsigned n_probes,
    unsigned n_actions, const std::uint32_t* offsets, const std::uint8_t* data,
    std::size_t data_size, unsigned max_depth, unsigned beam_width, unsigned timeout_ms,
    std::uint64_t seed, std::uint64_t max_attempts, std::uint16_t* program, std::uint64_t* stats,
    std::uint16_t* partials, int* partial_lengths, int* n_partials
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
            const auto report = [&] {
                if (partials && partial_lengths && n_partials) {
                    *n_partials = search.partials(partials, partial_lengths, max_depth);
                }
            };
            try {
                status = search.run(max_depth, beam_width, seed, max_attempts, program);
            } catch (...) {
                report();
                throw;
            }
            report();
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
