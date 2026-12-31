#pragma once
// Shared bounded mark-28 VM. See beam.cpp for provenance.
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
#include <type_traits>
#include <unordered_map>
#include <unordered_set>
#include <utility>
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

template<class Integers = std::unordered_map<std::int64_t, Id>,
         class Lists = std::unordered_map<std::uint64_t, Id>, unsigned reserve = 32768>
class ValueArena {
public:
    ValueArena() {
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
    std::size_t size() const { return values_.size(); }
    std::size_t storage_bytes() const {
        return values_.capacity() * sizeof(Value) + ints_.storage_bytes() + lists_.storage_bytes();
    }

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
    Integers ints_;
    Lists lists_;
};

using Values = ValueArena<>;

struct Cell {
    Id value;
    Id rest;
    unsigned height;
    bool marked;
};

template<bool Scratch>
class Stacks {
public:
    Stacks() {
        if constexpr (Scratch) {
            cells_.reserve(256);
        } else {
            constexpr unsigned reserve = 32768;
            cells_.reserve(reserve);
            interned_.reserve(reserve);
        }
        cells_.push_back(Cell{bad, 0, 0, false});
    }

    const Cell& operator[](Id id) const { return cells_[id]; }

    // A scratch stack ID is valid only until the next reset.
    void reset() requires Scratch { cells_.resize(1); }

    Id push(Id rest, Id value) {
        if (rest == bad || value == bad || cells_[rest].height == max_stack_height) {
            return bad;
        }
        std::uint64_t pair = 0;
        if constexpr (!Scratch) {
            pair = key(rest, value);
            if (const auto found = interned_.find(pair); found != interned_.end()) {
                return found->second;
            }
        }
        if (cells_.size() >= arena_capacity) throw ArenaFull{};
        const auto id = static_cast<Id>(cells_.size());
        const unsigned height = cells_[rest].height + 1;
        if constexpr (!Scratch) interned_.emplace(pair, id);
        const bool marked = cells_[rest].marked || value == Values::marker;
        cells_.push_back(Cell{value, rest, height, marked});
        return id;
    }

private:
    std::vector<Cell> cells_;
    std::unordered_map<std::uint64_t, Id> interned_;
};

template<bool Scratch, class Arena = Values>
class StackVM {
public:
    StackVM() : zero_(values.integer(0)), one_(values.integer(1)) {}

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
        default: return stacks.push(second.rest, binary(word, second.value, top.value));
        }
    }

    Id binary(Word word, Id x, Id y) {
        switch (word) {
        case cons:
            if (values[x].kind != Kind::list) {
                return bad;
            }
            return values.prepend(x, y);
        case cat:
            if (values[x].kind != Kind::list || values[y].kind != Kind::list) {
                return bad;
            }
            return values.concat(x, y);
        case eq: return Values::boolean(x == y);
        default: break;
        }

        const auto& left = values[x];
        const auto& right = values[y];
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
        case lt: return Values::boolean(a < b);
        default: return bad;
        }
        return values.integer(number);
    }

    Arena values;
    Stacks<Scratch> stacks;

private:
    Id zero_;
    Id one_;
};

using VM = StackVM<false>;

// An int64 wire stream holds each stack's length, followed by tagged values.
// Tags 0 and 1 carry an integer and Boolean. Tag 2 carries a list length and items.
template<class Machine>
class WireReader {
public:
    WireReader(const std::int64_t* wire, std::size_t length, Machine& vm, Deadline& deadline)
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
    Machine& vm_;
    Deadline& deadline_;
};

using Reader = WireReader<VM>;
using Action = std::span<const std::uint8_t>;

struct PackedStep {
    Word op;
    Id captured;
    unsigned cost;
};
using PackedAction = std::vector<PackedStep>;

struct Interpreted {};

template<class Machine, class Loops = Interpreted>
class WordVM {
    struct Call {
        Id quotation = bad, left = bad, right = bad, value = bad;
        std::uint16_t fuel = 0;
        std::uint8_t frame = 0;
    };
    static_assert(word_fuel <= std::numeric_limits<std::uint16_t>::max());
    static_assert(max_call_depth < 128);
    static constexpr unsigned slots = 4096;

public:
    WordVM(Machine& vm, Deadline& deadline, bool cache_calls = false, Loops loops = {})
        : vm_(vm), deadline_(deadline), memo_(cache_calls ? slots : 0), loops_(std::move(loops)) {}

    Id run(const PackedAction& action, Id stack, unsigned* spent = nullptr) {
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
        if (spent) *spent += word_fuel - fuel;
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
        if constexpr (!std::is_same_v<Loops, Interpreted>) loops_.prepared(vm_.values.size());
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

    Id run_isolated(Id quotation, Id left, Id right, unsigned& fuel, unsigned depth) {
        if constexpr (!std::is_same_v<Loops, Interpreted>) {
            const auto nested = [this](Word op, Id stack, unsigned& remaining, unsigned level) {
                return control(op, stack, remaining, level);
            };
            auto output = loops_.run(vm_, deadline_, quotation, left, right, fuel, depth, nested);
            if (output) return *output;  // An executed failure (bad) also counts.
        }
        Id stack = vm_.stacks.push(0, left);
        if (right != bad) stack = vm_.stacks.push(stack, right);
        const Id result = body(quotation, stack, fuel, depth);
        return result != bad && vm_.stacks[result].height == 1
            ? vm_.stacks[result].value : bad;
    }

    Id isolated(Id quotation, Id left, Id right, unsigned& fuel, unsigned depth) {
        if (memo_.empty()) return run_isolated(quotation, left, right, fuel, depth);
        // Depth and arity affect legality. A missing right argument is not nil.
        const auto frame = static_cast<std::uint8_t>(2 * depth + (right != bad));
        // Value IDs are interned for the request. A quotation includes its
        // captured values. Never reuse a scratch stack ID across outer calls.
        auto hash = (std::uint64_t{quotation} * 0x9e3779b97f4a7c15ULL) ^
                    (std::uint64_t{left} * 0xbf58476d1ce4e5b9ULL) ^
                    (std::uint64_t{right} * 0x94d049bb133111ebULL) ^ frame;
        hash ^= hash >> 32;
        auto& entry = memo_[hash & (memo_.size() - 1)];
        if (entry.quotation == quotation && entry.left == left &&
            entry.right == right && entry.frame == frame && entry.fuel <= fuel) {
            deadline_.tick();
            fuel -= entry.fuel;
            return entry.value;
        }
        // Replay on insufficient fuel so failure consumes exactly what the
        // original body would spend before it stops.
        const unsigned before = fuel;
        const Id value = run_isolated(quotation, left, right, fuel, depth);
        if (value != bad) {
            entry = {quotation, left, right, value, static_cast<std::uint16_t>(before - fuel), frame};
        }
        return value;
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
                const Id result = isolated(top.value, accumulator, item.head, fuel, depth);
                if (result == bad) return bad;
                accumulator = result;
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
            const Id value = isolated(top.value, cell.head, bad, fuel, depth);
            if (value == bad) return bad;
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

    Machine& vm_;
    Deadline& deadline_;
    std::vector<Call> memo_;
    [[no_unique_address]] Loops loops_;
};

using AuthorVM = WordVM<VM>;

}  // namespace
