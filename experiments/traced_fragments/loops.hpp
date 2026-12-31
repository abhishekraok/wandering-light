#pragma once
// Compile a quotation on its first uncached call. Register numbers replace
// stack shuffles. A leading value captured by a newly constructed quotation
// is an argument, so all captures of the same tail can share the code.
#include "../learned_words/vm.hpp"

#include <memory>
#include <optional>

namespace {

class LoopCompiler {
    static constexpr unsigned cache_bits = 9;
    static constexpr unsigned program_limit = 128;
    static constexpr unsigned register_limit = 128;
    // A register holds an interned value ID, never an ID of a scratch stack.
    using Reg = std::uint8_t;
    using Stack = std::vector<Reg>;
    enum : std::uint8_t { jump_false = close_mark + 1, jump, select, charge, finish };

    struct Instruction {
        std::uint8_t op;
        Reg out, x, y, z;
        std::uint8_t level;
        std::uint16_t cost, target;
    };

    struct Unsupported {};
    struct Program {
        std::vector<Instruction> code;
        std::array<Id, register_limit> initial;
        unsigned used = 0, depth = 0, pending = 0;

        Reg slot(Id literal = bad) {
            if (used == initial.size()) throw Unsupported{};
            initial[used] = literal;
            return used++;
        }

        // Bill rearrangements and literal pushes at the next instruction.
        // A branch pays only for the path it takes.
        unsigned emit(std::uint8_t op, Reg out = 0, Reg x = 0, Reg y = 0, Reg z = 0,
                      unsigned level = 0) {
            if (code.size() == 256) throw Unsupported{};
            code.push_back({op, out, x, y, z, static_cast<std::uint8_t>(level),
                            static_cast<std::uint16_t>(pending), 0});
            pending = 0;
            return code.size() - 1;
        }

        void translate(const auto& values, Id q, Stack& s, unsigned d) {
            if (d > max_call_depth || q == bad || values[q].kind != Kind::list)
                throw Unsupported{};
            depth = std::max(depth, d);
            auto top = [&](unsigned n = 1) -> Reg {
                if (s.size() < n) throw Unsupported{};
                return s[s.size() - n];
            };
            auto pop = [&]() {
                Reg a = top();
                s.pop_back();
                return a;
            };
            for (; q != Values::empty_list; q = values[q].tail) {
                const Id item = values[q].head;
                if (item == Values::marker || s.size() > max_stack_height || ++pending > word_fuel)
                    throw Unsupported{};
                if (values[item].kind != Kind::symbol) {
                    s.push_back(slot(item));
                    continue;
                }
                const auto op = static_cast<Word>(values[item].number);
                switch (op) {
                case dup: s.push_back(top()); break;
                case drop: pop(); break;
                case over: s.push_back(top(2)); break;
                case swap: {
                    Reg y = pop(), x = pop();
                    s.push_back(y);
                    s.push_back(x);
                    break;
                }
                case null: case quote: case uncons: {
                    Reg x = pop(), out = slot();
                    emit(op, out, x);
                    s.push_back(out);
                    if (op == uncons) s.push_back(slot());
                    break;
                }
                case add: case sub: case mul: case div: case eq: case lt: case cons: case cat: {
                    Reg y = pop(), x = pop(), out = slot();
                    emit(op, out, x, y);
                    s.push_back(out);
                    break;
                }
                case execute: case dip: {
                    Id body = initial[pop()];
                    Reg saved = op == dip ? pop() : 0;
                    translate(values, body, s, d + 1);
                    if (op == dip) s.push_back(saved);
                    break;
                }
                case ifte: {
                    Id right = initial[pop()], left = initial[pop()], test = initial[pop()];
                    // The test runs on a copy. Both arms see the original stack.
                    Stack trial = s, other = s;
                    translate(values, test, trial, d + 1);
                    if (trial.empty()) throw Unsupported{};
                    const Reg cond = trial.back();
                    auto branch = emit(jump_false, 0, cond);
                    translate(values, left, s, d + 1);
                    auto end = emit(jump);
                    code[branch].target = code.size();
                    translate(values, right, other, d + 1);
                    if (other.size() != s.size()) throw Unsupported{};
                    if (pending) emit(charge);
                    code[end].target = code.size();
                    for (unsigned i = 0; i < s.size(); ++i) {
                        if (s[i] == other[i]) continue;
                        Reg out = slot();
                        emit(select, out, cond, s[i], other[i]);
                        s[i] = out;
                    }
                    break;
                }
                case map: case filter: case fold: {
                    Reg body = pop(), arg = pop(), input = op == fold ? pop() : 0, out = slot();
                    emit(op, out, input, arg, body, d + 1);
                    s.push_back(out);
                    break;
                }
                default: throw Unsupported{};
                }
            }
            if (s.size() > max_stack_height) throw Unsupported{};
        }

        void build(const auto& values, Id q, bool two, bool captured) {
            Stack s{slot()};
            if (two) s.push_back(slot());
            if (captured) {
                s.push_back(slot());
                ++pending;
            }
            translate(values, q, s, 0);
            if (s.size() != 1) throw Unsupported{};
            emit(finish, 0, s.back());
        }

        Id execute_on(auto& vm, Deadline& deadline, Id left, Id right, Id capture,
                      unsigned& fuel, unsigned level, auto nested) const {
            auto& values = vm.values;
            std::array<Id, register_limit> r;
            std::copy_n(initial.begin(), used, r.begin());
            r[0] = left;
            if (right != bad) r[1] = right;
            if (capture != bad) r[right == bad ? 1 : 2] = capture;
            const auto* pc = code.data();
            for (;;) {
                const auto& i = *pc++;
                if (fuel < i.cost) {
                    fuel = 0;
                    return bad;
                }
                fuel -= i.cost;
                deadline.tick();
                Id x = r[i.x], y = r[i.y], result;
                switch (i.op) {
                case finish: return x;
                case charge: continue;
                case jump: pc = code.data() + i.target; continue;
                case jump_false:
                    if (values[x].kind != Kind::boolean) return bad;
                    if (!values[x].number) pc = code.data() + i.target;
                    continue;
                case select: result = values[x].number ? y : r[i.z]; break;
                case null:
                    if (values[x].kind != Kind::list) return bad;
                    result = Values::boolean(x == Values::empty_list);
                    break;
                case quote: result = values.prepend(Values::empty_list, x); break;
                case uncons:
                    if (values[x].kind != Kind::list || x == Values::empty_list) return bad;
                    // A marker on the stack changes how subsequent symbols are read.
                    if (values[x].head == Values::marker) throw Unsupported{};
                    r[i.out + 1] = values[x].head;
                    result = values[x].tail;
                    break;
                case map: case filter: case fold: {
                    auto& s = vm.stacks;
                    Id args = i.op == fold ? s.push(0, x) : 0;
                    args = s.push(s.push(args, y), r[i.z]);
                    Id stack = nested(static_cast<Word>(i.op), args, fuel, level + i.level);
                    if (stack == bad) return bad;
                    result = s[stack].value;
                    break;
                }
                default: result = vm.binary(static_cast<Word>(i.op), x, y);
                }
                if (result == bad) return bad;
                r[i.out] = result;
            }
        }
    };

    // Cache translations separately from returned values. Never destroy a
    // program on collision, since a nested loop can evict its own caller.
    struct Entry {
        Id tag = bad;
        const Program* code = nullptr;
    };
    std::vector<Entry> entries_;
    std::vector<std::unique_ptr<Program>> programs_;
    std::size_t boundary_ = 0;

public:
    explicit LoopCompiler(bool enabled) : entries_(enabled ? (1u << cache_bits) : 0) {}

    void prepared(std::size_t size) { boundary_ = size; }

    std::optional<Id> run(auto& vm, Deadline& deadline, Id q, Id left, Id right,
                          unsigned& fuel, unsigned depth, auto nested) {
        if (entries_.empty() || left == Values::marker || right == Values::marker)
            return {};
        auto& values = vm.values;
        Id capture = bad;
        if (q >= boundary_) {
            // Only a hint about reuse. Validate the actual tail and data.
            if (q == Values::empty_list || values[q].tail >= boundary_) return {};
            capture = values[q].head;
            if (capture == Values::marker || values[capture].kind == Kind::symbol) return {};
            q = values[q].tail;
        }
        const Id tag = 4 * q + 2 * (capture != bad) + (right != bad);
        auto& entry = entries_[(tag * 2654435761U) >> (32 - cache_bits)];
        if (entry.tag != tag) {
            if (programs_.size() == program_limit) return {};
            entry = {tag};
            // A null entry also remembers a translation we declined.
            auto code = std::make_unique<Program>();
            try {
                code->build(values, q, right != bad, capture != bad);
            } catch (const Unsupported&) {
                return {};
            }
            entry.code = code.get();
            programs_.push_back(std::move(code));
        }
        if (!entry.code || depth + entry.code->depth > max_call_depth) return {};
        const unsigned initial_fuel = fuel;
        try {
            return entry.code->execute_on(vm, deadline, left, right, capture, fuel, depth, nested);
        } catch (const Unsupported&) {
            fuel = initial_fuel;
            return {};
        }
    }
};

}  // namespace
