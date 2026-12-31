// Included inside search.cpp after Fragment and emit. On a direct miss, read
// the completed columns only. A proposal still needs ordinary program replay.
struct OutputFit {  // affine.py
    enum { none, single, pair, constant };
    unsigned kind, nx, nz, left, right, x_list, z_list, y_list;
    std::int64_t a, b, denominator, offset;  // y = (a*x + b*z + offset) / denominator
    double price;
    unsigned x[path_limit], z[path_limit];
};

class Affine {
    using I = std::int64_t;
    using Wide = __int128;
    using Row = std::vector<I>;
    using Ends = std::vector<unsigned>;

    const FragmentVM& vm;
    unsigned n;
    OutputFit& out;
    Row goal, dy;
    Ends offsets{0};
    unsigned pivot = 0;
    unsigned peak = 0;
    double best = std::numeric_limits<double>::infinity();

    // With 30 magnitude bits, both the centered 2x2 determinants and
    // the single-column equation fit in signed 64 bits.
    bool append(Row& row, Id id) const {
        const auto& v = vm.values[id];
        constexpr I bound = I{1} << 30;
        if (v.kind != Kind::integer || v.number <= -bound || v.number >= bound) return false;
        row.push_back(v.number);
        return true;
    }
    bool sequence(const Column& col) const { return vm.values[col[0]].kind == Kind::list; }

    bool unpack(const Column& col, Row& row, Ends& ends) const {
        row.clear();
        ends.resize(1);
        const bool lists = sequence(col);
        for (unsigned i = 0; i < n; ++i) {
            Id v = col[i];
            if (lists) {
                if (vm.values[v].kind != Kind::list) return false;
                for (; v != Values::empty_list; v = vm.values[v].tail) {
                    if (!append(row, vm.values[v].head)) return false;
                }
            } else if (!append(row, v)) return false;
            ends.push_back(row.size());
        }
        return true;
    }
    bool varies(const Column& col) const {
        return std::any_of(col.begin() + 1, col.begin() + n, [&](Id v) { return v != col[0]; });
    }
    static unsigned bits(I v) {
        return std::max(1u, unsigned(std::bit_width(std::uint64_t(std::abs(v))))) + (v < 0);
    }
    static double fee(unsigned ops, unsigned code) {
        return 6 * ops + 2 * std::log(2.) * code;
    }

    void record(const Fragment& x, const Fragment* z, I a, I b, I c, I d,
                unsigned left, unsigned right, double cost) {
        if (cost >= best) return;
        best = out.price = cost;
        out.kind = z ? OutputFit::pair : OutputFit::single;
        out.a = a;
        out.b = b;
        out.denominator = c;
        out.offset = d;
        out.left = left;
        out.right = right;
        out.x_list = sequence(x.values);
        out.z_list = z && sequence(z->values);
        out.nx = emit(x, out.x, path_limit);
        out.nz = z ? emit(*z, out.z, path_limit) : 0;
    }

    // The goal may have a common prefix and suffix around the transformed items.
    void single(const Fragment& f, const Row& x, const Ends& ends, unsigned extra) {
        if (x.empty() || f.cost >= best || !varies(f.values)) return;
        for (unsigned l = 0; l <= extra; ++l) {
            unsigned r = extra - l;
            I a = 1, d = 0, c = 1;
            I x0 = x[0], y0 = 0, x1 = x0;
            bool known = false, third = false, valid = true;
            for (unsigned i = 0; i < n && valid; ++i) {
                if (!std::equal(goal.begin(), goal.begin() + l, goal.begin() + offsets[i]) ||
                    !std::equal(goal.begin() + offsets[1] - r, goal.begin() + offsets[1],
                                goal.begin() + offsets[i+1] - r)) {
                    valid = false;
                    break;
                }
                unsigned j = offsets[i] + l;
                for (unsigned k = ends[i]; k < ends[i+1]; ++k, ++j) {
                    // The first aligned list can be empty.
                    if (!k) y0 = goal[j];
                    if (!known && x[k] != x0) {
                        x1 = x[k];
                        a = goal[j] - y0;
                        c = x1 - x0;
                        if (!a) { valid = false; break; }
                        I g = std::gcd(a, c) * (c < 0 ? -1 : 1);
                        a /= g;
                        c /= g;
                        d = c * y0 - a * x0;
                        known = true;
                    }
                    if (known ? a * x[k] + d != c * goal[j] : goal[j] != y0) {
                        valid = false;
                        break;
                    }
                    third |= x[k] != x0 && x[k] != x1;
                }
            }
            if (!valid || (!known && x0 != y0)) continue;
            if (d && (a != 1 || c != 1) && !third) continue;
            unsigned ops = (a != 1) + (d != 0) + (c != 1);
            unsigned code = (a != 1 ? bits(a) : 0) + (d ? bits(d) : 0) + (c != 1 ? bits(c) : 0);
            if (out.y_list && (ops || !sequence(f.values))) ++ops;
            if (l) { ++ops; code += bits(l); }
            if (r) { ++ops; code += bits(r); }
            for (unsigned j = 0; j < l; ++j) code += bits(goal[j]);
            for (unsigned j = offsets[1] - r; j < offsets[1]; ++j) code += bits(goal[j]);
            record(f, nullptr, a, 0, c, d, l, r, f.cost + fee(ops, code));
        }
    }

    struct Axis {
        const Fragment* f;
        I first, factor, tilt;
        bool seq;

        bool same_direction(const Axis& b) const {
            return seq == b.seq && Wide(tilt) * b.factor == Wide(b.tilt) * factor;
        }
    };
    struct HashRow {
        std::size_t operator()(const Row& row) const {
            std::uint64_t h = 0x913b612bcbd7822fULL;
            for (auto z : row) h = (h ^ std::uint64_t(z)) * 0x100000001b3ULL;
            return h;
        }
    };
    std::unordered_map<Row, unsigned, HashRow> locations;
    std::vector<std::vector<Axis>> groups;

    // If y is an affine combination with two nonzero coefficients, the
    // distinct pairs (x,z) are in bijection with the distinct pairs (x,y).
    bool supported(const Row& x) const {
        unsigned seen[4], count = 0;
        for (unsigned i = 0; i < x.size(); ++i) {
            unsigned k = 0;
            for (; k < count; ++k) {
                if (x[i] == x[seen[k]] && goal[i] == goal[seen[k]]) break;
            }
            if (k == count) seen[count++] = i;
            if (count == 4) return true;
        }
        return false;
    }

    // Remove the constant and goal directions. Independent x and z explain
    // y together iff their remaining vectors are nonzero and proportional.
    // Keep the full normalized integer key, so hash collisions are harmless.
    void index(const Fragment& f, const Row& x, Row& key) {
        I scale = 0, tilt = x[pivot] - x[0];
        key.resize(x.size());
        for (unsigned i = 0; i < x.size(); ++i) {
            I v = (x[i] - x[0]) * dy[pivot] - tilt * dy[i];
            key[i] = v;
            if (v && !scale) scale = v;
            else if (v && std::abs(scale) != 1) scale = std::gcd(scale, v) * (scale < 0 ? -1 : 1);
        }
        if (!scale || !supported(x)) return;
        if (scale != 1) for (auto& v : key) v /= scale;
        auto [it, add] = locations.try_emplace(key, groups.size());
        if (add) groups.emplace_back();
        groups[it->second].push_back({&f, x[0], scale, tilt, sequence(f.values)});
    }

    static Wide gcd(Wide a, Wide b) {
        if (a < 0) a = -a;
        if (b < 0) b = -b;
        while (b) {
            Wide r = a % b;
            a = b;
            b = r;
        }
        return a;
    }

    void pair(const Axis& x, const Axis& z) {
        if (out.y_list && !(x.seq || z.seq)) return;
        unsigned base = x.f->cost + z.f->cost;
        if (base + 6 >= best || base + 6 > 2 * peak) return;
        // The shared remainder cancels. Use the pivot and first observation
        // to recover the scale of y and the offset, then reduce the ratio.
        Wide a = Wide(z.factor) * dy[pivot], b = -Wide(x.factor) * dy[pivot];
        Wide c = Wide(z.factor) * x.tilt - Wide(x.factor) * z.tilt;
        if (!c) return;
        Wide d = c * goal[0] - a * x.first - b * z.first;
        Wide g = gcd(gcd(a, b), gcd(c, d)) * (c < 0 ? -1 : 1);
        a /= g;
        b /= g;
        c /= g;
        d /= g;
        constexpr Wide bound = Wide{1} << 62;
        for (Wide v : {a, b, c, d}) if (v <= -bound || v >= bound) return;
        unsigned ops = 1 + out.y_list + (x.seq && z.seq) + (a < 0 && b < 0);
        unsigned code = 0;
        for (Wide v : {a, b}) {
            if (v < -1 || v > 1) { ++ops; code += bits(v); }
        }
        if (c != 1) { ++ops; code += bits(c); }
        if (d) { ++ops; code += bits(d); }
        double cost = base + fee(ops, code);
        if (cost <= 2 * peak) record(*x.f, z.f, a, b, c, d, 0, 0, cost);
    }

    void combine(std::vector<Axis>& group) {
        if (group.size() < 2) return;
        std::stable_sort(group.begin(), group.end(), [](const auto& a, const auto& b) {
            return a.f->cost < b.f->cost;
        });
        // Keep the cheapest eight distinct directions, including separate
        // scalar and list representatives. Bound work even on low-rank data.
        std::array<const Axis*, 8> keep;
        unsigned count = 0;
        for (const auto& x : group) {
            auto same = [&](const Axis* z) { return x.same_direction(*z); };
            if (std::any_of(keep.begin(), keep.begin() + count, same)) continue;
            keep[count++] = &x;
            if (count == keep.size()) break;
        }
        for (unsigned i = 0; i < count; ++i)
            for (unsigned j = i + 1; j < count; ++j) pair(*keep[i], *keep[j]);
    }

public:
    Affine(const FragmentVM& v, unsigned count, OutputFit& result) : vm(v), n(count), out(result) {}

    void fit(const Column& target, const std::deque<Fragment>& bank, bool pairs = true) {
        out = {};
        out.y_list = sequence(target);
        if (!unpack(target, goal, offsets)) return;
        if (!varies(target)) { out.kind = OutputFit::constant; return; }
        if (goal.empty()) return;
        for (I y : goal) dy.push_back(y - goal[0]);
        while (pivot < dy.size() && !dy[pivot]) ++pivot;

        Row x, key, flat;
        Ends ends{0};
        for (const auto& f : bank) {
            if (f.length > path_limit || !unpack(f.values, x, ends)) continue;
            peak = std::max(peak, f.cost);
            bool seq = sequence(f.values);
            if (seq && !out.y_list) continue;
            int extra = int(offsets[1]) - int(ends[1]);
            bool aligned = extra >= 0;
            for (unsigned i = 2; i <= n && aligned; ++i)
                aligned = int(offsets[i] - offsets[i-1]) - int(ends[i] - ends[i-1]) == extra;
            if (aligned) single(f, x, ends, extra);
            if (!pairs || out.kind || goal.size() < 4 || pivot == dy.size()) continue;
            if (out.y_list && !seq) {
                flat.clear();
                for (unsigned i = 0; i < n; ++i)
                    flat.insert(flat.end(), offsets[i+1] - offsets[i], x[i]);
                index(f, flat, key);
            } else if (aligned && !extra) index(f, x, key);
        }
        if (pairs && !out.kind) for (auto& group : groups) combine(group);
    }
};
