#pragma once

#include "../learned_words/vm.hpp"

#include <cmath>

namespace {

// Fixed feature order shared by trace rows and penalty weights. Each feature up
// to any_exact is averaged over shown examples. List comparisons use up to
// eight leading items, while length and depth use the entire list.
enum EffectIndex : unsigned {
    equal_value, same_kind, partial_list, goal_list,
    scalar_less, scalar_greater, scalar_same_sign, scalar_gap,
    magnitude_ratio, magnitude_delta, scalar_in_goal, goal_in_partial,
    length_ratio, length_delta, depth_delta, both_empty,
    partial_overlap, goal_overlap, aligned, common_prefix,
    partial_nested, goal_nested, any_exact, all_exact,
    effect_count,
};

using Column = std::array<Id, max_examples>;
using Effect = std::array<double, effect_count>;
using Contrast = std::array<Effect, 2>;  // Winner subfragment, searched alternative.

struct ListPrefix {
    std::array<Id, 8> values;
    unsigned size = 0;

    ListPrefix(const Values& arena, Id list) {
        while (list != Values::empty_list && size < values.size()) {
            values[size++] = arena[list].head;
            list = arena[list].tail;
        }
    }

    bool contains(Id item) const {
        return std::find(values.begin(), values.begin() + size, item) != values.begin() + size;
    }
};

Effect describe_effect(const Values& arena, const Column& partial, const Column& target,
                       unsigned n) {
    Effect features{};
    for (unsigned i = 0; i < n; ++i) {
        const Id a = partial[i], b = target[i];
        const auto& x = arena[a];
        const auto& y = arena[b];
        const bool x_list = x.kind == Kind::list, y_list = y.kind == Kind::list;
        features[equal_value] += a == b;
        features[same_kind] += x.kind == y.kind;
        features[partial_list] += x_list;
        features[goal_list] += y_list;
        features[partial_nested] += x.depth > 1;
        features[goal_nested] += y.depth > 1;
        if (x.kind == Kind::integer && y.kind == Kind::integer) {
            const double p = x.number, q = y.number;
            const double pm = std::abs(p), qm = std::abs(q);
            const double scale = std::max({pm, qm, 1.0});
            features[scalar_less] += x.number < y.number;
            features[scalar_greater] += x.number > y.number;
            features[scalar_same_sign] += (p > 0) == (q > 0) && (p < 0) == (q < 0);
            features[scalar_gap] += std::abs(p / scale - q / scale) / 2;
            features[magnitude_ratio] += (pm == qm) ? 1.0 : std::min(pm, qm) / scale;
            features[magnitude_delta] += (pm - qm) / scale;
        } else if (x_list && y_list) {
            const unsigned length = std::max({x.length, y.length, 1u});
            const unsigned depth = std::max(x.depth, y.depth);
            features[length_ratio] += double(std::min(x.length, y.length)) / length;
            features[length_delta] += (double(x.length) - y.length) / length;
            features[depth_delta] += (double(x.depth) - y.depth) / depth;
            features[both_empty] += !x.length && !y.length;
            const ListPrefix p(arena, a), q(arena, b);
            unsigned overlap_p = 0, overlap_q = 0, matches = 0, prefix = 0;
            for (unsigned j = 0; j < p.size; ++j) {
                overlap_p += q.contains(p.values[j]);
                if (j < q.size && p.values[j] == q.values[j]) {
                    ++matches;
                    prefix += j == prefix;
                }
            }
            for (unsigned j = 0; j < q.size; ++j) overlap_q += p.contains(q.values[j]);
            features[partial_overlap] += double(overlap_p) / std::max(1u, p.size);
            features[goal_overlap] += double(overlap_q) / std::max(1u, q.size);
            const unsigned aligned_size = std::max({p.size, q.size, 1u});
            features[aligned] += double(matches) / aligned_size;
            features[common_prefix] += double(prefix) / aligned_size;
        } else if (x.kind == Kind::integer && y_list) {
            features[scalar_in_goal] += ListPrefix(arena, b).contains(a);
        } else if (x_list && y.kind == Kind::integer) {
            features[goal_in_partial] += ListPrefix(arena, a).contains(b);
        }
    }
    features[any_exact] = features[equal_value] > 0;
    features[all_exact] = features[equal_value] == n;
    for (unsigned k = 0; k < any_exact; ++k) features[k] /= n;
    return features;
}

}  // namespace
