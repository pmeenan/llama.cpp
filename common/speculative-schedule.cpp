#include "speculative-schedule.h"

#include "history-draft.h"
#include "speculative.h"

#include <algorithm>
#include <cmath>

void common_acceptance_profile::observe(common_proposal_source src, int proposed, int accepted) {
    for (int i = 0; i < std::min(proposed, max_depth) && i <= accepted; ++i) {
        auto & e = estimates[int(src)][i];
        e.weight = std::min(128, e.weight + 1);
        e.p += ((i < accepted ? 1.0 : 0.0) - e.p) / e.weight;
    }
}

int common_acceptance_profile::observations(common_proposal_source src) const {
    return estimates[int(src)][0].weight - 1;
}

double common_acceptance_profile::conditional(common_proposal_source src, int depth) const {
    return depth > 0 && depth <= max_depth ? estimates[int(src)][depth - 1].p : 0.0;
}

double common_acceptance_profile::expected_tokens(common_proposal_source src, int width) const {
    double result = 1;
    double survival = 1;
    for (int d = 1; d <= std::min(width, max_depth); ++d) {
        survival *= conditional(src, d);
        result += survival;
    }
    return result;
}

common_verify_width_selector::common_verify_width_selector(int max_depth, bool autoregressive) :
        autoregressive(autoregressive) {
    for (int w : {0, 1, 2, 3, 4, 5, 7, 11, 15}) {
        widths.push_back(std::clamp(w, 0, std::max(0, max_depth)));
        if (w >= max_depth) {
            break;
        }
    }
}

common_verify_width_selector::cell & common_verify_width_selector::lookup(int concurrency, int max_ctx) {
    const int band = (max_ctx >= 2048) + (max_ctx >= 8192) + (max_ctx >= 32768);
    return cells[std::clamp(concurrency, 1, 8) - 1][band];
}

void common_verify_width_selector::observe_cost(int concurrency, int max_ctx, int width, double ms) {
    if (width >= 0 && width <= widths.back()) {
        record(lookup(concurrency, max_ctx), width, ms);
    }
}

void common_verify_width_selector::observe_plain(int concurrency, int max_ctx, double ms) {
    record(lookup(concurrency, max_ctx), 0, ms);
}

void common_verify_width_selector::record(cell & state, int width, double ms) {
    if (!std::isfinite(ms) || ms <= 0) {
        return;
    }
    auto & t = state.costs[width];
    if (t.samples >= 2 && ms > 4 * t.ms) {
        return;
    }
    if (t.samples == 1 && t.ms > 2.5 * ms) {
        t.samples = 0;
    }
    t.samples = std::min(128, t.samples + 1);
    t.ms += (ms - t.ms) / t.samples;
    state.steps = std::min(4, state.steps + 1);
    state.since_probe = std::min(256, state.since_probe + 1);
}

common_draft_cost common_verify_width_selector::cost_model(int concurrency, int max_ctx) {
    const auto & costs = lookup(concurrency, max_ctx).costs;
    const int cap = widths.back();
    // Fit distinct measured widths equally. Plain decode has no drafter launch.
    double n = 0, x = 0, y = 0, xx = 0, xy = 0;
    for (int w = 1; w <= cap; ++w) {
        if (costs[w].samples) {
            ++n;
            x  += w;
            y  += costs[w].ms;
            xx += w*w;
            xy += w*costs[w].ms;
        }
    }
    const int c = std::clamp(concurrency, 1, 8);
    const double ratio = 0.90 - 0.01*(c - 1);
    const double slope = 0.025 + 0.005*(c - 1);
    double c0 = n ? y / (n + slope*x) : costs[0].ms / ratio;
    double c1 = slope*c0;
    if (n >= 2) {
        const double fit = std::max(0.0, (n*xy - x*y) / (n*xx - x*x));
        if (y > fit*x) {
            c0 = (y - fit*x) / n;
            c1 = fit;
        }
    }
    return {costs[0].samples ? costs[0].ms : ratio*c0, c0, c1};
}

int common_verify_width_selector::choose_wave_width(const profiles & active, int concurrency, int max_ctx) {
    constexpr double k_win = 1.05;
    constexpr double k_enter = k_win * 1.03;
    constexpr int k_cold_start_steps = 4;
    const int cap = widths.back();
    if (active.empty() || !cap) {
        return 0;
    }
    auto & state = lookup(concurrency, max_ctx);
    const auto & costs = state.costs;
    const bool small_ar = autoregressive && cap <= 3 && concurrency <= 2;
    constexpr auto src = common_proposal_source::LEARNED_DRAFTER;
    const bool cold = std::any_of(active.begin(), active.end(), [](const auto * profile) {
        return profile->observations(src) < k_cold_start_steps;
    });
    if (cold || state.steps < k_cold_start_steps) {
        state.plain_wins = 0;
        state.since_probe = 0;
        state.interval = 16;
        state.preferred = concurrency == 1 || small_ar || !autoregressive ? cap : std::min(cap, 3);
        return state.preferred;
    }

    const int c = std::clamp(concurrency, 1, 8);
    const auto model = cost_model(concurrency, max_ctx);
    auto cost = [&](int w) {
        return costs[w].samples ? costs[w].ms : (w ? model.c0 + model.c1*w : model.plain_ms);
    };

    double tokens[common_acceptance_profile::max_depth + 1] = {};
    double rate[common_acceptance_profile::max_depth + 1] = {};
    int best = 1;
    for (int w : widths) {
        for (auto * profile : active) {
            tokens[w] += profile->expected_tokens(src, w);
        }
        rate[w] = tokens[w] / cost(w);
        if (w && rate[w] > rate[best]) {
            best = w;
        }
    }

    // Keep the current graph shape for small predicted differences.
    const int prev = state.preferred;
    if (prev > 0 && rate[best] < k_win*rate[prev]) {
        best = prev;
    }
    const double gain = rate[best] / rate[0];
    if (!costs[0].samples && gain < k_win) {
        return 0;
    }
    const bool below_threshold = c > 1 ? gain < k_win : gain*k_win <= 1;
    state.plain_wins = below_threshold ? std::min(3, state.plain_wins + 1) : 0;
    const bool prefer_plain = prev == 0 ? gain < k_enter : gain*1.09 <= 1 || state.plain_wins >= 3;
    if (prefer_plain) {
        best = 0;
    }
    if (best != prev) {
        state.interval = 16;
        state.since_probe = 0;
    }
    state.preferred = best;

    // Even perfect suffixes require the whole prefix to survive.
    double survival = tokens[best];
    if (best > 0) {
        for (auto * profile : active) {
            survival -= profile->expected_tokens(src, best - 1);
        }
    }
    for (int w : widths) {
        if (w <= best || tokens[best] + survival*(w - best) <= rate[best]*cost(w)) {
            continue;
        }
        const double repayment = std::ceil((cost(w)/cost(best) - 1.0) / 0.02);
        if (state.since_probe >= std::max<double>(state.interval, repayment)) {
            state.since_probe = 0;
            state.interval = std::min(256, 2*state.interval);
            return w;
        }
        break;
    }
    return best;
}

common_adaptive_draft_controller::common_adaptive_draft_controller(int maximum) :
        maximum(std::max(0, maximum)), depth(this->maximum) {}

int common_adaptive_draft_controller::choose() {
    if (depth || !maximum) {
        return depth;
    }
    if (++paused > 16) {
        paused = 0;
        return 1;
    }
    return 0;
}

void common_adaptive_draft_controller::observe(int proposed, int accepted) {
    if (proposed <= 0 || !maximum) {
        return;
    }
    const double rate = double(std::clamp(accepted, 0, proposed)) / proposed;
    ema = samples ? ema + 0.25*(rate - ema) : rate;
    samples = std::min(3, samples + 1);
    if (!depth) {
        if (rate >= 0.35) {
            depth = 1;
            ema = rate;
        }
    } else if (samples >= 3 && ema < 0.12) {
        depth = 0;
        paused = 0;
    } else if (ema < 0.35) {
        depth = std::max(1, depth - 1);
    } else if (ema >= 0.70 && rate >= 0.70 && depth < maximum) {
        ++depth;
    }
}

void common_acceptance_profile::observe_draft(int neural, int history, int accepted) {
    observe(common_proposal_source::LEARNED_DRAFTER, neural, std::min(neural, accepted));
    if (accepted >= neural) {
        observe(common_proposal_source::HISTORY_COPY, history, accepted - neural);
    }
}

static constexpr auto learned = common_proposal_source::LEARNED_DRAFTER;

static bool high_acceptance(const common_acceptance_profile & p, int width) {
    return !p.observations(learned) || p.conditional(learned, 1) >= 0.55 || p.expected_tokens(learned, width) >= 1.8;
}

static double history_tokens(const common_acceptance_profile & p, int width, size_t match) {
    constexpr auto src = common_proposal_source::HISTORY_COPY;
    const double weight = std::min(1.0, p.observations(src)/4.0);
    const double prior = std::clamp((match - 2.0)/(match - 0.5), 0.50, 0.90);
    const double expected = (1 - std::pow(prior, width + 1))/(1 - prior);
    return (1 - weight)*expected + weight*p.expected_tokens(src, width);
}

static int history_limit(const common_speculative_draft_params & dp, int limit) {
    const int budget = dp.n_max_total >= 0 ? dp.n_max_total : dp.n_max;
    return budget < 0 ? limit : std::min(limit, budget);
}

bool common_draft_cost::preempt(std::vector<common_speculative_draft_params> & slots,
        const std::vector<common_acceptance_profile> & profiles, std::vector<common_history_index> & indices,
        common_cross_history_pool & pool, int limit, bool block, bool catch_up) const {
    if (!(plain_ms > 0 && c0 > 0 && c1 >= 0 && std::isfinite(plain_ms) && std::isfinite(c0) && std::isfinite(c1)) || limit <= 0) {
        return false;
    }

    std::vector<llama_tokens> drafts(slots.size());
    std::vector<size_t> match_lens(slots.size(), 0);
    int active = 0;
    size_t min_take = SIZE_MAX;
    for (size_t i = 0; i < slots.size(); ++i) {
        const auto & dp = slots[i];
        if (!dp.drafting) {
            continue;
        }
        ++active;
        const auto & p = profiles[i];
        const int width = dp.n_max;
        if (width < 0) {
            return false;
        }
        const size_t min_n = (width > 0 && high_acceptance(p, width)) ? 12 : block ? 8 : 6;
        const auto * data = dp.prompt_data ? dp.prompt_data : dp.prompt->data();
        const size_t size = dp.prompt_data ? dp.prompt_size : dp.prompt->size();
        const int cap = history_limit(dp, limit);
        indices[i].sync(data, size);
        auto local = indices[i].propose_match(data, size, cap, min_n, dp.id_last);
        auto match = pool.select(std::move(local), dp.conv_id, data, size, cap, min_n, dp.id_last);
        if (match.ambiguous || match.proposals.empty()) {
            return false;
        }

        const int floor_take = width == 0 ? 1 : (block ? 5 : 3);
        if ((int) match.proposals.size() < floor_take) {
            return false;
        }
        min_take = std::min(min_take, match.proposals.size());
        match_lens[i] = match.match_len;
        drafts[i] = std::move(match.proposals);
    }
    if (!active) {
        return false;
    }

    // Keep multi-slot verify shape uniform before testing the cost gate.
    for (size_t i = 0; i < slots.size(); ++i) {
        const auto & dp = slots[i];
        if (!dp.drafting) {
            continue;
        }
        if (active > 1 && drafts[i].size() > min_take) {
            drafts[i].resize(min_take);
        }
        const auto & p = profiles[i];
        const int width = dp.n_max;
        const int take = (int) drafts[i].size();
        const double expected = history_tokens(p, take, match_lens[i]);
        const double penalty = catch_up ? 0.35*std::max(0.0, c0 - plain_ms)*expected : 0;
        const double rate = width > 0 ? p.expected_tokens(learned, width)/(c0 + c1*width) : 1.0/plain_ms;
        if (!(expected/(plain_ms + c1*take + penalty) > 1.05*rate)) {
            return false;
        }
    }

    // Commit only after the last active slot passes.
    for (size_t i = 0; i < slots.size(); ++i) {
        auto & dp = slots[i];
        if (dp.drafting) {
            *dp.result = std::move(drafts[i]);
            if (dp.result_q) {
                dp.result_q->clear();
            }
        }
    }
    return true;
}

int common_draft_cost::chain(common_speculative_draft_params & dp, const common_acceptance_profile & p,
        common_history_index & index, int limit) const {
    auto & result = *dp.result;
    const int k = (int) result.size();
    const int room = history_limit(dp, limit) - k;
    if (dp.temp > 0 || dp.result_q || !k || room <= 0 || !(c0 > 0 && c1 >= 0 && std::isfinite(c0) && std::isfinite(c1))) {
        return 0;
    }
    const double base = p.expected_tokens(learned, k);
    const double survival = base - p.expected_tokens(learned, k - 1);
    if (survival < 0.40) {
        return 0;
    }

    const auto * data = dp.prompt_data ? dp.prompt_data : dp.prompt->data();
    const size_t size = dp.prompt_data ? dp.prompt_size : dp.prompt->size();
    index.sync(data, size);
    const int min_n = std::max(high_acceptance(p, k) ? 12 : 6, k + 3);
    const auto match = index.propose_match(data, size, room, min_n, dp.id_last, result.data(), k);
    double best = 1.03*base/(c0 + c1*k);
    int take = 0;
    for (int n = 1; n <= (int) match.proposals.size(); ++n) {
        const double expected = base + survival*(history_tokens(p, n, match.match_len) - 1);
        const double rate = expected/(c0 + c1*(k + n));
        if (rate > best) {
            best = rate;
            take = n;
        }
    }
    result.insert(result.end(), match.proposals.begin(), match.proposals.begin() + take);
    return take;
}
