#include "common.h"
#include "history-draft.h"
#include "speculative.h"
#include "speculative-schedule.h"

#include <cmath>
#include <limits>

static constexpr auto learned = common_proposal_source::LEARNED_DRAFTER;

static void test_profile() {
    common_acceptance_profile p;
    GGML_ASSERT(p.expected_tokens(learned, 3) == 1.875);
    p.observe(learned, 7, 1);
    GGML_ASSERT(p.conditional(learned, 1) == 0.75);
    GGML_ASSERT(p.conditional(learned, 2) == 0.25);
    GGML_ASSERT(p.conditional(learned, 3) == 0.5);
    GGML_ASSERT(p.expected_tokens(learned, 2) == 1.9375);
    GGML_ASSERT(p.conditional(common_proposal_source::HISTORY_COPY, 1) == 0.5);
    for (int i = 0; i < 128; ++i) {
        p.observe(learned, 20, 20);
    }
    const double before = p.conditional(learned, 15);
    p.observe(learned, 20, 14);
    GGML_ASSERT(std::abs(p.conditional(learned, 15) - before*127/128) < 1e-10);
    GGML_ASSERT(p.conditional(common_proposal_source::CROSS_HISTORY, 15) == 0.5);
}

static void test_widths() {
    common_acceptance_profile p;
    common_verify_width_selector ar(3, true);
    for (int c : {1, 2}) {
        for (int i = 0; i < 4; ++i) {
            GGML_ASSERT(ar.choose_wave_width({&p}, c, 0) == 3);
            ar.observe_cost(c, 0, 3, 10);
        }
    }
    common_verify_width_selector s(7, false);
    for (int i = 0; i < 100; ++i) {
        p.observe(learned, 7, 4);
    }
    for (int w : {0, 1, 2, 3, 4, 5, 7}) {
        s.observe_cost(1, 2047, w, 10 + w);
    }
    GGML_ASSERT(s.choose_wave_width({&p}, 1, 2047) == 4);
    common_acceptance_profile fresh;
    GGML_ASSERT(s.choose_wave_width({&fresh}, 1, 2047) == 7);
    GGML_ASSERT(s.choose_wave_width({&p}, 1, 2048) == 7);
    GGML_ASSERT(s.choose_wave_width({&p}, 2, 2047) == 7);
    for (int i = 0; i < 500; ++i) {
        p.observe(learned, 7, 0);
    }
    for (int w : {0, 1, 3, 7}) {
        s.observe_cost(8, 32768, w, 10 + 5*w);
    }
    GGML_ASSERT(s.choose_wave_width({&p}, 9, 32768) == 0);
}

static void test_hysteresis() {
    common_acceptance_profile p;
    common_verify_width_selector s(1, true);
    for (int i = 0; i < 4; ++i) {
        GGML_ASSERT(s.choose_wave_width({&p}, 1, 0) == 1);
        p.observe(learned, 1, i % 2);
        s.observe_cost(1, 0, 1, 15.9);
    }
    s.observe_cost(1, 0, 0, 10);
    GGML_ASSERT(s.choose_wave_width({&p}, 1, 0) == 1);
    GGML_ASSERT(s.choose_wave_width({&p}, 1, 0) == 1);
    GGML_ASSERT(s.choose_wave_width({&p}, 1, 0) == 0);
    // A 59% probe premium takes 30 plain steps to repay at 2%.
    for (int i = 1; i <= 30; ++i) {
        s.observe_cost(1, 0, 0, 10);
        GGML_ASSERT(s.choose_wave_width({&p}, 1, 0) == (i == 30 ? 1 : 0));
    }
    for (int i = 0; i < 6; ++i) {
        p.observe(learned, 1, 1);
    }
    GGML_ASSERT(s.choose_wave_width({&p}, 1, 0) == 1);
}

static void test_controller() {
    common_adaptive_draft_controller ctrl(7);
    ctrl.observe(7, 0);
    GGML_ASSERT(ctrl.choose() == 6);
    ctrl.observe(6, 0);
    ctrl.observe(5, 0);
    for (int i = 0; i < 16; ++i) {
        GGML_ASSERT(ctrl.choose() == 0);
    }
    GGML_ASSERT(ctrl.choose() == 1);
    ctrl.observe(1, 1);
    ctrl.observe(1, 1);
    GGML_ASSERT(ctrl.choose() == 2);
}

static void test_arbitration() {
    const llama_tokens prompt = {1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19,20, 1,2,3,4,5,6,7,8,9,10,11};
    std::vector<common_speculative_draft_params> slots(2);
    std::vector<common_history_index> indices(2);
    std::vector<common_acceptance_profile> profiles(2);
    common_cross_history_pool pool(0);
    llama_tokens results[2];
    std::vector<std::vector<llama_token_data>> q(1);
    for (int i = 0; i < 2; ++i) {
        auto & dp = slots[i];
        dp.drafting = true;
        dp.prompt = &prompt;
        dp.id_last = 12;
        dp.n_max = 3;
        dp.n_max_total = 6;
        dp.result = &results[i];
        dp.temp = 0;
    }
    slots[0].result_q = &q;
    const common_draft_cost cost{9, 10, 0.1};
    const common_draft_cost expensive{9, 10, 10};
    const auto preempt = [&](const common_draft_cost & model) {
        return model.preempt(slots, profiles, indices, pool, 15, true, false);
    };
    slots[1].id_last = 99;
    GGML_ASSERT(!preempt(cost));
    GGML_ASSERT(results[0].empty() && q.size() == 1);
    slots[1].id_last = 12;
    GGML_ASSERT(!preempt({}));
    const common_draft_cost marginal{8.2, 10, 0};
    // Short (<3) history matches do not preempt an active AR drafter.
    GGML_ASSERT(!marginal.preempt(slots, profiles, indices, pool, 1, false, false));
    std::vector<common_acceptance_profile> high_profiles(2);
    for (auto & hp : high_profiles) {
        for (int k = 0; k < 6; ++k) {
            hp.observe_draft(3, 0, 3);
        }
    }
    GGML_ASSERT(!marginal.preempt(slots, high_profiles, indices, pool, 3, false, true));
    GGML_ASSERT(marginal.preempt(slots, high_profiles, indices, pool, 3, false, false));
    for (auto & result : results) {
        result.clear();
    }
    q.resize(1);
    GGML_ASSERT(preempt(cost));
    GGML_ASSERT(q.empty() && results[0] == llama_tokens({13,14,15,16,17,18}) && results[1] == results[0]);

    auto & dp = slots[0];
    auto & index = indices[0];
    auto & p = profiles[0];
    results[0] = {13,14};
    dp.result_q = nullptr;
    GGML_ASSERT(cost.chain(dp, p, index, 15) == 0);
    p.observe_draft(2, 0, 2);
    dp.temp = 0.1f;
    GGML_ASSERT(cost.chain(dp, p, index, 15) == 0);
    dp.temp = 0;
    dp.result_q = &q;
    GGML_ASSERT(cost.chain(dp, p, index, 15) == 0);
    dp.result_q = nullptr;
    GGML_ASSERT(expensive.chain(dp, p, index, 15) == 0);
    GGML_ASSERT(cost.chain(dp, p, index, 15) == 4);
    GGML_ASSERT(results[0] == llama_tokens({13,14,15,16,17,18}));
    GGML_ASSERT(index.propose_match(prompt.data(), prompt.size(), 2, 12, 12).proposals == llama_tokens({13,14}));

    constexpr auto history = common_proposal_source::HISTORY_COPY;
    p.observe_draft(2, 4, 1);
    GGML_ASSERT(!p.observations(history));
    p.observe_draft(2, 4, 2);
    GGML_ASSERT(p.conditional(history, 1) == 0.25);
    p.observe_draft(2, 4, 4);
    GGML_ASSERT(p.conditional(history, 2) == 0.75 && p.conditional(history, 3) == 0.25);
    GGML_ASSERT(p.conditional(learned, 3) == 0.5);
    p.observe_draft(0, 3, 2);
    GGML_ASSERT(p.observations(learned) == 4 && p.observations(history) == 3);

    // History drafting ignores non-drafting slots and clears result_q on drafted slots.
    common_params_speculative params;
    params.types = {COMMON_SPECULATIVE_TYPE_HISTORY};
    params.cross_history_mib = 0;
    common_speculative_ptr spec(common_speculative_init(params, 2));
    q.resize(1);
    dp.result_q = &q;
    results[0].clear();
    slots[1].drafting = false;
    for (int i = 0; i < 2; ++i) {
        common_speculative_get_draft_params(spec.get(), i) = slots[i];
    }
    common_speculative_draft(spec.get());
    GGML_ASSERT(q.empty() && results[0] == llama_tokens({13,14,15}));
    GGML_ASSERT(results[1] == llama_tokens({13,14,15,16,17,18}));

    // Width 0 (paused learned drafter) still allows history preemption against plain decode.
    results[0].clear();
    slots[0].drafting = true;
    slots[0].n_max = 0;
    slots[0].n_max_total = 15;
    slots[0].result_q = nullptr;
    slots[1].drafting = false;
    GGML_ASSERT(cost.preempt(slots, profiles, indices, pool, 15, false, false));
    GGML_ASSERT(results[0].size() == 15 && results[0].front() == 13 && results[0][7] == 20 && results[0][8] == 1);

    // Multi-slot preemption trims all active slots to the shortest match for uniform verify shape.
    std::vector<common_acceptance_profile> fresh_profiles(2);
    results[0].clear();
    results[1].clear();
    slots[0].n_max = 3;
    slots[0].n_max_total = 4;
    slots[1].drafting = true;
    slots[1].n_max = 3;
    slots[1].n_max_total = 15;
    GGML_ASSERT(cost.preempt(slots, fresh_profiles, indices, pool, 15, false, false));
    GGML_ASSERT(results[0].size() == 4 && results[1].size() == 4);

    // Non-drafting slots and non-finite/negative cost inputs never preempt.
    slots[0].drafting = false;
    slots[1].drafting = false;
    GGML_ASSERT(!cost.preempt(slots, profiles, indices, pool, 15, false, false));
    slots[0].drafting = true;
    const common_draft_cost bad_nan{std::numeric_limits<double>::quiet_NaN(), 1.4, 0.05};
    const common_draft_cost bad_neg{1.0, 1.4, -0.05};
    GGML_ASSERT(!bad_nan.preempt(slots, profiles, indices, pool, 15, false, false));
    GGML_ASSERT(!bad_neg.preempt(slots, profiles, indices, pool, 15, false, false));
}

static void test_hybrid_limits() {
    common_params params;
    params.n_parallel = 4;
    params.n_batch = 32;
    params.speculative.draft.n_ubatch = 8;
    params.speculative.types = {COMMON_SPECULATIVE_TYPE_HISTORY, COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH2};
    params.speculative.set_draft_default();
    const auto dflash = common_base_params_to_speculative(params);
    GGML_ASSERT(dflash.n_batch >= 64 && dflash.n_ubatch >= 64);
    GGML_ASSERT(dflash.n_outputs_max == 32 && dflash.n_outputs_max_per_seq == 8);

    params.speculative.types = {COMMON_SPECULATIVE_TYPE_HISTORY, COMMON_SPECULATIVE_TYPE_DRAFT_MTP};
    params.speculative.draft.n_max_set = false;
    params.speculative.set_draft_default();
    const auto mtp = common_base_params_to_speculative(params);
    GGML_ASSERT(mtp.n_batch >= 64 && mtp.n_ubatch >= 64);
    GGML_ASSERT(mtp.n_outputs_max == 4 && mtp.n_outputs_max_per_seq == 1);
}

int main() {
    common_params_speculative params;
    params.types = {COMMON_SPECULATIVE_TYPE_DRAFT_MTP};
    params.set_draft_default();
    GGML_ASSERT(params.draft.n_max == 3);
    params.types = {COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH2};
    params.set_draft_default();
    GGML_ASSERT(params.draft.n_max == 7);
    params.draft.n_max_set = true;
    params.draft.n_max = 2;
    params.set_draft_default();
    GGML_ASSERT(params.draft.n_max == 2);
    test_arbitration();
    test_hybrid_limits();
    test_profile();
    test_widths();
    test_hysteresis();
    test_controller();
}
