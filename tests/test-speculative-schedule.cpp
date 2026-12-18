#include "common.h"
#include "speculative-schedule.h"

#include <cmath>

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
    test_profile();
    test_widths();
    test_hysteresis();
    test_controller();
}
