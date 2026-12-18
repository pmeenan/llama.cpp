#pragma once

#include <array>
#include <vector>

enum class common_proposal_source { LEARNED_DRAFTER, HISTORY_COPY, CROSS_HISTORY };

struct common_acceptance_profile {
    static constexpr int max_depth = 15;

    void observe(common_proposal_source src, int proposed, int accepted);
    int observations(common_proposal_source src) const;
    double expected_tokens(common_proposal_source src, int width) const;
    double conditional(common_proposal_source src, int depth) const;

private:
    struct estimate {
        double p = 0.5;
        int weight = 1;
    };
    std::array<std::array<estimate, max_depth>, 3> estimates = {};
};

struct common_verify_width_selector {
    using profiles = std::vector<const common_acceptance_profile *>;

    common_verify_width_selector(int max_depth, bool autoregressive);
    int choose_wave_width(const profiles & active, int concurrency, int max_ctx);
    void observe_cost(int concurrency, int max_ctx, int width, double ms);

private:
    struct timing {
        double ms = 0;
        int samples = 0;
    };
    struct cell {
        std::array<timing, common_acceptance_profile::max_depth + 1> costs = {};
        int steps = 0;
        int preferred = -1;
        int plain_wins = 0;
        int since_probe = 0;
        int interval = 16;
    };
    cell & lookup(int concurrency, int max_ctx);

    cell cells[8][4];
    std::vector<int> widths;
    bool autoregressive;
};

struct common_adaptive_draft_controller {
    explicit common_adaptive_draft_controller(int maximum);
    int choose();
    void observe(int proposed, int accepted);

private:
    int maximum;
    int depth;
    double ema = 0;
    int samples = 0;
    int paused = 0;
};
