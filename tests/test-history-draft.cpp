#include "history-draft.h"
#include "speculative.h"

#undef NDEBUG
#include <cassert>
#include <numeric>

using tokens = std::vector<llama_token>;

int main() {
    common_history_index index;
    for (size_t n = 4; n <= 8; ++n) {
        tokens gram(n);
        std::iota(gram.begin(), gram.end(), 1);
        tokens prompt = gram;
        prompt.push_back(42);
        index.sync(prompt.data(), prompt.size());
        prompt.insert(prompt.end(), gram.begin(), gram.end());
        index.sync(prompt.data(), prompt.size() - 1);
        const auto match = index.propose_match(prompt.data(), prompt.size() - 1, 1, 4, prompt.back());
        assert(match.match_len == n && match.proposals == tokens{42});
        index.sync(prompt.data(), prompt.size());
        assert(index.propose_match(prompt.data(), prompt.size(), 1).match_len == n);
        assert(index.propose_match(prompt.data(), prompt.size(), 1, n + 1).proposals.empty());
    }

    const auto propose = [&](const tokens & prompt) {
        index.sync(nullptr, 0);
        index.sync(prompt.data(), prompt.size());
        return index.propose_match(prompt.data(), prompt.size(), 6);
    };
    tokens prefix(40);
    std::iota(prefix.begin(), prefix.end(), 1);
    tokens long_prompt = prefix;
    long_prompt.insert(long_prompt.end(), {42, 33, 34, 35, 36, 37, 38, 39, 40, 43});
    long_prompt.insert(long_prompt.end(), prefix.begin(), prefix.end());
    auto best = propose(long_prompt);
    assert(best.match_len == 32 && best.proposals.front() == 42);

    const auto ambiguous = propose({1,2,3,4,5,6, 1,2,3,4,5,7, 1,2,3,4,5});
    assert(ambiguous.match_len == 5 && ambiguous.ambiguous && ambiguous.proposals.empty());
    assert(propose({1,2,3,4,5,6, 1,2,3,4,5,7, 1,2,3,4}).proposals == tokens{5});
    assert(propose({1,2,1,2,1,2}).proposals == tokens({1,2,1,2,1,2}));
    assert(propose({1,2,3,4,5,-2,1,2,3,4}).proposals == tokens{5});
    assert(propose({1,2,3,4,5,1,2,-1,3,4}).proposals.empty());

    common_cross_history_ring ring(16);
    const tokens source = {1,2,3,4,5,6};
    ring.append(1, source.data(), 4);
    ring.append(1, source.data() + 4, 2);
    assert(ring.propose_match(1, source.data(), 4, 8).proposals.empty());
    assert(ring.propose_match(2, source.data(), 4, 8).proposals == tokens({5,6}));
    const tokens fill(11, 77);
    ring.append(2, fill.data(), fill.size());
    assert(ring.propose_match(3, source.data(), 4, 8).proposals.empty());
    ring.append(3, source.data(), source.size());
    assert(ring.propose_match(2, source.data(), 4, 8).proposals == tokens({5,6}));
    const tokens boundary = {77,77,1,2};
    assert(ring.propose_match(4, boundary.data(), 4, 8).proposals.empty());

    common_cross_history_pool pool(1);
    pool.append(1, source.data(), source.size());
    const common_history_match local{{99}, 4, false};
    assert(pool.select(local, 2, source.data(), 4, 1, 4, -1).proposals == tokens{99});
    assert(pool.select(local, 2, source.data(), 4, 1, 4, 5).proposals == tokens{6});
    assert(pool.select(local, 1, source.data(), 4, 1, 4, 5).proposals == tokens{99});
    common_params_speculative params;
    params.types = {COMMON_SPECULATIVE_TYPE_HISTORY};
    params.cross_history_mib = 0;
    assert(params.need_n_rs_seq() == 15);
    common_speculative_ptr spec(common_speculative_init(params, 2));
    assert(spec && !common_speculative_needs_text_prompt(spec.get()));
    assert(common_speculative_n_max(spec.get()) == 15);

    const auto draft = [&](const tokens & prompt, float temp, int slots) {
        tokens result;
        auto & dp = common_speculative_get_draft_params(spec.get(), 1);
        dp.drafting = true;
        dp.prompt_data = prompt.data();
        dp.prompt_size = prompt.size() - 1;
        dp.id_last = prompt.back();
        dp.result = &result;
        dp.temp = temp;
        dp.n_active_slots = slots;
        dp.conv_id = 2;
        common_speculative_begin(spec.get(), 1, prompt);
        common_speculative_draft(spec.get());
        return result;
    };
    common_speculative_publish_history(spec.get(), 1, source.data(), source.size());
    assert(draft({1,2,3,4}, 0, 1).empty());
    assert(draft({1,2,3,4,5,1,2,3,4}, 0, 1).size() == 15);
    assert(draft({1,2,3,4,5,1,2,3,4}, 0, 4).empty());
    assert(draft({1,2,3,4,5,6,7,1,2,3,4,5,6}, 0, 4).size() == 15);
    assert(draft({1,2,3,4,5,6,7,1,2,3,4,5,6}, 0.4f, 1).empty());
    assert(draft({1,2,3,4,5,6,7,8,9,1,2,3,4,5,6,7,8}, 0.4f, 1).size() == 15);

    params.types.push_back(COMMON_SPECULATIVE_TYPE_NGRAM_SIMPLE);
    params.ngram_simple.size_m = 24;
    assert(params.need_n_rs_seq() == 24);
    return 0;
}
