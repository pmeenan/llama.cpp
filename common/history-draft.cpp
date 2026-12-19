#include "history-draft.h"

#include <algorithm>
#include <chrono>
#include <iterator>
#include <mutex>
#include <stdexcept>

namespace {

constexpr llama_token k_boundary_sentinel = LLAMA_TOKEN_NULL;

template<class Get>
size_t hash_gram(Get get, size_t end, size_t n) {
    uint64_t h = 0x9E3779B97F4A7C15ULL * (n + 1);
    for (size_t i = 0; i < n; ++i) {
        h ^= uint32_t(get(end - 1 - i));
        h *= 0xBF58476D1CE4E5B9ULL;
        h ^= h >> 31;
    }
    return h;
}

// Links are one-based end positions. Only physical array indices wrap.
template<class Get>
void index_token(common_history_tables & tables, Get get, uint32_t end) {
    for (size_t n = 4; n <= 8 && n <= end; ++n) {
        auto & head = tables.head[n - 4][hash_gram(get, end, n) & tables.mask];
        tables.prev[n - 4][(end - 1) & tables.mask] = head;
        head = end;
    }
}

template<class Get, class Query, class Excluded>
common_history_match lookup(const common_history_tables & tables, Get get, size_t oldest, size_t stop,
        Query query, size_t length, Excluded excluded, bool periodic, size_t max_proposals, size_t min_n, size_t limit) {
    size_t suffix = 0;
    while (suffix < std::min<size_t>(32, length) && query(length - 1 - suffix) >= 0) {
        ++suffix;
    }
    min_n = std::max<size_t>(4, min_n);
    if (!max_proposals || suffix < min_n || stop - oldest <= min_n) {
        return {};
    }

    for (size_t n = std::min<size_t>(8, suffix); n >= std::min<size_t>(8, min_n); --n) {
        common_history_match result;
        uint32_t link = tables.head[n - 4][hash_gram(query, length, n) & tables.mask];
        size_t matched = 0;
        for (size_t visited = 0; link > oldest && visited < limit && matched < 8; ++visited) {
            const size_t end = link;
            link = tables.prev[n - 4][(end - 1) & tables.mask];
            if (end >= stop || end - oldest < n) {
                continue;
            }
            size_t len = 0;
            const size_t back = n == 8 ? std::min(suffix, end - oldest) : n;
            while (len < back && get(end - 1 - len) == query(length - 1 - len)) {
                ++len;
            }
            if (len < n || len < min_n || get(end) < 0 || excluded(end - 1)) {
                continue;
            }
            ++matched;
            const size_t avail = stop - end;
            const size_t count = periodic ? max_proposals : std::min(max_proposals, avail);
            if (len > result.match_len) {
                result.match_len = len;
                result.proposals.clear();
                for (size_t i = 0; i < count; ++i) {
                    const llama_token token = get(end + i % avail);
                    if (token < 0) {
                        break;
                    }
                    result.proposals.push_back(token);
                }
            } else if (len == result.match_len) {
                size_t common = 0;
                while (common < count && common < result.proposals.size() && result.proposals[common] == get(end + common % avail)) {
                    ++common;
                }
                result.proposals.resize(common);
            }
        }
        if (result.match_len) {
            result.ambiguous = result.proposals.empty();
            return result;
        }
    }
    return {};
}

} // namespace

void common_history_tables::reset(size_t capacity) {
    mask = capacity - 1;
    for (size_t i = 0; i < 5; ++i) {
        head[i].assign(capacity, 0);
        prev[i].resize(capacity);
    }
}

void common_history_index::sync(const llama_token * data, size_t count) {
    if (count >= UINT32_MAX || count > SIZE_MAX / 2 + 1) {
        throw std::length_error("history exceeds 32-bit positions");
    }
    if (!count || !data) {
        size = 0;
        return;
    }
    if (!size || count < size || count > tables.mask + 1 || data[0] != first || data[size - 1] != boundary) {
        size_t capacity = 1024;
        while (capacity < count) {
            capacity *= 2;
        }
        tables.reset(capacity);
        size = 0;
        first = data[0];
    }
    while (size < count) {
        index_token(tables, [data](size_t i) { return data[i]; }, ++size);
    }
    boundary = data[size - 1];
}

common_history_match common_history_index::propose_match(const llama_token * data, size_t count,
        size_t max_proposals, size_t min_n, llama_token last, const llama_token * suffix, size_t n_suffix) const {
    if (!data || count < size || (n_suffix && !suffix) || n_suffix > SIZE_MAX - size - 1) {
        return {};
    }
    // The sampled token has not been added to the prompt yet.
    const auto get = [&](size_t i) { return i == size ? last : data[i]; };
    const size_t stop = size + (last >= 0);
    const auto query = [&](size_t i) { return i < stop ? get(i) : suffix[i - stop]; };
    return lookup(tables, get, 0, stop, query, stop + n_suffix, [](size_t) { return false; }, true, max_proposals, min_n, 65536);
}

common_cross_history_ring::common_cross_history_ring(size_t capacity) {
    if (capacity < 8 || capacity > UINT32_MAX / 2 || (capacity & (capacity - 1))) {
        throw std::invalid_argument("invalid cross-history ring capacity");
    }
    tokens.resize(capacity);
    tables.reset(capacity);
}

void common_cross_history_ring::append(int64_t conv_id, const llama_token * data, size_t size) {
    if (!size) {
        return;
    }
    std::unique_lock<std::shared_mutex> lock(mutex);
    if (size >= tokens.size() || size >= UINT32_MAX - written) {
        const size_t keep = std::min(size, tokens.size());
        data += size - keep;
        size = keep;
        written = 0;
        segments.clear();
        tables.reset(tokens.size());
    }
    const auto get = [&](size_t i) { return tokens[i & tables.mask]; };
    const auto push = [&](llama_token token) {
        tokens[written & tables.mask] = token;
        index_token(tables, get, ++written);
    };
    if (segments.empty() || segments.back().conv_id != conv_id) {
        if (written) {
            push(k_boundary_sentinel);
        }
        segments.push_back({written, conv_id});
    }
    for (size_t i = 0; i < size; ++i) {
        push(data[i]);
    }
    while (segments.size() > 1 && written - segments[1].start >= tokens.size()) {
        segments.pop_front();
    }
}

common_history_match common_cross_history_ring::propose_match(int64_t exclude_conv_id, const llama_token * query,
        size_t size, size_t max_proposals, size_t min_n, llama_token last) {
    std::shared_lock<std::shared_mutex> lock(mutex);
    const auto start = std::chrono::steady_clock::now();
    const auto excluded = [&](size_t pos) {
        auto it = std::upper_bound(segments.begin(), segments.end(), pos,
                [](size_t p, const segment & s) { return p < s.start; });
        return it == segments.begin() || std::prev(it)->conv_id == exclude_conv_id;
    };
    const auto get = [&](size_t i) { return tokens[i & tables.mask]; };
    const auto suffix = [&](size_t i) { return i == size ? last : query[i]; };
    const size_t oldest = written > tokens.size() ? written - tokens.size() : 0;
    const size_t limit = scan_limit.load();
    auto result = lookup(tables, get, oldest, written, suffix, size + (last >= 0), excluded, false, max_proposals, min_n, limit);

    const double elapsed = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - start).count();
    const double prev = lookup_us.load();
    const double ema = prev == 0 ? elapsed : prev + (elapsed - prev) / 8;
    lookup_us.store(ema);
    if (ema > 50) {
        scan_limit.store(std::max<size_t>(8, limit * 3 / 4));
    } else if (ema < 25) {
        scan_limit.store(std::min<size_t>(65536, limit + limit / 8));
    }
    return result;
}

common_cross_history_pool::common_cross_history_pool(uint32_t size_mib) {
    if (size_mib) {
        const uint64_t budget = (uint64_t(size_mib) << 20) / (sizeof(llama_token) + 10 * sizeof(uint32_t));
        size_t capacity = 1024;
        while (capacity <= budget / 2 && capacity < (1u << 30)) {
            capacity *= 2;
        }
        ring = std::make_unique<common_cross_history_ring>(capacity);
    }
}

void common_cross_history_pool::append(int64_t conv_id, const llama_token * data, size_t size) {
    if (ring && conv_id >= 0) {
        ring->append(conv_id, data, size);
    }
}

common_history_match common_cross_history_pool::select(common_history_match local, int64_t conv_id,
        const llama_token * data, size_t size, size_t max_proposals, size_t min_n, llama_token last) {
    if (ring && conv_id >= 0 && local.match_len < 32) {
        auto cross = ring->propose_match(conv_id, data, size, max_proposals, min_n, last);
        if (!cross.proposals.empty() && cross.match_len > local.match_len) {
            return cross;
        }
    }
    return local;
}
