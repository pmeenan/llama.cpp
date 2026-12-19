#pragma once

#include "llama.h"

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <memory>
#include <shared_mutex>
#include <vector>

struct common_history_match {
    std::vector<llama_token> proposals;
    size_t match_len = 0;
    bool ambiguous = false;
};

struct common_history_tables {
    std::vector<uint32_t> head[5];
    std::vector<uint32_t> prev[5];
    size_t mask = 0;

    void reset(size_t capacity);
};

class common_history_index {
public:
    void sync(const llama_token * data, size_t size);
    common_history_match propose_match(const llama_token * data, size_t count,
            size_t max_proposals, size_t min_n = 4, llama_token last = LLAMA_TOKEN_NULL,
            const llama_token * suffix = nullptr, size_t n_suffix = 0) const;

private:
    common_history_tables tables;
    size_t size = 0;
    llama_token first = LLAMA_TOKEN_NULL;
    llama_token boundary = LLAMA_TOKEN_NULL;
};

class common_cross_history_ring {
public:
    explicit common_cross_history_ring(size_t capacity = 1 << 20);
    void append(int64_t conv_id, const llama_token * data, size_t size);
    common_history_match propose_match(int64_t exclude_conv_id, const llama_token * query, size_t size,
            size_t max_proposals, size_t min_n = 4, llama_token last = LLAMA_TOKEN_NULL);

private:
    struct segment {
        uint32_t start;
        int64_t conv_id;
    };

    std::shared_mutex mutex;
    common_history_tables tables;
    std::vector<llama_token> tokens;
    std::deque<segment> segments;
    uint32_t written = 0;
    std::atomic<size_t> scan_limit{65536};
    std::atomic<double> lookup_us{0};
};

// Each speculative context serves a single target model and vocabulary.
class common_cross_history_pool {
public:
    explicit common_cross_history_pool(uint32_t size_mib);
    void append(int64_t conv_id, const llama_token * data, size_t size);
    common_history_match select(common_history_match local, int64_t conv_id, const llama_token * data, size_t size,
            size_t max_proposals, size_t min_n, llama_token last);

private:
    std::unique_ptr<common_cross_history_ring> ring;
};
