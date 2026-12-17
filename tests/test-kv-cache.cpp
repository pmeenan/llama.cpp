#include "llama-kv-cache.h"
#include "llama-model.h"

#include <algorithm>
#include <cmath>
#include <numeric>
#include <string>
#include <vector>

static void init_model(llama_model & model, uint32_t n_layer) {
    model.hparams = {};
    model.hparams.n_layer_all = n_layer;
    model.hparams.n_embd_head_k_full = 4;
    model.hparams.n_embd_head_v_full = 4;
    model.hparams.n_head_arr.fill(1);
    model.hparams.n_head_kv_arr.fill(1);
    std::iota(model.hparams.kv_source_impl.begin(), model.hparams.kv_source_impl.end(), 0);
    model.layers.resize(n_layer);
}

static void test_mask_no_cache(ggml_type type) {
    constexpr int n = 8;
    constexpr int stride = GGML_PAD(n, 256);
    llama_seq_id ids[n] = { 1, 1, 1, 1, 1, 1, 3, 3 };
    llama_pos    pos[n] = { 7, 8, 9, 10, 11, 12, INT32_MAX - 1, INT32_MAX };
    int32_t    scope[n] = { 0, 1, 2, 1, 2, 0, 0, 0 };
    llama_seq_id * seq_id[n];
    for (int i = 0; i < n; ++i) {
        seq_id[i] = &ids[i];
    }

    llama_ubatch ubatch = {};
    ubatch.n_tokens = n;
    ubatch.seq_id   = seq_id;
    ubatch.pos      = pos;

    ggml_context_ptr ctx(ggml_init({ 4096, nullptr, true }));
    ggml_tensor * dense = ggml_new_tensor_2d(ctx.get(), type, stride, n);
    ggml_tensor * local = ggml_new_tensor_2d(ctx.get(), type, stride, n);
    ggml_backend_buffer_ptr buf(ggml_backend_alloc_ctx_tensors_from_buft(ctx.get(), ggml_backend_cpu_buffer_type()));
    GGML_ASSERT(buf);

    llama_cparams cparams = {};
    llama_hparams hparams = {};
    hparams.swa_type = LLAMA_SWA_TYPE_SYMMETRIC;
    hparams.n_swa = 5;

    const auto check = [&]() {
        llm_graph_input_attn_no_cache inp(hparams, cparams);
        inp.self_attn_mask.raw     = dense;
        inp.self_attn_mask_swa.raw = local;
        ggml_backend_buffer_clear(buf.get(), 0x55);
        inp.set_input(&ubatch);

        for (const auto * mask : { dense, local }) {
            const bool causal = cparams.causal_attn || (mask == local && hparams.non_causal_type == LLAMA_NON_CAUSAL_TYPE_DENSE_ONLY);
            for (int q = 0; q < n; ++q) {
                for (int k = 0; k < stride; ++k) {
                    float expected = -INFINITY;
                    if (k < n && ids[q] == ids[k] && (!causal || pos[k] <= pos[q])) {
                        const bool scoped = mask == dense && ubatch.attn_scope && scope[q] && scope[k] && scope[q] != scope[k];
                        if (!scoped && (mask == dense || !llama_hparams::is_masked_swa(hparams.n_swa, hparams.swa_type, pos[k], pos[q]))) {
                            expected = hparams.use_alibi ? -std::abs(pos[q] - pos[k]) : 0.0f;
                        }
                    }
                    const int i = q*stride + k;
                    if (type == GGML_TYPE_F16) {
                        GGML_ASSERT(static_cast<const ggml_fp16_t *>(mask->data)[i] == ggml_fp32_to_fp16(expected));
                    } else {
                        GGML_ASSERT(static_cast<const float *>(mask->data)[i] == expected);
                    }
                }
            }
        }
    };

    check();
    cparams.causal_attn = true;
    check();
    cparams.causal_attn = false;
    hparams.non_causal_type = LLAMA_NON_CAUSAL_TYPE_DENSE_ONLY;
    check();
    hparams.non_causal_type = LLAMA_NON_CAUSAL_TYPE_ALL;
    ubatch.attn_scope = scope;
    check();
    ubatch.attn_scope = nullptr;
    hparams.use_alibi = true;
    check();
    hparams.use_alibi = false;
    hparams.swa_type = LLAMA_SWA_TYPE_STANDARD;
    check();
    hparams.swa_type = LLAMA_SWA_TYPE_SYMMETRIC;
    pos[2] = pos[1];
    check();
    pos[2] = 9;
    ids[3] = 2;
    check();
}

int main() {
    for (int bit = 0; bit < 64; ++bit) {
        GGML_ASSERT(ctz64(uint64_t{1} << bit) == bit);
        GGML_ASSERT(ctz64(UINT64_MAX << bit) == bit);
    }

    llama_backend_init();

    test_mask_no_cache(GGML_TYPE_F16);
    test_mask_no_cache(GGML_TYPE_F32);

    {
        std::string errors;
        llama_log_set([](ggml_log_level level, const char * text, void * user_data) {
            if (level == GGML_LOG_LEVEL_ERROR) {
                *static_cast<std::string *>(user_data) += text;
            }
        }, &errors);

        for (llm_arch arch : { LLM_ARCH_DEEPSEEK2, LLM_ARCH_DEEPSEEK32, LLM_ARCH_DEEPSEEK4,
                LLM_ARCH_DEEPSEEK41, LLM_ARCH_GLM_DSA, LLM_ARCH_GLM5_NEXT, LLM_ARCH_DOTS3NOTE,
                LLM_ARCH_MISTRAL_LARGE4, LLM_ARCH_HY_V4, LLM_ARCH_MINIMAX_M3, LLM_ARCH_QWEN4EXP,
                LLM_ARCH_DFLASH }) {
            std::unique_ptr<llama_model> model(llama_model_create(arch, llama_model_default_params()));
            init_model(*model, 1);
            if (arch == LLM_ARCH_DEEPSEEK2) {
                model->hparams.n_embd_head_k_mla_impl = 4;
                model->hparams.n_embd_head_v_mla_impl = 4;
            }

            for (ggml_type type_k : { GGML_TYPE_F16, GGML_TYPE_F8_E4M3 }) {
                for (ggml_type type_v : { GGML_TYPE_F16, GGML_TYPE_F8_E4M3 }) {
                    if (type_k == GGML_TYPE_F16 && type_v == GGML_TYPE_F16) {
                        continue;
                    }
                    auto params = llama_context_default_params();
                    params.type_k = type_k;
                    params.type_v = type_v;
                    errors.clear();
                    llama_context * ctx = llama_init_from_model(model.get(), params);
                    GGML_ASSERT(ctx == nullptr);
                    if (type_k == type_v || (!model->hparams.is_mla() && arch != LLM_ARCH_DEEPSEEK4 && arch != LLM_ARCH_DEEPSEEK41)) {
                        GGML_ASSERT(errors.find("FP8 cache is not supported for architecture") != std::string::npos);
                    } else {
                        GGML_ASSERT(errors.find("model does not support different K") != std::string::npos);
                    }
                }
            }
        }

        llama_log_set(nullptr, nullptr);
    }

    {
        std::unique_ptr<llama_model> target(llama_model_create(LLM_ARCH_GEMMA4, llama_model_default_params()));
        std::unique_ptr<llama_model> assistant(llama_model_create(LLM_ARCH_GEMMA4_ASSISTANT, llama_model_default_params()));
        init_model(*target, 3);
        init_model(*assistant, 2);

        ggml_context_ptr ctx(ggml_init({ 4096, nullptr, false }));
        target->layers[2].k_cache_s = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_F32, 1);
        target->layers[2].v_cache_s = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_F32, 1);
        assistant->layers[0].k_cache_s = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_F32, 1);
        assistant->layers[0].v_cache_s = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_F32, 1);
        assistant->layers[1].k_cache_s = assistant->layers[0].k_cache_s;
        assistant->layers[1].v_cache_s = assistant->layers[0].v_cache_s;
        *static_cast<float *>(target->layers[2].k_cache_s->data) = 0.5f;
        *static_cast<float *>(target->layers[2].v_cache_s->data) = 0.25f;
        *static_cast<float *>(assistant->layers[0].k_cache_s->data) = 2.0f;
        *static_cast<float *>(assistant->layers[0].v_cache_s->data) = 4.0f;

        for (ggml_type type_k : { GGML_TYPE_F16, GGML_TYPE_F8_E4M3 }) {
            for (ggml_type type_v : { GGML_TYPE_F16, GGML_TYPE_F8_E4M3 }) {
                llama_kv_cache source(*target, false, target->hparams, type_k, type_v,
                        false, false, true, 32, 1, 0, LLAMA_SWA_TYPE_NONE, nullptr, nullptr,
                        [](uint32_t il) { return il == 0 ? 2 : -1; }, nullptr);
                llama_kv_cache shared(*assistant, false, assistant->hparams, type_k, type_v,
                        false, false, true, 32, 1, 0, LLAMA_SWA_TYPE_NONE, &source, nullptr, nullptr,
                        [](int32_t il) { return il == 0 ? 2 : 1; });

                GGML_ASSERT(source.get_k_scale(2) == (type_k == GGML_TYPE_F8_E4M3 ? target->layers[2].k_cache_s : nullptr));
                GGML_ASSERT(source.get_v_scale(2) == (type_v == GGML_TYPE_F8_E4M3 ? target->layers[2].v_cache_s : nullptr));
                GGML_ASSERT(source.get_k_scale(0) == source.get_k_scale(2));
                GGML_ASSERT(source.get_v_scale(0) == source.get_v_scale(2));
                GGML_ASSERT(shared.get_k_storage(0) == source.get_k_storage(2));
                GGML_ASSERT(shared.get_k_scale(0) == source.get_k_scale(2));
                GGML_ASSERT(shared.get_v_scale(0) == source.get_v_scale(2));
                GGML_ASSERT(shared.get_k_scale(1) == nullptr);
                GGML_ASSERT(shared.get_v_scale(1) == nullptr);
            }
        }
    }

    {
        std::unique_ptr<llama_model> model(llama_model_create(LLM_ARCH_LLAMA, llama_model_default_params()));
        init_model(*model, 1);

        llama_kv_cache kv(*model, false, model->hparams, GGML_TYPE_F16, GGML_TYPE_F16,
                false, false, true, 2048, 2, 0, LLAMA_SWA_TYPE_NONE, nullptr, nullptr, nullptr, nullptr);
        llama_batch_ext batch(2048, 4, 4, 2, &kv, 0, 1);
        const float row[4] = {};
        for (llama_pos i = 0; i < 2048; ++i) {
            const int32_t idx = batch.add_token(0);
            GGML_ASSERT(batch.set_token_embd(idx, { row, 1, 4 }));
            GGML_ASSERT(batch.set_token_pos(idx, &i));
            GGML_ASSERT(batch.set_output(idx, i == 2047));
        }

        llama_batch_allocr ba(1);
        GGML_ASSERT(ba.init(batch, model->vocab, false));
        auto mem = kv.init_batch(ba, 1024, false);
        GGML_ASSERT(mem->get_status() == LLAMA_MEMORY_STATUS_SUCCESS);
        auto & ctx = static_cast<llama_kv_cache_context &>(*mem);

        GGML_ASSERT(ctx.apply());
        const auto & first = ctx.get_ubatch();
        GGML_ASSERT(ctx.has_ordered_tail(first));
        GGML_ASSERT(ctx.next() && ctx.apply());
        const auto & last = ctx.get_ubatch();
        GGML_ASSERT(last.n_seqs_unq == 1 && last.n_seqs > 1);
        GGML_ASSERT(ctx.has_ordered_tail(last));
        GGML_ASSERT(!ctx.has_ordered_tail(first));
        GGML_ASSERT(!llama_kv_cache_context(&kv).has_ordered_tail(last));

        // Check the real mask for the second split, including the prefix.
        ggml_context_ptr mask_ctx(ggml_init({ 4096, nullptr, true }));
        llm_attn_mask mask;
        mask.raw = ggml_new_tensor_2d(mask_ctx.get(), GGML_TYPE_F16, ctx.get_n_kv(), last.n_tokens);
        ggml_backend_buffer_ptr buf(ggml_backend_alloc_ctx_tensors_from_buft(mask_ctx.get(), ggml_backend_cpu_buffer_type()));
        GGML_ASSERT(buf);
        ctx.set_input_attn_mask(mask, &last, true);
        const auto * data = static_cast<const ggml_fp16_t *>(mask.raw->data);
        for (uint32_t i = 0; i < last.n_tokens; ++i) {
            for (uint32_t j = 0; j < ctx.get_n_kv(); ++j) {
                GGML_ASSERT(data[i*ctx.get_n_kv() + j] == ggml_fp32_to_fp16(j <= 1024 + i ? 0.0f : -INFINITY));
            }
        }

        auto other = last;
        other.n_seqs_unq = 2;
        GGML_ASSERT(!ctx.has_ordered_tail(other));
        other = last;
        other.pos = nullptr;
        GGML_ASSERT(!ctx.has_ordered_tail(other));

        llm_graph_params params = {};
        params.model = model.get();
        params.mctx = &ctx;
        params.ubatch = last;
        params.cparams.kv_unified = true;
        params.cparams.fused_kv_rows = false;
        params.cparams.flash_attn = true;
        params.cparams.causal_attn = true;
        params.cparams.training = false;

        auto build = [&](llm_graph_result & res, bool expected) {
            params.res = &res;
            llm_graph_context graph(params);
            auto * inp = graph.build_attn_inp_k();
            auto * q = ggml_new_tensor_3d(res.get_ctx(), GGML_TYPE_F32, 4, 4, last.n_tokens);
            auto * k = ggml_new_tensor_3d(res.get_ctx(), GGML_TYPE_F32, 4, 1, last.n_tokens);
            auto * v = ggml_new_tensor_3d(res.get_ctx(), GGML_TYPE_F32, 2, 1, last.n_tokens);
            graph.build_attn(inp, nullptr, nullptr, q, k, v, nullptr, nullptr, nullptr, 0.5f, 0);
            GGML_ASSERT(res.get_fused_nodes().size() == 1);
            auto * fa = res.get_fused_nodes().front().tensor;
            GGML_ASSERT(fa->op == GGML_OP_FLASH_ATTN_EXT && fa->op_params[9] == int(expected));
            GGML_ASSERT(fa->src[3] == inp->self_attn_mask.raw && !fa->src[5]);
            GGML_ASSERT(fa->src[2]->view_src == fa->src[1]->view_src && fa->src[2]->view_offs == fa->src[1]->view_offs);
            GGML_ASSERT(res.can_reuse(params));
        };

        llm_graph_result valid(128);
        build(valid, true);
        const llama_pos saved = last.pos[1];
        last.pos[1] = last.pos[0];
        GGML_ASSERT(!valid.can_reuse(params));
        last.pos[1] = saved;
        GGML_ASSERT(valid.can_reuse(params));

        params.cparams.training = true;
        GGML_ASSERT(!valid.can_reuse(params));
        params.cparams.training = false;
        params.cparams.causal_attn = false;
        llm_graph_result noncausal(128);
        build(noncausal, false);
        params.cparams.causal_attn = true;
        model->hparams.use_alibi = true;
        llm_graph_result alibi(128);
        build(alibi, false);
        model->hparams.use_alibi = false;

        // Keep the padded mask shape fixed while moving the tail or leaving a hole in it.
        kv.clear(false);
        auto slot = kv.find_slot(last, false);
        GGML_ASSERT(!slot.empty());
        for (bool hole : { false, true }) {
            kv.clear(false);
            std::iota(slot.idxs[0].begin(), slot.idxs[0].end(), hole ? 1024 : 1023);
            if (hole) {
                --slot.idxs[0].front();
            }
            llama_kv_cache_context next(&kv, { slot }, { last });
            GGML_ASSERT(next.apply() && next.get_n_kv() == ctx.get_n_kv());
            params.mctx = &next;
            GGML_ASSERT(!valid.can_reuse(params));
            llm_graph_result fallback(128);
            build(fallback, false);

            kv.clear(false);
            std::iota(slot.idxs[0].begin(), slot.idxs[0].end(), 1024);
            llama_kv_cache_context restored(&kv, { slot }, { last });
            GGML_ASSERT(restored.apply() && restored.get_n_kv() == ctx.get_n_kv());
            params.mctx = &restored;
            GGML_ASSERT(!fallback.can_reuse(params));
            GGML_ASSERT(valid.can_reuse(params));
            llm_graph_result rebuilt(128);
            build(rebuilt, true);
        }
    }

    // seq_rm removes [p0, p1) of one sequence, a negative bound is open
    {
        std::unique_ptr<llama_model> model(llama_model_create(LLM_ARCH_LLAMA, llama_model_default_params()));
        init_model(*model, 1);

        llama_kv_cache kv(*model, false, model->hparams, GGML_TYPE_F16, GGML_TYPE_F16,
                false, false, true, 32, 2, 0, LLAMA_SWA_TYPE_NONE, nullptr, nullptr, nullptr, nullptr);

        // returns the first cell that takes the tokens
        auto add = [&](llama_seq_id seq_id, llama_pos p0, uint32_t n) {
            std::vector<llama_token>    token(n, 1);
            std::vector<llama_pos>      pos(n);
            std::vector<int32_t>        n_seq_id(n, 1);
            std::vector<llama_seq_id *> seq_ids(n, &seq_id);
            std::iota(pos.begin(), pos.end(), p0);

            llama_ubatch ubatch = {};
            ubatch.n_tokens     = n;
            ubatch.n_seq_tokens = n;
            ubatch.n_seqs       = 1;
            ubatch.n_seqs_unq   = 1;
            ubatch.n_pos        = 1;
            ubatch.token        = token.data();
            ubatch.pos          = pos.data();
            ubatch.n_seq_id     = n_seq_id.data();
            ubatch.seq_id       = seq_ids.data();
            ubatch.seq_id_unq   = &seq_id;

            const auto sinfo = kv.find_slot(ubatch, false);
            GGML_ASSERT(!sinfo.empty());
            kv.apply_ubatch(sinfo, ubatch);

            return sinfo.head();
        };

        // Query a padded prefix out of order, then repeat after another sequence occupies the padding.
        const auto check_mask = [&]() {
            llama_seq_id id = 0;
            llama_seq_id * ids[] = { &id, &id, &id };
            llama_pos pos[] = { 7, 0, 3 };
            llama_ubatch ubatch = {};
            ubatch.n_tokens = ubatch.n_seq_tokens = 3;
            ubatch.n_seqs = ubatch.n_seqs_unq = ubatch.n_pos = 1;
            ubatch.seq_id = ids;
            ubatch.pos = pos;

            ggml_context_ptr ctx(ggml_init({ 4096, nullptr, true }));
            llm_attn_mask mask = {};
            mask.raw = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F16, 32, 3);
            ggml_backend_buffer_ptr buf(ggml_backend_alloc_ctx_tensors_from_buft(ctx.get(), ggml_backend_cpu_buffer_type()));
            GGML_ASSERT(buf);
            ggml_backend_buffer_clear(buf.get(), 0x55);
            kv.set_input_attn_mask(mask, &ubatch, true);
            for (int q = 0; q < 3; ++q) {
                for (int k = 0; k < 32; ++k) {
                    GGML_ASSERT(static_cast<const ggml_fp16_t *>(mask.raw->data)[q*32 + k] == ggml_fp32_to_fp16(k <= pos[q] ? 0.0f : -INFINITY));
                }
            }
        };

        GGML_ASSERT(add(0, 0, 8) == 0);
        check_mask();
        GGML_ASSERT(add(1, 0, 4) == 8);
        check_mask();

        // the tail of sequence 0, the other sequence keeps its cells
        GGML_ASSERT(kv.seq_rm(0, 5, -1));
        GGML_ASSERT(kv.seq_pos_min(0) == 0 && kv.seq_pos_max(0) == 4);
        GGML_ASSERT(kv.seq_pos_min(1) == 0 && kv.seq_pos_max(1) == 3);

        // the next tokens go to the lowest freed cell
        GGML_ASSERT(add(0, 5, 2) == 5);

        // p1 is not part of the range
        GGML_ASSERT(kv.seq_rm(0, -1, 2));
        GGML_ASSERT(kv.seq_pos_min(0) == 2 && kv.seq_pos_max(0) == 6);
        GGML_ASSERT(kv.seq_rm(0, 6, 6));
        GGML_ASSERT(kv.seq_pos_max(0) == 6);

        // freed cells are taken in cell order, so a higher position can sit in a lower cell
        GGML_ASSERT(add(0, 7, 3) == 0);
        GGML_ASSERT(kv.seq_rm(0, 6, -1));
        GGML_ASSERT(add(0, 6, 1) == 0);

        // a cell shared with another sequence stays for that sequence
        kv.seq_cp(0, 1, 5, -1);
        GGML_ASSERT(kv.seq_rm(0, 5, -1));
        GGML_ASSERT(kv.seq_pos_max(0) == 4 && kv.seq_pos_max(1) == 6);

        // every cell of a repeated position is removed
        add(0, 5, 1);
        add(0, 5, 1);
        GGML_ASSERT(kv.seq_rm(0, 5, 6));
        GGML_ASSERT(kv.seq_pos_max(0) == 4);
    }

    // SWA cells shared by several sequences (e.g. after seq_cp in a unified cache) must be reused once they
    // are masked for all of their sequences, otherwise they stay occupied forever
    // ref: https://github.com/ggml-org/llama.cpp/issues/32258
    {
        std::unique_ptr<llama_model> model(llama_model_create(LLM_ARCH_LLAMA, llama_model_default_params()));
        init_model(*model, 1);

        const uint32_t kv_size = 8;
        const uint32_t n_swa   = 4;

        llama_kv_cache kv(*model, false, model->hparams, GGML_TYPE_F16, GGML_TYPE_F16,
                false, false, true, kv_size, 2, n_swa, LLAMA_SWA_TYPE_STANDARD, nullptr, nullptr, nullptr, nullptr);
        GGML_ASSERT(kv.get_size() == kv_size);

        auto add = [&](llama_seq_id seq_id, llama_pos pos) {
            llama_token  token    = 0;
            int32_t      n_seq_id = 1;
            llama_seq_id seq_ids[1] = { seq_id };
            llama_seq_id * seq_id_ptr = seq_ids;
            int32_t      seq_idx[LLAMA_MAX_SEQ];
            int8_t       output   = 1;
            std::fill(seq_idx, seq_idx + LLAMA_MAX_SEQ, -1);
            seq_idx[seq_id] = 0;

            llama_ubatch ubatch = {};
            ubatch.b_equal_seqs = 1;
            ubatch.n_tokens     = 1;
            ubatch.n_seq_tokens = 1;
            ubatch.n_seqs       = 1;
            ubatch.n_seqs_unq   = 1;
            ubatch.n_pos        = 1;
            ubatch.token        = &token;
            ubatch.pos          = &pos;
            ubatch.n_seq_id     = &n_seq_id;
            ubatch.seq_id       = &seq_id_ptr;
            ubatch.seq_id_unq   = seq_ids;
            ubatch.seq_idx      = seq_idx;
            ubatch.output       = &output;

            const auto sinfo = kv.find_slot(ubatch, false);
            if (sinfo.empty()) {
                return false;
            }
            kv.apply_ubatch(sinfo, ubatch);
            return true;
        };

        // shared prefix [0, 1] of seq 0 and seq 1
        GGML_ASSERT(add(0, 0));
        GGML_ASSERT(add(0, 1));
        kv.seq_cp(0, 1, -1, -1);

        // fill the rest of the cache with tokens of each sequence that are still inside the window
        for (llama_pos pos = 2; pos < 5; ++pos) {
            GGML_ASSERT(add(0, pos));
            GGML_ASSERT(add(1, pos));
        }

        // the cache is full and only the shared cells are masked for both sequences
        for (llama_pos pos = 5; pos < 16; ++pos) {
            GGML_ASSERT(add(0, pos));
            GGML_ASSERT(add(1, pos));
            GGML_ASSERT(kv.seq_pos_max(0) == pos && kv.seq_pos_max(1) == pos);
            GGML_ASSERT(kv.seq_pos_min(0) == kv.seq_pos_min(1));
            GGML_ASSERT(kv.seq_pos_max(0) - kv.seq_pos_min(0) + 1 >= (llama_pos) n_swa);
        }
    }

    llama_backend_free();
    return 0;
}
