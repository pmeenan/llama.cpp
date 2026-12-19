#include "models.h"

#include "llama-kv-cache.h"

float llama_model_deepseek2::get_yarn_attn_factor(const llama_cparams & cparams) const {
    // [TAG_DEEPSEEK2_YARN_LOG_MUL_FIX]
    // mscale == mscale_all_dim in the HF configs (yarn_apply_mscale in modeling_deepseek_v2.py), so the cos/sin magnitude cancels out to 1.0
    // ref: https://huggingface.co/deepseek-ai/DeepSeek-V2-Lite-Chat/blob/main/config.json#L42-L43
    const float mscale_all_dims = hparams.rope_yarn_log_mul;
    if (arch != LLM_ARCH_DEEPSEEK2 || cparams.yarn_ext_factor == 0.0f || mscale_all_dims == 0.0f || mscale_all_dims == 1.0f) {
        return llama_model::get_yarn_attn_factor(cparams);
    }

    return 1.0f;
}

void llama_model_deepseek2::load_arch_hparams(llama_model_loader & ml) {
    uint32_t n_vocab = 0;
    ml.get_key(LLM_KV_VOCAB_SIZE, n_vocab, false) || ml.get_arr_n(LLM_KV_TOKENIZER_LIST, n_vocab, false);

    // lite variants include DeepSeek-V2-Lite, GigaChat3-10B-A1.8B, Kanana-2-30B-A3B
    const bool is_lite = (hparams.n_layer() == 27 || hparams.n_layer() == 26 || (hparams.n_layer() == 48 && n_vocab == 128256));

    ml.get_key(LLM_KV_ATTENTION_LAYERNORM_RMS_EPS, hparams.f_norm_rms_eps);
    ml.get_key(LLM_KV_LEADING_DENSE_BLOCK_COUNT,   hparams.n_layer_dense_lead, false);
    if (!is_lite) {
        ml.get_key(LLM_KV_ATTENTION_Q_LORA_RANK, hparams.n_lora_q);
    }
    ml.get_key(LLM_KV_ATTENTION_KV_LORA_RANK,     hparams.n_lora_kv);
    ml.get_key(LLM_KV_ATTENTION_KEY_LENGTH_MLA,   hparams.n_embd_head_k_mla_impl, false);
    ml.get_key(LLM_KV_ATTENTION_VALUE_LENGTH_MLA, hparams.n_embd_head_v_mla_impl, false);
    ml.get_key_or_arr(LLM_KV_EXPERT_FEED_FORWARD_LENGTH, hparams.n_ff_exp_arr, hparams.n_layer_all);
    ml.get_key(LLM_KV_EXPERT_SHARED_COUNT,        hparams.n_expert_shared);
    ml.get_key(LLM_KV_EXPERT_WEIGHTS_SCALE,       hparams.expert_weights_scale, false);
    ml.get_key(LLM_KV_EXPERT_WEIGHTS_NORM,        hparams.expert_weights_norm, false);
    ml.get_key(LLM_KV_EXPERT_GATING_FUNC,         hparams.expert_gating_func, false);
    if (hparams.expert_gating_func == LLAMA_EXPERT_GATING_FUNC_TYPE_NONE) {
        // for compatibility with existing DeepSeek V2 and V2.5 GGUFs
        // that have no expert_gating_func model parameter set
        if ((hparams.n_layer() == 47 || hparams.n_layer() == 48) && n_vocab == 154880) {
            // GLM 4.7 Lite
            hparams.expert_gating_func = LLAMA_EXPERT_GATING_FUNC_TYPE_SIGMOID;
        } else {
            hparams.expert_gating_func = LLAMA_EXPERT_GATING_FUNC_TYPE_SOFTMAX;
        }
    }

    if (ml.get_key(LLM_KV_ROPE_SCALING_YARN_LOG_MUL, hparams.rope_yarn_log_mul, false)) {
        // [TAG_DEEPSEEK2_YARN_LOG_MUL_FIX]
        // cancel the factor from the convert script
        hparams.rope_yarn_log_mul /= 0.1f;
    }

    // (optional) temperature tuning - used by mistral-large
    ml.get_key(LLM_KV_ATTENTION_TEMPERATURE_SCALE,  hparams.f_attn_temp_scale,       false);
    ml.get_key(LLM_KV_ATTENTION_TEMPERATURE_LENGTH, hparams.n_attn_temp_floor_scale, false); // FIXME why not use temperature_length?

    hparams.f_attn_temp_offset = 0.0f;

    switch (hparams.n_layer()) {
        case 27: type = LLM_TYPE_16B; break;
        case 47: type = LLM_TYPE_30B_A3B; break;
        case 60: type = LLM_TYPE_236B; break;
        case 61: type = LLM_TYPE_671B; break;
        default: type = LLM_TYPE_UNKNOWN;
    }
}

void llama_model_deepseek2::load_arch_tensors(llama_model_loader & ml) {
    LLAMA_LOAD_LOCALS;
    const int64_t n_expert_shared = hparams.n_expert_shared;

    const auto nf = nextn_flags(ml);
    const int trunk_flags = nf.trunk;
    const int mtp_flags   = nf.mtp;

    const bool is_mla = hparams.is_mla();

    // note: these are the actual head sizes you get when treating as MHA or after "decompression" using wv_b for MLA
    const int64_t n_embd_head_k_mla = hparams.n_embd_head_k_mla();
    const int64_t n_embd_head_v_mla = hparams.n_embd_head_v_mla();

    const int64_t n_embd_head_qk_rope = hparams.n_rot();
    const int64_t n_embd_head_qk_nope = n_embd_head_k_mla - n_embd_head_qk_rope;
    GGML_ASSERT(n_embd_head_qk_nope >= 1);

    const int64_t q_lora_rank  = hparams.n_lora_q;
    const int64_t kv_lora_rank = hparams.n_lora_kv;

    const int64_t n_ff_exp        = hparams.n_ff_exp();

    tok_embd = create_tensor(tn(LLM_TENSOR_TOKEN_EMBD, "weight"), {n_embd, n_vocab}, 0);

    // output
    output_norm = create_tensor(tn(LLM_TENSOR_OUTPUT_NORM, "weight"), {n_embd}, 0);
    // try to load output.weight, if not found, use token_embd (tied embeddings)
    output      = create_tensor(tn(LLM_TENSOR_OUTPUT,      "weight"), {n_embd, n_vocab}, TENSOR_NOT_REQUIRED);
    if (!output) {
        output = create_tensor(tn(LLM_TENSOR_TOKEN_EMBD, "weight"), {n_embd, n_vocab}, TENSOR_DUPLICATED);
    }

    for (int i = 0; i < n_layer_all; ++i) {
        auto & layer = layers[i];
        const int flags = i < n_layer ? trunk_flags : mtp_flags;

        layer.attn_norm = create_tensor(tn(LLM_TENSOR_ATTN_NORM, "weight", i), {n_embd}, flags);
        if (q_lora_rank > 0) {
            layer.attn_q_a_norm = create_tensor(tn(LLM_TENSOR_ATTN_Q_A_NORM, "weight", i), {q_lora_rank}, flags);
        }

        layer.attn_kv_a_norm = create_tensor(tn(LLM_TENSOR_ATTN_KV_A_NORM, "weight", i), {kv_lora_rank}, flags);

        if (q_lora_rank > 0) {
            layer.wq_a = create_tensor(tn(LLM_TENSOR_ATTN_Q_A, "weight", i), {n_embd, q_lora_rank}, flags);
            layer.wq_b = create_tensor(tn(LLM_TENSOR_ATTN_Q_B, "weight", i), {q_lora_rank, n_head * n_embd_head_k_mla}, flags);
        } else {
            layer.wq = create_tensor(tn(LLM_TENSOR_ATTN_Q, "weight", i), {n_embd, n_head * n_embd_head_k_mla}, flags);
        }

        layer.wkv_a_mqa = create_tensor(tn(LLM_TENSOR_ATTN_KV_A_MQA, "weight", i), {n_embd, kv_lora_rank + n_embd_head_qk_rope}, flags);

        // note: only old legacy GGUF files will have the unsplit wkv_b tensor in
        if (is_mla) {
            layer.wk_b = create_tensor(tn(LLM_TENSOR_ATTN_K_B, "weight", i), {n_embd_head_qk_nope, kv_lora_rank, n_head}, flags);
            layer.wv_b = create_tensor(tn(LLM_TENSOR_ATTN_V_B, "weight", i), {kv_lora_rank, n_embd_head_v_mla, n_head}, flags);
        } else {
            layer.wkv_b = create_tensor(tn(LLM_TENSOR_ATTN_KV_B, "weight", i), {kv_lora_rank, n_head * (n_embd_head_qk_nope + n_embd_head_v_mla)}, flags);
        }

        layer.wo = create_tensor(tn(LLM_TENSOR_ATTN_OUT, "weight", i), {n_head * n_embd_head_v_mla, n_embd}, flags);

        layer.ffn_norm = create_tensor(tn(LLM_TENSOR_FFN_NORM, "weight", i), {n_embd}, flags);

        if (i < (int) hparams.n_layer_dense_lead) {
            layer.ffn_gate = create_tensor(tn(LLM_TENSOR_FFN_GATE, "weight", i), {n_embd,   n_ff}, flags);
            layer.ffn_down = create_tensor(tn(LLM_TENSOR_FFN_DOWN, "weight", i), {  n_ff, n_embd}, flags);
            layer.ffn_up   = create_tensor(tn(LLM_TENSOR_FFN_UP,   "weight", i), {n_embd,   n_ff}, flags);
        } else {
            layer.ffn_gate_inp = create_tensor(tn(LLM_TENSOR_FFN_GATE_INP, "weight", i), {n_embd, n_expert}, flags);
            layer.ffn_exp_probs_b = create_tensor(tn(LLM_TENSOR_FFN_EXP_PROBS_B, "bias", i), {n_expert}, TENSOR_NOT_REQUIRED | flags);

            if (n_expert == 0) {
                throw std::runtime_error("n_expert must be > 0");
            }
            if (n_expert_used == 0) {
                throw std::runtime_error("n_expert_used must be > 0");
            }

            // MoE branch
            layer.ffn_down_exps = create_tensor(tn(LLM_TENSOR_FFN_DOWN_EXPS, "weight", i), {n_ff_exp,   n_embd, n_expert}, flags);
            create_tensor_gate_up_exps(layer, i, n_embd, n_ff_exp, n_expert, flags);

            // Shared expert branch
            layer.ffn_gate_shexp = create_tensor(tn(LLM_TENSOR_FFN_GATE_SHEXP, "weight", i), {n_embd, n_ff_exp * n_expert_shared}, flags);
            layer.ffn_down_shexp = create_tensor(tn(LLM_TENSOR_FFN_DOWN_SHEXP, "weight", i), {        n_ff_exp * n_expert_shared, n_embd}, flags);
            layer.ffn_up_shexp   = create_tensor(tn(LLM_TENSOR_FFN_UP_SHEXP,   "weight", i), {n_embd, n_ff_exp * n_expert_shared}, flags);
        }

        // NextN/MTP tensors
        if (i >= n_layer) {
            layer.nextn.eh_proj          = create_tensor(tn(LLM_TENSOR_NEXTN_EH_PROJ, "weight", i), { 2 * n_embd, n_embd }, mtp_flags);
            layer.nextn.enorm            = create_tensor(tn(LLM_TENSOR_NEXTN_ENORM, "weight", i), { n_embd }, mtp_flags);
            layer.nextn.hnorm            = create_tensor(tn(LLM_TENSOR_NEXTN_HNORM, "weight", i), { n_embd }, mtp_flags);
            layer.nextn.embed_tokens     = create_tensor(tn(LLM_TENSOR_NEXTN_EMBED_TOKENS, "weight", i), { n_embd, n_vocab }, TENSOR_NOT_REQUIRED | flags);
            layer.nextn.shared_head_head = create_tensor(tn(LLM_TENSOR_NEXTN_SHARED_HEAD_HEAD, "weight", i), { n_embd, n_vocab }, TENSOR_NOT_REQUIRED | flags);
            layer.nextn.shared_head_norm = create_tensor(tn(LLM_TENSOR_NEXTN_SHARED_HEAD_NORM, "weight", i), { n_embd }, TENSOR_NOT_REQUIRED | flags);
        }
    }
}

std::unique_ptr<llm_graph_context> llama_model_deepseek2::build_arch_graph(const llm_graph_params & params) const {
    if (params.gtype == LLM_GRAPH_TYPE_DECODER_MTP) {
        return std::make_unique<graph_mtp>(params);
    }
    return std::make_unique<graph>(params);
}

llama_model_deepseek2::graph_mtp::graph_mtp(const llm_graph_params & params) :
    llm_graph_context(params) {
    GGML_ASSERT(hparams.n_layer_nextn > 0 && "GLM4 MTP requires n_layer_nextn > 0");
    GGML_ASSERT(hparams.n_layer_nextn == 1 && "GLM4 MTP currently only supports a single MTP block");
    GGML_ASSERT(hparams.is_mla() && "GLM4 MTP requires MLA");
    GGML_ASSERT(hparams.f_attn_temp_scale == 0.0f && "GLM4 MTP does not support attention temperature scaling");

    // The appended MTP block is stored immediately after the main decoder layers.
    const int il = hparams.n_layer();
    const auto & layer = model.layers[il];

    GGML_ASSERT(layer.nextn.eh_proj && "MTP block missing nextn.eh_proj");
    GGML_ASSERT(layer.nextn.enorm   && "MTP block missing nextn.enorm");
    GGML_ASSERT(layer.nextn.hnorm   && "MTP block missing nextn.hnorm");

    GGML_ASSERT((uint32_t) il >= hparams.n_layer_dense_lead && "GLM4 MTP block expected to use MoE FFN");

    const int64_t n_embd_head_k_mla   = hparams.n_embd_head_k_mla();
    const int64_t n_embd_head_qk_rope = hparams.n_rot();
    const int64_t n_embd_head_qk_nope = n_embd_head_k_mla - n_embd_head_qk_rope;
    const int64_t kv_lora_rank        = hparams.n_lora_kv;

    GGML_ASSERT(n_embd_head_qk_nope >= 1);
    GGML_ASSERT(hparams.n_lora_q > 0);
    GGML_ASSERT(layer.wq_a);
    GGML_ASSERT(layer.attn_q_a_norm);
    GGML_ASSERT(layer.wq_b);
    GGML_ASSERT(layer.wkv_a_mqa);
    GGML_ASSERT(layer.attn_kv_a_norm);
    GGML_ASSERT(layer.wk_b);

    const bool has_split_exps =
            layer.ffn_up_exps   != nullptr &&
            layer.ffn_gate_exps != nullptr;

    const bool has_fused_exps = layer.ffn_gate_up_exps != nullptr;

    GGML_ASSERT(has_split_exps || has_fused_exps);
    GGML_ASSERT(layer.ffn_norm);
    GGML_ASSERT(layer.ffn_gate_inp);
    GGML_ASSERT(layer.ffn_down_exps);
    GGML_ASSERT(layer.ffn_gate_shexp);
    GGML_ASSERT(layer.ffn_down_shexp);
    GGML_ASSERT(layer.ffn_up_shexp);

    auto inp = std::make_unique<llm_graph_input_embd_h>(hparams.n_embd_inp(), hparams.n_embd);

    inp->tokens = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, n_tokens);
    ggml_set_input(inp->tokens);

    inp->embd = ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, hparams.n_embd_inp(), n_tokens);
    ggml_set_input(inp->embd);

    ggml_tensor * tok_embd;
    ASSERT_EMBD_OR_TOKEN(ubatch);
    if (ubatch.token) {
        ggml_tensor * tok_embd_w = layer.nextn.embed_tokens
                ? layer.nextn.embed_tokens
                : model.tok_embd;

        tok_embd = ggml_get_rows(ctx0, tok_embd_w, inp->tokens);
    } else {
        tok_embd = inp->embd;
    }
    cb(tok_embd, "mtp_tok_embd", il);

    inp->h = build_inp_embd_state(inp.get(), hparams.n_embd);

    ggml_tensor * h_embd = inp->h;

    res->add_input(std::move(inp));

    ggml_tensor * inp_pos     = build_inp_pos();
    ggml_tensor * inp_out_ids = build_inp_out_ids();

    auto * inp_attn_k = build_attn_inp_k();

    ggml_tensor * h_norm = build_norm(h_embd, layer.nextn.hnorm, nullptr, LLM_NORM_RMS, il);
    cb(h_norm, "mtp_hnorm", il);

    ggml_tensor * e_norm = build_norm(tok_embd, layer.nextn.enorm, nullptr, LLM_NORM_RMS, il);
    cb(e_norm, "mtp_enorm", il);

    ggml_tensor * concat = ggml_concat(ctx0, e_norm, h_norm, 0);
    cb(concat, "mtp_concat", il);

    ggml_tensor * cur = build_lora_mm(layer.nextn.eh_proj, concat);
    cb(cur, "mtp_eh_proj", il);

    ggml_tensor * inpSA = cur;

    cur = build_norm(cur, layer.attn_norm, nullptr, LLM_NORM_RMS, il);
    cb(cur, "mtp_attn_norm", il);

    ggml_tensor * q = build_lora_mm(layer.wq_a, cur);
    cb(q, "mtp_q_a", il);

    q = build_norm(q, layer.attn_q_a_norm, nullptr, LLM_NORM_RMS, il);
    cb(q, "mtp_q_a_norm", il);

    q = build_lora_mm(layer.wq_b, q);
    cb(q, "mtp_q_b", il);

    ggml_tensor * q_nope =
        ggml_view_3d(ctx0, q, n_embd_head_qk_nope, n_head, n_tokens,
                ggml_row_size(q->type, n_embd_head_k_mla),
                ggml_row_size(q->type, n_embd_head_k_mla) * n_head, 0);
    cb(q_nope, "mtp_q_nope", il);

    ggml_tensor * q_pe =
        ggml_view_3d(ctx0, q, n_embd_head_qk_rope, n_head, n_tokens,
                ggml_row_size(q->type, n_embd_head_k_mla),
                ggml_row_size(q->type, n_embd_head_k_mla) * n_head,
                ggml_row_size(q->type, n_embd_head_qk_nope));
    cb(q_pe, "mtp_q_pe", il);

    ggml_tensor * kv_cmpr_pe = build_lora_mm(layer.wkv_a_mqa, cur);
    cb(kv_cmpr_pe, "mtp_kv_cmpr_pe", il);

    ggml_tensor * kv_cmpr =
        ggml_view_2d(ctx0, kv_cmpr_pe, kv_lora_rank, n_tokens,
                ggml_row_size(kv_cmpr_pe->type, kv_lora_rank + n_embd_head_qk_rope), 0);
    cb(kv_cmpr, "mtp_kv_cmpr", il);

    ggml_tensor * k_pe =
        ggml_view_3d(ctx0, kv_cmpr_pe, n_embd_head_qk_rope, 1, n_tokens,
                ggml_row_size(kv_cmpr_pe->type, kv_lora_rank + n_embd_head_qk_rope),
                ggml_row_size(kv_cmpr_pe->type, kv_lora_rank + n_embd_head_qk_rope),
                ggml_row_size(kv_cmpr_pe->type, kv_lora_rank));
    cb(k_pe, "mtp_k_pe", il);

    kv_cmpr = build_norm(kv_cmpr, layer.attn_kv_a_norm, nullptr, LLM_NORM_RMS, il);
    cb(kv_cmpr, "mtp_kv_cmpr_norm", il);

    GGML_ASSERT(ext_factor >= 0.0f);

    const float attn_factor_org =
            attn_factor * (1.0f + 0.1f * logf(1.0f / freq_scale));

    const float mscale =
            attn_factor_org * (1.0f + 0.1f * hparams.rope_yarn_log_mul * logf(1.0f / freq_scale));

    const float kq_scale =
            1.0f * mscale * mscale / sqrtf(float(n_embd_head_k_mla));

    q_pe = build_rope(q_pe, inp_pos, il);
    cb(q_pe, "mtp_q_pe_rope", il);

    k_pe = build_rope(k_pe, inp_pos, il);
    cb(k_pe, "mtp_k_pe_rope", il);

    q_nope = ggml_permute(ctx0, q_nope, 0, 2, 1, 3);
    cb(q_nope, "mtp_q_nope_perm", il);

    ggml_tensor * q_nope_absorbed = build_lora_mm(layer.wk_b, q_nope);
    cb(q_nope_absorbed, "mtp_q_nope_absorbed", il);

    q_nope_absorbed = ggml_permute(ctx0, q_nope_absorbed, 0, 2, 1, 3);
    cb(q_nope_absorbed, "mtp_q_nope_absorbed_perm", il);

    ggml_tensor * Qcur = ggml_concat(ctx0, q_nope_absorbed, q_pe, 0);
    cb(Qcur, "mtp_Qcur", il);

    kv_cmpr = ggml_reshape_3d(ctx0, kv_cmpr, hparams.n_lora_kv, 1, n_tokens);
    cb(kv_cmpr, "mtp_kv_cmpr_reshape", il);

    ggml_tensor * Kcur = ggml_concat(ctx0, kv_cmpr, k_pe, 0);
    cb(Kcur, "mtp_Kcur", il);

    ggml_tensor * Vcur = kv_cmpr;
    cb(Vcur, "mtp_Vcur", il);

    cur = build_attn(inp_attn_k,
            layer.wo, nullptr,
            Qcur, Kcur, Vcur, nullptr, nullptr, layer.wv_b, kq_scale, il);
    cb(cur, "mtp_attn_out", il);

    ggml_tensor * ffn_inp = ggml_add(ctx0, cur, inpSA);
    cb(ffn_inp, "mtp_ffn_inp", il);

    cur = build_norm(ffn_inp, layer.ffn_norm, nullptr, LLM_NORM_RMS, il);
    cb(cur, "mtp_ffn_norm", il);

    ggml_tensor * moe_out = build_moe_ffn(cur,
            layer.ffn_gate_inp,
            layer.ffn_up_exps,
            layer.ffn_gate_exps,
            layer.ffn_down_exps,
            layer.ffn_exp_probs_b,
            n_expert, n_expert_used,
            LLM_FFN_SILU, hparams.expert_weights_norm,
            hparams.expert_weights_scale,
            (llama_expert_gating_func_type) hparams.expert_gating_func,
            il,
            nullptr,
            layer.ffn_gate_up_exps);
    cb(moe_out, "mtp_ffn_moe_out", il);

    ggml_tensor * ffn_shexp = build_ffn(cur,
            layer.ffn_up_shexp, nullptr,
            layer.ffn_gate_shexp, nullptr,
            layer.ffn_down_shexp, nullptr,
            nullptr, LLM_FFN_SILU, LLM_FFN_PAR, il);
    cb(ffn_shexp, "mtp_ffn_shexp", il);

    cur = ggml_add(ctx0, moe_out, ffn_shexp);
    cb(cur, "mtp_ffn_out", il);

    cur = ggml_add(ctx0, cur, ffn_inp);
    cb(cur, "mtp_post_ffn", il);

    ggml_tensor * head_norm_w = layer.nextn.shared_head_norm
            ? layer.nextn.shared_head_norm
            : model.output_norm;
    GGML_ASSERT(head_norm_w && "GLM4 MTP: missing both nextn.shared_head_norm and output_norm");

    cur = build_norm(cur, head_norm_w, nullptr, LLM_NORM_RMS, -1);
    cb(cur, "h_nextn", -1);
    res->t_h_nextn = cur;

    if (inp_out_ids) {
        cur = ggml_get_rows(ctx0, cur, inp_out_ids);
    }
    cb(cur, "mtp_shared_head_norm", -1);

    ggml_tensor * head_w = layer.nextn.shared_head_head
            ? layer.nextn.shared_head_head
            : model.output;

    GGML_ASSERT(head_w && "GLM4 MTP: missing LM head (nextn.shared_head_head or model.output)");

    cur = build_lora_mm(head_w, cur);
    cb(cur, "result_output", -1);

    res->t_logits = cur;
}

llama_model_deepseek2::graph::graph(const llm_graph_params & params) :
    llm_graph_context(params) {
    // lite variants include DeepSeek-V2-Lite, GigaChat3-10B-A1.8B
    bool is_ocr = model.arch == LLM_ARCH_DEEPSEEK2OCR;

    const bool is_mla = hparams.is_mla();

    // note: these are the actual head sizes you get when treating as MHA or after "decompression" using wv_b for MLA
    const int64_t n_embd_head_k = hparams.n_embd_head_k_mla();
    const int64_t n_embd_head_v = hparams.n_embd_head_v_mla();

    const int64_t n_embd_head_qk_rope = hparams.n_rot();
    const int64_t n_embd_head_qk_nope = n_embd_head_k - n_embd_head_qk_rope;

    const uint32_t kv_lora_rank = hparams.n_lora_kv;

    // We have to pre-scale kq_scale and attn_factor to make the YaRN RoPE work correctly.
    // See https://github.com/ggml-org/llama.cpp/discussions/7416 for detailed explanation.
    // And also: https://github.com/ggml-org/llama.cpp/pull/17945 [TAG_DEEPSEEK2_YARN_LOG_MUL_FIX]

    // first cancel the adjustment from llama_hparams::yarn_attn_factor_adjust to get the original attn_factor
    GGML_ASSERT(ext_factor >= 0.0f);
    const float attn_factor_org = attn_factor * (1.0f + 0.1f * logf(1.0f / freq_scale));

    // use the original attn_factor to pre-scale the kq_scale
    const float mscale   = attn_factor_org * (1.0f + 0.1f * hparams.rope_yarn_log_mul * logf(1.0f / freq_scale));
    const float kq_scale = 1.0f * mscale * mscale / sqrtf(float(n_embd_head_k));

    ggml_tensor * cur;
    ggml_tensor * inpL;

    // {n_embd, n_tokens}
    inpL = build_inp_embd(model.tok_embd);

    // (optional) temperature tuning - used by mistral-large
    ggml_tensor * inp_attn_scale = nullptr;
    if (hparams.f_attn_temp_scale != 0.0f) {
        inp_attn_scale = build_inp_attn_scale();
    }

    // inp_pos - contains the positions
    ggml_tensor * inp_pos = build_inp_pos();

    auto * inp_attn_kv = !is_mla ? build_attn_inp_kv() : nullptr;
    auto * inp_attn_k  =  is_mla ? build_attn_inp_k()  : nullptr;

    // Expand one complete prompt of at least 256 tokens so wk_b materialization pays off. Keep the latent cache for decode.
    const bool expand_prompt = is_mla && cparams.flash_attn && cparams.offload_kqv && !cparams.training &&
            !inp_attn_scale && !hdmd && loras->empty() && n_tokens >= 256 &&
            n_embd_head_qk_rope > 0 && n_embd_head_qk_nope > 0 &&
            n_embd_head_k == n_embd_head_v && n_embd_head_k == 256 &&
            n_embd_head_qk_nope + n_embd_head_v < 2LL * kv_lora_rank &&
            n_head > 0 && n_head <= INT32_MAX / 4 / n_embd_head_k / n_tokens &&
            inp_attn_k->self_attn_mask.raw->ne[0] == n_tokens &&
            inp_attn_k->self_attn_mask.raw->ne[3] == 1 && !inp_attn_k->self_attn_mask.rows;

    const auto can_expand = [&](const ggml_tensor * w) {
        return w && (w->type == GGML_TYPE_Q8_0 || w->type == GGML_TYPE_MXFP4 || w->type == GGML_TYPE_F16) &&
                ggml_is_contiguous(w) && w->ne[0] > 0 && w->ne[1] > 0 &&
                w->ne[0] <= INT32_MAX / 4 / n_head / w->ne[1] && w->ne[0] * w->ne[1] % 256 == 0 &&
                !get_weight_scale(w) && !get_input_scale(w) &&
                !prec_policy.prec_acc.count(w) && !prec_policy.prec_src1.count(w);
    };

    const bool need_final_inp = (size_t) n_layer < cparams.embeddings_layer_inp.size() && cparams.embeddings_layer_inp[n_layer];
    const bool final_state_only = n_outputs == 0 && !cparams.embeddings && !cparams.embeddings_nextn &&
            !need_final_inp && !cparams.training && n_layer >= 2 && !inp_attn_scale;
    ggml_tensor * inp_out_ids = final_state_only ? nullptr : build_inp_out_ids();

    for (int il = 0; il < n_layer; ++il) {
        ggml_tensor * inpSA = inpL;

        // norm
        cur = build_norm(inpL, model.layers[il].attn_norm, NULL, LLM_NORM_RMS, il);
        cb(cur, "attn_norm", il);

        const bool state_only = final_state_only && il == n_layer - 1;

        // self_attention
        if (is_ocr) {
            const int n_embed_head = hparams.n_embd / hparams.n_head();
            GGML_ASSERT(n_embed_head == n_embd_head_k && n_embed_head == n_embd_head_v);

            if (state_only) {
                ggml_tensor * Kcur;
                ggml_tensor * Vcur;
                if (model.layers[il].wqkv) {
                    auto qkv = build_qkv(model.layers[il], cur, n_embed_head, n_head, n_head, il);
                    Kcur = qkv.k;
                    Vcur = qkv.v;
                } else {
                    Kcur = build_lora_mm(model.layers[il].wk, cur);
                    if (model.layers[il].wk_b) {
                        Kcur = ggml_add(ctx0, Kcur, model.layers[il].wk_b);
                    }
                    if (hparams.f_clamp_kqv > 0.0f) {
                        Kcur = ggml_clamp(ctx0, Kcur, -hparams.f_clamp_kqv, hparams.f_clamp_kqv);
                    }
                    Kcur = ggml_reshape_3d(ctx0, Kcur, n_embed_head, n_head, n_tokens);
                    Vcur = build_lora_mm(model.layers[il].wv, cur);
                    if (model.layers[il].wv_b) {
                        Vcur = ggml_add(ctx0, Vcur, model.layers[il].wv_b);
                    }
                    if (hparams.f_clamp_kqv > 0.0f) {
                        Vcur = ggml_clamp(ctx0, Vcur, -hparams.f_clamp_kqv, hparams.f_clamp_kqv);
                    }
                    Vcur = ggml_reshape_3d(ctx0, Vcur, n_embed_head, n_head, n_tokens);
                }
                cb(Kcur, "k", il);
                cb(Vcur, "v", il);

                GGML_ASSERT(fabs(freq_base - 10000.0) < 1e-4);
                Kcur = build_rope(Kcur, inp_pos, il);
                cb(Kcur, "k_pe", il);

                if (inp_attn_kv->self_k_rot[il]) {
                    Kcur = llama_mul_mat_hadamard(ctx0, Kcur, inp_attn_kv->self_k_rot[il]);
                }
                if (inp_attn_kv->self_v_rot[il]) {
                    Vcur = llama_mul_mat_hadamard(ctx0, Vcur, inp_attn_kv->self_v_rot[il]);
                }
                const auto * mctx_cur = inp_attn_kv->mctx;
                if (ggml_tensor * scale = mctx_cur->get_k_scale(il)) {
                    Kcur = ggml_div(ctx0, Kcur, scale);
                }
                if (ggml_tensor * scale = mctx_cur->get_v_scale(il)) {
                    Vcur = ggml_div(ctx0, Vcur, scale);
                }
                ggml_build_forward_expand(gf, Vcur);
                ggml_build_forward_expand(gf, Kcur);
                ggml_build_forward_expand(gf, mctx_cur->cpy_k(ctx0, Kcur, inp_attn_kv->get_k_idxs(), il));
                ggml_build_forward_expand(gf, mctx_cur->cpy_v(ctx0, Vcur, inp_attn_kv->get_v_idxs(), il));
                break;
            }

            auto [Qcur, Kcur, Vcur] = build_qkv(model.layers[il], cur,
                    n_embed_head, n_head, n_head, il);
            cb(Qcur, "q", il);
            cb(Kcur, "k", il);
            cb(Vcur, "v", il);

            GGML_ASSERT(fabs(freq_base - 10000.0) < 1e-4);
            Qcur = build_rope(Qcur, inp_pos, il);
            Kcur = build_rope(Kcur, inp_pos, il);
            cb(Qcur, "q_pe", il);
            cb(Kcur, "k_pe", il);

            cur = build_attn(inp_attn_kv,
                        model.layers[il].wo, NULL,
                        Qcur, Kcur, Vcur, nullptr, nullptr, nullptr, kq_scale, il);
            cb(cur, "attn_out", il);
        }
        else {
            ggml_tensor * q = NULL;

            const bool is_lite = model.layers[il].wq;

            if (!state_only) {
                if (!is_lite) {
                    q = build_lora_mm(model.layers[il].wq_a, cur);
                    cb(q, "q", il);

                    q = build_norm(q, model.layers[il].attn_q_a_norm, nullptr, LLM_NORM_RMS, il);
                    cb(q, "q", il);

                    q = build_lora_mm(model.layers[il].wq_b, q);
                    cb(q, "q", il);
                } else {
                    q = build_lora_mm(model.layers[il].wq, cur);
                    cb(q, "q", il);
                }
                // {n_embd_head_k, n_head, n_tokens}
                q = ggml_reshape_3d(ctx0, q, n_embd_head_k, n_head, n_tokens);
                cb(q, "q", il);
            }

            ggml_tensor * kv_cmpr_pe = build_lora_mm(model.layers[il].wkv_a_mqa, cur);
            cb(kv_cmpr_pe, "kv_cmpr_pe", il);

            // split into {kv_lora_rank, n_tokens}
            ggml_tensor * kv_cmpr =
                ggml_view_2d(ctx0, kv_cmpr_pe, kv_lora_rank, n_tokens,
                             ggml_row_size(kv_cmpr_pe->type, kv_lora_rank + n_embd_head_qk_rope), 0);
            cb(kv_cmpr, "kv_cmpr", il);

            // and {n_embd_head_qk_rope, 1, n_tokens}
            ggml_tensor * k_pe = ggml_view_3d(ctx0, kv_cmpr_pe, n_embd_head_qk_rope, 1, n_tokens,
                                              ggml_row_size(kv_cmpr_pe->type, kv_lora_rank + n_embd_head_qk_rope),
                                              ggml_row_size(kv_cmpr_pe->type, kv_lora_rank + n_embd_head_qk_rope),
                                              ggml_row_size(kv_cmpr_pe->type, kv_lora_rank));
            cb(k_pe, "k_pe", il);

            k_pe = build_rope(k_pe, inp_pos, il);
            cb(k_pe, "k_pe", il);

            kv_cmpr = build_norm(kv_cmpr, model.layers[il].attn_kv_a_norm, nullptr, LLM_NORM_RMS, il);
            cb(kv_cmpr, "kv_cmpr", il);

            if (state_only) {
                if (is_mla) {
                    kv_cmpr = ggml_reshape_3d(ctx0, kv_cmpr, kv_lora_rank, 1, n_tokens);
                    cb(kv_cmpr, "kv_cmpr_reshape", il);
                    ggml_tensor * Kcur = ggml_concat(ctx0, kv_cmpr, k_pe, 0);
                    cb(Kcur, "Kcur", il);
                    ggml_build_forward_expand(gf, Kcur);
                    ggml_build_forward_expand(gf, inp_attn_k->mctx->cpy_k(ctx0, Kcur, inp_attn_k->get_k_idxs(), il));
                } else {
                    ggml_tensor * kv = build_lora_mm(model.layers[il].wkv_b, kv_cmpr);
                    cb(kv, "kv", il);

                    ggml_tensor * k_nope =
                        ggml_view_3d(ctx0, kv, n_embd_head_qk_nope, n_head, n_tokens,
                                     ggml_row_size(kv->type, n_embd_head_qk_nope + n_embd_head_v),
                                     ggml_row_size(kv->type, n_embd_head_qk_nope + n_embd_head_v) * n_head, 0);
                    ggml_tensor * Vcur = ggml_view_3d(ctx0, kv, n_embd_head_v, n_head, n_tokens,
                                                      ggml_row_size(kv->type, n_embd_head_qk_nope + n_embd_head_v),
                                                      ggml_row_size(kv->type, n_embd_head_qk_nope + n_embd_head_v) * n_head,
                                                      ggml_row_size(kv->type, n_embd_head_qk_nope));
                    Vcur = ggml_cont(ctx0, Vcur);
                    ggml_tensor * Kcur = ggml_concat(ctx0, k_nope,
                            ggml_repeat_4d(ctx0, k_pe, n_embd_head_qk_rope, n_head, n_tokens, 1), 0);
                    cb(Kcur, "Kcur", il);
                    cb(Vcur, "Vcur_cont", il);

                    if (inp_attn_kv->self_k_rot[il]) {
                        Kcur = llama_mul_mat_hadamard(ctx0, Kcur, inp_attn_kv->self_k_rot[il]);
                    }
                    if (inp_attn_kv->self_v_rot[il]) {
                        Vcur = llama_mul_mat_hadamard(ctx0, Vcur, inp_attn_kv->self_v_rot[il]);
                    }
                    const auto * mctx_cur = inp_attn_kv->mctx;
                    if (ggml_tensor * scale = mctx_cur->get_k_scale(il)) {
                        Kcur = ggml_div(ctx0, Kcur, scale);
                    }
                    if (ggml_tensor * scale = mctx_cur->get_v_scale(il)) {
                        Vcur = ggml_div(ctx0, Vcur, scale);
                    }
                    ggml_build_forward_expand(gf, Vcur);
                    ggml_build_forward_expand(gf, Kcur);
                    ggml_build_forward_expand(gf, mctx_cur->cpy_k(ctx0, Kcur, inp_attn_kv->get_k_idxs(), il));
                    ggml_build_forward_expand(gf, mctx_cur->cpy_v(ctx0, Vcur, inp_attn_kv->get_v_idxs(), il));
                }
                break;
            }

            const auto & layer = model.layers[il];
            // Keep early MXFP4 layers absorbed; expanding them flips early MoE routes on long runs.
            const bool keep_absorbed = layer.wk_b && layer.wk_b->type == GGML_TYPE_MXFP4 &&
                    uint64_t(il) <= uint64_t(hparams.n_layer_dense_lead) + 1;
            ggml_backend_dev_t layer_dev = expand_prompt && !keep_absorbed ? model.dev_layer(il) : nullptr;
            const auto dev = layer_dev ? ggml_backend_dev_type(layer_dev) : GGML_BACKEND_DEVICE_TYPE_CPU;
            ggml_tensor * cache = expand_prompt && !keep_absorbed && can_expand(layer.wk_b) && can_expand(layer.wv_b) &&
                    (dev == GGML_BACKEND_DEVICE_TYPE_GPU || dev == GGML_BACKEND_DEVICE_TYPE_IGPU) ?
                    inp_attn_k->mctx->get_k(ctx0, il) : nullptr;
            if (cache && cache->type == GGML_TYPE_F16 && cache->ne[1] == 1 && cache->ne[3] == 1) {
                ggml_tensor * Qcur = ggml_rope_set_offset(build_rope(q, inp_pos, il), n_embd_head_qk_nope);
                ggml_tensor * Kcur = ggml_concat(ctx0, ggml_reshape_3d(ctx0, kv_cmpr, kv_lora_rank, 1, n_tokens), k_pe, 0);
                ggml_build_forward_expand(gf, Qcur);
                ggml_build_forward_expand(gf, inp_attn_k->mctx->cpy_k(ctx0, Kcur, inp_attn_k->get_k_idxs(), il));

                // Read the stored rows in mask order, including any permutation by the cache.
                ggml_tensor * latent = ggml_view_2d(ctx0, cache, kv_lora_rank, n_tokens, cache->nb[2], 0);
                latent = ggml_cast(ctx0, latent, GGML_TYPE_F32);
                ggml_tensor * rope = ggml_view_3d(ctx0, cache, n_embd_head_qk_rope, 1, n_tokens,
                        cache->nb[1], cache->nb[2], ggml_row_size(cache->type, kv_lora_rank));

                // GET_ROWS decodes a full head at a time, so even a short MXFP4 row covers full super-blocks.
                // Decode MXFP4 wk_b to lossless BF16 when the layer backend supports it; keep Q8_0 in F16.
                ggml_tensor * wk = nullptr;
                if (layer.wk_b->type == GGML_TYPE_F16) {
                    wk = ggml_cont(ctx0, ggml_transpose(ctx0, layer.wk_b));
                    wk = ggml_reshape_2d(ctx0, wk, kv_lora_rank, n_embd_head_qk_nope * n_head);
                } else {
                    ggml_tensor * ids = ggml_cast(ctx0, ggml_arange(ctx0, 0, (float) n_head, 1), GGML_TYPE_I32);
                    ggml_tensor * heads = ggml_reshape_2d(ctx0, layer.wk_b, layer.wk_b->ne[0] * layer.wk_b->ne[1], n_head);
                    ggml_tensor * rows = ggml_get_rows(ctx0, heads, ids);
                    if (layer.wk_b->type == GGML_TYPE_MXFP4) {
                        ggml_tensor * bf16 = ggml_cast(ctx0, rows, GGML_TYPE_BF16);
                        ggml_tensor * bf16_t = ggml_cont(ctx0, ggml_transpose(ctx0, ggml_reshape_3d(ctx0, bf16, layer.wk_b->ne[0], layer.wk_b->ne[1], n_head)));
                        ggml_tensor * bf16_2d = ggml_reshape_2d(ctx0, bf16_t, kv_lora_rank, n_embd_head_qk_nope * n_head);
                        ggml_tensor * bf16_mm = ggml_mul_mat(ctx0, bf16_2d, latent);
                        if (ggml_backend_dev_supports_op(layer_dev, bf16) &&
                                ggml_backend_dev_supports_op(layer_dev, bf16_t) &&
                                ggml_backend_dev_supports_op(layer_dev, bf16_mm)) {
                            wk = bf16_2d;
                        }
                    }
                    if (!wk) {
                        ggml_tensor * f16 = ggml_cast(ctx0, rows, GGML_TYPE_F16);
                        wk = ggml_cont(ctx0, ggml_transpose(ctx0, ggml_reshape_3d(ctx0, f16, layer.wk_b->ne[0], layer.wk_b->ne[1], n_head)));
                        wk = ggml_reshape_2d(ctx0, wk, kv_lora_rank, n_embd_head_qk_nope * n_head);
                    }
                }
                ggml_tensor * wv = ggml_reshape_2d(ctx0, layer.wv_b, kv_lora_rank, n_embd_head_v * n_head);

                ggml_tensor * k = ggml_cast(ctx0, build_lora_mm(wk, latent), GGML_TYPE_F16);
                ggml_tensor * v = ggml_cast(ctx0, build_lora_mm(wv, latent), GGML_TYPE_F16);
                k = ggml_reshape_3d(ctx0, k, n_embd_head_qk_nope, n_head, n_tokens);
                v = ggml_reshape_3d(ctx0, v, n_embd_head_v, n_head, n_tokens);
                k = ggml_concat(ctx0, k, ggml_repeat_4d(ctx0, rope, n_embd_head_qk_rope, n_head, n_tokens, 1), 0);
                cb(k, "mla_expanded_k", il);
                cur = build_attn_mha(Qcur, k, v, inp_attn_k->self_attn_mask.raw, nullptr,
                        nullptr, nullptr, nullptr, nullptr, 0, kq_scale, il);
                cb(cur, "kqv_out", il);
                cur = build_lora_mm(layer.wo, cur);
            } else if (is_mla) {
                // split into {n_embd_head_qk_nope, n_head, n_tokens}
                ggml_tensor * q_nope = ggml_view_3d(ctx0, q, n_embd_head_qk_nope, n_head, n_tokens,
                                                    q->nb[1], q->nb[2], 0);
                cb(q_nope, "q_nope", il);

                // and {n_embd_head_qk_rope, n_head, n_tokens}
                ggml_tensor * q_pe = ggml_view_3d(ctx0, q, n_embd_head_qk_rope, n_head, n_tokens,
                                                  q->nb[1], q->nb[2], ggml_row_size(q->type, n_embd_head_qk_nope));
                cb(q_pe, "q_pe", il);

                q_pe = build_rope(q_pe, inp_pos, il);
                cb(q_pe, "q_pe", il);

                // {n_embd_head_qk_nope, n_tokens, n_head}
                q_nope = ggml_permute(ctx0, q_nope, 0, 2, 1, 3);
                cb(q_nope, "q_nope_perm", il);

                // {n_embd_head_qk_nope, kv_lora_rank, n_head} x {n_embd_head_qk_nope, n_tokens, n_head}
                ggml_tensor * q_nope_absorbed = build_lora_mm(model.layers[il].wk_b, q_nope);
                cb(q_nope_absorbed, "q_nope_absorbed", il);

                // {kv_lora_rank, n_head, n_tokens}
                q_nope_absorbed = ggml_permute(ctx0, q_nope_absorbed, 0, 2, 1, 3);
                cb(q_nope_absorbed, "q_nope_absorbed_perm", il);

                // {n_embd_head_qk_rope + kv_lora_rank, n_head, n_tokens}
                // note: rope must go first for in-place context shifting in build_rope_shift()
                ggml_tensor * Qcur = ggml_concat(ctx0, q_nope_absorbed, q_pe, 0);
                cb(Qcur, "Qcur", il);

                kv_cmpr = ggml_reshape_3d(ctx0, kv_cmpr, kv_lora_rank, 1, n_tokens);
                cb(kv_cmpr, "kv_cmpr_reshape", il);

                // {n_embd_head_qk_rope + kv_lora_rank, 1, n_tokens}
                ggml_tensor * Kcur = ggml_concat(ctx0, kv_cmpr, k_pe, 0);
                cb(Kcur, "Kcur", il);

                // {kv_lora_rank, 1, n_tokens}
                ggml_tensor * Vcur = kv_cmpr;
                cb(Vcur, "Vcur", il);

                if (inp_attn_scale) {
                    // apply llama 4 temperature scaling
                    Qcur = ggml_mul(ctx0, Qcur, inp_attn_scale);
                    cb(Qcur, "Qcur_attn_temp_scaled", il);
                }

                // note: MLA with the absorption optimization converts into MQA (ie: GQA with 1 group)
                cur = build_attn(inp_attn_k,
                        model.layers[il].wo, NULL,
                        Qcur, Kcur, Vcur, nullptr, nullptr, model.layers[il].wv_b, kq_scale, il);
            } else {
                ggml_tensor * kv = build_lora_mm(model.layers[il].wkv_b, kv_cmpr);
                cb(kv, "kv", il);

                // split into {n_embd_head_qk_nope, n_head, n_tokens}
                ggml_tensor * k_nope =
                    ggml_view_3d(ctx0, kv, n_embd_head_qk_nope, n_head, n_tokens,
                                 ggml_row_size(kv->type, n_embd_head_qk_nope + n_embd_head_v),
                                 ggml_row_size(kv->type, n_embd_head_qk_nope + n_embd_head_v) * n_head, 0);
                cb(k_nope, "k_nope_view", il);

                // and {n_embd_head_v, n_head, n_tokens}
                ggml_tensor * Vcur = ggml_view_3d(ctx0, kv, n_embd_head_v, n_head, n_tokens,
                                                  ggml_row_size(kv->type, n_embd_head_qk_nope + n_embd_head_v),
                                                  ggml_row_size(kv->type, n_embd_head_qk_nope + n_embd_head_v) * n_head,
                                                  ggml_row_size(kv->type, n_embd_head_qk_nope));
                cb(Vcur, "Vcur_view", il);

                Vcur = ggml_cont(ctx0, Vcur);
                cb(Vcur, "Vcur_cont", il);

                // RoPE is applied to the trailing dims only
                ggml_tensor * Qcur = build_rope(q, inp_pos, il);
                Qcur = ggml_rope_set_offset(Qcur, n_embd_head_qk_nope);
                cb(Qcur, "Qcur", il);

                ggml_tensor * Kcur = ggml_concat(ctx0, k_nope,
                        ggml_repeat_4d(ctx0, k_pe, n_embd_head_qk_rope, n_head, n_tokens, 1), 0);
                cb(Kcur, "Kcur", il);

                if (inp_attn_scale) {
                    // apply llama 4 temperature scaling
                    Qcur = ggml_mul(ctx0, Qcur, inp_attn_scale);
                    cb(Qcur, "Qcur_attn_temp_scaled", il);
                }

                // note: MLA without the absorption optimization converts into MHA (ie: GQA with full n_head groups)
                cur = build_attn(inp_attn_kv,
                            model.layers[il].wo, NULL,
                            Qcur, Kcur, Vcur, nullptr, nullptr, nullptr, kq_scale, il);
            }
        }
        if (il == n_layer - 1 && crop_before_nextn(inp_out_ids)) {
            cur   = ggml_get_rows(ctx0, cur, inp_out_ids);
            inpSA = ggml_get_rows(ctx0, inpSA, inp_out_ids);
        }
        ggml_tensor * ffn_inp = ggml_add(ctx0, cur, inpSA);
        cb(ffn_inp, "ffn_inp", il);

        cur = build_norm(ffn_inp, model.layers[il].ffn_norm, NULL, LLM_NORM_RMS, il);
        cb(cur, "ffn_norm", il);

        if ((uint32_t) il < hparams.n_layer_dense_lead) {
            cur = build_ffn(cur,
                model.layers[il].ffn_up, NULL,
                model.layers[il].ffn_gate, NULL,
                model.layers[il].ffn_down, NULL,
                NULL, LLM_FFN_SILU, LLM_FFN_PAR, il);
            cb(cur, "ffn_out", il);
        } else {
            // MoE branch
            ggml_tensor * moe_out = build_moe_ffn(cur,
                model.layers[il].ffn_gate_inp,
                model.layers[il].ffn_up_exps,
                model.layers[il].ffn_gate_exps,
                model.layers[il].ffn_down_exps,
                model.layers[il].ffn_exp_probs_b,
                n_expert, n_expert_used,
                LLM_FFN_SILU, hparams.expert_weights_norm,
                hparams.expert_weights_scale,
                (llama_expert_gating_func_type) hparams.expert_gating_func,
                il,
                nullptr,
                model.layers[il].ffn_gate_up_exps);
            cb(moe_out, "ffn_moe_out", il);

            // FFN shared expert
            {
                ggml_tensor * ffn_shexp =
                    build_ffn(cur,
                        model.layers[il].ffn_up_shexp, NULL,
                        model.layers[il].ffn_gate_shexp, NULL,
                        model.layers[il].ffn_down_shexp, NULL,
                        NULL, LLM_FFN_SILU, LLM_FFN_PAR, il);
                cb(ffn_shexp, "ffn_shexp", il);

                cur = ggml_add(ctx0, moe_out, ffn_shexp);
                cb(cur, "ffn_out", il);
            }
        }
        cur = ggml_add(ctx0, cur, ffn_inp);

        cur = build_cvec(cur, il);
        cb(cur, "l_out", il);

        // input for next layer
        inpL = cur;
    }
    if (final_state_only) {
        return;
    }
    cur = inpL;

    cur = build_norm(cur, model.output_norm, NULL, LLM_NORM_RMS, -1);

    cb(cur, "h_nextn", -1);
    res->t_h_nextn = cur;

    if (crop_after_nextn(inp_out_ids)) {
        cur = ggml_get_rows(ctx0, cur, inp_out_ids);
    }

    cb(cur, "result_norm", -1);
    res->t_embd = cur;

    // lm_head
    cur = build_lora_mm(model.output, cur);

    cb(cur, "result_output", -1);
    res->t_logits = cur;
}
