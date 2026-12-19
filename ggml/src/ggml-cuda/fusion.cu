#include "fusion.cuh"
#include "graph.cuh"
#include "binbcast.cuh"
#include "dsv4-hc.cuh"
#include "fp8.cuh"
#include "gated_delta_net.cuh"
#include "inkling2.cuh"
#include "internal-ops.cuh"
#include "mmq.cuh"
#include "mmq-few.cuh"
#include "mmvf.cuh"
#include "mmvq.cuh"
#include "moe-weighted-reduction.cuh"
#include "norm.cuh"
#include "rope.cuh"
#include "set-rows.cuh"
#include "snake.cuh"
#include "softcap.cuh"
#include "ssm-conv.cuh"
#include "ssm-scan.cuh"
#include "topk-moe.cuh"
#include "unary.cuh"
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
#include "parallel-post-norm.cuh"
#include "q80-experts.cuh"
#endif

#include <cstring>
#include <initializer_list>
#include <unordered_map>

// the weight scale forms that the fused gate/up/GLU kernels apply: per-tensor or per-expert, NVFP4 (mmvq/mmq) or F8 (mmvf)
static bool ggml_cuda_mm_weight_scale_fusable(const ggml_tensor * mm) {
    const ggml_tensor * s = ggml_get_src_scale(mm, 0);
    return s && s->type == GGML_TYPE_F32 && ggml_is_contiguous(s) &&
        ggml_nelements(s) == (mm->op == GGML_OP_MUL_MAT_ID ? mm->src[0]->ne[2] : 1) &&
        (mm->src[0]->type == GGML_TYPE_NVFP4 || mm->src[0]->type == GGML_TYPE_F8_E4M3);
}

static bool ggml_cuda_should_fuse_mul_mat(const ggml_tensor * ffn_up,
                                          const ggml_tensor * ffn_gate,
                                          const ggml_tensor * glu,
                                          const ggml_tensor * ffn_up_bias = nullptr,
                                          const ggml_tensor * ffn_gate_bias = nullptr) {
    const bool has_bias = ffn_up_bias != nullptr || ffn_gate_bias != nullptr;

    if (has_bias && (!ffn_up_bias || !ffn_gate_bias)) {
        return false;
    }

    const bool is_mul_mat     = ffn_up->op == GGML_OP_MUL_MAT     && ffn_gate->op == GGML_OP_MUL_MAT     && glu->op == GGML_OP_GLU;
    const bool is_mul_mat_id  = ffn_up->op == GGML_OP_MUL_MAT_ID  && ffn_gate->op == GGML_OP_MUL_MAT_ID  && glu->op == GGML_OP_GLU;

    GGML_ASSERT(ffn_up && ffn_gate && glu);

    if (!is_mul_mat && !is_mul_mat_id) {
        return false;
    }

    if (ggml_get_src_scale(ffn_up, 0) || ggml_get_src_scale(ffn_gate, 0)) {
        if (!ggml_cuda_mm_weight_scale_fusable(ffn_up) || !ggml_cuda_mm_weight_scale_fusable(ffn_gate)) {
            return false;
        }
    }

    const ggml_op expected_bias_op = is_mul_mat ? GGML_OP_ADD : GGML_OP_ADD_ID;
    const ggml_tensor * ffn_up_out   = has_bias ? ffn_up_bias   : ffn_up;
    const ggml_tensor * ffn_gate_out = has_bias ? ffn_gate_bias : ffn_gate;

    if (glu->src[0] != ffn_gate_out || glu->src[1] != ffn_up_out) {
        return false;
    }

    if (has_bias) {
        if (ffn_up_bias->op != expected_bias_op || ffn_gate_bias->op != expected_bias_op) {
            return false;
        }

        if (expected_bias_op == GGML_OP_ADD) {
            const bool up_has_mul   = ffn_up_bias->src[0] == ffn_up || ffn_up_bias->src[1] == ffn_up;
            const bool gate_has_mul = ffn_gate_bias->src[0] == ffn_gate || ffn_gate_bias->src[1] == ffn_gate;
            if (!up_has_mul || !gate_has_mul) {
                return false;
            }
        } else { // GGML_OP_ADD_ID
            if (ffn_up_bias->src[0] != ffn_up || ffn_gate_bias->src[0] != ffn_gate) {
                return false;
            }
            if (ffn_up_bias->src[2] != ffn_up->src[2] || ffn_gate_bias->src[2] != ffn_gate->src[2]) {
                return false;
            }
        }
    }

    if (ffn_up->src[0]->type != ffn_gate->src[0]->type || !ggml_are_same_shape(ffn_up->src[0], ffn_gate->src[0]) ||
        !ggml_are_same_stride(ffn_up->src[0], ffn_gate->src[0])) {
        return false;
    }

    if (ffn_up->src[1] != ffn_gate->src[1]) {
        return false;
    }

    if (is_mul_mat_id && ffn_up->src[2] != ffn_gate->src[2]) {
        return false;
    }

    static constexpr std::array<ggml_glu_op, 4> valid_glu_ops = { GGML_GLU_OP_SWIGLU, GGML_GLU_OP_GEGLU, GGML_GLU_OP_SWIGLU_OAI, GGML_GLU_OP_SWIGLU_CLAMP };

    if (std::find(valid_glu_ops.begin(), valid_glu_ops.end(), ggml_get_glu_op(glu)) == valid_glu_ops.end()) {
        return false;
    }

    if (const bool swapped = ggml_get_op_params_i32(glu, 1); swapped) {
        return false;
    }

    return true;
}

static bool ggml_cuda_should_fuse_mul_mat_vec_f(const ggml_tensor * tensor, const ggml_tensor * gate = nullptr) {
    ggml_tensor *       src0 = tensor->src[0];
    ggml_tensor *       src1 = tensor->src[1];
    const ggml_tensor * dst  = tensor;

    const bool is_mul_mat_id = tensor->op == GGML_OP_MUL_MAT_ID;

    bool use_mul_mat_vec_f =
        (src0->type == GGML_TYPE_F32 || src0->type == GGML_TYPE_F16 || src0->type == GGML_TYPE_BF16 ||
         src0->type == GGML_TYPE_F8_E4M3) &&
        (src1->type == GGML_TYPE_F32 || src1->type == GGML_TYPE_BF16) && (dst->type == GGML_TYPE_F32 || dst->type == GGML_TYPE_BF16);

    const int cc        = ggml_cuda_info().devices[ggml_cuda_get_device()].cc;
    const int warp_size = ggml_cuda_info().devices[ggml_cuda_get_device()].warp_size;
    const int64_t ne11  = is_mul_mat_id ? src1->ne[2] : src1->ne[1];
    // a MUL_MAT_ID with an F32 src1 keeps the MUL_MAT rule here, with a BF16 src1 it takes MMVF where
    // ggml_cuda_mul_mat_id does, since MMF can not read a BF16 src1
    const bool mul_mat_id_rule = is_mul_mat_id && src1->type == GGML_TYPE_BF16;
    use_mul_mat_vec_f = use_mul_mat_vec_f &&
        ggml_cuda_should_use_mmvf(src0, src1->type, dst->type, cc, warp_size, ne11, mul_mat_id_rule);

    if (gate && !ggml_cuda_should_use_mmvf(gate->src[0], src1->type, dst->type, cc, warp_size, ne11, mul_mat_id_rule)) {
        return false;
    }

    //we only support fusion for ncols_dst = 1
    if (tensor->op == GGML_OP_MUL_MAT && dst->ne[1] != 1) {
        return false;
    }

    if (tensor->op == GGML_OP_MUL_MAT_ID && dst->ne[2] != 1) {
        return false;
    }


    return use_mul_mat_vec_f;
}

static bool ggml_cuda_should_fuse_mmvq_glu_dense(const ggml_tensor * up, const ggml_tensor * gate, const ggml_tensor * glu) {
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA) && !defined(GGML_CUDA_FORCE_CUBLAS)
    const auto & dev = ggml_cuda_info().devices[ggml_cuda_get_device()];
    const int cc = dev.cc;
    if (dev.type == GGML_BACKEND_DEVICE_TYPE_IGPU || !GGML_CUDA_CC_IS_NVIDIA(cc) ||
            cc < GGML_CUDA_CC_VOLTA || ggml_cuda_highest_compiled_arch(cc) < GGML_CUDA_CC_DP4A ||
            dev.warp_size != WARP_SIZE || up->op != GGML_OP_MUL_MAT || gate->op != GGML_OP_MUL_MAT) {
        return false;
    }
    const ggml_tensor * x = up->src[0];
    const ggml_tensor * y = up->src[1];
    const ggml_tensor * g = gate->src[0];
    const bool is_kq = x->type == GGML_TYPE_Q4_K || x->type == GGML_TYPE_Q5_K || x->type == GGML_TYPE_Q6_K;
    if (!is_kq || !ggml_cuda_should_use_mmvq(x->type, cc, y->ne[1])) {
        return false;
    }
    if (ggml_get_glu_op(glu) == GGML_GLU_OP_SWIGLU_OAI &&
            (ggml_get_op_params_f32(glu, 2) != 1.702f || ggml_get_op_params_f32(glu, 3) != 7.0f)) {
        return false;
    }
    if (x->ne[0] <= 0 || x->ne[0] > INT32_MAX/8 || x->ne[0] % ggml_blck_size(x->type) != 0 || y->ne[0] != x->ne[0]) {
        return false;
    }
    const int64_t s01 = x->nb[1] / ggml_type_size(x->type);
    const int64_t s11 = GGML_PAD(y->ne[0], MATRIX_ROW_PADDING) / QK8_1;
    const int64_t s1  = glu->nb[1] / sizeof(float);
    return y->ne[1] >= 1 && y->ne[1] <= 3 &&
           y->ne[2] == 1 && y->ne[3] == 1 && x->ne[2] == 1 && x->ne[3] == 1 &&
           (y->type == GGML_TYPE_F32 || y->type == GGML_TYPE_BF16) &&
           up->type == GGML_TYPE_F32 && gate->type == GGML_TYPE_F32 && glu->type == GGML_TYPE_F32 &&
           !ggml_get_src_scale(up, 0) && !ggml_get_src_scale(gate, 0) &&
           !ggml_get_src_scale(up, 1) && !ggml_get_src_scale(gate, 1) &&
           ggml_prec_get_src(up, 1) == GGML_PREC_UNDEFINED && ggml_prec_get_src(gate, 1) == GGML_PREC_UNDEFINED &&
           ggml_get_op_params_i32(up, 1) == GGML_HINT_NONE && ggml_get_op_params_i32(gate, 1) == GGML_HINT_NONE &&
           x->ne[1] > 0 && x->ne[1] <= INT32_MAX/8 && x->ne[1] % 2 == 0 &&
           s01 > 0 && s01 <= INT32_MAX/4 && s11 > 0 && s11 <= INT32_MAX && s1 > 0 && s1 <= INT32_MAX &&
           x->nb[0] == ggml_type_size(x->type) && y->nb[0] == ggml_type_size(y->type) && glu->nb[0] == sizeof(float) &&
           ggml_is_matrix(x) && ggml_is_matrix(y) && ggml_is_matrix(glu) &&
           ggml_is_contiguous(x) && ggml_is_contiguous(y) && ggml_is_contiguous(glu) &&
           !(g->view_src && ggml_backend_buffer_get_usage(g->buffer) == GGML_BACKEND_BUFFER_USAGE_COMPUTE) &&
           !(x->view_src && ggml_backend_buffer_get_usage(x->buffer) == GGML_BACKEND_BUFFER_USAGE_COMPUTE) &&
           !ggml_cuda_should_use_mmq_few(x, y, nullptr, up, cc);
#else
    GGML_UNUSED_VARS(up, gate, glu);
    return false;
#endif
}

static bool ggml_cuda_should_fuse_mmvq_k(const ggml_tensor * up, const ggml_tensor * gate, const ggml_tensor * glu) {
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA) && !defined(GGML_CUDA_FORCE_CUBLAS)
    const ggml_tensor * x = up->src[0];
    const ggml_tensor * y = up->src[1];
    const ggml_tensor * g = gate->src[0];
    const ggml_glu_op op = ggml_get_glu_op(glu);
    const size_t align = 16;
    const int cc = ggml_cuda_info().devices[ggml_cuda_get_device()].cc;
    return up->op == GGML_OP_MUL_MAT && y->ne[1] >= 4 && y->ne[1] <= 8 &&
           (op == GGML_GLU_OP_SWIGLU || op == GGML_GLU_OP_GEGLU) &&
           (x->type == GGML_TYPE_Q4_K || x->type == GGML_TYPE_Q5_K) &&
           y->type == GGML_TYPE_F32 && up->type == GGML_TYPE_F32 && gate->type == GGML_TYPE_F32 && glu->type == GGML_TYPE_F32 &&
           !ggml_get_src_scale(up, 0) && !ggml_get_src_scale(gate, 0) &&
           !ggml_get_src_scale(up, 1) && !ggml_get_src_scale(gate, 1) &&
           ggml_prec_get_src(up, 1) == GGML_PREC_UNDEFINED && ggml_prec_get_src(gate, 1) == GGML_PREC_UNDEFINED &&
           ggml_get_op_params_i32(up, 1) == GGML_HINT_NONE && ggml_get_op_params_i32(gate, 1) == GGML_HINT_NONE &&
           x->ne[1] >= 16 && x->ne[1] % 16 == 0 && x->ne[1] <= INT32_MAX/8 &&
           x->ne[0] > 0 && x->ne[0] <= INT32_MAX/8 && x->ne[0] % QK_K == 0 &&
           ggml_is_matrix(x) && ggml_is_matrix(y) && ggml_is_matrix(glu) &&
           ggml_is_contiguous(x) && ggml_is_contiguous(y) && ggml_is_contiguous(glu) &&
           ggml_cuda_is_aligned(x, align) && ggml_cuda_is_aligned(g, align) &&
           ggml_cuda_is_aligned(y, 16) && ggml_cuda_is_aligned(glu, sizeof(float)) &&
           !(g->view_src && ggml_backend_buffer_get_usage(g->buffer) == GGML_BACKEND_BUFFER_USAGE_COMPUTE) &&
           !(x->view_src && ggml_backend_buffer_get_usage(x->buffer) == GGML_BACKEND_BUFFER_USAGE_COMPUTE) &&
           ampere_mma_available(cc) && cp_async_available(cc) &&
           // do not fuse the matmuls that few-row MMQ takes in ggml_cuda_mul_mat
           !ggml_cuda_should_use_mmq_few(x, y, nullptr, up, cc);
#else
    GGML_UNUSED_VARS(up, gate, glu);
    return false;
#endif
}

bool ggml_cuda_should_fuse_mul_mat_vec_q(const ggml_tensor * tensor) {
    ggml_tensor *       src0 = tensor->src[0];
    ggml_tensor *       src1 = tensor->src[1];
    const ggml_tensor * dst  = tensor;

    const bool bad_padding_clear = ggml_backend_buffer_get_usage(src0->buffer) == GGML_BACKEND_BUFFER_USAGE_COMPUTE &&
                                   ggml_nbytes(src0) != ggml_backend_buffer_get_alloc_size(src0->buffer, src0) &&
                                   src0->view_src;

    const int cc = ggml_cuda_info().devices[ggml_cuda_get_device()].cc;
    bool use_mul_mat_vec_q = ggml_cuda_should_use_mmvq(src0->type, cc, src1->ne[1]) && !bad_padding_clear &&
                             (src1->type == GGML_TYPE_F32 || src1->type == GGML_TYPE_BF16) &&
                             (dst->type  == GGML_TYPE_F32 || dst->type  == GGML_TYPE_BF16);

    // fusion is not universally faster on Pascal
    if (cc < GGML_CUDA_CC_VOLTA) {
        return false;
    }
    //we only support fusion for ncols_dst = 1
    if (tensor->op == GGML_OP_MUL_MAT && dst->ne[1] != 1) {
        return false;
    }

    if (tensor->op == GGML_OP_MUL_MAT_ID && dst->ne[2] > get_mmvq_mmid_max_batch(src0->type, cc)) {
        return false;
    }

    // do not fuse the matmuls that few-row MMQ takes in ggml_cuda_mul_mat_id
    if (tensor->op == GGML_OP_MUL_MAT_ID && ggml_cuda_should_use_mmq_few(src0, src1, tensor->src[2], tensor, cc)) {
        return false;
    }

    return use_mul_mat_vec_q;
}

static bool ggml_cuda_match_shared_expert(const ggml_cgraph * graph, int routed_idx, int shared_idx) {
    if (routed_idx + 2 >= graph->n_nodes || shared_idx + 2 >= graph->n_nodes || shared_idx < routed_idx + 3) {
        return false;
    }
    const int nodes[] = { routed_idx, routed_idx + 1, routed_idx + 2, shared_idx, shared_idx + 1, shared_idx + 2 };
    const ggml_op ops[] = { GGML_OP_MUL_MAT_ID, GGML_OP_MUL_MAT_ID, GGML_OP_GLU,
                           GGML_OP_MUL_MAT, GGML_OP_MUL_MAT, GGML_OP_GLU };
    const int outputs[] = { routed_idx + 2, shared_idx + 2 };
    if (!ggml_can_fuse_subgraph_ext(graph, nodes, 6, ops, outputs, 2)) {
        return false;
    }

    const ggml_tensor * routed = graph->nodes[routed_idx + 2];
    const ggml_tensor * shared = graph->nodes[shared_idx + 2];
    const ggml_tensor * gate = routed->src[0];
    const ggml_tensor * up = routed->src[1];
    const ggml_tensor * shared_gate = shared->src[0];
    const ggml_tensor * shared_up = shared->src[1];
    const auto is_pair = [&](const ggml_tensor * a, const ggml_tensor * b, int idx) {
        return (a == graph->nodes[idx] && b == graph->nodes[idx + 1]) ||
               (b == graph->nodes[idx] && a == graph->nodes[idx + 1]);
    };
    // only batch-size independent checks here: graph_optimize must produce the same graph topology for every ubatch
    // size, otherwise ggml-alloc has to re-reserve (and the scheduler to synchronize) at runtime.
    // the MMVQ batch size check is done in ggml_cuda_try_fuse
    if (!is_pair(gate, up, routed_idx) || !is_pair(shared_gate, shared_up, shared_idx) ||
            !ggml_cuda_should_fuse_mul_mat(up, gate, routed) ||
            !ggml_cuda_should_fuse_mul_mat(shared_up, shared_gate, shared) ||
            ggml_get_src_scale(up, 0) || ggml_get_src_scale(shared_up, 0) ||
            !up->src[0]->buffer ||
            !ggml_is_quantized(up->src[0]->type)) {
        return false;
    }
    const ggml_tensor * input = up->src[1];
    const ggml_tensor * weight = up->src[0];
    const ggml_tensor * shared_weight = shared_up->src[0];
    if (input->op != GGML_OP_RESHAPE || input->src[0] != shared_up->src[1] ||
            input->ne[1] != 1 || input->ne[3] != 1 || !ggml_is_contiguous(input) ||
            !ggml_is_contiguous(shared_up->src[1]) || !ggml_is_matrix(shared_up->src[1]) ||
            weight->type != shared_weight->type || weight->ne[0] != shared_weight->ne[0] ||
            weight->ne[1] != shared_weight->ne[1] || weight->nb[1] != shared_weight->nb[1] || weight->ne[3] != 1 ||
            !ggml_is_matrix(shared_weight) || !ggml_is_contiguous(shared_weight) ||
            !ggml_is_contiguous(shared_gate->src[0]) || !ggml_is_contiguous(routed) || !ggml_is_contiguous(shared)) {
        return false;
    }
    if (shared_weight->op != GGML_OP_NONE || shared_gate->src[0]->op != GGML_OP_NONE || routed->type != shared->type ||
            ggml_get_glu_op(routed) != ggml_get_glu_op(shared) ||
            ggml_get_op_params_f32(routed, 3) != ggml_get_op_params_f32(shared, 3)) {
        return false;
    }
    return true;
}

// Buffer- and batch-size independent, so graph_optimize produces the same graph topology for every ubatch size (see #29986).
static bool ggml_cuda_mul_mat_q_fusion_matches(const ggml_tensor * up, const ggml_tensor * gate, const ggml_tensor * glu, const int device) {
    const ggml_tensor * x_up = up->src[0];
    const ggml_tensor * y    = up->src[1];

    if ((up->op != GGML_OP_MUL_MAT && up->op != GGML_OP_MUL_MAT_ID) || !ggml_cuda_mmq_fusion_supported(x_up->type) ||
            (y->type != GGML_TYPE_F32 && y->type != GGML_TYPE_BF16)) {
        return false;
    }

    if (x_up->type == GGML_TYPE_IQ2_XXS && (up->op != GGML_OP_MUL_MAT_ID || !ampere_mma_available(ggml_cuda_info().devices[device].cc))) {
        return false;
    }

    // The fused kernel is only compiled for weights whose rows fill whole tiles (no fallback).
    if (ggml_cuda_mmq_needs_fallback(x_up->ne[1])) {
        return false;
    }

    if (!ggml_cuda_should_fuse_mul_mat(up, gate, glu)) {
        return false;
    }

    // The fused kernel runs both MUL_MATs at one src1 precision, see ggml_cuda_mul_mat_q.
    if (ggml_prec_get_src(up, 1) != ggml_prec_get_src(gate, 1)) {
        return false;
    }

    // The fused write-back applies SWIGLU_OAI with the default alpha and limit of ggml_cuda_op_swiglu_oai_single.
    if (ggml_get_glu_op(glu) == GGML_GLU_OP_SWIGLU_OAI && (ggml_get_op_params_f32(glu, 2) != 1.702f || ggml_get_op_params_f32(glu, 3) != 7.0f)) {
        return false;
    }

    // NVIDIA only: the fused write-back relies on the MMA accumulator layout.
    return turing_mma_available(ggml_cuda_info().devices[device].cc);
}

static bool ggml_cuda_should_fuse_mul_mat_q(const ggml_tensor * up, const ggml_tensor * gate, const ggml_tensor * glu) {
    // A hinted matmul can be fused, but its unfused path may be faster (e.g. FWHT for GGML_HINT_SRC0_IS_HADAMARD).
    if (ggml_get_op_params_i32(up, 1) != GGML_HINT_NONE || ggml_get_op_params_i32(gate, 1) != GGML_HINT_NONE) {
        return false;
    }

    // The padding of a compute-buffer weight that is a view cannot be cleared, see ggml_cuda_mul_mat.
    const auto bad_padding_clear = [](const ggml_tensor * x) {
        return ggml_backend_buffer_get_usage(x->buffer) == GGML_BACKEND_BUFFER_USAGE_COMPUTE &&
            ggml_nbytes(x) != ggml_backend_buffer_get_alloc_size(x->buffer, x) && x->view_src;
    };
    const int device = ggml_cuda_get_device();
    if (!ggml_cuda_mul_mat_q_fusion_matches(up, gate, glu, device) || bad_padding_clear(up->src[0]) || bad_padding_clear(gate->src[0])) {
        return false;
    }

    // The batch size checks are done here, not in ggml_cuda_mul_mat_q_fusion_matches.
    const ggml_tensor * x_up = up->src[0];
    const ggml_tensor * y    = up->src[1];
    const int           cc   = ggml_cuda_info().devices[device].cc;

    // For MUL_MAT_ID: the MMVQ/MMQ choice of ggml_cuda_mul_mat_id, with the nominal tiles of all experts (the per-expert token counts are only known on the GPU).
    const bool    is_id     = up->op == GGML_OP_MUL_MAT_ID;
    const int64_t ncols     = is_id ? y->ne[2]    : y->ne[1];
    const int64_t nchannels = is_id ? x_up->ne[2] : y->ne[2]*y->ne[3];
    const bool    use_mmvq  = is_id ? ncols <= get_mmvq_mmid_max_batch(x_up->type, cc) : ggml_cuda_should_use_mmvq(x_up->type, cc, ncols);
    // do not fuse the matmuls that few-row MMQ takes in ggml_cuda_mul_mat; for MUL_MAT_ID the fused MMQ keeps the expert gate and up
    if (!is_id && ggml_cuda_should_use_mmq_few(x_up, y, nullptr, up, cc)) {
        return false;
    }
    if (use_mmvq || !ggml_cuda_should_use_mmq(x_up->type, cc, ncols, /*n_experts =*/ is_id ? x_up->ne[2] : 0)) {
        return false;
    }

    // The fused kernel needs one block per tile (no stream-k split), so only fuse if the tiling is efficient.
    return ggml_cuda_mmq_fusion_is_efficient(x_up->type, ggml_prec_get_src(up, 1), x_up->ne[1], ncols, nchannels, device);
}

static bool ggml_cuda_should_fuse_rope_set_rows(const ggml_tensor * rope,
                                                const ggml_tensor * view,
                                                const ggml_tensor * set_rows) {

    if (rope->op != GGML_OP_ROPE || view->op != GGML_OP_VIEW || set_rows->op != GGML_OP_SET_ROWS) {
        return false;
    }
    // ne3 not tested
    if (rope->src[0]->ne[3] != 1) {
        return false;
    }

    if (set_rows->type == GGML_TYPE_Q8_0 || set_rows->type == GGML_TYPE_Q4_0) {
        const ggml_tensor * x   = rope->src[0];
        const ggml_tensor * pos = rope->src[1];
        const ggml_tensor * ff  = rope->src[2];
        const ggml_tensor * ids = set_rows->src[1];
        const size_t blk_bytes  = ggml_type_size(set_rows->type);
        const int64_t qk        = ggml_blck_size(set_rows->type);
        if (ggml_cuda_info().devices[ggml_cuda_get_device()].warp_size != WARP_SIZE || qk != WARP_SIZE) {
            return false;
        }
        if (!((x->type == GGML_TYPE_F32 && rope->type == GGML_TYPE_F32) ||
              (x->type == GGML_TYPE_BF16 && rope->type == GGML_TYPE_BF16)) ||
            !ggml_cuda_is_aligned(x, ggml_type_size(x->type))) {
            return false;
        }
        if (pos == nullptr || pos->type != GGML_TYPE_I32 || !ggml_is_contiguous(pos) ||
            !ggml_cuda_is_aligned(pos, sizeof(int32_t))) {
            return false;
        }
        if (ids == nullptr || (ids->type != GGML_TYPE_I64 && ids->type != GGML_TYPE_I32) ||
            !ggml_is_vector(ids) || ids->ne[0] != view->ne[1] || ids->nb[0] != ggml_type_size(ids->type) ||
            !ggml_cuda_is_aligned(ids, ggml_type_size(ids->type))) {
            return false;
        }
        if (ff != nullptr && (ff->type != GGML_TYPE_F32 || !ggml_is_contiguous(ff) ||
            !ggml_cuda_is_aligned(ff, sizeof(float)))) {
            return false;
        }
        if (rope->view_src != nullptr || view->view_src != rope || view->view_offs != 0 ||
            !ggml_is_contiguous(rope) || !ggml_is_contiguous(view) ||
            view->ne[0] != rope->ne[0] * rope->ne[1] || view->ne[1] != rope->ne[2] ||
            view->ne[2] != 1 || view->ne[3] != 1 || view->nb[1] != rope->nb[2]) {
            return false;
        }
        if (rope->ne[0] <= 0 || rope->ne[0] % WARP_SIZE != 0 ||
            rope->ne[1] <= 0 || rope->ne[2] <= 0 || rope->ne[3] != 1) {
            return false;
        }
        if (x->nb[0] != ggml_type_size(x->type) || x->nb[1] % x->nb[0] != 0 || x->nb[2] % x->nb[0] != 0) {
            return false;
        }
        if (set_rows->ne[0] != view->ne[0] || set_rows->ne[2] != 1 || set_rows->ne[3] != 1 ||
            set_rows->nb[0] != blk_bytes || set_rows->nb[1] % blk_bytes != 0 ||
            !ggml_cuda_is_aligned(set_rows, 2)) {
            return false;
        }
        const int64_t bph = rope->ne[0] / WARP_SIZE;
        if (rope->ne[0] > INT32_MAX || rope->ne[1] > INT32_MAX || rope->ne[2] > INT32_MAX ||
            bph > INT32_MAX / rope->ne[1] || bph * rope->ne[1] > INT32_MAX / rope->ne[2]) {
            return false;
        }
        const int n_dims = ((const int32_t *) rope->op_params)[1];
        const int mode   = ((const int32_t *) rope->op_params)[2];
        const int n_offs = ((const int32_t *) rope->op_params)[15];
        if (mode != GGML_ROPE_TYPE_NORMAL && mode != GGML_ROPE_TYPE_NEOX &&
            mode != GGML_ROPE_TYPE_MROPE && mode != GGML_ROPE_TYPE_IMROPE) {
            return false;
        }
        if (n_dims <= 0 || n_dims % 2 != 0 || n_offs < 0 || n_offs % 2 != 0 || int64_t(n_offs) + n_dims > rope->ne[0]) {
            return false;
        }
        if (ff != nullptr && ff->ne[0] < n_dims / 2) {
            return false;
        }
        const bool is_mrope = mode == GGML_ROPE_TYPE_MROPE || mode == GGML_ROPE_TYPE_IMROPE;
        if (is_mrope && rope->ne[2] > INT32_MAX / 4) {
            return false;
        }
        if (pos->ne[0] < (is_mrope ? 4 * rope->ne[2] : rope->ne[2])) {
            return false;
        }
        if (is_mrope) {
            int sections[4];
            memcpy(sections, (const int32_t *) rope->op_params + 11, sizeof(int) * 4);
            const int sect_dims = sections[0] + sections[1] + sections[2] + sections[3];
            if ((sections[0] <= 0 && sections[1] <= 0 && sections[2] <= 0) || sect_dims <= 0) {
                return false;
            }
        }
        return true;
    }

    if (set_rows->type != GGML_TYPE_F32 && set_rows->type != GGML_TYPE_F16 && set_rows->type != GGML_TYPE_BF16) {
        return false;
    }

    // BF16 rope fuses into an F16 or BF16 cache, other ropes not into a BF16 cache
    if (rope->type == GGML_TYPE_BF16 ? set_rows->type == GGML_TYPE_F32 : set_rows->type == GGML_TYPE_BF16) {
        return false;
    }

    if (set_rows->src[1]->type != GGML_TYPE_I64) {
        return false;
    }

    // The view should flatten two dims of rope into one dim
    if (!ggml_is_contiguous(view) || view->ne[0] != rope->ne[0] * rope->ne[1]) {
        return false;
    }

    // Only norm/neox/multi shaders have the fusion code
    const int mode = ((const int32_t *) rope->op_params)[2];
    if (mode != GGML_ROPE_TYPE_NORMAL && mode != GGML_ROPE_TYPE_NEOX &&
        mode != GGML_ROPE_TYPE_MROPE && mode != GGML_ROPE_TYPE_IMROPE) {
        return false;
    }

    return true;
}

static bool ggml_cuda_should_fuse_rms_norm_mul_rope(const ggml_tensor * rms_norm,
                                                    const ggml_tensor * mul,
                                                    const ggml_tensor * rope) {
    if (rms_norm->op != GGML_OP_RMS_NORM || mul->op != GGML_OP_MUL || rope->op != GGML_OP_ROPE) {
        return false;
    }

    if (rms_norm->src[0]->type != GGML_TYPE_F32 || rms_norm->type != GGML_TYPE_F32 ||
        mul->src[0]->type != GGML_TYPE_F32 || mul->src[1]->type != GGML_TYPE_F32 ||
        mul->type != GGML_TYPE_F32 || rope->type != GGML_TYPE_F32) {
        return false;
    }

    if (rope->src[0] != mul) {
        return false;
    }

    // the fused kernel does not write rms_norm or mul, so they cannot be the weight or the freq factors
    if (mul->src[0] == mul->src[1]) {
        return false;
    }
    for (int i = 1; i < GGML_MAX_SRC; ++i) {
        if (rope->src[i] == rms_norm || rope->src[i] == mul) {
            return false;
        }
    }

    //if rms norm is the B operand, then we don't handle broadcast
    if (rms_norm == mul->src[1] && !ggml_are_same_shape(mul->src[0], rms_norm)) {
        return false;
    }

    if (!ggml_are_same_shape(rms_norm, mul)) {
        return false;
    }

    //rms_norm kernel assumes contiguous rows
    if (!ggml_is_contiguous_rows(rms_norm->src[0]) ||
        !ggml_is_contiguous_rows(mul->src[0]) || !ggml_is_contiguous_rows(mul->src[1])) {
        return false;
    }

    const int mode = ((const int32_t *) rope->op_params)[2];
    if (mode != GGML_ROPE_TYPE_NORMAL && mode != GGML_ROPE_TYPE_NEOX &&
        mode != GGML_ROPE_TYPE_MROPE && mode != GGML_ROPE_TYPE_IMROPE) {
        return false;
    }

    if (mode & GGML_ROPE_TYPE_MROPE) {
        int sections[4];
        memcpy(sections, (const int32_t *) rope->op_params + 11, sizeof(int) * 4);
        const int sect_dims = sections[0] + sections[1] + sections[2] + sections[3];
        if ((sections[0] <= 0 && sections[1] <= 0 && sections[2] <= 0) || sect_dims <= 0) {
            return false;
        }
    }

    const int n_dims = ((const int32_t *) rope->op_params)[1];
    if (n_dims % 2 != 0 || rope->src[0]->ne[0] % 2 != 0) {
        return false;
    }

    // ggml_rope_set_offset is not yet supported in the fused kernel
    const int n_offs = ((const int32_t *) rope->op_params)[15];
    if (n_offs != 0) {
        return false;
    }

    return true;
}

// match gated_delta_net + the strided cpy that scatters its state snapshots into the cache
// (slot i -> rollback group i, slot 0 newest), so the kernel can write them and skip the cpy.
static int ggml_cuda_try_gdn_cache_fusion(
        const ggml_cgraph * cgraph, int node_idx, ggml_cuda_gated_delta_net_fused_cache & fused_state_cpy) {
    const ggml_tensor * gdn = cgraph->nodes[node_idx];
    // the kernel skips the snapshot tail, so the gdn output must not be a graph output
    if (gdn->op != GGML_OP_GATED_DELTA_NET || gdn->type != GGML_TYPE_F32 ||
        (gdn->flags & GGML_TENSOR_FLAG_OUTPUT)) {
        return 0;
    }

    const ggml_tensor * src_v     = gdn->src[2];
    const int64_t       S_v       = src_v->ne[0];
    const int64_t       H         = src_v->ne[1];
    const int64_t       n_tokens  = src_v->ne[2];
    const int64_t       n_seqs    = src_v->ne[3];
    const int64_t       D         = S_v * S_v * H;
    const int64_t       K         = ggml_get_op_params_i32(gdn, 0); // snapshot slot count
    const int64_t       n_written = std::min<int64_t>(n_tokens, K); // newest n_written slots are written

    // snapshot tail starts right after the attention scores
    const size_t tail_off = ggml_row_size(GGML_TYPE_F32, S_v * H * n_tokens * n_seqs);

    // snapshot cpy is the first real node after the gdn (skip views/no-ops)
    const ggml_tensor * cpy  = nullptr;
    int                 skip = 0;
    for (int j = node_idx + 1; j < cgraph->n_nodes && cpy == nullptr; ++j) {
        const ggml_tensor * n = cgraph->nodes[j];
        if (ggml_cuda_is_view_or_noop(n)) {
            continue;
        }
        if (n->op != GGML_OP_CPY || (n->flags & GGML_TENSOR_FLAG_OUTPUT)) {
            return 0;
        }
        cpy  = n;
        skip = j - node_idx;
    }
    if (cpy == nullptr) {
        return 0;
    }

    const ggml_tensor * src = cpy->src[0]; // view of the gdn snapshot tail
    const ggml_tensor * dst = cpy->src[1]; // cache view the kernel writes to

    // src must be this gdn's snapshot tail (contiguous, at the tail offset)
    if (src->op != GGML_OP_VIEW || src->view_src != gdn || src->view_offs != tail_off ||
        !ggml_is_contiguous(src)) {
        return 0;
    }

    // dst is the [D, n_seqs, n_written] cache view; require nb[1] == D (the per-seq stride the kernel
    // assumes). ggml_cpy pins src to the same element count.
    const std::array<int64_t, GGML_MAX_DIMS> expected_ne = { D, n_seqs, n_written, 1 };
    if (dst->op != GGML_OP_VIEW || dst->type != GGML_TYPE_F32 || dst->data == nullptr ||
        !std::equal(expected_ne.begin(), expected_ne.end(), dst->ne) ||
        dst->nb[0] != ggml_type_size(GGML_TYPE_F32) || dst->nb[1] != (size_t) ggml_row_size(GGML_TYPE_F32, D)) {
        return 0;
    }

    fused_state_cpy.data        = (float *) dst->data; // rollback group 0 (newest)
    fused_state_cpy.slot_stride = K > 1 ? (int64_t) (dst->nb[2] / sizeof(float)) : 0;

    // rs_replay: the next 4 real nodes may store the k, v, g, beta inputs into the pending rows
    if (gdn->src[6] != nullptr && gdn->src[3]->ne[0] == 1) {
        int    j = node_idx + skip + 1;
        int    skip_in = skip;
        float * in_dst[4];
        int64_t in_nb2[4];
        int64_t in_nb3[4];
        int i = 0;
        for (; i < 4 && j < cgraph->n_nodes; ++j) {
            const ggml_tensor * n = cgraph->nodes[j];
            if (ggml_cuda_is_view_or_noop(n)) {
                continue;
            }
            const ggml_tensor * in = gdn->src[1 + i];
            const ggml_tensor * d  = n->src[1];
            // the cpy reads the whole input, directly or through a view of the same data
            const ggml_tensor * s0 = n->src[0];
            const bool whole_in = s0 == in || (s0 != nullptr && s0->data == in->data && ggml_are_same_shape(s0, in) &&
                                               ggml_are_same_stride(s0, in));
            if (n->op != GGML_OP_CPY || (n->flags & GGML_TENSOR_FLAG_OUTPUT) || !whole_in ||
                d->type != GGML_TYPE_F32 || d->data == nullptr || !ggml_are_same_shape(d, in) ||
                d->nb[0] != sizeof(float) || d->nb[1] != d->ne[0]*sizeof(float) || d->nb[2] != d->ne[0]*d->ne[1]*sizeof(float)) {
                break;
            }
            in_dst[i] = (float *) d->data;
            in_nb2[i] = d->nb[2] / sizeof(float);
            in_nb3[i] = d->nb[3] / sizeof(float);
            skip_in   = j - node_idx;
            ++i;
        }
        if (i == 4) {
            for (int c = 0; c < 4; ++c) {
                fused_state_cpy.in_dst[c] = in_dst[c];
                fused_state_cpy.in_nb2[c] = in_nb2[c];
                fused_state_cpy.in_nb3[c] = in_nb3[c];
            }
            skip = skip_in;
        }
    }

    return skip;
}

// match ssm_scan + the strided cpy that scatters its state snapshots into the cache, so the kernel writes them and skips the cpy
static int ggml_cuda_try_ssm_scan_cache_fusion(
        const ggml_cgraph * cgraph, int node_idx, ggml_cuda_ssm_scan_fused_cache & fused_state_cpy) {
    const ggml_tensor * ssm = cgraph->nodes[node_idx];
    // the kernel skips the snapshot tail, so the scan output must not be a graph output
    if (ssm->op != GGML_OP_SSM_SCAN || ssm->type != GGML_TYPE_F32 || (ssm->flags & GGML_TENSOR_FLAG_OUTPUT)) {
        return 0;
    }

    const int64_t K = ggml_get_op_params_i32(ssm, 0); // snapshot slot count

    const ggml_tensor * s = ssm->src[0];
    const ggml_tensor * x = ssm->src[1];
    const ggml_tensor * A = ssm->src[3];

    const int64_t d_state = s->ne[0];
    const int64_t D       = d_state * s->ne[1] * x->ne[1]; // d_state * head_dim * n_head
    const int64_t n_tok   = x->ne[2];
    const int64_t n_seqs  = x->ne[3];

    // only the mamba-2 kernels (group scan and SSD) write to the cache; mamba-1 still uses the cpy
    if (A->nb[1] != sizeof(float) || (d_state != 96 && d_state != 128 && d_state != 256)) {
        return 0;
    }

    // the scan reads its input rows from the cache (picked by ids), so with more than one seq a seq can read a row that another seq writes in the same launch
    if (n_seqs != 1) {
        return 0;
    }

    const int64_t n_written = std::min<int64_t>(n_tok, K);
    const size_t  tail_off  = ggml_row_size(GGML_TYPE_F32, ggml_nelements(x));

    // snapshot cpy is the first real node after the scan (skip views/no-ops)
    const ggml_tensor * cpy  = nullptr;
    int                 skip = 0;
    for (int j = node_idx + 1; j < cgraph->n_nodes && cpy == nullptr; ++j) {
        const ggml_tensor * n = cgraph->nodes[j];
        if (ggml_cuda_is_view_or_noop(n)) {
            continue;
        }
        if (n->op != GGML_OP_CPY || (n->flags & GGML_TENSOR_FLAG_OUTPUT)) {
            return 0;
        }
        cpy  = n;
        skip = j - node_idx;
    }
    if (cpy == nullptr) {
        return 0;
    }

    const ggml_tensor * src = cpy->src[0]; // view of the scan snapshot tail
    const ggml_tensor * dst = cpy->src[1]; // cache view the kernel writes to

    // src must be this scan's snapshot tail (contiguous, at the tail offset)
    if (src->op != GGML_OP_VIEW || src->view_src != ssm || src->view_offs != tail_off ||
        !ggml_is_contiguous(src)) {
        return 0;
    }

    // dst is the [D, n_seqs, n_written] cache view; require nb[1] == D, the per-seq stride the kernel takes from src0->nb[3]
    const std::array<int64_t, GGML_MAX_DIMS> expected_ne = { D, n_seqs, n_written, 1 };
    if (dst->op != GGML_OP_VIEW || dst->type != GGML_TYPE_F32 || dst->data == nullptr ||
        !std::equal(expected_ne.begin(), expected_ne.end(), dst->ne) ||
        dst->nb[0] != ggml_type_size(GGML_TYPE_F32) || dst->nb[1] != (size_t) ggml_row_size(GGML_TYPE_F32, D)) {
        return 0;
    }

    fused_state_cpy.data        = (float *) dst->data; // rollback slot 0 (newest)
    fused_state_cpy.slot_stride = K > 1 ? (int64_t) (dst->nb[2] / sizeof(float)) : 0;
    return skip;
}

// expert group selection from build_moe_ffn (n_expert_groups > 1)
// src0/src1 index into this table, -1 is the (biased) probs, -2 is not checked
static const struct {
    ggml_op op;
    int     src0;
    int     src1;
} topk_moe_group_pattern[] = {
    { GGML_OP_RESHAPE,  -1, -2 }, //  0: [n_exp_per_group, n_expert_groups, n_tokens]
    { GGML_OP_RESHAPE,   0, -2 }, //  1: [1, n_exp_per_group, n_expert_groups, n_tokens]
    { GGML_OP_ARGSORT,   0, -2 }, //  2
    { GGML_OP_VIEW,      2, -2 }, //  3: top-2 per group
    { GGML_OP_GET_ROWS,  1,  3 }, //  4
    { GGML_OP_RESHAPE,   4, -2 }, //  5
    { GGML_OP_SUM_ROWS,  5, -2 }, //  6: group scores
    { GGML_OP_RESHAPE,   6, -2 }, //  7
    { GGML_OP_ARGSORT,   7, -2 }, //  8
    { GGML_OP_VIEW,      8, -2 }, //  9: top n_group_used groups
    { GGML_OP_GET_ROWS,  0,  9 }, // 10
    { GGML_OP_FILL,      0, -2 }, // 11
    { GGML_OP_SET_ROWS, 10,  9 }, // 12: unused groups -> -inf
    { GGML_OP_RESHAPE,  12, -2 }, // 13: [n_expert, n_tokens]
};

static bool ggml_cuda_topk_moe_group_fusion(const struct ggml_cgraph * cgraph, int node_idx, const ggml_tensor * selection, ggml_cuda_topk_moe_args & args) {
    const int n_ops = (int) std::size(topk_moe_group_pattern);
    if (node_idx + n_ops > cgraph->n_nodes) {
        return false;
    }

    ggml_tensor ** nodes = cgraph->nodes + node_idx;
    auto src_ok = [&](const ggml_tensor * src, int idx) {
        return idx == -2 || src == (idx == -1 ? selection : nodes[idx]);
    };

    for (int i = 0; i < n_ops; i++) {
        const auto & p = topk_moe_group_pattern[i];
        if (nodes[i]->op != p.op || !src_ok(nodes[i]->src[0], p.src0) || !src_ok(nodes[i]->src[1], p.src1)) {
            return false;
        }
    }

    const int n_groups     = nodes[0]->ne[1];
    const int n_group_used = nodes[9]->ne[0];

    if (nodes[3]->ne[0] != 2 || nodes[12]->src[2] != nodes[11] || ggml_get_op_params_f32(nodes[11], 0) != -INFINITY ||
            n_groups > WARP_SIZE) {
        return false;
    }

    args.n_groups     = n_groups;
    args.n_group_used = n_group_used;
    return true;
}

static bool ggml_cuda_topk_moe_fusion(const struct ggml_cgraph * cgraph, int node_idx, ggml_cuda_topk_moe_args & args) {
    args.sigmoid         = false;
    args.sqrt_softplus   = false;
    args.softmax         = false;
    args.delayed_softmax = false;
    args.prob_bias       = false;
    args.norm            = false;
    args.norm_bias       = false;
    args.n_groups        = 0;
    args.n_group_used    = 0;

    const int      n_nodes = cgraph->n_nodes;
    ggml_tensor ** nodes   = cgraph->nodes;

    if (nodes[node_idx]->op == GGML_OP_SOFT_MAX) {
        args.softmax = true;
    }

    if (nodes[node_idx]->op == GGML_OP_UNARY) {
        const ggml_unary_op unary_op = ggml_get_unary_op(nodes[node_idx]);
        if (unary_op == GGML_UNARY_OP_SIGMOID) {
            args.sigmoid = true;
        } else if (unary_op == GGML_UNARY_OP_SOFTPLUS && node_idx + 1 < n_nodes &&
                   nodes[node_idx + 1]->op == GGML_OP_SQRT && nodes[node_idx + 1]->src[0] == nodes[node_idx]) {
            // sqrt(softplus(x)) scoring (DeepSeek-V4)
            args.sqrt_softplus = true;
            node_idx++;
        } else {
            return false;
        }
    }

    if (nodes[node_idx]->op == GGML_OP_ARGSORT) {
        args.delayed_softmax = true;
    }

    node_idx++;

    if (args.sigmoid || args.sqrt_softplus || args.softmax) {
        // SOFTMAX -> RESHAPE
        if (node_idx >= n_nodes || nodes[node_idx]->op != GGML_OP_RESHAPE ||
                nodes[node_idx]->src[0] != nodes[node_idx - 1]) {
            return false;
        }
        ggml_tensor * probs_reshaped = nodes[node_idx];
        node_idx++;

        if (node_idx >= n_nodes) {
            return false;
        }

        // src of bias add is the unreshaped probs (-2 instead of -1)
        const ggml_tensor * selection = nodes[node_idx - 2];
        if (nodes[node_idx]->op == GGML_OP_ADD && nodes[node_idx]->src[0] == selection) {
            args.prob_bias = true;
            selection = nodes[node_idx];
            node_idx++;
        }

        if (ggml_cuda_topk_moe_group_fusion(cgraph, node_idx, selection, args)) {
            node_idx += (int) std::size(topk_moe_group_pattern);
            selection = nodes[node_idx - 1];
        }

        // RESHAPE/ADD/group mask -> ARGSORT
        if (node_idx >= n_nodes || nodes[node_idx]->op != GGML_OP_ARGSORT || nodes[node_idx]->src[0] != selection) {
            return false;
        }

        node_idx++;

        // ARGSORT-> VIEW
        if (node_idx >= n_nodes || nodes[node_idx]->op != GGML_OP_VIEW ||
                nodes[node_idx]->src[0] != nodes[node_idx - 1]) {
            return false;
        }

        // kept groups must hold all used experts
        if (args.n_groups > 0 && nodes[node_idx]->ne[0] > args.n_group_used * (probs_reshaped->ne[1] / args.n_groups)) {
            return false;
        }
        node_idx++;

        if (node_idx >= n_nodes || nodes[node_idx]->op != GGML_OP_GET_ROWS) {
            return false;
        }

        // GET_ROWS
        if (nodes[node_idx]->src[0] != probs_reshaped || nodes[node_idx]->src[1] != nodes[node_idx - 1]) {
            return false;
        }
        node_idx++;
    } else if (args.delayed_softmax) {
        if (node_idx - 2 < 0) {
            return false;
        }
        ggml_tensor * probs_reshaped = nodes[node_idx - 2];

        // VIEW->ARGSORT
        if (node_idx >= n_nodes || nodes[node_idx]->op != GGML_OP_VIEW ||
            nodes[node_idx]->src[0] != nodes[node_idx - 1]) {
            return false;
        }
        node_idx++;

        // GET_ROWS
        if (node_idx >= n_nodes || nodes[node_idx]->src[1] != nodes[node_idx - 1] ||
                nodes[node_idx]->src[0] != probs_reshaped) {
            return false;
        }
        node_idx++;

        static const std::vector<ggml_op> remaining_ops = { GGML_OP_RESHAPE, GGML_OP_SOFT_MAX, GGML_OP_RESHAPE };

        for (const ggml_op op : remaining_ops) {
            if (node_idx >= n_nodes || nodes[node_idx]->op != op || nodes[node_idx]->src[0] != nodes[node_idx - 1]) {
                return false;
            }
            node_idx++;
        }
    }

    // At this point we can check for norm + scale. Everything is now at least valid till the norm
    if (node_idx >= n_nodes) {
        return true;
    }

    if (nodes[node_idx]->op == GGML_OP_RESHAPE) {
        //check RESHAPE->SUM_ROWS->CLAMP|SCALE->DIV->RESHAPE
        static const std::vector<ggml_op> norm_ops = { GGML_OP_RESHAPE, GGML_OP_SUM_ROWS };

        args.norm = true;
        for (const ggml_op op : norm_ops) {
            if (nodes[node_idx]->op == op && nodes[node_idx]->src[0] == nodes[node_idx - 1]) {
                node_idx++;
            } else {
                args.norm = false;
                return true;
            }
        }

        // the sum is clamped from below, or a SCALE with scale 1 adds a bias (DeepSeek-V4.1, Inkling 2)
        const ggml_tensor * denom = node_idx < n_nodes ? nodes[node_idx] : nullptr;
        const bool is_clamp = denom && denom->op == GGML_OP_CLAMP;
        const bool is_bias  = denom && denom->op == GGML_OP_SCALE && ggml_get_op_params_f32(denom, 0) == 1.0f;
        if ((!is_clamp && !is_bias) || denom->src[0] != nodes[node_idx - 1]) {
            args.norm = false;
            return true;
        }
        args.norm_bias = is_bias;
        node_idx++;

        // DIV <- CLAMP|SCALE, RESHAPE
        if (nodes[node_idx]->op != GGML_OP_DIV || nodes[node_idx]->src[1] != nodes[node_idx - 1] ||
            nodes[node_idx]->src[0] != nodes[node_idx - 3]) {
            args.norm = false;
            return true;
        }
        node_idx++;

        if (nodes[node_idx]->op != GGML_OP_RESHAPE || nodes[node_idx]->src[0] != nodes[node_idx - 1]) {
            args.norm = false;
            return true;
        }

        node_idx++;
    }

    if (nodes[node_idx]->op == GGML_OP_SCALE && nodes[node_idx]->src[0] == nodes[node_idx - 1]) {
        args.scale = true;
    }

    return true;
}

// returns whether the write (out) nodes overwrite the read nodes in operation
// may_alias is a src that the fused kernel reads completely before it writes over it,
// a contiguous src with the same type, data and size as may_alias (e.g. a reshape of it) is skipped too
static bool ggml_cuda_check_fusion_memory_ranges(const ggml_cgraph * cgraph,
                                                 const int           node_idx,
                                                 const int           node_count,
                                                 const int *         out_nodes,
                                                 const int           out_count,
                                                 const ggml_tensor * may_alias = nullptr) {
    auto nodes_overlap = [&](const ggml_tensor * a, const ggml_tensor * b) {
        const int64_t a_start = (int64_t) a->data;
        const int64_t a_end   = a_start + ggml_backend_buft_get_alloc_size(a->buffer->buft, a);

        const int64_t b_start = (int64_t) b->data;
        const int64_t b_end   = b_start + ggml_backend_buft_get_alloc_size(b->buffer->buft, b);

        if ((b_start <= a_start && a_start < b_end) || (a_start <= b_start && b_start < a_end)) {
            return true;
        }

        return false;
    };

    bool is_ok = true;

    for (int i = 0; i < out_count; ++i) {
        const ggml_tensor * dst = cgraph->nodes[out_nodes[i]];

        for (int j = node_idx; j < node_idx + node_count; ++j) {
            // Loop over all srcs of all nodes in the fusion. If the src overlaps
            // the destination and the src is not an intermediate node that's being
            // elided, then disable fusion.

            for (int src_idx = 0; src_idx < GGML_MAX_SRC; ++src_idx) {
                const ggml_tensor * src = cgraph->nodes[j]->src[src_idx];

                if (!src || src->op == GGML_OP_NONE || src == may_alias ||
                    (may_alias && src->data == may_alias->data && src->type == may_alias->type &&
                     ggml_nbytes(src) == ggml_nbytes(may_alias) && ggml_is_contiguous(src) && ggml_is_contiguous(may_alias))) {
                    continue;
                }

                if (nodes_overlap(dst, src)) {
                    bool found = false;

                    for (int k = node_idx; k < j; ++k) {
                        if (cgraph->nodes[k] == src) {
                            found = true;
                            break;
                        }
                    }

                    if (!found) {
                        is_ok = false;
                        break;
                    }
                }
            }
        }
    }

    return is_ok;
}

// The long form spans 2*k + 1 nodes. ggml_can_fuse_subgraph() accepts at most
// 31 nodes, so k <= 15; larger values use the per-operation path.
static constexpr int MOE_WEIGHTED_REDUCTION_MAX_EXPERTS = 15;

struct ggml_cuda_moe_weighted_reduction_match {
    const ggml_tensor * experts      = nullptr;
    const ggml_tensor * expert_scale = nullptr;
    const ggml_tensor * weights      = nullptr;
    ggml_tensor *       dst          = nullptr;
    int                 node_count   = 0;
};

static bool ggml_cuda_match_moe_weighted_reduction(
        const ggml_cgraph * cgraph,
        int node_idx,
        ggml_cuda_moe_weighted_reduction_match & match) {
    // the experts, the products, the views and the sums are all F32 or all BF16, the router weights F32
    const ggml_tensor * first = cgraph->nodes[node_idx];
    if (first->op != GGML_OP_MUL || (first->type != GGML_TYPE_F32 && first->type != GGML_TYPE_BF16) || !ggml_is_contiguous(first)) {
        return false;
    }
    const ggml_type act_type = first->type;

    auto split_mul = [](const ggml_tensor * mul, const ggml_tensor *& full, const ggml_tensor *& broadcast) {
        auto is_weights = [mul](const ggml_tensor * tensor) {
            return tensor && tensor->type == GGML_TYPE_F32 && ggml_is_contiguous(tensor) && tensor->ne[0] == 1 &&
                tensor->ne[1] == mul->ne[1] && tensor->ne[2] == mul->ne[2] && tensor->ne[3] == mul->ne[3];
        };
        auto is_experts = [mul](const ggml_tensor * tensor) {
            return tensor && tensor->type == mul->type && ggml_is_contiguous(tensor) &&
                ggml_are_same_shape(tensor, mul);
        };

        if (is_experts(mul->src[0]) && is_weights(mul->src[1])) {
            full      = mul->src[0];
            broadcast = mul->src[1];
            return true;
        }
        if (is_experts(mul->src[1]) && is_weights(mul->src[0])) {
            full      = mul->src[1];
            broadcast = mul->src[0];
            return true;
        }
        return false;
    };

    const ggml_tensor * weighted     = first;
    const ggml_tensor * experts      = nullptr;
    const ggml_tensor * expert_scale = nullptr;
    const ggml_tensor * weights      = nullptr;
    int                 mul_count    = 1;

    // Match both structural forms:
    //   (experts * expert_scale) * router_weight
    //   experts * router_weight
    // The matcher does not depend on the model or quantization type.
    if (node_idx + 1 < cgraph->n_nodes) {
        const ggml_tensor * second = cgraph->nodes[node_idx + 1];
        const ggml_tensor * scaled = nullptr;
        const ggml_tensor * route  = nullptr;
        const ggml_tensor * raw    = nullptr;
        const ggml_tensor * scale  = nullptr;
        if (second->op == GGML_OP_MUL && second->type == act_type && ggml_is_contiguous(second) &&
                split_mul(second, scaled, route) && scaled == first && split_mul(first, raw, scale)) {
            weighted     = second;
            experts      = raw;
            expert_scale = scale;
            weights      = route;
            mul_count    = 2;
        }
    }

    if (experts == nullptr && !split_mul(first, experts, weights)) {
        return false;
    }

    const int     n_expert_used = (int) weighted->ne[1];
    const int64_t n_tokens      = weighted->ne[2] * weighted->ne[3];
    if (n_expert_used < 2 || n_expert_used > MOE_WEIGHTED_REDUCTION_MAX_EXPERTS) {
        return false;
    }

    const int node_count = 2 * n_expert_used + mul_count - 1;
    if (node_idx + node_count > cgraph->n_nodes) {
        return false;
    }

    std::vector<ggml_op> ops(node_count, GGML_OP_VIEW);
    ops[0] = GGML_OP_MUL;
    if (mul_count == 2) {
        ops[1] = GGML_OP_MUL;
    }
    std::vector<const ggml_tensor *> views;
    views.reserve(n_expert_used);
    const ggml_tensor * previous = nullptr;
    int n_adds = 0;
    for (int offset = mul_count; offset < node_count; ++offset) {
        const ggml_tensor * candidate = cgraph->nodes[node_idx + offset];
        ops[offset] = candidate->op;

        if (candidate->op == GGML_OP_VIEW) {
            const int expert = (int) views.size();
            if (expert >= n_expert_used || candidate->src[0] != weighted || candidate->view_src != weighted ||
                    candidate->type != act_type || candidate->ne[0] != weighted->ne[0] ||
                    candidate->ne[1] != n_tokens || candidate->ne[2] != 1 || candidate->ne[3] != 1 ||
                    candidate->nb[0] != weighted->nb[0] || candidate->nb[1] != weighted->nb[2] ||
                    candidate->view_offs != (size_t) expert * weighted->nb[1]) {
                return false;
            }
            views.push_back(candidate);
            continue;
        }

        if (candidate->op != GGML_OP_ADD || views.size() < 2 || n_adds + 1 >= (int) views.size()) {
            return false;
        }
        const ggml_tensor * lhs = n_adds == 0 ? views[0] : previous;
        const ggml_tensor * rhs = views[n_adds + 1];
        if (candidate->src[0] != lhs || candidate->src[1] != rhs || candidate->type != act_type) {
            return false;
        }
        previous = candidate;
        ++n_adds;
    }

    if ((int) views.size() != n_expert_used || n_adds != n_expert_used - 1 || previous == nullptr) {
        return false;
    }
    if (!ggml_is_contiguous(previous) || previous->ne[0] != weighted->ne[0] ||
            previous->ne[1] != n_tokens || previous->ne[2] != 1 || previous->ne[3] != 1) {
        return false;
    }

    const int output_idx = node_idx + node_count - 1;
    if (!ggml_can_fuse_subgraph(cgraph, node_idx, node_count, ops.data(), &output_idx, 1)) {
        return false;
    }

    match.experts      = experts;
    match.expert_scale = expert_scale;
    match.weights      = weights;
    match.dst          = cgraph->nodes[output_idx];
    match.node_count   = node_count;
    return true;
}


static bool ggml_cuda_can_fuse(const struct ggml_cgraph *                cgraph,
                               int                                       node_idx,
                               std::initializer_list<enum ggml_op>       ops,
                               std::initializer_list<enum ggml_unary_op> unary_ops) {
#ifndef NDEBUG
    const size_t num_unary = std::count(ops.begin(), ops.end(), GGML_OP_UNARY);
    GGML_ASSERT(unary_ops.size() == num_unary);
#endif

    const auto is_equal = [](const std::initializer_list<enum ggml_op> & list1,
                             const std::initializer_list<enum ggml_op> & list2) {
        return std::equal(list1.begin(), list1.end(), list2.begin(), list2.end());
    };

    std::initializer_list<enum ggml_op> mul_mat_bias_glu_ops    = { GGML_OP_MUL_MAT,    GGML_OP_ADD,    GGML_OP_MUL_MAT,    GGML_OP_ADD,    GGML_OP_GLU };
    std::initializer_list<enum ggml_op> mul_mat_id_bias_glu_ops = { GGML_OP_MUL_MAT_ID, GGML_OP_ADD_ID, GGML_OP_MUL_MAT_ID, GGML_OP_ADD_ID, GGML_OP_GLU };

    std::initializer_list<enum ggml_op> mul_mat_id_glu_ops = { GGML_OP_MUL_MAT_ID, GGML_OP_MUL_MAT_ID, GGML_OP_GLU };
    std::initializer_list<enum ggml_op> mul_mat_glu_ops    = { GGML_OP_MUL_MAT,    GGML_OP_MUL_MAT,    GGML_OP_GLU };

    if ((is_equal(mul_mat_bias_glu_ops, ops) || is_equal(mul_mat_id_bias_glu_ops, ops)) &&
        ggml_can_fuse_subgraph(cgraph, node_idx, ops, { node_idx + 4 })) {
        const ggml_tensor * ffn_gate      = cgraph->nodes[node_idx];
        const ggml_tensor * ffn_gate_bias = cgraph->nodes[node_idx + 1];
        const ggml_tensor * ffn_up        = cgraph->nodes[node_idx + 2];
        const ggml_tensor * ffn_up_bias   = cgraph->nodes[node_idx + 3];
        const ggml_tensor * glu           = cgraph->nodes[node_idx + 4];

        if (ggml_cuda_should_fuse_mul_mat(ffn_up, ffn_gate, glu, ffn_up_bias, ffn_gate_bias)) {
            int out_nodes[] = { node_idx + 4 };
            return ggml_cuda_check_fusion_memory_ranges(cgraph, node_idx, (int)ops.size(), out_nodes, 1);
        }
    }

    if ((is_equal(mul_mat_id_glu_ops, ops) || is_equal(mul_mat_glu_ops, ops)) &&
        ggml_can_fuse_subgraph(cgraph, node_idx, ops, { node_idx + 2 })) {
        const ggml_tensor * ffn_gate = cgraph->nodes[node_idx];
        const ggml_tensor * ffn_up   = cgraph->nodes[node_idx + 1];
        const ggml_tensor * glu      = cgraph->nodes[node_idx + 2];

        if (ggml_cuda_should_fuse_mul_mat(ffn_up, ffn_gate, glu)) {
            // mmvq quantizes src1 into a pool buffer before the matmul writes, so the output may overlap src1
            const bool src1_quantized = !ggml_cuda_should_fuse_mul_mat_vec_f(ffn_up, ffn_gate) &&
                (ggml_cuda_should_fuse_mul_mat_vec_q(ffn_up) || ggml_cuda_should_fuse_mmvq_glu_dense(ffn_up, ffn_gate, glu));
            int out_nodes[] = { node_idx + 2 };
            return ggml_cuda_check_fusion_memory_ranges(cgraph, node_idx, (int)ops.size(), out_nodes, 1, src1_quantized ? ffn_up->src[1] : nullptr);
        }
    }

    std::initializer_list<enum ggml_op> rms_norm_mul_rope_ops          = { GGML_OP_RMS_NORM, GGML_OP_MUL, GGML_OP_ROPE };
    std::initializer_list<enum ggml_op> rms_norm_mul_rope_set_rows_ops = { GGML_OP_RMS_NORM, GGML_OP_MUL, GGML_OP_ROPE, GGML_OP_VIEW, GGML_OP_SET_ROWS };

    if (is_equal(rms_norm_mul_rope_set_rows_ops, ops) && ggml_can_fuse_subgraph(cgraph, node_idx, ops, { node_idx + 4 })) {
        const ggml_tensor * rms_norm = cgraph->nodes[node_idx];
        const ggml_tensor * mul      = cgraph->nodes[node_idx + 1];
        const ggml_tensor * rope     = cgraph->nodes[node_idx + 2];
        const ggml_tensor * view     = cgraph->nodes[node_idx + 3];
        const ggml_tensor * set_rows = cgraph->nodes[node_idx + 4];

        const bool is_quant_sr = set_rows->type == GGML_TYPE_Q8_0 || set_rows->type == GGML_TYPE_Q4_0;
        if (ggml_check_edges(cgraph, node_idx, {{1, 0, 0}, {2, 0, 1}, {3, 0, 2}, {4, 0, 3}}) &&
            ggml_cuda_should_fuse_rms_norm_mul_rope(rms_norm, mul, rope) &&
            ggml_cuda_should_fuse_rope_set_rows(rope, view, set_rows) &&
            (!is_quant_sr || (set_rows->src[1]->type == GGML_TYPE_I64 && rms_norm->src[0]->ne[0] <= 4096))) {
            int out_nodes[] = { node_idx + 4 };
            return ggml_cuda_check_fusion_memory_ranges(cgraph, node_idx, (int)ops.size(), out_nodes, 1);
        }
    }

    if (is_equal(rms_norm_mul_rope_ops, ops) && ggml_can_fuse(cgraph, node_idx, ops)) {
        const ggml_tensor * rms_norm = cgraph->nodes[node_idx];
        const ggml_tensor * mul      = cgraph->nodes[node_idx + 1];
        const ggml_tensor * rope     = cgraph->nodes[node_idx + 2];

        if (ggml_cuda_should_fuse_rms_norm_mul_rope(rms_norm, mul, rope)) {
            // a block reads its row before it writes it, so the output may be the norm input itself but must not overlap it otherwise
            const ggml_tensor * x = rms_norm->src[0];
            const bool x_in_place = x->data == rope->data && ggml_are_same_stride(x, rope);
            int out_nodes[] = { node_idx + 2 };
            return ggml_cuda_check_fusion_memory_ranges(cgraph, node_idx, (int)ops.size(), out_nodes, 1, x_in_place ? x : nullptr);
        }
        return false;
    }

    std::initializer_list<enum ggml_op> rope_set_rows_ops = { GGML_OP_ROPE, GGML_OP_VIEW, GGML_OP_SET_ROWS };

    if (is_equal(rope_set_rows_ops, ops) && ggml_can_fuse_subgraph(cgraph, node_idx, ops, { node_idx + 2 })) {
        const ggml_tensor * rope     = cgraph->nodes[node_idx];
        const ggml_tensor * view     = cgraph->nodes[node_idx + 1];
        const ggml_tensor * set_rows = cgraph->nodes[node_idx + 2];

        if (ggml_cuda_should_fuse_rope_set_rows(rope, view, set_rows)) {
            int out_nodes[] = { node_idx + 2 };
            return ggml_cuda_check_fusion_memory_ranges(cgraph, node_idx, (int)ops.size(), out_nodes, 1);
        }
    }

    // scale_out*sigmoid(scale_in*post) as the hc_post weights (qwen4exp hc_combine)
    std::initializer_list<enum ggml_op> hc_post_gate_ops = { GGML_OP_SCALE, GGML_OP_UNARY, GGML_OP_SCALE, GGML_OP_DSV4_HC_POST };

    if (is_equal(hc_post_gate_ops, ops) && ggml_can_fuse_subgraph(cgraph, node_idx, ops, { node_idx + 3 })) {
        const ggml_tensor * scale_in  = cgraph->nodes[node_idx];
        const ggml_tensor * sigmoid   = cgraph->nodes[node_idx + 1];
        const ggml_tensor * scale_out = cgraph->nodes[node_idx + 2];

        // the chain must feed hc_post->src[2]; a bias on either scale is not handled
        if (ggml_check_edges(cgraph, node_idx, {{1, 0, 0}, {2, 0, 1}, {3, 2, 2}}) &&
            ggml_get_unary_op(sigmoid) == GGML_UNARY_OP_SIGMOID &&
            ggml_get_op_params_f32(scale_in, 1) == 0.0f && ggml_get_op_params_f32(scale_out, 1) == 0.0f &&
            scale_in->src[0]->type == scale_out->type &&
            ggml_are_same_shape(scale_in->src[0], scale_out)) {
            int out_nodes[] = { node_idx + 3 };
            return ggml_cuda_check_fusion_memory_ranges(cgraph, node_idx, (int)ops.size(), out_nodes, 1);
        }
        return false;
    }

    // scale_out*sigmoid(post) as the hc_post weights (qwen4exp hc_combine when inject was already scaled in hc_mix)
    std::initializer_list<enum ggml_op> hc_post_gate_ops_3 = { GGML_OP_UNARY, GGML_OP_SCALE, GGML_OP_DSV4_HC_POST };

    if (is_equal(hc_post_gate_ops_3, ops) && ggml_can_fuse_subgraph(cgraph, node_idx, ops, { node_idx + 2 })) {
        const ggml_tensor * sigmoid   = cgraph->nodes[node_idx];
        const ggml_tensor * scale_out = cgraph->nodes[node_idx + 1];

        if (ggml_check_edges(cgraph, node_idx, {{1, 0, 0}, {2, 2, 1}}) &&
            ggml_get_unary_op(sigmoid) == GGML_UNARY_OP_SIGMOID &&
            ggml_get_op_params_f32(scale_out, 1) == 0.0f &&
            sigmoid->src[0]->type == scale_out->type &&
            ggml_are_same_shape(sigmoid->src[0], scale_out)) {
            int out_nodes[] = { node_idx + 2 };
            return ggml_cuda_check_fusion_memory_ranges(cgraph, node_idx, (int)ops.size(), out_nodes, 1);
        }
        return false;
    }

    if (!ggml_can_fuse(cgraph, node_idx, ops)) {
        return false;
    }

    if ((ops.size() == 2 || ops.size() == 3) && ops.begin()[0] == GGML_OP_NORM && ops.begin()[1] == GGML_OP_MUL) {
        const ggml_tensor * norm   = cgraph->nodes[node_idx];
        const ggml_tensor * mul    = cgraph->nodes[node_idx + 1];
        const ggml_tensor * weight = mul->src[0] == norm ? mul->src[1] : mul->src[0];
        if (norm->src[0]->type != GGML_TYPE_F32 || norm->type != GGML_TYPE_F32 || mul->type != GGML_TYPE_F32 ||
            weight->type != GGML_TYPE_F32 || !ggml_is_vector(weight) || weight->ne[0] != norm->ne[0] ||
            !ggml_is_contiguous(weight)) {
            return false;
        }
        if (ops.size() == 3) {
            const ggml_tensor * add  = cgraph->nodes[node_idx + 2];
            const ggml_tensor * bias = add->src[0] == mul ? add->src[1] : add->src[0];
            if (ops.begin()[2] != GGML_OP_ADD || add->type != GGML_TYPE_F32 || bias->type != GGML_TYPE_F32 ||
                !ggml_is_vector(bias) || bias->ne[0] != norm->ne[0] || !ggml_is_contiguous(bias)) {
                return false;
            }
        }
        return true;
    }

    if ((ops.size() == 2 || ops.size() == 3) && ops.begin()[0] == GGML_OP_RMS_NORM && ops.begin()[1] == GGML_OP_MUL) {
        const ggml_tensor *rms_norm = cgraph->nodes[node_idx];
        const ggml_tensor *mul      = cgraph->nodes[node_idx+1];
        const ggml_tensor *add      = nullptr;

        if (ops.size() == 3 && ops.begin()[2] == GGML_OP_ADD) {
            add = cgraph->nodes[node_idx+2];
        }

        // the mul operand is a norm weight, which model files store as F32;
        // the add operand is an F32 bias or a residual with the type of x
        const ggml_type type = rms_norm->type;
        if ((type != GGML_TYPE_F32 && type != GGML_TYPE_BF16) || rms_norm->src[0]->type != type) {
            return false;
        }

        const ggml_tensor * mul_src = mul->src[0] == rms_norm ? mul->src[1] : mul->src[0];
        if (mul_src->type != GGML_TYPE_F32 || mul->type != type) {
            return false;
        }

        if (add) {
            const ggml_tensor * add_src = add->src[0] == mul ? add->src[1] : add->src[0];
            if ((add_src->type != GGML_TYPE_F32 && add_src->type != type) || add->type != type) {
                return false;
            }
        }

        //if rms norm is the B operand, then we don't handle broadcast
        if (rms_norm == mul->src[1] && !ggml_are_same_shape(mul->src[0], rms_norm)) {
            return false;
        }

        //rms_norm kernel assumes contiguous rows
        if (!ggml_is_contiguous_rows(mul->src[0]) || !ggml_is_contiguous_rows(mul->src[1])) {
            return false;
        }

        if (add && (!ggml_is_contiguous(add->src[0]) || !ggml_is_contiguous_rows(add->src[1]))) {
            return false;
        }

        return true;
    }

    if (ops.size() == 2 && ops.begin()[0] == GGML_OP_RMS_NORM && ops.begin()[1] == GGML_OP_SCALE) {
        const ggml_tensor * rms_norm = cgraph->nodes[node_idx];
        const ggml_tensor * scale    = cgraph->nodes[node_idx+1];

        if (rms_norm->src[0]->type != GGML_TYPE_F32 || rms_norm->type != GGML_TYPE_F32) {
            return false;
        }

        float bias;
        memcpy(&bias, (const float *) scale->op_params + 1, sizeof(float));

        return bias == 0.0f && scale->type == GGML_TYPE_F32;
    }

    if (ops.size() == 2 && ops.begin()[0] == GGML_OP_SSM_CONV && ops.begin()[1] == GGML_OP_UNARY
     && unary_ops.size() == 1 && unary_ops.begin()[0] == GGML_UNARY_OP_SILU) {
        const ggml_tensor * ssm_conv = cgraph->nodes[node_idx];
        const ggml_tensor * silu     = cgraph->nodes[node_idx+1];
        if (ggml_get_unary_op(silu) != unary_ops.begin()[0]) {
            return false;
        }

        if (ssm_conv->type != GGML_TYPE_F32 || silu->type != GGML_TYPE_F32) {
            return false;
        }

        return true;
    }

    if (ops.size() == 3 && ops.begin()[0] == GGML_OP_SSM_CONV && ops.begin()[1] == GGML_OP_ADD
     && ops.begin()[2] == GGML_OP_UNARY && unary_ops.size() == 1 && unary_ops.begin()[0] == GGML_UNARY_OP_SILU) {
        const ggml_tensor * ssm_conv = cgraph->nodes[node_idx];
        const ggml_tensor * add      = cgraph->nodes[node_idx+1];
        const ggml_tensor * silu     = cgraph->nodes[node_idx+2];
        if (ggml_get_unary_op(silu) != unary_ops.begin()[0]) {
            return false;
        }

        if (ssm_conv->type != GGML_TYPE_F32 || add->type != GGML_TYPE_F32 || silu->type != GGML_TYPE_F32) {
            return false;
        }

        // ADD must consume ssm_conv's output and broadcast a 1-D channel-wise bias.
        const ggml_tensor * bias = (add->src[0] == ssm_conv) ? add->src[1] : add->src[0];
        if (bias->type != GGML_TYPE_F32 || !ggml_is_contiguous(bias)) {
            return false;
        }
        if (ggml_nelements(bias) != ssm_conv->ne[0] || bias->ne[0] != ssm_conv->ne[0]) {
            return false;
        }

        return true;
    }

    if (ops.size() == 2 && ops.begin()[0] == GGML_OP_UNARY && ops.begin()[1] == GGML_OP_MUL
     && unary_ops.size() == 1 && (unary_ops.begin()[0] == GGML_UNARY_OP_SILU || unary_ops.begin()[0] == GGML_UNARY_OP_SIGMOID || unary_ops.begin()[0] == GGML_UNARY_OP_SOFTPLUS)) {
        const ggml_tensor * unary = cgraph->nodes[node_idx];
        const ggml_tensor * mul   = cgraph->nodes[node_idx+1];

        if (ggml_get_unary_op(unary) != unary_ops.begin()[0]) {
            return false;
        }

        if (unary->type != GGML_TYPE_F32 && unary->type != GGML_TYPE_F16 && unary->type != GGML_TYPE_BF16) {
            return false;
        }

        if (unary->type != mul->type) {
            return false;
        }

        const ggml_tensor * other = (mul->src[0] == unary) ? mul->src[1] : mul->src[0];
        if (other->type != unary->type) {
            return false;
        }
        if (!ggml_is_contiguous_1(other) || !ggml_is_contiguous_1(unary->src[0]) || !ggml_are_same_shape(other, unary)) {
            return false;
        }

        return true;
    }

    if (ops.size() == 2 && ops.begin()[0] == GGML_OP_UNARY && ops.begin()[1] == GGML_OP_SQR
     && unary_ops.size() == 1 && unary_ops.begin()[0] == GGML_UNARY_OP_RELU) {
        const ggml_tensor * unary = cgraph->nodes[node_idx];
        const ggml_tensor * sqr   = cgraph->nodes[node_idx+1];

        if (ggml_get_unary_op(unary) != GGML_UNARY_OP_RELU) {
            return false;
        }

        if (unary->type != GGML_TYPE_F32 && unary->type != GGML_TYPE_F16) {
            return false;
        }

        if (unary->type != sqr->type) {
            return false;
        }

        if (!ggml_is_contiguous(unary->src[0])) {
            return false;
        }

        return true;
    }

    if (ops.size() == 3 && ops.begin()[0] == GGML_OP_SCALE && ops.begin()[1] == GGML_OP_UNARY && ops.begin()[2] == GGML_OP_SCALE
     && unary_ops.size() == 1 && unary_ops.begin()[0] == GGML_UNARY_OP_TANH) {
        const ggml_tensor *scale  = cgraph->nodes[node_idx];
        const ggml_tensor *tanh   = cgraph->nodes[node_idx+1];
        const ggml_tensor *scale2 = cgraph->nodes[node_idx+2];

        // the fused softcap kernel is F32 only
        if (scale->src[0]->type != GGML_TYPE_F32 || scale->type != GGML_TYPE_F32) {
            return false;
        }

        // TODO: make the fused softcap kernel stride aware, it reads src and writes dst as dense
        if (!ggml_is_contiguous(scale->src[0]) || !ggml_is_contiguous(scale2)) {
            return false;
        }

        if (ggml_get_unary_op(tanh) != GGML_UNARY_OP_TANH) {
            return false;
        }

        // Check for bias
        if (ggml_get_op_params_f32(scale, 1) != 0.0f || ggml_get_op_params_f32(scale2, 1) != 0.0f) {
            return false;
        }

        return true;
    }

    return false;
}

// fused op chains of the Inkling 2 graph (inkling2.cuh, ggml_cuda_op_l2_clip)

static bool ggml_cuda_tensors_overlap(const ggml_tensor * a, const ggml_tensor * b) {
    const char * a0 = (const char *) a->data;
    const char * b0 = (const char *) b->data;
    const char * a1 = a0 + ggml_backend_buft_get_alloc_size(a->buffer->buft, a);
    const char * b1 = b0 + ggml_backend_buft_get_alloc_size(b->buffer->buft, b);
    return a0 < b1 && b0 < a1;
}

bool ggml_cuda_should_fold_mmvq_scale(const ggml_tensor * dst) {
    const ggml_tensor * scale = ggml_get_src_scale(dst, 0);
    // A separate pass rounds BF16 results before scaling.
    return dst->src[0]->type == GGML_TYPE_NVFP4 && dst->type == GGML_TYPE_F32 && dst->ne[1] > 1 &&
           ggml_cuda_mm_weight_scale_fusable(dst) && ggml_cuda_is_aligned(scale, sizeof(float)) &&
           !ggml_cuda_tensors_overlap(scale, dst);
}

static int ggml_cuda_match_mul_mat_pair(const ggml_cgraph * cgraph, int i, bool check_batch_size = true) {
    const ggml_tensor * a = cgraph->nodes[i];
    if (a->op != GGML_OP_MUL_MAT || (check_batch_size && (a->src[1]->ne[1] < 2 || a->src[1]->ne[1] > MMVQ_MAX_BATCH_SIZE))) {
        return 0;
    }
    int j = i + 1;
    // ignore ggml_is_empty when computing alloc deps so n_outputs == 0 keeps the same dep node count
    while (j < cgraph->n_nodes && (check_batch_size ? ggml_cuda_is_view_or_noop(cgraph->nodes[j])
                                                    : (cgraph->nodes[j]->op == GGML_OP_RESHAPE || cgraph->nodes[j]->op == GGML_OP_TRANSPOSE ||
                                                       cgraph->nodes[j]->op == GGML_OP_VIEW || cgraph->nodes[j]->op == GGML_OP_PERMUTE ||
                                                       cgraph->nodes[j]->op == GGML_OP_NONE))) {
        ++j;
    }
    if (j == cgraph->n_nodes) {
        return 0;
    }
    const ggml_tensor * b = cgraph->nodes[j];
    if (b->op != GGML_OP_MUL_MAT || a->src[1] != b->src[1] || !ggml_is_quantized(a->src[0]->type) ||
            a->src[0]->type != b->src[0]->type || !ggml_are_same_shape(a->src[0], b->src[0]) ||
            !ggml_are_same_stride(a->src[0], b->src[0]) || !ggml_is_matrix(a->src[0]) || !ggml_is_matrix(a->src[1])) {
        return 0;
    }
    return j - i;
}

static int ggml_cuda_try_fuse_mul_mat_pair(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, int i) {
    const int n = ggml_cuda_match_mul_mat_pair(cgraph, i);
    if (!n || !cuda_ctx->stream_context().concurrent_events.empty()) {
        return 0;
    }
    const int j = i + n;
    ggml_tensor * a = cgraph->nodes[i];
    ggml_tensor * b = cgraph->nodes[j];
    if ((b->flags & GGML_TENSOR_FLAG_COMPUTE) == 0 || ggml_cuda_internal_async_reads(*cuda_ctx, b)) {
        return 0;
    }

    const ggml_tensor * w0 = a->src[0];
    const ggml_tensor * w1 = b->src[0];
    const ggml_tensor * x  = a->src[1];
    if (ggml_get_src_scale(a, 0) || ggml_get_src_scale(b, 0) || ggml_get_src_scale(a, 1) || ggml_get_src_scale(b, 1) ||
        ggml_get_op_params_i32(a, 1) != GGML_HINT_NONE || ggml_get_op_params_i32(b, 1) != GGML_HINT_NONE ||
        (x->type != GGML_TYPE_F32 && x->type != GGML_TYPE_BF16) || (a->type != GGML_TYPE_F32 && a->type != GGML_TYPE_BF16) ||
        a->type != b->type || !ggml_are_same_stride(a, b) || a->nb[0] != ggml_type_size(a->type) ||
        x->nb[0] != ggml_type_size(x->type) || w0->nb[0] != ggml_type_size(w0->type)) {
        return 0;
    }
    for (const ggml_tensor * w : { w0, w1 }) {
        if (ggml_backend_buffer_get_usage(w->buffer) == GGML_BACKEND_BUFFER_USAGE_COMPUTE) {
            return 0;
        }
    }

    // the path of ggml_cuda_mul_mat for both
    const int cc        = ggml_cuda_info().devices[cuda_ctx->device].cc;
    const int warp_size = ggml_cuda_info().devices[cuda_ctx->device].warp_size;
    if (!ampere_mma_available(cc) || ggml_cuda_should_use_mmq_few(w0, x, nullptr, a, cc) ||
        ggml_cuda_should_use_mmvf(w0, x->type, a->type, cc, warp_size, x->ne[1], /*mul_mat_id =*/ false) ||
        !ggml_cuda_should_use_mmvq(w0->type, cc, x->ne[1])) {
        return 0;
    }

    // keep the fusion of b with its bias
    for (int k = j + 1; k < cgraph->n_nodes; ++k) {
        const ggml_tensor * n = cgraph->nodes[k];
        if (ggml_cuda_is_view_or_noop(n)) {
            continue;
        }
        if ((n->op == GGML_OP_ADD || n->op == GGML_OP_ADD_ID) && (n->src[0] == b || n->src[1] == b)) {
            return 0;
        }
        break;
    }

    const int outputs[] = { i, j };
    if (!ggml_cuda_check_fusion_memory_ranges(cgraph, i, j - i + 1, outputs, 2) || ggml_cuda_tensors_overlap(a, b)) {
        return 0;
    }

    ggml_cuda_mm_fusion_args_host fusion{};
    fusion.shared_up  = w1;
    fusion.shared_dst = b;
    ggml_cuda_mul_mat_vec_q(*cuda_ctx, w0, x, nullptr, a, &fusion);
    return j - i;
}

// a dimension of src broadcasts to dst if it is 1 or equal
static bool ggml_cuda_can_bcast_to(const ggml_tensor * src, const ggml_tensor * dst, int first_dim) {
    for (int d = first_dim; d < GGML_MAX_DIMS; ++d) {
        if (src->ne[d] != 1 && src->ne[d] != dst->ne[d]) {
            return false;
        }
    }
    return true;
}

// [MUL by a per-column weight] -> L2_NORM -> SCALE [-> MUL by a per-channel/sample factor]
static int ggml_cuda_try_fuse_l2_clip(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, int i) {
    const ggml_tensor * node  = cgraph->nodes[i];
    const bool          has_w = node->op == GGML_OP_MUL;
    if (!has_w && node->op != GGML_OP_L2_NORM) {
        return 0;
    }

    const ggml_tensor * x = node->src[0];
    const ggml_tensor * w = has_w ? node->src[1] : nullptr;
    if (x->type != GGML_TYPE_F32 || x->nb[0] != sizeof(float)) {
        return 0;
    }
    if (has_w && (!ggml_are_same_shape(x, node) || w->type != GGML_TYPE_F32 || w->nb[0] != sizeof(float) ||
                  w->ne[0] != x->ne[0] || !ggml_cuda_can_bcast_to(w, x, 1))) {
        return 0;
    }

    for (const bool has_f : { true, false }) {
        ggml_op ops[4];
        int     n = 0;
        if (has_w) {
            ops[n++] = GGML_OP_MUL;
        }
        ops[n++] = GGML_OP_L2_NORM;
        ops[n++] = GGML_OP_SCALE;
        if (has_f) {
            ops[n++] = GGML_OP_MUL;
        }

        if (!ggml_can_fuse(cgraph, i, ops, n)) {
            continue;
        }

        const ggml_tensor * l2  = cgraph->nodes[i + n - (has_f ? 3 : 2)];
        const ggml_tensor * sc  = cgraph->nodes[i + n - (has_f ? 2 : 1)];
        ggml_tensor *       dst = cgraph->nodes[i + n - 1];
        const ggml_tensor * f   = nullptr;

        if (l2->type != GGML_TYPE_F32 || sc->type != GGML_TYPE_F32 || sc->src[0] != l2 || (has_w && l2->src[0] != node) ||
            !ggml_is_contiguous(dst)) {
            continue;
        }
        if (has_f) {
            f = dst->src[1];
            if (dst->src[0] != sc || f->type != GGML_TYPE_F32 || f->ne[0] != 1 || f->ne[1] != 1 || !ggml_cuda_can_bcast_to(f, dst, 2)) {
                continue;
            }
        }

        // a block reads its row before it writes it, so dst may be x itself but must not overlap it otherwise
        const bool x_in_place = x->data == dst->data && ggml_is_contiguous(x);
        if ((!x_in_place && ggml_cuda_tensors_overlap(x, dst)) || (w && ggml_cuda_tensors_overlap(w, dst)) ||
            (f && ggml_cuda_tensors_overlap(f, dst))) {
            continue;
        }

        ggml_cuda_op_l2_clip(*cuda_ctx, x, w, l2, sc, f, dst);
        return n - 1;
    }

    return 0;
}

// situ on the halves of a merged gate_up: SCALE -> TANH -> SCALE, SIGMOID, MUL, (up view) SCALE -> TANH -> SCALE, MUL
static int ggml_cuda_try_fuse_situ(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, int i) {
    static constexpr ggml_op ops[] = {
        GGML_OP_SCALE, GGML_OP_UNARY, GGML_OP_SCALE, GGML_OP_UNARY, GGML_OP_MUL, GGML_OP_VIEW,
        GGML_OP_SCALE, GGML_OP_UNARY, GGML_OP_SCALE, GGML_OP_MUL,
    };
    constexpr int n = sizeof(ops)/sizeof(ops[0]);

    if (i + n > cgraph->n_nodes) {
        return 0;
    }
    for (int k = 0; k < n; ++k) {
        if (cgraph->nodes[i + k]->op != ops[k]) {
            return 0;
        }
    }

    ggml_tensor ** nd = cgraph->nodes + i;

    const ggml_tensor * gate = nd[0]->src[0];
    const ggml_tensor * up   = nd[5];

    const auto is_mul_of = [](const ggml_tensor * t, const ggml_tensor * a, const ggml_tensor * b) {
        return (t->src[0] == a && t->src[1] == b) || (t->src[0] == b && t->src[1] == a);
    };

    if (ggml_get_unary_op(nd[1]) != GGML_UNARY_OP_TANH || ggml_get_unary_op(nd[3]) != GGML_UNARY_OP_SIGMOID ||
        ggml_get_unary_op(nd[7]) != GGML_UNARY_OP_TANH ||
        nd[1]->src[0] != nd[0] || nd[2]->src[0] != nd[1] || nd[3]->src[0] != gate || !is_mul_of(nd[4], nd[2], nd[3]) ||
        nd[6]->src[0] != up || nd[7]->src[0] != nd[6] || nd[8]->src[0] != nd[7] || !is_mul_of(nd[9], nd[4], nd[8])) {
        return 0;
    }

    if (gate->type != GGML_TYPE_F32 || up->type != GGML_TYPE_F32 || gate->nb[0] != sizeof(float) || up->nb[0] != sizeof(float) ||
        !ggml_are_same_shape(gate, up) || !ggml_are_same_shape(gate, nd[9]) || !ggml_is_contiguous(nd[9])) {
        return 0;
    }
    for (int k = 0; k < n; ++k) {
        if (nd[k]->type != GGML_TYPE_F32) {
            return 0;
        }
    }

    // the up view is a view of a node outside the group, it is not part of the subgraph check
    const int     idxs[]   = { i, i + 1, i + 2, i + 3, i + 4, i + 6, i + 7, i + 8, i + 9 };
    const ggml_op ops_ext[] = { ops[0], ops[1], ops[2], ops[3], ops[4], ops[6], ops[7], ops[8], ops[9] };
    const int     out       = i + n - 1;
    if (!ggml_can_fuse_subgraph_ext(cgraph, idxs, 9, ops_ext, &out, 1) || !ggml_cuda_check_fusion_memory_ranges(cgraph, i, n, &out, 1)) {
        return 0;
    }

    const float s[4] = {
        ggml_get_op_params_f32(nd[0], 0), ggml_get_op_params_f32(nd[2], 0), ggml_get_op_params_f32(nd[6], 0), ggml_get_op_params_f32(nd[8], 0),
    };
    const float b[4] = {
        ggml_get_op_params_f32(nd[0], 1), ggml_get_op_params_f32(nd[2], 1), ggml_get_op_params_f32(nd[6], 1), ggml_get_op_params_f32(nd[8], 1),
    };

    ggml_cuda_op_situ(*cuda_ctx, gate, up, s, b, nd[9]);
    return n - 1;
}

// depth mix: [RMS_NORM(cur)] -> CONCAT(stack, norm) -> [REPEAT(query)] -> MUL_MAT -> SOFT_MAX, TRANSPOSE -> CONT -> MUL_MAT
static int ggml_cuda_try_fuse_depth_mix(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, int i) {
    const ggml_tensor * node     = cgraph->nodes[i];
    const bool          has_norm = node->op == GGML_OP_RMS_NORM;

    const int j = i + (has_norm ? 1 : 0);
    if (j + 1 >= cgraph->n_nodes) {
        return 0;
    }

    const ggml_tensor * cc = cgraph->nodes[j];
    if (cc->op != GGML_OP_CONCAT || ggml_get_op_params_i32(cc, 0) != 1 || (has_norm && cc->src[1] != node) ||
        (!has_norm && cc->src[1]->op != GGML_OP_RMS_NORM)) {
        return 0;
    }

    const bool has_rep = cgraph->nodes[j + 1]->op == GGML_OP_REPEAT;

    ggml_op ops[8];
    int     n = 0;
    if (has_norm) {
        ops[n++] = GGML_OP_RMS_NORM;
    }
    ops[n++] = GGML_OP_CONCAT;
    if (has_rep) {
        ops[n++] = GGML_OP_REPEAT;
    }
    ops[n++] = GGML_OP_MUL_MAT;
    ops[n++] = GGML_OP_SOFT_MAX;
    ops[n++] = GGML_OP_TRANSPOSE;
    ops[n++] = GGML_OP_CONT;
    ops[n++] = GGML_OP_MUL_MAT;

    if (i + n > cgraph->n_nodes) {
        return 0;
    }
    for (int k = 0; k < n; ++k) {
        if (cgraph->nodes[i + k]->op != ops[k]) {
            return 0;
        }
    }

    const ggml_tensor * rep = has_rep ? cgraph->nodes[j + 1] : nullptr;
    const ggml_tensor * mm1 = cgraph->nodes[i + n - 5];
    const ggml_tensor * sm  = cgraph->nodes[i + n - 4];
    const ggml_tensor * tr  = cgraph->nodes[i + n - 3];
    const ggml_tensor * ct  = cgraph->nodes[i + n - 2];
    ggml_tensor *       mm2 = cgraph->nodes[i + n - 1];

    const ggml_tensor * stack = cc->src[0];
    const ggml_tensor * cur   = has_norm ? node->src[0] : cc->src[1];
    const ggml_tensor * query = has_rep ? rep->src[0] : mm1->src[1];

    if (mm1->src[0] != cc || mm1->src[1] != (has_rep ? rep : query) || sm->src[0] != mm1 || sm->src[1] || sm->src[2] ||
        ggml_get_op_params_f32(sm, 1) != 0.0f || tr->src[0] != cc || ct->src[0] != tr || mm2->src[0] != sm || mm2->src[1] != ct) {
        return 0;
    }

    const int64_t ne = cur->ne[0];
    const int64_t T  = cur->ne[2];
    const int64_t B  = stack->ne[1];
    const int64_t Q  = query->ne[1];

    for (const ggml_tensor * t : std::initializer_list<const ggml_tensor *>{ stack, cur, query, cc, mm1, sm, mm2 }) {
        if (t->type != GGML_TYPE_F32) {
            return 0;
        }
    }
    if (cur->nb[0] != sizeof(float) || cur->ne[1] != 1 || cur->ne[3] != 1 || !ggml_is_contiguous(stack) ||
        stack->ne[0] != ne || stack->ne[2] != T || stack->ne[3] != 1 || B < 1 || B > GGML_CUDA_DEPTH_MIX_MAX_ROWS ||
        !ggml_is_contiguous(query) || query->ne[0] != ne || query->ne[2] != 1 || query->ne[3] != 1 || (!has_rep && T != 1) ||
        mm2->ne[0] != Q || mm2->ne[1] != ne || mm2->ne[2] != T || !ggml_is_contiguous(mm2)) {
        return 0;
    }

    const int out = i + n - 1;
    if (!ggml_can_fuse_subgraph(cgraph, i, n, ops, &out, 1) || !ggml_cuda_check_fusion_memory_ranges(cgraph, i, n, &out, 1)) {
        return 0;
    }

    const float eps = has_norm ? ggml_get_op_params_f32(node, 0) : 0.0f;
    ggml_cuda_op_depth_mix(*cuda_ctx, stack, cur, has_norm, eps, query, ggml_get_op_params_f32(sm, 0), mm2);
    return n - 1;
}

// loop controller: CONCAT(cur, msg) -> RMS_NORM -> RESHAPE -> MUL_MAT(down) -> MUL_MAT(forget) -> TANH -> MUL(cur) -> SUB(cur),
// MUL_MAT(gain) -> TANH -> MUL(msg) -> ADD, optionally after the copies of msg, or of cur and msg, from columns of [k, n, T] tensors
static int ggml_cuda_try_fuse_loop_ctrl(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, int i) {
    static constexpr ggml_op ops[] = {
        GGML_OP_CONCAT, GGML_OP_RMS_NORM, GGML_OP_RESHAPE, GGML_OP_MUL_MAT, GGML_OP_MUL_MAT, GGML_OP_UNARY, GGML_OP_MUL, GGML_OP_SUB,
        GGML_OP_MUL_MAT, GGML_OP_UNARY, GGML_OP_MUL, GGML_OP_ADD,
    };
    constexpr int n = sizeof(ops)/sizeof(ops[0]);

    // the nodes before the CONCAT: none, CONT -> RESHAPE -> RESHAPE for msg, or the same for cur, VIEW and the same for msg
    int n_pre = 0;
    if (cgraph->nodes[i]->op == GGML_OP_CONT) {
        if (i + 3 < cgraph->n_nodes && cgraph->nodes[i + 3]->op == GGML_OP_CONCAT) {
            n_pre = 3;
        } else if (i + 7 < cgraph->n_nodes && cgraph->nodes[i + 7]->op == GGML_OP_CONCAT) {
            n_pre = 7;
        } else {
            return 0;
        }
    }
    const int ic = i + n_pre;

    if (ic + n > cgraph->n_nodes) {
        return 0;
    }
    for (int k = 0; k < n; ++k) {
        if (cgraph->nodes[ic + k]->op != ops[k]) {
            return 0;
        }
    }

    ggml_tensor ** nd = cgraph->nodes + ic;

    const ggml_tensor * cc = nd[0];
    if (ggml_get_op_params_i32(cc, 0) != 1 || cc->src[0]->op != GGML_OP_RESHAPE || cc->src[1]->op != GGML_OP_RESHAPE) {
        return 0;
    }

    const ggml_tensor * cur  = cc->src[0]->src[0];
    const ggml_tensor * msg  = cc->src[1]->src[0];
    const ggml_tensor * down = nd[3];
    const ggml_tensor * wd   = down->src[0];
    const ggml_tensor * wf   = nd[4]->src[0];
    const ggml_tensor * wg   = nd[8]->src[0];
    ggml_tensor *       dst  = nd[11];

    if (nd[1]->src[0] != cc || nd[2]->src[0] != nd[1] || down->src[1] != nd[2] || nd[4]->src[1] != down ||
        ggml_get_unary_op(nd[5]) != GGML_UNARY_OP_TANH || nd[5]->src[0] != nd[4] ||
        nd[6]->src[0] != nd[5] || nd[6]->src[1] != cur || nd[7]->src[0] != cur || nd[7]->src[1] != nd[6] ||
        nd[8]->src[1] != down || ggml_get_unary_op(nd[9]) != GGML_UNARY_OP_TANH || nd[9]->src[0] != nd[8] ||
        nd[10]->src[0] != nd[9] || nd[10]->src[1] != msg || dst->src[0] != nd[7] || dst->src[1] != nd[10]) {
        return 0;
    }

    const int64_t ne   = cur->ne[0];
    const int64_t T    = cur->ne[1];
    const int64_t rank = wd->ne[1];

    if (T > GGML_CUDA_LOOP_CTRL_MAX_TOKENS || !ggml_is_contiguous(cur) || !ggml_is_contiguous(msg) || !ggml_are_same_shape(cur, msg) ||
        cur->ne[2] != 1 || cur->ne[3] != 1 || !ggml_are_same_shape(cur, dst) || !ggml_is_contiguous(dst) ||
        !ggml_is_contiguous(down) || down->ne[0] != rank || down->ne[1] != T) {
        return 0;
    }
    for (const ggml_tensor * t : std::initializer_list<const ggml_tensor *>{ cur, msg, wd, wf, wg, down, dst }) {
        if (t->type != GGML_TYPE_F32) {
            return 0;
        }
    }
    for (const ggml_tensor * w : { wd, wf, wg }) {
        if (!ggml_is_contiguous(w) || w->ne[2] != 1 || w->ne[3] != 1) {
            return 0;
        }
    }
    if (wd->ne[0] != 2*ne || wf->ne[0] != rank || wg->ne[0] != rank || wf->ne[1] != ne || wg->ne[1] != ne) {
        return 0;
    }

    // the subgraph without the VIEW of msg, which is a view of a tensor outside of it
    int     idxs[7 + n];
    ggml_op sub_ops[7 + n];
    int     count = 0;

    // the tensors the kernels read cur and msg from
    const ggml_tensor * cur_src = cur;
    const ggml_tensor * msg_src = msg;
    if (n_pre > 0) {
        ggml_tensor ** pre = cgraph->nodes + i;

        // pre[k] copies a [1, n, T] tensor to x, pre[k + 2] is x as the CONCAT input x3
        auto is_copy = [&](int k, const ggml_tensor * x, const ggml_tensor * x3) {
            const ggml_tensor * v = pre[k]->src[0];
            return pre[k]->op == GGML_OP_CONT && pre[k + 1] == x && x->op == GGML_OP_RESHAPE && x->src[0] == pre[k] && pre[k + 2] == x3 &&
                v->ne[0] == 1 && v->ne[1] == ne && v->ne[2] == T &&
                v->nb[1] % sizeof(float) == 0 && v->nb[2] % sizeof(float) == 0;
        };
        // the kernels read cur as it is, so it must be neither msg nor the copy of msg, which is skipped
        if (!is_copy(n_pre - 3, msg, cc->src[1]) || cur == msg || cur == pre[n_pre - 3]) {
            return 0;
        }
        msg_src = pre[n_pre - 3]->src[0];
        if (n_pre == 7) {
            if (!is_copy(0, cur, cc->src[0]) || pre[3] != msg_src || msg_src->op != GGML_OP_VIEW) {
                return 0;
            }
            cur_src = pre[0]->src[0];
        }
        for (int k = 0; k < n_pre; ++k) {
            if (pre[k]->op != GGML_OP_VIEW) {
                idxs[count]    = i + k;
                sub_ops[count] = pre[k]->op;
                count++;
            }
        }
    }
    for (int k = 0; k < n; ++k) {
        idxs[count]    = ic + k;
        sub_ops[count] = ops[k];
        count++;
    }

    // dst may be cur where the kernels read cur directly: both kernels read each element of cur before it is overwritten
    const bool in_place = cur_src == cur && dst->data == cur->data;

    // the down product is written by the first kernel and read by the second, so the output must not overlap it
    // only dst may be cur, so down is checked without may_alias
    const int outs[] = { ic + 3, ic + n - 1 };
    if (!ggml_can_fuse_subgraph_ext(cgraph, idxs, count, sub_ops, outs, 2) ||
        !ggml_cuda_check_fusion_memory_ranges(cgraph, i, n_pre + n, &outs[0], 1) ||
        !ggml_cuda_check_fusion_memory_ranges(cgraph, i, n_pre + n, &outs[1], 1, in_place ? cur : nullptr) || ggml_cuda_tensors_overlap(dst, down)) {
        return 0;
    }
    // the range check above skips the msg VIEW in the subgraph and sources without an op, so check down and dst against the columns
    for (const ggml_tensor * out : std::initializer_list<const ggml_tensor *>{ down, dst }) {
        if ((n_pre > 0 && ggml_cuda_tensors_overlap(out, msg_src)) || (n_pre == 7 && ggml_cuda_tensors_overlap(out, cur_src))) {
            return 0;
        }
    }

    ggml_cuda_op_loop_ctrl(*cuda_ctx, cur_src, msg_src, ggml_get_op_params_f32(nd[1], 0), wd, wg, wf, nd[3], dst);
    return n_pre + n - 1;
}

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
// the down projection has already run; fuse the two up projections with their tanh gates and residual mix
static int ggml_cuda_try_fuse_loop_ctrl_up(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, int i) {
    static constexpr ggml_op ops[] = {
        GGML_OP_MUL_MAT, GGML_OP_UNARY, GGML_OP_MUL, GGML_OP_SUB,
        GGML_OP_MUL_MAT, GGML_OP_UNARY, GGML_OP_MUL, GGML_OP_ADD,
    };
    constexpr int n = sizeof(ops)/sizeof(ops[0]);

    ggml_tensor ** nd = cgraph->nodes + i;
    const int64_t rows = nd[0]->ne[1];
    if (rows < GGML_CUDA_LOOP_CTRL_UP_MIN_ROWS || rows > 65535 || i > cgraph->n_nodes - n || nd[1]->op != GGML_OP_UNARY ||
        ggml_get_unary_op(nd[1]) != GGML_UNARY_OP_TANH) {
        return 0;
    }
    const int out = i + n - 1;
    if (!ggml_can_fuse_subgraph(cgraph, i, n, ops, &out, 1) ||
        !cuda_ctx->stream_context().concurrent_events.empty() || ggml_cuda_internal_async_open(*cuda_ctx)) {
        return 0;
    }

    const ggml_tensor * wf   = nd[0]->src[0];
    const ggml_tensor * gate = nd[0]->src[1];
    const ggml_tensor * cur  = nd[3]->src[0];
    const ggml_tensor * wg   = nd[4]->src[0];
    const ggml_tensor * msg  = nd[6]->src[1];
    ggml_tensor *       dst  = nd[7];
    if (nd[1]->src[0] != nd[0] || nd[2]->src[0] != nd[1] || nd[2]->src[1] != cur || nd[3]->src[1] != nd[2] ||
        nd[4]->src[1] != gate || ggml_get_unary_op(nd[5]) != GGML_UNARY_OP_TANH || nd[5]->src[0] != nd[4] ||
        nd[6]->src[0] != nd[5] || dst->src[0] != nd[3] || dst->src[1] != nd[6]) {
        return 0;
    }
    for (const ggml_tensor * mm : { nd[0], nd[4] }) {
        const ggml_prec prec = ggml_prec_get_acc(mm);
        if (ggml_get_src_scale(mm, 0) || ggml_get_src_scale(mm, 1) ||
            (prec != GGML_PREC_UNDEFINED && prec != GGML_PREC_F32)) {
            return 0;
        }
    }

    const auto & info   = ggml_cuda_info().devices[cuda_ctx->device];
    const int64_t width = dst->ne[0];
    const int64_t rank  = gate->ne[0];
    // Ampere+ perf gate (D-015): cuBLAS stays faster on older architectures
    if (!ampere_mma_available(info.cc) || width < 1 || width > INT32_MAX || rank < 8 || rank > GGML_CUDA_LOOP_CTRL_UP_MAX_RANK || rank % 8 != 0 ||
        !ggml_is_matrix(dst) || dst->ne[1] != rows || !ggml_are_same_shape(cur, dst) || !ggml_are_same_shape(msg, dst) ||
        !ggml_is_matrix(gate) || gate->ne[1] != rows || !ggml_is_matrix(wf) || wf->ne[0] != rank || wf->ne[1] != width ||
        !ggml_are_same_shape(wg, wf) || wf->type != GGML_TYPE_F32 || wg->type != wf->type) {
        return 0;
    }

    for (int j = 0; j < n; ++j) {
        if (nd[j]->type != GGML_TYPE_F32 || !ggml_are_same_shape(nd[j], dst)) {
            return 0;
        }
        if (j < n - 1 && nd[j]->view_src) {
            return 0;
        }
    }
    const auto buft = ggml_backend_cuda_buffer_type(cuda_ctx->device);
    for (const ggml_tensor * t : std::initializer_list<const ggml_tensor *>{ cur, msg, gate, wf, wg, dst }) {
        const size_t alignment = t == wf || t == wg ? 16 : sizeof(float);
        if (!t->buffer || t->buffer->buft != buft || !t->data || reinterpret_cast<uintptr_t>(t->data) % alignment != 0 ||
            !ggml_is_contiguous(t) || t->type != GGML_TYPE_F32) {
            return 0;
        }
        if (t == dst) {
            continue;
        }
        for (int j = 0; j < n - 1; ++j) {
            if (t == nd[j]) {
                return 0;
            }
        }
    }

    // each output reads its own cur element before writing; all other inputs must be disjoint
    if ((cur->data != dst->data && ggml_cuda_tensors_overlap(dst, cur)) || ggml_cuda_tensors_overlap(dst, msg) ||
        ggml_cuda_tensors_overlap(dst, gate) || ggml_cuda_tensors_overlap(dst, wf) || ggml_cuda_tensors_overlap(dst, wg)) {
        return 0;
    }
    ggml_cuda_op_loop_ctrl_up(*cuda_ctx, cur, msg, gate, wf, wg, dst);
    return n - 1;
}
#endif

// short conv: CONCAT(past, cur^T) -> the state store -> SSM_CONV -> RESHAPE -> [taps] -> ADD(cur) -> SCALE [-> ADD]
// each tap: VIEW(x) -> TRANSPOSE -> CONT -> RESHAPE, [RESHAPE(dyn)], VIEW(dyn) -> MUL -> RESHAPE -> ADD
static int ggml_cuda_try_fuse_short_conv(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, int i) {
    // the subgraph nodes: 5 for the concat, state store and conv, 7 per tap, 3 for the adds and the scale
    constexpr int MAX_NODES = 8 + 7*GGML_CUDA_SHORT_CONV_MAX_K;

    const ggml_tensor * cc = cgraph->nodes[i];
    if (cc->op != GGML_OP_CONCAT || ggml_get_op_params_i32(cc, 0) != 0 || i + 8 > cgraph->n_nodes) {
        return 0;
    }

    const ggml_tensor * past = cc->src[0];
    const ggml_tensor * xin  = cc->src[1];

    if (cc->type != GGML_TYPE_F32 || past->type != GGML_TYPE_F32 || past->nb[0] != sizeof(float) || cc->ne[3] != 1 ||
        !ggml_is_contiguous(cc) || xin->op != GGML_OP_TRANSPOSE || xin->src[0]->op != GGML_OP_RESHAPE) {
        return 0;
    }

    const int64_t K1 = past->ne[0];
    const int64_t C  = cc->ne[1];
    const int64_t S  = cc->ne[2];
    const int64_t Ts = cc->ne[0] - K1;
    const int64_t K  = K1 + 1;

    const ggml_tensor * cur = xin->src[0]->src[0];
    if (K < 2 || K > GGML_CUDA_SHORT_CONV_MAX_K || Ts < 1 || past->ne[1] != C || past->ne[2] != S || xin->ne[0] != Ts ||
        cur->type != GGML_TYPE_F32 || !ggml_is_contiguous(cur) || cur->ne[0] != C || ggml_nelements(cur) != C*Ts*S) {
        return 0;
    }

    int     idxs[MAX_NODES];
    ggml_op ops[MAX_NODES];
    int     n_sub = 0;
    auto    add_node = [&](int k) {
        idxs[n_sub] = k;
        ops[n_sub]  = cgraph->nodes[k]->op;
        n_sub++;
    };

    int k = i;
    add_node(k++);

    // the state store: the last K - 1 columns of x copied to the cell of each sequence (VIEW, VIEW, CPY), or with rollback
    // slots the windows that end at the last kw tokens set into slots kw - 1 .. 0 (VIEW, ARANGE, SCALE, CPY, VIEW, VIEW, SET_ROWS)
    const ggml_tensor * cell    = nullptr;
    int                 st_idx  = -1;
    int64_t             kw      = 1;
    int64_t             slot_s  = 0;
    int64_t             ch_s    = K1;
    int64_t             seq_s   = 0;
    if (cgraph->nodes[k + 1]->op == GGML_OP_ARANGE) {
        if (k + 7 > cgraph->n_nodes) {
            return 0;
        }
        const ggml_tensor * win = cgraph->nodes[k];
        const ggml_tensor * ar  = cgraph->nodes[k + 1];
        const ggml_tensor * sb  = cgraph->nodes[k + 2];
        const ggml_tensor * cs  = cgraph->nodes[k + 3];
        const ggml_tensor * ord = cgraph->nodes[k + 4];
        const ggml_tensor * sl  = cgraph->nodes[k + 5];
        const ggml_tensor * sr  = cgraph->nodes[k + 6];

        const int64_t n_slots = ar->ne[0];
        kw = ord->ne[0];

        // the slot order {n_slots - 1, ..., 0}, its last kw entries
        if (win->op != GGML_OP_VIEW || sb->op != GGML_OP_SCALE || cs->op != GGML_OP_CPY || ord->op != GGML_OP_VIEW ||
            sl->op != GGML_OP_VIEW || sr->op != GGML_OP_SET_ROWS ||
            ggml_get_op_params_f32(ar, 0) != 0.0f || ggml_get_op_params_f32(ar, 2) != 1.0f || sb->src[0] != ar ||
            ggml_get_op_params_f32(sb, 0) != -1.0f || ggml_get_op_params_f32(sb, 1) != (float) (n_slots - 1) ||
            cs->src[0] != sb || cs->type != GGML_TYPE_I32 || ord->view_src != cs ||
            ord->view_offs != (size_t) (n_slots - kw)*sizeof(int32_t) || kw < 1 || kw > n_slots || kw > Ts) {
            return 0;
        }
        // window w is x[Ts - (kw - 1) + w, +K - 1) of each channel
        if (win->view_src != cc || win->ne[0] != K1 || win->ne[1] != kw || win->ne[2] != C || win->ne[3] != S ||
            win->nb[0] != sizeof(float) || win->nb[1] != sizeof(float) || win->nb[2] != cc->nb[1] || win->nb[3] != cc->nb[2] ||
            win->view_offs != (size_t) (Ts - (kw - 1))*sizeof(float)) {
            return 0;
        }
        // SET_ROWS: src[0] the rows, src[1] the indices, src[2] the destination
        if (sr->src[0] != win || sr->src[1] != ord || sr->src[2] != sl || sl->type != GGML_TYPE_F32 || sl->nb[0] != sizeof(float) ||
            sl->ne[0] != K1 || sl->ne[1] != n_slots || sl->ne[2] != C || sl->ne[3] != S) {
            return 0;
        }
        // the slot order is a constant the kernel does not need; the cast is its own src[1], so its uses are checked here
        if (ggml_node_get_use_count(cgraph, k + 1) != 1 || ggml_node_get_use_count(cgraph, k + 2) != 1 ||
            ggml_node_get_use_count(cgraph, k + 3) != 1 + (cs->src[1] == cs ? 1 : 0) || ggml_node_get_use_count(cgraph, k + 4) != 1) {
            return 0;
        }
        cell   = sl;
        st_idx = k + 6;
        slot_s = sl->nb[1]/sizeof(float);
        ch_s   = sl->nb[2]/sizeof(float);
        seq_s  = sl->nb[3]/sizeof(float);
        add_node(k);     // windows
        add_node(k + 6); // set_rows, the slots are a view of the state outside the group
        k += 7;
    } else {
        const ggml_tensor * tail = cgraph->nodes[k];
        const ggml_tensor * cpy  = cgraph->nodes[k + 2];
        cell = cgraph->nodes[k + 1];
        if (tail->op != GGML_OP_VIEW || cell->op != GGML_OP_VIEW || cpy->op != GGML_OP_CPY ||
            tail->view_src != cc || tail->view_offs != (size_t) Ts*sizeof(float) || tail->ne[0] != K1 || tail->ne[1] != C ||
            tail->ne[2] != S || tail->nb[1] != cc->nb[1] || tail->nb[2] != cc->nb[2] || cpy->src[0] != tail || cpy->src[1] != cell ||
            cell->type != GGML_TYPE_F32 || cell->nb[0] != sizeof(float) || cell->ne[0] != K1*C || ggml_nrows(cell) != S ||
            ggml_get_op_params_i32(cpy, 0) != 0) {
            return 0;
        }
        st_idx = k + 2;
        seq_s  = cell->nb[1]/sizeof(float);
        add_node(k);     // tail
        add_node(k + 2); // cpy, the cell is a view of the state outside the group
        k += 3;
    }
    const int cpy_idx = st_idx;

    if (k + 4 > cgraph->n_nodes) {
        return 0;
    }
    const ggml_tensor * conv = cgraph->nodes[k];
    const ggml_tensor * w    = conv->src[1];
    const ggml_tensor * out  = cgraph->nodes[k + 1];
    if (conv->op != GGML_OP_SSM_CONV || conv->src[0] != cc || w->type != GGML_TYPE_F32 || !ggml_is_contiguous(w) ||
        w->ne[0] != K || w->ne[1] != C || out->op != GGML_OP_RESHAPE || out->src[0] != conv || out->ne[0] != C || out->ne[1] != Ts*S) {
        return 0;
    }
    add_node(k);
    add_node(k + 1);
    k += 2;

    // the input-dependent taps, one per lag
    const ggml_tensor * dyn     = nullptr;
    int64_t             n_heads = 0;
    if (cgraph->nodes[k]->op == GGML_OP_VIEW && cgraph->nodes[k]->view_src == cc) {
        for (int64_t lag = 0; lag < K; ++lag) {
            if (k + 9 > cgraph->n_nodes) {
                return 0;
            }
            const ggml_tensor * win = cgraph->nodes[k];
            const ggml_tensor * tr  = cgraph->nodes[k + 1];
            const ggml_tensor * ct  = cgraph->nodes[k + 2];
            const ggml_tensor * wr  = cgraph->nodes[k + 3];
            if (win->op != GGML_OP_VIEW || tr->op != GGML_OP_TRANSPOSE || ct->op != GGML_OP_CONT || wr->op != GGML_OP_RESHAPE ||
                win->view_src != cc || win->view_offs != (size_t) (K1 - lag)*sizeof(float) || win->ne[0] != Ts || win->ne[1] != C ||
                win->ne[2] != S || win->nb[1] != cc->nb[1] || win->nb[2] != cc->nb[2] ||
                tr->src[0] != win || ct->src[0] != tr || wr->src[0] != ct) {
                return 0;
            }
            for (int m = 0; m < 4; ++m) {
                add_node(k + m);
            }
            k += 4;

            if (lag == 0) {
                const ggml_tensor * d3 = cgraph->nodes[k];
                if (d3->op != GGML_OP_RESHAPE || d3->ne[0] != K || d3->ne[2] != Ts*S) {
                    return 0;
                }
                dyn     = d3->src[0];
                n_heads = d3->ne[1];
                if (dyn->type != GGML_TYPE_F32 || !ggml_is_contiguous(dyn) || dyn->ne[0] != K*n_heads || n_heads < 1 || C % n_heads != 0) {
                    return 0;
                }
                k += 1; // a view of the taps input outside the group
            }

            const ggml_tensor * tap  = cgraph->nodes[k];
            const ggml_tensor * mul  = cgraph->nodes[k + 1];
            const ggml_tensor * term = cgraph->nodes[k + 2];
            const ggml_tensor * add  = cgraph->nodes[k + 3];
            if (tap->op != GGML_OP_VIEW || mul->op != GGML_OP_MUL || term->op != GGML_OP_RESHAPE || add->op != GGML_OP_ADD ||
                tap->view_src != dyn || tap->view_offs != dyn->view_offs + (size_t) lag*sizeof(float) || tap->ne[0] != 1 ||
                tap->ne[1] != n_heads || tap->nb[1] != dyn->nb[0]*K || tap->nb[2] != dyn->nb[1] ||
                wr->ne[0] != C/n_heads || wr->ne[1] != n_heads ||
                mul->src[0] != wr || mul->src[1] != tap || term->src[0] != mul || add->src[0] != out || add->src[1] != term) {
                return 0;
            }
            add_node(k + 1);
            add_node(k + 2);
            add_node(k + 3);
            k += 4;
            out = add;
        }
    }

    if (k + 2 > cgraph->n_nodes) {
        return 0;
    }
    const ggml_tensor * res_add = cgraph->nodes[k];
    ggml_tensor *       sc      = cgraph->nodes[k + 1];
    if (res_add->op != GGML_OP_ADD || sc->op != GGML_OP_SCALE || res_add->src[0] != cur || res_add->src[1] != out ||
        sc->src[0] != res_add || !ggml_is_contiguous(sc) || sc->type != GGML_TYPE_F32) {
        return 0;
    }
    add_node(k);
    add_node(k + 1);
    k += 2;

    // the residual add that follows the attention and FFN output convs
    ggml_tensor *       dst   = sc;
    const ggml_tensor * resid = nullptr;
    if (k < cgraph->n_nodes && cgraph->nodes[k]->op == GGML_OP_ADD &&
        (cgraph->nodes[k]->src[0] == sc || cgraph->nodes[k]->src[1] == sc)) {
        ggml_tensor *       add = cgraph->nodes[k];
        const ggml_tensor * r   = add->src[0] == sc ? add->src[1] : add->src[0];
        if (r != sc && r->type == GGML_TYPE_F32 && ggml_is_contiguous(r) && ggml_are_same_shape(r, sc) &&
            ggml_is_contiguous(add) && add->type == GGML_TYPE_F32) {
            int     outs[] = { cpy_idx, k };
            add_node(k);
            if (ggml_can_fuse_subgraph_ext(cgraph, idxs, n_sub, ops, outs, 2)) {
                dst   = add;
                resid = r;
                k += 1;
            } else {
                n_sub--;
            }
        }
    }

    const int n      = k - i;
    const int outs[] = { cpy_idx, k - 1 };
    if (!ggml_can_fuse_subgraph_ext(cgraph, idxs, n_sub, ops, outs, 2)) {
        return 0;
    }

    // the kernel reads past, cur, w, the taps and the residual and writes the state and dst. a thread reads the residual
    // and cur at a token right before it writes dst there, so dst may be either of them in place when one thread has
    // the whole sequence; any other overlap is rejected
    const bool cur_in_place = cur->data == dst->data;
    // one thread runs the whole sequence of a channel, so it reads all its inputs before it writes any output
    const bool one_run      = cur_in_place || Ts <= 8;
    // with the recurrent states read in place from the cache, past is the cell itself: a thread reads the K - 1 past
    // values of its channel into registers before it stores the new ones at the same addresses, so the exact alias is
    // safe when one thread has the whole sequence
    const bool past_is_cell = one_run && kw == 1 && past->data == cell->data &&
        past->nb[1] == (size_t) ch_s*sizeof(float) && past->nb[2] == (size_t) seq_s*sizeof(float);
    if ((cur_in_place && Ts > 64) || (!cur_in_place && ggml_cuda_tensors_overlap(cur, dst)) ||
        (resid && resid->data != dst->data && ggml_cuda_tensors_overlap(resid, dst)) ||
        ggml_cuda_tensors_overlap(cell, dst) || (resid && ggml_cuda_tensors_overlap(resid, cell))) {
        return 0;
    }
    for (const ggml_tensor * t : { cell, (const ggml_tensor *) dst }) {
        for (const ggml_tensor * src : { past, w, dyn }) {
            if (t == cell && src == past && past_is_cell) {
                continue;
            }
            if (src && ggml_cuda_tensors_overlap(t, src)) {
                return 0;
            }
        }
    }
    if (ggml_cuda_tensors_overlap(cell, cur)) {
        return 0;
    }

    ggml_cuda_short_conv_args args = {};
    args.past         = (const float *) past->data;
    args.past_s1      = past->nb[1]/sizeof(float);
    args.past_s2      = past->nb[2]/sizeof(float);
    args.cur          = (const float *) cur->data;
    args.w            = (const float *) w->data;
    args.dyn          = dyn ? (const float *) dyn->data : nullptr;
    args.dyn_s1       = dyn ? dyn->nb[1]/sizeof(float) : 0;
    args.n_heads      = n_heads;
    args.res          = resid ? (const float *) resid->data : nullptr;
    args.dst          = (float *) dst->data;
    args.state        = (float *) cell->data;
    args.state_slot_s = slot_s;
    args.state_ch_s   = ch_s;
    args.state_seq_s  = seq_s;
    args.kw           = kw;
    args.run          = one_run ? Ts : 1;
    args.C            = C;
    args.K            = K;
    args.Ts           = Ts;
    args.S            = S;
    args.scale        = ggml_get_op_params_f32(sc, 0);
    args.bias         = ggml_get_op_params_f32(sc, 1);

    ggml_cuda_op_short_conv(*cuda_ctx, args);
    return n - 1;
}

#if defined(FLASH_ATTN_AVAILABLE) && !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
// the relative-position table has one indexed reader; leave Q/K/V and cache updates in graph order
int ggml_cuda_find_factored_attn(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, int i, ggml_backend_graph_optimize_params * params) {
    // Ampere+ perf gate (D-015)
    if (i > cgraph->n_nodes - 4 || cgraph->nodes[i]->op != GGML_OP_PAD || cgraph->nodes[i + 1]->op != GGML_OP_MUL_MAT ||
        cgraph->nodes[i + 2]->op != GGML_OP_SUB || !ampere_mma_available(ggml_cuda_info().devices[cuda_ctx->device].cc)) {
        return -1;
    }

    const ggml_tensor * pad  = cgraph->nodes[i];
    const ggml_tensor * mm   = cgraph->nodes[i + 1];
    const ggml_tensor * bias = cgraph->nodes[i + 2];
    ggml_tensor *       w    = pad->src[0];
    ggml_tensor *       r    = mm->src[1];
    ggml_tensor *       s    = bias->src[1];
    if (mm->src[0] != pad || bias->src[0] != mm || !w || !r || !s || r == pad || s == pad || s == mm ||
        pad->view_src || mm->view_src || bias->view_src || ggml_get_src_scale(mm, 0) || ggml_get_src_scale(mm, 1) ||
        (ggml_prec_get_acc(mm) != GGML_PREC_UNDEFINED && ggml_prec_get_acc(mm) != GGML_PREC_F32)) {
        return -1;
    }
    for (int p = 0; p < 9; ++p) {
        if (ggml_get_op_params_i32(pad, p) != (p == 3 ? 1 : 0)) {
            return -1;
        }
    }

    int j = i + 3;
    for (; j < cgraph->n_nodes && j - i < 128 && cgraph->nodes[j]->op != GGML_OP_FLASH_ATTN_EXT; ++j) {
        const ggml_tensor * t = cgraph->nodes[j];
        if (!ggml_cuda_is_view_or_noop(t) && t->op != GGML_OP_MUL_MAT && t->op != GGML_OP_MUL && t->op != GGML_OP_SCALE &&
            t->op != GGML_OP_L2_NORM && t->op != GGML_OP_RMS_NORM && t->op != GGML_OP_SET_ROWS && t->op != GGML_OP_FILL) {
            return -1;
        }
    }
    if (j >= cgraph->n_nodes || cgraph->nodes[j]->op != GGML_OP_FLASH_ATTN_EXT) {
        return -1;
    }
    const int idxs[] = { i, i + 1, i + 2, j };
    const ggml_op ops[] = { GGML_OP_PAD, GGML_OP_MUL_MAT, GGML_OP_SUB, GGML_OP_FLASH_ATTN_EXT };
    if (!ggml_can_fuse_subgraph_ext(cgraph, idxs, 4, ops, &j, 1) ||
        ggml_node_get_use_count(cgraph, i) != 1 || ggml_node_get_use_count(cgraph, i + 1) != 1 || ggml_node_get_use_count(cgraph, i + 2) != 1) {
        return -1;
    }

    ggml_tensor *       dst   = cgraph->nodes[j];
    const ggml_tensor * q     = dst->src[0];
    const ggml_tensor * k     = dst->src[1];
    const ggml_tensor * v     = dst->src[2];
    const ggml_tensor * mask  = dst->src[3];
    const ggml_tensor * sinks = dst->src[4];
    const ggml_tensor * idx   = dst->src[7];
    if (!q || !k || !v || !mask || dst->src[5] || dst->src[6] != bias || !idx ||
        ggml_get_op_params_f32(dst, 1) != 0.0f || ggml_get_op_params_f32(dst, 2) != 0.0f || ggml_get_op_params_i32(dst, 4) != 0 ||
        q->type != GGML_TYPE_F32 || k->type != GGML_TYPE_F16 || v->type != GGML_TYPE_F16 || dst->type != GGML_TYPE_F32 ||
        q->ne[0] != 128 || k->ne[0] != 128 || !ggml_are_same_shape(k, v) || k->ne[3] != q->ne[3] ||
        k->ne[2] < 1 || q->ne[2] < 1 || q->ne[2] % k->ne[2] != 0 || q->ne[3] < 1 || q->ne[2] > 65535/q->ne[3] ||
        q->ne[1] < 1 || q->ne[1] > 65535 || k->ne[1] < 1 || k->ne[1] > 65535*64 ||
        q->nb[0] != sizeof(float) || k->nb[0] != sizeof(half) || v->nb[0] != sizeof(half) || dst->ne[0] != 128 ||
        dst->ne[1] != q->ne[2] || dst->ne[2] != q->ne[1] || dst->ne[3] != q->ne[3]) {
        return -1;
    }

    const int64_t heads = q->ne[2];
    const int64_t rows  = q->ne[1]*q->ne[3];
    const int64_t tiles = ((q->ne[1] + 31)/32)*heads*q->ne[3];
    if (tiles*((k->ne[1] + 63)/64) > INT32_MAX/100 || q->nb[3]/sizeof(float2) > INT32_MAX) {
        return -1;
    }
    for (int dim = 1; dim <= 2; ++dim) {
        if (q->nb[dim]/sizeof(float2) > INT32_MAX || k->nb[dim]/sizeof(half2) > INT32_MAX || v->nb[dim]/sizeof(half2) > INT32_MAX) {
            return -1;
        }
    }
    if (w->ne[0] != 16 || !ggml_is_matrix(w) || w->ne[1] < 1 || w->ne[1] >= INT32_MAX ||
        pad->ne[0] != 16 || pad->ne[1] != w->ne[1] + 1 || !ggml_is_matrix(pad) || !ggml_are_same_shape(mm, bias) ||
        bias->ne[0] != pad->ne[1] || bias->ne[1] != heads || bias->ne[2] != rows || bias->ne[3] != 1 ||
        r->ne[0] != 16 || r->ne[1] != heads || r->ne[2] != rows || r->ne[3] != 1 ||
        s->ne[0] != 1 || s->ne[1] != heads || s->ne[2] != rows || s->ne[3] != 1 ||
        mask->type != GGML_TYPE_F16 || !ggml_is_contiguous(mask) || mask->ne[0] != k->ne[1] || mask->ne[1] != q->ne[1] ||
        mask->ne[2] != 1 || mask->ne[3] != q->ne[3] || idx->type != GGML_TYPE_I32 || !ggml_is_matrix(idx) ||
        !ggml_is_contiguous(idx) || idx->ne[0] != k->ne[1] || idx->ne[1] != rows ||
        (sinks && (sinks->type != GGML_TYPE_F32 || !ggml_is_contiguous(sinks) || !ggml_is_vector(sinks) || sinks->ne[0] != heads))) {
        return -1;
    }
    for (const ggml_tensor * t : std::initializer_list<const ggml_tensor *>{ w, pad, r, mm, s, bias, dst }) {
        if (t->type != GGML_TYPE_F32 || !ggml_is_contiguous(t)) {
            return -1;
        }
    }

    // reserve the same dependencies for all ubatch sizes, including those that use the ordinary kernel
    if (params) {
        for (ggml_tensor * t : { w, r, s }) {
            params->add_alloc_dep(params->user_data, t, dst);
        }
        return j;
    }
    if (q->ne[1] < GGML_CUDA_REL_ATTN_MIN_Q || k->ne[1] > GGML_CUDA_REL_ATTN_MAX_K ||
        !cuda_ctx->stream_context().concurrent_events.empty() || ggml_cuda_internal_async_open(*cuda_ctx)) {
        return -1;
    }
    const auto buft = ggml_backend_cuda_buffer_type(cuda_ctx->device);
    for (const ggml_tensor * t : std::initializer_list<const ggml_tensor *>{ w, r, s, q, k, v, mask, sinks, idx, dst }) {
        const size_t alignment = t == w || t == r || t == q || t == k || t == v || t == dst ? 16 : t == mask ? sizeof(half) : sizeof(float);
        if (t && (!t->buffer || t->buffer->buft != buft || !t->data || !ggml_cuda_is_aligned(t, alignment))) {
            return -1;
        }
    }
    // allocation dependencies cannot protect an explicit in-place update or a graph submitted without the scheduler
    for (int p = i + 3; p <= j; ++p) {
        const ggml_tensor * t = cgraph->nodes[p];
        if (!ggml_cuda_is_view_or_noop(t) && (!t->buffer || !t->data || ggml_cuda_tensors_overlap(t, w) ||
                ggml_cuda_tensors_overlap(t, r) || ggml_cuda_tensors_overlap(t, s))) {
            return -1;
        }
    }
    return j;
}
#endif

// relative-position bias: PAD (zero rows after w) -> MUL_MAT(pad, r) -> SUB(one value per column)
static int ggml_cuda_try_fuse_rel_bias(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, int i) {
    static constexpr ggml_op ops[] = { GGML_OP_PAD, GGML_OP_MUL_MAT, GGML_OP_SUB };
    const int out = i + 2;
    if (!ggml_can_fuse_subgraph(cgraph, i, 3, ops, &out, 1)) {
        return 0;
    }

    const ggml_tensor * pad = cgraph->nodes[i];
    const ggml_tensor * mm  = cgraph->nodes[i + 1];
    ggml_tensor *       dst = cgraph->nodes[i + 2];
    const ggml_tensor * w   = pad->src[0];
    const ggml_tensor * r   = mm->src[1];
    const ggml_tensor * s   = dst->src[1];

    // accept only zero rows after w (rp1 >= 0, every other value 0); op params: lp0, rp0, lp1, rp1, lp2, rp2, lp3, rp3, circular
    for (int p = 0; p < 9; ++p) {
        const int32_t v = ggml_get_op_params_i32(pad, p);
        if (p == 3 ? v < 0 : v != 0) {
            return 0;
        }
    }
    // the chain must be pad -> mm -> dst with r and s from outside it, because the kernel never writes the PAD or MUL_MAT results
    if (mm->src[0] != pad || dst->src[0] != mm || r == pad || s == pad || s == mm ||
        ggml_get_src_scale(mm, 0) || ggml_get_src_scale(mm, 1) || ggml_is_empty(dst)) {
        return 0;
    }
    if (w->type != GGML_TYPE_F32 || r->type != GGML_TYPE_F32 || s->type != GGML_TYPE_F32 ||
        !ggml_is_contiguous(w) || !ggml_is_contiguous(r) || !ggml_is_contiguous(s) || !ggml_is_contiguous(dst) ||
        w->ne[2] != 1 || w->ne[3] != 1 || w->ne[0] > GGML_CUDA_REL_BIAS_MAX_K ||
        s->ne[0] != 1 || s->ne[1] != dst->ne[1] || s->ne[2] != dst->ne[2] || s->ne[3] != dst->ne[3]) {
        return 0;
    }
    // the kernel indexes the rows with int, rounded up to its 64-thread blocks
    if (dst->ne[0] > INT32_MAX - 64) {
        return 0;
    }
    if (ggml_cuda_tensors_overlap(w, dst) || ggml_cuda_tensors_overlap(r, dst) || ggml_cuda_tensors_overlap(s, dst)) {
        return 0;
    }

    ggml_cuda_op_rel_bias(*cuda_ctx, w, r, s, dst);
    return 2;
}

// Write the grouped projection directly into the permuted output.
static int ggml_cuda_try_fuse_mul_mat_permute_cont(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, int i) {
    static constexpr ggml_op ops[] = { GGML_OP_MUL_MAT, GGML_OP_PERMUTE, GGML_OP_CONT };
    const int out = i + 2;
    if (!ggml_can_fuse_subgraph(cgraph, i, 3, ops, &out, 1)) {
        return 0;
    }

    const ggml_tensor * mm   = cgraph->nodes[i];
    const ggml_tensor * perm = cgraph->nodes[i + 1];
    ggml_tensor *       cont = cgraph->nodes[i + 2];
    const ggml_tensor * src0 = mm->src[0];
    const ggml_tensor * src1 = mm->src[1];

    if (perm->src[0] != mm || perm->view_src != mm || perm->view_offs != 0 || cont->src[0] != perm ||
        cont->type != mm->type || !ggml_is_contiguous(mm) || !ggml_is_contiguous(cont) || ggml_is_empty(cont)) {
        return 0;
    }
    if (!ggml_is_quantized(src0->type) || (src1->type != GGML_TYPE_F32 && src1->type != GGML_TYPE_BF16) ||
        (mm->type != GGML_TYPE_F32 && mm->type != GGML_TYPE_BF16) ||
        ggml_get_src_scale(mm, 0) || ggml_get_src_scale(mm, 1)) {
        return 0;
    }
    // A compute-buffer view cannot clear its padding.
    if (ggml_backend_buffer_get_usage(src0->buffer) == GGML_BACKEND_BUFFER_USAGE_COMPUTE &&
        ggml_nbytes(src0) != ggml_backend_buffer_get_alloc_size(src0->buffer, src0) && src0->view_src) {
        return 0;
    }

    // CONT may flatten the permuted dimensions, so reconstruct the strides before flattening.
    const int32_t * axes = (const int32_t *) perm->op_params;
    const size_t    ts   = ggml_type_size(mm->type);
    size_t nb_perm[GGML_MAX_DIMS];
    nb_perm[0] = ts;
    for (int d = 1; d < GGML_MAX_DIMS; ++d) {
        nb_perm[d] = nb_perm[d - 1]*perm->ne[d - 1];
    }
    ggml_tensor dst = *mm;
    for (int d = 0; d < GGML_MAX_DIMS; ++d) {
        if (axes[d] < 0 || axes[d] >= GGML_MAX_DIMS || perm->ne[axes[d]] != mm->ne[d] || perm->nb[axes[d]] != mm->nb[d]) {
            return 0;
        }
        dst.nb[d] = nb_perm[axes[d]];
        // the kernels take the dst strides as int
        if (dst.nb[d]/ts > INT32_MAX) {
            return 0;
        }
    }
    if (dst.nb[0] != ts) {
        return 0;
    }

    // Keep the kernel choice of ggml_cuda_mul_mat. Only MMVQ and MMQ accept these strides.
    const int     cc        = ggml_cuda_info().devices[cuda_ctx->device].cc;
    const int     warp_size = ggml_cuda_info().devices[cuda_ctx->device].warp_size;
    const int64_t ne11      = src1->ne[1];
    if (ggml_cuda_should_use_mmq_few(src0, src1, nullptr, mm, cc) ||
        ggml_cuda_should_use_mmvf(src0, src1->type, mm->type, cc, warp_size, ne11, /*mul_mat_id =*/ false, src1->ne[2]*src1->ne[3])) {
        return 0;
    }
    const bool use_mmvq = ggml_cuda_should_use_mmvq(src0->type, cc, ne11);
    if (!use_mmvq && !ggml_cuda_should_use_mmq(src0->type, cc, ne11, /*n_experts =*/ 0)) {
        return 0;
    }
    if (use_mmvq) {
        // MMVQ bounds the rows by the column stride, one column does not use the stride otherwise
        if (ne11 != 1) {
            return 0;
        }
        dst.nb[1] = dst.ne[0]*ts;
    }

    // Both kernels pack src1 before writing the product.
    if (ggml_cuda_tensors_overlap(src0, cont) || !ggml_cuda_check_fusion_memory_ranges(cgraph, i, 3, &out, 1, src1)) {
        return 0;
    }

    ggml_cuda_internal_async_join(*cuda_ctx, cont);

    dst.data   = cont->data;
    dst.buffer = cont->buffer;
    if (use_mmvq) {
        ggml_cuda_mul_mat_vec_q(*cuda_ctx, src0, src1, nullptr, &dst, nullptr);
    } else {
        ggml_cuda_mul_mat_q(*cuda_ctx, src0, src1, nullptr, &dst, nullptr);
    }
    return 2;
}

// conv history of a recurrent layer (build_conv_state_replay):
// GET_ROWS(hist, cols) -> CONCAT(win, x) -> the store (VIEW, RESHAPE, VIEW, CPY) -> TRANSPOSE -> CONT -> SSM_CONV -> [ADD(bias)] -> SILU
static int ggml_cuda_try_fuse_ssm_conv_hist(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, int i) {
    static constexpr ggml_op ops[] = {
        GGML_OP_GET_ROWS, GGML_OP_CONCAT, GGML_OP_VIEW, GGML_OP_RESHAPE, GGML_OP_VIEW, GGML_OP_CPY,
        GGML_OP_TRANSPOSE, GGML_OP_CONT, GGML_OP_SSM_CONV, GGML_OP_UNARY,
    };
    constexpr int n_base = sizeof(ops)/sizeof(ops[0]);

    if (i + n_base > cgraph->n_nodes) {
        return 0;
    }
    for (int k = 0; k < n_base - 1; ++k) {
        if (cgraph->nodes[i + k]->op != ops[k]) {
            return 0;
        }
    }
    const bool has_bias = cgraph->nodes[i + n_base - 1]->op == GGML_OP_ADD;
    const int  n        = has_bias ? n_base + 1 : n_base;
    if (i + n > cgraph->n_nodes || cgraph->nodes[i + n - 1]->op != GGML_OP_UNARY) {
        return 0;
    }
    if (!cuda_ctx->stream_context().concurrent_events.empty()) {
        return 0;
    }
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
    if (ggml_cuda_internal_async_open(*cuda_ctx)) {
        return 0;
    }
#endif

    ggml_tensor ** nd = cgraph->nodes + i;

    const ggml_tensor * win   = nd[0];
    const ggml_tensor * cat   = nd[1];
    const ggml_tensor * tail  = nd[2];
    const ggml_tensor * store = nd[4];
    const ggml_tensor * conv  = nd[8];
    const ggml_tensor * add   = has_bias ? nd[9] : nullptr;
    ggml_tensor *       silu  = nd[n - 1];

    const ggml_tensor * hist = win->src[0];
    const ggml_tensor * cols = win->src[1];
    const ggml_tensor * x    = cat->src[1];
    const ggml_tensor * w    = conv->src[1];
    const ggml_tensor * bias = nullptr;
    if (has_bias) {
        if (add->src[0] == conv) {
            bias = add->src[1];
        } else if (add->src[1] == conv) {
            bias = add->src[0];
        } else {
            return 0;
        }
        if (bias == conv || bias == cat) {
            return 0;
        }
    }

    if (cat->src[0] != win || ggml_get_op_params_i32(cat, 0) != 1 || tail->src[0] != cat || tail->view_src != cat ||
        nd[5]->src[0] != tail || nd[5]->src[1] != store || nd[6]->src[0] != cat || nd[7]->src[0] != nd[6] ||
        conv->src[0] != nd[7] || silu->src[0] != (has_bias ? add : conv) || ggml_get_unary_op(silu) != GGML_UNARY_OP_SILU) {
        return 0;
    }

    const int64_t C      = cat->ne[0];
    const int64_t n_conv = win->ne[1];
    const int64_t n_t    = x->ne[1];
    const int64_t S      = cat->ne[2];
    const int64_t n_dst  = tail->ne[1];

    for (const ggml_tensor * t : { hist, win, x, cat, tail, store, w, conv, (const ggml_tensor *) silu }) {
        if (t->type != GGML_TYPE_F32 || t->nb[0] != sizeof(float)) {
            return 0;
        }
    }
    if (has_bias && (add->type != GGML_TYPE_F32 || bias->type != GGML_TYPE_F32 || !ggml_is_contiguous(bias) ||
                     ggml_nelements(bias) != C || bias->ne[0] != C)) {
        return 0;
    }
    // the kernel takes d_conv 4 and one thread per channel in blocks of 128
    if (n_conv != 3 || w->ne[0] != n_conv + 1 || w->ne[1] != C || C % 128 != 0 || n_t < 1 || (n_t > 32 && n_dst > n_t) || cat->ne[3] != 1 ||
        hist->ne[0] != C || hist->ne[2] != S || cols->ne[0] != n_conv || cols->ne[1] != S || cols->nb[0] != sizeof(int32_t) ||
        x->ne[0] != C || x->ne[2] != S || !ggml_is_contiguous(cat) || !ggml_is_contiguous(silu) ||
        silu->ne[0] != C || silu->ne[1] != n_t || silu->ne[2] != S) {
        return 0;
    }
    // the store keeps the last n_dst columns
    if (n_dst < 1 || n_dst > n_conv + n_t || tail->ne[0] != C || tail->ne[2] != S || tail->nb[1] != cat->nb[1] ||
        tail->nb[2] != cat->nb[2] || tail->view_offs != (size_t) (n_conv + n_t - n_dst)*cat->nb[1] || !ggml_are_same_shape(tail, store)) {
        return 0;
    }

    // the store views are views of the history outside the group
    if (has_bias) {
        const int     idxs[]    = { i, i + 1, i + 2, i + 5, i + 6, i + 7, i + 8, i + 9, i + 10 };
        const ggml_op ops_ext[] = { ops[0], ops[1], ops[2], ops[5], ops[6], ops[7], ops[8], GGML_OP_ADD, ops[9] };
        const int     outs[]    = { i + 5, i + 10 };
        if (!ggml_can_fuse_subgraph_ext(cgraph, idxs, 9, ops_ext, outs, 2)) {
            return 0;
        }
    } else {
        const int     idxs[]    = { i, i + 1, i + 2, i + 5, i + 6, i + 7, i + 8, i + 9 };
        const ggml_op ops_ext[] = { ops[0], ops[1], ops[2], ops[5], ops[6], ops[7], ops[8], ops[9] };
        const int     outs[]    = { i + 5, i + 9 };
        if (!ggml_can_fuse_subgraph_ext(cgraph, idxs, 8, ops_ext, outs, 2)) {
            return 0;
        }
    }

    // a thread reads the window of its channel before it stores, so the store may be the history itself
    if (hist->data != store->data || hist->nb[1] != store->nb[1] || hist->nb[2] != store->nb[2]) {
        return 0;
    }
    for (const ggml_tensor * src : { hist, cols, x, w }) {
        if (ggml_cuda_tensors_overlap(silu, src) || (src != hist && ggml_cuda_tensors_overlap(store, src))) {
            return 0;
        }
    }
    if (has_bias && (ggml_cuda_tensors_overlap(silu, bias) || ggml_cuda_tensors_overlap(store, bias))) {
        return 0;
    }

    ggml_cuda_ssm_conv_state args = {};
    args.state    = (const float *) hist->data;
    args.state_sc = 1;
    args.state_sj = hist->nb[1]/sizeof(float);
    args.state_ss = hist->nb[2]/sizeof(float);
    args.cols     = (const int32_t *) cols->data;
    args.cols_ss  = cols->nb[1]/sizeof(int32_t);
    args.x        = (const float *) x->data;
    args.x_st     = x->nb[1]/sizeof(float);
    args.x_ss     = x->nb[2]/sizeof(float);
    args.bias     = has_bias ? (const float *) bias->data : nullptr;
    args.store    = (float *) store->data;
    args.store_sc = 1;
    args.store_sj = store->nb[1]/sizeof(float);
    args.store_ss = store->nb[2]/sizeof(float);
    args.n_dst    = n_dst;

    ggml_cuda_op_ssm_conv_state(*cuda_ctx, args, w, silu);
    return n - 1;
}

// conv state of a recurrent layer without rollback (build_conv_state):
// CONCAT(state, x^T) -> the store (VIEW, VIEW, CPY) -> SSM_CONV -> [ADD(bias)] -> SILU
static int ggml_cuda_try_fuse_ssm_conv_state(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, int i) {
    static constexpr ggml_op ops[] = {
        GGML_OP_CONCAT, GGML_OP_VIEW, GGML_OP_VIEW, GGML_OP_CPY, GGML_OP_SSM_CONV, GGML_OP_UNARY,
    };
    constexpr int n_base = sizeof(ops)/sizeof(ops[0]);

    if (i + n_base > cgraph->n_nodes) {
        return 0;
    }
    for (int k = 0; k < n_base - 1; ++k) {
        if (cgraph->nodes[i + k]->op != ops[k]) {
            return 0;
        }
    }
    const bool has_bias = cgraph->nodes[i + n_base - 1]->op == GGML_OP_ADD;
    const int  n        = has_bias ? n_base + 1 : n_base;
    if (i + n > cgraph->n_nodes || cgraph->nodes[i + n - 1]->op != GGML_OP_UNARY) {
        return 0;
    }
    if (!cuda_ctx->stream_context().concurrent_events.empty()) {
        return 0;
    }
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
    if (ggml_cuda_internal_async_open(*cuda_ctx)) {
        return 0;
    }
#endif

    ggml_tensor ** nd = cgraph->nodes + i;

    const ggml_tensor * cat   = nd[0];
    const ggml_tensor * tail  = nd[1];
    const ggml_tensor * store = nd[2];
    const ggml_tensor * conv  = nd[4];
    const ggml_tensor * add   = has_bias ? nd[5] : nullptr;
    ggml_tensor *       silu  = nd[n - 1];

    const ggml_tensor * state = cat->src[0];
    const ggml_tensor * xt    = cat->src[1];
    const ggml_tensor * w     = conv->src[1];
    const ggml_tensor * bias  = nullptr;
    if (has_bias) {
        if (add->src[0] == conv) {
            bias = add->src[1];
        } else if (add->src[1] == conv) {
            bias = add->src[0];
        } else {
            return 0;
        }
        if (bias == conv || bias == cat) {
            return 0;
        }
    }

    if (ggml_get_op_params_i32(cat, 0) != 0 || xt->op != GGML_OP_TRANSPOSE || tail->src[0] != cat || tail->view_src != cat ||
        nd[3]->src[0] != tail || nd[3]->src[1] != store || conv->src[0] != cat || silu->src[0] != (has_bias ? add : conv) ||
        ggml_get_unary_op(silu) != GGML_UNARY_OP_SILU) {
        return 0;
    }

    const ggml_tensor * x = xt->src[0];

    const int64_t n_conv = state->ne[0];
    const int64_t C      = cat->ne[1];
    const int64_t S      = cat->ne[2];
    const int64_t n_t    = x->ne[1];

    for (const ggml_tensor * t : { state, x, cat, tail, store, w, conv, (const ggml_tensor *) silu }) {
        if (t->type != GGML_TYPE_F32 || t->nb[0] != sizeof(float)) {
            return 0;
        }
    }
    if (has_bias && (add->type != GGML_TYPE_F32 || bias->type != GGML_TYPE_F32 || !ggml_is_contiguous(bias) ||
                     ggml_nelements(bias) != C || bias->ne[0] != C)) {
        return 0;
    }
    // the kernel takes d_conv 4 and one thread per channel in blocks of 128
    if (n_conv != 3 || w->ne[0] != n_conv + 1 || w->ne[1] != C || C % 128 != 0 || n_t < 1 || cat->ne[3] != 1 ||
        state->ne[1] != C || state->ne[2] != S || x->ne[0] != C || x->ne[2] != S || !ggml_is_contiguous(cat) ||
        !ggml_is_contiguous(silu) || silu->ne[0] != C || silu->ne[1] != n_t || silu->ne[2] != S) {
        return 0;
    }
    // the store keeps the last n_conv columns of each channel, one row of the state per seq
    if (tail->ne[0] != n_conv || tail->ne[1] != C || tail->ne[2] != S || tail->nb[1] != cat->nb[1] || tail->nb[2] != cat->nb[2] ||
        tail->view_offs != (size_t) n_t*sizeof(float) || store->ne[0] != n_conv*C || store->ne[1] != S || store->ne[2] != 1 || store->ne[3] != 1) {
        return 0;
    }

    // the cell is a view of the state outside the group
    if (has_bias) {
        const int     idxs[]    = { i, i + 1, i + 3, i + 4, i + 5, i + 6 };
        const ggml_op ops_ext[] = { ops[0], ops[1], ops[3], ops[4], GGML_OP_ADD, ops[5] };
        const int     outs[]    = { i + 3, i + 6 };
        if (!ggml_can_fuse_subgraph_ext(cgraph, idxs, 6, ops_ext, outs, 2)) {
            return 0;
        }
    } else {
        const int     idxs[]    = { i, i + 1, i + 3, i + 4, i + 5 };
        const ggml_op ops_ext[] = { ops[0], ops[1], ops[3], ops[4], ops[5] };
        const int     outs[]    = { i + 3, i + 5 };
        if (!ggml_can_fuse_subgraph_ext(cgraph, idxs, 5, ops_ext, outs, 2)) {
            return 0;
        }
    }

    // a thread reads the window of its channel before it stores, so the store may be the state itself
    if (state->data != store->data || state->nb[1] != n_conv*sizeof(float) || state->nb[2] != store->nb[1]) {
        return 0;
    }
    for (const ggml_tensor * src : { state, x, w }) {
        if (ggml_cuda_tensors_overlap(silu, src) || (src != state && ggml_cuda_tensors_overlap(store, src))) {
            return 0;
        }
    }
    if (has_bias && (ggml_cuda_tensors_overlap(silu, bias) || ggml_cuda_tensors_overlap(store, bias))) {
        return 0;
    }

    ggml_cuda_ssm_conv_state args = {};
    args.state    = (const float *) state->data;
    args.state_sc = n_conv;
    args.state_sj = 1;
    args.state_ss = state->nb[2]/sizeof(float);
    args.x        = (const float *) x->data;
    args.x_st     = x->nb[1]/sizeof(float);
    args.x_ss     = x->nb[2]/sizeof(float);
    args.bias     = has_bias ? (const float *) bias->data : nullptr;
    args.store    = (float *) store->data;
    args.store_sc = n_conv;
    args.store_sj = 1;
    args.store_ss = store->nb[1]/sizeof(float);
    args.n_dst    = n_conv;

    ggml_cuda_op_ssm_conv_state(*cuda_ctx, args, w, silu);
    return n - 1;
}

// LFM2 gated short-conv without rollback (build_lfm_shortconv):
// MUL(b, x) -> TRANSPOSE -> CONCAT(state, bx^T) -> the store (VIEW, VIEW, CPY) -> SSM_CONV -> MUL(c, conv)
static int ggml_cuda_try_fuse_ssm_conv_gated_state(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, int i) {
    static constexpr ggml_op ops[] = {
        GGML_OP_MUL, GGML_OP_TRANSPOSE, GGML_OP_CONCAT, GGML_OP_VIEW, GGML_OP_VIEW, GGML_OP_CPY, GGML_OP_SSM_CONV, GGML_OP_MUL,
    };
    constexpr int n = sizeof(ops)/sizeof(ops[0]);

    if (i + n > cgraph->n_nodes) {
        return 0;
    }
    for (int k = 0; k < n; ++k) {
        if (cgraph->nodes[i + k]->op != ops[k]) {
            return 0;
        }
    }
    if (!cuda_ctx->stream_context().concurrent_events.empty()) {
        return 0;
    }
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
    if (ggml_cuda_internal_async_open(*cuda_ctx)) {
        return 0;
    }
#endif

    ggml_tensor ** nd = cgraph->nodes + i;

    const ggml_tensor * bx_mul = nd[0];
    const ggml_tensor * bx_t   = nd[1];
    const ggml_tensor * cat    = nd[2];
    const ggml_tensor * tail   = nd[3];
    const ggml_tensor * store  = nd[4];
    const ggml_tensor * cpy    = nd[5];
    const ggml_tensor * conv   = nd[6];
    ggml_tensor *       y      = nd[7];

    const ggml_tensor * b     = bx_mul->src[0];
    const ggml_tensor * x     = bx_mul->src[1];
    const ggml_tensor * state = cat->src[0];
    const ggml_tensor * w     = conv->src[1];
    const ggml_tensor * c     = (y->src[0] == conv) ? y->src[1] : ((y->src[1] == conv) ? y->src[0] : nullptr);

    if (c == nullptr || c == conv || c == bx_mul || c == cat || bx_t->src[0] != bx_mul || cat->src[1] != bx_t || ggml_get_op_params_i32(cat, 0) != 0 ||
        tail->src[0] != cat || tail->view_src != cat || cpy->src[0] != tail || cpy->src[1] != store || conv->src[0] != cat) {
        return 0;
    }

    const int64_t n_conv = state->ne[0];
    const int64_t C      = cat->ne[1];
    const int64_t S      = cat->ne[2];
    const int64_t n_t    = bx_mul->ne[1];

    for (const ggml_tensor * t : { b, c, x, state, cat, tail, store, w, conv, (const ggml_tensor *) y }) {
        if (t->type != GGML_TYPE_F32 || t->nb[0] != sizeof(float)) {
            return 0;
        }
    }
    if (n_conv != 2 || w->ne[0] != 3 || w->ne[1] != C || C % 128 != 0 || n_t < 1 || cat->ne[3] != 1 || y->ne[3] != 1 ||
        state->ne[1] != C || state->ne[2] != S || !ggml_are_same_shape(b, bx_mul) || !ggml_are_same_shape(x, bx_mul) ||
        !ggml_are_same_shape(c, y) || bx_mul->ne[0] != C || bx_mul->ne[2] != S || !ggml_is_contiguous(cat) ||
        !ggml_is_contiguous(y) || y->ne[0] != C || y->ne[1] != n_t || y->ne[2] != S) {
        return 0;
    }
    if (tail->ne[0] != n_conv || tail->ne[1] != C || tail->ne[2] != S || tail->nb[1] != cat->nb[1] || tail->nb[2] != cat->nb[2] ||
        tail->view_offs != (size_t) n_t*sizeof(float) || store->ne[0] != n_conv*C || store->ne[1] != S || store->ne[2] != 1 || store->ne[3] != 1) {
        return 0;
    }

    const int     idxs[]    = { i, i + 1, i + 2, i + 3, i + 5, i + 6, i + 7 };
    const ggml_op ops_ext[] = { ops[0], ops[1], ops[2], ops[3], ops[5], ops[6], ops[7] };
    const int     outs[]    = { i + 5, i + 7 };
    if (!ggml_can_fuse_subgraph_ext(cgraph, idxs, 7, ops_ext, outs, 2)) {
        return 0;
    }

    if (state->data != store->data || state->nb[1] != n_conv*sizeof(float) || state->nb[2] != store->nb[1]) {
        return 0;
    }
    for (const ggml_tensor * src : { state, b, c, x, w }) {
        if (ggml_cuda_tensors_overlap(y, src) || (src != state && ggml_cuda_tensors_overlap(store, src))) {
            return 0;
        }
    }

    ggml_cuda_ssm_conv_gated_state args = {};
    args.state    = (const float *) state->data;
    args.state_sc = n_conv;
    args.state_sj = 1;
    args.state_ss = state->nb[2]/sizeof(float);
    args.b        = (const float *) b->data;
    args.b_st     = b->nb[1]/sizeof(float);
    args.b_ss     = b->nb[2]/sizeof(float);
    args.c        = (const float *) c->data;
    args.c_st     = c->nb[1]/sizeof(float);
    args.c_ss     = c->nb[2]/sizeof(float);
    args.x        = (const float *) x->data;
    args.x_st     = x->nb[1]/sizeof(float);
    args.x_ss     = x->nb[2]/sizeof(float);
    args.store    = (float *) store->data;
    args.store_sc = n_conv;
    args.store_sj = 1;
    args.store_ss = store->nb[1]/sizeof(float);

    ggml_cuda_op_ssm_conv_gated_state(*cuda_ctx, args, w, y);
    return n - 1;
}

static const ggml_tensor * ggml_cuda_view_root(const ggml_tensor * t) {
    while (t->view_src) {
        t = t->view_src;
    }
    return t;
}

// index of t in nodes [lo, hi), -1 if none
static int ggml_cuda_node_idx(const ggml_cgraph * cgraph, const ggml_tensor * t, int lo, int hi) {
    for (int j = std::max(lo, 0); j < std::min(hi, cgraph->n_nodes); ++j) {
        if (cgraph->nodes[j] == t) {
            return j;
        }
    }
    return -1;
}

// move the nodes `moved` (sorted) to right before node `end`, the other nodes keep their order
// state is what the moved nodes write in place (or null): no node in between may read or write it
static bool ggml_cuda_gather_nodes(ggml_cgraph * cgraph, const std::vector<int> & moved, int end, const ggml_tensor * state) {
    const int start = moved.front();

    std::vector<ggml_tensor *> run, kept;
    size_t k = 0;
    for (int j = start; j < end; ++j) {
        if (k < moved.size() && moved[k] == j) {
            run.push_back(cgraph->nodes[j]);
            ++k;
        } else {
            kept.push_back(cgraph->nodes[j]);
        }
    }
    if (k != moved.size()) {
        return false;
    }

    const auto is_moved = [&](const ggml_tensor * t) {
        return t && std::find(run.begin(), run.end(), t) != run.end();
    };
    for (const ggml_tensor * t : kept) {
        if (is_moved(t->view_src) || (state && ggml_cuda_view_root(t) == state)) {
            return false;
        }
        for (int s = 0; s < GGML_MAX_SRC; ++s) {
            const ggml_tensor * src = t->src[s];
            if (src && (is_moved(src) || is_moved(src->view_src) || (state && ggml_cuda_view_root(src) == state))) {
                return false;
            }
        }
    }

    std::copy(kept.begin(), kept.end(), cgraph->nodes + start);
    std::copy(run.begin(), run.end(), cgraph->nodes + start + kept.size());
    return true;
}

// gather the nodes of ggml_cuda_try_fuse_ssm_conv_hist, ggml_cuda_try_fuse_ssm_conv_state, or
// ggml_cuda_try_fuse_ssm_conv_gated_state that end at out_idx, and keep inputs live until out_idx
// no batch size checks here, graph_optimize must give the same node order for every ubatch size
static void ggml_cuda_gather_ssm_conv_state(ggml_cgraph * cgraph, int out_idx, ggml_backend_graph_optimize_params * params) {
    if (out_idx < 5) {
        return;
    }
    ggml_tensor *       out  = cgraph->nodes[out_idx];
    const ggml_tensor * conv = nullptr;
    const ggml_tensor * bias = nullptr;
    const ggml_tensor * c_in = nullptr;
    int                 conv_idx = out_idx - 1;
    if (out->op == GGML_OP_UNARY && ggml_get_unary_op(out) == GGML_UNARY_OP_SILU) {
        if (cgraph->nodes[out_idx - 1]->op == GGML_OP_ADD && out->src[0] == cgraph->nodes[out_idx - 1]) {
            const ggml_tensor * add = cgraph->nodes[out_idx - 1];
            conv_idx = out_idx - 2;
            conv = cgraph->nodes[conv_idx];
            if (conv->op != GGML_OP_SSM_CONV) {
                return;
            }
            bias = (add->src[0] == conv) ? add->src[1] : ((add->src[1] == conv) ? add->src[0] : nullptr);
            if (bias == nullptr) {
                return;
            }
        } else {
            conv = cgraph->nodes[conv_idx];
            if (out->src[0] != conv || conv->op != GGML_OP_SSM_CONV) {
                return;
            }
        }
    } else if (out->op == GGML_OP_MUL) {
        conv = cgraph->nodes[conv_idx];
        if (conv->op != GGML_OP_SSM_CONV) {
            return;
        }
        c_in = (out->src[0] == conv) ? out->src[1] : ((out->src[1] == conv) ? out->src[0] : nullptr);
        if (c_in == nullptr) {
            return;
        }
    } else {
        return;
    }

    // with rollback the conv reads CONT(TRANSPOSE(cat)), without it the concat
    const ggml_tensor * cat = conv->src[0];
    int                 end = conv_idx;
    if (conv_idx >= 2 && cat->op == GGML_OP_CONT && cat->src[0]->op == GGML_OP_TRANSPOSE &&
        cgraph->nodes[conv_idx - 1] == cat && cgraph->nodes[conv_idx - 2] == cat->src[0]) {
        cat = cat->src[0]->src[0];
        end = conv_idx - 2;
    }
    if (cat->op != GGML_OP_CONCAT) {
        return;
    }
    const bool          hist = end == conv_idx - 2;
    const ggml_tensor * win  = cat->src[0];
    const ggml_tensor * x    = hist ? cat->src[1] : cat->src[1]->src[0];
    if (hist ? win->op != GGML_OP_GET_ROWS : cat->src[1]->op != GGML_OP_TRANSPOSE) {
        return;
    }
    if (c_in != nullptr && (hist || x->op != GGML_OP_MUL)) {
        return;
    }

    const int lo      = end - 128;
    const int cat_idx = ggml_cuda_node_idx(cgraph, cat, lo, end);
    if (cat_idx < 0) {
        return;
    }

    // the store: CPY(VIEW(cat), VIEW(state))
    const ggml_tensor * cpy = nullptr;
    for (int j = cat_idx + 1; j < end && cpy == nullptr; ++j) {
        const ggml_tensor * t = cgraph->nodes[j];
        if (t->op == GGML_OP_CPY && t->src[0]->op == GGML_OP_VIEW && t->src[0]->src[0] == cat) {
            cpy = t;
        }
    }
    if (cpy == nullptr || cpy->src[1]->op != GGML_OP_VIEW) {
        return;
    }

    // the nodes of the run in graph order, the view of the state has a RESHAPE in front with rollback
    std::vector<const ggml_tensor *> run = { cat, cpy->src[0], cpy->src[1], cpy };
    if (hist) {
        run.insert(run.begin(), win);
        run.insert(run.begin() + 3, cpy->src[1]->src[0]);
    }
    std::vector<int> moved;
    for (const ggml_tensor * t : run) {
        const int idx = ggml_cuda_node_idx(cgraph, t, moved.empty() ? lo : moved.back() + 1, end);
        if (idx < 0) {
            return;
        }
        moved.push_back(idx);
    }

    if (ggml_cuda_gather_nodes(cgraph, moved, end, ggml_cuda_view_root(cpy->src[1]))) {
        if (c_in != nullptr) {
            const int cat_now = end - 4;
            const int bx_idx  = ggml_cuda_node_idx(cgraph, x, lo, cat_now);
            const int bxt_idx = bx_idx >= 0 ? ggml_cuda_node_idx(cgraph, cat->src[1], bx_idx + 1, cat_now) : -1;
            if (bx_idx >= 0 && bxt_idx >= 0) {
                if (ggml_cuda_gather_nodes(cgraph, { bx_idx, bxt_idx }, cat_now, nullptr)) {
                    params->add_alloc_dep(params->user_data, const_cast<ggml_tensor *>(x->src[0]), out);
                    params->add_alloc_dep(params->user_data, const_cast<ggml_tensor *>(x->src[1]), out);
                    params->add_alloc_dep(params->user_data, const_cast<ggml_tensor *>(c_in), out);
                }
            }
        } else {
            params->add_alloc_dep(params->user_data, const_cast<ggml_tensor *>(x), out);
            if (bias != nullptr) {
                params->add_alloc_dep(params->user_data, const_cast<ggml_tensor *>(bias), out);
            }
        }
    }
}

// gated delta net with its inputs (single gate):
// RMS_NORM -> SCALE (q), RMS_NORM -> SCALE (k), ADD(alpha, dt) -> SOFTPLUS -> MUL(a) -> RESHAPE (gate), SIGMOID (beta),
// GATED_DELTA_NET -> the stores of ggml_cuda_try_gdn_cache_fusion
static int ggml_cuda_try_fuse_gdn_prologue(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, int i) {
    static constexpr ggml_op ops[] = {
        GGML_OP_RMS_NORM, GGML_OP_SCALE, GGML_OP_RMS_NORM, GGML_OP_SCALE, GGML_OP_ADD, GGML_OP_UNARY, GGML_OP_MUL,
        GGML_OP_RESHAPE, GGML_OP_UNARY, GGML_OP_GATED_DELTA_NET,
    };
    constexpr int n = sizeof(ops)/sizeof(ops[0]);

    if (i + n > cgraph->n_nodes) {
        return 0;
    }
    for (int k = 0; k < n; ++k) {
        if (cgraph->nodes[i + k]->op != ops[k]) {
            return 0;
        }
    }

    ggml_tensor ** nd  = cgraph->nodes + i;
    ggml_tensor *  gdn = nd[9];

    if (nd[1]->src[0] != nd[0] || nd[3]->src[0] != nd[2] || nd[5]->src[0] != nd[4] || nd[6]->src[0] != nd[5] || nd[7]->src[0] != nd[6] ||
        ggml_get_unary_op(nd[5]) != GGML_UNARY_OP_SOFTPLUS || ggml_get_unary_op(nd[8]) != GGML_UNARY_OP_SIGMOID ||
        gdn->src[0] != nd[1] || gdn->src[1] != nd[3] || gdn->src[3] != nd[7] || gdn->src[4] != nd[8]) {
        return 0;
    }

    const ggml_tensor * q     = nd[0]->src[0];
    const ggml_tensor * k     = nd[2]->src[0];
    const ggml_tensor * v     = gdn->src[2];
    const ggml_tensor * alpha = nd[4]->src[0];
    const ggml_tensor * dt    = nd[4]->src[1];
    const ggml_tensor * a     = nd[6]->src[1];
    const ggml_tensor * beta  = nd[8]->src[0];

    const int64_t S_v      = v->ne[0];
    const int64_t H        = v->ne[1];
    const int64_t n_tokens = v->ne[2];
    const int64_t n_seqs   = v->ne[3];

    for (int j = 0; j < n; ++j) {
        if (nd[j]->type != GGML_TYPE_F32) {
            return 0;
        }
    }
    for (const ggml_tensor * t : { q, k, alpha, dt, a, beta }) {
        if (t->type != GGML_TYPE_F32 || t->nb[0] != sizeof(float)) {
            return 0;
        }
    }

    // the kernel norms a row of 128 values per warp, as the rms_norm kernel does for aligned rows
    if (S_v != 128 || q->ne[0] != S_v ||
        !ggml_are_same_shape(q, nd[1]) || !ggml_are_same_shape(k, nd[3]) || !ggml_are_same_stride(q, k) ||
        !ggml_cuda_is_aligned(q, 16) || !ggml_cuda_is_aligned(k, 16) ||
        (uintptr_t) nd[1]->data % 16 != 0 || (uintptr_t) nd[3]->data % 16 != 0 ||
        ggml_get_op_params_f32(nd[0], 0) != ggml_get_op_params_f32(nd[2], 0) ||
        ggml_get_op_params_f32(nd[1], 0) != ggml_get_op_params_f32(nd[3], 0) ||
        ggml_get_op_params_f32(nd[1], 1) != 0.0f || ggml_get_op_params_f32(nd[3], 1) != 0.0f) {
        return 0;
    }

    // the gate and beta are one value per head, alpha is read with the strides of beta
    if (nd[7]->ne[0] != 1 || nd[7]->ne[1] != H || nd[7]->ne[2] != n_tokens || nd[7]->ne[3] != n_seqs || !ggml_are_same_shape(nd[7], beta) ||
        alpha->ne[0] != H || alpha->ne[1] != n_tokens || alpha->ne[2] != n_seqs || alpha->ne[3] != 1 ||
        !ggml_are_same_shape(alpha, nd[4]) || !ggml_are_same_shape(alpha, nd[6]) ||
        alpha->nb[0] != beta->nb[1] || alpha->nb[1] != beta->nb[2] || alpha->nb[2] != beta->nb[3] ||
        !ggml_is_contiguous(dt) || !ggml_is_contiguous(a) || dt->ne[0] != H || ggml_nelements(dt) != H || a->ne[0] != H || ggml_nelements(a) != H) {
        return 0;
    }

    // only together with the stores, and only where the kernel with the prologue runs
    ggml_cuda_gated_delta_net_fused_cache cache;
    const int skip = ggml_cuda_try_gdn_cache_fusion(cgraph, i + n - 1, cache);
    if (skip == 0 || !ggml_cuda_gated_delta_net_prologue_supported(cuda_ctx->device, gdn, cache)) {
        return 0;
    }

    // the group: the nodes above, the stores and their views of the gdn output, k, the gate and beta
    int     idxs[31];
    ggml_op ops_ext[31];
    int     outs[8];
    int     n_sub = 0;
    int     n_out = 0;
    for (int j = 0; j < n; ++j) {
        idxs[n_sub]      = i + j;
        ops_ext[n_sub++] = ops[j];
    }
    outs[n_out++] = i + n - 1;
    for (int j = i + n; j <= i + n - 1 + skip; ++j) {
        const ggml_tensor * t = cgraph->nodes[j];
        const bool is_store = t->op == GGML_OP_CPY;
        const bool is_view  = t->op == GGML_OP_VIEW && (t->view_src == gdn || t->view_src == nd[3] || t->view_src == nd[6] || t->view_src == nd[8]);
        if (!is_store && !is_view) {
            continue;
        }
        if (n_sub == 31 || n_out == 8) {
            return 0;
        }
        idxs[n_sub]      = j;
        ops_ext[n_sub++] = t->op;
        if (is_store) {
            outs[n_out++] = j;
        }
    }
    if (!ggml_can_fuse_subgraph_ext(cgraph, idxs, n_sub, ops_ext, outs, n_out)) {
        return 0;
    }

    for (const ggml_tensor * src : { q, k, alpha, dt, a, beta }) {
        if (ggml_cuda_tensors_overlap(gdn, src)) {
            return 0;
        }
    }

    ggml_cuda_gated_delta_net_prologue pro = {};
    pro.q        = (const float *) q->data;
    pro.k        = (const float *) k->data;
    pro.sq1      = q->nb[1]/sizeof(float);
    pro.sq2      = q->nb[2]/sizeof(float);
    pro.sq3      = q->nb[3]/sizeof(float);
    pro.eps      = ggml_get_op_params_f32(nd[0], 0);
    pro.qk_scale = ggml_get_op_params_f32(nd[1], 0);
    pro.beta     = (const float *) beta->data;
    pro.sb1      = beta->nb[1]/sizeof(float);
    pro.sb2      = beta->nb[2]/sizeof(float);
    pro.sb3      = beta->nb[3]/sizeof(float);
    pro.alpha    = (const float *) alpha->data;
    pro.dt       = (const float *) dt->data;
    pro.a        = (const float *) a->data;

    ggml_cuda_op_gated_delta_net_prologue(*cuda_ctx, gdn, cache, pro);
    return n - 1 + skip;
}

// gather the nodes of ggml_cuda_try_fuse_gdn_prologue in front of the gdn at gdn_idx, and keep what the kernel reads
// in their place until the gdn. no batch size checks here (see ggml_cuda_gather_ssm_conv_state)
static void ggml_cuda_gather_gdn_prologue(ggml_cgraph * cgraph, int gdn_idx, ggml_backend_graph_optimize_params * params) {
    ggml_tensor * gdn = cgraph->nodes[gdn_idx];
    if (gdn->op != GGML_OP_GATED_DELTA_NET) {
        return;
    }

    const ggml_tensor * q    = gdn->src[0];
    const ggml_tensor * k    = gdn->src[1];
    const ggml_tensor * gate = gdn->src[3];
    const ggml_tensor * beta = gdn->src[4];
    if (q->op != GGML_OP_SCALE || q->src[0]->op != GGML_OP_RMS_NORM || k->op != GGML_OP_SCALE || k->src[0]->op != GGML_OP_RMS_NORM ||
        gate->op != GGML_OP_RESHAPE || gate->src[0]->op != GGML_OP_MUL || gate->src[0]->src[0]->op != GGML_OP_UNARY ||
        gate->src[0]->src[0]->src[0]->op != GGML_OP_ADD || beta->op != GGML_OP_UNARY) {
        return;
    }
    const ggml_tensor * mul = gate->src[0];
    const ggml_tensor * add = mul->src[0]->src[0];

    std::vector<int> moved;
    for (const ggml_tensor * t : std::initializer_list<const ggml_tensor *>{ q->src[0], q, k->src[0], k, add, mul->src[0], mul, gate, beta }) {
        const int idx = ggml_cuda_node_idx(cgraph, t, moved.empty() ? gdn_idx - 128 : moved.back() + 1, gdn_idx);
        if (idx < 0) {
            return;
        }
        moved.push_back(idx);
    }

    if (ggml_cuda_gather_nodes(cgraph, moved, gdn_idx, nullptr)) {
        for (ggml_tensor * t : { q->src[0]->src[0], k->src[0]->src[0], add->src[0], beta->src[0] }) {
            params->add_alloc_dep(params->user_data, t, gdn);
        }
    }
}

// a recurrent layer of one sequence with 128-wide heads (build_conv_state, build_gdn_l2_norm, build_recurrent_attn and
// the gated output norm) in the order of ggml_cuda_gather_gdn_chunk:
// CONCAT(history, TRANSPOSE(x)), VIEW (tail), VIEW (history), CPY, SSM_CONV, SILU, VIEW (q, k, v),
// RMS_NORM -> SCALE (q, k), ADD -> SOFTPLUS -> MUL -> RESHAPE (gate), SIGMOID (beta), GATED_DELTA_NET, the state store,
// RMS_NORM -> MUL, SIGMOID or SILU of z, MUL, with views in between
static int ggml_cuda_try_fuse_gdn_chunk(ggml_backend_cuda_context * ctx, ggml_cgraph * graph, int i) {
    static constexpr ggml_op conv_ops[] = {
        GGML_OP_CONCAT, GGML_OP_VIEW, GGML_OP_VIEW, GGML_OP_CPY, GGML_OP_SSM_CONV, GGML_OP_UNARY,
    };
    constexpr int g = 18;
    if (graph->n_nodes - i < g + 7 || graph->nodes[i + g]->op != GGML_OP_GATED_DELTA_NET ||
        !ctx->stream_context().concurrent_events.empty()) {
        return 0;
    }
    ggml_tensor ** nd = graph->nodes + i;
    for (int n = 0; n < 6; ++n) {
        if (nd[n]->op != conv_ops[n]) {
            return 0;
        }
    }
    const ggml_tensor * cat     = nd[0];
    const ggml_tensor * tail    = nd[1];
    const ggml_tensor * slot    = nd[2];
    const ggml_tensor * history = cat->src[0];
    const ggml_tensor * w       = nd[4]->src[1];
    if (ggml_get_op_params_i32(cat, 0) != 0 || cat->src[1]->op != GGML_OP_TRANSPOSE || tail->view_src != cat ||
        nd[3]->src[0] != tail || nd[3]->src[1] != slot || nd[4]->src[0] != cat || nd[5]->src[0] != nd[4] ||
        ggml_get_unary_op(nd[5]) != GGML_UNARY_OP_SILU) {
        return 0;
    }
    const ggml_tensor * x = cat->src[1]->src[0];
    const int64_t t = x->ne[1], channels = x->ne[0];
    // the store puts the last 3 columns of the concat into the history
    if (x->ne[2] != 1 || x->ne[3] != 1 || history->type != GGML_TYPE_F32 || history->ne[0] != 3 ||
        history->ne[1] != channels || ggml_nelements(history) != 3*channels || !ggml_is_contiguous(history) ||
        !ggml_is_contiguous(cat) || cat->ne[0] != t + 3 || ggml_nrows(cat) != channels || tail->ne[0] != 3 ||
        tail->ne[1] != channels || ggml_nrows(tail) != channels || tail->nb[1] != cat->nb[1] || tail->view_offs != t*sizeof(float) ||
        slot->data != history->data || ggml_nelements(slot) != 3*channels || !ggml_is_contiguous(slot)) {
        return 0;
    }

    const ggml_tensor * gdn  = nd[g];
    const ggml_tensor * q    = nd[6];
    const ggml_tensor * k    = nd[7];
    const ggml_tensor * v    = nd[8];
    const ggml_tensor * gate = gdn->src[3];
    if (nd[13]->op != GGML_OP_ADD || nd[14]->op != GGML_OP_UNARY || nd[15]->op != GGML_OP_MUL ||
        nd[16]->op != GGML_OP_RESHAPE || nd[17]->op != GGML_OP_UNARY || ggml_get_unary_op(nd[14]) != GGML_UNARY_OP_SOFTPLUS ||
        ggml_get_unary_op(nd[17]) != GGML_UNARY_OP_SIGMOID || nd[14]->src[0] != nd[13] || nd[15]->src[0] != nd[14] ||
        nd[16]->src[0] != nd[15] || gate != nd[16] || gdn->src[4] != nd[17]) {
        return 0;
    }
    const ggml_tensor * alpha = nd[13]->src[0];
    const ggml_tensor * dt    = nd[13]->src[1];
    const ggml_tensor * ssm_a = nd[15]->src[1];
    const ggml_tensor * beta  = nd[17]->src[0];
    const ggml_tensor * state = gdn->src[5];
    if (q->op != GGML_OP_VIEW || k->op != GGML_OP_VIEW || v->op != GGML_OP_VIEW ||
        nd[9]->op != GGML_OP_RMS_NORM || nd[10]->op != GGML_OP_SCALE ||
        nd[11]->op != GGML_OP_RMS_NORM || nd[12]->op != GGML_OP_SCALE ||
        nd[9]->src[0] != q || nd[10]->src[0] != nd[9] || nd[11]->src[0] != k || nd[12]->src[0] != nd[11] ||
        gdn->src[0] != nd[10] || gdn->src[1] != nd[12] || gdn->src[2] != v || gdn->src[6] ||
        ggml_get_op_params_i32(gdn, 0) != 1 || !ggml_are_same_shape(q, k) || !ggml_are_same_shape(q, nd[10]) ||
        !ggml_are_same_shape(k, nd[12]) || ggml_get_op_params_f32(nd[9], 0) != ggml_get_op_params_f32(nd[11], 0) ||
        ggml_get_op_params_f32(nd[10], 0) != ggml_get_op_params_f32(nd[12], 0) ||
        ggml_get_op_params_f32(nd[10], 1) != 0 || ggml_get_op_params_f32(nd[12], 1) != 0) {
        return 0;
    }

    const int64_t h = v->ne[1], hk = q->ne[1];
    if (h <= 0 || hk <= 0 || h % hk || channels != 128*(2*hk + h) || !ggml_is_contiguous(w) || !ggml_is_matrix(w) ||
        w->ne[0] != 4 || w->ne[1] != channels ||
        gate->ne[0] != 1 || gate->ne[1] != h || gate->ne[2] != t || gate->ne[3] != 1 ||
        !ggml_are_same_shape(gate, beta) || !ggml_is_contiguous(gate) ||
        alpha->ne[0] != h || alpha->ne[1] != t || !ggml_is_matrix(alpha) || !ggml_are_same_shape(alpha, nd[13]) ||
        !ggml_are_same_shape(alpha, nd[15]) || alpha->nb[1] != beta->nb[2] || beta->nb[1] != sizeof(float) ||
        alpha->nb[1] % sizeof(float) || !ggml_is_contiguous(dt) || !ggml_is_contiguous(ssm_a) ||
        dt->ne[0] != h || ggml_nelements(dt) != h || ssm_a->ne[0] != h || ggml_nelements(ssm_a) != h ||
        !ggml_is_contiguous(state) || ggml_nelements(state) != h*128*128 ||
        !ggml_cuda_is_aligned(q, 16) || !ggml_cuda_is_aligned(k, 16) ||
        q->view_offs != 0 || k->view_offs != 128*hk*sizeof(float) || v->view_offs != 256*hk*sizeof(float)) {
        return 0;
    }
    for (const ggml_tensor * a : { q, k, v }) {
        if (a->src[0] != nd[5] || a->view_src != nd[5] || a->ne[0] != 128 || a->ne[2] != t || a->ne[3] != 1 ||
            a->nb[1] != 128*sizeof(float) || a->nb[2] != channels*sizeof(float)) {
            return 0;
        }
    }
    ggml_cuda_gated_delta_net_fused_cache cache = {};
    const int skip = ggml_cuda_try_gdn_cache_fusion(graph, i + g, cache);
    if (!skip || skip > 6) {
        return 0;
    }
    const int c = g + skip;
    const int end = std::min(graph->n_nodes - i, c + 11);
    int r = c + 1;
    while (r < end && (nd[r]->op == GGML_OP_RESHAPE || nd[r]->op == GGML_OP_VIEW)) {
        ++r;
    }
    if (r + 3 >= end || nd[r]->op != GGML_OP_RMS_NORM || nd[r + 1]->op != GGML_OP_MUL) {
        return 0;
    }
    int j = r + 2;
    while (j < end && (nd[j]->op == GGML_OP_RESHAPE || nd[j]->op == GGML_OP_VIEW)) {
        ++j;
    }
    if (j + 1 >= end || nd[j]->op != GGML_OP_UNARY || nd[j + 1]->op != GGML_OP_MUL) {
        return 0;
    }
    const ggml_tensor * y      = nd[r]->src[0];
    const ggml_tensor * norm_w = nd[r + 1]->src[1];
    const ggml_tensor * z      = nd[j]->src[0];
    const ggml_tensor * dst    = nd[j + 1];
    const ggml_unary_op act    = ggml_get_unary_op(nd[j]);
    if ((act != GGML_UNARY_OP_SIGMOID && act != GGML_UNARY_OP_SILU) || y->view_src != gdn || y->view_offs ||
        y->ne[0] != 128 || y->ne[1] != h || y->ne[2] != t || y->ne[3] != 1 ||
        !ggml_are_same_shape(y, z) || !ggml_are_same_shape(y, dst) || !ggml_is_contiguous(y) ||
        !ggml_is_contiguous(dst) || z->nb[1] != 128*sizeof(float) || z->nb[2] % sizeof(float) ||
        !ggml_is_contiguous(norm_w) || norm_w->ne[0] != 128 || ggml_nelements(norm_w) != 128 ||
        nd[r + 1]->src[0] != nd[r] || dst->src[0] != nd[r + 1] || dst->src[1] != nd[j]) {
        return 0;
    }
    // the computed nodes and their internal views; the two cache views are outside
    int idx[36], count = 0;
    ggml_op ops[36];
    for (int n = 0; n <= j + 1; ++n) {
        const ggml_tensor * a = nd[n];
        if (a->type != GGML_TYPE_F32 || a->nb[0] != sizeof(float)) {
            return 0;
        }
        if (n == 2 || ((a->op == GGML_OP_VIEW || a->op == GGML_OP_RESHAPE) && n > g && a->view_src != gdn)) {
            continue;
        }
        idx[count] = i + n;
        ops[count++] = a->op;
    }
    const int outs[] = { i + 3, i + c, i + j + 1 };
    if (!ggml_can_fuse_subgraph_ext(graph, idx, count, ops, outs, 3)) {
        return 0;
    }
    const ggml_tensor * state_out = nd[c];
    for (const ggml_tensor * a : { x, w, alpha, dt, ssm_a, beta, state, norm_w, z }) {
        if (ggml_cuda_node_idx(graph, ggml_cuda_view_root(a), i, i + j + 2) >= 0 ||
            a->type != GGML_TYPE_F32 || a->nb[0] != sizeof(float) || ggml_cuda_tensors_overlap(a, history) ||
            (ggml_cuda_tensors_overlap(a, state_out) && (a != state || a->data != state_out->data)) ||
            (ggml_cuda_tensors_overlap(a, dst) && (a != z || z->data != dst->data || !ggml_is_contiguous(z)))) {
            return 0;
        }
    }
    if (ggml_cuda_tensors_overlap(history, state_out) || ggml_cuda_tensors_overlap(dst, state_out) ||
        ggml_cuda_tensors_overlap(history, dst)) {
        return 0;
    }
    // keep the token recurrence where the gdn takes it, so that the result stays the same
    if (ggml_cuda_gated_delta_net_prologue_supported(ctx->device, gdn, cache)) {
        return 0;
    }

    ggml_cuda_gdn_chunk_args a = {};
    a.x         = (const float *) x->data;
    a.history   = (float *) history->data;
    a.weight    = (const float *) w->data;
    a.alpha     = (const float *) alpha->data;
    a.beta      = (const float *) beta->data;
    a.dt        = (const float *) dt->data;
    a.ssm_a     = (const float *) ssm_a->data;
    a.state_in  = (const float *) state->data;
    a.state_out = cache.data;
    a.z         = (const float *) z->data;
    a.norm_w    = (const float *) norm_w->data;
    a.dst       = (float *) dst->data;
    a.heads     = h;
    a.qk_heads  = hk;
    a.tokens    = t;
    a.x_stride  = x->nb[1] / sizeof(float);
    a.z_stride  = z->nb[2] / sizeof(float);
    a.ab_stride = alpha->nb[1] / sizeof(float);
    a.eps       = ggml_get_op_params_f32(nd[9], 0);
    a.l2_scale  = ggml_get_op_params_f32(nd[10], 0);
    a.norm_eps  = ggml_get_op_params_f32(nd[r], 0);
    a.silu      = act == GGML_UNARY_OP_SILU;
    if (t > INT_MAX || h > INT_MAX || x->nb[1] % sizeof(float) || !ggml_cuda_gdn_chunk_supported(ctx->device, a)) {
        return 0;
    }
    ggml_cuda_gdn_chunk_launch(a, ctx->stream());
    return j + 1;
}

// gather the nodes of ggml_cuda_try_fuse_gdn_chunk after ggml_cuda_gather_gdn_prologue: the convolution goes right
// before the prologue, which stays whole for short ubatches, and a separate gate projection goes before both.
// no batch size checks here (see ggml_cuda_gather_ssm_conv_state)
static void ggml_cuda_gather_gdn_chunk(ggml_cgraph * graph, int gi, int device, ggml_backend_graph_optimize_params * params) {
    ggml_tensor * gd = graph->nodes[gi];
    if (gd->op != GGML_OP_GATED_DELTA_NET || gi < 18 || gd->src[2]->ne[0] != 128 || gd->src[3]->ne[0] != 1 || gd->src[6] ||
        ggml_get_op_params_i32(gd, 0) != 1 || !ggml_cuda_gdn_chunk_available(device, gd->src[2]->ne[1], gd->src[0]->ne[1])) {
        return;
    }
    ggml_tensor *  v   = gd->src[2];
    ggml_tensor ** pro = graph->nodes + gi - 9;
    if (gd->src[0] != pro[1] || gd->src[1] != pro[3] || gd->src[3] != pro[7] || gd->src[4] != pro[8] ||
        pro[0]->op != GGML_OP_RMS_NORM || pro[2]->op != GGML_OP_RMS_NORM || pro[4]->op != GGML_OP_ADD ||
        pro[6]->op != GGML_OP_MUL || pro[8]->op != GGML_OP_UNARY || v->op != GGML_OP_VIEW || v->src[0]->op != GGML_OP_UNARY) {
        return;
    }
    const int i = ggml_cuda_node_idx(graph, v->src[0], gi - 128, gi) - 5;
    if (i < 0 || i + 18 > gi) {
        return;
    }
    ggml_tensor ** nd = graph->nodes + i;
    if (nd[0]->op != GGML_OP_CONCAT || nd[0]->src[1]->op != GGML_OP_TRANSPOSE || nd[3]->op != GGML_OP_CPY ||
        nd[3]->src[1] != nd[2] || nd[4]->op != GGML_OP_SSM_CONV || nd[4]->src[0] != nd[0] ||
        nd[5]->src[0] != nd[4] || nd[6] != pro[0]->src[0] || nd[7] != pro[2]->src[0] || nd[8] != v ||
        nd[2]->op != GGML_OP_VIEW || ggml_cuda_view_root(nd[0]->src[0]) != ggml_cuda_view_root(nd[2])) {
        return;
    }

    int j = gi + 1;
    const int end = std::min(graph->n_nodes, gi + 18);
    const auto is_view = [&](int n) {
        return graph->nodes[n]->op == GGML_OP_VIEW || graph->nodes[n]->op == GGML_OP_RESHAPE;
    };
    const auto views = [&] {
        while (j < end && is_view(j)) {
            ++j;
        }
    };
    views();
    if (j >= end || graph->nodes[j]->op != GGML_OP_CPY || graph->nodes[j]->src[0]->view_src != gd) {
        return;
    }
    ggml_tensor * st = graph->nodes[j++];
    views();

    // a separate gate projection, before the output norm or between the norm and the activation of z
    int zp = -1;
    if (j < end && graph->nodes[j]->op == GGML_OP_MUL_MAT) {
        zp = j++;
        views();
    }
    if (j + 1 >= end || graph->nodes[j]->op != GGML_OP_RMS_NORM || graph->nodes[j]->src[0]->view_src != gd ||
        graph->nodes[j + 1]->op != GGML_OP_MUL) {
        return;
    }
    j += 2;
    views();
    if (zp < 0 && j < end && graph->nodes[j]->op == GGML_OP_MUL_MAT) {
        zp = j++;
        views();
    }
    if (j + 1 >= end || graph->nodes[j]->op != GGML_OP_UNARY || graph->nodes[j + 1]->op != GGML_OP_MUL ||
        (zp >= 0 && ggml_cuda_view_root(graph->nodes[j]->src[0]) != graph->nodes[zp])) {
        return;
    }
    ggml_tensor * out = graph->nodes[j + 1];

    // the convolution goes right before the prologue, or with the rest of the layer after the gate projection
    std::vector<int> moved = { i, i + 1, i + 2, i + 3, i + 4, i + 5, i + 6, i + 7, i + 8 };
    int stop = gi - 9;
    if (zp >= 0) {
        const ggml_tensor * z    = graph->nodes[zp];
        const ggml_tensor * root = ggml_cuda_view_root(st->src[1]);
        for (const ggml_tensor * src : z->src) {
            if (src && ggml_cuda_view_root(src) == root) {
                return;
            }
        }
        for (int l = gi - 9; l < zp; ++l) {
            moved.push_back(l);
        }
        stop = zp + 1;
        while (stop < end && is_view(stop) && graph->nodes[stop]->view_src == z) {
            ++stop;
        }
    }

    // do not move a reader across an in-place write, the gather checks the cache roots
    for (int l = i; l < stop; ++l) {
        const ggml_tensor * n = graph->nodes[l];
        if (n != nd[3] && n != st && n->view_src && !ggml_cuda_is_view_or_noop(n)) {
            return;
        }
    }

    ggml_tensor * x       = nd[0]->src[1]->src[0];
    ggml_tensor * w       = nd[4]->src[1];
    ggml_tensor * history = nd[2];
    ggml_tensor * add     = pro[4];
    ggml_tensor * mul     = pro[6];
    ggml_tensor * beta    = pro[8]->src[0];
    if (!ggml_cuda_gather_nodes(graph, moved, stop, ggml_cuda_view_root(history))) {
        return;
    }
    for (ggml_tensor * input : { x, w, history, add->src[0], add->src[1], mul->src[1], beta, gd->src[5], st }) {
        params->add_alloc_dep(params->user_data, input, out);
    }
}

static int ggml_cuda_try_fuse_inkling2(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, int i) {
    switch (cgraph->nodes[i]->op) {
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
        case GGML_OP_MUL_MAT:
            return ggml_cuda_try_fuse_loop_ctrl_up(cuda_ctx, cgraph, i);
#endif
        case GGML_OP_CONCAT:
            if (int n = ggml_cuda_try_fuse_short_conv(cuda_ctx, cgraph, i)) {
                return n;
            }
            if (int n = ggml_cuda_try_fuse_loop_ctrl(cuda_ctx, cgraph, i)) {
                return n;
            }
            return ggml_cuda_try_fuse_depth_mix(cuda_ctx, cgraph, i);
        case GGML_OP_CONT:
            return ggml_cuda_try_fuse_loop_ctrl(cuda_ctx, cgraph, i);
        case GGML_OP_RMS_NORM:
            return ggml_cuda_try_fuse_depth_mix(cuda_ctx, cgraph, i);
        case GGML_OP_MUL:
        case GGML_OP_L2_NORM:
            return ggml_cuda_try_fuse_l2_clip(cuda_ctx, cgraph, i);
        case GGML_OP_SCALE:
            return ggml_cuda_try_fuse_situ(cuda_ctx, cgraph, i);
        case GGML_OP_PAD:
            return ggml_cuda_try_fuse_rel_bias(cuda_ctx, cgraph, i);
        default:
            return 0;
    }
}

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
// The shared projections can still follow the reduction before allocation.
static ggml_tensor * ggml_cuda_match_moe_combine(
        const ggml_cgraph * graph, int next, const ggml_cuda_moe_weighted_reduction_match & match, int gap) {
    if (graph->n_nodes - next < gap + 3 || match.expert_scale || match.dst->type != GGML_TYPE_F32 ||
            match.dst->ne[0] % 4 != 0 || !ggml_node_has_n_uses(graph, next - 1, 1)) {
        return nullptr;
    }
    const int i = next + gap;
    if (!ggml_can_fuse_subgraph(graph, i, { GGML_OP_UNARY, GGML_OP_MUL, GGML_OP_ADD }, { i + 2 })) {
        return nullptr;
    }
    ggml_tensor * sig = graph->nodes[i];
    ggml_tensor * mul = graph->nodes[i + 1];
    ggml_tensor * add = graph->nodes[i + 2];
    if (ggml_get_unary_op(sig) != GGML_UNARY_OP_SIGMOID || mul->src[1] != sig || add->src[0] != match.dst || add->src[1] != mul ||
            sig->view_src || mul->view_src || mul->src[0] == sig || !sig->src[0] || !mul->src[0] ||
            sig->src[0]->ne[0] != 1 || sig->type != GGML_TYPE_F32 || mul->type != GGML_TYPE_F32 || add->type != GGML_TYPE_F32) {
        return nullptr;
    }
    if (gap && (mul->src[0] != graph->nodes[i - 2] || sig->src[0] != graph->nodes[i - 1] ||
            mul->src[0]->op != GGML_OP_MUL_MAT || sig->src[0]->op != GGML_OP_MUL_MAT)) {
        return nullptr;
    }
    if (gap == 5 && (graph->nodes[next]->op != GGML_OP_MUL_MAT || graph->nodes[next + 1]->op != GGML_OP_MUL_MAT ||
            graph->nodes[next + 2]->op != GGML_OP_GLU || mul->src[0]->src[1] != graph->nodes[next + 2])) {
        return nullptr;
    }
    return add;
}

static bool ggml_cuda_moe_combine_supported(
        ggml_backend_cuda_context & ctx, const ggml_cuda_moe_weighted_reduction_match & match, const ggml_tensor * add) {
    const ggml_tensor * mul    = add->src[1];
    const ggml_tensor * shared = mul->src[0];
    const ggml_tensor * gate   = mul->src[1]->src[0];
    const int64_t       slots  = match.experts->ne[1];
    const int64_t       tokens = add->ne[1];
    if (!ctx.stream_context().concurrent_events.empty() || ggml_cuda_internal_async_open(ctx) ||
            slots < 2 || slots > MOE_WEIGHTED_REDUCTION_MAX_EXPERTS || tokens <= 0 || tokens > UINT16_MAX ||
            add->ne[0] <= 0 || add->ne[0] / 4 > UINT32_MAX / slots / tokens ||
            !ggml_are_same_shape(add, match.dst) || !ggml_are_same_shape(add, shared) || !ggml_are_same_shape(add, mul) ||
            !ggml_is_matrix(gate) || gate->ne[1] != tokens || !ggml_are_same_shape(gate, mul->src[1]) ||
            !ggml_is_contiguous(add) || !ggml_cuda_is_aligned(add, alignof(float4)) || !add->buffer || !add->data) {
        return false;
    }
    for (const ggml_tensor * src : { match.experts, match.weights, shared, gate }) {
        const size_t alignment = src == shared || src == match.experts ? alignof(float4) : alignof(float);
        if (src->type != GGML_TYPE_F32 || !ggml_is_contiguous(src) || !ggml_cuda_is_aligned(src, alignment) ||
                !src->buffer || !src->data || ggml_cuda_tensors_overlap(src, add)) {
            return false;
        }
    }
    return true;
}

static int ggml_cuda_find_moe_combine(ggml_backend_cuda_context & ctx, const ggml_cgraph * graph, int producer);

static int ggml_cuda_fuse_lowbit_pair(ggml_backend_cuda_context & ctx, ggml_cgraph * graph, int i, ggml_cuda_fusion_carry & carry) {
    ggml_tensor * glu = graph->nodes[i + 2];
    const ggml_tensor * gate = glu->src[0];
    const ggml_tensor * up = glu->src[1];
    const ggml_tensor * ids = up->src[2];
    const int cc = ggml_cuda_info().devices[ctx.device].cc;
    if (!ctx.stream_context().concurrent_events.empty() || !ggml_cuda_should_fuse_mul_mat(up, gate, glu) ||
            ggml_get_glu_op(glu) != GGML_GLU_OP_SWIGLU || !ggml_cuda_mmq_lowbit_pair(up->src[0]->type) ||
            ggml_prec_get_src(up, 1) != ggml_prec_get_src(gate, 1)) {
        return 0;
    }
    auto eligible = [&](const ggml_tensor * mm) {
        const ggml_tensor * w = mm->src[0];
        return ggml_is_contiguous(w) && uintptr_t(w->data) % alignof(uint4) == 0 && !ggml_cuda_tensors_overlap(glu, w) &&
            ggml_get_op_params_i32(mm, 1) == GGML_HINT_NONE && !ggml_get_src_scale(mm, 0) && !ggml_get_src_scale(mm, 1) &&
            ggml_cuda_mmq_prec_src1_supported(ggml_prec_get_src(mm, 1)) && ids->ne[1] > get_mmvq_mmid_max_batch(w->type, cc) &&
            ggml_cuda_should_use_mmq(w->type, cc, ids->ne[1], w->ne[2]) &&
            !ggml_cuda_should_use_mmq_few(w, mm->src[1], ids, mm, cc);
    };
    if (!eligible(up) || !eligible(gate) || ggml_cuda_tensors_overlap(glu, ids) || ggml_cuda_tensors_overlap(glu, up->src[1])) {
        return 0;
    }
    if (i + 3 < graph->n_nodes && graph->nodes[i + 3]->op == GGML_OP_MUL_MAT_ID) {
        ggml_tensor * down = graph->nodes[i + 3];
        const int outputs[] = { i + 2, i + 3 };
        if (down->src[0]->type == GGML_TYPE_IQ4_NL && down->src[1] == glu && down->src[2] == ids &&
                (down->flags & GGML_TENSOR_FLAG_COMPUTE) && eligible(down) &&
                ggml_can_fuse_subgraph(graph, i, { GGML_OP_MUL_MAT_ID, GGML_OP_MUL_MAT_ID, GGML_OP_GLU, GGML_OP_MUL_MAT_ID }, { i + 3 }) &&
                ggml_cuda_check_fusion_memory_ranges(graph, i, 4, outputs, 2) && !ggml_cuda_tensors_overlap(glu, down) &&
                !ggml_cuda_tensors_overlap(down, ids) && !ggml_cuda_tensors_overlap(down, down->src[0]) &&
                !ggml_cuda_tensors_overlap(down, up->src[0]) && !ggml_cuda_tensors_overlap(down, gate->src[0]) &&
                !ggml_cuda_tensors_overlap(down, up->src[1])) {
            // BF16 down carry only pays off when expert tiles are dense (>= 16 routed columns per expert).
            const bool dense_enough = ids->ne[0] > 0 && ids->ne[1] > 0 && up->src[0]->ne[2] > 0 &&
                up->src[0]->ne[2] <= INT64_MAX / 16 &&
                (ids->ne[0] > INT64_MAX / ids->ne[1] || ids->ne[0] * ids->ne[1] >= 16 * up->src[0]->ne[2]);
            const int reader = dense_enough && carry.expert_node < 0 ? ggml_cuda_find_moe_combine(ctx, graph, i + 3) : -1;
            if (ggml_cuda_try_lowbit_pair(ctx, up, gate, glu, down, reader >= 0)) {
                if (reader >= 0) {
                    carry.expert_node = reader;
                }
                return 4;
            }
        }
    }
    return ggml_cuda_try_lowbit_pair(ctx, up, gate, glu, nullptr, false) ? 3 : 0;
}
#endif

// Only the next dense MMQ may read the GLU. Its output width can differ from the GLU width.
static ggml_tensor * ggml_cuda_glu_mmq_down(ggml_backend_cuda_context & ctx, const ggml_cgraph * graph, int i) {
    if (i + 1 >= graph->n_nodes || graph->nodes[i + 1]->op != GGML_OP_MUL_MAT ||
            !ggml_node_has_n_uses(graph, i, 1) || !ctx.stream_context().concurrent_events.empty()) {
        return nullptr;
    }

    const ggml_tensor * glu  = graph->nodes[i];
    const ggml_tensor * gate = glu->src[0];
    const ggml_tensor * up   = glu->src[1];
    ggml_tensor *       down = graph->nodes[i + 1];
    const ggml_tensor * w    = down->src[0];
    if (!w || down->src[1] != glu || !(down->flags & GGML_TENSOR_FLAG_COMPUTE) ||
            ggml_get_src_scale(down, 0) || ggml_get_src_scale(down, 1) || ggml_get_op_params_i32(down, 1) != GGML_HINT_NONE ||
            ggml_get_src_scale(up, 0) || ggml_get_src_scale(gate, 0) || ggml_get_src_scale(up, 1) || ggml_get_src_scale(gate, 1) ||
            glu->type != GGML_TYPE_F32 || down->type != GGML_TYPE_F32 || gate->type != GGML_TYPE_F32 || up->type != GGML_TYPE_F32 ||
            !ggml_is_matrix(glu) || !ggml_is_matrix(down) || !ggml_is_matrix(w) || !ggml_is_matrix(up->src[0]) ||
            !ggml_are_same_shape(up, glu) || !ggml_are_same_shape(gate, glu) ||
            w->ne[0] != glu->ne[0] || w->ne[1] != down->ne[0] || glu->ne[1] != down->ne[1] ||
            glu->ne[0] <= 0 || glu->ne[0] % MATRIX_ROW_PADDING != 0 || glu->ne[1] <= 1 || down->ne[0] <= 0 ||
            glu->ne[0] > INT32_MAX/glu->ne[1] || down->ne[0] > INT32_MAX/glu->ne[1] ||
            !ggml_is_contiguous(glu) || !ggml_is_contiguous(down) || !ggml_is_contiguous(w) ||
            !ggml_cuda_is_aligned(glu, sizeof(float4)) || !glu->buffer || !down->buffer || !w->buffer) {
        return nullptr;
    }

    if (w->view_src && ggml_backend_buffer_get_usage(w->buffer) == GGML_BACKEND_BUFFER_USAGE_COMPUTE &&
            ggml_nbytes(w) != ggml_backend_buffer_get_alloc_size(w->buffer, w)) {
        return nullptr;
    }
    const int cc = ggml_cuda_info().devices[ctx.device].cc;
    if (!ggml_cuda_should_use_mmq(w->type, cc, glu->ne[1], /*n_experts =*/ 0) ||
            ggml_cuda_should_use_mmvq(w->type, cc, glu->ne[1]) || ggml_cuda_should_use_mmq_few(w, glu, nullptr, down, cc) ||
            !ggml_cuda_mmq_can_pack_glu(ctx, down) || ggml_cuda_tensors_overlap(down, w)) {
        return nullptr;
    }
    // The down kernel reads the packed GLU throughout the product.
    for (const ggml_tensor * t : { gate->src[0], up->src[0], up->src[1], down->src[0], down }) {
        if (!t->buffer || ggml_cuda_tensors_overlap(glu, t)) {
            return nullptr;
        }
    }
    return down;
}

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
// Two weighted RMS norms feed a sum, a weighted RMS norm, a residual add and a scalar multiply.
static bool ggml_cuda_match_parallel_post_norm(const ggml_cgraph * graph, int i) {
    if (graph->n_nodes - i < 9 || graph->nodes[i+2]->op != GGML_OP_RMS_NORM) {
        return false;
    }

    ggml_tensor * const * n = graph->nodes + i;
    const ggml_tensor * dst = n[8];
    if (dst->type != GGML_TYPE_F32 || !ggml_is_matrix(dst) || dst->ne[0] <= 2048 || dst->ne[0] > 4096 ||
            dst->ne[0] % 4 != 0 || dst->ne[1] < 256 || dst->ne[1] > INT_MAX) {
        return false;
    }

    const ggml_op ops[] = {
        GGML_OP_RMS_NORM, GGML_OP_MUL, GGML_OP_RMS_NORM, GGML_OP_MUL, GGML_OP_ADD,
        GGML_OP_RMS_NORM, GGML_OP_MUL, GGML_OP_ADD, GGML_OP_MUL,
    };
    const int out = i + 8;
    if (!ggml_can_fuse_subgraph(graph, i, 9, ops, &out, 1) ||
            !ggml_check_edges(graph, i, {{1, 0, 0}, {3, 0, 2}, {5, 0, 4}, {6, 0, 5}, {8, 0, 7}}) ||
            !((n[4]->src[0] == n[1] && n[4]->src[1] == n[3]) || (n[4]->src[0] == n[3] && n[4]->src[1] == n[1])) ||
            (n[7]->src[0] != n[6] && n[7]->src[1] != n[6])) {
        return false;
    }

    return true;
}

static int ggml_cuda_try_fuse_parallel_post_norm(ggml_backend_cuda_context * ctx, const ggml_cgraph * graph, int i) {
    if (!ggml_cuda_match_parallel_post_norm(graph, i) || !ctx->stream_context().concurrent_events.empty() || ggml_cuda_internal_async_open(*ctx)) {
        return 0;
    }
    ggml_tensor * const * n = graph->nodes + i;
    const ggml_tensor * dst = n[8];
    const auto & device = ggml_cuda_info().devices[ctx->device];
    constexpr int threads = ggml_cuda_parallel_post::threads;
    if (device.warp_size != WARP_SIZE || device.smpb < (threads/WARP_SIZE)*sizeof(float)) {
        return 0;
    }

    for (int j = 0; j < 9; ++j) {
        if (!n[j]->buffer || !n[j]->data || n[j]->type != GGML_TYPE_F32 || !ggml_are_same_shape(n[j], dst) ||
                !ggml_is_contiguous(n[j]) || !ggml_cuda_is_aligned(n[j], 16) ||
                (j < 8 && !ggml_node_has_n_uses(graph, i+j, 1)) ||
                (n[j]->op == GGML_OP_RMS_NORM && !(ggml_get_op_params_f32(n[j], 0) >= 0.0f))) {
            return 0;
        }
    }

    const ggml_tensor * dn  = n[0]->src[0];
    const ggml_tensor * rt  = n[2]->src[0];
    const ggml_tensor * res = n[7]->src[n[7]->src[0] == n[6] ? 1 : 0];
    const ggml_tensor * wd  = n[1]->src[1];
    const ggml_tensor * wr  = n[3]->src[1];
    const ggml_tensor * wp  = n[6]->src[1];
    const ggml_tensor * sc  = n[8]->src[1];

    // Each thread reads its own float4 before writing it. A shifted overlap can cross rows.
    for (const ggml_tensor * x : { dn, rt, res }) {
        if (!x || !x->buffer || !x->data || x->type != GGML_TYPE_F32 || !ggml_are_same_shape(x, dst) ||
                !ggml_is_contiguous(x) || !ggml_cuda_is_aligned(x, 16) ||
                (x->data != dst->data && ggml_cuda_tensors_overlap(x, dst))) {
            return 0;
        }
    }
    for (const ggml_tensor * w : { wd, wr, wp }) {
        if (!w || !w->buffer || !w->data || w->type != GGML_TYPE_F32 || !ggml_is_vector(w) || w->ne[0] != dst->ne[0] ||
                !ggml_is_contiguous(w) || !ggml_cuda_is_aligned(w, 16) || ggml_cuda_tensors_overlap(w, dst)) {
            return 0;
        }
    }
    if (!sc || !sc->buffer || !sc->data || sc->type != GGML_TYPE_F32 || !ggml_is_scalar(sc) ||
            !ggml_cuda_is_aligned(sc, alignof(float)) || ggml_cuda_tensors_overlap(sc, dst)) {
        return 0;
    }

    const ggml_cuda_kernel_launch_params params(dim3(dst->ne[1]), dim3(threads), 0, ctx->stream());
    ggml_cuda_kernel_launch(ggml_cuda_parallel_post::parallel_post_norm, params,
        (const float4 *) dn->data, (const float4 *) wd->data, (const float4 *) rt->data, (const float4 *) wr->data,
        (const float4 *) wp->data, (const float4 *) res->data, (const float *) sc->data, (float4 *) dst->data,
        int(dst->ne[0]), ggml_get_op_params_f32(n[0], 0), ggml_get_op_params_f32(n[2], 0), ggml_get_op_params_f32(n[5], 0));
    return 8;
}
#endif

// MUL -> ADD -> SIGMOID -> SCALE of the hyper-connection pre/post weights (deepseek4, glm5-next)
static int ggml_cuda_try_fuse_hc_weights(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, int i, const ggml_cuda_fusion_carry & carry) {
    const ggml_op ops[4] = { GGML_OP_MUL, GGML_OP_ADD, GGML_OP_UNARY, GGML_OP_SCALE };
    int idxs[4];

    // the view of the base weights can be between the MUL and the ADD
    int j = i;
    for (int k = 0; k < 4; ++k, ++j) {
        while (j < cgraph->n_nodes && ggml_cuda_is_view_or_noop(cgraph->nodes[j])) {
            ++j;
        }
        if (j >= cgraph->n_nodes || cgraph->nodes[j]->op != ops[k]) {
            return 0;
        }
        idxs[k] = j;
    }
    if ((carry.hc_residual_node >= i && carry.hc_residual_node <= idxs[3]) ||
            (carry.expert_node >= i && carry.expert_node <= idxs[3])) {
        return 0;
    }
    if (!ggml_can_fuse_subgraph_ext(cgraph, idxs, 4, ops, &idxs[3], 1)) {
        return 0;
    }

    const ggml_tensor * mul      = cgraph->nodes[idxs[0]];
    const ggml_tensor * add      = cgraph->nodes[idxs[1]];
    const ggml_tensor * sigmoid  = cgraph->nodes[idxs[2]];
    ggml_tensor *       dst      = cgraph->nodes[idxs[3]];
    const ggml_tensor * x        = mul->src[0];
    const ggml_tensor * scale_in = mul->src[1];
    const ggml_tensor * base     = add->src[1];

    // the fused kernel does not write the MUL output, so it cannot be the base
    if (add->src[0] != mul || base == mul || sigmoid->src[0] != add || dst->src[0] != sigmoid ||
        ggml_get_unary_op(sigmoid) != GGML_UNARY_OP_SIGMOID) {
        return 0;
    }
    for (const ggml_tensor * t : { x, scale_in, base, (const ggml_tensor *) dst }) {
        if (t->type != GGML_TYPE_F32 || t->nb[0] != sizeof(float)) {
            return 0;
        }
    }
    if (!ggml_is_matrix(x) || !ggml_are_same_shape(x, dst) || !ggml_is_scalar(scale_in) ||
        !ggml_is_vector(base) || base->ne[0] != x->ne[0]) {
        return 0;
    }

    const bool x_in_place = x->data == dst->data && x->nb[1] == dst->nb[1];
    if ((!x_in_place && ggml_cuda_tensors_overlap(x, dst)) || ggml_cuda_tensors_overlap(scale_in, dst) ||
        ggml_cuda_tensors_overlap(base, dst)) {
        return 0;
    }

    ggml_cuda_op_dsv4_hc_weights(*cuda_ctx, x, scale_in, base, dst);
    return idxs[3] - i;
}

static int ggml_cuda_match_set_rows_pair(const ggml_cgraph * cgraph, int i) {
    const ggml_tensor * a = cgraph->nodes[i];
    if (a->op != GGML_OP_SET_ROWS) {
        return 0;
    }

    int j = i + 1;
    while (j < cgraph->n_nodes && ggml_cuda_is_view_or_noop(cgraph->nodes[j])) {
        ++j;
    }
    if (j == cgraph->n_nodes) {
        return 0;
    }
    const ggml_tensor * b = cgraph->nodes[j];
    return b->op == GGML_OP_SET_ROWS && b->type == a->type && (b->flags & GGML_TENSOR_FLAG_COMPUTE) ? j - i : 0;
}

// The reduction can apply the down projection scale by expert id.
static bool ggml_cuda_match_moe_scale(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, int i, ggml_cuda_moe_weighted_reduction_match & match) {
    ggml_tensor *       down  = cgraph->nodes[i];
    const ggml_tensor * scale = ggml_get_src_scale(down, 0);
    const ggml_tensor * ids   = down->src[2];
    if (i + 1 >= cgraph->n_nodes || cgraph->nodes[i + 1]->op != GGML_OP_MUL ||
            !cuda_ctx->stream_context().concurrent_events.empty() || ggml_cuda_internal_async_open(*cuda_ctx) ||
            !ggml_node_has_n_uses(cgraph, i, 1) || down->type != GGML_TYPE_F32 ||
            !ggml_is_quantized(down->src[0]->type) || ggml_needs_scale(down->src[0]->type) || ggml_get_src_scale(down, 1) ||
            scale->type != GGML_TYPE_F32 || !ggml_is_vector(scale) || scale->ne[0] != down->src[0]->ne[2] || !ggml_is_contiguous(scale) ||
            !ggml_cuda_is_aligned(scale, alignof(float)) || ids->type != GGML_TYPE_I32 || !ggml_is_matrix(ids) ||
            ids->ne[0] != down->ne[1] || ids->ne[1] != down->ne[2] || down->ne[3] != 1 ||
            ids->nb[0] != sizeof(int32_t) || ids->nb[1] % sizeof(int32_t) != 0 || !ggml_cuda_is_aligned(ids, alignof(int32_t)) ||
            down->ne[0] <= 0 || down->ne[0] > 256LL * UINT16_MAX || down->ne[2] <= 0 || down->ne[2] > INT32_MAX) {
        return false;
    }

    if (!ggml_cuda_match_moe_weighted_reduction(cgraph, i + 1, match) || match.experts != down || match.expert_scale) {
        return false;
    }

    // the reduction reads ids and scale after the product
    const int out = i + match.node_count;
    if (ggml_cuda_tensors_overlap(ids, match.dst) || ggml_cuda_tensors_overlap(scale, match.dst) ||
            !ggml_cuda_check_fusion_memory_ranges(cgraph, i + 1, match.node_count, &out, 1)) {
        return false;
    }

    return true;
}

static int ggml_cuda_try_fuse_moe_down_scale(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, int i) {
    ggml_cuda_moe_weighted_reduction_match match;
    if (!ggml_cuda_match_moe_scale(cuda_ctx, cgraph, i, match)) {
        return 0;
    }

    ggml_tensor * down = cgraph->nodes[i];
    ggml_cuda_mul_mat_id(*cuda_ctx, down);
    ggml_cuda_op_moe_weighted_reduction(*cuda_ctx, down, ggml_get_src_scale(down, 0), match.weights, match.dst, down->src[2]);
    return match.node_count;
}

// MUL_MAT_ID -> VIEW (gate) -> VIEW (up) -> GLU (GEGLU) on the halves of a merged MXFP4 gate/up product, then optionally the down MUL_MAT_ID
static int ggml_cuda_match_mxfp4_geglu(const ggml_cgraph * cgraph, int i) {
    const ggml_op ops[] = { GGML_OP_MUL_MAT_ID, GGML_OP_VIEW, GGML_OP_VIEW, GGML_OP_GLU };
    const int out = i + 3;
    if (!ggml_can_fuse_subgraph(cgraph, i, 4, ops, &out, 1)) {
        return 0;
    }

    const ggml_tensor * merged = cgraph->nodes[i];
    const ggml_tensor * gate   = cgraph->nodes[i + 1];
    const ggml_tensor * up     = cgraph->nodes[i + 2];
    ggml_tensor *       glu    = cgraph->nodes[out];
    const ggml_tensor * w      = merged->src[0];
    const ggml_tensor * x      = merged->src[1];

    // Gate and up occupy the first and second half of each row.
    const int64_t n_ff = merged->ne[0]/2;
    if (w->type != GGML_TYPE_MXFP4 || merged->type != GGML_TYPE_F32 || glu->type != GGML_TYPE_F32 || x->type != GGML_TYPE_F32 ||
            !ggml_is_contiguous(merged) || !ggml_is_contiguous(glu) || gate->ne[0] != n_ff || 2*n_ff != merged->ne[0] ||
            gate->view_src != merged || gate->view_offs != 0 || up->view_src != merged || up->view_offs != n_ff*merged->nb[0] ||
            !ggml_are_same_shape(gate, up) || !ggml_are_same_shape(gate, glu) || !ggml_are_same_stride(gate, merged) ||
            !ggml_are_same_stride(up, merged) || gate->ne[1] != merged->ne[1] || gate->ne[2] != merged->ne[2] || gate->ne[3] != merged->ne[3] ||
            glu->src[0] != gate || glu->src[1] != up || ggml_get_glu_op(glu) != GGML_GLU_OP_GEGLU || ggml_get_op_params_i32(glu, 1) != 0) {
        return 0;
    }

    const int next = out + 1;
    return next < cgraph->n_nodes && cgraph->nodes[next]->op == GGML_OP_MUL_MAT_ID &&
        cgraph->nodes[next]->src[1] == glu && cgraph->nodes[next]->src[2] == merged->src[2] && ggml_node_has_n_uses(cgraph, out, 1) ? 4 : 3;
}

static int ggml_cuda_try_fuse_mxfp4_geglu(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, int i) {
    const int n = ggml_cuda_match_mxfp4_geglu(cgraph, i);
    if (!n || !cuda_ctx->stream_context().concurrent_events.empty() || ggml_cuda_internal_async_open(*cuda_ctx)) {
        return 0;
    }

    const int out = i + 3;
    const ggml_tensor * merged = cgraph->nodes[i];
    ggml_tensor *       glu    = cgraph->nodes[out];
    const ggml_tensor * w      = merged->src[0];
    const ggml_tensor * x      = merged->src[1];
    const ggml_tensor * ids    = merged->src[2];
    const int           cc     = ggml_cuda_info().devices[cuda_ctx->device].cc;

    // the unfused merged product would take MMQ, and the kernel reads the weights, the ids and the packed x while it writes glu
    if (!w->buffer || !ids->buffer || ggml_get_src_scale(merged, 0) || ggml_get_src_scale(merged, 1) || ggml_get_op_params_i32(merged, 1) != GGML_HINT_NONE ||
            merged->ne[2] <= MMVQ_MAX_BATCH_SIZE || ggml_cuda_should_use_mmq_few(w, x, ids, merged, cc) ||
            ggml_backend_buffer_get_usage(w->buffer) == GGML_BACKEND_BUFFER_USAGE_COMPUTE ||
            ggml_cuda_tensors_overlap(w, glu) || ggml_cuda_tensors_overlap(ids, glu) ||
            !ggml_cuda_check_fusion_memory_ranges(cgraph, i, 4, &out, 1, x)) {
        return 0;
    }

    // the down product reads the GEGLU result as Q8_1, written by the same kernel
    const ggml_op ops_down[] = { GGML_OP_MUL_MAT_ID, GGML_OP_VIEW, GGML_OP_VIEW, GGML_OP_GLU, GGML_OP_MUL_MAT_ID };
    const int out_down = i + 4;
    if (n == 4 && ggml_can_fuse_subgraph(cgraph, i, 5, ops_down, &out_down, 1)) {
        ggml_tensor *       dst   = cgraph->nodes[out_down];
        const ggml_tensor * down  = dst->src[0];
        const ggml_tensor * scale = ggml_get_src_scale(dst, 0);
        if (down->buffer && dst->type == GGML_TYPE_F32 && !ggml_get_src_scale(dst, 1) &&
                ggml_get_op_params_i32(dst, 1) == GGML_HINT_NONE && !ggml_cuda_should_use_mmq_few(down, glu, ids, dst, cc) &&
                ggml_backend_buffer_get_usage(down->buffer) != GGML_BACKEND_BUFFER_USAGE_COMPUTE && !ggml_cuda_internal_async_reads(*cuda_ctx, dst) &&
                !ggml_cuda_tensors_overlap(w, dst) && !ggml_cuda_tensors_overlap(ids, dst) && !ggml_cuda_tensors_overlap(down, dst) &&
                !(scale && ggml_cuda_tensors_overlap(scale, dst)) && ggml_cuda_check_fusion_memory_ranges(cgraph, i, 5, &out_down, 1, x) &&
                ggml_cuda_mxfp4_geglu(*cuda_ctx, merged, dst)) {
            ggml_cuda_moe_weighted_reduction_match match;
            if (scale && ggml_cuda_match_moe_scale(cuda_ctx, cgraph, out_down, match)) {
                ggml_cuda_op_moe_weighted_reduction(*cuda_ctx, dst, scale, match.weights, match.dst, ids);
                return out_down - i + match.node_count;
            }
            if (scale) {
                ggml_cuda_op_mul_mat_scale(*cuda_ctx, dst);
            }
            return out_down - i;
        }
    }

    return ggml_cuda_mxfp4_geglu(*cuda_ctx, merged, glu) ? out - i : 0;
}

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
static int ggml_cuda_find_hc_consumer(ggml_backend_cuda_context & ctx, const ggml_cgraph * graph, int producer, bool expert);

static int ggml_cuda_try_fuse_q80_experts(ggml_backend_cuda_context & ctx, const ggml_cgraph * graph, int i, ggml_cuda_fusion_carry & carry) {
    using namespace ggml_cuda_q80;
    if (graph->n_nodes - i < 4 || graph->nodes[i + 2]->op != GGML_OP_GLU ||
            ggml_get_glu_op(graph->nodes[i + 2]) != GGML_GLU_OP_SWIGLU || !ggml_node_has_n_uses(graph, i + 2, 1) ||
            !ctx.stream_context().concurrent_events.empty() || ggml_cuda_internal_async_open(ctx)) {
        return 0;
    }
    const auto & dev = ggml_cuda_info().devices[ctx.device];
    if (!ampere_mma_available(dev.cc) || !cp_async_available(dev.cc)) {
        return 0;
    }
    const bool shared = graph->nodes[i + 3]->op == GGML_OP_MUL_MAT;
    const int j = i + (shared ? 6 : 3);
    if (j >= graph->n_nodes || graph->nodes[j]->op != GGML_OP_MUL_MAT_ID ||
            (shared && !ggml_cuda_match_shared_expert(graph, i, i + 3))) {
        return 0;
    }
    const ggml_tensor * glu   = graph->nodes[i + 2];
    const ggml_tensor * gate  = glu->src[0];
    const ggml_tensor * up    = glu->src[1];
    const ggml_tensor * dense = shared ? graph->nodes[i + 5] : nullptr;
    const ggml_tensor * down  = graph->nodes[j];
    if (!shared && (!ggml_can_fuse_subgraph(graph, i, { GGML_OP_MUL_MAT_ID, GGML_OP_MUL_MAT_ID, GGML_OP_GLU, GGML_OP_MUL_MAT_ID }, { j }) ||
            !((gate == graph->nodes[i] && up == graph->nodes[i + 1]) || (gate == graph->nodes[i + 1] && up == graph->nodes[i])))) {
        return 0;
    }
    if (!ggml_cuda_mul_mat_q_fusion_matches(up, gate, glu, ctx.device) ||
            (dense && !ggml_cuda_mul_mat_q_fusion_matches(dense->src[1], dense->src[0], dense, ctx.device)) ||
            !(down->flags & GGML_TENSOR_FLAG_COMPUTE) || down->src[1] != glu || down->src[2] != up->src[2]) {
        return 0;
    }

    const ggml_tensor * input = up->src[1];
    const ggml_tensor * ids   = up->src[2];
    const ggml_tensor * wu    = up->src[0];
    const ggml_tensor * wd    = down->src[0];
    const int64_t slots   = glu->ne[1];
    const int64_t tokens  = glu->ne[2];
    const int64_t experts = wu->ne[2];
    const int64_t k       = wu->ne[0];
    const int64_t width   = glu->ne[0];
    if (slots <= 0 || slots >= (1 << 10) || tokens <= 0 || tokens >= (1 << 22) || experts <= 0 || experts > UINT16_MAX) {
        return 0;
    }
    const int64_t rows = slots*tokens;
    if (width <= 0 || width % QK8_1_MMQ != 0 || width > INT_MAX/rows || down->ne[0] <= 0 || down->ne[0] > INT_MAX/rows ||
            k <= 0 || k % QK8_0 != 0 || k > UINT16_MAX*(4*CUDA_QUANTIZE_BLOCK_SIZE_MMQ) || k > INT_MAX/rows) {
        return 0;
    }
    if (!ids || ids->type != GGML_TYPE_I32 || !ggml_is_matrix(ids) || ids->ne[0] != slots || ids->ne[1] != tokens ||
            ids->nb[0] != sizeof(int32_t) || ids->nb[1] % sizeof(int32_t) != 0 || !ggml_cuda_is_aligned(ids, alignof(int32_t)) ||
            ids->nb[1]/sizeof(int32_t) < size_t(slots) || ids->nb[1]/sizeof(int32_t) > size_t(INT_MAX/tokens)) {
        return 0;
    }
    if (input->type != GGML_TYPE_F32 || !ggml_is_contiguous(input) || !ggml_cuda_is_aligned(input, alignof(float4)) ||
            input->ne[0] != k || input->ne[1] != 1 || input->ne[2] != tokens || input->ne[3] != 1 ||
            wu->ne[1] != width || wu->ne[3] != 1 || wd->ne[0] != width || wd->ne[1] != down->ne[0] ||
            wd->ne[2] != experts || wd->ne[3] != 1 || glu->ne[3] != 1 || !ggml_are_same_shape(glu, up) ||
            !ggml_are_same_shape(glu, gate) || glu->type != GGML_TYPE_F32 || !ggml_is_contiguous(glu) ||
            !ggml_cuda_is_aligned(glu, alignof(float4)) || down->ne[1] != slots || down->ne[2] != tokens || down->ne[3] != 1 ||
            !ggml_is_contiguous(down) || !ggml_cuda_is_aligned(down, alignof(float))) {
        return 0;
    }
    if (dense && (dense->type != GGML_TYPE_F32 || !ggml_is_matrix(dense) || !ggml_cuda_is_aligned(dense, alignof(float)) ||
            dense->ne[0] != width || dense->ne[1] != tokens)) {
        return 0;
    }

    // keep the MMVQ and few-row MMQ choices of ggml_cuda_mul_mat_id and ggml_cuda_mul_mat for few tokens
    if (tokens <= get_mmvq_mmid_max_batch(GGML_TYPE_Q8_0, dev.cc) || !ggml_cuda_should_use_mmq(GGML_TYPE_Q8_0, dev.cc, tokens, experts) ||
            ggml_cuda_should_use_mmq_few(wu, input, ids, up, dev.cc) || ggml_cuda_should_use_mmq_few(wd, glu, ids, down, dev.cc) ||
            (dense && (ggml_cuda_should_use_mmvq(GGML_TYPE_Q8_0, dev.cc, tokens) || !ggml_cuda_should_use_mmq(GGML_TYPE_Q8_0, dev.cc, tokens, 0) ||
                       ggml_cuda_should_use_mmq_few(dense->src[1]->src[0], dense->src[1]->src[1], nullptr, dense->src[1], dev.cc)))) {
        return 0;
    }

    const int64_t avg = (rows + experts - 1)/experts;
    const int cols = avg <= 32 ? 32 : avg <= 64 ? 64 : 128;
    const size_t bytes = cols == 32 ? config<32, false>::smem : cols == 64 ? config<64, true>::smem : config<128, false>::smem;
    if ((rows + cols - 1)/cols + experts > UINT16_MAX || dev.smpbo < bytes ||
            (dense && dev.smpbo < config<128, true>::smem)) {
        return 0;
    }
    const ggml_tensor * products[] = { gate, up, down, dense ? dense->src[0] : nullptr, dense ? dense->src[1] : nullptr };
    for (const ggml_tensor * mm : products) {
        if (!mm) {
            continue;
        }
        const ggml_tensor * w = mm->src[0];
        const ggml_prec prec = ggml_prec_get_src(mm, 1);
        if (w->type != GGML_TYPE_Q8_0 || mm->type != GGML_TYPE_F32 ||
                w->ne[2] > INT64_MAX / int64_t(sizeof(block_q8_0)) / (w->ne[0]/QK8_0) / w->ne[1] ||
                !ggml_is_contiguous(w) || uintptr_t(w->data) % alignof(uint4) || ggml_get_op_params_i32(mm, 1) != GGML_HINT_NONE ||
                ggml_get_src_scale(mm, 0) || ggml_get_src_scale(mm, 1) || !ggml_cuda_mmq_prec_src1_supported(prec) ||
                ggml_cuda_mmq_get_prec_src1(w->type, prec, dev.cc) != GGML_PREC_Q8 || ggml_cuda_tensors_overlap(down, w) ||
                ggml_cuda_tensors_overlap(glu, w) || (dense && ggml_cuda_tensors_overlap(dense, w))) {
            return 0;
        }
    }
    // the input is packed before the first write, so the outputs may reuse its memory
    const int outputs[] = { j, i + 5 };
    if (!ggml_cuda_check_fusion_memory_ranges(graph, i, j - i + 1, outputs, shared ? 2 : 1, input) ||
            ggml_cuda_tensors_overlap(glu, down) || ggml_cuda_tensors_overlap(down, ids) ||
            (dense && (ggml_cuda_tensors_overlap(dense, down) || ggml_cuda_tensors_overlap(glu, dense)))) {
        return 0;
    }

    // Bit exact with the unfused nodes only if their MMQ adds the K blocks of each output in order. Fused gate/up MMQ does, stream-k does not if it splits a tile.
    const auto in_order = [&](const ggml_tensor * mm, int64_t n_experts) {
        const ggml_tensor * w = mm->src[0];
        return !ggml_cuda_mmq_splits_k(w->type, ggml_prec_get_src(mm, 1), w->ne[0], w->ne[1], tokens, n_experts, slots, ctx.device);
    };
    const auto fused_mmq = [&](int first, ggml_op op) {
        const ggml_tensor * g = graph->nodes[first + 2];
        return ggml_cuda_can_fuse(graph, first, { op, op, GGML_OP_GLU }, {}) && ggml_cuda_should_fuse_mul_mat_q(g->src[1], g->src[0], g);
    };
    if (!(fused_mmq(i, GGML_OP_MUL_MAT_ID) || (in_order(gate, experts) && in_order(up, experts))) || !in_order(down, experts)) {
        return 0;
    }
    if (dense && !fused_mmq(i + 3, GGML_OP_MUL_MAT) && !(in_order(dense->src[0], 0) && in_order(dense->src[1], 0))) {
        // The unfused shared nodes run before run() packs input, so they cannot alias input.
        if (ggml_cuda_tensors_overlap(dense, input) || ggml_cuda_tensors_overlap(graph->nodes[i + 3], input) ||
                ggml_cuda_tensors_overlap(graph->nodes[i + 4], input)) {
            return 0;
        }
        // the unfused shared nodes, as ggml_cuda_compute_forward runs them; down may reuse the memory of their products
        for (int n = i + 3; n < i + 5; ++n) {
            ggml_cuda_mul_mat_q(ctx, graph->nodes[n]->src[0], graph->nodes[n]->src[1], nullptr, graph->nodes[n], nullptr);
        }
        ggml_cuda_op_swiglu(ctx, graph->nodes[i + 5]);
        dense = nullptr;
    }

    const bool compact = carry.expert_node < 0 && tokens >= 128 &&
            (carry.expert_node = ggml_cuda_find_hc_consumer(ctx, graph, j, true)) >= 0;
    switch (cols) {
        case 32:  run<32>(ctx, glu, dense, down, compact);  break;
        case 64:  run<64>(ctx, glu, dense, down, compact);  break;
        case 128: run<128>(ctx, glu, dense, down, compact); break;
    }
    return j - i;
}

// Match the HC mix of qwen4exp at i, after a SIGMOID -> SCALE -> DSV4_HC_POST that produces the streams if post.
// The same match runs before allocation and at dispatch; it does not depend on the number of tokens.
static bool ggml_cuda_match_hc_mix(const ggml_cgraph * graph, int i, bool post, int device) {
    const int r = i + (post ? 3 : 0);
    if (graph->n_nodes - r < 11 || graph->nodes[r + 10]->op != GGML_OP_DSV4_HC_PRE) {
        return false;
    }
    const auto & dev = ggml_cuda_info().devices[device];
    if (!ampere_mma_available(dev.cc) || !cp_async_available(dev.cc) || dev.smpb < 32768) {
        return false;
    }
    if (post && (!ggml_can_fuse_subgraph(graph, i, { GGML_OP_UNARY, GGML_OP_SCALE, GGML_OP_DSV4_HC_POST }, { i + 2 }) ||
            !ggml_check_edges(graph, i, {{1, 0, 0}, {2, 2, 1}, {3, 0, 2}}) || graph->nodes[i + 2]->src[3] ||
            ggml_get_unary_op(graph->nodes[i]) != GGML_UNARY_OP_SIGMOID || ggml_get_op_params_f32(graph->nodes[i + 1], 1) != 0.0f)) {
        return false;
    }
    return ggml_can_fuse_subgraph(graph, r, {
                GGML_OP_RMS_NORM, GGML_OP_MUL, GGML_OP_RESHAPE, GGML_OP_RESHAPE,
                GGML_OP_MUL_MAT, GGML_OP_SCALE, GGML_OP_VIEW, GGML_OP_UNARY,
                GGML_OP_MUL_MAT, GGML_OP_RESHAPE, GGML_OP_DSV4_HC_PRE }, { r + 5, r + 10 }) &&
           ggml_check_edges(graph, r, {{1, 0, 0}, {2, 0, 1}, {3, 0, 2}, {4, 1, 2}, {5, 0, 4}, {6, 0, 5},
                  {7, 0, 6}, {8, 1, 7}, {9, 0, 8}, {10, 0, 3}, {10, 1, 9}}) &&
           ggml_get_unary_op(graph->nodes[r + 7]) == GGML_UNARY_OP_SILU;
}

// Match the SIGMOID -> MUL -> ADD that adds the gated shared expert to an F32 weighted expert reduction that ends at
// next - 1 and feeds an HC post with a mix. n_mm: the shared expert and gate products that precede the SIGMOID
// before allocation. Returns the index of the post, or -1.
static int ggml_cuda_match_moe_hc(const ggml_cgraph * graph, int next, int n_mm,
        const ggml_cuda_moe_weighted_reduction_match & moe, int device) {
    const int i = next + n_mm;
    if (graph->n_nodes - i < 17 || moe.expert_scale || moe.dst->type != GGML_TYPE_F32 ||
            !ggml_node_has_n_uses(graph, next - 1, 1) || !ggml_node_has_n_uses(graph, i + 2, 1) ||
            !ggml_can_fuse_subgraph(graph, i, { GGML_OP_UNARY, GGML_OP_MUL, GGML_OP_ADD }, { i + 2 })) {
        return -1;
    }
    const int post = i + 3 + (graph->nodes[i + 3]->op == GGML_OP_VIEW);
    const ggml_tensor * sig = graph->nodes[i];
    const ggml_tensor * mul = graph->nodes[i + 1];
    const ggml_tensor * add = graph->nodes[i + 2];
    if (!ggml_cuda_match_hc_mix(graph, post, true, device) || graph->nodes[post + 2]->src[0] != add ||
            (post != i + 3 && graph->nodes[i + 3] != graph->nodes[post]->src[0]) ||
            ggml_get_unary_op(sig) != GGML_UNARY_OP_SIGMOID || !sig->src[0] || !mul->src[0] || mul->src[1] != sig ||
            mul->src[0] == sig || add->src[0] != moe.dst || add->src[1] != mul ||
            sig->type != GGML_TYPE_F32 || mul->type != GGML_TYPE_F32 || !ggml_are_same_shape(moe.dst, add) ||
            !ggml_are_same_shape(mul, add) || !ggml_are_same_shape(mul->src[0], add) ||
            !ggml_is_matrix(sig) || sig->ne[0] != 1 || sig->ne[1] != add->ne[1] || !ggml_are_same_shape(sig->src[0], sig)) {
        return -1;
    }
    if (n_mm && (mul->src[0] != graph->nodes[next] || sig->src[0] != graph->nodes[next + 1] ||
            graph->nodes[next]->op != GGML_OP_MUL_MAT || graph->nodes[next + 1]->op != GGML_OP_MUL_MAT)) {
        return -1;
    }
    return post;
}

static int ggml_cuda_find_moe_combine(ggml_backend_cuda_context & ctx, const ggml_cgraph * graph, int producer) {
    const ggml_tensor * down = graph->nodes[producer];
    if (!ggml_node_has_n_uses(graph, producer, 1) || (down->flags & GGML_TENSOR_FLAG_INPUT)) {
        return -1;
    }
    for (int j = producer + 1; j < graph->n_nodes && j - producer <= 16; ++j) {
        ggml_cuda_moe_weighted_reduction_match match;
        if ((graph->nodes[j]->flags & GGML_TENSOR_FLAG_COMPUTE) &&
                ggml_cuda_match_moe_weighted_reduction(graph, j, match) && match.experts == down) {
            if (ggml_cuda_match_moe_hc(graph, j + match.node_count, 0, match, ctx.device) >= 0) {
                return -1;
            }
            ggml_tensor * add = ggml_cuda_match_moe_combine(graph, j + match.node_count, match, 0);
            return add && ggml_cuda_moe_combine_supported(ctx, match, add) ? j : -1;
        }
    }
    return -1;
}

// moe: the weighted expert reduction before the SIGMOID -> MUL -> ADD that ggml_cuda_match_moe_hc matched for the post at i
static int ggml_cuda_try_fuse_hc_mix(ggml_backend_cuda_context & ctx, const ggml_cgraph * graph, int i,
        ggml_cuda_fusion_carry * carry, const ggml_cuda_moe_weighted_reduction_match * moe = nullptr) {
    const bool post = graph->nodes[i]->op == GGML_OP_UNARY;
    // An intervening cache operation can open an async stream after the producer checked this reader.
    if (carry && (carry->expert_node == i || carry->hc_residual_node == i) && ggml_cuda_internal_async_open(ctx)) {
        ggml_cuda_internal_async_join(ctx, nullptr);
    }
    if (!ggml_cuda_match_hc_mix(graph, i, post, ctx.device) ||
            !ctx.stream_context().concurrent_events.empty() || ggml_cuda_internal_async_open(ctx)) {
        return 0;
    }

    const int r = i + (post ? 3 : 0);
    ggml_tensor * const * nodes = graph->nodes + r;
    const ggml_tensor * rms     = nodes[0];
    const ggml_tensor * streams = rms->src[0];
    const ggml_tensor * gamma   = nodes[1]->src[1];
    const ggml_tensor * flat    = nodes[2];
    const ggml_tensor * down    = nodes[4]->src[0];
    ggml_tensor *       scaled  = nodes[5];
    const ggml_tensor * lo      = nodes[6];
    const ggml_tensor * up      = nodes[8]->src[0];
    ggml_tensor *       mixed   = nodes[10];
    const int64_t width  = streams->ne[0];
    const int64_t rank   = up->ne[0];
    const int64_t tokens = streams->ne[2];
    const int cc = ggml_cuda_info().devices[ctx.device].cc;
    // One thread per float4 of a stream, 32-column fold tiles, 32-value K steps and the grid y limit.
    if (width < 32 || width > 4096 || width % 32 || rank < 32 || rank > 4096 || rank % 32 ||
            tokens < 128 || tokens > UINT16_MAX || streams->ne[1] != 4 || streams->ne[3] != 1 ||
            !ggml_is_matrix(gamma) || gamma->ne[0] != width || gamma->ne[1] != 4 ||
            !ggml_is_matrix(flat) || flat->ne[0] != 4 * width || flat->ne[1] != tokens ||
            !ggml_are_same_shape(streams, nodes[3]) || !ggml_are_same_shape(streams, nodes[9]) ||
            !ggml_is_matrix(mixed) || mixed->ne[0] != width || mixed->ne[1] != tokens || ggml_get_op_params_i32(mixed, 1) != 1 ||
            ggml_get_op_params_f32(scaled, 1) != 0.0f ||
            down->ne[0] != 4 * width || down->ne[1] != rank + 4 || up->ne[1] != 4 * width ||
            !ggml_is_matrix(scaled) || scaled->ne[0] != rank + 4 || scaled->ne[1] != tokens ||
            lo->view_src != scaled || lo->view_offs || !ggml_is_matrix(lo) || lo->ne[0] != rank ||
            lo->ne[1] != tokens || lo->nb[0] != sizeof(float) || lo->nb[1] != scaled->nb[1] ||
            ggml_cuda_convert_scratch(nodes[1]) || down->type != up->type) {
        return 0;
    }
    // Take only the paths of ggml_cuda_mul_mat: MMQ for Q8_0, cuBLAS BF16 with F32 output for BF16.
    if (down->type == GGML_TYPE_Q8_0) {
        if (!ggml_cuda_should_use_mmq(down->type, cc, tokens, 0)) {
            return 0;
        }
    } else if (down->type != GGML_TYPE_BF16 || getenv("GGML_CUDA_CUBLAS_COMPUTE_TYPE")) {
        return 0;
    }
    for (const ggml_tensor * mm : { nodes[4], nodes[8] }) {
        const ggml_tensor * w = mm->src[0];
        if (w->op != GGML_OP_NONE || w->view_src || !ggml_is_contiguous(mm) ||
                mm->src[1]->type != GGML_TYPE_F32 || !ggml_is_contiguous(mm->src[1]) ||
                !w->buffer || !w->data || !ggml_is_matrix(w) || !ggml_is_contiguous(w) || !ggml_cuda_is_aligned(w, 16) ||
                mm->type != GGML_TYPE_F32 || ggml_get_src_scale(mm, 0) || ggml_get_src_scale(mm, 1) ||
                ggml_prec_get_acc(mm) != GGML_PREC_UNDEFINED || ggml_prec_get_src(mm, 1) != GGML_PREC_UNDEFINED ||
                ggml_get_op_params_i32(mm, 1) != GGML_HINT_NONE) {
            return 0;
        }
    }

    const ggml_tensor * gains = post ? graph->nodes[i]->src[0] : nullptr;
    const ggml_tensor * res   = post ? streams->src[1] : streams;
    const ggml_tensor * out   = post ? streams->src[0] : nullptr;
    ggml_cuda_dsv4_hc_moe joined = {};
    if (moe) {
        joined = { moe->experts, moe->weights, out->src[1]->src[0], out->src[1]->src[1]->src[0] };
        if (!ggml_is_3d(joined.experts) || joined.experts->ne[2] != tokens ||
                joined.experts->ne[1] < 2 || joined.experts->ne[1] > MOE_WEIGHTED_REDUCTION_MAX_EXPERTS) {
            return 0;
        }
        for (const ggml_tensor * t : { joined.experts, joined.weights, joined.shared, joined.gate }) {
            const size_t alignment = t == joined.experts || t == joined.shared ? 16 : sizeof(float);
            if (!t->buffer || !t->data || t->type != GGML_TYPE_F32 || !ggml_is_contiguous(t) || !ggml_cuda_is_aligned(t, alignment)) {
                return 0;
            }
        }
    }
    if (post && (!ggml_are_same_shape(res, streams) || !ggml_are_same_shape(out, mixed) ||
            !gains->buffer || !gains->data || gains->type != GGML_TYPE_F32 || gains->nb[0] != sizeof(float) ||
            gains->nb[1] % sizeof(float) != 0 || !ggml_is_matrix(gains) || gains->ne[0] != 4 || gains->ne[1] != tokens || !ggml_cuda_is_aligned(gains, sizeof(float)))) {
        return 0;
    }
    // the joined block output is not computed
    const ggml_tensor * block = moe ? nullptr : out;
    const ggml_tensor * tensors[] = { streams, res, block, gamma, mixed, scaled };
    for (const ggml_tensor * t : tensors) {
        if (t && (!t->buffer || !t->data || t->type != GGML_TYPE_F32 || !ggml_is_contiguous(t) || !ggml_cuda_is_aligned(t, 16))) {
            return 0;
        }
    }
    // The kernels write the streams of a post, scaled and mixed, and read the inputs until the last token wave.
    if (ggml_cuda_tensors_overlap(scaled, mixed) || ggml_cuda_tensors_overlap(streams, scaled) ||
            ggml_cuda_tensors_overlap(streams, mixed)) {
        return 0;
    }
    const ggml_tensor * inputs[] = { down, up, gamma, gains, res, block, joined.experts, joined.weights, joined.shared, joined.gate };
    for (const ggml_tensor * src : inputs) {
        if (src && ((post && ggml_cuda_tensors_overlap(streams, src)) ||
                ggml_cuda_tensors_overlap(mixed, src) || ggml_cuda_tensors_overlap(scaled, src))) {
            return 0;
        }
    }
    if (!carry) {
        return r + 10 - i;
    }
    const bool expert = moe && carry->expert_node == i;
    const bool input = post && carry->hc_residual_node == i;
    if (expert) {
        carry->expert_node = -1;
    }
    if (input) {
        carry->hc_residual_node = -1;
    }
    const bool output = post && carry->hc_residual_node < 0 &&
            (carry->hc_residual_node = ggml_cuda_find_hc_consumer(ctx, graph, i + 2, false)) >= 0;
    const float gain_scale = post ? ggml_get_op_params_f32(graph->nodes[i + 1], 0) : 0.0f;
    ggml_cuda_op_dsv4_hc_mix(ctx, rms, gamma, nodes[4], scaled, nodes[8], mixed, gains, gain_scale, moe ? &joined : nullptr, expert, input, output);
    return r + 10 - i;
}

static int ggml_cuda_find_hc_consumer(ggml_backend_cuda_context & ctx, const ggml_cgraph * graph, int producer, bool expert) {
    const ggml_tensor * src = graph->nodes[producer];
    if (!ggml_node_has_n_uses(graph, producer, expert ? 1 : 2) || src->type != GGML_TYPE_F32 ||
            (src->flags & GGML_TENSOR_FLAG_INPUT) || src->ne[0] % 4 != 0) {
        return -1;
    }
    // Require the exact joined reader or a direct post. The other residual user is this mix's RMS.
    for (int j = producer + (expert ? 1 : 12); j < graph->n_nodes && j - producer <= 512; ++j) {
        const ggml_tensor * node = graph->nodes[j];
        if (!(node->flags & GGML_TENSOR_FLAG_COMPUTE)) {
            continue;
        }
        if (node->op == GGML_OP_MUL) {
            ggml_cuda_moe_weighted_reduction_match match;
            if (!ggml_cuda_match_moe_weighted_reduction(graph, j, match) || (expert && match.experts != src)) {
                continue;
            }
            const int post = ggml_cuda_match_moe_hc(graph, j + match.node_count, 0, match, ctx.device);
            if (post >= 0 && (expert || graph->nodes[post + 2]->src[1] == src) &&
                    ggml_cuda_try_fuse_hc_mix(ctx, graph, post, nullptr, &match) &&
                    (expert || ggml_cuda_try_fuse_hc_mix(ctx, graph, post, nullptr))) {
                return post;
            }
        }
        // A preceding SCALE can consume the post in the four-node gate fusion.
        if (!expert && node->op == GGML_OP_UNARY && graph->nodes[j - 1]->op != GGML_OP_SCALE && j + 2 < graph->n_nodes &&
                graph->nodes[j + 2]->op == GGML_OP_DSV4_HC_POST && graph->nodes[j + 2]->src[1] == src &&
                ggml_cuda_try_fuse_hc_mix(ctx, graph, j, nullptr)) {
            return j;
        }
    }
    return -1;
}

// HC post -> flat RMS -> projection -> post gate, Sinkhorn and pre gate -> HC pre -> weighted RMS.
static bool ggml_cuda_match_hc_corridor(const ggml_cgraph * graph, int i, int device) {
    const auto n = graph->nodes + i;
    if (n[0]->op != GGML_OP_DSV4_HC_POST || !n[0]->src[3] || n[0]->ne[1] != 4 ||
            n[0]->ne[0] % 16 != 0 || ggml_is_empty(n[0]) || !fast_fp16_hardware_available(ggml_cuda_info().devices[device].cc)) {
        return false;
    }
    // The scale and base views remain valid even when their consumers are elided.
    if (!ggml_can_fuse_subgraph(graph, i, {
            GGML_OP_DSV4_HC_POST, GGML_OP_RESHAPE, GGML_OP_RMS_NORM, GGML_OP_MUL_MAT,
            GGML_OP_VIEW, GGML_OP_VIEW, GGML_OP_MUL, GGML_OP_VIEW, GGML_OP_ADD, GGML_OP_UNARY, GGML_OP_SCALE,
            GGML_OP_DSV4_HC_COMB,
            GGML_OP_VIEW, GGML_OP_VIEW, GGML_OP_MUL, GGML_OP_VIEW, GGML_OP_ADD, GGML_OP_UNARY, GGML_OP_SCALE,
            GGML_OP_DSV4_HC_PRE, GGML_OP_RMS_NORM, GGML_OP_MUL },
            { i, i + 5, i + 7, i + 10, i + 11, i + 13, i + 15, i + 21 }) ||
        !ggml_check_edges(graph, i, {
            { 1, 0, 0 }, { 2, 0, 1 }, { 3, 1, 2 }, { 11, 0, 3 },
            { 19, 0, 0 }, { 19, 1, 18 }, { 20, 0, 19 }, { 21, 0, 20 } })) {
        return false;
    }

    const ggml_tensor * fn = n[3]->src[0];
    const ggml_tensor * scale = n[11]->src[1];
    const ggml_tensor * base = n[11]->src[2];
    const ggml_tensor * gamma = n[21]->src[1];
    const int64_t width = n[0]->ne[0];
    for (const ggml_tensor * weight : { fn, scale, base, gamma }) {
        if (weight->op != GGML_OP_NONE || weight->view_src || !ggml_is_contiguous(weight)) {
            return false;
        }
    }
    // In-place normalization or gating can change a stream or projection still needed by another branch.
    for (int j : { 2, 6, 8, 9, 10, 14, 16, 17, 18, 20, 21 }) {
        if (n[j]->view_src) {
            return false;
        }
    }
    if (fn->type != GGML_TYPE_F16 || !ggml_is_matrix(fn) || fn->ne[0] != 4*width || fn->ne[1] != 24 ||
            !ggml_is_vector(gamma) || gamma->ne[0] != width ||
            !ggml_is_vector(scale) || !ggml_is_vector(base) || n[1]->ne[0] != 4*width ||
            n[1]->ne[1] != n[0]->ne[2] || ggml_get_src_scale(n[3], 0) || ggml_get_src_scale(n[3], 1) ||
            ggml_prec_get_acc(n[3]) != GGML_PREC_UNDEFINED || ggml_prec_get_src(n[3], 1) != GGML_PREC_UNDEFINED ||
            ggml_get_op_params_i32(n[3], 1) != GGML_HINT_NONE ||
            ggml_get_op_params_i32(n[19], 1) != 0 || ggml_get_op_params_f32(n[19], 0) != 1.0f) {
        return false;
    }
    for (const ggml_tensor * t : { n[0]->src[0], n[0]->src[1], n[0]->src[2], n[0]->src[3], n[0], n[3], n[10], n[11],
                                   n[11]->src[1], n[11]->src[2], n[21]->src[1], n[21] }) {
        if (t->type != GGML_TYPE_F32 || !ggml_is_contiguous(t)) {
            return false;
        }
    }
    for (int j : { 4, 12 }) {
        const bool post = j == 4;
        const size_t offset = post ? sizeof(float) : 0;
        const auto g = n + j;
        if (g[0]->type != GGML_TYPE_F32 || g[1]->type != GGML_TYPE_F32 || g[3]->type != GGML_TYPE_F32 ||
                g[0]->src[0] != n[3] || g[0]->view_offs != 4*offset || g[0]->nb[0] != sizeof(float) ||
                g[0]->nb[1] != n[3]->nb[1] || g[0]->ne[0] != 4 || !ggml_is_matrix(g[0]) || g[0]->ne[1] != n[0]->ne[2] ||
                g[1]->src[0] != scale || g[1]->view_offs != offset || !ggml_is_scalar(g[1]) ||
                g[3]->src[0] != base || g[3]->view_offs != 4*offset || !ggml_is_vector(g[3]) || g[3]->ne[0] != 4 ||
                g[2]->src[0] != g[0] || g[2]->src[1] != g[1] || g[4]->src[0] != g[2] || g[4]->src[1] != g[3] ||
                g[5]->src[0] != g[4] || ggml_get_unary_op(g[5]) != GGML_UNARY_OP_SIGMOID || g[6]->src[0] != g[5] ||
                ggml_get_op_params_f32(g[6], 0) != (post ? 2.0f : 1.0f) ||
                ggml_get_op_params_f32(g[6], 1) != (post ? 0.0f : ggml_get_op_params_f32(n[11], 0))) {
            return false;
        }
    }
    return true;
}

static bool ggml_cuda_try_fuse_hc_corridor(ggml_backend_cuda_context & ctx, const ggml_cgraph * graph, int i) {
    if (!ggml_cuda_match_hc_corridor(graph, i, ctx.device) || !ctx.stream_context().concurrent_events.empty() ||
            ggml_cuda_internal_async_open(ctx)) {
        return false;
    }
    const auto n = graph->nodes + i;
    const ggml_tensor * outputs[] = { n[0], n[10], n[11], n[21] };
    for (const ggml_tensor * dst : outputs) {
        if (!dst->buffer || !dst->data || !ggml_cuda_is_aligned(dst, 16)) {
            return false;
        }
        for (const ggml_tensor * src : { n[0]->src[0], n[0]->src[1], n[0]->src[2], n[0]->src[3],
                                        n[3]->src[0], n[11]->src[1], n[11]->src[2], n[21]->src[1] }) {
            if (!src->buffer || !src->data || !ggml_cuda_is_aligned(src, src == n[11]->src[1] ? sizeof(float) : 16) ||
                    ggml_cuda_tensors_overlap(dst, src)) {
                return false;
            }
        }
        for (const ggml_tensor * other : outputs) {
            if (other == dst) {
                break;
            }
            if (ggml_cuda_tensors_overlap(dst, other)) {
                return false;
            }
        }
    }
    ggml_cuda_op_dsv4_hc_corridor(ctx, n[0], n[10], n[11], n[21]);
    return true;
}

static bool ggml_cuda_match_hc_post_norm(const ggml_cgraph * graph, int i) {
    if (graph->n_nodes - i < 5 || graph->nodes[i]->op != GGML_OP_UNARY ||
            !ggml_can_fuse_subgraph(graph, i, { GGML_OP_UNARY, GGML_OP_SCALE, GGML_OP_DSV4_HC_POST,
                GGML_OP_RMS_NORM, GGML_OP_MUL }, { i + 2, i + 4 }) ||
            !ggml_check_edges(graph, i, {{1, 0, 0}, {2, 2, 1}, {3, 0, 2}, {4, 0, 3}}) ||
            ggml_get_unary_op(graph->nodes[i]) != GGML_UNARY_OP_SIGMOID ||
            ggml_get_op_params_f32(graph->nodes[i + 1], 1) != 0.0f) {
        return false;
    }
    ggml_tensor * const * n = graph->nodes + i;
    const ggml_tensor * post = n[2];
    const ggml_tensor * dst = n[4];
    const ggml_tensor * x = post->src[0];
    const ggml_tensor * res = post->src[1];
    const ggml_tensor * logits = n[0]->src[0];
    const ggml_tensor * gamma = dst->src[1];
    const int64_t width = post->ne[0];
    const int64_t rows = post->ne[2];
    if (post->src[3] || post->ne[1] != 4 || post->ne[3] != 1 || width < 128 || width > 4096 || width % 128 ||
            rows < 128 || rows > UINT16_MAX || !ggml_is_matrix(x) || x->ne[0] != width || x->ne[1] != rows ||
            !ggml_is_matrix(gamma) || gamma->ne[0] != width || gamma->ne[1] != 4 ||
            !ggml_is_matrix(logits) || logits->ne[0] != 4 || logits->ne[1] != rows ||
            !ggml_are_same_shape(res, post) || !ggml_are_same_shape(dst, post) ||
            n[0]->type != GGML_TYPE_F32 || n[1]->type != GGML_TYPE_F32 || n[3]->type != GGML_TYPE_F32 ||
            !ggml_are_same_shape(logits, n[1]) || !ggml_are_same_shape(n[3], post)) {
        return false;
    }
    return true;
}

static bool ggml_cuda_hc_post_norm_supported(ggml_backend_cuda_context & ctx, const ggml_cgraph * graph, int i) {
    if (!ggml_cuda_match_hc_post_norm(graph, i) || !ctx.stream_context().concurrent_events.empty() ||
            ggml_cuda_internal_async_open(ctx) || ggml_cuda_convert_scratch(graph->nodes[i + 4])) {
        return false;
    }
    const ggml_tensor * post = graph->nodes[i + 2];
    const ggml_tensor * dst = graph->nodes[i + 4];
    const ggml_tensor * x = post->src[0];
    const ggml_tensor * res = post->src[1];
    const ggml_tensor * logits = graph->nodes[i]->src[0];
    const ggml_tensor * gamma = dst->src[1];
    for (const ggml_tensor * t : { x, res, logits, gamma, post, dst }) {
        if (!t->buffer || !t->data || t->type != GGML_TYPE_F32 || !ggml_is_contiguous(t) || !ggml_cuda_is_aligned(t, 16)) {
            return false;
        }
    }
    if (ggml_cuda_tensors_overlap(dst, post)) {
        return false;
    }
    for (const ggml_tensor * t : { x, res, logits, gamma }) {
        if (ggml_cuda_tensors_overlap(dst, t) || ggml_cuda_tensors_overlap(post, t)) {
            return false;
        }
    }
    return true;
}

static int ggml_cuda_find_post_reader(ggml_backend_cuda_context & ctx, const ggml_cgraph * graph, int producer) {
    const ggml_tensor * post = graph->nodes[producer];
    if (!ggml_node_has_n_uses(graph, producer, 2) || (post->flags & GGML_TENSOR_FLAG_INPUT) ||
            !ampere_mma_available(ggml_cuda_info().devices[ctx.device].cc)) {
        return -1;
    }
    // RMS consumes one use inside the kernel. The other must read the packed streams directly.
    for (int j = producer + 3; j < graph->n_nodes && j - producer <= 512; ++j) {
        const ggml_tensor * node = graph->nodes[j];
        if (!(node->flags & GGML_TENSOR_FLAG_COMPUTE)) {
            continue;
        }
        if (node->op == GGML_OP_DSV4_HC_PRE && node->src[0] == post && node->type == GGML_TYPE_F32 &&
                node->src[1]->type == GGML_TYPE_F32 && !ggml_cuda_tensors_overlap(node, post)) {
            return j;
        }
        if (node->op == GGML_OP_UNARY && j + 2 < graph->n_nodes && graph->nodes[j + 2]->op == GGML_OP_DSV4_HC_POST &&
                graph->nodes[j + 2]->src[1] == post && (ggml_cuda_try_fuse_hc_mix(ctx, graph, j, nullptr) ||
                ggml_cuda_hc_post_norm_supported(ctx, graph, j))) {
            return j;
        }
    }
    return -1;
}

static bool ggml_cuda_try_fuse_hc_post_norm(ggml_backend_cuda_context & ctx, const ggml_cgraph * graph, int i,
        ggml_cuda_fusion_carry & carry) {
    if (!ggml_cuda_hc_post_norm_supported(ctx, graph, i)) {
        return false;
    }
    const bool input = carry.hc_residual_node == i;
    const int reader = input || carry.hc_residual_node < 0 ? ggml_cuda_find_post_reader(ctx, graph, i + 2) : -1;
    if (input || reader >= 0) {
        carry.hc_residual_node = reader;
    }
    ggml_cuda_op_dsv4_hc_post_norm(ctx, graph->nodes[i + 2], graph->nodes[i + 4], input, reader >= 0);
    return true;
}
#endif

// try and fuse nodes and return the number of nodes to skip
int ggml_cuda_try_fuse(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, int i, ggml_cuda_fusion_carry & carry) {
#if defined(GGML_USE_HIP) || defined(GGML_USE_MUSA)
    GGML_UNUSED(carry);
#else
    if ((carry.expert_node == i || carry.hc_residual_node == i) && ggml_cuda_internal_async_open(*cuda_ctx)) {
        ggml_cuda_internal_async_join(*cuda_ctx, nullptr);
    }

    // Bound intervening fusions at the first private reader. A joined MoE can start before its HC post.
    const ggml_cgraph * full_graph = cgraph;
    ggml_cgraph prefix;
    int end = cgraph->n_nodes;
    for (int reader : { carry.expert_node, carry.hc_residual_node }) {
        if (reader > i && reader < end) {
            end = reader;
        }
    }
    if (end < cgraph->n_nodes) {
        prefix = *cgraph;
        prefix.n_nodes = end;
        cgraph = &prefix;
    }
    if (carry.hc_residual_node != i && carry.expert_node != i && ggml_cuda_try_fuse_hc_corridor(*cuda_ctx, cgraph, i)) {
        return 21;
    }
#endif
    if (int n = ggml_cuda_try_fuse_inkling2(cuda_ctx, cgraph, i)) {
        return n;
    }

    ggml_tensor * node = cgraph->nodes[i];

    if (node->op == GGML_OP_MUL_MAT_ID && blackwell_mma_available(ggml_cuda_info().devices[cuda_ctx->device].cc)) {
        if (int n = ggml_cuda_try_fuse_mxfp4_geglu(cuda_ctx, cgraph, i)) {
            return n;
        }
    }

    if (node->op == GGML_OP_MUL) {
        if (int n = ggml_cuda_try_fuse_ssm_conv_gated_state(cuda_ctx, cgraph, i)) {
            return n;
        }
    }

    if (node->op == GGML_OP_GET_ROWS) {
        if (int n = ggml_cuda_try_fuse_ssm_conv_hist(cuda_ctx, cgraph, i)) {
            return n;
        }
    }

    if (node->op == GGML_OP_CONCAT) {
        if (int n = ggml_cuda_try_fuse_gdn_chunk(cuda_ctx, cgraph, i)) {
            return n;
        }
        if (int n = ggml_cuda_try_fuse_ssm_conv_state(cuda_ctx, cgraph, i)) {
            return n;
        }
    }

    if (node->op == GGML_OP_RMS_NORM) {
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
        if (int n = ggml_cuda_try_fuse_parallel_post_norm(cuda_ctx, cgraph, i)) {
            return n;
        }
#endif
        if (int n = ggml_cuda_try_fuse_gdn_prologue(cuda_ctx, cgraph, i)) {
            return n;
        }
    }

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
    if (node->op == GGML_OP_RMS_NORM || node->op == GGML_OP_UNARY) {
        if (int n = ggml_cuda_try_fuse_hc_mix(*cuda_ctx, cgraph, i, &carry)) {
            return n;
        }
        if (ggml_cuda_try_fuse_hc_post_norm(*cuda_ctx, cgraph, i, carry)) {
            return 4;
        }
    }
#endif

    if (node->op == GGML_OP_MUL_MAT) {
        if (int n = ggml_cuda_try_fuse_mul_mat_permute_cont(cuda_ctx, cgraph, i)) {
            return n;
        }
    }

    // Only gate/up/GLU and MoE reduction can consume a scaled matmul.
    const bool scaled_mm = (node->op == GGML_OP_MUL_MAT || node->op == GGML_OP_MUL_MAT_ID) && ggml_get_src_scale(node, 0);

    if (scaled_mm && node->op == GGML_OP_MUL_MAT_ID) {
        if (int n = ggml_cuda_try_fuse_moe_down_scale(cuda_ctx, cgraph, i)) {
            return n;
        }
    }

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
    if (node->op == GGML_OP_MUL_MAT_ID) {
        if (int n = ggml_cuda_try_fuse_q80_experts(*cuda_ctx, cgraph, i, carry)) {
            return n;
        }
    }
#endif

    if (node->op == GGML_OP_MUL_MAT_ID && cuda_ctx->stream_context().concurrent_events.empty() &&
            ggml_cuda_match_shared_expert(cgraph, i, i + 3) &&
            ggml_cuda_should_fuse_mul_mat_vec_q(cgraph->nodes[i + 2]->src[1])) {
        const int outputs[] = { i + 2, i + 5 };
        if (ggml_cuda_check_fusion_memory_ranges(cgraph, i, 6, outputs, 2)) {
            ggml_tensor * routed = cgraph->nodes[i + 2];
            ggml_tensor * shared = cgraph->nodes[i + 5];
            const ggml_tensor * up = routed->src[1];
            ggml_cuda_mm_fusion_args_host fusion{};
            fusion.gate = routed->src[0]->src[0];
            fusion.glu_op = ggml_get_glu_op(routed);
            fusion.glu_limit = ggml_get_op_params_f32(routed, 3);
            fusion.shared_up = shared->src[1]->src[0];
            fusion.shared_gate = shared->src[0]->src[0];
            fusion.shared_dst = shared;
            ggml_cuda_mul_mat_vec_q(*cuda_ctx, up->src[0], up->src[1], up->src[2], routed, &fusion);
            return 5;
        }
    }

    if (node->op == GGML_OP_MUL) {
        ggml_cuda_moe_weighted_reduction_match match;
        if (ggml_cuda_match_moe_weighted_reduction(cgraph, i, match)) {
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
            const int post = ggml_cuda_match_moe_hc(full_graph, i + match.node_count, 0, match, cuda_ctx->device);
            if (post >= 0 && carry.expert_node != i && (post == end || post + 13 < end)) {
                if (int n = ggml_cuda_try_fuse_hc_mix(*cuda_ctx, full_graph, post, &carry, &match)) {
                    return post + n - i;
                }
            }
            ggml_tensor * add = ggml_cuda_match_moe_combine(cgraph, i + match.node_count, match, 0);
            if (add && ggml_cuda_moe_combine_supported(*cuda_ctx, match, add)) {
                const bool compact = carry.expert_node == i;
                ggml_cuda_op_moe_combine(*cuda_ctx, match.experts, match.weights, add, compact);
                if (compact) {
                    carry.expert_node = -1;
                }
                return match.node_count + 2;
            }
#endif
            const int output_idx = i + match.node_count - 1;
            if (ggml_cuda_check_fusion_memory_ranges(cgraph, i, match.node_count, &output_idx, 1)) {
                ggml_cuda_op_moe_weighted_reduction(
                    *cuda_ctx, match.experts, match.expert_scale, match.weights, match.dst);
                return match.node_count - 1;
            }
        }
    }

    // gated_delta_net -> cpy: scatter recurrent-state snapshots into the cache
    if (node->op == GGML_OP_GATED_DELTA_NET) {
        ggml_cuda_gated_delta_net_fused_cache fused_state_cpy;
        const int nodes_to_skip = ggml_cuda_try_gdn_cache_fusion(cgraph, i, fused_state_cpy);
        if (nodes_to_skip > 0) {
#ifdef GGML_CUDA_DEBUG
            GGML_LOG_INFO("%s: fused gated_delta_net snapshot copies for %s (skipped %d nodes)\n",
                          __func__, node->name, nodes_to_skip);
#endif
            ggml_cuda_op_gated_delta_net_fused_cache(*cuda_ctx, node, fused_state_cpy);
            return nodes_to_skip;
        }
    }

    // ssm_scan -> cpy: scatter recurrent-state snapshots into the cache
    if (node->op == GGML_OP_SSM_SCAN) {
        ggml_cuda_ssm_scan_fused_cache fused_state_cpy;
        const int nodes_to_skip = ggml_cuda_try_ssm_scan_cache_fusion(cgraph, i, fused_state_cpy);
        if (nodes_to_skip > 0) {
#ifdef GGML_CUDA_DEBUG
            GGML_LOG_INFO("%s: fused ssm_scan snapshot copies for %s (skipped %d nodes)\n",
                          __func__, node->name, nodes_to_skip);
#endif
            ggml_cuda_op_ssm_scan_fused_cache(*cuda_ctx, node, fused_state_cpy);
            return nodes_to_skip;
        }
    }

    //topk-moe
    if (cgraph->nodes[i]->op == GGML_OP_UNARY || cgraph->nodes[i]->op == GGML_OP_SOFT_MAX ||
            cgraph->nodes[i]->op == GGML_OP_ARGSORT) {
        ggml_cuda_topk_moe_args args;
        const bool              can_fuse = ggml_cuda_topk_moe_fusion(cgraph, i, args);
        std::vector<ggml_op>    ops;
        ops.reserve(13);  // max ops; avoids gcc -Wstringop-overflow false positive

        if (can_fuse) {
            const ggml_tensor * logits  = node->src[0];
            ggml_tensor *       weights = nullptr;
            ggml_tensor *       ids     = nullptr;
            const ggml_tensor * bias    = nullptr;
            const ggml_tensor * denom   = nullptr;
            const ggml_tensor * scale   = nullptr;

            // one block reads all logits before it writes, so logits may alias the out nodes
            const ggml_tensor * logits_may_alias = ggml_nrows(node) <= TOPK_MOE_ROWS_PER_BLOCK ? logits : nullptr;

            if (!args.delayed_softmax) {
                int out_nodes[2];  // nodes which can't be elided

                if (args.sigmoid) {
                    ops.insert(ops.end(), { GGML_OP_UNARY });
                } else if (args.sqrt_softplus) {
                    ops.insert(ops.end(), { GGML_OP_UNARY, GGML_OP_SQRT });
                } else {
                    ops.insert(ops.end(), { GGML_OP_SOFT_MAX });
                }
                ops.push_back(GGML_OP_RESHAPE);
                if (args.prob_bias) {
                    ops.push_back(GGML_OP_ADD);
                    bias = cgraph->nodes[i + ops.size() - 1]->src[1];
                }
                if (args.n_groups > 0) {
                    for (const auto & p : topk_moe_group_pattern) {
                        ops.push_back(p.op);
                    }
                }
                ops.insert(ops.end(), { GGML_OP_ARGSORT, GGML_OP_VIEW, GGML_OP_GET_ROWS });
                out_nodes[0] = i + ops.size() - 2;
                ids = cgraph->nodes[out_nodes[0]];

                if (args.norm) {
                    ops.insert(ops.end(), { GGML_OP_RESHAPE, GGML_OP_SUM_ROWS, args.norm_bias ? GGML_OP_SCALE : GGML_OP_CLAMP,
                                            GGML_OP_DIV, GGML_OP_RESHAPE });
                    denom = cgraph->nodes[i + ops.size() - 3];
                }
                if (args.scale) {
                    ops.insert(ops.end(), { GGML_OP_SCALE });
                    scale = cgraph->nodes[i + ops.size() - 1];
                }

                weights      = cgraph->nodes[i + ops.size() - 1];
                out_nodes[1] = i + ops.size() - 1;

                if (ggml_can_fuse_subgraph(cgraph, i, ops.size(), ops.data(), out_nodes, 2) &&
                        ggml_cuda_should_use_topk_moe(node, logits, weights, ids) &&
                        ggml_cuda_check_fusion_memory_ranges(cgraph, i, ops.size(), out_nodes, 2, logits_may_alias)) {
                    ggml_cuda_op_topk_moe(*cuda_ctx, logits, weights, ids, denom, scale, bias, args);
                    return ops.size() - 1;
                }
            } else if (!args.norm && !args.prob_bias) {
                //special case gpt-oss, no norm, no bias.
                ops.insert(ops.end(), { GGML_OP_ARGSORT, GGML_OP_VIEW, GGML_OP_GET_ROWS, GGML_OP_RESHAPE,
                                        GGML_OP_SOFT_MAX, GGML_OP_RESHAPE });
                weights                     = cgraph->nodes[i + 5];
                ids                         = cgraph->nodes[i + 1];
                const ggml_tensor * softmax = cgraph->nodes[i + 4];

                int out_nodes[2] = { i + 1, i + 5 };
                if (ggml_can_fuse_subgraph(cgraph, i, ops.size(), ops.data(), out_nodes, 2) &&
                        ggml_cuda_should_use_topk_moe(softmax, logits, weights, ids) &&
                        ggml_cuda_check_fusion_memory_ranges(cgraph, i, ops.size(), out_nodes, 2, logits_may_alias)) {
                    ggml_cuda_op_topk_moe(*cuda_ctx, logits, weights, ids, denom, scale, bias, args);
                    return ops.size() - 1;
                }
            }
        }
    }

    //RoPE + view + set-rows
    if (ggml_cuda_can_fuse(cgraph, i, { GGML_OP_ROPE, GGML_OP_VIEW, GGML_OP_SET_ROWS }, {})) {
        ggml_tensor * rope     = cgraph->nodes[i];
        ggml_tensor * set_rows = cgraph->nodes[i + 2];

        ggml_cuda_op_rope_fused(*cuda_ctx, rope, set_rows);
        return 2;
    }

    if (int n = ggml_cuda_match_set_rows_pair(cgraph, i)) {
        const ggml_tensor * b = cgraph->nodes[i + n];
        // The stores can run in either order. Neither may read what the other writes.
        if (cuda_ctx->stream_context().concurrent_events.empty() && !ggml_cuda_internal_async_open(*cuda_ctx) &&
                !ggml_cuda_tensors_overlap(node, b) && !ggml_cuda_tensors_overlap(node, b->src[0]) &&
                !ggml_cuda_tensors_overlap(node, b->src[1]) && !ggml_cuda_tensors_overlap(b, node->src[0]) &&
                !ggml_cuda_tensors_overlap(b, node->src[1]) && ggml_cuda_set_rows_pair(*cuda_ctx, node, b)) {
            return n;
        }
    }

    // Snake activation: y = x + sin(a*x)^2 * inv_b
    // Naive 5-op decomposition emitted by frontends: mul -> sin -> sqr -> mul -> add
    if (ggml_can_fuse_subgraph(cgraph, i,
            { GGML_OP_MUL, GGML_OP_SIN, GGML_OP_SQR, GGML_OP_MUL, GGML_OP_ADD },
            { i + 4 })) {
        const ggml_tensor * mul0 = cgraph->nodes[i];
        const ggml_tensor * sqr  = cgraph->nodes[i + 2];
        const ggml_tensor * mul1 = cgraph->nodes[i + 3];
        ggml_tensor *       add  = cgraph->nodes[i + 4];

        // x carries the full activation shape, a is the broadcast operand
        const ggml_tensor * x = ggml_are_same_shape(mul0, mul0->src[0]) ? mul0->src[0] : mul0->src[1];
        const ggml_tensor * a = (x == mul0->src[0]) ? mul0->src[1] : mul0->src[0];

        // mul1 reads sqr and inv_b in either operand order
        const ggml_tensor * inv_b = (mul1->src[0] == sqr) ? mul1->src[1] : mul1->src[0];

        // closure check: the trailing add must read the same x as the leading mul
        const ggml_tensor * x_in_add = (add->src[0] == mul1) ? add->src[1] : add->src[0];

        // Kernel iterates over total = T * C, so x and add must be 2D and
        // a / inv_b must collapse to [1, C, 1, 1]. Higher dims are not handled.
        const bool dim_ok   = (x->ne[2]   == 1 && x->ne[3]   == 1) &&
                              (add->ne[2] == 1 && add->ne[3] == 1) &&
                              (a->ne[2]   == 1 && a->ne[3]   == 1);
        const bool shape_ok = ggml_are_same_shape(a, inv_b) && a->ne[0] == 1 && a->ne[1] == x->ne[1];

        // x is in the supported whitelist and every chain intermediate shares
        // x's type. launch_snake reads a and inv_b as const float *, so they
        // stay F32.
        const ggml_tensor * sin1 = cgraph->nodes[i + 1];
        const bool types_ok = (x->type == GGML_TYPE_F32 || x->type == GGML_TYPE_F16 || x->type == GGML_TYPE_BF16) &&
                              (a->type    == GGML_TYPE_F32) && (inv_b->type == GGML_TYPE_F32) &&
                              (mul0->type == x->type) && (sin1->type  == x->type) &&
                              (sqr->type  == x->type) && (mul1->type  == x->type) &&
                              (add->type  == x->type);

        // kernel reads x[idx] and a[c] / inv_b[c] linearly, so every operand is contiguous
        const bool contig_ok = ggml_is_contiguous(x) && ggml_is_contiguous(add) &&
                               ggml_is_contiguous(a) && ggml_is_contiguous(inv_b);

        if (types_ok && shape_ok && dim_ok && contig_ok && x_in_add == x) {
            ggml_cuda_op_snake_fused(*cuda_ctx, x, a, inv_b, add);
            return 4;
        }
    }

    // [TAG_CONVERT_SCRATCH] residual ADD -> RMS_NORM -> MUL when the MUL writes q8_1 rows, the ADD can have other users
    if (node->op == GGML_OP_ADD && i + 2 < cgraph->n_nodes && cgraph->nodes[i + 1]->src[0] == node &&
            ggml_can_fuse_subgraph(cgraph, i, { GGML_OP_ADD, GGML_OP_RMS_NORM, GGML_OP_MUL }, { i, i + 2 }) &&
            ggml_cuda_can_fuse(cgraph, i + 1, { GGML_OP_RMS_NORM, GGML_OP_MUL }, {}) &&
            ggml_cuda_op_add_rms_norm_fused(*cuda_ctx, node, cgraph->nodes[i + 1], cgraph->nodes[i + 2])) {
        return 2;
    }

    // multi-(add or mul)
    if (node->op == GGML_OP_ADD || node->op == GGML_OP_MUL) {
        int     n_fuse = 0;
        ggml_op ops[8];
        std::fill(ops, ops + 8, node->op);

        for (; n_fuse <= 6; ++n_fuse) {
            if (!ggml_can_fuse(cgraph, i + n_fuse, ops + n_fuse, 2)) {
                break;
            }
            if (cgraph->nodes[i + n_fuse] != cgraph->nodes[i + n_fuse + 1]->src[0]) {
                break;
            }
            if (!ggml_are_same_layout(cgraph->nodes[i + n_fuse]->src[1], cgraph->nodes[i + n_fuse + 1]->src[1])) {
                break;
            }
        }

        n_fuse++;

        if (n_fuse > 1) {
            ggml_tensor fused_node;
            memcpy(&fused_node, node, sizeof(ggml_tensor));
            for (int j = 0; j < n_fuse - 1; ++j) {
                fused_node.src[j + 2] = cgraph->nodes[i + j + 1]->src[1];
            }
            fused_node.data = cgraph->nodes[i + n_fuse - 1]->data;
            if (node->op == GGML_OP_ADD) {
                ggml_cuda_op_fused_add(*cuda_ctx, &fused_node, n_fuse);
            } else {
                ggml_cuda_op_fused_mul(*cuda_ctx, &fused_node, n_fuse);
            }
            return n_fuse - 1;
        }
    }

    bool fused_mul_mat_vec = false;
    int  fused_node_count  = 0;

    // the fused kernels read an F32 bias, a BF16 MUL_MAT result may be added to a tensor of another type
    auto get_bias_tensor = [](const ggml_tensor * bias_node, const ggml_tensor * mul_node, ggml_op op_bias) -> const ggml_tensor * {
        const ggml_tensor * bias = nullptr;
        if (op_bias == GGML_OP_ADD) {
            if (bias_node->src[0] == mul_node) {
                bias = bias_node->src[1];
            } else if (bias_node->src[1] == mul_node) {
                bias = bias_node->src[0];
            }
        } else {
            GGML_ASSERT(op_bias == GGML_OP_ADD_ID);
            GGML_ASSERT(bias_node->src[0] == mul_node);
            bias = bias_node->src[1];
        }
        return bias && bias->type == GGML_TYPE_F32 ? bias : nullptr;
    };

    // gate + glu + up, with optional bias on both lanes.
    for (ggml_op op : { GGML_OP_MUL_MAT, GGML_OP_MUL_MAT_ID }) {
        const ggml_op bias_op = op == GGML_OP_MUL_MAT ? GGML_OP_ADD : GGML_OP_ADD_ID;

        if (ggml_cuda_can_fuse(cgraph, i, { op, bias_op, op, bias_op, GGML_OP_GLU }, {})) {
            ggml_tensor * glu         = cgraph->nodes[i + 4];
            ggml_tensor * gate_bias_n = glu->src[0];
            ggml_tensor * up_bias_n   = glu->src[1];

            //we don't assume the order for {gate, up}. Instead infer it from the bias tensor
            ggml_tensor * gate_n = nullptr;
            ggml_tensor * up_n   = nullptr;

            if (gate_bias_n->src[0] == cgraph->nodes[i] || gate_bias_n->src[1] == cgraph->nodes[i]) {
                gate_n = cgraph->nodes[i];
                up_n   = cgraph->nodes[i + 2];
            } else if (gate_bias_n->src[0] == cgraph->nodes[i + 2] || gate_bias_n->src[1] == cgraph->nodes[i + 2]) {
                gate_n = cgraph->nodes[i + 2];
                up_n   = cgraph->nodes[i];
            } else {
                continue;
            }

            const ggml_tensor * up_bias_tensor   = get_bias_tensor(up_bias_n, up_n, bias_op);
            const ggml_tensor * gate_bias_tensor = get_bias_tensor(gate_bias_n, gate_n, bias_op);

            if (!up_bias_tensor || !gate_bias_tensor) {
                continue;
            }

            // we don't support repeating adds
            if (bias_op == GGML_OP_ADD && (!ggml_are_same_shape(gate_bias_n->src[0], gate_bias_n->src[1]) ||
                                           !ggml_are_same_shape(up_bias_n->src[0], up_bias_n->src[1]))) {
                continue;
            }

            const ggml_tensor * src0 = up_n->src[0];
            const ggml_tensor * src1 = up_n->src[1];
            const ggml_tensor * ids  = op == GGML_OP_MUL_MAT_ID ? up_n->src[2] : nullptr;

            if (ggml_cuda_should_fuse_mul_mat_vec_f(up_n, gate_n)) {
                ggml_cuda_mm_fusion_args_host fusion_data{};
                fusion_data.gate       = gate_n->src[0];
                fusion_data.x_bias     = up_bias_tensor;
                fusion_data.gate_bias  = gate_bias_tensor;
                fusion_data.x_scale    = ggml_get_src_scale(up_n, 0);
                fusion_data.gate_scale = ggml_get_src_scale(gate_n, 0);
                fusion_data.glu_op     = ggml_get_glu_op(glu);
                fusion_data.glu_limit  = ggml_get_op_params_f32(glu, 3);

                ggml_cuda_mul_mat_vec_f(*cuda_ctx, src0, src1, ids, glu, &fusion_data);
                fused_mul_mat_vec = true;
                fused_node_count  = 5;
                break;
            }

            if (ggml_cuda_should_fuse_mul_mat_vec_q(up_n)) {
                ggml_cuda_mm_fusion_args_host fusion_data{};
                fusion_data.gate       = gate_n->src[0];
                fusion_data.x_bias     = up_bias_tensor;
                fusion_data.gate_bias  = gate_bias_tensor;
                fusion_data.x_scale    = ggml_get_src_scale(up_n, 0);
                fusion_data.gate_scale = ggml_get_src_scale(gate_n, 0);
                fusion_data.glu_op     = ggml_get_glu_op(glu);
                fusion_data.glu_limit  = ggml_get_op_params_f32(glu, 3);

                ggml_cuda_mul_mat_vec_q(*cuda_ctx, src0, src1, ids, glu, &fusion_data);
                fused_mul_mat_vec = true;
                fused_node_count  = 5;
                break;
            }
        } else if (ggml_cuda_can_fuse(cgraph, i, { op, op, GGML_OP_GLU }, {})) {
            ggml_tensor * glu  = cgraph->nodes[i + 2];
            ggml_tensor * gate = glu->src[0];
            ggml_tensor * up   = glu->src[1];

            bool ok = (gate == cgraph->nodes[i] && up == cgraph->nodes[i + 1]) ||
                      (gate == cgraph->nodes[i + 1] && up == cgraph->nodes[i]);

            if (!ok) {
                continue;
            }

            const ggml_tensor * src0 = up->src[0];
            const ggml_tensor * src1 = up->src[1];
            const ggml_tensor * ids  = op == GGML_OP_MUL_MAT_ID ? up->src[2] : nullptr;

            if (ggml_cuda_should_fuse_mul_mat_vec_f(up, gate)) {
                ggml_cuda_mm_fusion_args_host fusion_data{};
                fusion_data.gate       = gate->src[0];
                fusion_data.x_scale    = ggml_get_src_scale(up, 0);
                fusion_data.gate_scale = ggml_get_src_scale(gate, 0);
                fusion_data.glu_op     = ggml_get_glu_op(glu);
                fusion_data.glu_limit  = ggml_get_op_params_f32(glu, 3);

                ggml_cuda_mul_mat_vec_f(*cuda_ctx, src0, src1, ids, glu, &fusion_data);
                fused_mul_mat_vec = true;
                fused_node_count  = 3;
                break;
            }

            if (ggml_cuda_should_fuse_mul_mat_vec_q(up) || ggml_cuda_should_fuse_mmvq_k(up, gate, glu) ||
                    ggml_cuda_should_fuse_mmvq_glu_dense(up, gate, glu)) {
                ggml_cuda_mm_fusion_args_host fusion_data{};
                fusion_data.gate       = gate->src[0];
                fusion_data.x_scale    = ggml_get_src_scale(up, 0);
                fusion_data.gate_scale = ggml_get_src_scale(gate, 0);
                fusion_data.glu_op     = ggml_get_glu_op(glu);
                fusion_data.glu_limit  = ggml_get_op_params_f32(glu, 3);

                ggml_cuda_mul_mat_vec_q(*cuda_ctx, src0, src1, ids, glu, &fusion_data);
                fused_mul_mat_vec = true;
                fused_node_count  = 3;
                break;
            }

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
            if (ids) {
                if (int count = ggml_cuda_fuse_lowbit_pair(*cuda_ctx, cgraph, i, carry)) {
                    return count - 1;
                }
            }
#endif

            if (ggml_cuda_should_fuse_mul_mat_q(up, gate, glu)) {
                ggml_cuda_mm_fusion_args_host fusion_data{};
                fusion_data.gate       = gate->src[0];
                fusion_data.x_scale    = ggml_get_src_scale(up, 0);
                fusion_data.gate_scale = ggml_get_src_scale(gate, 0);
                fusion_data.glu_op     = ggml_get_glu_op(glu);
                fusion_data.glu_limit  = ggml_get_op_params_f32(glu, 3);
                fusion_data.prec_src1  = ggml_prec_get_src(up, 1);

                ggml_tensor * down = ids ? nullptr : ggml_cuda_glu_mmq_down(*cuda_ctx, cgraph, i + 2);
                ggml_cuda_mul_mat_q(*cuda_ctx, src0, src1, ids, glu, &fusion_data, down);
                fused_mul_mat_vec = true;
                fused_node_count  = down ? 4 : 3;
                break;
            }
        }
    }

    if (fused_mul_mat_vec) {
        return fused_node_count - 1;
    }

    if (scaled_mm) {
        return 0;
    }

    // mul_mat + add
    for (ggml_op op : { GGML_OP_MUL_MAT, GGML_OP_MUL_MAT_ID }) {
        const ggml_op bias_op = op == GGML_OP_MUL_MAT ? GGML_OP_ADD : GGML_OP_ADD_ID;

        if (!ggml_can_fuse(cgraph, i, { op, bias_op })) {
            continue;
        }

        ggml_tensor * mm_node   = cgraph->nodes[i];
        ggml_tensor * bias_node = cgraph->nodes[i + 1];

        ggml_tensor * bias_tensor = nullptr;
        if (bias_op == GGML_OP_ADD) {
            if (bias_node->src[0] == mm_node) {
                bias_tensor = bias_node->src[1];
            } else if (bias_node->src[1] == mm_node) {
                bias_tensor = bias_node->src[0];
            } else {
                continue;
            }
        } else {
            if (bias_node->src[0] != mm_node) {
                continue;
            }
            bias_tensor = bias_node->src[1];
        }

        const ggml_tensor * src0 = mm_node->src[0];
        const ggml_tensor * src1 = mm_node->src[1];
        const ggml_tensor * ids  = mm_node->src[2];

        if (bias_op == GGML_OP_ADD_ID && bias_node->src[2] != ids) {
            continue;
        }

        if (bias_op == GGML_OP_ADD && !ggml_are_same_shape(bias_node->src[0], bias_node->src[1])) {
            continue;
        }

        // the fused kernels read an F32 bias
        if (bias_tensor->type != GGML_TYPE_F32) {
            continue;
        }

        ggml_cuda_mm_fusion_args_host fusion_data{};
        fusion_data.x_bias = bias_tensor;

        if (ggml_cuda_should_fuse_mul_mat_vec_f(mm_node)) {
            ggml_cuda_mul_mat_vec_f(*cuda_ctx, src0, src1, ids, bias_node, &fusion_data);
            fused_mul_mat_vec = true;
            fused_node_count  = 2;
            break;
        }

        if (ggml_cuda_should_fuse_mul_mat_vec_q(mm_node)) {
            ggml_cuda_mul_mat_vec_q(*cuda_ctx, src0, src1, ids, bias_node, &fusion_data);
            fused_mul_mat_vec = true;
            fused_node_count  = 2;
            break;
        }
    }

    if (fused_mul_mat_vec) {
        return fused_node_count - 1;
    }

    if (node->op == GGML_OP_RMS_NORM && ggml_can_fuse_subgraph(cgraph, i, { GGML_OP_RMS_NORM, GGML_OP_ROPE, GGML_OP_CPY }, { i + 2 })) {
        ggml_tensor * rope = cgraph->nodes[i + 1];
        const ggml_tensor * x   = node->src[0];
        const ggml_tensor * pos = rope->src[1];
        const int dims = ggml_get_op_params_i32(rope, 1);
        const int offs = ggml_get_op_params_i32(rope, 15);

        ggml_tensor * cast = cgraph->nodes[i + 2];
        if (pos && cast->src[0] == rope && cast->src[1] == cast && cast->type == GGML_TYPE_F16 && ggml_is_contiguous(cast) &&
                ggml_are_same_shape(cast, rope) && ggml_cuda_is_aligned(cast, 8) && !ggml_cuda_tensors_overlap(x, cast) &&
                !ggml_cuda_tensors_overlap(pos, cast) &&
                cuda_ctx->stream_context().concurrent_events.empty() &&
                rope->src[0] == node && rope->src[2] == nullptr && ggml_get_op_params_i32(rope, 2) == GGML_ROPE_TYPE_NORMAL &&
                x->type == GGML_TYPE_F32 && node->type == GGML_TYPE_F32 && rope->type == GGML_TYPE_F32 &&
                pos->type == GGML_TYPE_I32 && ggml_cuda_is_aligned(pos, sizeof(int32_t)) && ggml_is_vector(pos) && ggml_is_contiguous(pos) && pos->ne[0] == x->ne[2] &&
                !ggml_is_empty(x) && ggml_are_same_shape(x, rope) && ggml_is_contiguous(x) && ggml_is_contiguous(rope) &&
                x->ne[0] <= 4*CUDA_ROPE_BLOCK_SIZE && x->ne[0] % 4 == 0 && x->ne[1] <= INT32_MAX && x->ne[2] <= UINT16_MAX && x->ne[3] == 1 &&
                offs > 0 && offs % 2 == 0 && dims > 0 && dims == x->ne[0] - offs &&
                ggml_cuda_is_aligned(x, 16)) {
            ggml_cuda_internal_async_join(*cuda_ctx, cast);
            ggml_tensor out = *rope;
            out.data = cast->data;
            ggml_cuda_op_rms_norm_mul_rope_fused(*cuda_ctx, node, nullptr, &out, nullptr);
            return 2;
        }
    }

    if (ggml_cuda_can_fuse(cgraph, i, { GGML_OP_RMS_NORM, GGML_OP_MUL, GGML_OP_ROPE, GGML_OP_VIEW, GGML_OP_SET_ROWS }, {})) {
        ggml_cuda_op_rms_norm_mul_rope_fused(*cuda_ctx, node, cgraph->nodes[i + 1], cgraph->nodes[i + 2], cgraph->nodes[i + 4]);
        return 4;
    }

    if (ggml_cuda_can_fuse(cgraph, i, { GGML_OP_RMS_NORM, GGML_OP_MUL, GGML_OP_ROPE }, {})) {
        ggml_cuda_op_rms_norm_mul_rope_fused(*cuda_ctx, node, cgraph->nodes[i + 1], cgraph->nodes[i + 2], nullptr);
        return 2;
    }

    if (ggml_cuda_can_fuse(cgraph, i, { GGML_OP_NORM, GGML_OP_MUL, GGML_OP_ADD }, {})) {
        ggml_cuda_op_norm(*cuda_ctx, node, cgraph->nodes[i + 1], cgraph->nodes[i + 2]);
        return 2;
    }

    if (ggml_cuda_can_fuse(cgraph, i, { GGML_OP_NORM, GGML_OP_MUL }, {})) {
        ggml_cuda_op_norm(*cuda_ctx, node, cgraph->nodes[i + 1]);
        return 1;
    }

    if (ggml_cuda_can_fuse(cgraph, i, { GGML_OP_RMS_NORM, GGML_OP_MUL, GGML_OP_ADD }, {})) {
        ggml_cuda_op_rms_norm_fused_add(*cuda_ctx, node, cgraph->nodes[i + 1], cgraph->nodes[i + 2]);
        return 2;
    }

    if (ggml_cuda_can_fuse(cgraph, i, { GGML_OP_RMS_NORM, GGML_OP_MUL }, {})) {
        ggml_cuda_op_rms_norm_fused(*cuda_ctx, node, cgraph->nodes[i + 1]);
        return 1;
    }

    if (ggml_cuda_can_fuse(cgraph, i, { GGML_OP_RMS_NORM, GGML_OP_SCALE }, {})) {
        ggml_cuda_op_rms_norm_scale_fused(*cuda_ctx, node, cgraph->nodes[i + 1]);
        return 1;
    }

    if (ggml_cuda_can_fuse(cgraph, i, { GGML_OP_SSM_CONV, GGML_OP_ADD, GGML_OP_UNARY }, { GGML_UNARY_OP_SILU })) {
        ggml_cuda_op_ssm_conv(*cuda_ctx, node, cgraph->nodes[i + 1], cgraph->nodes[i + 2]);
        return 2;
    }

    if (ggml_cuda_can_fuse(cgraph, i, { GGML_OP_SSM_CONV, GGML_OP_UNARY }, { GGML_UNARY_OP_SILU })) {
        ggml_cuda_op_ssm_conv(*cuda_ctx, node, /*bias_add_node=*/ nullptr, cgraph->nodes[i + 1]);
        return 1;
    }

    if (ggml_cuda_can_fuse(cgraph, i, { GGML_OP_UNARY, GGML_OP_MUL }, { GGML_UNARY_OP_SILU }) ||
        ggml_cuda_can_fuse(cgraph, i, { GGML_OP_UNARY, GGML_OP_MUL }, { GGML_UNARY_OP_SIGMOID }) ||
        ggml_cuda_can_fuse(cgraph, i, { GGML_OP_UNARY, GGML_OP_MUL }, { GGML_UNARY_OP_SOFTPLUS })) {
        ggml_cuda_op_unary_mul(*cuda_ctx, node, cgraph->nodes[i + 1]);
        return 1;
    }

    if (ggml_cuda_can_fuse(cgraph, i, { GGML_OP_UNARY, GGML_OP_SQR }, { GGML_UNARY_OP_RELU })) {
        ggml_cuda_op_relu_sqr(*cuda_ctx, node, cgraph->nodes[i + 1]);
        return 1;
    }

    if (node->op == GGML_OP_MUL) {
        if (int n = ggml_cuda_try_fuse_hc_weights(cuda_ctx, cgraph, i, carry)) {
            return n;
        }
    }

    if (ggml_cuda_can_fuse(cgraph, i, { GGML_OP_SCALE, GGML_OP_UNARY, GGML_OP_SCALE, GGML_OP_DSV4_HC_POST }, { GGML_UNARY_OP_SIGMOID })) {
        ggml_cuda_op_dsv4_hc_post(*cuda_ctx, cgraph->nodes[i + 3], node, cgraph->nodes[i + 2]);
        return 3;
    }

    if (ggml_cuda_can_fuse(cgraph, i, { GGML_OP_UNARY, GGML_OP_SCALE, GGML_OP_DSV4_HC_POST }, { GGML_UNARY_OP_SIGMOID })) {
        ggml_cuda_op_dsv4_hc_post(*cuda_ctx, cgraph->nodes[i + 2], nullptr, cgraph->nodes[i + 1]);
        return 2;
    }

    if (ggml_cuda_can_fuse(cgraph, i, { GGML_OP_SCALE, GGML_OP_UNARY, GGML_OP_SCALE }, { GGML_UNARY_OP_TANH })) {
        ggml_cuda_op_softcap(*cuda_ctx, cgraph->nodes[i + 2], node);
        return 2;
    }

    if (node->op == GGML_OP_MUL_MAT) {
        if (int n = ggml_cuda_try_fuse_mul_mat_pair(cuda_ctx, cgraph, i)) {
            return n;
        }
    }

    return 0;
}

void ggml_cuda_fusion_add_alloc_deps(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, ggml_backend_graph_optimize_params * params) {
    auto add_alloc_deps = [&](size_t start, size_t last_node) {

        for (size_t i = start; i < last_node; ++i) {
            params->add_alloc_dep(params->user_data, cgraph->nodes[i], cgraph->nodes[last_node]);

            for (int j = 0; j < GGML_MAX_SRC; ++j) {
                if (cgraph->nodes[i]->src[j]) {
                    params->add_alloc_dep(params->user_data, cgraph->nodes[i]->src[j], cgraph->nodes[last_node]);
                }
            }
        }
    };

    ggml_cuda_set_device(cuda_ctx->device);
    for (int i = 0; i < cgraph->n_nodes; ++i) {
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
        if (ggml_cuda_match_hc_corridor(cgraph, i, cuda_ctx->device)) {
            const auto n = cgraph->nodes + i;
            for (ggml_tensor * src : { n[0]->src[0], n[0]->src[1], n[0]->src[2], n[0]->src[3],
                                       n[3]->src[0], n[11]->src[1], n[11]->src[2], n[0], n[10], n[11] }) {
                params->add_alloc_dep(params->user_data, src, n[21]);
            }
        }
        if (ggml_cuda_match_hc_post_norm(cgraph, i)) {
            ggml_tensor * post = cgraph->nodes[i + 2];
            ggml_tensor * dst = cgraph->nodes[i + 4];
            for (ggml_tensor * src : { post, post->src[0], post->src[1], cgraph->nodes[i]->src[0] }) {
                params->add_alloc_dep(params->user_data, src, dst);
            }
        }
        // The fused HC mix reads the streams and the inputs of the post until its last node.
        const bool hc_post = ggml_cuda_match_hc_mix(cgraph, i, true, cuda_ctx->device);
        if (hc_post || ggml_cuda_match_hc_mix(cgraph, i, false, cuda_ctx->device)) {
            const int r = i + (hc_post ? 3 : 0);
            ggml_tensor * last    = cgraph->nodes[r + 10];
            ggml_tensor * streams = cgraph->nodes[r]->src[0];
            params->add_alloc_dep(params->user_data, streams, last);
            params->add_alloc_dep(params->user_data, cgraph->nodes[r + 1]->src[1], last);
            params->add_alloc_dep(params->user_data, cgraph->nodes[r + 5], last);
            if (hc_post) {
                params->add_alloc_dep(params->user_data, streams->src[0], last);
                params->add_alloc_dep(params->user_data, streams->src[1], last);
                params->add_alloc_dep(params->user_data, cgraph->nodes[i]->src[0], last);
            }
        }
#endif
        const ggml_tensor * node = cgraph->nodes[i];
        if ((node->op == GGML_OP_MUL_MAT && ggml_is_quantized(node->src[0]->type) &&
                ggml_can_fuse_subgraph(cgraph, i, { GGML_OP_MUL_MAT, GGML_OP_PERMUTE, GGML_OP_CONT }, { i + 2 })) ||
            (node->op == GGML_OP_RMS_NORM &&
                ggml_can_fuse_subgraph(cgraph, i, { GGML_OP_RMS_NORM, GGML_OP_ROPE, GGML_OP_CPY }, { i + 2 }) &&
                cgraph->nodes[i + 2]->type == GGML_TYPE_F16)) {
            add_alloc_deps(i, i + 2);
        }
        ggml_cuda_gather_ssm_conv_state(cgraph, i, params);
        ggml_cuda_gather_gdn_prologue(cgraph, i, params);
#if defined(FLASH_ATTN_AVAILABLE) && !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
        if (cgraph->nodes[i]->op == GGML_OP_PAD) {
            ggml_cuda_find_factored_attn(cuda_ctx, cgraph, i, params);
        }
#endif
    }
    for (int i = 0; i + 5 < cgraph->n_nodes; ++i) {
        if (cgraph->nodes[i]->op != GGML_OP_MUL_MAT_ID) {
            continue;
        }
        for (int j = i + 3; j + 2 < cgraph->n_nodes; ++j) {
            if (cgraph->nodes[j]->op == GGML_OP_MUL_MAT_ID && cgraph->nodes[j + 1]->op == GGML_OP_MUL_MAT_ID) {
                break;
            }
            if (cgraph->nodes[j]->op != GGML_OP_MUL_MAT || !ggml_cuda_match_shared_expert(cgraph, i, j)) {
                continue;
            }
            // Group both outputs before allocation so the shared result cannot alias intervening nodes.
            std::rotate(cgraph->nodes + i + 3, cgraph->nodes + j, cgraph->nodes + j + 3);
            ggml_tensor * up = cgraph->nodes[i + 2]->src[1];
            params->add_alloc_dep(params->user_data, up->src[1], cgraph->nodes[i + 5]);
            params->add_alloc_dep(params->user_data, up->src[2], cgraph->nodes[i + 5]);
            i += 5;
            break;
        }
    }
    for (int i = 0; i < cgraph->n_nodes; ++i) {
        ggml_cuda_gather_gdn_chunk(cgraph, i, cuda_ctx->device, params);
    }
    for (int i = 0; i < cgraph->n_nodes; ++i) {
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
        // The routed GLU holds the packed input until the down product finishes.
        if (cgraph->nodes[i]->op == GGML_OP_MUL_MAT_ID && i + 3 < cgraph->n_nodes &&
                cgraph->nodes[i + 1]->op == GGML_OP_MUL_MAT_ID && cgraph->nodes[i]->src[0]->type == GGML_TYPE_Q8_0 &&
                cgraph->nodes[i + 2]->op == GGML_OP_GLU && ggml_get_glu_op(cgraph->nodes[i + 2]) == GGML_GLU_OP_SWIGLU &&
                ampere_mma_available(ggml_cuda_info().devices[cuda_ctx->device].cc) && cp_async_available(ggml_cuda_info().devices[cuda_ctx->device].cc)) {
            const int down = i + (cgraph->nodes[i + 3]->op == GGML_OP_MUL_MAT ? 6 : 3);
            if (down < cgraph->n_nodes && cgraph->nodes[down]->op == GGML_OP_MUL_MAT_ID &&
                    cgraph->nodes[down]->src[1] == cgraph->nodes[i + 2]) {
                params->add_alloc_dep(params->user_data, cgraph->nodes[i + 2], cgraph->nodes[down]);
                params->add_alloc_dep(params->user_data, cgraph->nodes[i]->src[0], cgraph->nodes[down]);
                params->add_alloc_dep(params->user_data, cgraph->nodes[i + 1]->src[0], cgraph->nodes[down]);
            }
        }
        if (cgraph->nodes[i]->op == GGML_OP_RMS_NORM && ggml_cuda_match_parallel_post_norm(cgraph, i)) {
            add_alloc_deps(i, i + 8);
        }
        if (cgraph->nodes[i]->op == GGML_OP_MUL_MAT_ID && blackwell_mma_available(ggml_cuda_info().devices[cuda_ctx->device].cc)) {
            if (int n = ggml_cuda_match_mxfp4_geglu(cgraph, i)) {
                add_alloc_deps(i, i + n);
            }
        }
#endif
        if (int n = ggml_cuda_match_set_rows_pair(cgraph, i)) {
            add_alloc_deps(i, i + n);
        }

        if (int n = ggml_cuda_match_mul_mat_pair(cgraph, i, /*check_batch_size=*/false)) {
            add_alloc_deps(i, i + n);
        }
        ggml_tensor * add = cgraph->nodes[i];
        if (add->op == GGML_OP_ADD && i + 2 < cgraph->n_nodes && cgraph->nodes[i + 1]->src[0] == add &&
                cgraph->nodes[i + 1]->op == GGML_OP_RMS_NORM && cgraph->nodes[i + 2]->op == GGML_OP_MUL &&
                add->type == GGML_TYPE_F32 &&
                ggml_are_same_shape(add->src[0], add) && ggml_are_same_shape(add->src[1], add)) {
            add_alloc_deps(i, i + 2);
        }

        // Keep the inputs of the fused gate/up/GLU MMQ kernel alive until the GLU so that they cannot alias its output (under op offload the weights are buffer copies).
        if (i + 2 < cgraph->n_nodes && cgraph->nodes[i + 2]->op == GGML_OP_GLU) {
            ggml_tensor * glu  = cgraph->nodes[i + 2];
            ggml_tensor * gate = glu->src[0];
            ggml_tensor * up   = glu->src[1];
            const bool ok = (gate == cgraph->nodes[i] && up == cgraph->nodes[i + 1]) || (gate == cgraph->nodes[i + 1] && up == cgraph->nodes[i]);
            const bool mmq = ok && ggml_cuda_mul_mat_q_fusion_matches(up, gate, glu, cuda_ctx->device);
            const bool lowbit = ok && up->op == GGML_OP_MUL_MAT_ID && gate->op == GGML_OP_MUL_MAT_ID &&
                    ggml_cuda_mmq_lowbit_pair(up->src[0]->type) && ggml_cuda_should_fuse_mul_mat(up, gate, glu);
            if (mmq || lowbit || (ok && up->op == GGML_OP_MUL_MAT && gate->op == GGML_OP_MUL_MAT &&
                    (up->src[0]->type == GGML_TYPE_Q4_K || up->src[0]->type == GGML_TYPE_Q5_K ||
                     up->src[0]->type == GGML_TYPE_Q6_K) &&
                    ggml_cuda_should_fuse_mul_mat(up, gate, glu))) {
                const bool down = (mmq || lowbit) && i + 3 < cgraph->n_nodes &&
                        cgraph->nodes[i + 3]->op == (lowbit ? GGML_OP_MUL_MAT_ID : GGML_OP_MUL_MAT) &&
                        cgraph->nodes[i + 3]->src[1] == glu && ggml_node_has_n_uses(cgraph, i + 2, 1);
                add_alloc_deps(i, i + (down ? 3 : 2));
                i += 2;
                continue;
            }
        }

        ggml_cuda_moe_weighted_reduction_match match;
        if (ggml_cuda_match_moe_weighted_reduction(cgraph, i, match)) {
            // Keep the ids and scales of the preceding down projection alive through the reduction.
            if (i > 0 && match.experts == cgraph->nodes[i - 1] && match.experts->op == GGML_OP_MUL_MAT_ID && !match.expert_scale) {
                if (const ggml_tensor * scale = ggml_get_src_scale(match.experts, 0)) {
                    params->add_alloc_dep(params->user_data, match.experts->src[2], match.dst);
                    params->add_alloc_dep(params->user_data, const_cast<ggml_tensor *>(scale), match.dst);
                }
            }
            ggml_tensor * dst = match.dst;
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
            // Join the reduction into a following HC post and mix: move it past the shared expert and gate products.
            const int next = i + match.node_count;
            const int n_mm = next < cgraph->n_nodes && cgraph->nodes[next]->op == GGML_OP_MUL_MAT ? 2 : 0;
            const int post = !ggml_get_src_scale(match.experts, 0)
                ? ggml_cuda_match_moe_hc(cgraph, next, n_mm, match, cuda_ctx->device)
                : -1;
            if (post >= 0) {
                std::vector<int> moved;
                for (int j = i; j < next; ++j) {
                    moved.push_back(j);
                }
                if (!n_mm || ggml_cuda_gather_nodes(cgraph, moved, next + n_mm, nullptr)) {
                    ggml_tensor * mul = cgraph->nodes[next + n_mm + 1];
                    dst = cgraph->nodes[post + 13];
                    params->add_alloc_dep(params->user_data, mul->src[0], dst);
                    params->add_alloc_dep(params->user_data, mul->src[1]->src[0], dst);
                    i += n_mm + 3;
                }
            }
            if (dst == match.dst) {
                if (ggml_tensor * add = ggml_cuda_match_moe_combine(cgraph, next, match, 0)) {
                    dst = add;
                    params->add_alloc_dep(params->user_data, add->src[1]->src[0], dst);
                    params->add_alloc_dep(params->user_data, add->src[1]->src[1]->src[0], dst);
                    i += 3;
                } else if (!ggml_get_src_scale(match.experts, 0) && ggml_cuda_match_moe_combine(cgraph, next, match, 5)) {
                    std::vector<int> moved;
                    for (int j = i; j < next; ++j) {
                        moved.push_back(j);
                    }
                    if (ggml_cuda_gather_nodes(cgraph, moved, next + 5, nullptr)) {
                        // Revisit the shared GLU before the adjacent reduction.
                        --i;
                        continue;
                    }
                }
            }
#endif
            params->add_alloc_dep(params->user_data, const_cast<ggml_tensor *>(match.experts), dst);
            params->add_alloc_dep(params->user_data, const_cast<ggml_tensor *>(match.weights), dst);
            if (match.expert_scale != nullptr) {
                params->add_alloc_dep(
                    params->user_data, const_cast<ggml_tensor *>(match.expert_scale), match.dst);
            }
            i += match.node_count - 1;
        }

        if (cgraph->nodes[i]->op == GGML_OP_UNARY || cgraph->nodes[i]->op == GGML_OP_SOFT_MAX ||
                cgraph->nodes[i]->op == GGML_OP_ARGSORT) {
            ggml_cuda_topk_moe_args args;
            const bool              can_fuse = ggml_cuda_topk_moe_fusion(cgraph, i, args);
            std::vector<ggml_op>    ops;
            ops.reserve(13);  // max ops; avoids gcc -Wstringop-overflow false positive

            const ggml_tensor * node = cgraph->nodes[i];

            if (can_fuse) {
                const ggml_tensor * logits  = node->src[0];
                ggml_tensor *       weights = nullptr;
                ggml_tensor *       ids     = nullptr;

                if (!args.delayed_softmax) {
                    int out_nodes[2];  // nodes which can't be elided

                    if (args.sigmoid) {
                        ops.insert(ops.end(), { GGML_OP_UNARY });
                    } else if (args.sqrt_softplus) {
                        ops.insert(ops.end(), { GGML_OP_UNARY, GGML_OP_SQRT });
                    } else {
                        ops.insert(ops.end(), { GGML_OP_SOFT_MAX });
                    }
                    const int i_probs = i + (int) ops.size() - 1;  // last node of the gating activation

                    if (args.prob_bias) {
                        ops.insert(ops.end(), { GGML_OP_RESHAPE, GGML_OP_ADD, GGML_OP_ARGSORT, GGML_OP_VIEW,
                                                GGML_OP_GET_ROWS });
                        out_nodes[0] = i_probs + 4;
                    } else {
                        ops.insert(ops.end(), { GGML_OP_RESHAPE, GGML_OP_ARGSORT, GGML_OP_VIEW, GGML_OP_GET_ROWS });
                        out_nodes[0] = i_probs + 3;
                    }
                    ids = cgraph->nodes[out_nodes[0]];

                    if (args.norm) {
                        ops.insert(ops.end(), { GGML_OP_RESHAPE, GGML_OP_SUM_ROWS,
                                                args.norm_bias ? GGML_OP_SCALE : GGML_OP_CLAMP, GGML_OP_DIV,
                                                GGML_OP_RESHAPE });
                    }
                    if (args.scale) {
                        ops.insert(ops.end(), { GGML_OP_SCALE });
                    }

                    weights      = cgraph->nodes[i + ops.size() - 1];
                    out_nodes[1] = i + ops.size() - 1;

                    if (ggml_can_fuse_subgraph(cgraph, i, ops.size(), ops.data(), out_nodes, 2) &&
                            ggml_cuda_should_use_topk_moe(node, logits, weights, ids)) {

                        add_alloc_deps(i, i + ops.size());
                        i += ops.size() - 1;
                    }
                }
            }
        }
    }
}

// [TAG_CONVERT_SCRATCH]
// the producer of src1: src1 itself or the source of a view/reshape of all of it
static const ggml_tensor * ggml_cuda_convert_producer(const ggml_tensor * src1) {
    if ((src1->op == GGML_OP_VIEW || src1->op == GGML_OP_RESHAPE) && src1->view_src != nullptr && src1->view_offs == 0) {
        return src1->view_src;
    }
    return src1;
}

const void * ggml_cuda_convert_lookup(const ggml_backend_cuda_context & ctx, const ggml_tensor * src1, const ggml_type type) {
    if (ctx.curr_stream_no != 0 || !ggml_is_contiguous(src1)) {
        return nullptr;
    }

    const ggml_tensor * producer = ggml_cuda_convert_producer(src1);
    const ggml_tensor * scratch  = ggml_cuda_convert_scratch(producer);
    if (scratch == nullptr || producer->type != src1->type || producer->data != src1->data ||
            ggml_nelements(producer) != ggml_nelements(src1) || producer->ne[0] != src1->ne[0]) {
        return nullptr;
    }

    // written in the current graph_compute call, for all rows of src1
    if (ggml_get_op_params_i32(scratch, GGML_CUDA_CONVERT_PARAM_NROWS) != ggml_nrows(src1) ||
            ggml_get_op_params_i32(scratch, GGML_CUDA_CONVERT_PARAM_TYPE) != type) {
        return nullptr;
    }

    return scratch->data;
}

// A fused kernel at node j can write the dst of later nodes (bias, GLU, shared expert) while it reads src1.
// Keep the scratch alive over the nodes that depend on j, so those dsts do not overlap it.
static int ggml_cuda_convert_chain_end(const ggml_cgraph * cgraph, int j) {
    constexpr int horizon = 8;

    const ggml_tensor * chain[horizon + 1] = { cgraph->nodes[j] };
    int n_chain = 1;
    int end     = j;

    for (int k = j + 1; k < cgraph->n_nodes && k <= j + horizon; ++k) {
        const ggml_tensor * node = cgraph->nodes[k];
        bool depends = false;
        for (int s = 0; s < GGML_MAX_SRC && !depends; ++s) {
            for (int c = 0; c < n_chain && !depends; ++c) {
                depends = node->src[s] != nullptr && (node->src[s] == chain[c] || node->src[s]->view_src == chain[c]);
            }
        }
        if (depends) {
            chain[n_chain++] = node;
            end = k;
        }
    }

    return end;
}

void ggml_cuda_convert_add_scratch(ggml_cgraph * cgraph, ggml_backend_graph_optimize_params * params) {
    static const bool enabled = [] {
        const char * env = getenv("GGML_CUDA_CONVERT_SCRATCH");
        return env == nullptr || atoi(env) != 0;
    }();

    // producers: the MUL of a fused RMS_NORM -> MUL, it writes q8_1 rows for MMVQ
    struct producer_info {
        int norm; // the RMS_NORM, the MUL is norm + 1
        int last; // the last node that may read the converted rows, -1 if none
        int dense; // direct dense projections
    };
    std::unordered_map<const ggml_tensor *, producer_info> producers;

    for (int i = 0; i + 1 < cgraph->n_nodes; ++i) {
        ggml_tensor * node = cgraph->nodes[i];
        ggml_tensor * mul  = cgraph->nodes[i + 1];
        if (node->op != GGML_OP_RMS_NORM || mul->op != GGML_OP_MUL || (mul->src[0] != node && mul->src[1] != node)) {
            continue;
        }
        // a link left from an earlier split of the same graph
        mul->extra = nullptr;

        // only checks that do not depend on the batch size, the norm kernel checks the rest
        const int64_t ne0 = mul->ne[0];
        if (!enabled || (mul->type != GGML_TYPE_F32 && mul->type != GGML_TYPE_BF16) || ne0 <= 0 || ne0 % QK8_1 != 0 || ne0 > 4*4096) {
            continue;
        }
        producers[mul] = { i, -1, 0 };
    }

    if (producers.empty()) {
        return;
    }

    for (int j = 0; j < cgraph->n_nodes; ++j) {
        const ggml_tensor * node = cgraph->nodes[j];
        if (node->op != GGML_OP_MUL_MAT && node->op != GGML_OP_MUL_MAT_ID) {
            continue;
        }
        const ggml_tensor * src0 = node->src[0];
        const ggml_tensor * src1 = node->src[1];
        if (!ggml_cuda_mmvq_supported(src0->type) || !ggml_is_contiguous(src1)) {
            continue;
        }
        auto it = producers.find(ggml_cuda_convert_producer(src1));
        if (it != producers.end() && j > it->second.norm + 1 && it->first->ne[0] == src1->ne[0]) {
            it->second.last = std::max(it->second.last, ggml_cuda_convert_chain_end(cgraph, j));
            if (node->op == GGML_OP_MUL_MAT && src1 == it->first && ggml_is_matrix(src1)) {
                // A fused gate and up already share one pack.
                const ggml_tensor * next = j + 1 < cgraph->n_nodes ? cgraph->nodes[j + 1] : nullptr;
                if (!next || next->op != GGML_OP_GLU || (next->src[0] != node && next->src[1] != node)) {
                    ++it->second.dense;
                }
            }
        }
    }

    for (auto & [producer, info] : producers) {
        if (info.last < 0) {
            continue;
        }
        const int64_t ne0_padded = GGML_PAD(producer->ne[0], MATRIX_ROW_PADDING);
        const size_t  row_bytes  = ne0_padded/QK8_1 * sizeof(block_q8_1);
        size_t nbytes = MMVQ_MAX_BATCH_SIZE * row_bytes;

        // Only direct matmul readers in this split. MMQ reads up to one extra tile rounded to a load chunk.
        if (info.dense > 1 && ggml_node_has_n_uses(cgraph, info.norm + 1, info.dense) &&
                producer->ne[1] > MMVQ_MAX_BATCH_SIZE && producer->ne[1] <= INT32_MAX) {
            constexpr size_t padding = 128*sizeof(block_q8_1_mmq) + 512*sizeof(int);
            nbytes = producer->ne[1]*row_bytes + padding;
        }

        // a residual ADD right before the norm can be fused too, then its inputs must not share memory with the scratch or the MUL
        int first = info.norm;
        ggml_tensor * add = info.norm > 0 ? cgraph->nodes[info.norm - 1] : nullptr;
        if (add != nullptr && add->op == GGML_OP_ADD && cgraph->nodes[info.norm]->src[0] == add && add->type == GGML_TYPE_F32 &&
                ggml_are_same_shape(add->src[0], add) && ggml_are_same_shape(add->src[1], add)) {
            first = info.norm - 1;
        }

        ggml_tensor * scratch = params->add_scratch(params->user_data, nbytes, cgraph->nodes[first], cgraph->nodes[info.last]);
        const_cast<ggml_tensor *>(producer)->extra = scratch;
        scratch->extra = const_cast<ggml_tensor *>(producer);
    }
}
