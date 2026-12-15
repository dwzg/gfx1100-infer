#include "qwen4.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstring>
#include <numeric>
#include <stdexcept>

#include "quant.h"
#include "threads.h"

namespace gfx {

namespace {

inline float dot(const float *a, const float *b, size_t n) {
    float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    size_t i = 0;
    for (; i + 8 <= n; i += 8)
        for (int k = 0; k < 8; k++) acc[k] += a[i + k] * b[i + k];
    float s = ((acc[0] + acc[4]) + (acc[1] + acc[5])) + ((acc[2] + acc[6]) + (acc[3] + acc[7]));
    for (; i < n; i++) s += a[i] * b[i];
    return s;
}
inline float silu(float x) { return x / (1.0f + std::exp(-x)); }
inline float sigmoid(float x) { return 1.0f / (1.0f + std::exp(-x)); }
inline float softplus(float x) { return x > 20.0f ? x : std::log1p(std::exp(x)); }

struct Finder {
    const GGUF &g;
    const TensorInfo *get(const std::string &name, bool required = true) const {
        const TensorInfo *t = g.tensor(name);
        if (!t && required) throw std::runtime_error("model is missing tensor " + name);
        return t;
    }
    // The dimensions, ignoring trailing ones of size 1 on either side.
    static void expect(const TensorInfo *t, std::vector<uint64_t> want) {
        if (!t) return;
        std::vector<uint64_t> have = t->dims;
        while (have.size() > 1 && have.back() == 1) have.pop_back();
        while (want.size() > 1 && want.back() == 1) want.pop_back();
        if (have == want) return;
        auto str = [](const std::vector<uint64_t> &v) {
            std::string s = "[";
            for (size_t i = 0; i < v.size(); i++) s += (i ? ", " : "") + std::to_string(v[i]);
            return s + "]";
        };
        throw std::runtime_error("tensor " + t->name + " has shape " + str(t->dims) + ", expected " + str(want));
    }
    // For the tensors llama.cpp loads with TENSOR_ALLOW_RESHAPE: only the element count matters.
    static void expect_elems(const TensorInfo *t, uint64_t n) {
        if (t && t->nelems != n)
            throw std::runtime_error("tensor " + t->name + " has " + std::to_string(t->nelems) + " elements, expected " + std::to_string(n));
    }
};

// A key that is either one number for every layer or an array with one per layer.
std::vector<int64_t> per_layer(const GGUF &g, const std::string &key, int n, int64_t def) {
    std::vector<int64_t> v(n, def);
    const MetaValue *m = g.find(key);
    if (!m) return v;
    if (m->type == M_ARR) {
        if (m->elem_type == M_STR || m->count < (uint64_t)n) throw std::runtime_error(key + " has fewer entries than the model has layers");
        for (int i = 0; i < n; i++) v[i] = m->arr_int(i);
    } else if (m->is_int()) std::fill(v.begin(), v.end(), m->as_int());
    else throw std::runtime_error(key + " is not a number");
    return v;
}

std::vector<uint64_t> u64_array(const GGUF &g, const std::string &key, size_t n_min) {
    const MetaValue *m = g.find(key);
    if (!m || m->type != M_ARR || m->elem_type == M_STR || m->elem_type == M_F32 || m->elem_type == M_F64)
        throw std::runtime_error("model metadata lacks the integer array " + key);
    if (m->count < n_min) throw std::runtime_error(key + " has " + std::to_string(m->count) + " entries, at least " + std::to_string(n_min) + " are needed");
    std::vector<uint64_t> v(m->count);
    for (uint64_t i = 0; i < m->count; i++) v[i] = (uint64_t)m->arr_int(i);
    return v;
}

}  // namespace

bool is_qwen4(const GGUF &g) { return g.architecture == "qwen4exp"; }

Qwen4Desc describe_qwen4(const GGUF &g) {
    Qwen4Desc d;
    d.name = g.get_str("general.name");
    auto key = [&](const char *s) { return g.arch_key(s); };
    auto need = [&](const char *s) -> int64_t {
        const MetaValue *v = g.find(key(s));
        if (!v || !v->is_int()) throw std::runtime_error("model metadata lacks " + key(s));
        return v->as_int();
    };
    d.n_embd = (int)need("embedding_length");
    const int n_block = (int)need("block_count");
    // Blocks past the trunk are the multi-token-prediction head, which this engine does not run.
    d.n_layer = n_block - (int)g.get_int(key("nextn_predict_layers"), 0);
    d.n_head = (int)need("attention.head_count");
    d.n_head_kv = (int)g.get_int(key("attention.head_count_kv"), d.n_head);
    d.n_ctx_train = (int)g.get_int(key("context_length"), 0);
    if (d.n_embd <= 0 || d.n_layer <= 0 || d.n_head <= 0 || d.n_head_kv <= 0 || d.n_head % d.n_head_kv)
        throw std::runtime_error("model metadata is incomplete or inconsistent");
    d.head_dim = (int)g.get_int(key("attention.key_length"), d.n_embd / d.n_head);
    if (g.get_int(key("attention.value_length"), d.head_dim) != d.head_dim) throw std::runtime_error("key and value head sizes differ; not supported");
    d.norm_eps = (float)g.get_float(key("attention.layer_norm_rms_epsilon"), 1e-6);
    d.rope_base = (float)g.get_float(key("rope.freq_base"), 10000.0);
    d.rope_dim = (int)g.get_int(key("rope.dimension_count"), d.head_dim);
    if (const MetaValue *v = g.find(key("rope.dimension_sections")); v && v->type == M_ARR && v->count >= 3)
        for (int i = 0; i < 3; i++) d.rope_sections[i] = (int)v->arr_int(i);
    if (d.rope_sections[0] < 0 || d.rope_sections[1] < 0 || d.rope_sections[2] < 0 ||
        d.rope_sections[0] + d.rope_sections[1] + d.rope_sections[2] > d.rope_dim / 2)
        throw std::runtime_error("rotary sections larger than the rotated dimensions");
    if (g.get_float(key("rope.scaling.factor"), 1.0) != 1.0 && g.get_str(key("rope.scaling.type")) == "yarn")
        throw std::runtime_error("YaRN-scaled position encoding is not supported yet");

    d.dn_head_dim = (int)need("ssm.state_size");
    d.dn_k_heads = (int)need("ssm.group_count");
    d.dn_v_heads = (int)need("ssm.time_step_rank");
    d.dn_conv = (int)need("ssm.conv_kernel");
    if (d.dn_head_dim <= 0 || d.dn_k_heads <= 0 || d.dn_v_heads <= 0 || d.dn_conv <= 1 || d.dn_v_heads % d.dn_k_heads)
        throw std::runtime_error("model metadata for the linear-attention layers is incomplete");
    if (g.get_int(key("ssm.inner_size"), d.dn_value_dim()) != d.dn_value_dim()) throw std::runtime_error("unexpected linear-attention inner size");

    d.n_stream = (int)need("hyper_connection.count");
    d.mix_rank = (int)need("hyper_connection.low_rank");
    if (d.n_stream <= 1 || d.mix_rank <= 0) throw std::runtime_error("the residual-stream metadata is out of range");

    d.idx_heads = (int)g.get_int(key("attention.indexer.head_count"), 0);
    d.idx_dim = (int)g.get_int(key("attention.indexer.key_length"), 0);
    d.idx_top_k = (int)g.get_int(key("attention.indexer.top_k"), 0);

    d.n_expert = (int)g.get_int(key("expert_count"), 0);
    d.n_expert_used = (int)g.get_int(key("expert_used_count"), 0);
    d.n_ff = (int)g.get_int(key("feed_forward_length"), 0);
    d.n_ff_exp = (int)g.get_int(key("expert_feed_forward_length"), 0);
    if (d.n_ff_exp == 0 && d.n_expert_used > 0) d.n_ff_exp = d.n_ff / d.n_expert_used;
    d.n_ff_shexp = (int)g.get_int(key("expert_shared_feed_forward_length"), d.n_ff);
    d.expert_scale = (float)g.get_float(key("expert_weights_scale"), 0.0);
    if (d.n_expert > 0 && (d.n_expert_used <= 0 || d.n_expert_used > d.n_expert || d.n_ff_exp <= 0))
        throw std::runtime_error("the mixture-of-experts metadata is incomplete");

    // Which layers are delta-net layers: a list, or every layer but each full_attention_interval-th.
    std::vector<int64_t> recurrent(n_block, 0);
    if (g.find(key("attention.recurrent_layers"))) recurrent = per_layer(g, key("attention.recurrent_layers"), n_block, 0);
    else {
        const int64_t interval = g.get_int(key("full_attention_interval"), 4);
        if (interval <= 0) throw std::runtime_error("full_attention_interval must be positive");
        for (int i = 0; i < n_block; i++) recurrent[i] = i < d.n_layer && (i + 1) % interval != 0;
    }
    const std::vector<int64_t> compress = per_layer(g, key("attention.compress_ratios"), n_block, 0);

    // The n-gram embedding.
    if (const MetaValue *pl = g.find(key("ple.layers")); pl && pl->type == M_ARR && pl->count > 0) {
        if (pl->count != 1) throw std::runtime_error("only one n-gram embedding layer is supported");
        d.ple_layer = (int)pl->arr_int(0);
        if (d.ple_layer < 0 || d.ple_layer >= d.n_layer) throw std::runtime_error("the n-gram embedding layer is out of range");
        d.ple_ngram = (int)need("ple.ngram_size");
        d.ple_per_ngram = (int)need("ple.heads_per_ngram");
        d.ple_conv = (int)need("ple.conv_kernel");
        d.ple_eos = (int32_t)need("ple.eos_token_id");
        // llama.cpp's converter writes the id an image token is hashed as; without it, end of text (as llama.cpp does)
        d.image_token = (int32_t)g.get_int(key("ple.image_token_id"), d.ple_eos);
        d.ple_head_dim = (int)need("embedding_length_per_layer_input");
        if (d.ple_ngram < 2 || d.ple_ngram > 8 || d.ple_per_ngram <= 0 || d.ple_conv <= 0 || d.ple_head_dim <= 0)
            throw std::runtime_error("the n-gram embedding metadata is out of range");
        d.ple_mult = u64_array(g, key("ple.layer_multipliers"), d.ple_ngram);
        d.ple_offset = u64_array(g, key("ple.head_offsets"), d.ple_heads());
        d.ple_vocab = u64_array(g, key("ple.head_vocab_sizes"), d.ple_heads());
        if (!recurrent[d.ple_layer]) throw std::runtime_error("the n-gram embedding layer is not a linear-attention layer");
    }

    Finder f{g};
    const uint64_t n = d.n_embd, hc = d.n_stream, hc_dim = hc * n, rank = d.mix_rank;
    d.tok_embd = f.get("token_embd.weight");
    d.n_vocab = (int)d.tok_embd->dim(1);
    Finder::expect(d.tok_embd, {n, (uint64_t)d.n_vocab});
    d.output = f.get("output.weight", false);
    if (!d.output) d.output = d.tok_embd;
    Finder::expect(d.output, {n, (uint64_t)d.n_vocab});

    auto mixer = [&](const std::string &p, bool with_inject) {
        Qwen4Mixer m;
        m.norm = f.get(p + "_norm.weight");
        Finder::expect_elems(m.norm, hc_dim);
        m.up = f.get(p + "_up.weight");
        Finder::expect(m.up, {rank, hc_dim});
        if (with_inject) m.down_inject = f.get(p + "_down_inject.weight", false);
        if (m.down_inject) Finder::expect(m.down_inject, {hc_dim, rank + hc});
        else {
            m.down = f.get(p + "_down.weight");
            Finder::expect(m.down, {hc_dim, rank});
            if (with_inject) {
                m.inject = f.get(p + "_inject.weight");
                Finder::expect(m.inject, {hc_dim, hc});
            }
        }
        return m;
    };
    d.head_mix = mixer("output_hc", false);

    if (d.ple_layer >= 0) {
        d.ple_table = f.get("per_layer_token_embd.weight");
        uint64_t rows = 0;
        for (int h = 0; h < d.ple_heads(); h++) {
            if (d.ple_vocab[h] == 0) throw std::runtime_error("an n-gram head has an empty range");
            rows = std::max(rows, d.ple_offset[h] + d.ple_vocab[h]);
        }
        if (d.ple_table->dim(0) != (uint64_t)d.ple_head_dim || d.ple_table->dim(1) < rows)
            throw std::runtime_error("the n-gram table has " + std::to_string(d.ple_table->dim(1)) + " rows of " + std::to_string(d.ple_table->dim(0)) +
                                     ", the metadata needs " + std::to_string(rows) + " of " + std::to_string(d.ple_head_dim));
        const TypeInfo *ti = type_info(d.ple_table->type);
        if (!ti || !ti->decodable || d.ple_head_dim % ti->block_elems) throw std::runtime_error("the n-gram table's encoding cannot be read row by row");
        if (const TensorInfo *s = f.get("per_layer_token_embd.scale", false)) {
            if (s->type != T_F32 || s->nelems != 1 || !s->data) throw std::runtime_error("per_layer_token_embd.scale must be one F32 value");
            memcpy(&d.ple_scale, s->data, 4);
        }
        if ((uint64_t)d.ple_head_dim * d.ple_heads() != n)
            throw std::runtime_error("the n-gram embedding's width (" + std::to_string(d.ple_head_dim * d.ple_heads()) + ") is not the model's");
    }

    const uint64_t hd = d.head_dim, q_out = hd * d.n_head * 2, kv_out = hd * d.n_head_kv;
    const uint64_t conv_dim = d.dn_conv_dim(), vdim = d.dn_value_dim(), nv = d.dn_v_heads;
    d.layers.resize(d.n_layer);
    // The prediction block is a layer like the others (an attention layer whatever the pattern
    // says), followed by its own tensors.
    d.has_mtp = n_block == d.n_layer + 1 && f.get("blk." + std::to_string(d.n_layer) + ".nextn.eh_proj.weight", false);
    for (int il = 0; il < d.n_layer + (d.has_mtp ? 1 : 0); il++) {
        Qwen4Layer &l = il < d.n_layer ? d.layers[il] : d.mtp;
        const std::string p = "blk." + std::to_string(il) + ".";
        l.recurrent = il < d.n_layer && recurrent[il] != 0;
        l.ple = il == d.ple_layer;
        l.attn_mix = mixer(p + "hc_attn", true);
        l.ffn_mix = mixer(p + "hc_ffn", true);
        if (!l.recurrent) {
            l.wqkv = f.get(p + "attn_qkv.weight", false);
            if (l.wqkv) Finder::expect(l.wqkv, {n, q_out + 2 * kv_out});
            else {
                l.wq = f.get(p + "attn_q.weight");
                l.wk = f.get(p + "attn_k.weight");
                l.wv = f.get(p + "attn_v.weight");
                Finder::expect(l.wq, {n, q_out});   // per head: the query, then its gate
                Finder::expect(l.wk, {n, kv_out});
                Finder::expect(l.wv, {n, kv_out});
            }
            if (f.get(p + "attn_qkv.bias", false) || f.get(p + "attn_q.bias", false))
                throw std::runtime_error("attention biases are not expected in this model");
            l.wo = f.get(p + "attn_output.weight");
            Finder::expect(l.wo, {hd * d.n_head, n});
            l.q_norm = f.get(p + "attn_q_norm.weight");
            l.k_norm = f.get(p + "attn_k_norm.weight");
            Finder::expect(l.q_norm, {hd});
            Finder::expect(l.k_norm, {hd});
            l.idx_q = f.get(p + "indexer.q_proj.weight", false);
            if (l.idx_q && d.idx_dim > 0 && compress[il] > 0) {
                l.compress = (int)compress[il];
                l.idx_k = f.get(p + "indexer.k_proj.weight");
                l.idx_q_norm = f.get(p + "indexer.q_norm.weight");
                l.idx_k_norm = f.get(p + "indexer.k_norm.weight");
                Finder::expect(l.idx_q, {n, (uint64_t)d.idx_heads * d.idx_dim});
                Finder::expect(l.idx_k, {n, (uint64_t)d.idx_dim});
                Finder::expect(l.idx_q_norm, {(uint64_t)d.idx_dim});
                Finder::expect(l.idx_k_norm, {(uint64_t)d.idx_dim});
                if (l.compress < 2 || d.idx_top_k % l.compress || d.idx_heads <= 0 || d.rope_dim > d.idx_dim)
                    throw std::runtime_error("the sparse-attention metadata is out of range");
            }
        } else {
            l.dn_qkvz = f.get(p + "attn_qkv_gate.weight", false);
            if (l.dn_qkvz) Finder::expect(l.dn_qkvz, {n, conv_dim + vdim});
            else {
                l.dn_qkv = f.get(p + "attn_qkv.weight");
                l.dn_z = f.get(p + "attn_gate.weight");
                Finder::expect(l.dn_qkv, {n, conv_dim});
                Finder::expect(l.dn_z, {n, vdim});
            }
            l.dn_beta_alpha = f.get(p + "ssm_beta_alpha.weight", false);
            if (l.dn_beta_alpha) Finder::expect(l.dn_beta_alpha, {n, 2 * nv});
            else {
                l.dn_beta = f.get(p + "ssm_beta.weight");
                l.dn_alpha = f.get(p + "ssm_alpha.weight");
                Finder::expect(l.dn_beta, {n, nv});
                Finder::expect(l.dn_alpha, {n, nv});
            }
            l.conv = f.get(p + "ssm_conv1d.weight");
            l.dt_bias = f.get(p + "ssm_dt.bias");
            l.ssm_a = f.get(p + "ssm_a");
            l.ssm_norm = f.get(p + "ssm_norm.weight");
            l.ssm_out = f.get(p + "ssm_out.weight");
            Finder::expect(l.conv, {(uint64_t)d.dn_conv, conv_dim});
            Finder::expect(l.dt_bias, {nv});
            Finder::expect(l.ssm_a, {nv});
            Finder::expect(l.ssm_norm, {(uint64_t)d.dn_head_dim});
            Finder::expect(l.ssm_out, {vdim, n});
        }
        if (l.ple) {
            l.ple_key = f.get(p + "ple_key.weight");
            l.ple_value = f.get(p + "ple_value.weight");
            l.ple_norm_key = f.get(p + "ple_norm_key.weight");
            l.ple_norm_query = f.get(p + "ple_norm_query.weight");
            l.ple_norm_conv = f.get(p + "ple_norm_conv.weight");
            l.ple_conv = f.get(p + "ple_conv1d.weight");
            Finder::expect(l.ple_key, {n, hc_dim});
            Finder::expect(l.ple_value, {n, n});
            Finder::expect_elems(l.ple_norm_key, hc_dim);
            Finder::expect_elems(l.ple_norm_query, hc_dim);
            Finder::expect_elems(l.ple_norm_conv, hc_dim);
            Finder::expect_elems(l.ple_conv, (uint64_t)d.ple_conv * hc_dim);
        }
        if (d.n_expert == 0) {
            l.ffn_gate = f.get(p + "ffn_gate.weight");
            l.ffn_up = f.get(p + "ffn_up.weight");
            l.ffn_down = f.get(p + "ffn_down.weight");
            if (d.n_ff <= 0) d.n_ff = (int)l.ffn_gate->dim(1);
            Finder::expect(l.ffn_gate, {n, (uint64_t)d.n_ff});
            Finder::expect(l.ffn_up, {n, (uint64_t)d.n_ff});
            Finder::expect(l.ffn_down, {(uint64_t)d.n_ff, n});
            continue;
        }
        const uint64_t ne = d.n_expert, ff = d.n_ff_exp, sff = d.n_ff_shexp;
        l.router = f.get(p + "ffn_gate_inp.weight");
        Finder::expect(l.router, {n, ne});
        l.gate_up_exps = f.get(p + "ffn_gate_up_exps.weight", false);
        if (l.gate_up_exps) Finder::expect(l.gate_up_exps, {n, 2 * ff, ne});
        else {
            l.gate_exps = f.get(p + "ffn_gate_exps.weight");
            l.up_exps = f.get(p + "ffn_up_exps.weight");
            Finder::expect(l.gate_exps, {n, ff, ne});
            Finder::expect(l.up_exps, {n, ff, ne});
        }
        l.down_exps = f.get(p + "ffn_down_exps.weight");
        Finder::expect(l.down_exps, {ff, n, ne});
        l.shexp_up = f.get(p + "ffn_up_shexp.weight", false);
        if (l.shexp_up) {
            l.shexp_gate_inp = f.get(p + "ffn_gate_inp_shexp.weight");
            l.shexp_gate = f.get(p + "ffn_gate_shexp.weight");
            l.shexp_down = f.get(p + "ffn_down_shexp.weight");
            Finder::expect(l.shexp_gate_inp, {n});
            Finder::expect(l.shexp_gate, {n, sff});
            Finder::expect(l.shexp_up, {n, sff});
            Finder::expect(l.shexp_down, {sff, n});
        }
    }
    if (d.has_mtp) {
        const std::string p = "blk." + std::to_string(d.n_layer) + ".nextn.";
        d.mtp_eh_proj = f.get(p + "eh_proj.weight");
        d.mtp_enorm = f.get(p + "enorm.weight");
        d.mtp_hnorm = f.get(p + "hnorm.weight");
        Finder::expect(d.mtp_eh_proj, {2 * n, n});
        Finder::expect_elems(d.mtp_enorm, n);
        Finder::expect_elems(d.mtp_hnorm, hc_dim);
        d.mtp_head_mix = mixer(p + "hc_head", false);
        if (d.mtp.recurrent || d.mtp.ple) throw std::runtime_error("the prediction block is expected to be an attention layer");
    }
    if (d.rope_dim > d.head_dim || d.rope_dim % 2) throw std::runtime_error("unexpected rotary dimension count");
    return d;
}

void qwen4_ngram_rows(const Qwen4Desc &d, int32_t token, const int32_t *prev, int n_prev, uint32_t *rows) {
    // The window: the token, then the ones before it. A missing one (before the start of the text)
    // and an end-of-text token both read as end-of-text, and so does everything before them.
    uint64_t ctx[8];
    ctx[0] = (uint64_t)token;
    bool cut = false;
    for (int s = 1; s < d.ple_ngram; s++) {
        const int32_t t = cut || s - 1 >= n_prev ? -1 : prev[s - 1];
        cut = cut || t < 0 || t == d.ple_eos;
        ctx[s] = cut ? (uint64_t)d.ple_eos : (uint64_t)t;
    }
    for (int k = 2; k <= d.ple_ngram; k++) {
        uint64_t mixed = ctx[0] * d.ple_mult[0];
        for (int j = 1; j < k; j++) mixed ^= ctx[j] * d.ple_mult[j];
        for (int g = 0; g < d.ple_per_ngram; g++) {
            const int h = (k - 2) * d.ple_per_ngram + g;
            rows[h] = (uint32_t)(mixed % d.ple_vocab[h] + d.ple_offset[h]);
        }
    }
}

Qwen4Ref::Qwen4Ref(const GGUF &g, const Qwen4Desc &desc, int n_ctx, int n_threads) : d_(desc), n_ctx_(n_ctx) {
    pool_ = std::make_unique<ThreadPool>(n_threads < 1 ? 1 : n_threads);
    int n_attn = 0, n_rec = 0;
    for (const auto &l : d_.layers) slot_.push_back(l.recurrent ? n_rec++ : n_attn++);
    const size_t kv = (size_t)n_ctx_ * d_.n_head_kv * d_.head_dim;
    k_cache_.assign(n_attn, Vec(kv));
    v_cache_.assign(n_attn, Vec(kv));
    idx_raw_.assign(n_attn, Vec());
    idx_pooled_.assign(n_attn, Vec());
    for (int il = 0; il < d_.n_layer; il++)
        if (const Qwen4Layer &l = d_.layers[il]; !l.recurrent && l.compress > 0) {
            idx_raw_[slot_[il]].assign((size_t)n_ctx_ * d_.idx_dim, 0.0f);
            idx_pooled_[slot_[il]].assign((size_t)(n_ctx_ / l.compress + 1) * d_.idx_dim, 0.0f);
        }
    dn_state_.assign(n_rec, Vec((size_t)d_.dn_v_heads * d_.dn_head_dim * d_.dn_head_dim));
    dn_conv_.assign(n_rec, Vec((size_t)(d_.dn_conv - 1) * d_.dn_conv_dim()));
    if (d_.ple_layer >= 0) ple_hist_.assign((size_t)(d_.ple_conv - 1) * d_.ple_ngram * d_.n_embd * d_.n_stream, 0.0f);
    experts_.resize(d_.n_layer + 1);
    res_.resize((size_t)d_.n_stream * d_.n_embd);
    logits_.resize(d_.n_vocab);
    (void)g;
}
Qwen4Ref::~Qwen4Ref() = default;

void Qwen4Ref::reset() {
    n_past_ = 0;
    mtp_past_ = 0;
    tokens_.clear();
    rpos_.clear();
    for (Vec &s : dn_state_) std::fill(s.begin(), s.end(), 0.0f);
    for (Vec &s : dn_conv_) std::fill(s.begin(), s.end(), 0.0f);
    std::fill(ple_hist_.begin(), ple_hist_.end(), 0.0f);
}

const float *Qwen4Ref::full(const TensorInfo *t) {
    auto it = decoded_.find(t);
    if (it != decoded_.end()) return it->second.data();
    Vec v(t->nelems);
    if (!dequantize(t->type, t->data, v.data(), t->nelems)) throw std::runtime_error("no decoder for tensor " + t->name);
    return decoded_.emplace(t, std::move(v)).first->second.data();
}

// y = W[row0 .. row0 + rows) x, decoding the rows as it goes.
void Qwen4Ref::matvec(const TensorInfo *w, const float *x, float *y, uint64_t row0, uint64_t rows) {
    const uint64_t n_in = w->dim(0);
    if (rows == 0) rows = w->nelems / n_in;
    const TypeInfo *ti = type_info(w->type);
    if (!ti || n_in % ti->block_elems) throw std::runtime_error("tensor " + w->name + ": rows are not block aligned");
    const uint64_t row_bytes = n_in / ti->block_elems * ti->block_bytes, chunk = 32;
    std::atomic<bool> failed{false};
    pool_->run((rows + chunk - 1) / chunk, [&](size_t c) {
        thread_local std::vector<float> buf;
        const uint64_t r0 = c * chunk, n = std::min(chunk, rows - r0);
        buf.resize(n * n_in);
        if (!dequantize(w->type, w->data + (row0 + r0) * row_bytes, buf.data(), n * n_in)) {
            failed = true;
            return;
        }
        for (uint64_t r = 0; r < n; r++) y[r0 + r] = dot(buf.data() + r * n_in, x, n_in);
    });
    if (failed) throw std::runtime_error("no decoder for tensor " + w->name);
}

// RMS normalisation of `groups` consecutive spans of n elements; w holds n weights per group (or
// is null).
void Qwen4Ref::rms_norm(const float *x, const float *w, float *y, int n, int groups) {
    for (int k = 0; k < groups; k++, x += n, y += n, w = w ? w + n : nullptr) {
        double ss = 0;
        for (int i = 0; i < n; i++) ss += (double)x[i] * x[i];
        const float scale = 1.0f / std::sqrt((float)(ss / n) + d_.norm_eps);
        for (int i = 0; i < n; i++) y[i] = x[i] * scale * (w ? w[i] : 1.0f);
    }
}

// Rotary position encoding of the leading rope_dim dimensions of each head, pairs (i, i + half).
// The model's encoding is multimodal (interleaved M-RoPE): a pair takes the time, the row or the
// column of the position (rope_component), which for text are the same number.
void Qwen4Ref::rope(float *x, int n_heads, int stride, RopePos pos) const {
    const int nd = d_.rope_dim, half = nd / 2;
    const int32_t p3[3] = {pos.t, pos.h, pos.w};
    for (int h = 0; h < n_heads; h++, x += stride)
        for (int i = 0; i < half; i++) {
            const double theta = (double)p3[rope_component(d_.rope_sections, i)] * std::pow((double)d_.rope_base, -2.0 * i / nd);
            const float c = (float)std::cos(theta), s = (float)std::sin(theta);
            const float x0 = x[i], x1 = x[i + half];
            x[i] = x0 * c - x1 * s;
            x[i + half] = x0 * s + x1 * c;
        }
}

// The input of a block: each stream normalised, gated by a low-rank function of all of them, and
// averaged. `inject` gets the weights (2 sigmoid) with which the block's output is added back.
Qwen4Ref::Vec Qwen4Ref::mix(const Vec &res, const Qwen4Mixer &m, Vec *inject) {
    const int n = d_.n_embd, hc = d_.n_stream, r = d_.mix_rank;
    Vec xn(res.size()), lo(r + hc), gate(res.size()), out(n, 0.0f);
    rms_norm(res.data(), full(m.norm), xn.data(), n, hc);
    if (m.down_inject) matvec(m.down_inject, xn.data(), lo.data());
    else {
        matvec(m.down, xn.data(), lo.data());
        if (inject) matvec(m.inject, xn.data(), lo.data() + r);
    }
    for (float &v : lo) v /= (float)hc;
    if (inject) {
        inject->resize(hc);
        for (int s = 0; s < hc; s++) (*inject)[s] = 2.0f * sigmoid(lo[r + s]);
    }
    for (int i = 0; i < r; i++) lo[i] = silu(lo[i]);
    matvec(m.up, lo.data(), gate.data());
    for (int s = 0; s < hc; s++)
        for (int i = 0; i < n; i++) out[i] += xn[(size_t)s * n + i] * sigmoid(gate[(size_t)s * n + i]);
    for (float &v : out) v /= (float)hc;
    return out;
}

// The n-gram embedding, added to the streams before the layer's own blocks.
void Qwen4Ref::ngram(int il, Vec &res, int32_t token) {
    const Qwen4Layer &l = d_.layers[il];
    const int n = d_.n_embd, hc = d_.n_stream, nh = d_.ple_heads(), hd = d_.ple_head_dim;
    const size_t hc_dim = (size_t)n * hc;
    int32_t prev[8];
    const int n_prev = std::min(d_.ple_ngram - 1, (int)tokens_.size());
    // an image token is hashed as <|image_pad|>
    auto id = [&](int32_t t) { return is_media(t) ? d_.image_token : t; };
    for (int s = 0; s < n_prev; s++) prev[s] = id(tokens_[tokens_.size() - 1 - s]);
    std::vector<uint32_t> rows(nh);
    qwen4_ngram_rows(d_, id(token), prev, n_prev, rows.data());

    const TypeInfo *ti = type_info(d_.ple_table->type);
    const size_t row_bytes = (size_t)hd / ti->block_elems * ti->block_bytes;
    Vec emb((size_t)nh * hd);
    for (int h = 0; h < nh; h++)
        if (!dequantize(d_.ple_table->type, d_.ple_table->data + rows[h] * row_bytes, emb.data() + (size_t)h * hd, hd))
            throw std::runtime_error("no decoder for the n-gram table");
    if (d_.ple_scale != 1.0f)
        for (float &v : emb) v *= d_.ple_scale;

    Vec key(hc_dim), value(n), query(hc_dim), gated(hc_dim), normed(hc_dim);
    matvec(l.ple_key, emb.data(), key.data());
    matvec(l.ple_value, emb.data(), value.data());
    rms_norm(key.data(), full(l.ple_norm_key), key.data(), n, hc);
    rms_norm(res.data(), full(l.ple_norm_query), query.data(), n, hc);
    for (int s = 0; s < hc; s++) {
        // a signed square root of the scaled dot product, then a sigmoid
        const float sc = dot(&key[(size_t)s * n], &query[(size_t)s * n], n) / std::sqrt((float)n);
        const float sg = sc > 0 ? 1.0f : sc < 0 ? -1.0f : 0.0f;
        const float gate = sigmoid(sg * std::sqrt(std::max(std::fabs(sc), 1e-6f)));
        for (int i = 0; i < n; i++) gated[(size_t)s * n + i] = value[i] * gate;
    }
    rms_norm(gated.data(), full(l.ple_norm_conv), normed.data(), n, hc);

    // Depthwise causal convolution over every ple_ngram-th earlier position, then SiLU.
    const int K = d_.ple_conv, dil = d_.ple_ngram, hist = (K - 1) * dil;
    const float *w = full(l.ple_conv);   // [channel][K]
    for (size_t c = 0; c < hc_dim; c++) {
        float acc = w[c * K + K - 1] * normed[c];
        for (int k = 0; k + 1 < K; k++) acc += w[c * K + k] * ple_hist_[(size_t)(hist - (K - 1 - k) * dil) * hc_dim + c];
        res[c] += gated[c] + silu(acc);
    }
    if (hist > 0) {
        std::memmove(ple_hist_.data(), ple_hist_.data() + hc_dim, (size_t)(hist - 1) * hc_dim * 4);
        std::memcpy(ple_hist_.data() + (size_t)(hist - 1) * hc_dim, normed.data(), hc_dim * 4);
    }
}

void Qwen4Ref::attention(int il, int slot, const float *h, float *out) {
    const Qwen4Layer &l = layer(il);
    const int hd = d_.head_dim, nh = d_.n_head, nkv = d_.n_head_kv, pos = n_past_;
    const size_t q_out = (size_t)nh * hd * 2, kv_out = (size_t)nkv * hd;
    Vec qkv(q_out + 2 * kv_out), q((size_t)nh * hd), gate((size_t)nh * hd);
    if (l.wqkv) matvec(l.wqkv, h, qkv.data());
    else {
        matvec(l.wq, h, qkv.data());
        matvec(l.wk, h, qkv.data() + q_out);
        matvec(l.wv, h, qkv.data() + q_out + kv_out);
    }
    for (int i = 0; i < nh; i++) {   // per head: the query, then its output gate
        memcpy(&q[(size_t)i * hd], &qkv[(size_t)i * 2 * hd], hd * 4);
        memcpy(&gate[(size_t)i * hd], &qkv[(size_t)i * 2 * hd + hd], hd * 4);
    }
    float *k = qkv.data() + q_out, *v = k + kv_out;
    for (int i = 0; i < nh; i++) rms_norm(&q[(size_t)i * hd], full(l.q_norm), &q[(size_t)i * hd], hd, 1);
    for (int i = 0; i < nkv; i++) rms_norm(k + (size_t)i * hd, full(l.k_norm), k + (size_t)i * hd, hd, 1);
    rope(q.data(), nh, hd, cur_pos_);
    rope(k, nkv, hd, cur_pos_);
    float *K = k_cache_[slot].data(), *V = v_cache_[slot].data();
    memcpy(K + (size_t)pos * kv_out, k, kv_out * 4);
    memcpy(V + (size_t)pos * kv_out, v, kv_out * 4);

    // Which positions the query sees: all of them, or in a sparse layer the members of the best
    // blocks by the indexer's score and those of its own unfinished block.
    std::vector<int> sel;
    const int kp = l.compress;
    const int n_top = kp > 0 ? d_.idx_top_k / kp : 0, n_visible = kp > 0 ? (pos + 1) / kp : 0;
    if (kp > 0) {
        const int id = d_.idx_dim, ih = d_.idx_heads;
        float *raw = idx_raw_[slot].data(), *pooled = idx_pooled_[slot].data();
        matvec(l.idx_k, h, raw + (size_t)pos * id);
        if ((pos + 1) % kp == 0) {   // a block is complete: its key is the normalised mean, rotated to its first position
            const int b = pos / kp;
            float *pk = pooled + (size_t)b * id;
            std::fill(pk, pk + id, 0.0f);
            for (int m = 0; m < kp; m++)
                for (int i = 0; i < id; i++) pk[i] += raw[(size_t)(b * kp + m) * id + i];
            for (int i = 0; i < id; i++) pk[i] /= (float)kp;
            rms_norm(pk, full(l.idx_k_norm), pk, id, 1);
            rope(pk, 1, id, b * kp < n_past_ ? rpos_[b * kp] : cur_pos_);
        }
        if (n_visible > n_top) {
            Vec qi((size_t)ih * id);
            matvec(l.idx_q, h, qi.data());
            for (int i = 0; i < ih; i++) rms_norm(&qi[(size_t)i * id], full(l.idx_q_norm), &qi[(size_t)i * id], id, 1);
            rope(qi.data(), ih, id, cur_pos_);
            Vec score(n_visible);
            const float scale = 1.0f / std::sqrt((float)id);
            pool_->run(n_visible, [&](size_t b) {
                float s = 0;
                for (int i = 0; i < ih; i++) s += std::max(0.0f, dot(&qi[(size_t)i * id], pooled + b * id, id)) * scale;
                score[b] = s;
            });
            std::vector<int> order(n_visible);
            std::iota(order.begin(), order.end(), 0);
            std::partial_sort(order.begin(), order.begin() + n_top + 1, order.end(),
                              [&](int a, int b) { return score[a] > score[b] || (score[a] == score[b] && a < b); });
            block_gap_ = std::min(block_gap_, score[order[n_top - 1]] - score[order[n_top]]);
            order.resize(n_top);
            if (!forced_blocks_of(il).empty()) {
                order = forced_blocks_of(il);
                for (int b : order)
                    if (b < 0 || b >= n_visible) throw std::runtime_error("force_blocks: a block the query cannot see");
            }
            std::sort(order.begin(), order.end());
            for (int b : order)
                for (int m = 0; m < kp; m++) sel.push_back(b * kp + m);
            for (int t = n_visible * kp; t <= pos; t++) sel.push_back(t);
        }
    }
    if (sel.empty()) {
        sel.resize(pos + 1);
        std::iota(sel.begin(), sel.end(), 0);
    }

    Vec o((size_t)nh * hd);
    const float scale = 1.0f / std::sqrt((float)hd);
    pool_->run(nh, [&](size_t i) {
        const int kvh = (int)i / (nh / nkv);
        std::vector<float> p(sel.size());
        float mx = -INFINITY, sum = 0;
        for (size_t j = 0; j < sel.size(); j++) {
            p[j] = dot(&q[i * hd], K + (size_t)sel[j] * kv_out + (size_t)kvh * hd, hd) * scale;
            mx = std::max(mx, p[j]);
        }
        for (float &x : p) sum += (x = std::exp(x - mx));
        float *oi = &o[i * hd];
        std::fill(oi, oi + hd, 0.0f);
        for (size_t j = 0; j < sel.size(); j++) {
            const float w = p[j] / sum;
            const float *vt = V + (size_t)sel[j] * kv_out + (size_t)kvh * hd;
            for (int e = 0; e < hd; e++) oi[e] += w * vt[e];
        }
        for (int e = 0; e < hd; e++) oi[e] *= sigmoid(gate[i * hd + e]);
    });
    matvec(l.wo, o.data(), out);
}

// Gated delta-net layer, as in Qwen 3.5 (see ref.cpp) but with a sigmoid output gate.
void Qwen4Ref::linear_attention(int il, int slot, const float *h, float *out) {
    const Qwen4Layer &l = d_.layers[il];
    const int S = d_.dn_head_dim, HK = d_.dn_k_heads, HV = d_.dn_v_heads, C = d_.dn_conv_dim(), KW = d_.dn_conv, kdim = d_.dn_key_dim();
    Vec mz((size_t)C + (size_t)HV * S), ba(2 * HV);
    if (l.dn_qkvz) matvec(l.dn_qkvz, h, mz.data());
    else {
        matvec(l.dn_qkv, h, mz.data());
        matvec(l.dn_z, h, mz.data() + C);
    }
    if (l.dn_beta_alpha) matvec(l.dn_beta_alpha, h, ba.data());
    else {
        matvec(l.dn_beta, h, ba.data());
        matvec(l.dn_alpha, h, ba.data() + HV);
    }
    const float *mixed = mz.data(), *z = mz.data() + C, *beta = ba.data(), *alpha = ba.data() + HV;
    const float *dt = full(l.dt_bias), *a = full(l.ssm_a), *cw = full(l.conv);

    float *hist = dn_conv_[slot].data();   // [C][KW-1], oldest first
    Vec conv(C);
    for (int c = 0; c < C; c++) {
        float s = mixed[c] * cw[(size_t)c * KW + KW - 1];
        for (int i = 0; i < KW - 1; i++) s += hist[(size_t)c * (KW - 1) + i] * cw[(size_t)c * KW + i];
        conv[c] = silu(s);
        for (int i = 0; i + 1 < KW - 1; i++) hist[(size_t)c * (KW - 1) + i] = hist[(size_t)c * (KW - 1) + i + 1];
        hist[(size_t)c * (KW - 1) + KW - 2] = mixed[c];
    }
    float *q = conv.data(), *k = q + kdim, *v = k + kdim;
    for (float *p : {q, k})
        for (int g = 0; g < HK; g++) {
            double ss = 0;
            for (int i = 0; i < S; i++) ss += (double)p[g * S + i] * p[g * S + i];
            const float sc = 1.0f / std::sqrt((float)ss + d_.norm_eps);
            for (int i = 0; i < S; i++) p[g * S + i] *= sc;
        }

    Vec o((size_t)HV * S);
    float *state = dn_state_[slot].data();
    const float oscale = 1.0f / std::sqrt((float)S);
    pool_->run(HV, [&](size_t hv) {
        const float *qh = q + (hv % HK) * S, *kh = k + (hv % HK) * S, *vh = v + hv * S;
        float *M = state + hv * S * S;
        const float decay = std::exp(softplus(alpha[hv] + dt[hv]) * a[hv]), b = sigmoid(beta[hv]);
        for (int j = 0; j < S; j++) {
            float *row = M + (size_t)j * S;
            for (int i = 0; i < S; i++) row[i] *= decay;
            const float delta = (vh[j] - dot(row, kh, S)) * b;
            for (int i = 0; i < S; i++) row[i] += delta * kh[i];
            o[hv * S + j] = dot(row, qh, S) * oscale;
        }
    });
    const float *nw = full(l.ssm_norm);
    for (int hv = 0; hv < HV; hv++) rms_norm(&o[(size_t)hv * S], nw, &o[(size_t)hv * S], S, 1);
    for (size_t i = 0; i < o.size(); i++) o[i] *= sigmoid(z[i]);
    matvec(l.ssm_out, o.data(), out);
}

void Qwen4Ref::feed_forward(int il, const float *h, float *out) {
    const Qwen4Layer &l = layer(il);
    const int n = d_.n_embd;
    auto swiglu = [&](const TensorInfo *gate, const TensorInfo *up, const TensorInfo *down, int ff, float *y) {
        Vec g(ff), u(ff);
        matvec(gate, h, g.data());
        matvec(up, h, u.data());
        for (int i = 0; i < ff; i++) g[i] = silu(g[i]) * u[i];
        matvec(down, g.data(), y);
    };
    if (!l.router) {
        swiglu(l.ffn_gate, l.ffn_up, l.ffn_down, d_.n_ff, out);
        return;
    }
    // Softmax over all experts, the best n_expert_used, their weights renormalised.
    const int ne = d_.n_expert, nu = d_.n_expert_used, ff = d_.n_ff_exp;
    Vec p(ne);
    matvec(l.router, h, p.data());
    const float mx = *std::max_element(p.begin(), p.end());
    float sum = 0;
    for (float &x : p) sum += (x = std::exp(x - mx));
    for (float &x : p) x /= sum;
    std::vector<int> order(ne);
    std::iota(order.begin(), order.end(), 0);
    std::partial_sort(order.begin(), order.begin() + std::min(nu + 1, ne), order.end(), [&](int a, int b) { return p[a] > p[b] || (p[a] == p[b] && a < b); });
    if (nu < ne && p[order[nu - 1]] - p[order[nu]] < gap_) {
        gap_ = p[order[nu - 1]] - p[order[nu]];
        gap_layer_ = il;
    }
    order.resize(nu);
    if (!forced_of(il).empty()) order = forced_of(il);
    float wsum = 0;
    for (int e : order) wsum += p[e];
    wsum = std::max(wsum, 6.103515625e-5f);
    experts_[il] = order;

    std::fill(out, out + n, 0.0f);
    Vec gu(2 * ff), act(ff), y(n);
    for (int e : order) {
        float w = p[e] / wsum;
        if (d_.expert_scale != 0.0f && d_.expert_scale != 1.0f) w *= d_.expert_scale;
        if (l.gate_up_exps) matvec(l.gate_up_exps, h, gu.data(), (uint64_t)e * 2 * ff, 2 * ff);
        else {
            matvec(l.gate_exps, h, gu.data(), (uint64_t)e * ff, ff);
            matvec(l.up_exps, h, gu.data() + ff, (uint64_t)e * ff, ff);
        }
        for (int i = 0; i < ff; i++) act[i] = silu(gu[i]) * gu[ff + i];
        matvec(l.down_exps, act.data(), y.data(), (uint64_t)e * n, n);
        for (int i = 0; i < n; i++) out[i] += w * y[i];
    }
    if (l.shexp_up) {
        swiglu(l.shexp_gate, l.shexp_up, l.shexp_down, d_.n_ff_shexp, y.data());
        const float g = sigmoid(dot(full(l.shexp_gate_inp), h, n));
        for (int i = 0; i < n; i++) out[i] += g * y[i];
    }
}

RopePos Qwen4Ref::pos_of_next(int32_t token) const {
    return rope_next(media_, n_past_ > 0, tokens_.empty() ? -1 : tokens_.back(), rpos_.empty() ? RopePos{} : rpos_.back(), token);
}

// A token's embedding: its row of the table, or an image token's row of its image.
void Qwen4Ref::embed(int32_t token, float *out) const {
    const int n = d_.n_embd;
    if (is_media(token)) {
        if (!media_) throw std::runtime_error("an image token, and no vision model to read it");
        memcpy(out, media_->rows(media_slot(token)) + (size_t)media_index(token) * n, 4ull * n);
        return;
    }
    if (token < 0 || token >= d_.n_vocab) throw std::runtime_error("token id out of range");
    const TypeInfo *ti = type_info(d_.tok_embd->type);
    if ((size_t)n % ti->block_elems) throw std::runtime_error("embedding rows are not block aligned");
    if (!dequantize(d_.tok_embd->type, d_.tok_embd->data + (size_t)token * (n / ti->block_elems) * ti->block_bytes, out, n))
        throw std::runtime_error("no decoder for the embedding table");
}

void Qwen4Ref::eval_one(int32_t token) {
    if ((token < 0 && !is_media(token)) || token >= d_.n_vocab) throw std::runtime_error("token id out of range");
    if (n_past_ >= n_ctx_) throw std::runtime_error("context is full");
    cur_pos_ = pos_of_next(token);
    if (mtp_ && mtp_past_ == n_past_) mtp_step(token);   // the prediction block sees every position, before the streams move on
    const int n = d_.n_embd, hc = d_.n_stream;
    {   // every stream starts as the token's embedding
        embed(token, res_.data());
        for (int s = 1; s < hc; s++) std::copy(res_.begin(), res_.begin() + n, res_.begin() + (size_t)s * n);
    }
    Vec inject, out(n);
    auto add_back = [&]() {
        for (int s = 0; s < hc; s++)
            for (int i = 0; i < n; i++) res_[(size_t)s * n + i] += out[i] * inject[s];
    };
    for (int il = 0; il < d_.n_layer; il++) {
        const Qwen4Layer &l = d_.layers[il];
        if (l.ple) ngram(il, res_, token);
        Vec h = mix(res_, l.attn_mix, &inject);
        if (l.recurrent) linear_attention(il, slot_[il], h.data(), out.data());
        else attention(il, slot_[il], h.data(), out.data());
        add_back();
        h = mix(res_, l.ffn_mix, &inject);
        feed_forward(il, h.data(), out.data());
        add_back();
    }
    tokens_.push_back(token);
    rpos_.push_back(cur_pos_);
    n_past_++;
    forced_.clear();
    forced_blocks_.clear();
}

void Qwen4Ref::set_mtp(bool on) {
    if (on && !d_.has_mtp) throw std::runtime_error("the model file has no multi-token-prediction block");
    if (on && n_past_ != 0) throw std::runtime_error("the prediction block has to see the text from its start");
    if (on && !mtp_) {
        const Qwen4Layer &l = d_.mtp;
        slot_.push_back((int)k_cache_.size());
        const size_t kv = (size_t)n_ctx_ * d_.n_head_kv * d_.head_dim;
        k_cache_.emplace_back(kv);
        v_cache_.emplace_back(kv);
        idx_raw_.emplace_back(l.compress > 0 ? (size_t)n_ctx_ * d_.idx_dim : 0, 0.0f);
        idx_pooled_.emplace_back(l.compress > 0 ? (size_t)(n_ctx_ / l.compress + 1) * d_.idx_dim : 0, 0.0f);
    }
    mtp_ = on;
}

// The prediction block at the position of `token`, which follows what the trunk has evaluated:
// each stream becomes a projection of the token's embedding and of that stream as the trunk left
// it (nothing, at the start of a text), both normalised; then the block's layer.
void Qwen4Ref::mtp_step(int32_t token) {
    const int n = d_.n_embd, hc = d_.n_stream, il = d_.n_layer;
    Vec e(n), in(2 * (size_t)n), hn((size_t)hc * n, 0.0f);
    embed(token, e.data());
    rms_norm(e.data(), full(d_.mtp_enorm), in.data(), n, 1);
    if (n_past_ > 0) rms_norm(res_.data(), full(d_.mtp_hnorm), hn.data(), n, hc);
    mtp_res_.resize((size_t)hc * n);
    for (int s = 0; s < hc; s++) {
        std::copy(hn.begin() + (size_t)s * n, hn.begin() + (size_t)(s + 1) * n, in.begin() + n);
        matvec(d_.mtp_eh_proj, in.data(), mtp_res_.data() + (size_t)s * n);
    }
    Vec inject, out(n);
    auto add_back = [&]() {
        for (int s = 0; s < hc; s++)
            for (int i = 0; i < n; i++) mtp_res_[(size_t)s * n + i] += out[i] * inject[s];
    };
    Vec h = mix(mtp_res_, d_.mtp.attn_mix, &inject);
    attention(il, slot_[il], h.data(), out.data());
    add_back();
    h = mix(mtp_res_, d_.mtp.ffn_mix, &inject);
    feed_forward(il, h.data(), out.data());
    add_back();
    mtp_past_ = n_past_ + 1;
    forced_mtp_.clear();
    forced_mtp_blocks_.clear();
}

const std::vector<float> &Qwen4Ref::draft(int32_t next) {
    if (!mtp_) throw std::runtime_error("the prediction block is off");
    if (mtp_past_ != n_past_) throw std::runtime_error("the prediction block has seen this position already");
    cur_pos_ = pos_of_next(next);
    mtp_step(next);
    const Vec h = mix(mtp_res_, d_.mtp_head_mix, nullptr);
    mtp_logits_.resize(d_.n_vocab);
    matvec(d_.output, h.data(), mtp_logits_.data());
    return mtp_logits_;
}

const std::vector<float> &Qwen4Ref::eval(const int32_t *tokens, int n) {
    if (n <= 0) throw std::runtime_error("eval needs at least one token");
    for (int i = 0; i < n; i++) eval_one(tokens[i]);
    const Vec h = mix(res_, d_.head_mix, nullptr);   // the last mixer is the output norm
    matvec(d_.output, h.data(), logits_.data());
    return logits_;
}

}  // namespace gfx
