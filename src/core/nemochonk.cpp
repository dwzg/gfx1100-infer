#include "nemochonk.h"

#include "env.h"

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

}  // namespace

bool is_nemochonk(const GGUF &g) { return g.architecture == "nemochonk"; }

NemoDesc describe_nemochonk(const GGUF &g) {
    NemoDesc d;
    d.name = g.get_str("general.name");
    auto key = [&](const char *s) { return g.arch_key(s); };
    auto need = [&](const char *s) -> int64_t {
        const MetaValue *v = g.find(key(s));
        if (!v || !v->is_int()) throw std::runtime_error("model metadata lacks " + key(s));
        return v->as_int();
    };
    auto per_layer = [&](const char *s, int n) {
        std::vector<int64_t> v(n, 0);
        const MetaValue *m = g.find(key(s));
        if (!m) throw std::runtime_error("model metadata lacks " + key(s));
        if (m->type == M_ARR) {
            if (m->elem_type == M_STR || m->count < (uint64_t)n) throw std::runtime_error(key(s) + " has fewer entries than the model has blocks");
            for (int i = 0; i < n; i++) v[i] = m->arr_int(i);
        } else if (m->is_int()) std::fill(v.begin(), v.end(), m->as_int());
        else throw std::runtime_error(key(s) + " is not a number");
        return v;
    };
    auto get = [&](const std::string &name, bool required = true) -> const TensorInfo * {
        const TensorInfo *t = g.tensor(name);
        if (!t && required) throw std::runtime_error("model is missing tensor " + name);
        return t;
    };
    d.n_embd = (int)need("embedding_length");
    // Blocks past the trunk are the multi-token-prediction block, which this engine does not run.
    d.n_layer = (int)need("block_count") - (int)g.get_int(key("nextn_predict_layers"), 0);
    d.n_head = (int)need("attention.head_count");
    d.head_dim = (int)need("attention.key_length");
    if (g.get_int(key("attention.value_length"), d.head_dim) != d.head_dim) throw std::runtime_error("keys and values of different lengths");
    d.n_ctx_train = (int)g.get_int(key("context_length"), 0);
    d.rms_eps = (float)g.get_float(key("attention.layer_norm_rms_epsilon"), 1e-5);
    d.ln_eps = (float)g.get_float(key("attention.layer_norm_epsilon"), 1e-6);
    d.n_stream = (int)need("hyper_connection.count");
    d.gdp_heads = (int)need("ssm.group_count");
    d.gdp_k = (int)need("ssm.state_size");
    d.gdp_v = (int)need("ssm.inner_size") / std::max(1, d.gdp_heads);
    d.gdp_steps = 3;   // llama.cpp hard-codes the Householder count as well
    d.gdp_conv = (int)need("ssm.conv_kernel");
    d.idx_heads = (int)need("attention.indexer.head_count");
    d.idx_dim = (int)need("attention.indexer.key_length");
    d.idx_top_k = (int)need("attention.indexer.top_k");
    if (const char *e = env(Env::NM_TOP_K)) d.idx_top_k = std::max(1, atoi(e));   // testing aid
    d.n_expert = (int)need("expert_count");
    d.n_expert_used = (int)need("expert_used_count");
    d.n_latent = (int)need("moe_latent_size");
    d.expert_scale = (float)g.get_float(key("expert_weights_scale"), 1.0);
    if (g.get_int(key("expert_gating_func"), 0) != 2) throw std::runtime_error("only sigmoid routing is supported");
    if (g.get_str(key("router_bias_space")) != "score") throw std::runtime_error("only a router bias added to the scores is supported");
    if (g.find(key("ssm.decay_min"))) throw std::runtime_error("a lower bound on the decay is not supported");
    if (g.get_int(key("expert_shared_count"), 1) != 1) throw std::runtime_error("only one shared expert is supported");
    if (d.n_stream != 3 || d.gdp_conv != 4 || d.gdp_k != 128 || d.gdp_v * d.gdp_heads != (int)need("ssm.inner_size"))
        throw std::runtime_error("NemoChonk dimensions outside what this engine was written for");

    d.tok_embd = get("token_embd.weight");
    d.output = get("output.weight");
    d.output_norm = get("output_norm.weight");
    d.head_read = get("hc_head_read.weight");
    d.n_vocab = (int)d.tok_embd->dim(1);

    const std::vector<int64_t> kv = per_layer("attention.head_count_kv", d.n_layer), ff = per_layer("feed_forward_length", d.n_layer),
                               ffe = per_layer("expert_feed_forward_length", d.n_layer);
    d.layers.resize(d.n_layer);
    for (int il = 0; il < d.n_layer; il++) {
        NemoLayer &l = d.layers[il];
        const std::string p = "blk." + std::to_string(il) + ".";
        l.recurrent = kv[il] == 0;
        if (!l.recurrent && kv[il] != 1) throw std::runtime_error("attention with more than one key / value head");
        l.n_ff = (int)ff[il];
        l.n_ff_exp = (int)ffe[il];
        l.attn_read = get(p + "hc_attn_read.weight");
        l.attn_norm = get(p + "attn_norm.weight");
        l.attn_mix = get(p + "hc_attn_mix.weight");
        l.attn_write = get(p + "hc_attn_write.weight");
        l.wq = get(p + "attn_q.weight");
        l.wk = get(p + "attn_k.weight");
        l.wv = get(p + "attn_v.weight");
        l.wo = get(p + "attn_output.weight");
        if (l.recurrent) {
            l.wg = get(p + "attn_gate.weight");
            l.conv = get(p + "ssm_conv1d.weight");
            l.ssm_alpha = get(p + "ssm_alpha.weight");
            l.ssm_beta = get(p + "ssm_beta.weight");
            l.ssm_a = get(p + "ssm_a.weight");
            l.dt_bias = get(p + "ssm_dt.bias");
            l.ssm_norm = get(p + "ssm_norm.weight");
            if (l.conv->nelems != (uint64_t)d.gdp_conv * d.gdp_channels()) throw std::runtime_error("unexpected convolution shape in " + p);
        } else {
            l.idx_q_norm = get(p + "indexer.q_norm.weight");
            l.idx_q_norm_b = get(p + "indexer.q_norm.bias");
            l.idx_k_norm = get(p + "indexer.k_norm.weight");
            l.idx_k_norm_b = get(p + "indexer.k_norm.bias");
            l.idx_q = get(p + "indexer.attn_q_b.weight");
            l.idx_k = get(p + "indexer.attn_k.weight");
            l.idx_proj = get(p + "indexer.proj.weight");
        }
        if (!l.n_ff && !l.n_ff_exp) continue;
        l.ffn_read = get(p + "hc_ffn_read.weight");
        l.ffn_norm = get(p + "ffn_norm.weight");
        l.ffn_mix = get(p + "hc_ffn_mix.weight");
        l.ffn_write = get(p + "hc_ffn_write.weight");
        if (!l.n_ff_exp) {
            l.ffn_up = get(p + "ffn_up.weight");
            l.ffn_down = get(p + "ffn_down.weight");
            continue;
        }
        l.moe_read = get(p + "hc_moe_read.weight");
        l.moe_norm = get(p + "ffn_pre_exp_norm.weight");
        l.router = get(p + "ffn_gate_inp.weight");
        l.router_bias = get(p + "exp_probs_b.bias");
        l.latent_down = get(p + "ffn_latent_down.weight");
        l.latent_up = get(p + "ffn_latent_up.weight");
        l.routed_norm = get(p + "ffn_routed_norm.weight");
        l.up_exps = get(p + "ffn_up_exps.weight");
        l.down_exps = get(p + "ffn_down_exps.weight");
        l.up_shexp = get(p + "ffn_up_shexp.weight");
        l.down_shexp = get(p + "ffn_down_shexp.weight");
        if (l.up_exps->dim(0) != (uint64_t)d.n_latent || l.up_exps->dim(1) != (uint64_t)l.n_ff_exp || l.down_exps->dim(1) != (uint64_t)d.n_latent)
            throw std::runtime_error("unexpected expert shapes in " + p);
    }
    return d;
}

NemoRef::NemoRef(const GGUF &g, const NemoDesc &desc, int n_ctx, int n_threads) : d_(desc), n_ctx_(n_ctx) {
    pool_ = std::make_unique<ThreadPool>(n_threads < 1 ? 1 : n_threads);
    int n_attn = 0, n_rec = 0;
    for (const auto &l : d_.layers) slot_.push_back(l.recurrent ? n_rec++ : n_attn++);
    k_cache_.assign(n_attn, Vec((size_t)n_ctx_ * d_.head_dim));
    v_cache_.assign(n_attn, Vec((size_t)n_ctx_ * d_.head_dim));
    idx_cache_.assign(n_attn, Vec((size_t)n_ctx_ * d_.idx_dim));
    state_.assign(n_rec, Vec((size_t)d_.gdp_heads * d_.gdp_v * d_.gdp_k));
    conv_.assign(n_rec, Vec((size_t)(d_.gdp_conv - 1) * d_.gdp_channels()));
    experts_.resize(d_.n_layer);
    res_.resize((size_t)d_.n_stream * d_.n_embd);
    logits_.resize(d_.n_vocab);
    (void)g;
}
NemoRef::~NemoRef() = default;

void NemoRef::reset() {
    n_past_ = 0;
    for (Vec &s : state_) std::fill(s.begin(), s.end(), 0.0f);
    for (Vec &s : conv_) std::fill(s.begin(), s.end(), 0.0f);
}

const float *NemoRef::full(const TensorInfo *t) {
    auto it = decoded_.find(t);
    if (it != decoded_.end()) return it->second.data();
    Vec v(t->nelems);
    if (!dequantize(t->type, t->data, v.data(), t->nelems)) throw std::runtime_error("no decoder for tensor " + t->name);
    return decoded_.emplace(t, std::move(v)).first->second.data();
}

// y = W[row0 .. row0 + rows) x, decoding the rows as it goes.
void NemoRef::matvec(const TensorInfo *w, const float *x, float *y, uint64_t row0, uint64_t rows) {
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

// RMS normalisation of `groups` consecutive spans of n elements, each times the same n weights (or none).
void NemoRef::rms_norm(const float *x, const float *w, float *y, int n, int groups) {
    for (int k = 0; k < groups; k++, x += n, y += n) {
        double ss = 0;
        for (int i = 0; i < n; i++) ss += (double)x[i] * x[i];
        const float scale = 1.0f / std::sqrt((float)(ss / n) + d_.rms_eps);
        for (int i = 0; i < n; i++) y[i] = x[i] * scale * (w ? w[i] : 1.0f);
    }
}

void NemoRef::layer_norm(const float *x, const float *w, const float *b, float *y, int n) {
    double s = 0, ss = 0;
    for (int i = 0; i < n; i++) s += x[i];
    const float mean = (float)(s / n);
    for (int i = 0; i < n; i++) ss += (double)(x[i] - mean) * (x[i] - mean);
    const float scale = 1.0f / std::sqrt((float)(ss / n) + d_.ln_eps);
    for (int i = 0; i < n; i++) y[i] = (x[i] - mean) * scale * w[i] + b[i];
}

// A sublayer's input: the streams weighted, then RMS-normalised.
void NemoRef::read(const TensorInfo *weights, const TensorInfo *norm, float *out) {
    const int n = d_.n_embd;
    const float *w = full(weights);
    for (int i = 0; i < n; i++) {
        float s = 0;
        for (int k = 0; k < d_.n_stream; k++) s += w[k] * res_[(size_t)k * n + i];
        out[i] = s;
    }
    rms_norm(out, full(norm), out, n, 1);
}

// Its output: stream i becomes sum_k mix[i][k] stream k (the file's matrix is diagonal) plus the update times weight i.
void NemoRef::write(const TensorInfo *mix, const TensorInfo *weights, const float *update) {
    const int n = d_.n_embd, hc = d_.n_stream;
    const float *m = full(mix), *w = full(weights);
    std::vector<float> x(hc);
    for (int i = 0; i < n; i++) {
        for (int k = 0; k < hc; k++) x[k] = res_[(size_t)k * n + i];
        for (int s = 0; s < hc; s++) {
            float v = w[s] * update[i];
            for (int k = 0; k < hc; k++) v += m[s * hc + k] * x[k];
            res_[(size_t)s * n + i] = v;
        }
    }
}

// Multi-query attention without position encoding; beyond idx_top_k positions only the best
// idx_top_k by the indexer's score are attended to.
void NemoRef::attention(int il, int slot, const float *h, float *out) {
    const NemoLayer &l = d_.layers[il];
    const int n = d_.n_embd, nh = d_.n_head, hd = d_.head_dim, ih = d_.idx_heads, id = d_.idx_dim, pos = n_past_;
    Vec q((size_t)nh * hd), t(std::max(n, ih * id));
    matvec(l.wq, h, q.data());
    float *kc = k_cache_[slot].data(), *vc = v_cache_[slot].data(), *ic = idx_cache_[slot].data();
    matvec(l.wk, h, kc + (size_t)pos * hd);
    matvec(l.wv, h, vc + (size_t)pos * hd);
    Vec ik(id);
    matvec(l.idx_k, h, ik.data());
    layer_norm(ik.data(), full(l.idx_k_norm), full(l.idx_k_norm_b), ic + (size_t)pos * id, id);

    const int n_kv = pos + 1;
    std::vector<int> keep;   // the positions attended to (all of them up to idx_top_k)
    if (n_kv > d_.idx_top_k) {
        Vec qn(n), iq((size_t)ih * id), w(ih);
        layer_norm(h, full(l.idx_q_norm), full(l.idx_q_norm_b), qn.data(), n);
        matvec(l.idx_q, qn.data(), iq.data());
        matvec(l.idx_proj, h, w.data());
        const float ws = 1.0f / std::sqrt((float)(id * ih));
        for (float &x : w) x *= ws;
        Vec score(n_kv);
        pool_->run(n_kv, [&](size_t j) {
            float s = 0;
            for (int hh = 0; hh < ih; hh++) s += std::max(dot(&iq[(size_t)hh * id], ic + j * id, id), 0.0f) * w[hh];
            score[j] = s;
        });
        keep.resize(n_kv);
        std::iota(keep.begin(), keep.end(), 0);
        std::nth_element(keep.begin(), keep.begin() + d_.idx_top_k, keep.end(),
                         [&](int a, int b) { return score[a] > score[b] || (score[a] == score[b] && a < b); });
        keep.resize(d_.idx_top_k);
        std::sort(keep.begin(), keep.end());
    } else {
        keep.resize(n_kv);
        std::iota(keep.begin(), keep.end(), 0);
    }
    Vec o((size_t)nh * hd);
    const float scale = 1.0f / std::sqrt((float)hd);
    pool_->run(nh, [&](size_t hh) {
        const float *qh = &q[hh * hd];
        std::vector<float> s(keep.size());
        float mx = -1e30f;
        for (size_t j = 0; j < keep.size(); j++) mx = std::max(mx, s[j] = dot(qh, kc + (size_t)keep[j] * hd, hd) * scale);
        double sum = 0;
        for (float &x : s) sum += (x = std::exp(x - mx));
        float *oh = &o[hh * hd];
        std::fill(oh, oh + hd, 0.0f);
        for (size_t j = 0; j < keep.size(); j++) {
            const float p = (float)(s[j] / sum), *vj = vc + (size_t)keep[j] * hd;
            for (int i = 0; i < hd; i++) oh[i] += p * vj[i];
        }
    });
    matvec(l.wo, o.data(), out);
}

// Gated DeltaProduct: per head, gdp_steps delta-rule updates with their own key, value and beta;
// the decay before the first, the query read after the last.
void NemoRef::delta_product(int il, int slot, const float *h, float *out) {
    const NemoLayer &l = d_.layers[il];
    const int H = d_.gdp_heads, K = d_.gdp_k, V = d_.gdp_v, R = d_.gdp_steps, KW = d_.gdp_conv, C = d_.gdp_channels();
    Vec mixed(C), beta((size_t)H * R), alpha(H), z((size_t)H * V);
    matvec(l.wq, h, mixed.data());
    matvec(l.wk, h, mixed.data() + (size_t)H * K);
    matvec(l.wv, h, mixed.data() + (size_t)H * K * (1 + R));
    matvec(l.ssm_beta, h, beta.data());
    matvec(l.ssm_alpha, h, alpha.data());
    matvec(l.wg, h, z.data());
    const float *cw = full(l.conv), *dt = full(l.dt_bias), *a = full(l.ssm_a);

    float *hist = conv_[slot].data();   // [C][KW-1], oldest first
    Vec conv(C);
    for (int c = 0; c < C; c++) {
        float s = mixed[c] * cw[(size_t)c * KW + KW - 1];
        for (int i = 0; i < KW - 1; i++) s += hist[(size_t)c * (KW - 1) + i] * cw[(size_t)c * KW + i];
        conv[c] = silu(s);
        for (int i = 0; i + 1 < KW - 1; i++) hist[(size_t)c * (KW - 1) + i] = hist[(size_t)c * (KW - 1) + i + 1];
        hist[(size_t)c * (KW - 1) + KW - 2] = mixed[c];
    }
    // q: [head][K]; keys: [step][head][K]; values: [step][head][V]
    float *q = conv.data(), *k = q + (size_t)H * K, *v = k + (size_t)R * H * K;
    for (int g = 0; g < H * (1 + R); g++) {   // the query and the keys, each head's own unit length
        float *p = q + (size_t)g * K;
        double ss = 0;
        for (int i = 0; i < K; i++) ss += (double)p[i] * p[i];
        const float sc = 1.0f / std::sqrt((float)ss + 1e-6f);
        for (int i = 0; i < K; i++) p[i] *= sc;
    }

    Vec o((size_t)H * V);
    float *state = state_[slot].data();
    // the value rows are padded to K in llama.cpp, which scales the query by that
    const float oscale = 1.0f / std::sqrt((float)K);
    pool_->run(H, [&](size_t hh) {
        float *M = state + hh * (size_t)V * K;   // [value][key]
        const float decay = std::exp(softplus(alpha[hh] + dt[hh]) * a[hh]);
        for (int r = 0; r < R; r++) {
            const float *kh = k + ((size_t)r * H + hh) * K, *vh = v + ((size_t)r * H + hh) * V;
            const float b = sigmoid(beta[(size_t)r * H + hh]);
            for (int j = 0; j < V; j++) {
                float *row = M + (size_t)j * K;
                if (r == 0)
                    for (int i = 0; i < K; i++) row[i] *= decay;
                const float delta = (vh[j] - dot(row, kh, K)) * b;
                for (int i = 0; i < K; i++) row[i] += delta * kh[i];
            }
        }
        const float *qh = q + hh * K;
        for (int j = 0; j < V; j++) o[hh * V + j] = dot(M + (size_t)j * K, qh, K) * oscale;
    });
    for (size_t i = 0; i < o.size(); i++) o[i] *= silu(z[i]);
    rms_norm(o.data(), nullptr, o.data(), V, H);
    const float *nw = full(l.ssm_norm);
    for (size_t i = 0; i < o.size(); i++) o[i] *= nw[i];
    matvec(l.wo, o.data(), out);
}

// up, relu(c tanh(x / c)) squared, down.
void NemoRef::dense(const TensorInfo *up, const TensorInfo *down, int ff, const float *h, float *out) {
    Vec u(ff);
    matvec(up, h, u.data());
    const float c = d_.act_clamp;
    for (float &x : u) {
        const float r = std::max(c * std::tanh(x / c), 0.0f);
        x = r * r;
    }
    matvec(down, u.data(), out);
}

void NemoRef::experts(int il, const float *h, const float *shortcut, float *out) {
    const NemoLayer &l = d_.layers[il];
    const int n = d_.n_embd, ne = d_.n_expert, nu = d_.n_expert_used, ff = l.n_ff_exp, lat = d_.n_latent;
    Vec p(ne), sel(ne);
    matvec(l.router, shortcut, p.data());
    const float *bias = full(l.router_bias);
    for (int e = 0; e < ne; e++) sel[e] = (p[e] = sigmoid(p[e])) + bias[e];
    std::vector<int> order(ne);
    std::iota(order.begin(), order.end(), 0);
    std::partial_sort(order.begin(), order.begin() + std::min(nu + 1, ne), order.end(),
                      [&](int a, int b) { return sel[a] > sel[b] || (sel[a] == sel[b] && a < b); });
    if (nu < ne && sel[order[nu - 1]] - sel[order[nu]] < gap_) {
        gap_ = sel[order[nu - 1]] - sel[order[nu]];
        gap_layer_ = il;
    }
    order.resize(nu);
    if ((size_t)il < forced_.size() && !forced_[il].empty()) order = forced_[il];
    experts_[il] = order;
    float wsum = 0;
    for (int e : order) wsum += p[e];
    wsum = std::max(wsum, 6.103515625e-5f);

    Vec latent(lat), acc(lat, 0.0f), u(ff), y(lat);
    matvec(l.latent_down, shortcut, latent.data());
    const float c = d_.act_clamp;
    for (int e : order) {
        const float w = p[e] / wsum * d_.expert_scale;
        matvec(l.up_exps, latent.data(), u.data(), (uint64_t)e * ff, ff);
        for (float &x : u) {
            const float r = std::max(c * std::tanh(x / c), 0.0f);
            x = r * r;
        }
        matvec(l.down_exps, u.data(), y.data(), (uint64_t)e * lat, lat);
        for (int i = 0; i < lat; i++) acc[i] += w * y[i];
    }
    rms_norm(acc.data(), full(l.routed_norm), acc.data(), lat, 1);
    Vec up(n);
    matvec(l.latent_up, acc.data(), up.data());
    dense(l.up_shexp, l.down_shexp, ff, h, out);
    for (int i = 0; i < n; i++) out[i] += up[i];
}

void NemoRef::eval_one(int32_t token) {
    if (token < 0 || token >= d_.n_vocab) throw std::runtime_error("token id out of range");
    if (n_past_ >= n_ctx_) throw std::runtime_error("context is full");
    const int n = d_.n_embd, hc = d_.n_stream;
    {   // every stream starts as the token's embedding
        const TypeInfo *ti = type_info(d_.tok_embd->type);
        if ((size_t)n % ti->block_elems) throw std::runtime_error("embedding rows are not block aligned");
        if (!dequantize(d_.tok_embd->type, d_.tok_embd->data + (size_t)token * (n / ti->block_elems) * ti->block_bytes, res_.data(), n))
            throw std::runtime_error("no decoder for the embedding table");
        for (int s = 1; s < hc; s++) std::copy(res_.begin(), res_.begin() + n, res_.begin() + (size_t)s * n);
    }
    Vec h(n), shortcut(n), out(n);
    for (int il = 0; il < d_.n_layer; il++) {
        const NemoLayer &l = d_.layers[il];
        read(l.attn_read, l.attn_norm, h.data());
        if (l.moe_read) read(l.moe_read, l.moe_norm, shortcut.data());
        if (l.recurrent) delta_product(il, slot_[il], h.data(), out.data());
        else attention(il, slot_[il], h.data(), out.data());
        write(l.attn_mix, l.attn_write, out.data());
        if (!l.ffn_norm) continue;
        read(l.ffn_read, l.ffn_norm, h.data());
        if (l.n_ff_exp) experts(il, h.data(), shortcut.data(), out.data());
        else dense(l.ffn_up, l.ffn_down, l.n_ff, h.data(), out.data());
        write(l.ffn_mix, l.ffn_write, out.data());
    }
    read(d_.head_read, d_.output_norm, h.data());
    matvec(d_.output, h.data(), logits_.data());
    n_past_++;
    forced_.clear();
}

const std::vector<float> &NemoRef::eval(const int32_t *tokens, int n) {
    for (int i = 0; i < n; i++) eval_one(tokens[i]);
    return logits_;
}

}  // namespace gfx
