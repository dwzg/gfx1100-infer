#include "dflash.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <stdexcept>

#include "quant.h"
#include "threads.h"

namespace gfx {

DflashDesc describe_dflash(const GGUF &g, const ModelDesc &t) {
    auto fail = [](const std::string &why) { throw std::runtime_error("drafter: " + why); };
    if (g.architecture != "dflash") fail("the file holds a model of type " + g.architecture + ", not a drafter (dflash)");
    DflashDesc d;
    auto u32 = [&](const char *k, int64_t def = -1) {
        const int64_t v = g.get_int("dflash." + std::string(k), def);
        if (v < 0) fail(std::string("dflash.") + k + " is missing");
        return (int)v;
    };
    d.name = g.get_str("general.name");
    d.n_layer = u32("block_count");
    d.n_embd = u32("embedding_length");
    d.n_ff = u32("feed_forward_length");
    d.n_head = u32("attention.head_count");
    d.n_head_kv = u32("attention.head_count_kv");
    d.head_dim = u32("attention.key_length", d.n_embd / std::max(1, d.n_head));
    d.window = u32("attention.sliding_window", 0);
    d.block = u32("block_size");
    d.group = u32("conv_group_size", 0);
    d.rank = u32("selector_rank", 0);
    d.top_k = u32("selector_top_k", 0);
    d.n_vocab = t.n_vocab;
    d.eps = (float)g.get_float("dflash.attention.layer_norm_rms_epsilon", 1e-5);
    d.rope_base = (float)g.get_float("dflash.rope.freq_base", 10000.0);
    d.mask = (int32_t)g.get_int("tokenizer.ggml.mask_token_id", -1);
    if (const MetaValue *v = g.find("dflash.target_layers"); v && v->type == M_ARR)
        for (uint64_t i = 0; i < v->count; i++) d.taps.push_back((int)v->arr_int(i));
    if (!d.group || !d.rank || !d.top_k || u32("conv_kernel_size", 0) != DflashDesc::k_taps)
        fail("only DFlash2 is supported (a convolution over two tokens and a selector)");
    if (d.n_embd != t.n_embd) fail("made for a model with rows of " + std::to_string(d.n_embd) + " values, this one has " + std::to_string(t.n_embd));
    if (d.mask < 0 || d.mask >= t.n_vocab) fail("no mask token");
    if (d.taps.empty() || !std::is_sorted(d.taps.begin(), d.taps.end()) || d.taps.front() < 1 || d.taps.back() >= t.n_layer)
        fail("its target layers are not this model's");
    if (d.block < 2 || d.n_embd % d.group || d.n_head % d.n_head_kv) fail("unsupported sizes");
    auto get = [&](const std::string &name, std::vector<int64_t> dims) {
        const TensorInfo *w = g.tensor(name);
        if (!w) fail("tensor " + name + " is missing");
        for (size_t i = 0; i < dims.size(); i++)
            if ((int64_t)w->dim(i) != dims[i]) fail("tensor " + name + " has an unexpected size");
        return w;
    };
    const int64_t n = d.n_embd, q = (int64_t)d.n_head * d.head_dim, kv = (int64_t)d.n_head_kv * d.head_dim, proj = 2 * DflashDesc::k_taps * (n / d.group);
    d.fc = get("fc.weight", {n * (int64_t)d.taps.size(), n});
    d.fc_norm = get("enc.output_norm.weight", {n});
    d.out_norm = get("output_norm.weight", {n});
    d.sel_prev = get("selector_predecessor.weight", {d.rank, t.n_vocab});
    d.sel_next = get("selector_successor.weight", {d.rank, t.n_vocab});
    d.sel_hidden = get("selector_hidden.weight", {n, d.rank});
    for (int i = 0; i < d.n_layer; i++) {
        const std::string b = "blk." + std::to_string(i) + ".";
        DflashLayer l;
        l.attn_norm = get(b + "attn_norm.weight", {n});
        l.ffn_norm = get(b + "ffn_norm.weight", {n});
        l.wq = get(b + "attn_q.weight", {n, q});
        l.wk = get(b + "attn_k.weight", {n, kv});
        l.wv = get(b + "attn_v.weight", {n, kv});
        l.wo = get(b + "attn_output.weight", {q, n});
        l.q_norm = get(b + "attn_q_norm.weight", {d.head_dim});
        l.k_norm = get(b + "attn_k_norm.weight", {d.head_dim});
        l.gate = get(b + "ffn_gate.weight", {n, d.n_ff});
        l.up = get(b + "ffn_up.weight", {n, d.n_ff});
        l.down = get(b + "ffn_down.weight", {d.n_ff, n});
        l.attn_base = get(b + "attn_conv_base", {n, DflashDesc::k_taps, 2});
        l.ffn_base = get(b + "ffn_conv_base", {n, DflashDesc::k_taps, 2});
        l.attn_proj = get(b + "attn_conv_proj.weight", {n, proj});
        l.ffn_proj = get(b + "ffn_conv_proj.weight", {n, proj});
        d.layers.push_back(l);
    }
    return d;
}

static void decode_row(const TensorInfo *w, int64_t r, float *out) {
    const int64_t n = (int64_t)w->dim(0);
    const TypeInfo *ti = type_info(w->type);
    if (!dequantize(w->type, w->data + (uint64_t)r * (n / ti->block_elems) * ti->block_bytes, out, n))
        throw std::runtime_error("no decoder for tensor " + w->name);
}

std::vector<DflashGuess> dflash_walk(const DflashDesc &d, const DflashLattice &l, int32_t first) {
    std::vector<DflashGuess> out;
    std::vector<float> prev(d.rank), next(d.rank), s(d.top_k);
    int32_t before = first;
    for (int i = 0; i < l.n; i++) {
        decode_row(d.sel_prev, before, prev.data());
        for (int r = 0; r < d.rank; r++) prev[r] *= l.gate[(size_t)i * d.rank + r];
        int best = 0;
        for (int k = 0; k < d.top_k; k++) {
            decode_row(d.sel_next, l.ids[(size_t)i * d.top_k + k], next.data());
            float v = l.logit[(size_t)i * d.top_k + k];
            for (int r = 0; r < d.rank; r++) v += prev[r] * next[r];
            s[k] = v;
            if (v > s[best]) best = k;
        }
        float sum = 0;
        for (int k = 0; k < d.top_k; k++) sum += std::exp(s[k] - s[best]);
        before = l.ids[(size_t)i * d.top_k + best];
        out.push_back({before, 1.0f / sum});
    }
    return out;
}

DflashRef::DflashRef(const DflashDesc &d, const ModelDesc &t, int threads) : d_(d), t_(t), pool_(std::make_unique<ThreadPool>(std::max(1, threads))) {
    k_.resize(d.n_layer);
    v_.resize(d.n_layer);
}
DflashRef::~DflashRef() = default;

void DflashRef::matmul(const TensorInfo *w, const float *x, float *y, int n) {
    const size_t cols = w->dim(0), rows = w->dim(1), chunk = 32;
    pool_->run((rows + chunk - 1) / chunk, [&](size_t c) {
        std::vector<float> r(cols);
        for (size_t i = c * chunk; i < std::min(rows, (c + 1) * chunk); i++) {
            decode_row(w, (int64_t)i, r.data());
            for (int t = 0; t < n; t++) {
                const float *xt = x + (size_t)t * cols;
                float a[8] = {};
                for (size_t j = 0; j + 8 <= cols; j += 8)
                    for (int k = 0; k < 8; k++) a[k] += r[j + k] * xt[j + k];
                y[(size_t)t * rows + i] = ((a[0] + a[4]) + (a[1] + a[5])) + ((a[2] + a[6]) + (a[3] + a[7]));
            }
        }
    });
}

const std::vector<float> &DflashRef::all(const TensorInfo *w) {
    for (auto &s : small_)
        if (s.first == w) return s.second;
    std::vector<float> v(w->nelems);
    if (!dequantize(w->type, w->data, v.data(), w->nelems)) throw std::runtime_error("no decoder for tensor " + w->name);
    small_.reserve(256);
    small_.emplace_back(w, std::move(v));
    return small_.back().second;
}

void DflashRef::norm(float *x, int n, const TensorInfo *w) {
    const std::vector<float> &g = all(w);
    double ss = 0;
    for (int i = 0; i < n; i++) ss += (double)x[i] * x[i];
    const float s = 1.0f / std::sqrt((float)(ss / n) + d_.eps);
    for (int i = 0; i < n; i++) x[i] *= s * g[i];
}

void DflashRef::rope(float *x, int heads, int pos) const {
    const int half = d_.head_dim / 2;
    for (int h = 0; h < heads; h++, x += d_.head_dim)
        for (int i = 0; i < half; i++) {
            const double th = pos * std::pow((double)d_.rope_base, -(double)i / half);
            const float c = (float)std::cos(th), s = (float)std::sin(th), a = x[i], b = x[i + half];
            x[i] = a * c - b * s;
            x[i + half] = a * s + b * c;
        }
}

void DflashRef::inject(const float *rows, int n) {
    std::vector<float> g((size_t)n * d_.n_embd);
    const size_t kv = (size_t)d_.n_head_kv * d_.head_dim;
    matmul(d_.fc, rows, g.data(), n);
    for (int t = 0; t < n; t++) norm(&g[(size_t)t * d_.n_embd], d_.n_embd, d_.fc_norm);
    for (int il = 0; il < d_.n_layer; il++) {
        k_[il].resize((n_past_ + n) * kv);
        v_[il].resize((n_past_ + n) * kv);
        float *k = &k_[il][n_past_ * kv];
        matmul(d_.layers[il].wk, g.data(), k, n);
        matmul(d_.layers[il].wv, g.data(), &v_[il][n_past_ * kv], n);
        for (int t = 0; t < n; t++, k += kv) {
            for (int h = 0; h < d_.n_head_kv; h++) norm(k + h * d_.head_dim, d_.head_dim, d_.layers[il].k_norm);
            rope(k, d_.n_head_kv, n_past_ + t);
        }
    }
    n_past_ += n;
}

DflashLattice DflashRef::draft(int32_t first, int B) {
    const int n = d_.n_embd, hd = d_.head_dim, G = d_.n_groups();
    const size_t kv = (size_t)d_.n_head_kv * hd, qn = (size_t)d_.n_head * hd;
    using Rows = std::vector<std::vector<float>>;
    Rows x(B, std::vector<float>(n));
    for (int t = 0; t < B; t++) decode_row(t_.tok_embd, t ? d_.mask : first, x[t].data());
    auto conv = [&](const Rows &in, const Rows &dyn, const TensorInfo *base, int side) {
        const std::vector<float> &b = all(base);
        Rows out(B, std::vector<float>(n, 0.0f));
        for (int t = 0; t < B; t++)
            for (int tap = 0; tap < DflashDesc::k_taps && tap <= t; tap++)
                for (int i = 0; i < n; i++)
                    out[t][i] +=
                        (dyn[t][(side * DflashDesc::k_taps + tap) * G + i / d_.group] + b[(size_t)(side * DflashDesc::k_taps + tap) * n + i]) * in[t - tap][i];
        return out;
    };
    auto project = [&](const TensorInfo *w, const Rows &in) {
        const size_t ni = w->dim(0), no = w->dim(1);
        std::vector<float> x(B * ni), y(B * no);
        for (int t = 0; t < B; t++) std::copy(in[t].begin(), in[t].end(), &x[t * ni]);
        matmul(w, x.data(), y.data(), B);
        Rows out(B);
        for (int t = 0; t < B; t++) out[t].assign(&y[t * no], &y[t * no] + no);
        return out;
    };
    for (int il = 0; il < d_.n_layer; il++) {
        const DflashLayer &l = d_.layers[il];
        Rows h = x;
        for (auto &r : h) norm(r.data(), n, l.attn_norm);
        Rows dyn = project(l.attn_proj, h);
        h = conv(h, dyn, l.attn_base, 0);
        Rows q = project(l.wq, h), k = project(l.wk, h), v = project(l.wv, h), mix(B, std::vector<float>(qn, 0.0f));
        for (int t = 0; t < B; t++) {
            for (int i = 0; i < d_.n_head; i++) norm(&q[t][(size_t)i * hd], hd, l.q_norm);
            for (int i = 0; i < d_.n_head_kv; i++) norm(&k[t][(size_t)i * hd], hd, l.k_norm);
            rope(q[t].data(), d_.n_head, n_past_ + t);
            rope(k[t].data(), d_.n_head_kv, n_past_ + t);
        }
        for (int t = 0; t < B; t++)
            pool_->run(d_.n_head, [&](size_t i) {
                const size_t kh = i / (d_.n_head / d_.n_head_kv) * hd;
                const int from = d_.window ? std::max(0, n_past_ + t - d_.window + 1) : 0, N = n_past_ + B;
                std::vector<float> s(N);
                float mx = -INFINITY, sum = 0;
                auto kr = [&](int p) { return (p < n_past_ ? &k_[il][p * kv] : k[p - n_past_].data()) + kh; };
                auto vr = [&](int p) { return (p < n_past_ ? &v_[il][p * kv] : v[p - n_past_].data()) + kh; };
                for (int p = from; p < N; p++) {
                    float a = 0;
                    for (int j = 0; j < hd; j++) a += q[t][i * hd + j] * kr(p)[j];
                    s[p] = a / std::sqrt((float)hd);
                    mx = std::max(mx, s[p]);
                }
                for (int p = from; p < N; p++) sum += s[p] = std::exp(s[p] - mx);
                for (int p = from; p < N; p++)
                    for (int j = 0; j < hd; j++) mix[t][i * hd + j] += s[p] / sum * vr(p)[j];
            });
        h = conv(project(l.wo, mix), dyn, l.attn_base, 1);
        for (int t = 0; t < B; t++)
            for (int i = 0; i < n; i++) x[t][i] += h[t][i];
        h = x;
        for (auto &r : h) norm(r.data(), n, l.ffn_norm);
        dyn = project(l.ffn_proj, h);
        h = conv(h, dyn, l.ffn_base, 0);
        Rows g = project(l.gate, h), u = project(l.up, h);
        for (int t = 0; t < B; t++)
            for (int i = 0; i < d_.n_ff; i++) g[t][i] = g[t][i] / (1.0f + std::exp(-g[t][i])) * u[t][i];
        h = conv(project(l.down, g), dyn, l.ffn_base, 1);
        for (int t = 0; t < B; t++)
            for (int i = 0; i < n; i++) x[t][i] += h[t][i];
    }
    DflashLattice out;
    out.n = B - 1;
    std::vector<int32_t> order(t_.n_vocab);
    for (auto &r : x) norm(r.data(), n, d_.out_norm);
    const Rows gate = project(d_.sel_hidden, x), all_lg = project(t_.output, x);
    for (int t = 1; t < B; t++) {
        const std::vector<float> &lg = all_lg[t];
        out.gate.insert(out.gate.end(), gate[t].begin(), gate[t].end());
        for (int i = 0; i < t_.n_vocab; i++) order[i] = i;
        std::partial_sort(order.begin(), order.begin() + d_.top_k, order.end(), [&](int32_t a, int32_t b) { return lg[a] > lg[b]; });
        for (int i = 0; i < d_.top_k; i++) {
            out.ids.push_back(order[i]);
            out.logit.push_back(lg[order[i]]);
        }
    }
    return out;
}

}  // namespace gfx
