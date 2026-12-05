// The llama.cpp side of tests/compare_llamacpp.py: what llama.cpp makes of a model, for comparison.
//
//   llama_logits tokens <model.gguf> <text file>                    the token ids of the text
//   llama_logits logits <model.gguf> <ids file> <out.f32> [threads]  the last position's logits
//
// Token ids: special tokens written in the text are recognised, none are added. Logits: the ids
// (whitespace-separated) are evaluated as one batch on the CPU, without the multi-token-prediction
// layers, and the logits of the last position are written as float32.
//
// Built against a llama.cpp checkout (not part of this project's build):
//   cmake -S llama.cpp -B llama.cpp/build -DLLAMA_CURL=OFF && cmake --build llama.cpp/build --target llama
//   L=$PWD/llama.cpp; c++ -O2 -std=c++17 -Wno-deprecated-declarations -I$L/include -I$L/ggml/include
//       tests/llamacpp/llama_logits.cpp -L$L/build/bin -lllama -lggml -lggml-base -Wl,-rpath,$L/build/bin -o llama_logits
// (one command line)
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

#include "llama.h"

static int tokens(const char *model_path, const char *text_path) {
    std::ifstream in(text_path, std::ios::binary);
    std::stringstream ss;
    ss << in.rdbuf();
    const std::string text = ss.str();
    llama_model_params mp = llama_model_default_params();
    mp.vocab_only = true;
    llama_model *model = llama_model_load_from_file(model_path, mp);
    if (!model) return 1;
    std::vector<llama_token> ids(text.size() + 16);
    const int n = llama_tokenize(llama_model_get_vocab(model), text.data(), (int)text.size(), ids.data(), (int)ids.size(), false, true);
    if (n < 0) return 1;
    for (int i = 0; i < n; i++) printf("%d ", ids[i]);
    printf("\n");
    llama_model_free(model);
    return 0;
}

static int logits(const char *model_path, const char *ids_path, const char *out_path, int threads) {
    std::vector<llama_token> ids;
    std::ifstream in(ids_path);
    for (long t; in >> t;) ids.push_back((llama_token)t);
    if (ids.empty()) return 1;
    llama_model_params mp = llama_model_default_params();
    mp.n_gpu_layers = 0;
    mp.load_mtp = false;
    llama_model *model = llama_model_load_from_file(model_path, mp);
    if (!model) return 1;
    llama_context_params cp = llama_context_default_params();
    cp.n_ctx = ids.size() + 16 > 512 ? (uint32_t)ids.size() + 16 : 512;
    cp.n_batch = cp.n_ctx;
    cp.n_threads = cp.n_threads_batch = threads;
    llama_context *ctx = llama_init_from_model(model, cp);
    if (!ctx) return 1;
    const int r = llama_decode(ctx, llama_batch_get_one(ids.data(), (int32_t)ids.size()));
    if (r != 0) {
        fprintf(stderr, "llama_decode: %d\n", r);
        return 1;
    }
    const int n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(model));
    FILE *f = fopen(out_path, "wb");
    if (!f || fwrite(llama_get_logits_ith(ctx, -1), sizeof(float), n_vocab, f) != (size_t)n_vocab) return 1;
    fclose(f);
    llama_free(ctx);
    llama_model_free(model);
    return 0;
}

int main(int argc, char **argv) {
    llama_backend_init();
    if (argc == 4 && !strcmp(argv[1], "tokens")) return tokens(argv[2], argv[3]);
    if ((argc == 5 || argc == 6) && !strcmp(argv[1], "logits")) return logits(argv[2], argv[3], argv[4], argc == 6 ? atoi(argv[5]) : 4);
    fprintf(stderr, "usage: llama_logits tokens <model.gguf> <text file>\n"
                    "       llama_logits logits <model.gguf> <ids file> <out.f32> [threads]\n");
    return 2;
}
