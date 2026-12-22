// gfxi test-vision: Qwen 4's vision tower on the device against the CPU reference, and either
// against embeddings another implementation wrote (llama.cpp's, for example).
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#include "core/image.h"
#include "core/vision.h"
#include "engine/gpu_vision.h"
#include "tools/commands.h"

using namespace gfx;

namespace {

std::vector<uint8_t> read_file(const std::string &path) {
    std::ifstream f(path, std::ios::binary);
    if (!f) throw std::runtime_error("cannot open " + path);
    return std::vector<uint8_t>((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
}

std::vector<float> read_floats(const std::string &path) {
    const std::vector<uint8_t> b = read_file(path);
    std::vector<float> v(b.size() / 4);
    memcpy(v.data(), b.data(), v.size() * 4);
    return v;
}

// An image another program has resized and normalised: channel planes of W x H floats.
VisionInput from_planes(const VisionDesc &d, const std::vector<float> &px, int W, int H) {
    if (W % d.unit() || H % d.unit() || px.size() < (size_t)3 * W * H) throw std::runtime_error("--pixels: not 3 planes of a size that is a multiple of 32");
    VisionInput in;
    in.gw = W / d.unit();
    in.gh = H / d.unit();
    const int P = d.patch, M = d.merge;
    in.patches.reserve((size_t)in.n_patches(M) * d.patch_values());
    for (int by = 0; by < in.gh; by++)
        for (int bx = 0; bx < in.gw; bx++)
            for (int dy = 0; dy < M; dy++)
                for (int dx = 0; dx < M; dx++)
                    for (int c = 0; c < 3; c++)
                        for (int y = 0; y < P; y++)
                            for (int x = 0; x < P; x++) in.patches.push_back(px[((size_t)c * H + (by * M + dy) * P + y) * W + (bx * M + dx) * P + x]);
    return in;
}

// Prints how far a is from b; returns the relative rms difference (infinite if the sizes differ).
double report(const char *what, const std::vector<float> &a, const std::vector<float> &b, int width) {
    if (a.size() != b.size()) {
        printf("%-24s sizes differ: %zu and %zu values\n", what, a.size(), b.size());
        return INFINITY;
    }
    double num = 0, den = 0, maxd = 0, worst_cos = 1;
    for (size_t t = 0; t < a.size() / width; t++) {
        double ab = 0, aa = 0, bb = 0;
        for (int i = 0; i < width; i++) {
            const double x = a[t * width + i], y = b[t * width + i];
            num += (x - y) * (x - y);
            den += y * y;
            maxd = std::max(maxd, std::abs(x - y));
            ab += x * y;
            aa += x * x;
            bb += y * y;
        }
        worst_cos = std::min(worst_cos, ab / std::sqrt(aa * bb + 1e-30));
    }
    const double rel = std::sqrt(num / (den + 1e-30));
    printf("%-24s relative rms difference %.3e, largest %.3e, lowest cosine of a token %.6f\n", what, rel, maxd, worst_cos);
    return rel;
}

}  // namespace

int cmd_test_vision(int argc, char **argv) {
    std::string path, image, second, pixels, ref, device, save;
    double tol = 0;   // > 0: fail if the device's embeddings differ from the CPU's by more (relative rms)
    int W = 0, H = 0, tokens = 2048, threads = (int)std::max(1u, std::thread::hardware_concurrency());
    bool cpu = true, gpu = true;
    int trace = -2;   // a block to compare the residual stream after (-1: the input to the first)
    for (int i = 0; i < argc; i++) {
        std::string a = argv[i];
        if (a == "--image" && i + 1 < argc) image = argv[++i];
        else if (a == "--pixels" && i + 2 < argc) {
            pixels = argv[++i];
            if (sscanf(argv[++i], "%dx%d", &W, &H) != 2) throw std::runtime_error("--pixels FILE WxH");
        } else if (a == "--ref" && i + 1 < argc) ref = argv[++i];
        else if (a == "--tokens" && i + 1 < argc) tokens = atoi(argv[++i]);
        else if (a == "--threads" && i + 1 < argc) threads = atoi(argv[++i]);
        else if (a == "--second" && i + 1 < argc) second = argv[++i];
        else if (a == "--device" && i + 1 < argc) device = argv[++i];
        else if (a == "--no-cpu") cpu = false;
        else if (a == "--no-gpu") gpu = false;
        else if (a == "--trace" && i + 1 < argc) trace = atoi(argv[++i]);
        else if (a == "--save" && i + 1 < argc) save = argv[++i];
        else if (a == "--tol" && i + 1 < argc) tol = atof(argv[++i]);
        else if (path.empty() && a[0] != '-') path = a;
        else {
            path.clear();
            break;
        }
    }
    if (path.empty() || image.empty() == pixels.empty()) {
        fprintf(stderr, "usage: gfxi test-vision <vision.gguf> (--image FILE [--second FILE] | --pixels FILE WxH) [--ref FILE] [--tokens N] [--no-cpu] "
                        "[--no-gpu] [--save FILE] [--tol T]\n"
                        "  --tol: fail if the device's embeddings differ from the CPU's by more than T (relative rms)\n"
                        "  --save: write the embeddings (the CPU's, or the device's with --no-cpu) as n_tokens x width floats\n"
                        "  --second: the image and this one as two frames of a video (Muse Glimmer)\n"
                        "  --pixels: 3 planes of W x H normalised floats, as resized by another program\n"
                        "  --ref: embeddings to compare with, n_tokens x width floats\n");
        return 2;
    }
    GGUF g;
    g.open(path);
    const VisionDesc d = describe_vision(g);
    VisionInput in;
    if (!pixels.empty()) in = from_planes(d, read_floats(pixels), W, H);
    else {
        const std::vector<uint8_t> bytes = read_file(image);
        const Image img = decode_image(bytes.data(), bytes.size());
        if (second.empty()) in = vision_prepare(d, img, tokens);
        else {
            const std::vector<uint8_t> b2 = read_file(second);
            in = vision_prepare_pair(d, img, decode_image(b2.data(), b2.size()), tokens);
        }
        printf("image %d x %d, resized to %d x %d\n", img.w, img.h, in.gw * d.unit() * in.pool, in.gh * d.unit() * in.pool);
    }
    printf("%d x %d tokens (%d patches)\n", in.gw, in.gh, in.n_patches(d.merge));
    std::vector<float> on_cpu, on_gpu;
    if (cpu) {
        const auto t0 = std::chrono::steady_clock::now();
        VisionRef r(g, d, threads);
        r.keep_trace(trace > -2);
        on_cpu = r.encode(in);
        if (trace > -2) on_cpu = r.trace(trace);
        printf("CPU reference: %.2f s\n", seconds_since(t0));
    }
    if (gpu) {
        Device dev(device);
        auto t0 = std::chrono::steady_clock::now();
        GpuVision v(dev, g, d, std::max(tokens, in.n_patches(d.merge) / (d.merge * d.merge)));
        printf("device %s: loaded in %.2f s, %.0f MiB\n", dev.caps().name.c_str(), seconds_since(t0),
               GpuVision::card_bytes(d, std::max(tokens, in.n_patches(d.merge) / (d.merge * d.merge))) / 1048576.0);
        for (int run = 0; run < 2; run++) {   // the first run compiles the kernels
            t0 = std::chrono::steady_clock::now();
            on_gpu = trace > -2 ? v.trace(in, trace) : v.encode(in);
            printf("device, run %d: %.3f s\n", run + 1, seconds_since(t0));
        }
    }
    if (!save.empty()) {
        const std::vector<float> &e = cpu ? on_cpu : on_gpu;
        FILE *f = fopen(save.c_str(), "wb");
        if (!f || fwrite(e.data(), 4, e.size(), f) != e.size()) throw std::runtime_error("cannot write " + save);
        fclose(f);
    }
    double rel = 0;
    if (cpu && gpu) rel = report("device / CPU", on_gpu, on_cpu, trace > -2 ? d.n_embd : d.out_dim);
    if (!ref.empty()) {
        const std::vector<float> r = read_floats(ref);
        if (cpu) report("CPU / reference file", on_cpu, r, d.out_dim);
        if (gpu) report("device / reference file", on_gpu, r, d.out_dim);
    }
    if (tol > 0 && cpu && gpu) {
        const bool ok = rel <= tol;
        printf("%s: device against the CPU reference %.2e (tolerance %.2e)\n", ok ? "PASS" : "FAIL", rel, tol);
        return ok ? 0 : 1;
    }
    return 0;
}
