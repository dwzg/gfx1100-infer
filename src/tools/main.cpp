// gfxi: command-line front end. The commands are in the other files of this directory.
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <string>

#include "core/env.h"
#include "tools/commands.h"

extern char **environ;

namespace {

struct Command {
    const char *name;
    int (*run)(int argc, char **argv);
};
const Command k_commands[] = {
    {"info", cmd_info},
    {"plan", cmd_plan},
    {"dequant", cmd_dequant},
    {"dequant-raw", cmd_dequant_raw},
    {"tokenize", cmd_tokenize},
    {"run", cmd_run},
    {"chat", cmd_chat},
    {"serve", cmd_serve},
    {"render", cmd_render},
    {"parse-reply", cmd_parse_reply},
    {"devices", cmd_devices},
    {"kernels", cmd_kernels},
    {"switches", cmd_switches},
    {"bench", cmd_bench},
    {"compare", cmd_compare},
    {"test-context", cmd_test_context},
    {"test-matvec", cmd_test_matvec},
    {"test-guess", cmd_test_guess},
    {"test-top", cmd_test_top},
    {"test-take", cmd_test_take},
    {"test-wmma-zero", cmd_test_wmma_zero},
    {"test-mtp", cmd_test_mtp},
    {"test-draft", cmd_test_draft},
    {"test-repeat", cmd_test_repeat},
    {"test-vision", cmd_test_vision},
};

// A GFX_* variable that no switch has is most likely a typo, and would otherwise be ignored silently.
void warn_unknown_switches() {
    for (char **v = environ; v && *v; v++) {
        if (strncmp(*v, "GFX_", 4) != 0) continue;
        const char *eq = strchr(*v, '=');
        const std::string name(*v, eq ? (size_t)(eq - *v) : strlen(*v));
        if (name == "GFX_TEST_PORT") continue;   // the test suite's own
        bool known = false;
        for (int e = 0; e < (int)gfx::Env::count_ && !known; e++) known = name == gfx::env_switch((gfx::Env)e).name;
        if (!known) fprintf(stderr, "warning: %s is set but is not a switch of this engine (see `gfxi switches`)\n", name.c_str());
    }
}

}  // namespace

int main(int argc, char **argv) {
    try {
        warn_unknown_switches();
        if (argc >= 2)
            for (const Command &c : k_commands)
                if (!strcmp(argv[1], c.name)) return c.run(argc - 2, argv + 2);
        fprintf(stderr,
                "usage: gfxi <command> ...\n  info <model.gguf> [--tensors]   show model metadata and weight encodings\n"
                "  plan <model.gguf> [--vram GiB]  GPU memory needed and how much context fits\n"
                "  run <model.gguf> -p <prompt>    generate text\n"
                "  chat <model.gguf>               interactive chat, one line per turn\n"
                "  serve <model.gguf>              Messages API server, for Claude Code and other clients of that API\n"
                "  devices                         list Vulkan devices and the features this engine uses\n"
                "  compare <model.gguf>            check the GPU engine against the CPU reference\n"
                "  bench                           kernel throughput on random data (--wmma: the matrix-instruction kernels by tokens and column "
                "segments; --shapes: by matrix shape; GFX_NO_HPAD=1: input rows a whole number of pages apart)\n"
                "  bench <model.gguf>              prompt and generation tok/s (--batch N, --kv8, --skip N: at a depth of N tokens, --profile: time "
                "per kernel, --timeline: the same from the device's clock inside one submission, --no-wmma, --each-logits: logits after every batch, "
                "as llama-bench computes them)\n"
                "  test-matvec <type> <model.gguf> check the matrix kernels of a weight format against the scalar decoder, on the model's own weights\n"
                "  test-guess <model.gguf>         check guessed tokens (speculative decoding) against one token at a time\n"
                "  test-top <model.gguf>           check the blocks of logits the card sends a sampler against all the logits\n"
                "  test-take                       Qwen 4's choice of attention blocks on scores made for it, against the host (--time: us per dispatch)\n"
                "  test-wmma-zero                  the matrix instruction: whether what a weight of zero multiplies shows in the sum\n"
                "  test-mtp <model.gguf> -p <text> Qwen 4's multi-token-prediction block: how often its guess is what the trunk says\n"
                "  test-repeat <model.gguf>        the same batch several times: the state and logits must come out bit-identical (--batch N, --tokens "
                "N, --runs K)\n"
                "  test-vision <vision.gguf> --image F  Qwen 4's vision tower on the device against the CPU reference (--ref: embeddings to compare with)\n"
                "  kernels [name] [--code]         compile every kernel on the device; --code prints the machine code\n"
                "  tokenize <model.gguf> <text|@file>  print token ids\n"
                "  switches                        the GFX_* environment switches (fallbacks, tuning and debugging aids)\n");
        return 2;
    } catch (const std::exception &e) {
        fprintf(stderr, "error: %s\n", e.what());
        return 1;
    }
}
