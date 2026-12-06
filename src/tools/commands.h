// gfxi: the commands (one group per source file) and what they share.
#pragma once
#include <chrono>
#include <memory>
#include <string>

#include "core/gguf.h"
#include "engine/gpu_model.h"
#include "vk/vk.h"

// Every command takes the arguments after its name and returns the process's exit code.
int cmd_info(int argc, char **argv);
int cmd_plan(int argc, char **argv);
int cmd_dequant(int argc, char **argv);
int cmd_dequant_raw(int argc, char **argv);
int cmd_tokenize(int argc, char **argv);
int cmd_render(int argc, char **argv);
int cmd_parse_reply(int argc, char **argv);
int cmd_devices(int argc, char **argv);
int cmd_kernels(int argc, char **argv);
int cmd_run(int argc, char **argv);
int cmd_chat(int argc, char **argv);
int cmd_serve(int argc, char **argv);
int cmd_compare(int argc, char **argv);
int cmd_test_context(int argc, char **argv);
int cmd_test_guess(int argc, char **argv);
int cmd_test_top(int argc, char **argv);
int cmd_test_take(int argc, char **argv);
int cmd_test_wmma_zero(int argc, char **argv);
int cmd_test_mtp(int argc, char **argv);
int cmd_test_repeat(int argc, char **argv);
int cmd_test_matvec(int argc, char **argv);
int cmd_bench(int argc, char **argv);
int cmd_switches(int argc, char **argv);

// The engine for a model file, with its context sized as asked (n_ctx 0: the model's default; -1: all that fits).
std::unique_ptr<gfx::GpuModel> make_engine(gfx::Device &dev, const gfx::GGUF &g, int n_ctx, bool kv8, double reserve_gib, int batch, bool wmma = true,
                                           int mtp = 0);   // GpuModel::k_mtp_off, _on, _auto
double seconds_since(std::chrono::steady_clock::time_point t0);
// The text of an argument: the argument itself, or the content of the file after an '@'.
std::string read_arg_text(const char *arg);
