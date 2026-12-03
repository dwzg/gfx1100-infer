// Fuzz target (libFuzzer): the GGUF reader, which reads model files from disk. A malformed file
// must be refused with an exception, never read out of bounds; a file that is accepted must
// describe tensors that lie inside it.
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <string>
#include <unistd.h>

#include "core/gguf.h"

extern "C" int LLVMFuzzerTestOneInput(const uint8_t *data, size_t size) {
    static const std::string path = "/tmp/gfx_fuzz_gguf." + std::to_string(getpid());
    FILE *f = fopen(path.c_str(), "wb");
    if (!f) abort();
    fwrite(data, 1, size, f);
    fclose(f);
    for (bool truncated : {false, true}) {
        try {
            gfx::GGUF g;
            g.open(path, truncated);
            for (const gfx::TensorInfo &t : g.tensors) {
                if (!t.data) continue;
                // every byte the reader says is the tensor's must be readable
                volatile uint8_t sink = 0;
                if (t.nbytes) {
                    sink = t.data[0];
                    sink = t.data[t.nbytes - 1];
                }
                (void)sink;
            }
            (void)g.get_str("general.architecture");
            (void)g.get_int("general.alignment", 32);
        } catch (const std::runtime_error &) {}
    }
    return 0;
}
