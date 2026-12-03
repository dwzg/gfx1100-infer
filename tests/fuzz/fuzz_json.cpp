// Fuzz target (libFuzzer): the JSON parser, which reads request bodies from the network.
// Whatever parses must write back to a document that parses to the same text again.
#include <cstdint>
#include <cstdlib>
#include <stdexcept>
#include <string>
#include <string_view>

#include "core/json.h"

extern "C" int LLVMFuzzerTestOneInput(const uint8_t *data, size_t size) {
    gfx::Json j;
    try {
        j = gfx::Json::parse(std::string_view((const char *)data, size));
    } catch (const std::runtime_error &) { return 0; }
    const std::string once = j.dump();
    const std::string twice = gfx::Json::parse(once).dump();
    if (once != twice) abort();
    (void)j.dump(true);
    (void)j.dump_sorted();
    return 0;
}
