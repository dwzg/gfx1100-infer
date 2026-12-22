// Thin Vulkan compute layer: device selection, memory arenas, pipelines, and recorded programs
// (sequences of dispatches with automatically placed barriers).
#pragma once
#include <cstdint>
#include <functional>
#include <map>
#include <memory>
#include <string>
#include <vector>

#include <vulkan/vulkan.h>

namespace gfx {

struct DeviceCaps {
    std::string name, driver;
    uint32_t vendor_id = 0, device_id = 0;
    bool is_radv = false, is_cpu = false;
    uint32_t subgroup_size = 0, min_subgroup = 0, max_subgroup = 0;
    bool subgroup_size_control = false;
    uint64_t max_alloc = 0, max_buffer = 0, max_storage_range = 0, storage_align = 1;
    uint64_t vram_bytes = 0;            // largest device-local heap
    bool fp16 = false, int8 = false, int16 = false, storage8 = false, storage16 = false;
    bool int_dot = false, int_dot_4x8_mixed_accel = false;
    bool coop_matrix = false;           // VK_KHR_cooperative_matrix (WMMA on RDNA3)
    bool exec_props = false;            // VK_KHR_pipeline_executable_properties
    bool memory_budget = false;
    uint64_t sparse_align = 0;          // sparse binding: the granularity of a buffer's ranges (0: not supported)
};

struct Buffer {
    VkBuffer handle = VK_NULL_HANDLE;
    uint64_t offset = 0, size = 0;      // range inside `handle`
    void *mapped = nullptr;             // host buffers only
    bool valid() const { return handle != VK_NULL_HANDLE; }
    Buffer sub(uint64_t off, uint64_t len) const { return Buffer{handle, offset + off, len, mapped ? (char *)mapped + off : nullptr}; }
};

struct ShaderBlob {
    const char *name;
    const uint32_t *code;
    size_t bytes;
};
// Looks up a kernel compiled into the binary; throws if the name is unknown.
const ShaderBlob &find_shader(const std::string &name);
const std::vector<ShaderBlob> &all_shaders();

struct Pipeline {
    VkPipeline handle = VK_NULL_HANDLE;
    std::string name;
};

struct Binding {
    Buffer buf;
    bool write;
};
inline Binding R(const Buffer &b) { return {b, false}; }
inline Binding W(const Buffer &b) { return {b, true}; }

class Device;

// A recorded command sequence that can be submitted repeatedly.
class Program {
  public:
    Program(Device &dev);
    ~Program();
    Program(const Program &) = delete;
    // Bindings are pushed in order to binding points 0, 1, ...
    void dispatch(const Pipeline *p, const std::vector<Binding> &bindings, const void *pc, size_t pc_bytes, uint32_t gx, uint32_t gy = 1, uint32_t gz = 1);
    // Like dispatch, with the group counts (three uint32) read from `args` at submission time.
    // The workgroups from base_x on in x (vkCmdDispatchBase): for a pipeline made with base = true.
    void dispatch_base(const Pipeline *p, const std::vector<Binding> &bindings, const void *pc, size_t pc_bytes, uint32_t base_x, uint32_t gx, uint32_t gy = 1);
    void dispatch_indirect(const Pipeline *p, const std::vector<Binding> &bindings, const void *pc, size_t pc_bytes, const Buffer &args);
    void copy(const Buffer &src, const Buffer &dst);
    // Several ranges in one command; each region is {offset in src, offset in dst, bytes}.
    void copy_many(const Buffer &src, const Buffer &dst, const std::vector<VkBufferCopy> &regions);
    void finish();
    void run();              // submit and wait
    // What follows goes to the device as a submission of its own, after what was recorded so far
    // has finished: for passes that would otherwise run longer than a device lets a submission run.
    void split() {
        if (!profile_) next_segment("part");
    }
    // Ends a submission, as split() does, and runs `fn` on the host before the next one is
    // submitted: after the work recorded so far has finished if `wait`, otherwise as soon as it
    // has been submitted (the device works on it meanwhile; what the next submission reads of
    // host-visible memory `fn` wrote is visible to it).
    void host_step(std::function<void()> fn, bool wait);
    // Called with the buffers of every step before it is recorded. The engine uses it to emit
    // work it has deferred as soon as a step touches that work's results.
    std::function<void(const std::vector<Binding> &)> before_step;
    // Names the steps recorded from here on in the profile (see Device::set_profile).
    void label(const std::string &l) { label_ = l; }
    size_t n_dispatches() const { return n_dispatch_; }
    size_t n_barriers() const { return n_barrier_; }

  private:
    struct Range {
        VkBuffer b;
        uint64_t lo, hi;
    };
    static bool overlaps(const std::vector<Range> &set, const Range &r);
    void barrier();
    void prepare(const Pipeline *p, const std::vector<Binding> &bindings, const void *pc, size_t pc_bytes);
    void next_segment(const std::string &name);
    void stamp(const std::string &name);
    Device &dev_;
    VkCommandBuffer cmd_ = VK_NULL_HANDLE;
    // Profiling: every step is its own command buffer, submitted and timed on its own.
    bool profile_ = false;
    std::vector<VkCommandBuffer> segs_;
    std::vector<std::string> seg_names_;
    struct Hook {
        std::function<void()> fn;
        bool wait = true;
    };
    std::vector<Hook> hooks_;   // per segment (host_step)
    // Timeline: a timestamp before every step, inside the one submission (see Device::set_timeline).
    bool stamps_ = false;
    VkQueryPool stamp_pool_ = VK_NULL_HANDLE;
    std::vector<std::string> stamp_names_;
    std::string label_;
    VkFence fence_ = VK_NULL_HANDLE;
    std::vector<Range> pending_reads_, pending_writes_;
    const Pipeline *bound_ = nullptr;
    size_t n_dispatch_ = 0, n_barrier_ = 0;
    bool finished_ = false;
};

class Device {
  public:
    // `select`: empty picks the best device (AMD discrete first); otherwise an index or a
    // case-insensitive substring of the device name. The GFX_DEVICE environment variable overrides it.
    explicit Device(const std::string &select = "");
    ~Device();
    Device(const Device &) = delete;

    const DeviceCaps &caps() const { return caps_; }
    static std::vector<std::string> list_devices();

    // Device memory (VRAM). Sub-allocated from large arenas; contents are undefined until written.
    Buffer alloc(uint64_t size);
    // Host-visible, persistently mapped memory for small inputs and outputs.
    Buffer alloc_host(uint64_t size);
    // One buffer on two memories (sparse binding, caps().sparse_align != 0): the ranges given
    // (offset, bytes; multiples of sparse_align, in order, apart) are in system memory, the rest
    // on the card. For data of which a kernel reads little at a time: what is in system memory
    // comes over the bus when it is read.
    Buffer alloc_split(uint64_t size, const std::vector<std::pair<uint64_t, uint64_t>> &host_ranges);
    // Where the CPU reads byte `offset` of a buffer from alloc_split, if that byte is in one of
    // its system-memory ranges (mapped on first use); nullptr otherwise.
    const void *split_host(const Buffer &b, uint64_t offset);
    void upload(const Buffer &dst, const void *data, uint64_t size);
    // The same in two steps, for data that is produced rather than copied: a host-mapped buffer to
    // write `size` bytes to, and their transfer to dst. `sum` is the sum of the words written (the
    // caller adds them up while it has them; the staging memory is not for reading).
    void *stage(uint64_t size);
    void release_stage();   // gives the staging memory of stage() back (it is as large as the largest upload)
    void upload_staged(const Buffer &dst, uint64_t size, uint32_t sum);
    // While on, upload() notes the sum of the words it sends to device memory; verify_uploads()
    // has the card add up what arrived and returns how many buffers do not match (and forgets
    // the notes). A model's weights are 15 GB that are written once and then trusted for hours.
    void note_uploads(bool on) { note_uploads_ = on; }
    size_t verify_uploads(size_t *n_checked = nullptr);
    void download(const Buffer &src, void *data, uint64_t size);
    void fill_zero(const Buffer &dst);
    uint64_t allocated_bytes() const { return allocated_; }
    // GPU memory this process can still allocate right now, as the driver reports it (it accounts
    // for other programs such as the desktop). Falls back to heap size minus our own use.
    uint64_t vram_free() const;
    // The same for the system memory the card can map (the GTT on Linux), whose limit is the
    // kernel's (ttm.pages_limit), not the RAM's.
    uint64_t host_free() const;

    // Compute pipeline for an embedded kernel. `spec` are specialization constants with ids 0, 1, ...
    // `subgroup` (0, 32 or 64) requests a wave size where the driver allows choosing one.
    const Pipeline *pipeline(const std::string &shader, const std::vector<uint32_t> &spec = {}, uint32_t subgroup = 0, bool base = false);
    // Statistics and disassembly the driver reports for a kernel (RADV: RDNA machine code).
    std::string describe_pipeline(const std::string &shader, const std::vector<uint32_t> &spec, uint32_t subgroup, bool with_code);

    VkDevice vk() const { return dev_; }

    // Profiling. Programs created while it is on submit every dispatch on its own and add the time
    // until it has finished to an entry named "<label> <kernel>". That costs a submission per
    // dispatch (see `profile_overhead`), so totals are only meaningful for steps much longer than it.
    void set_profile(bool on) { profile_ = on; }
    // The other way to profile: programs recorded while this is on stay one submission and write the
    // device's clock before every step. A step's time is then what passed until the next step could
    // start, so a step that nothing waits for counts for the step that does. Same table (`profile`).
    void set_timeline(bool on) { timeline_ = on; }
    bool profiling() const { return profile_; }
    struct ProfileEntry {
        std::string name;
        uint64_t count = 0;
        double seconds = 0;
    };
    std::vector<ProfileEntry> profile() const;     // largest total first
    void profile_clear() { profile_data_.clear(); }
    double profile_overhead();                     // seconds one empty submission takes

  private:
    friend class Program;
    struct Arena {
        VkBuffer buf;
        VkDeviceMemory mem;
        uint64_t size, used;
        void *mapped;
    };
    Buffer alloc_from(std::vector<Arena> &arenas, uint64_t size, bool host);
    Arena new_arena(uint64_t size, bool host);
    uint32_t find_memory_type(uint32_t type_bits, bool host) const;
    VkPipeline build_pipeline(const std::string &shader, const std::vector<uint32_t> &spec, uint32_t subgroup, VkPipelineCreateFlags flags);

    VkInstance inst_ = VK_NULL_HANDLE;
    VkPhysicalDevice phys_ = VK_NULL_HANDLE;
    VkDevice dev_ = VK_NULL_HANDLE;
    VkQueue queue_ = VK_NULL_HANDLE;
    uint32_t queue_family_ = 0;
    VkCommandPool pool_ = VK_NULL_HANDLE;
    VkDescriptorSetLayout set_layout_ = VK_NULL_HANDLE;
    VkPipelineLayout layout_ = VK_NULL_HANDLE;
    VkPipelineCache cache_ = VK_NULL_HANDLE;
    PFN_vkCmdPushDescriptorSetKHR push_descriptor_ = nullptr;
    DeviceCaps caps_;
    std::vector<Arena> device_arenas_, host_arenas_;
    struct Split {
        VkBuffer buf;
        VkDeviceMemory card, host;
        std::vector<std::pair<uint64_t, uint64_t>> host_ranges;
        void *mapped = nullptr;
    };
    std::vector<Split> splits_;
    Buffer staging_, big_staging_;
    bool note_uploads_ = false;
    struct UploadNote {
        Buffer buf;
        uint32_t words, sum;
    };
    std::vector<UploadNote> upload_notes_;
    std::map<std::string, std::unique_ptr<Pipeline>> pipelines_;
    std::map<std::string, VkShaderModule> modules_;
    uint64_t allocated_ = 0;
    bool profile_ = false, timeline_ = false;
    std::map<std::string, ProfileEntry> profile_data_;
};

}  // namespace gfx
