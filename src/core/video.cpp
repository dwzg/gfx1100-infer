#include "video.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <stdexcept>

#include <fcntl.h>
#include <spawn.h>
#include <sys/wait.h>
#include <unistd.h>

#include "tokenizer.h"
#include "vision.h"

extern char **environ;

namespace gfx {

namespace {

constexpr int k_max_frames = 600;
constexpr double k_fps = 2.0;
constexpr int64_t k_max_pixels = 64ll << 20;

// A program whose output is read; without a shell, and its standard input is empty.
class Child {
  public:
    explicit Child(const std::vector<std::string> &args) {
        int fd[2];
        if (pipe2(fd, O_CLOEXEC) != 0) throw std::runtime_error("cannot make a pipe");
        posix_spawn_file_actions_t fa;
        posix_spawn_file_actions_init(&fa);
        posix_spawn_file_actions_addopen(&fa, 0, "/dev/null", O_RDONLY, 0);
        posix_spawn_file_actions_adddup2(&fa, fd[1], 1);
        std::vector<char *> argv;
        for (const std::string &a : args) argv.push_back(const_cast<char *>(a.c_str()));
        argv.push_back(nullptr);
        const int e = posix_spawnp(&pid_, argv[0], &fa, nullptr, argv.data(), environ);
        posix_spawn_file_actions_destroy(&fa);
        close(fd[1]);
        if (e != 0) {
            close(fd[0]);
            pid_ = -1;
            throw std::runtime_error("reading a video needs the program " + args[0] + " (" + strerror(e) + ")");
        }
        out_ = fdopen(fd[0], "rb");
    }
    ~Child() { finish(); }
    Child(const Child &) = delete;
    FILE *out() { return out_; }
    int finish() {   // its exit status; closing its output first ends it if it still writes
        if (pid_ < 0) return -1;
        fclose(out_);
        int st = 0;
        while (waitpid(pid_, &st, 0) < 0 && errno == EINTR) {}
        pid_ = -1;
        return WIFEXITED(st) ? WEXITSTATUS(st) : -1;
    }

  private:
    pid_t pid_ = -1;
    FILE *out_ = nullptr;
};

const std::vector<std::string> k_input = {"-protocol_whitelist", "file", "-format_whitelist", "mov,matroska,avi,mpegts,mpeg,flv,ogg,asf,gif"};

double rational(const std::string &s) {
    double a = 0, b = 1;
    return sscanf(s.c_str(), "%lf%*[/:]%lf", &a, &b) >= 1 && b != 0 ? a / b : 0;
}

}  // namespace

VideoInfo probe_video(const std::string &path) {
    std::vector<std::string> args = {"ffprobe", "-v", "error"};
    args.insert(args.end(), k_input.begin(), k_input.end());
    for (const char *a : {"-select_streams", "v:0", "-show_entries",
                          "stream=width,height,sample_aspect_ratio,r_frame_rate,nb_frames,duration:stream_side_data=rotation:format=duration", "-of",
                          "default=noprint_wrappers=1"})
        args.push_back(a);
    args.push_back("file:" + path);
    std::map<std::string, std::string> v;
    {
        Child c(args);
        char line[512];
        while (fgets(line, sizeof line, c.out())) {
            std::string s = line;
            while (!s.empty() && (s.back() == '\n' || s.back() == '\r')) s.pop_back();
            const size_t eq = s.find('=');
            if (eq != std::string::npos && s.substr(eq + 1) != "N/A")
                v.emplace(s.substr(0, eq), s.substr(eq + 1));   // the first of two durations: the stream's
        }
    }
    VideoInfo o;
    o.coded_w = atoi(v["width"].c_str());
    o.coded_h = atoi(v["height"].c_str());
    o.fps = rational(v["r_frame_rate"]);
    if (o.coded_w <= 0 || o.coded_h <= 0 || !(o.fps > 0)) throw std::runtime_error("no video that can be read (a file in a common container is expected)");
    if ((int64_t)o.coded_w * o.coded_h > k_max_pixels) throw std::runtime_error("the video's frames are too large");
    if (abs(atoi(v["rotation"].c_str())) % 180 == 90) {
        std::swap(o.coded_w, o.coded_h);
        const double a = rational(v["sample_aspect_ratio"]);
        o.w = o.coded_w;
        o.h = a >= 0.1 && a <= 10 ? (int)std::nearbyint(o.coded_h * a) : o.coded_h;
    } else {
        const double a = rational(v["sample_aspect_ratio"]);
        o.w = a >= 0.1 && a <= 10 ? (int)std::nearbyint(o.coded_w * a) : o.coded_w;
        o.h = o.coded_h;
    }
    o.n_frames = atoi(v["nb_frames"].c_str());
    if (o.n_frames <= 0) o.n_frames = (int)std::nearbyint(atof(v["duration"].c_str()) * o.fps);
    if (o.n_frames <= 0) throw std::runtime_error("the video's length is unknown");
    return o;
}

std::vector<int> video_frames(int n_src, double fps) {
    int n = (int)((double)n_src * k_fps / (double)(float)fps);
    n = std::max(2, std::min({n, k_max_frames, n_src}) / 2 * 2);
    n = std::min(n, n_src);
    std::vector<int> at(n);
    // torch.linspace computes each half from its own end, in single precision.
    const int last = n > 1 ? n_src - 1 : 0;
    const float step = n > 1 ? (float)last / (float)(n - 1) : 0.0f;
    for (int i = 0; i < n; i++) at[i] = i + 1 == n ? last : i < n / 2 ? (int)((float)i * step) : (int)std::fma(-step, (float)(n - 1 - i), (float)last);
    return at;
}

int read_video(const std::string &path, const VideoInfo &v, const std::vector<int> &index, const std::function<void(const Image &)> &frame) {
    std::string pick;
    for (size_t i = 0; i < index.size(); i++)
        if (i == 0 || index[i] != index[i - 1]) pick += (pick.empty() ? "eq(n," : "+eq(n,") + std::to_string(index[i]) + ")";
    std::string vf = "select='" + pick + "'";
    if (v.w != v.coded_w || v.h != v.coded_h)
        vf += ",format=rgb24,scale=" + std::to_string(v.w) + ":" + std::to_string(v.h) + ":flags=bicubic+accurate_rnd+full_chroma_int:param0=0:param1=0.5";
    std::vector<std::string> args = {"ffmpeg", "-nostdin", "-v", "error"};
    args.insert(args.end(), k_input.begin(), k_input.end());
    for (const std::string &a :
         {std::string("-i"), "file:" + path, std::string("-map"), std::string("0:v:0"), std::string("-vf"), vf, std::string("-fps_mode"),
          std::string("passthrough"), std::string("-f"), std::string("rawvideo"), std::string("-pix_fmt"), std::string("rgb24"), std::string("pipe:1")})
        args.push_back(a);
    Child c(args);
    Image img;
    img.w = v.w;
    img.h = v.h;
    img.rgb.resize((size_t)v.w * v.h * 3);
    int n = 0;
    for (size_t i = 0; i < index.size(); i++) {
        if (i == 0 || index[i] != index[i - 1])
            if (fread(img.rgb.data(), 1, img.rgb.size(), c.out()) != img.rgb.size()) break;
        frame(img);
        n++;
    }
    return n;
}

std::vector<int32_t> video_tokens(const std::string &path, const Tokenizer &tok, ImageStore &store, const std::vector<int32_t> &known) {
    std::vector<int> slots;
    for (int32_t t : known)
        if (is_media(t) && media_index(t) == 0) slots.push_back(media_slot(t));
    const int32_t sep = tok.find("<|vid_frame_separator|>");
    if (sep < 0) throw std::runtime_error("this model does not read videos");
    const VideoInfo v = probe_video(path);
    const std::vector<int> at = video_frames(v.n_frames, v.fps);
    std::vector<int32_t> ids;
    Image first;
    int n = 0;
    auto pair = [&](const Image &a, const Image &b, int i) {
        char t[48];
        snprintf(t, sizeof t, "Time: %.1fs", at[i] / v.fps);
        if (i > 0) ids.push_back(sep);
        const std::vector<int32_t> time = tok.encode(t, false, false),
                                   media = store.tokens(store.add_pair(a, b, (size_t)i / 2 < slots.size() ? slots[i / 2] : -1));
        ids.insert(ids.end(), time.begin(), time.end());
        ids.insert(ids.end(), media.begin(), media.end());
    };
    read_video(path, v, at, [&](const Image &img) {
        if (n % 2 == 0) first = img;
        else pair(first, img, n - 1);
        n++;
    });
    if (n % 2) pair(first, first, n - 1);   // one left over: it is both frames
    if (n == 0) throw std::runtime_error("no frame of the video could be read");
    return ids;
}

}  // namespace gfx
