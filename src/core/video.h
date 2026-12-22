// Videos as Muse Glimmer 1.5 reads them: two frames a second (at most 600, evenly over the whole
// length), taken in pairs. A pair goes through the vision tower as one input, whose patch
// convolution spans two frames, and comes out as at most 256 tokens; in the prompt each pair
// follows the time of its first frame:
//   <|vid_start|>Time: 0.0s(tokens)<|vid_frame_separator|>Time: 1.0s(tokens)...<|vid_end|>
// ffmpeg and ffprobe, run as programs, do the decoding. They only get to open the file itself, as
// one of the usual containers: a playlist or a script that names other files is refused.
#pragma once
#include <cstdint>
#include <functional>
#include <string>
#include <vector>

#include "image.h"

namespace gfx {

class ImageStore;
class Tokenizer;

struct VideoInfo {
    int w = 0, h = 0;           // as shown: the pixels' aspect and the rotation applied
    int coded_w = 0, coded_h = 0;   // with the rotation, without the pixels' aspect
    int n_frames = 0;
    double fps = 0;
};
// Throws std::runtime_error if the file has no video that can be read.
VideoInfo probe_video(const std::string &path);
// The frames the model's processor takes of n (torch.linspace(0, n - 1, count).long()).
std::vector<int> video_frames(int n_frames, double fps);
// Calls `frame` with each of the frames `index` (ascending, may repeat); returns how many there were.
int read_video(const std::string &path, const VideoInfo &v, const std::vector<int> &index, const std::function<void(const Image &)> &frame);

// The whole video put into the store: what goes between <|vid_start|> and <|vid_end|>. `known`: the
// tokens an earlier call gave for the same video, some of whose frames the store let go of; they
// come back under the same slots, and the result is `known`.
std::vector<int32_t> video_tokens(const std::string &path, const Tokenizer &tok, ImageStore &store, const std::vector<int32_t> &known = {});

}  // namespace gfx
