// Guesses at the tokens to come, for speculative decoding: where the text being generated repeats
// something already in the context (a file being edited, a quoted passage, a name), the tokens
// that followed there. The engine checks a guess for little more than the cost of one token
// (GpuModel::eval_guess), so a right guess is nearly free and the result is the same either way.
#pragma once
#include <algorithm>
#include <cstdint>
#include <unordered_map>
#include <vector>

namespace gfx {

class Lookup {
  public:
    // min_match: how many of the latest tokens must have occurred before, in the same order,
    // for the tokens after that occurrence to count as a guess.
    explicit Lookup(int min_match = 4) : m_(min_match < 2 ? 2 : min_match) {}
    void clear() {
        toks_.clear();
        last_.clear();
        cur_ = k_none;
        credit_ = k_credit;
        pause_ = 0;
    }
    size_t size() const { return toks_.size(); }
    // The next token of the context (prompt or generated), in order.
    void push(int32_t t) {
        toks_.push_back(t);
        if (toks_.size() >= (size_t)m_) last_[hash(toks_.data() + toks_.size() - m_, m_ - 1, toks_.back())] = (uint32_t)toks_.size() - 1;
    }
    // The context so far is about to continue with `next`: up to `max` tokens that may follow.
    // Returns how many were written to `out`. Call result() once they have been checked.
    //   1. While a passage is being followed (the last guess came from it), its next tokens, if
    //      `next` is the one expected there.
    //   2. Shortly after a guess went wrong, the tokens after `next` where it occurs a little
    //      further on in that passage: text that is copied with changes drops, replaces or
    //      inserts a few tokens and then goes on as before. One token is weak evidence; a wrong
    //      guess is cheap, and repeated ones end the attempt.
    //   3. The tokens that followed the most recent earlier occurrence of the last min_match
    //      tokens (`next` included). A few tokens recur by chance in a long context, so when
    //      several such guesses in a row are wrong from the first token, this rule rests for a
    //      while: a wrong guess costs about a third of a token, and that bounds the loss on
    //      text that has nothing to copy to a few percent.
    int guess(int32_t next, int32_t *out, int max) {
        const size_t n = toks_.size();
        size_t from = k_none;
        if (cur_ < n) {
            if (toks_[cur_] == next) from = cur_ + 1;
            else
                for (size_t q = cur_ + 1; q < n && q <= cur_ + k_reach; q++)
                    if (toks_[q] == next) {
                        from = q + 1;
                        break;
                    }
        }
        fresh_ = false;
        if (pause_ > 0) pause_--;
        if (from == k_none && pause_ == 0 && n + 1 >= (size_t)m_) {
            const int32_t *tail = toks_.data() + n - (m_ - 1);
            auto it = last_.find(hash(tail, m_ - 1, next));
            if (it != last_.end() && toks_[it->second] == next) {
                const size_t e = it->second;                  // the earlier occurrence ends at toks_[e]
                bool same = true;
                for (int i = 0; i < m_ - 1; i++)
                    if (toks_[e - (m_ - 1) + i] != tail[i]) {
                        same = false;
                        break;
                    }
                if (same) {
                    from = e + 1;
                    fresh_ = true;
                }
            }
        }
        int k = 0;
        if (from != k_none)
            for (size_t i = from; i < n && k < max && toks_[i] >= 0; i++) out[k++] = toks_[i];   // never an image's token (core/vision.h)
        if (k == 0) {
            fresh_ = false;
            if (cur_ != k_none && --patience_ <= 0) cur_ = k_none;
            return 0;
        }
        base_ = from;
        return k;
    }
    // The outcome of the last guess: `used` of its tokens were checked, the first `right` of them were right.
    void result(int right, int used) {
        if (fresh_) {
            if (right > 0) credit_ = std::min(credit_ + 1, 2 * k_credit);
            else if (--credit_ <= 0) {
                pause_ = k_pause;
                credit_ = k_credit / 2;
            }
        }
        cur_ = base_ + (size_t)right;                         // the token of the passage expected next (or the one that was not right)
        if (right == used || right > 0) patience_ = k_patience;
        else if ((patience_ -= k_patience / 4) <= 0) cur_ = k_none;
    }

  private:
    static uint64_t hash(const int32_t *t, int n, int32_t last) {
        uint64_t h = 1469598103934665603ull;
        for (int i = 0; i < n; i++) h = (h ^ (uint32_t)t[i]) * 1099511628211ull;
        return (h ^ (uint32_t)last) * 1099511628211ull;
    }
    static constexpr size_t k_none = ~(size_t)0, k_reach = 8;   // k_reach: how far on in the passage a token is looked for
    static constexpr int k_patience = 16;   // tokens without a guess, or four guesses wrong from the start, before a passage is given up
    static constexpr int k_credit = 4, k_pause = 32;   // rule 3: wrong guesses in a row before it rests, and for how many tokens
    int m_, patience_ = 0, credit_ = k_credit, pause_ = 0;
    bool fresh_ = false;   // the last guess came from rule 3
    size_t cur_ = k_none, base_ = 0;
    std::vector<int32_t> toks_;
    std::unordered_map<uint64_t, uint32_t> last_;   // hash of m_ consecutive tokens -> index of the last of them, most recent occurrence
};

}   // namespace gfx
