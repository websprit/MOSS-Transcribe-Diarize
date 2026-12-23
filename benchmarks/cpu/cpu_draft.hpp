#pragma once

#include <algorithm>
#include <array>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>

namespace moss_cpu {

// The grammar only proposes input tokens. It never changes logits or filters
// the vocabulary. Every accepted token must match the full model's argmax.
struct Draft {
    static constexpr int max_extra = 3;
    std::array<int32_t, max_extra> ids{};
    int count = 0;

    void add(int32_t id) {
        if (count < max_extra)
            ids[count++] = id;
    }
    // The first prediction is for the first draft token. The last prediction
    // is a bonus token when they all match, or the correction at a mismatch.
    int accepted(const int32_t *predicted) const {
        int i = 0;
        while (i < count && predicted[i] == ids[i])
            ++i;
        return i;
    }
};

class FormatDraft {
    const int mode;
    int32_t sep, speaker, open_id, close, point;
    std::array<int32_t, 10> digits;

    bool digit(int32_t id) const {
        return std::find(digits.begin(), digits.end(), id) != digits.end();
    }
    // Some tokenizers emit punctuation and '[' separately. Learn the
    // pattern within this window, using only already confirmed tokens.
    bool before_timestamp(const std::vector<int32_t> &ids) const {
        int seen = 0;
        for (size_t i = 0; i + 1 < ids.size(); ++i) {
            if (ids[i] != ids.back())
                continue;
            if (ids[i + 1] != open_id)
                return false;
            ++seen;
        }
        return seen >= 2;
    }
    // Return the integer part of a completed timestamp ending just before end.
    int integer(const std::vector<int32_t> &ids, int end) const {
        if (end < 5 || ids[end - 3] != point || !digit(ids[end - 2]) || !digit(ids[end - 1]))
            return -1;
        int i = end - 3;
        while (i && end - i < 6 && digit(ids[i - 1]))
            --i;
        return i != end - 3 ? i : -1;
    }

  public:
    template <class Tokenizer> FormatDraft(const Tokenizer &tok, int policy) : mode(policy) {
        if (mode < 0 || mode > 2)
            throw std::invalid_argument("unknown format draft mode");
        if (!mode)
            return;
        auto one = [&](const std::string &s) {
            int32_t id = tok.token_to_id(s);
            if (id < 0 || id == tok.eos_id())
                throw std::runtime_error("unexpected format token: " + s);
            return id;
        };
        sep = one("][");
        speaker = one("[S");
        open_id = one("[");
        close = one("]");
        point = one(".");
        for (int i = 0; i < 10; ++i)
            digits[i] = one(std::to_string(i));
    }
    template <class Tokenizer>
    Draft propose(const Tokenizer &tok, const std::vector<int32_t> &ids) const {
        Draft result;
        if (!mode || ids.empty())
            return result;
        const int end = int(ids.size());
        if (end >= 4 && ids[end - 4] == close && ids[end - 3] == speaker && digit(ids[end - 2]) &&
            digit(ids.back())) {
            result.add(close);
            return result;
        }
        // Punctuation in the transcript can be merged with an opening bracket
        // in a single BPE token. Inspect only its last byte.
        int open = end - 1;
        while (open >= 0 && end - open <= 7 && (digit(ids[open]) || ids[open] == point))
            --open;
        if (open < 0)
            return result;
        const auto &piece = tok.token(ids[open]);
        const bool guess_open = piece.empty() || piece.back() != '[';
        if (guess_open) {
            if (mode < 2 || open != end - 1 || ids.back() == close || ids.back() == speaker ||
                !before_timestamp(ids))
                return result;
            result.add(open_id);
        }
        // The model emits "]", "[S" as two tokens, even though re-encoding
        // their decoded text can produce "][", "S". Match actual token IDs.
        const bool gap = !guess_open && open && ids[open - 1] == close && integer(ids, open - 1) >= 0;
        const bool start = !open || ids[open] == sep || gap;
        if (integer(ids, end) == open + 1) {
            result.add(start ? close : sep);
            if (start) {
                result.add(speaker);
                result.add(digits[0]); // A guess only. S10 and higher can disagree.
            } else if (mode >= 2) {
                // Leave the units digit to the model. Both a correct guess
                // and a mismatch there would still require the next step to
                // consume either that digit or the decimal point.
                for (int j = open + 1; j < end - 4; ++j)
                    result.add(ids[j]);
            }
            return result;
        }
        if (mode < 2 || end - open > 4 || std::find(ids.begin() + open + 1, ids.end(), point) != ids.end())
            return result;
        // Neighboring timestamps often have the same number of digits and
        // leading digit. Use only the preceding complete timestamp.
        int prev = open - int(gap);
        if (!start) {
            const int stop = std::max(0, open - 128);
            --prev; // A prior marker must finish before the current opening bracket.
            while (prev > stop && !(ids[prev] == close && ids[prev + 1] == speaker))
                --prev;
            if (prev == stop)
                return result;
        }
        const int first = integer(ids, prev);
        if (first < 0)
            return result;
        const int width = prev - first - 3, written = end - open - 1;
        if (written == width)
            result.add(point);
        else if (!written && !start && width >= 2)
            result.add(ids[first]);
        else if (width == 3 && written == 1 && ids[open + 1] == ids[first])
            result.add(ids[first + 1]);
        return result;
    }
};
} // namespace moss_cpu
