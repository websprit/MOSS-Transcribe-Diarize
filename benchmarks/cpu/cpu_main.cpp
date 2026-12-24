// Standalone CPU benchmark CLI for MOSS-Transcribe-Diarize.
#include "cpu_audio.hpp"
#include "cpu_decode.hpp"
#include "cpu_hotwords.hpp"
#include "audio_io.hpp"
#include "transcript_parser.hpp"
#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <iostream>
#include <random>
#include <thread>

namespace moss_cpu {
using Clock = std::chrono::steady_clock;
double elapsed(Clock::time_point start) {
    return std::chrono::duration<double, std::milli>(Clock::now() - start).count();
}

// ggml otherwise starts and joins worker threads once per generated token.
class Pool {
    ggml_threadpool_t pool;

  public:
    Pool() {
        int n = option("MTD_THREADS", int(std::thread::hardware_concurrency()));
        require(n > 0 && n <= GGML_MAX_N_THREADS, "invalid CPU thread count");
        auto params = ggml_threadpool_params_default(n);
        pool = ggml_threadpool_new(&params);
        require(pool != nullptr, "cannot create CPU thread pool");
        ggml_backend_cpu_set_threadpool(mt::backend(), pool);
    }
    ~Pool() {
        ggml_backend_cpu_set_threadpool(mt::backend(), nullptr);
        ggml_threadpool_free(pool);
    }
};

struct Args {
    int seconds = 120, slots = 4, max_new = 0;
    ggml_type kv = GGML_TYPE_F16;
    bool hotwords = false;
    Args(int argc, char **argv) {
        require(argc >= 4 && std::string(argv[1]) == "transcribe",
                "usage: moss-transcribe transcribe MODEL.gguf AUDIO.wav [--chunk-sec SEC] "
                "[--parallel-slots N] [--kv-f16|--kv-q8] [--max-new N] [--hotwords-stdin] [--format chunks-json]\n"
                "default: 120-second windows, 2880 generated tokens per window");
        bool explicit_limit = false;
        for (int i = 4; i < argc; ++i) {
            std::string arg = argv[i];
            auto value = [&]() {
                require(++i < argc, "missing " + arg + " value");
                return std::string(argv[i]);
            };
            if (arg == "--chunk-sec")
                seconds = std::stoi(value());
            else if (arg == "--parallel-slots")
                slots = std::stoi(value());
            else if (arg == "--hotwords-stdin")
                hotwords = true;
            else if (arg == "--kv-f16")
                kv = GGML_TYPE_F16;
            else if (arg == "--kv-q8")
                kv = GGML_TYPE_Q8_0;
            else if (arg == "--max-new") {
                explicit_limit = true;
                max_new = std::stoi(value());
            } else if (arg == "--format")
                require(value() == "chunks-json", "expected chunks-json");
            else
                throw std::invalid_argument("unknown argument " + arg);
        }
        require(seconds >= 1 && seconds <= 240 && slots >= 1 && slots <= 16,
                "out-of-range chunk, slot or generation limit");
        // Match run.py even when the standalone CLI is used without the wrapper.
        if (!explicit_limit)
            max_new = std::clamp(24 * seconds, 1024, 5120);
        require(max_new >= 1 && max_new <= 5120, "out-of-range generation limit");
    }
};
std::string quote(const std::string &s) {
    std::string result = "\"";
    for (unsigned char c : s) {
        if (c < 0x20) {
            char hex[7];
            std::snprintf(hex, sizeof(hex), "\\u%04x", unsigned(c));
            result += hex;
        } else {
            if (c == '"' || c == '\\')
                result += '\\';
            result += char(c);
        }
    }
    return result + "\"";
}
struct Chunk {
    size_t start;
    int samples;
    std::vector<int32_t> ids;
    double enc = 0, prefill = 0;
    size_t prompt_tokens = 0;
    HotwordWindow hints{};
    void emit(const mt::Tokenizer &tokenizer, bool hinted) const {
        const auto text = hints.silent() ? std::string{} : tokenizer.decode(ids);
        auto segments = mt::parse_transcript(text);
        require(!hinted || !segments.empty() || text.find_first_not_of(" \t\r\n") == std::string::npos,
                "unparseable hotword transcription");
        // Preserve raw boundaries for the runner's clipping and anomaly audit.
        std::printf("{\"offset\":%.8f,\"duration\":%.8f,\"segments\":[", start / 16000., samples / 16000.);
        bool first = true;
        size_t suppressed = 0;
        for (const auto &seg : segments) {
            if (hints.in_padding(seg.start, samples / 16000., !first)) {
                ++suppressed;
                continue;
            }
            std::printf("%s{\"start\":%.6f,\"end\":%.6f,\"speaker\":%s,\"text\":%s}", first ? "" : ",",
                        seg.start, seg.end, quote(seg.speaker).c_str(), quote(seg.text).c_str());
            first = false;
        }
        std::printf("]");
        if (suppressed)
            std::printf(",\"silent_tail_segments\":%zu", suppressed);
        if (hints.padding_stop)
            std::printf(",\"silent_tail_stop\":true");
        if (option("MTD_TRACE_TOKENS")) {
            std::printf(",\"token_ids\":[");
            for (size_t i = 0; i < ids.size(); ++i)
                std::printf("%s%d", i ? "," : "", ids[i]);
            std::printf("]");
        }
        std::printf("}");
    }
};

// Use the GGUF's actual filter bank and the same padding and normalization
// as the production front end. Run in a separate process before timing.
int check_mel(const char *path) {
#if defined(__AVX512F__) && !defined(_WIN32)
    mt::ModelLoader model;
    require(model.load(path), "cannot load Mel filter bank");
    mt::WhisperMel features(model);
    std::vector<float> samples(30 * 16000), scalar, simd;
    std::mt19937 rng(449);
    for (int trial = 0; trial < 2; ++trial) {
        if (trial)
            for (auto &x : samples)
                x = (int(rng() % 65536) - 32768) / 32768.f;
        int m, t;
        require(!setenv("MTD_SIMD_MEL", "0", 1), "cannot enable scalar Mel");
        features.compute(samples, scalar, m, t);
        require(!setenv("MTD_SIMD_MEL", "1", 1), "cannot enable SIMD Mel");
        features.compute(samples, simd, m, t);
        require(m == 80 && t == 3000 && scalar.size() == 240000 && simd.size() == scalar.size() &&
                    std::memcmp(scalar.data(), simd.data(), scalar.size() * sizeof(float)) == 0,
                "SIMD and scalar Mel features differ");
    }
    std::puts("MEL_OK cases=2 values=480000 exact=1");
    return 0;
#else
    throw std::runtime_error("SIMD Mel verification requires an AVX-512 POSIX build");
#endif
}

int transcribe(int argc, char **argv) {
    Args a(argc, argv);
    const auto terms = a.hotwords ? read_hotwords(std::cin) : std::string{};
    mt::ModelLoader model;
    require(model.load(argv[2]), "cannot load model");
    model.promote_small_f16_to_f32();
    Weights w(model);
    Pool pool;
    mt::Tokenizer tokenizer;
    require(tokenizer.load(model), "cannot load tokenizer");
    mt::Audio wave;
    require(mt::load_audio_16k_mono(argv[3], wave) && !wave.samples.empty(), "empty or invalid audio");
    std::vector<Chunk> chunks;
    size_t size = size_t(a.seconds) * 16000;
    for (size_t start = 0; start < wave.samples.size(); start += size)
        chunks.push_back({start, int(std::min(size, wave.samples.size() - start)), {}});
    int lanes = std::min<int>(a.slots, chunks.size());
    int prompt_limit = option("MTD_CPU_PROMPT_LIMIT", 128 + 14 * a.seconds);
    require(prompt_limit > 0 && prompt_limit <= 8192, "invalid prompt limit");
    std::string instruction = w.cfg.default_prompt;
    int32_t bracket = -1;
    if (a.hotwords) {
        instruction += "热词提示：" + terms;
        bracket = tokenizer.token_to_id("[");
        require(bracket >= 0 && bracket != w.cfg.eos_token_id, "missing timestamp delimiter");
        // Check the longest actual window before allocating the decoder or
        // encoding audio. The final partial acoustic token counts as one.
        const int stride = 2 * w.cfg.feat_hop * w.cfg.audio_merge_size;
        require(stride == 1280, "unexpected audio token stride");
        const int longest = (chunks.front().samples + stride - 1) / stride;
        require(mt::build_input_ids(tokenizer, w.cfg, instruction, longest).size() <= size_t(prompt_limit),
                "hotwords exceed prompt budget");
    }
    Audio audio(w, tokenizer);
    Decoder decoder(w, lanes, prompt_limit, a.max_new, a.kv);
    std::vector<size_t> live(lanes);
    std::vector<int32_t> next(lanes);
    size_t submitted = 0;
    auto load = [&](int slot) {
        auto &chunk = chunks[submitted];
        live[slot] = submitted++;
        auto start = Clock::now();
        const auto *pcm = wave.samples.data() + chunk.start;
        chunk.hints.inspect(pcm, chunk.samples, a.hotwords);
        auto prompt = audio.prompt(pcm, chunk.samples, instruction);
        chunk.enc = elapsed(start);
        chunk.prompt_tokens = prompt.size() / w.cfg.text_hidden;
        require(prompt.size() <= size_t(prompt_limit) * w.cfg.text_hidden, "prompt exceeds KV bound");
        start = Clock::now();
        next[slot] = decoder.prefill(slot, prompt);
        chunk.prefill = elapsed(start);
    };
    for (int i = 0; i < lanes; ++i)
        load(i);
    FormatDraft format(tokenizer, option("MTD_FORMAT_DRAFT"));
    size_t steps = 0, rows = 0;
    double decode_ms = 0;
    while (!live.empty()) {
        for (size_t j = 0; j < live.size();) {
            auto &chunk = chunks[live[j]];
            auto &token = next[j];
            require(token >= 0 && token < w.cfg.text_vocab, "invalid prediction");
            // Feed the guided token back into both greedy and verified decode.
            token = chunk.hints.guide(tokenizer, chunk.ids, token, w.cfg.eos_token_id, bracket);
            bool eos = token == w.cfg.eos_token_id;
            if (!eos)
                chunk.ids.push_back(token);
            if (!eos && int(chunk.ids.size()) < a.max_new) {
                ++j;
                continue;
            }
            std::fprintf(stderr, "CPU_RESULT chunk=%zu eos=%d generated=%zu enc=%.3fms prefill=%.3fms prompt=%zu\n",
                         live[j], int(eos), chunk.ids.size(), chunk.enc, chunk.prefill, chunk.prompt_tokens);
            if (submitted < chunks.size()) {
                load(int(j)); // Reuse this slot immediately, resetting its position.
            } else {
                // Keep the batch dense for the tail. The last slot has not
                // consumed its prediction yet, so process it at j next.
                decoder.move(int(j), int(live.size() - 1));
                live[j] = live.back();
                next[j] = next.back();
                live.pop_back();
                next.pop_back();
            }
        }
        if (live.empty())
            break;
        auto start = Clock::now();
        if (decoder.verifying()) {
            std::array<Draft, gqa::Layout::max_slots> drafts;
            for (size_t j = 0; j < live.size(); ++j) {
                const auto &ids = chunks[live[j]].ids;
                auto &d = drafts[j];
                d = format.propose(tokenizer, ids);
                // Leave room for the pending token. A rejected or bonus
                // prediction is consumed by the normal EOS/limit check.
                d.count = std::min(d.count, a.max_new - int(ids.size()) - 1);
            }
            decoder.advance(next, drafts.data());
            for (size_t j = 0; j < live.size(); ++j) {
                auto &ids = chunks[live[j]].ids;
                const auto &d = drafts[j];
                ids.insert(ids.end(), d.ids.begin(), d.ids.begin() + d.count);
            }
        } else {
            decoder.advance(next);
        }
        decode_ms += elapsed(start);
        rows += live.size();
        ++steps;
    }
    decoder.report_gqa();
    w.report_decode();
    std::fprintf(stderr, "PROFILE_BATCH_SUMMARY decode_steps=%zu avg_active=%.4f decode_time=%.3fms\n", steps,
                 steps ? double(rows) / steps : 0., decode_ms);
    std::fprintf(stderr, "PROFILE_MEETING [slots=%d kv=%s] chunks=%zu\n", a.slots,
                 a.kv == GGML_TYPE_F16 ? "F16" : "Q8_0", chunks.size());
    std::printf("[");
    for (size_t i = 0; i < chunks.size(); ++i) {
        if (i)
            std::printf(",");
        chunks[i].emit(tokenizer, a.hotwords);
    }
    std::printf("]\n");
    return 0;
}
} // namespace moss_cpu
int main(int argc, char **argv) {
    try {
        if (argc == 3 && std::string(argv[1]) == "--check-mel")
            return moss_cpu::check_mel(argv[2]);
        return moss_cpu::transcribe(argc, argv);
    } catch (const std::exception &error) {
        std::fprintf(stderr, "CPU error: %s\n", error.what());
        return 1;
    }
}
