// Standalone CPU benchmark CLI for MOSS-Transcribe-Diarize.
#include "cpu_audio.hpp"
#include "cpu_decode.hpp"
#include "audio_io.hpp"
#include "transcript_parser.hpp"
#include <algorithm>
#include <chrono>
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
    Args(int argc, char **argv) {
        require(argc >= 4 && std::string(argv[1]) == "transcribe",
                "usage: moss-transcribe transcribe MODEL.gguf AUDIO.wav [--chunk-sec SEC] "
                "[--parallel-slots N] [--kv-f16|--kv-q8] [--max-new N] [--format chunks-json]\n"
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
    void emit(const mt::Tokenizer &tokenizer) const {
        std::printf("{\"offset\":%.8f,\"duration\":%.8f,\"segments\":[", start / 16000., samples / 16000.);
        bool first = true;
        for (const auto &seg : mt::parse_transcript(tokenizer.decode(ids))) {
            std::printf("%s{\"start\":%.6f,\"end\":%.6f,\"speaker\":%s,\"text\":%s}", first ? "" : ",",
                        seg.start, seg.end, quote(seg.speaker).c_str(), quote(seg.text).c_str());
            first = false;
        }
        std::printf("]}");
    }
};

int transcribe(int argc, char **argv) {
    Args a(argc, argv);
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
    Audio audio(w, tokenizer);
    Decoder decoder(w, lanes, prompt_limit + a.max_new, a.kv);
    std::vector<size_t> live(lanes);
    std::vector<int32_t> next(lanes);
    size_t submitted = 0;
    auto load = [&](int slot) {
        auto &chunk = chunks[submitted];
        live[slot] = submitted++;
        auto start = Clock::now();
        auto prompt = audio.prompt(wave.samples.data() + chunk.start, chunk.samples);
        chunk.enc = elapsed(start);
        chunk.prompt_tokens = prompt.size() / w.cfg.text_hidden;
        require(prompt.size() <= size_t(prompt_limit) * w.cfg.text_hidden, "prompt exceeds KV bound");
        start = Clock::now();
        next[slot] = decoder.prefill(slot, prompt);
        chunk.prefill = elapsed(start);
    };
    for (int i = 0; i < lanes; ++i)
        load(i);
    size_t steps = 0, rows = 0;
    double decode_ms = 0;
    while (!live.empty()) {
        for (size_t j = 0; j < live.size();) {
            auto &chunk = chunks[live[j]];
            int token = next[j];
            require(token >= 0 && token < w.cfg.text_vocab, "invalid prediction");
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
        decoder.advance(next);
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
        chunks[i].emit(tokenizer);
    }
    std::printf("]\n");
    return 0;
}
} // namespace moss_cpu
int main(int argc, char **argv) {
    try {
        return moss_cpu::transcribe(argc, argv);
    } catch (const std::exception &error) {
        std::fprintf(stderr, "CPU error: %s\n", error.what());
        return 1;
    }
}
