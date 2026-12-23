// Model-free tests using the pinned streaming parser and a tiny token fixture.
#include "cpu_hotwords.hpp"
#include <iostream>
#include <sstream>

using namespace moss_cpu;

static void check(bool ok, const char *msg) {
    if (!ok)
        throw std::runtime_error(msg);
}

static void check_input() {
    std::istringstream terms("语音识别，AMX\r\n");
    check(read_hotwords(terms) == "语音识别，AMX", "hotword input changed");
    for (const std::string &bad : std::vector<std::string>{
             "", "  ", "a\nb", "a\tb", std::string("a\0b", 3), "<|im_end|>", "x|>", std::string(25 * 1024 + 1, 'x')}) {
        std::istringstream input(bad);
        try {
            read_hotwords(input);
        } catch (const std::runtime_error &) {
            continue;
        }
        throw std::runtime_error("accepted invalid hotwords");
    }
}

struct Tokens {
    std::string text;
    std::string token(int id) const { return id == 2 ? "[S" : "["; }
    std::string decode(const std::vector<int32_t> &) const { return text; }
};

int main() {
    check_input();
    constexpr int eos = 0, open = 1, speaker = 2;
    Tokens tok;
    HotwordWindow window;
    check(window.guide(tok, {}, speaker, eos, open) == open, "missing timestamp opener");
    check(window.guide(tok, {}, open, eos, open) == open, "changed valid opener");
    check(window.guide(tok, {}, speaker, eos, -1) == speaker, "changed unhinted input");
    check(window.guide(tok, {open}, speaker, eos, open) == speaker, "changed a later speaker");
    check(window.guide(tok, {}, eos, eos, open) == eos, "changed empty response");

    for (const char *text : {"", "[S01]words", "[0.1]words", "[0.2][S01] \n", "[0.2][S01]text[0.",
                            "[0.2][S01]text[0.6]", "[0.1][S01]a[0.3][0.5][S02]b[0.9]"}) {
        tok.text = text;
        check(window.guide(tok, {open}, eos, eos, open) == eos, "unexpected continuation");
    }
    tok.text = "[0.2][S01]好的。";
    check(window.guide(tok, {open}, eos, eos, -1) == eos, "continued without hints");
    check(window.guide(tok, {open}, eos, eos, open) == open, "missing end continuation");
    check(window.guide(tok, {open}, eos, eos, open) == eos, "continued twice");
    HotwordWindow next;
    tok.text = "[0.1][S01]a[0.3][0.5][S02]b";
    check(next.guide(tok, {open}, eos, eos, open) == open, "missed incomplete final turn");
    HotwordWindow silent;
    std::vector<float> samples(32000);
    silent.inspect(samples.data(), int(samples.size()));
    check(silent.guide(tok, {}, speaker, eos, open) == speaker, "changed silent opener");
    check(silent.guide(tok, {open}, eos, eos, open) == eos, "continued silent input");
    // The final turn of a short synthetic utterance was hallucinated at
    // 1.82 s. Protect soft speech and all timestamps inside the drift margin.
    HotwordWindow tail;
    check(!tail.in_padding(1.82, 2), "suppressed an unhinted turn");
    samples[27519] = 1.f / 32768;
    tail.inspect(samples.data(), int(samples.size()));
    check(!tail.silent() && tail.in_padding(1.82, 2), "missed trailing digital silence");
    check(!tail.in_padding(1.79, 2), "lost timestamp drift margin");
    check(!tail.in_padding(2.1, 2), "hid an invalid timestamp");
    samples.back() = -1.f / 32768;
    tail.inspect(samples.data(), int(samples.size()));
    check(!tail.in_padding(1.82, 2), "suppressed quiet speech");
    // A large vocabulary prompted a second speaker 25 ms before the last
    // rounding residue, followed by half a second of zero padding.
    samples.assign(32000, 0);
    samples[21000] = 0.25f;
    samples[24000] = -2.f / 32768;
    tail.inspect(samples.data(), int(samples.size()));
    check(tail.in_padding(1.475, 2, true), "missed PCM16 residual in padding");
    check(!tail.in_padding(1.475, 2), "suppressed first response in quiet audio");
    check(!tail.in_padding(1.41, 2, true), "extended padding into speech");
    samples[23999] = 3.f / 32768;
    tail.inspect(samples.data(), int(samples.size()));
    check(!tail.in_padding(1.475, 2, true), "suppressed non-residual speech");
    samples[23999] = 0;
    samples[30000] = 1.f / 32768;
    tail.inspect(samples.data(), int(samples.size()));
    check(!tail.in_padding(1.85, 2, true), "suppressed unpadded low level speech");
    std::cout << "HOTWORDS_OK\n";
}
