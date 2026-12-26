// GPT-4o / o200k pre-tokenizer used by Muse Glimmer 1.5 (GGUF tokenizer.ggml.pre = "llama4").
// Rule source: llama.cpp src/llama-vocab.cpp at 9835ebd03ce75497e8c6ab04397d1ef4a5c47ebe (MIT).
#include "unicode_flags.hpp"

namespace basalt::program::tokenizer {
namespace {
constexpr uint32_t kOutOfRange = 0xFFFFFFFFu;
constexpr uint16_t kNotPunct = kWhitespace | kLetter | kNumber;
constexpr uint16_t kCaseMask = kLowercase | kUppercase | kTitlecase;

struct Cp { uint32_t cp; uint16_t flags; size_t next; };

inline Cp read_cp(const uint8_t* s, size_t size, const uint16_t* table, size_t at) {
    if (at >= size) return {kOutOfRange, 0, size};
    size_t length = 0;
    const uint32_t cp = decode_cp(s, size, at, length);
    return {cp, table[cp], at + length};
}
inline bool is_crlf(uint32_t cp) { return cp == '\r' || cp == '\n'; }
inline bool upperish(uint16_t f) {
    if (f & (kUppercase | kTitlecase | kMark)) return true;
    return (f & kLetter) && !(f & kCaseMask);
}
inline bool lowerish(uint16_t f) {
    if (f & (kLowercase | kMark)) return true;
    return (f & kLetter) && !(f & kCaseMask);
}
inline bool is_prefix(const Cp& cp) {
    return cp.cp != kOutOfRange && !is_crlf(cp.cp) && !(cp.flags & (kLetter | kNumber));
}
inline void attach_contraction(const uint8_t* s, size_t size, size_t& end) {
    if (end >= size || s[end] != '\'' || end + 1 >= size) return;
    const auto lower = [](uint8_t c) -> uint8_t {
        return c >= 'A' && c <= 'Z' ? static_cast<uint8_t>(c + ('a' - 'A')) : c;
    };
    const uint8_t a = lower(s[end + 1]);
    if (a == 's' || a == 't' || a == 'm' || a == 'd') { end += 2; return; }
    if (end + 2 >= size) return;
    const uint8_t b = lower(s[end + 2]);
    if ((a == 'r' && b == 'e') || (a == 'v' && b == 'e') || (a == 'l' && b == 'l')) end += 3;
}

// The GPT-4o expression tries upper* lower+ before upper+ lower*.
// The Unicode classes overlap for modifier letters, other letters and combining marks.
size_t cased_word_end(const uint8_t* s, size_t size, const uint16_t* table, size_t start) {
    size_t prefix_end = start;
    const Cp first = read_cp(s, size, table, start);
    if (is_prefix(first)) prefix_end = first.next;

    // Alternative 1: prefix? upper* lower+. Keep the latest lower-capable upper character for backtracking.
    size_t p = prefix_end;
    size_t last_lower_in_upper = kOutOfRange;
    while (p < size) {
        const Cp cp = read_cp(s, size, table, p);
        if (!upperish(cp.flags)) break;
        if (lowerish(cp.flags)) last_lower_in_upper = p;
        p = cp.next;
    }
    size_t lower_start = p;
    if (!(p < size && lowerish(read_cp(s, size, table, p).flags))) {
        if (last_lower_in_upper != kOutOfRange) lower_start = last_lower_in_upper;
    }
    size_t a_end = lower_start;
    if (lower_start < size && lowerish(read_cp(s, size, table, lower_start).flags)) {
        while (a_end < size) {
            const Cp cp = read_cp(s, size, table, a_end);
            if (!lowerish(cp.flags)) break;
            a_end = cp.next;
        }
    }
    if (a_end > prefix_end) {
        attach_contraction(s, size, a_end);
        return a_end;
    }

    // Alternative 2: prefix? upper+ lower*.
    p = prefix_end;
    size_t upper_count = 0;
    while (p < size) {
        const Cp cp = read_cp(s, size, table, p);
        if (!upperish(cp.flags)) break;
        p = cp.next;
        ++upper_count;
    }
    if (upper_count == 0) return 0;
    while (p < size) {
        const Cp cp = read_cp(s, size, table, p);
        if (!lowerish(cp.flags)) break;
        p = cp.next;
    }
    attach_contraction(s, size, p);
    return p > start ? p : 0;
}
}  // namespace

void pretok_llama4(const char* text, size_t size, std::vector<size_t>& ends) {
    ends.clear();
    if (size == 0) return;
    if (ends.capacity() < size / 4 + 16) ends.reserve(size / 4 + 16);
    const uint8_t* s = reinterpret_cast<const uint8_t*>(text);
    const uint16_t* table = cpt_flag_table();
    size_t previous_end = 0;
    auto add = [&](size_t end) {
        if (end > previous_end) ends.push_back(end);
        previous_end = end;
    };

    for (size_t pos = 0; pos < size;) {
        const size_t word_end = cased_word_end(s, size, table, pos);
        if (word_end > pos) {
            pos = word_end;
            add(pos);
            continue;
        }

        // \\p{N}{1,3}
        const Cp current = read_cp(s, size, table, pos);
        if (current.flags & kNumber) {
            size_t end = pos;
            for (int count = 0; count < 3 && end < size; ++count) {
                const Cp cp = read_cp(s, size, table, end);
                if (!(cp.flags & kNumber)) break;
                end = cp.next;
            }
            pos = end;
            add(pos);
            continue;
        }

        // <space>?[^\\s\\p{L}\\p{N}]+[\\r\\n/]*
        size_t punct_probe = pos;
        if (current.cp == ' ' && current.next < size) punct_probe = current.next;
        const Cp probe = read_cp(s, size, table, punct_probe);
        if (!(probe.flags & kNotPunct)) {
            size_t end = punct_probe;
            while (end < size) {
                const Cp cp = read_cp(s, size, table, end);
                if (cp.flags & kNotPunct) break;
                end = cp.next;
            }
            if (end > punct_probe) {
                while (end < size && (s[end] == '\r' || s[end] == '\n' || s[end] == '/')) ++end;
                pos = end;
                add(pos);
                continue;
            }
        }

        // \\s*[\\r\\n]+ | \\s+(?!\\S) | \\s+
        size_t ws = pos;
        size_t previous_ws = pos;
        size_t last_newline_end = 0;
        size_t whitespace_count = 0;
        while (ws < size) {
            const Cp cp = read_cp(s, size, table, ws);
            if (!(cp.flags & kWhitespace)) break;
            previous_ws = ws;
            ws = cp.next;
            if (is_crlf(cp.cp)) last_newline_end = ws;
            ++whitespace_count;
        }
        if (last_newline_end != 0) {
            pos = last_newline_end;
            add(pos);
            continue;
        }
        if (whitespace_count > 1 && ws < size) {
            pos = previous_ws;
            add(pos);
            continue;
        }
        if (whitespace_count > 0) {
            pos = ws;
            add(pos);
            continue;
        }

        pos = current.next;
        add(pos);
    }
}
}  // namespace basalt::program::tokenizer
