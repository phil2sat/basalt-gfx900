// src/models/mistral5/pretok_mistral5.cpp - the Mistral 5 pre-tokenizer: llama.cpp's TEKKEN_NUM3 split
// (src/llama-vocab.cpp `llama_vocab_bpe_pre` TEKKEN_NUM3, src/unicode.cpp; tools/tokenizer.py TEKKEN_NUM3_PATTERNS):
//
//   [^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+
//   | [^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*
//   | \p{N}{1,3}(?=(?:\p{N}{3})*(?!\p{N})) | \p{N}{1,2}
//   |  ?[^\s\p{L}\p{N}]+[\r\n/]* | \s*[\r\n]+ | \s+(?!\S) | \s+
//
// The letters' case classes come from the flag table's letter/mark bits plus the ASCII case (A-Z upper, everything else
// letter-like lower): a non-ASCII uppercase letter therefore counts as the lower class, which leaves the split of a
// maximal letter run of the pattern's two alternatives unchanged in all but a mixed-case non-ASCII word boundary
// (llama.cpp keeps Lu/Ll tables of its own; the Python tokenizer, which the server uses, applies the full expression).
#include "models/mistral5/adapter.hpp"
#include "unicode_flags.hpp"

namespace basalt::models::mistral5 {
namespace {

constexpr uint32_t kOutOfRange = 0xFFFFFFFFu;

// ASCII (0x00..0x7F) subset of cpt_flag_table(), kept inline in L1 cache.
constexpr uint16_t kAsciiFlags[128] = {
    0x0080, 0x0080, 0x0080, 0x0080, 0x0080, 0x0080, 0x0080, 0x0080,   // 0x00..0x07
    0x0080, 0x0180, 0x0180, 0x0180, 0x0180, 0x0180, 0x0080, 0x0080,   // 0x08..0x0F (\t..\r)
    0x0080, 0x0080, 0x0080, 0x0080, 0x0080, 0x0080, 0x0080, 0x0080,   // 0x10..0x17
    0x0080, 0x0080, 0x0080, 0x0080, 0x0080, 0x0080, 0x0080, 0x0080,   // 0x18..0x1F
    0x0108, 0x0020, 0x0020, 0x0020, 0x0040, 0x0020, 0x0020, 0x0020,   // 0x20..0x27 (' ', !, ", #, $, %, &, ')
    0x0020, 0x0020, 0x0020, 0x0040, 0x0020, 0x0020, 0x0020, 0x0020,   // 0x28..0x2F ((, ), *, +, ,, -, ., /)
    0x0002, 0x0002, 0x0002, 0x0002, 0x0002, 0x0002, 0x0002, 0x0002,   // 0x30..0x37 (0..7)
    0x0002, 0x0002, 0x0020, 0x0020, 0x0040, 0x0040, 0x0040, 0x0020,   // 0x38..0x3F (8, 9, :, ;, <, =, >, ?)
    0x0020, 0x0004, 0x0004, 0x0004, 0x0004, 0x0004, 0x0004, 0x0004,   // 0x40..0x47 (@, A..G)
    0x0004, 0x0004, 0x0004, 0x0004, 0x0004, 0x0004, 0x0004, 0x0004,   // 0x48..0x4F (H..O)
    0x0004, 0x0004, 0x0004, 0x0004, 0x0004, 0x0004, 0x0004, 0x0004,   // 0x50..0x57 (P..W)
    0x0004, 0x0004, 0x0004, 0x0020, 0x0020, 0x0020, 0x0040, 0x0020,   // 0x58..0x5F (X..Z, [, \, ], ^, _)
    0x0040, 0x0004, 0x0004, 0x0004, 0x0004, 0x0004, 0x0004, 0x0004,   // 0x60..0x67 (`, a..g)
    0x0004, 0x0004, 0x0004, 0x0004, 0x0004, 0x0004, 0x0004, 0x0004,   // 0x68..0x6F (h..o)
    0x0004, 0x0004, 0x0004, 0x0004, 0x0004, 0x0004, 0x0004, 0x0004,   // 0x70..0x77 (p..w)
    0x0004, 0x0004, 0x0004, 0x0020, 0x0040, 0x0020, 0x0040, 0x0080,   // 0x78..0x7F (x..z, {, |, }, ~, DEL)
};

struct Cp {
    uint32_t cp;
    uint16_t fl;
    size_t next;
};

inline uint16_t fl_of(uint32_t cp) {
    return cp < 0x80 ? kAsciiFlags[cp] : program::tokenizer::cpt_flag_table()[cp];
}

inline Cp read_cp(const uint8_t* s, size_t size, size_t i) {
    if (i >= size) return {kOutOfRange, 0, size};
    const uint8_t b = s[i];
    if (b < 0x80) return {b, kAsciiFlags[b], i + 1};
    size_t len = 0;
    const uint32_t c = program::tokenizer::decode_cp(s, size, i, len);
    return {c, program::tokenizer::cpt_flag_table()[c], i + len};
}

inline Cp cp_at(const uint8_t* s, size_t size, size_t i) { return read_cp(s, size, i); }

// the upper class [\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]: marks and ASCII capitals
inline bool is_upper(const Cp& c) { return (c.fl & program::tokenizer::kMark) || (c.cp >= 'A' && c.cp <= 'Z'); }
// the lower class [\p{Ll}\p{Lm}\p{Lo}\p{M}]: marks and every other letter
inline bool is_lower(const Cp& c) {
    return (c.fl & program::tokenizer::kMark) || ((c.fl & program::tokenizer::kLetter) && !(c.cp >= 'A' && c.cp <= 'Z'));
}

}  // namespace

void pretok_mistral5(const char* text, size_t size, std::vector<size_t>& ends) {
    ends.clear();
    if (size == 0) return;
    if (ends.capacity() < size / 4 + 16) ends.reserve(size / 4 + 16);
    const uint8_t* s = (const uint8_t*) text;
    constexpr uint16_t kLetter = program::tokenizer::kLetter;
    constexpr uint16_t kNumber = program::tokenizer::kNumber;
    constexpr uint16_t kMark = program::tokenizer::kMark;
    constexpr uint16_t kWhitespace = program::tokenizer::kWhitespace;
    constexpr uint16_t kNotPunct = kWhitespace | kLetter | kNumber;

    size_t prev_end = 0;
    auto add = [&](size_t end) {
        if (end > prev_end) ends.push_back(end);
        prev_end = end;
    };

    for (size_t pos = 0; pos < size;) {
        const Cp cur = cp_at(s, size, pos);

        // [^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+
        // | [^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*
        if (!(cur.cp == '\r' || cur.cp == '\n' || (cur.fl & (kLetter | kNumber)))) {
            // a prefix character (not CR/LF/letter/number) in front of the word
            const Cp nxt = cur.fl ? cp_at(s, size, cur.next) : cur;
            if (nxt.fl & (kLetter | kMark)) {
                size_t p = cur.fl ? cur.next : pos;
                // upper run, then lower run
                size_t u = p;
                while (u < size) {
                    const Cp c = cp_at(s, size, u);
                    if (!is_upper(c)) break;
                    u = c.next;
                }
                size_t l = u;
                while (l < size) {
                    const Cp c = cp_at(s, size, l);
                    if (!is_lower(c)) break;
                    l = c.next;
                }
                if (l > u) {                       // upper* lower+ : pieces can stop before the mark-only case
                    pos = l;
                    add(pos);
                    continue;
                }
                if (u > p) {                       // upper+ lower*
                    pos = u;
                    add(pos);
                    continue;
                }
                // a mark-only run fell through to the lower class
                if (l > p) {
                    pos = l;
                    add(pos);
                    continue;
                }
            }
        } else if (cur.fl & (kLetter | kMark)) {
            // the same word rule without a prefix character
            size_t u = pos;
            while (u < size) {
                const Cp c = cp_at(s, size, u);
                if (!is_upper(c)) break;
                u = c.next;
            }
            size_t l = u;
            while (l < size) {
                const Cp c = cp_at(s, size, l);
                if (!is_lower(c)) break;
                l = c.next;
            }
            if (l > u) {
                pos = l;
                add(pos);
                continue;
            }
            if (u > pos) {
                pos = u;
                add(pos);
                continue;
            }
        }

        // \p{N}{1,3}(?=(?:\p{N}{3})*(?!\p{N})) | \p{N}{1,2}: right-aligned groups of three
        if (cur.fl & kNumber) {
            size_t end = pos, n = 0;
            while (end < size) {
                const Cp c = cp_at(s, size, end);
                if (!(c.fl & kNumber)) break;
                end = c.next;
                ++n;
            }
            size_t take = n % 3 == 0 ? 3 : n % 3;
            if (take > n) take = n;
            size_t p = pos;
            for (size_t k = 0; k < take; ++k) p = cp_at(s, size, p).next;
            pos = p;
            add(pos);
            continue;
        }

        // ' '?[^\s\p{L}\p{N}]+[\r\n/]*
        const Cp probe = (cur.cp == ' ') ? cp_at(s, size, cur.next) : cur;
        if (!(probe.fl & kNotPunct)) {
            pos = probe.fl ? probe.next : cur.next;
            if (probe.fl) {
                while (pos < size) {
                    const Cp c = cp_at(s, size, pos);
                    if (c.fl & kNotPunct) break;
                    pos = c.next;
                }
                while (pos < size && (s[pos] == '\r' || s[pos] == '\n' || s[pos] == '/')) ++pos;
            }
            add(pos);
            continue;
        }

        size_t ws_pos = pos;
        size_t prev_ws_pos = pos;
        size_t last_end_rn = 0;
        size_t num_ws = 0;
        while (ws_pos < size) {
            const Cp w = (ws_pos == pos) ? cur : cp_at(s, size, ws_pos);
            if (!(w.fl & kWhitespace)) break;
            prev_ws_pos = ws_pos;
            ws_pos = w.next;
            if (w.cp == '\r' || w.cp == '\n') last_end_rn = ws_pos;
            ++num_ws;
        }

        // \s*[\r\n]+
        if (last_end_rn > 0) {
            pos = last_end_rn;
            add(pos);
            continue;
        }

        // \s+(?!\S)
        if (num_ws > 1 && ws_pos < size) {
            pos = prev_ws_pos;
            add(pos);
            continue;
        }

        // \s+
        if (num_ws > 0) {
            pos = ws_pos;
            add(pos);
            continue;
        }

        pos = cur.next;
        add(pos);
    }
}

}  // namespace basalt::models::mistral5
