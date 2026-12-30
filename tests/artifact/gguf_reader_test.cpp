// tests/artifact/gguf_reader_test.cpp - the reader refuses what it cannot arbitrate (synthetic GGUF, no model,
// no GPU).
//
//   1. two tensors with distinct names: the file opens and find() sees both;
//   2. the same name twice: refused at open, and the error names the tensor and the file - GGUF has no
//      index to say which of the two a name means, and find() is first-match, so the alternative is a
//      lookup that silently picks by position;
//   3. MXFP4 type 39 keeps its 32/17 block geometry and E2M1 decoder;
//      NVIDIA-only types 40 and 45 stay unsupported.
//
// The fixture is a minimal GGUF v3 written here (header, no metadata, two F32[8] tensors, 32-byte
// alignment), so the test needs neither gguf-py nor a shard.  The file is closed before it is removed.
#include "basalt/artifact/gguf_reader.hpp"
#include "basalt/artifact/dequant.hpp"

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

namespace {
int g_fail = 0;
void check(bool ok, const char* what) {
    std::printf("  %-66s %s\n", what, ok ? "ok" : "FAIL");
    if (!ok) ++g_fail;
}

template <class T> void put(std::vector<uint8_t>& b, T v) {
    const auto n = b.size();
    b.resize(n + sizeof(T));
    std::memcpy(b.data() + n, &v, sizeof(T));
}
void put_str(std::vector<uint8_t>& b, const std::string& s) {
    put<uint64_t>(b, s.size());
    b.insert(b.end(), s.begin(), s.end());
}

// A GGUF v3 file of F32[8] tensors named `names`, laid out 32 bytes apart from a 32-byte-aligned data start.
std::filesystem::path write_gguf(const std::vector<std::string>& names) {
    std::vector<uint8_t> b;
    put<uint32_t>(b, 0x46554747u);   // "GGUF"
    put<uint32_t>(b, 3);
    put<uint64_t>(b, names.size());  // n_tensors
    put<uint64_t>(b, 0);             // n_kv
    for (size_t i = 0; i < names.size(); ++i) {
        put_str(b, names[i]);
        put<uint32_t>(b, 1);         // n_dims
        put<uint64_t>(b, 8);
        put<uint32_t>(b, 0);         // F32
        put<uint64_t>(b, 32 * i);    // offset from data_start
    }
    b.resize((b.size() + 31) / 32 * 32 + 32 * names.size(), 0);
    const auto path = std::filesystem::temp_directory_path() / "gguf_reader_test.gguf";
    std::ofstream(path, std::ios::binary).write(reinterpret_cast<const char*>(b.data()), (std::streamsize)b.size());
    return path;
}
}  // namespace

int main() {
    std::printf("gguf_reader_test\n");
    {
        int elems = 0, bytes = 0;
        check(std::string(basalt::ggml_type_name(39)) == "MXFP4", "GGML type 39 remains MXFP4");
        check(basalt::block_geometry(39, elems, bytes) && elems == 32 && bytes == 17,
              "MXFP4 block geometry is 32 elements / 17 bytes");
        uint8_t mxfp4_block[17]{};
        mxfp4_block[0] = 128;   // E8M0 scale 1.0
        mxfp4_block[1] = 0x87;   // +12, 0
        mxfp4_block[2] = 0xF9;   // -1, -12
        float mxfp4_values[32]{};
        basalt::dequantize_mxfp4(mxfp4_block, mxfp4_values);
        check(mxfp4_values[0] == 12.0f && mxfp4_values[1] == -1.0f &&
                  mxfp4_values[16] == 0.0f && mxfp4_values[17] == -12.0f,
              "MXFP4 E2M1 decoder preserves positive, zero and negative codes");
        check(std::string(basalt::ggml_type_name(40)) == "?", "NVIDIA NVFP4 type 40 is unknown");
        check(!basalt::block_geometry(40, elems, bytes), "NVIDIA NVFP4 type 40 has no block geometry");
        check(std::string(basalt::ggml_type_name(45)) == "?", "NVIDIA NVFP4_PLANES type 45 is unknown");
        check(!basalt::block_geometry(45, elems, bytes), "NVIDIA NVFP4_PLANES type 45 has no block geometry");
        check(std::string(basalt::ggml_type_name(41)) == "Q1_0", "GGML type 41 is Q1_0");
        check(basalt::block_geometry(41, elems, bytes) && elems == 128 && bytes == 18,
              "Q1_0 block geometry is 128 elements / 18 bytes");
    }
    {
        const auto path = write_gguf({"blk.0.attn_q.weight", "blk.0.attn_k.weight"});
        std::string err;
        size_t n = 0;
        bool both = false;
        try {
            basalt::GgufFile g(path.string());
            n = g.tensors().size();
            both = g.find("blk.0.attn_q.weight") && g.find("blk.0.attn_k.weight");
        } catch (const std::exception& e) {
            err = e.what();
        }
        std::filesystem::remove(path);
        check(err.empty() && n == 2 && both, "distinct names: the file opens and find() sees both tensors");
    }
    {
        const auto path = write_gguf({"blk.0.attn_q.weight", "blk.0.attn_q.weight"});
        std::string err;
        try {
            basalt::GgufFile g(path.string());
        } catch (const std::exception& e) {
            err = e.what();
        }
        std::filesystem::remove(path);
        check(!err.empty(), "the same name twice: refused at open");
        check(err.find("blk.0.attn_q.weight") != std::string::npos, "  the error names the tensor");
        check(err.find(path.filename().string()) != std::string::npos, "  the error names the file");
        if (!err.empty()) std::printf("  (%s)\n", err.c_str());
    }
    std::printf(g_fail ? "gguf_reader_test: %d FAILED\n" : "gguf_reader_test: all passed\n", g_fail);
    return g_fail ? 1 : 0;
}
