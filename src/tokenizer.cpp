#include "tokenizer.h"

#include <cstdint>
#include <cstdio>
#include <stdexcept>

namespace gpt {

// Layout: int32 magic, int32 vocab_size, then per token: uint32 length + bytes.
static constexpr int32_t kTokMagic = 0x544F4B31;  // "TOK1"

Tokenizer::Tokenizer(const std::string& path) {
    FILE* f = std::fopen(path.c_str(), "rb");
    if (!f) throw std::runtime_error("cannot open tokenizer file: " + path);
    int32_t head[2];
    if (std::fread(head, sizeof(int32_t), 2, f) != 2 || head[0] != kTokMagic) {
        std::fclose(f);
        throw std::runtime_error("not a tokenizer file: " + path);
    }
    pieces_.resize(head[1]);
    for (std::string& s : pieces_) {
        uint32_t len;
        if (std::fread(&len, sizeof(len), 1, f) != 1) break;
        s.resize(len);
        if (len && std::fread(&s[0], 1, len, f) != len) break;
    }
    std::fclose(f);
}

const std::string& Tokenizer::decode(int id) const {
    static const std::string unknown = "<?>";
    return (id >= 0 && id < (int)pieces_.size()) ? pieces_[id] : unknown;
}

}  // namespace gpt
