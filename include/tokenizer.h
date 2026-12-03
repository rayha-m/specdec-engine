// tokenizer.h — turns token ids back into text (decoding only, for now).
// Encoding text -> ids is done in Python with tiktoken (scripts/generate.py).
#pragma once
#include <string>
#include <vector>

namespace gpt {

class Tokenizer {
public:
    // Reads a tokenizer .bin written by scripts/export_gpt2.py.
    explicit Tokenizer(const std::string& path);
    // Raw bytes of one token. GPT-2 tokens are byte sequences, and one
    // emoji or accented letter can be split across two tokens.
    const std::string& decode(int id) const;
    int vocab_size() const { return (int)pieces_.size(); }

private:
    std::vector<std::string> pieces_;
};

}  // namespace gpt
