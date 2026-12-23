#include "h3/acemusic_lm.h"

#include "models/text/tokenizer.h"

#include <fstream>
#include <iterator>
#include <stdexcept>

namespace h3::acemusic::lm {

struct Vocab::Impl {
  text_encoder::Tokenizer tokenizer;
  bool loaded = false;
};

Vocab::Vocab() : impl_(std::make_unique<Impl>()) {}
Vocab::~Vocab() = default;
Vocab::Vocab(Vocab&&) noexcept = default;
Vocab& Vocab::operator=(Vocab&&) noexcept = default;

void Vocab::load(const std::filesystem::path& tokenizer_json) {
  std::ifstream in(tokenizer_json, std::ios::binary);
  if (!in) throw std::runtime_error("acemusic lm: cannot open " + tokenizer_json.string());
  const std::string text((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
  impl_->tokenizer = text_encoder::Tokenizer::from_json_str(text, false);
  impl_->loaded = true;
}

bool Vocab::loaded() const noexcept { return impl_ && impl_->loaded; }

std::vector<std::int32_t> Vocab::encode(std::string_view text) const {
  if (!loaded()) throw std::runtime_error("acemusic lm: encode before the tokenizer is loaded");
  return impl_->tokenizer.encode(text);
}

std::string Vocab::decode(std::span<const std::int32_t> ids) const {
  if (!loaded()) throw std::runtime_error("acemusic lm: decode before the tokenizer is loaded");
  return impl_->tokenizer.decode(ids, false);
}

std::optional<std::int32_t> Vocab::id(std::string_view token) const {
  if (!loaded()) throw std::runtime_error("acemusic lm: id before the tokenizer is loaded");
  return impl_->tokenizer.token_to_id(token);
}

bool Vocab::letter_marks() const noexcept { return loaded() && impl_->tokenizer.letter_marks(); }

}  // namespace h3::acemusic::lm
