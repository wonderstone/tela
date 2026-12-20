#include "models/lms_upscaler/architecture.h"

#include <algorithm>
#include <charconv>
#include <limits>
#include <map>
#include <stdexcept>
#include <string_view>

namespace h3::lms_upscaler {
namespace {

using Dims = std::vector<std::int64_t>;
constexpr std::string_view k_prefix = "upscaler.";

[[noreturn]] void invalid(const std::string& reason) {
  throw std::runtime_error("lms_upscaler: " + reason);
}

struct Keys {
  std::span<const Tensor> tensors;
  std::map<std::string_view, int, std::less<>> pending;

  explicit Keys(std::span<const Tensor> items) : tensors(items) {
    const bool prefixed = std::ranges::any_of(items, [](const Tensor& t) { return t.key.starts_with(k_prefix); });
    for (int i = 0; i < int(items.size()); ++i) {
      std::string_view key = items[i].key;
      if (prefixed) {
        if (!key.starts_with(k_prefix)) continue;
        key.remove_prefix(k_prefix.size());
      }
      if (!pending.emplace(key, i).second) invalid("duplicate tensor " + std::string(key));
      if (key.find("attn") != std::string_view::npos)
        invalid("unsupported attention tensor " + std::string(key));
    }
  }

  int require(const std::string& key) const {
    const auto it = pending.find(key);
    if (it == pending.end()) invalid("missing tensor " + key);
    return it->second;
  }

  int dim(const std::string& key, std::size_t rank, std::size_t i) const {
    const auto& dims = tensors[require(key)].dims;
    if (dims.size() != rank || dims[i] <= 0 || dims[i] > std::numeric_limits<int>::max() / 64)
      invalid("invalid dimensions for " + key);
    return int(dims[i]);
  }

  int take(const std::string& key, const Dims& dims) {
    const int i = require(key);
    if (tensors[i].dims != dims) invalid("unexpected shape for " + key);
    if (tensors[i].dtype == Precision::auto_) invalid("unsupported dtype for " + key);
    pending.erase(key);
    return i;
  }

  Layer layer(const std::string& prefix, const Dims& weight) {
    return {take(prefix + ".weight", weight), take(prefix + ".bias", {weight.front()})};
  }
};

void check_channels(int channels, const std::string& prefix) {
  if (channels % k_groups != 0) invalid(prefix + " channels must be divisible by 32");
}

Block read_block(Keys& keys, const std::string& p, int channels) {
  Block b{.in = channels, .out = channels, .tk = 0,
          .norm_in = {}, .conv_in = {}, .film = {}, .norm_out = {}, .conv_out = {}};
  if (keys.pending.contains(p + "dwconv.weight")) {
    b.tk = keys.dim(p + "dwconv.weight", 5, 2);
    if (b.tk % 2 == 0) invalid(p + "temporal kernel must be odd");
    b.norm_in = keys.layer(p + "norm", {channels});
    b.conv_in = keys.layer(p + "dwconv", {channels, 1, b.tk, 1, 1});
    b.conv_out = keys.layer(p + "pwconv", {channels, channels, 1, 1, 1});
    return b;
  }
  if (!keys.pending.contains(p + "in_layers.0.weight") && keys.pending.contains(p + "q.weight"))
    invalid("unsupported attention block " + p);
  b.out = keys.dim(p + "in_layers.2.weight", 5, 0);
  check_channels(b.out, p);
  b.norm_in = keys.layer(p + "in_layers.0", {channels});
  b.conv_in = keys.layer(p + "in_layers.2", {b.out, channels, 3, 3, 3});
  b.film = keys.layer(p + "emb_layers.1", {2 * b.out, 64});
  b.norm_out = keys.layer(p + "out_norm", {b.out});
  b.conv_out = keys.layer(p + "out_layers.2", {b.out, b.out, 3, 3, 3});
  if (b.out != channels) b.skip = keys.layer(p + "skip", {b.out, channels, 1, 1, 1});
  return b;
}

std::vector<Block> read_stack(Keys& keys, std::string_view stack, int& channels, Architecture& arch) {
  int last = -1;
  for (auto it = keys.pending.lower_bound(stack); it != keys.pending.end() && it->first.starts_with(stack); ++it) {
    const auto tail = it->first.substr(stack.size());
    const auto dot = tail.find('.');
    const auto index = tail.substr(0, dot);
    int id = -1;
    const auto end = index.data() + index.size();
    const auto [ptr, err] = std::from_chars(index.data(), end, id);
    if (dot == tail.npos || ptr != end || err != std::errc{} || id < 0 || id >= int(keys.tensors.size()))
      invalid("invalid module index " + std::string(it->first));
    last = std::max(last, id);
  }
  if (last < 0) invalid("missing " + std::string(stack));
  std::vector<Block> blocks;
  for (int id = 0; id <= last; ++id) {
    auto b = read_block(keys, std::string(stack) + std::to_string(id) + ".", channels);
    channels = b.out;
    arch.max_channels = std::max(arch.max_channels, channels);
    if (b.tk == 0) arch.max_conv_cols = std::max(arch.max_conv_cols, 27 * std::max(b.in, b.out));
    blocks.push_back(b);
  }
  return blocks;
}

}

Architecture detect(std::span<const Tensor> tensors) {
  if (tensors.size() > std::size_t(std::numeric_limits<int>::max())) invalid("too many tensors");
  Keys keys(tensors);
  Architecture a{};
  a.channels = keys.dim("conv_in.weight", 5, 0);
  check_channels(a.channels, "conv_in");
  a.max_channels = a.channels;
  a.max_conv_cols = 27 * a.channels;
  a.conv_in = keys.layer("conv_in", {a.channels, k_channels, 3, 3, 3});
  a.embed_in = keys.layer("embed.0", {64, 1});
  a.embed_out = keys.layer("embed.2", {64, 64});
  a.mid_channels = a.channels;
  a.in = read_stack(keys, "in_blocks.", a.mid_channels, a);
  for (const auto& b : a.in) {
    if (b.tk > 0) {
      a.overlap = b.tk;
      break;
    }
  }
  a.out_channels = a.mid_channels;
  a.out = read_stack(keys, "out_blocks.", a.out_channels, a);
  a.norm_out = keys.layer("norm_out", {a.out_channels});
  a.conv_out = keys.layer("conv_out", {k_channels, a.out_channels, 3, 3, 3});
  if (!keys.pending.empty()) invalid("unknown tensor " + std::string(keys.pending.begin()->first));
  return a;
}

}
