#include "checkpoint.hpp"

#include <nlohmann/json.hpp>

#include <cstring>
#include <fcntl.h>
#include <regex>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

namespace sq {

using json = nlohmann::json;

int codec_bits(Codec c) {
  switch (c) {
  case Codec::SQ4: return 4;
  case Codec::SQ5: return 5;
  case Codec::SQ6: return 6;
  case Codec::SHI4P: return 4;
  case Codec::I8: return 8;
  default: return 0;
  }
}

std::size_t row_bytes(Codec c, uint64_t k) {
  switch (c) {
  case Codec::SQ4:
  case Codec::SQ5:
  case Codec::SQ6: return k / 32 * (4 * codec_bits(c) + 1);
  case Codec::I8: return k;
  case Codec::SHI4P: return k / 2;
  case Codec::BF16: return k * 2;
  case Codec::F32: return k * 4;
  default: throw Error("row_bytes: unsupported codec");
  }
}

namespace {
Codec parse_codec(const std::string &s) {
  if (s == "bf16") return Codec::BF16;
  if (s == "fp32") return Codec::F32;
  if (s == "int8-channel-v1" || s == "int8-channel-h512-v1" || s == "int8-channel-h256-v1" ||
      s == "int8-channel-h128-v1")
    return Codec::I8;
  if (s == "sq4-g8-a1s1-v1") return Codec::SQ4;
  if (s == "sq5-g8-a1s1-v1") return Codec::SQ5;
  if (s == "sq6-g8-a1s1-v1") return Codec::SQ6;
  if (s == "shi4-g8-planar-v1") return Codec::SHI4P;
  if (s == "resource") return Codec::Resource;
  throw Error("unsupported codec " + s);
}

// The map's storage names for expert stacks differ from the GGUF's.
std::string gguf_name(const std::string &name, uint32_t layers) {
  static const std::regex re(R"((text|mtp)\.layers\.(\d+)\.moe\.experts\.0\.(gate|down)\.weight)");
  std::smatch m;
  if (!std::regex_match(name, m, re))
    return name;
  uint32_t layer = uint32_t(std::stoul(m[2])) + (m[1] == "mtp" ? layers : 0);
  return "blk." + std::to_string(layer) + (m[3] == "gate" ? ".ffn_gate_up_exps.weight"
                                                          : ".ffn_down_exps.weight");
}

struct Cursor {
  const uint8_t *p, *end;
  template <class T> T get() {
    if (p + sizeof(T) > end)
      throw Error("truncated GGUF header");
    T v;
    std::memcpy(&v, p, sizeof(T));
    p += sizeof(T);
    return v;
  }
  std::string str() {
    auto n = get<uint64_t>();
    if (p + n > end)
      throw Error("truncated GGUF string");
    std::string s(reinterpret_cast<const char *>(p), n);
    p += n;
    return s;
  }
  void skip_value(uint32_t kind) {
    static const int sizes[] = {1, 1, 2, 2, 4, 4, 4, 1, 0, 0, 8, 8, 8};
    if (kind == 8) {
      str();
    } else if (kind == 9) {
      auto sub = get<uint32_t>();
      auto n = get<uint64_t>();
      for (uint64_t i = 0; i < n; ++i)
        skip_value(sub);
    } else if (kind < 13) {
      p += sizes[kind];
    } else {
      throw Error("unknown GGUF value type");
    }
  }
};
} // namespace

Checkpoint::Checkpoint(const std::filesystem::path &path) {
  if (std::filesystem::is_directory(path)) {
    load_exl3_dir(path);
    return;
  }
  fd_ = ::open(path.c_str(), O_RDONLY);
  if (fd_ < 0)
    throw Error("cannot open " + path.string());
  struct stat st;
  fstat(fd_, &st);
  size_ = std::size_t(st.st_size);
  void *m = mmap(nullptr, size_, PROT_READ, MAP_SHARED, fd_, 0);
  if (m == MAP_FAILED)
    throw Error("mmap failed for " + path.string());
  base_ = static_cast<const uint8_t *>(m);
  parse_header();
}

Checkpoint::~Checkpoint() {
  if (base_)
    munmap(const_cast<uint8_t *>(base_), size_);
  if (fd_ >= 0)
    ::close(fd_);
  for (auto &s : shards_) {
    if (s.base)
      munmap(const_cast<uint8_t *>(s.base), s.size);
    if (s.fd >= 0)
      ::close(s.fd);
  }
}

void Checkpoint::parse_header() {
  Cursor c{base_, base_ + size_};
  if (std::memcmp(c.p, "GGUF", 4))
    throw Error("not a GGUF file");
  c.p += 4;
  if (c.get<uint32_t>() != 3)
    throw Error("GGUF version must be 3");
  auto nt = c.get<uint64_t>(), nf = c.get<uint64_t>();
  std::string schema, profile;
  for (uint64_t i = 0; i < nf; ++i) {
    auto key = c.str();
    auto kind = c.get<uint32_t>();
    if (kind == 8 && (key == "shifter.model_map" || key == "shifter.schema" ||
                      key == "shifter.profile")) {
      auto v = c.str();
      if (key == "shifter.model_map") mapJson_ = std::move(v);
      else if (key == "shifter.schema") schema = v;
      else profile = v;
    } else {
      c.skip_value(kind);
    }
  }
  if (schema != "shifter-ggml-0.1" ||
      (profile != "qwen35-mapped-sq" && profile != "inkling2-mapped-sq" && profile != "qwen4-mapped-sq" &&
       profile != "gemma4-mapped-sq"))
    throw Error("unsupported Shifter profile '" + profile + "' / schema '" + schema + "'");
  for (uint64_t i = 0; i < nt; ++i) {
    auto name = c.str();
    auto rank = c.get<uint32_t>();
    for (uint32_t r = 0; r < rank; ++r)
      c.get<uint64_t>();
    c.get<uint32_t>(); // type: the map's codec is authoritative
    table_[name] = c.get<uint64_t>();
  }
  dataStart_ = (std::size_t(c.p - base_) + 31) / 32 * 32;
  parse_map(mapJson_);
}

void Checkpoint::parse_map(const std::string &text) {
  json m = json::parse(text);
  const std::string fmt = m["contract"]["format_version"];
  if ((fmt != "ggml-qwen35-mapped-0.1" && fmt != "ggml-inkling2-mapped-0.1" && fmt != "ggml-qwen4-mapped-0.1" &&
       fmt != "ggml-gemma4-mapped-0.1") ||
      m["contract"]["execution_profile"] != "protected-a8")
    throw Error("unsupported model-map contract");
  const json &c = m["model_components"]["text"]["config"];
  Config &k = config_;
  k.modelType = c.value("model_type",
      fmt == "ggml-inkling2-mapped-0.1" ? "inkling2_loop_text" :
      fmt == "ggml-gemma4-mapped-0.1" ? "gemma4" : "qwen35");
  k.hidden = c["hidden_size"];
  k.layers = c["num_hidden_layers"];
  k.heads = c["num_attention_heads"];
  k.kvHeads = c["num_key_value_heads"];
  k.headDim = c["head_dim"];
  if (c.contains("num_experts")) {
    k.experts = c["num_experts"];
    k.topK = c["num_experts_per_tok"];
    k.expertFf = c["moe_intermediate_size"];
  }
  k.vocab = c["vocab_size"];
  k.eps = c["rms_norm_eps"].get<float>();
  if (fmt == "ggml-inkling2-mapped-0.1") {
    k.unpaddedVocab = c.value("unpadded_vocab_size", k.vocab);
    k.convKernel = c["sconv_kernel_size"];
    k.swaWindow = c["sliding_window_size"];
    k.dRel = c["d_rel"];
    k.relExtent = c["rel_extent"];
    k.qkClip = c["qk_l2_clip_threshold"].get<float>();
    k.relClip = c["rel_l2_clip_threshold"].get<float>();
    k.logScaleFloor = c["log_scaling_n_floor"];
    k.logScaleAlpha = c["log_scaling_alpha"].get<float>();
    k.attnResBlock = c["n_layers_per_attn_res_block"];
    k.situBeta = c["mlp_gate_softcap"].get<float>();
    k.situLinearBeta = c["mlp_up_softcap"].get<float>();
    k.routeScale = c["route_scale"].get<float>();
    k.logitSoftcap = c.value("final_logit_softcapping", 0.0f);
    if (c.contains("loop_config")) {
      k.loopStart = c["loop_config"]["core_start"];
      k.loopEnd = c["loop_config"]["core_end"];
      k.loopPasses = c["loop_config"]["num_passes"];
      k.loopGateRank = c["loop_config"]["gate_rank"];
    }
    for (auto &sw : c["sliding_window_pattern"]) {
      bool s = sw.get<bool>();
      k.isSwa.push_back(s);
      k.fullAttention.push_back(!s);
    }
  } else if (fmt == "ggml-gemma4-mapped-0.1") {
    k.headDimSwa = c.value("head_dim_swa", k.headDim);
    k.valueDim = c.value("value_dim", k.headDim);
    k.valueDimSwa = c.value("value_dim_swa", k.headDimSwa);
    k.ropeTheta = c.value("rope_theta", 1000000.0f);
    k.ropeThetaSwa = c.value("rope_theta_swa", 10000.0f);
    k.rotaryDim = c.value("rope_dim", k.headDim);
    k.ropeDimSwa = c.value("rope_dim_swa", k.headDimSwa);
    k.slidingWindow = c.value("sliding_window", 512u);
    k.sharedKvLayers = c.value("shared_kv_layers", 18u);
    k.perLayerInputDim = c.value("per_layer_input_dim", 256u);
    k.finalLogitSoftcap = c.value("final_logit_softcapping", 30.0f);
    k.logitSoftcap = k.finalLogitSoftcap;  // Keep both fields in sync
    k.contextLength = c.value("context_length", 131072u);
    k.ffnLength = c.value("feed_forward_length", 10240u);
    // Handle both layer_types (string array) and sliding_window_pattern (bool array)
    if (c.contains("layer_types")) {
      for (auto &t : c["layer_types"])
        k.fullAttention.push_back(t == "full_attention");
    } else if (c.contains("sliding_window_pattern")) {
      // sliding_window_pattern: true = sliding (not global), false = global
      // Convert to fullAttention: true = global, false = sliding
      for (auto &isSliding : c["sliding_window_pattern"])
        k.fullAttention.push_back(!isSliding.get<bool>());
    }
  } else {
    k.rotaryDim = uint32_t(k.headDim * c["rope_parameters"]["partial_rotary_factor"].get<double>());
    k.ropeTheta = c["rope_parameters"]["rope_theta"].get<float>();
    k.linKeyHeads = c["linear_num_key_heads"];
    k.linValueHeads = c["linear_num_value_heads"];
    k.linKeyDim = c["linear_key_head_dim"];
    k.linValueDim = c["linear_value_head_dim"];
    k.convKernel = c["linear_conv_kernel_dim"];
    k.sharedFf = c["shared_expert_intermediate_size"];
    for (auto &t : c["layer_types"])
      k.fullAttention.push_back(t == "full_attention");
    if (fmt == "ggml-qwen4-mapped-0.1") {
      k.hcCount = c["hc_count"];
      k.hcLowrank = c["hc_lowrank"];
      k.indexerHeads = c["indexer_n_heads"];
      k.indexerHeadDim = c["indexer_head_dim"];
      k.indexerBudget = c["indexer_budget"];
      k.indexerPool = c["indexer_compress_ratio"];
      if (c.contains("ple_layers")) {
        for (auto &v : c["ple_layers"]) k.pleLayers.push_back(v.get<uint32_t>());
        k.pleNgramSize = c.value("ple_ngram_size", 3u);
        k.pleHeadsPerNgram = c.value("ple_heads_per_ngram", 8u);
        k.pleHeadDim = c.value("ple_head_dim", 128u);
        k.pleConvKernel = c.value("ple_conv_kernel", 4u);
        k.pleEosTokenId = c.value("ple_eos_token_id", 248044);
        for (auto &v : c["ple_layer_multipliers"]) k.pleMultipliers.push_back(v.get<uint64_t>());
        for (auto &v : c["ple_head_offsets"]) k.pleHeadOffsets.push_back(v.get<int64_t>());
        for (auto &v : c["ple_head_vocab_sizes"]) k.pleHeadVocabSizes.push_back(v.get<int64_t>());
      }
    }
  }

  for (auto &e : m["storage"]) {
    std::string name = e["name"];
    auto it = table_.find(name);
    if (it == table_.end())
      it = table_.find(gguf_name(name, k.layers));
    std::string g = gguf_name(name, k.layers);
    if (it == table_.end())
      throw Error("tensor missing from GGUF table: " + g);
    uint64_t off = dataStart_ + it->second, bytes = e["bytes"];
    if (off + bytes > size_)
      throw Error("tensor beyond end of file: " + name);
    storage_[name] = {off, bytes};
  }
  for (auto &w : m["weights"]) {
    Weight x;
    x.name = w["name"];
    x.codec = parse_codec(w["codec"]);
    x.core = w["core"];
    auto &shape = w["shape"];
    if (shape.size() == 2) {
      x.n = shape[0];
      x.k = shape[1];
    } else {
      x.n = 1;
      x.k = shape[0];
    }
    if (w.contains("input_scale")) x.inputScale = w["input_scale"];
    if (w.contains("output_scale")) x.outputScale = w["output_scale"];
    if (w.contains("signs")) x.signs = w["signs"];
    if (w.contains("corrections")) x.corrections = w["corrections"];
    if (w.contains("rotation")) {
      auto &r = w["rotation"];
      uint32_t blk = r["block"];
      if ((blk != 128 && blk != 256 && blk != 512) || r["kind"] != "normalized_signed_hadamard" ||
          r["order"] != "signs_then_hadamard_then_input_scale")
        throw Error("unsupported rotation on " + x.name);
      x.rotated = true;
      x.hadamardBlock = blk;
    }
    if (x.codec == Codec::SHI4P) {
      auto &q = w["quantization"];
      if (q["bits"] != 4 || q["group"] != 8 || q["append_bits"] != 4 || q["shift_bits"] != 0 ||
          q["saturation"] != "int8" || q["layout"] != "planar" || x.corrections.empty())
        throw Error("unsupported SHI4 layout on " + x.name);
    } else if (w.contains("quantization")) {
      auto &q = w["quantization"];
      if (q["group"] != 8 || q["append_bits"] != 1 || q["shift_bits"] != 1 ||
          q["drop_lsb_bits"] != 0 || q["saturation"] != "none" ||
          q["order"] != "append_then_shift" || q["base_signed"] != true ||
          q["correction"] != "unsigned_append" || q["bits"] != codec_bits(x.codec))
        throw Error("unsupported SQ reconstruction on " + x.name);
    }
    if (w.contains("input_scale_segments"))
      for (auto &s : w["input_scale_segments"])
        x.segments.push_back({s["begin"], s["end"], s["scale_index"]});
    weights_[x.name] = std::move(x);
  }
  for (auto &[name, p] : m["parameters"].items()) {
    if (p.contains("tensor")) {
      paramTensor_[name] = p["tensor"];
    } else {
      std::vector<Part> parts;
      for (auto &part : p["parts"])
        parts.push_back({part["tensor"], part["range"][0], part["range"][1]});
      params_[name] = std::move(parts);
    }
  }
  hasMtp_ = weights_.count("mtp.input_projection") != 0 &&
            weights_.count("mtp.layers.0.attention.query") != 0 &&
            weights_.count("mtp.layers.0.moe.experts.0.gate") != 0;
  if (m.contains("mtp_proposal") && m["mtp_proposal"].contains("token_ids")) {
    const std::string b64 = m["mtp_proposal"]["token_ids"].get<std::string>();
    static const int8_t dec[128] = {
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,62,-1,-1,-1,63,
        52,53,54,55,56,57,58,59,60,61,-1,-1,-1,-1,-1,-1,
        -1, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9,10,11,12,13,14,
        15,16,17,18,19,20,21,22,23,24,25,-1,-1,-1,-1,-1,
        -1,26,27,28,29,30,31,32,33,34,35,36,37,38,39,40,
        41,42,43,44,45,46,47,48,49,50,51,-1,-1,-1,-1,-1};
    std::vector<uint8_t> raw;
    raw.reserve(b64.size() * 3 / 4);
    uint32_t acc = 0;
    int bits = 0;
    for (unsigned char ch : b64) {
      if (ch == '=') break;
      if (ch >= 128 || dec[ch] < 0) continue;
      acc = (acc << 6) | uint32_t(dec[ch]);
      bits += 6;
      if (bits >= 8) {
        bits -= 8;
        raw.push_back(uint8_t((acc >> bits) & 0xFFu));
      }
    }
    mtpProposal_.resize(raw.size() / 4);
    std::memcpy(mtpProposal_.data(), raw.data(), mtpProposal_.size() * 4);
  }
}

Bytes Checkpoint::tensor(const std::string &name) const {
  if (auto dit = direct_.find(name); dit != direct_.end())
    return dit->second;
  auto it = storage_.find(name);
  if (it == storage_.end())
    throw Error("no tensor " + name);
  return {base_ + it->second.first, it->second.second};
}

uint64_t Checkpoint::tensor_size(const std::string &name) const {
  if (auto sit = scatter_.find(name); sit != scatter_.end()) {
    uint64_t tot = 0;
    for (const auto &b : sit->second) tot += b.size;
    return tot;
  }
  return tensor(name).size;
}

const std::vector<Bytes> *Checkpoint::scatter(const std::string &name) const {
  auto it = scatter_.find(name);
  return it == scatter_.end() ? nullptr : &it->second;
}

const Weight &Checkpoint::weight(const std::string &name) const {
  auto it = weights_.find(name);
  if (it == weights_.end())
    throw Error("no weight " + name);
  return it->second;
}

std::vector<Slice> Checkpoint::slices(const std::string &param) const {
  std::vector<Slice> out;
  if (auto t = paramTensor_.find(param); t != paramTensor_.end()) {
    const Weight &w = weight(t->second);
    out.push_back({&w, 0, w.n});
    return out;
  }
  auto it = params_.find(param);
  if (it == params_.end())
    throw Error("no parameter " + param);
  for (auto &p : it->second) {
    const Weight &w = weight(p.tensor);
    if (p.e0 % w.k || p.e1 % w.k)
      throw Error("parameter slice not row aligned: " + param);
    out.push_back({&w, p.e0 / w.k, p.e1 / w.k});
  }
  return out;
}

const std::string &Checkpoint::param_tensor(const std::string &param) const {
  auto it = paramTensor_.find(param);
  if (it == paramTensor_.end())
    throw Error("no whole-tensor parameter " + param);
  return weight(it->second).core;
}

std::vector<float> Checkpoint::bf16_vector(const std::string &name) const {
  Bytes b = tensor(name);
  std::vector<float> v(b.size / 2);
  for (std::size_t i = 0; i < v.size(); ++i) {
    uint32_t u = uint32_t(b.data[2 * i] | (b.data[2 * i + 1] << 8)) << 16;
    std::memcpy(&v[i], &u, 4);
  }
  return v;
}

std::vector<float> Checkpoint::f32_vector(const std::string &name) const {
  Bytes b = tensor(name);
  std::vector<float> v(b.size / 4);
  std::memcpy(v.data(), b.data, b.size);
  return v;
}

std::string Checkpoint::resource(const std::string &name) const {
  Bytes b = tensor(name);
  return std::string(reinterpret_cast<const char *>(b.data), b.size);
}

} // namespace sq
