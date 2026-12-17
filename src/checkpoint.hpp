// Shifter "qwen35-mapped-sq" GGUF: mmap, tensor table and model map.
// See README.md for the format rules this reader enforces.
#pragma once

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <map>
#include <stdexcept>
#include <string>
#include <vector>

namespace sq {

struct Error : std::runtime_error {
  using std::runtime_error::runtime_error;
};

// SHI4P: shi4-g8-planar-v1, P = clamp(16q + r): codes [N][K/2] in `core`,
// group corrections [N][K/16] in `corrections`.
enum class Codec { BF16, F32, I8, SQ4, SQ5, SQ6, SHI4P, EXL3, Resource };
int codec_bits(Codec c); // 4/5/6 for SQ, 8 for I8, 0 otherwise
std::size_t row_bytes(Codec c, uint64_t k);

struct Bytes {
  const uint8_t *data = nullptr;
  std::size_t size = 0;
};

struct Segment {
  uint64_t begin, end; // rows
  uint32_t scaleIndex;
};

// One stored weight record ("weights" in the model map).
struct Weight {
  std::string name;
  Codec codec;
  uint64_t n = 0, k = 0; // rows, columns (BF16 vectors: n = 1)
  std::string core, inputScale, outputScale, signs; // tensor names ("" if absent)
  std::string corrections;                          // SHI4P group corrections
  std::string suh, svh;                             // EXL3 input/output FP16 sign-scales
  uint32_t exl3Bits = 0;                            // EXL3 bits per weight (3, 4, 5, ...)
  std::vector<Segment> segments;
  bool rotated = false; // signs -> normalized Hadamard -> input scale
  uint32_t hadamardBlock = 0;
};

// A logical parameter's row slice of one weight.
struct Slice {
  const Weight *weight;
  uint64_t row0, row1;
};

struct Config {
  std::string modelType;
  uint32_t hidden = 0, layers = 0, heads = 0, kvHeads = 0, headDim = 0, rotaryDim = 0;
  uint32_t linKeyHeads = 0, linValueHeads = 0, linKeyDim = 0, linValueDim = 0, convKernel = 0;
  uint32_t experts = 0, topK = 0, expertFf = 0, sharedFf = 0, vocab = 0, unpaddedVocab = 0;
  uint32_t swaWindow = 0, dRel = 0, relExtent = 0, attnResBlock = 0, logScaleFloor = 0;
  uint32_t loopStart = 0, loopEnd = 0, loopPasses = 0, loopGateRank = 0;
  float eps = 0, ropeTheta = 0, qkClip = 0, relClip = 0, logScaleAlpha = 0;
  float situBeta = 0, situLinearBeta = 0, routeScale = 1.0f, logitSoftcap = 0;
  std::vector<bool> fullAttention; // per layer
  std::vector<bool> isSwa;         // per layer (Inkling 2)
  // Qwen4 fields
  uint32_t hcCount = 0, hcLowrank = 0;
  uint32_t indexerHeads = 0, indexerHeadDim = 0, indexerBudget = 0, indexerPool = 0;
  std::vector<uint32_t> pleLayers;
  uint32_t pleNgramSize = 0, pleHeadsPerNgram = 0, pleHeadDim = 0, pleConvKernel = 0;
  int32_t pleEosTokenId = 0;
  std::vector<uint64_t> pleMultipliers;
  std::vector<int64_t> pleHeadOffsets;
  std::vector<int64_t> pleHeadVocabSizes;
  // Gemma 4 fields
  uint32_t headDimSwa = 0;       // sliding-window attention head dim
  uint32_t valueDim = 0;         // value head dim (global attention)
  uint32_t valueDimSwa = 0;      // value head dim (sliding-window attention)
  float ropeThetaSwa = 0;        // RoPE theta for sliding-window layers
  uint32_t ropeDimSwa = 0;       // RoPE dimension for sliding-window layers
  uint32_t slidingWindow = 0;    // sliding window size
  uint32_t sharedKvLayers = 0;   // number of shared KV layers
  uint32_t perLayerInputDim = 0; // PLE per-layer input dimension
  float finalLogitSoftcap = 0;   // final logit softcapping value
  uint32_t contextLength = 0;    // trained context length
  uint32_t ffnLength = 0;        // feed-forward intermediate size
};

class Checkpoint {
public:
  explicit Checkpoint(const std::filesystem::path &path);
  ~Checkpoint();
  Checkpoint(const Checkpoint &) = delete;
  Checkpoint &operator=(const Checkpoint &) = delete;

  const Config &config() const { return config_; }
  bool is_exl3() const { return isExl3_; }
  bool has_mtp() const { return hasMtp_; }
  const std::vector<uint32_t> &mtp_proposal() const { return mtpProposal_; }
  Bytes tensor(const std::string &name) const; // by model-map storage name
  bool has_tensor(const std::string &name) const {
    return storage_.count(name) != 0 || direct_.count(name) != 0 || scatter_.count(name) != 0;
  }
  uint64_t tensor_size(const std::string &name) const;
  const std::vector<Bytes> *scatter(const std::string &name) const;
  bool embed_exl3(uint32_t token, float *dst) const;
  void release_exl3_page_cache() const;
  void decode_exl3_head_shortlist(const std::vector<uint32_t> &ids, std::vector<uint8_t> &outSq4,
                                  std::vector<uint16_t> &outScaleBf16) const;
  const Weight &weight(const std::string &name) const;
  // Logical parameter ("text/layers/0/gdn/query") -> slices.
  std::vector<Slice> slices(const std::string &param) const;
  // Name of the tensor behind a whole-tensor parameter (norms, vectors).
  const std::string &param_tensor(const std::string &param) const;
  std::vector<float> bf16_vector(const std::string &tensor) const;
  std::vector<float> f32_vector(const std::string &tensor) const;
  std::string resource(const std::string &name) const;
  std::size_t file_size() const { return size_; }

private:
  void parse_header();
  void parse_map(const std::string &json);
  void load_exl3_dir(const std::filesystem::path &dir);

  struct MappedFile {
    int fd = -1;
    const uint8_t *base = nullptr;
    std::size_t size = 0;
  };
  bool isExl3_ = false;
  std::vector<MappedFile> shards_;
  std::map<std::string, Bytes> direct_;
  std::map<std::string, std::vector<Bytes>> scatter_;
  std::vector<std::vector<uint8_t>> owned_;
  // EXL3 on-the-fly token embedding table (mmap'd, zero extra RAM)
  const uint16_t *exl3EmbedTrellis_ = nullptr;
  uint32_t exl3EmbedRowWords_ = 0;
  uint32_t exl3EmbedGroups_ = 0;
  uint32_t exl3EmbedK_ = 0;
  std::vector<float> exl3EmbedSigns_;

  const uint8_t *base_ = nullptr;
  std::size_t size_ = 0;
  int fd_ = -1;
  std::size_t dataStart_ = 0;
  std::string mapJson_;
  std::map<std::string, uint64_t> table_;               // GGUF name -> offset
  std::map<std::string, std::pair<uint64_t, uint64_t>> storage_; // map name -> (abs offset, bytes)
  std::map<std::string, Weight> weights_;
  struct Part {
    std::string tensor;
    uint64_t e0, e1;
  };
  std::map<std::string, std::vector<Part>> params_;
  std::map<std::string, std::string> paramTensor_;
  Config config_;
  bool hasMtp_ = false;
  std::vector<uint32_t> mtpProposal_;
};

} // namespace sq
