// Qwen3.6-35B-A3B decode on Vulkan from a Shifter SQ4 checkpoint.
#pragma once

#include "checkpoint.hpp"
#include "dspark.hpp"
#include "ple.hpp"
#include "vision.hpp"
#ifdef WITH_HSA
#include "hsa_rt.hpp"
#endif
#include "vk.hpp"

#include <array>
#include <functional>
#include <map>
#include <memory>
#include <set>
#include <string>
#include <vector>

namespace eng {

struct Options {
  uint32_t capacity = 204800; // KV positions (200K sparse paged by default)
  bool verbose = false;
  bool timing = false; // per-stage GPU timestamps
  bool trace = false;  // keep the residual after every layer (last_trace)
  bool a4 = false;     // prefill SHI4 projections with A4 activations (3-product profile)
  bool a4hsa = false;  // ... on native INT4 WMMA through HSA (experimental, see README)
  std::filesystem::path hipDir; // a4.hsaco, gemm.hsaco (default: spv/../hip)
  uint32_t chunk = 4096; // prefill tokens per batch
  uint32_t layersPerSubmit = 2; // prefill layers per GPU submission
  bool mtp = false;             // load MTP/DSpark weights and maintain draft KV cache
  uint32_t specK = 0;           // speculative draft tokens per step (0 = off; >0 enables mtp)
  uint32_t mtpVocab = 32768;    // MTP draft shortlist size (0 = full vocab)
  bool mtpVocabSet = false;
  std::filesystem::path draft;  // optional DSpark draft GGUF for Inkling-2-Mini
  std::filesystem::path engram; // optional PLE engram GGUF for Qwen4-35B-A3B
  std::filesystem::path mmproj; // optional vision mmproj GGUF for Qwen4-35B-A3B
};

struct ImageSpan {
  uint32_t tokenOffset = 0; // start offset in prefill token ids
  uint32_t nx = 0, ny = 0;  // merged visual grid dimensions
  std::vector<float> emb;   // [nx * ny * hidden] FP32 from VisionModel
};

class Model {
public:
  Model(const std::filesystem::path &gguf, const std::filesystem::path &spvDir, Options o);
  ~Model();

  const sq::Config &config() const { return ck_.config(); }
  const sq::Checkpoint &checkpoint() const { return ck_; }
  uint32_t position() const { return pos_; }
  uint32_t capacity() const { return opt_.capacity; }
  void reset();
  // Prefix reuse: save / restore the recurrent state and position (and the
  // logits of the last step) in a GPU-side slot. When saveKv is true, also
  // saves kv_[0..pos) so the snapshot survives unrelated resets/overwrites.
  void snapshot(uint32_t slot, bool saveKv = false);
  bool save_snapshot(uint32_t slot, const std::filesystem::path &path);
  bool load_snapshot(uint32_t slot, const std::filesystem::path &path);
  void free_snapshot(uint32_t slot);
  uint64_t gpu_allocated() const { return gpu_.allocated(); }
  const vk::Info &gpu_info() const { return gpu_.info(); }
  void prefill(const std::vector<uint32_t> &ids);
  void prefill_multimodal(const std::vector<uint32_t> &ids, const std::vector<ImageSpan> &images);
  VisionModel *vision() { return vision_.get(); }
  bool vision_enabled() const { return vision_ != nullptr; }
  using ProgressFn = std::function<void(uint32_t doneTokens, uint32_t totalTokens)>;
  void set_progress_cb(ProgressFn cb) { progressCb_ = std::move(cb); }
  // Prefill `ids`, returning log p(targets[i] | ids[0..i]) for every position.
  std::vector<float> prefill_logprobs(const std::vector<uint32_t> &ids,
                                      const std::vector<uint32_t> &targets);
  bool restore(uint32_t slot);
  const std::vector<float> &current_logits() const { return lastLogits_; }
  bool mtp_enabled() const { return mtpEnabled_; }
  bool dspark_enabled() const { return dspark_ != nullptr; }
  uint32_t spec_k() const { return mtpEnabled_ ? opt_.specK : 0u; }
  const std::vector<uint32_t> &mtp_shortlist() const {
    return dspark_ ? dspark_->shortlist() : mtpVocabIds_;
  }
  std::vector<uint32_t> dspark_draft_block(uint32_t anchorTok, uint32_t K,
                                           std::vector<std::vector<float>> *outLogits = nullptr,
                                           bool adaptive = true);
  // Run one MTP draft step at MTP position `mtpPos` given `token` and hidden
  // state (either `useChainHidden == false` -> main model's last hidden state,
  // or `true` -> previous MTP step's output hidden state). Writes draft logits
  // (full vocab if `!useShortlist`, or `mtpShortlist_` entries) and updates
  // `mtp_chain_h` with the post-final_norm hidden state for chaining.
  std::vector<float> mtp_draft(uint32_t token, uint32_t mtpPos, bool useChainHidden,
                               bool useShortlist);
  uint32_t mtp_draft_greedy(uint32_t token, uint32_t mtpPos, bool useChainHidden,
                            bool useShortlist, float *peakOut = nullptr);
  // Small-batch speculative verification (2 <= tokens.size() <= MaxVerify):
  // snapshots GDN state, runs all tokens in one GPU submission, returns all T
  // full-vocab logit vectors without advancing pos_. Follow with verify_commit.
  static constexpr uint32_t MaxVerify = 8;
  uint32_t max_verify() const { return isInkling_ ? 8u : 5u; }
  bool is_inkling() const { return isInkling_; }
  bool is_qwen4() const { return isQwen4_; }
  void verify_forward(const std::vector<uint32_t> &tokens,
                      std::vector<std::vector<float>> &outLogits);
  // Commit the first `keep` tokens (1 <= keep <= tokens.size()) from the last
  // verify_forward: rolls back GDN state if keep < tokens.size(), refreshes
  // MTP KV for accepted tokens, updates mtp_last_h, advances pos_ += keep.
  void verify_commit(const std::vector<uint32_t> &tokens, uint32_t keep,
                     const std::vector<float> &finalLogits, bool mtpHasFirst = true);
  // Debug: run one layer at position() on residual x (state as it stands).
  std::vector<float> layer_once(uint32_t layer, const std::vector<float> &x,
                                std::vector<uint32_t> *experts = nullptr);
  // Debug: one projection (A8 quant + GEMV) of weight `name`, expert slice
  // `expert` (its input-scale segment), on an FP32 input.
  std::vector<float> probe(const std::string &name, uint32_t expert, const std::vector<float> &input);
  // Feed one token at position(); returns the logits (vocab floats). With
  // stopAfter >= 0, returns the residual stream after that layer instead
  // (debug), and the position still advances.
  std::vector<float> step(uint32_t token, int stopAfter = -1);
  // GPU time of the last step in ms, by stage, when Options::timing is set.
  std::map<std::string, double> last_timing() const { return timing_; }
  std::map<std::string, double> dspark_timing() const;
  const std::vector<float> &last_trace() const { return trace_; }

private:
  struct Seg;
  uint64_t addr(const std::string &tensor);
  void upload_weights();
  void mtp_draft_forward(uint32_t token, uint32_t mtpPos, bool useChainHidden,
                         bool useShortlist, bool gpuArgmax);
  void record_layer(uint32_t layer, bool normDone = false, uint64_t nextNormW = 0);
  void record_linear(const std::string &weight, uint64_t in, uint64_t out, uint32_t slotBase);
  void record_linear_quant(const sq::Weight &w, uint64_t in, uint32_t slotBase, bool swiglu = false);
  void record_linear_gemv(const sq::Weight &w, uint64_t out, uint32_t slotBase);
  void record_quant(uint64_t x, uint64_t signs, uint64_t scaleIn, uint64_t sel, uint32_t K,
                    uint32_t xStride, uint32_t rowBase, uint32_t slot, uint32_t count,
                    uint64_t scaleMap = 0, bool swiglu = false);
  std::vector<uint32_t> expert_scale_rows(const sq::Weight &w) const;
  uint64_t scale_map(const sq::Weight &w);
  void record_norm(uint64_t x, const std::string &param, uint64_t y, uint32_t n, uint32_t rows,
                   bool offset, uint64_t gate = 0);
  void stamp(const char *what);
  void record_head();
  void record_mtp_kv_single(uint64_t embAddr, uint64_t hidAddr, uint32_t mtpPos);
  void record_mtp_kv_batch(uint64_t embAddr, uint64_t hidAddr, uint32_t Tn, uint32_t mtpPos0);
  void embed_token(uint32_t token, float *dst) const;
  uint32_t kv_slice_count() const;
  void ensure_kv(uint32_t needPositions);
  void collect_timing();
  // ---- A4 prefill on native INT4 WMMA (HSA), see prefill.cpp
  void init_a4();
  uint8_t *hsa(const std::string &tensor);   // HSA address of a resident tensor
  uint8_t *bh(const char *region);           // HSA address of a prefill scratch region
  void a4_flush();                           // finish recorded Vulkan work, then HSA may run
  void a4_resume();                          // start recording Vulkan work again
  void a4_linear(const std::string &weight, const char *in, uint32_t tokens, const char *y,
                 uint32_t ldy, uint32_t split = 0, const char *y2 = nullptr, uint32_t ldy2 = 0);
  void a4_experts(const sq::Weight &w, const char *in, uint32_t inStride, bool gather,
                  uint32_t tokens, const char *y);
  double hipSeconds(const char *stage, double s);
  void vk_a4_linear(const std::string &weight, const char *in, uint32_t tokens, const char *y, uint32_t ldy,
                    uint32_t split, const char *y2, uint32_t ldy2);
  void vk_a4_experts(const sq::Weight &w, const char *in, uint32_t inStride, bool gather, uint32_t tokens,
                     const char *y);
  void prep_qs_vk();
 public:
  // Debug: A4 projection (Vulkan path) of a dense SHI4 weight on Tn input rows.
  std::vector<float> probe_a4(const std::string &name, const std::vector<float> &x, uint32_t tokens);
 private:
  void alloc_batch();
  void batch_layer(uint32_t layer, uint32_t tokens, uint32_t pos0);
  uint32_t fa_splits(uint32_t tokens, uint32_t pos0, uint32_t &kbPer) const;
  void batch_proj(const std::string &weight, const char *in, uint32_t tokens, const char *y,
                  uint32_t ldy, uint32_t split = 0, const char *y2 = nullptr, uint32_t ldy2 = 0,
                  bool inFp16 = false, bool outFp16 = false);
  void batch_linear(const std::string &weight, uint64_t in, uint32_t tokens, uint64_t y,
                    uint32_t ldy, uint32_t split = 0, uint64_t y2 = 0, uint32_t ldy2 = 0,
                    bool inFp16 = false, bool outFp16 = false);
  void verify_linear(const std::string &weight, uint64_t in, uint32_t tokens, uint64_t y,
                     uint32_t ldy, uint32_t split = 0, uint64_t y2 = 0, uint32_t ldy2 = 0,
                     bool swiglu = false, uint32_t xStride = 0);
  void verify_layer(uint32_t layer, uint32_t tokens, uint32_t pos0, uint32_t gdnIdx, uint32_t attnIdx);
  void inkling_init(const std::filesystem::path &spv);
  void inkling_upload_weights();
  void inkling_alloc_batch();
  void inkling_layer(uint32_t slot, uint32_t phys, uint32_t T, uint32_t pos0, uint64_t xAddr,
                     std::vector<uint64_t> &blocks, uint64_t msgAddr, bool batchMode,
                     bool verifyMode = false, uint64_t specRingBase = 0, uint64_t specRingStride = 0);
  void inkling_head(uint64_t xAddr, const std::vector<uint64_t> &blocks, uint64_t outLogits,
                    const vk::Buffer *tapBuf = nullptr, uint64_t tap48Off = 0);
  void inkling_head_batch(uint32_t T, uint64_t xAddr, const std::vector<uint64_t> &blocks,
                          uint64_t outLogits, uint64_t tap48Addr);
  void inkling_verify_forward(const std::vector<uint32_t> &tokens,
                              std::vector<std::vector<float>> &outLogits);
  void inkling_verify_commit(const std::vector<uint32_t> &tokens, uint32_t keep,
                             const std::vector<float> &finalLogits);
  std::vector<float> inkling_step(uint32_t token, int stopAfter);
  void inkling_prefill(const std::vector<uint32_t> &ids);
  void inkling_dense_proj(const std::string &weight, uint64_t in, uint32_t T, uint64_t y,
                          bool useGemm, uint32_t K, uint32_t N, bool f32W, bool inFp16 = false);
  void inkling_quant_linear(const std::string &weight, uint64_t in, uint32_t T, uint64_t y,
                            bool batchMode);
  // ---- Qwen4-35B-A3B (HC + GDN-sigmoid + QSA + PLE + MTP), see qwen4.cpp
  void qwen4_init(const std::filesystem::path &spv);
  void gemma4_init(const std::filesystem::path &spv);
  void gemma4_upload_weights();
  void gemma4_alloc_buffers();
  void gemma4_setup_pipelines(const std::filesystem::path &spv);
  std::vector<float> gemma4_step(uint32_t token, int stopAfter);
  void gemma4_embed_token(uint32_t token, float *dst);
  void qwen4_upload_weights();
  void qwen4_alloc_batch();
  void qwen4_reset();
  void gemma4_reset();
  void qwen4_ensure_qsa(uint32_t needPositions);
  void qwen4_hc_mix(const std::string &prefix, bool hasInject, uint64_t xn, uint32_t T,
                    uint64_t curOut, uint64_t injOut, bool batchMode, bool verifyMode,
                    bool a8Ready = true, bool outFp16 = false);
  void qwen4_linear(const std::string &weight, uint64_t in, uint32_t T, uint64_t y,
                    uint32_t ldy, uint32_t split, uint64_t y2, uint32_t ldy2,
                    bool batchMode, bool verifyMode, bool inFp16 = false, bool outFp16 = false,
                    bool swiglu = false, uint32_t xStride = 0);
  void qwen4_record_qsa_layer(const std::string &p, uint32_t attnIdx, uint64_t cur, uint32_t T,
                              uint32_t pos0, uint64_t outAddr, bool batchMode, bool verifyMode,
                              bool outFp16, bool inFp16 = false);
  void qwen4_layer_decode(uint32_t i, uint32_t pos0, uint32_t gdnIdx, uint32_t attnIdx,
                          bool normDone, uint64_t nextNormW);
  void qwen4_layer_batch(uint32_t i, uint32_t Tn, uint32_t pos0, uint32_t gdnIdx, uint32_t attnIdx,
                         bool normDone, uint64_t nextNormW);
  void qwen4_layer_verify(uint32_t i, uint32_t Tn, uint32_t pos0, uint32_t gdnIdx, uint32_t attnIdx,
                          bool normDone, uint64_t nextNormW);
  void qwen4_head(uint64_t xnAddr, uint32_t T, uint64_t outLogits, bool batchMode, bool verifyMode,
                  bool a8Ready = true);
  void qwen4_mtp_kv(uint64_t embAddr, uint64_t hidAddr, uint32_t T, uint32_t mtpPos0,
                    bool batchMode, bool verifyMode);
  void qwen4_mtp_draft_forward(uint32_t token, uint32_t mtpPos, bool useChainHidden,
                               bool useShortlist, bool gpuArgmax);
  std::vector<float> qwen4_step(uint32_t token, int stopAfter);
  void qwen4_prefill(const std::vector<uint32_t> &ids, const std::vector<ImageSpan> *images = nullptr);
  void qwen4_verify_forward(const std::vector<uint32_t> &tokens,
                            std::vector<std::vector<float>> &outLogits);
  void qwen4_verify_commit(const std::vector<uint32_t> &tokens, uint32_t keep,
                           const std::vector<float> &finalLogits, bool mtpHasFirst);
  void U32Set(uint32_t expert);
  const vk::Pipeline &sq_pipe(const sq::Weight &w);
  const vk::Pipeline &quant_pipe(uint32_t K, bool swiglu = false, bool inFp16 = false);
  void record_expert_gemv(const sq::Weight &w, uint64_t a8, uint64_t out, uint32_t outStride,
                          uint32_t E);

  sq::Checkpoint ck_;
  std::filesystem::path modelPath_;
  Options opt_;
  vk::Gpu gpu_;
  std::map<std::string, vk::Pipeline> pipe_;
  struct Placed {
    uint32_t arena;
    uint64_t off, size;
  };
  std::map<std::string, Placed> weights_; // tensor -> arena placement
  std::vector<vk::Buffer> arenas_;
  std::vector<const sq::Weight *> shi4Weights_; // A4: weights with qs planes
#ifdef WITH_HSA
  std::unique_ptr<hrt::Runtime> hsa_;
  std::vector<uint8_t *> arenaHsa_;
  uint8_t *batchHsa_ = nullptr;
  std::map<std::string, void *> scaleMapHsa_;
#endif
  std::map<std::string, vk::Buffer> scaleMaps_; // expert -> input-scale row
  std::set<std::string> unitInScale_;           // weights verified to have unit inputScale & unrotated
  vk::Buffer scratch_, state_, kv_, io_, batch_;
  vk::Buffer mtpShortlist_, mtpHeadCore_, mtpHeadScale_, mtpArgmaxBuf_;
  vk::Buffer specState_, specGdnQkv_, specGdnAb_, specHiddens_, specTaps_;
  // Gemma 4 attention scratch buffers
  vk::Buffer scratch_input_, scratch_q_, scratch_k_, scratch_v_, scratch_a8_, scratch_attn_input_, scratch_attn_partial_, scratch_attn_output_, scratch_gate_up_, scratch_gate_, scratch_logits_, scratch_res_;
  // Gemma 4 PLE buffers
  vk::Buffer scratch_ple_proj_, scratch_ple_gated_, scratch_ple_out_;
  uint32_t lastVerifyT_ = 0;
  std::vector<uint32_t> mtpVocabIds_;
  std::unique_ptr<DsparkEngine> dspark_;
  std::unique_ptr<ple::EngramTable> pleTable_;
  std::unique_ptr<VisionModel> vision_;
  bool isInkling_ = false;
  bool isQwen4_ = false;
  bool isGemma4_ = false;
  uint32_t inkSlots_ = 0;
  uint32_t qsaLayers_ = 0;
  uint64_t pleRingOff_ = 0;
  int32_t pleTokenRing_[2] = {-1, -1};
  int32_t mtpPleRing_[2] = {-1, -1};
  vk::Buffer qsaRawK_, qsaPooledK_, specPleNorm_, ropePosBuf_;
  bool mropeActive_ = false;
  int32_t ropeDelta_ = 0;
  std::vector<std::array<uint32_t, 4>> ropeCoords_;
  uint32_t qsaCommitted_ = 0;
  uint32_t kvElemBytes_ = 512;
  bool mtpEnabled_ = false;
  uint32_t mtpKvLayer_ = 0;
  uint32_t gdnLayers_ = 0;
  uint32_t kvCommitted_ = 0;
  std::map<std::string, uint64_t> boff_; // prefill scratch regions
  uint64_t ioLogitsOff_ = 0, ioEmbedOff_ = 0;
  std::map<std::string, uint64_t> off_; // scratch regions (byte offsets)
  uint32_t pos_ = 0;
  std::vector<std::string> stamps_;
  std::map<std::string, double> timing_;
  std::vector<float> trace_;
  std::vector<float> lastLogits_;
  void emit_prefill_progress(uint32_t chunkStart, uint32_t chunkLen, uint32_t total,
                             uint32_t stepDone, uint32_t stepTotal) const {
    if (!progressCb_ || !total || !stepTotal) return;
    uint32_t done = chunkStart + uint32_t((uint64_t(chunkLen) * stepDone) / stepTotal);
    progressCb_(std::min(done, total), total);
  }
  const std::vector<uint32_t> *lpTargets_ = nullptr;
  std::vector<float> lpOut_;
  ProgressFn progressCb_;
  struct Snapshot {
    vk::Buffer state;
    vk::Buffer kv;
    vk::Buffer dsparkKv;
    vk::Buffer qsaRawK;
    vk::Buffer qsaPooledK;
    uint32_t pos = 0;
    bool hasKv = false;
    int32_t pleTokenRing[2] = {-1, -1};
    bool mropeActive = false;
    int32_t ropeDelta = 0;
    std::vector<std::array<uint32_t, 4>> ropeCoords;
    std::vector<float> logits;
    std::vector<float> lastHidden;
    bool valid = false;
  };
  std::vector<Snapshot> snapshots_;
 public:
  std::vector<float> lastMixer_; // layer_once: attention/GDN output
 private:
  // Embedding stays on the host: one INT8 row per token.
  const uint8_t *embed_ = nullptr;
  std::vector<float> embedScaleOut_, embedScaleIn_;
};

} // namespace eng
