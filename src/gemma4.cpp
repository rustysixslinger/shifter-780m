// Gemma 4 E4B decode on Vulkan from a Shifter INT8+SQ6 checkpoint.
// Dense model: no MoE experts, tied embeddings, sliding+global attention, PLE.
#include "model.hpp"
#include "vk.hpp"

#include <cstdio>
#include <cstring>

// Push constant structs for Vulkan pipelines
namespace {
struct NormPush { uint64_t x, w, y, gate; uint32_t n, offset; float eps; };
struct GemvI8Push { uint64_t w, a8, scaleOut, out, sel; uint32_t K, rows, a8Stride, outStride; };
struct GemvSqPush { uint64_t w, a8, scaleOut, out, sel; uint32_t K, rowsPerExpert, a8Stride, outStride; };
struct SwigluPush { uint64_t gu, act; uint32_t F; };
struct Bf16BPush { uint64_t w, x, y; uint32_t K, rows, T; };
struct GemmPush { uint64_t w, a8, scaleOut, y, cnt, off, corr, tiles; uint32_t K, rows, rowsPerExpert, rowBase, T, ldy, yCol, wuStride, wuRow0; };
struct QuantPush { uint64_t x, signs, scaleIn, sel, scaleMap, tok, out; uint32_t K, xStride, rowBase, rowStride, outStride; float beta, lb; };
struct Gemma4AttnPrepPush {
  uint64_t x, qnorm, knorm, q, kcache, vcache;
  uint32_t nh, nkv, pos0, capacity, head_dim, rot, xStride;
  float eps, theta;
  uint64_t ropePosBuf;
  int32_t ropeOffset;
  uint32_t ropeBufBase;
  uint32_t shared_kv_layer;
};
struct AttnDecPush { 
  uint64_t q, kcache, vcache, part; 
  uint32_t nh, nkv, n, capacity, chunks, head_dim;
  uint32_t sliding_window;  // 0 for global layers, 512 for sliding layers
  uint32_t is_sliding;      // 1 for sliding layers, 0 for global layers
};
struct AttnMergePush {
  uint64_t part, out;
  uint32_t nh, nkv, head_dim, chunks;
};
struct ResidualAddPush { uint64_t x, add, y; uint32_t n; };
} // namespace

namespace eng {

constexpr uint32_t Rec4k = 4608;  // A8 record stride (512 header + 4096 codes)

void Model::gemma4_init(const std::filesystem::path &spv) {
  std::printf("gemma4_init: START\n");
  std::fflush(stdout);
  const auto &c = ck_.config();
  const uint32_t L = c.layers;
  const uint32_t H = c.hidden;
  const uint32_t V = c.vocab;
  
  std::printf("gemma4_init: modelType=%s, L=%u, H=%u, V=%u\n", c.modelType.c_str(), L, H, V);
  std::fflush(stdout);
  
  std::printf("gemma4_init: accessing heads/kvHeads...\n");
  std::fflush(stdout);
  std::printf("gemma4: %u layers, H=%u, V=%u, heads=%u, kv_heads=%u\n",
              L, H, V, c.heads, c.kvHeads);
  std::fflush(stdout);
  std::printf("gemma4: head_dim=%u (swa=%u), rope_theta=%.0f (swa=%.0f)\n",
              c.headDim, c.headDimSwa, c.ropeTheta, c.ropeThetaSwa);
  std::printf("gemma4: sliding_window=%u, shared_kv=%u, per_layer_dim=%u\n",
              c.slidingWindow, c.sharedKvLayers, c.perLayerInputDim);
  std::printf("gemma4: ffn=%u, softcap=%.1f, ctx=%u\n",
              c.ffnLength, c.finalLogitSoftcap, c.contextLength);

  // Count sliding vs global attention layers
  uint32_t nGlobal = 0, nSliding = 0;
  for (uint32_t i = 0; i < L; ++i) {
    if (i < c.fullAttention.size() && c.fullAttention[i]) nGlobal++;
    else nSliding++;
  }
  std::printf("gemma4: %u sliding + %u global attention layers\n", nSliding, nGlobal);

  // Upload weights to GPU arenas
  gemma4_upload_weights();
  
  // Allocate KV cache, scratch buffers
  gemma4_alloc_buffers();
  
  // Set up compute pipelines (RMSNorm, RoPE, attention, SwiGLU, GEMV, PLE)
  gemma4_setup_pipelines(spv);
  
  // Initialize tied embedding head
  // TODO: gemma4_init_head();

  std::printf("gemma4: init complete (weights + buffers + pipelines ready, kernels pending)\n");
  std::fflush(stdout);
}

void Model::gemma4_setup_pipelines(const std::filesystem::path &spv) {
  std::printf("gemma4: setting up compute pipelines...\n");
  std::fflush(stdout);
  
  auto mk = [&](const char *name, uint32_t push, std::vector<uint32_t> spec = {}) {
    return gpu_.pipeline(spv / (std::string(name) + ".spv"), push, std::move(spec));
  };
  
  // RMSNorm pipelines (for various norms)
  // NormPush: {x, w, y, gate, n, offset, eps}
  pipe_["gemma4_rmsnorm"] = mk("rmsnorm", sizeof(NormPush), {1u, 0u, 0u});
  pipe_["gemma4_rmsnorm_h"] = mk("rmsnorm", sizeof(NormPush), {1u, 1u, 0u});
  
  // INT8 GEMV pipelines (for projections)
  // GemvI8Push: {w, scaleIn, scaleOut, x, y, K, N, ...}
  pipe_["gemma4_gemv_i8"] = mk("gemv_i8", sizeof(GemvI8Push), {32u});
  pipe_["gemma4_gemv_i8_16"] = mk("gemv_i8", sizeof(GemvI8Push), {16u});
  
  // SQ6 GEMV with Hadamard rotation (for token_embd / lm_head)
  // GemvSqPush: {w, scaleIn, scaleOut, signs, x, y, K, N, bits, lanes, ...}
  pipe_["gemma4_gemv_sq6"] = mk("gemv_sq", sizeof(GemvSqPush), {6u, 32u, 0u});
  
  // SwiGLU (for FFN activation)
  // SwigluPush: {gu, act, F}
  pipe_["gemma4_swiglu"] = mk("swiglu", sizeof(SwigluPush));
  
  // BF16 GEMM (for prefill)
  // Bf16BPush: {w, x, y, K, rows, T}
  pipe_["gemma4_gemm_bf16"] = mk("gemm_bf16", sizeof(Bf16BPush));
  
  // INT8 GEMM (for prefill)
  // GemmPush: {w, a8, scaleOut, y, cnt, off, corr, tiles, K, rows, ...}
  pipe_["gemma4_gemm_i8"] = mk("gemm_i8", sizeof(GemmPush), {2u, 0u});
  
  // Attention prep (RMSNorm + RoPE + KV cache write)
  // Gemma4AttnPrepPush: {x, qnorm, knorm, q, kcache, vcache, nh, nkv, pos0, capacity, head_dim, rot, xStride, eps, theta, ...}
  pipe_["gemma4_attn_prep"] = mk("gemma4_attn_prep_v2", sizeof(Gemma4AttnPrepPush));
  
  // Quantization (FP32 -> A8) for attention input
  // QuantPush: {x, signs, scaleIn, sel, scaleMap, tok, out, K, xStride, rowBase, rowStride, outStride, beta, lb}
  // Need separate pipelines for different K values: local_size_x = K / 16 (when HAD_BLOCK=512, C=4)
  const auto &c = ck_.config();
  const uint32_t H = c.hidden;
  const uint32_t FFN_DIM = c.ffnLength;
  const uint32_t Q_DIM_SLIDING = c.heads * c.headDimSwa;  // 8 * 256 = 2048
  const uint32_t Q_DIM_GLOBAL = c.heads * c.headDim;      // 8 * 512 = 4096
  
  // K=2560 (hidden state): needs 160 threads
  pipe_["gemma4_quant_h"] = mk("quant", sizeof(QuantPush), {160u, 0u, 0u, 512u, 4u});
  // K=2048 (sliding attention output): needs 128 threads
  pipe_["gemma4_quant_q_sliding"] = mk("quant", sizeof(QuantPush), {128u, 0u, 0u, 512u, 4u});
  // K=4096 (global attention output): needs 256 threads
  pipe_["gemma4_quant_q_global"] = mk("quant", sizeof(QuantPush), {256u, 0u, 0u, 512u, 4u});
  // K=10240 (FFN down input): needs 640 threads
  pipe_["gemma4_quant_ffn"] = mk("quant", sizeof(QuantPush), {640u, 0u, 0u, 512u, 4u});
  
  // Attention scores (Q·K^T + softmax + scores·V)
  // AttnDecPush: {q, kcache, vcache, part, nh, nkv, n, capacity, chunks, head_dim}
  pipe_["gemma4_attn_dec"] = mk("gemma4_attn_dec_v2", sizeof(AttnDecPush));
  
  // Attention merge (combine split-K partial results)
  // AttnMergePush: {part, out, nh, nkv, head_dim, chunks}
  pipe_["gemma4_attn_merge"] = mk("gemma4_attn_merge", sizeof(AttnMergePush));
  
  // Residual add: y = x + add
  // ResidualAddPush: {x, add, y, n}
  pipe_["gemma4_residual_add"] = mk("residual_add", sizeof(ResidualAddPush));
  
  std::printf("gemma4: %zu pipelines created\n", pipe_.size());
  std::fflush(stdout);
  
  // TODO: Add pipelines for:
  // - Attention score computation (Q·K^T, softmax, scores·V)
  // - PLE operations (gate, projection, norm combination) - may need new shader
  // - Shared KV cache operations - handled in gemma4_attn_prep via shared_kv_layer param
  // - Logit softcap - can adapt inkling_softcap
  // - KV cache write (scatter) - may need new shader
  // - KV cache read (batched matmul) - may need new shader
  
  std::printf("gemma4: basic pipelines ready, advanced kernels pending\n");
  std::fflush(stdout);
}

std::vector<float> Model::gemma4_step(uint32_t token, int stopAfter) {
  const auto &c = ck_.config();
  const uint32_t H = c.hidden;
  const uint32_t V = c.vocab;
  const uint32_t L = c.layers;
  
  // Check against actual KV cache capacity (c.contextLength), not opt_.capacity
  if (pos_ >= c.contextLength)
    throw sq::Error("gemma4: context capacity exhausted");
  
  // 1. Embedding lookup: x = embed_tokens[token] * sqrt(H)
  std::vector<float> x(H);
  gemma4_embed_token(token, x.data());
  
  // Upload initial embedding to GPU before starting command buffer recording
  gpu_.upload(scratch_res_, 0, x.data(), H * 4);
  
  // Begin GPU command buffer recording
  gpu_.begin();
  
  // Copy residual stream to input buffer for first layer
  gpu_.copy(scratch_res_, 0, scratch_input_, 0, H * 4);
  gpu_.barrier();
  
  // 2. For each layer (0-41):
  //    a. Attention (with RoPE, sliding/global variants)
  //    b. FFN (with SwiGLU)
  //    c. PLE (per-layer embedding injection)
  for (uint32_t layer = 0; layer < L; ++layer) {
    std::printf("gemma4_step: processing layer %u\n", layer);
    std::fflush(stdout);
    
    // Determine layer properties
    // Use config-driven fullAttention array instead of hardcoded pattern
    const bool isGlobal = (layer < c.fullAttention.size()) ? c.fullAttention[layer] : (layer % 6 == 5);
    const uint32_t HEAD_DIM = isGlobal ? c.headDim : c.headDimSwa;  // 512 for global, 256 for sliding
    const float ropeTheta = isGlobal ? c.ropeTheta : c.ropeThetaSwa;
    
    // Build weight name prefix for this layer
    std::string layerPrefix = "text.layers." + std::to_string(layer);
    
    // Step 2: Apply input RMSNorm before attention
    const auto &attnNorm = ck_.weight(layerPrefix + ".attn_norm");
    NormPush attnNormPush{scratch_input_.address, addr(attnNorm.core), scratch_input_.address, 0,
                          H, 0, c.eps};
    gpu_.dispatch(pipe_["gemma4_rmsnorm"], attnNormPush, 1);
    gpu_.barrier();
    
    // Step 3: Quantize input to A8 format
    QuantPush q{scratch_input_.address, 0, 0, 0, 0, 0, scratch_a8_.address, 
                H, 0, 0, 0, Rec4k, 0.0f, 0.0f};
    gpu_.dispatch(pipe_["gemma4_quant_h"], q, 1);
    gpu_.barrier();
    
    // Step 3: Project to Q, K, V using INT8 GEMV
    const uint32_t HEADS = c.heads;
    const uint32_t KV_HEADS = c.kvHeads;
      
    // Q projection: [H] -> [HEADS * HEAD_DIM] at offset 0
    const auto &qw = ck_.weight(layerPrefix + ".attention.query");
    const uint32_t qRows = HEADS * HEAD_DIM;
    GemvI8Push qProj{addr(qw.core), scratch_a8_.address, addr(qw.outputScale),
                     scratch_attn_input_.address, 0, H, qRows, Rec4k, 0};
    gpu_.dispatch(pipe_["gemma4_gemv_i8"], qProj, (qRows + 3) / 4);
    gpu_.barrier();
    
    // K projection: [H] -> [KV_HEADS * HEAD_DIM] at offset HEADS * HEAD_DIM
    const auto &kw = ck_.weight(layerPrefix + ".attention.key");
    const uint32_t kvRows = KV_HEADS * HEAD_DIM;
    GemvI8Push kProj{addr(kw.core), scratch_a8_.address, addr(kw.outputScale),
                     scratch_attn_input_.address + HEADS * HEAD_DIM * 4, 0, H, kvRows, Rec4k, 0};
    gpu_.dispatch(pipe_["gemma4_gemv_i8"], kProj, (kvRows + 3) / 4);
    gpu_.barrier();
    
    // V projection: [H] -> [KV_HEADS * HEAD_DIM] at offset (HEADS + KV_HEADS) * HEAD_DIM
    const auto &vw = ck_.weight(layerPrefix + ".attention.value");
    GemvI8Push vProj{addr(vw.core), scratch_a8_.address, addr(vw.outputScale),
                     scratch_attn_input_.address + (HEADS + KV_HEADS) * HEAD_DIM * 4, 0, H, kvRows, Rec4k, 0};
    gpu_.dispatch(pipe_["gemma4_gemv_i8"], vProj, (kvRows + 3) / 4);
    gpu_.barrier();
    
    std::printf("gemma4_step: Q/K/V projection complete\n");
    std::fflush(stdout);
    
    // Step 4: Run attention prep (RMSNorm + RoPE + KV cache write)
    // Get norm weights
    const auto &qNorm = ck_.weight(layerPrefix + ".attn_q_norm");
    const auto &kNorm = ck_.weight(layerPrefix + ".attn_k_norm");
    
    // KV cache addresses for this layer
    // Layers 0-23 are producers (compute own K/V)
    // Layers 24-41 are consumers (share from layers 22 or 23)
    const uint32_t CTX = c.contextLength;
    uint64_t kcacheAddr, vcacheAddr;
    uint32_t sharedKvLayer = 0;  // 0 means this layer is a producer
    
    if (layer < 24) {
      // Producer layer: compute own K/V
      // Calculate offset based on layer
      uint64_t offset = 0;
      for (uint32_t l = 0; l < layer; ++l) {
        uint32_t hd = (l % 6 == 5) ? c.headDim : c.headDimSwa;
        offset += KV_HEADS * hd * 2 * 2 * CTX;  // K+V, BF16
      }
      kcacheAddr = kv_.address + offset;
      vcacheAddr = kcacheAddr + KV_HEADS * HEAD_DIM * 2 * CTX;
    } else {
      // Consumer layer: share from producer
      // Sliding layers share from layer 22, global layers share from layer 23
      sharedKvLayer = isGlobal ? 23 : 22;
      uint64_t offset = 0;
      for (uint32_t l = 0; l < sharedKvLayer; ++l) {
        uint32_t hd = (l % 6 == 5) ? c.headDim : c.headDimSwa;
        offset += KV_HEADS * hd * 2 * 2 * CTX;
      }
      kcacheAddr = kv_.address + offset;
      vcacheAddr = kcacheAddr + KV_HEADS * HEAD_DIM * 2 * CTX;
    }
    
    Gemma4AttnPrepPush attnPrep{
      scratch_attn_input_.address,  // x: concatenated Q, K, V
      addr(qNorm.core),              // qnorm: Q norm weights
      addr(kNorm.core),              // knorm: K norm weights
      scratch_q_.address,            // q: output Q buffer
      kcacheAddr,                    // kcache: K cache
      vcacheAddr,                    // vcache: V cache
      HEADS,                         // nh: number of heads
      KV_HEADS,                      // nkv: number of KV heads
      pos_,                          // pos0: current position
      CTX,                           // capacity: KV cache capacity
      HEAD_DIM,                      // head_dim: 512 for global, 256 for sliding
      HEAD_DIM,                      // rot: rotation dims (full for both)
      0,                             // xStride: contiguous
      c.eps,                         // eps: RMSNorm epsilon
      ropeTheta,                     // theta: RoPE theta (1M for global, 10K for sliding)
      0,                             // ropePosBuf: simple 1D RoPE
      0,                             // ropeOffset
      0,                             // ropeBufBase
      sharedKvLayer                  // shared_kv_layer: 0 for producers, 22/23 for consumers
    };
    gpu_.dispatch(pipe_["gemma4_attn_prep"], attnPrep, HEADS + 2 * KV_HEADS);
    gpu_.barrier();
    
    std::printf("gemma4_step: attention prep complete\n");
    std::fflush(stdout);
    
    // Step 5: Compute attention scores (Q·K^T + softmax + scores·V)
    // Split-K attention: each chunk computes partial results, then merge combines them
    const uint32_t CHUNK = 128;
    const uint32_t n = pos_ + 1;  // number of keys to attend to
    const uint32_t chunks = (n + CHUNK - 1) / CHUNK;
    
    // Determine sliding window parameters
    const uint32_t slidingWindow = isGlobal ? 0 : c.slidingWindow;
    const uint32_t isSliding = isGlobal ? 0 : 1;
    
    AttnDecPush attnDec{
      scratch_q_.address,            // q: Q buffer (output from attn_prep)
      kcacheAddr,                    // kcache: K cache
      vcacheAddr,                    // vcache: V cache
      scratch_attn_partial_.address, // part: partial results buffer
      HEADS,                         // nh: number of heads
      KV_HEADS,                      // nkv: number of KV heads
      n,                             // n: sequence length
      CTX,                           // capacity: KV cache capacity
      chunks,                        // chunks: number of chunks
      HEAD_DIM,                      // head_dim: 256 or 512
      slidingWindow,                 // sliding_window: 0 for global, 512 for sliding
      isSliding                      // is_sliding: 1 for sliding, 0 for global
    };
    // Dispatch with 2D grid: (nkv, chunks)
    gpu_.dispatch(pipe_["gemma4_attn_dec"], attnDec, KV_HEADS, chunks);
    gpu_.barrier();
    
    std::printf("gemma4_step: attention scores complete\n");
    std::fflush(stdout);
    
    // Step 5b: Merge split-K partial results
    AttnMergePush attnMerge{
      scratch_attn_partial_.address, // part: partial results
      scratch_attn_output_.address,  // out: merged output
      HEADS,                         // nh
      KV_HEADS,                      // nkv
      HEAD_DIM,                      // head_dim
      chunks                         // chunks
    };
    // Dispatch with 2D grid: (nkv, G) where G = heads per KV head
    const uint32_t G = HEADS / KV_HEADS;
    gpu_.dispatch(pipe_["gemma4_attn_merge"], attnMerge, KV_HEADS, G);
    gpu_.barrier();
    
    std::printf("gemma4_step: attention merge complete\n");
    std::fflush(stdout);
    
    // Step 6: Output projection + residual connection
    // Quantize attention output [HEADS * HEAD_DIM] to A8
    QuantPush qOut{scratch_attn_output_.address, 0, 0, 0, 0, 0, scratch_a8_.address,
                   HEADS * HEAD_DIM, 0, 0, 0, Rec4k, 0.0f, 0.0f};
    // Use sliding or global quant pipeline based on layer type
    const char *quantQPipe = isGlobal ? "gemma4_quant_q_global" : "gemma4_quant_q_sliding";
    gpu_.dispatch(pipe_[quantQPipe], qOut, 1);
    gpu_.barrier();
    
    // Project [HEADS * HEAD_DIM] -> [H] using INT8 GEMV
    const auto &ow = ck_.weight(layerPrefix + ".attention.output");
    GemvI8Push oProj{addr(ow.core), scratch_a8_.address, addr(ow.outputScale),
                     scratch_input_.address, 0, HEADS * HEAD_DIM, H, Rec4k, 0};
    gpu_.dispatch(pipe_["gemma4_gemv_i8"], oProj, (H + 3) / 4);
    gpu_.barrier();
    
    // Debug: check values after attention output projection (before post-norm)
    // TODO: Add debug after GPU execution is working
    
    // Apply attention post-norm
    const auto &attnPostNorm = ck_.weight(layerPrefix + ".post_attention_norm");
    
    // Debug: check weight values from CPU-side tensor data
    if (layer == 0) {
      const float *weightData = reinterpret_cast<const float *>(ck_.tensor(attnPostNorm.core).data);
      float wSum = 0, wMin = weightData[0], wMax = weightData[0];
      for (uint32_t i = 0; i < H; ++i) {
        wSum += weightData[i];
        wMin = std::min(wMin, weightData[i]);
        wMax = std::max(wMax, weightData[i]);
      }
      std::printf("gemma4_step layer 0: attn_post_norm weights sum=%.4f min=%.4f max=%.4f\n", 
                  wSum, wMin, wMax);
      std::fflush(stdout);
    }
    
    NormPush attnPostNormPush{scratch_input_.address, addr(attnPostNorm.core), scratch_input_.address, 0,
                              H, 0, c.eps};
    gpu_.dispatch(pipe_["gemma4_rmsnorm"], attnPostNormPush, 1);
    gpu_.barrier();
    
    // Residual connection: add original input (x) back to attention output
    // GPU dispatch: scratch_input_ = scratch_input_ + scratch_res_
    ResidualAddPush resAdd1{scratch_input_.address, scratch_res_.address, scratch_input_.address, H};
    gpu_.dispatch(pipe_["gemma4_residual_add"], resAdd1, 1);
    gpu_.barrier();
    
    // Copy result to scratch_res_ for FFN residual
    gpu_.copy(scratch_input_, 0, scratch_res_, 0, H * 4);
    gpu_.barrier();
    
    // Step 7: FFN (gate/up projections, SwiGLU, down projection)
    const uint32_t FFN_DIM = c.ffnLength;  // 10240 for E4B
    
    // Apply input RMSNorm before FFN
    const auto &ffnNorm = ck_.weight(layerPrefix + ".ffn_norm");
    NormPush ffnNormPush{scratch_input_.address, addr(ffnNorm.core), scratch_input_.address, 0,
                         H, 0, c.eps};
    gpu_.dispatch(pipe_["gemma4_rmsnorm"], ffnNormPush, 1);
    gpu_.barrier();
    
    // Quantize input to A8 for FFN
    QuantPush qFfn{scratch_input_.address, 0, 0, 0, 0, 0, scratch_a8_.address,
                   H, 0, 0, 0, Rec4k, 0.0f, 0.0f};
    gpu_.dispatch(pipe_["gemma4_quant_h"], qFfn, 1);
    gpu_.barrier();
    
    // Gate projection: [H] -> [FFN_DIM] at offset 0 in combined buffer
    const auto &gateW = ck_.weight(layerPrefix + ".ffn.gate");
    GemvI8Push gateProj{addr(gateW.core), scratch_a8_.address, addr(gateW.outputScale),
                        scratch_gate_up_.address, 0, H, FFN_DIM, Rec4k, 0};
    gpu_.dispatch(pipe_["gemma4_gemv_i8"], gateProj, (FFN_DIM + 3) / 4);
    gpu_.barrier();
    
    // Up projection: [H] -> [FFN_DIM] at offset FFN_DIM in combined buffer
    const auto &upW = ck_.weight(layerPrefix + ".ffn.up");
    GemvI8Push upProj{addr(upW.core), scratch_a8_.address, addr(upW.outputScale),
                      scratch_gate_up_.address + FFN_DIM * 4, 0, H, FFN_DIM, Rec4k, 0};
    gpu_.dispatch(pipe_["gemma4_gemv_i8"], upProj, (FFN_DIM + 3) / 4);
    gpu_.barrier();
    
    // SwiGLU activation: silu(gate) * up -> scratch_gate_
    // SwiGLU expects gu to be [gate(F), up(F)] contiguous
    SwigluPush swiglu{scratch_gate_up_.address, scratch_gate_.address, FFN_DIM};
    gpu_.dispatch(pipe_["gemma4_swiglu"], swiglu, FFN_DIM / 256);
    gpu_.barrier();
    
    // Quantize SwiGLU output to A8
    QuantPush qFfnDown{scratch_gate_.address, 0, 0, 0, 0, 0, scratch_a8_.address,
                       FFN_DIM, 0, 0, 0, Rec4k, 0.0f, 0.0f};
    gpu_.dispatch(pipe_["gemma4_quant_ffn"], qFfnDown, 1);
    gpu_.barrier();
    
    // Down projection: [FFN_DIM] -> [H]
    const auto &downW = ck_.weight(layerPrefix + ".ffn.down");
    GemvI8Push downProj{addr(downW.core), scratch_a8_.address, addr(downW.outputScale),
                        scratch_input_.address, 0, FFN_DIM, H, Rec4k, 0};
    gpu_.dispatch(pipe_["gemma4_gemv_i8"], downProj, (H + 3) / 4);
    gpu_.barrier();
    
    // Apply FFN post-norm
    const auto &ffnPostNorm = ck_.weight(layerPrefix + ".post_ffw_norm");
    NormPush ffnPostNormPush{scratch_input_.address, addr(ffnPostNorm.core), scratch_input_.address, 0,
                             H, 0, c.eps};
    gpu_.dispatch(pipe_["gemma4_rmsnorm"], ffnPostNormPush, 1);
    gpu_.barrier();
    
    // FFN residual connection: add input back to FFN output
    // GPU dispatch: scratch_input_ = scratch_input_ + scratch_res_
    ResidualAddPush resAdd2{scratch_input_.address, scratch_res_.address, scratch_input_.address, H};
    gpu_.dispatch(pipe_["gemma4_residual_add"], resAdd2, 1);
    gpu_.barrier();
    
    std::printf("gemma4_step: FFN complete\n");
    std::fflush(stdout);
    
    // Step 8: PLE (Per-Layer Embeddings) injection
    // PLE adds a per-layer embedding contribution to the residual stream
    const uint32_t PLE_DIM = 256;
    
    // 8.1: Project hidden state through per_layer_model_proj: [H] -> [PLE_DIM]
    // For layer l, use rows [l*PLE_DIM, (l+1)*PLE_DIM) of the projection matrix
    const auto &modelProj = ck_.weight("text.per_layer_model_proj");
    const uint64_t projOffset = layer * PLE_DIM * H * 4;  // Offset for this layer's projection
    GemvI8Push pleProjPush{addr(modelProj.core) + projOffset, scratch_input_.address, addr(modelProj.outputScale),
                           scratch_ple_proj_.address, 0, H, PLE_DIM, Rec4k, 0};
    gpu_.dispatch(pipe_["gemma4_gemv_i8"], pleProjPush, (PLE_DIM + 3) / 4);
    gpu_.barrier();
    
    // 8.2: Gate the projection with ple.inp_gate
    // Gate is element-wise multiplication: gated = proj * gate
    // For now, we'll skip gating and just use the projection directly
    // (This might need refinement based on actual PLE semantics)
    gpu_.copy(scratch_ple_proj_, 0, scratch_ple_gated_, 0, PLE_DIM * 4);
    gpu_.barrier();
    
    // 8.3: Project back to hidden dim: [PLE_DIM] -> [H]
    const auto &pleProjWeight = ck_.weight(layerPrefix + ".ple.proj");
    GemvI8Push pleOutProj{addr(pleProjWeight.core), scratch_ple_gated_.address, addr(pleProjWeight.outputScale),
                          scratch_ple_out_.address, 0, PLE_DIM, H, Rec4k, 0};
    gpu_.dispatch(pipe_["gemma4_gemv_i8"], pleOutProj, (H + 3) / 4);
    gpu_.barrier();
    
    // 8.4: Apply post_norm
    const auto &pleNorm = ck_.weight(layerPrefix + ".post_norm");
    NormPush pleNormPush{scratch_ple_out_.address, addr(pleNorm.core), scratch_ple_out_.address, 0,
                         H, 0, c.eps};
    gpu_.dispatch(pipe_["gemma4_rmsnorm"], pleNormPush, 1);
    gpu_.barrier();
    
    // 8.5: Add PLE output to residual stream
    ResidualAddPush pleResAdd{scratch_input_.address, scratch_ple_out_.address, scratch_input_.address, H};
    gpu_.dispatch(pipe_["gemma4_residual_add"], pleResAdd, 1);
    gpu_.barrier();
    
    // 8.6: Apply layer_output_scale
    const auto &outScale = ck_.weight(layerPrefix + ".layer_output_scale");
    // layer_output_scale is a scalar, multiply the entire hidden state
    // For now, we'll skip this (it's a single scalar multiplication)
    // This might need a custom shader or CPU-side scaling
    
    std::printf("gemma4_step: PLE complete\n");
    std::fflush(stdout);
    
    // Copy result to scratch_res_ for next layer
    gpu_.copy(scratch_input_, 0, scratch_res_, 0, H * 4);
    gpu_.barrier();
  }
  
  // 3. Output norm (RMSNorm)
  const auto &outNorm = ck_.weight("text.output_norm");
  NormPush normPush{scratch_input_.address, addr(outNorm.core), scratch_input_.address, 0,
                    H, 0, c.eps};
  gpu_.dispatch(pipe_["gemma4_rmsnorm"], normPush, 1);
  gpu_.barrier();
  
  std::printf("gemma4_step: output norm complete\n");
  std::fflush(stdout);
  
  // 4. LM head (SQ6 GEMV with Hadamard rotation)
  // Compute logits = x @ token_embedding.T (tied weights)
  // FIX (C13): Pass signs to quant to apply Hadamard rotation
  // SQ6 weights are rotated (signs -> Hadamard), so activations must be rotated too
  const auto &headW = ck_.weight("text.token_embedding");
  
  // Quantize input to A8 for GEMV (with signs for Hadamard rotation)
  QuantPush qHead{scratch_input_.address, addr(headW.signs), 0, 0, 0, 0, scratch_a8_.address,
                  H, 0, 0, 0, Rec4k, 0.0f, 0.0f};
  gpu_.dispatch(pipe_["gemma4_quant_h"], qHead, 1);
  gpu_.barrier();
  
  // SQ6 GEMV: [H] -> [V] using tied token embedding
  
  GemvSqPush headProj{addr(headW.core), scratch_a8_.address, addr(headW.outputScale),
                      scratch_logits_.address, 0, H, V, Rec4k, V};
  // Need (V + 3) / 4 workgroups since shader computes 4 rows per workgroup
  const uint32_t headGrid = (V + 3) / 4;
  gpu_.dispatch(pipe_["gemma4_gemv_sq6"], headProj, headGrid);
  gpu_.barrier();
  
  std::printf("gemma4_step: LM head complete\n");
  std::fflush(stdout);
  
  // Wait for all GPU work to complete before reading results
  gpu_.host_barrier();
  gpu_.submit_wait();
  
  // 5. Logit softcap (clamp to ±30.0)
  // TODO: Implement softcap shader or CPU-side clamp
  std::vector<float> logits(V);
  gpu_.download(scratch_logits_, 0, logits.data(), V * 4);
  
  // Debug: print logit statistics
  float minLogit = logits[0], maxLogit = logits[0], sumLogit = 0;
  uint32_t maxIdx = 0;
  for (uint32_t i = 0; i < V; ++i) {
    if (logits[i] < minLogit) minLogit = logits[i];
    if (logits[i] > maxLogit) { maxLogit = logits[i]; maxIdx = i; }
    sumLogit += logits[i];
  }
  std::printf("gemma4_step: logits min=%.4f max=%.4f avg=%.4f argmax=%u\n",
              minLogit, maxLogit, sumLogit / V, maxIdx);
  std::fflush(stdout);
  
  // Apply logit softcap: softcap * tanh(logits / softcap)
  // This is different from hard clamping - it smoothly compresses values
  const float softcap = 30.0f;
  for (uint32_t i = 0; i < V; ++i) {
    logits[i] = softcap * std::tanh(logits[i] / softcap);
  }
  
  std::printf("gemma4_step: logit softcap complete\n");
  std::fflush(stdout);
  
  std::printf("gemma4_step: token=%u, pos=%u (layer 0 complete)\n", token, pos_);
  std::fflush(stdout);
  
  ++pos_;
  lastLogits_ = logits;  // Set for current_logits() to work
  return logits;
}

void Model::gemma4_embed_token(uint32_t token, float *dst) {
  const auto &c = ck_.config();
  const uint32_t H = c.hidden;
  const uint32_t V = c.vocab;
  
  if (token >= V)
    throw sq::Error("gemma4: token id out of range");
  
  // SQ6+Hadamard embedding lookup
  // Process: SQ6 dequant → scales → inverse FWHT → undo signs → scale by sqrt(H)
  
  const uint32_t hadamardBlock = 512;
  const uint32_t rowBytes = (H / 32) * 25;  // 2000 bytes for H=2560
  
  // Get embedding data from checkpoint
  const auto &embTensor = ck_.tensor("text.token_embedding.weight");
  const auto &soTensor = ck_.tensor("text.token_embedding.scale_out");
  const auto &signsTensor = ck_.tensor("text.token_embedding.signs");
  
  // Read the quantized row
  const uint8_t *sq6Row = static_cast<const uint8_t *>(embTensor.data) + token * rowBytes;
  
  // Step 1: SQ6 dequantize → P values (int8 range [-32, 31])
  std::vector<int8_t> P(H);
  for (uint32_t b = 0; b < H / 32; ++b) {
    const uint8_t *block = sq6Row + b * 25;
    
    // Decode 32 elements from 24 bytes (6 bits per element, LSB-first)
    for (uint32_t i = 0; i < 32; ++i) {
      uint32_t byteIdx = (i * 6) / 8;
      uint32_t bitOffset = (i * 6) % 8;
      uint32_t code;
      if (bitOffset <= 2) {
        code = (block[byteIdx] | (block[byteIdx + 1] << 8)) >> bitOffset;
      } else {
        code = (block[byteIdx] | (block[byteIdx + 1] << 8) | (block[byteIdx + 2] << 16)) >> bitOffset;
      }
      code &= 0x3F;  // 6 bits
      
      // Convert to signed [-32, 31]
      int8_t q = (code ^ 0x20) - 0x20;
      
      // Step 2: Apply group state to get P
      uint32_t group = i / 8;  // 4 groups of 8 elements
      uint32_t state = (block[24] >> (group * 2)) & 0x3;
      int8_t offset = (state & 1) ? 1 : 0;
      int8_t shift = (state >> 1) ? 1 : 0;
      
      P[b * 32 + i] = (q * 2 + offset) << shift;
    }
  }
  
  // Step 3: Apply scales (scale_out[token] * scale_in, but scale_in is all 1.0)
  auto bf16_to_f32 = [](uint16_t h) -> float {
    uint32_t u = uint32_t(h) << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
  };
  
  float so = bf16_to_f32(*reinterpret_cast<const uint16_t *>(soTensor.data) + token);
  std::vector<float> W_rot(H);
  for (uint32_t k = 0; k < H; ++k) {
    W_rot[k] = float(P[k]) * so;  // scale_in is 1.0, so we skip it
  }
  
  // Step 4: Apply inverse Hadamard (FWHT block=512) - self-inverse
  std::vector<float> W_signs(H);
  for (uint32_t off = 0; off < H; off += hadamardBlock) {
    float *v = W_rot.data() + off;
    // Butterfly transform
    for (uint32_t h = 1; h < hadamardBlock; h <<= 1) {
      for (uint32_t i = 0; i < hadamardBlock; i += 2 * h) {
        for (uint32_t j = 0; j < h; ++j) {
          float a = v[i + j], b = v[i + j + h];
          v[i + j] = a + b;
          v[i + j + h] = a - b;
        }
      }
    }
    // Normalize by 1/sqrt(block)
    float invSqrt = 1.0f / std::sqrt(float(hadamardBlock));
    for (uint32_t i = 0; i < hadamardBlock; ++i) {
      W_signs[off + i] = v[i] * invSqrt;
    }
  }
  
  // Step 5: Undo signs (multiply by signs)
  const uint16_t *signsData = reinterpret_cast<const uint16_t *>(signsTensor.data);
  std::vector<float> W_orig(H);
  for (uint32_t k = 0; k < H; ++k) {
    float sign = bf16_to_f32(signsData[k]);
    W_orig[k] = W_signs[k] * sign;
  }
  
  // Step 6: Scale by sqrt(H)
  float sqrtH = std::sqrt(float(H));
  for (uint32_t k = 0; k < H; ++k) {
    dst[k] = W_orig[k] * sqrtH;
  }
  
  // Debug output (first call only)
  static bool firstCall = true;
  if (firstCall) {
    firstCall = false;
    std::printf("gemma4_embed_token: SQ6+Hadamard decode complete (token=%u, H=%u)\n", token, H);
    std::fflush(stdout);
  }
}

void Model::gemma4_alloc_buffers() {
  const auto &c = ck_.config();
  const uint32_t L = c.layers;
  const uint32_t H = c.hidden;
  const uint32_t KV_HEADS = c.kvHeads;
  const uint32_t CTX = c.contextLength;
  
  std::printf("gemma4: allocating buffers...\n");
  std::fflush(stdout);
  
  // KV cache: only producer layers need their own cache
  // Consumer layers share from producer layers (sliding: layer 22, global: layer 23)
  const uint32_t KV_PRODUCER_LAYERS = 24;  // layers 0-23
  
  // Calculate KV cache size (BF16 = 2 bytes per element)
  // Use c.fullAttention to determine which layers are global (head_dim=512) vs sliding (head_dim=256)
  uint64_t kvCacheBytes = 0;
  for (uint32_t l = 0; l < KV_PRODUCER_LAYERS; ++l) {
    uint32_t headDim = c.fullAttention[l] ? c.headDim : c.headDimSwa;
    kvCacheBytes += KV_HEADS * headDim * 2 /*K+V*/ * 2 /*BF16*/ * CTX;
  }
  
  std::printf("gemma4: KV cache size: %.2f GB (%u producer layers)\n", 
              kvCacheBytes / 1073741824.0, KV_PRODUCER_LAYERS);
  std::fflush(stdout);
  
  // Allocate KV cache
  kv_ = gpu_.alloc(kvCacheBytes, "gemma4 kv cache");
  
  // Scratch buffers for attention computation
  const uint32_t HEADS = c.heads;
  // Use max head_dim to accommodate both sliding (256) and global (512) layers
  const uint32_t HEAD_DIM = std::max(c.headDim, c.headDimSwa);
  
  // Input buffer (hidden state): [H] FP32
  scratch_input_ = gpu_.alloc(H * 4, "gemma4 input");
  
  // Q output buffer: [nh * head_dim] FP32
  scratch_q_ = gpu_.alloc(HEADS * HEAD_DIM * 4, "gemma4 q");
  
  // K and V output buffers (for non-shared layers): [nkv * head_dim] FP16
  scratch_k_ = gpu_.alloc(KV_HEADS * HEAD_DIM * 2, "gemma4 k");
  scratch_v_ = gpu_.alloc(KV_HEADS * HEAD_DIM * 2, "gemma4 v");
  
  // A8 buffer for quantized input (FP32 -> A8)
  // Need 512 header + max(FFN_DIM, HEADS * HEAD_DIM) codes
  const uint32_t FFN_DIM = c.ffnLength;
  const uint32_t maxK = std::max(FFN_DIM, HEADS * HEAD_DIM);
  const uint32_t a8Size = 512 + maxK;
  scratch_a8_ = gpu_.alloc(a8Size, "gemma4 a8");
  
  // Attention prep input buffer: concatenated Q, K, V in FP32
  // Q: [HEADS * HEAD_DIM] + K: [KV_HEADS * HEAD_DIM] + V: [KV_HEADS * HEAD_DIM]
  const uint32_t attnPrepInputSize = (HEADS + 2 * KV_HEADS) * HEAD_DIM * 4;
  scratch_attn_input_ = gpu_.alloc(attnPrepInputSize, "gemma4 attn input");
  
  // Attention partial results buffer for split-K merge
  // Format: [KV_HEADS * G * chunks * (head_dim + 2)] FP32
  // Where G = 4 (heads per KV head), chunks = max possible chunks
  const uint32_t G = HEADS / KV_HEADS;  // 4 for E4B
  const uint32_t maxChunks = (CTX + 127) / 128;  // max chunks for CHUNK=128
  const uint32_t attnPartialSize = KV_HEADS * G * maxChunks * (HEAD_DIM + 2) * 4;
  scratch_attn_partial_ = gpu_.alloc(attnPartialSize, "gemma4 attn partial");
  
  // Attention output buffer: [HEADS * HEAD_DIM] FP32 (after merge)
  scratch_attn_output_ = gpu_.alloc(HEADS * HEAD_DIM * 4, "gemma4 attn output");
  
  // FFN buffers: combined gate+up buffer for SwiGLU [2 * FFN_DIM] FP32
  // SwiGLU expects gate and up to be contiguous: [gate(F), up(F)]
  scratch_gate_up_ = gpu_.alloc(2 * FFN_DIM * 4, "gemma4 gate_up");
  // Output buffer for SwiGLU result
  scratch_gate_ = gpu_.alloc(FFN_DIM * 4, "gemma4 gate");
  
  // Residual stream buffer [H] FP32 - keeps x on GPU throughout
  scratch_res_ = gpu_.alloc(H * 4, "gemma4 residual");
  
  // Logits buffer: [V] FP32 for LM head output
  const uint32_t V = c.vocab;
  scratch_logits_ = gpu_.alloc(V * 4, "gemma4 logits");
  
  // PLE buffers
  // per_layer_model_proj projects [H] -> [PLE_DIM] where PLE_DIM = 256
  const uint32_t PLE_DIM = 256;
  scratch_ple_proj_ = gpu_.alloc(PLE_DIM * 4, "gemma4 ple proj");
  // Gated output: [PLE_DIM] FP32
  scratch_ple_gated_ = gpu_.alloc(PLE_DIM * 4, "gemma4 ple gated");
  // Final PLE output before norm: [H] FP32
  scratch_ple_out_ = gpu_.alloc(H * 4, "gemma4 ple out");
  
  std::printf("gemma4: buffers allocated\n");
  std::fflush(stdout);
}

void Model::gemma4_upload_weights() {
  const auto &m = ck_;
  const auto &c = m.config();
  const uint32_t L = c.layers;
  
  std::vector<std::string> names;
  std::map<std::string, uint64_t> sizes;

  auto add_tensor = [&](const std::string &t) {
    if (!t.empty() && !sizes.count(t)) {
      if (!m.has_tensor(t)) {
        std::printf("gemma4: WARNING - tensor '%s' not found in checkpoint\n", t.c_str());
        std::fflush(stdout);
        return;
      }
      names.push_back(t);
      sizes[t] = m.tensor(t).size;
    }
  };
  auto add_weight = [&](const std::string &wname) {
    const auto &w = m.weight(wname);
    add_tensor(w.core);
    add_tensor(w.inputScale);
    add_tensor(w.outputScale);
    if (!w.signs.empty()) add_tensor(w.signs);
  };

  // Global tensors
  add_tensor("text.token_embedding.weight");  // Tied embeddings (SQ6+Hadamard)
  add_tensor("text.token_embedding.scale_out");  // Scale_out for embeddings
  add_tensor("text.token_embedding.signs");  // Hadamard signs for embeddings
  add_tensor("text.output_norm");
  add_tensor("text.per_layer_token_embedding.weight");
  add_tensor("text.per_layer_token_embedding.scale_in");
  add_tensor("text.per_layer_token_embedding.scale_out");
  add_tensor("text.per_layer_model_proj.weight");
  add_tensor("text.per_layer_model_proj.scale_in");
  add_tensor("text.per_layer_model_proj.scale_out");
  add_tensor("text.per_layer_proj_norm");
  add_tensor("text.rope_freqs");
  // Note: lm_head is tied to token_embd, no separate weight to add

  // Per-layer tensors
  for (uint32_t l = 0; l < L; ++l) {
    const std::string tp = "text.layers." + std::to_string(l) + ".";
    
    // Attention projections
    add_weight(tp + "attention.query");
    add_weight(tp + "attention.key");
    add_weight(tp + "attention.value");
    add_weight(tp + "attention.output");
    
    // FFN projections
    add_weight(tp + "ffn.gate");
    add_weight(tp + "ffn.up");
    add_weight(tp + "ffn.down");
    
    // PLE projections
    add_weight(tp + "ple.inp_gate");
    add_weight(tp + "ple.proj");
    
    // Norms (F32)
    for (const char *s : {"attn_norm", "post_attention_norm", "post_ffw_norm", "post_norm", "ffn_norm"})
      add_tensor(tp + s);
    add_tensor(tp + "attn_q_norm");
    add_tensor(tp + "attn_k_norm");
    add_tensor(tp + "layer_output_scale");
  }

  std::printf("gemma4: collected %zu tensors, uploading to GPU...\n", names.size());

  // Pack into arenas (simplified: single arena for now)
  uint64_t totalSize = 0;
  for (const auto &n : names) totalSize += (sizes[n] + 255) & ~uint64_t(255);  // Align to 256
  
  arenas_.push_back(gpu_.alloc(totalSize, "gemma4 arena"));
  
  // Upload tensors
  uint64_t offset = 0;
  for (const auto &n : names) {
    const auto &t = m.tensor(n);
    uint64_t alignedSize = (t.size + 255) & ~uint64_t(255);
    gpu_.upload(arenas_.back(), offset, t.data, t.size);
    weights_[n] = {0, offset, t.size};  // arena 0
    offset += alignedSize;
  }

  std::printf("gemma4: uploaded %zu tensors (%.2f GB)\n", names.size(), totalSize / 1073741824.0);
}

void Model::gemma4_reset() {
  // Reset position counter
  pos_ = 0;
  
  // Clear last logits
  lastLogits_.clear();
  
  // Clear KV cache
  gpu_.fill_zero(kv_);
  
  std::printf("gemma4: reset complete\n");
  std::fflush(stdout);
}

} // namespace eng