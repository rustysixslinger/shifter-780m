// Batched prefill: chunks of up to Options::chunk tokens go through each layer
// together. Projections are INT8 cooperative-matrix GEMMs over A8 records;
// experts run grouped (tokens gathered per expert); the GDN conv/recurrence
// and the attention cache append stay ordered per token. The result is the
// state and last-token logits of the same tokens fed one at a time with
// step(), up to floating-point summation order.
#include "model.hpp"

#include <cstdlib>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <unistd.h>

namespace eng {

namespace {
struct QuantPush { uint64_t x, signs, scaleIn, sel, scaleMap, tok, out; uint32_t K, xStride, rowBase, rowStride, outStride; float beta, lb; };
struct GemmPush { uint64_t w, a8, scaleOut, y, cnt, off, corr, tiles; uint32_t K, rows, rowsPerExpert, rowBase, T, ldy, yCol, wuStride, wuRow0; };
struct NormPush { uint64_t x, w, y, gate; uint32_t n, offset; float eps; };
struct Bf16Push { uint64_t w, x, y; uint32_t K, rows; };
struct PrepPush { uint64_t x, qnorm, knorm, q, kcache, vcache, qh; uint32_t nh, nkv, pos0, capacity, rot, xStride; float eps, theta; uint64_t ropePosBuf = 0; int32_t ropeOffset = 0; uint32_t ropeBufBase = 0; };
struct AttnPush { uint64_t q, kcache, vcache, part; uint32_t nh, nkv, n0, capacity, chunks; };
struct MergePush { uint64_t part, gate, out; uint32_t chunks, n0, gateStride, nh, chunkSize; };
struct TopkPush { uint64_t logits, sel, wts; uint32_t E, K; };
struct SwigluPush { uint64_t gu, act; uint32_t F; };
struct CombinePush { uint64_t x, y, wts; uint32_t n, K; };
struct CombineNormPush { uint64_t x, add, w, y; uint32_t n, offset; float eps; };
struct CombineMoeNormPush { uint64_t x, yd, ys, wts, pos, normW, yn; uint32_t n, K; float eps; };
struct H512Push { uint64_t x, signs, y; uint32_t K; };
struct GroupPush { uint64_t sel, cnt, off, tok, exp, pos, ind, tiles; uint32_t T, K, E, gxGu, gxDn, tm; };
struct CombineMoePush { uint64_t x, yd, ys, wts, pos; uint32_t n, K; };
struct ConvBPush { uint64_t x, w, ring, y, ringOut; uint32_t C, qkHeads, dk, T, xStride; float eps; };
struct FaPush {
  uint64_t qh, kcache, vcache, gate, out;
  uint32_t nh, nkv, pos0, capacity, T, gateStride;
  uint64_t part = 0;    // split-K partials (attn_fa_s)
  uint32_t kbPer = 0, pad = 0;
};
struct FaMergePush { uint64_t part, gate, out; uint32_t splits, T, nh, gateStride; };
struct Bf16BPush { uint64_t w, x, y; uint32_t K, rows, T; };
struct LogprobPush { uint64_t logits, out; uint32_t n, target, slot; };
struct RecBPush { uint64_t qkv, ab, alog, dtb, state, out, normW, gate; uint32_t qkHeads, vHeads, T, C; float eps; };
struct MtpPrepPush { uint64_t emb, hid, embW, hidW, out; uint32_t H, swapOrder; float eps; };
constexpr uint32_t Rec = 4608;      // A8 record stride
constexpr uint64_t WuBytes = 12288ull * 2048; // gathered outlier columns: rows x K of the largest INT8 projection
constexpr uint32_t AttnGroup = 32;  // tokens per batched attention dispatch
std::string L(uint32_t i) { return "text/layers/" + std::to_string(i) + "/"; }
std::string T(uint32_t i) { return "text.layers." + std::to_string(i) + "."; }
} // namespace

void Model::alloc_batch() {
  const auto &c = ck_.config();
  const uint64_t B = opt_.chunk, H = c.hidden, E = c.topK, F = c.expertFf;
  const uint32_t maxChunks = (opt_.capacity + 255) / 256;
  uint64_t at = 0;
  auto region = [&](const char *name, uint64_t bytes) {
    boff_[name] = at;
    at += (bytes + 255) & ~uint64_t(255);
  };
  region("x", B * H * 4);
  region("xn", B * H * 4);
  region("xrot", B * H * 4);
  region("recd", 4 * B * Rec);          // dense projections, up to 4 segments
  region("ucols", 2 * 4 * (4096 + 1));  // INT8 outlier union (up to 2 overlapped segments)
  region("wu", WuBytes);                // INT8 weight columns at the union
  region("rece", E * B * Rec);      // routed experts
  region("big", B * 12288 * 4);
  region("z", B * 4096 * 4);
  region("conv", B * 8192 * 4);
  region("ab", B * 64 * 4);
  region("gdn_o", B * 4096 * 4);
  region("gated", B * 4096 * 4);
  region("q", B * c.heads * 256 * 4);
  region("qh", B * c.heads * 256 * 2);
  region("part", uint64_t(AttnGroup) * c.heads * maxChunks * 258 * 4);
  region("attn_o", B * c.heads * 256 * 4);
  region("tmp", B * H * 4);
  region("rlog", B * (c.experts + 1) * 4);
  region("sel", B * E * 4);
  region("wts", B * (E + 1) * 4);
  region("cnt", c.experts * 4);
  region("off", c.experts * 4);
  region("actExp", c.experts * 4);
  region("tiles", (c.experts + (B * E) / 64 + 64) * 4);
  region("ind", 6 * 4);
  region("rtok", B * E * 4);
  region("rexp", B * E * 4);
  region("pos", B * E * 4);
  region("gu", B * E * 2 * F * 4);
  region("act", B * E * F * 4);
  region("yd", B * E * H * 4);
  region("gus", B * 2 * F * 4);
  region("acts", B * F * 4);
  region("ys", B * H * 4);
  if (opt_.a4) {
    const uint64_t R = std::max<uint64_t>(4, E) * B; // records: segments x tokens, or assignments
    region("a4a", R * 4096 / 2);
    region("a4u", R * 4096 / 16);
    region("a4z", R * 4096 / 16);
    region("a4s", R * 4);
    region("a4g", R * 4);
  }
  batch_ = opt_.a4hsa ? gpu_.alloc_exportable(at, "prefill scratch") : gpu_.alloc(at, "prefill scratch");
}

// Dense INT8 projection of rows [0, n) over `in` ([T][K] FP32): one A8 record
// set per input-scale segment, then one GEMM per (segment x destination).
// Rows >= split go to y2 (ldy2, column r - split) instead of y (ldy, column r).
void Model::collect_timing() {
  if (!opt_.timing || stamps_.empty())
    return;
  auto ts = gpu_.read_ts(uint32_t(stamps_.size()));
  for (std::size_t k = 1; k < stamps_.size(); ++k)
    timing_[stamps_[k]] += (ts[k] - ts[k - 1]) / 1e6;
  timing_["total"] += ts.back() / 1e6;
  stamps_.clear();
}

void Model::batch_linear(const std::string &name, uint64_t in, uint32_t Tn, uint64_t y,
                         uint32_t ldy, uint32_t split, uint64_t y2, uint32_t ldy2,
                         bool inFp16, bool outFp16) {
  const sq::Weight &w = ck_.weight(name);
  if (w.codec != sq::Codec::I8 && w.codec != sq::Codec::SHI4P)
    throw sq::Error("batch_linear: unsupported codec on " + name);
  const bool shi4 = w.codec == sq::Codec::SHI4P;
  const uint64_t signs = w.rotated ? addr(w.signs) : 0;
  const uint64_t corr = shi4 ? addr(w.corrections) : 0;
  const uint64_t BA = batch_.address;
  const uint64_t recs = BA + boff_["recd"];
  uint32_t nseg = uint32_t(w.segments.size());
  if (nseg > 4)
    throw sq::Error("too many input-scale segments in " + name);
  for (uint32_t s = 0; s < nseg; ++s) {
    QuantPush q{in, signs, addr(w.inputScale), 0, 0, 0, recs + uint64_t(s) * Tn * Rec,
                uint32_t(w.k), uint32_t(w.k), w.segments[s].scaleIndex, 0, Rec};
    gpu_.dispatch(quant_pipe(uint32_t(w.k), false, inFp16), q, Tn);
  }
  gpu_.barrier();
  // INT8: 128-row tiles (bench_gemm_vk). SHI4: 64-row tiles for narrow
  // projections (enough workgroups), 128 otherwise.
  const uint32_t rps = !shi4 || w.n > 4096 ? 32 : 16;
  const std::string gp = std::string(shi4 ? "gemm14_" : "gemm8_") + std::to_string(rps);
  for (uint32_t s = 0; s < nseg; ++s) {
    uint64_t r0 = w.segments[s].begin, r1 = w.segments[s].end;
    uint64_t wu = 0;
    if (!shi4) {
      // Outlier columns: union over the segment's records, weight columns
      // gathered once for all GEMM tiles.
      if ((r1 - r0) * w.k > WuBytes || w.k > 4096)
        throw sq::Error("outlier gather buffer too small for " + name);
      const uint64_t ucols = BA + boff_["ucols"];
      wu = BA + boff_["wu"];
      if (s > 0)
        gpu_.barrier(); // previous segment's GEMMs done with ucols / wu
      struct { uint64_t a8, ucols; uint32_t T, K; } un{recs + uint64_t(s) * Tn * Rec, ucols, Tn, uint32_t(w.k)};
      gpu_.dispatch(pipe_["outlier_union"], un, 1);
      gpu_.barrier();
      struct { uint64_t w, ucols, wu; uint32_t K, row0, rows; } ga{addr(w.core), ucols, wu, uint32_t(w.k),
                                                                    uint32_t(r0), uint32_t(r1 - r0)};
      gpu_.dispatch(pipe_["outlier_gather"], ga, uint32_t((r1 - r0 + 31) / 32), uint32_t(w.k / 32));
      gpu_.barrier();
    }
    const bool use128 = !shi4 && Tn >= 128;
    const std::string gpOut = (!shi4 && outFp16 && rps == 32) ? (gp + "_h") : gp;
    auto run = [&](uint64_t a, uint64_t b, uint64_t dst, uint32_t ld, uint64_t origin) {
      if (a >= b)
        return;
      GemmPush g{addr(w.core), recs + uint64_t(s) * Tn * Rec, addr(w.outputScale), dst, 0, 0, shi4 ? corr : wu, 0,
                 uint32_t(w.k), uint32_t(b - a), 0, uint32_t(a), Tn, ld, uint32_t(a - origin),
                 uint32_t(r1 - r0), uint32_t(r0)};
      if (use128)
        gpu_.dispatch(pipe_[outFp16 ? "gemm_i8_128_h" : "gemm_i8_128"], g, uint32_t((b - a + 127) / 128),
                      (Tn + 127) / 128, 1);
      else
        gpu_.dispatch(pipe_[gpOut], g, uint32_t((b - a + 4 * rps - 1) / (4 * rps)), (Tn + 63) / 64, 1);
    };
    if (split == 0) {
      run(r0, r1, y, ldy, 0);
    } else {
      run(r0, std::min<uint64_t>(r1, split), y, ldy, 0);
      run(std::max<uint64_t>(r0, split), r1, y2, ldy2, split);
    }
  }
}

// One dense projection in the batched layer: A4 (HSA INT4) for SHI4 weights
// when enabled, the Vulkan A8 GEMM otherwise. Regions are prefill scratch names.
void Model::batch_proj(const std::string &name, const char *in, uint32_t Tn, const char *y, uint32_t ldy,
                       uint32_t split, const char *y2, uint32_t ldy2, bool inFp16, bool outFp16) {
  if (opt_.a4 && ck_.weight(name).codec == sq::Codec::SHI4P) {
    if (opt_.a4hsa) {
      a4_flush();
      a4_linear(name, in, Tn, y, ldy, split, y2, ldy2);
      a4_resume();
    } else {
      vk_a4_linear(name, in, Tn, y, ldy, split, y2, ldy2);
    }
    return;
  }
  const uint64_t BA = batch_.address;
  batch_linear(name, BA + boff_[in], Tn, BA + boff_[y], ldy, split, y2 ? BA + boff_[y2] : 0, ldy2,
               inFp16, outFp16);
}

void Model::batch_layer(uint32_t i, uint32_t Tn, uint32_t pos0) {
  const auto &c = ck_.config();
  const uint64_t BA = batch_.address;
  auto R = [&](const char *n) { return BA + boff_[n]; };
  const uint32_t H = c.hidden, F = c.expertFf, E = c.topK;
  std::string p = T(i);

  if (i == 0) {
    NormPush nm{R("x"), addr(ck_.param_tensor(L(i) + "input_norm")), R("xn"), 0, H, 1, c.eps};
    gpu_.dispatch(pipe_["rmsnorm"], nm, Tn);
    gpu_.barrier();
    stamp("norm");
  }
  if (!c.fullAttention[i]) {
    uint32_t g = 0;
    for (uint32_t j = 0; j < i; ++j)
      g += !c.fullAttention[j];
    uint64_t st = state_.address + uint64_t(g) * (uint64_t(c.linValueHeads) * 128 * 128 * 4 + 3 * 8192 * 4);
    uint64_t ring = st + uint64_t(c.linValueHeads) * 128 * 128 * 4;
    const uint32_t C = 2 * c.linKeyHeads * 128 + c.linValueHeads * 128;
    batch_proj(p + "gdn.query", "xn", Tn, "big", C, C, "z", c.linValueHeads * 128, false, true);
    Bf16BPush ab{addr(p + "gdn.a_projection"), R("xn"), R("ab"), H, 2 * c.linValueHeads, Tn};
    gpu_.dispatch(pipe_["gemm_bf16"], ab, (2 * c.linValueHeads + 63) / 64, (Tn + 63) / 64);
    gpu_.barrier();
    stamp("gdn.in");
    ConvBPush cv{R("big"), addr(p + "gdn.convolution"), ring, R("conv"), 0, C, c.linKeyHeads, 128, Tn, C, c.eps};
    gpu_.dispatch(pipe_["gdn_conv_b_h"], cv, C / 128);
    gpu_.barrier();
    stamp("gdn.conv");
    RecBPush rc{R("conv"), R("ab"), addr(p + "gdn.a_log"), addr(p + "gdn.dt_bias"), st, R("gated"),
                addr(ck_.param_tensor(L(i) + "gdn/norm")), R("z"),
                c.linKeyHeads, c.linValueHeads, Tn, C, c.eps};
    gpu_.dispatch(pipe_["gdn_rec_b"], rc, c.linValueHeads);
    gpu_.barrier();
    stamp("gdn.rec");
    batch_proj(p + "gdn.output", "gated", Tn, "tmp", H, 0, nullptr, 0, true, true);
    gpu_.barrier();
    stamp("gdn.out");
  } else {
    uint32_t a = 0;
    for (uint32_t j = 0; j < i; ++j)
      a += c.fullAttention[j];
    uint64_t kvBytes = uint64_t(c.kvHeads) * opt_.capacity * 256 * 2;
    uint64_t kc = kv_.address + uint64_t(a) * 2 * kvBytes, vc = kc + kvBytes;
    const uint32_t QW = (2 * c.heads + 2 * c.kvHeads) * 256; // 9216 projection rows
    batch_proj(p + "attention.query", "xn", Tn, "big", QW);
    gpu_.barrier();
    stamp("attn.in");
    PrepPush pp{R("big"), addr(ck_.param_tensor(L(i) + "attention/query_norm")),
                addr(ck_.param_tensor(L(i) + "attention/key_norm")), R("q"), kc, vc, R("qh"),
                c.heads, c.kvHeads, pos0, opt_.capacity, c.rotaryDim, QW, c.eps, c.ropeTheta};
    gpu_.dispatch(pipe_["attn_prep"], pp, c.heads + 2 * c.kvHeads, Tn);
    gpu_.barrier();
    if (std::getenv("ENGINE_SPLITK_ATTN")) {
      const uint32_t maxChunks = (opt_.capacity + 255) / 256;
      for (uint32_t t0 = 0; t0 < Tn; t0 += AttnGroup) {
        uint32_t nt = std::min(AttnGroup, Tn - t0);
        uint32_t n0 = pos0 + t0 + 1, chunks = (n0 + nt - 1 + 255) / 256;
        AttnPush at{R("q") + uint64_t(t0) * c.heads * 256 * 4, kc, vc, R("part"), c.heads, c.kvHeads,
                    n0, opt_.capacity, maxChunks};
        gpu_.dispatch(pipe_["attn"], at, c.heads, chunks, nt);
        gpu_.barrier();
        MergePush mg{R("part"), R("big") + (uint64_t(t0) * QW + c.heads * 256 + c.kvHeads * 256) * 4,
                     R("attn_o") + uint64_t(t0) * c.heads * 256 * 4, maxChunks, n0, QW, c.heads, 256};
        gpu_.dispatch(pipe_["attn_merge"], mg, c.heads, nt);
        gpu_.barrier();
      }
    } else {
      const uint64_t gate = R("big") + uint64_t(c.heads * 256 + c.kvHeads * 256) * 4;
      FaPush fa{R("qh"), kc, vc, gate, R("attn_o"), c.heads, c.kvHeads, pos0, opt_.capacity, Tn, QW};
      if (c.heads / c.kvHeads != 8)
        throw sq::Error("attn_fa assumes 8 query heads per KV head");
      const uint32_t splits = fa_splits(Tn, pos0, fa.kbPer);
      if (splits > 1) {
        // Short chunk at long context: (Tn + 15) / 16 * kvHeads workgroups would
        // each walk the whole cache; split the keys and merge.
        fa.part = R("part");
        gpu_.dispatch(pipe_["attn_fa_s"], fa, (Tn + 15) / 16, c.kvHeads, splits);
        gpu_.barrier();
        FaMergePush mg{R("part"), gate, R("attn_o"), splits, Tn, c.heads, QW};
        gpu_.dispatch(pipe_["attn_fa_merge_h"], mg, Tn, c.heads);
      } else {
        gpu_.dispatch(pipe_["attn_fa_h"], fa, (Tn + 15) / 16, c.kvHeads);
      }
      gpu_.barrier();
    }
    stamp("attn.core");
    batch_proj(p + "attention.output", "attn_o", Tn, "tmp", H, 0, nullptr, 0,
               !std::getenv("ENGINE_SPLITK_ATTN"), true);
    gpu_.barrier();
    stamp("attn.out");
  }
  CombineNormPush cn{R("x"), R("tmp"), addr(ck_.param_tensor(L(i) + "post_attention_norm")),
                     R("xn"), H, 1, c.eps};
  gpu_.dispatch(pipe_["combine_norm_h"], cn, Tn);
  gpu_.barrier();
  stamp("norm");

  // MoE.
  const sq::Weight &gw = ck_.weight(p + "moe.experts.0.gate");
  const sq::Weight &dw = ck_.weight(p + "moe.experts.0.down");
  const sq::Weight &sgw = ck_.weight(p + "moe.shared.gate");
  const sq::Weight &sdw = ck_.weight(p + "moe.shared.down");
  const bool a4g = opt_.a4 && gw.codec == sq::Codec::SHI4P, a4d = opt_.a4 && dw.codec == sq::Codec::SHI4P;
  const bool sgFast = !opt_.a4 && sgw.codec == sq::Codec::I8 && sgw.segments.size() <= 2 &&
                      uint64_t(sgw.n) * sgw.k <= WuBytes;
  const bool sdFast = !opt_.a4 && sdw.codec == sq::Codec::I8 && sdw.segments.size() == 1;
  const uint64_t ucolsStride = 4u * (4096u + 1u);
  const uint64_t wuHalf = WuBytes / 2;
  Bf16BPush rt{addr(p + "moe.router"), R("xn"), R("rlog"), H, c.experts + 1, Tn};
  gpu_.dispatch(pipe_["gemm_bf16"], rt, (c.experts + 1 + 63) / 64, (Tn + 63) / 64);
  if (!a4g && gw.rotated) {
    H512Push hr{R("xn"), addr(gw.signs), R("xrot"), H};
    gpu_.dispatch(pipe_["h512_rot_h"], hr, Tn);
  }
  if (sgFast) {
    for (uint32_t s = 0; s < uint32_t(sgw.segments.size()); ++s) {
      QuantPush sq{R("xn"), sgw.rotated ? addr(sgw.signs) : 0, addr(sgw.inputScale), 0, 0, 0,
                   R("recd") + uint64_t(s) * Tn * Rec, uint32_t(sgw.k), uint32_t(sgw.k),
                   sgw.segments[s].scaleIndex, 0, Rec};
      gpu_.dispatch(quant_pipe(uint32_t(sgw.k)), sq, Tn);
    }
  }
  gpu_.barrier();
  stamp("router.gemm");
  TopkPush tk{R("rlog"), R("sel"), R("wts"), c.experts, E};
  gpu_.dispatch(pipe_["topk"], tk, Tn);
  if (sgFast) {
    for (uint32_t s = 0; s < uint32_t(sgw.segments.size()); ++s) {
      struct { uint64_t a8, ucols; uint32_t T, K; } un{
          R("recd") + uint64_t(s) * Tn * Rec, R("ucols") + uint64_t(s) * ucolsStride, Tn, uint32_t(sgw.k)};
      gpu_.dispatch(pipe_["outlier_union"], un, 1);
    }
  }
  gpu_.barrier();
  const uint32_t moeTm = Tn >= 1536 ? 128u : 64u;
  GroupPush gr{R("sel"), R("cnt"), R("off"), R("rtok"), R("rexp"), R("pos"), R("ind"), R("tiles"),
               Tn, E, c.experts, (2 * F + 127) / 128, (H + 127) / 128, moeTm};
  gpu_.dispatch(pipe_["group"], gr, 1);
  if (sgFast) {
    for (uint32_t s = 0; s < uint32_t(sgw.segments.size()); ++s) {
      uint64_t r0 = sgw.segments[s].begin, r1 = sgw.segments[s].end;
      struct { uint64_t w, ucols, wu; uint32_t K, row0, rows; } ga{
          addr(sgw.core), R("ucols") + uint64_t(s) * ucolsStride, R("wu") + uint64_t(s) * wuHalf,
          uint32_t(sgw.k), uint32_t(r0), uint32_t(r1 - r0)};
      gpu_.dispatch(pipe_["outlier_gather"], ga, uint32_t((r1 - r0 + 31) / 32), uint32_t(sgw.k / 32));
    }
  }
  gpu_.barrier();
  stamp("router");

  const bool fp16Moe = !a4g && !a4d && sdFast;
  auto gemmName = [&](const sq::Weight &w, bool fp16Out) {
    std::string cd = std::to_string(w.codec == sq::Codec::SHI4P ? 14 : sq::codec_bits(w.codec));
    if (moeTm == 128u)
      return (fp16Out ? "gemm128_h_" : "gemm128_") + cd;
    return "gemm" + cd + (fp16Out ? "_32_h" : "_32");
  };
  auto corrOf = [&](const sq::Weight &w) { return w.codec == sq::Codec::SHI4P ? addr(w.corrections) : 0; };
  auto dispatchSharedI8 = [&](const sq::Weight &w, uint64_t dst, uint32_t ldy, bool outFp16 = false) {
    for (uint32_t s = 0; s < uint32_t(w.segments.size()); ++s) {
      uint64_t r0 = w.segments[s].begin, r1 = w.segments[s].end;
      GemmPush g{addr(w.core), R("recd") + uint64_t(s) * Tn * Rec, addr(w.outputScale), dst, 0, 0,
                 R("wu") + uint64_t(s) * wuHalf, 0, uint32_t(w.k), uint32_t(r1 - r0), 0, uint32_t(r0),
                 Tn, ldy, uint32_t(r0), uint32_t(r1 - r0), uint32_t(r0)};
      if (Tn >= 128)
        gpu_.dispatch(pipe_[outFp16 ? "gemm_i8_128_h" : "gemm_i8_128"], g, uint32_t((r1 - r0 + 127) / 128),
                      (Tn + 127) / 128, 1);
      else
        gpu_.dispatch(pipe_[outFp16 ? "gemm8_32_h" : "gemm8_32"], g, uint32_t((r1 - r0 + 127) / 128),
                      (Tn + 63) / 64, 1);
    }
  };
  if (a4g && !opt_.a4hsa) {
    vk_a4_experts(gw, "xn", H, true, Tn, "gu");
  } else if (a4g) {
    a4_flush();
    a4_experts(gw, "xn", H, true, Tn, "gu");
    a4_resume();
  } else {
    QuantPush q1{gw.rotated ? R("xrot") : R("xn"), 0, addr(gw.inputScale), R("rexp"), scale_map(gw), R("rtok"),
                 R("rece"), H, H, 0, 0, Rec};
    gpu_.dispatch(gw.rotated ? pipe_["quant_h_" + std::to_string(H)] : quant_pipe(H), q1, Tn * E);
    gpu_.barrier();
    stamp("moe.quant1");
    GemmPush gu{addr(gw.core), R("rece"), addr(gw.outputScale), R("gu"), R("cnt"), R("off"), corrOf(gw), R("tiles"),
                H, 2 * F, 2 * F, 0, Tn, 2 * F, 0};
    gpu_.dispatch_indirect(pipe_[gemmName(gw, fp16Moe)], gu, batch_, boff_["ind"]);
  }
  if (sgFast)
    dispatchSharedI8(sgw, R("gus"), 2 * F, fp16Moe);
  else
    batch_proj(p + "moe.shared.gate", "xn", Tn, "gus", 2 * F, 0, nullptr, 0, false, fp16Moe);
  gpu_.barrier();
  stamp("moe.gateup");
  if (!a4d && sdFast) {
    // Fused SwiGLU + quant for both routed experts (FP16 gu when fp16Moe) and shared expert.
    QuantPush q2{R("gu"), addr(dw.signs), addr(dw.inputScale), R("rexp"), scale_map(dw), 0,
                 R("rece"), F, 2 * F, 0, 0, Rec};
    gpu_.dispatch(fp16Moe ? pipe_["quant_swiglu_h_512"] : quant_pipe(F, true), q2, Tn * E);
    QuantPush sq2{R("gus"), sdw.rotated ? addr(sdw.signs) : 0, addr(sdw.inputScale), 0, 0, 0,
                  R("recd"), uint32_t(sdw.k), 2 * F, sdw.segments[0].scaleIndex, 0, Rec};
    gpu_.dispatch(quant_pipe(uint32_t(sdw.k), true, fp16Moe), sq2, Tn);
    gpu_.barrier();
    struct { uint64_t a8, ucols; uint32_t T, K; } un{R("recd"), R("ucols"), Tn, uint32_t(sdw.k)};
    gpu_.dispatch(pipe_["outlier_union"], un, 1);
    gpu_.barrier();
    uint64_t r0 = sdw.segments[0].begin, r1 = sdw.segments[0].end;
    struct { uint64_t w, ucols, wu; uint32_t K, row0, rows; } ga{
        addr(sdw.core), R("ucols"), R("wu"), uint32_t(sdw.k), uint32_t(r0), uint32_t(r1 - r0)};
    gpu_.dispatch(pipe_["outlier_gather"], ga, uint32_t((r1 - r0 + 31) / 32), uint32_t(sdw.k / 32));
    gpu_.barrier();
    stamp("moe.quant2");
    GemmPush dn{addr(dw.core), R("rece"), addr(dw.outputScale), R("yd"), R("cnt"), R("off"), corrOf(dw), R("tiles"),
                F, H, H, 0, Tn, H, 0};
    gpu_.dispatch_indirect(pipe_[gemmName(dw, fp16Moe)], dn, batch_, boff_["ind"] + 12);
    dispatchSharedI8(sdw, R("ys"), H, fp16Moe);
  } else {
    SwigluPush sw{R("gu"), R("act"), F};
    gpu_.dispatch(pipe_["swiglu"], sw, (F + 255) / 256, Tn * E);
    SwigluPush sws{R("gus"), R("acts"), F};
    gpu_.dispatch(pipe_["swiglu"], sws, (F + 255) / 256, Tn);
    gpu_.barrier();
    if (a4d && !opt_.a4hsa) {
      vk_a4_experts(dw, "act", F, false, Tn, "yd");
    } else if (a4d) {
      a4_flush();
      a4_experts(dw, "act", F, false, Tn, "yd");
      a4_resume();
    } else {
      QuantPush q2{R("act"), addr(dw.signs), addr(dw.inputScale), R("rexp"), scale_map(dw), 0,
                   R("rece"), F, F, 0, 0, Rec};
      gpu_.dispatch(quant_pipe(F), q2, Tn * E);
      gpu_.barrier();
      stamp("moe.quant2");
      GemmPush dn{addr(dw.core), R("rece"), addr(dw.outputScale), R("yd"), R("cnt"), R("off"), corrOf(dw), R("tiles"),
                  F, H, H, 0, Tn, H, 0};
      gpu_.dispatch_indirect(pipe_[gemmName(dw, false)], dn, batch_, boff_["ind"] + 12);
    }
    batch_proj(p + "moe.shared.down", "acts", Tn, "ys", H);
  }
  gpu_.barrier();
  stamp("moe.down");
  uint64_t nextNormW = (i + 1 < c.layers) ? addr(ck_.param_tensor(L(i + 1) + "input_norm")) : 0;
  CombineMoeNormPush cb{R("x"), R("yd"), R("ys"), R("wts"), R("pos"), nextNormW, R("xn"), H, E, c.eps};
  gpu_.dispatch(pipe_[fp16Moe ? "combine_moe_norm_h" : "combine_moe_norm"], cb, Tn);
  gpu_.barrier();
  stamp("combine_moe");
}

std::vector<float> Model::prefill_logprobs(const std::vector<uint32_t> &ids,
                                          const std::vector<uint32_t> &targets) {
  lpTargets_ = &targets;
  lpOut_.clear();
  try {
    prefill(ids);
  } catch (...) {
    lpTargets_ = nullptr;
    throw;
  }
  lpTargets_ = nullptr;
  return std::move(lpOut_);
}

void Model::record_mtp_kv_batch(uint64_t embAddr, uint64_t hidAddr, uint32_t Tn, uint32_t mtpPos0) {
  const auto &c = ck_.config();
  const uint64_t BA = batch_.address;
  auto R = [&](const char *n) { return BA + boff_[n]; };
  const uint32_t H = c.hidden;
  const uint32_t QW = (2 * c.heads + 2 * c.kvHeads) * 256;
  MtpPrepPush mp{embAddr, hidAddr, addr(ck_.param_tensor("mtp/embedding_norm")),
                 addr(ck_.param_tensor("mtp/hidden_norm")), R("gated"), H, 0u, c.eps};
  gpu_.dispatch(pipe_["mtp_prep"], mp, Tn);
  gpu_.barrier();
  batch_linear("mtp.input_projection", R("gated"), Tn, R("tmp"), H);
  gpu_.barrier();
  NormPush nm{R("tmp"), addr(ck_.param_tensor("mtp/layers/0/input_norm")), R("xn"), 0, H, 1, c.eps};
  gpu_.dispatch(pipe_["rmsnorm"], nm, Tn);
  gpu_.barrier();
  batch_linear("mtp.layers.0.attention.query", R("xn"), Tn, R("big"), QW);
  gpu_.barrier();
  uint64_t kvBytes = uint64_t(c.kvHeads) * opt_.capacity * 256 * 2;
  uint64_t kc = kv_.address + uint64_t(mtpKvLayer_) * 2 * kvBytes, vc = kc + kvBytes;
  PrepPush pp{R("big"), addr(ck_.param_tensor("mtp/layers/0/attention/query_norm")),
              addr(ck_.param_tensor("mtp/layers/0/attention/key_norm")), R("q"), kc, vc, 0,
              c.heads, c.kvHeads, mtpPos0, opt_.capacity, c.rotaryDim, QW, c.eps, c.ropeTheta};
  gpu_.dispatch(pipe_["attn_prep"], pp, c.heads + 2 * c.kvHeads, Tn);
  gpu_.barrier();
  stamp("mtp.kv");
}

// Key-block splits for prefill attention of Tn tokens at pos0 (1 = unsplit).
// Large chunks already fill the GPU with (Tn + 15) / 16 * kvHeads workgroups;
// short ones at long context get split so each walks >= 8 key blocks.
uint32_t Model::fa_splits(uint32_t Tn, uint32_t pos0, uint32_t &kbPer) const {
  static const uint32_t target = [] {
    const char *e = std::getenv("ENGINE_FA_SPLIT_WGS");
    return e ? uint32_t(std::stoul(e)) : 48u;
  }();
  const auto &c = ck_.config();
  const uint32_t base = (Tn + 15) / 16 * c.kvHeads;
  const uint32_t nkb = (pos0 + Tn - 1) / 64 + 1;
  if (base >= target)
    return 1;
  const uint64_t partFloats = uint64_t(AttnGroup) * c.heads * ((opt_.capacity + 255) / 256) * 258;
  uint32_t s = std::min<uint64_t>({(target + base - 1) / base, nkb / 8,
                                   partFloats / (uint64_t(Tn) * c.heads * 258)});
  if (s < 2)
    return 1;
  kbPer = (nkb + s - 1) / s;
  return (nkb + kbPer - 1) / kbPer;
}

void Model::prefill_multimodal(const std::vector<uint32_t> &ids,
                               const std::vector<ImageSpan> &images) {
  if (!isQwen4_)
    throw sq::Error("multimodal prefill is currently supported on Qwen4 only");
  qwen4_prefill(ids, &images);
}

// Consume `ids` from position(); the logits of the last one become current.
void Model::prefill(const std::vector<uint32_t> &ids) {
  if (isInkling_) {
    inkling_prefill(ids);
    return;
  }
  if (isQwen4_) {
    qwen4_prefill(ids);
    return;
  }
  if (isGemma4_) {
    // Gemma4: serial prefill only (no batched prefill implementation yet)
    for (std::size_t i = 0; i < ids.size(); ++i) {
      step(ids[i]);
    }
    return;
  }
  const auto &c = ck_.config();
  const uint32_t H = c.hidden;
  if (pos_ + ids.size() > opt_.capacity)
    throw sq::Error("context capacity exhausted");
  ensure_kv(pos_ + uint32_t(ids.size()));
  if (ids.size() == 1 || std::getenv("ENGINE_SERIAL_PREFILL")) {
    for (std::size_t i = 0; i < ids.size(); ++i) {
      auto logits = step(ids[i]);
      if (lpTargets_) {
        double m = *std::max_element(logits.begin(), logits.end()), z = 0;
        for (float v : logits) z += std::exp(double(v) - m);
        lpOut_.push_back(float(logits[(*lpTargets_)[i]] - m - std::log(z)));
      }
    }
    return;
  }
  // Tiny feeds (e.g. a chat template's generation prompt) through the
  // small-batch verify path: batched GEMVs and split-K decode attention instead
  // of 128-row prefill tiles that are mostly padding. Same state, KV, MTP KV
  // and logits as the batched prefill (`--check-verify`).
  if (mtpEnabled_ && !lpTargets_ && ids.size() <= max_verify() && !std::getenv("ENGINE_NO_VERIFY_FEED")) {
    for (uint32_t token : ids)
      if (token >= c.vocab)
        throw sq::Error("token id out of range");
    std::vector<std::vector<float>> logits;
    verify_forward(ids, logits);
    verify_commit(ids, uint32_t(ids.size()), logits.back(), /*mtpHasFirst=*/false);
    return;
  }
  timing_.clear();
  stamps_.clear();
  for (std::size_t s = 0; s < ids.size(); s += opt_.chunk) {
    uint32_t Tn = uint32_t(std::min<std::size_t>(opt_.chunk, ids.size() - s));
    float *x = reinterpret_cast<float *>(static_cast<char *>(io_.map) + ioEmbedOff_);
    for (uint32_t t = 0; t < Tn; ++t) {
      uint32_t token = ids[s + t];
      if (token >= c.vocab)
        throw sq::Error("token id out of range");
      const int8_t *row = reinterpret_cast<const int8_t *>(embed_) + uint64_t(token) * H;
      for (uint32_t k = 0; k < H; ++k)
        x[uint64_t(t) * H + k] = float(row[k]) * embedScaleOut_[token] * embedScaleIn_[k];
    }
    bool last = s + Tn == ids.size();
    gpu_.begin();
    stamp("start");
    gpu_.copy(io_, ioEmbedOff_, batch_, boff_["x"], uint64_t(Tn) * H * 4);
    gpu_.barrier();
    // Several submits per chunk: a single multi-second GPU job trips the
    // amdgpu ring timeout (observed at 256-token chunks beyond ~700 tokens).
    auto t0 = std::chrono::steady_clock::now();
    for (uint32_t i = 0; i < c.layers; ++i) {
      batch_layer(i, Tn, pos_);
      if ((i + 1) % opt_.layersPerSubmit == 0 && i + 1 < c.layers) {
        gpu_.submit_wait();
        collect_timing();
        emit_prefill_progress(uint32_t(s), Tn, uint32_t(ids.size()), i + 1, c.layers);
        gpu_.begin();
        stamp("start");
      }
    }
    (void)t0;
    if (lpTargets_) {
      // Per-token next-token log-probabilities (evaluation): the head for every
      // token of the chunk, in several submits (the head is ~5 ms per token).
      gpu_.host_barrier();
      gpu_.submit_wait();
      collect_timing();
      for (uint32_t t = 0; t < Tn; ++t) {
        if (t % 32 == 0) gpu_.begin();
        gpu_.copy(batch_, boff_["x"] + uint64_t(t) * H * 4, scratch_, off_["x"], H * 4);
        gpu_.barrier();
        record_head();
        gpu_.barrier();
        LogprobPush lp{io_.address + ioLogitsOff_, scratch_.address + off_["lp"], c.vocab,
                       (*lpTargets_)[s + t], t % 32};
        gpu_.dispatch(pipe_["logprob"], lp, 1);
        gpu_.barrier();
        if (t % 32 == 31 || t + 1 == Tn) {
          gpu_.host_barrier();
          gpu_.submit_wait();
          float v[32];
          gpu_.download(scratch_, off_["lp"], v, 32 * 4);
          for (uint32_t i = 0; i <= t % 32; ++i) lpOut_.push_back(v[i]);
        }
      }
      gpu_.begin();
    }
    if (mtpEnabled_) {
      NormPush nm{batch_.address + boff_["x"], addr(ck_.param_tensor("text/final_norm")),
                  batch_.address + boff_["attn_o"], 0, H, 1, c.eps};
      gpu_.dispatch(pipe_["rmsnorm"], nm, Tn);
      gpu_.barrier();
      const uint64_t hidSrcOff = boff_["attn_o"];
      if (pos_ == 0) {
        uint32_t mtpCount = Tn - 1;
        gpu_.copy(io_, ioEmbedOff_ + uint64_t(H) * 4, batch_, boff_["tmp"],
                  uint64_t(mtpCount) * H * 4);
        gpu_.barrier();
        record_mtp_kv_batch(batch_.address + boff_["tmp"], batch_.address + hidSrcOff, mtpCount, 0);
      } else {
        gpu_.copy(io_, ioEmbedOff_, batch_, boff_["tmp"], uint64_t(Tn) * H * 4);
        gpu_.copy(scratch_, off_["mtp_last_h"], batch_, boff_["xn"], uint64_t(H) * 4);
        if (Tn > 1)
          gpu_.copy(batch_, hidSrcOff, batch_, boff_["xn"] + uint64_t(H) * 4,
                    uint64_t(Tn - 1) * H * 4);
        gpu_.barrier();
        record_mtp_kv_batch(batch_.address + boff_["tmp"], batch_.address + boff_["xn"], Tn,
                            pos_ - 1);
      }
      gpu_.copy(batch_, hidSrcOff + uint64_t(Tn - 1) * H * 4, scratch_, off_["mtp_last_h"],
                uint64_t(H) * 4);
      gpu_.barrier();
    }
    if (last) {
      // Logits of the final token only, through the decode head.
      gpu_.copy(batch_, boff_["x"] + uint64_t(Tn - 1) * H * 4, scratch_, off_["x"], H * 4);
      gpu_.barrier();
      record_head();
    }
    gpu_.host_barrier();
    gpu_.submit_wait();
    collect_timing();
    emit_prefill_progress(uint32_t(s), Tn, uint32_t(ids.size()), c.layers, c.layers);
    pos_ += Tn;
  }
  lastLogits_.resize(c.vocab);
  std::memcpy(lastLogits_.data(), static_cast<const char *>(io_.map) + ioLogitsOff_,
              uint64_t(c.vocab) * 4);
}

} // namespace eng

// ---------------------------------------------------------------------------
// A4 prefill: SHI4 projections on native INT4 WMMA through HSA, sharing the
// Vulkan weight arenas and prefill scratch via dma-buf. Vulkan and HSA work
// never overlap: a4_flush() completes the recorded Vulkan commands first.
#ifdef WITH_HSA
namespace {
struct QsArgs { const void *codes; void *qs; float *wsc; uint32_t N, K; };
struct ActArgs {
  const float *in; const uint32_t *tok, *sel, *map; const uint16_t *signs, *scaleIn;
  uint8_t *a, *u, *zs; float *s, *gs; uint32_t K, inStride, rowBase;
};
struct A4Args {
  const void *wq, *wr, *wqs; const float *wsc; const uint16_t *so; const void *aa, *au, *az;
  const float *s, *gs; float *y; uint32_t N, K, T, ldy; const uint32_t *cnt, *off; uint32_t rowBase, yCol;
};
} // namespace

namespace eng {

void Model::init_a4() {
  hsa_ = std::make_unique<hrt::Runtime>();
  auto dir = opt_.hipDir;
  hsa_->load(dir / "a4.hsaco");
  hsa_->load(dir / "gemm.hsaco");
  for (auto &a : arenas_) {
    int fd = gpu_.export_fd(a);
    std::size_t n = 0;
    arenaHsa_.push_back(static_cast<uint8_t *>(hsa_->import_dmabuf(fd, &n)));
    ::close(fd);
  }
  {
    int fd = gpu_.export_fd(batch_);
    std::size_t n = 0;
    batchHsa_ = static_cast<uint8_t *>(hsa_->import_dmabuf(fd, &n));
    ::close(fd);
  }
  for (auto &[name, b] : scaleMaps_) {
    std::vector<uint32_t> v(b.size / 4);
    gpu_.download(b, 0, v.data(), v.size() * 4);
    void *h = hsa_->alloc_host(v.size() * 4);
    std::memcpy(h, v.data(), v.size() * 4);
    scaleMapHsa_[name] = h;
  }
  // Weight group-sum planes for the second product.
  double t = 0;
  for (const sq::Weight *w : shi4Weights_)
    for (uint64_t r0 = 0; r0 < w->n; r0 += 16384) {
      uint32_t rows = uint32_t(std::min<uint64_t>(16384, w->n - r0));
      QsArgs q{hsa(w->core) + r0 * (w->k / 2), hsa(w->core + ".qs") + r0 * (w->k / 16),
               reinterpret_cast<float *>(hsa(w->core + ".wsc")) + r0, rows, uint32_t(w->k)};
      t += hsa_->dispatch(hsa_->kernel("prep_qs"), &q, sizeof q, rows, 1, 1, 256);
    }
  if (opt_.verbose)
    std::fprintf(stderr, "a4: %s, %zu arenas imported, qs planes for %zu SHI4 weights (%.2f s)\n",
                 hsa_->name().c_str(), arenaHsa_.size(), shi4Weights_.size(), t);
}

uint8_t *Model::hsa(const std::string &tensor) {
  auto it = weights_.find(tensor);
  if (it == weights_.end())
    throw sq::Error("weight not resident: " + tensor);
  return arenaHsa_.at(it->second.arena) + it->second.off;
}

uint8_t *Model::bh(const char *region) { return batchHsa_ + boff_.at(region); }

void Model::a4_flush() {
  gpu_.host_barrier();
  gpu_.submit_wait();
  collect_timing();
}

void Model::a4_resume() {
  gpu_.begin();
  stamp("start");
}

double Model::hipSeconds(const char *stage, double s) {
  if (opt_.timing)
    timing_[std::string("hip.") + stage] += s * 1e3;
  return s;
}

// Dense SHI4 weight over `in` ([T][K] FP32 scratch region): per input-scale
// segment one act_a4 record set, then the INT4 GEMM (rows >= split -> y2).
void Model::a4_linear(const std::string &name, const char *in, uint32_t Tn, const char *y, uint32_t ldy,
                      uint32_t split, const char *y2, uint32_t ldy2) {
  const sq::Weight &w = ck_.weight(name);
  const uint32_t K = uint32_t(w.k);
  for (const auto &seg : w.segments) {
    ActArgs aa{reinterpret_cast<const float *>(bh(in)), nullptr, nullptr, nullptr,
               reinterpret_cast<const uint16_t *>(hsa(w.signs)),
               reinterpret_cast<const uint16_t *>(hsa(w.inputScale)), bh("a4a"), bh("a4u"), bh("a4z"),
               reinterpret_cast<float *>(bh("a4s")), reinterpret_cast<float *>(bh("a4g")), K, K, seg.scaleIndex};
    hipSeconds("act", hsa_->dispatch(hsa_->kernel("act_a4"), &aa, sizeof aa, Tn, 1, 1, 256));
    auto run = [&](uint64_t a, uint64_t b, const char *dst, uint32_t ld, uint64_t origin) {
      if (a >= b)
        return;
      A4Args g{hsa(w.core), hsa(w.corrections), hsa(w.core + ".qs"),
               reinterpret_cast<const float *>(hsa(w.core + ".wsc")),
               reinterpret_cast<const uint16_t *>(hsa(w.outputScale)), bh("a4a"), bh("a4u"), bh("a4z"),
               reinterpret_cast<const float *>(bh("a4s")), reinterpret_cast<const float *>(bh("a4g")),
               reinterpret_cast<float *>(bh(dst)), uint32_t(b - a), K, Tn, ld, nullptr, nullptr,
               uint32_t(a), uint32_t(a - origin)};
      hipSeconds("gemm", hsa_->dispatch(hsa_->kernel("gemm_a4_3p"), &g, sizeof g, uint32_t((b - a) / 128),
                                        (Tn + 63) / 64, 1, 256));
    };
    if (split == 0) {
      run(seg.begin, seg.end, y, ldy, 0);
    } else {
      run(seg.begin, std::min<uint64_t>(seg.end, split), y, ldy, 0);
      run(std::max<uint64_t>(seg.begin, split), seg.end, y2, ldy2, split);
    }
  }
}

// Routed experts: records r (grouped by expert, from the GPU routing tables)
// take their input row from `in` (row rtok[r] when gather, else row r).
void Model::a4_experts(const sq::Weight &w, const char *in, uint32_t inStride, bool gather, uint32_t Tn,
                       const char *y) {
  const auto &c = ck_.config();
  const uint32_t K = uint32_t(w.k), rows = uint32_t(w.n / c.experts), recs = Tn * c.topK;
  ActArgs aa{reinterpret_cast<const float *>(bh(in)), gather ? reinterpret_cast<const uint32_t *>(bh("rtok")) : nullptr,
             reinterpret_cast<const uint32_t *>(bh("rexp")), static_cast<const uint32_t *>(scaleMapHsa_.at(w.name)),
             reinterpret_cast<const uint16_t *>(hsa(w.signs)), reinterpret_cast<const uint16_t *>(hsa(w.inputScale)),
             bh("a4a"), bh("a4u"), bh("a4z"), reinterpret_cast<float *>(bh("a4s")),
             reinterpret_cast<float *>(bh("a4g")), K, inStride, 0};
  hipSeconds("act", hsa_->dispatch(hsa_->kernel("act_a4"), &aa, sizeof aa, recs, 1, 1, 256));
  A4Args g{hsa(w.core), hsa(w.corrections), hsa(w.core + ".qs"), reinterpret_cast<const float *>(hsa(w.core + ".wsc")),
           reinterpret_cast<const uint16_t *>(hsa(w.outputScale)), bh("a4a"), bh("a4u"), bh("a4z"),
           reinterpret_cast<const float *>(bh("a4s")), reinterpret_cast<const float *>(bh("a4g")),
           reinterpret_cast<float *>(bh(y)), rows, K, Tn, rows,
           reinterpret_cast<const uint32_t *>(bh("cnt")), reinterpret_cast<const uint32_t *>(bh("off")), 0, 0};
  hipSeconds("gemm", hsa_->dispatch(hsa_->kernel("gemm_a4_3p"), &g, sizeof g, rows / 128, (Tn + 63) / 64,
                                    c.experts, 256));
}

} // namespace eng
#else
namespace eng {
void Model::init_a4() { throw sq::Error("--a4-hsa requires building with WITH_HSA=1"); }
uint8_t *Model::hsa(const std::string &) { throw sq::Error("--a4-hsa requires building with WITH_HSA=1"); }
uint8_t *Model::bh(const char *) { throw sq::Error("--a4-hsa requires building with WITH_HSA=1"); }
void Model::a4_flush() { throw sq::Error("--a4-hsa requires building with WITH_HSA=1"); }
void Model::a4_resume() { throw sq::Error("--a4-hsa requires building with WITH_HSA=1"); }
double Model::hipSeconds(const char *, double s) { return s; }
void Model::a4_linear(const std::string &, const char *, uint32_t, const char *, uint32_t, uint32_t,
                      const char *, uint32_t) {
  throw sq::Error("--a4-hsa requires building with WITH_HSA=1");
}
void Model::a4_experts(const sq::Weight &, const char *, uint32_t, bool, uint32_t, const char *) {
  throw sq::Error("--a4-hsa requires building with WITH_HSA=1");
}
} // namespace eng
#endif

// ---------------------------------------------------------------------------
// A4 prefill on Vulkan: the same three-product arithmetic with the 4-bit
// operands widened to INT8 for the cooperative-matrix GEMM (no INT4 speed-up;
// Vulkan exposes no INT4 matrix type). Stable on this machine.
namespace {
struct ActPush { uint64_t x, tok, sel, map, signs, scaleIn, a, u, zs, s, gs; uint32_t K, inStride, rowBase; };
struct QsPush { uint64_t codes, qs, wsc; uint32_t K, rowOffset; };
struct GemmA4Push { uint64_t wq, wr, wqs, wsc, so, aa, au, az, s, gs, y, cnt, off; uint32_t K, rows, rowBase, T, ldy, yCol; };
} // namespace

namespace eng {

void Model::prep_qs_vk() {
  for (const sq::Weight *w : shi4Weights_)
    for (uint64_t r0 = 0; r0 < w->n; r0 += 16384) {
      uint32_t rows = uint32_t(std::min<uint64_t>(16384, w->n - r0));
      gpu_.begin();
      QsPush q{addr(w->core), addr(w->core + ".qs"), addr(w->core + ".wsc"), uint32_t(w->k), uint32_t(r0)};
      gpu_.dispatch(pipe_["prep_qs"], q, rows);
      gpu_.submit_wait();
    }
}

void Model::vk_a4_linear(const std::string &name, const char *in, uint32_t Tn, const char *y, uint32_t ldy,
                         uint32_t split, const char *y2, uint32_t ldy2) {
  const sq::Weight &w = ck_.weight(name);
  const uint32_t K = uint32_t(w.k);
  const uint64_t BA = batch_.address;
  auto R = [&](const char *n) { return BA + boff_.at(n); };
  for (const auto &seg : w.segments) {
    ActPush ap{R(in), 0, 0, 0, w.rotated ? addr(w.signs) : 0, addr(w.inputScale), R("a4a"), R("a4u"), R("a4z"),
               R("a4s"), R("a4g"), K, K, seg.scaleIndex};
    gpu_.dispatch(pipe_["act_a4"], ap, Tn);
    gpu_.barrier();
    auto run = [&](uint64_t a, uint64_t b, const char *dst, uint32_t ld, uint64_t origin) {
      if (a >= b)
        return;
      GemmA4Push g{addr(w.core), addr(w.corrections), addr(w.core + ".qs"), addr(w.core + ".wsc"),
                   addr(w.outputScale), R("a4a"), R("a4u"), R("a4z"), R("a4s"), R("a4g"), R(dst), 0, 0,
                   K, uint32_t(b - a), uint32_t(a), Tn, ld, uint32_t(a - origin)};
      gpu_.dispatch(pipe_["gemm_a4"], g, uint32_t((b - a + 127) / 128), (Tn + 63) / 64, 1);
    };
    if (split == 0) {
      run(seg.begin, seg.end, y, ldy, 0);
    } else {
      run(seg.begin, std::min<uint64_t>(seg.end, split), y, ldy, 0);
      run(std::max<uint64_t>(seg.begin, split), seg.end, y2, ldy2, split);
    }
    gpu_.barrier();
  }
}

std::vector<float> Model::probe_a4(const std::string &name, const std::vector<float> &x, uint32_t Tn) {
  const sq::Weight &w = ck_.weight(name);
  if (w.codec != sq::Codec::SHI4P || !opt_.a4 || opt_.a4hsa)
    throw sq::Error("probe_a4 needs a SHI4 weight and --a4");
  gpu_.upload(batch_, boff_.at("xn"), x.data(), x.size() * 4);
  gpu_.begin();
  vk_a4_linear(name, "xn", Tn, "big", uint32_t(w.n), 0, nullptr, 0);
  gpu_.host_barrier();
  gpu_.submit_wait();
  std::vector<float> y(uint64_t(Tn) * w.n);
  gpu_.download(batch_, boff_.at("big"), y.data(), y.size() * 4);
  if (const char *dump = std::getenv("ENGINE_A4_DUMP")) { // records of the last segment
    const uint64_t K = w.k;
    std::vector<uint8_t> a(Tn * K / 2), u(Tn * K / 16), z(Tn * K / 16);
    std::vector<float> sv(Tn), gv(Tn);
    gpu_.download(batch_, boff_.at("a4a"), a.data(), a.size());
    gpu_.download(batch_, boff_.at("a4u"), u.data(), u.size());
    gpu_.download(batch_, boff_.at("a4z"), z.data(), z.size());
    gpu_.download(batch_, boff_.at("a4s"), sv.data(), Tn * 4);
    gpu_.download(batch_, boff_.at("a4g"), gv.data(), Tn * 4);
    FILE *f = std::fopen(dump, "wb");
    std::fwrite(a.data(), 1, a.size(), f);
    std::fwrite(u.data(), 1, u.size(), f);
    std::fwrite(z.data(), 1, z.size(), f);
    std::fwrite(sv.data(), 4, Tn, f);
    std::fwrite(gv.data(), 4, Tn, f);
    const Placed &pq = weights_.at(w.core + ".qs"), &pw = weights_.at(w.core + ".wsc");
    std::vector<uint8_t> qs(pq.size), ws(pw.size);
    gpu_.download(arenas_[pq.arena], pq.off, qs.data(), qs.size());
    gpu_.download(arenas_[pw.arena], pw.off, ws.data(), ws.size());
    std::fwrite(qs.data(), 1, qs.size(), f);
    std::fwrite(ws.data(), 1, ws.size(), f);
    std::fclose(f);
  }
  return y;
}

void Model::vk_a4_experts(const sq::Weight &w, const char *in, uint32_t inStride, bool gather, uint32_t Tn,
                          const char *y) {
  const auto &c = ck_.config();
  const uint32_t K = uint32_t(w.k), rows = uint32_t(w.n / c.experts);
  const uint64_t BA = batch_.address;
  auto R = [&](const char *n) { return BA + boff_.at(n); };
  ActPush ap{R(in), gather ? R("rtok") : 0, R("rexp"), scale_map(w), addr(w.signs), addr(w.inputScale),
             R("a4a"), R("a4u"), R("a4z"), R("a4s"), R("a4g"), K, inStride, 0};
  gpu_.dispatch(pipe_["act_a4"], ap, Tn * c.topK);
  gpu_.barrier();
  GemmA4Push g{addr(w.core), addr(w.corrections), addr(w.core + ".qs"), addr(w.core + ".wsc"), addr(w.outputScale),
               R("a4a"), R("a4u"), R("a4z"), R("a4s"), R("a4g"), R(y), R("cnt"), R("off"),
               K, rows, 0, Tn, rows, 0};
  gpu_.dispatch(pipe_["gemm_a4"], g, rows / 128, (Tn + 63) / 64, c.experts);
}

} // namespace eng
