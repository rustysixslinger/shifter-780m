// Fit & quantize Gemma 4 E4B (single GGUF, BF16 / Q8_0 / F16 / F32)
// into Shifter INT8 per-output-channel for dense projections and SQ6 for
// the tied output head (token_embd). Gemma 4 E4B is dense (no MoE experts),
// so no SHI4 trellis fitting is needed — pure CPU encoding.
//
//   convert_gemma4_shi4 --gguf INPUT.gguf --out PARTS_DIR
//                       [--hadamard 512] [--threads N]
//
// Outputs raw part files + manifest.json for tools/pack_gemma4_shi4.py.
#include <nlohmann/json.hpp>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fcntl.h>
#include <filesystem>
#include <fstream>
#include <functional>
#include <map>
#include <memory>
#include <random>
#include <stdexcept>
#include <string>
#include <sys/mman.h>
#include <sys/stat.h>
#include <thread>
#include <unistd.h>
#include <vector>

namespace fs = std::filesystem;
using json = nlohmann::json;

namespace {

enum GgmlType : uint32_t {
  T_F32 = 0,
  T_F16 = 1,
  T_Q8_0 = 8,
  T_BF16 = 30,
};

uint16_t f32_to_bf16(float x) {
  uint32_t u;
  std::memcpy(&u, &x, 4);
  uint32_t r = u + 0x7FFFu + ((u >> 16) & 1u);
  return uint16_t(r >> 16);
}

float bf16_to_f32(uint16_t h) {
  uint32_t u = uint32_t(h) << 16;
  float f;
  std::memcpy(&f, &u, 4);
  return f;
}

float f16_to_f32(uint16_t h) {
  uint32_t sign = uint32_t(h & 0x8000u) << 16;
  uint32_t exp = (h >> 10) & 0x1Fu;
  uint32_t mant = h & 0x3FFu;
  uint32_t out;
  if (exp == 0) {
    if (mant == 0) {
      out = sign;
    } else {
      float f = std::ldexp(float(mant), -24);
      return (h & 0x8000u) ? -f : f;
    }
  } else if (exp == 31) {
    out = sign | 0x7F800000u | (mant << 13);
  } else {
    out = sign | ((exp + 112u) << 23) | (mant << 13);
  }
  float f;
  std::memcpy(&f, &out, 4);
  return f;
}

std::size_t row_byte_size(uint32_t type, uint64_t k) {
  switch (type) {
  case T_F32: return k * 4;
  case T_F16: return k * 2;
  case T_BF16: return k * 2;
  case T_Q8_0: return (k / 32) * 34;
  default: throw std::runtime_error("unsupported ggml_type " + std::to_string(type));
  }
}

void dequant_row(uint32_t type, const uint8_t *src, uint64_t k, float *dst) {
  if (type == T_F32) {
    std::memcpy(dst, src, k * 4);
    return;
  }
  if (type == T_F16) {
    const uint16_t *p = reinterpret_cast<const uint16_t *>(src);
    for (uint64_t i = 0; i < k; ++i) dst[i] = f16_to_f32(p[i]);
    return;
  }
  if (type == T_BF16) {
    const uint16_t *p = reinterpret_cast<const uint16_t *>(src);
    for (uint64_t i = 0; i < k; ++i) dst[i] = bf16_to_f32(p[i]);
    return;
  }
  if (type == T_Q8_0) {
    const uint64_t nb = k / 32;
    for (uint64_t b = 0; b < nb; ++b) {
      const uint8_t *blk = src + b * 34;
      uint16_t dh;
      std::memcpy(&dh, blk, 2);
      float d = f16_to_f32(dh);
      const int8_t *qs = reinterpret_cast<const int8_t *>(blk + 2);
      for (int j = 0; j < 32; ++j) dst[b * 32 + j] = d * float(qs[j]);
    }
    return;
  }
  throw std::runtime_error("unsupported ggml_type " + std::to_string(type));
}

struct GgufTensor {
  std::vector<uint64_t> ne;
  uint32_t type = 0;
  uint64_t offset = 0;
};

class GgufReader {
public:
  explicit GgufReader(const fs::path &path) {
    fd_ = ::open(path.c_str(), O_RDONLY);
    if (fd_ < 0) throw std::runtime_error("cannot open " + path.string());
    struct stat st {};
    ::fstat(fd_, &st);
    size_ = std::size_t(st.st_size);
    void *m = ::mmap(nullptr, size_, PROT_READ, MAP_SHARED, fd_, 0);
    if (m == MAP_FAILED) throw std::runtime_error("mmap failed for " + path.string());
    base_ = static_cast<const uint8_t *>(m);
    parse();
  }

  ~GgufReader() {
    if (base_) ::munmap(const_cast<uint8_t *>(base_), size_);
    if (fd_ >= 0) ::close(fd_);
  }

  bool has(const std::string &name) const { return tensors_.count(name) != 0; }
  const GgufTensor &info(const std::string &name) const { return tensors_.at(name); }
  const uint8_t *ptr(const GgufTensor &t) const { return base_ + dataStart_ + t.offset; }

  std::vector<float> read_f32_all(const std::string &name) const {
    const auto &t = info(name);
    uint64_t n = 1;
    for (auto d : t.ne) n *= d;
    std::vector<float> out(n);
    const uint64_t K = t.ne[0];
    const uint64_t rows = n / K;
    const std::size_t rb = row_byte_size(t.type, K);
    const uint8_t *src = ptr(t);
    for (uint64_t r = 0; r < rows; ++r) dequant_row(t.type, src + r * rb, K, out.data() + r * K);
    return out;
  }

  uint32_t block_count() const { return blockCount_; }
  uint32_t hidden() const { return hidden_; }
  uint32_t heads() const { return heads_; }
  uint32_t kv_heads() const { return kvHeads_; }
  uint32_t head_dim() const { return headDim_; }
  uint32_t ffn_length() const { return ffnLength_; }
  uint32_t vocab() const { return vocab_; }
  uint32_t ple_input_dim() const { return pleInputDim_; }
  uint32_t sliding_window() const { return slidingWindow_; }
  uint32_t shared_kv_layers() const { return sharedKvLayers_; }
  const std::vector<bool> &sliding_pattern() const { return slidingPattern_; }

private:
  void parse() {
    const uint8_t *p = base_, *end = base_ + size_;
    auto get_u32 = [&]() {
      uint32_t v;
      if (p + 4 > end) throw std::runtime_error("truncated GGUF");
      std::memcpy(&v, p, 4);
      p += 4;
      return v;
    };
    auto get_u64 = [&]() {
      uint64_t v;
      if (p + 8 > end) throw std::runtime_error("truncated GGUF");
      std::memcpy(&v, p, 8);
      p += 8;
      return v;
    };
    auto get_str = [&]() {
      uint64_t n = get_u64();
      if (p + n > end) throw std::runtime_error("truncated GGUF string");
      std::string s(reinterpret_cast<const char *>(p), n);
      p += n;
      return s;
    };
    std::function<void(uint32_t)> skip = [&](uint32_t kind) {
      static const int sz[] = {1, 1, 2, 2, 4, 4, 4, 1, 0, 0, 8, 8, 8};
      if (kind == 8) (void)get_str();
      else if (kind == 9) {
        uint32_t sub = get_u32();
        uint64_t n = get_u64();
        for (uint64_t i = 0; i < n; ++i) skip(sub);
      } else if (kind < 13) {
        p += sz[kind];
      } else {
        throw std::runtime_error("bad GGUF kv type");
      }
    };
    if (std::memcmp(p, "GGUF", 4) != 0) throw std::runtime_error("not a GGUF file");
    p += 4;
    if (get_u32() != 3) throw std::runtime_error("GGUF v3 required");
    uint64_t nt = get_u64(), nf = get_u64();
    for (uint64_t i = 0; i < nf; ++i) {
      std::string k = get_str();
      uint32_t kind = get_u32();
      if (kind == 4) {
        uint32_t v = get_u32();
        if (k == "gemma4.block_count") blockCount_ = v;
        else if (k == "gemma4.embedding_length") hidden_ = v;
        else if (k == "gemma4.feed_forward_length") ffnLength_ = v;
        else if (k == "gemma4.attention.head_count") heads_ = v;
        else if (k == "gemma4.attention.head_count_kv") kvHeads_ = v;
        else if (k == "gemma4.attention.key_length") headDim_ = v;
        else if (k == "gemma4.attention.sliding_window") slidingWindow_ = v;
        else if (k == "gemma4.attention.shared_kv_layers") sharedKvLayers_ = v;
        else if (k == "gemma4.embedding_length_per_layer_input") pleInputDim_ = v;
      } else if (kind == 9) {
        // Array — check for sliding_window_pattern
        uint32_t sub = get_u32();
        uint64_t n = get_u64();
        if (k == "gemma4.attention.sliding_window_pattern" && sub == 7) {
          // bool array — 1 byte per element
          slidingPattern_.resize(n);
          for (uint64_t i = 0; i < n; ++i) {
            uint8_t b;
            std::memcpy(&b, p, 1);
            p += 1;
            slidingPattern_[i] = (b != 0);
          }
        } else {
          for (uint64_t i = 0; i < n; ++i) skip(sub);
        }
      } else {
        skip(kind);
      }
    }
    for (uint64_t i = 0; i < nt; ++i) {
      std::string name = get_str();
      uint32_t nd = get_u32();
      GgufTensor t;
      t.ne.resize(nd);
      for (uint32_t d = 0; d < nd; ++d) t.ne[d] = get_u64();
      t.type = get_u32();
      t.offset = get_u64();
      tensors_[name] = std::move(t);
    }
    dataStart_ = (std::size_t(p - base_) + 31) / 32 * 32;
    // Infer vocab from token_embd shape
    if (tensors_.count("token_embd.weight")) {
      const auto &te = tensors_["token_embd.weight"];
      if (te.ne.size() >= 2) vocab_ = uint32_t(te.ne[1]);
    }
  }

  int fd_ = -1;
  const uint8_t *base_ = nullptr;
  std::size_t size_ = 0;
  std::size_t dataStart_ = 0;
  std::map<std::string, GgufTensor> tensors_;
  uint32_t blockCount_ = 42, hidden_ = 2560, ffnLength_ = 10240;
  uint32_t heads_ = 8, kvHeads_ = 2, headDim_ = 512;
  uint32_t vocab_ = 262144, pleInputDim_ = 256;
  uint32_t slidingWindow_ = 512, sharedKvLayers_ = 18;
  std::vector<bool> slidingPattern_;
};

std::vector<float> signs_for(uint32_t K, uint64_t seed) {
  std::mt19937_64 rng(seed * 0x9E3779B97F4A7C15ull + K);
  std::vector<float> s(K);
  for (auto &v : s) v = (rng() & 1) ? 1.0f : -1.0f;
  return s;
}

void write_file(const fs::path &p, const void *d, std::size_t n) {
  std::ofstream o(p, std::ios::binary);
  o.write(static_cast<const char *>(d), std::streamsize(n));
  if (!o) throw std::runtime_error("write failed: " + p.string());
}

// INT8 per-output-channel encoding
void encode_i8_rows(uint64_t N, uint64_t K,
                     const std::function<void(uint64_t, float *)> &getRow,
                     const std::string &outName, const std::string &srcDesc,
                     const fs::path &outDir, json &manifest) {
  if (manifest.contains(outName)) return;
  auto t0 = std::chrono::steady_clock::now();
  std::vector<int8_t> codes(N * K);
  std::vector<uint16_t> so(N), si(K, f32_to_bf16(1.0f));
  std::vector<float> row(K);
  double lossAll = 0.0, normAll = 0.0;

  for (uint64_t n = 0; n < N; ++n) {
    getRow(n, row.data());
    float peak = 0.0f;
    for (uint64_t k = 0; k < K; ++k) peak = std::max(peak, std::abs(row[k]));
    uint16_t s_bf = f32_to_bf16(std::max(peak / 127.0f, 1e-30f));
    float s = bf16_to_f32(s_bf);
    float inv_s = 1.0f / s;
    so[n] = s_bf;
    for (uint64_t k = 0; k < K; ++k) {
      long q = std::lrint(double(row[k]) * double(inv_s));
      q = std::clamp(q, -127L, 127L);
      codes[n * K + k] = int8_t(q);
      double rec = double(q) * double(s);
      double d = double(row[k]) - rec;
      lossAll += d * d;
      normAll += double(row[k]) * double(row[k]);
    }
  }
  write_file(outDir / (outName + ".i8"), codes.data(), codes.size());
  write_file(outDir / (outName + ".so"), so.data(), so.size() * 2);
  write_file(outDir / (outName + ".si"), si.data(), si.size() * 2);
  double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  double rel = std::sqrt(lossAll / std::max(normAll, 1e-30));
  manifest[outName] = {
      {"shape", {N, K}},
      {"segments", {{{"begin", 0}, {"end", N}, {"scale_index", 0}, {"part", "all"}}}},
      {"rel_error", rel},
      {"codec", "int8-channel-v1"},
      {"src", srcDesc},
      {"seconds", sec},
  };
  std::printf("%-50s %6llu x %6llu  [I8]       rel err %.4f  %.2f s\n", outName.c_str(),
              (unsigned long long)N, (unsigned long long)K, rel, sec);
  std::fflush(stdout);
}

void fwht_blocks(float *x, uint64_t K, uint32_t blk) {
  const float invSqrt = 1.0f / std::sqrt(float(blk));
  for (uint64_t off = 0; off < K; off += blk) {
    float *v = x + off;
    for (uint32_t h = 1; h < blk; h <<= 1) {
      for (uint64_t i = 0; i < blk; i += 2 * h) {
        for (uint32_t j = 0; j < h; ++j) {
          float a = v[i + j], b = v[i + j + h];
          v[i + j] = a + b;
          v[i + j + h] = a - b;
        }
      }
    }
    for (uint64_t i = 0; i < blk; ++i) v[i] *= invSqrt;
  }
}

// SQ6 encoding with Hadamard rotation (for tied output head / token_embd)
// Matches the Qwen4 converter's encode_sq6_tensor exactly.
void encode_sq6_tensor(const GgufReader &gguf, const std::string &srcName,
                       const std::string &outName, uint32_t hadamardBlock,
                       uint32_t nThreads, const fs::path &outDir, json &manifest) {
  if (manifest.contains(outName)) return;
  auto t0 = std::chrono::steady_clock::now();
  const auto &info = gguf.info(srcName);
  const uint64_t K = info.ne[0], N = info.ne[1];
  if ((K % 32) != 0 || (K % hadamardBlock) != 0)
    throw std::runtime_error("encode_sq6_tensor: K not divisible by 32/hadamardBlock");
  const uint8_t *src = gguf.ptr(info);
  const std::size_t rb = row_byte_size(info.type, K);
  const uint64_t rowBytesSq6 = (K / 32) * 25;

  auto signs = signs_for(uint32_t(K), 1);
  std::vector<uint8_t> codes(N * rowBytesSq6);
  std::vector<uint16_t> so(N), si(K, f32_to_bf16(1.0f)), sg(K);
  for (uint64_t k = 0; k < K; ++k) sg[k] = f32_to_bf16(signs[k]);

  nThreads = std::max(1u, nThreads);
  std::vector<double> thLoss(nThreads, 0.0), thNorm(nThreads, 0.0);
  std::vector<std::thread> pool;
  pool.reserve(nThreads);

  for (uint32_t th = 0; th < nThreads; ++th) {
    uint64_t rBeg = (N * th) / nThreads;
    uint64_t rEnd = (N * (th + 1)) / nThreads;
    pool.emplace_back([&, th, rBeg, rEnd]() {
      std::vector<float> row(K);
      std::vector<int8_t> bestQ(K), curQ(K);
      std::vector<uint8_t> bestSt(K / 8), curSt(K / 8);
      const uint64_t nGroups = K / 8;
      const uint64_t nBlocks = K / 32;
      double loss = 0.0, norm = 0.0;

      auto eval_scale = [&](float s, int8_t *outQ, uint8_t *outSt, double &sumWP, double &sumPP) -> double {
        const float invS = 1.0f / s;
        double mse = 0.0;
        sumWP = 0.0;
        sumPP = 0.0;
        for (uint64_t g = 0; g < nGroups; ++g) {
          const float *wg = &row[g * 8];
          double bestErr = 1e300;
          uint8_t bst = 0;
          int8_t bq[8] = {};
          double bWP = 0.0, bPP = 0.0;
          for (uint8_t st = 0; st < 4; ++st) {
            const int a = st & 1;
            const int sh = st >> 1;
            const float invStep = sh ? 0.25f : 0.5f;
            const float off = float(a << sh);
            double err = 0.0, gWP = 0.0, gPP = 0.0;
            int8_t tq[8];
            for (int j = 0; j < 8; ++j) {
              float x = wg[j] * invS;
              int q = int(std::lrintf((x - off) * invStep));
              q = std::clamp(q, -32, 31);
              int P = (2 * q + a) << sh;
              float d = wg[j] - s * float(P);
              err += double(d) * double(d);
              gWP += double(wg[j]) * double(P);
              gPP += double(P) * double(P);
              tq[j] = int8_t(q);
            }
            if (err < bestErr) {
              bestErr = err;
              bst = st;
              bWP = gWP;
              bPP = gPP;
              std::memcpy(bq, tq, 8);
            }
          }
          mse += bestErr;
          sumWP += bWP;
          sumPP += bPP;
          outSt[g] = bst;
          std::memcpy(&outQ[g * 8], bq, 8);
        }
        return mse;
      };

      static const float kAlphas[] = {0.56f, 0.64f, 0.72f, 0.80f, 0.88f, 0.96f, 1.04f};
      for (uint64_t r = rBeg; r < rEnd; ++r) {
        dequant_row(info.type, src + r * rb, K, row.data());
        for (uint64_t k = 0; k < K; ++k) row[k] *= signs[k];
        fwht_blocks(row.data(), K, hadamardBlock);

        float amax = 0.0f;
        double rNorm = 0.0;
        for (uint64_t k = 0; k < K; ++k) {
          float v = row[k];
          amax = std::max(amax, std::fabs(v));
          rNorm += double(v) * double(v);
        }
        norm += rNorm;

        uint8_t *dst = &codes[r * rowBytesSq6];
        if (amax == 0.0f) {
          std::memset(dst, 0, rowBytesSq6);
          so[r] = f32_to_bf16(1e-30f);
          continue;
        }

        const float baseS = amax / 126.0f;
        double bestMse = 1e300, bestWP = 0.0, bestPP = 0.0;
        float bestS = baseS;
        for (float alpha : kAlphas) {
          float s = std::max(baseS * alpha, 1e-30f);
          double wp = 0.0, pp = 0.0;
          double mse = eval_scale(s, curQ.data(), curSt.data(), wp, pp);
          if (mse < bestMse) {
            bestMse = mse;
            bestS = s;
            bestWP = wp;
            bestPP = pp;
          }
        }
        // Two alternating least-squares refinements
        for (int iter = 0; iter < 2; ++iter) {
          if (bestPP <= 0.0) break;
          float sNew = float(bestWP / bestPP);
          if (!(sNew > 0.0f)) break;
          double wp = 0.0, pp = 0.0;
          double mse = eval_scale(sNew, curQ.data(), curSt.data(), wp, pp);
          if (mse < bestMse) {
            bestMse = mse;
            bestS = sNew;
            bestWP = wp;
            bestPP = pp;
          } else {
            break;
          }
        }
        // Final quantization with exact stored BF16 scale
        uint16_t sBf = f32_to_bf16(std::max(bestS, 1e-30f));
        float sExact = bf16_to_f32(sBf);
        double wp = 0.0, pp = 0.0;
        double finalMse = eval_scale(sExact, bestQ.data(), bestSt.data(), wp, pp);
        so[r] = sBf;
        loss += finalMse;

        // Pack SQ6 codes: 32 elements per block -> 25 bytes
        // 8 quads of 4 elements × 6 bits = 24 bytes codes + 1 byte group states
        for (uint64_t b = 0; b < nBlocks; ++b) {
          uint8_t *blk = dst + b * 25;
          for (uint64_t quad = 0; quad < 8; ++quad) {
            uint64_t idx = b * 32 + quad * 4;
            uint32_t u0 = uint32_t(bestQ[idx + 0]) & 63u;
            uint32_t u1 = uint32_t(bestQ[idx + 1]) & 63u;
            uint32_t u2 = uint32_t(bestQ[idx + 2]) & 63u;
            uint32_t u3 = uint32_t(bestQ[idx + 3]) & 63u;
            uint32_t v = u0 | (u1 << 6) | (u2 << 12) | (u3 << 18);
            blk[quad * 3 + 0] = uint8_t(v & 0xFFu);
            blk[quad * 3 + 1] = uint8_t((v >> 8) & 0xFFu);
            blk[quad * 3 + 2] = uint8_t((v >> 16) & 0xFFu);
          }
          uint64_t g0 = b * 4;
          blk[24] = uint8_t(bestSt[g0 + 0] | (bestSt[g0 + 1] << 2) |
                            (bestSt[g0 + 2] << 4) | (bestSt[g0 + 3] << 6));
        }
      }
      thLoss[th] = loss;
      thNorm[th] = norm;
    });
  }
  for (auto &t : pool) t.join();

  double lossAll = 0.0, normAll = 0.0;
  for (uint32_t th = 0; th < nThreads; ++th) {
    lossAll += thLoss[th];
    normAll += thNorm[th];
  }

  write_file(outDir / (outName + ".sq6"), codes.data(), codes.size());
  write_file(outDir / (outName + ".so"), so.data(), so.size() * 2);
  write_file(outDir / (outName + ".si"), si.data(), si.size() * 2);
  write_file(outDir / (outName + ".signs"), sg.data(), sg.size() * 2);

  double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  double rel = std::sqrt(lossAll / std::max(normAll, 1e-30));
  manifest[outName] = {
      {"shape", {N, K}},
      {"codec", "sq6-g8-a1s1-v1"},
      {"hadamard_block", hadamardBlock},
      {"rel_error", rel},
      {"src", srcName},
      {"seconds", sec},
  };
  std::printf("%-50s %6llu x %6llu  [SQ6 H%u] rel err %.4f  %.2f s\n", outName.c_str(),
              (unsigned long long)N, (unsigned long long)K, hadamardBlock, rel, sec);
  std::fflush(stdout);
}

// Write F32 tensor directly (for norms, scales, small vectors)
void write_f32_part(const std::vector<float> &data, std::vector<uint64_t> shape,
                    const std::string &outName, const std::string &srcDesc,
                    const fs::path &outDir, json &manifest) {
  if (manifest.contains(outName)) return;
  write_file(outDir / (outName + ".f32"), data.data(), data.size() * 4);
  manifest[outName] = {
      {"shape", shape},
      {"codec", "fp32"},
      {"src", srcDesc},
  };
  std::printf("%-50s %6llu          [F32]      (copy)\n", outName.c_str(),
              (unsigned long long)data.size());
  std::fflush(stdout);
}

} // namespace

int main(int argc, char **argv) try {
  std::vector<fs::path> ggufPaths;
  fs::path outDir = "models/gemma4/shi4-parts";
  uint32_t hadamardBlock = 512;
  uint32_t nThreads = std::min(8u, std::max(1u, std::thread::hardware_concurrency()));

  for (int i = 1; i < argc; ++i) {
    std::string a = argv[i];
    if (a == "--gguf") ggufPaths.push_back(argv[++i]);
    else if (a == "--out") outDir = argv[++i];
    else if (a == "--hadamard") hadamardBlock = uint32_t(std::stoul(argv[++i]));
    else if (a == "--threads") nThreads = uint32_t(std::stoul(argv[++i]));
    else throw std::runtime_error("unknown arg: " + a);
  }
  if (ggufPaths.empty()) throw std::runtime_error("missing --gguf PATH");
  if (ggufPaths.size() > 1)
    throw std::runtime_error("Gemma 4 E4B is single-shard; multi-shard not yet supported");

  fs::create_directories(outDir);
  GgufReader gguf(ggufPaths[0]);

  const uint32_t L = gguf.block_count();
  const uint32_t H = gguf.hidden();
  const uint32_t F = gguf.ffn_length();
  const uint32_t V = gguf.vocab();
  const uint32_t PLE = gguf.ple_input_dim();

  std::printf("Gemma 4 converter: %u layers, H=%u, F=%u, V=%u, PLE=%u, hadamard=%u\n",
              L, H, F, V, PLE, hadamardBlock);
  std::printf("Threads: %u\n", nThreads);

  json manifest = json::object();
  if (fs::exists(outDir / "manifest.json"))
    manifest = json::parse(std::ifstream(outDir / "manifest.json"));
  auto save_manifest = [&]() { std::ofstream(outDir / "manifest.json") << manifest.dump(1); };

  // === Global tensors ===

  // token_embd -> SQ6 (tied output head)
  if (gguf.has("token_embd.weight")) {
    encode_sq6_tensor(gguf, "token_embd.weight", "text.token_embedding",
                      hadamardBlock, nThreads, outDir, manifest);
    save_manifest();
  }

  // per_layer_token_embd -> INT8 (huge tensor)
  if (gguf.has("per_layer_token_embd.weight")) {
    const auto &info = gguf.info("per_layer_token_embd.weight");
    const uint64_t N = info.ne[1], K = info.ne[0];
    const uint8_t *src = gguf.ptr(info);
    const std::size_t rb = row_byte_size(info.type, K);
    encode_i8_rows(N, K,
                   [&](uint64_t r, float *dst) {
                     dequant_row(info.type, src + r * rb, K, dst);
                   },
                   "text.per_layer_token_embedding", "per_layer_token_embd.weight",
                   outDir, manifest);
    save_manifest();
  }

  // per_layer_model_proj -> INT8
  if (gguf.has("per_layer_model_proj.weight")) {
    const auto &info = gguf.info("per_layer_model_proj.weight");
    const uint64_t N = info.ne[1], K = info.ne[0];
    const uint8_t *src = gguf.ptr(info);
    const std::size_t rb = row_byte_size(info.type, K);
    encode_i8_rows(N, K,
                   [&](uint64_t r, float *dst) {
                     dequant_row(info.type, src + r * rb, K, dst);
                   },
                   "text.per_layer_model_proj", "per_layer_model_proj.weight",
                   outDir, manifest);
    save_manifest();
  }

  // output_norm -> F32
  if (gguf.has("output_norm.weight")) {
    write_f32_part(gguf.read_f32_all("output_norm.weight"), {H},
                   "text.output_norm", "output_norm.weight", outDir, manifest);
    save_manifest();
  }

  // per_layer_proj_norm -> F32
  if (gguf.has("per_layer_proj_norm.weight")) {
    write_f32_part(gguf.read_f32_all("per_layer_proj_norm.weight"), {PLE},
                   "text.per_layer_proj_norm", "per_layer_proj_norm.weight", outDir, manifest);
    save_manifest();
  }

  // rope_freqs -> F32 (read dimension from tensor shape)
  if (gguf.has("rope_freqs.weight")) {
    const auto &info = gguf.info("rope_freqs.weight");
    write_f32_part(gguf.read_f32_all("rope_freqs.weight"), {info.ne[0]},
                   "text.rope_freqs", "rope_freqs.weight", outDir, manifest);
    save_manifest();
  }

  // === Per-block tensors ===
  const auto &pattern = gguf.sliding_pattern();

  for (uint32_t l = 0; l < L; ++l) {
    const std::string gp = "blk." + std::to_string(l) + ".";
    const bool isSliding = (l < pattern.size()) ? pattern[l] : true;

    std::printf("\n--- Block %u (%s attention) ---\n", l, isSliding ? "sliding" : "global");

    // Attention projections -> INT8
    auto encodeBlockI8 = [&](const std::string &srcName, const std::string &outName) {
      if (!gguf.has(srcName)) return;
      const auto &info = gguf.info(srcName);
      const uint64_t N = info.ne[1], K = info.ne[0];
      const uint8_t *src = gguf.ptr(info);
      const std::size_t rb = row_byte_size(info.type, K);
      encode_i8_rows(N, K,
                     [&](uint64_t r, float *dst) {
                       dequant_row(info.type, src + r * rb, K, dst);
                     },
                     outName, srcName, outDir, manifest);
      save_manifest();
    };

    encodeBlockI8(gp + "attn_q.weight", "text.layers." + std::to_string(l) + ".attention.query");
    encodeBlockI8(gp + "attn_k.weight", "text.layers." + std::to_string(l) + ".attention.key");
    encodeBlockI8(gp + "attn_v.weight", "text.layers." + std::to_string(l) + ".attention.value");
    encodeBlockI8(gp + "attn_output.weight", "text.layers." + std::to_string(l) + ".attention.output");

    // FFN projections -> INT8
    encodeBlockI8(gp + "ffn_gate.weight", "text.layers." + std::to_string(l) + ".ffn.gate");
    encodeBlockI8(gp + "ffn_up.weight", "text.layers." + std::to_string(l) + ".ffn.up");
    encodeBlockI8(gp + "ffn_down.weight", "text.layers." + std::to_string(l) + ".ffn.down");

    // PLE projections -> INT8
    encodeBlockI8(gp + "inp_gate.weight", "text.layers." + std::to_string(l) + ".ple.inp_gate");
    encodeBlockI8(gp + "proj.weight", "text.layers." + std::to_string(l) + ".ple.proj");

    // Norms -> F32
    auto writeBlockF32 = [&](const std::string &srcName, const std::string &outName, uint64_t dim) {
      if (!gguf.has(srcName)) return;
      write_f32_part(gguf.read_f32_all(srcName), {dim}, outName, srcName, outDir, manifest);
      save_manifest();
    };

    writeBlockF32(gp + "attn_norm.weight", "text.layers." + std::to_string(l) + ".attn_norm", H);
    writeBlockF32(gp + "post_attention_norm.weight", "text.layers." + std::to_string(l) + ".post_attention_norm", H);
    writeBlockF32(gp + "post_ffw_norm.weight", "text.layers." + std::to_string(l) + ".post_ffw_norm", H);
    writeBlockF32(gp + "post_norm.weight", "text.layers." + std::to_string(l) + ".post_norm", H);
    writeBlockF32(gp + "ffn_norm.weight", "text.layers." + std::to_string(l) + ".ffn_norm", H);
    // QK norms: read dimension from tensor shape, not hardcoded
    if (gguf.has(gp + "attn_q_norm.weight")) {
      const auto &info = gguf.info(gp + "attn_q_norm.weight");
      writeBlockF32(gp + "attn_q_norm.weight", "text.layers." + std::to_string(l) + ".attn_q_norm", info.ne[0]);
    }
    if (gguf.has(gp + "attn_k_norm.weight")) {
      const auto &info = gguf.info(gp + "attn_k_norm.weight");
      writeBlockF32(gp + "attn_k_norm.weight", "text.layers." + std::to_string(l) + ".attn_k_norm", info.ne[0]);
    }

    // layer_output_scale -> F32 (scalar)
    writeBlockF32(gp + "layer_output_scale.weight", "text.layers." + std::to_string(l) + ".layer_output_scale", 1);
  }

  std::printf("\n=== Conversion complete ===\n");
  std::printf("Parts written to: %s\n", outDir.c_str());
  std::printf("Manifest: %s\n", (outDir / "manifest.json").c_str());

  return 0;
} catch (const std::exception &e) {
  std::fprintf(stderr, "error: %s\n", e.what());
  return 1;
}