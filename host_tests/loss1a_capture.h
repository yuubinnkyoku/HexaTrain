// SPDX-License-Identifier: Apache-2.0
// Reusable, isolated host capture helpers for loss-1a (host pilot) and future
// QNN capture.  No production behavior is changed by this header; it only
// writes little-endian float32 tensor files and a machine-readable manifest.
#pragma once

#include <array>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace phonelm::loss1a {

struct TensorRecord {
  std::string name;          // e.g. "step1.pre_w.layer_009.wq"
  std::string file;          // relative to the output directory
  std::string role;          // pre_w, pre_momentum, gradient, post_w, post_momentum
  std::string suffix;        // wq, wk, wv, wo, ffn_w1, ffn_w2
  std::uint32_t layer = 0;   // zero-based layer
  std::vector<std::uint32_t> shape;
  std::uint32_t fanOut = 0;
  std::uint32_t fanIn = 0;
  std::size_t offset = 0;    // byte offset in the file
  std::size_t bytes = 0;
  std::string sha256;        // hex digest of the file bytes
};

// Minimal SHA-256 (hex) over arbitrary bytes, used for file digests.
inline std::string sha256Hex(const std::vector<std::uint8_t>& input) {
  static constexpr std::array<std::uint32_t, 64> k = {
      0x428a2f98u,0x71374491u,0xb5c0fbcfu,0xe9b5dba5u,0x3956c25bu,0x59f111f1u,0x923f82a4u,0xab1c5ed5u,
      0xd807aa98u,0x12835b01u,0x243185beu,0x550c7dc3u,0x72be5d74u,0x80deb1feu,0x9bdc06a7u,0xc19bf174u,
      0xe49b69c1u,0xefbe4786u,0x0fc19dc6u,0x240ca1ccu,0x2de92c6fu,0x4a7484aau,0x5cb0a9dcu,0x76f988dau,
      0x983e5152u,0xa831c66du,0xb00327c8u,0xbf597fc7u,0xc6e00bf3u,0xd5a79147u,0x06ca6351u,0x14292967u,
      0x27b70a85u,0x2e1b2138u,0x4d2c6dfcu,0x53380d13u,0x650a7354u,0x766a0abbu,0x81c2c92eu,0x92722c85u,
      0xa2bfe8a1u,0xa81a664bu,0xc24b8b70u,0xc76c51a3u,0xd192e819u,0xd6990624u,0xf40e3585u,0x106aa070u,
      0x19a4c116u,0x1e376c08u,0x2748774cu,0x34b0bcb5u,0x391c0cb3u,0x4ed8aa4au,0x5b9cca4fu,0x682e6ff3u,
      0x748f82eeu,0x78a5636fu,0x84c87814u,0x8cc70208u,0x90befffau,0xa4506cebu,0xbef9a3f7u,0xc67178f2u};
  auto rotr = [](std::uint32_t x, std::uint32_t n) {
    return (x >> n) | (x << (32u - n));
  };
  std::vector<std::uint8_t> bytes = input;
  const std::uint64_t bitLength = std::uint64_t(bytes.size()) * 8u;
  bytes.push_back(0x80u);
  while ((bytes.size() % 64u) != 56u) bytes.push_back(0);
  for (int shift = 56; shift >= 0; shift -= 8)
    bytes.push_back(std::uint8_t((bitLength >> shift) & 0xffu));
  std::array<std::uint32_t, 8> h = {0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u,
                                    0xa54ff53au, 0x510e527fu, 0x9b05688cu,
                                    0x1f83d9abu, 0x5be0cd19u};
  for (std::size_t block = 0; block < bytes.size(); block += 64) {
    std::array<std::uint32_t, 64> w{};
    for (std::size_t i = 0; i < 16; ++i) {
      w[i] = (std::uint32_t(bytes[block + 4 * i]) << 24) |
             (std::uint32_t(bytes[block + 4 * i + 1]) << 16) |
             (std::uint32_t(bytes[block + 4 * i + 2]) << 8) |
             std::uint32_t(bytes[block + 4 * i + 3]);
    }
    for (std::size_t i = 16; i < 64; ++i) {
      const std::uint32_t s0 = rotr(w[i - 15], 7) ^ rotr(w[i - 15], 18) ^ (w[i - 15] >> 3);
      const std::uint32_t s1 = rotr(w[i - 2], 17) ^ rotr(w[i - 2], 19) ^ (w[i - 2] >> 10);
      w[i] = w[i - 16] + s0 + w[i - 7] + s1;
    }
    std::uint32_t a = h[0], b = h[1], c = h[2], d = h[3];
    std::uint32_t e = h[4], f = h[5], g = h[6], hh = h[7];
    for (std::size_t i = 0; i < 64; ++i) {
      const std::uint32_t S1 = rotr(e, 6) ^ rotr(e, 11) ^ rotr(e, 25);
      const std::uint32_t ch = (e & f) ^ (~e & g);
      const std::uint32_t t1 = hh + S1 + ch + k[i] + w[i];
      const std::uint32_t S0 = rotr(a, 2) ^ rotr(a, 13) ^ rotr(a, 22);
      const std::uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
      const std::uint32_t t2 = S0 + maj;
      hh = g; g = f; f = e; e = d + t1;
      d = c; c = b; b = a; a = t1 + t2;
    }
    h[0] += a; h[1] += b; h[2] += c; h[3] += d;
    h[4] += e; h[5] += f; h[6] += g; h[7] += hh;
  }
  std::ostringstream out;
  out << std::hex << std::setfill('0');
  for (const std::uint32_t value : h) out << std::setw(8) << value;
  return out.str();
}

inline std::string jsonEscape(const std::string& value) {
  std::ostringstream out;
  for (const char ch : value) {
    switch (ch) {
      case '"': out << "\\\""; break;
      case '\\': out << "\\\\"; break;
      case '\n': out << "\\n"; break;
      case '\r': out << "\\r"; break;
      case '\t': out << "\\t"; break;
      default:
        if (static_cast<unsigned char>(ch) < 0x20) {
          out << "\\u" << std::hex << std::setw(4) << std::setfill('0')
              << int(static_cast<unsigned char>(ch));
        } else {
          out << ch;
        }
    }
  }
  return out.str();
}

// Write a float vector as little-endian float32 to `path` and return the
// SHA-256 hex digest of the written bytes.
inline std::string writeFloat32Le(const std::filesystem::path& path,
                                  const std::vector<float>& values) {
  std::vector<std::uint8_t> bytes(values.size() * sizeof(float));
  for (std::size_t i = 0; i < values.size(); ++i) {
    std::uint32_t bits = 0;
    static_assert(sizeof(float) == sizeof(std::uint32_t), "float32 required");
    std::memcpy(&bits, &values[i], sizeof(bits));
    bytes[4 * i + 0] = std::uint8_t(bits & 0xffu);
    bytes[4 * i + 1] = std::uint8_t((bits >> 8) & 0xffu);
    bytes[4 * i + 2] = std::uint8_t((bits >> 16) & 0xffu);
    bytes[4 * i + 3] = std::uint8_t((bits >> 24) & 0xffu);
  }
  std::ofstream out(path, std::ios::binary | std::ios::trunc);
  if (!out) throw std::runtime_error("LOSS1A_WRITE_OPEN_FAILED");
  if (!bytes.empty())
    out.write(reinterpret_cast<const char*>(bytes.data()),
              static_cast<std::streamsize>(bytes.size()));
  if (!out) throw std::runtime_error("LOSS1A_WRITE_FAILED");
  return sha256Hex(bytes);
}

}  // namespace phonelm::loss1a
