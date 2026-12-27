// Clean-room RakNet 2.x (RAKNET_LEGACY) bit-level stream for native SA-MP 0.3.7 networking.
// GPL-2.0-only (part of Saif).
#pragma once

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <string>
#include <vector>

namespace samp_net {

class BitStream {
 public:
  BitStream() { buf_.reserve(256); }
  BitStream(const uint8_t* data, size_t byte_len) : buf_(data, data + byte_len), write_bits_(byte_len * 8) {}
  BitStream(const uint8_t* data, size_t bit_len, bool /*is_bits*/)
      : buf_(data, data + ((bit_len + 7) >> 3)), write_bits_(bit_len) {}

  void reset() { buf_.clear(); write_bits_ = 0; read_bits_ = 0; }
  void reset_read() { read_bits_ = 0; }

  const uint8_t* data() const { return buf_.data(); }
  uint8_t* data() { return buf_.data(); }
  size_t bits_used() const { return write_bits_; }
  size_t bytes_used() const { return (write_bits_ + 7) >> 3; }
  size_t read_offset() const { return read_bits_; }
  size_t unread_bits() const { return (read_bits_ <= write_bits_) ? (write_bits_ - read_bits_) : 0; }
  void ignore_bits(size_t n) { read_bits_ = std::min(read_bits_ + n, write_bits_); }
  void align_read_byte() { size_t rem = read_bits_ & 7; if (rem) ignore_bits(8 - rem); }
  void align_write_byte() {
    size_t rem = write_bits_ & 7;
    if (rem) { uint8_t z = 0; write_bits(&z, 8 - rem, true); }
  }

  // Matches RakNet BitStream bit packing (MSB-first within each byte).
  void write_bit(bool v) {
    ensure_bits(1);
    size_t byte_idx = write_bits_ >> 3;
    size_t bit_mod = write_bits_ & 7;
    if (bit_mod == 0) buf_[byte_idx] = 0;
    if (v) buf_[byte_idx] |= static_cast<uint8_t>(0x80 >> bit_mod);
    write_bits_++;
  }

  bool read_bit(bool& v) {
    if (read_bits_ + 1 > write_bits_) return false;
    v = (buf_[read_bits_ >> 3] & (0x80 >> (read_bits_ & 7))) != 0;
    read_bits_++;
    return true;
  }

  // align_right=true matches RakNet WriteBits(..., true) for scalar values where partial last byte is LSB-aligned.
  void write_bits(const uint8_t* in, size_t nbits, bool align_right = true) {
    if (nbits == 0) return;
    ensure_bits(nbits);
    const uint8_t* p = in;
    size_t remaining = nbits;
    while (remaining > 0) {
      uint8_t b = *p++;
      size_t take = (remaining >= 8) ? 8 : remaining;
      if (remaining < 8 && align_right) {
        b = static_cast<uint8_t>(b << (8 - remaining));
      }
      size_t bit_mod = write_bits_ & 7;
      size_t byte_idx = write_bits_ >> 3;
      if (bit_mod == 0) {
        buf_[byte_idx] = b;
      } else {
        buf_[byte_idx] |= static_cast<uint8_t>(b >> bit_mod);
        if (bit_mod + take > 8) {
          buf_[byte_idx + 1] = static_cast<uint8_t>(b << (8 - bit_mod));
        }
      }
      write_bits_ += take;
      remaining -= take;
    }
  }

  bool read_bits(uint8_t* out, size_t nbits, bool align_right = true) {
    if (nbits == 0) return true;
    if (read_bits_ + nbits > write_bits_) return false;
    size_t out_bytes = (nbits + 7) >> 3;
    std::memset(out, 0, out_bytes);
    size_t offset = 0;
    size_t remaining = nbits;
    while (remaining > 0) {
      size_t bit_mod = read_bits_ & 7;
      size_t byte_idx = read_bits_ >> 3;
      uint8_t val = 0;
      if (bit_mod == 0) {
        val = buf_[byte_idx];
      } else {
        val = static_cast<uint8_t>(buf_[byte_idx] << bit_mod);
        if (remaining > 8 - bit_mod) {
          val |= static_cast<uint8_t>(buf_[byte_idx + 1] >> (8 - bit_mod));
        }
      }
      if (remaining < 8) {
        val &= static_cast<uint8_t>(0xFF << (8 - remaining));
        if (align_right) val >>= (8 - remaining);
        out[offset] = val;
        read_bits_ += remaining;
        break;
      }
      out[offset++] = val;
      read_bits_ += 8;
      remaining -= 8;
    }
    return true;
  }

  void write_bytes(const void* src, size_t nbytes) {
    if (nbytes) write_bits(static_cast<const uint8_t*>(src), nbytes * 8, true);
  }
  bool read_bytes(void* dst, size_t nbytes) {
    if (!nbytes) return true;
    return read_bits(static_cast<uint8_t*>(dst), nbytes * 8, true);
  }

  void write_aligned_bytes(const void* src, size_t nbytes) {
    align_write_byte();
    write_bytes(src, nbytes);
  }
  bool read_aligned_bytes(void* dst, size_t nbytes) {
    align_read_byte();
    return read_bytes(dst, nbytes);
  }

  void write_stream(const BitStream& other, size_t nbits) {
    if (nbits) write_bits(other.data(), nbits, false);
  }

  template <typename T>
  void write(const T& v) {
    static_assert(std::is_trivially_copyable_v<T>);
    write_bytes(&v, sizeof(T));
  }
  void write_bool(bool v) { write_bit(v); }

  template <typename T>
  bool read(T& v) {
    static_assert(std::is_trivially_copyable_v<T>);
    return read_bytes(&v, sizeof(T));
  }
  bool read_bool(bool& v) { return read_bit(v); }

  // Matches RakNet BitStream::WriteCompressed / ReadCompressed (little-endian host).
  void write_compressed_bytes(const uint8_t* in, size_t nbytes, bool is_unsigned) {
    if (nbytes == 0) return;
    int cur = static_cast<int>(nbytes) - 1;
    uint8_t match = is_unsigned ? 0x00 : 0xFF;
    while (cur > 0) {
      if (in[cur] == match) {
        write_bit(true);
      } else {
        write_bit(false);
        write_bits(in, static_cast<size_t>(cur + 1) * 8, true);
        return;
      }
      cur--;
    }
    uint8_t half_match = is_unsigned ? 0x00 : 0xF0;
    if ((in[0] & 0xF0) == half_match) {
      write_bit(true);
      write_bits(&in[0], 4, true);
    } else {
      write_bit(false);
      write_bits(&in[0], 8, true);
    }
  }

  bool read_compressed_bytes(uint8_t* out, size_t nbytes, bool is_unsigned) {
    if (nbytes == 0) return true;
    int cur = static_cast<int>(nbytes) - 1;
    uint8_t match = is_unsigned ? 0x00 : 0xFF;
    while (cur > 0) {
      bool b = false;
      if (!read_bit(b)) return false;
      if (b) {
        out[cur] = match;
        cur--;
      } else {
        return read_bits(out, static_cast<size_t>(cur + 1) * 8, true);
      }
    }
    bool half = false;
    if (!read_bit(half)) return false;
    if (half) {
      uint8_t v = 0;
      if (!read_bits(&v, 4, true)) return false;
      out[0] = static_cast<uint8_t>((v & 0x0F) | (is_unsigned ? 0x00 : 0xF0));
    } else {
      if (!read_bits(&out[0], 8, true)) return false;
    }
    return true;
  }

  template <typename T>
  void write_compressed(const T& v) {
    write_compressed_bytes(reinterpret_cast<const uint8_t*>(&v), sizeof(T), std::is_unsigned_v<T>);
  }
  template <typename T>
  bool read_compressed(T& v) {
    return read_compressed_bytes(reinterpret_cast<uint8_t*>(&v), sizeof(T), std::is_unsigned_v<T>);
  }

  void write_str8(const std::string& s) {
    uint8_t n = static_cast<uint8_t>(std::min<size_t>(s.size(), 255));
    write(n);
    if (n) write_bytes(s.data(), n);
  }
  bool read_str8(std::string& s) {
    uint8_t n = 0;
    if (!read(n)) return false;
    s.resize(n);
    return n == 0 || read_bytes(s.data(), n);
  }

  bool read_str32(std::string& s, size_t max_len = 4096) {
    uint32_t n = 0;
    if (!read(n) || n > max_len) return false;
    s.resize(n);
    return n == 0 || read_bytes(s.data(), n);
  }

 private:
  void ensure_bits(size_t add) {
    size_t need_bytes = (write_bits_ + add + 7) >> 3;
    if (need_bytes > buf_.size()) buf_.resize(need_bytes, 0);
  }

  std::vector<uint8_t> buf_;
  size_t write_bits_ = 0;
  size_t read_bits_ = 0;
};

}  // namespace samp_net
