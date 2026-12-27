// Clean-room RakNet 2.x (RAKNET_LEGACY) UDP client implementation. GPL-2.0-only.
#include "samp_net/rak_client.h"

#include <arpa/inet.h>
#include <errno.h>
#include <fcntl.h>
#include <netdb.h>
#include <sys/socket.h>
#include <time.h>
#include <unistd.h>

#include <algorithm>
#include <cstdio>
#include <cstring>

#include "samp_net/crypto.h"

namespace samp_net {

RakClient::~RakClient() { disconnect(false); }

uint64_t RakClient::now_ms() { return clock_gettime_nsec_np(CLOCK_MONOTONIC_RAW) / 1000000ull; }

bool RakClient::connect(const std::string& host, uint16_t port, const std::string& password) {
  disconnect(false);
  addrinfo hints{};
  hints.ai_family = AF_INET;
  hints.ai_socktype = SOCK_DGRAM;
  char port_str[16];
  std::snprintf(port_str, sizeof(port_str), "%u", port);
  addrinfo* res = nullptr;
  if (getaddrinfo(host.c_str(), port_str, &hints, &res) != 0 || !res) {
    last_error_ = "DNS resolve failed for " + host;
    return false;
  }
  std::memcpy(&peer_, res->ai_addr, sizeof(peer_));
  freeaddrinfo(res);
  peer_port_ = port;
  password_ = password;

  sock_ = socket(AF_INET, SOCK_DGRAM, IPPROTO_UDP);
  if (sock_ < 0) {
    last_error_ = std::string("socket() failed: ") + std::strerror(errno);
    return false;
  }
  int fl = fcntl(sock_, F_GETFL, 0);
  if (fl >= 0) fcntl(sock_, F_SETFL, fl | O_NONBLOCK);
  int rcvbuf = 512 * 1024;
  setsockopt(sock_, SOL_SOCKET, SO_RCVBUF, &rcvbuf, sizeof(rcvbuf));

  next_msg_num_ = 0;
  std::memset(order_idx_, 0, sizeof(order_idx_));
  player_index_ = 0;
  challenge_token_ = 0;
  ping_ms_ = 0;
  pending_acks_.clear();
  resend_map_.clear();
  splits_.clear();
  got_cookie_ = false;
  cookie_val_ = 0;

  uint64_t t = now_ms();
  state_ = LinkState::Opening;
  state_since_ms_ = t;
  last_retry_ms_ = t;
  last_recv_ms_ = t;
  last_ping_ms_ = t;
  send_open_request(false, 0);
  return true;
}

void RakClient::disconnect(bool send_notify) {
  if (sock_ >= 0) {
    if (send_notify && state_ == LinkState::Connected) {
      uint8_t id = kIdDisconnectionNotification;
      send(&id, 8, kReliableOrdered, 0);
    }
    close(sock_);
    sock_ = -1;
  }
  state_ = LinkState::Disconnected;
  pending_acks_.clear();
  resend_map_.clear();
  splits_.clear();
}

void RakClient::send_raw(const uint8_t* data, size_t len) {
  if (sock_ < 0) return;
  std::vector<uint8_t> enc;
  if (!encrypt_packet(data, len, peer_port_, enc)) return;
  sendto(sock_, enc.data(), enc.size(), 0, reinterpret_cast<sockaddr*>(&peer_), sizeof(peer_));
}

void RakClient::send_open_request(bool with_cookie, uint16_t cookie) {
  uint16_t v = with_cookie ? cookie : 0;
  uint8_t pkt[3] = {kIdOpenConnectionRequest, static_cast<uint8_t>(v & 0xFF),
                    static_cast<uint8_t>((v >> 8) & 0xFF)};
  send_raw(pkt, sizeof(pkt));
}

void RakClient::send_connection_request() {
  BitStream bs;
  bs.write<uint8_t>(kIdConnectionRequest);
  if (!password_.empty()) bs.write_bytes(password_.data(), password_.size());
  send(bs, kReliable, 0);
}

void RakClient::send_ping() {
  BitStream bs;
  bs.write<uint8_t>(kIdInternalPing);
  bs.write<uint32_t>(static_cast<uint32_t>(now_ms()));
  send(bs, kUnreliable, 0);
}

void RakClient::send_acks() {
  if (pending_acks_.empty()) return;
  std::sort(pending_acks_.begin(), pending_acks_.end());
  pending_acks_.erase(std::unique(pending_acks_.begin(), pending_acks_.end()), pending_acks_.end());

  struct Range { uint16_t lo, hi; };
  std::vector<Range> ranges;
  for (uint16_t n : pending_acks_) {
    if (!ranges.empty() && n == static_cast<uint16_t>(ranges.back().hi + 1)) {
      ranges.back().hi = n;
    } else {
      ranges.push_back({n, n});
    }
  }
  pending_acks_.clear();

  BitStream bs;
  bs.write_bit(true);  // hasAcks = true
  uint16_t count = static_cast<uint16_t>(ranges.size());
  bs.write_compressed(count);
  for (const auto& r : ranges) {
    bool eq = (r.lo == r.hi);
    bs.write_bit(eq);
    bs.write<uint16_t>(r.lo);
    if (!eq) bs.write<uint16_t>(r.hi);
  }
  send_raw(bs.data(), bs.bytes_used());
}

void RakClient::send_datagram_item(uint16_t msg_num, Reliability rel, uint8_t channel, uint16_t order_idx,
                                   const uint8_t* data, size_t bit_len) {
  BitStream bs;
  bs.write_bit(false);  // hasAcks = false
  bs.write<uint16_t>(msg_num);
  uint8_t rel_b = static_cast<uint8_t>(rel);
  bs.write_bits(&rel_b, 4, true);
  if (rel == kUnreliableSequenced || rel == kReliableSequenced || rel == kReliableOrdered) {
    uint8_t ch = channel & 0x1F;
    bs.write_bits(&ch, 5, true);
    bs.write<uint16_t>(order_idx);
  }
  bs.write_bit(false);  // isSplitPacket = false
  uint16_t blen16 = static_cast<uint16_t>(bit_len);
  bs.write_compressed(blen16);
  bs.write_aligned_bytes(data, (bit_len + 7) >> 3);
  send_raw(bs.data(), bs.bytes_used());
}

bool RakClient::send(const uint8_t* data, size_t bit_len, Reliability rel, uint8_t channel) {
  if (sock_ < 0 || !data || bit_len == 0) return false;
  uint16_t msg_num = next_msg_num_++;
  uint16_t oidx = 0;
  if (rel == kUnreliableSequenced || rel == kReliableSequenced || rel == kReliableOrdered) {
    oidx = order_idx_[channel & 0x1F]++;
  }
  send_datagram_item(msg_num, rel, channel, oidx, data, bit_len);
  if (rel == kReliable || rel == kReliableOrdered || rel == kReliableSequenced) {
    PendingReliable pr;
    pr.msg_num = msg_num;
    pr.rel = rel;
    pr.channel = channel;
    pr.order_idx = oidx;
    size_t nbytes = (bit_len + 7) >> 3;
    pr.data.assign(data, data + nbytes);
    pr.bit_len = bit_len;
    pr.next_send_ms = now_ms() + 350;
    resend_map_[msg_num] = std::move(pr);
  }
  return true;
}

bool RakClient::send_rpc(uint8_t rpc_id, const BitStream& payload, Reliability rel, uint8_t channel) {
  BitStream bs;
  bs.write<uint8_t>(kIdRpc);
  bs.write<uint8_t>(rpc_id);
  uint32_t bit_len = static_cast<uint32_t>(payload.bits_used());
  bs.write_compressed(bit_len);
  if (bit_len > 0) bs.write_stream(payload, bit_len);
  return send(bs, rel, channel);
}

void RakClient::fail(uint8_t packet_id, const std::string& reason) {
  last_error_ = reason;
  disconnect(false);
  if (on_disconnected) on_disconnected(packet_id, reason);
}

void RakClient::handle_message(const uint8_t* data, size_t bit_len) {
  if (bit_len < 8) return;
  size_t byte_len = (bit_len + 7) >> 3;
  uint8_t id = data[0];

  switch (id) {
    case kIdInternalPing: {
      if (byte_len >= 5) {
        uint32_t t = 0;
        std::memcpy(&t, data + 1, 4);
        BitStream pong;
        pong.write<uint8_t>(kIdConnectedPong);
        pong.write<uint32_t>(t);
        pong.write<uint32_t>(static_cast<uint32_t>(now_ms()));
        send(pong, kUnreliable, 0);
      }
      return;
    }
    case kIdConnectedPong: {
      if (byte_len >= 5) {
        uint32_t sent = 0;
        std::memcpy(&sent, data + 1, 4);
        uint32_t now = static_cast<uint32_t>(now_ms());
        if (now >= sent) ping_ms_ = now - sent;
      }
      return;
    }
    case kIdAuthKey: {
      if (byte_len < 2) return;
      uint8_t ch_len = data[1];
      if (byte_len < static_cast<size_t>(2 + ch_len)) return;
      std::string resp = auth_key_response(reinterpret_cast<const char*>(data + 2), ch_len);
      BitStream bs;
      bs.write<uint8_t>(kIdAuthKey);
      bs.write<uint8_t>(static_cast<uint8_t>(resp.size()));
      bs.write_bytes(resp.data(), resp.size());
      send(bs, kReliable, 0);
      return;
    }
    case kIdConnectionRequestAccepted: {
      if (byte_len < 1 + 4 + 2 + 2 + 4) return;
      BitStream bs(data + 1, byte_len - 1);
      uint32_t addr = 0;
      uint16_t port = 0, pidx = 0;
      uint32_t token = 0;
      if (!bs.read(addr) || !bs.read(port) || !bs.read(pidx) || !bs.read(token)) return;
      player_index_ = pidx;
      challenge_token_ = token;

      BitStream out;
      out.write<uint8_t>(kIdNewIncomingConnection);
      out.write<uint32_t>(peer_.sin_addr.s_addr);
      out.write<uint16_t>(peer_port_);
      send(out, kReliable, 0);

      state_ = LinkState::Connected;
      state_since_ms_ = now_ms();
      last_ping_ms_ = state_since_ms_;
      if (on_connected) on_connected(token, pidx);
      return;
    }
    case kIdRpc: {
      if (bit_len < 16) return;
      BitStream bs(data, bit_len, true);
      bs.ignore_bits(8);
      uint8_t rpc_id = 0;
      if (!bs.read(rpc_id)) return;
      uint32_t rpc_bits = 0;
      if (!bs.read_compressed(rpc_bits)) return;
      if (rpc_bits > bs.unread_bits()) return;
      if (rpc_bits == 0) {
        BitStream empty;
        if (on_rpc) on_rpc(rpc_id, empty);
      } else {
        std::vector<uint8_t> payload((rpc_bits + 7) >> 3);
        if (!bs.read_bits(payload.data(), rpc_bits, false)) return;
        BitStream pbs(payload.data(), rpc_bits, true);
        if (on_rpc) on_rpc(rpc_id, pbs);
      }
      return;
    }
    case kIdInvalidPassword: fail(id, "Wrong server password"); return;
    case kIdConnectionBanned: fail(id, "Banned from server"); return;
    case kIdNoFreeIncomingConnections: fail(id, "Server is full"); return;
    case kIdDisconnectionNotification: fail(id, "Server closed the connection"); return;
    case kIdConnectionLost: fail(id, "Lost connection to server"); return;
    default:
      if (on_packet) on_packet(id, data, bit_len);
      return;
  }
}

void RakClient::handle_datagram(const uint8_t* data, size_t len) {
  if (len == 0) return;
  last_recv_ms_ = now_ms();

  // Offline / unconnected control replies (1..3 bytes).
  if (len <= 3) {
    uint8_t id = data[0];
    if (id == kIdOpenConnectionCookie && len == 3) {
      uint16_t raw = static_cast<uint16_t>(data[1]) | (static_cast<uint16_t>(data[2]) << 8);
      cookie_val_ = static_cast<uint16_t>(raw ^ kSampCookieXor);
      got_cookie_ = true;
      send_open_request(true, cookie_val_);
      return;
    }
    if (id == kIdOpenConnectionReply && len <= 2 && state_ == LinkState::Opening) {
      state_ = LinkState::Requesting;
      state_since_ms_ = now_ms();
      send_connection_request();
      return;
    }
    if (len <= 2 && id == kIdConnectionBanned) { fail(id, "Banned from server"); return; }
    if (len <= 2 && id == kIdNoFreeIncomingConnections) { fail(id, "Server is full"); return; }
    if (len <= 2 && id == kIdConnectionAttemptFailed) { fail(id, "Connection attempt failed"); return; }
  }

  BitStream bs(data, len);
  bool has_acks = false;
  if (!bs.read_bit(has_acks)) return;
  if (has_acks) {
    uint16_t count = 0;
    if (!bs.read_compressed(count)) return;
    for (uint16_t i = 0; i < count; ++i) {
      bool eq = false;
      uint16_t lo = 0, hi = 0;
      if (!bs.read_bit(eq) || !bs.read(lo)) return;
      hi = lo;
      if (!eq && !bs.read(hi)) return;
      if (hi < lo || hi - lo > 4096) return;
      for (uint32_t m = lo; m <= hi; ++m) resend_map_.erase(static_cast<uint16_t>(m));
    }
  }

  // Parse one or more internal packets inside this datagram.
  while (bs.unread_bits() >= 16) {
    uint16_t msg_num = 0;
    if (!bs.read(msg_num)) break;
    uint8_t rel_b = 0;
    if (!bs.read_bits(&rel_b, 4, true)) break;
    Reliability rel = static_cast<Reliability>(rel_b);
    if (rel == kUnreliableSequenced || rel == kReliableSequenced || rel == kReliableOrdered) {
      uint8_t ch = 0;
      uint16_t oidx = 0;
      if (!bs.read_bits(&ch, 5, true) || !bs.read(oidx)) break;
    }
    bool is_split = false;
    if (!bs.read_bit(is_split)) break;
    uint16_t split_id = 0;
    uint32_t split_idx = 0, split_cnt = 0;
    if (is_split) {
      if (!bs.read(split_id) || !bs.read_compressed(split_idx) || !bs.read_compressed(split_cnt)) break;
      if (split_cnt == 0 || split_cnt > 512 || split_idx >= split_cnt) break;
    }
    uint16_t bit_len = 0;
    if (!bs.read_compressed(bit_len)) break;
    size_t byte_len = (bit_len + 7) >> 3;
    if (byte_len > kMaxMtu || bs.unread_bits() < byte_len * 8) break;
    std::vector<uint8_t> payload(byte_len);
    if (!bs.read_aligned_bytes(payload.data(), byte_len)) break;

    if (rel == kReliable || rel == kReliableOrdered || rel == kReliableSequenced) {
      pending_acks_.push_back(msg_num);
    }

    if (is_split) {
      auto& g = splits_[split_id];
      if (g.count != split_cnt) {
        g = SplitGroup{};
        g.count = split_cnt;
        g.parts.resize(split_cnt);
        g.part_bits.resize(split_cnt, 0);
        g.have.resize(split_cnt, false);
      }
      if (!g.have[split_idx]) {
        g.have[split_idx] = true;
        g.parts[split_idx] = std::move(payload);
        g.part_bits[split_idx] = bit_len;
        g.received++;
      }
      if (g.received == g.count) {
        std::vector<uint8_t> full;
        size_t total_bytes = 0;
        for (const auto& p : g.parts) total_bytes += p.size();
        full.reserve(total_bytes);
        for (const auto& p : g.parts) full.insert(full.end(), p.begin(), p.end());
        splits_.erase(split_id);
        handle_message(full.data(), full.size() * 8);
      }
    } else {
      handle_message(payload.data(), bit_len);
    }
  }
}

void RakClient::poll() {
  if (sock_ < 0 || state_ == LinkState::Disconnected) return;

  uint8_t buf[2048];
  for (int iter = 0; iter < 128; ++iter) {
    sockaddr_in from{};
    socklen_t flen = sizeof(from);
    ssize_t n = recvfrom(sock_, buf, sizeof(buf), 0, reinterpret_cast<sockaddr*>(&from), &flen);
    if (n <= 0) break;
    handle_datagram(buf, static_cast<size_t>(n));
    if (state_ == LinkState::Disconnected) return;
  }

  send_acks();

  uint64_t now = now_ms();
  // Resend unacked reliable messages.
  for (auto& [id, pr] : resend_map_) {
    if (now >= pr.next_send_ms) {
      send_datagram_item(pr.msg_num, pr.rel, pr.channel, pr.order_idx, pr.data.data(), pr.bit_len);
      pr.retries++;
      pr.next_send_ms = now + std::min<uint64_t>(2000, 350u * (1u << std::min(pr.retries, 3)));
    }
  }

  if (state_ == LinkState::Opening && now - last_retry_ms_ >= 1000) {
    last_retry_ms_ = now;
    if (now - state_since_ms_ >= 10000) {
      fail(kIdConnectionAttemptFailed, "Server did not respond");
      return;
    }
    send_open_request(got_cookie_, cookie_val_);
  } else if (state_ == LinkState::Requesting && now - state_since_ms_ >= 10000) {
    fail(kIdConnectionAttemptFailed, "Connection handshake timed out");
    return;
  } else if (state_ == LinkState::Connected) {
    if (now - last_ping_ms_ >= 2000) {
      last_ping_ms_ = now;
      send_ping();
    }
    if (now - last_recv_ms_ >= 15000) {
      fail(kIdConnectionLost, "Server timed out");
    }
  }
}

}  // namespace samp_net
