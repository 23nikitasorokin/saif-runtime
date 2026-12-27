// Clean-room RakNet 2.x (RAKNET_LEGACY) UDP client for SA-MP 0.3.7.
// GPL-2.0-only (part of Saif).
#pragma once

#include <netinet/in.h>

#include <cstdint>
#include <deque>
#include <functional>
#include <map>
#include <string>
#include <vector>

#include "samp_net/bitstream.h"

namespace samp_net {

enum Reliability : uint8_t {
  kUnreliable = 6,
  kUnreliableSequenced = 7,
  kReliable = 8,
  kReliableOrdered = 9,
  kReliableSequenced = 10,
};

enum PacketId : uint8_t {
  kIdInternalPing = 6,
  kIdConnectedPong = 9,
  kIdConnectionRequest = 11,
  kIdAuthKey = 12,
  kIdRpc = 20,
  kIdDetectLostConnections = 23,
  kIdOpenConnectionRequest = 24,
  kIdOpenConnectionReply = 25,
  kIdOpenConnectionCookie = 26,
  kIdConnectionAttemptFailed = 29,
  kIdNewIncomingConnection = 30,
  kIdNoFreeIncomingConnections = 31,
  kIdDisconnectionNotification = 32,
  kIdConnectionLost = 33,
  kIdConnectionRequestAccepted = 34,
  kIdConnectionBanned = 36,
  kIdInvalidPassword = 37,
  kIdModifiedPacket = 38,
  kIdTimestamp = 40,
};

enum class LinkState {
  Disconnected,
  Opening,        // sent ID_OPEN_CONNECTION_REQUEST (waiting for cookie or reply)
  Requesting,     // sent ID_CONNECTION_REQUEST (waiting for auth/accept)
  Connected,
};

struct SplitGroup {
  uint32_t count = 0;
  uint32_t received = 0;
  std::vector<std::vector<uint8_t>> parts;
  std::vector<size_t> part_bits;
  std::vector<bool> have;
};

class RakClient {
 public:
  RakClient() = default;
  ~RakClient();

  bool connect(const std::string& host, uint16_t port, const std::string& password = "");
  void disconnect(bool send_notify = true);
  void poll();  // non-blocking receive, ack flush, resend, keepalive ping

  bool send(const uint8_t* data, size_t bit_len, Reliability rel, uint8_t channel = 0);
  bool send(const BitStream& bs, Reliability rel, uint8_t channel = 0) {
    return send(bs.data(), bs.bits_used(), rel, channel);
  }
  bool send_rpc(uint8_t rpc_id, const BitStream& payload, Reliability rel = kReliableOrdered, uint8_t channel = 0);

  LinkState state() const { return state_; }
  uint16_t player_index() const { return player_index_; }
  uint32_t challenge_token() const { return challenge_token_; }
  uint32_t ping_ms() const { return ping_ms_; }
  const std::string& last_error() const { return last_error_; }

  std::function<void(uint32_t challenge_token, uint16_t player_index)> on_connected;
  std::function<void(uint8_t reason_packet_id, const std::string& reason)> on_disconnected;
  std::function<void(uint8_t rpc_id, BitStream& bs)> on_rpc;
  std::function<void(uint8_t packet_id, const uint8_t* data, size_t bit_len)> on_packet;

 private:
  struct PendingReliable {
    uint16_t msg_num = 0;
    Reliability rel = kReliable;
    uint8_t channel = 0;
    uint16_t order_idx = 0;
    std::vector<uint8_t> data;
    size_t bit_len = 0;
    uint64_t next_send_ms = 0;
    int retries = 0;
  };

  void send_raw(const uint8_t* data, size_t len);
  void send_open_request(bool with_cookie, uint16_t cookie);
  void send_connection_request();
  void send_acks();
  void send_datagram_item(uint16_t msg_num, Reliability rel, uint8_t channel, uint16_t order_idx,
                          const uint8_t* data, size_t bit_len);
  void send_ping();
  void handle_datagram(const uint8_t* data, size_t len);
  void handle_message(const uint8_t* data, size_t bit_len);
  void fail(uint8_t packet_id, const std::string& reason);
  static uint64_t now_ms();

  int sock_ = -1;
  sockaddr_in peer_{};
  uint16_t peer_port_ = 0;
  std::string password_;
  LinkState state_ = LinkState::Disconnected;
  std::string last_error_;

  uint16_t next_msg_num_ = 0;
  uint16_t order_idx_[32]{};
  uint16_t player_index_ = 0;
  uint32_t challenge_token_ = 0;
  uint32_t ping_ms_ = 0;

  uint64_t state_since_ms_ = 0;
  uint64_t last_retry_ms_ = 0;
  uint64_t last_recv_ms_ = 0;
  uint64_t last_ping_ms_ = 0;
  bool got_cookie_ = false;
  uint16_t cookie_val_ = 0;

  std::vector<uint16_t> pending_acks_;
  std::map<uint16_t, PendingReliable> resend_map_;
  std::map<uint16_t, SplitGroup> splits_;
};

}  // namespace samp_net
