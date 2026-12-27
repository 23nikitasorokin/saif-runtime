// Clean-room SA-MP 0.3.7 protocol implementation (GPL-2.0-only).
#include "samp_net/samp_proto.h"

#include <CommonCrypto/CommonDigest.h>

#include <cstdio>

namespace samp_net {

SampClient::SampClient() {
  rak_.on_connected = [this](uint32_t token, uint16_t /*idx*/) { send_client_join(token); };
  rak_.on_disconnected = [this](uint8_t reason, const std::string& msg) {
    if (on_disconnected) on_disconnected(reason, msg);
  };
  rak_.on_rpc = [this](uint8_t rpc_id, BitStream& bs) { handle_rpc(rpc_id, bs); };
}

std::string SampClient::make_gpci(const std::string& nick) {
  // Deterministic 40-char uppercase hex client serial (divisible by 1001 per SA-MP 0.3.7 / open.mp protocol check).
  std::string seed = "saif-native-samp:" + nick;
  uint8_t d[CC_SHA1_DIGEST_LENGTH];
  CC_SHA1(seed.data(), static_cast<CC_LONG>(seed.size()), d);
  d[0] |= 0x10;
  uint32_t rem = 0;
  for (uint8_t b : d) rem = (rem * 256u + b) % 1001u;
  int32_t borrow = static_cast<int32_t>(rem);
  for (int i = CC_SHA1_DIGEST_LENGTH - 1; i >= 0 && borrow > 0; --i) {
    int32_t v = static_cast<int32_t>(d[i]) - borrow;
    if (v < 0) {
      int32_t q = (-v + 255) / 256;
      v += q * 256;
      borrow = q;
    } else {
      borrow = 0;
    }
    d[i] = static_cast<uint8_t>(v);
  }
  static constexpr char kHex[] = "0123456789ABCDEF";
  std::string out;
  out.reserve(40);
  for (uint8_t b : d) {
    out.push_back(kHex[b >> 4]);
    out.push_back(kHex[b & 0x0F]);
  }
  return out;
}

bool SampClient::connect(const std::string& host, uint16_t port, const std::string& nick,
                         const std::string& version, const std::string& password) {
  nick_ = nick;
  version_ = version;
  my_id_ = 0xFFFF;
  init_ = InitGameInfo{};
  return rak_.connect(host, port, password);
}

void SampClient::send_client_join(uint32_t challenge_token) {
  BitStream bs;
  bs.write<int32_t>(kNetGameVersion);
  bs.write<uint8_t>(1);  // mod = 1
  bs.write_str8(nick_);
  uint32_t resp = challenge_token ^ static_cast<uint32_t>(kNetGameVersion);
  bs.write<uint32_t>(resp);
  std::string auth_bs = make_gpci(nick_);
  bs.write_str8(auth_bs);
  bs.write_str8(version_);
  rak_.send_rpc(kRpcClientJoin, bs, kReliableOrdered, 0);
}

bool SampClient::send_chat(const std::string& text) {
  BitStream bs;
  bs.write_str8(text);
  return rak_.send_rpc(kRpcChat, bs, kReliableOrdered, 0);
}

bool SampClient::send_command(const std::string& cmd) {
  BitStream bs;
  uint32_t len = static_cast<uint32_t>(cmd.size());
  bs.write<uint32_t>(len);
  if (len) bs.write_bytes(cmd.data(), len);
  return rak_.send_rpc(kRpcServerCommand, bs, kReliableOrdered, 0);
}

bool SampClient::send_request_class(int32_t class_id) {
  BitStream bs;
  bs.write<int32_t>(class_id);
  return rak_.send_rpc(kRpcRequestClass, bs, kReliableOrdered, 0);
}

bool SampClient::send_request_spawn() {
  BitStream bs;
  return rak_.send_rpc(kRpcRequestSpawn, bs, kReliableOrdered, 0);
}

bool SampClient::send_spawn() {
  BitStream bs;
  return rak_.send_rpc(kRpcSpawn, bs, kReliableOrdered, 0);
}

bool SampClient::send_dialog_response(uint16_t dialog_id, uint8_t button, uint16_t list_item, const std::string& input) {
  BitStream bs;
  bs.write<uint16_t>(dialog_id);
  bs.write<uint8_t>(button);
  bs.write<uint16_t>(list_item);
  bs.write_str8(input);
  return rak_.send_rpc(kRpcDialogResponse, bs, kReliableOrdered, 0);
}

bool SampClient::send_onfoot_sync(const OnFootSync& sync) {
  BitStream bs;
  bs.write<uint8_t>(207);  // ID_PLAYER_SYNC
  bs.write_bytes(&sync, sizeof(sync));
  return rak_.send(bs, kUnreliableSequenced, 0);
}

void SampClient::handle_rpc(uint8_t rpc_id, BitStream& bs) {
  switch (rpc_id) {
    case kRpcInitGame: {
      InitGameInfo g;
      if (!bs.read_bool(g.zone_names) || !bs.read_bool(g.use_cj_walk) || !bs.read_bool(g.allow_weapons) ||
          !bs.read_bool(g.limit_chat_radius) || !bs.read(g.chat_radius) || !bs.read_bool(g.stunt_bonus) ||
          !bs.read(g.name_tag_distance) || !bs.read_bool(g.disable_enter_exits) || !bs.read_bool(g.name_tag_los) ||
          !bs.read_bool(g.manual_vehicle_engine) || !bs.read(g.spawns_available) || !bs.read(g.my_player_id) ||
          !bs.read_bool(g.show_name_tags) || !bs.read(g.show_player_markers) || !bs.read(g.world_time) ||
          !bs.read(g.weather) || !bs.read(g.gravity) || !bs.read_bool(g.lan_mode) || !bs.read(g.death_drop_money) ||
          !bs.read_bool(g.instagib) || !bs.read(g.onfoot_rate) || !bs.read(g.incar_rate) || !bs.read(g.weapon_rate) ||
          !bs.read(g.multiplier) || !bs.read(g.lag_comp)) {
        return;
      }
      bs.read_str8(g.hostname);
      init_ = g;
      my_id_ = g.my_player_id;
      if (on_init_game) on_init_game(g);
      return;
    }
    case kRpcClientMessage: {
      uint32_t color = 0;
      std::string text;
      if (bs.read(color) && bs.read_str32(text, 2048)) {
        if (on_client_message) on_client_message(color, text);
      }
      return;
    }
    case kRpcServerJoin: {
      PlayerJoinInfo p;
      if (bs.read(p.id) && bs.read(p.color) && bs.read(p.is_npc) && bs.read_str8(p.nick)) {
        if (on_server_join) on_server_join(p);
      }
      return;
    }
    case kRpcServerQuit: {
      uint16_t id = 0;
      uint8_t reason = 0;
      if (bs.read(id) && bs.read(reason)) {
        if (on_server_quit) on_server_quit(id, reason);
      }
      return;
    }
    case kRpcWorldPlayerAdd: {
      WorldPlayerAdd p;
      if (bs.read(p.id) && bs.read(p.team) && bs.read(p.skin) && bs.read(p.x) && bs.read(p.y) && bs.read(p.z) &&
          bs.read(p.angle) && bs.read(p.color) && bs.read(p.fighting_style)) {
        if (on_world_player_add) on_world_player_add(p);
      }
      return;
    }
    case kRpcWorldPlayerRemove: {
      uint16_t id = 0;
      if (bs.read(id) && on_world_player_remove) on_world_player_remove(id);
      return;
    }
    case kRpcSetPlayerPos: {
      float x = 0, y = 0, z = 0;
      if (bs.read(x) && bs.read(y) && bs.read(z) && on_set_pos) on_set_pos(x, y, z);
      return;
    }
    case kRpcShowDialog: {
      uint16_t id = 0;
      uint8_t style = 0;
      std::string title, b1, b2;
      if (bs.read(id) && bs.read(style) && bs.read_str8(title) && bs.read_str8(b1) && bs.read_str8(b2)) {
        if (on_dialog) on_dialog(id, style, title, b1, b2);
      }
      return;
    }
    default:
      if (on_unhandled_rpc) on_unhandled_rpc(rpc_id, bs.unread_bits());
      return;
  }
}

}  // namespace samp_net
