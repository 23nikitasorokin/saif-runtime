// Clean-room SA-MP 0.3.7 protocol layer on top of RakClient (GPL-2.0-only).
#pragma once

#include <cstdint>
#include <functional>
#include <string>

#include "samp_net/rak_client.h"

namespace samp_net {

constexpr int32_t kNetGameVersion = 4057;  // SA-MP 0.3.7

// Public SA-MP 0.3.7 RPC IDs.
enum RpcId : uint8_t {
  kRpcServerJoin = 137,
  kRpcServerQuit = 138,
  kRpcInitGame = 139,
  kRpcClientJoin = 25,
  kRpcSetPlayerPos = 12,
  kRpcSetPlayerFacingAngle = 19,
  kRpcSetPlayerHealth = 14,
  kRpcSetPlayerArmour = 66,
  kRpcSetPlayerSkin = 153,
  kRpcSetPlayerInterior = 156,
  kRpcWorldPlayerAdd = 32,
  kRpcWorldPlayerRemove = 163,
  kRpcWorldVehicleAdd = 164,
  kRpcWorldVehicleRemove = 165,
  kRpcClientMessage = 93,
  kRpcChat = 101,
  kRpcServerCommand = 50,
  kRpcRequestClass = 128,
  kRpcRequestSpawn = 129,
  kRpcSpawn = 52,
  kRpcShowDialog = 61,
  kRpcDialogResponse = 62,
  kRpcScmEvent = 96,
  kRpcShowGameText = 73,
  kRpcSetCameraPos = 157,
  kRpcSetCameraLookAt = 158,
  kRpcSetCameraBehind = 162,
  kRpcSetWorldTime = 94,
  kRpcSetWeather = 152,
  kRpcToggleControllable = 15,
};

struct InitGameInfo {
  bool zone_names = false;
  bool use_cj_walk = false;
  bool allow_weapons = false;
  bool limit_chat_radius = false;
  float chat_radius = 0.0f;
  bool stunt_bonus = false;
  float name_tag_distance = 0.0f;
  bool disable_enter_exits = false;
  bool name_tag_los = false;
  bool manual_vehicle_engine = false;
  int32_t spawns_available = 0;
  uint16_t my_player_id = 0;
  bool show_name_tags = true;
  int32_t show_player_markers = 0;
  uint8_t world_time = 12;
  uint8_t weather = 10;
  float gravity = 0.008f;
  bool lan_mode = false;
  int32_t death_drop_money = 0;
  bool instagib = false;
  int32_t onfoot_rate = 40;
  int32_t incar_rate = 40;
  int32_t weapon_rate = 40;
  int32_t multiplier = 10;
  int32_t lag_comp = 1;
  std::string hostname;
};

struct PlayerJoinInfo {
  uint16_t id = 0;
  uint32_t color = 0;
  uint8_t is_npc = 0;
  std::string nick;
};

struct WorldPlayerAdd {
  uint16_t id = 0;
  uint8_t team = 0;
  uint32_t skin = 0;
  float x = 0, y = 0, z = 0;
  float angle = 0;
  uint32_t color = 0;
  uint8_t fighting_style = 0;
};

#pragma pack(push, 1)
struct OnFootSync {
  uint16_t lr_keys = 0;
  uint16_t ud_keys = 0;
  uint16_t keys = 0;
  float pos[3] = {0, 0, 0};
  float quat[4] = {1, 0, 0, 0};
  uint8_t health = 100;
  uint8_t armour = 0;
  uint8_t weapon = 0;
  uint8_t special_action = 0;
  float vel[3] = {0, 0, 0};
  float surf_offset[3] = {0, 0, 0};
  uint16_t surf_id = 0;
  uint16_t anim_id = 0;
  uint16_t anim_flags = 0;
};
#pragma pack(pop)

class SampClient {
 public:
  SampClient();

  bool connect(const std::string& host, uint16_t port, const std::string& nick,
               const std::string& version = "0.3.7-R5", const std::string& password = "");
  void disconnect(bool send_notify = true) { rak_.disconnect(send_notify); }
  void poll() { rak_.poll(); }

  bool send_chat(const std::string& text);
  bool send_command(const std::string& cmd_with_slash);
  bool send_request_class(int32_t class_id);
  bool send_request_spawn();
  bool send_spawn();
  bool send_dialog_response(uint16_t dialog_id, uint8_t button, uint16_t list_item, const std::string& input);
  bool send_onfoot_sync(const OnFootSync& sync);

  LinkState state() const { return rak_.state(); }
  uint16_t my_id() const { return my_id_; }
  uint32_t ping_ms() const { return rak_.ping_ms(); }
  const std::string& hostname() const { return init_.hostname; }

  std::function<void(const InitGameInfo&)> on_init_game;
  std::function<void(uint32_t argb, const std::string& text)> on_client_message;
  std::function<void(const PlayerJoinInfo&)> on_server_join;
  std::function<void(uint16_t id, uint8_t reason)> on_server_quit;
  std::function<void(const WorldPlayerAdd&)> on_world_player_add;
  std::function<void(uint16_t id)> on_world_player_remove;
  std::function<void(float x, float y, float z)> on_set_pos;
  std::function<void(uint16_t id, uint8_t style, const std::string& title, const std::string& btn1, const std::string& btn2)> on_dialog;
  std::function<void(uint8_t rpc_id, size_t bits)> on_unhandled_rpc;
  std::function<void(uint8_t reason, const std::string& msg)> on_disconnected;

 private:
  void send_client_join(uint32_t challenge_token);
  void handle_rpc(uint8_t rpc_id, BitStream& bs);
  static std::string make_gpci(const std::string& nick);

  RakClient rak_;
  std::string nick_;
  std::string version_;
  uint16_t my_id_ = 0xFFFF;
  InitGameInfo init_;
};

}  // namespace samp_net
