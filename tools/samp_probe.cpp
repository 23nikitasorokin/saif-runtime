// Standalone clean-room SA-MP 0.3.7 client probe (no GTA:SA, no samp.dll).
// Usage:
//   samp-probe --self-test
//   samp-probe <host> <port> [nick] [version] [password] [--seconds N]
#include <poll.h>
#include <signal.h>
#include <unistd.h>

#include <atomic>
#include <cassert>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <string>

#include "samp_net/bitstream.h"
#include "samp_net/crypto.h"
#include "samp_net/samp_proto.h"

namespace {

std::atomic<bool> g_stop{false};
void on_sig(int) { g_stop.store(true); }

int run_self_test() {
  using namespace samp_net;

  // 1. BitStream unaligned bit + scalar + compressed round-trip.
  {
    BitStream bs;
    bs.write_bit(false);
    bs.write<uint16_t>(0x1234);
    uint8_t rel = kReliableOrdered;
    bs.write_bits(&rel, 4, true);
    uint8_t ch = 3;
    bs.write_bits(&ch, 5, true);
    bs.write<uint16_t>(0x0042);
    bs.write_bit(false);
    uint16_t bit_len = 80;
    bs.write_compressed(bit_len);
    const char msg[] = "HelloSAMP!";
    bs.write_aligned_bytes(msg, 10);

    bs.reset_read();
    bool ack = true;
    uint16_t mn = 0, oi = 0, bl = 0;
    uint8_t r_rel = 0, r_ch = 0;
    bool sp = true;
    char out[11]{};
    assert(bs.read_bit(ack) && !ack);
    assert(bs.read(mn) && mn == 0x1234);
    assert(bs.read_bits(&r_rel, 4, true) && r_rel == kReliableOrdered);
    assert(bs.read_bits(&r_ch, 5, true) && r_ch == 3);
    assert(bs.read(oi) && oi == 0x0042);
    assert(bs.read_bit(sp) && !sp);
    assert(bs.read_compressed(bl) && bl == 80);
    assert(bs.read_aligned_bytes(out, 10) && std::memcmp(out, msg, 10) == 0);
  }

  // 2. WriteCompressed/ReadCompressed edge values.
  {
    BitStream bs;
    const uint32_t u32_vals[] = {0, 1, 15, 16, 255, 256, 0x1234, 0x123456, 0xDEADBEEF};
    const uint16_t u16_vals[] = {0, 7, 15, 16, 255, 256, 12000, 65535};
    for (uint32_t v : u32_vals) bs.write_compressed(v);
    for (uint16_t v : u16_vals) bs.write_compressed(v);
    bs.reset_read();
    for (uint32_t expected : u32_vals) {
      uint32_t got = 0;
      assert(bs.read_compressed(got) && got == expected);
    }
    for (uint16_t expected : u16_vals) {
      uint16_t got = 0;
      assert(bs.read_compressed(got) && got == expected);
    }
  }

  // 3. RPC framing with unaligned bools (InitGame layout).
  {
    BitStream bs;
    bs.write_bool(true);
    bs.write_bool(false);
    bs.write_bool(true);
    bs.write_bool(false);
    bs.write<float>(123.5f);
    bs.write_bool(true);
    bs.write<float>(70.0f);
    bs.write_str8("Test Server");
    bs.reset_read();
    bool b1 = false, b2 = true, b3 = false, b4 = true, b5 = false;
    float f1 = 0, f2 = 0;
    std::string host;
    assert(bs.read_bool(b1) && b1);
    assert(bs.read_bool(b2) && !b2);
    assert(bs.read_bool(b3) && b3);
    assert(bs.read_bool(b4) && !b4);
    assert(bs.read(f1) && f1 == 123.5f);
    assert(bs.read_bool(b5) && b5);
    assert(bs.read(f2) && f2 == 70.0f);
    assert(bs.read_str8(host) && host == "Test Server");
  }

  // 4. Packet encryption sanity check (checksum + length + port sensitivity).
  {
    const uint8_t pkt[3] = {kIdOpenConnectionRequest, 0x34, 0x12};
    std::vector<uint8_t> e1, e2;
    assert(encrypt_packet(pkt, sizeof(pkt), 7777, e1) && e1.size() == 4);
    assert(encrypt_packet(pkt, sizeof(pkt), 7778, e2) && e2.size() == 4);
    uint8_t cksum = static_cast<uint8_t>((pkt[0] & 0xAA) ^ (pkt[1] & 0xAA) ^ (pkt[2] & 0xAA));
    assert(e1[0] == cksum && e2[0] == cksum);
    assert(e1[1] == e2[1]);  // even index unaffected by port key
    assert(e1[2] != e2[2]);  // odd index XORed with (port ^ 0xCC)
  }

  // 5. AuthKey response format check (40 uppercase hex chars, NUL-terminated challenge).
  {
    const char ch1[] = "0123456789ABCDEF";
    const char ch2[] = "0123456789ABCDEF\0garbage";
    std::string r1 = auth_key_response(ch1, sizeof(ch1) - 1);
    std::string r2 = auth_key_response(ch2, sizeof(ch2) - 1);
    assert(r1.size() == kAuthResponseLen);
    assert(r1 == r2);
    for (char c : r1) assert((c >= '0' && c <= '9') || (c >= 'A' && c <= 'F'));
    std::printf("[self-test] auth_key('0123456789ABCDEF') = %s\n", r1.c_str());
  }

  std::printf("[self-test] ALL PASSED (5/5)\n");
  return 0;
}

}  // namespace

int main(int argc, char** argv) {
  if (argc >= 2 && std::strcmp(argv[1], "--self-test") == 0) {
    return run_self_test();
  }
  if (argc < 3) {
    std::fprintf(stderr, "Usage:\n  %s --self-test\n  %s <host> <port> [nick] [version] [password] [--seconds N]\n",
                 argv[0], argv[0]);
    return 1;
  }

  std::string host = argv[1];
  uint16_t port = static_cast<uint16_t>(std::atoi(argv[2]));
  std::string nick = (argc >= 4) ? argv[3] : "Saif_Native";
  std::string version = (argc >= 5) ? argv[4] : "0.3.7-R5";
  std::string password = (argc >= 6 && argv[5][0] != '-') ? argv[5] : "";
  int max_seconds = 0;
  for (int i = 1; i + 1 < argc; ++i) {
    if (std::strcmp(argv[i], "--seconds") == 0) max_seconds = std::atoi(argv[i + 1]);
  }

  signal(SIGINT, on_sig);
  signal(SIGTERM, on_sig);

  samp_net::SampClient client;
  client.on_init_game = [](const samp_net::InitGameInfo& g) {
    std::printf("[INIT] my_id=%u hostname=\"%s\" time=%u weather=%u cj_walk=%d lag_comp=%d spawns=%d\n",
                g.my_player_id, g.hostname.c_str(), g.world_time, g.weather, g.use_cj_walk, g.lag_comp,
                g.spawns_available);
    std::fflush(stdout);
  };
  client.on_client_message = [](uint32_t argb, const std::string& text) {
    std::printf("[CHAT %08X] %s\n", argb, text.c_str());
    std::fflush(stdout);
  };
  client.on_server_join = [](const samp_net::PlayerJoinInfo& p) {
    std::printf("[JOIN] id=%u nick=%s npc=%u color=%08X\n", p.id, p.nick.c_str(), p.is_npc, p.color);
    std::fflush(stdout);
  };
  client.on_server_quit = [](uint16_t id, uint8_t reason) {
    std::printf("[QUIT] id=%u reason=%u\n", id, reason);
    std::fflush(stdout);
  };
  client.on_world_player_add = [](const samp_net::WorldPlayerAdd& p) {
    std::printf("[SPAWN+] id=%u skin=%u pos=(%.1f, %.1f, %.1f)\n", p.id, p.skin, p.x, p.y, p.z);
    std::fflush(stdout);
  };
  client.on_dialog = [](uint16_t id, uint8_t style, const std::string& title, const std::string& b1,
                        const std::string& b2) {
    std::printf("[DIALOG] id=%u style=%u title=\"%s\" [%s | %s]\n", id, style, title.c_str(), b1.c_str(), b2.c_str());
    std::fflush(stdout);
  };
  client.on_set_pos = [](float x, float y, float z) {
    std::printf("[SETPOS] (%.2f, %.2f, %.2f)\n", x, y, z);
    std::fflush(stdout);
  };
  client.on_disconnected = [](uint8_t reason, const std::string& msg) {
    std::printf("[DISC] reason=%u msg=\"%s\"\n", reason, msg.c_str());
    std::fflush(stdout);
    g_stop.store(true);
  };

  std::printf("[samp-probe] connecting to %s:%u as \"%s\" (ver=%s)...\n", host.c_str(), port, nick.c_str(),
              version.c_str());
  std::fflush(stdout);
  if (!client.connect(host, port, nick, version, password)) {
    std::fprintf(stderr, "connect failed\n");
    return 1;
  }

  uint64_t start = clock_gettime_nsec_np(CLOCK_MONOTONIC_RAW) / 1000000ull;
  bool interactive = isatty(STDIN_FILENO);
  while (!g_stop.load()) {
    client.poll();
    if (interactive) {
      pollfd pfd{STDIN_FILENO, POLLIN, 0};
      if (poll(&pfd, 1, 0) > 0 && (pfd.revents & POLLIN)) {
        std::string line;
        if (std::getline(std::cin, line) && !line.empty()) {
          if (line[0] == '/') client.send_command(line);
          else client.send_chat(line);
        }
      }
    }
    if (max_seconds > 0) {
      uint64_t now = clock_gettime_nsec_np(CLOCK_MONOTONIC_RAW) / 1000000ull;
      if (now - start >= static_cast<uint64_t>(max_seconds) * 1000ull) break;
    }
    usleep(5000);
  }
  client.disconnect(true);
  std::printf("[samp-probe] done (last ping=%u ms, my_id=%u)\n", client.ping_ms(), client.my_id());
  return 0;
}
