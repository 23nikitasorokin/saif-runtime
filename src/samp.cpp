// SA-MP client mode (docs/MULTIPLAYER.md). Off unless GTA_SAMP is set, so singleplayer is unchanged.
//   GTA_SAMP=<host>:<port>   load samp.dll into the guest and connect directly (samp.exe's "-c -h -p -n" command line)
//   GTA_SAMP_NAME=<nick>     player name (default Saif_Player)     GTA_SAMP_PASS=<pw>   server password
//   GTA_SAMP_DIR=<dir>       folder with samp.dll (set by the launcher); GTA_SAMP_SHARED_DIR=<dir> the shared files (samp.saa, SAMP/, fonts, bass.dll).
//                            Without them the latest client is downloaded into the Saif folder (if not there yet) and used
#include <strings.h>
#include <sys/mman.h>
#include <sys/stat.h>

#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <cstring>

#include "codepage.h"
#include "guest.h"
#include "jit.h"
#include "textrender.h"
#include "win32.h"

bool saif_samp_latest_client(std::string& dir, std::string& shared, std::string& error);   // samp_client.mm

namespace gta {

// Conservative radar-bounds pre-check for SA-MP CGangZonePool::Draw (samp.dll +0xa1440).
// Returns 1 if the zone should be passed to GTA:SA's DrawAreaOnRadar (0x5853d0), 0 to skip safely off-radar.
API("saif", GangZoneVisible, -1) {
  if (rt.g.at<uint8_t>(0xba67a4) != 0) return 1;   // big pause map open: draw all
  uint32_t fp = rt.arg(0);
  if (fp < 0x10000) return 0;
  float minX = rt.g.at<float>(0x8d0920);
  float maxY = rt.g.at<float>(0x8d0924);
  float maxX = rt.g.at<float>(0x8d0928);
  float minY = rt.g.at<float>(0x8d092c);
  if (minX > maxX || minY > maxY) return 1;   // bounds not initialized yet
  const float* fPos = reinterpret_cast<const float*>(rt.g.ptr(fp));
  constexpr float kMargin = 200.0f;
  if (fPos[0] > maxX + kMargin || fPos[2] < minX - kMargin) return 0;
  if (fPos[3] > maxY + kMargin || fPos[1] < minY - kMargin) return 0;
  return 1;
});

std::string& guest_cmdline() { static std::string s = "\"C:\\GTA\\gta_sa.exe\""; return s; }

bool samp_enabled() { return getenv("GTA_SAMP") != nullptr; }
static std::atomic<bool> g_samp_can_open_chat{false};
static std::atomic<bool> g_samp_world_ready{false};
static std::atomic<bool> g_samp_has_pos{false};
static std::atomic<float> g_samp_px{0.f}, g_samp_py{0.f}, g_samp_pz{0.f};
bool samp_can_open_chat() { return g_samp_can_open_chat.load(std::memory_order_relaxed); }
bool samp_world_ready() { return g_samp_world_ready.load(std::memory_order_relaxed); }
bool samp_player_pos(float& x, float& y, float& z) {
  if (!g_samp_has_pos.load(std::memory_order_relaxed)) return false;
  x = g_samp_px.load(std::memory_order_relaxed);
  y = g_samp_py.load(std::memory_order_relaxed);
  z = g_samp_pz.load(std::memory_order_relaxed);
  return true;
}

static bool dir_has_client(const std::string& d) { struct stat st; return stat((d + "/samp.dll").c_str(), &st) == 0; }

// The client registers its own images, object definitions and scene with the game; with the stock exe they have to be listed in gta.dat.
// Serve a copy of data\\gta.dat with the SAMP entries added (the install and the overlay are not touched).
static bool write_samp_gta_dat(Runtime& rt, std::string& err) {
  std::string src = rt.vfs.find_ci(rt.game_dir, "/data/gta.dat");
  if (src.empty()) { err = "data/gta.dat not found in the game folder"; return false; }
  FILE* f = fopen(src.c_str(), "rb");
  if (!f) { err = "cannot read " + src; return false; }
  std::string text; char buf[1 << 14]; size_t k;
  while ((k = fread(buf, 1, sizeof buf, f)) > 0) text.append(buf, k);
  fclose(f);
  std::string out, line;
  bool imgs = false, ides = false;
  auto emit_imgs = [&] {
    imgs = true;
    if (const char* e = getenv("GTA_SAMP_IMGS")) { out += e; return; }   // experiment: e.g. "IMG SAMP\\SAMP.IMG\r\n"
    // only 8 archive slots exist (5 stock + PLAYER.IMG registered later): CUSTOM.IMG (a near-empty placeholder) is left out
    out += "IMG SAMP\\SAMP.IMG\r\nIMG SAMP\\SAMPCOL.IMG\r\n";
  };
  auto emit_ides = [&] { out += "IDE DATA\\SAIF_PEDS.IDE\r\nIDE SAMP\\SAMP.IDE\r\nIDE SAMP\\CUSTOM.IDE\r\n"; ides = true; };
  size_t pos = 0;
  while (pos < text.size()) {
    size_t e = text.find('\n', pos); if (e == std::string::npos) e = text.size() - 1;
    line = text.substr(pos, e - pos + 1); pos = e + 1;
    if (!imgs && line.compare(0, 4, "IMG ") == 0) emit_imgs();   // before the first IMG line
    if (!ides && line.compare(0, 4, "IPL ") == 0) emit_ides();   // object definitions before the first scene
    out += line;
  }
  if (!imgs) emit_imgs();
  if (!ides) emit_ides();
  out += "IPL SAMP\\SAMP.IPL\r\n";
  std::string dir = rt.save_dir + "/samp";
  mkdir(dir.c_str(), 0755);
  std::string dst = dir + "/gta.dat";
  FILE* o = fopen(dst.c_str(), "wb");
  if (!o) { err = "cannot write " + dst; return false; }
  fwrite(out.data(), 1, out.size(), o);
  fclose(o);
  rt.vfs.add_override("/gta/data/gta.dat", dst);
  // Skins SA-MP accepts (1, 2, 265-272) that the stock peds.ide does not define (the models are in gta3.img); without them the client reports
  // "SetPlayerSkin N isn't a valid ped model" and the player stays invisible. The client's own copy of this data is not reachable here.
  static const char* kPeds[][2] = {{"1", "truth"}, {"2", "maccer"}, {"265", "tenpen"}, {"266", "pulaski"}, {"267", "hern"}, {"268", "dwayne"}, {"269", "smoke"}, {"270", "sweet"}, {"271", "ryder"}, {"272", "forelli"}};
  std::string peds = "peds\r\n";
  for (auto& p : kPeds) peds += std::string(p[0]) + ", " + p[1] + ", " + p[1] + ", CIVMALE, STAT_STD_MISSION, man, 1FFF, 0, null, 9,9, PED_TYPE_SPC,0 ,0\r\n";
  peds += "end\r\n";
  std::string pdst = dir + "/saif_peds.ide";
  FILE* pf = fopen(pdst.c_str(), "wb");
  if (!pf) { err = "cannot write " + pdst; return false; }
  fwrite(peds.data(), 1, peds.size(), pf);
  fclose(pf);
  rt.vfs.add_override("/gta/data/saif_peds.ide", pdst);
  // Skins 290-299 are the stock "special character" slots (special01..special10); the script loads them by name, which the client never does,
  // so they got no streaming entry (cd position 0, size 0) and the first request read 24 MB over the streaming buffer. Name them after their
  // models in gta3.img so LoadCdDirectory links the files to the slots.
  if (std::string psrc = rt.vfs.find_ci(rt.game_dir, "/data/peds.ide"); !psrc.empty()) {
    static const char* kSpecial[] = {"rose", "paul", "cesar", "ogloc", "wuzimu", "torino", "jizzy", "maddogg", "cat", "claude"};
    std::string ptext; if (FILE* pi = fopen(psrc.c_str(), "rb")) { while ((k = fread(buf, 1, sizeof buf, pi)) > 0) ptext.append(buf, k); fclose(pi); }
    for (int i = 0; i < 10 && !ptext.empty(); i++) {
      char from[48]; snprintf(from, sizeof from, "%d, special%02d, generic,", 290 + i, i + 1);
      size_t at = ptext.find(from);
      if (at != std::string::npos) ptext.replace(at, strlen(from), std::to_string(290 + i) + ", " + kSpecial[i] + ", " + kSpecial[i] + ",");
    }
    std::string sdst = dir + "/saif_stock_peds.ide";
    if (FILE* sf = fopen(sdst.c_str(), "wb"); sf && !ptext.empty()) { fwrite(ptext.data(), 1, ptext.size(), sf); fclose(sf); rt.vfs.add_override("/gta/data/peds.ide", sdst); }
  }
  return true;
}

bool mods_active();   // mods.cpp: an allowlisted ASI was loaded
bool samp_setup(Runtime& rt, std::string& err) {
  std::string spec = getenv("GTA_SAMP");
  std::string host = "127.0.0.1", port = "7777";
  size_t c = spec.find(':');
  if (spec.size() > 1) { host = spec.substr(0, c); if (c != std::string::npos) port = spec.substr(c + 1); }
  const char* name = getenv("GTA_SAMP_NAME");
  std::string cl = "\"C:\\GTA\\gta_sa.exe\" -c -n " + std::string(name ? name : "Saif_Player") + " -h " + host + " -p " + port;
  if (const char* pw = getenv("GTA_SAMP_PASS")) cl += " -z " + utf8_to_ansi(pw);
  guest_cmdline() = cl;

  // The launcher passes the chosen version's folder (GTA_SAMP_DIR, holds samp.dll) and the shared files (GTA_SAMP_SHARED_DIR), both under
  // ~/Library/Application Support/saif/samp. Without them (development) the latest client is used, downloaded when missing.
  std::string dir = getenv("GTA_SAMP_DIR") ? getenv("GTA_SAMP_DIR") : "", shared = getenv("GTA_SAMP_SHARED_DIR") ? getenv("GTA_SAMP_SHARED_DIR") : "";
  if (dir.empty() && !saif_samp_latest_client(dir, shared, err)) return false;
  if (!dir_has_client(dir)) { err = "SA-MP client files not found in " + dir + ". Select and download a client in the multiplayer settings."; return false; }
  if (!write_samp_gta_dat(rt, err)) return false;
  rt.vfs.extra_roots_ = {dir};   // samp.saa, SAMP/*.img, fonts and PNGs are read from the game directory by the client
  if (!shared.empty()) rt.vfs.extra_roots_.push_back(shared);
  // Pre-register SA-MP icon fonts (kill-list weapons & aux icons) so CoreText finds them immediately.
  for (const char* fn : {"gtaweap3.ttf", "sampaux3.ttf"}) {
    std::string hp = rt.vfs.resolve_read(std::string("C:\\GTA\\") + fn);
    if (!hp.empty() && text_register_font(hp)) {
      fprintf(stderr, "[samp] registered font %s (%s)\n", fn, hp.c_str());
    }
  }
  fprintf(stderr, "[samp] client dir %s, shared %s; command line: %s\n", dir.c_str(), shared.empty() ? "-" : shared.c_str(), cl.c_str());
  return guest_dll_load(rt, dir + "/samp.dll", err);
}

// gGameState (0xc8d4c0) and the camera's screen-fade alpha (TheCamera + 0xbfc = 0xb6fc24) in gta_sa.exe 1.0 US.
static constexpr uint32_t kGameState = 0xc8d4c0, kFadeAlpha = 0xb6fc24, kInitImageList = 0x4083c0, kUserPause = 0xb7cb49, kDrawFadeValue = 0xc3efab;   // kDrawFadeValue: CDraw::FadeValue (alpha of the fade rectangle CDraw::DrawFade draws, 0x53e600)

// The client turns the stock CStreaming::InitImageList (GTA3.IMG / GTA_INT.IMG registration) into a `ret` and expects its own copy of gta.dat to
// register everything; we serve the stock list plus SAMP\* instead (write_samp_gta_dat), so put the original first byte back once the client's
// start-up patching is done (it runs before the game window exists).
void samp_after_window_created(Runtime& rt) {
  if (!samp_enabled()) return;
  uint8_t& b = rt.g.at<uint8_t>(kInitImageList);
  if (b == 0xc3) { b = 0xb8; rt.jit->invalidate(); }
  // Raise CPools::ms_pEventPool (0xb744ac) from vanilla 200 to 4000 before CPools::Initialise runs.
  // Crowded SA-MP servers (60+ animated actors + chained vehicle explosions) exhaust 200 event slots and crash.
  uint8_t* ep = rt.g.ptr(0x551176);
  static const uint8_t kEvPoolOrig[5] = {0x68, 0xc8, 0x00, 0x00, 0x00};
  if (!memcmp(ep, kEvPoolOrig, 5)) {
    uint32_t new_cap = 4000;
    memcpy(ep + 1, &new_cap, 4);
    rt.jit->invalidate();
    fprintf(stderr, "[samp] raised CEventPool capacity 200 -> 4000 (0x551176)\n");
  }
}

// Entering GS_PLAYING_GAME the stock new-game path leaves the screen fully faded out (alpha 255) for the script to fade in. The client draws and
// processes the network from the 2D render step, which the game skips while the screen is black, so nothing would ever start: clear the fade once.
void samp_tick(Runtime& rt) {
  static const bool on = samp_enabled();
  if (static const bool tl = getenv("GTA_TXD_LOG") != nullptr; tl) {   // dev: CTxdStore pool header + flag bytes (SP vs client)
    static uint64_t next = 0; uint64_t now = rt.now_ms();
    if (now >= next) { next = now + 3000; uint32_t p = rt.g.at<uint32_t>(0xc8800c);
      if (p > 0x400000 && p < 0x70000000) { fprintf(stderr, "[txd] state=%u pool=%x objs=%x flags=%x size=%u first=%d:", rt.g.at<uint32_t>(kGameState), p, rt.g.at<uint32_t>(p), rt.g.at<uint32_t>(p + 4), rt.g.at<uint32_t>(p + 8), rt.g.at<int32_t>(p + 12)); uint32_t f = rt.g.at<uint32_t>(p + 4); if (f > 0x400000 && f < 0x70000000) for (int i = 0; i < 16; i++) fprintf(stderr, " %02x", rt.g.at<uint8_t>(f + i)); uint32_t o = rt.g.at<uint32_t>(p), nn = 0, used = 0, sz = rt.g.at<uint32_t>(p + 8); for (uint32_t i = 0; i < sz; i++) { if (rt.g.at<uint32_t>(o + 12 * i)) nn++; if (!(rt.g.at<uint8_t>(f + i) & 0x80)) used++; } { uint32_t mi = rt.g.at<uint32_t>(0xa9b0c8); fprintf(stderr, " | mi0=%x:", mi); if (mi > 0x400000 && mi < 0x70000000) for (int k = 0; k < 28; k++) fprintf(stderr, " %x", rt.g.at<uint32_t>(mi + 4 * k)); fprintf(stderr, " | imgs:"); for (int k = 0; k < 10; k++) { char nm[20] = {}; for (int q = 0; q < 19; q++) { char ch = char(rt.g.at<uint8_t>(0x8e48d8 + 0x30 * k + q)); nm[q] = (ch >= 32 && ch < 127) ? ch : 0; } fprintf(stderr, " [%d]%s", k, nm); } fprintf(stderr, " | c88004:"); for (int k = 0; k < 6; k++) fprintf(stderr, " %04x", rt.g.at<uint16_t>(0xc88004 + 2 * k)); fprintf(stderr, " bc12d0=%u bc12f8=%x", rt.g.at<uint32_t>(0xbc12d0), rt.g.at<uint32_t>(0xbc12f8)); fprintf(stderr, " | dir@bc12c0:"); for (int k = 0; k < 6; k++) fprintf(stderr, " %08x", rt.g.at<uint32_t>(0xbc12c0 + 4 * k)); uint32_t e = rt.g.at<uint32_t>(0xbc12c0); if (e > 0x400000 && e < 0x70000000) { fprintf(stderr, " e0:"); for (int k = 0; k < 8; k++) fprintf(stderr, " %08x", rt.g.at<uint32_t>(e + 4 * k)); } } for (uint32_t id : {0u, 20066u}) { fprintf(stderr, " | si[%u]:", id); for (int k = 0; k < 5; k++) fprintf(stderr, " %08x", rt.g.at<uint32_t>(0x8e4cc0 + 20 * id + 4 * k)); } fprintf(stderr, " | used=%u nonnull=%u slot66=%08x %08x %08x\n", used, nn, rt.g.at<uint32_t>(o + 66 * 12), rt.g.at<uint32_t>(o + 66 * 12 + 4), rt.g.at<uint32_t>(o + 66 * 12 + 8)); } }
  }
  if (static const char* ex = getenv("GTA_EXIT_AT_MS"); ex) { static const uint64_t t0 = rt.now_ms(); if (rt.now_ms() - t0 >= strtoull(ex, nullptr, 10)) { fprintf(stderr, "=== clean exit ===\n"); fflush(stderr); usleep(150000); _exit(0); } }   // dev: clean exit so the log pipe is fully drained
  if (!on && !getenv("GTA_SAMP_LOG_SP")) return;
  // The client's worker thread patches InitImageList asynchronously, possibly after the window exists: keep undoing it until the game has
  // called it (otherwise player.img is never registered and CJ's clothes textures are null).
  static const bool exp_noscripts = getenv("GTA_SAMP_SCRIPTS") == nullptr, exp_unpause = getenv("GTA_SAMP_UNPAUSE") != nullptr;   // experiments
  static bool scripts_off = false;
  if (exp_noscripts && !scripts_off) {
    uint8_t* c = rt.g.ptr(0x53bfc7);
    if (c[0] == 0xe8 && uint32_t(0x53bfc7 + 5 + *reinterpret_cast<int32_t*>(c + 1)) < 0x1000000) { memset(c, 0x90, 5); rt.jit->invalidate(); }   // (the CJ-rebuild stub below may already own this site)
    scripts_off = true;
  }
  // CLEO scripts are processed by CTheScripts::Process (see the stub below); park the singleplayer storyline thread so only they run.
  if (on && mods_active()) {
    uint32_t t = rt.g.at<uint32_t>(0xa8b42c);
    for (int i = 0; i < 64 && t > 0x400000 && t < 0x70000000; i++, t = rt.g.at<uint32_t>(t)) if (rt.g.at<uint32_t>(t + 8) == 0x6e69616d) rt.g.at<uint32_t>(t + 0xcc) = 0x7fffffff;
  }
  // The SP "+respect" / "+fat" / "+stamina" stat popups are not part of SA-MP (the server owns stats): CStats::DisplayScriptStatUpdateMessage
  // (0x55b980) only shows one while this flag is set.
  if (on) rt.g.at<uint8_t>(0x8cde56) = 0;
  // Wanted levels the server sets (3+ stars) make CHeli::UpdateHelis (0x6c79a0) spawn the SP police/news choppers; their gunner spawn goes through
  // CPopulation::AddPed (0x612710), which the client stubs to return NULL, and the heli code then dereferences it (crash at 0x6c6c96). This byte
  // (0x8d338c) zeroes the heli quota in UpdateHelis, so no heli is created.
  if (on) rt.g.at<uint8_t>(0x8d338c) = 0;
  // Other SP world simulations the server owns in SA-MP, switched off by removing their no-argument calls from CGame::Process (the client keeps
  // running the rest of the SP frame): police roadblocks with SWAT cars and cops (CRoadBlocks::GenerateRoadBlocks, wanted-level driven) and
  // gang wars (CGangWars::Update), and the parked-car generators (CTheCarGenerators::Process; police station ones add cops via AddPed, which returns NULL here and crashes at 0x6d1b15). A site is only patched while it still is the original call to the expected function (the client may rewrite
  // sites; re-checked every tick).
  if (on) {
    static const struct { uint32_t site, target; const char* what; } kSpSims[] = {{0x53c1c6, 0x4629e0, "road blocks"}, {0x53c122, 0x446610, "gang wars"}, {0x53c000, 0x49aa00, "car generators"}, {0x53c030, 0x616650, "ambient population (branch 1)"}};
    // Both CPopulation::Update call sites (0x53c030 and 0x53c054) must avoid running SP ped generation (AddPed returns NULL here and crashes at 0x46ff3e).
    for (auto& s : kSpSims) {
      uint8_t* c = rt.g.ptr(s.site);
      if (c[0] != 0xe8 || uint32_t(s.site + 5 + *reinterpret_cast<int32_t*>(c + 1)) != s.target) continue;
      memset(c, 0x90, 5); rt.jit->invalidate(); fprintf(stderr, "[samp] SP %s disabled\n", s.what);
    }
    // Restore CDummyObject <-> CObject conversion (CPopulation::ManageAllPopulation @ 0x616190) at 0x53c054 while skipping the CPedPool loop
    // at 0x6162a9 (`jmp 0x6162ea`), so breakable/dynamic map objects (fences, lamp posts, vending machines) keep their collision in SA-MP.
    {
      static bool objcol_done = false;
      uint8_t* ped_loop = rt.g.ptr(0x6162a9);
      uint8_t* pop_site = rt.g.ptr(0x53c054);
      static const uint8_t kPedLoopOrig[4] = {0x8b, 0x5c, 0x24, 0x1c};   // mov ebx, [esp+0x1c]
      static const uint8_t kPedLoopSkip[4] = {0xeb, 0x3f, 0x90, 0x90};   // jmp 0x6162ea; nop; nop
      static const uint8_t kPopOrig[5]     = {0xe8, 0xf7, 0xa5, 0x0d, 0x00};   // call 0x616650
      static const uint8_t kPopManage[5]   = {0xe8, 0x37, 0xa1, 0x0d, 0x00};   // call 0x616190
      if (!objcol_done && !memcmp(ped_loop, kPedLoopOrig, 4) && !memcmp(pop_site, kPopOrig, 5)) {
        memcpy(ped_loop, kPedLoopSkip, 4);
        memcpy(pop_site, kPopManage, 5);
        rt.jit->invalidate();
        objcol_done = true;
        fprintf(stderr, "[samp] restored CDummyObject->CObject collision (0x53c054 -> 0x616190, ped loop skipped)\n");
      }
    }
    // Remove SA-MP 0.3.7-R5's hardcoded ~100 FPS cap (`if (dt < 11) Sleep(10 - dt)`) when the in-game Frame Limiter is OFF,
    // and clear the 2 ms floor SA-MP writes to 0x53e94c. When Frame Limiter is ON in Display Settings, /fpslimit still works.
    static const bool lock_fps = getenv("GTA_LOCK_FPS") != nullptr;
    if (!lock_fps) {
      static bool fps_unlock_done = false;
      static bool min_ft_done = false;
      if (!fps_unlock_done) {
        uint8_t* site = rt.g.ptr(0x300a1d86);
        static const uint8_t kCapOrig[19] = {
            0x83, 0xfe, 0x0b, 0x7d, 0x0e,
            0xba, 0x0a, 0x00, 0x00, 0x00,
            0x2b, 0xd6, 0x52,
            0xff, 0x15, 0x54, 0x52, 0x0e, 0x10};
        // Byte-check with relocation tolerance on the Sleep IAT slot (bytes 15..18 may be relocated from 0x100e5254).
        if (!memcmp(site, kCapOrig, 15)) {
          site[3] = 0xeb;   // jge +0x0e -> jmp +0x0e (skip Sleep(10 - dt), keep last_time update intact)
          rt.jit->invalidate();
          fps_unlock_done = true;
          fprintf(stderr, "[samp] unlocked SA-MP R5 100 FPS cap (0x300a1d89: 7d -> eb)\n");
        }
      }
      // SA-MP R5 also patches gta_sa's 0x53e935 timer hook to jump to 0x300a23e0 (`push 1; call Sleep; jmp 0x561a80`),
      // forcing a 1 ms nanosleep on every single frame (~7% CPU dead wait on macOS). NOP the Sleep(1) when Frame Limiter is OFF.
      static bool per_frame_sleep_done = false;
      if (!per_frame_sleep_done) {
        uint8_t* s2 = rt.g.ptr(0x300a23e0);
        if (s2[0] == 0x6a && s2[1] == 0x01 && s2[2] == 0xff && s2[3] == 0x15 &&
            !memcmp(s2 + 8, "\xba\x80\x1a\x56\x00\xff\xe2", 7)) {
          memset(s2, 0x90, 8);
          rt.jit->invalidate();
          per_frame_sleep_done = true;
          fprintf(stderr, "[samp] removed SA-MP R5 per-frame Sleep(1) hook (0x300a23e0)\n");
        }
      }
      if (!min_ft_done) {
        uint8_t* m = rt.g.ptr(0x53e94a);
        if (m[0] == 0x83 && m[1] == 0xf8 && (m[2] == 0x02 || m[2] == 0x0e) && m[3] == 0x72) {
          m[2] = 0;
          rt.jit->invalidate();
          min_ft_done = true;
          fprintf(stderr, "[samp] cleared gta_sa min frame time (0x53e94c -> 0)\n");
        }
      }
    }
    // Collapse SA-MP 0.3.7-R5's 3-call fog helper (0x300c3d41: SetRenderState(28/35/140)) into a single native handler.
    {
      static bool fog_hook_done = false;
      if (!fog_hook_done) {
        uint8_t* site = rt.g.ptr(0x300c3d41);
        static const uint8_t kFogOrig[9] = {0xa1, 0x40, 0xeb, 0x26, 0x30, 0x85, 0xc0, 0x74, 0x33};
        if (!memcmp(site, kFogOrig, sizeof kFogOrig)) {
          uint32_t t = rt.make_thunk("saif", "SetSampFog");
          extern uint32_t ft_SetSampFog(Ctx*, uint8_t*);
          rt.register_fast_thunk(t, ft_SetSampFog, 0);
          site[0] = 0xe9;
          int32_t rel = int32_t(t - (0x300c3d41 + 5));
          memcpy(site + 1, &rel, 4);
          rt.jit->invalidate();
          fog_hook_done = true;
          fprintf(stderr, "[samp] hooked SetSampFog fast path (0x300c3d41)\n");
        }
      }
    }
    // Native CObjectPool::FindFromGtaPtr (0x300129d0) — #1 hottest loop inside samp.dll at City Hall.
    static const bool no_intr = getenv("GTA_NO_INTRINSICS") != nullptr;
    if (!no_intr) {
      static bool objfind_hook_done = false;
      if (!objfind_hook_done) {
        uint8_t* site = rt.g.ptr(0x300129d0);
        static const uint8_t kObjFindOrig[14] = {0x53, 0x56, 0x57, 0x8b, 0x39, 0xba, 0x01, 0x00, 0x00, 0x00, 0x3b, 0xfa, 0x7c, 0x1d};
        if (!memcmp(site, kObjFindOrig, sizeof kObjFindOrig)) {
          uint32_t t = rt.make_thunk("saif", "SampObjFindByGtaPtr");
          extern uint32_t ft_SampObjFindByGtaPtr(Ctx*, uint8_t*);
          rt.register_fast_thunk(t, ft_SampObjFindByGtaPtr, 4);
          site[0] = 0xe9;
          int32_t rel = int32_t(t - (0x300129d0 + 5));
          memcpy(site + 1, &rel, 4);
          rt.jit->invalidate();
          objfind_hook_done = true;
          fprintf(stderr, "[samp] hooked SampObjFindByGtaPtr fast path (0x300129d0)\n");
        }
      }
    }
    // Conservative GangZone radar pre-cull at CGame::DrawGangZone (0x300a1440).
    // Skips off-radar zones before entering GTA:SA's x87 DrawAreaOnRadar (0x5853d0).
    if (!no_intr) {
      static bool gz_hook_done = false;
      if (!gz_hook_done) {
        uint8_t* site = rt.g.ptr(0x300a1440);
        static const uint8_t kGzOrig[16] = {
            0x8b, 0x54, 0x24, 0x04, 0x33, 0xc0, 0xa0, 0xa4,
            0x67, 0xba, 0x00, 0x8d, 0x4c, 0x24, 0x08, 0x50};
        if (!memcmp(site, kGzOrig, sizeof kGzOrig)) {
          uint32_t fn = rt.make_thunk("saif", "GangZoneVisible");
          uint32_t stub = rt.g.virtual_alloc(0, 0x1000);
          uint8_t* p = rt.g.ptr(stub);
          size_t n = 0;
          auto emit = [&](std::initializer_list<uint8_t> b) { for (uint8_t v : b) p[n++] = v; };
          auto imm32 = [&](uint32_t v) { memcpy(p + n, &v, 4); n += 4; };
          auto rel32 = [&](uint32_t tgt) { int32_t d = int32_t(tgt - (stub + uint32_t(n) + 4)); memcpy(p + n, &d, 4); n += 4; };
          // call GangZoneVisible(fPos); if (!eax) ret 8;
          emit({0xff, 0x74, 0x24, 0x04});           // push [esp+4] (fPos)
          emit({0xe8}); rel32(fn);                  // call GangZoneVisible
          emit({0x83, 0xc4, 0x04});                 // add esp, 4
          emit({0x85, 0xc0});                       // test eax, eax
          emit({0x75, 0x03});                       // jne .draw
          emit({0xc2, 0x08, 0x00});                 // ret 8
          // .draw: replay original 0x300a1440..0x300a145c
          emit({0x8b, 0x54, 0x24, 0x04});           // mov edx, [esp+4]
          emit({0x33, 0xc0});                       // xor eax, eax
          emit({0xa0}); imm32(0x00ba67a4);          // mov al, [0xba67a4]
          emit({0x8d, 0x4c, 0x24, 0x08});           // lea ecx, [esp+8]
          emit({0x50, 0x51, 0x52});                 // push eax; push ecx; push edx
          emit({0xb8}); imm32(0x005853d0);          // mov eax, 0x5853d0
          emit({0xff, 0xd0});                       // call eax
          emit({0x83, 0xc4, 0x0c});                 // add esp, 12
          emit({0xc2, 0x08, 0x00});                 // ret 8
          site[0] = 0xe9;
          int32_t rel = int32_t(stub - (0x300a1440 + 5));
          memcpy(site + 1, &rel, 4);
          rt.jit->invalidate();
          gz_hook_done = true;
          fprintf(stderr, "[samp] hooked GangZoneCull pre-check (0x300a1440 -> stub 0x%x)\n", stub);
        }
      }
    }
    // Disable leftover Rockstar debug QPC timers (CDebugTimer::Start @ 0x53d050, Stop @ 0x53d070 -> ret 4).
    {
      uint8_t* t0 = rt.g.ptr(0x53d050);
      uint8_t* t1 = rt.g.ptr(0x53d070);
      static const uint8_t kT0Orig[3] = {0x56, 0x8b, 0xf1};   // push esi; mov esi, ecx
      static const uint8_t kT1Orig[3] = {0x56, 0x57, 0x8b};   // push esi; push edi; mov ...
      static const uint8_t kRet4[3]   = {0xc2, 0x04, 0x00};   // ret 4
      bool patched = false;
      if (!memcmp(t0, kT0Orig, 3)) { memcpy(t0, kRet4, 3); patched = true; }
      if (!memcmp(t1, kT1Orig, 3)) { memcpy(t1, kRet4, 3); patched = true; }
      if (patched) {
        rt.jit->invalidate();
        fprintf(stderr, "[samp] disabled leftover CDebugTimer QPC calls (0x53d050/0x53d070)\n");
      }
    }
    // Disable residual SP ped speech (CPed::Say @ 0x5effe0, stdcall 6 args -> xor eax, eax; ret 0x18).
    {
      uint8_t* say = rt.g.ptr(0x5effe0);
      static const uint8_t kSayOrig[5] = {0x8b, 0x44, 0x24, 0x04, 0x66};
      static const uint8_t kSayStub[5] = {0x33, 0xc0, 0xc2, 0x18, 0x00};
      if (!memcmp(say, kSayOrig, 5)) {
        memcpy(say, kSayStub, 5);
        rt.jit->invalidate();
        fprintf(stderr, "[samp] SP ped speech disabled (CPed::Say @ 0x5effe0)\n");
      }
    }
    // Disable SP ped combat/punch speech (CAEPedSpeechAudioEntity::AddSayEvent @ 0x4e6550, thiscall, ret 0x1c).
    {
      uint8_t* add_say = rt.g.ptr(0x4e6550);
      static const uint8_t kAddSayOrig[5] = {0xa1, 0x10, 0x1c, 0xb6, 0x00};
      static const uint8_t kAddSayStub[5] = {0x33, 0xc0, 0xc2, 0x1c, 0x00};
      if (!memcmp(add_say, kAddSayOrig, 5)) {
        memcpy(add_say, kAddSayStub, 5);
        rt.jit->invalidate();
        fprintf(stderr, "[samp] SP ped AddSayEvent disabled (0x4e6550)\n");
      }
    }
    // Disable SP crime registration (CWanted::RegisterCrime @ 0x562120, thiscall, ret 0x0c) so punching players or
    // shooting never triggers singleplayer police scanner chatter. Server-driven PlayCrimeReport (0x4e7427) stays intact.
    {
      uint8_t* reg_crime = rt.g.ptr(0x562120);
      static const uint8_t kRegOrig[6] = {0x51, 0xa0, 0x71, 0x91, 0x96, 0x00};
      static const uint8_t kRegStub[3] = {0xc2, 0x0c, 0x00};
      if (!memcmp(reg_crime, kRegOrig, 6)) {
        memcpy(reg_crime, kRegStub, 3);
        rt.jit->invalidate();
        fprintf(stderr, "[samp] SP police crime scanner trigger disabled (0x562120)\n");
      }
    }
    // Guard CEvent::Clone NULL dereference (0x4b5d72 -> 0x4b5d96): when CEventPool is exhausted, return NULL
    // instead of falling through to `mov [eax+0x2c], ecx` at 0x4b5d83 (SIGBUS at 0x700000002c).
    {
      uint8_t* ev_jz = rt.g.ptr(0x4b5d72);
      static const uint8_t kEvJzOrig[4] = {0x74, 0x0a, 0x56, 0x8b};
      if (!memcmp(ev_jz, kEvJzOrig, 4)) {
        ev_jz[1] = 0x22;
        rt.jit->invalidate();
        fprintf(stderr, "[samp] guarded CEvent::Clone NULL deref (0x4b5d72: jz 0x4b5d96)\n");
      }
    }
    // Guard CEvent::Clone tail copy helper (0x420ed8) and CEventGroup::Add (0x4ab55e) against NULL Clone() return.
    {
      static bool ev_copy_done = false;
      uint8_t* s1 = rt.g.ptr(0x420ed8);
      static const uint8_t kS1Orig[8] = {0x66, 0x8b, 0x4e, 0x0e, 0x66, 0x89, 0x48, 0x0e};
      uint8_t* s2 = rt.g.ptr(0x4ab55e);
      static const uint8_t kS2Orig[6] = {0x8b, 0xf0, 0x8a, 0x44, 0x24, 0x18};
      if (!ev_copy_done && !memcmp(s1, kS1Orig, 8) && !memcmp(s2, kS2Orig, 6)) {
        uint32_t stub = rt.g.virtual_alloc(0, 0x1000);
        uint8_t* p = rt.g.ptr(stub);
        size_t n = 0;
        auto emit = [&](std::initializer_list<uint8_t> b) { for (uint8_t v : b) p[n++] = v; };
        auto rel32 = [&](uint32_t target) {
          int32_t d = int32_t(target - (stub + uint32_t(n) + 4));
          memcpy(p + n, &d, 4); n += 4;
        };
        // Stub 1 (0x420ed8): if (!eax) jmp 0x420eee (pop esi; ret)
        uint32_t st1 = stub + uint32_t(n);
        emit({0x85, 0xc0});                           // test eax, eax
        emit({0x0f, 0x84}); rel32(0x420eee);          // jz 0x420eee
        emit({0x66, 0x8b, 0x4e, 0x0e, 0x66, 0x89, 0x48, 0x0e});
        emit({0xe9}); rel32(0x420ee0);
        // Stub 2 (0x4ab55e): if (!eax) jmp 0x4ab589 (return NULL epilogue)
        uint32_t st2 = stub + uint32_t(n);
        emit({0x85, 0xc0});                           // test eax, eax
        emit({0x0f, 0x84}); rel32(0x4ab589);          // jz 0x4ab589
        emit({0x8b, 0xf0, 0x8a, 0x44, 0x24, 0x18});
        emit({0xe9}); rel32(0x4ab564);
        // Patch 0x420ed8
        s1[0] = 0xe9; int32_t r1 = int32_t(st1 - (0x420ed8 + 5)); memcpy(s1 + 1, &r1, 4);
        s1[5] = 0x90; s1[6] = 0x90; s1[7] = 0x90;
        // Patch 0x4ab55e
        s2[0] = 0xe9; int32_t r2 = int32_t(st2 - (0x4ab55e + 5)); memcpy(s2 + 1, &r2, 4);
        s2[5] = 0x90;
        rt.jit->invalidate();
        ev_copy_done = true;
        fprintf(stderr, "[samp] guarded CEvent::Clone copy (0x420ed8) and CEventGroup::Add (0x4ab55e)\n");
      }
    }
    // remote/dummy peds in SA-MP can reach 0x4e7529 with m_pIntelligence == 0, which crashed at 0x6819d2 (NULL + 0x4).
    {
      static bool intel_guard_done = false;
      uint8_t* site = rt.g.ptr(0x4e7529);
      static const uint8_t kOrig[6] = {0x8b, 0x8e, 0x7c, 0x04, 0x00, 0x00};   // mov ecx, [esi+0x47c]
      if (!intel_guard_done && !memcmp(site, kOrig, 6)) {
        uint32_t stub = rt.g.virtual_alloc(0, 0x1000);
        uint8_t* p = rt.g.ptr(stub);
        size_t n = 0;
        auto emit = [&](std::initializer_list<uint8_t> b) { for (uint8_t v : b) p[n++] = v; };
        auto rel32 = [&](uint32_t target) {
          int32_t d = int32_t(target - (stub + uint32_t(n) + 4));
          memcpy(p + n, &d, 4); n += 4;
        };
        emit({0x8b, 0x8e, 0x7c, 0x04, 0x00, 0x00});   // mov ecx, [esi+0x47c]
        emit({0x85, 0xc9});                           // test ecx, ecx
        emit({0x0f, 0x84}); rel32(0x4e756d);          // jz 0x4e756d (skip 0x601070 & 0x601110)
        emit({0xe9}); rel32(0x4e752f);                // jmp 0x4e752f (resume normal call)
        site[0] = 0xe9;
        int32_t rel = int32_t(stub - (0x4e7529 + 5));
        memcpy(site + 1, &rel, 4);
        site[5] = 0x90;
        rt.jit->invalidate();
        intel_guard_done = true;
        fprintf(stderr, "[samp] guarded NULL m_pIntelligence at 0x4e7529 (stub 0x%x)\n", stub);
      }
    }
  }
  // The frontend-less start leaves CTimer::m_UserPause set, freezing the world; only the ESC menu (0xba67a4) may pause the game.
  (void)exp_unpause;
  // Unpausing while the client is still joining stalls the join (no further server data is handled), so by default wait until CNetGame's game
  // state (+0x3cc, samp.dll 0.3.7-R5) reaches CONNECTED (0x500: server name received, class selection); GTA_SAMP_UNPAUSE_AFTER_MS forces a fixed delay.
  static const char* unpause_env = getenv("GTA_SAMP_UNPAUSE_AFTER_MS");
  static const uint64_t unpause_after = unpause_env ? strtoull(unpause_env, nullptr, 10) : 1500;
  static uint64_t st9 = 0, connected_at = 0; if (rt.g.at<uint32_t>(kGameState) == 9 && !st9) st9 = rt.now_ms();
  if (on && st9 && !connected_at) { uint32_t ng = rt.g.at<uint32_t>(0x3026eb94); if (ng > 0x400000 && ng < 0x70000000 && rt.g.at<uint32_t>(ng + 0x3cc) == 0x500) connected_at = rt.now_ms(); }
  uint64_t unpause_ref = unpause_env ? st9 : connected_at;
  // The client only opens its socket (and finishes joining) while the game is user-paused. The frontend-less start sets the pause only when the
  // window is inactive at start-up, so hold it ourselves until the unpause below.
  if (on && !unpause_ref && rt.g.at<uint32_t>(kGameState) >= 8 && !rt.g.at<uint8_t>(0xba67a4)) rt.g.at<uint8_t>(kUserPause) = 1;
  if (on && unpause_ref && rt.now_ms() - unpause_ref >= unpause_after && rt.g.at<uint8_t>(kUserPause) && !rt.g.at<uint8_t>(0xba67a4)) rt.g.at<uint8_t>(kUserPause) = 0;
  static bool image_list_done = false;
  if (!image_list_done) {
    uint8_t& b = rt.g.at<uint8_t>(kInitImageList);
    if (b == 0xc3) { b = 0xb8; rt.jit->invalidate(); fprintf(stderr, "[samp] InitImageList patch undone (state %u)\n", rt.g.at<uint32_t>(kGameState)); }
    if (rt.g.at<uint32_t>(kGameState) >= 7) image_list_done = true;
  }
  static const char* df = getenv("GTA_SAMP_DIFF");
  if (df) {   // dev: once, list the exe code bytes the client changed (against the file on disk)
    static bool done = false;
    if (!done && rt.g.at<uint32_t>(kGameState) == 9 && rt.now_ms() > 30000) {
      done = true;
      if (FILE* f = fopen(df, "wb")) { fwrite(rt.g.ptr(0x401000), 1, 0x456000, f); fclose(f); }
    }
  }
  if (static bool fl = getenv("GTA_SAMP_FADE_LOG") != nullptr; fl) {   // dev: camera fade alpha over time
    static uint32_t maxvis = 0, maxlod = 0; { uint32_t v = rt.g.at<uint32_t>(0xb76844), l = rt.g.at<uint32_t>(0xb76840); if (v > maxvis && v < 100000) maxvis = v; if (l > maxlod && l < 100000) maxlod = l; }   // CRenderer visible/lod counts seen since the last print
    static uint64_t next = 0; uint64_t now = rt.now_ms();
    if (now >= next) { next = now + 2000; fprintf(stderr, "[samp] t=%llu state=%u fade=%g gametime=%u userpause=%u codepause=%u menu=%u\n", (unsigned long long)now, rt.g.at<uint32_t>(kGameState), rt.g.at<float>(kFadeAlpha), rt.g.at<uint32_t>(0xb7cb84), rt.g.at<uint8_t>(0xb7cb49), rt.g.at<uint8_t>(0xb7cb48), rt.g.at<uint8_t>(0xba67a4)); fprintf(stderr, "[samp]   samp init=%x netgame_made=%x netgame=%x dfec=%x\n", rt.g.at<uint32_t>(0x3026ebb0), rt.g.at<uint32_t>(0x3026ebb4), rt.g.at<uint32_t>(0x3026eb94), rt.g.at<uint32_t>(0x3026dfec)); fprintf(stderr, "[samp]   cam fade fields b6fc08..b6fc34:"); for (uint32_t a = 0xb6fc08; a < 0xb6fc38; a += 4) fprintf(stderr, " %08x", rt.g.at<uint32_t>(a)); fprintf(stderr, "\n");
      { uint32_t m = rt.g.at<uint32_t>(0xb6f028 + 0x14); uint32_t bp = rt.g.at<uint32_t>(0xb74498); fprintf(stderr, "[samp]   cammat=%x pos=", m); if (m > 0x400000 && m < 0x70000000) fprintf(stderr, "%g,%g,%g", rt.g.at<float>(m + 0x30), rt.g.at<float>(m + 0x34), rt.g.at<float>(m + 0x38)); fprintf(stderr, " bldpool=%x", bp); if (bp > 0x400000 && bp < 0x70000000) { uint32_t f = rt.g.at<uint32_t>(bp + 4), sz = rt.g.at<uint32_t>(bp + 8), used = 0; for (uint32_t i = 0; i < sz; i++) if (!(rt.g.at<uint8_t>(f + i) & 0x80)) used++; fprintf(stderr, " size=%u used=%u", sz, used); } fprintf(stderr, " player=%x stream: memUsed=%u memAvail=%u numReq=%u\n", rt.g.at<uint32_t>(0xb7cd98), rt.g.at<uint32_t>(0x8e4cb4), rt.g.at<uint32_t>(0x8a5a80), rt.g.at<uint32_t>(0x8e4cb8)); { uint32_t ped = rt.g.at<uint32_t>(0xb7cd98), pm = ped > 0x400000 ? rt.g.at<uint32_t>(ped + 0x14) : 0; if (pm > 0x400000 && pm < 0x70000000) fprintf(stderr, "[samp]   ped pos=%g,%g,%g placement=%g,%g,%g\n", rt.g.at<float>(pm + 0x30), rt.g.at<float>(pm + 0x34), rt.g.at<float>(pm + 0x38), rt.g.at<float>(ped + 4), rt.g.at<float>(ped + 8), rt.g.at<float>(ped + 12)); } { uint32_t rc = rt.g.at<uint32_t>(0xc1703c), fr = rc > 0x400000 ? rt.g.at<uint32_t>(rc + 4) : 0; if (fr > 0x400000 && fr < 0x70000000) fprintf(stderr, "[samp]   rwcam frame pos=%g,%g,%g at=%g,%g,%g\n", rt.g.at<float>(fr + 0x80), rt.g.at<float>(fr + 0x84), rt.g.at<float>(fr + 0x88), rt.g.at<float>(fr + 0x70), rt.g.at<float>(fr + 0x74), rt.g.at<float>(fr + 0x78)); } fprintf(stderr, "[samp]   currArea=%u ", rt.g.at<uint32_t>(0xb72914)); fprintf(stderr, "[samp]   flags 9654b0=%u b76850=%u b745c1=%u c8132c=%g ", rt.g.at<uint8_t>(0x9654b0), rt.g.at<uint8_t>(0xb76850), rt.g.at<uint8_t>(0xb745c1), rt.g.at<float>(0xc8132c)); fprintf(stderr, "[samp]   visible=%u lodsvis=%u maxvis=%u maxlod=%u\n", rt.g.at<uint32_t>(0xb76844), rt.g.at<uint32_t>(0xb76840), maxvis, maxlod); maxvis = maxlod = 0; }
      { uint32_t m = rt.g.at<uint32_t>(0xb6f028 + 0x14), sec = rt.g.at<uint32_t>(0x563845);   // dev: CWorld::ms_aSectors (120x120, {buildings, dummies}; the operand at 0x563845 because the SA-MP client moves the array) entity counts around the camera
        if (m > 0x400000 && m < 0x70000000) { int sx = int((rt.g.at<float>(m + 0x30) + 3000.f) / 50.f), sy = int((rt.g.at<float>(m + 0x34) + 3000.f) / 50.f); uint32_t b = 0, d = 0;
          for (int dy = -2; dy <= 2; dy++) for (int dx = -2; dx <= 2; dx++) { int x = sx + dx, y = sy + dy; if (x < 0 || y < 0 || x >= 120 || y >= 120) continue; uint32_t e = sec + (y * 120 + x) * 8;
            for (int k = 0; k < 2; k++) { uint32_t n = rt.g.at<uint32_t>(e + 4 * k), c = 0; while (n > 0x400000 && n < 0x70000000 && c < 5000) { c++; n = rt.g.at<uint32_t>(n + 4); } (k ? d : b) += c; } }
          uint32_t tb = 0, td = 0, nz = 0; for (uint32_t i = 0; i < 14400; i++) for (int k = 0; k < 2; k++) { uint32_t n = rt.g.at<uint32_t>(sec + i * 8 + 4 * k), c = 0; while (n > 0x400000 && n < 0x70000000 && c < 5000) { c++; n = rt.g.at<uint32_t>(n + 4); } (k ? td : tb) += c; if (c) nz++; }
          { uint32_t n = rt.g.at<uint32_t>(sec + (sy * 120 + sx) * 8), mi = 0xa9b0c8; for (int i = 0; i < 4 && n > 0x400000 && n < 0x70000000; i++, n = rt.g.at<uint32_t>(n + 4)) { uint32_t e = rt.g.at<uint32_t>(n); if (e < 0x400000 || e > 0x70000000) break; uint16_t idx = rt.g.at<uint16_t>(e + 0x22); uint32_t m = (mi > 0x400000 && idx < 20000) ? rt.g.at<uint32_t>(mi + 4 * idx) : 0, mx = rt.g.at<uint32_t>(e + 0x14);
            fprintf(stderr, "[samp]   ent %x vt=%x model=%u flags=%08x +1c=%08x scan=%04x area=%u mat=%x pos=%g,%g,%g mi=%x rw=%x\n", e, rt.g.at<uint32_t>(e), idx, rt.g.at<uint32_t>(e + 0x1c), rt.g.at<uint32_t>(e + 0x1c), rt.g.at<uint16_t>(e + 0x2c), rt.g.at<uint8_t>(e + 0x2f), mx, mx > 0x400000 ? rt.g.at<float>(mx + 0x30) : rt.g.at<float>(e + 4), mx > 0x400000 ? rt.g.at<float>(mx + 0x34) : rt.g.at<float>(e + 8), mx > 0x400000 ? rt.g.at<float>(mx + 0x38) : rt.g.at<float>(e + 12), m, m > 0x400000 ? rt.g.at<uint32_t>(m + 0x2c) : 0); } }
          fprintf(stderr, "[samp]   sector(%d,%d) 5x5 buildings=%u dummies=%u | sec=%x world total buildings=%u dummies=%u nonempty lists=%u\n", sx, sy, b, d, sec, tb, td, nz); } }
      fprintf(stderr, "[samp]   hook: ebd8=%x ebac=%x eb30=%x eb94=%x ebd0=%x ebd4=%x ebe0=%x eb40=%x\n", rt.g.at<uint32_t>(0x3026ebd8), rt.g.at<uint32_t>(0x3026ebac), rt.g.at<uint32_t>(0x3026eb30), rt.g.at<uint32_t>(0x3026eb94), rt.g.at<uint32_t>(0x3026ebd0), rt.g.at<uint32_t>(0x3026ebd4), rt.g.at<uint32_t>(0x3026ebe0), rt.g.at<uint32_t>(0x3026eb40));
      { uint32_t ng = rt.g.at<uint32_t>(0x3026eb94), a = 0, b = 0; if (ng > 0x400000 && ng < 0x70000000) { a = rt.g.at<uint32_t>(ng + 0x3de); if (a > 0x400000 && a < 0x70000000) b = rt.g.at<uint32_t>(a + 0x1c); } if (ng > 0x400000 && ng < 0x70000000) { fprintf(stderr, "[samp]   ng:"); for (uint32_t o = 0; o < 0x600; o += 4) fprintf(stderr, " %x", rt.g.at<uint32_t>(ng + o)); fprintf(stderr, "\n"); }
      fprintf(stderr, "[samp]   hook2: netgame=%x +3de=%x [+1c]=%x menu=%u\n", ng, a, b, rt.g.at<uint8_t>(0xba67a4)); }
      static const bool fade_dump = getenv("GTA_FADE_DUMP") != nullptr;
    if (fade_dump) { fprintf(stderr, "[samp]   fadedump c3ef90:"); for (uint32_t a = 0xc3ef90; a < 0xc3efc0; a += 4) fprintf(stderr, " %x", rt.g.at<uint32_t>(a)); fprintf(stderr, " | b7c4c0:"); for (uint32_t a = 0xb7c4c0; a < 0xb7c4d0; a += 4) fprintf(stderr, " %x", rt.g.at<uint32_t>(a)); fprintf(stderr, " | b6fc50:"); for (uint32_t a = 0xb6fc50; a < 0xb6fc70; a += 4) fprintf(stderr, " %x", rt.g.at<uint32_t>(a)); fprintf(stderr, "\n"); }
      fprintf(stderr, "[samp]   camfade: alpha=%g fading=%u dir=%u c04=%x c08=%g c00=%x time=%u now=%u\n", rt.g.at<float>(0xb6fc24), rt.g.at<uint8_t>(0xb6f079), rt.g.at<uint16_t>(0xb6fc58), rt.g.at<uint32_t>(0xb6fc2c), rt.g.at<float>(0xb6fc30), rt.g.at<uint32_t>(0xb6fc28), rt.g.at<uint32_t>(0xb6fc68), rt.g.at<uint32_t>(0xb7cb84));
      if (g_jit_hit_n) { fprintf(stderr, "[samp]   hits:"); for (int k = 0; k < g_jit_hit_n; k++) { fprintf(stderr, " %x=%u", g_jit_hit_addr[k], g_jit_hits[k]); g_jit_hits[k] = 0; } fprintf(stderr, "\n"); }
      for (auto& th : rt.threads) fprintf(stderr, "[samp]   thread %u state=%d eip=%08x wake_at=%llu\n", th->id, int(th->state), th->cpu->ctx.eip, (unsigned long long)th->wake_at_ms); }
  }
  if (static const bool ml = getenv("GTA_SAMP_MI_LOG") != nullptr; ml && on) {   // dev: model-info lookup used by the client's skin check (samp.dll 0x100a7a40)
    static uint64_t next = 0; uint64_t now = rt.now_ms();
    if (now >= next && rt.g.at<uint32_t>(kGameState) >= 9) { next = now + 4000;
      uint32_t flag = rt.g.at<uint32_t>(0x301a25ac), arr = rt.g.at<uint32_t>(0x30114b08);
      fprintf(stderr, "[mi] flag=%x arr=%x:", flag, arr);
      for (uint32_t id : {0u, 1u, 2u, 7u, 100u, 300u}) { uint32_t mi = flag ? (arr > 0x400000 ? rt.g.at<uint32_t>(arr + id * 4) : 0) : rt.g.at<uint32_t>(0xa9b0c8 + id * 4); fprintf(stderr, " %u->%x(vt=%x)", id, mi, mi > 0x400000 && mi < 0x70000000 ? rt.g.at<uint32_t>(mi) : 0); }
      fprintf(stderr, "\n"); }
  }
  // SetSkin(0): the client turns the game's CClothes::RebuildPlayer (0x5a82c0) into a `ret` and the SP script that would build CJ (SET_PLAYER_MODEL) is
  // off, so model 0 only has its 2-triangle placeholder clump (or the previous skin's) and the player is invisible. Once the ped has been model 0 for a
  // moment, ask the main thread to rebuild CJ: a stub hooked into CGame::Process (where the script update call used to be) runs RebuildPlayer with its
  // original first byte restored. It must run on the main thread: the rebuild streams models and waits, so a nested host call would deadlock.
  if (on && rt.g.at<uint32_t>(kGameState) >= 9) {
    static uint32_t stub = 0; static uint64_t since = 0, next = 0; static uint32_t seen_clump = 0, rebuilt_clump = 0; static bool asked = false;
    uint64_t now = rt.now_ms();
    if (!stub) {
      stub = rt.g.virtual_alloc(0, 0x1000);
      const bool cleo_scripts = mods_active();
      uint8_t* c = rt.g.ptr(stub); size_t n = 0;
      auto put = [&](std::initializer_list<uint8_t> b) { for (uint8_t v : b) c[n++] = v; };
      auto imm = [&](uint32_t v) { put({uint8_t(v), uint8_t(v >> 8), uint8_t(v >> 16), uint8_t(v >> 24)}); };
      const uint32_t flag = stub + 0x800;
      if (cleo_scripts) { put({0xe8}); imm(0x46a000 - (stub + n + 4)); }   // CTheScripts::Process: runs the CLEO scripts (the SP main script is parked above)
      put({0x60, 0x80, 0x3d}); imm(flag); put({0x00, 0x0f, 0x84});   // pushad; cmp byte [flag],0; je done (near)
      size_t je = n; n += 4;
      put({0xc6, 0x05}); imm(flag); put({0x00});                  // mov byte [flag],0
      // Re-check on the guest thread right before rebuilding CJ: if the server already switched to a non-CJ skin
      // (e.g. skin 230), calling RebuildPlayer here leaves clump==0 and turns the player into a stretched CJ mesh.
      put({0xa1}); imm(0xb7cd98);                                 // mov eax, [CWorld::Players[0].ped]
      put({0x85, 0xc0, 0x0f, 0x84}); size_t je_ped = n; n += 4;   // test eax, eax; jz done
      put({0x66, 0x83, 0x78, 0x22, 0x00, 0x0f, 0x85}); size_t jne_cj = n; n += 4; // cmp word [eax+0x22], 0; jne done
      put({0xa0}); imm(0x5a82c0); put({0xa2}); imm(stub + 0x801);   // mov al,[5a82c0]; mov [saved],al
      put({0xc6, 0x05}); imm(0x5a82c0); put({0x56});               // restore the original first byte (push esi)
      // CJ's default singleplayer outfit (the main script's GIVE_PLAYER_CLOTHES calls before BUILD_PLAYER_MODEL): CPedClothesDesc::SetTextureAndModel(
      // tex, model, part) on the player's desc (*(ped+0x480)+4); without it the rebuild gives CJ his underwear.
      static const struct { const char* tex; const char* model; uint8_t part; } kOutfit[] = {{"VEST", "VEST", 0}, {"JEANSDENIM", "JEANS", 2}, {"SNEAKERBINCBLK", "SNEAKER", 3}, {"PLAYER_FACE", "HEAD", 1}};
      put({0xa1}); imm(0xb7cd98); put({0x8b, 0x90, 0x80, 0x04, 0x00, 0x00, 0x8b, 0x72, 0x04});   // mov eax,[ped]; mov edx,[eax+0x480]; mov esi,[edx+4]
      uint32_t str = stub + 0x900;
      for (auto& o : kOutfit) {
        uint32_t tex = str; strcpy(reinterpret_cast<char*>(rt.g.ptr(str)), o.tex); str += uint32_t(strlen(o.tex)) + 1;
        uint32_t mdl = str; strcpy(reinterpret_cast<char*>(rt.g.ptr(str)), o.model); str += uint32_t(strlen(o.model)) + 1;
        put({0x6a, o.part, 0x68}); imm(mdl); put({0x68}); imm(tex); put({0x8b, 0xce, 0xe8}); imm(0x5a8080 - (stub + n + 4));
      }
      put({0x6a, 0x00, 0xff, 0x35}); imm(0xb7cd98); put({0xe8}); imm(0x5a82c0 - (stub + n + 4));   // push 0; push [CWorld::Players[0].ped]; call RebuildPlayer
      put({0x83, 0xc4, 0x08, 0xa0}); imm(stub + 0x801); put({0xa2}); imm(0x5a82c0);   // add esp,8; mov al,[saved]; mov [5a82c0],al
      { uint32_t d = uint32_t(n - je - 4); memcpy(c + je, &d, 4); }
      { uint32_t d = uint32_t(n - je_ped - 4); memcpy(c + je_ped, &d, 4); }
      { uint32_t d = uint32_t(n - jne_cj - 4); memcpy(c + jne_cj, &d, 4); }
      // One-shot registration of SAIF client command (/reconnect) via CCmdWindow::AddCmdProc (0x30069770).
      const uint32_t rec_flag = stub + 0x802;
      const uint32_t rec_name = stub + 0xa00;
      const uint32_t rec_fn = stub + 0xa20;
      const uint32_t gtc_fn = rt.make_thunk("kernel32", "GetTickCount");
      strcpy(reinterpret_cast<char*>(rt.g.ptr(rec_name)), "reconnect");
      {
        uint8_t* h = rt.g.ptr(rec_fn);
        size_t hn = 0;
        auto hput = [&](std::initializer_list<uint8_t> b) { for (uint8_t v : b) h[hn++] = v; };
        auto himm = [&](uint32_t v) { hput({uint8_t(v), uint8_t(v >> 8), uint8_t(v >> 16), uint8_t(v >> 24)}); };
        // void __cdecl cmd_reconnect(const char* params)
        hput({0x8b, 0x0d}); himm(0x3026eb94);     // mov ecx, [pNetGame]
        hput({0x85, 0xc9});                       // test ecx, ecx
        hput({0x74}); size_t hjz = hn; hput({0}); // jz .done
        // Send a real ID_DISCONNECTION_NOTIFICATION (Disconnect(500, 0) like QuitGame) BEFORE Packet_ConnectionLost,
        // because Packet_ConnectionLost calls Disconnect(0, 0) which never sends it — causing RP servers to hold
        // the nickname slot for 10-15s and reject reconnect with "Unacceptable NickName".
        hput({0x8b, 0x09});                       // mov ecx, [ecx] (m_pRakClient)
        hput({0x85, 0xc9});                       // test ecx, ecx
        hput({0x74, 0x0c});                       // jz .after_disc
        hput({0x8b, 0x01});                       // mov eax, [ecx] (vtable)
        hput({0x6a, 0x00});                       // push 0 (orderingChannel)
        hput({0x68}); himm(500);                  // push 500 (blockDuration ms)
        hput({0xff, 0x50, 0x08});                 // call [eax + 8] (Disconnect)
        // .after_disc:
        hput({0x8b, 0x0d}); himm(0x3026eb94);     // mov ecx, [pNetGame]
        hput({0x6a, 0x00});                       // push 0 (dummy Packet*)
        hput({0xb8}); himm(0x3000acf0);           // mov eax, CNetGame::Packet_ConnectionLost
        hput({0xff, 0xd0});                       // call eax (ret 4)
        // Reset m_dwLastConnectAttempt (@ +0x3d1) to GetTickCount() (NO future offset — unsigned subtraction
        // `now - last <= 0xbb8` would wrap to 0xFFFFxxxx and reconnect immediately!). Forces a full 3s wait.
        hput({0xb8}); himm(gtc_fn);               // mov eax, kernel32!GetTickCount
        hput({0xff, 0xd0});                       // call eax
        hput({0x8b, 0x0d}); himm(0x3026eb94);     // mov ecx, [pNetGame]
        hput({0x85, 0xc9});                       // test ecx, ecx
        hput({0x74, 0x06});                       // jz .done
        hput({0x89, 0x81}); himm(0x3d1);          // mov [ecx + 0x3d1], eax
        h[hjz] = uint8_t(hn - hjz - 1);
        hput({0xc3});                             // .done: ret (__cdecl)
      }
      put({0x80, 0x3d}); imm(rec_flag); put({0x00, 0x0f, 0x84});   // cmp byte [rec_flag],0; je rec_done
      size_t r_je = n; n += 4;
      put({0xc6, 0x05}); imm(rec_flag); put({0x00});               // mov byte [rec_flag],0
      put({0x8b, 0x0d}); imm(0x3026eb84);                          // mov ecx, [pCmdWindow]
      put({0x85, 0xc9, 0x0f, 0x84});                               // test ecx, ecx; jz rec_done (near)
      size_t r_je2 = n; n += 4;
      put({0x68}); imm(rec_fn); put({0x68}); imm(rec_name);        // push rec_fn; push "reconnect"
      put({0xb8}); imm(0x30069770); put({0xff, 0xd0});             // call CCmdWindow::AddCmdProc (ret 8)
      { uint32_t d = uint32_t(n - r_je - 4); memcpy(c + r_je, &d, 4); }
      { uint32_t d = uint32_t(n - r_je2 - 4); memcpy(c + r_je2, &d, 4); }
      put({0x61, 0xc3});                                           // done: popad; ret
      uint8_t* site = rt.g.ptr(0x53bfc7);
      if (site[0] == 0x90 || site[0] == 0xe8) { site[0] = 0xe8; uint32_t rel = stub - (0x53bfc7 + 5); memcpy(site + 1, &rel, 4); rt.jit->invalidate(); }
    }
    static bool rec_cmd_done = false;
    if (!rec_cmd_done && rt.g.at<uint32_t>(0x3026eb84) > 0x400000 && rt.g.at<uint32_t>(0x3026eb94) > 0x400000) {
      static const uint8_t kAddCmdOrig[15] = {0x57, 0x8b, 0xb9, 0xdc, 0x14, 0x00, 0x00, 0x81, 0xff, 0x90, 0x00, 0x00, 0x00, 0x7d, 0x49};
      static const uint8_t kConnLostOrig[9] = {0x57, 0x8b, 0xf9, 0x8b, 0x0f, 0x85, 0xc9, 0x74, 0x09};
      if (!memcmp(rt.g.ptr(0x30069770), kAddCmdOrig, sizeof kAddCmdOrig) &&
          !memcmp(rt.g.ptr(0x3000acf0), kConnLostOrig, sizeof kConnLostOrig)) {
        rt.g.at<uint8_t>(stub + 0x802) = 1;
        fprintf(stderr, "[samp] registered /reconnect client command (R5)\n");
      }
      rec_cmd_done = true;
    }
    uint32_t ped = rt.g.at<uint32_t>(0xb7cd98), flagv = rt.g.at<uint8_t>(stub + 0x800);
    if (asked && !flagv) { asked = false; rebuilt_clump = rt.g.at<uint32_t>(ped + 0x18); fprintf(stderr, "[samp] CJ rebuilt, clump now %x\n", rebuilt_clump); }
    if (now >= next && !asked && ped > 0x400000 && ped < 0x70000000) { next = now + 100;
      uint32_t clump = rt.g.at<uint32_t>(ped + 0x18);
      if (rt.g.at<uint16_t>(ped + 0x22) != 0) { since = 0; rebuilt_clump = 0; }
      else if (clump > 0x400000) {
        if (clump != seen_clump || !since) { seen_clump = clump; since = now; }
        if (now - since >= 500 && clump != rebuilt_clump) { fprintf(stderr, "[samp] rebuilding CJ for ped %x (clump %x)\n", ped, clump); rt.g.at<uint8_t>(stub + 0x800) = 1; asked = true; since = 0; }
      }
    }
  }
  if (!on) return;
  // Track SA-MP R5 UI state so physical T opens chat on any macOS keyboard layout (EN/RU/UK) without interfering when chat/dialog/menu is open.
  if (on) {
    auto safe_u32 = [&](uint32_t a) { return (a > 0x10000 && a < 0x70000000) ? rt.g.at<uint32_t>(a) : 0u; };
    uint32_t ng = safe_u32(0x3026eb94);
    uint32_t inp = safe_u32(0x3026eb84);
    uint32_t dlg = safe_u32(0x3026eb50);
    uint32_t scr = safe_u32(0x3026eb4c);
    bool menu_open = rt.g.at<uint8_t>(0xba67a4) != 0;
    bool chat_open = inp && safe_u32(inp + 0x14e0) != 0;
    bool dialog_open = dlg && safe_u32(dlg + 0x28) != 0;
    bool score_open = scr && safe_u32(scr) != 0;
    bool playing = ng && !menu_open && !chat_open && !dialog_open && !score_open && rt.g.at<uint32_t>(kGameState) == 9;
    g_samp_can_open_chat.store(playing, std::memory_order_relaxed);
    // Cache live player coordinates for the FPS HUD badge.
    {
      uint32_t ped = safe_u32(0xb7cd98);
      if (ped > 0x400000 && ped < 0x70000000) {
        uint32_t pm = safe_u32(ped + 0x14);
        float px, py, pz;
        if (pm > 0x400000 && pm < 0x70000000) {
          px = rt.g.at<float>(pm + 0x30); py = rt.g.at<float>(pm + 0x34); pz = rt.g.at<float>(pm + 0x38);
        } else {
          px = rt.g.at<float>(ped + 4); py = rt.g.at<float>(ped + 8); pz = rt.g.at<float>(ped + 12);
        }
        g_samp_px.store(px, std::memory_order_relaxed);
        g_samp_py.store(py, std::memory_order_relaxed);
        g_samp_pz.store(pz, std::memory_order_relaxed);
        g_samp_has_pos.store(true, std::memory_order_relaxed);
      } else {
        g_samp_has_pos.store(false, std::memory_order_relaxed);
      }
    }
    // Once SA-MP reaches game state 9 and the world fade has been cleared or the join dialog/netgame is active, stop holding the splash cover.
    if (!g_samp_world_ready.load(std::memory_order_relaxed) &&
        rt.g.at<uint32_t>(kGameState) == 9 && (connected_at != 0 || dialog_open)) {
      g_samp_world_ready.store(true, std::memory_order_relaxed);
    }
    // Configurable draw distance and streaming memory boost (0 disables each knob).
    // Defaults: GTA_STREAM_MB=256 (vs vanilla 24.4 MB), GTA_DRAW_DIST=2.5 (vs vanilla max 1.8), GTA_FARCLIP=1800 (m).
    if (rt.g.at<uint32_t>(kGameState) == 9) {
      static bool dd_init = false, dd_logged = false;
      static uint32_t cfg_stream_bytes = 0;
      static float cfg_draw_dist = 0.f;
      static float cfg_farclip = 0.f;
      if (!dd_init) {
        dd_init = true;
        auto env_f = [](const char* k, float def) -> float {
          const char* s = getenv(k);
          return (s && *s) ? strtof(s, nullptr) : def;
        };
        float mb = env_f("GTA_STREAM_MB", 256.f);
        if (mb > 0.f) {
          if (mb < 64.f) mb = 64.f;
          if (mb > 1024.f) mb = 1024.f;
          cfg_stream_bytes = uint32_t(mb * 1024.f * 1024.f);
        }
        float dd = env_f("GTA_DRAW_DIST", 1.8f);
        if (dd > 0.f) {
          if (dd < 0.925f) dd = 0.925f;
          if (dd > 5.0f) dd = 5.0f;
          cfg_draw_dist = dd;
        }
        float fc = env_f("GTA_FARCLIP", 0.f);   // opt-in only: raising m_fFarClip (0xb7c4f0) to 1800 causes building Z-fighting/flicker
        if (fc > 0.f) {
          if (fc < 300.f) fc = 300.f;
          if (fc > 4000.f) fc = 4000.f;
          cfg_farclip = fc;
        }
      }
      if (!dd_logged && connected_at && rt.now_ms() - connected_at > 4000) {
        dd_logged = true;
        fprintf(stderr, "[draw] orig: stream=%.1fMB lodDist=%.2f cset[0x4c..0x60]=%.1f %.1f %.1f %.1f %.1f %.1f | target: stream=%.1fMB lodDist=%.2f farClip=%.1f\n",
                rt.g.at<uint32_t>(0x8a5a80) / (1024.f * 1024.f),
                rt.g.at<float>(0x8cd800),
                rt.g.at<float>(0xb7c4ec), rt.g.at<float>(0xb7c4f0), rt.g.at<float>(0xb7c4f4),
                rt.g.at<float>(0xb7c4f8), rt.g.at<float>(0xb7c4fc), rt.g.at<float>(0xb7c500),
                cfg_stream_bytes / (1024.f * 1024.f),
                cfg_draw_dist,
                cfg_farclip);
      }
      if (cfg_stream_bytes && rt.g.at<uint32_t>(0x8a5a80) < cfg_stream_bytes) {
        rt.g.at<uint32_t>(0x8a5a80) = cfg_stream_bytes;
      }
      if (rt.g.at<uint32_t>(0xb72914) == 0) {   // outdoors (interior 0) only
        if (cfg_draw_dist > 0.f) {
          rt.g.at<float>(0x8cd800) = cfg_draw_dist;   // CRenderer::ms_lodDistScale
        }
        if (cfg_farclip > 0.f) {
          float& farc = rt.g.at<float>(0xb7c4f0);     // CTimeCycle::m_CurrentColours.m_fFarClip (+0x50)
          float& fogs = rt.g.at<float>(0xb7c4f4);     // CTimeCycle::m_CurrentColours.m_fFogStart (+0x54)
          if (farc > 100.f && farc < cfg_farclip) {
            farc = cfg_farclip;
          }
          if (fogs > 50.f && fogs < cfg_farclip * 0.55f) {
            fogs = cfg_farclip * 0.55f;
          }
        }
      }
    }
  }
  static uint32_t last = 0xffffffff;
  static uint64_t playing_since = 0;
  uint32_t st = rt.g.at<uint32_t>(kGameState);
  // The stock new-game path leaves the screen fully faded out (alpha 255) and keeps re-applying it while the game finishes starting up; while
  // that is stuck the 3D scene and the client's 2D step are skipped. Clear it for the first moments of the session; later fades are the server's.
  // The stock new-game path queues a camera fade-out (fading=1, direction out) that the SP script would fade back in. Time stands still while the
  // game is user-paused; on the first unpaused frames the fade-out is applied (alpha 255, fading flag cleared) and nothing fades in again, so the
  // scene pass (skipped at fade status 2) never runs. Fade in once, after the unpause, as soon as the pending fade-out has been consumed.
  static bool faded_in = false;
  if (!faded_in && connected_at && !rt.g.at<uint8_t>(kUserPause) && rt.g.at<float>(kFadeAlpha) >= 255.f && !rt.g.at<uint8_t>(0xb6f079)) { rt.g.at<float>(kFadeAlpha) = 0.f; rt.g.at<uint8_t>(kDrawFadeValue) = 0; faded_in = true; fprintf(stderr, "[samp] fade-in after unpause\n"); }
  static const bool old_fade_clear = getenv("GTA_SAMP_NOFADECLEAR") == nullptr;   // keep clearing a 255 alpha for the first 45 s (the client only starts once the 2D step runs)
  if (old_fade_clear && !connected_at && st == 9 && last == 9 && rt.now_ms() - playing_since < 45000 && rt.g.at<float>(kFadeAlpha) >= 255.f) rt.g.at<float>(kFadeAlpha) = 0.f;
  if (st == last) return;
  last = st;
  if (st == 9) playing_since = rt.now_ms();
  if (old_fade_clear && st == 9 && rt.g.at<float>(kFadeAlpha) >= 255.f) rt.g.at<float>(kFadeAlpha) = 0.f;
}

}  // namespace gta
