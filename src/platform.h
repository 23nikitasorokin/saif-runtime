#pragma once
#include <cstdint>
#include <string>

namespace gta {
// Host windowing layer (SDL3). Headless stubs live in platform_null.cpp.
void platform_set_window_size(uint32_t w, uint32_t h, bool windowed);
void platform_present_done();
void platform_pump();                      // poll host events -> input state + Win32 message queue
void* platform_metal_layer();              // CAMetalLayer* (nullptr when headless)
void platform_drawable_size(uint32_t* w, uint32_t* h);  // pixels
bool platform_quit_requested();
void splash_show();                       // splash.cpp
void platform_draw_splash_label(uint8_t* rgba, int w, int h, const char* text);
void platform_set_fps_hud(float fps, float frame_ms, float gpu_ms);
float platform_get_render_scale();
void platform_set_render_scale(float scale);
bool platform_get_vsync();
void platform_set_vsync(bool on);
bool platform_get_fps_hud_visible();
void platform_set_fps_hud_visible(bool on);
int platform_get_fps_cap();
void platform_set_fps_cap(int fps);
int platform_get_obj_shadows();            // 0 = Full (60m), 1 = Short (16m), 2 = Vehicles Only
void platform_set_obj_shadows(int mode);
bool platform_get_metalfx();               // MetalFX spatial scaler for Render Scale < 100%
void platform_set_metalfx(bool on);
bool samp_enabled();                       // samp.cpp
bool samp_world_ready();                   // samp.cpp: true once SA-MP reaches game state 9 and connects/shows dialog
bool samp_can_open_chat();                 // samp.cpp: true in SA-MP gameplay when chat/dialog/scoreboard/menu are closed
void platform_window_fill_size(uint32_t* w, uint32_t* h);  // resolution whose window exactly fills the display's usable area (no letterbox bars)
void platform_desktop_size(uint32_t* w, uint32_t* h);  // primary display size in points (the "desktop resolution" the game sees)
void platform_game_clip_cursor(bool clipped);  // the game called ClipCursor (non-null rect = it confines the mouse = gameplay capture; null = released)
void platform_game_set_cursor_pos(int x, int y);  // the game called SetCursorPos (client coords): per-frame in gameplay (mouse look), rarely in menus
// Dev control server input injection: same path as real events (DirectInput state + Win32 messages). Game pixel coordinates.
int platform_scancode_from_name(const char* name);   // SDL scancode, 0 if unknown
void platform_inject_key(int sdl_scancode, bool down);
void platform_inject_text(const char* utf8);
void platform_inject_mouse_move(int gx, int gy);     // menu cursor: absolute position (a no-op effect in gameplay, use platform_inject_mouse_look)
void platform_inject_mouse_wheel(float dy);          // wheel notches (+ = up)
void platform_inject_mouse_look(float dx, float dy); // raw relative motion
void platform_inject_mouse_button(int sdl_button, bool down);
void platform_clipboard_set(const std::string& utf8);
std::string platform_clipboard_get();                // UTF-8
bool platform_agent_locked();                        // dev server: window is view-only (agent mode)
extern void (*g_quit_hook)();              // run just before the process exits on a window-close/SIGTERM (JIT stats dump)

// Movie playback tick (dshow.cpp), called from platform_pump(); audio helpers live in dsound.cpp.
void dshow_tick();
void waveout_tick();                       // waveout.cpp: complete finished waveOut buffers (DONE flag + event)
void audio_movie_push(const float* interleaved, int frames, int rate);
void audio_movie_clear();
void audio_ensure_started();

// Win32 message queue (win32_user.cpp)
void win_post_message(uint32_t msg, uint32_t wp, uint32_t lp);
void win_set_client_size(uint32_t w, uint32_t h);
}  // namespace gta
