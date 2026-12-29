#include "platform.h"
namespace gta {
void platform_set_window_size(uint32_t w, uint32_t h, bool) { win_set_client_size(w, h); }
void platform_present_done() {}
void platform_pump() {}
void* platform_metal_layer() { return nullptr; }
void platform_drawable_size(uint32_t* w, uint32_t* h) { *w = 800; *h = 600; }
bool platform_quit_requested() { return false; }
void platform_window_fill_size(uint32_t* w, uint32_t* h) { *w = 1920; *h = 1080; }
void platform_desktop_size(uint32_t* w, uint32_t* h) { *w = 1920; *h = 1080; }
void platform_draw_splash_label(uint8_t*, int, int, const char*) {}
void platform_set_fps_hud(float, float, float) {}
float platform_get_render_scale() { return 1.0f; }
void platform_set_render_scale(float) {}
bool platform_get_vsync() { return false; }
void platform_set_vsync(bool) {}
bool platform_get_fps_hud_visible() { return false; }
void platform_set_fps_hud_visible(bool) {}
int platform_get_fps_cap() { return 0; }
void platform_set_fps_cap(int) {}
int platform_get_obj_shadows() { return 0; }
void platform_set_obj_shadows(int) {}
bool platform_get_metalfx() { return false; }
void platform_set_metalfx(bool) {}
void platform_game_clip_cursor(bool) {}
void platform_game_set_cursor_pos(int, int) {}
void platform_clipboard_set(const std::string&) {}
std::string platform_clipboard_get() { return ""; }
}  // namespace gta
