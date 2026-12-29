// CoreText text rasterizer behind ID3DXFont::DrawText (d3dx9.cpp).
#include "textrender.h"

#import <CoreGraphics/CoreGraphics.h>
#import <CoreText/CoreText.h>
#import <Foundation/Foundation.h>

#include <cctype>
#include <cmath>
#include <mutex>
#include <unordered_map>
#include <unordered_set>

namespace gta {

static std::mutex g_font_mu;
static std::unordered_set<std::string> g_font_paths;
static std::unordered_map<std::string, CGFontRef> g_custom_fonts;

static std::string to_lower_ascii(std::string s) {
  for (char& c : s) c = char(std::tolower(static_cast<unsigned char>(c)));
  return s;
}

static void record_cg_name(CFStringRef s, CGFontRef cg) {
  if (!s) return;
  NSString* ns = (__bridge NSString*)s;
  const char* u = ns.UTF8String;
  if (u && *u) {
    std::string k = to_lower_ascii(u);
    if (g_custom_fonts.find(k) == g_custom_fonts.end()) {
      CGFontRetain(cg);
      g_custom_fonts[k] = cg;
    }
  }
  CFRelease(s);
}

bool text_register_font(const std::string& host_path) {
  if (host_path.empty()) return false;
  @autoreleasepool {
    std::lock_guard<std::mutex> lk(g_font_mu);
    if (g_font_paths.count(host_path)) return true;
    NSString* p = [NSString stringWithUTF8String:host_path.c_str()];
    if (!p) return false;
    NSData* data = [NSData dataWithContentsOfFile:p];
    if (!data || !data.length) return false;
    CGDataProviderRef prov = CGDataProviderCreateWithCFData((__bridge CFDataRef)data);
    if (!prov) return false;
    CGFontRef cg = CGFontCreateWithDataProvider(prov);
    CFRelease(prov);
    if (!cg) return false;
    // Register in-process and also keep direct CGFontRef keyed by family/full/PS name
    // (handles legacy TTFs like gtaweap3.ttf that lack a PostScript name table entry).
    CTFontManagerRegisterGraphicsFont(cg, nullptr);
    NSURL* url = [NSURL fileURLWithPath:p];
    CTFontManagerRegisterFontsForURL((__bridge CFURLRef)url, kCTFontManagerScopeProcess, nullptr);
    record_cg_name(CGFontCopyFullName(cg), cg);
    record_cg_name(CGFontCopyPostScriptName(cg), cg);
    CTFontRef probe = CTFontCreateWithGraphicsFont(cg, 12.0, nullptr, nullptr);
    if (probe) {
      record_cg_name(CTFontCopyFamilyName(probe), cg);
      record_cg_name(CTFontCopyFullName(probe), cg);
      record_cg_name(CTFontCopyPostScriptName(probe), cg);
      CFRelease(probe);
    }
    CGFontRelease(cg);
    g_font_paths.insert(host_path);
    return true;
  }
}

static CTFontRef make_font(const TextStyle& st) {
  if (!st.face.empty()) {
    std::lock_guard<std::mutex> lk(g_font_mu);
    auto it = g_custom_fonts.find(to_lower_ascii(st.face));
    if (it != g_custom_fonts.end()) {
      CTFontRef f = CTFontCreateWithGraphicsFont(it->second, st.px, nullptr, nullptr);
      if (f) return f;
    }
  }
  NSString* name = [NSString stringWithUTF8String:st.face.empty() ? "Arial" : st.face.c_str()];
  CTFontRef f = CTFontCreateWithName((__bridge CFStringRef)name, st.px, nullptr);
  CTFontSymbolicTraits want = (st.bold ? kCTFontBoldTrait : 0) | (st.italic ? kCTFontItalicTrait : 0);
  if (want) {
    CTFontRef v = CTFontCreateCopyWithSymbolicTraits(f, st.px, nullptr, want, want);
    if (v) { CFRelease(f); f = v; }
  }
  return f;
}

bool text_layout(const std::string& utf8, const TextStyle& st, float maxw, int& w, int& h, std::vector<uint8_t>* rgba) {
  @autoreleasepool {
    NSString* s = [[NSString alloc] initWithBytes:utf8.data() length:utf8.size() encoding:NSUTF8StringEncoding];
    if (!s) s = [[NSString alloc] initWithBytes:utf8.data() length:utf8.size() encoding:NSWindowsCP1252StringEncoding];
    if (!s || !s.length) { w = 0; h = (int)ceilf(st.px * 1.2f); return false; }
    CTFontRef font = make_font(st);
    CGColorSpaceRef cs = CGColorSpaceCreateDeviceRGB();
    CGFloat white[4] = {1, 1, 1, 1};
    CGColorRef col = CGColorCreate(cs, white);
    NSDictionary* attrs = @{(__bridge id)kCTFontAttributeName: (__bridge id)font, (__bridge id)kCTForegroundColorAttributeName: (__bridge id)col};
    NSAttributedString* as = [[NSAttributedString alloc] initWithString:s attributes:attrs];
    CTFramesetterRef fs = CTFramesetterCreateWithAttributedString((__bridge CFAttributedStringRef)as);
    CGSize lim = CGSizeMake(maxw > 0 ? maxw : 100000, 100000);
    CFRange fit;
    CGSize sz = CTFramesetterSuggestFrameSizeWithConstraints(fs, CFRangeMake(0, 0), nullptr, lim, &fit);
    w = (int)ceilf((float)sz.width) + 1; h = (int)ceilf((float)sz.height) + 1;
    if (w > 4096) w = 4096;
    if (h > 4096) h = 4096;
    bool ok = true;
    if (rgba) {
      rgba->assign(size_t(w) * h * 4, 0);
      CGContextRef cx = CGBitmapContextCreate(rgba->data(), w, h, 8, size_t(w) * 4, cs, kCGImageAlphaPremultipliedLast | kCGBitmapByteOrder32Big);
      if (cx) {
        CGContextSetShouldAntialias(cx, true);
        CGContextSetShouldSmoothFonts(cx, false);
        CGPathRef path = CGPathCreateWithRect(CGRectMake(0, 0, w, h), nullptr);
        CTFrameRef fr = CTFramesetterCreateFrame(fs, CFRangeMake(0, 0), path, nullptr);
        CTFrameDraw(fr, cx);
        CFRelease(fr); CFRelease(path); CGContextRelease(cx);
        // premultiplied white -> straight white with alpha
        for (size_t i = 0; i < size_t(w) * h; i++) { uint8_t a = (*rgba)[i * 4 + 3]; (*rgba)[i * 4] = (*rgba)[i * 4 + 1] = (*rgba)[i * 4 + 2] = 255; (*rgba)[i * 4 + 3] = a; }
      } else ok = false;
    }
    CFRelease(fs); CGColorRelease(col); CGColorSpaceRelease(cs); CFRelease(font);
    return ok;
  }
}

}  // namespace gta
