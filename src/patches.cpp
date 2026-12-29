// Small in-memory patches applied to the guest image after it is loaded (the game install is never modified on disk).
// Every patch checks the original bytes first, so a different gta_sa.exe build is left alone.
#include <arm_neon.h>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <strings.h>
#include <vector>

#include "d3d9.h"
#include "guest.h"
#include "platform.h"
#include "win32.h"

namespace gta {

// Native version of the game's edge-pair set toggle (gta_sa.exe 0x70fa70, ~10% of main-thread time through its O(n) scan under the JIT).
// Register convention of the original: ecx = pair array (uint16 a,b), edx = &uint16 count, edi = a, [esp+4] = b, caller cleans the stack.
// If the pair (a,b)/(b,a) is present it is removed (replaced by the last pair), otherwise appended. Returns the index found / old count in eax.
API("saif", EdgeToggle, -1) {
  Cpu& c = rt.cpu();
  uint32_t arr = c.reg(UC_X86_REG_ECX), cnt_p = c.reg(UC_X86_REG_EDX);
  uint16_t a = uint16_t(c.reg(UC_X86_REG_EDI)), b = uint16_t(rt.arg(0));
  if (!arr || cnt_p < 0x10000) return 0;   // null-page guard like the other handlers
  uint16_t* cnt = (uint16_t*)rt.g.ptr(cnt_p);
  uint32_t* p = (uint32_t*)rt.g.ptr(arr);
  uint32_t n = *cnt;
  uint32_t k1 = uint32_t(a) | (uint32_t(b) << 16);
  uint32_t k2 = uint32_t(b) | (uint32_t(a) << 16);
  uint32_t i = 0;
  uint32x4_t vk1 = vdupq_n_u32(k1), vk2 = vdupq_n_u32(k2);
  for (; i + 4 <= n; i += 4) {
    uint32x4_t v = vld1q_u32(p + i);
    uint32x4_t m = vorrq_u32(vceqq_u32(v, vk1), vceqq_u32(v, vk2));
    if (vmaxvq_u32(m)) {
      for (uint32_t j = 0; j < 4; j++) {
        uint32_t idx = i + j;
        if (p[idx] == k1 || p[idx] == k2) {
          if (n > 1) p[idx] = p[n - 1];
          (*cnt)--;
          return idx;
        }
      }
    }
  }
  for (; i < n; i++) {
    if (p[i] == k1 || p[i] == k2) {
      if (n > 1) p[i] = p[n - 1];
      (*cnt)--;
      return i;
    }
  }
  p[n] = k1;
  (*cnt)++;
  return n;
});

// ---- Direct fast-thunk leaf functions (invoked straight from JIT via blr, zero on_thunk/Jit::run overhead) ----
static uint32_t ft_EdgeToggle(Ctx* c, uint8_t* base) {
  uint32_t arr = c->r[1], cnt_p = c->r[2];
  uint16_t a = uint16_t(c->r[7]), b;
  memcpy(&b, base + uint32_t(c->r[4] + 4), 2);
  if (!arr || cnt_p < 0x10000) return 0;
  uint16_t* cnt = reinterpret_cast<uint16_t*>(base + cnt_p);
  uint32_t* p = reinterpret_cast<uint32_t*>(base + arr);
  uint32_t n = *cnt;
  uint32_t k1 = uint32_t(a) | (uint32_t(b) << 16);
  uint32_t k2 = uint32_t(b) | (uint32_t(a) << 16);
  uint32_t i = 0;
  uint32x4_t vk1 = vdupq_n_u32(k1), vk2 = vdupq_n_u32(k2);
  for (; i + 4 <= n; i += 4) {
    uint32x4_t v = vld1q_u32(p + i);
    uint32x4_t m = vorrq_u32(vceqq_u32(v, vk1), vceqq_u32(v, vk2));
    if (vmaxvq_u32(m)) {
      for (uint32_t j = 0; j < 4; j++) {
        uint32_t idx = i + j;
        if (p[idx] == k1 || p[idx] == k2) {
          if (n > 1) p[idx] = p[n - 1];
          (*cnt)--;
          return idx;
        }
      }
    }
  }
  for (; i < n; i++) {
    if (p[i] == k1 || p[i] == k2) {
      if (n > 1) p[i] = p[n - 1];
      (*cnt)--;
      return i;
    }
  }
  p[n] = k1;
  (*cnt)++;
  return n;
}
static inline uint32_t ft_arg(const Ctx* c, const uint8_t* base, int n) {
  uint32_t v; memcpy(&v, base + uint32_t(c->r[4] + 4 + 4 * n), 4); return v;
}
static uint32_t ft_RwMatrixMultiply(Ctx* c, uint8_t* base) {
  uint32_t dp = ft_arg(c, base, 0), ap = ft_arg(c, base, 1), bp = ft_arg(c, base, 2);
  if (dp < 0x10000 || ap < 0x10000 || bp < 0x10000) return c->r[0];
  const float* a = reinterpret_cast<const float*>(base + ap);
  const float* b = reinterpret_cast<const float*>(base + bp);
  float* d = reinterpret_cast<float*>(base + dp);
  float b00 = b[0], b01 = b[1], b02 = b[2];
  float b10 = b[4], b11 = b[5], b12 = b[6];
  float b20 = b[8], b21 = b[9], b22 = b[10];
  float b30 = b[12], b31 = b[13], b32 = b[14];
  float out[12];
  for (int r = 0; r < 3; r++) {
    float x = a[r * 4 + 0], y = a[r * 4 + 1], z = a[r * 4 + 2];
    out[r * 3 + 0] = x * b00 + y * b10 + z * b20;
    out[r * 3 + 1] = x * b01 + y * b11 + z * b21;
    out[r * 3 + 2] = x * b02 + y * b12 + z * b22;
  }
  {
    float x = a[12], y = a[13], z = a[14];
    out[9]  = x * b00 + y * b10 + z * b20 + b30;
    out[10] = x * b01 + y * b11 + z * b21 + b31;
    out[11] = x * b02 + y * b12 + z * b22 + b32;
  }
  d[0] = out[0];  d[1] = out[1];  d[2] = out[2];
  d[4] = out[3];  d[5] = out[4];  d[6] = out[5];
  d[8] = out[6];  d[9] = out[7];  d[10] = out[8];
  d[12] = out[9]; d[13] = out[10]; d[14] = out[11];
  return c->r[0];
}
static uint32_t ft_CMatrixMulVec(Ctx* c, uint8_t* base) {
  uint32_t out_p = ft_arg(c, base, 0), mp = ft_arg(c, base, 1), vp = ft_arg(c, base, 2);
  if (out_p < 0x10000 || mp < 0x10000 || vp < 0x10000) return out_p;
  const float* m = reinterpret_cast<const float*>(base + mp);
  const float* v = reinterpret_cast<const float*>(base + vp);
  float* out = reinterpret_cast<float*>(base + out_p);
  float vx = v[0], vy = v[1], vz = v[2];
  float ox = (m[8]  * vz + m[4] * vy) + m[0] * vx + m[12];
  float oy = (m[9]  * vz + m[5] * vy) + m[1] * vx + m[13];
  float oz = (m[10] * vz + m[6] * vy) + m[2] * vx + m[14];
  out[0] = ox; out[1] = oy; out[2] = oz;
  return out_p;
}
static uint32_t ft_CMatrixInvert(Ctx* c, uint8_t* base) {
  uint32_t inp = ft_arg(c, base, 0), outp = ft_arg(c, base, 1);
  if (inp < 0x10000 || outp < 0x10000) return outp;
  const float* in = reinterpret_cast<const float*>(base + inp);
  float* out = reinterpret_cast<float*>(base + outp);
  float m00 = in[0], m01 = in[1], m02 = in[2];
  float m10 = in[4], m11 = in[5], m12 = in[6];
  float m20 = in[8], m21 = in[9], m22 = in[10];
  float px = in[12], py = in[13], pz = in[14];
  out[0] = m00; out[1] = m10; out[2] = m20;
  out[4] = m01; out[5] = m11; out[6] = m21;
  out[8] = m02; out[9] = m12; out[10] = m22;
  out[12] = -((px * m00 + py * m01) + pz * m02);
  out[13] = -((px * m10 + py * m11) + pz * m12);
  out[14] = -((px * m20 + py * m21) + pz * m22);
  return outp;
}
static uint32_t ft_SimpleTransformMulVec(Ctx* c, uint8_t* base) {
  uint32_t out_p = ft_arg(c, base, 0), pl_p = ft_arg(c, base, 1), vp = ft_arg(c, base, 2);
  if (out_p < 0x10000 || pl_p < 0x10000 || vp < 0x10000) return out_p;
  const float* pl = reinterpret_cast<const float*>(base + pl_p);
  const float* v = reinterpret_cast<const float*>(base + vp);
  float* out = reinterpret_cast<float*>(base + out_p);
  float vx = v[0], vy = v[1], vz = v[2];
  float cs = cosf(pl[3]), sn = sinf(pl[3]);
  out[0] = (cs * vx - sn * vy) + pl[0];
  out[1] = (cs * vy + sn * vx) + pl[1];
  out[2] = vz + pl[2];
  return out_p;
}
static uint32_t ft_EntityTransformFromObjSpace(Ctx* c, uint8_t* base) {
  uint32_t ent = c->r[1];   // ECX
  uint32_t out_p = ft_arg(c, base, 0), off_p = ft_arg(c, base, 1);
  if (ent < 0x10000 || out_p < 0x10000 || off_p < 0x10000) return out_p;
  const float* v = reinterpret_cast<const float*>(base + off_p);
  float* out = reinterpret_cast<float*>(base + out_p);
  float vx = v[0], vy = v[1], vz = v[2];
  uint32_t mp; memcpy(&mp, base + ent + 0x14, 4);
  if (mp > 0x10000) {
    const float* m = reinterpret_cast<const float*>(base + mp);
    out[0] = (m[8]  * vz + m[4] * vy) + m[0] * vx + m[12];
    out[1] = (m[9]  * vz + m[5] * vy) + m[1] * vx + m[13];
    out[2] = (m[10] * vz + m[6] * vy) + m[2] * vx + m[14];
  } else {
    const float* pl = reinterpret_cast<const float*>(base + ent + 4);
    float cs = cosf(pl[3]), sn = sinf(pl[3]);
    out[0] = (cs * vx - sn * vy) + pl[0];
    out[1] = (cs * vy + sn * vx) + pl[1];
    out[2] = vz + pl[2];
  }
  return out_p;
}
static uint32_t ft_QuatAngleInvSin(Ctx* c, uint8_t* base) {
  uint32_t q1p = ft_arg(c, base, 0), q2p = ft_arg(c, base, 1), tp = ft_arg(c, base, 2), sp = ft_arg(c, base, 3);
  if (q1p < 0x10000 || q2p < 0x10000 || tp < 0x10000 || sp < 0x10000) return 0;
  const float* q1 = reinterpret_cast<const float*>(base + q1p);
  const float* q2 = reinterpret_cast<const float*>(base + q2p);
  float dot = ((q1[3] * q2[3] + q1[2] * q2[2]) + q1[1] * q2[1]) + q1[0] * q2[0];
  if (dot >= 1.0f) dot = 1.0f;
  float theta = acosf(dot);
  memcpy(base + tp, &theta, 4);
  float s = sinf(theta);
  float inv = (s == 0.0f) ? 0.0f : (1.0f / s);
  memcpy(base + sp, &inv, 4);
  return 0;
}
static uint32_t ft_CVectorNormalise(Ctx* c, uint8_t* base) {
  uint32_t vp = c->r[1];   // ECX
  if (vp < 0x10000) return 0;
  float* v = reinterpret_cast<float*>(base + vp);
  float x = v[0], y = v[1], z = v[2];
  float len_sq = x * x + y * y + z * z;
  if (!(len_sq > 0.0f)) { v[0] = 1.0f; return 0; }
  float inv = 1.0f / sqrtf(len_sq);
  v[0] = x * inv; v[1] = y * inv; v[2] = z * inv;
  return 0;
}
static uint32_t ft_CrossProduct(Ctx* c, uint8_t* base) {
  uint32_t out_p = ft_arg(c, base, 0), ap = ft_arg(c, base, 1), bp = ft_arg(c, base, 2);
  if (out_p < 0x10000 || ap < 0x10000 || bp < 0x10000) return out_p;
  const float* a = reinterpret_cast<const float*>(base + ap);
  const float* b = reinterpret_cast<const float*>(base + bp);
  float* out = reinterpret_cast<float*>(base + out_p);
  float ax = a[0], ay = a[1], az = a[2];
  float bx = b[0], by = b[1], bz = b[2];
  out[0] = bz * ay - az * by;
  out[1] = az * bx - bz * ax;
  out[2] = ax * by - bx * ay;
  return out_p;
}
static uint32_t ft_Multiply3x3VecMat(Ctx* c, uint8_t* base) {
  uint32_t out_p = ft_arg(c, base, 0), vp = ft_arg(c, base, 1), mp = ft_arg(c, base, 2);
  if (out_p < 0x10000 || vp < 0x10000 || mp < 0x10000) return out_p;
  const float* v = reinterpret_cast<const float*>(base + vp);
  const float* m = reinterpret_cast<const float*>(base + mp);
  float* out = reinterpret_cast<float*>(base + out_p);
  float vx = v[0], vy = v[1], vz = v[2];
  float ox = (m[1] * vy + m[2] * vz) + m[0] * vx;
  float oy = (m[5] * vy + m[4] * vx) + m[6] * vz;
  float oz = (m[9] * vy + m[8] * vx) + m[10] * vz;
  out[0] = ox; out[1] = oy; out[2] = oz;
  return out_p;
}
uint32_t ft_SampObjFindByGtaPtr(Ctx* c, uint8_t* base) {
  uint32_t pool = c->r[1];   // ECX
  uint32_t ent = ft_arg(c, base, 0);
  if (pool < 0x10000) return 0;
  int32_t max_idx; memcpy(&max_idx, base + pool, 4);
  if (max_idx < 1) return 0;
  if (max_idx > 2048) max_idx = 2048;
  const uint32_t* objs = reinterpret_cast<const uint32_t*>(base + pool + 0xfa4);
  static uint16_t cache_idx[64] = {};
  uint32_t slot = (ent >> 4) & 63;
  uint32_t ci = cache_idx[slot];
  if (ci >= 1 && int32_t(ci) <= max_idx) {
    uint32_t obj = objs[ci];
    uint32_t ep;
    if (obj > 0x10000) { memcpy(&ep, base + obj + 0x40, 4); if (ep == ent) return obj; }
  }
  for (int32_t i = 1; i <= max_idx; i++) {
    uint32_t obj = objs[i];
    if (obj > 0x10000) {
      uint32_t ep; memcpy(&ep, base + obj + 0x40, 4);
      if (ep == ent) { cache_idx[slot] = uint16_t(i); return obj; }
    }
  }
  return 0;
}
static uint32_t ft_StrICmp(Ctx* c, uint8_t* base) {
  uint32_t pa = ft_arg(c, base, 0), pb = ft_arg(c, base, 1);
  if (pa < 0x10000 || pb < 0x10000) return 0;
  const uint8_t* a = base + pa; const uint8_t* b = base + pb;
  for (;; a++, b++) {
    uint8_t x = *a, y = *b;
    if (x != y) {
      uint8_t lx = uint8_t(x - 'A') < 26 ? x + 0x20 : x, ly = uint8_t(y - 'A') < 26 ? y + 0x20 : y;
      if (lx != ly) return lx < ly ? uint32_t(-1) : 1;
    }
    if (!x) return 0;
  }
}
static inline float v3_dist(float ax, float ay, float az, float bx, float by, float bz) {
  float dx = ax - bx, dy = ay - by, dz = az - bz;
  return sqrtf(dx * dx + dy * dy + dz * dz);
}
static inline bool sphere_tri_hit_core(float cx, float cy, float cz, float r, const int16_t* verts, const uint16_t* tri, const int16_t* pl);
static uint32_t ft_TestSphereTriangle(Ctx* c, uint8_t* base) {
  uint32_t sphere_p = ft_arg(c, base, 0);
  uint32_t verts_p  = ft_arg(c, base, 1);
  uint32_t tri_p    = ft_arg(c, base, 2);
  uint32_t plane_p  = ft_arg(c, base, 3);
  if (sphere_p < 0x10000 || verts_p < 0x10000 || tri_p < 0x10000 || plane_p < 0x10000) return 0u;
  const float* sp = reinterpret_cast<const float*>(base + sphere_p);
  return sphere_tri_hit_core(sp[0], sp[1], sp[2], sp[3],
                             reinterpret_cast<const int16_t*>(base + verts_p),
                             reinterpret_cast<const uint16_t*>(base + tri_p),
                             reinterpret_cast<const int16_t*>(base + plane_p)) ? 1u : 0u;
}
static uint32_t ft_ProcessLineTriPrecheck(Ctx* c, uint8_t* base) {
  // Called via stub `call t; ...`, so stack has +4 byte stub return address:
  // arg0=line at ft_arg(1), arg1=verts at ft_arg(2), arg2=tri at ft_arg(3), arg3=plane at ft_arg(4).
  uint32_t line_p  = ft_arg(c, base, 1);
  uint32_t plane_p = ft_arg(c, base, 4);
  if (line_p < 0x10000 || plane_p < 0x10000) return 1u;
  const int16_t* pl = reinterpret_cast<const int16_t*>(base + plane_p);
  const float* ln = reinterpret_cast<const float*>(base + line_p);
  constexpr float kInv4096 = 1.0f / 4096.0f;
  constexpr float kInv128  = 1.0f / 128.0f;
  float nx = float(pl[0]) * kInv4096;
  float ny = float(pl[1]) * kInv4096;
  float nz = float(pl[2]) * kInv4096;
  float d  = float(pl[3]) * kInv128;
  float d0 = ((nx * ln[0] + ny * ln[1]) + nz * ln[2]) - d;
  float d1 = ((nz * ln[6] + ny * ln[5]) + nx * ln[4]) - d;
  if (d0 * d1 > 0.0f && fabsf(d0) > 1e-5f && fabsf(d1) > 1e-5f) return 0u;
  return 1u;
}
static uint32_t ft_Im3DCopy16(Ctx* c, uint8_t* base) {
  // Called via stub: push edx; call thunk; add esp, 4; jmp 0x80e61d
  uint32_t count = ft_arg(c, base, 0);
  uint32_t orig_esp = c->r[4] + 8;
  uint32_t dst_p, src_p;
  memcpy(&dst_p, base + orig_esp + 0x20, 4);
  memcpy(&src_p, base + orig_esp + 0x18, 4);
  if (!count || dst_p < 0x10000 || src_p < 0x10000) return 0u;
  const uint8_t* src = base + src_p;
  uint8_t* dst = base + dst_p;
  for (uint32_t i = 0; i < count; i++, src += 0x24, dst += 0x10) {
    uint32_t x, y, z, col;
    memcpy(&x,   src + 0x00, 4);
    memcpy(&y,   src + 0x04, 4);
    memcpy(&z,   src + 0x08, 4);
    memcpy(&col, src + 0x18, 4);
    vst1q_u32(reinterpret_cast<uint32_t*>(dst), ((uint32x4_t){x, y, z, col}));
  }
  return 0u;
}
static uint32_t g_math_ret_va = 0;
static uint32_t ft_Floor(Ctx* c, uint8_t* base) {
  double x = 0.0;
  memcpy(&x, base + c->r[4] + 16, 8);
  double r = std::floor(x);
  memcpy(base + g_math_ret_va, &r, 8);
  return 0u;
}
static uint32_t ft_Ceil(Ctx* c, uint8_t* base) {
  double x = 0.0;
  memcpy(&x, base + c->r[4] + 16, 8);
  double r = std::ceil(x);
  memcpy(base + g_math_ret_va, &r, 8);
  return 0u;
}
static uint32_t ft_Modf(Ctx* c, uint8_t* base) {
  double x = 0.0;
  uint32_t iptr = 0;
  memcpy(&x, base + c->r[4] + 16, 8);
  memcpy(&iptr, base + c->r[4] + 24, 4);
  double ip = 0.0;
  double frac = std::modf(x, &ip);
  if (iptr >= 0x10000) memcpy(base + iptr, &ip, 8);
  memcpy(base + g_math_ret_va, &frac, 8);
  return 0u;
}
static uint32_t ft_Control87(Ctx* c, uint8_t* base) {
  uint32_t new_val = ft_arg(c, base, 0);
  uint32_t mask    = ft_arg(c, base, 1);
  uint16_t old_cw  = c->fcw;
  uint16_t new_cw  = uint16_t((new_val & mask) | (old_cw & ~mask));
  c->fcw = new_cw;
  // Sync x87 RC (bits 11:10) -> ARM64 FPCR.RMode (bits 23:22), swapping bit order
  // (x87: 00=RN, 01=RM, 10=RP, 11=RZ; ARM64: 00=RN, 01=RP, 10=RM, 11=RZ).
  // Skip serializing mrs/msr fpcr when rounding mode did not change.
  uint32_t old_rc = (old_cw >> 10) & 3u;
  uint32_t rc     = (new_cw >> 10) & 3u;
  if (rc != old_rc) {
    uint32_t rmode = ((rc & 1u) << 1) | (rc >> 1);
    uint64_t fpcr  = 0;
    asm volatile("mrs %0, fpcr" : "=r"(fpcr));
    uint64_t target = (fpcr & ~(3ull << 22)) | (uint64_t(rmode) << 22);
    if (target != fpcr) asm volatile("msr fpcr, %0" :: "r"(target));
  }
  return uint32_t(int32_t(int16_t(old_cw)));
}
struct SphereAabbI16 {
  int32_t lo_x, hi_x, lo_y, hi_y, lo_z, hi_z;
  static inline SphereAabbI16 from(float cx, float cy, float cz, float r) {
    return {
      int32_t((cx - r) * 128.0f) - 2, int32_t((cx + r) * 128.0f) + 2,
      int32_t((cy - r) * 128.0f) - 2, int32_t((cy + r) * 128.0f) + 2,
      int32_t((cz - r) * 128.0f) - 2, int32_t((cz + r) * 128.0f) + 2,
    };
  }
};
static inline bool sphere_tri_hit_core_box(float cx, float cy, float cz, float r, const SphereAabbI16& bb, const int16_t* verts, const uint16_t* tri, const int16_t* pl) {
  constexpr float kInv4096 = 1.0f / 4096.0f;
  constexpr float kInv128  = 1.0f / 128.0f;
  float nx = float(pl[0]) * kInv4096, ny = float(pl[1]) * kInv4096, nz = float(pl[2]) * kInv4096;
  float d  = float(pl[3]) * kInv128;
  float plane_dist = ((nx * cx + nz * cz) + ny * cy) - d;
  float abs_dist = fabsf(plane_dist);
  if (abs_dist > r) return false;
  const int16_t* p0 = verts + uint32_t(tri[0]) * 3;
  const int16_t* p1 = verts + uint32_t(tri[1]) * 3;
  const int16_t* p2 = verts + uint32_t(tri[2]) * 3;
  // Conservative integer AABB reject in 1/128-unit space before float conversion / sqrtf.
  if ((p0[0] < bb.lo_x && p1[0] < bb.lo_x && p2[0] < bb.lo_x) || (p0[0] > bb.hi_x && p1[0] > bb.hi_x && p2[0] > bb.hi_x)) return false;
  if ((p0[1] < bb.lo_y && p1[1] < bb.lo_y && p2[1] < bb.lo_y) || (p0[1] > bb.hi_y && p1[1] > bb.hi_y && p2[1] > bb.hi_y)) return false;
  if ((p0[2] < bb.lo_z && p1[2] < bb.lo_z && p2[2] < bb.lo_z) || (p0[2] > bb.hi_z && p1[2] > bb.hi_z && p2[2] > bb.hi_z)) return false;
  float v0x = float(p0[0]) * kInv128, v0y = float(p0[1]) * kInv128, v0z = float(p0[2]) * kInv128;
  float v1x = float(p1[0]) * kInv128, v1y = float(p1[1]) * kInv128, v1z = float(p1[2]) * kInv128;
  float v2x = float(p2[0]) * kInv128, v2y = float(p2[1]) * kInv128, v2z = float(p2[2]) * kInv128;

  // Exact match of ft_TestSphereTriangle local 2D frame + Voronoi region test.
  float e1x = v1x - v0x, e1y = v1y - v0y, e1z = v1z - v0z;
  float len1 = sqrtf((e1z * e1z + e1y * e1y) + e1x * e1x);
  if (len1 <= 0.0f) return false;
  float inv1 = 1.0f / len1;
  float axx = e1x * inv1, axy = e1y * inv1, axz = e1z * inv1;
  float ayx = nz * axy - axz * ny;
  float ayy = axz * nx - nz * axx;
  float ayz = axx * ny - nx * axy;

  float r2x = v2x - v0x, r2y = v2y - v0y, r2z = v2z - v0z;
  float u2 = (r2y * axy + r2x * axx) + r2z * axz;
  float w2 = (r2x * ayx + r2z * ayz) + r2y * ayy;

  float rcx = cx - v0x, rcy = cy - v0y, rcz = cz - v0z;
  float uc = (rcx * axx + rcz * axz) + rcy * axy;
  float wc = (rcx * ayx + rcz * ayz) + rcy * ayy;

  int inside = 0;
  bool in0 = false, in1 = false;
  float c0 = wc * len1;
  if (c0 >= 0.0f) { inside++; in0 = true; }
  float c1 = uc * w2 - wc * u2;
  if (c1 >= 0.0f) { inside++; in1 = true; }
  float e2u = u2 - len1, e2w = w2;
  float p2u = uc - len1, p2w = wc;
  float c2 = e2u * p2w - p2u * e2w;
  if (c2 >= 0.0f) { inside++; }

  float dist;
  switch (inside) {
    case 0:
      return false;
    case 1:
      if (in0)      dist = v3_dist(cx, cy, cz, v2x, v2y, v2z);
      else if (in1) dist = v3_dist(cx, cy, cz, v1x, v1y, v1z);
      else          dist = v3_dist(cx, cy, cz, v0x, v0y, v0z);
      break;
    case 2: {
      float d2d;
      if (!in0) {
        float l2 = len1 * len1;
        float t = (uc * len1) / l2;
        if (t <= 0.0f)      dist = v3_dist(cx, cy, cz, v0x, v0y, v0z);
        else if (t >= 1.0f) dist = v3_dist(cx, cy, cz, v1x, v1y, v1z);
        else { d2d = c0 / len1; dist = sqrtf(d2d * d2d + plane_dist * plane_dist); }
      } else if (!in1) {
        float l2 = w2 * w2 + u2 * u2;
        float t = (wc * w2 + uc * u2) / l2;
        if (t <= 0.0f)      dist = v3_dist(cx, cy, cz, v0x, v0y, v0z);
        else if (t >= 1.0f) dist = v3_dist(cx, cy, cz, v2x, v2y, v2z);
        else { d2d = (uc * w2 - wc * u2) / sqrtf(l2); dist = sqrtf(d2d * d2d + plane_dist * plane_dist); }
      } else {
        float l2 = e2w * e2w + e2u * e2u;
        float t = (p2u * e2u + p2w * e2w) / l2;
        if (t <= 0.0f)      dist = v3_dist(cx, cy, cz, v1x, v1y, v1z);
        else if (t >= 1.0f) dist = v3_dist(cx, cy, cz, v2x, v2y, v2z);
        else { d2d = (p2w * e2u - p2u * e2w) / sqrtf(l2); dist = sqrtf(d2d * d2d + plane_dist * plane_dist); }
      }
      break;
    }
    case 3:
    default:
      dist = abs_dist;
      break;
  }
  return dist < r;
}
static inline bool sphere_tri_hit_core(float cx, float cy, float cz, float r, const int16_t* verts, const uint16_t* tri, const int16_t* pl) {
  return sphere_tri_hit_core_box(cx, cy, cz, r, SphereAabbI16::from(cx, cy, cz, r), verts, tri, pl);
}

static inline bool line_tri_hit_core(float sx, float sy, float sz, float ex, float ey, float ez,
                                     float dx, float dy, float dz,
                                     const int16_t* verts, const uint16_t* tri, const uint8_t* plane_b) {
  constexpr float kInv4096 = 1.0f / 4096.0f;
  constexpr float kInv128  = 1.0f / 128.0f;
  const int16_t* pl = reinterpret_cast<const int16_t*>(plane_b);
  float nx = float(pl[0]) * kInv4096, ny = float(pl[1]) * kInv4096, nz = float(pl[2]) * kInv4096;
  float d  = float(pl[3]) * kInv128;
  float d0 = ((nx * sx + ny * sy) + nz * sz) - d;
  float d1 = ((nz * ez + ny * ey) + nx * ex) - d;
  if (!(d1 * d0 <= 0.0f)) return false;
  float denom = (dz * nz + dy * ny) + dx * nx;
  if (denom == 0.0f) return false;
  float t = -d0 / denom;
  float hx = sx + dx * t, hy = sy + dy * t, hz = sz + dz * t;
  const int16_t* p0 = verts + uint32_t(tri[0]) * 3;
  const int16_t* p1 = verts + uint32_t(tri[1]) * 3;
  const int16_t* p2 = verts + uint32_t(tri[2]) * 3;
  uint8_t orient = plane_b[8];
  if (orient > 5) return false;
  float pu, pv, au, av, bu, bv, cu, cv;
  switch (orient) {
    case 0:
      pu = hy; pv = hz;
      au = float(p0[1]) * kInv128; av = float(p0[2]) * kInv128;
      bu = float(p1[1]) * kInv128; bv = float(p1[2]) * kInv128;
      cu = float(p2[1]) * kInv128; cv = float(p2[2]) * kInv128;
      break;
    case 1:
      pu = hy; pv = hz;
      au = float(p0[1]) * kInv128; av = float(p0[2]) * kInv128;
      bu = float(p2[1]) * kInv128; bv = float(p2[2]) * kInv128;
      cu = float(p1[1]) * kInv128; cv = float(p1[2]) * kInv128;
      break;
    case 2:
      pu = hz; pv = hx;
      au = float(p0[2]) * kInv128; av = float(p0[0]) * kInv128;
      bu = float(p1[2]) * kInv128; bv = float(p1[0]) * kInv128;
      cu = float(p2[2]) * kInv128; cv = float(p2[0]) * kInv128;
      break;
    case 3:
      pu = hz; pv = hx;
      au = float(p0[2]) * kInv128; av = float(p0[0]) * kInv128;
      bu = float(p2[2]) * kInv128; bv = float(p2[0]) * kInv128;
      cu = float(p1[2]) * kInv128; cv = float(p1[0]) * kInv128;
      break;
    case 4:
      pu = hx; pv = hy;
      au = float(p0[0]) * kInv128; av = float(p0[1]) * kInv128;
      bu = float(p1[0]) * kInv128; bv = float(p1[1]) * kInv128;
      cu = float(p2[0]) * kInv128; cv = float(p2[1]) * kInv128;
      break;
    case 5:
    default:
      pu = hx; pv = hy;
      au = float(p0[0]) * kInv128; av = float(p0[1]) * kInv128;
      bu = float(p2[0]) * kInv128; bv = float(p2[1]) * kInv128;
      cu = float(p1[0]) * kInv128; cv = float(p1[1]) * kInv128;
      break;
  }
  if (((cv - av) * (pu - au) - (cu - au) * (pv - av)) < 0.0f) return false;
  if (((pu - au) * (bv - av) - (pv - av) * (bu - au)) > 0.0f) return false;
  if (((bv - cv) * (pu - cu) - (pv - cv) * (bu - cu)) < 0.0f) return false;
  return true;
}

static uint32_t ft_LineTriLoop(Ctx* c, uint8_t* base) {
  uint32_t col_data = ft_arg(c, base, 0);
  uint32_t orig_esp = c->r[4] + 8;
  int32_t i; memcpy(&i, base + orig_esp + 0x14, 4);
  i = int16_t(i);
  int16_t end_i; memcpy(&end_i, base + col_data + 4, 2);
  if (i >= end_i) return 0u;
  uint32_t verts_p, tris_p, planes_p;
  memcpy(&verts_p, base + col_data + 0x14, 4);
  memcpy(&tris_p,  base + col_data + 0x18, 4);
  memcpy(&planes_p, base + col_data + 0x1c, 4);
  if (verts_p < 0x10000 || tris_p < 0x10000 || planes_p < 0x10000) return 0u;
  const float* ln = reinterpret_cast<const float*>(base + orig_esp + 0x38);
  float sx = ln[0], sy = ln[1], sz = ln[2], ex = ln[4], ey = ln[5], ez = ln[6];
  float dx = ex - sx, dy = ey - sy, dz = ez - sz;
  const int16_t* verts = reinterpret_cast<const int16_t*>(base + verts_p);
  const uint8_t* tris = base + tris_p;
  const uint8_t* planes = base + planes_p;
  const uint8_t* surf_base = base + 0xb79538u + 0x94u;
  for (; i < end_i; i++) {
    uint32_t surf = tris[uint32_t(i) * 8 + 6];
    uint32_t sflags; memcpy(&sflags, surf_base + surf * 12, 4);
    if (!((sflags >> 19) & 1u)) continue;
    const uint16_t* tri = reinterpret_cast<const uint16_t*>(tris + uint32_t(i) * 8);
    if (line_tri_hit_core(sx, sy, sz, ex, ey, ez, dx, dy, dz, verts, tri, planes + uint32_t(i) * 10)) {
      memcpy(base + orig_esp + 0x14, &i, 4);
      return 1u;
    }
  }
  memcpy(base + orig_esp + 0x14, &i, 4);
  return 0u;
}

static inline uint32_t sphere_plane_mask4(float cxs, float cys, float czs, float r, const uint8_t* planes_4) {
  const int16_t* p0 = reinterpret_cast<const int16_t*>(planes_4 + 0);
  const int16_t* p1 = reinterpret_cast<const int16_t*>(planes_4 + 10);
  const int16_t* p2 = reinterpret_cast<const int16_t*>(planes_4 + 20);
  const int16_t* p3 = reinterpret_cast<const int16_t*>(planes_4 + 30);
  constexpr float kInv128 = 1.0f / 128.0f;
  float32x4_t nx = {float(p0[0]), float(p1[0]), float(p2[0]), float(p3[0])};
  float32x4_t ny = {float(p0[1]), float(p1[1]), float(p2[1]), float(p3[1])};
  float32x4_t nz = {float(p0[2]), float(p1[2]), float(p2[2]), float(p3[2])};
  float32x4_t d  = {float(p0[3]), float(p1[3]), float(p2[3]), float(p3[3])};
  float32x4_t acc = vmulq_n_f32(nx, cxs);
  acc = vmlaq_n_f32(acc, ny, cys);
  acc = vmlaq_n_f32(acc, nz, czs);
  float32x4_t dist = vsubq_f32(acc, vmulq_n_f32(d, kInv128));
  uint32x4_t m = vcleq_f32(vabsq_f32(dist), vdupq_n_f32(r));
  uint32_t bits = 0;
  if (vgetq_lane_u32(m, 0)) bits |= 1u;
  if (vgetq_lane_u32(m, 1)) bits |= 2u;
  if (vgetq_lane_u32(m, 2)) bits |= 4u;
  if (vgetq_lane_u32(m, 3)) bits |= 8u;
  return bits;
}

static uint32_t ft_TestSphereBox(Ctx* c, uint8_t* base) {
  uint32_t sp_p = ft_arg(c, base, 0), bx_p = ft_arg(c, base, 1);
  if (sp_p < 0x10000 || bx_p < 0x10000) return 0u;
  const float* s = reinterpret_cast<const float*>(base + sp_p);
  const float* b = reinterpret_cast<const float*>(base + bx_p);
  float cx = s[0], cy = s[1], cz = s[2], r = s[3];
  return (cx + r >= b[0] && cx - r <= b[3] &&
          cy + r >= b[1] && cy - r <= b[4] &&
          cz + r >= b[2] && cz - r <= b[5]) ? 1u : 0u;
}

static uint32_t ft_HoodlumLineTriLoop(Ctx* c, uint8_t* base) {
  int32_t i = int32_t(ft_arg(c, base, 0));
  uint32_t col_data = ft_arg(c, base, 1);
  uint32_t orig_esp = c->r[4] + 12;
  int16_t end_i; memcpy(&end_i, base + col_data + 4, 2);
  if (i >= end_i) return 0u;
  uint32_t verts_p, tris_p, planes_p;
  memcpy(&verts_p,  base + col_data + 0x14, 4);
  memcpy(&tris_p,   base + col_data + 0x18, 4);
  memcpy(&planes_p, base + col_data + 0x1c, 4);
  if (verts_p < 0x10000 || tris_p < 0x10000 || planes_p < 0x10000) return 0u;
  const uint8_t chk_b12 = base[orig_esp + 0x54];
  const uint8_t chk_b13 = base[orig_esp + 0x58];
  const float* ln = reinterpret_cast<const float*>(base + orig_esp + 0x24);
  float sx = ln[0], sy = ln[1], sz = ln[2], ex = ln[4], ey = ln[5], ez = ln[6];
  float dx = ex - sx, dy = ey - sy, dz = ez - sz;
  constexpr float kInv4096 = 1.0f / 4096.0f;
  float sxs = sx * kInv4096, sys = sy * kInv4096, szs = sz * kInv4096;
  float exs = ex * kInv4096, eys = ey * kInv4096, ezs = ez * kInv4096;
  const int16_t* verts = reinterpret_cast<const int16_t*>(base + verts_p);
  const uint8_t* tris = base + tris_p;
  const uint8_t* planes = base + planes_p;
  const uint8_t* surf_base = base + 0xb79538u + 0x94u;
  constexpr float kInv128 = 1.0f / 128.0f;
  for (; i + 4 <= end_i; i += 4) {
    const uint8_t* pb = planes + uint32_t(i) * 10;
    const int16_t* p0 = reinterpret_cast<const int16_t*>(pb + 0);
    const int16_t* p1 = reinterpret_cast<const int16_t*>(pb + 10);
    const int16_t* p2 = reinterpret_cast<const int16_t*>(pb + 20);
    const int16_t* p3 = reinterpret_cast<const int16_t*>(pb + 30);
    float32x4_t nx = {float(p0[0]), float(p1[0]), float(p2[0]), float(p3[0])};
    float32x4_t ny = {float(p0[1]), float(p1[1]), float(p2[1]), float(p3[1])};
    float32x4_t nz = {float(p0[2]), float(p1[2]), float(p2[2]), float(p3[2])};
    float32x4_t d  = vmulq_n_f32((float32x4_t){float(p0[3]), float(p1[3]), float(p2[3]), float(p3[3])}, kInv128);
    float32x4_t d0 = vsubq_f32(vmlaq_n_f32(vmlaq_n_f32(vmulq_n_f32(nx, sxs), ny, sys), nz, szs), d);
    float32x4_t d1 = vsubq_f32(vmlaq_n_f32(vmlaq_n_f32(vmulq_n_f32(nx, exs), ny, eys), nz, ezs), d);
    uint32x4_t m = vcleq_f32(vmulq_f32(d0, d1), vdupq_n_f32(0.0f));
    uint64x2_t m64 = vreinterpretq_u64_u32(m);
    if ((vgetq_lane_u64(m64, 0) | vgetq_lane_u64(m64, 1)) == 0) continue;
    uint32_t lane[4]; vst1q_u32(lane, m);
    for (int k = 0; k < 4; k++) {
      if (!lane[k]) continue;
      int32_t idx = i + k;
      if (chk_b12 || chk_b13) {
        uint32_t surf = tris[uint32_t(idx) * 8 + 6];
        uint32_t sflags; memcpy(&sflags, surf_base + surf * 12, 4);
        if (chk_b12 && ((sflags >> 12) & 1u)) continue;
        if (chk_b13 && ((sflags >> 13) & 1u)) continue;
      }
      if (line_tri_hit_core(sx, sy, sz, ex, ey, ez, dx, dy, dz, verts,
                            reinterpret_cast<const uint16_t*>(tris + uint32_t(idx) * 8), planes + uint32_t(idx) * 10))
        return 1u;
    }
  }
  for (; i < end_i; i++) {
    if (chk_b12 || chk_b13) {
      uint32_t surf = tris[uint32_t(i) * 8 + 6];
      uint32_t sflags; memcpy(&sflags, surf_base + surf * 12, 4);
      if (chk_b12 && ((sflags >> 12) & 1u)) continue;
      if (chk_b13 && ((sflags >> 13) & 1u)) continue;
    }
    if (line_tri_hit_core(sx, sy, sz, ex, ey, ez, dx, dy, dz, verts,
                          reinterpret_cast<const uint16_t*>(tris + uint32_t(i) * 8), planes + uint32_t(i) * 10))
      return 1u;
  }
  return 0u;
}

static uint32_t ft_SphereTriLoopRange(Ctx* c, uint8_t* base) {
  uint32_t node_p = ft_arg(c, base, 0);
  uint32_t col_data = ft_arg(c, base, 1);
  uint32_t orig_esp = c->r[4] + 12;
  int16_t start_i, end_i;
  memcpy(&start_i, base + node_p + 0x18, 2);
  memcpy(&end_i,   base + node_p + 0x1a, 2);
  if (start_i > end_i) return 0u;
  int32_t out_cnt; memcpy(&out_cnt, base + orig_esp + 0x44, 4);
  if (out_cnt >= 0x257) return 0u;
  uint32_t verts_p, tris_p, planes_p;
  memcpy(&verts_p, base + col_data + 0x14, 4);
  memcpy(&tris_p,  base + col_data + 0x18, 4);
  memcpy(&planes_p, base + col_data + 0x1c, 4);
  const float* sp = reinterpret_cast<const float*>(base + orig_esp + 0x58);
  float cx = sp[0], cy = sp[1], cz = sp[2], r = sp[3];
  constexpr float kInv4096 = 1.0f / 4096.0f;
  float cxs = cx * kInv4096, cys = cy * kInv4096, czs = cz * kInv4096;
  const int16_t* verts = reinterpret_cast<const int16_t*>(base + verts_p);
  const uint8_t* tris = base + tris_p;
  const uint8_t* planes = base + planes_p;
  int32_t* out_arr = reinterpret_cast<int32_t*>(base + 0x9666e0u);
  const SphereAabbI16 bb = SphereAabbI16::from(cx, cy, cz, r);
  int32_t i = start_i;
  for (; i + 4 <= end_i + 1; i += 4) {
    uint32_t mask = sphere_plane_mask4(cxs, cys, czs, r, planes + uint32_t(i) * 10);
    while (mask) {
      int k = __builtin_ctz(mask); mask &= mask - 1;
      int32_t idx = i + k;
      if (sphere_tri_hit_core_box(cx, cy, cz, r, bb, verts, reinterpret_cast<const uint16_t*>(tris + uint32_t(idx) * 8), reinterpret_cast<const int16_t*>(planes + uint32_t(idx) * 10))) {
        out_arr[out_cnt++] = idx;
        if (out_cnt >= 0x257) { memcpy(base + orig_esp + 0x44, &out_cnt, 4); return 0u; }
      }
    }
  }
  for (; i <= end_i; i++) {
    const uint16_t* tri = reinterpret_cast<const uint16_t*>(tris + uint32_t(i) * 8);
    const int16_t* pl = reinterpret_cast<const int16_t*>(planes + uint32_t(i) * 10);
    if (sphere_tri_hit_core_box(cx, cy, cz, r, bb, verts, tri, pl)) {
      out_arr[out_cnt++] = i;
      if (out_cnt >= 0x257) break;
    }
  }
  memcpy(base + orig_esp + 0x44, &out_cnt, 4);
  return 0u;
}

static uint32_t ft_SphereTriLoopAll(Ctx* c, uint8_t* base) {
  int32_t start_i = int32_t(ft_arg(c, base, 0));
  uint32_t col_data = ft_arg(c, base, 1);
  uint32_t orig_esp = c->r[4] + 12;
  int16_t end_i; memcpy(&end_i, base + col_data + 4, 2);
  int32_t out_cnt; memcpy(&out_cnt, base + orig_esp + 0x44, 4);
  if (start_i >= end_i || out_cnt >= 0x257) return uint32_t(out_cnt);
  uint32_t verts_p, tris_p, planes_p;
  memcpy(&verts_p, base + col_data + 0x14, 4);
  memcpy(&tris_p,  base + col_data + 0x18, 4);
  memcpy(&planes_p, base + col_data + 0x1c, 4);
  const float* sp = reinterpret_cast<const float*>(base + orig_esp + 0x58);
  float cx = sp[0], cy = sp[1], cz = sp[2], r = sp[3];
  constexpr float kInv4096 = 1.0f / 4096.0f;
  float cxs = cx * kInv4096, cys = cy * kInv4096, czs = cz * kInv4096;
  const int16_t* verts = reinterpret_cast<const int16_t*>(base + verts_p);
  const uint8_t* tris = base + tris_p;
  const uint8_t* planes = base + planes_p;
  int32_t* out_arr = reinterpret_cast<int32_t*>(base + 0x9666e0u);
  const SphereAabbI16 bb = SphereAabbI16::from(cx, cy, cz, r);
  int32_t i = start_i;
  for (; i + 4 <= end_i; i += 4) {
    uint32_t mask = sphere_plane_mask4(cxs, cys, czs, r, planes + uint32_t(i) * 10);
    while (mask) {
      int k = __builtin_ctz(mask); mask &= mask - 1;
      int32_t idx = i + k;
      if (sphere_tri_hit_core_box(cx, cy, cz, r, bb, verts, reinterpret_cast<const uint16_t*>(tris + uint32_t(idx) * 8), reinterpret_cast<const int16_t*>(planes + uint32_t(idx) * 10))) {
        out_arr[out_cnt++] = idx;
        if (out_cnt >= 0x257) { memcpy(base + orig_esp + 0x44, &out_cnt, 4); return uint32_t(out_cnt); }
      }
    }
  }
  for (; i < end_i; i++) {
    const uint16_t* tri = reinterpret_cast<const uint16_t*>(tris + uint32_t(i) * 8);
    const int16_t* pl = reinterpret_cast<const int16_t*>(planes + uint32_t(i) * 10);
    if (sphere_tri_hit_core_box(cx, cy, cz, r, bb, verts, tri, pl)) {
      out_arr[out_cnt++] = i;
      if (out_cnt >= 0x257) break;
    }
  }
  memcpy(base + orig_esp + 0x44, &out_cnt, 4);
  return uint32_t(out_cnt);
}

static uint32_t ft_SphereTriLoopBoolRange(Ctx* c, uint8_t* base) {
  int32_t start_i = int32_t(ft_arg(c, base, 0));
  uint32_t node_p = ft_arg(c, base, 1);
  uint32_t orig_esp = c->r[4] + 12;
  int16_t end_i; memcpy(&end_i, base + node_p + 0x1a, 2);
  if (start_i > end_i) return 0u;
  uint32_t tris_p, planes_p, verts_p;
  memcpy(&tris_p,   base + orig_esp + 0x18, 4);
  memcpy(&planes_p, base + orig_esp + 0x1c, 4);
  memcpy(&verts_p,  base + orig_esp + 0x20, 4);
  const float* sp = reinterpret_cast<const float*>(base + orig_esp + 0x28);
  float cx = sp[0], cy = sp[1], cz = sp[2], r = sp[3];
  constexpr float kInv4096 = 1.0f / 4096.0f;
  float cxs = cx * kInv4096, cys = cy * kInv4096, czs = cz * kInv4096;
  const int16_t* verts = reinterpret_cast<const int16_t*>(base + verts_p);
  const uint8_t* tris = base + tris_p;
  const uint8_t* planes = base + planes_p;
  const SphereAabbI16 bb = SphereAabbI16::from(cx, cy, cz, r);
  int32_t i = start_i;
  for (; i + 4 <= end_i + 1; i += 4) {
    uint32_t mask = sphere_plane_mask4(cxs, cys, czs, r, planes + uint32_t(i) * 10);
    while (mask) {
      int k = __builtin_ctz(mask); mask &= mask - 1;
      int32_t idx = i + k;
      if (sphere_tri_hit_core_box(cx, cy, cz, r, bb, verts, reinterpret_cast<const uint16_t*>(tris + uint32_t(idx) * 8), reinterpret_cast<const int16_t*>(planes + uint32_t(idx) * 10)))
        return 1u;
    }
  }
  for (; i <= end_i; i++) {
    if (sphere_tri_hit_core_box(cx, cy, cz, r, bb, verts, reinterpret_cast<const uint16_t*>(tris + uint32_t(i) * 8), reinterpret_cast<const int16_t*>(planes + uint32_t(i) * 10)))
      return 1u;
  }
  return 0u;
}

static uint32_t ft_SphereTriLoopBoolAll(Ctx* c, uint8_t* base) {
  uint32_t planes_p = ft_arg(c, base, 0);
  uint32_t tris_p   = ft_arg(c, base, 1);
  uint32_t verts_p  = ft_arg(c, base, 2);
  int32_t cnt       = int32_t(ft_arg(c, base, 3));
  uint32_t orig_esp = c->r[4] + 20;
  if (cnt <= 0) return 0u;
  const float* sp = reinterpret_cast<const float*>(base + orig_esp + 0x28);
  float cx = sp[0], cy = sp[1], cz = sp[2], r = sp[3];
  constexpr float kInv4096 = 1.0f / 4096.0f;
  float cxs = cx * kInv4096, cys = cy * kInv4096, czs = cz * kInv4096;
  const int16_t* verts = reinterpret_cast<const int16_t*>(base + verts_p);
  const uint8_t* tris = base + tris_p;
  const uint8_t* planes = base + planes_p;
  const SphereAabbI16 bb = SphereAabbI16::from(cx, cy, cz, r);
  int32_t i = 0;
  for (; i + 4 <= cnt; i += 4) {
    uint32_t mask = sphere_plane_mask4(cxs, cys, czs, r, planes + uint32_t(i) * 10);
    while (mask) {
      int k = __builtin_ctz(mask); mask &= mask - 1;
      int32_t idx = i + k;
      if (sphere_tri_hit_core_box(cx, cy, cz, r, bb, verts, reinterpret_cast<const uint16_t*>(tris + uint32_t(idx) * 8), reinterpret_cast<const int16_t*>(planes + uint32_t(idx) * 10)))
        return 1u;
    }
  }
  for (; i < cnt; i++) {
    if (sphere_tri_hit_core_box(cx, cy, cz, r, bb, verts, reinterpret_cast<const uint16_t*>(tris + uint32_t(i) * 8), reinterpret_cast<const int16_t*>(planes + uint32_t(i) * 10)))
      return 1u;
  }
  return 0u;
}

static uint32_t ft_TestLineTriangle(Ctx* c, uint8_t* base) {
  uint32_t line_p  = ft_arg(c, base, 0);
  uint32_t verts_p = ft_arg(c, base, 1);
  uint32_t tri_p   = ft_arg(c, base, 2);
  uint32_t plane_p = ft_arg(c, base, 3);
  if (line_p < 0x10000 || verts_p < 0x10000 || tri_p < 0x10000 || plane_p < 0x10000) return 0u;
  constexpr float kInv4096 = 1.0f / 4096.0f;
  constexpr float kInv128  = 1.0f / 128.0f;
  const int16_t* pl = reinterpret_cast<const int16_t*>(base + plane_p);
  const float* ln = reinterpret_cast<const float*>(base + line_p);
  float nx = float(pl[0]) * kInv4096;
  float ny = float(pl[1]) * kInv4096;
  float nz = float(pl[2]) * kInv4096;
  float d  = float(pl[3]) * kInv128;
  float sx = ln[0], sy = ln[1], sz = ln[2];
  float ex = ln[4], ey = ln[5], ez = ln[6];
  float d0 = ((nx * sx + ny * sy) + nz * sz) - d;
  float d1 = ((nz * ez + ny * ey) + nx * ex) - d;
  if (!(d1 * d0 <= 0.0f)) return 0u;

  float dx = ex - sx, dy = ey - sy, dz = ez - sz;
  float denom = (dz * nz + dy * ny) + dx * nx;
  if (denom == 0.0f) return 0u;
  float t = -d0 / denom;
  float hx = sx + dx * t;
  float hy = sy + dy * t;
  float hz = sz + dz * t;

  const uint16_t* tri = reinterpret_cast<const uint16_t*>(base + tri_p);
  const int16_t* verts = reinterpret_cast<const int16_t*>(base + verts_p);
  const int16_t* p0 = verts + uint32_t(tri[0]) * 3;
  const int16_t* p1 = verts + uint32_t(tri[1]) * 3;
  const int16_t* p2 = verts + uint32_t(tri[2]) * 3;
  uint8_t orient = base[plane_p + 8];
  if (orient > 5) return 0u;

  float pu, pv, au, av, bu, bv, cu, cv;
  switch (orient) {
    case 0:
      pu = hy; pv = hz;
      au = float(p0[1]) * kInv128; av = float(p0[2]) * kInv128;
      bu = float(p1[1]) * kInv128; bv = float(p1[2]) * kInv128;
      cu = float(p2[1]) * kInv128; cv = float(p2[2]) * kInv128;
      break;
    case 1:
      pu = hy; pv = hz;
      au = float(p0[1]) * kInv128; av = float(p0[2]) * kInv128;
      bu = float(p2[1]) * kInv128; bv = float(p2[2]) * kInv128;
      cu = float(p1[1]) * kInv128; cv = float(p1[2]) * kInv128;
      break;
    case 2:
      pu = hz; pv = hx;
      au = float(p0[2]) * kInv128; av = float(p0[0]) * kInv128;
      bu = float(p1[2]) * kInv128; bv = float(p1[0]) * kInv128;
      cu = float(p2[2]) * kInv128; cv = float(p2[0]) * kInv128;
      break;
    case 3:
      pu = hz; pv = hx;
      au = float(p0[2]) * kInv128; av = float(p0[0]) * kInv128;
      bu = float(p2[2]) * kInv128; bv = float(p2[0]) * kInv128;
      cu = float(p1[2]) * kInv128; cv = float(p1[0]) * kInv128;
      break;
    case 4:
      pu = hx; pv = hy;
      au = float(p0[0]) * kInv128; av = float(p0[1]) * kInv128;
      bu = float(p1[0]) * kInv128; bv = float(p1[1]) * kInv128;
      cu = float(p2[0]) * kInv128; cv = float(p2[1]) * kInv128;
      break;
    case 5:
    default:
      pu = hx; pv = hy;
      au = float(p0[0]) * kInv128; av = float(p0[1]) * kInv128;
      bu = float(p2[0]) * kInv128; bv = float(p2[1]) * kInv128;
      cu = float(p1[0]) * kInv128; cv = float(p1[1]) * kInv128;
      break;
  }
  if (((cv - av) * (pu - au) - (cu - au) * (pv - av)) < 0.0f) return 0u;
  if (((pu - au) * (bv - av) - (pv - av) * (bu - au)) > 0.0f) return 0u;
  if (((bv - cv) * (pu - cu) - (pv - cv) * (bu - cu)) < 0.0f) return 0u;
  return 1u;
}
static uint32_t ft_EntityGetIsTouching(Ctx* c, uint8_t* base) {
  uint32_t ent = c->r[1];   // ECX
  uint32_t centre_p = ft_arg(c, base, 0);
  if (ent < 0x10000 || centre_p < 0x10000) return 0u;
  uint32_t radius_bits = ft_arg(c, base, 1);
  float radius; memcpy(&radius, &radius_bits, 4);
  int16_t mid; memcpy(&mid, base + ent + 0x22, 2);
  uint32_t model; memcpy(&model, base + 0xa9b0c8u + uint32_t(int32_t(mid) * 4), 4);
  if (model < 0x10000) return 0u;
  uint32_t col; memcpy(&col, base + model + 0x14, 4);
  if (col < 0x10000) return 0u;
  const float* boff = reinterpret_cast<const float*>(base + col + 0x18);
  float vx = boff[0], vy = boff[1], vz = boff[2];
  float col_r; memcpy(&col_r, base + col + 0x24, 4);
  float wx, wy, wz;
  uint32_t mp; memcpy(&mp, base + ent + 0x14, 4);
  if (mp > 0x10000) {
    const float* m = reinterpret_cast<const float*>(base + mp);
    wx = (m[8]  * vz + m[4] * vy) + m[0] * vx + m[12];
    wy = (m[9]  * vz + m[5] * vy) + m[1] * vx + m[13];
    wz = (m[10] * vz + m[6] * vy) + m[2] * vx + m[14];
  } else {
    const float* pl = reinterpret_cast<const float*>(base + ent + 4);
    float cs = cosf(pl[3]), sn = sinf(pl[3]);
    wx = (cs * vx - sn * vy) + pl[0];
    wy = (cs * vy + sn * vx) + pl[1];
    wz = vz + pl[2];
  }
  const float* ct = reinterpret_cast<const float*>(base + centre_p);
  float dx = wx - ct[0], dy = wy - ct[1], dz = wz - ct[2];
  float rsum = col_r + radius;
  return ((dz * dz + dy * dy + dx * dx) <= (rsum * rsum)) ? 1u : 0u;
}
static uint32_t ft_ShadowVolumeLoop(Ctx* c, uint8_t* base) {
  // Called via stub: push esi; push ebx; call thunk; add esp,8; jmp 0x7100ff
  // (fast_thunk only flushes r[0,1,4,5] to Ctx; reading live ebx/esi from stack avoids stale Ctx values!)
  uint32_t ext_off = ft_arg(c, base, 0);  // live EBX
  uint32_t mesh_p  = ft_arg(c, base, 1);  // live ESI
  uint32_t orig_esp = c->r[4] + 12;       // esp before `push esi; push ebx; call thunk`
  uint32_t arr_p; memcpy(&arr_p, base + orig_esp + 0x54, 4);
  if (arr_p < 0x10000) return 0u;
  c->r[5] = arr_p;   // EBP = arr_p (expected at 0x7100ff)
  uint32_t geom_p; memcpy(&geom_p, base + orig_esp + 0x68, 4);
  uint32_t verts_p; memcpy(&verts_p, base + orig_esp + 0x70, 4);
  if (geom_p < 0x10000 || verts_p < 0x10000 || mesh_p < 0x10000) return 0u;
  uint32_t tris_p; memcpy(&tris_p, base + geom_p + 0x2c, 4);
  if (tris_p < 0x10000) return 0u;
  int32_t tri_idx, tri_cnt;
  memcpy(&tri_idx, base + orig_esp + 0x24, 4);
  memcpy(&tri_cnt, base + orig_esp + 0x28, 4);
  if (tri_idx >= tri_cnt) return 0u;

  float lx, ly, lz, ex, ey, ez, elen;
  memcpy(&lx, base + orig_esp + 0xf8, 4);
  memcpy(&ly, base + orig_esp + 0x58, 4);
  memcpy(&lz, base + orig_esp + 0x6c, 4);
  memcpy(&ex, base + orig_esp + 0x2c, 4);
  memcpy(&ey, base + orig_esp + 0x30, 4);
  memcpy(&ez, base + orig_esp + 0x34, 4);
  memcpy(&elen, base + orig_esp + 0x1c, 4);
  float dx = ex * elen, dy = ey * elen, dz = ez * elen;

  int32_t cap, num;
  uint32_t out_p;
  memcpy(&cap, base + mesh_p + 0x08, 4);
  memcpy(&num, base + mesh_p + 0x0c, 4);
  memcpy(&out_p, base + mesh_p + 0x10, 4);
  if (out_p < 0x10000) return 0u;

  uint16_t* cnt_ptr = reinterpret_cast<uint16_t*>(base + orig_esp + 0x50);
  uint32_t* p = reinterpret_cast<uint32_t*>(base + arr_p);
  uint32_t n = *cnt_ptr;

  // O(1) tombstone-free backward-shift hash table packed into 8-byte slots (1 cache line / 8 probes).
  static constexpr uint32_t kHashSize = 2048;
  static constexpr uint32_t kHashMask = kHashSize - 1;
  struct EdgeSlot { uint32_t key; uint16_t idx, gen; };
  struct EdgeItem { uint32_t edge; uint16_t slot, pad; };
  static EdgeSlot ht[kHashSize];
  static EdgeItem list[kHashSize];
  static uint16_t cur_gen = 0;
  if (++cur_gen == 0) { memset(ht, 0, sizeof ht); cur_gen = 1; }
  uint16_t gen = cur_gen;
  auto h_insert_new = [&](uint32_t ckey, uint32_t orig_edge, uint16_t idx) {
    uint32_t slot = (ckey * 2654435761u) >> 21;
    while (ht[slot & kHashMask].gen == gen) slot++;
    slot &= kHashMask;
    ht[slot] = {ckey, idx, gen};
    list[idx] = {orig_edge, uint16_t(slot), 0};
  };
  bool use_hash = (n < 1024);
  if (use_hash) {
    for (uint32_t k = 0; k < n; k++) {
      uint32_t e = p[k];
      uint16_t a = uint16_t(e), b = uint16_t(e >> 16);
      uint32_t lo = a < b ? a : b, hi = a < b ? b : a;
      h_insert_new(lo | (hi << 16), e, uint16_t(k));
    }
  }
  auto flush_list = [&]() {
    for (uint32_t k = 0; k < n; k++) p[k] = list[k].edge;
  };
  auto toggle_one = [&](uint16_t a, uint16_t b) {
    uint32_t lo = a < b ? a : b, hi = a < b ? b : a;
    uint32_t ckey = lo | (hi << 16);
    uint32_t slot = ((ckey * 2654435761u) >> 21) & kHashMask;
    while (ht[slot].gen == gen) {
      if (ht[slot].key == ckey) {
        uint32_t idx = ht[slot].idx;
        // Backward-shift deletion keeps probe chains tombstone-free and O(1).
        uint32_t hole = slot;
        uint32_t cur = (hole + 1) & kHashMask;
        while (ht[cur].gen == gen) {
          uint32_t home = ((ht[cur].key * 2654435761u) >> 21) & kHashMask;
          if ((cur >= home) ? (hole < home || hole >= cur) : (hole < home && hole >= cur)) {
            cur = (cur + 1) & kHashMask;
            continue;
          }
          ht[hole] = ht[cur];
          list[ht[cur].idx].slot = uint16_t(hole);
          hole = cur;
          cur = (cur + 1) & kHashMask;
        }
        ht[hole].gen = 0;
        n--;
        if (idx != n) {
          EdgeItem moved = list[n];
          list[idx] = moved;
          ht[moved.slot].idx = uint16_t(idx);
        }
        return;
      }
      slot = (slot + 1) & kHashMask;
    }
    if (n < 1792) {
      uint32_t orig_edge = uint32_t(a) | (uint32_t(b) << 16);
      ht[slot] = {ckey, uint16_t(n), gen};
      list[n] = {orig_edge, uint16_t(slot), 0};
      n++;
    } else if (use_hash) {
      flush_list();
      use_hash = false;
      p[n++] = uint32_t(a) | (uint32_t(b) << 16);
    }
  };

  auto toggle_linear = [&](uint16_t a, uint16_t b) {
    uint32_t k1 = uint32_t(a) | (uint32_t(b) << 16);
    uint32_t k2 = uint32_t(b) | (uint32_t(a) << 16);
    for (uint32_t i = 0; i < n; i++) {
      if (p[i] == k1 || p[i] == k2) { if (n > 1) p[i] = p[n - 1]; n--; return; }
    }
    p[n++] = k1;
  };

  float* out = reinterpret_cast<float*>(base + out_p);
  const uint8_t* tris = base + tris_p;
  const uint8_t* verts = base + verts_p;
  const uint8_t* ext_verts = base + ext_off;

  for (int32_t i = tri_idx; i < tri_cnt; i++) {
    if (num + 3 >= cap) { tri_idx = i; break; }
    const uint16_t* t = reinterpret_cast<const uint16_t*>(tris + uint32_t(i) * 8);
    uint32_t i0 = t[0], i1 = t[1], i2 = t[2];
    const float* v0 = reinterpret_cast<const float*>(verts + i0 * 12);
    const float* v1 = reinterpret_cast<const float*>(verts + i1 * 12);
    const float* v2 = reinterpret_cast<const float*>(verts + i2 * 12);
    float e1x = v1[0] - v0[0], e1y = v1[1] - v0[1], e1z = v1[2] - v0[2];
    float e2x = v2[0] - v0[0], e2y = v2[1] - v0[1], e2z = v2[2] - v0[2];
    float nx = e2z * e1y - e2y * e1z;
    float ny = e2x * e1z - e2z * e1x;
    float nz = e2y * e1x - e2x * e1y;
    float dot = (nz * lz + ny * ly) + nx * lx;
    const float* ev0 = reinterpret_cast<const float*>(ext_verts + i0 * 12);
    const float* ev1 = reinterpret_cast<const float*>(ext_verts + i1 * 12);
    const float* ev2 = reinterpret_cast<const float*>(ext_verts + i2 * 12);
    if (dot >= 0.0f) {
      if (use_hash && n < 1024) {
        toggle_one(uint16_t(i0), uint16_t(i1));
        toggle_one(uint16_t(i1), uint16_t(i2));
        toggle_one(uint16_t(i2), uint16_t(i0));
      } else {
        if (use_hash) {
          flush_list();
          use_hash = false;
        }
        toggle_linear(uint16_t(i0), uint16_t(i1));
        toggle_linear(uint16_t(i1), uint16_t(i2));
        toggle_linear(uint16_t(i2), uint16_t(i0));
      }
      float* dst = out + num * 3;
      dst[0] = ev0[0]; dst[1] = ev0[1]; dst[2] = ev0[2];
      dst[3] = ev2[0]; dst[4] = ev2[1]; dst[5] = ev2[2];
      dst[6] = ev1[0]; dst[7] = ev1[1]; dst[8] = ev1[2];
      num += 3;
    } else {
      float* dst = out + num * 3;
      dst[0] = ev0[0] + dx; dst[1] = ev0[1] + dy; dst[2] = ev0[2] + dz;
      dst[3] = ev2[0] + dx; dst[4] = ev2[1] + dy; dst[5] = ev2[2] + dz;
      dst[6] = ev1[0] + dx; dst[7] = ev1[1] + dy; dst[8] = ev1[2] + dz;
      num += 3;
    }
    tri_idx = i + 1;
  }
  if (use_hash && n > 0) flush_list();
  *cnt_ptr = uint16_t(n);
  memcpy(base + mesh_p + 0x0c, &num, 4);
  memcpy(base + orig_esp + 0x24, &tri_idx, 4);
  return 0u;
}
static uint32_t ft_EdgeToggle3(Ctx* c, uint8_t* base) {
  uint32_t orig_esp = c->r[4] + 4;
  uint32_t arr; memcpy(&arr, base + orig_esp + 0x54, 4);
  if (arr < 0x10000) return 0;
  c->r[5] = arr;   // EBP = arr
  uint16_t* cnt = reinterpret_cast<uint16_t*>(base + orig_esp + 0x50);
  uint32_t* p = reinterpret_cast<uint32_t*>(base + arr);
  uint16_t v0, v1, v2;
  memcpy(&v0, base + orig_esp + 0x18, 2);
  memcpy(&v1, base + orig_esp + 0x14, 2);
  memcpy(&v2, base + orig_esp + 0x20, 2);
  uint32_t n = *cnt;
  auto toggle_one = [&](uint16_t a, uint16_t b) {
    uint32_t k1 = uint32_t(a) | (uint32_t(b) << 16);
    uint32_t k2 = uint32_t(b) | (uint32_t(a) << 16);
    uint32_t i = 0;
    uint32x4_t vk1 = vdupq_n_u32(k1), vk2 = vdupq_n_u32(k2);
    for (; i + 4 <= n; i += 4) {
      uint32x4_t v = vld1q_u32(p + i);
      uint32x4_t m = vorrq_u32(vceqq_u32(v, vk1), vceqq_u32(v, vk2));
      if (vmaxvq_u32(m)) {
        for (uint32_t j = 0; j < 4; j++) {
          uint32_t idx = i + j;
          if (p[idx] == k1 || p[idx] == k2) { if (n > 1) p[idx] = p[n - 1]; n--; return; }
        }
      }
    }
    for (; i < n; i++) {
      if (p[i] == k1 || p[i] == k2) { if (n > 1) p[i] = p[n - 1]; n--; return; }
    }
    p[n++] = k1;
  };
  toggle_one(v0, v2);
  toggle_one(v2, v1);
  toggle_one(v1, v0);
  *cnt = uint16_t(n);
  return 0;
}

// Native RenderWare x87 RwMatrixMultiply (gta_sa.exe 0x8572a0, cdecl dst, a, b; preserves eax/ecx/edx/ebx/esi/edi/ebp).
// Writes the 3x4 float payload (right, up, at, pos) leaving flags/padding untouched and matching original row order.
API("saif", RwMatrixMultiply, -3) {
  uint32_t orig_eax = rt.cpu().reg(UC_X86_REG_EAX);
  uint32_t dp = rt.arg(0), ap = rt.arg(1), bp = rt.arg(2);
  if (dp < 0x10000 || ap < 0x10000 || bp < 0x10000) return orig_eax;
  const float* a = reinterpret_cast<const float*>(rt.g.ptr(ap));
  const float* b = reinterpret_cast<const float*>(rt.g.ptr(bp));
  float* d = reinterpret_cast<float*>(rt.g.ptr(dp));
  float b00 = b[0], b01 = b[1], b02 = b[2];
  float b10 = b[4], b11 = b[5], b12 = b[6];
  float b20 = b[8], b21 = b[9], b22 = b[10];
  float b30 = b[12], b31 = b[13], b32 = b[14];
  float out[12];
  for (int r = 0; r < 3; r++) {
    float x = a[r * 4 + 0], y = a[r * 4 + 1], z = a[r * 4 + 2];
    out[r * 3 + 0] = x * b00 + y * b10 + z * b20;
    out[r * 3 + 1] = x * b01 + y * b11 + z * b21;
    out[r * 3 + 2] = x * b02 + y * b12 + z * b22;
  }
  {
    float x = a[12], y = a[13], z = a[14];
    out[9]  = x * b00 + y * b10 + z * b20 + b30;
    out[10] = x * b01 + y * b11 + z * b21 + b31;
    out[11] = x * b02 + y * b12 + z * b22 + b32;
  }
  d[0] = out[0];  d[1] = out[1];  d[2] = out[2];
  d[4] = out[3];  d[5] = out[4];  d[6] = out[5];
  d[8] = out[6];  d[9] = out[7];  d[10] = out[8];
  d[12] = out[9]; d[13] = out[10]; d[14] = out[11];
  return orig_eax;
});

// Native CVector operator*(const CMatrix& m, const CVector& v) (gta_sa.exe 0x59c890, cdecl out, m, v; returns out).
// Eliminates heavy x87 FPU JIT sequences in City Hall crowd/object transforms.
API("saif", CMatrixMulVec, -3) {
  uint32_t out_p = rt.arg(0), mp = rt.arg(1), vp = rt.arg(2);
  if (out_p < 0x10000 || mp < 0x10000 || vp < 0x10000) return out_p;
  const float* m = reinterpret_cast<const float*>(rt.g.ptr(mp));
  const float* v = reinterpret_cast<const float*>(rt.g.ptr(vp));
  float* out = reinterpret_cast<float*>(rt.g.ptr(out_p));
  float vx = v[0], vy = v[1], vz = v[2];
  float ox = (m[8]  * vz + m[4] * vy) + m[0] * vx + m[12];
  float oy = (m[9]  * vz + m[5] * vy) + m[1] * vx + m[13];
  float oz = (m[10] * vz + m[6] * vy) + m[2] * vx + m[14];
  out[0] = ox; out[1] = oy; out[2] = oz;
  return out_p;
});

// Native 3-edge shadow-silhouette toggle for CShadowVolume (gta_sa.exe 0x70fee9..0x70ff27).
// Collapses 3 back-to-back EdgeToggle JIT->C++ calls per front-facing triangle into 1 call with shared arr/cnt.
API("saif", EdgeToggle3, 0) {
  uint32_t orig_esp = rt.cpu().esp() + 4;   // caller esp before `call EdgeToggle3`
  uint32_t arr = rt.g.at<uint32_t>(orig_esp + 0x54);
  if (arr < 0x10000) return 0;
  rt.cpu().set_reg(UC_X86_REG_EBP, arr);
  uint16_t* cnt = reinterpret_cast<uint16_t*>(rt.g.ptr(orig_esp + 0x50));
  uint32_t* p = reinterpret_cast<uint32_t*>(rt.g.ptr(arr));
  uint16_t v0 = rt.g.at<uint16_t>(orig_esp + 0x18);
  uint16_t v1 = rt.g.at<uint16_t>(orig_esp + 0x14);
  uint16_t v2 = rt.g.at<uint16_t>(orig_esp + 0x20);
  uint32_t n = *cnt;
  auto toggle_one = [&](uint16_t a, uint16_t b) {
    uint32_t k1 = uint32_t(a) | (uint32_t(b) << 16);
    uint32_t k2 = uint32_t(b) | (uint32_t(a) << 16);
    uint32_t i = 0;
    uint32x4_t vk1 = vdupq_n_u32(k1), vk2 = vdupq_n_u32(k2);
    for (; i + 4 <= n; i += 4) {
      uint32x4_t v = vld1q_u32(p + i);
      uint32x4_t m = vorrq_u32(vceqq_u32(v, vk1), vceqq_u32(v, vk2));
      if (vmaxvq_u32(m)) {
        for (uint32_t j = 0; j < 4; j++) {
          uint32_t idx = i + j;
          if (p[idx] == k1 || p[idx] == k2) {
            if (n > 1) p[idx] = p[n - 1];
            n--;
            return;
          }
        }
      }
    }
    for (; i < n; i++) {
      if (p[i] == k1 || p[i] == k2) {
        if (n > 1) p[i] = p[n - 1];
        n--;
        return;
      }
    }
    p[n++] = k1;
  };
  toggle_one(v0, v2);
  toggle_one(v2, v1);
  toggle_one(v1, v0);
  *cnt = uint16_t(n);
  return 0;
});

// Native CSimpleTransform::operator*(const CVector&) (gta_sa.exe 0x54ece0, cdecl out, place, v).
API("saif", SimpleTransformMulVec, -3) {
  uint32_t out_p = rt.arg(0), pl_p = rt.arg(1), vp = rt.arg(2);
  if (out_p < 0x10000 || pl_p < 0x10000 || vp < 0x10000) return out_p;
  const float* pl = reinterpret_cast<const float*>(rt.g.ptr(pl_p));
  const float* v = reinterpret_cast<const float*>(rt.g.ptr(vp));
  float* out = reinterpret_cast<float*>(rt.g.ptr(out_p));
  float vx = v[0], vy = v[1], vz = v[2];
  float c = cosf(pl[3]), s = sinf(pl[3]);
  out[0] = (c * vx - s * vy) + pl[0];
  out[1] = (c * vy + s * vx) + pl[1];
  out[2] = vz + pl[2];
  return out_p;
});

// Native CEntity::TransformFromObjectSpace (gta_sa.exe 0x5334f0, thiscall, out, offset, ret 8).
// Inlines CMatrix*CVector and CSimpleTransform*CVector, eliminating nested JIT->C++ bounces in GetIsTouching/GetBoundCentre.
API("saif", EntityTransformFromObjSpace, 2) {
  uint32_t ent = rt.cpu().reg(UC_X86_REG_ECX);
  uint32_t out_p = rt.arg(0), off_p = rt.arg(1);
  if (ent < 0x10000 || out_p < 0x10000 || off_p < 0x10000) return out_p;
  const float* v = reinterpret_cast<const float*>(rt.g.ptr(off_p));
  float* out = reinterpret_cast<float*>(rt.g.ptr(out_p));
  float vx = v[0], vy = v[1], vz = v[2];
  uint32_t mp = rt.g.at<uint32_t>(ent + 0x14);
  if (mp > 0x10000) {
    const float* m = reinterpret_cast<const float*>(rt.g.ptr(mp));
    out[0] = (m[8]  * vz + m[4] * vy) + m[0] * vx + m[12];
    out[1] = (m[9]  * vz + m[5] * vy) + m[1] * vx + m[13];
    out[2] = (m[10] * vz + m[6] * vy) + m[2] * vx + m[14];
  } else {
    const float* pl = reinterpret_cast<const float*>(rt.g.ptr(ent + 4));
    float c = cosf(pl[3]), s = sinf(pl[3]);
    out[0] = (c * vx - s * vy) + pl[0];
    out[1] = (c * vy + s * vx) + pl[1];
    out[2] = vz + pl[2];
  }
  return out_p;
});

// Native CQuaternion Slerp angle/inv_sin helper (gta_sa.exe 0x4d00e0, cdecl q1, q2, out_theta, out_inv_sin).
// Replaces x87 FPU dot + acos + fsin + fdiv called per bone for every ped in City Hall.
API("saif", QuatAngleInvSin, -4) {
  uint32_t q1p = rt.arg(0), q2p = rt.arg(1), tp = rt.arg(2), sp = rt.arg(3);
  if (q1p < 0x10000 || q2p < 0x10000 || tp < 0x10000 || sp < 0x10000) return 0;
  const float* q1 = reinterpret_cast<const float*>(rt.g.ptr(q1p));
  const float* q2 = reinterpret_cast<const float*>(rt.g.ptr(q2p));
  float dot = ((q1[3] * q2[3] + q1[2] * q2[2]) + q1[1] * q2[1]) + q1[0] * q2[0];
  if (dot >= 1.0f) dot = 1.0f;
  float theta = acosf(dot);
  *reinterpret_cast<float*>(rt.g.ptr(tp)) = theta;
  float s = sinf(theta);
  *reinterpret_cast<float*>(rt.g.ptr(sp)) = (s == 0.0f) ? 0.0f : (1.0f / s);
  return 0;
});

// Native CVector::Normalise (gta_sa.exe 0x59c910, thiscall, ecx = CVector*, ret 0).
API("saif", CVectorNormalise, 0) {
  uint32_t vp = rt.cpu().reg(UC_X86_REG_ECX);
  if (vp < 0x10000) return 0;
  float* v = reinterpret_cast<float*>(rt.g.ptr(vp));
  float x = v[0], y = v[1], z = v[2];
  float len_sq = x * x + y * y + z * z;
  if (!(len_sq > 0.0f)) { v[0] = 1.0f; return 0; }
  float inv = 1.0f / sqrtf(len_sq);
  v[0] = x * inv; v[1] = y * inv; v[2] = z * inv;
  return 0;
});

// Native Multiply3x3(CVector* out, const CVector* v, const CMatrix* m) (gta_sa.exe 0x59c810, cdecl, returns out).
API("saif", Multiply3x3VecMat, -3) {
  uint32_t out_p = rt.arg(0), vp = rt.arg(1), mp = rt.arg(2);
  if (out_p < 0x10000 || vp < 0x10000 || mp < 0x10000) return out_p;
  const float* v = reinterpret_cast<const float*>(rt.g.ptr(vp));
  const float* m = reinterpret_cast<const float*>(rt.g.ptr(mp));
  float* out = reinterpret_cast<float*>(rt.g.ptr(out_p));
  float vx = v[0], vy = v[1], vz = v[2];
  float ox = (m[1] * vy + m[2] * vz) + m[0] * vx;
  float oy = (m[5] * vy + m[4] * vx) + m[6] * vz;
  float oz = (m[9] * vy + m[8] * vx) + m[10] * vz;
  out[0] = ox; out[1] = oy; out[2] = oz;
  return out_p;
});

// Native Invert(const CMatrix& in, CMatrix& out) (gta_sa.exe 0x59b920, cdecl, returns out).
// Replaces orthographic 3x4 x87 FPU matrix inversion in the JIT with native ARM64 math (safe for in == out).
API("saif", CMatrixInvert, -2) {
  uint32_t inp = rt.arg(0), outp = rt.arg(1);
  if (inp < 0x10000 || outp < 0x10000) return outp;
  const float* in = reinterpret_cast<const float*>(rt.g.ptr(inp));
  float* out = reinterpret_cast<float*>(rt.g.ptr(outp));
  float m00 = in[0], m01 = in[1], m02 = in[2];
  float m10 = in[4], m11 = in[5], m12 = in[6];
  float m20 = in[8], m21 = in[9], m22 = in[10];
  float px = in[12], py = in[13], pz = in[14];
  out[0] = m00; out[1] = m10; out[2] = m20;
  out[4] = m01; out[5] = m11; out[6] = m21;
  out[8] = m02; out[9] = m12; out[10] = m22;
  out[12] = -((px * m00 + py * m01) + pz * m02);
  out[13] = -((px * m10 + py * m11) + pz * m12);
  out[14] = -((px * m20 + py * m21) + pz * m22);
  return outp;
});

// Native CObjectPool::FindFromGtaPtr(CEntity* pEntity) (samp.dll 0.3.7-R5 +0x129d0, thiscall, ret 4).
// Uses a verified 64-slot direct-mapped cache so repeated entity lookups are O(1) instead of scanning 1..max_idx.
API("saif", SampObjFindByGtaPtr, 1) {
  uint32_t pool = rt.cpu().reg(UC_X86_REG_ECX);
  uint32_t ent = rt.arg(0);
  if (pool < 0x10000) return 0;
  int32_t max_idx = rt.g.at<int32_t>(pool);
  if (max_idx < 1) return 0;
  if (max_idx > 2048) max_idx = 2048;
  const uint32_t* objs = reinterpret_cast<const uint32_t*>(rt.g.ptr(pool + 0xfa4));
  static uint16_t cache_idx[64] = {};
  uint32_t slot = (ent >> 4) & 63;
  uint32_t ci = cache_idx[slot];
  if (ci >= 1 && int32_t(ci) <= max_idx) {
    uint32_t obj = objs[ci];
    if (obj > 0x10000 && rt.g.at<uint32_t>(obj + 0x40) == ent) return obj;
  }
  for (int32_t i = 1; i <= max_idx; i++) {
    uint32_t obj = objs[i];
    if (obj > 0x10000 && rt.g.at<uint32_t>(obj + 0x40) == ent) {
      cache_idx[slot] = uint16_t(i);
      return obj;
    }
  }
  return 0;
});

// Native version of the CRT's _stricmp core (gta_sa.exe 0x82abc0, cdecl a, b; ASCII fold; returns -1/0/1). The game's name lookups (animation
// blocks, models, TXDs) run it thousands of times in a row, which froze the main thread for seconds when spawning on SA-MP servers.
API("saif", StrICmp, -2) {
  uint32_t pa = rt.arg(0), pb = rt.arg(1);
  if (pa < 0x10000 || pb < 0x10000) return 0;
  const uint8_t* a = rt.g.ptr(pa); const uint8_t* b = rt.g.ptr(pb);
  for (;; a++, b++) {
    uint8_t x = *a, y = *b;
    if (x != y) {
      uint8_t lx = uint8_t(x - 'A') < 26 ? x + 0x20 : x, ly = uint8_t(y - 'A') < 26 ? y + 0x20 : y;
      if (lx != ly) return lx < ly ? uint32_t(-1) : 1;
    }
    if (!y) return 0;
  }
});

// Native CAnimManager::GetAnimationBlock(const char* name) (gta_sa.exe 0x4d3940): linear search of the 0x20-byte block records at 0xb5d4a0 (count at
// 0xb4ea30) by case-insensitive name; the script opcodes REQUEST_ANIMATION/HAS_ANIMATION_LOADED call it per poll. Returns the record or null.
API("saif", GetAnimBlock, -1) {
  uint32_t name_p = rt.arg(0), n = rt.g.at<uint32_t>(0xb4ea30);
  if (name_p < 0x10000) return 0;
  const char* name = reinterpret_cast<const char*>(rt.g.ptr(name_p));
  for (uint32_t i = 0; i < n && i < 4096; i++) {
    uint32_t rec = 0xb5d4a0 + i * 0x20;
    if (!strcasecmp(reinterpret_cast<const char*>(rt.g.ptr(rec)), name)) return rec;
  }
  return 0;
});

API("saif", ProcessLineTriFullPrecheck, 0) {
  return 1;
});

API("saif", Im3DCopy16, 0) {
  return 0;
});

API("saif", Control87, 0) {
  return 0x037f;
});

static inline void rw_store_vec3(float* dst, float32x4_t v) {
  vst1_f32(dst, vget_low_f32(v));
  dst[2] = vgetq_lane_f32(v, 2);
}

static inline void rw_skin_one_vert(
    const float* m, const float* __restrict sp, float* __restrict dp,
    const float* __restrict sn, float* __restrict dn) {
  float32x4_t c0 = vld1q_f32(m + 0);
  float32x4_t c1 = vld1q_f32(m + 4);
  float32x4_t c2 = vld1q_f32(m + 8);
  float32x4_t c3 = vld1q_f32(m + 12);
  float32x4_t p = vfmaq_n_f32(c3, c0, sp[0]);
  p = vfmaq_n_f32(p, c1, sp[1]);
  p = vfmaq_n_f32(p, c2, sp[2]);
  rw_store_vec3(dp, p);
  if (sn) {
    float32x4_t nr = vmulq_n_f32(c0, sn[0]);
    nr = vfmaq_n_f32(nr, c1, sn[1]);
    nr = vfmaq_n_f32(nr, c2, sn[2]);
    rw_store_vec3(dn, nr);
  }
}

// Native RenderWare _rpSkinIntelSSERigidBlend (0x7caad0): single-matrix rigid skinning.
static uint32_t ft_RwSkinRigid(Ctx* c, uint8_t* base) {
  uint32_t n = ft_arg(c, base, 0);
  if (!n) return 0;
  const float* m = reinterpret_cast<const float*>(base + ft_arg(c, base, 1));
  uint32_t dp_p = ft_arg(c, base, 2);
  uint32_t sp_p = ft_arg(c, base, 3);
  uint32_t dn_p = ft_arg(c, base, 4);
  uint32_t sn_p = ft_arg(c, base, 5);
  uint32_t stride = ft_arg(c, base, 6);
  float32x4_t c0 = vld1q_f32(m + 0);
  float32x4_t c1 = vld1q_f32(m + 4);
  float32x4_t c2 = vld1q_f32(m + 8);
  float32x4_t c3 = vld1q_f32(m + 12);
  const float* sp = reinterpret_cast<const float*>(base + sp_p);
  uint8_t* dp = base + dp_p;
  if (sn_p) {
    const float* sn = reinterpret_cast<const float*>(base + sn_p);
    uint8_t* dn = base + dn_p;
    for (uint32_t i = 0; i < n; i++, sp += 3, sn += 3, dp += stride, dn += stride) {
      float32x4_t p = vfmaq_n_f32(c3, c0, sp[0]);
      p = vfmaq_n_f32(p, c1, sp[1]);
      p = vfmaq_n_f32(p, c2, sp[2]);
      rw_store_vec3(reinterpret_cast<float*>(dp), p);
      float32x4_t nr = vmulq_n_f32(c0, sn[0]);
      nr = vfmaq_n_f32(nr, c1, sn[1]);
      nr = vfmaq_n_f32(nr, c2, sn[2]);
      rw_store_vec3(reinterpret_cast<float*>(dn), nr);
    }
  } else {
    for (uint32_t i = 0; i < n; i++, sp += 3, dp += stride) {
      float32x4_t p = vfmaq_n_f32(c3, c0, sp[0]);
      p = vfmaq_n_f32(p, c1, sp[1]);
      p = vfmaq_n_f32(p, c2, sp[2]);
      rw_store_vec3(reinterpret_cast<float*>(dp), p);
    }
  }
  return 0;
}

// Native RenderWare _rpSkinIntelSSEIndexedRigidBlend (0x7cab80): 1 bone index per vertex.
static uint32_t ft_RwSkinIndexedRigid(Ctx* c, uint8_t* base) {
  uint32_t n = ft_arg(c, base, 0);
  if (!n) return 0;
  const uint8_t* idx = base + ft_arg(c, base, 1);
  const uint8_t* mats = base + ft_arg(c, base, 2);
  uint32_t dp_p = ft_arg(c, base, 3);
  uint32_t sp_p = ft_arg(c, base, 4);
  uint32_t dn_p = ft_arg(c, base, 5);
  uint32_t sn_p = ft_arg(c, base, 6);
  uint32_t stride = ft_arg(c, base, 7);
  const float* sp = reinterpret_cast<const float*>(base + sp_p);
  uint8_t* dp = base + dp_p;
  if (sn_p) {
    const float* sn = reinterpret_cast<const float*>(base + sn_p);
    uint8_t* dn = base + dn_p;
    for (uint32_t i = 0; i < n; i++, idx += 4, sp += 3, sn += 3, dp += stride, dn += stride) {
      const float* m = reinterpret_cast<const float*>(mats + (uint32_t(*idx) << 6));
      rw_skin_one_vert(m, sp, reinterpret_cast<float*>(dp), sn, reinterpret_cast<float*>(dn));
    }
  } else {
    for (uint32_t i = 0; i < n; i++, idx += 4, sp += 3, dp += stride) {
      const float* m = reinterpret_cast<const float*>(mats + (uint32_t(*idx) << 6));
      rw_skin_one_vert(m, sp, reinterpret_cast<float*>(dp), nullptr, nullptr);
    }
  }
  return 0;
}

// Native RenderWare _rpSkinIntelSSEMatrixBlend (0x7cac60): up to 4 weighted bones per vertex.
template<bool HasNrm>
static void rw_skin_blend_loop(
    uint32_t n, const float* __restrict w, const uint8_t* __restrict idx,
    const uint8_t* __restrict mats, const float* __restrict sp, uint8_t* __restrict dp,
    const float* __restrict sn, uint8_t* __restrict dn, uint32_t stride) {
  uint32_t prev_idx4 = 0;
  uint64_t prev_w01 = 0, prev_w23 = 0;
  bool have_prev = false;
  float32x4_t c0 = vdupq_n_f32(0), c1 = c0, c2 = c0, c3 = c0;
  for (uint32_t i = 0; i < n; i++, w += 4, idx += 4, sp += 3, dp += stride) {
    __builtin_prefetch(w + 16);
    __builtin_prefetch(sp + 12);
    if constexpr (HasNrm) __builtin_prefetch(sn + 12);
    uint32_t idx4;
    uint64_t w01, w23;
    memcpy(&idx4, idx, 4);
    memcpy(&w01, w, 8);
    memcpy(&w23, w + 2, 8);
    if (!have_prev || idx4 != prev_idx4 || w01 != prev_w01 || w23 != prev_w23) {
      have_prev = true;
      prev_idx4 = idx4; prev_w01 = w01; prev_w23 = w23;
      float w0 = w[0];
      const float* m0 = reinterpret_cast<const float*>(mats + (uint32_t(idx[0]) << 6));
      if (w0 >= 1.0f) {
        c0 = vld1q_f32(m0 + 0);
        c1 = vld1q_f32(m0 + 4);
        c2 = vld1q_f32(m0 + 8);
        c3 = vld1q_f32(m0 + 12);
      } else {
        float w1 = w[1], w2 = w[2], w3 = w[3];
        c0 = vmulq_n_f32(vld1q_f32(m0 + 0), w0);
        c1 = vmulq_n_f32(vld1q_f32(m0 + 4), w0);
        c2 = vmulq_n_f32(vld1q_f32(m0 + 8), w0);
        c3 = vmulq_n_f32(vld1q_f32(m0 + 12), w0);
        if (w1 > 0.0f) {
          const float* m1 = reinterpret_cast<const float*>(mats + (uint32_t(idx[1]) << 6));
          c0 = vfmaq_n_f32(c0, vld1q_f32(m1 + 0), w1);
          c1 = vfmaq_n_f32(c1, vld1q_f32(m1 + 4), w1);
          c2 = vfmaq_n_f32(c2, vld1q_f32(m1 + 8), w1);
          c3 = vfmaq_n_f32(c3, vld1q_f32(m1 + 12), w1);
        }
        if (w2 > 0.0f) {
          const float* m2 = reinterpret_cast<const float*>(mats + (uint32_t(idx[2]) << 6));
          c0 = vfmaq_n_f32(c0, vld1q_f32(m2 + 0), w2);
          c1 = vfmaq_n_f32(c1, vld1q_f32(m2 + 4), w2);
          c2 = vfmaq_n_f32(c2, vld1q_f32(m2 + 8), w2);
          c3 = vfmaq_n_f32(c3, vld1q_f32(m2 + 12), w2);
          if (w3 > 0.0f) {
            const float* m3 = reinterpret_cast<const float*>(mats + (uint32_t(idx[3]) << 6));
            c0 = vfmaq_n_f32(c0, vld1q_f32(m3 + 0), w3);
            c1 = vfmaq_n_f32(c1, vld1q_f32(m3 + 4), w3);
            c2 = vfmaq_n_f32(c2, vld1q_f32(m3 + 8), w3);
            c3 = vfmaq_n_f32(c3, vld1q_f32(m3 + 12), w3);
          }
        }
      }
    }
    float32x4_t p = vfmaq_n_f32(c3, c0, sp[0]);
    p = vfmaq_n_f32(p, c1, sp[1]);
    p = vfmaq_n_f32(p, c2, sp[2]);
    rw_store_vec3(reinterpret_cast<float*>(dp), p);
    if constexpr (HasNrm) {
      float32x4_t nr = vmulq_n_f32(c0, sn[0]);
      nr = vfmaq_n_f32(nr, c1, sn[1]);
      nr = vfmaq_n_f32(nr, c2, sn[2]);
      rw_store_vec3(reinterpret_cast<float*>(dn), nr);
      sn += 3;
      dn += stride;
    }
  }
}

static uint32_t ft_RwSkinMatrixBlend(Ctx* c, uint8_t* base) {
  uint32_t n = ft_arg(c, base, 0);
  if (!n) return 0;
  const float* w = reinterpret_cast<const float*>(base + ft_arg(c, base, 1));
  const uint8_t* idx = base + ft_arg(c, base, 2);
  const uint8_t* mats = base + ft_arg(c, base, 3);
  uint32_t dp_p = ft_arg(c, base, 4);
  uint32_t sp_p = ft_arg(c, base, 5);
  uint32_t dn_p = ft_arg(c, base, 6);
  uint32_t sn_p = ft_arg(c, base, 7);
  uint32_t stride = ft_arg(c, base, 8);
  const float* sp = reinterpret_cast<const float*>(base + sp_p);
  uint8_t* dp = base + dp_p;
  if (sn_p) rw_skin_blend_loop<true>(n, w, idx, mats, sp, dp, reinterpret_cast<const float*>(base + sn_p), base + dn_p, stride);
  else rw_skin_blend_loop<false>(n, w, idx, mats, sp, dp, nullptr, nullptr, stride);
  return 0;
}

// Native CMatrix::operator*(CMatrix* out, const CMatrix& a, const CMatrix& b) (gta_sa.exe 0x59be30, cdecl, returns out).
static uint32_t ft_CMatrixMulMat(Ctx* c, uint8_t* base) {
  uint32_t out_p = ft_arg(c, base, 0), ap = ft_arg(c, base, 1), bp = ft_arg(c, base, 2);
  if (out_p < 0x10000 || ap < 0x10000 || bp < 0x10000) return out_p;
  const float* a = reinterpret_cast<const float*>(base + ap);
  const float* b = reinterpret_cast<const float*>(base + bp);
  float32x4_t a0 = vld1q_f32(a + 0), a1 = vld1q_f32(a + 4), a2 = vld1q_f32(a + 8), a3 = vld1q_f32(a + 12);
  float32x4_t r0 = vmulq_n_f32(a0, b[0]); r0 = vfmaq_n_f32(r0, a1, b[1]);  r0 = vfmaq_n_f32(r0, a2, b[2]);
  float32x4_t r1 = vmulq_n_f32(a0, b[4]); r1 = vfmaq_n_f32(r1, a1, b[5]);  r1 = vfmaq_n_f32(r1, a2, b[6]);
  float32x4_t r2 = vmulq_n_f32(a0, b[8]); r2 = vfmaq_n_f32(r2, a1, b[9]);  r2 = vfmaq_n_f32(r2, a2, b[10]);
  float32x4_t r3 = vfmaq_n_f32(a3, a0, b[12]); r3 = vfmaq_n_f32(r3, a1, b[13]); r3 = vfmaq_n_f32(r3, a2, b[14]);
  float* out = reinterpret_cast<float*>(base + out_p);
  vst1_f32(out + 0,  vget_low_f32(r0)); out[2]  = vgetq_lane_f32(r0, 2);
  vst1_f32(out + 4,  vget_low_f32(r1)); out[6]  = vgetq_lane_f32(r1, 2);
  vst1_f32(out + 8,  vget_low_f32(r2)); out[10] = vgetq_lane_f32(r2, 2);
  vst1_f32(out + 12, vget_low_f32(r3)); out[14] = vgetq_lane_f32(r3, 2);
  uint32_t* uo = reinterpret_cast<uint32_t*>(out);
  uo[16] = 0; uo[17] = 0;
  return out_p;
}

// Native Multiply3x3(CVector* out, const CMatrix& m, const CVector& v) (gta_sa.exe 0x59c790, cdecl, returns out).
static uint32_t ft_Multiply3x3MatVec(Ctx* c, uint8_t* base) {
  uint32_t out_p = ft_arg(c, base, 0), mp = ft_arg(c, base, 1), vp = ft_arg(c, base, 2);
  if (out_p < 0x10000 || mp < 0x10000 || vp < 0x10000) return out_p;
  const float* m = reinterpret_cast<const float*>(base + mp);
  const float* v = reinterpret_cast<const float*>(base + vp);
  float vx = v[0], vy = v[1], vz = v[2];
  float ox = m[8] * vz + m[4] * vy + m[0] * vx;
  float oy = m[9] * vz + m[5] * vy + m[1] * vx;
  float oz = m[10] * vz + m[6] * vy + m[2] * vx;
  float* out = reinterpret_cast<float*>(base + out_p);
  out[0] = ox; out[1] = oy; out[2] = oz;
  return out_p;
}

API("saif", CMatrixMulMat, 0) { return 0; });
API("saif", Multiply3x3MatVec, 0) { return 0; });

// Native RenderWare RwV3dTransformPoint (0x80d570, cdecl out, in, mat; returns out).
static uint32_t ft_RwV3dTransformPoint(Ctx* c, uint8_t* base) {
  uint32_t out_p = ft_arg(c, base, 0), in_p = ft_arg(c, base, 1), mp = ft_arg(c, base, 2);
  if (out_p < 0x10000 || in_p < 0x10000 || mp < 0x10000) return out_p;
  const float* m = reinterpret_cast<const float*>(base + mp);
  const float* v = reinterpret_cast<const float*>(base + in_p);
  float32x4_t p = vfmaq_n_f32(vld1q_f32(m + 12), vld1q_f32(m + 0), v[0]);
  p = vfmaq_n_f32(p, vld1q_f32(m + 4), v[1]);
  p = vfmaq_n_f32(p, vld1q_f32(m + 8), v[2]);
  rw_store_vec3(reinterpret_cast<float*>(base + out_p), p);
  return out_p;
}

API("saif", RwV3dTransformPoint, 0) { return 0; });

// Native CShadowVolume::Render immediate quad batch copy (0x710df2..0x710f8f).
// Copies up to flush boundary into 0xc4d958 (RxObj3DImmediateVertex[2048]) & 0xc4b958 (uint16[4096]).
static uint32_t ft_ShadowCopyQuads(Ctx* c, uint8_t* base) {
  uint32_t sp = c->r[4];
  uint32_t edi_p = ft_arg(c, base, 0);
  uint32_t color = ft_arg(c, base, 1);
  uint32_t rem   = ft_arg(c, base, 2);
  uint32_t nv = *reinterpret_cast<const uint32_t*>(base + 0xc4b950);
  uint32_t ni = *reinterpret_cast<const uint32_t*>(base + 0xc4b954);
  if (nv < 0x7ff && ni < 0xfff && rem > 0) {
    uint32_t max_q = std::min((0x7ffu - nv) / 6u, (0xfffu - ni) / 6u);
    uint32_t batch = std::min(rem, max_q);
    uint8_t* dst_v = base + 0xc4d958 + nv * 0x24u;
    uint16_t* dst_i = reinterpret_cast<uint16_t*>(base + 0xc4b958 + ni * 2u);
    const uint32_t* src = reinterpret_cast<const uint32_t*>(base + edi_p - 0x18u);
    uint16_t idx = uint16_t(ni);
    for (uint32_t q = 0; q < batch; q++, src += 18, dst_i += 6, dst_v += 6 * 0x24u, idx = uint16_t(idx + 6)) {
      if (q + 2 < batch) {
        __builtin_prefetch(src + 36);
        __builtin_prefetch(dst_v + 432, 1);
      }
      uint32_t i01 = uint32_t(idx) | (uint32_t(uint16_t(idx + 1)) << 16);
      uint32_t i23 = uint32_t(uint16_t(idx + 2)) | (uint32_t(uint16_t(idx + 3)) << 16);
      uint32_t i45 = uint32_t(uint16_t(idx + 4)) | (uint32_t(uint16_t(idx + 5)) << 16);
      memcpy(dst_i + 0, &i01, 4);
      memcpy(dst_i + 2, &i23, 4);
      memcpy(dst_i + 4, &i45, 4);
      uint32_t* dv = reinterpret_cast<uint32_t*>(dst_v);
      dv[0]  = src[0];  dv[1]  = src[1];  dv[2]  = src[2];  dv[6]  = color;
      dv[9]  = src[3];  dv[10] = src[4];  dv[11] = src[5];  dv[15] = color;
      dv[18] = src[6];  dv[19] = src[7];  dv[20] = src[8];  dv[24] = color;
      dv[27] = src[9];  dv[28] = src[10]; dv[29] = src[11]; dv[33] = color;
      dv[36] = src[12]; dv[37] = src[13]; dv[38] = src[14]; dv[42] = color;
      dv[45] = src[15]; dv[46] = src[16]; dv[47] = src[17]; dv[51] = color;
    }
    edi_p += batch * 0x48u;
    nv += batch * 6u;
    ni += batch * 6u;
    rem -= batch;
    *reinterpret_cast<uint32_t*>(base + 0xc4b950) = nv;
    *reinterpret_cast<uint32_t*>(base + 0xc4b954) = ni;
    memcpy(base + sp + 4, &edi_p, 4);
    memcpy(base + sp + 12, &rem, 4);
  }
  return rem;
}

API("saif", ShadowCopyQuads, 0) { return 0; });

// Native RenderWare D3D9 render-state & TSS dirty trackers (0x7fc2d0, 0x7fc320, 0x7fc340, 0x7fc3a0).
static uint32_t ft_RwD3D9SetRenderState(Ctx* c, uint8_t* base) {
  uint32_t st = ft_arg(c, base, 0), val = ft_arg(c, base, 1);
  uint32_t* cache = reinterpret_cast<uint32_t*>(base + 0xc991d0);
  if (cache[st * 2] != val) {
    cache[st * 2] = val;
    if (!cache[st * 2 + 1]) {
      cache[st * 2 + 1] = 1;
      uint32_t cnt = *reinterpret_cast<uint32_t*>(base + 0xc9a5ec);
      *reinterpret_cast<uint32_t*>(base + 0xc98b40 + cnt * 4) = st;
      *reinterpret_cast<uint32_t*>(base + 0xc9a5ec) = cnt + 1;
    }
  }
  return 0;
}

static uint32_t ft_RwD3D9GetRenderState(Ctx* c, uint8_t* base) {
  uint32_t st = ft_arg(c, base, 0), out_p = ft_arg(c, base, 1);
  uint32_t val = *reinterpret_cast<const uint32_t*>(base + 0xc991d0 + st * 8);
  memcpy(base + out_p, &val, 4);
  return 0;
}

static uint32_t ft_RwD3D9SetTextureStageState(Ctx* c, uint8_t* base) {
  uint32_t stage = ft_arg(c, base, 0), type = ft_arg(c, base, 1), val = ft_arg(c, base, 2);
  uint32_t idx = stage * 33u + type;
  uint32_t* cache = reinterpret_cast<uint32_t*>(base + 0xc980f8);
  if (cache[idx * 2] != val) {
    cache[idx * 2] = val;
    if (!cache[idx * 2 + 1]) {
      cache[idx * 2 + 1] = 1;
      uint32_t cnt = *reinterpret_cast<uint32_t*>(base + 0xc9a5f0);
      uint32_t* q = reinterpret_cast<uint32_t*>(base + 0xc99c80 + cnt * 8);
      q[0] = stage;
      q[1] = type;
      *reinterpret_cast<uint32_t*>(base + 0xc9a5f0) = cnt + 1;
    }
  }
  return 0;
}

static uint32_t ft_RwD3D9GetTextureStageState(Ctx* c, uint8_t* base) {
  uint32_t stage = ft_arg(c, base, 0), type = ft_arg(c, base, 1), out_p = ft_arg(c, base, 2);
  uint32_t idx = stage * 33u + type;
  uint32_t val = *reinterpret_cast<const uint32_t*>(base + 0xc980f8 + idx * 8);
  memcpy(base + out_p, &val, 4);
  return 0;
}

API("saif", RwD3D9SetRenderState, 0) { return 0; });
API("saif", RwD3D9GetRenderState, 0) { return 0; });
API("saif", RwD3D9SetTextureStageState, 0) { return 0; });
API("saif", RwD3D9GetTextureStageState, 0) { return 0; });

API("saif", RwSkinRigid, 0) { return 0; });
API("saif", RwSkinIndexedRigid, 0) { return 0; });
API("saif", RwSkinMatrixBlend, 0) { return 0; });

API("saif", EntityGetIsTouching, 2) {
  return 0;
});

API("saif", ShadowVolumeLoop, 0) {
  return 0;
});

API("saif", TestSphereTriPrecheck, 0) {
  return 1;
});

static uint32_t ft_EnterUiPhase(Ctx*, uint8_t*) {
  gfx()->enter_ui_phase();
  return 0u;
}
static uint32_t ft_TwoSidedShadowBegin(Ctx*, uint8_t*) {
  gfx()->set_two_sided_shadow(true);
  return 0u;
}
static uint32_t ft_TwoSidedShadowEnd(Ctx*, uint8_t*) {
  gfx()->set_two_sided_shadow(false);
  return 0u;
}
// Live Object Shadows control (gta_sa.exe CStencilShadows::RenderForObject 0x710310, called only at 0x711e41):
//   0 = Full (60.0f), 1 = Short (16.0f), 2 = Vehicles Only (clears m_SizeOfShadowFacesData on type-2 objects & skips rebuild).
// Vehicle/bike shadows go through RenderForVehicle (0x70fae0) and remain untouched in all modes.
static uint32_t g_obj_shadow_len_va = 0;
static int g_last_obj_shadow_mode = -1;
static uint32_t apply_obj_shadow_filter(uint8_t* base, uint32_t obj) {
  int mode = platform_get_obj_shadows();
  if (g_obj_shadow_len_va) {
    float len = (mode == 1) ? 16.0f : 60.0f;
    memcpy(base + g_obj_shadow_len_va, &len, 4);
  }
  if (mode == 2) {
    if (g_last_obj_shadow_mode != 2) {
      uint32_t p = 0;
      memcpy(&p, base + 0x00c6a16c, 4);
      for (int n = 0; p >= 0x10000 && n < 8192; ++n) {
        if (base[p + 6] == 2) {
          uint32_t zero = 0;
          memcpy(base + p + 0x0c, &zero, 4);
        }
        uint32_t next = 0;
        memcpy(&next, base + p + 0x14, 4);
        p = next;
      }
      g_last_obj_shadow_mode = 2;
    }
    if (obj >= 0x10000 && base[obj + 6] == 2) {
      uint32_t zero = 0;
      memcpy(base + obj + 0x0c, &zero, 4);
    }
    return 1u;
  }
  g_last_obj_shadow_mode = mode;
  return 0u;
}
static uint32_t ft_ObjShadowFilter(Ctx* c, uint8_t* base) {
  return apply_obj_shadow_filter(base, c->r[0]);
}

API("saif", EnterUiPhase, 0) {
  gfx()->enter_ui_phase();
  return 0;
});
API("saif", TwoSidedShadowBegin, 0) {
  gfx()->set_two_sided_shadow(true);
  return 0;
});
API("saif", TwoSidedShadowEnd, 0) {
  gfx()->set_two_sided_shadow(false);
  return 0;
});
API("saif", ObjShadowFilter, 0) {
  return apply_obj_shadow_filter(rt.g.ptr(0), rt.cpu().reg(UC_X86_REG_EAX));
});
API("saif", Floor, 0) { return 0; });
API("saif", Ceil, 0) { return 0; });
API("saif", Modf, 0) { return 0; });

API("saif", ProcessLineTriPrecheck, 0) {
  return 1;
});

struct GuestPatch { uint32_t va; std::vector<uint8_t> expect, replace; const char* what; };

void apply_guest_patches(Runtime& rt) {
  // The front-end draws its own arrow/hand cursor sprite at its internal mouse position; the host shows the real macOS cursor
  // instead (platform_sdl.mm), so the game's sprite would be a second, differently-scaled cursor. Skip both draw variants:
  // jump straight to the function epilogue at 0x57c12d (hand variant) / 0x57c12d via 0x57c135 (arrow variant).
  static const GuestPatch patches[] = {
    {0x57c043, {0xdb, 0x44, 0x24, 0x10, 0x68}, {0xe9, 0xe5, 0x00, 0x00, 0x00}, "front-end hand cursor"},   // jmp 0x57c12d
    {0x57c135, {0xdb, 0x86, 0xbc, 0x00, 0x00, 0x00}, {0xeb, 0xf6, 0x90, 0x90, 0x90, 0x90}, "front-end arrow cursor"},   // jmp 0x57c12d
  };
  // Always install lightweight UI-phase boundary hooks so Render Scale can be toggled live from the menu bar.
  {
    uint32_t t_ui = rt.make_thunk("saif", "EnterUiPhase");
    rt.register_fast_thunk(t_ui, ft_EnterUiPhase, 0);
    auto patch_ui_entry = [&](uint32_t va, const uint8_t* expect, size_t n, const char* name) {
      uint8_t* m = rt.g.ptr(va);
      if (memcmp(m, expect, n) != 0) {
        fprintf(stderr, "[patch] %s UI-phase hook: bytes differ, not applied\n", name);
        return;
      }
      uint32_t cur = rt.g.heap_alloc(0x40);
      if (!cur) return;
      uint8_t* s = rt.g.ptr(cur);
      size_t k = 0;
      s[k++] = 0x60;  // pushad
      s[k++] = 0x9c;  // pushfd
      s[k++] = 0xe8;  // call t_ui
      int32_t r0 = int32_t(t_ui - (cur + uint32_t(k) + 4));
      memcpy(s + k, &r0, 4); k += 4;
      s[k++] = 0x9d;  // popfd
      s[k++] = 0x61;  // popad
      memcpy(s + k, expect, n); k += n;
      s[k++] = 0xe9;  // jmp va + n
      int32_t r1 = int32_t((va + uint32_t(n)) - (cur + uint32_t(k) + 4));
      memcpy(s + k, &r1, 4); k += 4;
      m[0] = 0xe9;
      int32_t rj = int32_t(cur - (va + 5));
      memcpy(m + 1, &rj, 4);
      if (n > 5) memset(m + 5, 0x90, n - 5);
    };
    static const uint8_t r2d_orig[5] = {0xa1, 0x24, 0x7b, 0xc9, 0x00};        // Render2dStuff (0x53e230)
    static const uint8_t dfe_orig[6] = {0x56, 0x8b, 0xf1, 0x8a, 0x46, 0x32};  // DrawFrontEnd (0x57c290)
    patch_ui_entry(0x53e230, r2d_orig, sizeof r2d_orig, "Render2dStuff");
    patch_ui_entry(0x57c290, dfe_orig, sizeof dfe_orig, "DrawFrontEnd");
  }
  // Two-sided hardware stencil shadows (gta_sa.exe 0x7114d8..0x711513):
  // Collapse CStencilShadows::RenderStencilShadows()'s identical Pass 1 (CULLFRONT/INCR) and
  // Pass 2 (CULLBACK/DECR) into a single Metal cull-none two-sided stencil draw (cuts ShadowCopyQuads +
  // Pass 2 CPU/GPU vertex work in half, pixel-identical).
  if (!getenv("GTA_NO_2SIDED_SHADOWS")) {
    static const uint8_t sh_call1[5] = {0xe8, 0x73, 0xf8, 0xff, 0xff};  // 0x7114d8: call 0x710d50
    static const uint8_t sh_after[6] = {0x8b, 0x0d, 0x24, 0x7b, 0xc9, 0x00};  // 0x711513: mov ecx, [0xc97b24]
    uint8_t* m1 = rt.g.ptr(0x7114d8);
    uint8_t* m2 = rt.g.ptr(0x711513);
    if (!memcmp(m1, sh_call1, 5) && !memcmp(m2, sh_after, 6)) {
      uint32_t cur = rt.g.heap_alloc(0x40);
      if (cur) {
        uint32_t tb = rt.make_thunk("saif", "TwoSidedShadowBegin");
        uint32_t te = rt.make_thunk("saif", "TwoSidedShadowEnd");
        rt.register_fast_thunk(tb, ft_TwoSidedShadowBegin, 0);
        rt.register_fast_thunk(te, ft_TwoSidedShadowEnd, 0);
        uint8_t* s = rt.g.ptr(cur);
        size_t k = 0;
        auto emit_call = [&](uint32_t target) {
          s[k++] = 0xe8;
          int32_t r = int32_t(target - (cur + uint32_t(k) + 4));
          memcpy(s + k, &r, 4); k += 4;
        };
        // Wait: 0x710d50 is cdecl and reads [esp+4] (CRGBA* passed right before 0x7114d8).
        // Preserve eax/ecx/edx/flags around our begin/end thunks so [esp+4] stays untouched for 0x710d50!
        s[k++] = 0x60; s[k++] = 0x9c;
        emit_call(tb);
        s[k++] = 0x9d; s[k++] = 0x61;
        emit_call(0x710d50u);
        s[k++] = 0x60; s[k++] = 0x9c;
        emit_call(te);
        s[k++] = 0x9d; s[k++] = 0x61;
        s[k++] = 0xe9;
        int32_t rj_end = int32_t(0x711513u - (cur + uint32_t(k) + 4));
        memcpy(s + k, &rj_end, 4); k += 4;
        m1[0] = 0xe9;
        int32_t rj = int32_t(cur - (0x7114d8u + 5));
        memcpy(m1 + 1, &rj, 4);
        fprintf(stderr, "[patch] two-sided hardware stencil shadows enabled (0x7114d8 -> 0x711513)\n");
      }
    } else fprintf(stderr, "[patch] two-sided stencil shadows: bytes differ, not applied\n");
  }
  // Object Shadows live control (Full 60m / Short 16m / Vehicles Only):
  // Repoint ONLY the 6 fmul [0x858b34] instructions inside CStencilShadows::RenderForObject (0x710310)
  // to a dedicated guest float so the shared 60.0f constant pool entry (373 refs) is never mutated.
  {
    static const uint32_t kLenSites[6] = {0x710785, 0x71079a, 0x7107a8, 0x7108f6, 0x710908, 0x71091e};
    static const uint8_t kFmul60[6] = {0xd8, 0x0d, 0x34, 0x8b, 0x85, 0x00};
    static const uint8_t kCallObj[5] = {0xe8, 0xca, 0xe4, 0xff, 0xff};  // 0x711e41: call 0x710310
    bool ok = memcmp(rt.g.ptr(0x711e41), kCallObj, 5) == 0;
    for (uint32_t va : kLenSites) {
      if (memcmp(rt.g.ptr(va), kFmul60, 6) != 0) ok = false;
    }
    if (ok) {
      uint32_t fva = rt.g.heap_alloc(4);
      uint32_t stub = rt.g.heap_alloc(0x40);
      if (fva && stub) {
        g_obj_shadow_len_va = fva;
        int mode = platform_get_obj_shadows();
        float init_len = (mode == 1) ? 16.0f : 60.0f;
        memcpy(rt.g.ptr(fva), &init_len, 4);
        for (uint32_t va : kLenSites) memcpy(rt.g.ptr(va + 2), &fva, 4);
        uint32_t tf = rt.make_thunk("saif", "ObjShadowFilter");
        rt.register_fast_thunk(tf, ft_ObjShadowFilter, 0);
        uint8_t* s = rt.g.ptr(stub);
        size_t k = 0;
        s[k++] = 0x51;  // push ecx
        s[k++] = 0x52;  // push edx
        s[k++] = 0x9c;  // pushfd
        s[k++] = 0xe8;  // call tf (eax = obj)
        int32_t r0 = int32_t(tf - (stub + uint32_t(k) + 4));
        memcpy(s + k, &r0, 4); k += 4;
        s[k++] = 0x9d;  // popfd
        s[k++] = 0x5a;  // pop edx
        s[k++] = 0x59;  // pop ecx
        s[k++] = 0x85; s[k++] = 0xc0;  // test eax, eax
        s[k++] = 0x75; s[k++] = 0x05;  // jnz +5 (skip call 0x710310)
        s[k++] = 0xe8;  // call 0x710310
        int32_t rc = int32_t(0x710310u - (stub + uint32_t(k) + 4));
        memcpy(s + k, &rc, 4); k += 4;
        s[k++] = 0xe9;  // jmp 0x711e46
        int32_t rj_end = int32_t(0x711e46u - (stub + uint32_t(k) + 4));
        memcpy(s + k, &rj_end, 4); k += 4;
        uint8_t* m = rt.g.ptr(0x711e41);
        m[0] = 0xe9;
        int32_t rj = int32_t(stub - (0x711e41u + 5));
        memcpy(m + 1, &rj, 4);
        fprintf(stderr, "[patch] object shadows live control enabled (mode=%d, len_va=0x%x)\n", mode, fva);
      }
    } else fprintf(stderr, "[patch] object shadows control: bytes differ, not applied\n");
  }
  // High-FPS aiming walk/strafe fix (gta_sa.exe 0x61e0c0):
  // Vanilla computes step = CTimer::ms_fTimeStep * 0.07f, which shrinks below the aiming-walk
  // movement threshold above ~73 FPS and freezes strafing while aiming Deagle/rifles (even at Hitman skill).
  // Normalize to the vanilla 30 FPS step (0.07f * 50/30) so aiming walk works at any FPS (matches FramerateVigilante).
  if (!getenv("GTA_NO_FPS_FIXES")) {
    static const uint8_t aim_orig[16] = {
      0xd9, 0x05, 0x5c, 0xcb, 0xb7, 0x00,  // fld dword ptr [CTimer::ms_fTimeStep]
      0x8b, 0x54, 0x24, 0x04,              // mov edx, [esp+4]
      0xd8, 0x0d, 0xa8, 0x8c, 0x85, 0x00   // fmul dword ptr [0x858ca8] (0.07f)
    };
    uint8_t* m = rt.g.ptr(0x61e0c0);
    if (!memcmp(m, aim_orig, sizeof aim_orig)) {
      uint32_t caddr = rt.g.heap_alloc(16);
      if (caddr) {
        float step30 = 0.07f * (50.0f / 30.0f);
        memcpy(rt.g.ptr(caddr), &step30, 4);
        m[0] = 0xd9; m[1] = 0x05;
        memcpy(m + 2, &caddr, 4);
        memset(m + 10, 0x90, 6);
        fprintf(stderr, "[patch] high-FPS aiming walk fix applied (0x61e0c0 -> %.6f)\n", step30);
      }
    } else fprintf(stderr, "[patch] high-FPS aiming walk fix: bytes differ, not applied\n");
  }
  if (getenv("GTA_UNCAP")) {   // benchmarking: drop the game's 14 ms minimum frame time (the spin in 0x53e920) to expose real capacity
    uint8_t* m = rt.g.ptr(0x53e94a);
    if (m[0] == 0x83 && m[1] == 0xf8 && m[2] == 0x0e && m[3] == 0x72) m[2] = 0;
    else fprintf(stderr, "[patch] GTA_UNCAP: bytes differ, not applied\n");
  }
  if (!getenv("GTA_NO_INTRINSICS")) {   // hot guest functions replaced by native handlers (byte-checked like the other patches)
    static const uint8_t edge_fn[] = {0x53, 0x0f, 0xb7, 0x1a, 0x55, 0x66, 0x8b, 0x6c, 0x24, 0x0c, 0x33, 0xc0};   // push ebx; movzx ebx,[edx]; push ebp; mov bp,[esp+0xc]; xor eax,eax
    uint8_t* m = rt.g.ptr(0x70fa70);
    if (!memcmp(m, edge_fn, sizeof edge_fn)) {
      uint32_t t = rt.make_thunk("saif", "EdgeToggle");
      rt.register_fast_thunk(t, ft_EdgeToggle, 0, true);
      m[0] = 0xe9; uint32_t rel = t - (0x70fa70 + 5); memcpy(m + 1, &rel, 4);
    } else fprintf(stderr, "[patch] edge toggle intrinsic: bytes differ, not applied\n");
  }
  if (!getenv("GTA_NO_INTRINSICS")) {
    static const uint8_t mat_fn[] = {0x55, 0x8b, 0xec, 0x50, 0x53, 0x51, 0x8b, 0x5d, 0x10, 0x8b, 0x45, 0x0c};   // push ebp; mov ebp,esp; push eax/ebx/ecx; mov ebx,[ebp+0x10]; mov eax,[ebp+0xc]
    uint8_t* m = rt.g.ptr(0x8572a0);
    if (!memcmp(m, mat_fn, sizeof mat_fn)) {
      uint32_t t = rt.make_thunk("saif", "RwMatrixMultiply");
      rt.register_fast_thunk(t, ft_RwMatrixMultiply, 0);
      m[0] = 0xe9; uint32_t rel = t - (0x8572a0 + 5); memcpy(m + 1, &rel, 4);
    } else fprintf(stderr, "[patch] RwMatrixMultiply intrinsic: bytes differ, not applied\n");
  }
  if (!getenv("GTA_NO_INTRINSICS")) {
    static const uint8_t sv_orig[11] = {0x8b, 0x7c, 0x24, 0x70, 0x8d, 0xa4, 0x24, 0x00, 0x00, 0x00, 0x00};
    uint8_t* m = rt.g.ptr(0x70fd25);
    if (!memcmp(m, sv_orig, sizeof sv_orig)) {
      uint32_t cur = rt.g.heap_alloc(0x40);
      if (cur) {
        uint32_t t = rt.make_thunk("saif", "ShadowVolumeLoop");
        rt.register_fast_thunk(t, ft_ShadowVolumeLoop, 0);
        uint8_t* s = rt.g.ptr(cur);
        // push esi (56); push ebx (53); call t (e8 r0); add esp,8 (83 c4 08); jmp 0x7100ff (e9 r1)
        s[0] = 0x56; s[1] = 0x53;
        s[2] = 0xe8; int32_t r0 = int32_t(t - (cur + 7)); memcpy(s + 3, &r0, 4);
        s[7] = 0x83; s[8] = 0xc4; s[9] = 0x08;
        s[10] = 0xe9; int32_t r1 = int32_t(0x7100ffu - (cur + 15)); memcpy(s + 11, &r1, 4);
        m[0] = 0xe9; int32_t rj = int32_t(cur - (0x70fd25u + 5)); memcpy(m + 1, &rj, 4);
        memset(m + 5, 0x90, 6);
      }
    } else fprintf(stderr, "[patch] ShadowVolumeLoop intrinsic: bytes differ, not applied\n");
  }
  if (!getenv("GTA_NO_INTRINSICS")) {
    static const uint8_t git_orig[10] = {0x83, 0xec, 0x0c, 0x56, 0x8b, 0xf1, 0x0f, 0xbf, 0x46, 0x22};
    uint8_t* m = rt.g.ptr(0x5344b0);
    if (!memcmp(m, git_orig, sizeof git_orig)) {
      uint32_t t = rt.make_thunk("saif", "EntityGetIsTouching");
      rt.register_fast_thunk(t, ft_EntityGetIsTouching, 8);
      m[0] = 0xe9; int32_t rel = int32_t(t - (0x5344b0u + 5)); memcpy(m + 1, &rel, 4);
    } else fprintf(stderr, "[patch] EntityGetIsTouching intrinsic: bytes differ, not applied\n");
  }
  if (!getenv("GTA_NO_INTRINSICS")) {
    static const uint8_t et3_orig[16] = {0x8b, 0x44, 0x24, 0x20, 0x8b, 0x6c, 0x24, 0x54, 0x8b, 0x7c, 0x24, 0x18, 0x50, 0x8d, 0x54, 0x24};
    uint8_t* m = rt.g.ptr(0x70fee9);
    if (!memcmp(m, et3_orig, sizeof et3_orig)) {
      uint32_t t = rt.make_thunk("saif", "EdgeToggle3");
      rt.register_fast_thunk(t, ft_EdgeToggle3, 0);
      m[0] = 0xe8; uint32_t rel = t - (0x70fee9 + 5); memcpy(m + 1, &rel, 4);
      static const uint8_t tail[11] = {0x8b, 0x46, 0x0c, 0x8b, 0x56, 0x08, 0x8d, 0x48, 0x03, 0xeb, 0x3a};
      memcpy(m + 5, tail, sizeof tail);
    } else fprintf(stderr, "[patch] EdgeToggle3 intrinsic: bytes differ, not applied\n");
  }
  if (!getenv("GTA_NO_INTRINSICS")) {
    static const uint8_t st_fn[] = {0x8b, 0x44, 0x24, 0x08, 0xd9, 0x40, 0x0c, 0x8b, 0x4c, 0x24, 0x0c, 0xd9, 0xff};
    uint8_t* m = rt.g.ptr(0x54ece0);
    if (!memcmp(m, st_fn, sizeof st_fn)) {
      uint32_t t = rt.make_thunk("saif", "SimpleTransformMulVec");
      rt.register_fast_thunk(t, ft_SimpleTransformMulVec, 0);
      m[0] = 0xe9; uint32_t rel = t - (0x54ece0 + 5); memcpy(m + 1, &rel, 4);
    } else fprintf(stderr, "[patch] SimpleTransformMulVec intrinsic: bytes differ, not applied\n");
  }
  if (!getenv("GTA_NO_INTRINSICS")) {
    static const uint8_t et_fn[] = {0x8b, 0x41, 0x14, 0x83, 0xec, 0x18, 0x85, 0xc0, 0x74, 0x45, 0x8b, 0x4c, 0x24, 0x20};
    uint8_t* m = rt.g.ptr(0x5334f0);
    if (!memcmp(m, et_fn, sizeof et_fn)) {
      uint32_t t = rt.make_thunk("saif", "EntityTransformFromObjSpace");
      rt.register_fast_thunk(t, ft_EntityTransformFromObjSpace, 8);
      m[0] = 0xe9; uint32_t rel = t - (0x5334f0 + 5); memcpy(m + 1, &rel, 4);
    } else fprintf(stderr, "[patch] EntityTransformFromObjSpace intrinsic: bytes differ, not applied\n");
  }
  if (!getenv("GTA_NO_INTRINSICS")) {
    static const uint8_t qsin_fn[] = {0x8b, 0x44, 0x24, 0x04, 0x8b, 0x4c, 0x24, 0x08, 0xd9, 0x40, 0x0c, 0xd8, 0x49, 0x0c};
    uint8_t* m = rt.g.ptr(0x4d00e0);
    if (!memcmp(m, qsin_fn, sizeof qsin_fn)) {
      uint32_t t = rt.make_thunk("saif", "QuatAngleInvSin");
      rt.register_fast_thunk(t, ft_QuatAngleInvSin, 0);
      m[0] = 0xe9; uint32_t rel = t - (0x4d00e0 + 5); memcpy(m + 1, &rel, 4);
    } else fprintf(stderr, "[patch] QuatAngleInvSin intrinsic: bytes differ, not applied\n");
  }
  if (!getenv("GTA_NO_INTRINSICS")) {
    static const uint8_t norm_fn[] = {0xd9, 0x41, 0x08, 0xd9, 0x41, 0x04, 0xd9, 0x01, 0xd9, 0xc0, 0xd8, 0xc9};
    uint8_t* m = rt.g.ptr(0x59c910);
    if (!memcmp(m, norm_fn, sizeof norm_fn)) {
      uint32_t t = rt.make_thunk("saif", "CVectorNormalise");
      rt.register_fast_thunk(t, ft_CVectorNormalise, 0);
      m[0] = 0xe9; uint32_t rel = t - (0x59c910 + 5); memcpy(m + 1, &rel, 4);
    } else fprintf(stderr, "[patch] CVectorNormalise intrinsic: bytes differ, not applied\n");
  }
  if (!getenv("GTA_NO_INTRINSICS")) {
    static const uint8_t cross_fn[] = {0x83, 0xec, 0x0c, 0x8b, 0x4c, 0x24, 0x18, 0x8b, 0x44, 0x24, 0x14, 0xd9, 0x41, 0x08};
    uint8_t* m = rt.g.ptr(0x59c730);
    if (!memcmp(m, cross_fn, sizeof cross_fn)) {
      uint32_t t = rt.make_thunk("saif", "CrossProduct");
      rt.register_fast_thunk(t, ft_CrossProduct, 0);
      m[0] = 0xe9; uint32_t rel = t - (0x59c730 + 5); memcpy(m + 1, &rel, 4);
    } else fprintf(stderr, "[patch] CrossProduct intrinsic: bytes differ, not applied\n");
  }
  if (!getenv("GTA_NO_INTRINSICS")) {
    static const uint8_t mul33_fn[] = {0x83, 0xec, 0x0c, 0x8b, 0x4c, 0x24, 0x18, 0x8b, 0x44, 0x24, 0x14, 0xd9, 0x41, 0x04};
    uint8_t* m = rt.g.ptr(0x59c810);
    if (!memcmp(m, mul33_fn, sizeof mul33_fn)) {
      uint32_t t = rt.make_thunk("saif", "Multiply3x3VecMat");
      rt.register_fast_thunk(t, ft_Multiply3x3VecMat, 0);
      m[0] = 0xe9; uint32_t rel = t - (0x59c810 + 5); memcpy(m + 1, &rel, 4);
    } else fprintf(stderr, "[patch] Multiply3x3VecMat intrinsic: bytes differ, not applied\n");
  }
  if (!getenv("GTA_NO_INTRINSICS")) {
    static const uint8_t inv_fn[] = {0x8b, 0x44, 0x24, 0x08, 0x33, 0xc9, 0x89, 0x48, 0x30, 0x89, 0x48, 0x34, 0x89, 0x48, 0x38};
    uint8_t* m = rt.g.ptr(0x59b920);
    if (!memcmp(m, inv_fn, sizeof inv_fn)) {
      uint32_t t = rt.make_thunk("saif", "CMatrixInvert");
      rt.register_fast_thunk(t, ft_CMatrixInvert, 0);
      m[0] = 0xe9; uint32_t rel = t - (0x59b920 + 5); memcpy(m + 1, &rel, 4);
    } else fprintf(stderr, "[patch] CMatrixInvert intrinsic: bytes differ, not applied\n");
  }
  if (!getenv("GTA_NO_INTRINSICS")) {
    static const uint8_t matvec_fn[] = {0x83, 0xec, 0x0c, 0x8b, 0x44, 0x24, 0x14, 0x8b, 0x4c, 0x24, 0x18, 0xd9, 0x40, 0x20};
    uint8_t* m = rt.g.ptr(0x59c890);
    if (!memcmp(m, matvec_fn, sizeof matvec_fn)) {
      uint32_t t = rt.make_thunk("saif", "CMatrixMulVec");
      rt.register_fast_thunk(t, ft_CMatrixMulVec, 0);
      m[0] = 0xe9; uint32_t rel = t - (0x59c890 + 5); memcpy(m + 1, &rel, 4);
    } else fprintf(stderr, "[patch] CMatrixMulVec intrinsic: bytes differ, not applied\n");
  }
  if (!getenv("GTA_NO_INTRINSICS")) {
    static const uint8_t mulmat_fn[] = {0x83, 0xec, 0x4c, 0x8b, 0x44, 0x24, 0x54, 0x8b, 0x4c, 0x24, 0x58, 0xd9, 0x40, 0x10};
    uint8_t* mm = rt.g.ptr(0x59be30);
    if (!memcmp(mm, mulmat_fn, sizeof mulmat_fn)) {
      uint32_t t = rt.make_thunk("saif", "CMatrixMulMat");
      rt.register_fast_thunk(t, ft_CMatrixMulMat, 0);
      mm[0] = 0xe9; uint32_t rel = t - (0x59be30 + 5); memcpy(mm + 1, &rel, 4);
    } else fprintf(stderr, "[patch] CMatrixMulMat intrinsic: bytes differ, not applied\n");
    static const uint8_t mul33mv_fn[] = {0x83, 0xec, 0x0c, 0x8b, 0x4c, 0x24, 0x14, 0x8b, 0x44, 0x24, 0x18, 0xd9, 0x41, 0x20};
    uint8_t* m3 = rt.g.ptr(0x59c790);
    if (!memcmp(m3, mul33mv_fn, sizeof mul33mv_fn)) {
      uint32_t t = rt.make_thunk("saif", "Multiply3x3MatVec");
      rt.register_fast_thunk(t, ft_Multiply3x3MatVec, 0);
      m3[0] = 0xe9; uint32_t rel = t - (0x59c790 + 5); memcpy(m3 + 1, &rel, 4);
    } else fprintf(stderr, "[patch] Multiply3x3MatVec intrinsic: bytes differ, not applied\n");
  }
  if (!getenv("GTA_NO_INTRINSICS")) {
    static const uint8_t cmp_fn[] = {0x55, 0x8b, 0xec, 0x57, 0x56, 0x53, 0x8b, 0x75, 0x0c, 0x8b, 0x7d, 0x08, 0xb0, 0xff};   // push ebp; mov ebp,esp; push edi/esi/ebx; mov esi,[ebp+c]; mov edi,[ebp+8]; mov al,ff
    uint8_t* m = rt.g.ptr(0x82abc0);
    if (!memcmp(m, cmp_fn, sizeof cmp_fn)) {
      uint32_t t = rt.make_thunk("saif", "StrICmp");
      rt.register_fast_thunk(t, ft_StrICmp, 0);
      m[0] = 0xe9; uint32_t rel = t - (0x82abc0 + 5); memcpy(m + 1, &rel, 4);
    } else fprintf(stderr, "[patch] stricmp intrinsic: bytes differ, not applied\n");
  }
  if (!getenv("GTA_NO_INTRINSICS")) {
    // The first 5 bytes at 0x4d3940 (jmp 4017fa, a trampoline) must stay intact: a stub at 0x156f044 reads the dword at
    // 0x4d3940 to compute a return target (searchlight creation, 0x493420), so patching there sent "Reuniting the Families" to 0xc03f4000.
    // Hook the real body at 0x4d3945 instead (the trampoline enters it with a normal stack).
    static const uint8_t blk_fn[] = {0x53, 0x56, 0x33, 0xf6, 0x85, 0xc0, 0x57, 0x7e, 0x24};   // push ebx; push esi; xor esi,esi; test eax,eax; push edi; jle
    uint8_t* m = rt.g.ptr(0x4d3945);
    if (!memcmp(m, blk_fn, sizeof blk_fn)) {
      uint32_t t = rt.make_thunk("saif", "GetAnimBlock");
      m[0] = 0xe9; uint32_t rel = t - (0x4d3945 + 5); memcpy(m + 1, &rel, 4);
    } else fprintf(stderr, "[patch] anim block lookup intrinsic: bytes differ, not applied\n");
  }
  if (!getenv("GTA_NO_INTRINSICS")) {
    static const uint8_t sphere_fn[] = {0x90, 0xe9, 0xd1, 0xae, 0xfe, 0xff};   // nop; jmp 0x401487 (sub esp,0xc8; jmp 0x4165b6)
    static const uint8_t line_fn[]   = {0x83, 0xec, 0x28, 0x8b, 0x54, 0x24, 0x38};   // sub esp,0x28; mov edx,[esp+0x38]
    uint8_t* ms = rt.g.ptr(0x4165b0);
    uint8_t* ml = rt.g.ptr(0x413ac0);
    if (!memcmp(ms, sphere_fn, sizeof sphere_fn)) {
      uint32_t t = rt.make_thunk("saif", "TestSphereTriPrecheck");
      rt.register_fast_thunk(t, ft_TestSphereTriangle, 0);
      ms[0] = 0xe9; int32_t rj = int32_t(t - (0x4165b0u + 5)); memcpy(ms + 1, &rj, 4);
      ms[5] = 0x90;
    } else {
      fprintf(stderr, "[patch] TestSphereTriangle intrinsic: bytes differ, not applied\n");
    }
    if (!memcmp(ml, line_fn, sizeof line_fn)) {
      uint32_t t = rt.make_thunk("saif", "ProcessLineTriPrecheck");
      rt.register_fast_thunk(t, ft_TestLineTriangle, 0);
      ml[0] = 0xe9; int32_t rj = int32_t(t - (0x413ac0u + 5)); memcpy(ml + 1, &rj, 4);
      ml[5] = 0x90; ml[6] = 0x90;
    } else {
      fprintf(stderr, "[patch] TestLineTriangle intrinsic: bytes differ, not applied\n");
    }
    static const uint8_t pl_fn[] = {0x83, 0xec, 0x44, 0x8b, 0x4c, 0x24, 0x54};   // sub esp,0x44; mov ecx,[esp+0x54]
    uint8_t* mpl = rt.g.ptr(0x4140f0);
    if (!memcmp(mpl, pl_fn, sizeof pl_fn)) {
      uint32_t cur = rt.g.heap_alloc(0x100);
      if (cur) {
        uint32_t t = rt.make_thunk("saif", "ProcessLineTriFullPrecheck");
        rt.register_fast_thunk(t, ft_ProcessLineTriPrecheck, 0);
        uint8_t* s = rt.g.ptr(cur);
        // call t; test al,al; jne +1; ret; sub esp,0x44; mov ecx,[esp+0x54]; jmp 0x4140f7
        s[0] = 0xe8; int32_t r0 = int32_t(t - (cur + 5)); memcpy(s + 1, &r0, 4);
        s[5] = 0x84; s[6] = 0xc0; s[7] = 0x75; s[8] = 0x01; s[9] = 0xc3;
        memcpy(s + 10, pl_fn, 7);
        s[17] = 0xe9; int32_t r1 = int32_t(0x4140f7u - (cur + 22)); memcpy(s + 18, &r1, 4);
        mpl[0] = 0xe9; int32_t rj = int32_t(cur - (0x4140f0u + 5)); memcpy(mpl + 1, &rj, 4);
        mpl[5] = 0x90; mpl[6] = 0x90;
      }
    } else {
      fprintf(stderr, "[patch] ProcessLineTriFullPrecheck intrinsic: bytes differ, not applied\n");
    }
    static const uint8_t im3d_fn[] = {0x8b, 0x44, 0x24, 0x20, 0x8b, 0x4c, 0x24, 0x18, 0x83, 0xc0, 0x08, 0x83, 0xc1, 0x08};
    uint8_t* mim = rt.g.ptr(0x80e5ef);
    if (!memcmp(mim, im3d_fn, sizeof im3d_fn)) {
      uint32_t cur = rt.g.heap_alloc(0x40);
      if (cur) {
        uint32_t t = rt.make_thunk("saif", "Im3DCopy16");
        rt.register_fast_thunk(t, ft_Im3DCopy16, 0);
        uint8_t* s = rt.g.ptr(cur);
        // push edx (52); call t (e8 r0); add esp,4 (83 c4 04); jmp 0x80e61d (e9 r1)
        s[0] = 0x52;
        s[1] = 0xe8; int32_t r0 = int32_t(t - (cur + 6)); memcpy(s + 2, &r0, 4);
        s[6] = 0x83; s[7] = 0xc4; s[8] = 0x04;
        s[9] = 0xe9; int32_t r1 = int32_t(0x80e61du - (cur + 14)); memcpy(s + 10, &r1, 4);
        mim[0] = 0xe9; int32_t rj = int32_t(cur - (0x80e5efu + 5)); memcpy(mim + 1, &rj, 4);
        memset(mim + 5, 0x90, 9);
      }
    } else {
      fprintf(stderr, "[patch] Im3DCopy16 intrinsic: bytes differ, not applied\n");
    }
    static const uint8_t cw_fn[] = {0x55, 0x8b, 0xec, 0x51, 0x9b, 0xd9, 0x7d, 0xfc};   // push ebp; mov ebp,esp; push ecx; fstcw [ebp-4]
    uint8_t* mc = rt.g.ptr(0x82e8a7);
    if (!memcmp(mc, cw_fn, sizeof cw_fn)) {
      uint32_t t = rt.make_thunk("saif", "Control87");
      rt.register_fast_thunk(t, ft_Control87, 0);
      mc[0] = 0xe9; int32_t rj = int32_t(t - (0x82e8a7u + 5)); memcpy(mc + 1, &rj, 4);
    } else {
      fprintf(stderr, "[patch] Control87 intrinsic: bytes differ, not applied\n");
    }
    // Native ARM64 floor/ceil/modf bypass CRT _control87 rounding-mode switches (zero mrs/msr fpcr flushes).
    {
      uint32_t fva = rt.g.heap_alloc(8);
      if (fva) {
        g_math_ret_va = fva;
        auto hook_dmath = [&](uint32_t va, const char* name, FastThunkFn fn, const uint8_t* pat, size_t len) {
          uint8_t* m = rt.g.ptr(va);
          if (memcmp(m, pat, len) != 0) { fprintf(stderr, "[patch] %s: bytes differ, not applied\n", name); return; }
          uint32_t stub = rt.g.heap_alloc(0x20);
          if (!stub) return;
          uint32_t t = rt.make_thunk("saif", name);
          rt.register_fast_thunk(t, fn, 0);
          uint8_t* s = rt.g.ptr(stub);
          size_t k = 0;
          s[k++] = 0x51;  // push ecx
          s[k++] = 0x52;  // push edx
          s[k++] = 0xe8;  // call t
          int32_t r0 = int32_t(t - (stub + uint32_t(k) + 4));
          memcpy(s + k, &r0, 4); k += 4;
          s[k++] = 0x5a;  // pop edx
          s[k++] = 0x59;  // pop ecx
          s[k++] = 0xdd; s[k++] = 0x05;  // fld qword ptr [fva]
          memcpy(s + k, &fva, 4); k += 4;
          s[k++] = 0xc3;  // ret
          m[0] = 0xe9;
          int32_t rj = int32_t(stub - (va + 5));
          memcpy(m + 1, &rj, 4);
          fprintf(stderr, "[patch] native %s enabled (0x%x)\n", name, va);
        };
        static const uint8_t kFloorCeil[8] = {0x55, 0x8b, 0xec, 0x51, 0x51, 0x53, 0x56, 0xbe};
        static const uint8_t kModf[8]      = {0x55, 0x8b, 0xec, 0x51, 0x51, 0x53, 0x56, 0x57};
        hook_dmath(0x828a60, "Floor", ft_Floor, kFloorCeil, sizeof kFloorCeil);
        hook_dmath(0x82ba31, "Ceil",  ft_Ceil,  kFloorCeil, sizeof kFloorCeil);
        hook_dmath(0x82b328, "Modf",  ft_Modf,  kModf,      sizeof kModf);
      }
    }
    struct { uint32_t va; const char* name; FastThunkFn fn; const uint8_t* pat; size_t len; } skin_hooks[] = {
      {0x7caad0u, "RwSkinRigid", ft_RwSkinRigid,
        (const uint8_t*)"\x55\x8b\xec\x53\x56\x57", 6},
      {0x7cab80u, "RwSkinIndexedRigid", ft_RwSkinIndexedRigid,
        (const uint8_t*)"\x55\x8b\xec\x53\x56\x57", 6},
      {0x7cac60u, "RwSkinMatrixBlend", ft_RwSkinMatrixBlend,
        (const uint8_t*)"\x53\x8b\xdc\x51\x83\xe4\xf0\x83\xc4\x04\x55\x8b\xec\x83\xec\x18", 16},
    };
    for (auto& sk : skin_hooks) {
      uint8_t* ms = rt.g.ptr(sk.va);
      if (!memcmp(ms, sk.pat, sk.len)) {
        uint32_t t = rt.make_thunk("saif", sk.name);
        rt.register_fast_thunk(t, sk.fn, 0);
        ms[0] = 0xe9; int32_t rj = int32_t(t - (sk.va + 5)); memcpy(ms + 1, &rj, 4);
      } else {
        fprintf(stderr, "[patch] %s intrinsic: bytes differ, not applied\n", sk.name);
      }
    }
    static const uint8_t rwv_fn[] = {0x55, 0x8b, 0xec, 0x8b, 0x45, 0x10, 0xa9, 0x0f, 0x00, 0x00, 0x00, 0x74, 0x11};
    uint8_t* mrw = rt.g.ptr(0x80d570);
    if (!memcmp(mrw, rwv_fn, sizeof rwv_fn)) {
      uint32_t t = rt.make_thunk("saif", "RwV3dTransformPoint");
      rt.register_fast_thunk(t, ft_RwV3dTransformPoint, 0);
      mrw[0] = 0xe9; int32_t rj = int32_t(t - (0x80d570u + 5)); memcpy(mrw + 1, &rj, 4);
    } else {
      fprintf(stderr, "[patch] RwV3dTransformPoint intrinsic: bytes differ, not applied\n");
    }
    static const uint8_t sq_fn[11] = {0x8d, 0x4f, 0xe8, 0x8b, 0x11, 0x8b, 0x41, 0x04, 0x8b, 0x49, 0x08};
    uint8_t* msq = rt.g.ptr(0x710df2);
    if (!memcmp(msq, sq_fn, sizeof sq_fn)) {
      uint32_t cur = rt.g.heap_alloc(0x60);
      if (cur) {
        uint32_t t = rt.make_thunk("saif", "ShadowCopyQuads");
        rt.register_fast_thunk(t, ft_ShadowCopyQuads, 0);
        uint8_t* s = rt.g.ptr(cur);
        // push [esp+0x18]; push esi; push edi; call t; pop edi; add esp,4; pop edx; mov [esp+0x18],edx; test edx,edx; je 0x710f95; <orig 11>; jmp 0x710dfd
        size_t o = 0;
        s[o++] = 0xff; s[o++] = 0x74; s[o++] = 0x24; s[o++] = 0x18;
        s[o++] = 0x56;
        s[o++] = 0x57;
        s[o++] = 0xe8; int32_t r0 = int32_t(t - (cur + o + 4)); memcpy(s + o, &r0, 4); o += 4;
        s[o++] = 0x5f;
        s[o++] = 0x83; s[o++] = 0xc4; s[o++] = 0x04;
        s[o++] = 0x5a;
        s[o++] = 0x89; s[o++] = 0x54; s[o++] = 0x24; s[o++] = 0x18;
        // Keep EBP (0xc4b954 idx count) and EBX (0xc4b950 vtx count) in sync for 0x7110f1 flush check!
        s[o++] = 0x8b; s[o++] = 0x2d; uint32_t a_ni = 0xc4b954u; memcpy(s + o, &a_ni, 4); o += 4;
        s[o++] = 0x8b; s[o++] = 0x1d; uint32_t a_nv = 0xc4b950u; memcpy(s + o, &a_nv, 4); o += 4;
        s[o++] = 0x85; s[o++] = 0xd2;
        s[o++] = 0x0f; s[o++] = 0x84; int32_t r_done = int32_t(0x710f95u - (cur + o + 4)); memcpy(s + o, &r_done, 4); o += 4;
        memcpy(s + o, sq_fn, 11); o += 11;
        s[o++] = 0xe9; int32_t r_cont = int32_t(0x710dfdu - (cur + o + 4)); memcpy(s + o, &r_cont, 4);
        msq[0] = 0xe9; int32_t rj = int32_t(cur - (0x710df2u + 5)); memcpy(msq + 1, &rj, 4);
        memset(msq + 5, 0x90, 6);
      }
    } else {
      fprintf(stderr, "[patch] ShadowCopyQuads intrinsic: bytes differ, not applied\n");
    }
    struct { uint32_t va; const char* name; FastThunkFn fn; const uint8_t* pat; size_t len; } rw_state_hooks[] = {
      {0x7fc2d0u, "RwD3D9SetRenderState", ft_RwD3D9SetRenderState,
        (const uint8_t*)"\x8b\x44\x24\x04\x8b\x4c\x24\x08\x39\x0c\xc5\xd0\x91\xc9\x00", 15},
      {0x7fc320u, "RwD3D9GetRenderState", ft_RwD3D9GetRenderState,
        (const uint8_t*)"\x8b\x44\x24\x04\x8b\x54\x24\x08\x8b\x0c\xc5\xd0\x91\xc9\x00", 15},
      {0x7fc340u, "RwD3D9SetTextureStageState", ft_RwD3D9SetTextureStageState,
        (const uint8_t*)"\x8b\x4c\x24\x04\x8b\x54\x24\x08\x8b\xc1\x56", 11},
      {0x7fc3a0u, "RwD3D9GetTextureStageState", ft_RwD3D9GetTextureStageState,
        (const uint8_t*)"\x8b\x44\x24\x04\x8b\x54\x24\x08\x8b\xc8\xc1\xe1\x05", 13},
    };
    for (auto& rh : rw_state_hooks) {
      uint8_t* mr = rt.g.ptr(rh.va);
      if (!memcmp(mr, rh.pat, rh.len)) {
        uint32_t t = rt.make_thunk("saif", rh.name);
        rt.register_fast_thunk(t, rh.fn, 0);
        mr[0] = 0xe9; int32_t rj = int32_t(t - (rh.va + 5)); memcpy(mr + 1, &rj, 4);
      } else {
        fprintf(stderr, "[patch] %s intrinsic: bytes differ, not applied\n", rh.name);
      }
    }
    // Whole-loop collision accelerators (bypass per-triangle JIT->thunk overhead in CCollision).
    auto install_stub = [&](uint32_t va, const char* name, FastThunkFn fn, const uint8_t* pat, size_t plen, auto emit) {
      uint8_t* m = rt.g.ptr(va);
      if (memcmp(m, pat, plen)) { fprintf(stderr, "[patch] %s intrinsic: bytes differ, not applied\n", name); return; }
      uint32_t cur = rt.g.heap_alloc(0x40);
      if (!cur) return;
      uint32_t t = rt.make_thunk("saif", name);
      rt.register_fast_thunk(t, fn, 0);
      uint8_t* s = rt.g.ptr(cur);
      emit(s, cur, t);
      m[0] = 0xe9; int32_t rj = int32_t(cur - (va + 5)); memcpy(m + 1, &rj, 4);
      for (size_t i = 5; i < plen; i++) m[i] = 0x90;
    };
    install_stub(0x73f820u, "LineTriLoop", ft_LineTriLoop,
      (const uint8_t*)"\x0f\xbf\x7c\x24\x14\x8b\x4e\x18", 8,
      [](uint8_t* s, uint32_t cur, uint32_t t) {
        // push esi; call t; add esp,4; test eax,eax; jne 0x73f879; jmp 0x73f8ae
        s[0] = 0x56;
        s[1] = 0xe8; int32_t r0 = int32_t(t - (cur + 6)); memcpy(s + 2, &r0, 4);
        s[6] = 0x83; s[7] = 0xc4; s[8] = 0x04;
        s[9] = 0x85; s[10] = 0xc0;
        s[11] = 0x0f; s[12] = 0x85; int32_t r1 = int32_t(0x73f879u - (cur + 17)); memcpy(s + 13, &r1, 4);
        s[17] = 0xe9; int32_t r2 = int32_t(0x73f8aeu - (cur + 22)); memcpy(s + 18, &r2, 4);
      });
    install_stub(0x418bc4u, "SphereTriLoopRange", ft_SphereTriLoopRange,
      (const uint8_t*)"\x0f\xbf\x77\x18\x0f\xbf\x47\x1a", 8,
      [](uint8_t* s, uint32_t cur, uint32_t t) {
        // push ebx; push edi; call t; add esp,8; jmp 0x418c1a
        s[0] = 0x53; s[1] = 0x57;
        s[2] = 0xe8; int32_t r0 = int32_t(t - (cur + 7)); memcpy(s + 3, &r0, 4);
        s[7] = 0x83; s[8] = 0xc4; s[9] = 0x08;
        s[10] = 0xe9; int32_t r1 = int32_t(0x418c1au - (cur + 15)); memcpy(s + 11, &r1, 4);
      });
    install_stub(0x418c40u, "SphereTriLoopAll", ft_SphereTriLoopAll,
      (const uint8_t*)"\x33\xff\x8b\x4b\x1c\x8b\x53\x18", 8,
      [](uint8_t* s, uint32_t cur, uint32_t t) {
        // push ebx; push esi; call t; add esp,8; mov ebp,eax; mov edi,[esp+0x4c]; jmp 0x418c88
        s[0] = 0x53; s[1] = 0x56;
        s[2] = 0xe8; int32_t r0 = int32_t(t - (cur + 7)); memcpy(s + 3, &r0, 4);
        s[7] = 0x83; s[8] = 0xc4; s[9] = 0x08;
        s[10] = 0x89; s[11] = 0xc5;
        s[12] = 0x8b; s[13] = 0x7c; s[14] = 0x24; s[15] = 0x4c;
        s[16] = 0xe9; int32_t r1 = int32_t(0x418c88u - (cur + 21)); memcpy(s + 17, &r1, 4);
      });
    install_stub(0x41a76bu, "SphereTriLoopBoolRange", ft_SphereTriLoopBoolRange,
      (const uint8_t*)"\x8b\x54\x24\x18\x8b\x4c\x24\x1c", 8,
      [](uint8_t* s, uint32_t cur, uint32_t t) {
        // push edi; push esi; call t; add esp,8; test eax,eax; jne 0x41a72e; jmp 0x41a7a7
        s[0] = 0x57; s[1] = 0x56;
        s[2] = 0xe8; int32_t r0 = int32_t(t - (cur + 7)); memcpy(s + 3, &r0, 4);
        s[7] = 0x83; s[8] = 0xc4; s[9] = 0x08;
        s[10] = 0x85; s[11] = 0xc0;
        s[12] = 0x0f; s[13] = 0x85; int32_t r1 = int32_t(0x41a72eu - (cur + 18)); memcpy(s + 14, &r1, 4);
        s[18] = 0xe9; int32_t r2 = int32_t(0x41a7a7u - (cur + 23)); memcpy(s + 19, &r2, 4);
      });
    install_stub(0x41a7c4u, "SphereTriLoopBoolAll", ft_SphereTriLoopBoolAll,
      (const uint8_t*)"\x0f\xbf\xf0\x4e\x78\x2c\x8d\x14", 8,
      [](uint8_t* s, uint32_t cur, uint32_t t) {
        // movsx eax,ax; push eax; push ebp; push ecx; push edi; call t; add esp,16; test eax,eax; jne 0x41a72e; jmp 0x41a7f6
        s[0] = 0x0f; s[1] = 0xbf; s[2] = 0xc0;
        s[3] = 0x50; s[4] = 0x55; s[5] = 0x51; s[6] = 0x57;
        s[7] = 0xe8; int32_t r0 = int32_t(t - (cur + 12)); memcpy(s + 8, &r0, 4);
        s[12] = 0x83; s[13] = 0xc4; s[14] = 0x10;
        s[15] = 0x85; s[16] = 0xc0;
        s[17] = 0x0f; s[18] = 0x85; int32_t r1 = int32_t(0x41a72eu - (cur + 23)); memcpy(s + 19, &r1, 4);
        s[23] = 0xe9; int32_t r2 = int32_t(0x41a7f6u - (cur + 28)); memcpy(s + 24, &r2, 4);
      });
    install_stub(0x1564e08u, "HoodlumLineTriLoop", ft_HoodlumLineTriLoop,
      (const uint8_t*)"\x8a\x44\x24\x54\x84\xc0\x74\x17", 8,
      [](uint8_t* s, uint32_t cur, uint32_t t) {
        // push esi; push edi; call t; add esp,8; test eax,eax; jne 0x1564e7d; jmp 0x1564e74
        s[0] = 0x56; s[1] = 0x57;
        s[2] = 0xe8; int32_t r0 = int32_t(t - (cur + 7)); memcpy(s + 3, &r0, 4);
        s[7] = 0x83; s[8] = 0xc4; s[9] = 0x08;
        s[10] = 0x85; s[11] = 0xc0;
        s[12] = 0x0f; s[13] = 0x85; int32_t r1 = int32_t(0x1564e7du - (cur + 18)); memcpy(s + 14, &r1, 4);
        s[18] = 0xe9; int32_t r2 = int32_t(0x1564e74u - (cur + 23)); memcpy(s + 19, &r2, 4);
      });
    {
      static const uint8_t tsb_pat[] = {0x8b, 0x4c, 0x24, 0x04, 0xd9, 0x01, 0x8b, 0x54, 0x24, 0x08};
      uint8_t* m = rt.g.ptr(0x4120c0u);
      if (!memcmp(m, tsb_pat, sizeof tsb_pat)) {
        uint32_t t = rt.make_thunk("saif", "TestSphereBox");
        rt.register_fast_thunk(t, ft_TestSphereBox, 0);
        m[0] = 0xe9; int32_t rj = int32_t(t - (0x4120c0u + 5)); memcpy(m + 1, &rj, 4);
        memset(m + 5, 0x90, 5);
      } else {
        fprintf(stderr, "[patch] TestSphereBox intrinsic: bytes differ, not applied\n");
      }
    }
  }
  for (auto& p : patches) {
    uint8_t* m = rt.g.ptr(p.va);
    if (memcmp(m, p.expect.data(), p.expect.size()) != 0) { fprintf(stderr, "[patch] %s: bytes at 0x%x differ, not applied\n", p.what, p.va); continue; }
    memcpy(m, p.replace.data(), p.replace.size());
  }
}

}  // namespace gta
