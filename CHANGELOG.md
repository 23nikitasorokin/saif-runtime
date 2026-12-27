# Changelog — Saif Fork vs Upstream `saif-runtime` `v3.0.5`

Base upstream commit: `cae7049` (`saif-runtime` v3.0.5).  
All changes below are verified on macOS 27.3 (Apple M1, 8 GB RAM, `arm64`) with clean `gta_sa.exe` 1.0 US + SA-MP `0.3.7-R5`, clean-room GPL-2.0.

## Highlights (Verified Measurements)

| Scenario (Apple M1, 8 GB) | Measured FPS | CPU / frame | GPU / frame |
|---|---:|---:|---:|
| Free driving / highway | **144–155** | 3.4–5.2 ms | 4.7–7.4 ms |
| Interiors | **~147** | 6.8 ms | 7.4 ms |
| Live SA-MP server (`GTA_DRAW_DIST=1.8`) | **102–133** | 5.6–8.2 ms | 5.0–6.1 ms |
| Clean City Hall baseline (local test range) | **148.1** | 5.1 ms | 5.6 ms |
| 40 vehicles @ LS Airport | **107–120** | 7.1–7.6 ms | 4.7–6.7 ms |
| Heavy crowd `/stress 2` (60 static `CActor` + 25 cars) | **67–81** | 11.2–13.7 ms | 5.8–8.1 ms |
| Live NPC crowd `/stress 2` (60 real running `open.mp` NPCs + 25 cars) | **98.6–100.3** | 9.87–10.07 ms | 7.98–9.87 ms |

---

## Performance — Metal Renderer (`src/gfx_metal.mm`)
- **True zero-ARC fast paths in `get_texture_raw` & `pass_raw` (`add2674`)** — returns borrowed `(__bridge void*)` pointers directly from `textures[id]` and `enc` without routing through `id<MTL*>` autoreleased return values.
- **Static pre-expanded `fan_ib` for non-indexed `D3DPT_TRIANGLEFAN` draws (`3171678`)** — allows non-indexed fans (`<= 256` prims, ~20.3% of draws in `/stress 2`) onto the static VB cache path and skips ring IB allocation and fan expansion loops.
- **`EncImps` extended to `apply_state` + `ctz` dynamic-path stream loop (`83cbd14`)** — eliminates remaining `objc_msgSend` calls on render-state updates.
- **Direct Metal encoder IMP caching (`EncImps`)** — caches `class_getMethodImplementation` pointers for `setRenderPipelineState:`, `setVertexBytes:`, `setVertexBufferOffset:`, `setVertexBuffer:`, `setFragmentBytes:`, `setFragmentTexture:`, `setFragmentSamplerState:`, `drawIndexedPrimitives:`, and `drawPrimitives:`, removing `objc_msgSend` lookup overhead across ~1.5–2.5M calls per 5s.
- **Cached `(vdecl, fvf) -> (Layout, used, lhash)` + `ctz` stream loops + redundant `setVertexBufferOffset:` skip** (`4110559`) — eliminates per-draw layout recomputation, FNV hashing, and ~45 empty stream-loop iterations per draw call.
- **Cached ring-buffer pointers (`pool_ptr[3]`)** — eliminates `objc_msgSend(contents)` inside `ring_alloc_fast`, `ring_alloc`, and `upload`.
- **Disabled texture-stage early-out (`nstages`)** — skips stages 1–3 on fixed-function draws where `D3DTOP_DISABLE` is active (most SA-MP draws).
- **Specialized fixed-function shaders** — `ffs_no_alpha_test` (enables Early-Z), `ffs_1s_at`, `ffs_1s_opaque`, `ffs_1s_mod_at`, `ffs_1s_mod_opaque`, `ffs_2s_at`, `ffs_2s_opaque`, and `fvs_1s`/`fvs_2s`.
- **State-generation caching (`rs_gen`, `ss_gen`, `pso_gen`, `vu_gen`, `fu_gen`)** — skips redundant `HVU`/`HFU` rebuilds, sampler lookups, pipeline lookups, and render-state re-application.
- **Zero-ARC hot draw path** — `__unsafe_unretained` encoder/buffers/textures, `get_texture_raw`, `pass_raw`, `ring_alloc_fast`, and per-frame autorelease pool.
- **ARM64 NEON `convert_vertices`** — branchless `vst1q_u32` fast paths for common interleaved layouts (pos, pos+col, pos+col+uv0, pos+nrm+col+uv0, pos+nrm+col+uv0+uv1).
- **Removed redundant `color -> front` blit** in `MetalGfx::present`.
- **Sub-rect reused readback** for surface copies.
- **Flat `vcache`/`icache` and texture lookup tables**, non-atomic render counters.

## Performance — JIT, Intrinsics & OS (`src/jit.cpp`, `src/patches.cpp`, `src/win32_kernel.cpp`, `src/vfs.cpp`)
- **JIT 2.0: `tbl_` in `x29`, in-place `d8..d15` x87 register cache, lazy `FTOP` & 8-JCC superblocks (`src/jit.cpp`)** — eliminates `ldr [XCTX, #O_TBL]` on indirect jumps/`fast_thunk` returns, keeps x87 `ST(0..7)` live in callee-saved `d8..d15` with in-place arithmetic and lazy `O_FTOP` updates, and merges up to 8 forward `JCC` edges into straight-line superblocks (`GTA_JIT_CHECK=1` verified). Combined with the native intrinsics below, pushed 60-NPC `/stress 2` from **67.2–67.3 FPS (`13.4 ms CPU`) -> 98.6–100.3 FPS (`p50=9.75–10.01 ms`, `cpu=9.87–10.07 ms`, `p99=12.16–12.29 ms`)**.
- **Removed SA-MP R5 per-frame `Sleep(1)` hook (`0x300a23e0`, `src/samp.cpp`)** — `0x53e935` was jumping into SA-MP's `push 1; call Sleep; jmp 0x561a80`, forcing a `~1 ms` macOS `nanosleep` (`__semwait_signal`, `7.07%` CPU) on every frame; NOPed cleanly under `!lock_fps` (**68.7 -> 78.3 FPS**).
- **Native ARM64 NEON RenderWare SSE skinning (`0x7caad0`, `0x7cab80`, `0x7cac60`), `CMatrix` (`0x59be30`, `0x59c790`), & `RwV3dTransformPoint` (`0x80d570`)** — replaces `_rpSkinIntelSSE*` (`3.16%+`), `CMatrix::operator*` (`1.54%`), `Multiply3x3MatVec` (`0.29%`), and `RwV3dTransformPoint` (`0.62%`) with direct leaf ARM64 NEON `vfmaq_n_f32` fast thunks.
- **Native `CShadowVolume::Render` quad batch copy (`0x710df2`), RW D3D9 state trackers (`0x7fc2d0/320/340/3a0`), & `IDirect3DVertexBuffer9/IndexBuffer9::Lock/Unlock` fast thunks (`src/patches.cpp`, `src/d3d9.cpp`)** — accelerates immediate shadow volume emission, RenderWare RS/TSS cache bookkeeping, and D3D9 dynamic buffer locks (`~1M/10s`) while skipping `lock_log` churn on dynamic VBs.
- **Generic single-stream 3D NEON `convert_vertices` (`src/gfx_metal.mm`)** — templated `vst1q_u32` fast path (`convert_3d_neon`) covering all 16 single-stream 3D `Pos`/`Nrm`/`Col`/`UV0`/`UV1` combinations (`convert_vertices`: `6.08% -> 4.02%`).
- **Native ARM64 `PUSHAD`/`POPAD` (`0x60`/`0x61`)** in `src/jit.cpp` — eliminates the majority of Unicorn fallbacks inside SA-MP hooks.
- **Indirect `fast_thunk` trampolines in `Jit::tbl_` (`5757ddb`, `24c23a9`, `3b4cac5`)** — dedicated 64 KB `MAP_JIT` arena (`fast_cache_`) reinstalled in `Jit::flush()` for 18 hot D3D9 COM methods (`DrawPrimitive`, `DrawIndexedPrimitive`, `DrawPrimitiveUP`, `DrawIndexedPrimitiveUP`, `SetTexture`, `SetRenderState`, `SetTextureStageState`, `SetSamplerState`, `SetIndices`, `SetStreamSource`, `SetTransform`, `SetMaterial`, `SetLight`, `LightEnable`, `SetFVF`, `SetVertexDeclaration`, `SetVertexShader`, `SetPixelShader`) plus `SetSampFog` and `SetScissorRect` equality early-out.
- **Trimmed `fast_thunk` prologue/epilogue (`3171678`, `316ca3e`)** — leverages AAPCS64 callee-saved registers (`r[2,3,6,7]` no longer saved/reloaded), drops unused `mrs_nzcv`/`str` save (~12.6M calls/5s), and disables `O_BUDGET` decrement on direct `emit_exit` fast_thunk returns.
- **Paired `ldp_x` dispatch & budget-check removal on `ret` / `fast_thunk` (`4d0ef0c`)** — loads `entry.eip` and `entry.code` in a single instruction and removes redundant `O_BUDGET` load/sub/store churn from function returns.
- **Native 8-bit `mul`/`imul` (`d312b06`)** — eliminates SA-MP `onfoot` sync `imulb` Unicorn fallbacks on real running players (**`31,722 -> 366`**, **-98.8%**).
- **O(log N) guest heap free-list (`1580ada`)** — replaced `std::multimap` with `std::set<std::pair<uint32_t, uint32_t>>` in `src/guest.h` / `src/guest.cpp`, removing `O(N)` `equal_range` scans on `HeapFree` (~261 ms/5s under 60-NPC packet churn). Improved real-NPC `/stress 2` from **43.6–46.7 FPS (`20.2–21.7 ms CPU`)** to **53.9–61.1 FPS (`15.2–17.3 ms CPU`, +31%)** and clean City Hall to **148.1 FPS**.
- **Stack-allocated `StateGuard` & zero-alloc text cache key (`f71e342`)** — eliminated ~570 MB/5s heap churn in `src/d3dx9.cpp` and raised text cache `512 -> 2048`.
- **Native `CrossProduct` (`0x59c730`) & cached `getenv()` in `samp_tick` (`afc8fe6`)** — eliminates `os_unfair_lock` contention inside `samp_tick()` (16 hits in live `sample`) and replaces x87 `CrossProduct` with a direct leaf `fast_thunk`. Clean City Hall improved **132.9 -> 138.9 FPS** (`p95: 11.45 -> 9.59 ms`).
- **Native NEON `Im3DCopy16` (`0x80e5ef`) (`22e50d4`) & `HVU` split into `SceneVU` (`buffer(2)`) + `DrawVU` (`buffer(1)`)** — collapses the Im3D `0x24 -> 0x10` vertex copy loop (`2.52%`, vanished from JIT top-12) and splits `1,552 B HVU` into `1,088 B SceneVU` (updated on `svu_gen`, ~5–15×/frame) and `480 B DrawVU` (**3.2× smaller** per-draw upload). `/stress 2` improved to **67.2–67.3 FPS (`cpu=13.42–13.47 ms`, `p50=14.75 ms`, `p95=16.22 ms`, `p99=16.94 ms`, `gpu=6.56 ms`, `gta_sa JIT=50.8%`)**, `0` crashes, `skipped=0`.
- **Non-intrusive 2 kHz PC sampler `GTA_JIT_PROF=1` (`64c7987`)** — samples main thread ARM64 PC without disabling `fast_thunks`, printing exact `gta_sa.exe`/`samp.dll`/`host` breakdown into the session log.
- **Full native ARM64 `CCollision::TestSphereTriangle` (`e9fff83`)** — replaces `0x4165b0` end-to-end with zero x87/nested calls (**10× faster**, vanished from JIT top-30; `/stress 2`: **52.5 -> 56.2 FPS**, `cpu: 18.3 -> 16.4 ms`).
- **Full native O(1)-hash `CShadowVolume` loop & `CEntity::GetIsTouching` (`52277c5`, `7c7b2f7`)** — collapses `0x70fd25..0x7100ff` (and ~300k/s `ft_EdgeToggle3` calls) into a single native call with a generation-stamped 2048-slot hash table (live `ebx`/`esi` passed via stack stub), plus native `0x5344b0` (`/stress 2`: **56.2 -> 64.2 FPS**, `cpu: 16.4 -> 14.2 ms`).
- **Full native `CCollision::TestLineTriangle` (`0x413ac0`), `Control87` (`0x82e8a7`), `ProcessLineTriangle` precheck (`0x4140f0`), & `XYZRHW` NEON fast path (`db45c23`, `7c7b2f7`)** — eliminates `TestLineTriangle`, CRT `fstcw`/`fldcw` fallbacks, and scalar `XYZRHW` UI vertex conversion (**64.0–64.9 FPS steady-state, peak 68.9 FPS**, `cpu=14.17–14.56 ms`, `p50=15.33 ms`, `p95=16.60 ms`, `0` crashes, `skipped=0`).
- **Native ARM64 collision plane early-out pre-checks (`0x4165b0` `TestSphereTriangle`, `0x413ac0` `ProcessLineTriangle`) (`c00ca2e`)** — executes the x87 `int16_t -> float` plane distance / crossing test in native C++ (`1e-5f` safety margin, stubs allocated via `heap_alloc` to keep `samp.dll` anchored at `0x30000000`), jumping to the original GTA:SA body only on potential hits. Improved autonomous `/stress 2` (60 real NPCs + 25 cars, `~3,000 draws/frame`) from **44.1–45.4 FPS (`cpu=20.85–21.48 ms`)** to **51.9–52.6 FPS (`cpu=17.82–18.11 ms`, +15.9% FPS, -3.1 ms CPU/frame)**, `0` crashes.
- **Direct leaf `fast_thunk` dispatch (`src/guest.h`, `src/jit.cpp`, `src/patches.cpp`, `src/samp.cpp`)** — bypasses `exit_stub_`/`Jit::run`/`on_thunk`/`std::function` with a direct ARM64 `blr` + hash-table return dispatch for 11 hottest pure-leaf intrinsics (`RwMatrixMultiply`, `CMatrixMulVec`, `CMatrixInvert`, `EdgeToggle3`, `EntityTransformFromObjSpace`, `SimpleTransformMulVec`, `QuatAngleInvSin`, `CVectorNormalise`, `Multiply3x3VecMat`, `SampObjFindByGtaPtr`, `StrICmp`).
- **97.3% Unicorn fallback reduction (`16,132 -> ~400` in `/stress 2`)** — native `STD`, `DF=1` support in `SCASB`/`CMPSB`, native `REPE CMPSD`, and 0-instruction collapse of `push ss; pop ss` (`0x16 0x17` @ `0xcb73f2`). Combined JIT series improved `/stress 2` from **52.5–55.6 FPS** (`16.6–17.7 ms CPU`) to **64.0–71.1 FPS** (`12.8–14.3 ms CPU`).
- **SA-MP `0.3.7-R5` 100 FPS cap unlocked** (`0x300a1d89`: `7d -> eb`) and `gta_sa.exe` 2 ms floor cleared (`0x53e94c -> 0`) when the in-game Frame Limiter is OFF (`GTA_LOCK_FPS=1` restores the cap).
- **Native ARM64/NEON hot-function intrinsics** (`GTA_NO_INTRINSICS=1` disables for A/B):
  - `RwMatrixMultiply` (`0x8572a0`, fast scalar — verified faster than NEON store-forwarding stall on M1)
  - `CMatrixMulVec` (`0x59c890`)
  - `CMatrixInvert` (`0x59b920`)
  - `Multiply3x3` (`0x59c810`), `CVectorNormalise` (`0x59c910`), `QuatAngleInvSin` (`0x4d00e0`)
  - `EntityTransformFromObjSpace` (`0x5334f0`), `SimpleTransformMulVec` (`0x54ece0`)
  - `EdgeToggle3` (`0x70fee9`, NEON silhouette edge toggling)
  - `SetSampFog` (`0x300c3d41`, collapses 3 D3D9 calls into 1)
  - `SampObjFindByGtaPtr` (`0x300129d0`, O(1) 64-slot direct-mapped cache)
  - `GangZoneCull` (`0x300a1440`, conservative radar bounds pre-check)
- **GTA audio thread `Sleep(1)` (`0x4eeeb1`)** — stops busy-spinning ~2.5M `Sleep`/`QPC` calls per second.
- **Disabled leftover Rockstar `CDebugTimer` QPC calls** (`0x53d050`/`0x53d070`).
- **VFS caching** — caches read lookups and read-only `AUDIO/STREAMS` file descriptor to eliminate per-frame open/close.

## SA-MP Stability, Correctness & Crash Fixes (`src/samp.cpp`, `src/d3dx9.cpp`, `src/gfx_metal.mm`)
- **CJ `RebuildPlayer` race guard (`a68c939`)** — guest stub in `src/samp.cpp` re-checks `ped != 0 && word [ped + 0x22] == 0` right before calling `RebuildPlayer`, fixing stretched/broken CJ mesh when a server spawns a non-CJ skin (e.g. skin 230).
- **TAB scoreboard & 2D state cache fix (`src/d3dx9.cpp`)** — `setup_2d` and `~StateGuard()` now bump `rs_gen`/`vu_gen`/`fu_gen`/`ss_gen` so `ID3DXFont::DrawTextA/W` and `ID3DXSprite::Draw` no longer leave the Metal encoder cache stale.
- **`CEventPool` expanded `200 -> 4000` (`0x551176`)** + NULL guards in `CEvent::Clone` (`0x4b5d72 -> 0x4b5d96`), tail copy helper (`0x420ed8`), and `CEventGroup::Add` (`0x4ab55e`) — prevents `SIGBUS` crashes during heavy crowds and chained vehicle explosions.
- **NULL `m_pIntelligence` guard (`0x4e7529`)** — prevents crashes when remote/dummy peds enter `CAEPedAudioEntity` without AI state.
- **Dynamic/breakable object collision restored** (`0x53c054 -> 0x616190` `CPopulation::ManageAllPopulation`, `CPedPool` loop skipped at `0x6162a9`).
- **`D3DXLoadSurfaceFromSurface`** — Metal texture readback support for `SetObjectMaterialText` and custom vehicle plates.
- **`D3DSAMP_BORDERCOLOR` support** in Metal sampler creation (`src/gfx_metal.mm`).
- **Singleplayer noise muted in SA-MP** — `CPed::Say` (`0x5effe0`), `CAEPedSpeechAudioEntity::AddSayEvent` (`0x4e6550`), and `CWanted::RegisterCrime` (`0x562120`) disabled while preserving server-driven `PlayCrimeReport` (`0x4e7427`).
- **`samp://` URL scheme handler (`84c6925`)** — registered in `packaging/Info.plist` (`CFBundleURLTypes`) and handled in `src/launcher.mm` (`application:openURLs:` + cold-launch `pendingSampURL`). Supports `samp://host`, `samp://host:port`, and optional `?password=...&nick=...`.
- **`/reconnect` client command (`0.3.7-R5`)** — registered via `CCmdWindow::AddCmdProc` (`0x30069770`); sends a clean `m_pRakClient->Disconnect(500, 0)` before `Packet_ConnectionLost` and resets `m_dwLastConnectAttempt` (`+0x3d1`) for a proper 3-second wait to avoid `Unacceptable NickName` rejections.
- **`GetTimeZoneInformation` fix** in `src/win32_kernel.cpp`.
- **Safe default draw distance (`GTA_DRAW_DIST=1.8`)** — matches vanilla slider maximum; avoids the 22–45 ms GPU spikes and semaphore stalls seen at `2.5`. `GTA_FARCLIP` override is disabled by default (`0`) to avoid skyscraper Z-fighting.

## UX, Input, HUD & Telemetry (`src/platform_sdl.mm`, `src/log.cpp`)
- **Auto-switch to English keyboard layout on game launch** (`TISCopyCurrentASCIICapableKeyboardInputSource` + `TISSelectInputSource`) so server passwords are typed in EN automatically.
- **Layout-independent `T` chat key** (`EN`/`RU`/`UK`) — opens SA-MP chat without interfering when chat/dialog/scoreboard/menu is open.
- **Restyled bottom-right FPS/status pill** — language first (`EN` cyan / `RU` amber), colour-coded FPS (`>=90` green, `60–89` yellow, `<60` red), frame time, GPU time, and live player coordinates, wrapped in a dark translucent pill with hairline border, auto-sized width, and exact vertical centering.
- **Splash screen polish** — FPS pill stays hidden during splash until the first live game frame; splash covers SA-MP's pre-connect white screen with a smooth progress bar.
- **Auto-fullscreen in SA-MP mode** with black window background.
- **Persistent session telemetry logs** (`~/Library/Application Support/saif/logs/sessions/*.log`) reporting `fps`, `p50/p95/p99`, `cpu`, `gpu`, `nd`/`sem` waits, `draws`, `skipped`, `blend`, and `ffs` variant counts every 5 seconds.

## Known Limitations / Planned Next
- Current SA-MP client hooks use `0.3.7-R5` addresses (signature scanning for `R1/R2/R3/0.3.DL` is planned).
- Mod compatibility regression test pending for **CLEO 5.4.0 + SAMPFUNCS 5.7.1**, followed by **MoonLoader** support.
- `SAIF_GIT_HASH` in `CMakeLists.txt` is currently captured at configure time.
- Memory footprint audit (~1.4 GB on 8 GB M1 in long live sessions) is planned.
