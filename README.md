<img src=".github/icon.png" width="100" />

![License](https://img.shields.io/badge/license-GPL--2.0-blue)
![Platform](https://img.shields.io/badge/platform-macOS%20Apple%20Silicon-black)
[![Changelog](https://img.shields.io/badge/changelog-vs%20v3.0.5-2ea44f)](CHANGELOG.md)

## Saif (SA-MP Performance & Stability Fork)

Native macOS Apple Silicon runtime for **GTA: San Andreas (1.0 US)** and **SA-MP (`0.3.7-R5`)** — no Wine, no CrossOver, no virtual machine.

This fork builds on upstream [`saif-runtime`](https://github.com/saif-runtime/saif-runtime) `v3.0.5` (`cae7049`) with a focus on **high FPS, low frame-time spikes, SA-MP stability, and macOS UX polish**. See [CHANGELOG.md](CHANGELOG.md) for the full list of changes and measurements vs stock Saif.

> ⚠️ **Note:** GTA:SA and SA-MP client files are not included.
> Saif is an independent project and is not affiliated with Rockstar Games or Take-Two Interactive. You must own a legitimate copy of the game.

## Key Additions Over Stock Saif `v3.0.5`
- **Renderer & CPU speedups:** Direct Metal encoder `IMP` caching (`EncImps`), cached triple-buffered ring pointers (`pool_ptr[3]`), true zero-ARC `get_texture_raw`/`pass_raw` & `Layout`/`ctz` draw fast paths, `O(log N)` guest heap (`std::set`), 18 indirect D3D9 `fast_thunk` trampolines, paired `ldp_x` JIT dispatch, native 8-bit `mul`/`imul` (`-98.8%` SA-MP `onfoot` sync fallbacks), disabled texture-stage early-out, specialized `ffs_1s_*`/`ffs_2s_*`/`ffs_no_alpha_test` shaders, NEON `convert_vertices`, native ARM64 `PUSHAD`/`POPAD`, and hot-path intrinsics (`SetSampFog`, `SampObjFindByGtaPtr`, `GangZoneCull`, `EdgeToggle3`, matrix/vector helpers).
- **Unlocked SA-MP `0.3.7-R5` FPS cap** when the in-game Frame Limiter is OFF (opt back in with `GTA_LOCK_FPS=1`).
- **SA-MP stability & fixes:** `CEventPool` raised `200 → 4000` with NULL guards (`CEvent::Clone`, `0x420ed8`, `CEventGroup::Add`), `CJ RebuildPlayer` non-CJ race guard, `TAB` scoreboard & 2D state cache fix (`d3dx9`), dynamic/breakable object collision restored, `D3DXLoadSurfaceFromSurface` & `D3DSAMP_BORDERCOLOR`, NULL `m_pIntelligence` guard, singleplayer ped/scanner chatter muted in SA-MP.
- **`/reconnect` client command & `samp://` URL links** — `samp://host[:port]?password=&nick=` one-click connect (cold & warm launch), plus `/reconnect` (`0.3.7-R5`) with clean `Disconnect(500, 0)` + 3s delay to prevent `Unacceptable NickName` rejections.
- **macOS UX & HUD:** auto-switch to English keyboard layout on launch, layout-independent `T` chat key (`EN`/`RU`/`UK`), restyled colour-coded FPS/language/coords pill (hidden on splash screen), auto-fullscreen, and persistent 5s session telemetry logs.

## How It Works
`gta_sa.exe` is a 32-bit x86 Windows executable. Instead of emulating all of Windows, Saif is a dedicated **high-level-emulation runtime**:

- Loads the original PE executable into a 32-bit guest address space
- Translates x86-32 to ARM64 with a custom JIT (Unicorn fallback + test oracle)
- Implements the Windows APIs GTA:SA actually uses (`kernel32`, `user32`, etc.)
- Maps Direct3D 9, DirectSound, DirectInput, DirectDraw, and DirectShow to **Metal**, **CoreAudio (SDL)**, and **SDL3 input**

The game folder is **read-only**: saves and writes go to `~/Library/Application Support/saif/overlay/`.

## Runtime Options (Environment Variables)
| Variable | Default | Purpose |
|---|---|---|
| `GTA_DRAW_DIST` | `1.8` | Outdoor `CRenderer::ms_lodDistScale` (`0` disables; `1.8` = vanilla max, avoids GPU spikes) |
| `GTA_STREAM_MB` | `256` | Minimum `CStreaming::ms_memoryAvailable` in MB (`0` disables) |
| `GTA_FARCLIP` | `0` | Opt-in `CTimeCycle` far-clip override (`0` = off; high values may cause Z-fighting) |
| `GTA_LOCK_FPS` | unset | Set to `1` to keep SA-MP's hardcoded 100 FPS cap |
| `GTA_NO_INTRINSICS` | unset | Set to `1` to disable native math/SA-MP intrinsics for A/B testing |
| `SAIF_FPS_HUD` | `1` | Set to `0` to hide the bottom-right FPS/language/coords pill |

## Building From Source

### Requirements
- Apple Silicon Mac (tested on MacBook Air M1, 8 GB, macOS 27.3)
- Xcode Command Line Tools, `cmake >= 3.24`, `ninja`
- Legitimate GTA: San Andreas **v1.0 US** install (`gta_sa.exe`, 14,383,616 bytes)

### Build & Run
```bash
cmake -S . -B build -G Ninja      # first configure fetches Unicorn, Capstone, SDL3
ninja -C build saif-core a64_test
./build/a64_test                  # JIT encoding tests (134/134)
./tools/package_app.sh            # builds build/Saif.app
./build/saif-core /path/to/gtasa
```

Session logs are written to `~/Library/Application Support/saif/logs/sessions/*.log`.

## Documentation
| Doc | Purpose |
|---|---|
| [CHANGELOG.md](CHANGELOG.md) | Full list of changes and measurements vs upstream `v3.0.5` |
| [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) | Runtime architecture, source map, key mechanisms |
| [docs/DEBUGGING.md](docs/DEBUGGING.md) | Debugging playbook and dev flags |
| [docs/GUIDELINES.md](docs/GUIDELINES.md) | Coding and safety rules |
| [docs/RELEASE.md](docs/RELEASE.md) | Versioning, signing, and release checklist |

## License
Saif is licensed under the [GNU General Public License v2.0](LICENSE) (`GPL-2.0-only`). Unicorn is GPL-2.0; Capstone (BSD), SDL3 (zlib), stb, and pl_mpeg (public domain/MIT) are compatible. GTA: San Andreas and the SA-MP client are not part of this project and are not covered by this license.
