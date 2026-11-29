# SplatCapture

iPhone app that automatically shoots photos for Gaussian splatting while you walk around an object.

- **Full-resolution stills** (ARKit high-res frame capture, iOS 16+), JPEG quality 0.97, Display P3
- **Locked exposure + white balance** at record start, shutter capped at 1/250 s (ISO compensates) — consistent and sharp
- **Auto trigger** every 6 cm of movement or 7° of rotation; frames are skipped while moving too fast (blur guard)
- **Poses included**: `transforms.json` (Nerfstudio format, ARKit poses + intrinsics) next to `images/`

- **Library menu**: create, continue, rename and delete multiple captures
- **Tap to focus** any time (also while recording). Focus locks after the tap (AF-L), so intrinsics stay constant
- **All the data**: LiDAR depth and confidence per photo (16-bit PNG, mm), a coloured `sparse_pc.ply` start cloud (`ply_file_path` in transforms.json), and per-frame exposure, ISO, lens position, sharpness score, speed and timestamp

## Install
Download `SplatCapture.ipa` from Releases, sideload with SideStore / AltStore / Sideloadly (unsigned).

## Get photos to the PC
- Wi-Fi: `tools/pull_captures.py` (uses the ipad-mirror-control RemotePairing tunnel) → `~/Pictures/SplatCaptures`
- or Files app › On My iPhone › SplatCapture

## Train
Postshot / Brush / Nerfstudio (`ns-train splatfacto --data capture_xxx`), or run COLMAP on `images/` for best poses.
