# SplatCapture

iPhone app that automatically shoots photos for Gaussian splatting while you walk around an object.

- **Full-resolution stills** (ARKit high-res frame capture, iOS 16+), JPEG quality 0.97, Display P3
- **Locked exposure + white balance** at record start, shutter capped at 1/250 s (ISO compensates) — consistent and sharp
- **Auto trigger** every 6 cm of movement or 7° of rotation; frames are skipped while moving too fast (blur guard)
- **Poses included**: `transforms.json` (Nerfstudio format, ARKit poses + intrinsics) next to `images/`

## Install
Download `SplatCapture.ipa` from Releases, sideload with SideStore / AltStore / Sideloadly (unsigned).

## Get photos to the PC
- Wi-Fi: `tools/pull_captures.py` (uses the ipad-mirror-control RemotePairing tunnel) → `~/Pictures/SplatCaptures`
- or Files app › On My iPhone › SplatCapture

## Train
Postshot / Brush / Nerfstudio (`ns-train splatfacto --data capture_xxx`), or run COLMAP on `images/` for best poses.
