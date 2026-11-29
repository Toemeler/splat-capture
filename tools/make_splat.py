"""One command: iPhone capture -> Gaussian splat -> Blender 5.3 scene.

Run with the pmd3 venv python (ipad-mirror-control skill):
  make_splat.py [CAPTURE_NAME] [--quality fast|high|max] [--no-blender]

1. Pulls the newest (or named) capture from SplatCapture over USB if plugged in, else Wi-Fi.
   3 parallel streams, resumable (files already on the PC with the same size are skipped).
2. Drops the blurriest 5 % of photos (sharpness score saved by the app).
3. Trains with Brush (GPU).  fast = 1600px/12k steps (~minutes), high = 1920px/30k, max = 2560px/30k.
4. Builds a Blender 5.3 scene (native splats, centred, turntable camera) and opens it.
"""
import argparse, asyncio, json, os, posixpath, subprocess, sys, time
from pathlib import Path

SKILL = Path.home() / ".claude/skills/ipad-mirror-control/scripts"
sys.path.insert(0, str(SKILL))
import ipad_layout, ipad_files  # noqa: E402
from pymobiledevice3.services.installation_proxy import InstallationProxyService  # noqa: E402

if sys.platform == "win32":
    asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())

ROOT = Path.home() / "Pictures/SplatCaptures"
BRUSH = Path.home() / "Tools/brush/brush_app.exe"
BLENDER = Path.home() / "Tools/blender-5.3.0-windows-x64/blender.exe"
SETUP = Path(__file__).with_name("setup_blender.py")
PRESETS = {"fast": (1600, 12000), "high": (1920, 30000), "max": (2560, 30000)}
DEVICE = "iPhone von Tom"
STREAMS = 3


async def find_bundle(ld):
    async with InstallationProxyService(ld) as inst:
        apps = await inst.get_apps(application_type="User")
    for b, info in apps.items():
        if "splatcapture" in b.lower():
            return b
    sys.exit("SplatCapture not installed on " + DEVICE)


async def open_afc(ld, bundle):
    # Documents (file sharing) first, whole container as fallback (older builds).
    for container in (False, True):
        try:
            cm = ipad_files.storage(ld, bundle, container=container)
            afc = await cm.__aenter__()
            await afc.listdir("/Documents")
            return cm, afc
        except Exception:
            continue
    sys.exit("Cannot open SplatCapture's files")


async def pull(name):
    async with ipad_layout.device(DEVICE) as ld:
        bundle = await find_bundle(ld)
        cm, afc = await open_afc(ld, bundle)
        try:
            caps = sorted(n for n in await afc.listdir("/Documents") if n.startswith("capture_"))
            if not caps:
                sys.exit("No captures on the phone")
            cap = name or caps[-1]
            src = f"/Documents/{cap}"
            # list every file
            todo = []
            async def walk(d):
                for n in await afc.listdir(d):
                    if n in (".", ".."):
                        continue
                    p = posixpath.join(d, n)
                    st = await afc.stat(p)
                    if st.get("st_ifmt") == "S_IFDIR":
                        await walk(p)
                    else:
                        todo.append((p, int(st.get("st_size", 0))))
            await walk(src)
        finally:
            await cm.__aexit__(None, None, None)

        dst_root = ROOT
        need = []
        for p, size in todo:
            local = dst_root / p[len("/Documents/"):]
            if not (local.exists() and local.stat().st_size == size) or local.name.endswith((".json", ".ply", ".bin")):
                need.append((p, local))
        total = len(need)
        print(f"{cap}: {len(todo)} files, {total} to pull", flush=True)
        t0 = time.time(); done = 0

        async def worker(chunk):
            nonlocal done
            wcm, wafc = await open_afc(ld, bundle)
            try:
                for p, local in chunk:
                    local.parent.mkdir(parents=True, exist_ok=True)
                    data = await wafc.get_file_contents(p)
                    local.write_bytes(data)
                    done += 1
                    if done % 10 == 0 or done == total:
                        print(f"  {done}/{total}  {time.time() - t0:.0f}s", flush=True)
            finally:
                await wcm.__aexit__(None, None, None)

        chunks = [need[i::STREAMS] for i in range(STREAMS)]
        await asyncio.gather(*(worker(c) for c in chunks if c))
        return dst_root / cap


def filter_blur(cap: Path):
    allf = cap / "transforms_all.json"
    t = json.loads((cap / "transforms.json").read_text())
    if allf.exists() and len(json.loads(allf.read_text())["frames"]) >= len(t["frames"]):
        t = json.loads(allf.read_text())
    else:
        allf.write_text(json.dumps(t))
    f = t["frames"]
    s = sorted(x.get("sharpness", 0) for x in f)
    cut = s[int(len(s) * 0.05)] if len(s) > 20 else 0
    t["frames"] = [x for x in f if x.get("sharpness", 0) >= cut]
    (cap / "transforms.json").write_text(json.dumps(t, indent=1))
    print(f"kept {len(t['frames'])}/{len(f)} photos (dropped blurriest)")


def train(cap: Path, quality: str) -> Path:
    res, steps = PRESETS[quality]
    out = cap.parent / f"splat_{cap.name[len('capture_'):]}"
    out.mkdir(exist_ok=True)
    print(f"training {quality}: {res}px, {steps} steps -> {out}", flush=True)
    t0 = time.time()
    subprocess.run([str(BRUSH), str(cap), "--total-steps", str(steps), "--max-resolution", str(res),
                    "--sh-degree", "3", "--export-every", str(steps), "--export-path", str(out),
                    "--export-name", "splat_{iter}.ply", "--eval-every", str(steps)], cwd=out, check=True)
    ply = out / f"splat_{steps}.ply"
    print(f"trained in {(time.time() - t0) / 60:.1f} min: {ply}")
    return ply


def blender(ply: Path, cap: Path):
    blend = ply.with_suffix(".blend")
    subprocess.run([str(BLENDER), "-b", "--factory-startup", "--python", str(SETUP), "--",
                    str(ply), str(cap / "transforms.json"), str(blend)], check=True)
    subprocess.Popen([str(BLENDER), str(blend)])
    print("opened", blend)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("capture", nargs="?")
    ap.add_argument("--quality", choices=PRESETS, default="fast")
    ap.add_argument("--no-pull", action="store_true", help="use the capture already on the PC")
    ap.add_argument("--no-blender", action="store_true")
    a = ap.parse_args()
    if a.no_pull:
        cap = ROOT / a.capture if a.capture else sorted(ROOT.glob("capture_*"))[-1]
    else:
        cap = asyncio.run(pull(a.capture))
    filter_blur(cap)
    ply = train(cap, a.quality)
    if not a.no_blender:
        blender(ply, cap)
