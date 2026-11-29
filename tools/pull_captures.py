"""Pull SplatCapture photos from the iPhone to this PC over Wi-Fi (or USB if plugged in).

Uses the ipad-mirror-control skill's RemotePairing tunnel. Run with the pmd3 venv python:
  pull_captures.py [--device "iPhone von Tom"] [--out DIR] [--all]
Default: pulls only the newest capture_* folder that is not already on the PC.
"""
import argparse
import asyncio
import sys
from pathlib import Path

SKILL = Path.home() / ".claude/skills/ipad-mirror-control/scripts"
sys.path.insert(0, str(SKILL))
import ipad_layout, ipad_files  # noqa: E402
from pymobiledevice3.services.installation_proxy import InstallationProxyService  # noqa: E402

if sys.platform == "win32":
    asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())


async def main(device, out, pull_all):
    out.mkdir(parents=True, exist_ok=True)
    async with ipad_layout.device(device) as lockdown:
        async with InstallationProxyService(lockdown) as inst:
            apps = await inst.get_apps(application_type="User")
        bundle = next((b for b in apps if "splatcapture" in b.lower()), None)
        if not bundle:
            sys.exit("SplatCapture is not installed on " + device)
        async with ipad_files.storage(lockdown, bundle) as afc:
            caps = sorted(n for n in await afc.listdir("/Documents") if n.startswith("capture_"))
            async def changed(c):  # new on the phone, or more photos than the local copy
                try:
                    remote_n = len([n for n in await afc.listdir(f"/Documents/{c}/images") if n.endswith(".jpg")])
                except Exception:
                    return False
                local = out / c / "images"
                return remote_n > (len(list(local.glob("*.jpg"))) if local.exists() else 0)
            todo = [c for c in caps if await changed(c)]
            if not pull_all:
                todo = todo[-1:]
            if not todo:
                print("Nothing new. Captures on phone:", ", ".join(caps) or "none")
            for c in todo:
                print("Pulling", c, "...", flush=True)
                await afc.pull(f"/Documents/{c}", str(out), progress_bar=True)
                n = len(list((out / c / "images").glob("*.jpg")))
                print(f"  {n} photos -> {out / c}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="iPhone von Tom")
    ap.add_argument("--out", type=Path, default=Path.home() / "Pictures/SplatCaptures")
    ap.add_argument("--all", action="store_true")
    a = ap.parse_args()
    asyncio.run(main(a.device, a.out, a.all))
