import argparse
import subprocess

import sounddevice as sd
from rich.console import Console
from rich.live import Live
from rich.panel import Panel

from .experiment import run
from .metrics import label, report, trials
from .playback import prepare
from .server import serve


def dashboard(data):
    def bar(x):
        n = max(0, min(32, round(32 * x)))
        return "[green]" + "█" * n + "[/green]" + "░" * (32 - n)

    return Panel(
        f"{data['status']}  {data['elapsed']:.2f} s    Drops {data['drops']}\n"
        f"PCM {bar((data['db'] + 60) / 60)} {data['db']} dBFS\nVAD {bar(data['probability'])} {data['probability']:.3f}"
    )


def main():
    parser = argparse.ArgumentParser()
    commands = parser.add_subparsers(dest="cmd", required=True)
    for name in ("devices", "prepare"):
        commands.add_parser(name)
    stats = commands.add_parser("report")
    stats.add_argument("--scenario")
    stats.add_argument("--mode")
    tag = commands.add_parser("label")
    tag.add_argument("id")
    tag.add_argument("expected", choices=["yes", "no"])
    tag.add_argument("--onset", type=float)
    for name in ("live", "replay", "phone"):
        p = commands.add_parser(name)
        p.add_argument("--output")
        p.add_argument("--silent", action="store_true")
        if name == "phone":
            p.add_argument(
                "--talk",
                action="store_true",
                help="Enable local HTTPS and the phone microphone",
            )
            p.add_argument(
                "--ios",
                action="store_true",
                help="Enable talk and configure the Xcode client",
            )
            address = p.add_mutually_exclusive_group()
            address.add_argument("--host", default="127.0.0.1")
            address.add_argument("--wifi", action="store_true")
            p.add_argument("--port", type=int, default=8765)
            continue
        if name == "live":
            p.add_argument("--input", dest="source", required=True)
        else:
            p.add_argument("clip")
        p.add_argument("--response")
        p.add_argument(
            "--mode", choices=["headphones", "speakers"], default="headphones"
        )
        p.add_argument("--scenario", required=True)
        p.add_argument("--threshold", type=float, default=0.5)
        p.add_argument("--min-speech-ms", dest="minimum", type=int, default=96)
        p.add_argument(
            "--expected", choices=["yes", "no", "unknown"], default="unknown"
        )
        p.add_argument("--onset", type=float)
    args = vars(parser.parse_args())
    cmd = args.pop("cmd")
    console = Console()
    try:
        if cmd == "devices":
            print(sd.query_devices())
        elif cmd == "prepare":
            print(prepare())
        elif cmd == "phone":
            if args["ios"]:
                args["talk"] = True
            if args.pop("wifi") or (args["talk"] and args["host"] == "127.0.0.1"):
                args["host"] = subprocess.check_output(
                    ["ipconfig", "getifaddr", "en0"], text=True
                ).strip()
                if not args["host"]:
                    parser.error("Pass your Wi-Fi IPv4 address with --host")
            serve(**args)
        elif cmd == "report":
            console.print(
                report(
                    r
                    for r in trials().values()
                    if all(not v or r[k] == v for k, v in args.items())
                )
            )
        elif cmd == "label":
            label(args["id"], args["expected"], args["onset"])
        else:
            with Live("Preparing", refresh_per_second=10) as live:
                result = run(**args, publish=lambda d: live.update(dashboard(d)))
            console.print(result)
    except sd.PortAudioError as e:
        parser.error(
            f"{e}. Check devices and System Settings > Privacy & Security > Microphone for your terminal."
        )
    except (
        ValueError,
        KeyError,
        OSError,
        RuntimeError,
        subprocess.SubprocessError,
    ) as e:
        parser.error(str(e))
    except KeyboardInterrupt:
        pass
