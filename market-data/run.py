"""Start this local Supabase project and run the Docker Data Agent once."""

import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
from uuid import uuid4

ROOT = Path(__file__).resolve().parent
NETWORK = "egx-market-data"
EXCLUDED = "gotrue,realtime,storage-api,imgproxy,mailpit,edge-runtime,logflare,vector,supavisor"


def command(args, timeout, *, quiet=False, check=True):
    # Kill the CLI's child process too if startup/build is interrupted or times out.
    group = (
        {"creationflags": subprocess.CREATE_NEW_PROCESS_GROUP}
        if os.name == "nt"
        else {"start_new_session": True}
    )
    process = subprocess.Popen(
        args,
        cwd=ROOT,
        text=True,
        **group,
        stdout=subprocess.DEVNULL if quiet else None,
    )
    try:
        returncode = process.wait(timeout=timeout)
    except (subprocess.TimeoutExpired, KeyboardInterrupt):
        if os.name == "nt":
            subprocess.run(
                ["taskkill", "/PID", str(process.pid), "/T", "/F"],
                timeout=15,
                capture_output=True,
            )
        else:
            os.killpg(process.pid, signal.SIGKILL)
        process.wait(timeout=15)
        raise
    if check and returncode:
        raise subprocess.CalledProcessError(returncode, args)
    return subprocess.CompletedProcess(args, returncode)


def main() -> int:
    if "--help" in sys.argv[1:] or "-h" in sys.argv[1:]:
        print(
            "Usage: python run.py [--start YYYY-MM-DD] [--end YYYY-MM-DD] [--symbols COMI.CA EGX30ETF.CA]"
        )
        return 0
    cli = ROOT / "node_modules" / "supabase" / "dist" / "supabase.js"
    if not cli.exists():
        print(
            "Run npm ci in market-data first (Node.js 20+ is required).",
            file=sys.stderr,
        )
        return 1
    if not shutil.which("docker") or not shutil.which("node"):
        print("Docker and Node.js must be installed and on PATH.", file=sys.stderr)
        return 1
    container = f"egx-data-agent-{uuid4().hex[:12]}"
    supabase = ["node", str(cli)]
    try:
        command(["docker", "info", "--format", "{{.ServerVersion}}"], 15, quiet=True)
        network = subprocess.run(
            ["docker", "network", "inspect", NETWORK],
            cwd=ROOT,
            timeout=15,
            capture_output=True,
            text=True,
        )
        if network.returncode:
            command(
                [
                    "docker",
                    "network",
                    "create",
                    "-o",
                    "com.docker.network.bridge.host_binding_ipv4=127.0.0.1",
                    NETWORK,
                ],
                15,
                quiet=True,
            )
        elif (
            json.loads(network.stdout)[0]
            .get("Options", {})
            .get("com.docker.network.bridge.host_binding_ipv4")
            != "127.0.0.1"
        ):
            print(
                f"Existing {NETWORK} network must bind published ports to 127.0.0.1",
                file=sys.stderr,
            )
            return 1
        print(
            "Starting local Supabase (first start may download images)...", flush=True
        )
        command(
            supabase + ["start", "--network-id", NETWORK, "--exclude", EXCLUDED],
            600,
            quiet=True,
        )
        command(supabase + ["migration", "up", "--local", "--yes"], 120, quiet=True)
        command(["docker", "compose", "build"], 600)
        result = command(
            [
                "docker",
                "compose",
                "run",
                "--rm",
                "--no-deps",
                "--name",
                container,
                "data-agent",
                *sys.argv[1:],
            ],
            3600,
            check=False,
        )
        return result.returncode
    except subprocess.CalledProcessError as exc:
        print(
            f"Setup command failed (exit {exc.returncode}). Docker must already be running.",
            file=sys.stderr,
        )
        return 1
    except (subprocess.TimeoutExpired, KeyboardInterrupt):
        print(
            "Run stopped; removing this invocation's agent container. Supabase data is retained.",
            file=sys.stderr,
        )
        try:
            command(["docker", "rm", "--force", container], 20, quiet=True, check=False)
        except (OSError, subprocess.SubprocessError):
            print(
                f"Could not remove container {container}; check Docker when available.",
                file=sys.stderr,
            )
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
