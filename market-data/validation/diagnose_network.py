"""Compare inherited and explicit localhost publication; remove all test resources."""

import json
from pathlib import Path
import socket
import subprocess
import time
from uuid import uuid4

suffix = uuid4().hex[:8]
network = f"egx-diagnose-network-{suffix}"
results = []


def docker(*args, check=True):
    return subprocess.run(
        ["docker", *args], capture_output=True, text=True, timeout=30, check=check
    )


def reachable(host, port):
    try:
        with socket.create_connection((host, int(port)), timeout=1):
            return True
    except OSError:
        return False


try:
    docker(
        "network",
        "create",
        "-o",
        "com.docker.network.bridge.host_binding_ipv4=127.0.0.1",
        network,
    )
    for index, publish in enumerate(("8000", "127.0.0.1::8000")):
        name = f"egx-diagnose-bind-{suffix}-{index}"
        try:
            docker(
                "run",
                "--detach",
                "--rm",
                "--name",
                name,
                "--network",
                network,
                "--memory",
                "64m",
                "--read-only",
                "--cap-drop",
                "ALL",
                "-p",
                publish,
                "--entrypoint",
                "python",
                "egx-market-data-agent-data-agent:latest",
                "-c",
                'import socket,time; s=socket.socket(); s.bind(("0.0.0.0",8000)); s.listen(10); time.sleep(45)',
            )
            state = json.loads(docker("inspect", name).stdout)[0]
            bindings = state["NetworkSettings"]["Ports"]["8000/tcp"]
            port = bindings[0]["HostPort"]
            deadline = time.monotonic() + 5
            while not reachable("127.0.0.1", port):
                if time.monotonic() >= deadline:
                    raise RuntimeError("Diagnostic listener did not become ready")
                time.sleep(0.1)
            local_address = socket.gethostbyname(socket.gethostname())
            result = {
                "publish": publish,
                "actual_bindings": bindings,
                "localhost_only": all(
                    b["HostIp"] in {"127.0.0.1", "::1"} for b in bindings
                ),
                "non_loopback_connection": reachable(local_address, port)
                if not local_address.startswith("127.")
                else None,
            }
            results.append(result)
        finally:
            docker("rm", "--force", name, check=False)
finally:
    docker("network", "rm", network, check=False)

output = json.dumps(results, indent=2)
Path(__file__).with_name("network-diagnosis.json").write_text(
    output + "\n", encoding="utf-8"
)
print(output)
raise SystemExit(0 if all(r["localhost_only"] for r in results) else 1)
