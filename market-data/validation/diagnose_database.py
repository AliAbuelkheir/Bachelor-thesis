"""Run the known-failing probes in a disposable localhost-only Postgres container."""

import json
import os
from pathlib import Path
import secrets
import subprocess
import sys
import time
from uuid import uuid4

import psycopg

ROOT = Path(__file__).resolve().parents[1]
name = f"egx-diagnose-db-{uuid4().hex[:8]}"
password = secrets.token_hex(24)
environment = dict(os.environ, POSTGRES_PASSWORD=password)


def docker(*args, check=True):
    return subprocess.run(
        ["docker", *args],
        capture_output=True,
        text=True,
        timeout=30,
        check=check,
        env=environment,
    )


try:
    docker(
        "run",
        "--detach",
        "--rm",
        "--name",
        name,
        "--memory",
        "512m",
        "--user",
        "postgres",
        "--tmpfs",
        "/tmp:mode=1777",
        "--read-only",
        "--cap-drop",
        "ALL",
        "--publish",
        "127.0.0.1::5432",
        "--env",
        "POSTGRES_PASSWORD",
        "--entrypoint",
        "sh",
        "public.ecr.aws/supabase/postgres:17.6.1.167",
        "-c",
        'printf %s "$POSTGRES_PASSWORD" >/tmp/pw; '
        "initdb -D /tmp/pgdata --pwfile=/tmp/pw --auth-local=trust "
        "--auth-host=scram-sha-256 >/tmp/init.log 2>&1 && "
        "printf '\nhost all all samenet scram-sha-256\n' >>/tmp/pgdata/pg_hba.conf && "
        "exec postgres -D /tmp/pgdata -c listen_addresses='*' "
        "-c unix_socket_directories=/tmp -c shared_buffers=32MB",
    )
    info = json.loads(docker("inspect", name).stdout)[0]
    binding = info["NetworkSettings"]["Ports"]["5432/tcp"][0]
    assert binding["HostIp"] == "127.0.0.1"
    database_url = (
        f"postgresql://postgres:{password}@127.0.0.1:{binding['HostPort']}/postgres"
    )
    deadline = time.monotonic() + 15
    while True:
        try:
            connection = psycopg.connect(
                database_url, autocommit=True, connect_timeout=2
            )
            break
        except psycopg.OperationalError:
            if time.monotonic() >= deadline:
                print(
                    docker("logs", "--tail", "12", name, check=False).stderr.replace(
                        password, "<REDACTED>"
                    )
                )
                raise RuntimeError("Disposable database did not become ready") from None
            time.sleep(0.25)
    with connection:
        for role in ("anon", "authenticated", "service_role"):
            connection.execute(f"CREATE ROLE {role}")
        migration = ROOT / "supabase/migrations/20260928095835_create_market_data.sql"
        connection.execute(migration.read_text(encoding="utf-8"))
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "unittest",
            "discover",
            "-s",
            "validation",
            "-p",
            "reproduce_bugs.py",
            "-v",
        ],
        cwd=ROOT,
        env=dict(environment, DIAG_DATABASE_URL=database_url),
        capture_output=True,
        text=True,
        timeout=30,
    )
    output = (result.stdout + result.stderr).replace(password, "<REDACTED>")
    (ROOT / "validation/diagnosis-db.log").write_text(output, encoding="utf-8")
    print(output)
    print("Disposable database used an explicit localhost port; cleanup follows.")
    raise SystemExit(result.returncode)
finally:
    docker("rm", "--force", "--volumes", name, check=False)
