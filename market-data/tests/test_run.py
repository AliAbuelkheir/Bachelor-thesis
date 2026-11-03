from contextlib import redirect_stderr, redirect_stdout
import io
import json
from pathlib import Path
import subprocess
import unittest
from unittest.mock import Mock, patch

import run as launcher


class RunnerTests(unittest.TestCase):
    def test_help_does_not_touch_docker(self):
        with (
            patch("sys.argv", ["run.py", "--help"]),
            patch("run.command") as command,
            redirect_stdout(io.StringIO()),
        ):
            self.assertEqual(launcher.main(), 0)
        command.assert_not_called()

    def test_existing_nonlocal_network_is_rejected(self):
        network = subprocess.CompletedProcess(
            [], 0, stdout=json.dumps([{"Options": {}}])
        )
        with (
            patch("sys.argv", ["run.py"]),
            patch.object(Path, "exists", return_value=True),
            patch("run.shutil.which", return_value="found"),
            patch("run.command") as command,
            patch("run.subprocess.run", return_value=network),
            redirect_stderr(io.StringIO()),
        ):
            self.assertEqual(launcher.main(), 1)
        self.assertEqual(command.call_count, 1)  # Only the engine availability check.

    def test_partial_agent_exit_code_is_preserved(self):
        options = {"com.docker.network.bridge.host_binding_ipv4": "127.0.0.1"}
        network = subprocess.CompletedProcess(
            [], 0, stdout=json.dumps([{"Options": options}])
        )

        def execute(args, timeout, **kwargs):
            return subprocess.CompletedProcess(args, 2 if "--rm" in args else 0)

        with (
            patch("sys.argv", ["run.py", "--symbols", "COMI.CA"]),
            patch.object(Path, "exists", return_value=True),
            patch("run.shutil.which", return_value="found"),
            patch("run.command", side_effect=execute) as command,
            patch("run.subprocess.run", return_value=network),
            redirect_stdout(io.StringIO()),
        ):
            self.assertEqual(launcher.main(), 2)
        agent_args = command.call_args.args[0]
        self.assertIn("--rm", agent_args)
        self.assertEqual(agent_args[-2:], ["--symbols", "COMI.CA"])

    def test_engine_failure_does_not_launch_docker_desktop(self):
        with (
            patch("sys.argv", ["run.py"]),
            patch.object(Path, "exists", return_value=True),
            patch("run.shutil.which", return_value="found"),
            patch(
                "run.command", side_effect=subprocess.CalledProcessError(1, "docker")
            ) as command,
            redirect_stderr(io.StringIO()),
        ):
            self.assertEqual(launcher.main(), 1)
        self.assertEqual(command.call_count, 1)

    def test_command_uses_an_explicit_timeout(self):
        process = Mock(wait=Mock(return_value=0))
        with patch("run.subprocess.Popen", return_value=process):
            launcher.command(["some-command"], 10)
        process.wait.assert_called_once_with(timeout=10)


if __name__ == "__main__":
    unittest.main()
