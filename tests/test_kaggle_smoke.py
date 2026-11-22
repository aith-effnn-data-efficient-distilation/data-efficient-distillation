"""Offline regression checks for the notebook's report and lock lifecycle."""
import json
import os
from pathlib import Path
import platform
import signal
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch


BOOK = Path(__file__).resolve().parents[1] / "notebooks/kaggle-smoke.ipynb"
CELLS = {cell["id"]: "".join(cell["source"]) for cell in json.loads(BOOK.read_text())["cells"]}
URL = "https://example.org/demo-1.0-py3-none-any.whl"
DIGEST = "a" * 64
LOCK = f"demo @ {URL} --hash=sha256:{DIGEST}\n"
REPORT = {"install": [{"metadata": {"name": "demo", "version": "1.0"},
                       "download_info": {"url": URL, "archive_info": {"hashes": {"sha256": DIGEST}}}}]}


class SmokeLifecycleTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.output = Path(temp.name)
        self.export = self.output / "kaggle.lock.txt"
        self.export.write_text("previous successful pilot\n")
        self.scope = {}
        for name in ("config", "smoke-runner"):
            exec(CELLS[name], self.scope)
        self.scope["CONFIG"]["python"] = platform.python_version_tuple()[0] + "." + platform.python_version_tuple()[1]
        self.scope.update(LOCK_TEXT=LOCK, PILOT_REQUIREMENTS=["demo"])

    def run_notebook(self, action):
        # Run the actual bootstrap with isolated output. Stub network and pip only.
        src = CELLS["run"].replace('Path("/kaggle/working")', f"Path({str(self.output)!r})")
        real_run = subprocess.run

        def dispatch(args, **kwargs):
            if "--report" in args:
                if action == "interrupt_install":
                    raise KeyboardInterrupt
                Path(args[args.index("--report") + 1]).write_text(json.dumps(REPORT))
            if "-I" in args:
                if action == "kill_runner":
                    # Trigger SIGKILL inside the actual imports stage, before its finally.
                    wrapper = (
                        "import importlib.util, os, runpy, signal, sys\n"
                        "sys.argv = sys.argv[1:]\n"
                        "find_spec = importlib.util.find_spec\n"
                        "def lookup(name, *args):\n"
                        "    if name == 'sitecustomize': os.kill(os.getpid(), signal.SIGKILL)\n"
                        "    return find_spec(name, *args)\n"
                        "importlib.util.find_spec = lookup\n"
                        "runpy.run_path(sys.argv[0], run_name='__main__')"
                    )
                    return real_run([sys.executable, "-I", "-c", wrapper, *args[2:]], **kwargs)
                result = self.read_result()
                result.update(status="ok", stage="complete")
                (self.output / "smoke.json").write_text(json.dumps(result))
            return subprocess.CompletedProcess(args, 0, stdout="")

        with (patch("platform.system", return_value="Linux"),
              patch("platform.machine", return_value="x86_64"),
              patch("subprocess.run", side_effect=dispatch)):
            exec(src, self.scope)

    def read_result(self):
        return json.loads((self.output / "smoke.json").read_text())

    def test_interrupted_install_preserves_pilot_and_records_final_state(self):
        self.scope["LOCK_TEXT"] = ""
        with self.assertRaises(KeyboardInterrupt):
            self.run_notebook("interrupt_install")
        result = self.read_result()
        self.assertEqual((result["status"], result["stage"]), ("interrupted", "install"))
        self.assertTrue(result["error"])
        self.assertFalse(self.scope["BOOT"].exists())
        self.assertEqual(self.export.read_text(), "previous successful pilot\n")

    @unittest.skipUnless(os.name == "posix", "SIGKILL requires POSIX")
    def test_abrupt_child_exit_retains_last_started_stage(self):
        with self.assertRaisesRegex(RuntimeError, f"exited {-signal.SIGKILL}"):
            self.run_notebook("kill_runner")
        result = self.read_result()
        self.assertEqual((result["status"], result["stage"]), ("failed", "imports"))
        self.assertIn("exited -9", result["error"])
        self.assertEqual(self.export.read_text(), "previous successful pilot\n")

    def test_only_successful_pilot_replaces_export(self):
        self.run_notebook("success")
        self.assertEqual(self.export.read_text(), "previous successful pilot\n")
        self.scope["LOCK_TEXT"] = ""
        self.run_notebook("success")
        self.assertEqual(self.export.read_text(), LOCK)
        self.assertEqual(self.read_result()["status"], "ok")
