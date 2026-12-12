import io
from pathlib import Path
import subprocess
import sys
import unittest
from unittest.mock import patch


class CliStartupTests(unittest.TestCase):
    def test_help_without_site_packages(self):
        result = subprocess.run(
            [sys.executable, "-S", "-m", "lightnest", "--help"],
            cwd=Path(__file__).resolve().parents[1], capture_output=True, text=True,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("Complete ELF research and local model tools", result.stdout)

    def test_explain_without_torch(self):
        from lightnest.__main__ import main
        from lightnest.runtime import natural

        with (
            patch.dict(sys.modules, {"torch": None}),
            patch.object(sys, "argv", ["lightnest", "explain", "sample file", "--model", "stub"]),
            patch.object(natural, "explain", return_value={"explanation": "sample answer"}) as explain,
            patch("sys.stdout", new_callable=io.StringIO) as output,
        ):
            main()
        explain.assert_called_once_with(Path("sample file"), model="stub")
        self.assertIn("sample answer", output.getvalue())
