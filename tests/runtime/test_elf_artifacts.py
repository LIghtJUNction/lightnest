import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

from lightnest.runtime.artifact import BytePatch, apply_patches, digest, edit_file, inspect_elf, write_image
from lightnest.runtime.execute import Case, ExecutableRunner, _execution_path, same_result
from lightnest.training.corpus import PROGRAMS, cases_for, reference_program


class ArtifactTests(unittest.TestCase):
    def setUp(self):
        self.raw = Path("/usr/bin/true").read_bytes()

    def test_inspect_without_model_compiler(self):
        with tempfile.TemporaryDirectory() as temp:
            image = Path(temp) / "sample file"
            # Give this fixture a distinct size and digest from /usr/bin/true.
            sample = self.raw + b"lightnest inspect fixture"
            image.write_bytes(sample)
            result = subprocess.run(
                [sys.executable, "-m", "lightnest", "inspect", image.name],
                cwd=temp, env={**os.environ, "WGT_COMPILER": str(Path(temp) / "missing-wgt")},
                capture_output=True, text=True,
            )
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertEqual(json.loads(result.stdout), inspect_elf(sample))

    def test_real_executable_layout(self):
        info = inspect_elf(self.raw)
        self.assertEqual(info["machine"], "EM_X86_64")
        self.assertTrue(info["entry_in_executable_segment"])
        self.assertTrue(any(s["name"] == ".text" for s in info["sections"]))

    def test_corrupted_elf_header_is_a_value_error_not_parser_crash(self):
        raw = bytearray(self.raw); raw[32:40] = b"\xff" * 8
        with self.assertRaises(ValueError): inspect_elf(bytes(raw))

    def test_transaction_preserves_source_and_checks_identity(self):
        with tempfile.TemporaryDirectory() as temp:
            source, destination = Path(temp) / "source", Path(temp) / "edited"
            source.write_bytes(self.raw); source.chmod(0o500)
            patch = BytePatch(9, self.raw[9:10], bytes([self.raw[9] ^ 1]))
            result = edit_file(source, destination, [patch], digest(self.raw))
            self.assertEqual(source.read_bytes(), self.raw)
            self.assertEqual(result["changed_bytes"], 1)
            self.assertEqual(destination.read_bytes(), apply_patches(self.raw, [patch], digest(self.raw)))
            with self.assertRaises(ValueError):
                edit_file(source, destination, [patch], digest(self.raw))
            with self.assertRaises(ValueError):
                apply_patches(self.raw, [patch], "0" * 64)

    def test_patch_precondition_and_overlap(self):
        good = BytePatch(9, self.raw[9:10], b"\x01")
        for patches in ([good, good], [BytePatch(len(self.raw), b"\0", b"\1")], [BytePatch(9, b"\xff", b"\0")]):
            with self.assertRaises(ValueError):
                apply_patches(self.raw, patches, digest(self.raw))

    def test_generation_writer_never_adds_missing_container(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "generated"
            with self.assertRaises(ValueError):
                write_image(path, b"\x90\xc3")
            self.assertFalse(path.exists())
            write_image(path, self.raw)
            self.assertEqual(path.read_bytes(), self.raw)
            with self.assertRaises(FileExistsError):
                write_image(path, self.raw)


class CaseTests(unittest.TestCase):
    def test_legacy_and_named_input_roundtrip(self):
        legacy = {"args": ["-n"], "stdin": "4100"}
        self.assertEqual(Case.parse(legacy), Case(("-n",), b"A\0"))
        self.assertEqual(Case.parse(legacy).json(), legacy)
        named = dict(legacy, argv0="cat")
        self.assertEqual(Case.parse(named).json(), named)
        self.assertEqual(Case.parse(Case(("-n",), b"A\0", argv0="cat").json()), Case.parse(named))
        for row in (legacy, named):
            with self.assertRaises(ValueError):
                Case.parse(dict(row, expected="answer"))

    def test_argv0_is_a_bounded_nonempty_string_without_nul(self):
        for value in ("", "bad\0name", "x" * 4097, None, 12, []):
            with self.subTest(value=repr(value)[:40]):
                with self.assertRaises(ValueError):
                    Case(argv0=value)
                with self.assertRaises(ValueError):
                    Case.parse({"args": [], "stdin": "", "argv0": value})
        self.assertEqual(Case(argv0="x" * 4096).argv0, "x" * 4096)

    def test_execution_alias_is_a_bounded_component_under_app(self):
        for argv0 in ("cat", "/usr/bin/cat", "../../cat"):
            with self.subTest(argv0=argv0):
                self.assertEqual(_execution_path(argv0), "/app/cat")
        for argv0 in ("x" * 255, "\u00e9" * 127):
            with self.subTest(argv0=argv0):
                self.assertEqual(_execution_path(argv0), "/app/" + argv0)
        for argv0 in ("", ".", "..", "program", "/usr/bin/program", "/", "cat/",
                      "x" * 256, "\u00e9" * 128, "\ud800"):
            with self.subTest(argv0=repr(argv0)):
                self.assertEqual(_execution_path(argv0), "/app/program")

    def test_corpus_keeps_the_program_name_in_each_case(self):
        cases = cases_for("sort", ())
        self.assertTrue(cases)
        self.assertTrue(all(case.argv0 == "sort" for case in cases))
        self.assertEqual([Case.parse(case.json()) for case in cases], cases)

    def test_sort_reference_selection_and_serial_cases(self):
        with tempfile.TemporaryDirectory() as temp:
            gnu, default = Path(temp) / "gnusort", Path(temp) / "sort"
            gnu.touch(); default.touch()
            with patch("lightnest.training.corpus.shutil.which", side_effect={"gnusort": str(gnu), "sort": str(default)}.get):
                self.assertEqual(reference_program("sort"), gnu)
            with patch("lightnest.training.corpus.shutil.which", side_effect={"sort": str(default)}.get):
                self.assertEqual(reference_program("sort"), default)
            with patch("lightnest.training.corpus.shutil.which", return_value=None):
                with self.assertRaisesRegex(RuntimeError, "GNU sort"):
                    reference_program("sort")
        self.assertEqual(PROGRAMS["sort"], ("--parallel=1",))
        self.assertTrue(all(case.args == ("--parallel=1",) and case.argv0 == "sort"
                            for case in cases_for("sort", PROGRAMS["sort"])))

    def test_reference_selection_never_executes_on_the_host(self):
        with tempfile.TemporaryDirectory() as temp:
            installed = Path(temp) / "installed"
            installed.touch()
            with patch("lightnest.training.corpus.shutil.which", return_value=str(installed)), \
                    patch("lightnest.training.corpus.subprocess.run", side_effect=AssertionError("host execution")), \
                    patch("lightnest.training.corpus.subprocess.check_output", side_effect=AssertionError("host execution")):
                self.assertEqual(reference_program("sort"), installed)
                self.assertEqual(reference_program("cat"), installed)


class FullExecutableTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix="lightnest-elf-test-")
        self.addCleanup(self.temp.cleanup)
        self.runner = ExecutableRunner(Path(self.temp.name))

    def test_real_sort_and_exact_cache(self):
        raw = reference_program("sort").read_bytes()
        case = Case(PROGRAMS["sort"], b"z\na\na\n", argv0="sort")
        first = self.runner.run(raw, case); repeated = self.runner.run(raw, case)
        self.assertEqual(first["returncode"], 0,
                         f"{first['status']}: {bytes.fromhex(first['stderr']).decode(errors='replace')}")
        self.assertEqual(bytes.fromhex(first["stdout"]), b"a\na\nz\n")
        self.assertTrue(repeated["cached"]); self.assertTrue(same_result(first, repeated))
        self.assertEqual(self.runner.native_calls, 1)

    def test_argv0_changes_execution_and_cache_identity(self):
        raw = Path("/usr/bin/sh").read_bytes()
        args = ("-c", 'printf %s "$0"')  # Shell builtin; no subprocess is needed.
        first_case, second_case = Case(args, argv0="first"), Case(args, argv0="second")
        first = self.runner.run(raw, first_case)
        second = self.runner.run(raw, second_case)
        repeated = self.runner.run(raw, first_case)
        for result, expected in ((first, b"first"), (second, b"second")):
            self.assertEqual(result["status"], "ok", result)
            self.assertEqual(result["returncode"], 0, result)
            self.assertEqual(bytes.fromhex(result["stdout"]), expected)
        self.assertFalse(first["cached"])
        self.assertFalse(second["cached"])
        self.assertTrue(repeated["cached"])
        self.assertTrue(same_result(first, repeated))
        self.assertEqual(self.runner.native_calls, 2)

    def test_unmapped_entry_is_rejected_without_starting_a_child(self):
        raw = bytearray(Path("/usr/bin/cut").read_bytes())
        info = inspect_elf(bytes(raw))
        # Reproduce an entry-address bit flip seen in real training failures.
        bad_entry = info["entry"] | (1 << 30)
        raw[24:32] = bad_entry.to_bytes(8, "little")
        with patch("lightnest.runtime.execute.subprocess.run", side_effect=AssertionError("must not execute invalid entry")):
            result = self.runner.run(bytes(raw), Case(("-d,", "-f2"), b"a,b\n"))
        self.assertEqual(result["status"], "invalid_artifact")
        self.assertIn("entry", result["rejection"])
        self.assertEqual(self.runner.native_calls, 0)
        self.assertEqual(self.runner.preflight_rejections, 1)
        self.assertEqual(list(Path(self.temp.name).glob("*.elf")), [])

    def test_real_gzip_and_modified_image_cache_identity(self):
        raw = Path("/usr/bin/gzip").read_bytes(); case = Case(("-n", "-c"), b"repeat\n" * 4)
        first = self.runner.run(raw, case)
        changed = bytearray(raw); changed[9] ^= 1
        second = self.runner.run(bytes(changed), case)
        self.assertFalse(second["cached"])
        self.assertTrue(same_result(first, second))
        self.assertEqual(self.runner.native_calls, 2)

    def test_no_private_host_paths_are_mounted(self):
        # /home is deliberately absent from the child filesystem, even though
        # the real host has one. This executes an existing complete ELF.
        result = self.runner.run(Path("/usr/bin/ls").read_bytes(), Case(("/home",), b"", argv0="ls"))
        self.assertEqual(result["status"], "ok", result)
        self.assertNotEqual(result["returncode"], 0)
        self.assertIn(b"/home", bytes.fromhex(result["stderr"]))

    def test_expected_outputs_cannot_enter_runner_input(self):
        with self.assertRaises(ValueError):
            Case.parse({"args": [], "stdin": "", "expected": "answer"})


if __name__ == "__main__":
    unittest.main()
