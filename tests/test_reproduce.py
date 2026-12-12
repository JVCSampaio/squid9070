"""CPU-only contract checks. Run with python -m unittest discover -s tests."""
from pathlib import Path
import subprocess
import sys
import unittest

from scripts import reproduce as runner


class RunnerTest(unittest.TestCase):
    def setUp(self):
        self.row = dict(engine="squid9070", arch="qwen35moe", ctx=2048, kv_type="f16",
                        pp_len=512, tg_len=128, reps=6, pp_med_tps=928, tg_med_tps=150,
                        tg_min_tps=145, tg_max_tps=156)

    def test_native_flags(self):
        exe = Path("squid9070.exe")
        self.assertEqual(runner.command(exe, "a b.gguf", 6), [
            str(exe), "bench", "-m", "a b.gguf", "-c", "2048", "--kv-type",
            "f16", "--pp", "512", "--tg", "128", "--reps", "6"])
        source = (runner.ROOT / "src/main.cpp").read_text(encoding="utf8")
        for flag in ["--pp", "--tg", "--reps", "--kv-type"]:
            self.assertIn(f'k == "{flag}"', source)

    def test_wrong_results_rejected(self):
        runner.validate(self.row, "qwen35moe", 6)
        for field, value in [("tg_med_tps", float("nan")), ("pp_med_tps", 0),
                             ("tg_max_tps", 128), ("reps", 1), ("arch", "qwen3"),
                             ("pp_len", 1), ("kv_type", "q4_0")]:
            with self.subTest(field=field), self.assertRaises(ValueError):
                runner.validate(dict(self.row, **{field: value}), "qwen35moe", 6)

    def test_dry_run_without_gpu(self):
        for preset in runner.MODELS:
            out = subprocess.check_output([sys.executable, runner.__file__, preset, "--dry-run"], text=True)
            self.assertIn("--tg 128 --reps 6", out)

    def test_no_false_green(self):
        result = subprocess.run([sys.executable, str(runner.ROOT / "tests/run_all_tests.py"),
                                 "--probe", "absent-probe.exe", "--full"],
                                text=True, capture_output=True)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("reference probe missing", result.stderr)


if __name__ == "__main__":
    unittest.main()
