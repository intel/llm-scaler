"""Unit tests for vllm/test/run_scripts/gen_run_script.py."""

import contextlib
import io
import re
import shlex
import sys
import tempfile
import unittest
from pathlib import Path

RUN_SCRIPTS_DIR = Path(__file__).resolve().parent
if str(RUN_SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(RUN_SCRIPTS_DIR))

import gen_run_script  # noqa: E402
from script_config import ScriptConfig  # noqa: E402


def _extract_bench_tokens(output: str) -> list[str]:
    matches = re.findall(r'bash -lc "(vllm bench serve [^"]+)"', output)
    if len(matches) != 1:
        raise AssertionError(
            f"Expected exactly 1 vllm bench serve command, "
            f"found {len(matches)}: {output!r}"
        )
    return shlex.split(matches[0])


class GenRunScriptTests(unittest.TestCase):
    def _make_config(self, tmpdir: str, dataset: dict) -> ScriptConfig:
        root = Path(tmpdir)
        (root / "Qwen3-32B").mkdir(exist_ok=True)
        (root / "prompts.json").write_text("[]", encoding="utf-8")
        return ScriptConfig.from_dict(
            {
                "DATE": "2026_12_04",
                "VERSION": "0.26.0",
                "REPO": "intel/llm-scaler-vllm",
                "Port": 8000,
                "Path": {"ModelPath": str(root)},
                "Dataset": dataset,
                "Model": [
                    {
                        "name": "Qwen3-32B",
                        "tp": 1,
                        "quantization": "fp8",
                        "batch": "4",
                        "extra_param": {},
                    }
                ],
            }
        )

    def test_run_bench_non_random_dataset_emits_separate_dataset_path_and_ignore_eos(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            config = self._make_config(
                tmpdir, {"name": "sharegpt", "path": "prompts.json"}
            )
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                gen_run_script.run_bench(
                    container="test-container",
                    model=config.Model[0],
                    batch=4,
                    config=config,
                )

            tokens = _extract_bench_tokens(buf.getvalue())
            self.assertNotIn("dataset-path", tokens)
            self.assertIn("--dataset-path", tokens)
            idx = tokens.index("--dataset-path")
            self.assertEqual(
                tokens[idx : idx + 3],
                ["--dataset-path", config.Dataset.path, "--ignore-eos"],
            )
            name_idx = tokens.index("--dataset-name")
            self.assertEqual(tokens[name_idx + 1], "sharegpt")

    def test_gen_run_scripts_non_random_dataset_command(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            config = self._make_config(
                tmpdir, {"name": "sharegpt", "path": "prompts.json"}
            )
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                gen_run_script.gen_run_scripts(config)

            tokens = _extract_bench_tokens(buf.getvalue())
            self.assertIn("--dataset-path", tokens)
            idx = tokens.index("--dataset-path")
            self.assertEqual(
                tokens[idx : idx + 3],
                ["--dataset-path", config.Dataset.path, "--ignore-eos"],
            )

    def test_run_bench_random_dataset_keeps_random_length_flags(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            config = self._make_config(
                tmpdir,
                {
                    "name": "random",
                    "random-input-len": 1024,
                    "random-output-len": 512,
                },
            )
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                gen_run_script.run_bench(
                    container="test-container",
                    model=config.Model[0],
                    batch=4,
                    config=config,
                )

            tokens = _extract_bench_tokens(buf.getvalue())
            self.assertNotIn("--dataset-path", tokens)
            self.assertNotIn("dataset-path", tokens)
            self.assertIn("--random-input-len=1024", tokens)
            self.assertIn("--random-output-len=512", tokens)
            self.assertIn("--ignore-eos", tokens)


if __name__ == "__main__":
    unittest.main()
