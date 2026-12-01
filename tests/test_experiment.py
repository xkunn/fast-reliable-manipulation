import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import yaml

from scripts.experiment import compare, DEFAULT_EXPERIMENT, resolve


class PairedExperimentTests(unittest.TestCase):
    def test_matched_configs_and_resumed_comparison(self):
        spec, _, runs = resolve(DEFAULT_EXPERIMENT)
        control, candidate = runs
        control_train, control_eval = runs[control]
        candidate_train, candidate_eval = runs[candidate]
        self.assertEqual(control_train["data"], candidate_train["data"])
        self.assertEqual(control_train["train"], candidate_train["train"])
        self.assertEqual({k for k in control_train["model"]
                          if control_train["model"][k] != candidate_train["model"][k]},
                         {"mean_flow_objective"})
        self.assertEqual(control_eval["eval"]["seed"], candidate_eval["eval"]["seed"])

        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            for name, configs in runs.items():
                directory = root / name
                directory.mkdir()
                for stage, config in zip(("train", "eval"), configs):
                    (directory / f"{stage}.yaml").write_text(yaml.safe_dump(config))
                (directory / "checkpoint_final.pt").touch()
                # The control alone solves start 0. The candidate alone solves starts 1 and 2.
                wins = {0} if name == control else {1, 2}
                lines = [f"Episode result: task={t}/10 trial={i} success={i in wins} rollout_steps=520"
                         for t in range(1, 11) for i in range(10)]
                lines.append(f"Eval finished: total_episodes=100 total_successes={10 * len(wins)} done")
                (directory / "eval-console.log").write_text("\n".join(lines))
            with patch("scripts.experiment.run") as launch, patch("builtins.print"):
                compare(root, spec, runs)
                report = json.loads((root / "summary.json").read_text())
                self.assertEqual((report["mf_only"], report["imf_only"]), (10, 20))
                self.assertEqual(report["delta_percentage_points"], 10)
                candidate_train["train"]["learning_rate"] *= 2
                with self.assertRaisesRegex(ValueError, "Settings differ"):
                    compare(root, spec, runs)
                launch.assert_not_called()
