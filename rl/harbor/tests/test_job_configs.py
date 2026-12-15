"""Checks the checked-in Harbor job configs under environments/configs/."""

from __future__ import annotations

import importlib.util
import os
import pathlib
import re
import sys
import unittest

_ENV_ROOT = pathlib.Path(__file__).resolve().parent.parent
if (
    importlib.util.find_spec("harbor_env") is None
    and str(_ENV_ROOT) not in sys.path
):
  sys.path.append(str(_ENV_ROOT))

# pylint: disable=g-import-not-at-top
from harbor.models.job.config import JobConfig
import yaml

# pylint: enable=g-import-not-at-top

_TASK_RE = re.compile(r"^[A-Za-z0-9_.-]+__[A-Za-z0-9_.-]+-\d+$")


def _configs_dir() -> pathlib.Path:
  """Returns the configs/ directory under rl/harbor/."""
  path = _ENV_ROOT / "configs"
  if path.is_dir():
    return path
  raise FileNotFoundError(f"configs dir not found: {path}")


class SwebenchVerifiedSmokeConfigTest(unittest.TestCase):
  """The 50-task smoke config is a valid JobConfig of known-good tasks."""

  def setUp(self):
    super().setUp()
    configs = _configs_dir()
    self.config = JobConfig.model_validate(
        yaml.safe_load(
            (configs / "swebench_verified_smoke50.yaml").read_text("utf-8")
        )
    )
    self.invalid = self.config.datasets[0].exclude_task_names or []

  def test_dataset_is_pinned(self):
    (dataset,) = self.config.datasets
    self.assertEqual(
        (dataset.name, dataset.version), ("swebench-verified", "1.0")
    )

  def test_backend_and_agent(self):
    self.assertEqual(
        self.config.environment.import_path,
        "harbor_env.harbor.agent_sandbox_env:AgentSandboxEnvironment",
    )
    self.assertEqual([a.name for a in self.config.agents], ["oracle"])
    # Cluster settings come from --ek, never from this public file.
    self.assertEqual(self.config.environment.kwargs, {})

  def test_fifty_unique_valid_tasks(self):
    tasks = self.config.datasets[0].task_names
    self.assertEqual(len(tasks), 50)
    self.assertEqual(len(set(tasks)), 50)
    self.assertEqual(tasks, sorted(tasks))
    for task in tasks:
      self.assertRegex(task, _TASK_RE)
    self.assertFalse(set(tasks) & set(self.invalid))

  def test_every_repository_is_covered(self):
    repos = {t.rsplit("-", 1)[0] for t in self.config.datasets[0].task_names}
    self.assertEqual(len(repos), 12)

  def test_oracle_invalid_tasks_are_excluded(self):
    """The 20 tasks Oracle can't pass are listed and never selected."""
    self.assertEqual(len(self.invalid), 20)
    self.assertEqual(len(set(self.invalid)), 20)
    self.assertIn("psf__requests-2317", self.invalid)
    for task in self.invalid:
      self.assertRegex(task, _TASK_RE)


if __name__ == "__main__":
  unittest.main()
