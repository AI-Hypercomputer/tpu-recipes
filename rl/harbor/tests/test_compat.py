"""Tests for harbor_env.harbor.compat (Harbor fixes PyPI releases lack)."""

from __future__ import annotations

import asyncio
import importlib.util
import json
import os
import pathlib
import sys
import tempfile
from typing import Any
import unittest
from unittest import mock

_ENV_ROOT = os.path.abspath(
    os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
)
if (
    importlib.util.find_spec("harbor_env") is None
    and _ENV_ROOT not in sys.path
):
  sys.path.append(_ENV_ROOT)

# pylint: disable=g-import-not-at-top
from harbor.models.job import config as job_config
from harbor.models.trial.config import AgentConfig
from harbor.models.trial.config import TaskConfig
from harbor.models.trial.config import TrialConfig
from harbor.trial import queue
from harbor_env.harbor import compat

# pylint: enable=g-import-not-at-top


class _FakeTrial:
  """What the queue uses of a created Trial: hooks and run()."""

  def __init__(self, config, result):
    self.config = config
    self._result = result

  def add_hook(self, *args, **kwargs):
    del args, kwargs

  async def run(self):
    return self._result


class CompatTest(unittest.TestCase):

  def setUp(self):
    super().setUp()
    # apply() changes Harbor's classes; put them back after each test.
    field = job_config.RetryConfig.model_fields["wait_multiplier"]
    default = field.default
    original = queue.TrialQueue._execute_trial_with_retries
    original_init = queue.TrialQueue.__init__

    def restore():
      field.default = default
      job_config.RetryConfig.model_rebuild(force=True)
      queue.TrialQueue._execute_trial_with_retries = original
      queue.TrialQueue.__init__ = original_init

    self.addCleanup(restore)
    self.tmp = pathlib.Path(self.enterContext(tempfile.TemporaryDirectory()))

  def _trial_config(self, task: str, **agent: Any) -> TrialConfig:
    task_dir = self.tmp / "tasks" / task
    task_dir.mkdir(parents=True)
    return TrialConfig(
        task=TaskConfig(path=task_dir),
        trial_name=f"{task}__1",
        trials_dir=self.tmp / "jobs",
        agent=AgentConfig(**agent),
    )

  def test_queue_backs_off_with_two_unless_the_config_sets_it(self):
    """CLI-shaped configs (`harbor run` always builds `retry`) back off by 2.0.

    Runs on any Harbor: where Harbor defaults to 2.0 itself the fix is off and
    the results are the same.
    """
    applied = "retry_wait_multiplier" in compat.apply()
    self.assertEqual(applied, job_config.RetryConfig().wait_multiplier == 1.0)
    for retry, want in (
        ({}, 2.0),
        ({"max_retries": 3}, 2.0),
        ({"wait_multiplier": 1.0}, 1.0),
        ({"wait_multiplier": 3.0}, 3.0),
    ):
      with self.subTest(retry=retry):
        config = job_config.JobConfig.model_validate({"retry": retry})
        trial_queue = queue.TrialQueue(1, config.retry)
        self.assertEqual(trial_queue._retry_config.wait_multiplier, want)  # pylint: disable=protected-access
        self.assertEqual(trial_queue._retry_config.max_retries, config.retry.max_retries)  # pylint: disable=protected-access
    no_config = queue.TrialQueue(n_concurrent=1)
    self.assertEqual(no_config._retry_config.wait_multiplier, 2.0)  # pylint: disable=protected-access
    # Applying again changes nothing.
    self.assertNotIn("retry_wait_multiplier", compat.apply())

  def test_retry_fix_is_off_where_harbor_has_it(self):
    field = job_config.RetryConfig.model_fields["wait_multiplier"]
    field.default = 2.0
    init = queue.TrialQueue.__init__
    self.assertFalse(compat._apply_retry_backoff())  # pylint: disable=protected-access
    self.assertIs(queue.TrialQueue.__init__, init)

  def test_start_failure_counts_with_the_agents_trials(self):
    """Same agent and model names as a started trial; resumable trial dir."""
    for i, (agent, name, model) in enumerate((
        ({"name": "oracle", "model_name": "openai/gpt-4o"}, "oracle", "gpt-4o"),
        ({"import_path": "harbor.agents.oracle:OracleAgent"}, "oracle", None),
        ({"import_path": "no.such.module:Agent"}, "no.such.module:Agent", None),
    )):
      with self.subTest(agent=agent):
        trial_config = self._trial_config(f"task{i}", **agent)
        result = compat.creation_failure_result(
            trial_config, FileNotFoundError("environment class not found")
        )
        self.assertEqual(result.agent_info.name, name)
        if model is None:
          self.assertIsNone(result.agent_info.model_info)
        else:
          self.assertEqual(result.agent_info.model_info.name, "gpt-4o")
          self.assertEqual(result.agent_info.model_info.provider, "openai")
        trial_dir = self.tmp / "jobs" / trial_config.trial_name
        # `Job._maybe_init_existing_job` reads config.json on resume.
        self.assertEqual(
            TrialConfig.model_validate_json(
                (trial_dir / "config.json").read_text()
            ),
            trial_config,
        )
        self.assertTrue((trial_dir / "result.json").exists())

  def test_failed_trial_start_does_not_cancel_the_job(self):
    """As in `Job._run_trials_with_queue`: trials run in one TaskGroup."""
    if hasattr(queue.TrialQueue, "set_trial_locks"):
      self.skipTest("installed Harbor already has harbor#2735")
    good, bad = self._trial_config("good"), self._trial_config("bad")
    ok = mock.Mock(exception_info=None, trial_name=good.trial_name)

    async def create(trial_config, **kwargs):
      del kwargs
      if trial_config.trial_name == bad.trial_name:
        raise FileNotFoundError("environment class not found")
      await asyncio.sleep(0.05)  # Still running when `bad` fails.
      return _FakeTrial(trial_config, ok)

    async def run_job():
      trial_queue = queue.TrialQueue(n_concurrent=2)
      async with asyncio.TaskGroup() as tg:
        tasks = [
            tg.create_task(c) for c in trial_queue.submit_batch([good, bad])
        ]
      return [t.result() for t in tasks]

    with mock.patch("harbor.trial.trial.Trial.create", create):
      with self.assertRaises(ExceptionGroup):  # Unpatched: the job dies.
        asyncio.run(run_job())
      self.assertIn("trial_create_containment", compat.apply())
      good_result, bad_result = asyncio.run(run_job())

    self.assertIs(good_result, ok)
    self.assertEqual(
        bad_result.exception_info.exception_type, "FileNotFoundError"
    )
    self.assertEqual(bad_result.trial_name, bad.trial_name)
    self.assertEqual(bad_result.task_name, "bad")
    written = json.loads(
        (self.tmp / "jobs" / bad.trial_name / "result.json").read_text()
    )
    self.assertEqual(
        written["exception_info"]["exception_type"], "FileNotFoundError"
    )
    self.assertNotIn("trial_create_containment", compat.apply())

  def test_containment_is_off_where_harbor_has_it(self):

    class PatchedQueue(queue.TrialQueue):

      def set_trial_locks(self, trial_locks):
        del trial_locks

    with mock.patch.object(queue, "TrialQueue", PatchedQueue):
      self.assertFalse(compat._apply_trial_create_containment())  # pylint: disable=protected-access

  def test_unknown_harbor_queue_fails_loudly(self):
    """A Harbor without the fix or the method it wraps stops the run."""

    class OtherQueue:
      pass

    with mock.patch.object(queue, "TrialQueue", OtherQueue):
      with self.assertRaisesRegex(RuntimeError, "harbor#2735.*compat.py"):
        compat.apply()


if __name__ == "__main__":
  unittest.main()
