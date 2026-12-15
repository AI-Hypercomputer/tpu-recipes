"""Tests for harbor_env.harbor.summary and harbor_env.harbor.run_eval."""

from __future__ import annotations

import importlib.util
import io
import json
import os
import pathlib
import shlex
import shutil
import sys
import tempfile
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
from harbor_env.harbor import compat
from harbor_env.harbor import eval_jobset
from harbor_env.harbor import run_eval
from harbor_env.harbor import summary

# pylint: enable=g-import-not-at-top


def _trial(
    task,
    reward=None,
    exception=None,
    start="2026-11-16T10:00:00Z",
    end="2026-11-16T10:10:00Z",
):
  result = {
      "task_name": task,
      "trial_name": f"{task}__abc",
      "started_at": start,
      "finished_at": end,
      "environment_setup": {
          "started_at": start,
          "finished_at": "2026-11-16T10:00:05Z",
      },
      "agent_execution": {
          "started_at": "2026-11-16T10:00:10Z",
          "finished_at": "2026-11-16T10:08:10Z",
      },
      "verifier": None,
      "verifier_result": (
          {"rewards": {"reward": reward}} if reward is not None else None
      ),
      "exception_info": (
          {"exception_type": exception, "exception_message": "x"}
          if exception
          else None
      ),
  }
  return result


class SummaryTest(unittest.TestCase):

  def test_statuses_and_totals(self):
    results = [
        _trial("a", reward=1.0),
        _trial("b", reward=0.0),
        _trial("c", exception="AgentTimeoutError"),
        _trial("d", exception="RewardFileNotFoundError"),
        _trial("e"),  # no reward, no exception
        _trial("f", reward=0.0, exception="ContextLengthExceededError"),
        _trial("g", reward=1.0, exception="AgentTimeoutError"),
    ]
    s = summary.summarize(
        results,
        harbor_command="harbor run -p x",
        dataset_ref="gs://b/ds/1.0",
        harbor_version="0.24.0",
    )
    status = {t["task"]: t["status"] for t in s["trials"]}
    self.assertEqual(
        status,
        {
            "a": "solved",
            "b": "failed",
            "c": "model_error",
            "d": "infra_error",
            "e": "infra_error",
            "f": "context_limit",
            "g": "solved",
        },
    )
    totals = s["totals"]
    self.assertEqual(totals["trials"], 7)
    self.assertEqual(totals["solved"], 2)
    self.assertEqual(totals["failed"], 1)
    self.assertEqual(totals["model_errors"], 1)
    self.assertEqual(totals["context_limits"], 1)
    self.assertEqual(totals["infra_errors"], 2)
    # Model errors and context limits count as 0; infra errors are not scored.
    self.assertEqual(totals["scored_trials"], 5)
    self.assertEqual(totals["mean_reward"], 0.4)
    self.assertEqual(
        totals["exception_types"],
        {
            "AgentTimeoutError": 2,
            "ContextLengthExceededError": 1,
            "RewardFileNotFoundError": 1,
        },
    )
    self.assertEqual(
        s["provenance"],
        {
            "harbor_command": "harbor run -p x",
            "harbor_version": "0.24.0",
            "dataset_ref": "gs://b/ds/1.0",
        },
    )

  def test_timings(self):
    s = summary.summarize([
        _trial("a", reward=1.0),
        _trial(
            "b",
            reward=1.0,
            start="2026-11-16T10:05:00Z",
            end="2026-11-16T10:30:00Z",
        ),
    ])
    self.assertEqual(s["timings"]["wall_clock_seconds"], 1800.0)
    self.assertEqual(s["timings"]["agent_execution_seconds"]["p50"], 480.0)
    self.assertEqual(s["timings"]["environment_setup_seconds"]["max"], 5.0)
    self.assertIsNone(s["timings"]["verifier_seconds"])
    self.assertEqual(s["trials"][0]["seconds"], 600.0)

  def test_retried_attempts_are_counted(self):
    retried = [
        _trial("a", exception="SandboxInfraError"),
        _trial("a", exception="SandboxInfraError"),
        _trial("b", exception="EnvironmentStartTimeoutError"),
    ]
    s = summary.summarize(
        [_trial("a", reward=1.0), _trial("b", reward=0.0)],
        retried_attempts=retried,
    )
    self.assertEqual(s["totals"]["infra_errors"], 0)
    self.assertEqual(s["totals"]["retried_attempts"], 3)
    self.assertEqual(
        s["totals"]["infra_retries"],
        {"EnvironmentStartTimeoutError": 1, "SandboxInfraError": 2},
    )
    self.assertEqual([t["retries"] for t in s["trials"]], [2, 1])

  def test_compat_keeps_retried_attempts_for_the_summary(self):
    with tempfile.TemporaryDirectory() as tmp:
      job = pathlib.Path(tmp, "jobs", "job1")
      trial_dir = job / "a__abc"
      for _ in range(2):  # two failed attempts of the same trial
        trial_dir.mkdir(parents=True)
        (trial_dir / "result.json").write_text(
            json.dumps(_trial("a", exception="SandboxInfraError"))
        )
        compat.record_retried_attempt(trial_dir)
        shutil.rmtree(trial_dir)
      compat.record_retried_attempt(job / "missing")  # no result: no-op
      kept = sorted(p.name for p in (job / "retried_attempts").iterdir())
      self.assertEqual(kept, ["a__abc__0.json", "a__abc__1.json"])
      # Kept attempts are not mistaken for trials.
      self.assertEqual(summary.load_trial_results(str(job.parent)), [])
      self.assertEqual(len(summary.load_retried_attempts(str(job.parent))), 2)

  def test_sandbox_oom_counts_against_the_agent(self):
    """Out of the sandbox's own memory: reward 0, not an infra error."""
    s = summary.summarize([_trial("a", exception="SandboxOOMError")])
    self.assertEqual(s["trials"][0]["status"], "model_error")
    self.assertEqual(s["totals"]["infra_errors"], 0)
    self.assertEqual(s["totals"]["mean_reward"], 0.0)

  def test_context_limit_is_counted_apart(self):
    """An installed agent's context-window exit is not an infra error."""
    results = [
        # mini-SWE-agent stopped on the context window; Harbor reports the
        # failed agent command generically and still grades.
        _trial("ctx-0", 0.0, "NetworkConnectionError"),
        _trial("ctx-1", 1.0, "NetworkConnectionError"),
        # A real network failure stays an infra error.
        _trial("net", None, "NetworkConnectionError"),
        # A context-window exit whose verifier gave no reward is not graded.
        _trial("ungraded", None, "NetworkConnectionError"),
        # Harbor's own context exception (e.g. Terminus-2).
        _trial("t2", 0.0, "ContextLengthExceededError"),
        _trial("slow", 0.0, "AgentTimeoutError"),
    ]
    exits = {
        "ctx-0__abc": "ContextWindowExceededError",
        "ctx-1__abc": "ContextWindowExceededError",
        "net__abc": "Submitted",
        "ungraded__abc": "ContextWindowExceededError",
    }
    s = summary.summarize(results, agent_exits=exits)
    status = {t["task"]: t["status"] for t in s["trials"]}
    self.assertEqual(
        status,
        {
            "ctx-0": "context_limit",
            "ctx-1": "solved",
            "net": "infra_error",
            "ungraded": "infra_error",
            "t2": "context_limit",
            "slow": "model_error",
        },
    )
    self.assertEqual(s["totals"]["context_limits"], 2)
    self.assertEqual(s["totals"]["model_errors"], 1)
    self.assertEqual(s["totals"]["infra_errors"], 2)
    self.assertEqual(s["totals"]["scored_trials"], 4)
    self.assertEqual(
        {t["task"]: t.get("agent_exit") for t in s["trials"]}["ctx-0"],
        "ContextWindowExceededError",
    )

  def test_agent_exits_are_read_from_trajectories(self):
    with tempfile.TemporaryDirectory() as tmp:
      trial = pathlib.Path(tmp) / "job" / "t__abc"
      (trial / "agent").mkdir(parents=True)
      (trial / "result.json").write_text("{}")
      (trial / "agent" / "mini-swe-agent.trajectory.json").write_text(
          json.dumps({"info": {"exit_status": "ContextWindowExceededError"}})
      )
      other = pathlib.Path(tmp) / "job" / "u__abc"
      other.mkdir()
      (other / "result.json").write_text("{}")
      self.assertEqual(
          summary.load_agent_exits(tmp),
          {"t__abc": "ContextWindowExceededError", "u__abc": None},
      )

  def test_reward_without_reward_key(self):
    record = summary.trial_record(
        {"verifier_result": {"rewards": {"pass": 1}}, "task_name": "t"}
    )
    self.assertEqual(record["reward"], 1.0)
    self.assertEqual(record["status"], "solved")

  def test_main_writes_summary_and_jobs(self):
    with tempfile.TemporaryDirectory() as tmp:
      jobs = pathlib.Path(tmp, "jobs")
      for task, reward in (("a", 1.0), ("b", 0.0)):
        trial_dir = jobs / "2026-11-16__10-00-00" / f"{task}__abc"
        trial_dir.mkdir(parents=True)
        (trial_dir / "result.json").write_text(
            json.dumps(_trial(task, reward=reward))
        )
      out = pathlib.Path(tmp, "out")
      with mock.patch("sys.stdout"):
        code = summary.main([
            str(jobs), "--out", str(out), "--upload-jobs",
            "--harbor-command", "harbor run", "--dataset-ref", "ds@1.0",
        ])  # fmt: skip
      self.assertEqual(code, 0)
      written = json.loads((out / "summary.json").read_text())
      self.assertEqual(written["totals"]["solved"], 1)
      self.assertEqual(written["provenance"]["dataset_ref"], "ds@1.0")
      self.assertGreater((out / "jobs.tar.gz").stat().st_size, 0)


_CONFIG = {
    "namespace": "ns",
    "service_account": "sa",
    "image": "registry.example/driver@sha256:abc",
    "prebuilt_image": True,
    "driver_node_selector": "pool=cpu",
    "results_root": "gs://bucket/eval_results",
    "ek": {"cluster_name": "cluster", "namespace": "ns"},
}


class RunEvalTest(unittest.TestCase):

  def setUp(self):
    super().setUp()
    self.enterContext(
        mock.patch.dict(os.environ, {"OPENAI_API_KEY": ""}, clear=False)
    )
    tmp = tempfile.TemporaryDirectory()
    self.addCleanup(tmp.cleanup)
    self.config = os.path.join(tmp.name, "cluster.json")
    pathlib.Path(self.config).write_text(json.dumps(_CONFIG))
    self.tasks = os.path.join(tmp.name, "tasks.txt")
    pathlib.Path(self.tasks).write_text("t1,t2\nt3\n")

  def _build(self, *extra):
    return run_eval.build(
        run_eval.parse_args([
            "--config", self.config, "--name-prefix", "run1",
            "--wheel", "harbor_env-0.1.0-py3-none-any.whl",
            "--dataset-uri", "gs://bucket/ds/1.0",
            "--api-base", "http://server:8000/v1", "--model", "m",
            *extra,
        ])
    )  # fmt: skip

  def _split(self, argv):
    i = argv.index("--")
    return argv[:i], argv[i + 1 :]

  def test_terminus2(self):
    flags, harbor = self._split(
        self._build("--agent", "terminus-2", "--concurrency", "32")
    )
    self.assertIn("--prebuilt-image", flags)
    self.assertEqual(
        flags[flags.index("--results-uri") + 1], "gs://bucket/eval_results/run1"
    )
    self.assertIn("max_concurrent=32", flags)
    self.assertIn("warm_window=32", flags)
    self.assertNotIn("egress_enforced=false", flags)
    self.assertEqual(harbor[:4], ["-a", "terminus-2", "-m", "openai/m"])
    self.assertIn("api_base=http://server:8000/v1", harbor)
    model_info = json.loads(
        next(a for a in harbor if a.startswith("model_info=")).split("=", 1)[1]
    )
    self.assertEqual(model_info["max_input_tokens"], 65536)
    i = harbor.index("-n")
    self.assertEqual(harbor[i : i + 2], ["-n", "32"])
    self.assertEqual(
        harbor[i + 2 :],
        [
            "-r",
            "2",
            "--retry-include",
            "SandboxInfraError",
            "--retry-include",
            "PodNotFoundError",
            "--retry-include",
            "EnvironmentStartTimeoutError",
            "--retry-include",
            "DownloadVerifierDirError",
        ],
    )  # fmt: skip

  def test_mini_swe_agent_gets_network(self):
    flags, harbor = self._split(
        self._build("--agent", "mini-swe-agent", "--task-file", self.tasks)
    )
    self.assertIn("egress_enforced=false", flags)
    self.assertIn("OPENAI_API_BASE=http://server:8000/v1", harbor)
    self.assertIn("MSWEA_API_KEY=EMPTY", harbor)
    self.assertIn("OPENAI_API_KEY=EMPTY", harbor)
    self.assertEqual(
        [harbor[i + 1] for i, a in enumerate(harbor) if a == "-i"],
        ["t1", "t2", "t3"],
    )

  def test_mini_swe_agent_rejects_enforced_egress(self):
    for value in (True, "true", "True", "1", "yes"):
      with self.subTest(value=value):
        with self.assertRaises(ValueError):
          run_eval.env_kwargs(
              {"egress_enforced": value}, agent="mini-swe-agent", concurrency=1
          )
    with self.assertRaises(ValueError):
      run_eval.env_kwargs(
          {}, agent="mini-swe-agent", concurrency=1, egress_enforced=True
      )

  def test_egress_enforced_and_api_key_flags(self):
    flags, harbor = self._split(
        self._build(
            "--agent",
            "terminus-2",
            "--egress-enforced",
            "--api-key",
            "sk-secret",
        )
    )
    self.assertIn("egress_enforced=true", flags)
    llm_kwargs = json.loads(
        next(a for a in harbor if a.startswith("llm_kwargs=")).split("=", 1)[1]
    )
    self.assertEqual(llm_kwargs["api_key"], "sk-secret")

  def test_dynamic_network_policy(self):
    """The tasks' own phase policies, with only the model host allowed."""
    flags, harbor = self._split(
        self._build("--agent", "mini-swe-agent", "--dynamic-network-policy")
    )
    self.assertIn("dynamic_network_policy=true", flags)
    self.assertNotIn("egress_enforced=false", flags)
    i = harbor.index("--allow-agent-host")
    self.assertEqual(harbor[i + 1], "server")
    flags, harbor = self._split(
        self._build("--agent", "terminus-2", "--dynamic-network-policy")
    )
    self.assertIn("dynamic_network_policy=true", flags)
    self.assertNotIn("--allow-agent-host", harbor)
    flags, harbor = self._split(self._build("--agent", "mini-swe-agent"))
    self.assertNotIn("dynamic_network_policy=true", flags)
    self.assertNotIn("--allow-agent-host", harbor)

  def test_registry_dataset_and_extra_args(self):
    argv = run_eval.build(
        run_eval.parse_args([
            "--config", self.config, "--name-prefix", "run2",
            "--wheel", "w.whl", "--dataset", "terminal-bench@2.0",
            "--agent", "terminus-2", "--api-base", "http://s/v1",
            "--model", "m", "--n-tasks", "5", "--attempts", "4",
            "--results-uri", "gs://other/x", "--infra-retries", "0",
            "--", "--max-retries", "1",
        ])
    )  # fmt: skip
    flags, harbor = self._split(argv)
    self.assertNotIn("--dataset-uri", flags)
    self.assertEqual(flags[flags.index("--results-uri") + 1], "gs://other/x")
    self.assertEqual(harbor[:2], ["-d", "terminal-bench@2.0"])
    self.assertEqual(
        harbor[-8:], ["-l", "5", "-n", "16", "-k", "4", "--max-retries", "1"]
    )

  def test_eval_jobset_accepts_argv(self):
    """The generated argv drives eval_jobset to a driver with a summary step."""
    with tempfile.TemporaryDirectory() as tmp:
      wheel = pathlib.Path(tmp, "harbor_env-0.1.0-py3-none-any.whl")
      wheel.write_bytes(b"wheel")
      argv = run_eval.build(
          run_eval.parse_args([
              "--config", self.config, "--name-prefix", "run3",
              "--wheel", str(wheel), "--dataset-uri", "gs://bucket/ds/1.0",
              "--agent", "terminus-2", "--api-base", "http://s/v1",
              "--api-key", "sk-live-secret",
              "--model", "m", "--dry-run", "--",
              "--ae", "CUSTOM_TOKEN=tok-123", "--ak", "api_key=ak-456",
          ])
      )  # fmt: skip
      with mock.patch("sys.stdout") as stdout:
        self.assertEqual(eval_jobset.main(argv), 0)
      printed = "".join(c.args[0] for c in stdout.write.call_args_list)
    script = json.loads(printed)["items"][1]["spec"]["replicatedJobs"][0][
        "template"
    ]["spec"]["template"]["spec"]["containers"][0]["args"][0]
    summary_line = next(
        line
        for line in script.splitlines()
        if "harbor_env.harbor.summary" in line
    )
    parts = shlex.split(summary_line.split(" || ")[0])
    self.assertEqual(
        parts[parts.index("--out") + 1], "gs://bucket/eval_results/run3"
    )
    self.assertEqual(
        parts[parts.index("--dataset-ref") + 1], "gs://bucket/ds/1.0"
    )
    harbor_cmd = parts[parts.index("--harbor-command") + 1]
    self.assertIn("-a terminus-2", harbor_cmd)
    self.assertNotIn("sk-live-secret", harbor_cmd)
    self.assertNotIn("tok-123", harbor_cmd)
    self.assertNotIn("ak-456", harbor_cmd)
    self.assertIn("CUSTOM_TOKEN=<redacted>", harbor_cmd)
    self.assertIn("api_key=<redacted>", harbor_cmd)
    self.assertIn('"api_key": "<redacted>"', harbor_cmd)

  def test_main_redacts_secrets_on_stderr_but_passes_real_argv(self):
    """main() redacts API keys on stderr while forwarding unredacted argv."""
    base_args = [
        "--config",
        self.config,
        "--name-prefix",
        "run4",
        "--wheel",
        "w.whl",
        "--dataset-uri",
        "gs://bucket/ds/1.0",
        "--api-base",
        "http://server:8000/v1",
        "--model",
        "m",
    ]
    with (
        mock.patch.object(
            run_eval.eval_jobset, "main", return_value=0
        ) as jobset_main,
        mock.patch("sys.stderr", new_callable=io.StringIO) as stderr,
    ):
      code = run_eval.main([
          *base_args,
          "--agent",
          "terminus-2",
          "--api-key",
          "sk-live-secret",
          "--",
          "--ae",
          "CUSTOM_TOKEN=tok-123",
          "--ak",
          "api_key=ak-456",
          "--ve",
          "VERIFIER_TOKEN=vt-789",
          "--uk",
          'llm_kwargs= {"api_key": "uk-999"}',
      ])
    self.assertEqual(code, 0)
    logged = stderr.getvalue()
    self.assertNotIn("sk-live-secret", logged)
    self.assertNotIn("tok-123", logged)
    self.assertNotIn("ak-456", logged)
    self.assertNotIn("vt-789", logged)
    self.assertNotIn("uk-999", logged)
    self.assertIn('"api_key": "<redacted>"', logged)
    self.assertIn("CUSTOM_TOKEN=<redacted>", logged)
    self.assertIn("api_key=<redacted>", logged)
    self.assertIn("VERIFIER_TOKEN=<redacted>", logged)
    self.assertIn("api_base=http://server:8000/v1", logged)
    forwarded = " ".join(jobset_main.call_args.args[0])
    self.assertIn("sk-live-secret", forwarded)
    self.assertIn("tok-123", forwarded)
    self.assertIn("ak-456", forwarded)
    self.assertIn("vt-789", forwarded)
    self.assertIn("uk-999", forwarded)

    with (
        mock.patch.dict(
            os.environ, {"OPENAI_API_KEY": "sk-env-secret"}, clear=False
        ),
        mock.patch.object(
            run_eval.eval_jobset, "main", return_value=0
        ) as jobset_main,
        mock.patch("sys.stderr", new_callable=io.StringIO) as stderr,
    ):
      code = run_eval.main([*base_args, "--agent", "mini-swe-agent"])
    self.assertEqual(code, 0)
    logged = stderr.getvalue()
    self.assertNotIn("sk-env-secret", logged)
    self.assertIn("MSWEA_API_KEY=<redacted>", logged)
    self.assertIn("OPENAI_API_KEY=<redacted>", logged)
    self.assertIn("OPENAI_API_BASE=http://server:8000/v1", logged)
    forwarded = " ".join(jobset_main.call_args.args[0])
    self.assertIn("MSWEA_API_KEY=sk-env-secret", forwarded)
    self.assertIn("OPENAI_API_KEY=sk-env-secret", forwarded)


if __name__ == "__main__":
  unittest.main()
