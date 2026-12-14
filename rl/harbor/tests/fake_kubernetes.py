"""Stub `kubernetes` package for unit tests that run without the real client.

Blaze tests don't depend on the Kubernetes client: real runs install it from
PyPI through `harbor[gke]`, and the cluster runs are what verify it. Harbor's
`GKEEnvironment` refuses to start unless `import kubernetes` succeeded when
`harbor.environments.gke` was first imported, so `install()` must run before
that import. It is a no-op when the real client is importable, so the same
tests use the real package in a PyPI venv.
"""

from __future__ import annotations

import importlib.util
import sys
import types
from typing import Any


class ApiException(Exception):
  """Mirrors the constructor of `kubernetes.client.rest.ApiException`."""

  def __init__(
      self,
      status: int | None = None,
      reason: str | None = None,
      http_resp: Any = None,
      *,
      body: str | None = None,
      data: Any = None,
  ):
    super().__init__(f"({status}) Reason: {reason}")
    self.status = status
    self.reason = reason
    self.http_resp = http_resp
    self.body = body
    self.data = data


def _unavailable(*args: Any, **kwargs: Any) -> Any:
  del args, kwargs
  raise RuntimeError("stub kubernetes client: patch this call in the test")


def install() -> None:
  """Registers the stub modules unless the real client is importable."""
  if "kubernetes" in sys.modules or importlib.util.find_spec("kubernetes"):
    return
  root = types.ModuleType("kubernetes")
  client = types.ModuleType("kubernetes.client")
  rest = types.ModuleType("kubernetes.client.rest")
  config = types.ModuleType("kubernetes.config")
  stream = types.ModuleType("kubernetes.stream")
  rest.ApiException = ApiException
  client.rest = rest
  client.ApiException = ApiException
  client.ApiClient = _unavailable
  client.CoreV1Api = _unavailable
  config.load_incluster_config = _unavailable
  config.load_kube_config = _unavailable
  stream.stream = _unavailable
  root.client = client
  root.config = config
  root.stream = stream
  sys.modules.update({
      "kubernetes": root,
      "kubernetes.client": client,
      "kubernetes.client.rest": rest,
      "kubernetes.config": config,
      "kubernetes.stream": stream,
  })
