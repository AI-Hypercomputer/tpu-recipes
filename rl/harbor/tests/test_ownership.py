"""Tests for harbor_env.harbor.ownership."""

import importlib.util
import os
import sys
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
from harbor_env.harbor import ownership

# pylint: enable=g-import-not-at-top

_OWNER = ownership.OwnerPod(name="run-eval-driver-0-0-abc", uid="uid-1")


class OwnershipTest(unittest.TestCase):
  """Tests for owner references on fleet resources."""

  def test_parse(self):
    self.assertEqual(
        ownership.OwnerPod.parse("run-eval-driver-0-0-abc:uid-1"), _OWNER
    )
    for bad in ("no-uid", ":uid", "name:", ""):
      with self.subTest(bad=bad):
        with self.assertRaisesRegex(ValueError, "name:uid"):
          ownership.OwnerPod.parse(bad)

  def test_own_patches_each_resource(self):
    api = mock.Mock()
    api.get_namespaced_custom_object.return_value = {
        "metadata": {"name": "claim-1", "resourceVersion": "7"}
    }
    ownership.own(api, "ns", ownership.CLAIMS, ["claim-1"], _OWNER)
    api.patch_namespaced_custom_object.assert_called_once_with(
        "extensions.agents.x-k8s.io",
        "v1beta1",
        "ns",
        "sandboxclaims",
        "claim-1",
        [
            {"op": "test", "path": "/metadata/resourceVersion", "value": "7"},
            {
                "op": "add",
                "path": "/metadata/ownerReferences",
                "value": [{
                    "apiVersion": "v1",
                    "kind": "Pod",
                    "name": "run-eval-driver-0-0-abc",
                    "uid": "uid-1",
                    "blockOwnerDeletion": False,
                }],
            },
        ],
        _content_type="application/json-patch+json",
    )

  def test_own_keeps_other_owners_and_skips_its_own(self):
    """Rollout workers share a run's warm pools: each adds itself."""
    other = {"uid": "uid-2"}
    api = mock.Mock()
    api.get_namespaced_custom_object.side_effect = [
        {"metadata": {"resourceVersion": "3", "ownerReferences": [other]}},
        {
            "metadata": {
                "resourceVersion": "4",
                "ownerReferences": [{"uid": "uid-1"}],
            }
        },
    ]
    ownership.own(api, "ns", ownership.WARMPOOLS, ["pool-a", "pool-b"], _OWNER)
    (call,) = api.patch_namespaced_custom_object.call_args_list
    self.assertEqual(call.args[4], "pool-a")
    self.assertEqual(
        call.args[5][1],
        {
            "op": "add",
            "path": "/metadata/ownerReferences/-",
            "value": _OWNER.reference(),
        },
    )

  def test_own_retries_a_concurrent_change(self):
    """A resource changed since it was read is re-read; other errors raise."""
    conflict = Exception("test failed")
    conflict.status = 422
    api = mock.Mock()
    api.get_namespaced_custom_object.side_effect = [
        {"metadata": {"resourceVersion": "1"}},
        {
            "metadata": {
                "resourceVersion": "2",
                "ownerReferences": [{"uid": "x"}],
            }
        },
    ]
    api.patch_namespaced_custom_object.side_effect = [conflict, None]
    ownership.own(api, "ns", ownership.WARMPOOLS, ["pool-a"], _OWNER)
    second = api.patch_namespaced_custom_object.call_args_list[1].args[5]
    self.assertEqual(second[0]["value"], "2")
    self.assertEqual(second[1]["path"], "/metadata/ownerReferences/-")

    forbidden = Exception("forbidden")
    forbidden.status = 403
    api.get_namespaced_custom_object.side_effect = None
    api.get_namespaced_custom_object.return_value = {
        "metadata": {"resourceVersion": "1"}
    }
    api.patch_namespaced_custom_object.side_effect = forbidden
    with self.assertRaises(Exception):
      ownership.own(api, "ns", ownership.WARMPOOLS, ["pool-a"], _OWNER)

  def test_own_run_patches_unowned_pools_and_templates_of_the_run(self):
    """Only the run's resources, and only those not already owned."""
    owned = {
        "metadata": {"name": "pool-a", "ownerReferences": [{"uid": "uid-1"}]}
    }
    unowned = {"metadata": {"name": "pool-b"}}
    template = {"metadata": {"name": "tmpl-b"}}
    api = mock.Mock()
    api.list_namespaced_custom_object.side_effect = [
        {"items": [owned, unowned]},
        {"items": [template]},
    ]
    api.get_namespaced_custom_object.return_value = {
        "metadata": {"resourceVersion": "1"}
    }
    self.assertEqual(ownership.own_run(api, "ns", "run", _OWNER), 2)
    for call in api.list_namespaced_custom_object.call_args_list:
      self.assertEqual(
          call.kwargs["label_selector"], "agents.x-k8s.io/asrl-run-id=run"
      )
    patched = [
        (c.args[3], c.args[4])
        for c in api.patch_namespaced_custom_object.call_args_list
    ]
    self.assertEqual(
        patched,
        [("sandboxwarmpools", "pool-b"), ("sandboxtemplates", "tmpl-b")],
    )


if __name__ == "__main__":
  unittest.main()
