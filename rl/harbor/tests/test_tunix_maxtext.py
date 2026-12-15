"""Tests for harbor_env.adapters.tunix_maxtext streaming scanned restore."""

from __future__ import annotations

import dataclasses
import importlib.util
import os
import sys
import types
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
from harbor_env.adapters import tunix_maxtext

# pylint: enable=g-import-not-at-top


def _unwrap_fake_state(node: Any) -> Any:
  """Recursively unwraps nested dicts of `_FakeParam` leaves."""
  if isinstance(node, dict):
    return {k: _unwrap_fake_state(v) for k, v in node.items()}
  return node.value


class _FakeParam:
  """Minimal `nnx.Param` wrapper double."""

  def __init__(self, value: Any):
    self.value = value

  def get_value(self) -> Any:
    return self.value


class _FakeState:
  """Minimal `nnx.State` double supporting `to_pure_dict` and `flat_state`."""

  def __init__(self, mapping: dict[Any, Any]):
    self._mapping = mapping

  def to_pure_dict(self) -> dict[Any, Any]:
    return {k: _unwrap_fake_state(v) for k, v in self._mapping.items()}

  def flat_state(self) -> list[tuple[tuple[Any, ...], Any]]:
    # pylint: disable-next=protected-access
    return list(tunix_maxtext._flatten_dict(self._mapping).items())


class TunixMaxTextStreamingTest(unittest.TestCase):
  """Tests for streaming scanned Orbax restore and FP8 MoE conversion."""

  def test_tunix_maxtext_iter_leaves_is_self_contained(self):
    """`tunix_maxtext._iter_leaves` works without `tunix.utils.maxtext_utils`."""
    # pylint: disable=protected-access
    self.assertEqual(tunix_maxtext._iter_leaves(None, None), [])
    self.assertEqual(
        tunix_maxtext._iter_leaves({"a": [1, 2], "b": (3,)}, None), [1, 2, 3]
    )
    state = types.SimpleNamespace(flat_state=lambda: [("k", "v1"), ("m", "v2")])
    self.assertEqual(tunix_maxtext._iter_leaves(state, None), ["v1", "v2"])
    # pylint: enable=protected-access

  def test_lookup_checkpoint_leaf_handles_linen_nnx_value_and_v_proj(self):
    """Resolves Linen, NNX `base`+`value`, flat NNX, and attention `value`."""
    # pylint: disable=protected-access
    leaf_a = types.SimpleNamespace(shape=(8, 4))
    leaf_v = types.SimpleNamespace(shape=(4, 2, 8))
    linen_meta = {
        "params": {
            "params": {
                "decoder": {
                    "layers": {
                        "global_layer": {
                            "attention": {
                                "value": {"kernel": leaf_v},
                            }
                        }
                    }
                }
            },
            "extra_col": {"tid": leaf_a},
        },
        "step": types.SimpleNamespace(shape=()),
    }
    self.assertEqual(
        tunix_maxtext._lookup_checkpoint_leaf(
            linen_meta,
            (
                "decoder",
                "layers",
                "global_layer",
                "attention",
                "value",
                "kernel",
            ),
        ),
        (
            (
                "params",
                "params",
                "decoder",
                "layers",
                "global_layer",
                "attention",
                "value",
                "kernel",
            ),
            leaf_v,
        ),
    )
    self.assertEqual(
        tunix_maxtext._lookup_checkpoint_leaf(linen_meta, ("tid",)),
        (("params", "extra_col", "tid"), leaf_a),
    )

    nnx_meta = {
        "base": {
            "decoder": {
                "attention": {
                    "value": {"kernel": {"value": leaf_v}},
                }
            }
        }
    }
    self.assertEqual(
        tunix_maxtext._lookup_checkpoint_leaf(
            nnx_meta, ("decoder", "attention", "value", "kernel")
        ),
        (
            ("base", "decoder", "attention", "value", "kernel", "value"),
            leaf_v,
        ),
    )
    self.assertIsNone(
        tunix_maxtext._lookup_checkpoint_leaf(nnx_meta, ("decoder", "missing"))
    )
    # pylint: enable=protected-access

  def test_schedule_restore_batches_orders_largest_first_and_merges_smalls(
      self,
  ):
    """Bundles shared sources, orders largest-first, and batches smalls."""
    # pylint: disable=protected-access
    bf16 = types.SimpleNamespace(itemsize=2)
    abstract = {
        ("local", "wi_0"): types.SimpleNamespace(shape=(1000,), dtype=bf16),
        ("local", "wi_1"): types.SimpleNamespace(shape=(1000,), dtype=bf16),
        ("local", "wo"): types.SimpleNamespace(shape=(1000,), dtype=bf16),
        ("small_a",): types.SimpleNamespace(shape=(100,), dtype=bf16),
        ("small_b",): types.SimpleNamespace(shape=(150,), dtype=bf16),
    }
    groups = [
        types.SimpleNamespace(
            source_keys=(("small_a",),), op="identity", local_index=None
        ),
        types.SimpleNamespace(
            source_keys=(("local", "wi_0"), ("local", "wi_1")),
            op="fuse_moe",
            local_index=0,
        ),
        types.SimpleNamespace(
            source_keys=(("local", "wi_0"), ("local", "wi_1")),
            op="fuse_moe",
            local_index=1,
        ),
        types.SimpleNamespace(
            source_keys=(("small_b",),), op="identity", local_index=None
        ),
        types.SimpleNamespace(
            source_keys=(("local", "wo"),), op="slice", local_index=0
        ),
    ]
    batches = tunix_maxtext._schedule_restore_batches(
        groups, abstract, num_devices=2, small_batch_bytes_per_dev=500
    )
    # Budget = 2 * 500 = 1000 bytes.
    # Batch 1: local wi_0+wi_1 (4000 bytes, 2 shared groups -> 1 restore).
    # Batch 2: local wo (2000 bytes).
    # Batch 3: small_b + small_a merged (300 + 200 = 500 <= 1000 bytes).
    self.assertEqual(len(batches), 3)
    self.assertEqual(batches[0][0], (("local", "wi_0"), ("local", "wi_1")))
    self.assertEqual([g.local_index for g in batches[0][1]], [0, 1])
    self.assertEqual(batches[0][2], 4000)
    self.assertEqual(batches[1][0], (("local", "wo"),))
    self.assertEqual(batches[1][2], 2000)
    self.assertEqual(set(batches[2][0]), {("small_a",), ("small_b",)})
    self.assertEqual(batches[2][2], 500)
    # pylint: enable=protected-access

  def test_streaming_load_partial_restores_and_frees_sources_per_batch(self):
    """Streaming load never calls `from_pretrained` and frees each batch."""
    # pylint: disable=protected-access
    bf16 = types.SimpleNamespace(itemsize=2)

    class _FakeArray:
      """Minimal array double tracking shape, sharding, and deletion."""

      def __init__(self, shape, name, dtype=bf16, sharding="S"):
        self.shape = shape
        self.ndim = len(shape)
        self.dtype = dtype
        self.sharding = sharding
        self.name = name
        self._deleted = False

      def delete(self):
        self._deleted = True

      def is_deleted(self):
        return self._deleted

    abstract_model = types.SimpleNamespace(
        mesh="mesh0",
        state=_FakeState({
            "decoder": {
                "layers": {
                    "wi_0": _FakeParam(
                        types.SimpleNamespace(
                            shape=(4, 2, 100), dtype=bf16, sharding="S_src"
                        )
                    ),
                    "wi_1": _FakeParam(
                        types.SimpleNamespace(
                            shape=(4, 2, 100), dtype=bf16, sharding="S_src"
                        )
                    ),
                }
            },
            "embed": _FakeParam(
                types.SimpleNamespace(
                    shape=(10, 4), dtype=bf16, sharding="S_emb"
                )
            ),
        }),
    )
    target_state = _FakeState({
        "model": {
            "decoder": {
                "layers_0": {
                    "wi": _FakeParam(
                        _FakeArray((4, 200), "tgt_wi0", sharding="S_tgt")
                    ),
                },
                "layers_1": {
                    "wi": _FakeParam(
                        _FakeArray((4, 200), "tgt_wi1", sharding="S_tgt")
                    ),
                },
            },
            "embed": _FakeParam(
                _FakeArray((10, 4), "tgt_emb", sharding="S_emb")
            ),
        }
    })
    disk_meta = {
        "params": {
            "params": {
                "decoder": {
                    "layers": {
                        "wi_0": types.SimpleNamespace(shape=(4, 2, 100)),
                        "wi_1": types.SimpleNamespace(shape=(4, 2, 100)),
                    }
                },
                "embed": types.SimpleNamespace(shape=(10, 4)),
            }
        }
    }

    live_restored_sources: list[_FakeArray] = []
    restore_calls: list[tuple[bool, list[tuple[Any, ...]], list[bool]]] = []

    class _FakeCheckpointer:
      """Records partial-restore calls and prior-batch deletion state."""

      def metadata(self, path):
        del path
        return types.SimpleNamespace(
            item_metadata=types.SimpleNamespace(tree=disk_meta, use_zarr3=False)
        )

      def restore(self, path, *, args=None, **kwargs):
        """Restores only the leaves present in `args.item`."""
        del path, kwargs
        flat_item = tunix_maxtext._flatten_dict(args.item)
        # Snapshot whether previously restored sources were already freed.
        prev_deleted = [arr.is_deleted() for arr in live_restored_sources]
        restore_calls.append(
            (bool(args.partial_restore), sorted(flat_item.keys()), prev_deleted)
        )
        restored = {}
        for k, spec in flat_item.items():
          arr = _FakeArray(
              spec.shape, f"src:{'.'.join(k)}", sharding=spec.sharding
          )
          live_restored_sources.append(arr)
          restored[k] = arr
        return tunix_maxtext._unflatten_dict(restored)

    fake_ocp = types.SimpleNamespace(
        Checkpointer=lambda handler: _FakeCheckpointer(),
        PyTreeCheckpointHandler=lambda **kw: object(),
        ArrayRestoreArgs=type("ArrayRestoreArgs", (), {}),
        type_handlers=types.SimpleNamespace(
            is_ocdbt_checkpoint=lambda p: False
        ),
        checkpoint_utils=types.SimpleNamespace(
            construct_restore_args=lambda item: item
        ),
        args=types.SimpleNamespace(PyTreeRestore=types.SimpleNamespace),
    )
    fake_epath = types.SimpleNamespace(Path=lambda p: p)
    fake_nnx = types.SimpleNamespace(
        Param=_FakeParam,
        state=lambda m, cls=None: m.state,
    )

    def _tree_map(fn, tree):
      if isinstance(tree, dict):
        return {k: _tree_map(fn, v) for k, v in tree.items()}
      return fn(tree)

    fake_jax = types.SimpleNamespace(
        Array=_FakeArray,
        devices=lambda: ["d0", "d1"],
        block_until_ready=lambda x: x,
        device_put=lambda arr, sharding: _FakeArray(
            arr.shape, f"put:{arr.name}", sharding=sharding
        ),
        tree_util=types.SimpleNamespace(
            tree_map=_tree_map,
            tree_leaves=lambda tree: tunix_maxtext._iter_leaves(tree, None),
        ),
    )

    group_moe = types.SimpleNamespace(
        source_keys=(
            ("decoder", "layers", "wi_0"),
            ("decoder", "layers", "wi_1"),
        ),
        op="fuse_moe",
        local_index=None,
        quantize_to_fp8=False,
        source_path="decoder.layers.wi_0",
        targets=(
            (0, ("decoder", "layers_0", "wi")),
            (1, ("decoder", "layers_1", "wi")),
        ),
    )
    group_emb = types.SimpleNamespace(
        source_keys=(("embed",),),
        op="identity",
        local_index=None,
        quantize_to_fp8=False,
        source_path="embed",
        targets=((None, ("embed",)),),
    )

    class _FakeConverter:
      """Minimal converter double returning predetermined plan and outputs."""

      fp8_moe = False

      def _build_plan(self, src, tgt, skip):
        del src, tgt, skip
        return [group_emb, group_moe]

      def _execute_group(self, group, src_flat, tgt_flat):
        del tgt_flat
        if group.op == "identity":
          k = group.source_keys[0]
          return [(k, src_flat[k])]
        return [
            (
                ("decoder", "layers_0", "wi"),
                _FakeArray((4, 200), "out_wi0", sharding="S_src"),
            ),
            (
                ("decoder", "layers_1", "wi"),
                _FakeArray((4, 200), "out_wi1", sharding="S_src"),
            ),
        ]

    fake_weight_converter = types.SimpleNamespace(
        _group_plan=lambda plan, **kw: list(plan)
    )
    fake_mcu = types.SimpleNamespace(
        create_nnx_abstract_model=lambda cfg, **kw: (
            None,
            abstract_model,
        ),
        from_pretrained=mock.Mock(
            side_effect=AssertionError("from_pretrained must not be called")
        ),
    )
    fake_modules = {
        "etils": types.SimpleNamespace(epath=fake_epath),
        "etils.epath": fake_epath,
        "orbax": types.SimpleNamespace(checkpoint=fake_ocp),
        "orbax.checkpoint": fake_ocp,
        "maxtext": types.SimpleNamespace(),
        "maxtext.integration": types.SimpleNamespace(),
        "maxtext.integration.vllm": types.SimpleNamespace(),
        "maxtext.integration.vllm.weight_converter": fake_weight_converter,
    }
    with (
        mock.patch.dict(sys.modules, fake_modules),
        mock.patch.object(tunix_maxtext, "_SMALL_BATCH_BYTES_PER_DEVICE", 500),
    ):
      converted = tunix_maxtext._try_streaming_load_and_convert(
          "/ckpt/items",
          types.SimpleNamespace(),
          _FakeConverter(),
          target_state,
          ckpt_prefuse_moe=False,
          mesh_tp=1,
          model_creation_utils=fake_mcu,
          model_mode="autoregressive",
          nnx_mod=fake_nnx,
          jax_mod=fake_jax,
      )

    self.assertIsNotNone(converted)
    fake_mcu.from_pretrained.assert_not_called()
    # Two partial_restore calls: MoE first (largest), then embed.
    self.assertEqual(len(restore_calls), 2)
    self.assertTrue(restore_calls[0][0])
    self.assertEqual(
        restore_calls[0][1],
        [
            ("params", "params", "decoder", "layers", "wi_0"),
            ("params", "params", "decoder", "layers", "wi_1"),
        ],
    )
    # Before restoring batch 2 (embed), both batch-1 MoE sources were deleted.
    self.assertTrue(restore_calls[1][0])
    self.assertEqual(restore_calls[1][1], [("params", "params", "embed")])
    self.assertEqual(restore_calls[1][2], [True, True])
    # Identity output `embed` stays live; MoE outputs resharded onto S_tgt.
    emb_out = converted["model"]["embed"].value
    wi0_out = converted["model"]["decoder"]["layers_0"]["wi"].value
    self.assertFalse(emb_out.is_deleted())
    self.assertFalse(wi0_out.is_deleted())
    self.assertEqual(wi0_out.sharding, "S_tgt")
    # pylint: enable=protected-access

  def test_streaming_load_preserves_zero_copy_equivalent_sharding_alias(self):
    """Equivalent-sharding `device_put` aliases must stay live after cleanup."""
    # pylint: disable=protected-access
    fp32 = types.SimpleNamespace(itemsize=4)

    class _EquivSharding:
      """Distinct sharding object equivalent to another mesh's sharding."""

      def __init__(self, mesh_name: str):
        self.mesh_name = mesh_name

      def is_equivalent_to(self, other: Any, ndim: int) -> bool:
        del ndim
        return isinstance(other, _EquivSharding)

    class _SharedBuffer:
      """Simulates a single XLA PjRtBuffer shared across zero-copy aliases."""

      def __init__(self):
        self.deleted = False

    class _AliasedArray:
      """Array wrapper sharing `_SharedBuffer` across equivalent `device_put`."""

      def __init__(self, shape, sharding, buf: _SharedBuffer | None = None):
        self.shape = shape
        self.ndim = len(shape)
        self.dtype = fp32
        self.sharding = sharding
        self._buf = buf or _SharedBuffer()

      def delete(self):
        self._buf.deleted = True

      def is_deleted(self):
        return self._buf.deleted

    src_sharding = _EquivSharding("scanned_mesh")
    tgt_sharding = _EquivSharding("vllm_mesh")
    self.assertNotEqual(src_sharding, tgt_sharding)

    abstract_model = types.SimpleNamespace(
        mesh="scanned_mesh",
        state=_FakeState({
            "decoder": {
                "decoder_norm": {
                    "scale": _FakeParam(
                        types.SimpleNamespace(
                            shape=(4096,), dtype=fp32, sharding=src_sharding
                        )
                    )
                }
            }
        }),
    )
    target_state = _FakeState({
        "model": {
            "decoder": {
                "decoder_norm": {
                    "scale": _FakeParam(_AliasedArray((4096,), tgt_sharding))
                }
            }
        }
    })
    disk_meta = {
        "params": {
            "params": {
                "decoder": {
                    "decoder_norm": {
                        "scale": types.SimpleNamespace(shape=(4096,))
                    }
                }
            }
        }
    }

    class _FakeCheckpointer:
      """Minimal checkpointer double returning aliased arrays."""

      def metadata(self, path):
        del path
        return types.SimpleNamespace(
            item_metadata=types.SimpleNamespace(tree=disk_meta, use_zarr3=False)
        )

      def restore(self, path, *, args=None, **kwargs):
        del path, kwargs
        flat_item = tunix_maxtext._flatten_dict(args.item)
        return tunix_maxtext._unflatten_dict({
            k: _AliasedArray(spec.shape, spec.sharding)
            for k, spec in flat_item.items()
        })

    def _zero_copy_device_put(arr, sharding):
      if arr.sharding.is_equivalent_to(sharding, arr.ndim):
        return _AliasedArray(arr.shape, sharding, buf=arr._buf)
      return _AliasedArray(arr.shape, sharding)

    def _tree_map(fn, tree):
      if isinstance(tree, dict):
        return {k: _tree_map(fn, v) for k, v in tree.items()}
      return fn(tree)

    fake_ocp = types.SimpleNamespace(
        Checkpointer=lambda handler: _FakeCheckpointer(),
        PyTreeCheckpointHandler=lambda **kw: object(),
        ArrayRestoreArgs=type("ArrayRestoreArgs", (), {}),
        type_handlers=types.SimpleNamespace(
            is_ocdbt_checkpoint=lambda p: False
        ),
        checkpoint_utils=types.SimpleNamespace(
            construct_restore_args=lambda item: item
        ),
        args=types.SimpleNamespace(PyTreeRestore=types.SimpleNamespace),
    )
    fake_epath = types.SimpleNamespace(Path=lambda p: p)
    fake_nnx = types.SimpleNamespace(
        Param=_FakeParam,
        state=lambda m, cls=None: m.state,
    )
    fake_jax = types.SimpleNamespace(
        Array=_AliasedArray,
        devices=lambda: ["d0"],
        block_until_ready=lambda x: x,
        device_put=_zero_copy_device_put,
        tree_util=types.SimpleNamespace(
            tree_map=_tree_map,
            tree_leaves=lambda tree: tunix_maxtext._iter_leaves(tree, None),
        ),
    )
    group_norm = types.SimpleNamespace(
        source_keys=(("decoder", "decoder_norm", "scale"),),
        op="identity",
        local_index=None,
        quantize_to_fp8=False,
        source_path="decoder.decoder_norm.scale",
        targets=((None, ("decoder", "decoder_norm", "scale")),),
    )

    class _FakeConverter:
      """Minimal converter double returning a single identity group."""

      fp8_moe = False

      def _build_plan(self, src, tgt, skip):
        del src, tgt, skip
        return [group_norm]

      def _execute_group(self, group, src_flat, tgt_flat):
        del tgt_flat
        k = group.source_keys[0]
        return [(k, src_flat[k])]

    fake_modules = {
        "etils": types.SimpleNamespace(epath=fake_epath),
        "etils.epath": fake_epath,
        "orbax": types.SimpleNamespace(checkpoint=fake_ocp),
        "orbax.checkpoint": fake_ocp,
        "maxtext": types.SimpleNamespace(),
        "maxtext.integration": types.SimpleNamespace(),
        "maxtext.integration.vllm": types.SimpleNamespace(),
        "maxtext.integration.vllm.weight_converter": types.SimpleNamespace(
            _group_plan=lambda plan, **kw: list(plan)
        ),
    }
    fake_mcu = types.SimpleNamespace(
        create_nnx_abstract_model=lambda cfg, **kw: (None, abstract_model)
    )
    with mock.patch.dict(sys.modules, fake_modules):
      converted = tunix_maxtext._try_streaming_load_and_convert(
          "/ckpt/items",
          types.SimpleNamespace(),
          _FakeConverter(),
          target_state,
          ckpt_prefuse_moe=False,
          mesh_tp=1,
          model_creation_utils=fake_mcu,
          model_mode="autoregressive",
          nnx_mod=fake_nnx,
          jax_mod=fake_jax,
      )

    self.assertIsNotNone(converted)
    norm_out = converted["model"]["decoder"]["decoder_norm"]["scale"].value
    self.assertIs(norm_out.sharding, tgt_sharding)
    self.assertFalse(norm_out.is_deleted())

  def test_make_partial_restore_args_handles_shape_mismatch(self):
    """Preserves stored_shape on both evenly-shardable and replicated fallbacks."""
    # pylint: disable=protected-access

    @dataclasses.dataclass
    class _FakeArrayRestoreArgs:
      """Minimal Orbax `ArrayRestoreArgs` test double."""

      global_shape: tuple[int, ...] | None = None
      shape: tuple[int, ...] | None = None
      sharding: Any = None
      mesh: Any = None
      mesh_axes: Any = None

    class _FakeNamedSharding:
      """Minimal `jax.sharding.NamedSharding` test double."""

      def __init__(self, mesh: Any, spec: Any):
        self.mesh = mesh
        self.spec = spec

    mesh = types.SimpleNamespace(shape={"tp": 4})
    sharded = _FakeNamedSharding(mesh, (None, "tp"))
    fake_jax = types.SimpleNamespace(
        sharding=types.SimpleNamespace(
            NamedSharding=_FakeNamedSharding,
            PartitionSpec=lambda *axes: tuple(axes),
        )
    )
    fake_ocp = types.SimpleNamespace(
        ArrayRestoreArgs=_FakeArrayRestoreArgs,
        checkpoint_utils=types.SimpleNamespace(
            construct_restore_args=lambda item: {
                k: _FakeArrayRestoreArgs(
                    global_shape=v.shape,
                    shape=v.shape,
                    sharding=v.sharding,
                    mesh=mesh,
                    mesh_axes=(None, "tp"),
                )
                for k, v in item.items()
            }
        ),
    )

    partial_item = {
        "even_pad": types.SimpleNamespace(shape=(2, 12), sharding=sharded),
        "uneven_kv": types.SimpleNamespace(shape=(2, 8), sharding=sharded),
    }
    stored_metas = {
        ("even_pad",): types.SimpleNamespace(shape=(2, 8)),
        ("uneven_kv",): types.SimpleNamespace(shape=(2, 2)),
    }

    restore_args = tunix_maxtext._make_partial_restore_args(
        partial_item, stored_metas, mesh, fake_ocp, fake_jax
    )

    # Evenly shardable mismatch keeps the target sharding with stored_shape.
    even_arg = restore_args["even_pad"]
    self.assertEqual(even_arg.global_shape, (2, 8))
    self.assertEqual(even_arg.shape, (2, 8))
    self.assertIs(even_arg.sharding, sharded)

    # Non-divisible mismatch falls back to replicated sharding AND still sets
    # global_shape/shape to stored_shape so Orbax's strict=True check does not
    # repopulate the padded model shape from partial_item.
    uneven_arg = restore_args["uneven_kv"]
    self.assertEqual(uneven_arg.global_shape, (2, 2))
    self.assertEqual(uneven_arg.shape, (2, 2))
    self.assertIsInstance(uneven_arg.sharding, _FakeNamedSharding)
    self.assertEqual(uneven_arg.sharding.spec, ())
    self.assertIsNone(uneven_arg.mesh)
    self.assertIsNone(uneven_arg.mesh_axes)

    # Rank mismatch fails fast instead of passing an invalid (shape, sharding).
    with self.assertRaisesRegex(ValueError, "Rank mismatch"):
      tunix_maxtext._make_partial_restore_args(
          {
              "bad_rank": types.SimpleNamespace(
                  shape=(2, 4, 8), sharding=sharded
              )
          },
          {("bad_rank",): types.SimpleNamespace(shape=(2, 4))},
          mesh,
          fake_ocp,
          fake_jax,
      )

  def test_import_moe_fused_layout_prefers_convert_utils_with_fallback(self):
    """Prefers `convert_utils.MoEFusedLayout`, falls back to `weight_converter`."""
    # pylint: disable=protected-access
    canonical_layout = object()
    legacy_layout = object()
    fake_wc = types.SimpleNamespace(MoEFusedLayout=legacy_layout)
    fake_modules = {
        "maxtext": types.SimpleNamespace(),
        "maxtext.integration": types.SimpleNamespace(),
        "maxtext.integration.vllm": types.SimpleNamespace(
            weight_converter=fake_wc
        ),
        "maxtext.integration.vllm.weight_converter": fake_wc,
    }
    with mock.patch.dict(sys.modules, fake_modules):
      self.assertIs(
          tunix_maxtext._import_moe_fused_layout(
              types.SimpleNamespace(MoEFusedLayout=canonical_layout)
          ),
          canonical_layout,
      )
      self.assertIs(
          tunix_maxtext._import_moe_fused_layout(types.SimpleNamespace()),
          legacy_layout,
      )

  def test_import_tunix_reshard_prefers_utils_with_rl_fallback(self):
    """Prefers `tunix.utils.reshard`, falls back to `tunix.rl.reshard`."""
    # pylint: disable=protected-access
    canonical_mod = types.ModuleType("tunix.utils.reshard")
    legacy_mod = types.ModuleType("tunix.rl.reshard")
    tunix_pkg = types.ModuleType("tunix")
    utils_pkg = types.ModuleType("tunix.utils")
    utils_pkg.reshard = canonical_mod  # type: ignore[attr-defined]
    rl_pkg = types.ModuleType("tunix.rl")
    rl_pkg.reshard = legacy_mod  # type: ignore[attr-defined]
    with mock.patch.dict(
        sys.modules,
        {
            "tunix": tunix_pkg,
            "tunix.utils": utils_pkg,
            "tunix.utils.reshard": canonical_mod,
            "tunix.rl": rl_pkg,
            "tunix.rl.reshard": legacy_mod,
        },
    ):
      self.assertIs(tunix_maxtext._import_tunix_reshard(), canonical_mod)

    empty_utils_pkg = types.ModuleType("tunix.utils")
    with mock.patch.dict(
        sys.modules,
        {
            "tunix": tunix_pkg,
            "tunix.utils": empty_utils_pkg,
            "tunix.utils.reshard": None,
            "tunix.rl": rl_pkg,
            "tunix.rl.reshard": legacy_mod,
        },
    ):
      self.assertIs(tunix_maxtext._import_tunix_reshard(), legacy_mod)


if __name__ == "__main__":
  unittest.main()
