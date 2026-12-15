"""Loads a scanned MaxText checkpoint into Tunix's in-process vLLM sampler.

`load_and_convert_scanned_checkpoint` extends Tunix's scanned MaxText loader
with:

- Streaming per-group Orbax partial restore (`create_nnx_abstract_model` +
  `PyTreeRestore(..., partial_restore=True)`), restoring large MoE tensors
  one group at a time (largest first) directly into FP8/unrolled target buffers
  and deleting each BF16 source immediately. This avoids both random full-model
  allocation (`create_nnx_sharded_model`) and holding all BF16 scanned weights
  on device simultaneously, so a 397B BF16 scanned checkpoint fits on 4 TPU
  chips (8 devices) alongside FP8 MoE rollout weights.
- Per-block JIT conversion and quantization for FP8 MoE groups, bounding
  transient BF16 intermediates to a single block instead of all blocks at once.
- `fp8_moe=True` turns on the MaxText converter's FP8 quantization of MoE
  weights.
- In-place `nnx.update` of `vllm_sampler.transformer_state` before
  `reinitialize_cache()` (when available) to avoid double-copying rollout
  weights during KV-cache reallocation.
- Buffers the sampler ends up using are never freed, and every sampler leaf is
  verified live after conversion.
"""

# pylint: disable=g-import-not-at-top,protected-access,broad-exception-caught

from collections.abc import Mapping, Sequence
import dataclasses
import importlib
import logging
import math
import os
import time
from typing import Any

# Batch small non-MoE source tensors together into one Orbax partial_restore
# call up to this per-device budget, while large MoE tensors each restore alone.
_SMALL_BATCH_BYTES_PER_DEVICE = 4 * 1024**3


def _iter_leaves(tree: Any, jax_mod: Any) -> list[Any]:
  """Returns the leaves of `tree` (NNX State, JAX pytree, or containers)."""
  if tree is None:
    return []
  flat_state = getattr(tree, "flat_state", None)
  if callable(flat_state):
    return [val for _, val in flat_state()]
  tree_util = getattr(jax_mod, "tree_util", None)
  if tree_util is not None and hasattr(tree_util, "tree_leaves"):
    return list(tree_util.tree_leaves(tree))
  if isinstance(tree, dict):
    out: list[Any] = []
    for val in tree.values():
      out.extend(_iter_leaves(val, jax_mod))
    return out
  if isinstance(tree, (list, tuple)):
    out = []
    for val in tree:
      out.extend(_iter_leaves(val, jax_mod))
    return out
  return [tree]


def _unwrap_var(node: Any) -> Any:
  """Unwraps an `nnx.Variable`-like wrapper without triggering `.value` warnings."""
  get_value = getattr(node, "get_value", None)
  if callable(get_value):
    return get_value()
  if hasattr(node, "value"):
    return node.value
  return node


def _delete_pytree_buffers(tree, jax_mod, keep_tree=None, only_param=False):
  """Frees the arrays of `tree` not in `keep_tree` (or only its Params)."""
  array_cls = getattr(jax_mod, "Array", ())
  if not isinstance(array_cls, type):
    return
  flat_state = getattr(tree, "flat_state", None)
  if only_param and callable(flat_state):
    from flax import nnx  # pyrefly: ignore[missing-import]

    for _, var in flat_state():
      if not isinstance(var, nnx.Param):
        continue
      val = _unwrap_var(var)
      if isinstance(val, array_cls) and not val.is_deleted():
        try:
          val.delete()
        except Exception:
          pass
    return
  keep_ids = set()
  if keep_tree is not None:
    for leaf in _iter_leaves(keep_tree, jax_mod):
      keep_ids.add(id(_unwrap_var(leaf)))
  for leaf in _iter_leaves(tree, jax_mod):
    val = _unwrap_var(leaf)
    if id(val) in keep_ids:
      continue
    if isinstance(val, array_cls) and not val.is_deleted():
      try:
        val.delete()
      except Exception:
        pass


def _shardings_are_equivalent(s1, s2, ndim: int | None = None) -> bool:
  if s1 == s2:
    return True
  is_eq = getattr(s1, "is_equivalent_to", None)
  if ndim is not None and callable(is_eq):
    try:
      return bool(is_eq(s2, ndim))
    except Exception:
      return False
  return False


def _place_on_sharding(arr: Any, tgt_sharding: Any, jax_mod: Any) -> Any:
  """Places `arr` onto `tgt_sharding`, deleting the old buffer if replaced."""
  out_sharding = getattr(arr, "sharding", None)
  if (
      tgt_sharding is None
      or out_sharding is None
      or out_sharding == tgt_sharding
      or not hasattr(jax_mod, "device_put")
  ):
    return arr
  equiv_sharding = _shardings_are_equivalent(
      out_sharding, tgt_sharding, getattr(arr, "ndim", None)
  )
  resharded = jax_mod.device_put(arr, tgt_sharding)
  if hasattr(jax_mod, "block_until_ready"):
    jax_mod.block_until_ready(resharded)
  if not equiv_sharding:
    _delete_pytree_buffers(arr, jax_mod, keep_tree=resharded)
  return resharded


def _to_pure_dict(tree: Any) -> Any:
  """Unwraps nnx.State / FrozenDict / nnx.Variable into plain nested dicts."""
  if hasattr(tree, "to_pure_dict"):
    tree = tree.to_pure_dict()
  if hasattr(tree, "unfreeze"):
    tree = tree.unfreeze()
  if hasattr(tree, "items"):
    return {k: _to_pure_dict(v) for k, v in tree.items()}
  return _unwrap_var(tree)


def _flatten_dict(
    tree: Mapping[Any, Any], prefix: tuple[Any, ...] = ()
) -> dict[tuple[Any, ...], Any]:
  """Flattens a nested mapping into `{path_tuple: leaf}`."""
  flat: dict[tuple[Any, ...], Any] = {}
  for key, val in tree.items():
    path = prefix + (key,)
    if isinstance(val, Mapping):
      flat.update(_flatten_dict(val, path))
    else:
      flat[path] = val
  return flat


def _unflatten_dict(flat: Mapping[tuple[Any, ...], Any]) -> dict[Any, Any]:
  """Rebuilds a nested dict from `{path_tuple: leaf}`."""
  root: dict[Any, Any] = {}
  for path, val in flat.items():
    node = root
    for part in path[:-1]:
      child = node.get(part)
      if child is None:
        child = {}
        node[part] = child
      node = child
    node[path[-1]] = val
  return root


def _strip_root(
    flat: Mapping[tuple[Any, ...], Any], root: str
) -> tuple[dict[tuple[Any, ...], Any], tuple[Any, ...]]:
  """Strips repeated leading `root` keys shared by every path in `flat`."""
  stripped = dict(flat)
  depth = 0
  while stripped and all(k and k[0] == root for k in stripped):
    stripped = {k[1:]: v for k, v in stripped.items()}
    depth += 1
  return stripped, (root,) * depth


def _non_param_paths(state: Any, nnx_mod: Any) -> frozenset[tuple[Any, ...]]:
  """Returns paths in `state` held by non-`nnx.Param` variables."""
  flat_state = getattr(state, "flat_state", None)
  if not callable(flat_state):
    return frozenset()
  param_cls = getattr(nnx_mod, "Param", None)
  if param_cls is None:
    return frozenset()
  return frozenset(
      tuple(path)
      for path, var in flat_state()
      if not isinstance(var, param_cls)
  )


def _leaf_nbytes(leaf: Any) -> int:
  """Estimated global byte size of an array or `ShapeDtypeStruct`."""
  shape = getattr(leaf, "shape", None)
  if shape is None:
    return 0
  dtype = getattr(leaf, "dtype", None)
  itemsize = getattr(dtype, "itemsize", None)
  if itemsize is None and dtype is not None:
    try:
      import numpy as np  # pylint: disable=import-outside-toplevel

      itemsize = np.dtype(dtype).itemsize
    except Exception:
      itemsize = 2
  return int(math.prod(shape)) * int(itemsize or 2)


def _log_hbm(stage: str, jax_mod: Any) -> None:
  """Logs device 0 HBM usage and peak if reported by the JAX backend."""
  try:
    devices = jax_mod.devices()
    if not devices:
      return
    stats = devices[0].memory_stats()
    if not isinstance(stats, Mapping):
      return
    gib = float(1024**3)
    in_use = stats.get("bytes_in_use")
    peak = stats.get("peak_bytes_in_use")
    limit = stats.get("bytes_limit")
    if in_use is not None and limit is not None:
      peak_str = f"{peak / gib:.2f}" if peak is not None else "?"
      logging.info(
          "Scanned checkpoint HBM [%s]: in_use=%.2f GiB, peak=%s GiB /"
          " %.2f GiB (device 0)",
          stage,
          in_use / gib,
          peak_str,
          limit / gib,
      )
  except Exception:
    pass


def _lookup_checkpoint_leaf(
    meta_tree: Mapping[str, Any], key: tuple[Any, ...]
) -> tuple[tuple[Any, ...], Any] | None:
  """Resolves a model parameter key to `(disk_path, array_metadata)` in Orbax.

  Handles Linen `{"params": {"params": ...}}` (including sibling collections),
  NNX `{"base": ...}`, flat NNX, and optional `{"value": ArrayMetadata}` leaf
  wrapping.

  Args:
    meta_tree: Nested Orbax metadata tree (`metadata.item_metadata.tree`).
    key: Flattened model parameter key tuple (without `"base"` or `"params"`).

  Returns:
    `(disk_path, stored_meta)` if found, else `None`.
  """

  def _walk(
      root: Mapping[Any, Any], prefix: tuple[Any, ...]
  ) -> tuple[tuple[Any, ...], Any] | None:
    node: Any = root
    resolved: list[Any] = list(prefix)
    for part in key:
      if not isinstance(node, Mapping):
        return None
      if part in node:
        resolved.append(part)
        node = node[part]
      elif str(part) in node:
        resolved.append(str(part))
        node = node[str(part)]
      else:
        return None
    if isinstance(node, Mapping) and "value" in node:
      inner = node["value"]
      if hasattr(inner, "shape"):
        return tuple(resolved) + ("value",), inner
    if hasattr(node, "shape"):
      return tuple(resolved), node
    return None

  params = meta_tree.get("params")
  if isinstance(params, Mapping) and isinstance(params.get("params"), Mapping):
    found = _walk(params["params"], ("params", "params"))
    if found is not None:
      return found
    for col, col_tree in params.items():
      if col != "params" and isinstance(col_tree, Mapping):
        found = _walk(col_tree, ("params", col))
        if found is not None:
          return found
    return None

  base = meta_tree.get("base")
  if isinstance(base, Mapping):
    found = _walk(base, ("base",))
    if found is not None:
      return found
  return _walk(meta_tree, ())


def _schedule_restore_batches(
    groups: Sequence[Any],
    abstract_src_flat: Mapping[tuple[Any, ...], Any],
    *,
    num_devices: int,
    small_batch_bytes_per_dev: int | None = None,
) -> list[tuple[tuple[tuple[Any, ...], ...], list[Any], int]]:
  """Groups plan entries by source keys, sorted largest-first, batching smalls.

  Groups sharing identical `source_keys` (e.g., all cycle slots of a nested
  `local_layers` MoE tensor) are bundled so each tensor is restored from storage
  only once. Bundles are sorted descending by total source byte size so the
  largest BF16 MoE weights restore first while device HBM is nearly empty.
  Small bundles are combined into batches up to `small_batch_bytes_per_dev` per
  device to minimize Orbax metadata/restore round-trips.

  Args:
    groups: Converter `_PlanGroup` sequence.
    abstract_src_flat: Mapping of abstract source keys to `ShapeDtypeStruct`s.
    num_devices: Number of devices across which restored weights are sharded.
    small_batch_bytes_per_dev: Max per-device source bytes per merged batch of
      small tensors (defaults to `_SMALL_BATCH_BYTES_PER_DEVICE`).

  Returns:
    List of `(restore_keys, batch_groups, total_source_bytes)` tuples.
  """
  if small_batch_bytes_per_dev is None:
    small_batch_bytes_per_dev = _SMALL_BATCH_BYTES_PER_DEVICE
  by_src: dict[tuple[tuple[Any, ...], ...], list[Any]] = {}
  order: list[tuple[tuple[Any, ...], ...]] = []
  for group in groups:
    skeys = tuple(group.source_keys)
    if skeys not in by_src:
      by_src[skeys] = []
      order.append(skeys)
    by_src[skeys].append(group)

  bundles: list[tuple[tuple[tuple[Any, ...], ...], list[Any], int]] = []
  for skeys in order:
    nbytes = sum(
        _leaf_nbytes(abstract_src_flat[k])
        for k in dict.fromkeys(skeys)
        if k in abstract_src_flat
    )
    bundles.append((skeys, by_src[skeys], nbytes))
  bundles.sort(key=lambda item: item[2], reverse=True)

  budget = max(1, int(num_devices)) * max(1, int(small_batch_bytes_per_dev))
  batches: list[tuple[tuple[tuple[Any, ...], ...], list[Any], int]] = []
  cur_keys: list[tuple[Any, ...]] = []
  cur_groups: list[Any] = []
  cur_bytes = 0
  for skeys, grp_list, nbytes in bundles:
    if nbytes > budget:
      if cur_groups:
        batches.append((tuple(dict.fromkeys(cur_keys)), cur_groups, cur_bytes))
        cur_keys, cur_groups, cur_bytes = [], [], 0
      batches.append((tuple(dict.fromkeys(skeys)), grp_list, nbytes))
      continue
    if cur_groups and cur_bytes + nbytes > budget:
      batches.append((tuple(dict.fromkeys(cur_keys)), cur_groups, cur_bytes))
      cur_keys, cur_groups, cur_bytes = [], [], 0
    cur_keys.extend(skeys)
    cur_groups.extend(grp_list)
    cur_bytes += nbytes
  if cur_groups:
    batches.append((tuple(dict.fromkeys(cur_keys)), cur_groups, cur_bytes))
  return batches


def _partition_size(partition: Any, mesh: Any) -> int:
  """Total mesh-axis size used to shard a single tensor axis."""
  if partition is None:
    return 1
  names = (partition,) if isinstance(partition, str) else tuple(partition)
  size = 1
  for name in names:
    size *= int(mesh.shape[name])
  return size


def _stored_shape_evenly_shardable(
    sharding: Any, stored_shape: tuple[int, ...], jax_mod: Any
) -> bool:
  """Returns whether `sharding` evenly divides `stored_shape`."""
  named_sharding_cls = getattr(
      getattr(jax_mod, "sharding", None), "NamedSharding", ()
  )
  if not isinstance(named_sharding_cls, type) or not isinstance(
      sharding, named_sharding_cls
  ):
    return False
  spec = sharding.spec
  for axis_idx, dim in enumerate(stored_shape):
    part = spec[axis_idx] if axis_idx < len(spec) else None
    if dim % _partition_size(part, sharding.mesh) != 0:
      return False
  return True


def _make_partial_restore_args(
    partial_item: Mapping[Any, Any],
    disk_stored_metas: Mapping[tuple[Any, ...], Any],
    scanned_mesh: Any,
    ocp_mod: Any,
    jax_mod: Any,
) -> Any:
  """Builds Orbax `ArrayRestoreArgs` for `partial_item`, handling shape pads."""
  raw_args = ocp_mod.checkpoint_utils.construct_restore_args(partial_item)
  flat_args = _flatten_dict(raw_args)
  array_restore_cls = getattr(ocp_mod, "ArrayRestoreArgs", ())
  replicated = None
  if scanned_mesh is not None and hasattr(jax_mod, "sharding"):
    replicated = jax_mod.sharding.NamedSharding(
        scanned_mesh, jax_mod.sharding.PartitionSpec()
    )

  fixed_flat: dict[tuple[Any, ...], Any] = {}
  for disk_path, restore_arg in flat_args.items():
    stored_meta = disk_stored_metas.get(disk_path)
    if (
        isinstance(array_restore_cls, type)
        and isinstance(restore_arg, array_restore_cls)
        and stored_meta is not None
        and hasattr(stored_meta, "shape")
    ):
      stored_shape = tuple(stored_meta.shape)
      global_shape = getattr(restore_arg, "global_shape", None)
      if global_shape is not None and tuple(global_shape) != stored_shape:
        if len(stored_shape) != len(global_shape):
          raise ValueError(
              f"Rank mismatch restoring {'.'.join(map(str, disk_path))}:"
              f" checkpoint has shape {stored_shape}, model expects"
              f" {tuple(global_shape)}."
          )
        if _stored_shape_evenly_shardable(
            restore_arg.sharding, stored_shape, jax_mod
        ):
          restore_arg = dataclasses.replace(
              restore_arg, global_shape=stored_shape, shape=stored_shape
          )
        elif replicated is not None:
          restore_arg = dataclasses.replace(
              restore_arg,
              global_shape=stored_shape,
              shape=stored_shape,
              sharding=replicated,
              mesh=None,
              mesh_axes=None,
          )
    fixed_flat[disk_path] = restore_arg
  return _unflatten_dict(fixed_flat)


def _restore_partial(
    ckptr: Any,
    ckpt_path: Any,
    partial_item: Mapping[Any, Any],
    restore_args: Any,
    ocp_mod: Any,
) -> Any:
  """Restores only the leaves present in `partial_item` via Orbax."""
  args_mod = getattr(ocp_mod, "args", None)
  pytree_restore = getattr(args_mod, "PyTreeRestore", None)
  if callable(pytree_restore):
    try:
      return ckptr.restore(
          ckpt_path,
          args=pytree_restore(
              item=partial_item,
              restore_args=restore_args,
              partial_restore=True,
          ),
      )
    except TypeError:
      pass
  return ckptr.restore(
      ckpt_path,
      item=partial_item,
      transforms={},
      restore_args=restore_args,
  )


def _open_orbax_checkpointer(
    path: str | os.PathLike[str],
    scanned_cfg: Any,
    model_creation_utils: Any,
    ocp_mod: Any,
    epath_mod: Any,
) -> tuple[Any, Any]:
  """Opens an Orbax checkpointer and reads checkpoint metadata."""
  resolve_fn = getattr(
      model_creation_utils,
      "_resolve_pretrained_restore_checkpointer_and_metadata",
      None,
  )
  if callable(resolve_fn):
    return resolve_fn(scanned_cfg)

  ckpt_path = epath_mod.Path(path)
  detected_ocdbt = ocp_mod.type_handlers.is_ocdbt_checkpoint(ckpt_path)
  use_ocdbt = (
      detected_ocdbt
      if isinstance(detected_ocdbt, bool)
      else bool(getattr(scanned_cfg, "checkpoint_storage_use_ocdbt", False))
  )
  use_zarr3 = bool(getattr(scanned_cfg, "checkpoint_storage_use_zarr3", False))
  concurrent_gb = getattr(scanned_cfg, "checkpoint_storage_concurrent_gb", 96)
  ckptr = ocp_mod.Checkpointer(
      ocp_mod.PyTreeCheckpointHandler(
          restore_concurrent_gb=concurrent_gb,
          use_ocdbt=use_ocdbt,
          use_zarr3=use_zarr3,
      )
  )
  metadata = ckptr.metadata(ckpt_path)
  meta_item = getattr(metadata, "item_metadata", metadata)
  meta_zarr3 = getattr(meta_item, "use_zarr3", None)
  if isinstance(meta_zarr3, bool) and meta_zarr3 != use_zarr3:
    ckptr = ocp_mod.Checkpointer(
        ocp_mod.PyTreeCheckpointHandler(
            restore_concurrent_gb=concurrent_gb,
            use_ocdbt=use_ocdbt,
            use_zarr3=meta_zarr3,
        )
    )
  return ckptr, metadata


def _import_moe_fused_layout(convert_utils_mod: Any) -> Any:
  """Returns `MoEFusedLayout` from `convert_utils` or legacy `weight_converter`."""
  layout = getattr(convert_utils_mod, "MoEFusedLayout", None)
  if layout is not None:
    return layout
  from maxtext.integration.vllm.weight_converter import MoEFusedLayout  # pylint: disable=import-outside-toplevel

  return MoEFusedLayout


def _import_tunix_reshard() -> Any:
  """Imports Tunix's reshard module from its canonical or legacy path."""
  try:
    return importlib.import_module("tunix.utils.reshard")
  except ImportError:
    return importlib.import_module("tunix.rl.reshard")


def _execute_fp8_group_per_block(
    converter: Any,
    group: Any,
    loaded_src: Mapping[tuple[Any, ...], Any],
    tgt_flat: Mapping[tuple[Any, ...], Any],
    jax_mod: Any,
    *,
    prefused_arr: Any = None,
) -> list[tuple[tuple[Any, ...], Any]] | None:
  """Executes an FP8 MoE conversion group one block at a time to bound HBM.

  Args:
    converter: `MaxTextToMaxTextConverter` instance providing layout and scan
      axis metadata.
    group: Converter `_PlanGroup` with `quantize_to_fp8=True`.
    loaded_src: Restored source arrays keyed by source parameter path.
    tgt_flat: Flattened rollout target state keyed by target parameter path.
    jax_mod: Imported `jax` module.
    prefused_arr: Optional pre-fused scanned `wi` array when splitting `wi` into
      gate/up halves per block.

  Returns:
    List of `(target_key, array)` pairs placed on target shardings, or `None` if
    MaxText's quantization/conversion helpers are unavailable so the caller can
    fall back to `converter._execute_group`.
  """
  if not getattr(group, "quantize_to_fp8", False) or group.op not in (
      "fuse_moe",
      "slice",
  ):
    return None
  try:
    import jax.numpy as jnp  # pylint: disable=import-outside-toplevel
    from maxtext.integration.vllm import convert_utils  # pylint: disable=import-outside-toplevel
    from maxtext.layers.quantizations import quantize_weight_per_channel  # pylint: disable=import-outside-toplevel

    moe_fused_layout_cls = _import_moe_fused_layout(convert_utils)
  except Exception:
    return None

  _align_per_axis = convert_utils._align_per_axis
  _get_n_shards = convert_utils._get_n_shards
  _interleave_moe_weights = convert_utils._interleave_moe_weights

  by_block: dict[int, tuple[tuple[Any, ...] | None, tuple[Any, ...] | None]] = (
      {}
  )
  for idx, tgt_key in group.targets:
    if idx is None:
      return None
    w_key, s_key = by_block.get(idx, (None, None))
    if str(tgt_key[-1]).endswith("_scale"):
      s_key = tgt_key
    else:
      w_key = tgt_key
    by_block[idx] = (w_key, s_key)

  if not by_block or any(w is None or s is None for w, s in by_block.values()):
    return None

  first_w_key, first_s_key = next(iter(by_block.values()))
  assert first_w_key is not None and first_s_key is not None
  first_w_tgt = tgt_flat[first_w_key]
  first_s_tgt = tgt_flat[first_s_key]
  w_shape = tuple(first_w_tgt.shape)
  w_sharding = getattr(first_w_tgt, "sharding", None)
  s_sharding = getattr(first_s_tgt, "sharding", None)
  s_dtype = first_s_tgt.dtype
  calc_dtype = getattr(converter, "compute_dtype", None)
  scan_axis = int(converter.scan_axis)
  local_index = getattr(group, "local_index", None)
  num_blocks = getattr(converter, "num_blocks", None)
  cycle = getattr(converter, "cycle", None)
  path = group.source_path
  op = group.op

  sample_src = (
      prefused_arr
      if (op == "fuse_moe" and prefused_arr is not None)
      else loaded_src[group.source_keys[0]]
  )
  if num_blocks is not None and sample_src.shape[scan_axis] != int(num_blocks):
    raise ValueError(
        f"Expected {num_blocks} scanned blocks on axis {scan_axis} of {path},"
        f" found shape {sample_src.shape}."
    )
  if local_index is not None and cycle is not None:
    slot_axis = scan_axis + 1
    if (
        sample_src.ndim <= slot_axis
        or sample_src.shape[slot_axis] != int(cycle) - 1
    ):
      raise ValueError(
          f"Expected {int(cycle) - 1} nested cycle slots on axis {slot_axis} of"
          f" {path}, found shape {sample_src.shape}."
      )

  n_shards = 1
  use_concat = False
  if op == "fuse_moe":
    layout = getattr(
        converter,
        "moe_fused_layout",
        moe_fused_layout_cls.PER_SHARD_INTERLEAVE,
    )
    if layout == moe_fused_layout_cls.PER_SHARD_INTERLEAVE:
      tgt_fused_axis = len(w_shape) - 1
      named_cls = getattr(
          getattr(jax_mod, "sharding", None), "NamedSharding", ()
      )
      if isinstance(named_cls, type) and isinstance(w_sharding, named_cls):
        n_shards = _get_n_shards(first_w_tgt, tgt_fused_axis)
      elif getattr(converter, "moe_mlp_tp_size", 0) > 1:
        n_shards = converter.moe_mlp_tp_size
      elif (
          getattr(converter, "kv_tp_size", 0) > 1
          and getattr(converter, "moe_mlp_tp_size", 0) == 1
      ):
        n_shards = 1
      else:
        tp = getattr(converter, "tp", 1)
        n_shards = tp if tp > 1 else _get_n_shards(first_w_tgt, tgt_fused_axis)
    elif layout == moe_fused_layout_cls.CONCAT:
      use_concat = True
    else:
      return None

  def _slice_block(arr: Any, b_idx: Any) -> Any:
    x = jax_mod.lax.dynamic_index_in_dim(
        arr, b_idx, axis=scan_axis, keepdims=False
    )
    if local_index is not None:
      # Dropping `scan_axis` shifts the nested slot axis (`scan_axis + 1`) down
      # to `scan_axis`.
      x = jax_mod.lax.index_in_dim(
          x, local_index, axis=scan_axis, keepdims=False
      )
    if calc_dtype is not None and x.dtype != calc_dtype:
      x = x.astype(calc_dtype)
    return x

  def _fuse_block(w0: Any, w1: Any) -> Any:
    if use_concat:
      half = w_shape[-1] // 2
      half_shape = w_shape[:-1] + (half,)
      w0 = _align_per_axis(w0, half_shape, w_sharding, path)
      w1 = _align_per_axis(w1, half_shape, w_sharding, path)
      return jnp.concatenate([w0, w1], axis=-1)
    return _interleave_moe_weights(
        w0, w1, w_shape, n_shards, axis=len(w_shape) - 1
    )

  jit_kwargs: dict[str, Any] = {}
  if w_sharding is not None and s_sharding is not None:
    jit_kwargs["out_shardings"] = (w_sharding, s_sharding)

  if op == "fuse_moe" and prefused_arr is not None:

    def _run_prefused(wi_full: Any, b_idx: Any):
      blk = _slice_block(wi_full, b_idx)
      half = blk.shape[-1] // 2
      fused = _fuse_block(blk[..., :half], blk[..., half:])
      q_w, scale = quantize_weight_per_channel(fused, channel_axis=2)
      return q_w, scale.astype(s_dtype)

    block_fn = jax_mod.jit(_run_prefused, **jit_kwargs)
    src_args = (prefused_arr,)
  elif op == "fuse_moe":

    def _run_fuse(w0_full: Any, w1_full: Any, b_idx: Any):
      fused = _fuse_block(
          _slice_block(w0_full, b_idx), _slice_block(w1_full, b_idx)
      )
      q_w, scale = quantize_weight_per_channel(fused, channel_axis=2)
      return q_w, scale.astype(s_dtype)

    block_fn = jax_mod.jit(_run_fuse, **jit_kwargs)
    src_args = (
        loaded_src[group.source_keys[0]],
        loaded_src[group.source_keys[1]],
    )
  else:

    def _run_slice(w_full: Any, b_idx: Any):
      blk = _slice_block(w_full, b_idx)
      aligned = _align_per_axis(blk, w_shape, w_sharding, path)
      q_w, scale = quantize_weight_per_channel(aligned, channel_axis=2)
      return q_w, scale.astype(s_dtype)

    block_fn = jax_mod.jit(_run_slice, **jit_kwargs)
    src_args = (loaded_src[group.source_keys[0]],)

  outs: list[tuple[tuple[Any, ...], Any]] = []
  for b_idx, (w_key, s_key) in by_block.items():
    assert w_key is not None and s_key is not None
    q_w, scale = block_fn(*src_args, jnp.int32(b_idx))
    if hasattr(jax_mod, "block_until_ready"):
      jax_mod.block_until_ready((q_w, scale))
    q_w = _place_on_sharding(
        q_w, getattr(tgt_flat[w_key], "sharding", None), jax_mod
    )
    scale = _place_on_sharding(
        scale, getattr(tgt_flat[s_key], "sharding", None), jax_mod
    )
    outs.append((w_key, q_w))
    outs.append((s_key, scale))
  return outs


def _try_streaming_load_and_convert(
    path: str | os.PathLike[str],
    scanned_cfg: Any,
    converter: Any,
    target_state: Any,
    *,
    ckpt_prefuse_moe: bool,
    mesh_tp: int,
    model_creation_utils: Any,
    model_mode: Any,
    nnx_mod: Any,
    jax_mod: Any,
) -> dict[Any, Any] | None:
  """Streams a scanned checkpoint through Orbax partial restore + conversion.

  Builds only the abstract scanned model (0 bytes HBM), derives the conversion
  plan and source-grouped batches (largest MoE tensors first), restores only
  each batch's source leaves from Orbax, converts (per-block for FP8 MoE),
  places outputs onto `target_state`'s shardings, and immediately frees each
  batch's restored source buffers.

  Args:
    path: Orbax checkpoint item directory.
    scanned_cfg: Initialized scanned MaxText config.
    converter: `MaxTextToMaxTextConverter` instance.
    target_state: Rollout `vllm_sampler.transformer_state`.
    ckpt_prefuse_moe: Whether the checkpoint stores pre-fused MoE `wi`.
    mesh_tp: Rollout tensor-parallel size.
    model_creation_utils: Imported `maxtext.utils.model_creation_utils`.
    model_mode: MaxText model mode constant (e.g. `MODEL_MODE_AUTOREGRESSIVE`).
    nnx_mod: Imported `flax.nnx` module.
    jax_mod: Imported `jax` module.

  Returns:
    Nested dict of `nnx.Param` converted weights matching `target_state`, or
    `None` if streaming prerequisites (`create_nnx_abstract_model`, Orbax, or
    converter internals) are unavailable so the caller can fall back to
    `model_creation_utils.from_pretrained`.
  """
  create_abstract = getattr(
      model_creation_utils, "create_nnx_abstract_model", None
  )
  build_plan = getattr(converter, "_build_plan", None)
  exec_group = getattr(converter, "_execute_group", None)
  if not (
      callable(create_abstract)
      and callable(build_plan)
      and callable(exec_group)
  ):
    return None
  try:
    from etils import epath  # pylint: disable=import-outside-toplevel
    from maxtext.integration.vllm.weight_converter import _group_plan  # pylint: disable=import-outside-toplevel
    from orbax import checkpoint as ocp  # pylint: disable=import-outside-toplevel
  except Exception:
    return None

  import gc  # pylint: disable=import-outside-toplevel

  t0 = time.monotonic()
  _, abstract_model = create_abstract(
      scanned_cfg,
      devices=jax_mod.devices(),
      model_mode=model_mode,
  )
  scanned_mesh = getattr(abstract_model, "mesh", None)
  abstract_state = nnx_mod.state(abstract_model, nnx_mod.Param)
  del abstract_model

  abstract_src_flat = _flatten_dict(_to_pure_dict(abstract_state))
  abstract_src_flat, _ = _strip_root(abstract_src_flat, "base")
  del abstract_state

  ckptr, metadata = _open_orbax_checkpointer(
      path, scanned_cfg, model_creation_utils, ocp, epath
  )
  meta_item = getattr(metadata, "item_metadata", metadata)
  meta_tree = getattr(meta_item, "tree", None)
  if not isinstance(meta_tree, Mapping):
    return None

  disk_paths: dict[tuple[Any, ...], tuple[Any, ...]] = {}
  stored_metas: dict[tuple[Any, ...], Any] = {}
  for src_key in abstract_src_flat:
    found = _lookup_checkpoint_leaf(meta_tree, src_key)
    if found is None:
      logging.warning(
          "Streaming scanned restore could not locate %s in checkpoint"
          " metadata; falling back to from_pretrained.",
          ".".join(map(str, src_key)),
      )
      return None
    disk_paths[src_key], stored_metas[src_key] = found

  skip_paths = _non_param_paths(target_state, nnx_mod)
  tgt_flat = _flatten_dict(_to_pure_dict(target_state))
  tgt_flat, tgt_root = _strip_root(tgt_flat, "model")
  if tgt_root:
    depth = len(tgt_root)
    skip_paths = frozenset(
        p[depth:] for p in skip_paths if p[:depth] == tgt_root
    )

  plan_src_flat = dict(abstract_src_flat)
  prefused_disk_keys: dict[tuple[Any, ...], tuple[Any, ...]] = {}
  if ckpt_prefuse_moe and mesh_tp > 1:
    for k in list(plan_src_flat):
      if "layers" in k and k[-1] == "wi":
        wi_abs = plan_src_flat.pop(k)
        prefix = k[:-1]
        prefused_disk_keys[prefix] = k
        half = wi_abs.shape[-1] // 2
        half_struct = jax_mod.ShapeDtypeStruct(
            wi_abs.shape[:-1] + (half,),
            wi_abs.dtype,
            sharding=getattr(wi_abs, "sharding", None),
        )
        plan_src_flat[prefix + ("wi_0",)] = half_struct
        plan_src_flat[prefix + ("wi_1",)] = half_struct

  plan = build_plan(plan_src_flat, tgt_flat, skip_paths)
  groups = _group_plan(
      plan, fp8_moe=getattr(converter, "fp8_moe", False), src_flat=plan_src_flat
  )
  num_devices = max(1, len(jax_mod.devices()))
  batches = _schedule_restore_batches(
      groups, plan_src_flat, num_devices=num_devices
  )

  logging.info(
      "Streaming scanned checkpoint %s: %d plan groups in %d Orbax restore"
      " batch(es) across %d device(s).",
      path,
      len(groups),
      len(batches),
      num_devices,
  )
  _log_hbm("start", jax_mod)

  ckpt_path = epath.Path(path)
  result: dict[tuple[Any, ...], Any] = {}
  gib = float(1024**3)
  for batch_idx, (batch_skeys, batch_groups, batch_bytes) in enumerate(
      batches, start=1
  ):
    batch_t0 = time.monotonic()
    # Map logical batch source keys back to actual on-disk source keys.
    restore_src_keys: list[tuple[Any, ...]] = []
    for skey in batch_skeys:
      if skey in abstract_src_flat:
        restore_src_keys.append(skey)
      elif skey[:-1] in prefused_disk_keys:
        restore_src_keys.append(prefused_disk_keys[skey[:-1]])
    restore_src_keys = list(dict.fromkeys(restore_src_keys))

    partial_flat = {
        disk_paths[k]: abstract_src_flat[k] for k in restore_src_keys
    }
    disk_metas = {disk_paths[k]: stored_metas[k] for k in restore_src_keys}
    partial_item = _unflatten_dict(partial_flat)
    restore_args = _make_partial_restore_args(
        partial_item, disk_metas, scanned_mesh, ocp, jax_mod
    )
    restored_tree = _restore_partial(
        ckptr, ckpt_path, partial_item, restore_args, ocp
    )
    restored_disk_flat = _flatten_dict(restored_tree)
    loaded_src: dict[tuple[Any, ...], Any] = {
        k: restored_disk_flat[disk_paths[k]] for k in restore_src_keys
    }
    del restored_tree, restored_disk_flat

    batch_keep_arrays: list[Any] = []
    batch_temp_arrays: list[Any] = []
    for group in batch_groups:
      if getattr(group, "op", None) in ("direct", "identity"):
        for k in group.source_keys:
          if k in loaded_src:
            batch_keep_arrays.append(loaded_src[k])
      parent = group.source_keys[0][:-1] if group.source_keys else ()
      prefused_arr = (
          loaded_src.get(prefused_disk_keys[parent])
          if group.op == "fuse_moe" and parent in prefused_disk_keys
          else None
      )
      outs = _execute_fp8_group_per_block(
          converter,
          group,
          loaded_src,
          tgt_flat,
          jax_mod,
          prefused_arr=prefused_arr,
      )
      if outs is None:
        exec_src = loaded_src
        if prefused_arr is not None:
          half = prefused_arr.shape[-1] // 2
          wi_0 = prefused_arr[..., :half]
          wi_1 = prefused_arr[..., half:]
          batch_temp_arrays.extend((wi_0, wi_1))
          exec_src = {
              **loaded_src,
              group.source_keys[0]: wi_0,
              group.source_keys[1]: wi_1,
          }
        outs = exec_group(group, exec_src, tgt_flat)
        out_arrs = [arr for _, arr in outs]
        if hasattr(jax_mod, "block_until_ready"):
          jax_mod.block_until_ready(out_arrs)
        placed_outs: list[tuple[tuple[Any, ...], Any]] = []
        for tgt_key, arr in outs:
          tgt_sharding = getattr(tgt_flat[tgt_key], "sharding", None)
          placed = _place_on_sharding(arr, tgt_sharding, jax_mod)
          # Zero-copy `device_put` onto an equivalent sharding returns a new
          # `jax.Array` wrapper sharing `arr`'s underlying device buffer.
          if placed is arr or _shardings_are_equivalent(
              getattr(arr, "sharding", None),
              tgt_sharding,
              getattr(arr, "ndim", None),
          ):
            batch_keep_arrays.append(arr)
          placed_outs.append((tgt_key, placed))
        outs = placed_outs

      for tgt_key, out in outs:
        tgt_val = tgt_flat[tgt_key]
        if getattr(out, "shape", None) != getattr(tgt_val, "shape", None):
          raise ValueError(
              "Shape mismatch after conversion for"
              f" {'.'.join(map(str, tgt_key))}: produced {out.shape}, rollout"
              f" expects {tgt_val.shape}."
          )
        result[tgt_root + tgt_key] = out
        batch_keep_arrays.append(out)

    # Free every restored source buffer and temporary split not reused as an
    # output (or aliased by a zero-copy `device_put`) before starting the next
    # Orbax restore batch.
    _delete_pytree_buffers(
        list(loaded_src.values()) + batch_temp_arrays,
        jax_mod,
        keep_tree=batch_keep_arrays,
    )
    del loaded_src, batch_temp_arrays, batch_keep_arrays
    gc.collect()
    logging.info(
        "Streaming batch %d/%d (%d leaf/leaves, %.2f GiB total / %.2f"
        " GiB/dev) converted in %.1fs.",
        batch_idx,
        len(batches),
        len(restore_src_keys),
        batch_bytes / gib,
        batch_bytes / gib / num_devices,
        time.monotonic() - batch_t0,
    )
    _log_hbm(f"after batch {batch_idx}/{len(batches)}", jax_mod)

  logging.info(
      "Completed streaming scanned restore + conversion (%d target leaves)"
      " in %.1fs.",
      len(result),
      time.monotonic() - t0,
  )
  nested = _unflatten_dict(result)
  del result
  return jax_mod.tree_util.tree_map(nnx_mod.Param, nested)


def load_and_convert_scanned_checkpoint(
    path: str | os.PathLike[str],
    sampler: Any,
    *,
    mesh_tp: int = 1,
    ckpt_prefuse_moe: bool = False,
    maxtext_config_overrides: dict[str, Any] | None = None,
    base_config_path: str | os.PathLike[str] | None = None,
    fp8_moe: bool = False,
) -> None:
  """Restores a scanned MaxText checkpoint and converts it into vLLM's unscanned state in-memory."""
  import gc  # pylint: disable=import-outside-toplevel
  from flax import nnx  # pylint: disable=import-outside-toplevel
  import jax  # pylint: disable=import-outside-toplevel
  from maxtext.common.common_types import MODEL_MODE_AUTOREGRESSIVE  # pylint: disable=import-outside-toplevel
  from maxtext.configs import pyconfig  # pylint: disable=import-outside-toplevel
  from maxtext.integration.vllm.weight_converter import MaxTextToMaxTextConverter  # pylint: disable=import-outside-toplevel
  from maxtext.utils import model_creation_utils  # pylint: disable=import-outside-toplevel
  from maxtext.utils.globals import MAXTEXT_CONFIGS_DIR  # pylint: disable=import-outside-toplevel

  logging.info(
      "Restoring scanned MaxText checkpoint from %s and converting to unscanned"
      " vLLM weights in-memory...",
      path,
  )
  vllm_sampler = getattr(sampler, "vllm_sampler", sampler)
  if vllm_sampler is None:
    if hasattr(sampler, "_get_underlying_sampler"):
      vllm_sampler = sampler._get_underlying_sampler()
    elif hasattr(sampler, "initialize"):
      sampler.initialize()
      vllm_sampler = getattr(sampler, "vllm_sampler", sampler)
  if vllm_sampler is None:
    vllm_sampler = sampler
  reinit_needed = False
  if hasattr(vllm_sampler, "delete_cache"):
    vllm_sampler.delete_cache()
    reinit_needed = True
  _delete_pytree_buffers(
      getattr(vllm_sampler, "transformer_state", None), jax, only_param=True
  )
  try:
    if base_config_path is None:
      base_config_path = os.path.join(MAXTEXT_CONFIGS_DIR, "base.yml")
    scanned_overrides = dict(maxtext_config_overrides or {})
    scanned_overrides.update({
        "load_parameters_path": str(path),
        "scan_layers": True,
        "prefuse_moe_weights": ckpt_prefuse_moe,
        "attention": "dot_product",
        "model_call_mode": "",
    })
    scanned_cfg = pyconfig.initialize(
        ["", str(base_config_path)], **scanned_overrides
    )

    converter = MaxTextToMaxTextConverter(
        config=scanned_cfg,
        tp=mesh_tp,
        prefuse_moe_weights=True,
        target_dtype=None,
    )
    if fp8_moe:
      if not hasattr(converter, "fp8_moe"):
        raise RuntimeError("MaxTextToMaxTextConverter has no fp8_moe switch")
      converter.fp8_moe = True

    converted_state = _try_streaming_load_and_convert(
        path,
        scanned_cfg,
        converter,
        vllm_sampler.transformer_state,
        ckpt_prefuse_moe=ckpt_prefuse_moe,
        mesh_tp=mesh_tp,
        model_creation_utils=model_creation_utils,
        model_mode=MODEL_MODE_AUTOREGRESSIVE,
        nnx_mod=nnx,
        jax_mod=jax,
    )

    if converted_state is None:
      scanned_model, scanned_mesh = model_creation_utils.from_pretrained(
          scanned_cfg,
          devices=jax.devices(),
          model_mode=MODEL_MODE_AUTOREGRESSIVE,
      )
      scanned_state = nnx.state(scanned_model, nnx.Param)
      del scanned_model, scanned_mesh
      gc.collect()

      orig_exec_group = getattr(converter, "_execute_group", None)
      prefused_moe_sources = {}
      orig_build_plan = getattr(converter, "_build_plan", None)
      if ckpt_prefuse_moe and mesh_tp > 1 and callable(orig_build_plan):

        def _split_prefused_moe_and_build_plan(
            src_flat, tgt_flat, skip_paths=frozenset()
        ):
          for k in list(src_flat.keys()):
            if "layers" in k and k[-1] == "wi":
              wi = src_flat.pop(k)
              prefix = k[:-1]
              if callable(orig_exec_group):
                prefused_moe_sources[prefix] = wi
                src_flat[prefix + ("wi_0",)] = wi
                src_flat[prefix + ("wi_1",)] = wi
              else:
                half = wi.shape[-1] // 2
                src_flat[prefix + ("wi_0",)] = wi[..., :half]
                src_flat[prefix + ("wi_1",)] = wi[..., half:]
          return orig_build_plan(src_flat, tgt_flat, skip_paths)

        converter._build_plan = _split_prefused_moe_and_build_plan

      if callable(orig_exec_group):

        def _exec_and_free_group(group, src_flat, tgt_flat):
          prefused_wi = None
          if group.op == "fuse_moe" and group.source_keys:
            prefused_wi = prefused_moe_sources.pop(
                group.source_keys[0][:-1], None
            )
            if prefused_wi is not None:
              half = prefused_wi.shape[-1] // 2
              wi_0 = prefused_wi[..., :half]
              wi_1 = prefused_wi[..., half:]
              src_flat[group.source_keys[0]] = wi_0
              src_flat[group.source_keys[1]] = wi_1
          outs = orig_exec_group(group, src_flat, tgt_flat)
          out_arrays = [out for _, out in outs]
          if hasattr(jax, "block_until_ready"):
            jax.block_until_ready(out_arrays)
          if getattr(group, "op", None) not in ("direct", "identity"):
            _delete_pytree_buffers(
                [prefused_wi] + [src_flat.get(k) for k in group.source_keys],
                jax,
                keep_tree=out_arrays,
            )
          return [
              (
                  tgt_key,
                  _place_on_sharding(
                      out, getattr(tgt_flat.get(tgt_key), "sharding", None), jax
                  ),
              )
              for tgt_key, out in outs
          ]

        converter._execute_group = _exec_and_free_group

      converted_state = converter.convert(
          scanned_state,
          target_state=vllm_sampler.transformer_state,
      )
      del scanned_state
      gc.collect()

    # Every converted weight is already on `transformer_state`'s sharding.
    # Updating `nnx.State` in place and dropping `converted_state` before
    # `reinitialize_cache()` avoids double-copying weights during KV-cache
    # reallocation.
    transformer_state = getattr(vllm_sampler, "transformer_state", None)
    reinit_cache = getattr(vllm_sampler, "reinitialize_cache", None)
    if (
        reinit_needed
        and callable(reinit_cache)
        and isinstance(transformer_state, nnx.State)
    ):
      while (
          isinstance(converted_state, dict)
          and "model" in converted_state
          and "model" not in transformer_state
      ):
        converted_state = converted_state["model"]
      nnx.update(transformer_state, converted_state)
      del converted_state
      gc.collect()
      jax.clear_caches()
      if hasattr(jax, "effects_barrier"):
        jax.effects_barrier()
    else:
      while isinstance(converted_state, dict) and "model" in converted_state:
        converted_state = converted_state["model"]
      sampler_cfg = getattr(vllm_sampler, "config", None)
      orig_free_kv = getattr(
          sampler_cfg, "free_kv_cache_during_weight_sync", None
      )
      if sampler_cfg is not None and orig_free_kv is not None:
        sampler_cfg.free_kv_cache_during_weight_sync = False
      reshard_mod = None
      orig_reshard_pytree = None
      try:
        reshard_mod = _import_tunix_reshard()
        orig_reshard_pytree = getattr(reshard_mod, "reshard_pytree", None)
      except Exception:  # pylint: disable=broad-exception-caught
        reshard_mod = None
      if (
          reshard_mod is not None
          and orig_reshard_pytree is not None
          and hasattr(jax, "tree_util")
          and hasattr(jax, "device_put")
      ):

        def _inplace_or_chunked_reshard(source, target, **kwargs):
          del kwargs

          def _put_or_keep(x, dst):
            sharding = getattr(dst, "sharding", dst)
            return _place_on_sharding(x, sharding, jax)

          return jax.tree_util.tree_map(_put_or_keep, source, target)

        reshard_mod.reshard_pytree = _inplace_or_chunked_reshard
      try:
        vllm_sampler.update_params(converted_state)
      finally:
        if reshard_mod is not None and orig_reshard_pytree is not None:
          reshard_mod.reshard_pytree = orig_reshard_pytree
        if sampler_cfg is not None and orig_free_kv is not None:
          sampler_cfg.free_kv_cache_during_weight_sync = orig_free_kv
      del converted_state
      gc.collect()
      jax.clear_caches()
      if hasattr(jax, "effects_barrier"):
        jax.effects_barrier()
  finally:
    if reinit_needed and hasattr(vllm_sampler, "reinitialize_cache"):
      vllm_sampler.reinitialize_cache()
  final_state = getattr(vllm_sampler, "transformer_state", None)
  flat_state_fn = getattr(final_state, "flat_state", None)
  if callable(flat_state_fn):
    named_leaves = [
        (".".join(map(str, path)), var) for path, var in flat_state_fn()
    ]
  else:
    named_leaves = [
        (i, leaf) for i, leaf in enumerate(_iter_leaves(final_state, jax))
    ]
  deleted = [
      (label, getattr(_unwrap_var(leaf), "shape", None))
      for label, leaf in named_leaves
      if getattr(_unwrap_var(leaf), "is_deleted", lambda: False)()
  ]
  if deleted:
    raise RuntimeError(
        f"{len(deleted)} sampler weight(s) were freed during conversion:"
        f" {deleted[:10]}"
    )
  _log_hbm("complete", jax)
  logging.info("Completed in-memory scanned-to-unscanned weight conversion.")
