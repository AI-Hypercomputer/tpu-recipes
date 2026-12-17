#!/bin/bash

# --- Environment Setup ---
# This script requires the Cluster Toolkit (gcluster) CLI (v1.104.0).
# If you haven't installed gcluster, please refer to the README.md.

export PATH="${HOME}/cluster-toolkit:${PATH}"
CTK_VERSION="1.104.0"
GCLUSTER_BIN="${GCLUSTER_BIN:-gcluster}"
if ! command -v "${GCLUSTER_BIN}" &> /dev/null && [[ ! -x "${GCLUSTER_BIN}" ]]; then
    echo "gcluster not found. Please install Cluster Toolkit v${CTK_VERSION} by running:"
    echo "  mkdir -p \${HOME}/cluster-toolkit"
    echo "  curl -Lo /tmp/gcluster_bundle.tgz https://github.com/GoogleCloudPlatform/cluster-toolkit/releases/download/v${CTK_VERSION}/gcluster_bundle_linux_amd64.tgz"
    echo "  tar -xzf /tmp/gcluster_bundle.tgz -C \${HOME}/cluster-toolkit gcluster"
    echo "  rm -f /tmp/gcluster_bundle.tgz"
    echo "  chmod +x \${HOME}/cluster-toolkit/gcluster"
    echo '  export PATH="${HOME}/cluster-toolkit:${PATH}"'
    exit 1
fi
# --- End Environment Setup ---

set -e
set -o pipefail

# --- Configuration ---
# Before running this script, please modify the environment variables below
# to match your specific GCP project and cluster setup.
# ---

# --- Environment Variables ---
export PROJECT_ID=""
export CLUSTER_NAME=""
export ZONE=""
export BASE_OUTPUT_DIR=""
export WORKLOAD_IMAGE=""
export WORKLOAD_NAME="${WORKLOAD_NAME:-$(printf "%.11s" "${USER//_/-}")-dsv3-671b-$(date +%H%M)}"
export ARTIFACT_DIR="${ARTIFACT_DIR:-${BASE_OUTPUT_DIR}/${WORKLOAD_NAME}}"


# XLA Flags
XLA_FLAGS=" \
  --xla_tpu_scoped_vmem_limit_kib=65536 \
  --xla_tpu_bf16_emission_mode=NATIVE_EMISSION \
  --xla_tpu_enable_sparse_core_reduce_scatter_v2=true \
  --xla_tpu_enable_sparse_core_collective_offload_all_gather=true \
  --xla_tpu_enable_sparse_core_collective_offload_2d_all_gather=true \
  --xla_tpu_enable_all_gather_offload_tracing=true \
  --xla_tpu_use_tc_device_shape_on_sc=True \
  --xla_sc_disable_megacore_partitioning=True \
  --xla_tpu_enable_async_collective_fusion_fuse_all_gather=false \
  --xla_enable_async_all_gather=true \
  --xla_tpu_prefer_async_allgather_to_allreduce=true \
  --xla_tpu_enable_sparse_core_collective_offload_all_reduce=true \
  --xla_tpu_enable_sparse_core_collective_offload_reduce_scatter=true \
  --xla_tpu_enable_sparse_core_collective_offload_3d_all_gather=true \
  --xla_tpu_use_single_sparse_core_for_all_gather_offload=true \
  --xla_tpu_enable_concurrent_sparse_core_offloading=true \
  --xla_tpu_aggressive_opt_barrier_removal=true \
  --xla_tpu_enable_offloading_gather_to_sparsecore=false \
  --xla_tpu_accumulate_into_mrb=true \
  --xla_tpu_mosaic_fusion=false \
  --xla_tpu_pcie_bandwidth_multiplier=0.03 \
  --xla_tpu_enable_sparse_core_collective_offload_nd_reduce_scatter=true \
  --xla_tpu_enable_layer_scheduler_for_dependent_collectives=true \
  --xla_tpu_enable_sparse_core_collective_aggregator=true \
  --xla_tpu_enable_latency_hiding_layer_scheduler=true \
  --xla_tpu_enable_offloading_copy_to_sparsecore=false \
  --xla_tpu_enable_multi_compute_overlap_in_layer_scheduler=false \
  --xla_tpu_enable_sparse_core_offload_queuing_in_lhs=true \
  --xla_tpu_sparse_core_all_reduce_offload_min_size_in_bytes=204800 \
  --xla_max_concurrent_async_all_gathers=2 \
  --xla_tpu_scheduler_percent_shared_memory_limit=140 \
  --xla_tpu_data_parallel_opt_different_sized_ops=true \
  --xla_tpu_enable_collective_pipeliner=true \
  --xla_tpu_enable_ici_rs_pipelining=false \
  --xla_tpu_enable_tree_use_collective_pipeliner=true \
  --xla_latency_hiding_scheduler_rerun=0 \
  --xla_tpu_host_transfer_overlap_limit=1 \
  --xla_tpu_ici_rs_pipelining_threshold_kib=1048576 \
  --xla_tpu_impure_use_lmr_on_gxc=true \
  --xla_tpu_dot_dot_fusion_duplicated=true \
  --xla_tpu_rwb_fusion=false \
  --xla_tpu_order_dot_after_layout=true \
  --xla_tpu_prefetch_interval_picker_size_override=0 \
  --xla_tpu_async_copy_bandwidth_scaling_factor=0.5 \
  --xla_tpu_sparse_core_all_gather_latency_multiplier=1 \
  --xla_tpu_sparse_core_reduce_scatter_latency_multiplier=3 \
  --xla_tpu_rerun_latency_hiding_scheduler_post_sc_assignment=true \
  --xla_tpu_enable_3d_reduce_scatter_decomposer=false "

# MaxText Workload Overrides
MAXTEXT_ARGS="\
model_name=deepseek3-671b \
per_device_batch_size=8.0 \
max_target_length=4096 \
dcn_pipeline_parallelism=1 \
dcn_data_parallelism=-1 \
ici_pipeline_parallelism=1 \
ici_fsdp_transpose_parallelism=1 \
ici_fsdp_parallelism=64 \
ici_expert_parallelism=8 \
allow_split_physical_axes=False \
custom_mesh_and_rule=ep-as-dp \
use_iota_embed=True \
remat_policy=custom \
decoder_layer_input=device \
context=offload \
mla_q=device \
mla_kv=device \
moe_routing_maps=device \
opt_type=adamw \
mu_dtype=bfloat16 \
grad_dtype=bfloat16 \
defer_small_all_reduces=True \
megablox=True \
sparse_matmul=True \
use_custom_sort_vjp=True \
shard_exp_on_fsdp=False \
moe_fsdp_use_two_stage_all_gather=False \
shard_embed_moe_on_fsdp=True \
use_ring_of_experts=True \
use_ragged_sort=True \
ragged_buffer_factor=1.25 \
num_moe_token_chunks=2 \
moe_quantize_token_all_gather=True \
moe_pin_sparse_core_all_gathers=True \
moe_accumulate_chunk_wgrad=True \
moe_accumulate_wi_dlhs=True \
moe_topk_before_ep_all_gather=True \
routed_bias=True \
n_routing_groups=8 \
topk_routing_group=4 \
use_random_routing=False \
moe_tc_ragged_sort=True \
moe_tc_ragged_weights_on_activation=True \
moe_tc_ragged_flatten_block_size=256 \
profiler=xplane \
skip_first_n_steps_for_profiler=5 \
profiler_steps=2 \
sa_use_fused_bwd_kernel=True \
sa_fuse_reciprocal=False \
use_splash_scheduler=True \
sa_use_base2_exp=True \
dq_reduction_steps=3 \
sa_block_q=1024 \
sa_block_kv=1024 \
sa_block_kv_compute=512 \
sa_block_q_dkv=1024 \
sa_block_kv_dkv=1024 \
sa_block_kv_dkv_compute=1024 \
sa_block_kv_dq=2048 \
sa_block_q_dq=2048 \
attention=flash \
use_tokamax_splash=True \
use_max_logit_estimate=22 \
attn_logits_soft_cap=15 \
cost_estimate_flops_fwd=5000000000000 \
cost_estimate_flops_bwd=5000000000000 \
float32_weight_sum=False \
use_tokamax_gmm=True \
use_gmm_v2=True \
moe_gmm_v2_dlhs_transpose_rhs=True \
wi_tile_fwd_batch_seq=256 \
wi_tile_fwd_embed_dim=7168 \
wi_tile_fwd_mlp_dim=2048 \
wi_tile_dlhs_batch_seq=256 \
wi_tile_dlhs_embed_dim=7168 \
wi_tile_dlhs_mlp_dim=2048 \
wi_tile_drhs_batch_seq=512 \
wi_tile_drhs_embed_dim=1792 \
wi_tile_drhs_mlp_dim=2048 \
wo_tile_fwd_batch_seq=256 \
wo_tile_fwd_embed_dim=7168 \
wo_tile_fwd_mlp_dim=2048 \
wo_tile_dlhs_batch_seq=256 \
wo_tile_dlhs_embed_dim=7168 \
wo_tile_dlhs_mlp_dim=2048 \
wo_tile_drhs_batch_seq=512 \
wo_tile_drhs_embed_dim=3584 \
wo_tile_drhs_mlp_dim=1024 \
tokenizer_path=assets/tokenizer.mistral-v3 \
dataset_type=synthetic \
use_qwix_quantization=True \
quantization=fp8_full \
weight_quantization_calibration_method='fixed,-224,224' \
act_quantization_calibration_method='fixed,-224,224' \
enable_checkpointing=False \
steps=30 \
base_output_directory=${BASE_OUTPUT_DIR} \
run_name=${WORKLOAD_NAME}"


echo "=== Creating Cluster Toolkit Workload: $WORKLOAD_NAME ==="
"${GCLUSTER_BIN}" job submit \
  --skip-prereqs \
  --queue multislice-queue \
  --cluster "$CLUSTER_NAME" \
  --project "$PROJECT_ID" \
  --location "$ZONE" \
  --priority medium \
  --restarts 0 \
  --compute-type tpu7x \
  --topology 4x8x8 \
  --num-slices 1 \
  --image "${WORKLOAD_IMAGE}" \
  --verbose \
  --gke-namespace default \
  --gke-disable-parallel-containers \
  --name "${WORKLOAD_NAME}" \
  --command "set -e && set -o pipefail && export ENABLE_PATHWAYS_PERSISTENCE='1' && \
export LIBTPU_INIT_ARGS='${XLA_FLAGS}' && \
export ARTIFACT_DIR='${ARTIFACT_DIR}' && \
export JAX_PLATFORMS='tpu,cpu' && export ENABLE_PJRT_COMPATIBILITY='true' && \
set +e; \
python3 -u -m maxtext.trainers.pre_train.train maxtext/configs/base.yml ${MAXTEXT_ARGS} | tee train.log; \
TRAIN_EXIT_CODE=\${PIPESTATUS[0]}; \
if [ -s train.log ]; then \
  timeout 30s gcloud storage cp --no-user-output-enabled train.log \${ARTIFACT_DIR}/logs/train-\${TPU_WORKER_ID:-\${JOBSET_WORKER_INDEX:-\${HOSTNAME:-0}}}.log || true; \
fi; \
exit \${TRAIN_EXIT_CODE}"
