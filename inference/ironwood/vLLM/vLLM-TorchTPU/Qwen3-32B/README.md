# Serve Qwen3-32B with vLLM (TorchTPU) on Ironwood TPU

In this guide, we show how to serve
[Qwen3-32B-FP8](https://huggingface.co/Qwen/Qwen3-32B-FP8) (FP8 weights + FP8 KV
cache) with vLLM using the **TorchTPU** backend (`vllm/vllm-torchtpu`) on
Ironwood (TPU7x) using GKE.

We deploy it on a single **tpu7x-standard-1t** node (`1x1x1` topology, 1 TPU7x
chip, 2 TensorCores) using **Tensor Parallelism (TP) size of 2**.

> [!NOTE]
> This recipe is the TorchTPU port of the
> [vLLM JAX (tpu-inference) Qwen3-32B recipe](../../Qwen3-32B/README.md). That
> recipe quantizes the BF16 `Qwen/Qwen3-32B` checkpoint to FP8 at load time
> with Qwix, which is JAX-only. This one serves Qwen's pre-quantized
> `Qwen/Qwen3-32B-FP8` checkpoint (block-wise FP8) with `--quantization=fp8`.
> Clients must use `Qwen/Qwen3-32B-FP8` as the model name.

## Prerequisites

1. A GKE cluster with TPU7x support (GKE version `1.34.0-gke.2201000` or later).
2. GCloud CLI and Kubectl installed and configured.
3. A Hugging Face account and access token.

---

## Step 1: Define Parameters

Export the necessary environment variables for your Google Cloud project and GKE cluster:

```shell
export PROJECT_ID=<YOUR_PROJECT_ID>
export CLUSTER_NAME=<YOUR_CLUSTER_NAME>
export REGION=<YOUR_REGION>
export ZONE=<YOUR_ZONE> # e.g., us-central1-a
export NODEPOOL_NAME=<YOUR_NODEPOOL_NAME>
```

---

## Step 2: Create the TPU Node Pool

If a node pool does not already exist, create a node pool with a single TPU7x
node (`tpu7x-standard-1t`) in 1x1x1 configuration.

```shell
gcloud container node-pools create ${NODEPOOL_NAME} \
  --project=${PROJECT_ID} \
  --location=${REGION} \
  --node-locations=${ZONE} \
  --num-nodes=1 \
  --machine-type=tpu7x-standard-1t \
  --cluster=${CLUSTER_NAME}
```

To use a reservation, add
`--reservation=<YOUR_RESERVATION_NAME> --reservation-affinity=specific`.

---

## Step 3: Setup Kubernetes Configurations

1. Configure `kubectl` to communicate with your cluster:

```shell
gcloud container clusters get-credentials ${CLUSTER_NAME} --location=${REGION} --project=${PROJECT_ID}
```

2. Create a Kubernetes secret for your
   [Hugging Face token](https://huggingface.co/docs/hub/security-tokens):

```shell
export HF_TOKEN=YOUR_HUGGING_FACE_API_TOKEN
kubectl create secret generic hf-secret \
    --from-literal=hf_api_token=${HF_TOKEN}
```

---

## Step 4: Apply the vLLM Server Manifest

Apply the vLLM server manifest using the provided
[qwen3_32b-server.yaml](./qwen3_32b-server.yaml) file in this directory:

```shell
cd inference/ironwood/vLLM/vLLM-TorchTPU/Qwen3-32B
kubectl apply -f qwen3_32b-server.yaml
```

> [!NOTE]
> `qwen3_32b-server.yaml` uses `--max-model-len=9216`, which covers all three
> benchmark workloads below (1k/1k, 1k/8k and 8k/1k).

The first start downloads the weights and compiles the model, which can take a
while. Compile caches are written to the persistent volume, so later restarts
are faster. Monitor the progress of the server deployment:

```shell
kubectl get pods -w
```

You can check the server logs using:

```shell
kubectl logs deployment/vllm-tpu -f
```

Once the server has successfully loaded the model, you should see logs like:

```
(APIServer pid=1) INFO:     Started server process [1]
(APIServer pid=1) INFO:     Waiting for application startup.
(APIServer pid=1) INFO:     Application startup complete.
```

---

## Step 5: Interact with the Model (Optional)

You can test the server using a port forward and curl:

1. Port forward the vLLM service to port `8000` on your local machine:

```shell
kubectl port-forward service/vllm-service 8000:8000
```

2. Run a curl request:

```shell
curl http://localhost:8000/v1/completions -H "Content-Type: application/json" -d '{
    "model": "Qwen/Qwen3-32B-FP8",
    "prompt": "San Francisco is a",
    "max_tokens": 7,
    "temperature": 0
}'
```

---

## Step 6: Run Serving Benchmarks

We use the [InferenceX](https://github.com/SemiAnalysisAI/InferenceX) client
from SemiAnalysisAI to benchmark the running vLLM server. We test three
workloads: **1K Input / 1K Output**, **1K Input / 8K Output** and **8K Input /
1K Output**. Run them one at a time.

### Workload A: 1K Input / 1K Output (1k/1k)

Save the following manifest as `vllm-benchmark-1k1k.yaml`:

```yaml
apiVersion: v1
kind: Pod
metadata:
  name: vllm-bench-1k1k
spec:
  restartPolicy: Never
  terminationGracePeriodSeconds: 60
  containers:
  - name: vllm-bench
    image: vllm/vllm-torchtpu:v0.29.0
    command: ["/bin/bash", "-c"]
    args:
    - |
      apt-get update && apt-get install -y git && \
      git clone https://github.com/SemiAnalysisAI/InferenceX.git /ubench/inferencex && \
      cd /ubench/inferencex && \
      git checkout 89ce6098ef2bc4576a735c43f39c7d972b091cfc && \
      python3 /ubench/inferencex/utils/bench_serving/benchmark_serving.py \
        --backend=vllm \
        --request-rate=inf \
        --percentile-metrics='ttft,tpot,itl,e2el' \
        --host=vllm-service \
        --port=8000 \
        --model=Qwen/Qwen3-32B-FP8 \
        --tokenizer=Qwen/Qwen3-32B-FP8 \
        --dataset-name=random \
        --random-input-len=1024 \
        --random-output-len=1024 \
        --random-range-ratio=0.8 \
        --num-prompts=320 \
        --max-concurrency=320 \
        --ignore-eos
    env:
    - name: HUGGING_FACE_HUB_TOKEN
      valueFrom:
        secretKeyRef:
          key: hf_api_token
          name: hf-secret
```

Apply it and follow the benchmark logs:

```shell
kubectl apply -f vllm-benchmark-1k1k.yaml
kubectl logs -f vllm-bench-1k1k
```

---

### Workload B: 1K Input / 8K Output (1k/8k)

Save the following manifest as `vllm-benchmark-1k8k.yaml`:

```yaml
apiVersion: v1
kind: Pod
metadata:
  name: vllm-bench-1k8k
spec:
  restartPolicy: Never
  terminationGracePeriodSeconds: 60
  containers:
  - name: vllm-bench
    image: vllm/vllm-torchtpu:v0.29.0
    command: ["/bin/bash", "-c"]
    args:
    - |
      apt-get update && apt-get install -y git && \
      git clone https://github.com/SemiAnalysisAI/InferenceX.git /ubench/inferencex && \
      cd /ubench/inferencex && \
      git checkout 89ce6098ef2bc4576a735c43f39c7d972b091cfc && \
      python3 /ubench/inferencex/utils/bench_serving/benchmark_serving.py \
        --backend=vllm \
        --request-rate=inf \
        --percentile-metrics='ttft,tpot,itl,e2el' \
        --host=vllm-service \
        --port=8000 \
        --model=Qwen/Qwen3-32B-FP8 \
        --tokenizer=Qwen/Qwen3-32B-FP8 \
        --dataset-name=random \
        --random-input-len=1024 \
        --random-output-len=8192 \
        --random-range-ratio=0.8 \
        --num-prompts=320 \
        --max-concurrency=320 \
        --ignore-eos
    env:
    - name: HUGGING_FACE_HUB_TOKEN
      valueFrom:
        secretKeyRef:
          key: hf_api_token
          name: hf-secret
```

Apply it and follow the benchmark logs:

```shell
kubectl apply -f vllm-benchmark-1k8k.yaml
kubectl logs -f vllm-bench-1k8k
```

---

### Workload C: 8K Input / 1K Output (8k/1k)

Save the following manifest as `vllm-benchmark-8k1k.yaml`:

```yaml
apiVersion: v1
kind: Pod
metadata:
  name: vllm-bench-8k1k
spec:
  restartPolicy: Never
  terminationGracePeriodSeconds: 60
  containers:
  - name: vllm-bench
    image: vllm/vllm-torchtpu:v0.29.0
    command: ["/bin/bash", "-c"]
    args:
    - |
      apt-get update && apt-get install -y git && \
      git clone https://github.com/SemiAnalysisAI/InferenceX.git /ubench/inferencex && \
      cd /ubench/inferencex && \
      git checkout 89ce6098ef2bc4576a735c43f39c7d972b091cfc && \
      python3 /ubench/inferencex/utils/bench_serving/benchmark_serving.py \
        --backend=vllm \
        --request-rate=inf \
        --percentile-metrics='ttft,tpot,itl,e2el' \
        --host=vllm-service \
        --port=8000 \
        --model=Qwen/Qwen3-32B-FP8 \
        --tokenizer=Qwen/Qwen3-32B-FP8 \
        --dataset-name=random \
        --random-input-len=8192 \
        --random-output-len=1024 \
        --random-range-ratio=0.8 \
        --num-prompts=320 \
        --max-concurrency=320 \
        --ignore-eos
    env:
    - name: HUGGING_FACE_HUB_TOKEN
      valueFrom:
        secretKeyRef:
          key: hf_api_token
          name: hf-secret
```

Apply it and follow the benchmark logs:

```shell
kubectl apply -f vllm-benchmark-8k1k.yaml
kubectl logs -f vllm-bench-8k1k
```

---

### Example Benchmark Output

The benchmark client will print a table resembling the following:

```
============ Serving Benchmark Result ============
Successful requests:                     320
Failed requests:                         0
Benchmark duration (s):                  xx
Total input tokens:                      xxx
Total generated tokens:                  xxx
Request throughput (req/s):              xx
Output token throughput (tok/s):         xxx
Peak output token throughput (tok/s):    xxx
Peak concurrent requests:                320.00
Total Token throughput (tok/s):          xxx
---------------Time to First Token----------------
Mean TTFT (ms):                          xxx
Median TTFT (ms):                        xxx
P99 TTFT (ms):                           xxx
-----Time per Output Token (excl. 1st token)------
Mean TPOT (ms):                          xxx
Median TPOT (ms):                        xxx
P99 TPOT (ms):                           xxx
---------------Inter-token Latency----------------
Mean ITL (ms):                           xxx
Median ITL (ms):                         xxx
P99 ITL (ms):                            xxx
----------------End-to-end Latency----------------
Mean E2EL (ms):                          xxx
Median E2EL (ms):                        xxx
P99 E2EL (ms):                           xxx
==================================================
```

---

## Step 7: Cleanup

When you are finished with the benchmark and no longer need the server, you can
tear down the resources:

1. Delete the benchmark pods and the vLLM server:

```shell
kubectl delete -f vllm-benchmark-1k1k.yaml --ignore-not-found
kubectl delete -f vllm-benchmark-1k8k.yaml --ignore-not-found
kubectl delete -f vllm-benchmark-8k1k.yaml --ignore-not-found
kubectl delete -f qwen3_32b-server.yaml
```

2. (Optional) Delete the GKE TPU node pool:

```shell
gcloud container node-pools delete ${NODEPOOL_NAME} \
    --cluster=${CLUSTER_NAME} \
    --location=${REGION} \
    --project=${PROJECT_ID}
```
