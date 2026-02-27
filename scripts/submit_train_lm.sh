#!/usr/bin/env bash
set -euo pipefail

# 集群环境参数（与现有 submit_train_bpe.sh 保持一致）
WORKSPACE=a58d023b-de76-475f-89c2-7e50f7aa3c7a
PARTITION=cc4cdf6c-944a-4c46-a9de-3d508a06c4dd
CONTAINTER=registry.ms-sc-01.maoshanwangtech.com/lepton-trainingjob/ubuntu22.04-pytorch2.3.0-py3.10-gpu-cuda12.4.1-deepspeed0.14.2-cudnn9.1.0.70-allreduce-llamafactory0.8.1:v0.1.6-20240705-bf16
MOUNT=1f29056c-c3f2-11ee-967e-2aea81fd34ba:/mnt/afs2,047443d2-c3f2-11ee-a5f9-9e29792dec2f:/mnt/afs1,ce3b1174-f6eb-11ee-a372-82d352e10aed:/mnt/afs
gpus=1
nodes=1
SPEC=N6lS.Iu.I80.${gpus}

# 训练脚本参数
REPO_DIR=/mnt/afs/lixiaowan/cs336/assignment1-basics
TRAIN_SCRIPT=${REPO_DIR}/scripts/train_lm.sh
CONFIG_PATH=${REPO_DIR}/configs/train_tinystories_example.json
# 传给 train_lm.py 的完整参数（可直接覆盖）
# 例如：
# TRAIN_ARGS='--config /path/to/config.json --set device="cuda" --set max_iters=2000'
TRAIN_ARGS="${TRAIN_ARGS:---config $CONFIG_PATH}"
JOB_NAME=debug_verl

if [[ ! -f "$TRAIN_SCRIPT" ]]; then
  echo "Error: train script not found: $TRAIN_SCRIPT" >&2
  exit 1
fi

REMOTE_CMD="bash \"$TRAIN_SCRIPT\" $TRAIN_ARGS"

echo "Submitting job..."
echo "  JOB_NAME=$JOB_NAME"
echo "  TRAIN_ARGS=$TRAIN_ARGS"

sco acp jobs create \
  --workspace-name $WORKSPACE \
  --aec2-name $PARTITION \
  --container-image-url $CONTAINTER \
  --storage-mount $MOUNT \
  --training-framework pytorch \
  --env TZ:Asia/Shanghai \
  --worker-spec $SPEC \
  --worker-nodes $nodes \
  --job-name "$JOB_NAME" \
  --command="$REMOTE_CMD"
