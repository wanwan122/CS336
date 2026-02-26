#!/usr/bin/env bash
set -euo pipefail

# 定义环境参数（保持和示例 submit.sh 一致的结构）
WORKSPACE=a58d023b-de76-475f-89c2-7e50f7aa3c7a
PARTITION=cc4cdf6c-944a-4c46-a9de-3d508a06c4dd
CONTAINTER=registry.ms-sc-01.maoshanwangtech.com/lepton-trainingjob/ubuntu22.04-pytorch2.3.0-py3.10-gpu-cuda12.4.1-deepspeed0.14.2-cudnn9.1.0.70-allreduce-llamafactory0.8.1:v0.1.6-20240705-bf16
MOUNT=1f29056c-c3f2-11ee-967e-2aea81fd34ba:/mnt/afs2,047443d2-c3f2-11ee-a5f9-9e29792dec2f:/mnt/afs1,ce3b1174-f6eb-11ee-a372-82d352e10aed:/mnt/afs
gpus=1
nodes=1
SPEC=N6lS.Iu.I80.${gpus}

# train_bpe.sh 参数
REPO_DIR=/mnt/afs/lixiaowan/cs336/assignment1-basics
COMMAND_SCRIPT=${REPO_DIR}/scripts/cluster_command_train_bpe.sh
INPUT_PATH=${REPO_DIR}/data/owt_train.txt
VOCAB_SIZE=50000
OUT_DIR=${REPO_DIR}/outputs
SPECIAL_TOKENS="<|endoftext|>"
JOB_NAME=debug_verl

if [[ ! -f "$COMMAND_SCRIPT" ]]; then
  echo "Error: command script not found: $COMMAND_SCRIPT" >&2
  exit 1
fi

# 默认优先用解压后的 txt；若不存在则回退到 .gz
if [[ ! -f "$INPUT_PATH" && -f "${INPUT_PATH}.gz" ]]; then
  INPUT_PATH="${INPUT_PATH}.gz"
fi

printf -v REMOTE_CMD \
  'REPO_DIR=%q INPUT_PATH=%q VOCAB_SIZE=%q OUT_DIR=%q SPECIAL_TOKENS=%q bash %q' \
  "$REPO_DIR" "$INPUT_PATH" "$VOCAB_SIZE" "$OUT_DIR" "$SPECIAL_TOKENS" "$COMMAND_SCRIPT"

# 提交作业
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
