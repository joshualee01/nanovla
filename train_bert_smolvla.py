"""
SmolVLA-BERT 학습 스크립트
- 데이터셋: pick_place_demo (로컬, 300 에피소드)
- 모델:     SmolVLA + BERT text encoder, expert_layers=8, width=0.5x
- 전략:     train_expert_only=True (VLM/BERT 동결, Expert+투영층만 학습)
"""

import sys
import time
from pathlib import Path

sys.path.insert(0, "/home/gwang/lerobot/src")

import torch
from torch.utils.data import DataLoader

from lerobot.configs import FeatureType, PolicyFeature
from lerobot.datasets.lerobot_dataset import LeRobotDataset
from lerobot.policies.smolvla.configuration_smolvla import SmolVLAConfig
from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy
from lerobot.utils.constants import ACTION, OBS_LANGUAGE_ATTENTION_MASK, OBS_LANGUAGE_TOKENS

# ── 하이퍼파라미터 ─────────────────────────────────────────────
DATASET_ROOT = Path("/home/gwang/project/robot_arm/data/pick_place_demo")
CKPT_DIR     = Path("/home/gwang/project/robot_arm/smolvla_bert")
BATCH_SIZE   = 16
STEPS        = 50_000
LR           = 1e-4
WEIGHT_DECAY = 1e-4
GRAD_CLIP    = 1.0
SAVE_EVERY   = 5_000
LOG_EVERY    = 100
DEVICE       = "cuda"
SEED         = 42
NUM_WORKERS  = 2
FPS          = 10
CHUNK_SIZE   = 50

torch.manual_seed(SEED)

# ── 데이터셋 ──────────────────────────────────────────────────
delta_timestamps = {
    "observation.state":       [0],
    "observation.images.front": [0],
    "action":                  [t / FPS for t in range(CHUNK_SIZE)],
}
dataset = LeRobotDataset(
    repo_id="pick_place_demo",
    root=str(DATASET_ROOT),
    delta_timestamps=delta_timestamps,
)
loader = DataLoader(
    dataset,
    batch_size=BATCH_SIZE,
    shuffle=True,
    num_workers=NUM_WORKERS,
    pin_memory=True,
    drop_last=True,
)

# ── 모델 ──────────────────────────────────────────────────────
config = SmolVLAConfig(
    use_bert=True,
    num_expert_layers=8,
    expert_width_multiplier=0.5,
    train_expert_only=True,
    input_features={
        "observation.images.front": PolicyFeature(type=FeatureType.VISUAL, shape=(3, 240, 320)),
        "observation.state":        PolicyFeature(type=FeatureType.STATE,  shape=(7,)),
    },
    output_features={
        ACTION: PolicyFeature(type=FeatureType.ACTION, shape=(7,)),
    },
)
policy = SmolVLAPolicy(config).to(DEVICE)
policy.train()

trainable = [p for p in policy.parameters() if p.requires_grad]
n_trainable = sum(p.numel() for p in trainable) / 1e6
n_total     = sum(p.numel() for p in policy.parameters()) / 1e6
print(f"파라미터: 총 {n_total:.1f}M | 학습 {n_trainable:.1f}M")

# ── Tokenizer ─────────────────────────────────────────────────
tokenizer = policy.model.vlm_with_expert.processor.tokenizer

def tokenize_tasks(tasks: list[str]):
    tok = tokenizer(
        tasks,
        return_tensors="pt",
        padding="max_length",
        max_length=config.tokenizer_max_length,
        truncation=True,
    )
    return tok["input_ids"].to(DEVICE), tok["attention_mask"].to(DEVICE)

# ── 옵티마이저 ────────────────────────────────────────────────
optimizer = torch.optim.AdamW(trainable, lr=LR, weight_decay=WEIGHT_DECAY)

# ── 출력 디렉토리 ─────────────────────────────────────────────
CKPT_DIR.mkdir(parents=True, exist_ok=True)

# ── 학습 루프 ─────────────────────────────────────────────────
print("=" * 60)
print(f"  데이터셋 : {DATASET_ROOT.name}  ({len(dataset)} frames)")
print(f"  배치 크기: {BATCH_SIZE}  |  steps: {STEPS}")
print(f"  LR       : {LR}  |  저장: 매 {SAVE_EVERY} step")
print(f"  체크포인트: {CKPT_DIR}")
print("=" * 60)

step        = 0
loader_iter = iter(loader)
t_log       = time.time()
loss_accum  = 0.0

while step < STEPS:
    try:
        batch = next(loader_iter)
    except StopIteration:
        loader_iter = iter(loader)
        batch = next(loader_iter)

    # GPU 이동
    for k, v in batch.items():
        if isinstance(v, torch.Tensor):
            batch[k] = v.to(DEVICE, non_blocking=True)

    # 언어 토큰 추가
    lang_ids, lang_masks = tokenize_tasks(batch["task"])
    batch[OBS_LANGUAGE_TOKENS]         = lang_ids
    batch[OBS_LANGUAGE_ATTENTION_MASK] = lang_masks

    # Forward + backward
    with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
        loss, info = policy.forward(batch)

    optimizer.zero_grad()
    loss.backward()
    torch.nn.utils.clip_grad_norm_(trainable, GRAD_CLIP)
    optimizer.step()

    loss_accum += info["loss"]
    step += 1

    # ── 로그 ──────────────────────────────────────────────────
    if step % LOG_EVERY == 0:
        avg_loss = loss_accum / LOG_EVERY
        elapsed  = time.time() - t_log
        vram_gb  = torch.cuda.max_memory_allocated() / 1e9
        print(
            f"step {step:6d}/{STEPS} | loss={avg_loss:.4f} "
            f"| {elapsed:.1f}s/{LOG_EVERY}steps | VRAM={vram_gb:.1f}GB"
        )
        loss_accum = 0.0
        t_log      = time.time()
        torch.cuda.reset_peak_memory_stats()

    # ── 체크포인트 ────────────────────────────────────────────
    if step % SAVE_EVERY == 0:
        ckpt = CKPT_DIR / f"step_{step:06d}.pt"
        torch.save(
            {
                "step":            step,
                "model_state":     policy.state_dict(),
                "optimizer_state": optimizer.state_dict(),
                "config":          config,
                "loss":            avg_loss if step % LOG_EVERY == 0 else None,
            },
            ckpt,
        )
        print(f"  → 체크포인트 저장: {ckpt}")

print("학습 완료!")
