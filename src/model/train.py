import os
import sys
import time
import datetime

import psutil
import gc

# def monitor_memory():
#     if torch.cuda.is_available():
#         print(f"GPU Memory: {torch.cuda.memory_allocated()/1024**3:.2f}GB / {torch.cuda.memory_reserved()/1024**3:.2f}GB")
#     print(f"CPU Memory: {psutil.virtual_memory().percent}%")
    
#     # 强制垃圾回收
#     gc.collect()
#     if torch.cuda.is_available():
#         torch.cuda.empty_cache()



# ================= 【核弹级兼容补丁】 =================
# 1. 强制使用 Gloo 后端 (放弃 NCCL，解决 SegFault 的终极手段)
os.environ["PL_TORCH_DISTRIBUTED_BACKEND"] = "gloo"

# 2. 网络设置 (保持之前的修复)
os.environ["MASTER_ADDR"] = "127.0.0.1"
os.environ["MASTER_PORT"] = "29500"

# 3. 禁用 NCCL 相关 (既然用了 Gloo，把这些全关了防止干扰)
os.environ["NCCL_P2P_DISABLE"] = "1"
os.environ["NCCL_IB_DISABLE"] = "1"
os.environ["NCCL_DEBUG"] = "INFO" 
# ====================================================

# 设置 Python 路径
from pathlib import Path
PROJECT_ROOT = Path(__file__).parents[2].resolve()
sys.path.insert(0, str(PROJECT_ROOT))

# 暴力静音
os.environ["TRANSFORMERS_VERBOSITY"] = "error"
os.environ["WANDB_SILENT"] = "true"

import warnings
warnings.filterwarnings("ignore")

import logging
import lightning as L
import torch
import transformers
import yaml
from dotenv import load_dotenv
import wandb
from lightning.pytorch.utilities import rank_zero_only
from lightning.pytorch.callbacks import TQDMProgressBar, Callback
from safetensors.torch import load_file # 【新增】用于检测权重

transformers.logging.set_verbosity_error()
transformers.logging.disable_default_handler()
logging.getLogger("lightning.pytorch").setLevel(logging.ERROR)

# 抑制 CLIP token 截断警告 (diffusers 库)
logging.getLogger("diffusers").setLevel(logging.ERROR)

from src.model.callbacks import TrainingCallback
from src.model.data import MigDataset
from src.model.model import ContextGenModel
# 【修改】引入 find_latest_checkpoint 以便在主进程预检
from src.utils.file_utils import get_config, find_latest_checkpoint 

if os.path.exists(dotenv_path := PROJECT_ROOT / ".env"):
    load_dotenv(dotenv_path=dotenv_path)

# 简单的进度条，基于 step 显示时间
class StepProgressBar(Callback):
    """只显示 step 进度和剩余时间"""

    def __init__(self):
        super().__init__()
        self._start_time = None
        self._bar = None

    def on_train_start(self, trainer, pl_module):
        self._start_time = time.time()
        max_steps = trainer.max_steps if trainer.max_steps > 0 else 10000

        from tqdm import tqdm
        self._bar = tqdm(
            total=max_steps,
            initial=trainer.global_step,
            desc="Training",
            unit="step",
            dynamic_ncols=True,
        )

    def on_train_batch_end(self, trainer, pl_module, outputs, batch, batch_idx):
        if self._bar is None:
            return

        step = trainer.global_step
        # 使用 update(1) 而不是直接设置 n，这样 tqdm 可以计算速率
        self._bar.update(1)

        if self._start_time and step > 0:
            elapsed = time.time() - self._start_time
            max_steps = trainer.max_steps if trainer.max_steps > 0 else 10000
            eta = (max_steps - step) * (elapsed / step)

            self._bar.set_postfix({
                "elapsed": str(datetime.timedelta(seconds=int(elapsed))),
                "ETA": str(datetime.timedelta(seconds=int(eta))),
            })

        self._bar.refresh()

    def on_train_end(self, trainer, pl_module):
        if self._bar:
            self._bar.close()

def init_wandb(wandb_config, run_name, wandb_api_key=None):
    # ❌ 【安全修改】建议从环境变量读取，如果环境变量没有再尝试硬编码（虽然还是建议别写在代码里）
    if wandb_api_key is None:
         wandb_api_key = os.getenv("WANDB_API_KEY", "ee317b6be18538889ac11f6de96f54812defd846")
    
    try:
        if wandb_api_key is not None:
            # print("wandb_api_key detected") 
            wandb.login(key=wandb_api_key)
            wandb.init(project=wandb_config["project"], name=run_name, config={})
        else:
             print("⚠️ WandB API Key not found, skipping logging.")
    except Exception as e:
        print(f"⚠️ Failed to initialize WanDB: {e}")

def save_config(config, run_name):
    save_path = config["save_path"]
    model_name = config["model_name"]
    os.makedirs(f"{save_path}/{model_name}/{run_name}", exist_ok=True)
    with open(f"{save_path}/{model_name}/{run_name}/config.yaml", "w") as f:
        yaml.dump(config, f)

# ================= 【新增】 Rank 兼容性自检函数 =================
def check_rank_compatibility(config):
    """
    在模型加载前，强制检查 Config 中的 Rank 与 最新 Checkpoint 的 Rank 是否一致。
    如果不一致，直接抛出异常，防止无效训练。
    """
    # 仅在主进程执行检查
    if rank_zero_only.rank != 0:
        return

    print("\n" + "="*50)
    print("🛡️  正在执行配置与权重兼容性自检...")

    # 1. 获取配置中的 Rank
    try:
        config_rank = config["train"]["lora_config"]["r"]
        print(f"   • Config 设定 Rank: {config_rank}")
    except KeyError:
        print("⚠️  Config 中未找到 lora_config.r，跳过检测。")
        return

    # 2. 寻找将要加载的 Checkpoint
    save_dir = os.path.join(config["train"]["save_path"], config["train"]["model_name"])
    if not os.path.exists(save_dir):
        print("   • 暂无历史权重目录，将从头训练 (Safe)。")
        print("="*50 + "\n")
        return

    latest_checkpoint = find_latest_checkpoint(save_dir, prefix="transformer_")
    
    if not latest_checkpoint:
        print("   • 未找到历史权重文件 (No checkpoint found)，将从头训练 (Safe)。")
        print("="*50 + "\n")
        return

    file_path, steps = latest_checkpoint
    print(f"   • 发现权重文件: {os.path.basename(file_path)} (Step {steps})")

    # 3. 读取权重文件的真实 Rank
    try:
        state_dict = load_file(file_path)
        detected_rank = None
        for key, tensor in state_dict.items():
            # 寻找典型的 LoRA 权重，形状较小的一边即为 Rank
            if "lora_A" in key or "lora_B" in key:
                detected_rank = min(tensor.shape)
                break
        
        if detected_rank is not None:
            print(f"   • 权重真实 Rank: {detected_rank}")
            
            # 4. 核心判定
            if detected_rank != config_rank:
                error_msg = (
                    f"\n❌ 【严重错误】配置不匹配！\n"
                    f"   你的配置文件设置 r={config_rank}，但加载的权重文件是 r={detected_rank}。\n"
                    f"   这会导致维度错误或训练无效。\n"
                    f"   👉 请修改 config.yaml 中的 lora_config.r 为 {detected_rank}。"
                )
                raise ValueError(error_msg)
            else:
                print("✅  Rank 匹配 (Pass)。")
        else:
            print("⚠️  无法从权重中识别 LoRA Rank，跳过检测。")

    except Exception as e:
        if "【严重错误】" in str(e):
            raise e
        print(f"⚠️  检测过程出错 (可能是文件损坏): {e}")

    print("="*50 + "\n")
# =============================================================

def main():
    torch.set_float32_matmul_precision('high')
    num_gpus = torch.cuda.device_count()
    effective_gpus = num_gpus if num_gpus > 0 else 1 

    config = get_config("./train/config/config.yaml")
    
    # 【新增】 在一切开始之前，先检查 Rank 是否匹配
    check_rank_compatibility(config)

    training_config = config["train"]
    run_name = f"{training_config['model_name']}_{time.strftime('%Y%m%d-%H%M%S')}"

    dataset_config = training_config.get("dataset", None)
    # ... (Dataset 初始化逻辑保持不变) ...
    dataset = MigDataset(
        dataset_root=dataset_config["path"],
        text_drop_prob=dataset_config["text_drop_prob"],
        main_image_width=dataset_config["image_width"],
        reference_image_width=dataset_config["reference_image_width"],
        using_enhance_rate=dataset_config["using_enhance_rate"],
        data_mix_ratio=dataset_config.get("data_mix_ratio", None),
    )
    dataset_len = len(dataset)

    # callbacks
    callbacks = []
    if rank_zero_only.rank == 0:
        callbacks.append(TrainingCallback(run_name=run_name, training_config=training_config))
        callbacks.append(StepProgressBar())

    # Initialize trainer
    trainer = L.Trainer(
        accelerator="gpu",
        devices=num_gpus if num_gpus > 0 else "auto",
        strategy="ddp" if num_gpus > 1 else "auto",
        accumulate_grad_batches=training_config["accumulate_grad_batches"],
        callbacks=callbacks,
        enable_checkpointing=False,
        enable_progress_bar=False,  # 禁用默认进度条
        logger=False,
        max_steps=training_config.get("max_steps", -1),
        max_epochs=training_config.get("max_epochs", -1),
        gradient_clip_val=training_config.get("gradient_clip_val", 0.5),
        limit_val_batches=0,
        num_sanity_val_steps=0
    )

    train_loader = dataset.get_dataloader(
        batch_size=training_config["batch_size"], num_workers=training_config["dataloader_workers"], shuffle=True
    )

    trainable_model = ContextGenModel(
        flux_pipe_id=config["flux_path"],
        save_dir=os.path.join(training_config["save_path"], training_config["model_name"]),
        training_config=training_config,
        dtype=getattr(torch, config["dtype"]),
        train_method=training_config.get("train_method", "sft"),
        process_visualize=training_config.get("process_visualize", False),
        gradient_checkpointing=training_config.get("gradient_checkpointing", False),
        debug_config=config.get("debug", {}),  # 传递调试配置
    )

    setattr(trainer, "training_config", training_config)

    if rank_zero_only.rank == 0:
        # 计算统计数据
        batch_size = training_config["batch_size"]
        accumulate = training_config["accumulate_grad_batches"]
        effective_bs = batch_size * accumulate * effective_gpus
        steps_per_epoch = dataset_len // effective_bs
        if steps_per_epoch == 0: steps_per_epoch = 1

        print("\n" + "="*50)
        print(f"📊 Training Statistics Preview")
        print(f"   • Total Images:      {dataset_len}")
        print(f"   • Effective Batch:   {effective_bs} (BS:{batch_size} * Acc:{accumulate} * GPU:{effective_gpus})")
        print(f"   • Steps per Epoch:   {steps_per_epoch}")

        target_steps = training_config.get("max_steps", -1)
        if target_steps > 0:
            converted_epochs = target_steps / steps_per_epoch
            print(f"   • Target:            {target_steps} Steps ≈ {converted_epochs:.2f} Epochs")
        else:
            print(f"   • Target:            Unbounded")
        print("="*50 + "\n")

        wandb_config = training_config.get("wandb", None)
        if wandb_config is not None:
            init_wandb(wandb_config, run_name)
        save_config(training_config, run_name)
        
        start_time = time.time()

    # Start training
    trainer.fit(trainable_model, train_loader)

    if rank_zero_only.rank == 0:
        elapsed = time.time() - start_time
        print("\n" + "="*50)
        print(f"✅ Finished. Total time: {str(datetime.timedelta(seconds=int(elapsed)))}")
        print("="*50)

if __name__ == "__main__":
    main()