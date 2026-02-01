import os

import numpy as np
import torch
from einops import rearrange
from PIL import Image

from src.flux.pipeline_tools import decode_images, encode_images
from src.utils.image_process import (
    determine_mask_sequence,
    place_instance_image_and_mask,
    preprocess,
    stack_images_with_masks,
)

# ==================== 全局调试开关 ====================
# 这些变量会被 set_debug_config() 函数从 config.yaml 更新
DEBUG_MIG = False  # 打印掩码/文本处理/transformer 调试信息
SAVE_MASK_DEBUG = False  # 保存注意力掩码可视化图像
SAVE_MASK_DIR = "./debug_masks"  # 掩码保存目录
_debug_mask_printed = False  # 控制只打印一次
_debug_mask_saved = False  # 控制只保存一次
# =====================================================


def set_debug_config(debug_config: dict):
    """从 config.yaml 设置调试开关"""
    global DEBUG_MIG, SAVE_MASK_DEBUG, SAVE_MASK_DIR
    DEBUG_MIG = debug_config.get("print_mig_info", False)
    SAVE_MASK_DEBUG = debug_config.get("save_attention_mask", False)
    SAVE_MASK_DIR = debug_config.get("mask_save_dir", "./debug_masks")


def save_attention_masks(
    mask_A, mask_B, mask_C, save_dir,
    txt_token_len, main_token_len,
    batch_instance_token_1d_idx_list,
    batch_text_indices,
    global_start, global_end,
):
    """
    保存注意力掩码为直观的可视化图像

    Args:
        mask_A, mask_B, mask_C: 三种掩码 [bs, total_len, total_len]
        save_dir: 保存目录
        txt_token_len: 文本 token 长度
        main_token_len: 主图像 token 长度
        batch_instance_token_1d_idx_list: 每个 batch 的 instance token 索引
        batch_text_indices: 文本索引信息
        global_start, global_end: 全局文本的起止索引
    """
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle
    from matplotlib.colors import ListedColormap

    os.makedirs(save_dir, exist_ok=True)

    # 只保存第一个 batch
    instance_token_1d_idx_list = batch_instance_token_1d_idx_list[0]
    text_indices = batch_text_indices[0] if batch_text_indices else {}

    # 计算各区域边界
    img_offset = txt_token_len
    num_refs = len(instance_token_1d_idx_list) - 1  # ref 数量

    # 构建区域信息
    regions = []

    # 文本区域
    if global_end > global_start:
        regions.append({
            'name': f'global\n({global_end - global_start})',
            'start': global_start,
            'end': global_end,
            'color': '#FFB6C1'  # 浅粉色
        })

    for j in range(num_refs):
        local_indices = text_indices.get(j, None)
        if local_indices is not None and len(local_indices) > 0:
            local_start = local_indices[0].item()
            local_end = local_indices[-1].item() + 1
            regions.append({
                'name': f'local_{j+1}\n({local_end - local_start})',
                'start': local_start,
                'end': local_end,
                'color': '#98FB98'  # 浅绿色
            })

    # 主图像区域
    regions.append({
        'name': f'main\n({main_token_len})',
        'start': img_offset,
        'end': img_offset + main_token_len,
        'color': '#87CEEB'  # 天蓝色
    })

    # 参考图区域
    for j in range(num_refs):
        ref_start = instance_token_1d_idx_list[j] + img_offset
        ref_end = instance_token_1d_idx_list[j + 1] + img_offset
        ref_len = ref_end - ref_start
        regions.append({
            'name': f'ref_{j+1}\n({ref_len})',
            'start': ref_start,
            'end': ref_end,
            'color': '#DDA0DD'  # 浅紫色
        })

    # 掩码描述
    mask_descriptions = {
        'mask_A': 'bbox 只看局部文本',
        'mask_B': 'bbox 只看参考图',
        'mask_C': 'bbox 看全部 (local + ref + global)',
    }

    for name, mask in [("mask_A", mask_A), ("mask_B", mask_B), ("mask_C", mask_C)]:
        mask_np = mask[0].cpu().numpy().astype(np.float32)

        # 创建自定义颜色映射: 红色=False(0), 绿色=True(1)
        cmap = ListedColormap(['#FF6B6B', '#4ECDC4'])  # 红色, 青绿色

        fig, ax = plt.subplots(figsize=(14, 14))
        im = ax.imshow(mask_np, cmap=cmap, aspect='equal', vmin=0, vmax=1)

        # 添加区域分隔线和标签
        for region in regions:
            # 画分隔线
            ax.axhline(y=region['start'] - 0.5, color='black', linestyle='-', linewidth=1, alpha=0.5)
            ax.axhline(y=region['end'] - 0.5, color='black', linestyle='-', linewidth=1, alpha=0.5)
            ax.axvline(x=region['start'] - 0.5, color='black', linestyle='-', linewidth=1, alpha=0.5)
            ax.axvline(x=region['end'] - 0.5, color='black', linestyle='-', linewidth=1, alpha=0.5)

        # 设置刻度标签
        tick_positions = []
        tick_labels = []
        for region in regions:
            mid = (region['start'] + region['end']) / 2
            tick_positions.append(mid)
            tick_labels.append(region['name'])

        ax.set_xticks(tick_positions)
        ax.set_xticklabels(tick_labels, fontsize=9)
        ax.set_yticks(tick_positions)
        ax.set_yticklabels(tick_labels, fontsize=9)

        # 添加次要刻度显示 token 索引
        total_len = mask_np.shape[0]
        minor_ticks = [0, txt_token_len, img_offset + main_token_len, total_len]
        ax.set_xticks(minor_ticks, minor=True)
        ax.set_yticks(minor_ticks, minor=True)

        ax.set_xlabel("Key (K)", fontsize=12)
        ax.set_ylabel("Query (Q)", fontsize=12)
        ax.set_title(f"{name}: {mask_descriptions[name]}\n"
                     f"[txt={txt_token_len}, main={main_token_len}, total={total_len}]",
                     fontsize=14, fontweight='bold')

        # 添加图例
        from matplotlib.patches import Patch
        legend_elements = [
            Patch(facecolor='#4ECDC4', label='🟢 可见 (True)'),
            Patch(facecolor='#FF6B6B', label='🔴 不可见 (False)'),
        ]
        ax.legend(handles=legend_elements, loc='upper right', fontsize=10)

        # 添加网格
        ax.grid(True, which='major', color='gray', linestyle=':', linewidth=0.5, alpha=0.3)

        plt.tight_layout()
        plt.savefig(os.path.join(save_dir, f"{name}.png"), dpi=150, bbox_inches='tight')
        plt.close()

        # 同时保存原始掩码数据
        mask_raw = mask[0].cpu().numpy().astype(np.uint8) * 255
        Image.fromarray(mask_raw, mode='L').save(os.path.join(save_dir, f"{name}_raw.png"))

    # 保存区域信息到文本文件
    with open(os.path.join(save_dir, "regions_info.txt"), 'w', encoding='utf-8') as f:
        f.write("=" * 50 + "\n")
        f.write("注意力掩码区域信息\n")
        f.write("=" * 50 + "\n\n")
        f.write(f"文本 token 长度: {txt_token_len}\n")
        f.write(f"主图像 token 长度: {main_token_len}\n")
        f.write(f"总序列长度: {mask_A.shape[-1]}\n\n")
        f.write("-" * 50 + "\n")
        f.write("各区域详情:\n")
        f.write("-" * 50 + "\n")
        for region in regions:
            name_clean = region['name'].replace('\n', ' ')
            f.write(f"  {name_clean}: [{region['start']}, {region['end']})\n")
        f.write("\n")
        f.write("-" * 50 + "\n")
        f.write("掩码说明:\n")
        f.write("-" * 50 + "\n")
        f.write("  mask_A: bbox 只看局部文本 (用于双流 blocks 0-18)\n")
        f.write("  mask_B: bbox 只看参考图 (用于单流 blocks 0-18)\n")
        f.write("  mask_C: bbox 看全部 (用于单流 blocks 19-37)\n")

    print(f"[DEBUG] 注意力掩码已保存到: {save_dir}")


def prepare_mig_attn_mask(
    width_in_tokens: int,
    height_in_tokens: int,
    batch_instance_token_1d_idx_list: list,
    batch_instance_bbox_2d_idx_list: list,
    batch_instance_mask_list: list,
    txt_token_len: int = 512,
    device=torch.device("cuda"),
    batch_text_indices: list = None,  # 局部文本索引，用于后续掩码策略
):
    """
    生成三种注意力掩码

    Token 序列结构: [global] [local_1] [local_2] ... | [main_image] | [ref_1] [ref_2] ...
                   |<-------- txt_token_len ------->|<- main_len ->|<--- ref tokens --->|

    返回三种掩码:
    - attn_mask_A: bbox 只看局部文本
    - attn_mask_B: bbox 只看参考图
    - attn_mask_C: bbox 看局部文本 + 参考图 + 全局文本
    """
    main_token_len = width_in_tokens * height_in_tokens
    bs = len(batch_instance_bbox_2d_idx_list)
    k_len = max(instance_token_1d_idx_list[-1] for instance_token_1d_idx_list in batch_instance_token_1d_idx_list)
    total_len = txt_token_len + k_len  # 总序列长度

    # ------------------------------------------------------------------
    # 调试打印 (放在开头，确保出错前能看到)
    # ------------------------------------------------------------------
    global _debug_mask_printed
    if DEBUG_MIG and not _debug_mask_printed:
        _debug_mask_printed = True
        print("\n" + "=" * 60)
        print("[DEBUG] prepare_mig_attn_mask 掩码生成 (函数入口)")
        print("=" * 60)
        print(f"batch_size: {bs}")
        print(f"width_in_tokens: {width_in_tokens}, height_in_tokens: {height_in_tokens}")
        print(f"main_token_len: {main_token_len}")
        print(f"txt_token_len: {txt_token_len}")
        print(f"k_len (图像序列长度): {k_len}")
        print(f"total_len (总序列长度): {total_len}")
        print("-" * 40)
        print(f"batch_instance_token_1d_idx_list[0]: {batch_instance_token_1d_idx_list[0]}")
        print(f"batch_instance_bbox_2d_idx_list[0]: {batch_instance_bbox_2d_idx_list[0]}")
        if batch_text_indices:
            print(f"batch_text_indices[0]: {batch_text_indices[0]}")
        print("=" * 60 + "\n")

    # 初始化三种掩码 (Q, K) 维度
    mask_A = torch.zeros(bs, total_len, total_len, dtype=torch.bool, device=device)
    mask_B = torch.zeros(bs, total_len, total_len, dtype=torch.bool, device=device)
    mask_C = torch.zeros(bs, total_len, total_len, dtype=torch.bool, device=device)

    # 偏移量：图像部分在总序列中的起始位置
    img_offset = txt_token_len

    for i in range(bs):
        instance_bbox_2d_idx_list = batch_instance_bbox_2d_idx_list[i]
        num_bboxes = len(instance_bbox_2d_idx_list)
        text_indices = batch_text_indices[i] if batch_text_indices else {}

        # ========== 1. 构建 bbox 掩码 ==========
        bbox_mask_2d = torch.zeros(num_bboxes, height_in_tokens, width_in_tokens, dtype=torch.bool, device=device)
        for j, bbox in enumerate(instance_bbox_2d_idx_list):
            bbox_mask_2d[j, bbox[1]:bbox[3], bbox[0]:bbox[2]] = True

        bbox_mask_1d = torch.zeros(num_bboxes, main_token_len, dtype=torch.bool, device=device)
        bbox_mask_1d = rearrange(bbox_mask_2d, "n h w -> n (h w)")
        bbox_mask_union = bbox_mask_1d.any(dim=0)  # 所有 bbox 的并集

        # ========== 2. 获取 global 文本索引 ==========
        global_indices = text_indices.get('global', None)
        if global_indices is not None and len(global_indices) > 0:
            global_start = global_indices[0].item()
            global_end = global_indices[-1].item() + 1
        else:
            global_start, global_end = 0, 0

        # ========== 3. 设置 global 文本的注意力 (三种掩码相同) ==========
        # global 看: 所有 text + main_image 全部，不看 ref
        for mask in [mask_A, mask_B, mask_C]:
            if global_end > global_start:
                # global 看所有 text
                mask[i, global_start:global_end, :txt_token_len] = True
                # global 看 main_image 全部
                mask[i, global_start:global_end, img_offset:img_offset + main_token_len] = True

        # ========== 4. 设置 local 文本的注意力 ==========
        for j in range(num_bboxes):
            local_indices = text_indices.get(j, None)
            if local_indices is None or len(local_indices) == 0:
                continue
            local_start = local_indices[0].item()
            local_end = local_indices[-1].item() + 1

            ref_start_idx = batch_instance_token_1d_idx_list[i][j] + img_offset
            ref_end_idx = batch_instance_token_1d_idx_list[i][j + 1] + img_offset

            # local_i 看 global + 自己 (三种掩码相同)
            for mask in [mask_A, mask_B, mask_C]:
                if global_end > global_start:
                    mask[i, local_start:local_end, global_start:global_end] = True
                mask[i, local_start:local_end, local_start:local_end] = True

            # 掩码 A: local_i 看 ref_i，不看 main
            mask_A[i, local_start:local_end, ref_start_idx:ref_end_idx] = True

            # 掩码 B: local_i 不看 ref，不看 main
            # (已经是 False，无需设置)

            # 掩码 C: local_i 看 main_image 全部，不看 ref
            mask_C[i, local_start:local_end, img_offset:img_offset + main_token_len] = True

        # ========== 5. 设置 main_image (bbox 外) 的注意力 (三种掩码相同) ==========
        # bbox 外看: global + main_image 全部
        bbox_outside_mask = ~bbox_mask_union
        for mask in [mask_A, mask_B, mask_C]:
            # 看 global
            if global_end > global_start:
                for token_idx in range(main_token_len):
                    if bbox_outside_mask[token_idx]:
                        mask[i, img_offset + token_idx, global_start:global_end] = True
            # 看 main_image 全部
            for token_idx in range(main_token_len):
                if bbox_outside_mask[token_idx]:
                    mask[i, img_offset + token_idx, img_offset:img_offset + main_token_len] = True

        # ========== 6. 设置 main_image (bbox 内) 的注意力 ==========
        for j, bbox_mask_1d_j in enumerate(bbox_mask_1d):
            local_indices = text_indices.get(j, None)
            ref_start_idx = batch_instance_token_1d_idx_list[i][j] + img_offset
            ref_end_idx = batch_instance_token_1d_idx_list[i][j + 1] + img_offset
            ref_mask = batch_instance_mask_list[i][j]  # 参考图的有效 mask

            if local_indices is not None and len(local_indices) > 0:
                local_start = local_indices[0].item()
                local_end = local_indices[-1].item() + 1
            else:
                local_start, local_end = 0, 0

            for token_idx in range(main_token_len):
                if bbox_mask_1d_j[token_idx]:
                    q_idx = img_offset + token_idx

                    # 掩码 A: bbox_i 看 local_i + bbox_i 区域
                    if local_end > local_start:
                        mask_A[i, q_idx, local_start:local_end] = True
                    # bbox看bbox自己的所有token
                    for k_idx in range(main_token_len):
                        if bbox_mask_1d_j[k_idx]:
                            mask_A[i, q_idx, img_offset + k_idx] = True

                    # 掩码 B: bbox_i 看 ref_i (有效部分) + bbox_i 区域
                    mask_B[i, q_idx, ref_start_idx:ref_end_idx] = ref_mask
                    # bbox看bbox自己的所有token
                    for k_idx in range(main_token_len):
                        if bbox_mask_1d_j[k_idx]:
                            mask_B[i, q_idx, img_offset + k_idx] = True

                    # 掩码 C: bbox_i 看 global + local_i + ref_i (有效部分) + bbox_i 区域
                    if global_end > global_start:
                        mask_C[i, q_idx, global_start:global_end] = True
                    if local_end > local_start:
                        mask_C[i, q_idx, local_start:local_end] = True
                    mask_C[i, q_idx, ref_start_idx:ref_end_idx] = ref_mask
                    # bbox看bbox自己的所有token
                    for k_idx in range(main_token_len):
                        if bbox_mask_1d_j[k_idx]:
                            mask_C[i, q_idx, img_offset + k_idx] = True

        # ========== 7. 设置 ref 的注意力 (三种掩码相同) ==========
        # ref_i 看: global + 自己 (有效部分)
        for j in range(num_bboxes):
            ref_start_idx = batch_instance_token_1d_idx_list[i][j] + img_offset
            ref_end_idx = batch_instance_token_1d_idx_list[i][j + 1] + img_offset
            ref_mask = batch_instance_mask_list[i][j]  # 参考图的有效 mask
            ref_len = ref_end_idx - ref_start_idx

            for mask in [mask_A, mask_B, mask_C]:
                # ref_i 看 global
                if global_end > global_start:
                    mask[i, ref_start_idx:ref_end_idx, global_start:global_end] = True
                # ref_i 看自己 (只看有效部分，构建 2D mask)
                # ref_mask 是 1D 的，需要扩展为 2D: (ref_len, ref_len)
                ref_mask_2d = ref_mask.unsqueeze(0).expand(ref_len, -1) & ref_mask.unsqueeze(1).expand(-1, ref_len)
                mask[i, ref_start_idx:ref_end_idx, ref_start_idx:ref_end_idx] = ref_mask_2d

    # ------------------------------------------------------------------
    # 保存掩码可视化 (可选)
    # ------------------------------------------------------------------
    global _debug_mask_saved
    if SAVE_MASK_DEBUG and not _debug_mask_saved:
        _debug_mask_saved = True
        # 获取第一个 batch 的 global 索引用于可视化
        text_indices_0 = batch_text_indices[0] if batch_text_indices else {}
        global_indices_0 = text_indices_0.get('global', None)
        if global_indices_0 is not None and len(global_indices_0) > 0:
            g_start, g_end = global_indices_0[0].item(), global_indices_0[-1].item() + 1
        else:
            g_start, g_end = 0, 0
        save_attention_masks(
            mask_A, mask_B, mask_C, SAVE_MASK_DIR,
            txt_token_len, main_token_len,
            batch_instance_token_1d_idx_list,
            batch_text_indices,
            g_start, g_end,
        )

    return {
        "attn_mask_A": mask_A.unsqueeze(1),  # bbox 只看局部文本
        "attn_mask_B": mask_B.unsqueeze(1),  # bbox 只看参考图
        "attn_mask_C": mask_C.unsqueeze(1),  # bbox 看全部
        # 保持接口兼容
        "attn_mask": mask_C.unsqueeze(1),
        "layout_only_attn_mask": mask_C.unsqueeze(1),
    }


def prepare_instance_img_pe(
    batch_instance_token_2d_size_list: list,  # in (width, height) format
    flux_pipe,
    device=torch.device("cuda"),
    dtype=torch.bfloat16,
):
    """
    准备位置编码

    batch_instance_token_2d_size_list 结构（去掉 layout 后）:
    [(main_w, main_h), (ref1_w, ref1_h), (ref2_w, ref2_h), ...]

    位置编码规则:
    - main_image: 位置从 (0, 0) 开始，ids[..., 0] = 0
    - ref_images: 位置累加排列，ids[..., 0] = 1
    """
    def prepare_latent_image_ids_with_offset(batch_size, height, width, device, dtype, start_y=0, start_x=0):
        latent_image_ids = torch.zeros(height, width, 3)
        latent_image_ids[..., 1] = latent_image_ids[..., 1] + torch.arange(height)[:, None] + start_y
        latent_image_ids[..., 2] = latent_image_ids[..., 2] + torch.arange(width)[None, :] + start_x

        latent_image_id_height, latent_image_id_width, latent_image_id_channels = latent_image_ids.shape

        latent_image_ids = latent_image_ids.reshape(
            latent_image_id_height * latent_image_id_width, latent_image_id_channels
        )
        return latent_image_ids.to(device=device, dtype=dtype)

    text_ids = torch.zeros(512, 3).to(device=device, dtype=dtype)
    instance_pe_cos_list = []
    instance_pe_sin_list = []
    main_pe_cos_list = []
    main_pe_sin_list = []
    for i, instance_token_2d_size_list in enumerate(batch_instance_token_2d_size_list):
        instances_ids = text_ids  # text 拼在前面
        for j, (ins_w, ins_h) in enumerate(instance_token_2d_size_list):
            if j == 0:
                # main_image: 位置从 (0, 0) 开始
                instance_2d_begin_x = 0
                instance_2d_begin_y = 0
            else:
                # ref_images: 位置累加（从 index 1 开始的 ref 累加）
                instance_2d_begin_x = sum([width for width, _ in instance_token_2d_size_list[1:j]])
                instance_2d_begin_y = sum([height for _, height in instance_token_2d_size_list[1:j]])

            instance_ids = prepare_latent_image_ids_with_offset(
                batch_size=1,
                height=ins_h,
                width=ins_w,
                device=device,
                dtype=dtype,
                start_y=instance_2d_begin_y,
                start_x=instance_2d_begin_x,
            )
            # 只有 main image token 的 ids 的第一列是 0，其他的都是 1
            if j >= 1:
                instance_ids[..., 0] = 1
            instances_ids = torch.cat([instances_ids, instance_ids], dim=0)
            if j == 0:
                main_token_ids = instances_ids
        instances_pe_cos, instances_pe_sin = flux_pipe.transformer.pos_embed(instances_ids)
        instance_pe_cos_list.append(instances_pe_cos)
        instance_pe_sin_list.append(instances_pe_sin)
        main_pe_cos, main_pe_sin = flux_pipe.transformer.pos_embed(main_token_ids)
        main_pe_cos_list.append(main_pe_cos)
        main_pe_sin_list.append(main_pe_sin)
    instance_pe_out_cos = torch.nn.utils.rnn.pad_sequence(instance_pe_cos_list, batch_first=True).unsqueeze(1)
    instance_pe_out_sin = torch.nn.utils.rnn.pad_sequence(instance_pe_sin_list, batch_first=True).unsqueeze(1)
    main_pe_out_cos = torch.stack(main_pe_cos_list, dim=0).unsqueeze(1)
    main_pe_out_sin = torch.stack(main_pe_sin_list, dim=0).unsqueeze(1)
    return {
        "rotary_emb": (main_pe_out_cos, main_pe_out_sin),
        "ctx_rotary_emb": (instance_pe_out_cos, instance_pe_out_sin),
    }


def prepare_reference_latents(
    flux_pipe,
    instance_info: list,
    width: int,
    height: int,
    given_layout_images=None,
    resize_pattern=None,
    device=torch.device("cuda"),
    debug_visualize=False,
):
    bs = len(instance_info)
    width_in_token = width // 16
    height_in_token = height // 16
    main_token_len = width_in_token * height_in_token

    instance_latent_list = [None] * bs

    batch_instance_token_1d_idx_list = []
    batch_instance_bbox_2d_idx_list = []
    batch_instance_token_2d_size_list = []
    batch_instance_mask_list = []

    stacked_instance_image_list = []

    debug_instance_list = None if not debug_visualize else [{"instances": []} for _ in range(bs)]

    for i, image_instance_info in enumerate(instance_info):
        # 去掉 layout: 从 main_token_len 开始，不再有 2 * main_token_len
        instance_token_1d_idx_list = [main_token_len]
        instance_bbox_2d_idx_list = []
        instance_token_2d_size_list = [(width_in_token, height_in_token)]

        instance_mask_list = []

        instance_image_layer_list = []
        instance_mask_layer_list = []

        for j, instance in enumerate(image_instance_info):
            instance_image_pil = instance["image"]
            bbox = instance["bbox"]
            instance_mask_pil = instance["mask"]
            instance_image = flux_pipe.image_processor.preprocess(instance_image_pil)
            instance_mask = flux_pipe.mask_processor.preprocess(instance_mask_pil)
            instance_image = instance_image * instance_mask

            ins_h, ins_w = instance_image.shape[2], instance_image.shape[3]
            ins_token_h, ins_token_w = ins_h // 16, ins_w // 16
            instance_token_2d_size_list.append((ins_token_w, ins_token_h))  # 注意是 w, h

            instance_token_len = ins_token_h * ins_token_w
            instance_token_1d_idx_list.append(instance_token_1d_idx_list[-1] + instance_token_len)

            x1, y1, x2, y2 = bbox
            x1_ = int(torch.floor(x1 / 16))
            y1_ = int(torch.floor(y1 / 16))
            x2_ = int(torch.ceil(x2 / 16))
            y2_ = int(torch.ceil(y2 / 16))

            instance_bbox_2d_idx_list.append((x1_, y1_, x2_, y2_))

            instance_image_0 = encode_images(flux_pipe, instance_image)
            instance_latent_list[i] = (
                instance_image_0
                if instance_latent_list[i] is None
                else torch.cat([instance_latent_list[i], instance_image_0], dim=1)
            )

            instance_mask = np.array(instance_mask_pil.resize((ins_token_w, ins_token_h)))
            instance_mask = torch.from_numpy(instance_mask).to(device)
            instance_mask = (instance_mask > 0).reshape(instance_token_len)
            instance_mask_list.append(instance_mask)

            if debug_visualize:
                debug_instance_list[i]["instances"].append(
                    {
                        "image": flux_pipe.image_processor.postprocess(instance_image)[0],
                        "bbox": bbox,
                        "masked_image": decode_images(
                            flux_pipe,
                            instance_image_0 * instance_mask.unsqueeze(0).unsqueeze(2),
                            ins_h,
                            ins_w,
                        )[0],
                    }
                )

            if given_layout_images is not None:
                continue

            enhanced = instance.get("enhanced", True)
            valid_instance_bbox = instance.get("valid_instance_bbox", None)
            loc_point = instance.get("loc_point", None)
            instance_image_orig = preprocess(flux_pipe.image_processor, instance_image_pil).to(device)
            instance_mask_orig = preprocess(flux_pipe.mask_processor, instance_mask_pil).to(device)
            instance_image_layer, instance_mask_layer = place_instance_image_and_mask(
                instance_image_orig,
                instance_mask_orig,
                full_size=(height, width),
                bbox=bbox,
                resize_pattern=resize_pattern  # if resize_pattern is not None, use it, otherwise use the default value
                if resize_pattern is not None
                else "instance-fit"
                if (enhanced and valid_instance_bbox is not None)
                else "image-fit",
                valid_part_bbox=valid_instance_bbox,
                loc_point=loc_point,
                device=device,
            )
            instance_image_layer_list.append(instance_image_layer)
            instance_mask_layer_list.append(instance_mask_layer)
        if given_layout_images is None:
            image_sequence = determine_mask_sequence(instance_mask_layer_list)
            instance_image_layers = [instance_image_layer_list[i] for i in image_sequence]
            instance_mask_layers = [instance_mask_layer_list[i] for i in image_sequence]
            stacked_instance_image, _ = stack_images_with_masks(instance_image_layers, instance_mask_layers, 0.0)
        else:
            layout_image_i = flux_pipe.image_processor.preprocess(given_layout_images[i]["image"]).to(device)
            layout_mask_i = flux_pipe.mask_processor.preprocess(given_layout_images[i]["mask"]).to(device)
            stacked_instance_image = layout_image_i * layout_mask_i

        stacked_instance_image_list.append(stacked_instance_image.squeeze(0))

        batch_instance_token_1d_idx_list.append(instance_token_1d_idx_list)
        batch_instance_bbox_2d_idx_list.append(instance_bbox_2d_idx_list)
        batch_instance_token_2d_size_list.append(instance_token_2d_size_list)
        batch_instance_mask_list.append(instance_mask_list)

    instance_latent_list = [instance_x_0.squeeze(0) for instance_x_0 in instance_latent_list]
    instance_latents = torch.nn.utils.rnn.pad_sequence(instance_latent_list, batch_first=True)

    layout_images = torch.stack(stacked_instance_image_list, dim=0).to(device)
    layout_latents = encode_images(flux_pipe, layout_images)
    # 去掉 layout: 只保留 instance_latents，不再拼接 layout_latents
    layout_instance_latents = instance_latents

    if debug_visualize:
        layout_images_pil = decode_images(flux_pipe, layout_latents, height, width)
        for i in range(bs):
            debug_instance_list[i]["layout"] = layout_images_pil[i]

    return {
        "layout_instance_latents": layout_instance_latents,
        "layout_latents": layout_latents,  # for dpo
        "batch_instance_token_1d_idx_list": batch_instance_token_1d_idx_list,
        "batch_instance_bbox_2d_idx_list": batch_instance_bbox_2d_idx_list,
        "batch_instance_token_2d_size_list": batch_instance_token_2d_size_list,
        "batch_instance_mask_list": batch_instance_mask_list,
        "debug_instance_info": debug_instance_list,
    }
