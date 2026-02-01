import torch

# ==================== 全局调试开关 ====================
DEBUG_MIG = False  # 打印调试信息
# =====================================================


def set_debug_config(debug_config: dict):
    """从 config.yaml 设置调试开关"""
    global DEBUG_MIG
    DEBUG_MIG = debug_config.get("print_mig_info", False)


def get_kontext_edit_template(instruction: str) -> str:
    # 保留原函数，防止其他地方报错，但在我们的新训练中可能不会用到它，或者只作为全局prompt的一部分
    prefixes = ["a photo of ", "an image of ", "a picture of "]
    for prefix in prefixes:
        if instruction.lower().startswith(prefix):
            instruction = instruction[len(prefix) :].strip()
            break

    return (
        f"Modify the image to depict '{instruction}'. "
        "While preserving the original layout, key object features and human identities "
        "(including facial details), adjust element poses for better composition "
        "and naturally fill in the background. "
        "Ensure the result appears natural and visually harmonious."
    )

class MigTextProcessor:
    def __init__(self, tokenizer, max_length=512):
        self.tokenizer = tokenizer
        self.max_length = max_length
        self._debug_printed = False  # 只打印一次

    def __call__(self, global_prompt, reference_images):
        """
        处理全局文本和局部参考文本，返回拼接后的文本和对应的 token 索引。

        Token 序列结构: [global] [local_1] [local_2] ...
        """
        processed_inputs = {
            'total_prompts': '',
            'token_indices': {},   # 记录 token 索引
            'index': 0,
        }

        valid_prompt_tokens_num = 0

        # ------------------------------------------------------------------
        # Part A: 处理全局文本 (Global Prompt) - 放在最前面
        # ------------------------------------------------------------------
        global_text = global_prompt.strip()
        if global_text:
            if not global_text.endswith(".") and not global_text.endswith(","):
                global_text += "."
            global_text += " "

        processed_inputs['total_prompts'] += global_text

        text_tokens = self.tokenizer(global_text, padding=False, truncation=False, return_tensors="pt", add_special_tokens=False).input_ids
        length = text_tokens.shape[-1]

        processed_inputs["token_indices"]['global'] = torch.arange(valid_prompt_tokens_num, valid_prompt_tokens_num + length)
        valid_prompt_tokens_num += length

        # ------------------------------------------------------------------
        # Part B: 处理局部文本 (Local Prompts from References) - 放在后面
        # ------------------------------------------------------------------
        local_texts = []  # 用于调试
        for i, ref in enumerate(reference_images):
            local_text = ref.get("local_prompt", ref.get("phrase", ""))
            local_texts.append(local_text)

            text_content = local_text.strip()
            if not text_content.endswith(".") and not text_content.endswith(","):
                text_content += "."
            text_content += " "

            processed_inputs['total_prompts'] += text_content

            text_tokens = self.tokenizer(text_content, padding=False, truncation=False, return_tensors="pt", add_special_tokens=False).input_ids
            length = text_tokens.shape[-1]

            processed_inputs["token_indices"][i] = torch.arange(valid_prompt_tokens_num, valid_prompt_tokens_num + length)

            valid_prompt_tokens_num += length
            processed_inputs["index"] += 1

        # ------------------------------------------------------------------
        # 调试打印
        # ------------------------------------------------------------------
        if DEBUG_MIG and not self._debug_printed:
            self._debug_printed = True
            print("\n" + "=" * 60)
            print("[DEBUG] MigTextProcessor 文本处理")
            print("=" * 60)
            print(f"原始 global_prompt: {global_prompt}")
            print(f"处理后 global_text: {global_text}")
            print(f"global token 范围: [{processed_inputs['token_indices']['global'][0].item()}, {processed_inputs['token_indices']['global'][-1].item() + 1})")
            print("-" * 40)
            for i, local_text in enumerate(local_texts):
                indices = processed_inputs['token_indices'][i]
                print(f"local_{i}: '{local_text}'")
                print(f"  token 范围: [{indices[0].item()}, {indices[-1].item() + 1})")
            print("-" * 40)
            print(f"拼接后 total_prompts: {processed_inputs['total_prompts']}")
            print(f"总 token 数: {valid_prompt_tokens_num}")
            print("=" * 60 + "\n")

        return processed_inputs