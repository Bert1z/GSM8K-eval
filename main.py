#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
GSM8K数学推理能力评估工具

这个模块用于在GSM8K数据集上评估大语言模型的数学推理能力。
主要功能包括：
1. 自动下载GSM8K测试数据集
2. 加载和配置大语言模型
3. 使用Chain-of-Thought推理进行few-shot学习
4. 自动提取和评估模型的数学答案
5. 生成详细的评估报告

Author: GSM8K-eval
Reference: 
- https://github.com/alibaba/FederatedScope/blob/dev/llm/federatedscope/llm/eval/eval_for_gsm8k/eval.py
- https://github.com/kojima-takeshi188/zero_shot_cot
"""

import torch
import re
import os
import random
import transformers
from tqdm import tqdm
from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
)

from utils import download_url, load_jsonl
import argparse

# 设置transformers日志级别，减少不必要的输出
transformers.logging.set_verbosity(40)

# ============ 全局常量配置 ============
# 用于从GSM8K标准答案中提取数值的正则表达式 (格式: #### 数字)
ANS_RE = re.compile(r"#### (\-?[0-9\.\,]+)")
# 无效答案的标识符
INVALID_ANS = "[invalid]"

# Few-shot学习中使用的示例数量
N_SHOT = 8
# 是否启用Chain-of-Thought(思维链)推理
COT_FLAG = True
# 是否开启调试模式（显示完整的输入提示）
DEBUG = False
# 答案触发词，用于标识模型输出中的最终答案
ANSWER_TRIGGER = "The answer is"


def extract_answer_from_output(completion):
    """
    从GSM8K标准答案中提取数值答案
    
    GSM8K数据集的标准答案格式为: "#### 数字"
    例如: "#### 42" 或 "#### -15.5"
    
    Args:
        completion (str): GSM8K数据集中的完整答案文本
        
    Returns:
        str: 提取出的数值答案，如果提取失败则返回"[invalid]"
    """
    match = ANS_RE.search(completion)
    if match:
        match_str = match.group(1).strip()
        # 移除数字中的逗号分隔符 (如: 1,000 -> 1000)
        match_str = match_str.replace(",", "")
        return match_str
    else:
        return INVALID_ANS


def is_correct(model_answer, answer):
    """
    判断模型答案是否与标准答案一致
    
    Args:
        model_answer (str): 从模型输出中提取的答案
        answer (str): GSM8K数据集中的标准答案
        
    Returns:
        bool: 如果答案一致返回True，否则返回False
    """
    # 从标准答案中提取数值
    gt_answer = extract_answer_from_output(answer)
    assert gt_answer != INVALID_ANS, "标准答案格式错误，无法提取有效数值"
    # 进行字符串精确匹配
    return model_answer == gt_answer


def create_demo_text(n_shot=8, cot_flag=True):
    """
    创建few-shot学习的示例文本
    
    这个函数包含8个精心设计的数学问题示例，用于引导模型学习
    解题思路和答题格式。支持Chain-of-Thought推理模式。
    
    Args:
        n_shot (int): 使用的示例数量，默认为8
        cot_flag (bool): 是否启用Chain-of-Thought推理，默认为True
        
    Returns:
        str: 格式化的示例文本，用于构建模型输入提示
    """
    question, chain, answer = [], [], []
    question.append(
        "There are 15 trees in the grove. "
        "Grove workers will plant trees in the grove today. "
        "After they are done, there will be 21 trees. "
        "How many trees did the grove workers plant today?"
    )
    chain.append(
        "There are 15 trees originally. "
        "Then there were 21 trees after some more were planted. "
        "So there must have been 21 - 15 = 6."
    )
    answer.append("6")

    question.append(
        "If there are 3 cars in the parking lot and 2 more cars arrive, "
        "how many cars are in the parking lot?"
    )
    chain.append("There are originally 3 cars. 2 more cars arrive. 3 + 2 = 5.")
    answer.append("5")

    question.append(
        "Leah had 32 chocolates and her sister had 42. If they ate 35, "
        "how many pieces do they have left in total?"
    )
    chain.append(
        "Originally, Leah had 32 chocolates. "
        "Her sister had 42. So in total they had 32 + 42 = 74. "
        "After eating 35, they had 74 - 35 = 39."
    )
    answer.append("39")

    question.append(
        "Jason had 20 lollipops. He gave Denny some lollipops. Now Jason "
        "has 12 lollipops. How many lollipops did Jason give to Denny?"
    )
    chain.append(
        "Jason started with 20 lollipops. Then he had 12 after giving some "
        "to Denny. So he gave Denny 20 - 12 = 8."
    )
    answer.append("8")

    question.append(
        "Shawn has five toys. For Christmas, he got two toys each from his "
        "mom and dad. How many toys does he have now?"
    )
    chain.append(
        "Shawn started with 5 toys. If he got 2 toys each from his mom and "
        "dad, then that is 4 more toys. 5 + 4 = 9."
    )
    answer.append("9")

    question.append(
        "There were nine computers in the server room. Five more computers "
        "were installed each day, from monday to thursday. "
        "How many computers are now in the server room?"
    )
    chain.append(
        "There were originally 9 computers. For each of 4 days, 5 more "
        "computers were added. So 5 * 4 = 20 computers were added. "
        "9 + 20 is 29."
    )
    answer.append("29")

    question.append(
        "Michael had 58 golf balls. On tuesday, he lost 23 golf balls. On "
        "wednesday, he lost 2 more. "
        "How many golf balls did he have at the end of wednesday?"
    )
    chain.append(
        "Michael started with 58 golf balls. After losing 23 on tuesday, "
        "he had 58 - 23 = 35. After losing 2 more, "
        "he had 35 - 2 = 33 golf balls."
    )
    answer.append("33")

    question.append(
        "Olivia has $23. She bought five bagels for $3 each. "
        "How much money does she have left?"
    )
    chain.append(
        "Olivia had 23 dollars. "
        "5 bagels for 3 dollars each will be 5 x 3 = 15 dollars. "
        "So she has 23 - 15 dollars left. 23 - 15 is 8."
    )
    answer.append("8")

    # 随机打乱示例顺序，增加模型的鲁棒性
    index_list = list(range(len(question)))
    random.shuffle(index_list)

    # 拼接示例文本，构建完整的few-shot提示
    demo_text = ""
    for i in index_list[:n_shot]:
        if cot_flag:
            # Chain-of-Thought模式: 包含详细的推理过程
            demo_text += (
                "Q: "
                + question[i]
                + "\nA: "
                + chain[i]  # 推理链文本
                + " "
                + ANSWER_TRIGGER  # 答案触发词
                + " "
                + answer[i]  # 最终答案
                + ".\n\n"
            )
        else:
            # 直接答题模式: 仅包含问题和答案
            demo_text += (
                "Question: "
                + question[i]
                + "\nAnswer: "
                + ANSWER_TRIGGER
                + " "
                + answer[i]
                + ".\n\n"
            )
    return demo_text


def build_prompt(input_text, n_shot, cot_flag):
    """
    构建完整的模型输入提示
    
    将few-shot示例和当前问题组合，形成模型可理解的输入格式。
    
    Args:
        input_text (str): 当前需要解答的数学问题
        n_shot (int): 使用的示例数量
        cot_flag (bool): 是否启用Chain-of-Thought推理
        
    Returns:
        str: 完整的模型输入提示文本
    """
    # 生成few-shot示例文本
    demo = create_demo_text(n_shot, cot_flag)
    # 将示例和当前问题拼接，形成完整提示
    input_text_prompt = demo + "Q: " + input_text + "\n" + "A:"
    return input_text_prompt


def clean_answer(model_pred):
    """
    从模型输出中提取和清理数值答案
    
    这个函数处理模型生成的复杂文本，提取其中的数值答案。
    支持多种答案格式，包括带有触发词和不带触发词的情况。
    
    Args:
        model_pred (str): 模型生成的原始文本
        
    Returns:
        str: 提取出的清理后的数值答案，如果提取失败则返回"[invalid]"
    """
    model_pred = model_pred.lower()
    # 按照答案触发词分割文本
    preds = model_pred.split(ANSWER_TRIGGER.lower())
    answer_flag = True if len(preds) > 1 else False  # 是否包含触发词
    
    if answer_flag:
        # 如果包含触发词，取触发词后的第一个部分
        pred = preds[1]
    else:
        # 如果不包含触发词，取整个文本的最后部分
        pred = preds[-1]

    # 移除数字中的逗号分隔符
    pred = pred.replace(",", "")
    # 使用正则表达式提取所有数字（包括负数和小数）
    pred = [s for s in re.findall(r"-?\d+\.?\d*", pred)]

    # 如果没有找到任何数字，返回无效答案
    if len(pred) == 0:
        return INVALID_ANS

    if answer_flag:
        # 如果有触发词，选择第一个数字
        pred = pred[0]
    else:
        # 如果没有触发词，选择最后一个数字
        pred = pred[-1]

    # 对于数学任务，如果数字末尾有句号，则移除它
    if pred[-1] == ".":
        pred = pred[:-1]

    return pred


def seed_everything(seed: int):
    """
    设置所有随机数生成器的种子，保证实验的可复现性
    
    这个函数会设置Python、NumPy、PyTorch等库的随机种子，
    确保模型评估结果的一致性和可复现性。
    
    Args:
        seed (int): 随机种子值
    """
    import random
    import os
    import numpy as np
    import torch

    # 设置Python内置随机数生成器
    random.seed(seed)
    # 设置Python哈希随机种子
    os.environ["PYTHONHASHSEED"] = str(seed)
    # 设置NumPy随机种子
    np.random.seed(seed)
    # 设置PyTorch CPU随机种子
    torch.manual_seed(seed)
    # 设置PyTorch GPU随机种子
    torch.cuda.manual_seed(seed)
    # 使用确定性算法，保证结果可复现
    torch.backends.cudnn.deterministic = True
    # 优化性能基准测试
    torch.backends.cudnn.benchmark = True


def load(model_name_or_path):
    """
    加载大语言模型和对应的分词器
    
    从指定路径加载预训练模型，并进行必要的配置优化。
    模型将使用半精度浮点数格式以节省显存。
    
    Args:
        model_name_or_path (str): 模型路径或HuggingFace模型名称
        
    Returns:
        tuple: (model, tokenizer) 模型和分词器的元组
    """
    print(f"正在从 {model_name_or_path} 加载模型...")
    
    # 加载分词器
    tokenizer = AutoTokenizer.from_pretrained(
        model_name_or_path,
        trust_remote_code=True,  # 允许执行远程代码（对于自定义模型）
    )
    
    # 加载模型
    model = AutoModelForCausalLM.from_pretrained(
        model_name_or_path,
        device_map="auto",  # 自动分配设备负载
        torch_dtype=torch.float16,  # 使用半精度以节省显存
        trust_remote_code=True,
    )
    
    # 配置填充token，用于批处理时的序列对齐
    if tokenizer.pad_token_id is None:
        if tokenizer.eos_token_id is not None:
            # 优先使用结束符作为填充符
            tokenizer.pad_token_id = tokenizer.eos_token_id
        else:
            # 如果没有结束符，使用ID 0作为填充符
            tokenizer.pad_token_id = 0

    # 设置模型为评估模式，禁用dropout等训练特性
    model.eval()

    return model, tokenizer


def parse_args():
    """
    解析命令行参数
    
    定义和解析程序运行所需的各种参数，包括模型路径、
    数据目录、输出目录等。
    
    Returns:
        argparse.Namespace: 解析后的命令行参数
    """
    parser = argparse.ArgumentParser(description="GSM8K数学推理能力评估工具")
    
    parser.add_argument(
        "--model_name_or_path",
        type=str,
        default="/dataset/llama2/llama-2-7b-hf",
        help="要评估的模型路径或HuggingFace模型名称",
    )
    parser.add_argument(
        "--data_root",
        type=str,
        default="./data",
        help="GSM8K数据集存储的根目录",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="随机种子，用于保证实验的可复现性",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default="./output",
        help="输出结果的存储目录，包含评估报告和详细结果",
    )
    parser.add_argument(
        "--load", 
        type=str, 
        default=None, 
        help="加载量化模型的路径（可选）"
    )

    args = parser.parse_args()
    return args


def generate(model, tokenizer, input_text, generate_kwargs):
    """
    使用模型生成文本回答
    
    这个函数将输入文本编码为token，使用模型生成回答，
    然后解码为可读文本。支持批处理。
    
    Args:
        model: 加载好的大语言模型
        tokenizer: 对应的分词器
        input_text (str): 输入的提示文本
        generate_kwargs (dict): 生成参数，如max_new_tokens、temperature等
        
    Returns:
        str or list: 生成的文本回答，单个或多个
    """
    # 对输入文本进行编码
    input_text = tokenizer(
        input_text,
        padding=False,  # 不填充（单个样本）
        add_special_tokens=True,  # 添加特殊token（如<BOS>、<EOS>）
        return_tensors="pt",  # 返回PyTorch张量
    )
    # 将输入移动到GPU
    input_ids = input_text.input_ids.cuda()
    attention_mask = input_text.attention_mask.cuda()

    # 使用模型生成回答
    output_ids = model.generate(
        input_ids=input_ids, 
        attention_mask=attention_mask, 
        **generate_kwargs  # 生成参数（最大长度、温度等）
    )
    
    # 解码生成的token为文本
    response = []
    for i in range(output_ids.shape[0]):
        response.append(
            tokenizer.decode(
                # 只解码新生成的部分（去除输入部分）
                output_ids[i][input_ids.shape[1] :],
                skip_special_tokens=True,  # 跳过特殊token
                ignore_tokenization_space=True,  # 忽略分词空格
            )
        )

    # 如果是批处理，返回列表；否则返回单个字符串
    if len(response) > 1:
        return response
    return response[0]


def main():
    """
    主函数：执行GSM8K数学推理能力评估的完整流程
    
    这个函数包含了整个评估流程：
    1. 解析命令行参数
    2. 设置随机种子
    3. 下载和加载GSM8K数据集
    4. 加载大语言模型
    5. 对每个问题进行推理和评估
    6. 生成评估报告
    """
    # ============ 初始化配置 ============
    args = parse_args()
    print(f"开始评估模型: {args.model_name_or_path}")
    print(f"输出目录: {args.output_dir}")
    
    # 设置随机种子以保证结果可复现
    seed_everything(args.seed)
    print(f"已设置随机种子: {args.seed}")

    # ============ 数据准备 ============
    test_filepath = os.path.join(args.data_root, "gsm8k_test.jsonl")
    if not os.path.exists(test_filepath):
        print("正在下载GSM8K测试数据集...")
        download_url(
            "https://raw.githubusercontent.com/openai/"
            "grade-school-math/2909d34ef28520753df82a2234c357259d254aa8/"
            "grade_school_math/data/test.jsonl",
            args.data_root,
        )
        # 重命名为gsm8k_test.jsonl以保持一致性
        os.rename(os.path.join(args.data_root, "test.jsonl"), test_filepath)
        print(f"GSM8K测试数据集已下载到: {test_filepath}")
    else:
        print(f"使用现有的GSM8K数据集: {test_filepath}")

    # 加载数据集（指定字段名映射）
    list_data_dict = load_jsonl(test_filepath, instruction="question", output="answer")
    print(f"已加载 {len(list_data_dict)} 个测试问题")

    # ============ 模型加载 ============
    model, tokenizer = load(args.model_name_or_path)
    print("模型加载完成")

    # 如果指定了量化模型路径，加载量化模型
    if args.load:
        print(f"正在加载量化模型: {args.load}")
        model_state = torch.load(args.load, map_location="cpu")
        model.load_state_dict(model_state, strict=False)
        model.half().cuda()  # 转换为半精度并移动到GPU
        print("量化模型加载完成")

    # ============ 模型评估 ============
    print(f"开始评估，使用 {N_SHOT}-shot Chain-of-Thought 推理")
    answers = []  # 存储每个问题的对错结果
    
    # 使用tqdm显示进度条
    for sample in tqdm(list_data_dict, desc="评估进度"):
        # 构建few-shot提示，包含示例和当前问题
        input_text = build_prompt(sample["instruction"], N_SHOT, COT_FLAG)
        
        # 设置文本生成参数
        generate_kwargs = dict(
            max_new_tokens=256,  # 最大新生成token数
            top_p=0.95,          # nucleus sampling参数
            temperature=0.8      # 温度参数，控制随机性
        )
        
        # 使用模型生成回答
        model_completion = generate(model, tokenizer, input_text, generate_kwargs)
        
        # 从模型输出中提取数值答案
        model_answer = clean_answer(model_completion)
        
        # 判断答案是否正确
        is_cor = is_correct(model_answer, sample["output"])
        answers.append(is_cor)
        
        # 调试模式下显示完整的输入提示
        if DEBUG:
            print(f"\n=== 完整输入提示 ===\n{input_text}\n")
            
        # 显示当前问题的详细信息
        print(
            f'\n问题: {sample["instruction"]}\n'
            f'标准答案: {extract_answer_from_output(sample["output"])}\n'
            f"模型答案: {model_answer}\n"
            f"模型完整输出: {model_completion}\n"
            f"答案正确性: {'✓ 正确' if is_cor else '✗ 错误'}\n"
        )

        # 实时显示统计信息
        current_accuracy = float(sum(answers)) / len(answers)
        print(
            f"已完成: {len(answers)}/{len(list_data_dict)}, "
            f"正确数: {sum(answers)}, "
            f"当前准确率: {current_accuracy:.4f} ({current_accuracy*100:.2f}%)\n"
            + "=" * 60
        )

    # ============ 保存评估结果 ============
    os.makedirs(args.output_dir, exist_ok=True)
    print(f"\n正在保存结果到: {args.output_dir}")

    # 保存每个问题的对错结果
    results_file = os.path.join(args.output_dir, "results.txt")
    with open(results_file, "w", encoding="utf-8") as f:
        for answer in answers:
            print(answer, file=f)
    print(f"详细结果已保存到: {results_file}")

    # 保存总体统计信息
    scores_file = os.path.join(args.output_dir, "scores.txt")
    final_accuracy = float(sum(answers)) / len(answers)
    with open(scores_file, "w", encoding="utf-8") as f:
        print(
            f"总问题数: {len(answers)}\n"
            f"正确问题数: {sum(answers)}\n"
            f"错误问题数: {len(answers) - sum(answers)}\n"
            f"准确率: {final_accuracy:.4f} ({final_accuracy*100:.2f}%)\n\n"
            f"评估参数:\n"
            f"- 模型: {args.model_name_or_path}\n"
            f"- Few-shot数量: {N_SHOT}\n"
            f"- Chain-of-Thought: {'\u542f\u7528' if COT_FLAG else '\u7981\u7528'}\n"
            f"- 随机种子: {args.seed}",
            file=f,
        )
    print(f"统计信息已保存到: {scores_file}")
    
    # 显示最终统计结果
    print(f"\n{'='*50}")
    print(f"评估完成！")
    print(f"最终准确率: {final_accuracy:.4f} ({final_accuracy*100:.2f}%)")
    print(f"正确/总数: {sum(answers)}/{len(answers)}")
    print(f"{'='*50}")


if __name__ == "__main__":
    # 程序入口点
    main()
