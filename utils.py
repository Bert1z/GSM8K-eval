#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
GSM8K评估工具的实用函数模块

这个模块提供了GSM8K数学推理能力评估所需的核心实用函数，主要包括：
1. 网络文件下载功能 - 自动下载GSM8K数据集
2. JSONL数据加载功能 - 解析和处理GSM8K格式的数据文件

这些函数被设计为通用工具，可以处理各种机器学习数据集的下载和加载任务。

Author: GSM8K-eval
Reference: https://github.com/pyg-team/pytorch_geometric (download_url函数参考)
"""

import copy
import os
import ssl
import urllib.request

import os.path as osp
import gzip
import json


def download_url(url: str, folder="folder"):
    """
    从指定URL下载文件到本地文件夹
    
    这个函数会自动从给定的URL下载文件，并保存到指定的本地文件夹中。
    如果文件已经存在，则跳过下载过程。支持HTTPS连接，会自动处理SSL证书验证。
    
    主要用于下载GSM8K数据集文件，但也可以用于下载其他网络资源。
    
    Args:
        url (str): 要下载的文件的完整URL地址
        folder (str, optional): 保存文件的目标文件夹路径，默认为"folder"
        
    Returns:
        str: 下载后的本地文件完整路径
        
    Example:
        >>> file_path = download_url(
        ...     "https://example.com/data.jsonl",
        ...     "./data"
        ... )
        >>> print(file_path)  # ./data/data.jsonl
        
    Note:
        - 如果目标文件夹不存在，会自动创建
        - 如果文件已存在，会跳过下载并使用现有文件
        - 使用未验证的SSL上下文以避免证书问题
    """
    
    # 从URL中提取文件名（URL的最后一个斜杠后的部分）
    file = url.rpartition("/")[2]
    # 处理URL参数：如果文件名以"?"开头，保持原样；否则去除"?"及其后的参数
    file = file if file[0] == "?" else file.split("?")[0]
    
    # 构建完整的本地文件路径
    path = osp.join(folder, file)
    
    # 检查文件是否已经存在，如果存在则跳过下载
    if osp.exists(path):
        print(f"文件 {file} 已存在，使用现有文件。")
        return path

    print(f"正在下载: {url}")
    
    # 确保目标文件夹存在，如果不存在则创建
    os.makedirs(folder, exist_ok=True)
    
    # 创建未验证的SSL上下文，避免HTTPS证书验证问题
    ctx = ssl._create_unverified_context()
    
    # 使用urllib下载文件内容
    data = urllib.request.urlopen(url, context=ctx)
    
    # 将下载的内容写入本地文件
    with open(path, "wb") as f:
        f.write(data.read())
    
    print(f"下载完成: {path}")
    return path


def load_jsonl(
    file_path,
    instruction="instruction",
    input="input", 
    output="output",
    category="category",
    is_gzip=False,
):
    """
    加载JSONL格式的数据文件
    
    JSONL (JSON Lines) 是一种常见的数据格式，每行包含一个JSON对象。
    这个函数可以解析JSONL文件并提取指定字段，支持字段名映射和压缩文件读取。
    
    主要用于加载GSM8K数据集，但也可以处理其他符合JSONL格式的机器学习数据集。
    
    Args:
        file_path (str): JSONL文件的路径
        instruction (str, optional): 指令/问题字段的键名，默认为"instruction"
        input (str, optional): 输入字段的键名，默认为"input" 
        output (str, optional): 输出/答案字段的键名，默认为"output"
        category (str, optional): 类别字段的键名，默认为"category"
        is_gzip (bool, optional): 是否为gzip压缩文件，默认为False
        
    Returns:
        list: 包含所有数据项的列表，每个项目都是一个字典，包含以下键：
            - instruction: 问题或指令内容
            - input: 输入内容（可能为None）
            - output: 期望输出或答案
            - category: 数据类别（可能为None）
            
    Example:
        >>> data = load_jsonl(
        ...     "gsm8k_test.jsonl",
        ...     instruction="question",
        ...     output="answer"
        ... )
        >>> print(len(data))  # 1319 (GSM8K测试集大小)
        >>> print(data[0].keys())  # dict_keys(['instruction', 'input', 'output', 'category'])
        
    Note:
        - 支持字段名灵活映射，适应不同数据集的字段命名
        - 如果某个字段在原始数据中不存在，对应值会设为None
        - 支持读取gzip压缩的JSONL文件
        - 每行必须是有效的JSON格式，否则会抛出解析异常
    """
    
    # 初始化数据列表
    list_data_dict = []
    
    # 根据是否为压缩文件选择合适的打开函数
    open_func = open if not is_gzip else gzip.open
    print(f"正在加载数据文件: {file_path}")
    
    # 逐行读取JSONL文件
    with open_func(file_path, "r", encoding="utf-8") as f:
        for line_num, line in enumerate(f, 1):
            try:
                # 解析每行的JSON数据
                item = json.loads(line.strip())
                
                # 创建标准化的数据项，支持字段名映射
                new_item = dict(
                    # 如果指定字段存在则提取，否则设为None
                    instruction=item.get(instruction, None),
                    input=item.get(input, None), 
                    output=item.get(output, None),
                    category=item.get(category, None),
                )
                
                # 将处理后的数据项添加到列表中
                list_data_dict.append(new_item)
                
            except json.JSONDecodeError as e:
                print(f"警告: 第{line_num}行JSON解析失败: {e}")
                print(f"问题行内容: {line.strip()}")
                continue  # 跳过无效行，继续处理后续数据
            except Exception as e:
                print(f"警告: 第{line_num}行处理失败: {e}")
                continue
    
    print(f"数据加载完成，共加载 {len(list_data_dict)} 条记录")
    return list_data_dict
