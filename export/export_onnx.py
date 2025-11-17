"""_summary_
qwen2 modeling_qwen2.py download: https://github.com/huggingface/transformers/blob/v4.37.0/src/transformers/models/qwen2/modeling_qwen2.py
"""

import os
import json
import sys
from typing import List
import torch
import torch.nn as nn
import shutil
# from transformers import AutoModel, Qwen2Config
from transformers.models.qwen3 import Qwen3Config
from modeling_qwen3 import Qwen3ForCausalLM

import onnx
import io
import argparse


now_dir = os.path.dirname(os.path.abspath(__file__))
project_dir = os.path.dirname(now_dir)
output_dir = os.path.join(project_dir, "output")
if not os.path.exists(output_dir):
    os.mkdir(output_dir)
onnx_model_dir = os.path.join(output_dir, "onnx")
if not os.path.exists(onnx_model_dir):
    os.mkdir(onnx_model_dir)
if len(os.listdir(onnx_model_dir)) > 0:
    print("found some file in {}, will clear it".format(onnx_model_dir))
    for temp_file in os.listdir(onnx_model_dir):
        temp_path = os.path.join(onnx_model_dir, temp_file)
        os.remove(temp_path)


def parser_arguments():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--device_str",
        type=str,
        choices=["npu", "cuda", "cpu"],
        help="support npu, cuda, cpu",
        default="cpu",
    )
    parser.add_argument(
        "--dtype" ,
        type=str,
        help="support float16/float32, if use CPU, only support fp32",
        choices=["float16", "float32"],
        default="float32",
    )
    parser.add_argument(
        '--hf_model_dir',
        type=str,
        help="model and tokenizer path, only support huggingface model",
        default=os.path.join(project_dir, "download", "Qwen3-0.6B")
    )
    parser.add_argument(
        "--onnx_model_path",
        help="output onnx path",
        type=str,
        default=os.path.join(onnx_model_dir, "qwen3_0.6b.onnx")
    )
    parser.add_argument(
        "--kv_cache_length",
        help="kv-cache length",
        type=int,
        default=2048,
    )
    return parser.parse_args()


def export_onnx(
    device_str,
    dtype: str,
    hf_model_dir: str,
    onnx_model_path: str,
    kv_cache_length: int,
    num_hidden_layers: int,
    num_key_value_heads: int,
    per_head_dim: int,
):
    if device_str == "npu":
        import torch_npu
    if dtype == "float16":
        assert device_str.lower() != "cpu", print("cpu not support fp16")
        torch_dtype = torch.float16
    elif dtype == "float32":
        torch_dtype = torch.float32
    else:
        raise Exception("unsupport dtype")

    device = torch.device(device_str)

    # Wrap the HF model so that ONNX export only sees tensor outputs (logits).
    # The original Qwen3 forward returns a `CausalLMOutputWithPast` object that
    # includes a `past_key_values` field of type `DynamicCache`, which ONNX
    # tracing cannot handle as an output.
    class Qwen3OnnxWrapper(nn.Module):
        def __init__(self, hf_model: nn.Module):
            super().__init__()
            self.hf_model = hf_model

        def forward(self, input_ids, attention_mask=None, position_ids=None):
            outputs = self.hf_model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                position_ids=position_ids,
                use_cache=False,
                output_attentions=False,
                output_hidden_states=False,
            )
            return outputs.logits

    base_model = Qwen3ForCausalLM.from_pretrained(
        hf_model_dir,
        torch_dtype=torch_dtype,
        trust_remote_code=True
    ).to(device)
    model = Qwen3OnnxWrapper(base_model)
    # Qwen3 使用了新的 `Cache` 抽象，不再直接接受 tensor 形式的 `past_key_values`。
    # 这里先关闭量化配置，并导出一个“无显式 KV cache 输入/输出”的简化 ONNX，
    # 这样可以绕过 `past_key_values` 类型检查错误，先保证导出成功。
    quantize_cfg = {}
    input_names = [
        "input_ids",
        "attention_mask",
        "position_ids",
    ]
    output_names = ["logits"]
    dynamic_axes = {
        "input_ids": {0: "batch_size", 1: "seq_length"},
        "attention_mask": {0: "batch_size", 1: "seq_length + kv_len"},
        "position_ids": {0: "batch_size", 1: "seq_length"},
    }
    batch_size = 1
    seq_len = 1
    all_len = seq_len + kv_cache_length

    input_ids = torch.zeros((batch_size, seq_len), dtype=torch.long, device=device)
    attention_mask = torch.zeros((batch_size, all_len), dtype=torch.long, device=device)
    position_ids = torch.zeros((batch_size, seq_len), dtype=torch.long, device=device)
    # 不再手动构造 tensor 形式的 past_key_values，让模型内部按 Cache 逻辑处理（默认为 None）
    input_args = (
        input_ids,
        attention_mask,
        position_ids,
    )
    model.eval()
    with torch.no_grad():
        # from quantize import quantize
        # quantize(model, cfg=quantize_cfg)
        # print(model)
        torch.onnx.export(
            model,
            f=onnx_model_path,
            args=input_args,
            input_names=input_names,
            output_names=output_names,
            dynamic_axes=dynamic_axes,
            do_constant_folding=False,
            opset_version=14,
            export_params=True
        )


if __name__ == "__main__":
    args = parser_arguments()
    # model_config = Qwen2Config.from_pretrained(args.hf_model_dir)
    # copy modeling_qwen2.py to model dir
    src_file_path = os.path.join(now_dir, "modeling_qwen3.py")
    target_file_path = os.path.join(args.hf_model_dir, "modeling_qwen3.py")
    shutil.copy(src_file_path, target_file_path)
    # print(model_config)
    config_json = os.path.join(args.hf_model_dir, "config.json")
    with open(config_json, "rt", encoding="utf-8") as f:
        model_config = json.load(f)
    model_config["auto_map"] = {
        "AutoModel": "modeling_qwen3.Qwen3ForCausalLM",
        "AutoModelForCausalLM": "modeling_qwen3.Qwen3ForCausalLM",
        "AutoModelForSeq2SeqLM": "modeling_qwen3.Qwen3ForCausalLM",
        "AutoModelForSequenceClassification": "modeling_qwen3.Qwen3ForSequenceClassification"
    }
    with open(config_json, "wt", encoding="utf-8") as f:
        json.dump(model_config, f, indent=4)
    test_model_config = Qwen3Config.from_pretrained(args.hf_model_dir)
    # print(test_model_config)
    test_model_config.torch_dtype = "float16"
    test_model_config.save_pretrained(args.hf_model_dir)
    num_hidden_layers = test_model_config.num_hidden_layers
    num_attention_heads = test_model_config.num_attention_heads
    num_key_value_heads = test_model_config.num_key_value_heads
    hidden_size = test_model_config.hidden_size
    per_head_dim = hidden_size // num_attention_heads
    print("new model config save ok in ", args.hf_model_dir)
    print("begin export onnx")
    export_onnx(
        device_str=args.device_str,
        dtype=args.dtype,
        hf_model_dir=args.hf_model_dir,
        onnx_model_path=args.onnx_model_path,
        kv_cache_length=args.kv_cache_length,
        num_hidden_layers=num_hidden_layers,
        num_key_value_heads=num_key_value_heads,
        per_head_dim=per_head_dim
    )
