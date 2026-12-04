import os
import argparse
import json
import sys
import re
import string
from collections import Counter

import torch
import torch.distributed as dist
from torch.utils.data import DataLoader
import tiktoken
import bitsandbytes as bnb
import time, pynvml
import numpy as np

import qa_dataset

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from gpt.gpt import GPT
from transformer import utils

pynvml.nvmlInit()
h = pynvml.nvmlDeviceGetHandleByIndex(0)

def normalize_answer(s):
    s = s.lower()
    s = "".join(ch for ch in s if ch not in set(string.punctuation))
    s = re.sub(r"\b(a|an|the)\b", " ", s)
    return " ".join(s.split())


def compute_em(pred, truth):
    return int(normalize_answer(pred) == normalize_answer(truth))


def compute_f1(pred, truth):
    pred_tokens = normalize_answer(pred).split()
    truth_tokens = normalize_answer(truth).split()

    if len(pred_tokens) == 0 or len(truth_tokens) == 0:
        return int(pred_tokens == truth_tokens)

    common = Counter(pred_tokens) & Counter(truth_tokens)
    num_same = sum(common.values())

    if num_same == 0:
        return 0.0

    precision = num_same / len(pred_tokens)
    recall = num_same / len(truth_tokens)

    return 2 * precision * recall / (precision + recall)


def setup():
    dist.init_process_group(backend='nccl')
    torch.cuda.set_device(int(os.environ['LOCAL_RANK']))


def cleanup():
    dist.destroy_process_group()


def _load_qa_state_dict(path):
    """Load weights from a trusted training checkpoint without eagerly reading optimizer tensors."""
    checkpoint = torch.load(path, map_location="cpu", mmap=True, weights_only=False)
    state = checkpoint.get("model_state_dict", checkpoint)
    return {
        k.removeprefix("module."): v
        for k, v in state.items()
        if "attention_mask" not in k
    }


def gpu_stats():
    u = pynvml.nvmlDeviceGetUtilizationRates(h)
    return {
        "gpu_util_%": u.gpu,
        "mem_alloc_GB": torch.cuda.memory_allocated() / 1e9,
        "mem_peak_GB": torch.cuda.max_memory_allocated() / 1e9,
        "mem_reserved_GB": torch.cuda.max_memory_reserved() / 1e9,
        "power_W": pynvml.nvmlDeviceGetPowerUsage(h) / 1000,
        "temp_C": pynvml.nvmlDeviceGetTemperature(h, pynvml.NVML_TEMPERATURE_GPU),
    }


def run_test(config, device, local_rank):
    """Single-GPU autoregressive QA evaluation; launch with torchrun --nproc_per_node=1."""

    seq_len = config["seq_len"]
    vocab_len = qa_dataset.get_vocab_len()
    gpt_path = config["last_ckpt_path"]
    eot_token = tiktoken.get_encoding("gpt2").eot_token
    encoding = tiktoken.get_encoding("gpt2")
    kvcache_enabled = config.get('kvcache_enabled', True)
    kvcache_implementation = config.get('kvcache_implementation', "dynamic")

    checkpoints = [
        ("./lora_weights_32.pt", 32),
        # ("./lora_weights_8.pt", 8),
        # ("./lora_weights_16.pt", 16),
        # ("./qlora_weights_32.pt", 32),
        # ("./qlora_weights_8.pt", 8),
        # ("./qlora_weights_16.pt", 16),
        # ("./best_model_nxl9_frozen_8.pt", 0),
        # ("./best_model_nxl9_frozen_16.pt", 0),
    ]

    results = []
    for kvcache_enabled in [True, False]:
        for kvcache_implementation in ['static', 'dynamic']:
            if not kvcache_enabled and kvcache_implementation == 'dynamic':
                continue  # identical to static when the cache is off

            for use_compile in [True, False]:
                for ckpt_path, lora_rank in checkpoints:
                    test_dataset = qa_dataset.QADataset(
                        data_dir=config["data_dir"], split="test",
                        batch_size=1, seq_len=seq_len, rank=0, world_size=1,
                    )
                    test_loader = DataLoader(test_dataset, batch_size=1, num_workers=0)
                    max_new_tokens = int(config.get("test_max_new_tokens", 150))
                    test_limit = config.get("test_limit")
                    if not os.path.isfile(ckpt_path):
                        print(f"SKIP missing checkpoint: {ckpt_path}", flush=True)
                        continue
            
                    print(f"\nEvaluating {ckpt_path} (rank {lora_rank})", flush=True)
                    model = GPT(
                        dictionary_length=vocab_len,
                        seq_len=seq_len,
                        num_layers=config["num_layers"],
                        embed_dim=config["embed_dim"],
                        num_heads=config["num_heads"],
                        use_checkpointing=False,
                        use_flash=config["use_flash"],
                        lora_rank=lora_rank,
                        kvcache_enabled=kvcache_enabled,
                        kvcache_implementation=kvcache_implementation,
                    )
                    ttfts, decode_tps, peak_gb = [], [], []
            
                    if lora_rank == 0:
                        missing, unexpected = model.load_state_dict(
                            _load_qa_state_dict(ckpt_path), strict=False
                        )
                        if missing or unexpected:
                            raise RuntimeError(
                                f"Full fine-tune checkpoint mismatch: missing={missing}, "
                                f"unexpected={unexpected}"
                            )
            
                    else:
                        expected_adapters = {
                            name for name, _ in model.named_parameters()
                            if name.rsplit(".", 1)[-1] in {"Aq", "Bq", "Ak", "Bk", "Av", "Bv"}
                        }
            
                        missing, unexpected = model.load_state_dict(
                            _load_qa_state_dict(gpt_path), strict=False
                        )
            
                        if 'qlora' in ckpt_path:
                            utils.replace_with_4bit(model.transformer)
                            model.requires_grad_(False)
                            model = model.to(device)
            
                        if set(missing) != expected_adapters or unexpected:
                            raise RuntimeError(
                                f"Pretrained checkpoint mismatch: missing={missing}, "
                                f"unexpected={unexpected}"
                            )
            
                        adapter_weights = _load_qa_state_dict(ckpt_path)
            
                        if set(adapter_weights) != expected_adapters:
                            raise RuntimeError(
                                f"Adapter mismatch: expected {len(expected_adapters)} keys; "
                                f"found {len(adapter_weights)}. "
                                f"Missing={sorted(expected_adapters - set(adapter_weights))[:10]}, "
                                f"unexpected={sorted(set(adapter_weights) - expected_adapters)[:10]}"
                            )
            
                        model.load_state_dict(adapter_weights, strict=False)
            
                        # Merge the FP32 LoRA update into the pretrained attention projections once.
                        model.apply_lora()
            
                    model = model.to(device).eval()
                    if use_compile:
                        torch._dynamo.reset()   # clear cache from the previous checkpoint's model
                        model = torch.compile(model, dynamic=True)
            
                    em_sum = f1_sum = count = 0
                    answerable_count = no_answer_count = 0
                    answerable_em = answerable_f1 = no_answer_em = no_answer_f1 = 0.0
                    truncated_prompts = 0
            
                    warmup = 3 if use_compile else 1
                    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.float16):
                        for idx, (prompt, ground_truth) in enumerate(test_loader):
                            if test_limit is not None and idx >= int(test_limit):
                                break
            
                            final_answer = x = prompt.to(device=device, dtype=torch.long)
                            prompt_len = x.size(1)
                            if prompt_len > seq_len:
                                truncated_prompts += 1
            
            
                            torch.cuda.reset_peak_memory_stats()
                            torch.cuda.synchronize()
                            t0 = time.perf_counter()
                            ttft = None
                            for generated_token_id in range(max_new_tokens):
                                context = x[:, -seq_len:]
                                T = prompt_len + generated_token_id
                                if generated_token_id == 0 or not kvcache_enabled:
                                    causal_mask = torch.ones(
                                        (1, 1, T, T), device=device, dtype=torch.bool
                                    ).tril()
            
                                else:
                                    # dummy
                                    causal_mask = torch.ones(
                                        (1, 1, 1, 1), device=device, dtype=torch.bool
                                    )
            
                                logits = model(context, causal_mask, current_seq_len_=T)
            
                                next_token = torch.argmax(logits[:, -1, :], dim=-1, keepdim=True)
                                final_answer = torch.cat((final_answer, next_token), dim=1)
                                x = final_answer.clone() if not kvcache_enabled else next_token
                            
                                if generated_token_id == 0:
                                    torch.cuda.synchronize()
                                    ttft = time.perf_counter() - t0
                            
                                # if next_token.item() == eot_token:
                                #     break
            
                            torch.cuda.synchronize()
                            total = time.perf_counter() - t0
                            n_gen = generated_token_id + 1
                            if idx >= warmup:
                                ttfts.append(ttft)
                                if n_gen > 1:
                                    decode_tps.append((n_gen - 1) / (total - ttft))
                                peak_gb.append(torch.cuda.max_memory_allocated() / 1e9)
            
                            model.clean_kvcache()
                            prediction_ids = final_answer[0, prompt_len:].tolist()
                            reference_ids = ground_truth[0].tolist()
                            if eot_token in prediction_ids:
                                prediction_ids = prediction_ids[:prediction_ids.index(eot_token)]
            
                            if eot_token in reference_ids:
                                reference_ids = reference_ids[:reference_ids.index(eot_token)]
            
                            prediction = encoding.decode(prediction_ids)
                            reference = encoding.decode(reference_ids)
                            em = compute_em(prediction, reference)
                            f1 = compute_f1(prediction, reference)
                            em_sum += em
                            f1_sum += f1
                            count += 1
            
                            if normalize_answer(reference):
                                answerable_count += 1
                                answerable_em += em
                                answerable_f1 += f1
                            else:
                                no_answer_count += 1
                                no_answer_em += em
                                no_answer_f1 += f1
            
                            if count == 1 or count % 200 == 0:
                                print(f"{ckpt_path}: {count} examples, running EM={100*em_sum/count:.2f}, "
                                      f"F1={100*f1_sum/count:.2f}", flush=True)
            
                    summary = {
                        "checkpoint": ckpt_path,
                        "lora_rank": lora_rank,
                        "examples": count,
                        "em": 100 * em_sum / max(1, count),
                        "f1": 100 * f1_sum / max(1, count),
                        "answerable_examples": answerable_count,
                        "answerable_em": 100 * answerable_em / max(1, answerable_count),
                        "answerable_f1": 100 * answerable_f1 / max(1, answerable_count),
                        "unanswerable_examples": no_answer_count,
                        "unanswerable_em": 100 * no_answer_em / max(1, no_answer_count),
                        "unanswerable_f1": 100 * no_answer_f1 / max(1, no_answer_count),
                        "prompts_longer_than_context": truncated_prompts,
                        "gpu_stats_end": gpu_stats(),
                        "kvcache_enabled": kvcache_enabled,
                        "kvcache_impl": kvcache_implementation,
                        "compiled": use_compile,
                        "ttft_ms_p50": 1000 * np.percentile(ttfts, 50) if ttfts else None,
                        "ttft_ms_p95": 1000 * np.percentile(ttfts, 95) if ttfts else None,
                        "decode_tok_s_p50": np.percentile(decode_tps, 50) if decode_tps else None,
                        "peak_mem_GB_max": max(peak_gb) if peak_gb else None,
                    }
                    print(json.dumps(summary, indent=2), flush=True)
                    results.append(summary)
                    with open("qa_inference_results.json", "w") as f:
                        json.dump(results, f, indent=2)
                    del model
                    torch.cuda.empty_cache()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    parser.add_argument("--config", type=str, required=True)
    args = parser.parse_args()

    setup()

    print('file = ', args.config)
    with open(args.config, "r") as f:
        config = json.load(f)

    local_rank = int(os.environ["LOCAL_RANK"])
    device = torch.device(f"cuda:{local_rank}")
    run_test(config, device, local_rank)

    cleanup()
