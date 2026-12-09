"""Memory measurements for compare_kv_cache.py --memory."""
import multiprocessing
from statistics import median
from time import sleep

import psutil
import torch

from src.model import generate_text_simple


@torch.inference_mode()
def _worker(pipe, model, prompt_ids, new_tokens, use_cache, inspect_kv):
    with pipe:
        torch.set_num_threads(8)
        model.eval()
        inputs = torch.tensor([prompt_ids], dtype=torch.long)
        context = model.pos_emb.num_embeddings
        # Touch the weights and initialize CPU kernels identically in both modes.
        generate_text_simple(model, inputs, 1, context)
        pipe.send("ready")
        pipe.recv()
        output = generate_text_simple(model, inputs, new_tokens, context, use_cache=use_cache)
        pipe.send("done")
        pipe.recv()  # Keep the worker alive until the parent stops sampling RSS.

        kv_bytes = 0
        if inspect_kv:
            # Measure returned KV storage after each step, outside the RSS interval.
            def observe_kv(module, args, result):
                nonlocal kv_bytes
                if isinstance(result, tuple):
                    storages = {}
                    for key, value in result[1]:
                        for tensor in (key, value):
                            storage = tensor.untyped_storage()
                            storages[storage.data_ptr()] = storage.nbytes()
                    kv_bytes = max(kv_bytes, sum(storages.values()))

            with model.register_forward_hook(observe_kv):
                generate_text_simple(model, inputs, new_tokens, context, use_cache=use_cache)
        pipe.send((output[0, len(prompt_ids):].tolist(), kv_bytes))


def _measure(model, prompt_ids, new_tokens, use_cache, inspect_kv):
    ctx = multiprocessing.get_context("spawn")
    parent, child = ctx.Pipe()
    worker = ctx.Process(target=_worker, args=(child, model, prompt_ids, new_tokens, use_cache, inspect_kv))
    worker.start()
    child.close()
    try:
        with parent:
            if parent.recv() != "ready":
                raise RuntimeError("Memory worker failed to initialize")
            process = psutil.Process(worker.pid)
            baseline = peak = process.memory_info().rss
            parent.send("generate")
            while not parent.poll():
                peak = max(peak, process.memory_info().rss)
                sleep(0.001)
            if parent.recv() != "done":
                raise RuntimeError("Memory worker did not finish generation")
            peak = max(peak, process.memory_info().rss)
            parent.send("finish")
            tokens, kv_bytes = parent.recv()
    finally:
        worker.join()
    if worker.exitcode:
        raise RuntimeError(f"Memory worker exited with status {worker.exitcode}")
    return baseline, peak, kv_bytes, tokens


def compare_memory(name, model, prompt_ids, new_tokens):
    model.zero_grad(set_to_none=True)
    samples = {False: [], True: []}
    cache_sizes = {}
    reference = None
    mib = 1024 ** 2
    for trial in range(3):
        for use_cache in ((False, True) if trial % 2 == 0 else (True, False)):
            baseline, peak, kv_bytes, tokens = _measure(model, prompt_ids, new_tokens, use_cache, trial == 0)
            if len(tokens) != new_tokens or (reference is not None and tokens != reference):
                raise ValueError(f"{name}: generated tokens differ")
            reference = tokens
            if trial == 0:
                cache_sizes[use_cache] = kv_bytes
            samples[use_cache].append((baseline, peak, peak - baseline))
            print(f"{name} pair={trial + 1} cache={use_cache} baseline={baseline / mib:.3f} "
                  f"peak={peak / mib:.3f} increase={(peak - baseline) / mib:.3f} MiB", flush=True)
    for mode, rows in samples.items():
        baseline, peak, increase = map(median, zip(*rows))
        print(f"{name} cache={mode} median baseline={baseline / mib:.3f} peak={peak / mib:.3f} "
              f"increase={increase / mib:.3f} MiB, retained KV={cache_sizes[mode] / 1024:g} KiB", flush=True)
