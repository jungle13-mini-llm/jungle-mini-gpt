"""영화 리뷰 생성 실험용 KV 캐시 검증과 추론 보조 함수."""
import torch


def cache_prefix_length(past_key_values, blocks, batch_size):
    """모든 블록 통과의 K·V가 같은 과거 토큰 수를 담았는지 확인합니다."""
    if past_key_values is None:
        return 0
    if not isinstance(past_key_values, (list, tuple)) or len(past_key_values) != len(blocks):
        raise ValueError(f"KV cache must contain {len(blocks)} (key, value) pairs, one per block pass")

    past_length = None
    for index, (block, pair) in enumerate(zip(blocks, past_key_values), start=1):
        if not isinstance(pair, (list, tuple)) or len(pair) != 2:
            raise ValueError(f"KV cache at block pass {index} must contain a (key, value) pair")
        key, value = pair
        if not all(isinstance(t, torch.Tensor) and t.ndim == 4 for t in pair):
            raise ValueError(f"KV cache at block pass {index} requires K and V tensors with four dimensions")
        if past_length is None:
            past_length = key.size(2)
        expected = (batch_size, block.att.num_heads, past_length, block.att.head_dim)
        if key.shape != expected or value.shape != expected:
            raise ValueError(
                f"KV cache at block pass {index}: expected (batch, heads, past length, head dim) "
                f"{expected}, got K {tuple(key.shape)} and V {tuple(value.shape)}"
            )
    return past_length if past_length is not None else 0


@torch.no_grad()
def next_token_logits(model, idx, context_size, use_cache, past_key_values):
    """Return last-position scores and the KV pairs for this generation request."""
    if not use_cache or idx.size(1) > context_size:
        # A shifted window renumbers all learned absolute positions, invalidating every KV.
        logits = model(idx[:, -context_size:])
        return logits[:, -1, :], None
    inputs = idx if past_key_values is None else idx[:, -1:]
    logits, present = model(inputs, use_cache=True, past_key_values=past_key_values)
    return logits[:, -1, :], present


def generate_text_cached(model, idx, max_new_tokens, context_size):
    past_key_values = None
    for _ in range(max_new_tokens):
        logits, past_key_values = next_token_logits(model, idx, context_size, True, past_key_values)
        idx_next = logits.argmax(dim=-1, keepdim=True)
        idx = torch.cat((idx, idx_next), dim=1)
    return idx
