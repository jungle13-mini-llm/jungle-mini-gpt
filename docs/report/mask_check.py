import sys, torch
sys.path.insert(0, "src")
from attention import MultiHeadAttention
torch.manual_seed(0)
T, C = 4, 8
mha = MultiHeadAttention(C, C, T, dropout=0.0, num_heads=2).eval()
x = torch.randn(1, T, C)
x2 = x.clone(); x2[0, 3] = torch.randn(C) * 5          # 마지막(미래) token만 바꿈
with torch.no_grad():
    y, w = mha(x, return_attention_weights=True)
    y2, _ = mha(x2, return_attention_weights=True)
    yn, wn = mha(x, causal_mask=False, return_attention_weights=True)
    yn2, _ = mha(x2, causal_mask=False, return_attention_weights=True)
print("mask O head0 weights:\n", w[0, 0].numpy().round(2))
print("mask X head0 weights:\n", wn[0, 0].numpy().round(2))
print("upper triangle max (mask O):", w.triu(1).abs().max().item())
print("mask O: pos0-2 바뀜 최대", (y[0, :3] - y2[0, :3]).abs().max().item(), "| pos3", (y[0, 3] - y2[0, 3]).abs().max().item())
print("mask X: pos0-2 바뀜 최대", (yn[0, :3] - yn2[0, :3]).abs().max().item())
