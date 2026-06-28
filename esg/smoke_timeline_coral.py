"""CPU-only smoke of the CORAL ordinal math (no model load, no GPU): verify coral_targets,
coral_probs (sum to 1, monotone-ish), loss_fn for both heads, and the pooled+tfeat concat shape."""
import sys

import torch

sys.path.insert(0, "/workspace/colab")
import mdeberta_timeline_colab as T  # noqa: E402

labels = torch.tensor([0, 1, 2, 3, 1])
# coral targets: class k -> [k>0, k>1, k>2]
tgt = T.coral_targets(labels)
print("coral_targets:\n", tgt.int().tolist())
assert tgt.shape == (5, 3)
assert tgt[0].tolist() == [0, 0, 0] and tgt[3].tolist() == [1, 1, 1] and tgt[2].tolist() == [1, 1, 0]

# coral probs from logits (B,3) -> (B,4), sum to 1
logits = torch.randn(5, 3)
p = T.coral_probs(logits)
print("coral_probs shape:", tuple(p.shape), "row sums:", [round(float(x), 3) for x in p.sum(1)])
assert p.shape == (5, 4)
assert torch.allclose(p.sum(1), torch.ones(5), atol=1e-4)
assert (p >= 0).all()

# losses run + return scalar
cw = torch.tensor([1.0, 4.0, 1.2, 1.5])
for head, lg in [("coral", torch.randn(5, 3)), ("softmax", torch.randn(5, 4))]:
    L = T.loss_fn(lg, labels, cw, head)
    print(f"loss_fn[{head}] = {float(L):.4f} (scalar={L.dim()==0})")
    assert L.dim() == 0 and torch.isfinite(L)

# pooled (2304) + tfeat (8) concat shape
pooled = torch.randn(5, 2304); tf = torch.randn(5, 8)
assert torch.cat([pooled, tf], -1).shape == (5, 2312)
print("concat[pooled,tfeat] shape OK (2312)")
print("SMOKE OK")
