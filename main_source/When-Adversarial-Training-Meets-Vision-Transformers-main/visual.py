import torch
import numpy as np
import matplotlib.pyplot as plt

grad_dict = torch.load(
    "ablation./log_cifar_vit_base_patch16_224_AT_warmup_/seed42_load/weight_decay_0.000100/drop_rate_1.000000/nw_20.000000/accumulated_gradients.pth",
    map_location="cpu"
)

all_grads = []
current_idx = 0

num_layers = 12

for layer in range(num_layers):
    base = f"transformer.blocks.{layer}"

    names = [
        f"{base}.attn.proj_q.weight",
        f"{base}.attn.proj_k.weight",
        f"{base}.attn.proj_v.weight",
        f"{base}.pwff.fc1.weight",
        f"{base}.pwff.fc2.weight",
    ]

    for name in names:
        grad = grad_dict[name].abs().flatten()
        grad_min = grad.min()
        grad_max = grad.max()
        if grad_max > grad_min:
            grad = (grad - grad_min) / (grad_max - grad_min)
        else:
            grad = grad - grad_min
        
        print(grad)
        all_grads.append(grad.numpy())

y = np.concatenate(all_grads)
x = np.arange(len(y))

plt.figure(figsize=(22, 4))
plt.scatter(x, y, s=1, alpha=0.5)

plt.xlabel("Parameter Index", fontsize=14)
plt.ylabel("Normalized Mean Absolute Gradient", fontsize=14)
plt.ylim(0, 1.05)

plt.tight_layout()
plt.savefig("vit_grad_scatter.png",format = 'png', )
