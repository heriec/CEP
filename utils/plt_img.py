import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
import seaborn as sns
import numpy as np
from torch import nn

from ar import made

def pplot(model, func):
    for i, m in enumerate(model.modules()):
        if isinstance(m, made.MaskedLinear) and m != model.direct_io_layer:
            func((m.weight * m.mask).cpu().detach().numpy(), f'weight_orig_{i}_{m}.png')
        if isinstance(m, nn.Linear):
            func((m.weight).cpu().detach().numpy(), f'face_{i}_{m}.png')

# 创建 3D 图表
def plot_neuron_distribution(neurons, layer_name):
    plt.figure(figsize=(8, 6))
    plt.imshow(neurons, cmap='viridis', aspect='auto')
    plt.colorbar(label="Activation Value")
    plt.title(f"Neuron Distribution - {layer_name}")
    plt.xlabel("Column Index")
    plt.ylabel("Row Index")

    save_path = f"{layer_name}.png"
    plt.savefig(save_path)
    plt.close()