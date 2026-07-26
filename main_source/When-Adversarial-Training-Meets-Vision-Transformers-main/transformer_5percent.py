"""
Adapted from https://github.com/lukemelas/simple-bert
"""
 
import numpy as np
import math
import torch
from torch import nn
from torch import Tensor 
from torch.nn import functional as F
from torch.autograd import Function

important_neurons = torch.load("important_tiny_imagenet_robust_neurons_5percent.pth")


class SelectiveLinear(nn.Module):
    def __init__(self, in_dim, out_dim, important_idx, sub_dim):
        super().__init__()
        rows = torch.arange(sub_dim, dtype=torch.long)
        cols = torch.tensor(important_idx, dtype=torch.long)
        sparse_val = torch.ones(sub_dim)
        self.important_idx = torch.tensor(important_idx)
        self.base = nn.Linear(in_dim, out_dim)
        self.extra = nn.Parameter(torch.empty(in_dim, sub_dim))
        dense_map = torch.zeros(sub_dim, out_dim) 
        dense_map[rows, cols] = sparse_val
        self.register_buffer('map',dense_map)
        
    def reset_parameters(self):
        nn.Linear.reset_parameters(self)
        if hasattr(self, 'extra'):
            nn.init.zeros_(self.extra)
            
    def forward(self, x):

        out_base = self.base(x)
        out_extra = torch.matmul(x, self.extra)

        extra_out = torch.matmul(out_extra, self.map)  
        return out_base + extra_out
    
def split_last(x, shape):
    "split the last dimension to given shape"
    shape = list(shape)
    assert shape.count(-1) <= 1
    if -1 in shape:
        shape[shape.index(-1)] = int(x.size(-1) / -np.prod(shape))
    return x.view(*x.size()[:-1], *shape)


def merge_last(x, n_dims):
    "merge the last n_dims to a dimension"
    s = x.size()
    assert n_dims > 1 and n_dims < len(s)
    return x.view(*s[:-n_dims], -1)


class MultiHeadedSelfAttention(nn.Module):
    """Multi-Headed Dot Product Attention"""
    def __init__(self, dim, num_heads, dropout, i):
        super().__init__()

        self.proj_q = SelectiveLinear(dim, dim, important_idx=important_neurons[f"transformer.blocks.{i}.attn.proj_q"],sub_dim = 39)
        self.proj_k = SelectiveLinear(dim, dim, important_idx=important_neurons[f"transformer.blocks.{i}.attn.proj_k"],sub_dim = 39)
        self.proj_v = SelectiveLinear(dim, dim, important_idx=important_neurons[f"transformer.blocks.{i}.attn.proj_v"],sub_dim = 39)
        self.drop = nn.Dropout(dropout)
        self.n_heads = num_heads
        self.scores = None 

    def forward(self, x, mask):
        """
        x, q(query), k(key), v(value) : (B(batch_size), S(seq_len), D(dim))
        mask : (B(batch_size) x S(seq_len))
        * split D(dim) into (H(n_heads), W(width of head)) ; D = H * W
        """
        # (B, S, D) -proj-> (B, S, D) -split-> (B, S, H, W) -trans-> (B, H, S, W)
        q, k, v = self.proj_q(x), self.proj_k(x), self.proj_v(x)
        q, k, v = (split_last(x, (self.n_heads, -1)).transpose(1, 2) for x in [q, k, v])
        # (B, H, S, W) @ (B, H, W, S) -> (B, H, S, S) -softmax-> (B, H, S, S)
        scores = q @ k.transpose(-2, -1) / np.sqrt(k.size(-1))
        if mask is not None:
            mask = mask[:, None, None, :].float()
            scores -= 10000.0 * (1.0 - mask)
        scores = self.drop(F.softmax(scores, dim=-1))
        # (B, H, S, S) @ (B, H, S, W) -> (B, H, S, W) -trans-> (B, S, H, W)
        h = (scores @ v).transpose(1, 2).contiguous()
        # -merge-> (B, S, D)
        h = merge_last(h, 2)
        self.scores = scores
        return h


class PositionWiseFeedForward(nn.Module):
    """FeedForward Neural Networks for each position"""
    def __init__(self, dim, ff_dim, i):
        super().__init__()
        self.fc1 = SelectiveLinear(dim, ff_dim, important_idx=important_neurons[f"transformer.blocks.{i}.pwff.fc1"],sub_dim = 154)
        self.fc2 = SelectiveLinear(ff_dim, dim, important_idx=important_neurons[f"transformer.blocks.{i}.pwff.fc2"],sub_dim = 39)

    def forward(self, x):
        # (B, S, D) -> (B, S, D_ff) -> (B, S, D)
        return self.fc2(F.gelu(self.fc1(x)))


class Block(nn.Module):
    """Transformer Block"""
    def __init__(self, dim, num_heads, ff_dim, dropout, i):
        super().__init__()
        self.attn = MultiHeadedSelfAttention(dim, num_heads, dropout, i)
        self.proj = nn.Linear(dim, dim)
        self.norm1 = nn.LayerNorm(dim, eps=1e-6)
        self.pwff = PositionWiseFeedForward(dim, ff_dim, i)
        self.norm2 = nn.LayerNorm(dim, eps=1e-6)
        self.drop = nn.Dropout(dropout)

    def forward(self, x, mask):
        h = self.drop(self.proj(self.attn(self.norm1(x), mask)))
        x = x + h
        h = self.drop(self.pwff(self.norm2(x)))
        x = x + h
        return x


class Transformer(nn.Module):
    """Transformer with Self-Attentive Blocks"""
    def __init__(self, num_layers, dim, num_heads, ff_dim, dropout):
        super().__init__()
        self.blocks = nn.ModuleList()
        for i in range(num_layers):
            self.blocks.append(Block(dim, num_heads, ff_dim, dropout, i))

    def forward(self, x, mask=None):
        for block in self.blocks:
            x = block(x, mask)
        return x

                