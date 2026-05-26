

import torch
import warnings
from sklearn import metrics
import scipy
import os
import matplotlib.pyplot as plt
import torch.nn.functional as F
from torch_geometric.data import Dataset, DataLoader
import pickle
import numpy as np
from torch_geometric.nn import MessagePassing, global_add_pool
from torch_geometric.nn import AttentiveFP, Linear, MLP, aggr
import random
from torch_scatter import scatter_sum, scatter_max
from sklearn.linear_model import LinearRegression
from scipy.stats import spearmanr
import csv
import torch.nn as nn
# 导入FastKAN相关模块
from kan.fastkan import FastKANLayer
# Swin Transformer
from Swin_Transformer.model20 import swin_smaller_patch4_window5_1

# ====================== 参数设置（核心修改：输出路径结构）====================== #
k = 5
seed = 100
batch_size = 16
num_epochs = 70

# 图像尺寸配置
IMG_SIZE_LIST = [20]
# 根输出路径（用户指定）
ROOT_OUTPUT_DIR = "/opt/data/private/two/outputs20"
# 尺寸-子目录映射
SIZE_TO_SUBDIR = {
    20: "20graph"
}

# 设备设置
torch.manual_seed(seed)
torch.cuda.manual_seed(seed)
np.random.seed(seed)
random.seed(seed)
torch.backends.cudnn.deterministic = True
device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')

# ---------------------- 边类型感知的AttentiveFP模块 ---------------------- #
class EdgeAwareAttentiveFP(MessagePassing):
    def __init__(self, hidden_channels, edge_dim, num_layers=3, num_timesteps=3):
        super().__init__(aggr='add', flow='source_to_target')
        self.hidden_channels = hidden_channels
        self.edge_dim = edge_dim
        self.num_layers = num_layers
        self.num_timesteps = num_timesteps

        self.node_encoder = Linear(-1, hidden_channels)
        self.edge_encoder = MLP([edge_dim, hidden_channels//2, hidden_channels], dropout=0.1)

        self.convs = nn.ModuleList()
        for _ in range(num_layers):
            self.convs.append(nn.Sequential(
                Linear(3 * hidden_channels, hidden_channels),
                nn.ReLU(),
                Linear(hidden_channels, hidden_channels)
            ))

        self.att = Linear(3 * hidden_channels, 1)

        self.timestep_lins = nn.ModuleList()
        for _ in range(num_timesteps - 1):
            self.timestep_lins.append(Linear(hidden_channels, hidden_channels))

        self.out_proj = Linear(hidden_channels, hidden_channels)

    def forward(self, x, edge_index, edge_attr, batch):
        x = self.node_encoder(x)
        edge_emb = self.edge_encoder(edge_attr)

        for conv in self.convs:
            x = x + F.relu(self.propagate(edge_index, x=x, edge_emb=edge_emb, conv=conv))

        xs = [x]
        for lin in self.timestep_lins:
            x = F.relu(lin(x) + self.propagate(edge_index, x=x, edge_emb=edge_emb, conv=self.convs[-1]))
            xs.append(x)
        x = torch.mean(torch.stack(xs, dim=0), dim=0)

        x = self.out_proj(x)
        return global_add_pool(x, batch)

    def message(self, x_i, x_j, edge_emb, conv):
        att_input = torch.cat([x_i, x_j, edge_emb], dim=-1)
        alpha = F.softmax(self.att(att_input), dim=0)

        message = torch.cat([x_j, edge_emb, x_i], dim=-1)
        message = conv(message)
        return alpha * message


# 边权重提取器
class ExtractorMLP(nn.Module):
    def __init__(self, in_dim, bias=True):
        super().__init__()
        self.feature_extractor = nn.Sequential(
            nn.Linear(in_dim, in_dim*2, bias), 
            nn.ReLU(), 
            nn.Dropout(0.1),
            nn.Linear(in_dim*2, 1, bias)
        )

    def forward(self, emb):
        return self.feature_extractor(emb)


# ---------------------- 多模态注意力模块 ---------------------- #
class MultiModalAttention(nn.Module):
    def __init__(self, in_channels, hidden_channels, out_channels, edge_dim):
        super().__init__()
        self.node_att = EdgeAwareAttentiveFP(
            hidden_channels=hidden_channels,
            edge_dim=edge_dim,
            num_layers=3,
            num_timesteps=3
        )
        self.final_proj = Linear(hidden_channels, out_channels)

    def forward(self, x, edge_index, edge_attr, batch):
        graph_feat = self.node_att(x, edge_index, edge_attr, batch)
        return self.final_proj(graph_feat)

