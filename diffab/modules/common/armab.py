import random

import torch
import torch.nn as nn
import torch.nn.functional as F


class HashDictLoader:
    """
    key → set(values)
    支持自动去重、查询、与获取同类与异类混合样本。
    """

    def __init__(self):
        self.hash_dict = {}

    def load(self, tsv_path="./data/processed/cluster_result_cluster.tsv"):
        self.hash_dict.clear()
        with open(tsv_path, "r") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue

                key, value = line.split("\t")
                if key not in self.hash_dict:
                    self.hash_dict[key] = set()
                self.hash_dict[key].add(value)

        print(f"[INFO] Loaded {len(self.hash_dict)} keys.")

    def query(self, key: str):
        if key not in self.hash_dict:
            return []
        return list(self.hash_dict[key])

    def find_keys_by_value(self, value: str):
        result = []
        for key, val_set in self.hash_dict.items():
            if value in val_set:
                return value
        assert 0

    def get_mixed_values(self, value: str, n: int, m: int):
        """
        获取 n 个同类 value（不够则全取），以及 m-n 个其它类随机 value
        返回 list（去重）。
        """
        key = self.find_keys_by_value(value)

        if key not in self.hash_dict:
            return []

        # 1) 同类 values
        same_class = list(self.hash_dict[key])
        same_class.remove(value)
        random.shuffle(same_class)
        same_pick = same_class[:n]

        # 2) 其它类 values
        num_other_needed = max(0, m - len(same_pick))
        other_pick = []

        if num_other_needed > 0:
            other_keys = list(self.hash_dict.keys())
            other_keys.remove(key)

            selected_keys = random.sample(other_keys, min(num_other_needed, len(other_keys)))
            combined_values = []
            for k in selected_keys:
                combined_values.extend(list(self.hash_dict[k]))

            # 排除已经选的 same_pick
            combined_values = list(set(combined_values) - set(same_pick))
            random.shuffle(combined_values)

            # 随机选取 num_other_needed 个 value
            other_pick = combined_values[:num_other_needed]

        result = same_pick + other_pick
        return result

    def __contains__(self, key):
        return key in self.hash_dict

    def __len__(self):
        return len(self.hash_dict)

    def __repr__(self):
        return f"HashDictLoader(keys={len(self.hash_dict)})"


class CDRseqEmbedding(nn.Module):
    """
    将 CDR 的随机序列(N, n, L) -> (N, n, L, cdr_feat_dim)
    """

    def __init__(self, aa_types=20, pad_id=None, cdr_feat_dim=128):
        super().__init__()
        vocab_size = aa_types + 2

        self.pad_id = aa_types + 1 if pad_id is None else pad_id

        self.embedding = nn.Embedding(
            num_embeddings=vocab_size,
            embedding_dim=cdr_feat_dim,
            padding_idx=self.pad_id  # padding 位置 embedding 会自动是 0
        )

    def forward(self, seq):
        """
        seq: (N, n, L) 序列，范围 1~20，padding=21
        return: (N, n, L, cdr_feat_dim)
        """
        emb = self.embedding(seq)  # (N, n, L, dim)
        return emb

class CDRConvEmbedding(nn.Module):
    """
    CDR 随机序列:
    (N, n, L) -> (N, n, L, cdr_feat_dim)
    """

    def __init__(
        self,
        aa_types=20,
        pad_id=None,
        cdr_feat_dim=128,
        kernel_size=3,
        conv_dim=None
    ):
        super().__init__()
        vocab_size = aa_types + 2
        self.pad_id = aa_types + 1 if pad_id is None else pad_id

        conv_dim = conv_dim or cdr_feat_dim

        self.embedding = nn.Embedding(
            num_embeddings=vocab_size,
            embedding_dim=cdr_feat_dim,
            padding_idx=self.pad_id
        )

        self.conv = nn.Conv1d(
            in_channels=cdr_feat_dim,
            out_channels=conv_dim,
            kernel_size=kernel_size,
            padding=kernel_size // 2,
        )

        self.act = nn.ReLU()

    def forward(self, seq):
        """
        seq: (N, n, L)
        return: (N, n, L, conv_dim)
        """
        N, n, L = seq.shape

        # (N, n, L, D)
        emb = self.embedding(seq)
        # reshape -> (N*n, D, L)
        x = emb.view(N * n, L, -1).transpose(1, 2)
        # Conv1d
        x = self.conv(x)
        x = self.act(x)

        # back to (N, n, L, D)
        x = x.transpose(1, 2).view(N, n, L, -1)
        mask = (seq != self.pad_id).unsqueeze(-1).float()  # (N, n, L, 1)
        x = x * mask
        return x+emb

class CDRTransformerEncoder(nn.Module):
    def __init__(self, hidden_dim, output_dim, num_heads=4, num_layers=2):
        super(CDRTransformerEncoder, self).__init__()
        aa_types = 20

        self.embedding = nn.Embedding(aa_types + 2, hidden_dim, padding_idx = aa_types + 1)
        self.transformer = nn.TransformerEncoder(
            nn.TransformerEncoderLayer(d_model=hidden_dim, nhead=num_heads),
            num_layers=num_layers
        )
        self.fc = nn.Linear(hidden_dim, output_dim)

    def forward(self, x):
        emb = self.embedding(x) 
        emb = emb.permute(2, 0, 1, 3)
        output = self.transformer(emb)  
        output = output.mean(dim=0) 
        return self.fc(output)


# 方案1，返回随机生成的cdr区（等长）
def CDR_random(cdr_mask,
               n=5,
               aa_types=20,
               cdr_feat_dim=128
               ):
    device = cdr_mask.device
    N, L = cdr_mask.shape

    rand_seq = torch.randint(0, aa_types, (N, n, L), device=device)

    pad_id = aa_types + 1
    cdr_mask_exp = cdr_mask[:, None, :].expand(N, n, L)
    seq = rand_seq.masked_fill(~cdr_mask_exp, pad_id)
    return seq


# 方案2，返回真实的cdr区
def CDR_true(cdr_mask,
             cdr_true,
             n=5,
             aa_types=20,
             cdr_feat_dim=128
             ):
    device = cdr_mask.device
    N, L = cdr_mask.shape

    cdr_seq = cdr_true.unsqueeze(1).repeat(1, n, 1)

    pad_id = aa_types + 1
    cdr_mask_exp = cdr_mask[:, None, :].expand(N, n, L)
    seq = cdr_seq.masked_fill(~cdr_mask_exp, pad_id)
    return seq


def CDR_retrieval(cdr_mask,
                  retrieved_cdr,
                  aa_types=20,
                  cdr_feat_dim=128
                  ):
    """
    cdr_mask: (N, L)
    retrieved_cdr: (N, K, L)
    """
    if retrieved_cdr.dim() != 3:
        raise ValueError(f"retrieved_cdr must be (N, K, L), got {tuple(retrieved_cdr.shape)}")

    N, K, L = retrieved_cdr.shape
    if cdr_mask.shape != (N, L):
        raise ValueError(
            f"cdr_mask shape {tuple(cdr_mask.shape)} does not match retrieved_cdr {(N, K, L)}"
        )

    pad_id = aa_types + 1
    cdr_mask_exp = cdr_mask[:, None, :].expand(N, K, L)
    seq = retrieved_cdr.clone().masked_fill(~cdr_mask_exp, pad_id)
    return seq


# 方案3，返回真实的但是随机设置的cdr区

def CDR_shuffle(cdr_mask, cdr_true, n=5, m=3, aa_types=20, cdr_feat_dim=128, random_m=True):
    device = cdr_mask.device
    N, L = cdr_mask.shape

    # 随机决定 true 个数
    if random_m:
        m = torch.randint(0, n + 1, (1,)).item()

    num_true = n - m

    # 生成 true 和 random
    seq_true = CDR_true(cdr_mask, cdr_true, num_true, aa_types, cdr_feat_dim)  
    seq_random = CDR_random(cdr_mask, m, aa_types, cdr_feat_dim)               

    seq_all = torch.cat([seq_true, seq_random], dim=1)
    # shape: (N, n)
    label = torch.cat([
        torch.ones(N, num_true, device=device, dtype=torch.long),
        torch.zeros(N, m, device=device, dtype=torch.long)
    ], dim=1)

    # batch-wise shuffle index
    ids = torch.stack([torch.randperm(n, device=device) for _ in range(N)])  # (N, n)

    # 扩展 IDs 维度（适配 3D 或 4D）
    gather_idx = ids
    while gather_idx.dim() < seq_all.dim():
        gather_idx = gather_idx.unsqueeze(-1)

    gather_idx = gather_idx.expand_as(seq_all)

    # shuffle sequences
    seq_shuffled = torch.gather(seq_all, 1, gather_idx)

    # 同样对 label 做一致的 shuffle
    label_shuffled = torch.gather(label, 1, ids)

    return seq_shuffled, label_shuffled


def CDR_mix(cdr_mask, cdr_true, n=8, aa_types=20, m_feat=128):
    """
    cdr_mask: (N, L)
    cdr_true: 用于生成true样例的原始信息
    n: 每组样例个数
    m_feat: 每个样例的特征长度
    """
    device = cdr_mask.device
    N = cdr_mask.shape[0]

    seq_list = []
    label_list = []

    # 按 batch 划分比例
    num_80 = int(N * 0.8)
    num_20 = N - num_80

    for i in range(N):
        if i < num_80:
            # 80% 组：2 true + 6 random
            seq_true = CDR_true(cdr_mask[i:i+1], cdr_true[i:i+1], n=2, aa_types=aa_types, cdr_feat_dim=m_feat)
            # 对1个 true 样例做 20% 随机替换

            valid_pos = cdr_mask[i, :seq_true.size(2)] > 0
            num_valid = valid_pos.sum().item()
            if num_valid > 0:
                replace_mask = torch.zeros(seq_true.size(2), dtype=torch.bool, device=device)
                valid_indices = valid_pos.nonzero(as_tuple=True)[0]
                num_replace = max(1, int(0.2 * num_valid))  # 至少替换 1 个
                replace_indices = valid_indices[torch.randperm(num_valid, device=device)[:num_replace]]
                replace_mask[replace_indices] = True
                seq_true[0, 0, replace_mask] = torch.randint(
                    0, aa_types, (replace_mask.sum().item(),), device=device, dtype=seq_true.dtype
                )
            # mask = torch.rand(seq_true.size(2), device=device) < 0.2
            # seq_true[0, 0, mask] = torch.randint(0, aa_types, (mask.sum().item(),), device=device, dtype=seq_true.dtype)

            seq_random = CDR_random(cdr_mask[i:i+1], n - 2, aa_types=aa_types, cdr_feat_dim=m_feat)
            seq_all = torch.cat([seq_true, seq_random], dim=1)

            label = torch.cat([
                torch.ones(1, 2, device=device, dtype=torch.long),
                torch.zeros(1, n-2, device=device, dtype=torch.long)
            ], dim=1)

        else:
            # 20% 组：全 random
            seq_all = CDR_random(cdr_mask[i:i+1], n, aa_types=aa_types, cdr_feat_dim=m_feat)
            label = torch.zeros(1, n, device=device, dtype=torch.long)
        torch.set_printoptions(threshold=float('inf'))
        # shuffle 每组内的样例顺序
        ids = torch.randperm(n, device=device)
        seq_all = torch.gather(seq_all, 1, ids.unsqueeze(-1).expand_as(seq_all))
        label = torch.gather(label, 1, ids.expand_as(label))
        seq_list.append(seq_all)
        label_list.append(label)

    seq_shuffled = torch.cat(seq_list, dim=0)
    label_shuffled = torch.cat(label_list, dim=0)

    return seq_shuffled, label_shuffled



class ARMdesign(nn.Module):
    """信息融合模块，将提取的 n 个 embedding 融合成一个 embedding"""

    def __init__(self,
                 embeds_num,  # n
                 embed_dim,  # m
                 n_heads=4,
                 hidden_size=256,
                 output_size=None,
                 dropout=0.1):
        super().__init__()
        self.n = embeds_num
        self.embed_dim = embed_dim
        self.hidden_size = hidden_size
        self.output_size = embed_dim if output_size is None else output_size
        self.dropout = dropout
        self.n_heads = n_heads
        self._module()

    def _module(self):
        # MultiheadAttention, 输入: (batch, n, embed_dim)
        self.self_attn = nn.MultiheadAttention(embed_dim=self.embed_dim,
                                               num_heads=self.n_heads,
                                               dropout=self.dropout,
                                               batch_first=True)
        self.ffn = nn.Sequential(
            nn.Linear(self.embed_dim, self.hidden_size),
            nn.GELU(),
            nn.Dropout(self.dropout),
            nn.Linear(self.hidden_size, self.embed_dim),
        )
        self.norm = nn.LayerNorm(self.embed_dim)
        # Gate层，输出每个embedding的权重
        self.gate = nn.Linear(self.embed_dim, 1)
        self.softmax = nn.Softmax(dim=1)

    def _cosine_difference(self, embeds):
        """计算 embeds 之间的不相似度，返回标量"""
        N = embeds.size(1)  # embeds: (batch, N, embed_dim)
        cos_sim = F.cosine_similarity(embeds.unsqueeze(2), embeds.unsqueeze(1), dim=-1)  # (batch, N, N)
        cos_diff = 1 - cos_sim
        mask = ~torch.eye(N, dtype=torch.bool, device=embeds.device)
        return cos_diff[:, mask].mean(dim=1, keepdim=True)  # (batch,1)

    def forward(self, embeds):
        """
        embeds: (batch, N, L, embed_dim)
        return: (batch, L, embed_dim)
        """
        attn_input = self.norm(embeds)  # (batch, N, embed_dim)

        # Multi_head
        attn_out, _ = self.self_attn(attn_input, attn_input, attn_input)
        attn_out = attn_out + attn_input

        # FFN
        ffn_out = self.ffn(attn_out) + attn_out

        # Gated 加权
        gate_scores = self.gate(ffn_out).squeeze(-1)  # (batch, N)

        # 除以不相似度（可选）
        cos_diff = self._cosine_difference(embeds)  # (batch,1)
        weights = self.softmax(gate_scores / (cos_diff + 1e-6))  # (batch, N)

        fused_embed = (ffn_out * weights.unsqueeze(-1)).sum(dim=1)  # (batch, embed_dim)
        return fused_embed


def cosine_loss(preds, trues):
    """
    preds: [batch, embed_dim]
    trues: [batch, embed_dim]
    return: batch 平均余弦相似度损失
    """
    # 归一化
    preds_norm = F.normalize(preds, dim=-1)
    trues_norm = F.normalize(trues, dim=-1)

    # 余弦相似度
    cos_sim = (preds_norm * trues_norm).sum(dim=-1)  # [batch]

    # 损失 = 1 - cos_sim
    loss = 1 - cos_sim
    return loss.mean()


