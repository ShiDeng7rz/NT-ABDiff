import csv
import json

import torch

from diffab.utils.protein import constants


def load_retrieval_bank(path, topk=None):
    if path.endswith(".json"):
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        bank = {}
        for qid, value in data.items():
            if isinstance(value, dict) and "hits" in value:
                hits = [hit["hit_h3"] for hit in value.get("hits", [])]
            else:
                hits = list(value)
            if topk is not None:
                hits = hits[:topk]
            bank[qid] = hits
        return bank

    with open(path, "r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f, delimiter="\t" if path.endswith(".tsv") else ",")
        bank = {}
        for row in reader:
            qid = row["query_id"]
            hits = []
            for i in range(1, (topk or 1024) + 1):
                seq = (row.get(f"hit{i}_cdrh3", "") or "").strip()
                if not seq:
                    continue
                hits.append(seq)
            bank[qid] = hits
        return bank


def aa_seq_to_indices(seq):
    unk_id = int(constants.AA.UNK)
    return [constants.ressymb_to_resindex.get(ch, unk_id) for ch in seq]


def build_retrieved_cdr_tensor(query_ids, generate_flag, retrieval_bank, k, dtype, device):
    pad_id = 21
    if isinstance(query_ids, tuple):
        query_ids = list(query_ids)

    n_batch, length = generate_flag.shape
    retrieved = torch.full((n_batch, k, length), pad_id, dtype=dtype, device=device)
    valid_mask = torch.zeros((n_batch, k), dtype=torch.bool, device=device)
    valid_count = torch.zeros((n_batch,), dtype=torch.long, device=device)

    for b, qid in enumerate(query_ids):
        pos = torch.nonzero(generate_flag[b], as_tuple=False).flatten()
        target_len = pos.numel()
        if target_len == 0:
            continue

        slot = 0
        for h3 in retrieval_bank.get(qid, []):
            if len(h3) != target_len:
                continue
            aa_idx = torch.tensor(aa_seq_to_indices(h3), dtype=dtype, device=device)
            retrieved[b, slot, pos] = aa_idx
            valid_mask[b, slot] = True
            slot += 1
            if slot == k:
                break
        valid_count[b] = slot

    return retrieved, valid_mask, valid_count
