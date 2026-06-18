import argparse
import csv
import json
import os
import subprocess
from collections import defaultdict
from pathlib import Path

from Bio.PDB import Polypeptide

from diffab.datasets.sabdab import SAbDabDataset
from diffab.utils.protein import constants


def aa_tensor_to_sequence(aa_tensor):
    return "".join(Polypeptide.index_to_one(int(x)) for x in aa_tensor.flatten())


def extract_heavy_entry(structure):
    heavy = structure.get("heavy")
    if heavy is None:
        return None

    cdr_flag = heavy["cdr_flag"]
    h3_mask = cdr_flag == constants.CDR.H3
    if not h3_mask.any():
        return None

    aa = heavy["aa"]
    heavy_seq = aa_tensor_to_sequence(aa)
    context_seq = aa_tensor_to_sequence(aa[~h3_mask])
    h3_seq = aa_tensor_to_sequence(aa[h3_mask])

    return {
        "id": structure["id"],
        "vh_seq": heavy_seq,
        "context_seq": context_seq,
        "h3_seq": h3_seq,
        "h3_len": len(h3_seq),
    }


def write_fasta(records, fasta_path):
    with open(fasta_path, "w", encoding="utf-8") as f:
        for record_id, seq in records:
            f.write(f">{record_id}\n{seq}\n")


def run_mmseqs_easy_search(mmseqs_bin, query_fasta, target_fasta, out_tsv, tmp_dir, threads):
    cmd = [
        mmseqs_bin,
        "easy-search",
        str(query_fasta),
        str(target_fasta),
        str(out_tsv),
        str(tmp_dir),
        "--format-output",
        "query,target,pident,bits,evalue",
        "--threads",
        str(threads),
    ]
    subprocess.run(cmd, check=True)


def dedup_key_for_hit(hit_meta, dedup_mode):
    if dedup_mode == "none":
        return hit_meta["id"]
    if dedup_mode == "h3":
        return hit_meta["h3_seq"]
    if dedup_mode == "vh":
        return hit_meta["vh_seq"]
    raise ValueError(f"Unknown dedup mode: {dedup_mode}")


def parse_hits(
    tsv_path,
    query_meta,
    target_meta,
    split_name,
    top_k,
    dedup_mode,
    min_pident=None,
    max_h3_len_diff=None,
):
    grouped = defaultdict(list)
    with open(tsv_path, "r", encoding="utf-8") as f:
        reader = csv.reader(f, delimiter="\t")
        for row in reader:
            if len(row) != 5:
                continue
            query_id, target_id, pident, bits, evalue = row

            if split_name == "train" and query_id == target_id:
                continue
            if query_id not in query_meta or target_id not in target_meta:
                continue

            pident = float(pident)
            bits = float(bits)
            evalue = float(evalue)
            q_meta = query_meta[query_id]
            t_meta = target_meta[target_id]

            if min_pident is not None and pident < min_pident:
                continue
            if max_h3_len_diff is not None and abs(q_meta["h3_len"] - t_meta["h3_len"]) > max_h3_len_diff:
                continue

            grouped[query_id].append({
                "hit_id": target_id,
                "hit_h3": t_meta["h3_seq"],
                "hit_vh": t_meta["vh_seq"],
                "pident": pident,
                "bits": bits,
                "evalue": evalue,
                "h3_len_diff": abs(q_meta["h3_len"] - t_meta["h3_len"]),
                "dedup_key": dedup_key_for_hit(t_meta, dedup_mode),
            })

    simple_bank = {}
    verbose_bank = {}
    for query_id, q_meta in query_meta.items():
        hits = grouped.get(query_id, [])
        hits.sort(key=lambda x: (-x["bits"], -x["pident"], x["evalue"], x["hit_id"]))

        selected = []
        seen = set()
        for hit in hits:
            if hit["dedup_key"] in seen:
                continue
            seen.add(hit["dedup_key"])
            selected.append({
                "hit_id": hit["hit_id"],
                "hit_h3": hit["hit_h3"],
                "pident": hit["pident"],
                "bits": hit["bits"],
                "evalue": hit["evalue"],
                "h3_len_diff": hit["h3_len_diff"],
            })
            if len(selected) == top_k:
                break

        simple_bank[query_id] = [hit["hit_h3"] for hit in selected]
        verbose_bank[query_id] = {
            "query_h3": q_meta["h3_seq"],
            "query_h3_len": q_meta["h3_len"],
            "hits": selected,
        }

    return simple_bank, verbose_bank


def save_json(obj, path):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--summary-path", required=True)
    parser.add_argument("--chothia-dir", required=True)
    parser.add_argument("--processed-dir", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--split-seed", type=int, default=2022)
    parser.add_argument("--top-k", type=int, default=64)
    parser.add_argument("--dedup-mode", choices=["none", "h3", "vh"], default="vh")
    parser.add_argument("--min-pident", type=float, default=None)
    parser.add_argument("--max-h3-len-diff", type=int, default=None)
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--mmseqs-bin", type=str, default="mmseqs")
    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    tmp_dir = output_dir / "mmseqs_tmp"
    tmp_dir.mkdir(parents=True, exist_ok=True)

    dataset = SAbDabDataset(
        summary_path=args.summary_path,
        chothia_dir=args.chothia_dir,
        processed_dir=args.processed_dir,
        split="train",
        split_seed=args.split_seed,
        transform=None,
        reset=False,
    )

    dataset._load_split("train", args.split_seed)
    train_ids = list(dataset.ids_in_split)
    dataset._load_split("val", args.split_seed)
    val_ids = list(dataset.ids_in_split)
    dataset._load_split("test", args.split_seed)
    test_ids = list(dataset.ids_in_split)

    split_ids = {
        "train": train_ids,
        "val": val_ids,
        "test": test_ids,
    }
    save_json(split_ids, output_dir / "split_ids.json")

    all_ids = sorted(set(train_ids) | set(val_ids) | set(test_ids))
    heavy_meta = {}
    skipped = []
    for data_id in all_ids:
        entry = extract_heavy_entry(dataset.get_structure(data_id))
        if entry is None:
            skipped.append(data_id)
            continue
        heavy_meta[data_id] = entry

    save_json({"skipped_ids": skipped}, output_dir / "skipped_ids.json")

    train_meta = {data_id: heavy_meta[data_id] for data_id in train_ids if data_id in heavy_meta}
    val_meta = {data_id: heavy_meta[data_id] for data_id in val_ids if data_id in heavy_meta}
    test_meta = {data_id: heavy_meta[data_id] for data_id in test_ids if data_id in heavy_meta}

    write_fasta(
        [(data_id, meta["context_seq"]) for data_id, meta in train_meta.items()],
        output_dir / "train_db_context.fasta",
    )
    write_fasta(
        [(data_id, meta["context_seq"]) for data_id, meta in train_meta.items()],
        output_dir / "train_queries_context.fasta",
    )
    write_fasta(
        [(data_id, meta["context_seq"]) for data_id, meta in val_meta.items()],
        output_dir / "val_queries_context.fasta",
    )
    write_fasta(
        [(data_id, meta["context_seq"]) for data_id, meta in test_meta.items()],
        output_dir / "test_queries_context.fasta",
    )

    search_jobs = [
        ("train", output_dir / "train_queries_context.fasta"),
        ("val", output_dir / "val_queries_context.fasta"),
        ("test", output_dir / "test_queries_context.fasta"),
    ]

    target_fasta = output_dir / "train_db_context.fasta"
    for split_name, query_fasta in search_jobs:
        if not query_fasta.exists() or query_fasta.stat().st_size == 0:
            continue

        out_tsv = output_dir / f"{split_name}_mmseqs.tsv"
        run_mmseqs_easy_search(
            args.mmseqs_bin,
            query_fasta,
            target_fasta,
            out_tsv,
            tmp_dir / split_name,
            args.threads,
        )

        if split_name == "train":
            query_meta = train_meta
        elif split_name == "val":
            query_meta = val_meta
        else:
            query_meta = test_meta

        simple_bank, verbose_bank = parse_hits(
            out_tsv,
            query_meta=query_meta,
            target_meta=train_meta,
            split_name=split_name,
            top_k=args.top_k,
            dedup_mode=args.dedup_mode,
            min_pident=args.min_pident,
            max_h3_len_diff=args.max_h3_len_diff,
        )

        save_json(simple_bank, output_dir / f"{split_name}_retrieval_top{args.top_k}.json")
        save_json(verbose_bank, output_dir / f"{split_name}_retrieval_top{args.top_k}_verbose.json")

    summary = {
        "num_train_ids": len(train_ids),
        "num_val_ids": len(val_ids),
        "num_test_ids": len(test_ids),
        "num_heavy_entries": len(heavy_meta),
        "num_skipped_ids": len(skipped),
        "top_k": args.top_k,
        "dedup_mode": args.dedup_mode,
        "min_pident": args.min_pident,
        "max_h3_len_diff": args.max_h3_len_diff,
    }
    save_json(summary, output_dir / "summary.json")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
