import argparse
import csv
import json
from pathlib import Path


def nan_to_empty_string(val):
    if val != val or not val:
        return ""
    return val


def split_sabdab_delimited_str(val):
    if not val:
        return []
    return [s.strip() for s in val.split("|")]


def make_entry_id(row):
    return "{pdbcode}_{H}_{L}_{Ag}".format(
        pdbcode=row["pdb"],
        H=nan_to_empty_string(row["Hchain"]),
        L=nan_to_empty_string(row["Lchain"]),
        Ag="".join(split_sabdab_delimited_str(nan_to_empty_string(row["antigen_chain"]))),
    )


def load_v_family_map(summary_path):
    mapping = {}
    with open(summary_path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f, delimiter="\t")
        for row in reader:
            mapping[make_entry_id(row)] = (row.get("heavy_subclass") or "").strip()
    return mapping


def load_json(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def save_json(obj, path):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)


def filter_bank(verbose_bank, v_family_map, top_k, min_pident, same_v_family_only, dedup_h3=False):
    simple_bank = {}
    filtered_verbose = {}
    stats = {
        "num_queries": len(verbose_bank),
        "queries_with_any_hits_before": 0,
        "queries_with_any_hits_after": 0,
        "queries_with_full_topk": 0,
        "avg_hits_before": 0.0,
        "avg_hits_after": 0.0,
        "num_missing_query_v_family": 0,
        "num_missing_hit_v_family_total": 0,
        "queries_with_duplicate_h3_before": 0,
        "total_duplicate_h3_slots_before": 0,
    }

    total_before = 0
    total_after = 0

    for query_id, item in verbose_bank.items():
        query_h3 = item["query_h3"]
        query_h3_len = int(item["query_h3_len"])
        query_v_family = v_family_map.get(query_id, "")
        if not query_v_family:
            stats["num_missing_query_v_family"] += 1

        hits = item.get("hits", [])
        total_before += len(hits)
        if hits:
            stats["queries_with_any_hits_before"] += 1
        unique_h3_before = len({hit["hit_h3"] for hit in hits})
        if unique_h3_before != len(hits):
            stats["queries_with_duplicate_h3_before"] += 1
            stats["total_duplicate_h3_slots_before"] += len(hits) - unique_h3_before

        selected = []
        seen_h3 = set()
        for hit in hits:
            hit_id = hit["hit_id"]
            hit_v_family = v_family_map.get(hit_id, "")
            if not hit_v_family:
                stats["num_missing_hit_v_family_total"] += 1

            if float(hit["pident"]) < min_pident:
                continue
            if int(hit["h3_len_diff"]) != 0:
                continue
            if same_v_family_only and (not query_v_family or not hit_v_family or hit_v_family != query_v_family):
                continue
            if dedup_h3 and hit["hit_h3"] in seen_h3:
                continue
            seen_h3.add(hit["hit_h3"])

            selected.append({
                "hit_id": hit_id,
                "hit_h3": hit["hit_h3"],
                "pident": float(hit["pident"]),
                "bits": float(hit["bits"]),
                "evalue": float(hit["evalue"]),
                "h3_len_diff": int(hit["h3_len_diff"]),
                "hit_v_family": hit_v_family,
            })
            if len(selected) == top_k:
                break

        total_after += len(selected)
        if selected:
            stats["queries_with_any_hits_after"] += 1
        if len(selected) == top_k:
            stats["queries_with_full_topk"] += 1

        simple_bank[query_id] = [hit["hit_h3"] for hit in selected]
        filtered_verbose[query_id] = {
            "query_h3": query_h3,
            "query_h3_len": query_h3_len,
            "query_v_family": query_v_family,
            "hits": selected,
        }

    if stats["num_queries"] > 0:
        stats["avg_hits_before"] = total_before / stats["num_queries"]
        stats["avg_hits_after"] = total_after / stats["num_queries"]

    return simple_bank, filtered_verbose, stats


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-dir", required=True)
    parser.add_argument("--summary-path", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--top-k", type=int, default=8)
    parser.add_argument("--min-pident", type=float, default=80.0)
    parser.add_argument("--same-v-family-only", action="store_true")
    parser.add_argument("--dedup-h3", action="store_true")
    args = parser.parse_args()

    input_dir = Path(args.input_dir)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    v_family_map = load_v_family_map(args.summary_path)
    summary = {
        "input_dir": str(input_dir),
        "top_k": args.top_k,
        "min_pident": args.min_pident,
        "same_h3_length_only": True,
        "same_v_family_only": bool(args.same_v_family_only),
        "dedup_h3": bool(args.dedup_h3),
    }

    for split in ["train", "val", "test"]:
        verbose_path = input_dir / f"{split}_retrieval_top64_verbose.json"
        if not verbose_path.exists():
            continue

        verbose_bank = load_json(verbose_path)
        simple_bank, filtered_verbose, stats = filter_bank(
            verbose_bank=verbose_bank,
            v_family_map=v_family_map,
            top_k=args.top_k,
            min_pident=args.min_pident,
            same_v_family_only=args.same_v_family_only,
            dedup_h3=args.dedup_h3,
        )
        summary[split] = stats

        save_json(simple_bank, output_dir / f"{split}_retrieval_hard_top{args.top_k}.json")
        save_json(filtered_verbose, output_dir / f"{split}_retrieval_hard_top{args.top_k}_verbose.json")

    save_json(summary, output_dir / "summary.json")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
