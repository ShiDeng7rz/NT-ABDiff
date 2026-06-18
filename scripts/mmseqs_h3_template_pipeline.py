import argparse
import csv
import json
import shutil
import subprocess
from pathlib import Path


DEFAULT_TEST_IDS = [
    "5w9h_E_F_D",
    "7bwj_H_L_E",
    "5tlk_D_C_X",
    "5tlk_B_A_X",
    "5tlj_B_A_X",
    "5tl5_H_L_A",
    "5tlj_D_C_X",
    "7che_A_B_R",
    "5tlk_H_G_Y",
    "7d6i_B_C_A",
    "8ds5_C_B_A",
    "5w9h_H_I_G",
    "5tlk_F_E_Y",
    "7che_H_L_R",
    "5xku_C_B_A",
    "5w9h_B_C_A",
    "7chf_A_B_R",
    "7chf_H_L_R",
    "7chb_H_L_R",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Prepare MMseqs2 retrieval inputs from sabdab_all.json and optionally "
            "postprocess MMseqs2 hits into top-M/top-K H3 templates."
        )
    )
    parser.add_argument(
        "--input",
        default="sabdab_all.json",
        help="Path to sabdab_all.json (NDJSON format).",
    )
    parser.add_argument(
        "--output-dir",
        default="mmseqs_h3_templates",
        help="Directory for FASTA, metadata, MMseqs2 outputs, and ranked templates.",
    )
    parser.add_argument(
        "--top-m",
        type=int,
        default=64,
        help="Keep the top-M MMseqs2 hits per query before hard filtering.",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=8,
        help="Keep the top-K H3 templates per query after hard filtering.",
    )
    parser.add_argument(
        "--max-cdrh3-len-diff",
        type=int,
        default=1,
        help="Hard filter: keep hits with |len(CDRH3_q)-len(CDRH3_hit)| <= this value.",
    )
    parser.add_argument(
        "--hard-filter-seqid",
        type=float,
        default=80.0,
        help="Hard filter: keep hits whose MMseqs2 SeqID (percent identity) >= this threshold.",
    )
    parser.add_argument(
        "--sort-by",
        choices=("bits", "evalue", "pident"),
        default="bits",
        help="Primary metric used to rank MMseqs2 hits within each query.",
    )
    parser.add_argument(
        "--mmseqs-binary",
        default="mmseqs",
        help="MMseqs2 executable name or full path.",
    )
    parser.add_argument(
        "--threads",
        type=int,
        default=8,
        help="Threads for MMseqs2 easy-search.",
    )
    parser.add_argument(
        "--max-seqs",
        type=int,
        default=1000,
        help="Maximum MMseqs2 target sequences retained per query during search.",
    )
    parser.add_argument(
        "--run-mmseqs",
        action="store_true",
        help="Run MMseqs2 easy-search after writing FASTA files.",
    )
    parser.add_argument(
        "--exclude-test-homology-via-cdrh3-cluster",
        action="store_true",
        help="Cluster all CDRH3 sequences and exclude candidate records that fall into any test-associated CDRH3 cluster.",
    )
    parser.add_argument(
        "--cdrh3-cluster-min-seq-id",
        type=float,
        default=0.5,
        help="MMseqs2 easy-cluster --min-seq-id used for CDRH3 homology exclusion.",
    )
    parser.add_argument(
        "--cdrh3-cluster-coverage",
        type=float,
        default=0.8,
        help="MMseqs2 easy-cluster -c used for CDRH3 homology exclusion.",
    )
    parser.add_argument(
        "--cdrh3-cluster-cov-mode",
        type=int,
        default=1,
        help="MMseqs2 easy-cluster --cov-mode used for CDRH3 homology exclusion.",
    )
    parser.add_argument(
        "--mmseqs-tsv",
        default="",
        help="Use an existing MMseqs2 TSV result instead of running MMseqs2.",
    )
    parser.add_argument(
        "--summary-tsv",
        default="sabdab_summary_all.tsv",
        help="Path to sabdab_summary_all.tsv used to annotate V-family metadata.",
    )
    parser.add_argument(
        "--dedup-key",
        choices=("none", "vh", "cdrh3"),
        default="none",
        help=(
            "Optional candidate deduplication key applied after sorting and before top-M "
            "selection: full heavy-chain variable sequence ('vh') or exact CDRH3 sequence ('cdrh3')."
        ),
    )
    parser.add_argument(
        "--same-v-family-only",
        action="store_true",
        help="Hard filter: keep only templates with the same heavy-chain V-family as the query.",
    )
    parser.add_argument(
        "--test-id",
        action="append",
        dest="test_ids",
        help="Repeatable test sample ID. Defaults to the 19 IDs from the request.",
    )
    return parser.parse_args()


def load_ndjson(path: Path) -> list[dict]:
    records = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            records.append(json.loads(line))
    return records


def normalize_optional_token(value: str | None) -> str:
    token = (value or "").strip()
    if token.upper() in {"", "NA", "NONE", "NULL"}:
        return ""
    return token


def build_full_id_from_parts(
    base_pdb: str,
    heavy_chain: str,
    light_chain: str = "",
    antigen_chains: list[str] | None = None,
) -> str:
    parts = [base_pdb, heavy_chain]
    if light_chain:
        parts.append(light_chain)
    antigen_part = "".join(antigen_chains or [])
    if antigen_part:
        parts.append(antigen_part)
    return "_".join(parts)


def build_full_id(record: dict) -> str:
    base_pdb = record["pdb"].split("_")[0]
    return build_full_id_from_parts(
        base_pdb=base_pdb,
        heavy_chain=record["heavy_chain"],
        light_chain=record.get("light_chain") or "",
        antigen_chains=record.get("antigen_chains") or [],
    )


def build_full_id_from_summary_row(row: dict) -> list[str]:
    base_pdb = row["pdb"].split("_")[0]
    heavy_chain = normalize_optional_token(row.get("Hchain"))
    light_chain = normalize_optional_token(row.get("Lchain"))
    antigen_chains = [
        normalize_optional_token(token)
        for token in (row.get("antigen_chain") or "").split("|")
    ]
    antigen_chains = [token for token in antigen_chains if token]
    if not heavy_chain:
        return []

    ids = {
        build_full_id_from_parts(base_pdb, heavy_chain, light_chain, antigen_chains),
        build_full_id_from_parts(
            base_pdb,
            heavy_chain.upper(),
            light_chain.upper(),
            [token.upper() for token in antigen_chains],
        ),
    }
    return [item for item in ids if item]


def load_v_family_map(path: Path) -> dict[str, str]:
    if not path.exists():
        return {}

    mapping = {}
    with path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle, delimiter="\t")
        for row in reader:
            v_family = normalize_optional_token(row.get("heavy_subclass"))
            if not v_family:
                continue
            for full_id in build_full_id_from_summary_row(row):
                mapping.setdefault(full_id, v_family)
    return mapping


def heavy_without_cdrh3_seq(record: dict) -> str:
    seq = record["heavy_chain_seq"]
    cdrh3_start, cdrh3_end = record["cdrh3_pos"]
    return seq[: cdrh3_start - 1] + seq[cdrh3_end :]


def format_fasta(seq: str, width: int = 80) -> str:
    if not seq:
        return ""
    return "\n".join(seq[i : i + width] for i in range(0, len(seq), width))


def runtime_record(record: dict) -> dict:
    retrieval_seq = heavy_without_cdrh3_seq(record)
    return {
        **record,
        "full_id": build_full_id(record),
        "retrieval_seq": retrieval_seq,
        "retrieval_len": len(retrieval_seq),
        "cdrh3_len": len(record["cdrh3_seq"]),
    }


def write_fasta(records: list[dict], path: Path) -> None:
    with path.open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(f">{record['full_id']}\n")
            handle.write(format_fasta(record["retrieval_seq"]))
            handle.write("\n")


def write_cdrh3_fasta(records: list[dict], path: Path) -> None:
    with path.open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(f">{record['full_id']}\n")
            handle.write(format_fasta(record["cdrh3_seq"]))
            handle.write("\n")


def write_metadata(records: list[dict], path: Path) -> None:
    metadata = {
        record["full_id"]: {
            "pdb": record["pdb"],
            "heavy_chain": record.get("heavy_chain"),
            "light_chain": record.get("light_chain"),
            "antigen_chains": record.get("antigen_chains", []),
            "pdb_data_path": record.get("pdb_data_path"),
            "heavy_chain_seq": record.get("heavy_chain_seq", ""),
            "v_family": record.get("v_family", ""),
            "retrieval_seq": record["retrieval_seq"],
            "retrieval_len": record["retrieval_len"],
            "cdrh3_seq": record["cdrh3_seq"],
            "cdrh3_len": record["cdrh3_len"],
        }
        for record in records
    }
    with path.open("w", encoding="utf-8") as handle:
        json.dump(metadata, handle, indent=2, ensure_ascii=False)


def run_mmseqs_easy_search(
    mmseqs_binary: str,
    query_fasta: Path,
    target_fasta: Path,
    output_tsv: Path,
    tmp_dir: Path,
    threads: int,
    max_seqs: int,
) -> None:
    mmseqs_path = shutil.which(mmseqs_binary) if not Path(mmseqs_binary).exists() else mmseqs_binary
    if mmseqs_path is None:
        raise FileNotFoundError(
            f"MMseqs2 executable '{mmseqs_binary}' was not found in PATH. "
            f"Install MMseqs2 or pass --mmseqs-tsv with a precomputed result."
        )

    tmp_dir.mkdir(parents=True, exist_ok=True)
    cmd = [
        mmseqs_path,
        "easy-search",
        str(query_fasta),
        str(target_fasta),
        str(output_tsv),
        str(tmp_dir),
        "--threads",
        str(threads),
        "--max-seqs",
        str(max_seqs),
        "--format-output",
        "query,target,pident,alnlen,mismatch,gapopen,qstart,qend,tstart,tend,evalue,bits",
    ]
    subprocess.run(cmd, check=True)


def run_mmseqs_easy_cluster(
    mmseqs_binary: str,
    input_fasta: Path,
    cluster_prefix: Path,
    tmp_dir: Path,
    min_seq_id: float,
    coverage: float,
    cov_mode: int,
    threads: int,
) -> None:
    mmseqs_path = shutil.which(mmseqs_binary) if not Path(mmseqs_binary).exists() else mmseqs_binary
    if mmseqs_path is None:
        raise FileNotFoundError(
            f"MMseqs2 executable '{mmseqs_binary}' was not found in PATH. "
            f"Install MMseqs2 or disable CDRH3 clustering."
        )

    tmp_dir.mkdir(parents=True, exist_ok=True)
    cmd = [
        mmseqs_path,
        "easy-cluster",
        str(input_fasta),
        str(cluster_prefix),
        str(tmp_dir),
        "--min-seq-id",
        str(min_seq_id),
        "-c",
        str(coverage),
        "--cov-mode",
        str(cov_mode),
        "--threads",
        str(threads),
    ]
    subprocess.run(cmd, check=True)


def parse_cluster_tsv(path: Path) -> dict[str, str]:
    mapping = {}
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            cluster_name, member = line.split("\t")
            mapping[member] = cluster_name
    return mapping


def parse_mmseqs_tsv(path: Path) -> list[dict]:
    rows = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            fields = line.split("\t")
            if len(fields) != 12:
                raise ValueError(f"Unexpected MMseqs2 TSV line with {len(fields)} fields: {line}")
            rows.append(
                {
                    "query": fields[0],
                    "target": fields[1],
                    "pident": float(fields[2]),
                    "alnlen": int(fields[3]),
                    "mismatch": int(fields[4]),
                    "gapopen": int(fields[5]),
                    "qstart": int(fields[6]),
                    "qend": int(fields[7]),
                    "tstart": int(fields[8]),
                    "tend": int(fields[9]),
                    "evalue": float(fields[10]),
                    "bits": float(fields[11]),
                }
            )
    return rows


def row_sort_key(row: dict, sort_by: str) -> tuple:
    if sort_by == "bits":
        return (-row["bits"], row["evalue"], -row["pident"], -row["alnlen"], row["target"])
    if sort_by == "evalue":
        return (row["evalue"], -row["bits"], -row["pident"], -row["alnlen"], row["target"])
    return (-row["pident"], -row["bits"], row["evalue"], -row["alnlen"], row["target"])


def dedup_value(dedup_key: str, target_meta: dict) -> str:
    if dedup_key == "vh":
        return target_meta.get("heavy_chain_seq", "")
    if dedup_key == "cdrh3":
        return target_meta.get("cdrh3_seq", "")
    return ""


def rank_hits(
    rows: list[dict],
    query_meta: dict,
    target_meta: dict,
    top_m: int,
    top_k: int,
    sort_by: str,
    hard_filter_seqid: float,
    max_cdrh3_len_diff: int,
    dedup_key: str,
    same_v_family_only: bool,
) -> tuple[dict, list[dict]]:
    grouped_rows: dict[str, list[dict]] = {}
    for row in rows:
        grouped_rows.setdefault(row["query"], []).append(row)

    results = {}
    flat_rows = []

    for query_id, qmeta in query_meta.items():
        hits = grouped_rows.get(query_id, [])
        hits.sort(key=lambda row: row_sort_key(row, sort_by))

        unique_hits = []
        seen_dedup_values = set()
        for row in hits:
            tmeta = target_meta[row["target"]]
            key_value = dedup_value(dedup_key, tmeta)
            if dedup_key != "none":
                if key_value in seen_dedup_values:
                    continue
                seen_dedup_values.add(key_value)
            unique_hits.append(row)

        top_m_rows = []
        for rank, row in enumerate(unique_hits[:top_m], start=1):
            tmeta = target_meta[row["target"]]
            length_diff = abs(qmeta["cdrh3_len"] - tmeta["cdrh3_len"])
            pass_v_family_filter = (
                (not same_v_family_only)
                or (
                    bool(qmeta.get("v_family"))
                    and bool(tmeta.get("v_family"))
                    and qmeta["v_family"] == tmeta["v_family"]
                )
            )
            pass_hard_filter = (
                row["pident"] >= hard_filter_seqid
                and length_diff <= max_cdrh3_len_diff
                and pass_v_family_filter
            )
            item = {
                "rank": rank,
                "hit_id": row["target"],
                "hit_pdb": tmeta["pdb"],
                "hit_pdb_data_path": tmeta.get("pdb_data_path"),
                "hit_cdrh3": tmeta["cdrh3_seq"],
                "hit_cdrh3_len": tmeta["cdrh3_len"],
                "hit_v_family": tmeta.get("v_family", ""),
                "pident": round(row["pident"], 4),
                "bits": round(row["bits"], 4),
                "evalue": row["evalue"],
                "alnlen": row["alnlen"],
                "length_diff": length_diff,
                "pass_v_family_filter": pass_v_family_filter,
                "pass_hard_filter": pass_hard_filter,
            }
            top_m_rows.append(item)
            flat_rows.append(
                {
                    "query_id": query_id,
                    "query_cdrh3": qmeta["cdrh3_seq"],
                    "query_cdrh3_len": qmeta["cdrh3_len"],
                    "query_v_family": qmeta.get("v_family", ""),
                    "mode": "top_m",
                    **item,
                }
            )

        hard_filtered = [dict(item) for item in top_m_rows if item["pass_hard_filter"]]
        top_k_rows = []
        for rank, item in enumerate(hard_filtered[:top_k], start=1):
            item["rank"] = rank
            top_k_rows.append(item)
            flat_rows.append(
                {
                    "query_id": query_id,
                    "query_cdrh3": qmeta["cdrh3_seq"],
                    "query_cdrh3_len": qmeta["cdrh3_len"],
                    "query_v_family": qmeta.get("v_family", ""),
                    "mode": "top_k_hard_filter",
                    **item,
                }
            )

        results[query_id] = {
            "query_pdb": qmeta["pdb"],
            "query_pdb_data_path": qmeta.get("pdb_data_path"),
            "query_cdrh3": qmeta["cdrh3_seq"],
            "query_cdrh3_len": qmeta["cdrh3_len"],
            "query_v_family": qmeta.get("v_family", ""),
            "dedup_key": dedup_key,
            "top_m_hits": top_m_rows,
            "top_k_hits": top_k_rows,
        }

    return results, flat_rows


def write_ranked_outputs(output_dir: Path, results: dict, flat_rows: list[dict]) -> tuple[Path, Path]:
    json_path = output_dir / "ranked_h3_templates.json"
    tsv_path = output_dir / "ranked_h3_templates.tsv"

    with json_path.open("w", encoding="utf-8") as handle:
        json.dump(results, handle, indent=2, ensure_ascii=False)

    header = [
        "query_id",
        "query_cdrh3",
        "query_cdrh3_len",
        "query_v_family",
        "mode",
        "rank",
        "hit_id",
        "hit_pdb",
        "hit_cdrh3",
        "hit_cdrh3_len",
        "hit_v_family",
        "pident",
        "bits",
        "evalue",
        "alnlen",
        "length_diff",
        "pass_v_family_filter",
        "pass_hard_filter",
    ]
    with tsv_path.open("w", encoding="utf-8", newline="") as handle:
        handle.write("\t".join(header) + "\n")
        for row in flat_rows:
            handle.write("\t".join(str(row[column]) for column in header) + "\n")

    return json_path, tsv_path


def main() -> None:
    args = parse_args()
    input_path = Path(args.input)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    test_ids = args.test_ids if args.test_ids else DEFAULT_TEST_IDS
    test_id_set = set(test_ids)

    v_family_map = load_v_family_map(Path(args.summary_tsv))

    records = []
    for record in load_ndjson(input_path):
        runtime = runtime_record(record)
        runtime["v_family"] = v_family_map.get(runtime["full_id"], "")
        records.append(runtime)
    record_by_full_id = {record["full_id"]: record for record in records}

    missing = [test_id for test_id in test_ids if test_id not in record_by_full_id]
    if missing:
        raise SystemExit(f"Missing test IDs in input: {missing}")

    query_records = [record_by_full_id[test_id] for test_id in test_ids]
    candidate_records = [record for record in records if record["full_id"] not in test_id_set]

    if args.same_v_family_only:
        missing_query_v_family = [record["full_id"] for record in query_records if not record.get("v_family")]
        if missing_query_v_family:
            raise SystemExit(
                "Missing V-family annotation for query IDs required by --same-v-family-only: "
                f"{missing_query_v_family}"
            )

    excluded_by_cdrh3_cluster = set()
    if args.exclude_test_homology_via_cdrh3_cluster:
        cdrh3_fasta = output_dir / "all_cdrh3_sequences.fasta"
        cluster_prefix = output_dir / "cdrh3_cluster_result"
        cluster_tmp = output_dir / "cdrh3_cluster_tmp"
        write_cdrh3_fasta(records, cdrh3_fasta)
        run_mmseqs_easy_cluster(
            mmseqs_binary=args.mmseqs_binary,
            input_fasta=cdrh3_fasta,
            cluster_prefix=cluster_prefix,
            tmp_dir=cluster_tmp,
            min_seq_id=args.cdrh3_cluster_min_seq_id,
            coverage=args.cdrh3_cluster_coverage,
            cov_mode=args.cdrh3_cluster_cov_mode,
            threads=args.threads,
        )
        cluster_tsv = output_dir / "cdrh3_cluster_result_cluster.tsv"
        member_to_cluster = parse_cluster_tsv(cluster_tsv)
        test_clusters = {member_to_cluster[test_id] for test_id in test_ids if test_id in member_to_cluster}
        excluded_by_cdrh3_cluster = {
            record["full_id"]
            for record in candidate_records
            if member_to_cluster.get(record["full_id"]) in test_clusters
        }
        candidate_records = [
            record for record in candidate_records if record["full_id"] not in excluded_by_cdrh3_cluster
        ]

    query_fasta = output_dir / "queries_heavy_wo_cdrh3.fasta"
    candidate_fasta = output_dir / "candidates_heavy_wo_cdrh3.fasta"
    query_meta_path = output_dir / "query_metadata.json"
    candidate_meta_path = output_dir / "candidate_metadata.json"

    write_fasta(query_records, query_fasta)
    write_fasta(candidate_records, candidate_fasta)
    write_metadata(query_records, query_meta_path)
    write_metadata(candidate_records, candidate_meta_path)

    print(f"Wrote query FASTA: {query_fasta}")
    print(f"Wrote candidate FASTA: {candidate_fasta}")
    print(f"Wrote query metadata: {query_meta_path}")
    print(f"Wrote candidate metadata: {candidate_meta_path}")
    print(f"Query count: {len(query_records)}")
    print(f"Candidate count: {len(candidate_records)}")
    print(f"Query V-family annotated: {sum(bool(record.get('v_family')) for record in query_records)}/{len(query_records)}")
    print(
        f"Candidate V-family annotated: "
        f"{sum(bool(record.get('v_family')) for record in candidate_records)}/{len(candidate_records)}"
    )
    if args.exclude_test_homology_via_cdrh3_cluster:
        print(f"Excluded by CDRH3 cluster: {len(excluded_by_cdrh3_cluster)}")
    if args.dedup_key != "none":
        print(f"Template deduplication: {args.dedup_key}")
    if args.same_v_family_only:
        print("Hard filter includes: same V-family")

    mmseqs_tsv = Path(args.mmseqs_tsv) if args.mmseqs_tsv else output_dir / "mmseqs_easy_search.tsv"
    if args.run_mmseqs:
        tmp_dir = output_dir / "mmseqs_tmp"
        run_mmseqs_easy_search(
            mmseqs_binary=args.mmseqs_binary,
            query_fasta=query_fasta,
            target_fasta=candidate_fasta,
            output_tsv=mmseqs_tsv,
            tmp_dir=tmp_dir,
            threads=args.threads,
            max_seqs=args.max_seqs,
        )
        print(f"Ran MMseqs2 easy-search and wrote: {mmseqs_tsv}")
    elif not mmseqs_tsv.exists():
        print(
            "MMseqs2 search was not run. To continue, either:\n"
            f"1. run this script with --run-mmseqs, or\n"
            f"2. provide an existing MMseqs2 TSV with --mmseqs-tsv.\n"
            f"Suggested command:\n"
            f"{args.mmseqs_binary} easy-search {query_fasta} {candidate_fasta} {mmseqs_tsv} "
            f"{output_dir / 'mmseqs_tmp'} --threads {args.threads} --max-seqs {args.max_seqs} "
            f"--format-output query,target,pident,alnlen,mismatch,gapopen,qstart,qend,tstart,tend,evalue,bits"
        )
        return

    rows = parse_mmseqs_tsv(mmseqs_tsv)
    query_meta = json.loads(query_meta_path.read_text(encoding="utf-8"))
    candidate_meta = json.loads(candidate_meta_path.read_text(encoding="utf-8"))
    ranked_results, flat_rows = rank_hits(
        rows=rows,
        query_meta=query_meta,
        target_meta=candidate_meta,
        top_m=args.top_m,
        top_k=args.top_k,
        sort_by=args.sort_by,
        hard_filter_seqid=args.hard_filter_seqid,
        max_cdrh3_len_diff=args.max_cdrh3_len_diff,
        dedup_key=args.dedup_key,
        same_v_family_only=args.same_v_family_only,
    )
    ranked_json, ranked_tsv = write_ranked_outputs(output_dir, ranked_results, flat_rows)
    print(f"Wrote ranked JSON: {ranked_json}")
    print(f"Wrote ranked TSV: {ranked_tsv}")


if __name__ == "__main__":
    main()
