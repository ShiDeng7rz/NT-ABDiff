import argparse
import json
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Export ranked H3 template retrieval results to TSV/Markdown tables."
    )
    parser.add_argument(
        "--input-json",
        type=Path,
        required=True,
        help="Path to ranked_h3_templates.json",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        required=True,
        help="Directory for exported tables",
    )
    parser.add_argument(
        "--prefix",
        default="rebuttal_topk_h3_templates",
        help="Output filename prefix",
    )
    return parser.parse_args()


def load_ranked_results(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def export_long_tsv(data: dict, path: Path) -> None:
    header = [
        "query_id",
        "query_cdrh3",
        "query_cdrh3_len",
        "query_v_family",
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
    ]
    lines = ["\t".join(header)]
    for query_id, payload in data.items():
        for hit in payload.get("top_k_hits", []):
            lines.append(
                "\t".join(
                    [
                        query_id,
                        payload.get("query_cdrh3", ""),
                        str(payload.get("query_cdrh3_len", "")),
                        payload.get("query_v_family", ""),
                        str(hit.get("rank", "")),
                        hit.get("hit_id", ""),
                        hit.get("hit_pdb", ""),
                        hit.get("hit_cdrh3", ""),
                        str(hit.get("hit_cdrh3_len", "")),
                        hit.get("hit_v_family", ""),
                        str(hit.get("pident", "")),
                        str(hit.get("bits", "")),
                        str(hit.get("evalue", "")),
                        str(hit.get("alnlen", "")),
                        str(hit.get("length_diff", "")),
                    ]
                )
            )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def export_wide_tsv(data: dict, path: Path) -> None:
    header = ["query_id", "query_cdrh3", "query_cdrh3_len", "query_v_family"]
    for rank in range(1, 9):
        header.extend(
            [
                f"hit{rank}_id",
                f"hit{rank}_cdrh3",
                f"hit{rank}_v_family",
                f"hit{rank}_pident",
                f"hit{rank}_bits",
            ]
        )
    lines = ["\t".join(header)]
    for query_id, payload in data.items():
        row = [
            query_id,
            payload.get("query_cdrh3", ""),
            str(payload.get("query_cdrh3_len", "")),
            payload.get("query_v_family", ""),
        ]
        hits = payload.get("top_k_hits", [])
        for rank in range(8):
            if rank < len(hits):
                hit = hits[rank]
                row.extend(
                    [
                        hit.get("hit_id", ""),
                        hit.get("hit_cdrh3", ""),
                        hit.get("hit_v_family", ""),
                        str(hit.get("pident", "")),
                        str(hit.get("bits", "")),
                    ]
                )
            else:
                row.extend(["", "", "", "", ""])
        lines.append("\t".join(row))
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def export_markdown(data: dict, path: Path) -> None:
    lines = [
        "# Top-K H3 Templates",
        "",
        "| Query | Query V | Query CDRH3 | Rank | Hit | Hit V | Hit CDRH3 | SeqID | Bits |",
        "| --- | --- | --- | ---: | --- | --- | --- | ---: | ---: |",
    ]
    for query_id, payload in data.items():
        hits = payload.get("top_k_hits", [])
        if not hits:
            lines.append(
                f"| {query_id} | {payload.get('query_v_family', '')} | "
                f"{payload.get('query_cdrh3', '')} | - | - | - | - | - | - |"
            )
            continue
        for hit in hits:
            lines.append(
                f"| {query_id} | {payload.get('query_v_family', '')} | "
                f"{payload.get('query_cdrh3', '')} | {hit.get('rank', '')} | "
                f"{hit.get('hit_id', '')} | {hit.get('hit_v_family', '')} | "
                f"{hit.get('hit_cdrh3', '')} | {hit.get('pident', '')} | "
                f"{hit.get('bits', '')} |"
            )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    args = parse_args()
    data = load_ranked_results(args.input_json)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    long_path = args.output_dir / f"{args.prefix}_long.tsv"
    wide_path = args.output_dir / f"{args.prefix}_wide.tsv"
    md_path = args.output_dir / f"{args.prefix}.md"

    export_long_tsv(data, long_path)
    export_wide_tsv(data, wide_path)
    export_markdown(data, md_path)

    print(f"Wrote: {long_path}")
    print(f"Wrote: {wide_path}")
    print(f"Wrote: {md_path}")


if __name__ == "__main__":
    main()
