import argparse
import json
from pathlib import Path

import numpy as np
from numba import njit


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
            "Find the top-k non-test antibodies whose heavy-chain framework "
            "regions (FR1-4) are most similar to each test sample, then export "
            "their CDRH3 sequences."
        )
    )
    parser.add_argument(
        "--input",
        default="sabdab_all.json",
        help="Path to the NDJSON SAbDab summary file.",
    )
    parser.add_argument(
        "--output-tsv",
        default="top8_cdrh3_by_framework.tsv",
        help="Path to the flat TSV output.",
    )
    parser.add_argument(
        "--output-json",
        default="top8_cdrh3_by_framework.json",
        help="Path to the grouped JSON output.",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=8,
        help="Number of nearest neighbors to export per test sample.",
    )
    parser.add_argument(
        "--test-id",
        action="append",
        dest="test_ids",
        help="Repeatable test sample ID. Defaults to the 19 IDs from the request.",
    )
    return parser.parse_args()


def build_full_id(record: dict) -> str:
    base_pdb = record["pdb"].split("_")[0]
    parts = [base_pdb, record["heavy_chain"]]
    light_chain = record.get("light_chain") or ""
    if light_chain:
        parts.append(light_chain)
    antigen_chains = record.get("antigen_chains") or []
    antigen_part = "".join(antigen_chains)
    if antigen_part:
        parts.append(antigen_part)
    return "_".join(parts)


def split_heavy_frameworks(record: dict) -> list[str]:
    seq = record["heavy_chain_seq"]
    cdrh1_start, cdrh1_end = record["cdrh1_pos"]
    cdrh2_start, cdrh2_end = record["cdrh2_pos"]
    cdrh3_start, cdrh3_end = record["cdrh3_pos"]
    return [
        seq[: cdrh1_start - 1],
        seq[cdrh1_end : cdrh2_start - 1],
        seq[cdrh2_end : cdrh3_start - 1],
        seq[cdrh3_end :],
    ]


def encode_segments(segments: list[str]) -> list[np.ndarray]:
    return [np.frombuffer(segment.encode("ascii"), dtype=np.uint8) for segment in segments]


def load_records(input_path: Path) -> list[dict]:
    records: list[dict] = []
    with input_path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            record = json.loads(line)
            required_fields = [
                "pdb",
                "heavy_chain",
                "heavy_chain_seq",
                "cdrh1_pos",
                "cdrh2_pos",
                "cdrh3_pos",
                "cdrh3_seq",
            ]
            if not all(field in record for field in required_fields):
                continue
            record["full_id"] = build_full_id(record)
            framework_segments = split_heavy_frameworks(record)
            record["framework_segments"] = framework_segments
            record["framework_length"] = sum(len(segment) for segment in framework_segments)
            records.append(record)
    return records


def pack_region_arrays(records: list[dict], region_index: int) -> tuple[np.ndarray, np.ndarray]:
    lengths = np.array(
        [len(record["framework_segments"][region_index]) for record in records],
        dtype=np.int32,
    )
    max_len = int(lengths.max()) if len(lengths) else 0
    data = np.zeros((len(records), max_len), dtype=np.uint8)
    for row_index, record in enumerate(records):
        encoded = np.frombuffer(
            record["framework_segments"][region_index].encode("ascii"),
            dtype=np.uint8,
        )
        data[row_index, : len(encoded)] = encoded
    return data, lengths


@njit(cache=True)
def levenshtein_distance_padded(
    a_data: np.ndarray,
    a_len: int,
    b_data: np.ndarray,
    b_len: int,
) -> int:
    prev = np.empty(b_len + 1, dtype=np.int32)
    curr = np.empty(b_len + 1, dtype=np.int32)

    for j in range(b_len + 1):
        prev[j] = j

    for i in range(1, a_len + 1):
        curr[0] = i
        ai = a_data[i - 1]
        for j in range(1, b_len + 1):
            cost = 0 if ai == b_data[j - 1] else 1
            delete_cost = prev[j] + 1
            insert_cost = curr[j - 1] + 1
            replace_cost = prev[j - 1] + cost
            best = delete_cost
            if insert_cost < best:
                best = insert_cost
            if replace_cost < best:
                best = replace_cost
            curr[j] = best
        tmp = prev
        prev = curr
        curr = tmp

    return prev[b_len]


@njit(cache=True)
def score_query_against_all(
    q1: np.ndarray,
    q1_len: int,
    q2: np.ndarray,
    q2_len: int,
    q3: np.ndarray,
    q3_len: int,
    q4: np.ndarray,
    q4_len: int,
    r1: np.ndarray,
    r1_lens: np.ndarray,
    r2: np.ndarray,
    r2_lens: np.ndarray,
    r3: np.ndarray,
    r3_lens: np.ndarray,
    r4: np.ndarray,
    r4_lens: np.ndarray,
    excluded: np.ndarray,
) -> np.ndarray:
    n = r1.shape[0]
    scores = np.empty(n, dtype=np.float64)

    for i in range(n):
        if excluded[i]:
            scores[i] = -1.0
            continue

        total_dist = 0
        total_den = 0

        total_dist += levenshtein_distance_padded(q1, q1_len, r1[i], r1_lens[i])
        total_den += q1_len if q1_len > r1_lens[i] else r1_lens[i]

        total_dist += levenshtein_distance_padded(q2, q2_len, r2[i], r2_lens[i])
        total_den += q2_len if q2_len > r2_lens[i] else r2_lens[i]

        total_dist += levenshtein_distance_padded(q3, q3_len, r3[i], r3_lens[i])
        total_den += q3_len if q3_len > r3_lens[i] else r3_lens[i]

        total_dist += levenshtein_distance_padded(q4, q4_len, r4[i], r4_lens[i])
        total_den += q4_len if q4_len > r4_lens[i] else r4_lens[i]

        if total_den == 0:
            scores[i] = 1.0
        else:
            scores[i] = 1.0 - (total_dist / total_den)

    return scores


def get_query_arrays(record: dict) -> tuple[list[np.ndarray], list[int]]:
    encoded = encode_segments(record["framework_segments"])
    lengths = [len(segment) for segment in record["framework_segments"]]
    return encoded, lengths


def main() -> None:
    args = parse_args()
    input_path = Path(args.input)
    output_tsv = Path(args.output_tsv)
    output_json = Path(args.output_json)
    test_ids = args.test_ids if args.test_ids else DEFAULT_TEST_IDS
    test_id_set = set(test_ids)

    records = load_records(input_path)
    record_by_full_id = {record["full_id"]: record for record in records}

    missing_test_ids = [test_id for test_id in test_ids if test_id not in record_by_full_id]
    if missing_test_ids:
        raise SystemExit(f"Missing test IDs in input: {missing_test_ids}")

    candidate_records = [record for record in records if record["full_id"] not in test_id_set]
    candidate_full_ids = np.array([record["full_id"] for record in candidate_records], dtype=object)

    region1, region1_lens = pack_region_arrays(candidate_records, 0)
    region2, region2_lens = pack_region_arrays(candidate_records, 1)
    region3, region3_lens = pack_region_arrays(candidate_records, 2)
    region4, region4_lens = pack_region_arrays(candidate_records, 3)

    excluded = np.zeros(len(candidate_records), dtype=np.bool_)

    grouped_results: dict[str, dict] = {}
    flat_rows: list[dict] = []

    for test_id in test_ids:
        query_record = record_by_full_id[test_id]
        query_segments, query_lengths = get_query_arrays(query_record)
        scores = score_query_against_all(
            query_segments[0],
            query_lengths[0],
            query_segments[1],
            query_lengths[1],
            query_segments[2],
            query_lengths[2],
            query_segments[3],
            query_lengths[3],
            region1,
            region1_lens,
            region2,
            region2_lens,
            region3,
            region3_lens,
            region4,
            region4_lens,
            excluded,
        )

        top_k = min(args.top_k, len(candidate_records))
        top_indices = np.argpartition(scores, -top_k)[-top_k:]
        top_indices = top_indices[np.argsort(scores[top_indices])[::-1]]

        neighbors = []
        for rank, idx in enumerate(top_indices, start=1):
            hit = candidate_records[int(idx)]
            neighbor = {
                "rank": rank,
                "hit_id": hit["full_id"],
                "hit_pdb_field": hit["pdb"],
                "similarity": round(float(scores[idx]), 6),
                "hit_cdrh3": hit["cdrh3_seq"],
                "hit_heavy_chain": hit["heavy_chain"],
                "hit_light_chain": hit.get("light_chain", ""),
                "hit_antigen_chains": hit.get("antigen_chains", []),
            }
            neighbors.append(neighbor)
            flat_rows.append(
                {
                    "query_id": test_id,
                    "query_cdrh3": query_record["cdrh3_seq"],
                    "rank": rank,
                    "hit_id": hit["full_id"],
                    "hit_pdb_field": hit["pdb"],
                    "similarity": neighbor["similarity"],
                    "hit_cdrh3": hit["cdrh3_seq"],
                }
            )

        grouped_results[test_id] = {
            "query_pdb_field": query_record["pdb"],
            "query_cdrh3": query_record["cdrh3_seq"],
            "neighbors": neighbors,
        }

    output_tsv.parent.mkdir(parents=True, exist_ok=True)
    with output_tsv.open("w", encoding="utf-8", newline="") as handle:
        header = [
            "query_id",
            "query_cdrh3",
            "rank",
            "hit_id",
            "hit_pdb_field",
            "similarity",
            "hit_cdrh3",
        ]
        handle.write("\t".join(header) + "\n")
        for row in flat_rows:
            handle.write("\t".join(str(row[column]) for column in header) + "\n")

    with output_json.open("w", encoding="utf-8") as handle:
        json.dump(grouped_results, handle, indent=2, ensure_ascii=False)

    print(f"Loaded {len(records)} records from {input_path}")
    print(f"Used {len(candidate_records)} candidate records after excluding {len(test_id_set)} test samples")
    print(f"Wrote TSV to {output_tsv}")
    print(f"Wrote JSON to {output_json}")


if __name__ == "__main__":
    main()
