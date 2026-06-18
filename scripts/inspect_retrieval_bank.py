import json
import sys
from pathlib import Path


def main():
    path = Path(sys.argv[1])
    data = json.loads(path.read_text())
    num_queries = len(data)
    empty = sum(1 for v in data.values() if len(v) == 0)
    lt8 = sum(1 for v in data.values() if len(v) < 8)
    with_dup = sum(1 for v in data.values() if len(v) != len(set(v)))
    total_dup_slots = sum(len(v) - len(set(v)) for v in data.values())
    print({
        "num_queries": num_queries,
        "empty": empty,
        "lt8": lt8,
        "with_dup": with_dup,
        "total_dup_slots": total_dup_slots,
    })
    shown = 0
    for k, v in data.items():
        if len(v) == 0 or len(v) != len(set(v)):
            print(k, v)
            shown += 1
            if shown == 10:
                break


if __name__ == "__main__":
    main()
