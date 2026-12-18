"""
Compare two mined case files by what identifies a case: (repository, file, test, broken commit, repaired commit).

    python data_processing/compare_cases.py mined_cases.csv replayed_cases.csv [--show 10]

Prints how many cases the files share and, per repository, the cases that only one of them has; exit status 0 when the sets are equal, 1 otherwise. Row order and the text of the
columns are not compared (the order depends on the order in which parallel workers finish). Streams both files; only the keys are kept in memory.
"""
import argparse
import csv
import sys
from collections import defaultdict

KEY = ("repository_name", "relative_path", "test_name", "broken_hash", "repaired_hash")


def keys(path):
    csv.field_size_limit(sys.maxsize)
    found = set()
    with open(path, newline="", encoding="utf-8") as f:
        reader = csv.reader(f, delimiter="|")
        header = next(reader)
        index = [header.index(name) for name in KEY]
        for row in reader:
            found.add(tuple(row[i] for i in index))
    return found


def compare(a, b):
    """(shared, only in a, only in b) as sets of keys."""
    return a & b, a - b, b - a


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("first")
    ap.add_argument("second")
    ap.add_argument("--show", type=int, default=10, help="repositories to list with their differences")
    args = ap.parse_args(argv)
    a, b = keys(args.first), keys(args.second)
    shared, only_a, only_b = compare(a, b)
    print(f"{args.first}: {len(a)} cases | {args.second}: {len(b)} cases | shared {len(shared)} | only in first {len(only_a)} | only in second {len(only_b)}")
    per_repo = defaultdict(lambda: [0, 0])
    for k in only_a:
        per_repo[k[0]][0] += 1
    for k in only_b:
        per_repo[k[0]][1] += 1
    for repo, (x, y) in sorted(per_repo.items(), key=lambda kv: -(kv[1][0] + kv[1][1]))[:args.show]:
        print(f"  {repo}: {x} only in first, {y} only in second")
    return 0 if not only_a and not only_b else 1


if __name__ == "__main__":
    sys.exit(main())
