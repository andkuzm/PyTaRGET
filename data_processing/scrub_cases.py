"""
Remove machine-specific paths and secret-looking strings from a mined dataset before it is shared.

    python data_processing/scrub_cases.py mined_cases.csv mined_cases_public.csv [--report scrub_report.json] [--force]

What is replaced (RULES below; the replacement keeps the shape of the text so logs stay readable):
  - the home directory of the miner and its working directories in the pytest output of the broken test (`outdated_test_log`), e.g.
    `/home/<user>/repos_<name>_<revision>/slot2/pkg/mod.py` -> `<REPO>/pkg/mod.py`, `/home/<user>/...` -> `<HOME>/...`;
  - strings that look like access tokens or private keys, in any column. They come from third-party code and logs (example keys in documentation and tests, placeholders such as
    `sk-ant-...`), but GitHub and other hosts block files that contain them, and a real key must never be redistributed.
Columns other than `outdated_test_log` are changed ONLY by the secret rules, and the report counts every replacement per rule and column, so a change of the model input
(`annotated_code`) is visible. The file is streamed row by row (it is several GB), the input is never modified, an existing output is not overwritten without --force, and the output is
checked again with the same patterns before it is accepted (a match left over is an error).
"""
import argparse
import csv
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from data_processing.atomic_io import atomic_path, atomic_write_json      # noqa: E402

LOG = "outdated_test_log"
USER = r"kandrei"            # the account whose paths are in the logs of this dataset (--user changes it)

def rules(user=USER):
    """[(name, pattern, replacement, columns or None for all, hints)]; a rule runs only when one of its `hints` (plain substrings) is in the text, which keeps the pass over several GB fast."""
    u = re.escape(user)
    return [
        # the worker's slot number stays (`<REPO>/slot2`): it names no one, and dropping it would make log lines equal that were different, which changes what the filter's cap step groups together
        ("miner_repo_dir", re.compile(rf"/gpfs/[\w./-]*?/{u}/repos_[\w.-]+/(slot\d+)"), r"<REPO>/\1", (LOG,), (user,)),
        ("miner_repo_dir_nospace", re.compile(rf"/gpfs/[\w./-]*?/{u}/repos_[\w.-]+"), "<REPO>", (LOG,), (user,)),
        ("home_directory", re.compile(rf"(?:/gpfs/[\w.-]+/home|/home|/Users)/{u}(?=/|\b)"), "<HOME>", (LOG,), (user,)),
        # pytest shortens long paths to `/gpfs/.../home/kand...`: a fragment of the name is still a part of it
        ("home_directory_truncated", re.compile(rf"(?:/gpfs/[\w.-]+/home|/home)/(?:{'|'.join(re.escape(user[:i]) for i in range(len(user) - 1, 0, -1))})\.\.\."), "<HOME>/...", (LOG,), ("...",)),
        ("user_name", re.compile(rf"\b{u}\b"), "<USER>", (LOG,), (user,)),
        ("github_token", re.compile(r"\bgh[pousr]_[A-Za-z0-9]{20,}"), lambda m: m.group()[:4] + "<REDACTED>", None, ("ghp_", "gho_", "ghu_", "ghs_", "ghr_")),
        ("github_pat", re.compile(r"\bgithub_pat_[A-Za-z0-9_]{20,}"), "github_pat_<REDACTED>", None, ("github_pat_",)),
        ("anthropic_key", re.compile(r"\bsk-ant-[A-Za-z0-9_-]{8,}"), "sk-ant-<REDACTED>", None, ("sk-ant-",)),
        ("openrouter_key", re.compile(r"\bsk-or-v1-[A-Za-z0-9]{8,}"), "sk-or-v1-<REDACTED>", None, ("sk-or-v1-",)),
        ("openai_key", re.compile(r"\bsk-(?:proj-)?[A-Za-z0-9_-]{32,}"), "sk-<REDACTED>", None, ("sk-",)),
        ("huggingface_token", re.compile(r"\bhf_[A-Za-z0-9]{30,}"), "hf_<REDACTED>", None, ("hf_",)),
        ("aws_access_key", re.compile(r"\b(?:AKIA|ASIA)[0-9A-Z]{16}\b"), lambda m: m.group()[:4] + "<REDACTED>", None, ("AKIA", "ASIA")),
        ("slack_token", re.compile(r"\bxox[baprs]-[A-Za-z0-9-]{10,}"), "xox-<REDACTED>", None, ("xox",)),
        ("google_api_key", re.compile(r"\bAIza[0-9A-Za-z_-]{35}"), "AIza<REDACTED>", None, ("AIza",)),
        ("private_key_block", re.compile(r"-----BEGIN ([A-Z ]*)PRIVATE KEY-----[\s\S]*?-----END \1PRIVATE KEY-----"), "[PRIVATE KEY REMOVED]", None, ("PRIVATE KEY-----",)),
        ("private_key_header", re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----"), "[PRIVATE KEY HEADER REMOVED]", None, ("PRIVATE KEY-----",)),
    ]


def scrub_text(text, column, rule_list, counts=None):
    """The text with every applicable rule applied; counts[(rule, column)] += replacements."""
    for name, pattern, replacement, columns, hints in rule_list:
        if (columns is not None and column not in columns) or not any(h in text for h in hints):
            continue
        text, n = pattern.subn(replacement, text)
        if n and counts is not None:
            counts[(name, column)] += n
    return text


def leftovers(text, column, rule_list):
    """Rules that still match a text after scrubbing (the replacements themselves must not match any rule)."""
    return [name for name, pattern, _, columns, hints in rule_list if (columns is None or column in columns) and any(h in text for h in hints) and pattern.search(text)]


def scrub_file(source, destination, user=USER, force=False):
    csv.field_size_limit(sys.maxsize)
    rule_list = rules(user)
    counts, changed_rows, rows, model_input_rows = Counter(), 0, 0, []
    with open(source, newline="", encoding="utf-8") as f, atomic_path(destination) as temporary:
        reader = csv.reader(f, delimiter="|")
        header = next(reader)
        with open(temporary, "w", newline="", encoding="utf-8") as out:
            writer = csv.writer(out, delimiter="|", quoting=csv.QUOTE_ALL, lineterminator="\n")
            writer.writerow(header)
            for row in reader:
                rows += 1
                new = [scrub_text(v, name, rule_list, counts) for name, v in zip(header, row)]
                if len(new) < len(row):
                    new += row[len(new):]
                for name, v, before in zip(header, new, row):
                    if v != before:                                    # a cell no rule touched cannot hold a match
                        left = leftovers(v, name, rule_list)
                        if left:
                            raise RuntimeError(f"row {rows}: {left} still match in column {name} after scrubbing")
                        if name != LOG:
                            model_input_rows.append(rows)
                changed_rows += new != row
                writer.writerow(new)
    by_rule = defaultdict(dict)
    for (rule, column), n in sorted(counts.items()):
        by_rule[rule][column] = n
    return {"input": Path(source).name, "output": Path(destination).name,      # names only: a path would carry the account name the scrub removes
             "rows": rows, "rows_changed": changed_rows, "rows_with_changed_model_input": sorted(set(model_input_rows)), "replacements": dict(by_rule),
            "columns_changed_by_secret_rules": sorted({c for (r, c), n in counts.items() if r not in ("miner_repo_dir", "miner_repo_dir_nospace", "home_directory", "home_directory_truncated", "user_name")})}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("input")
    ap.add_argument("output")
    ap.add_argument("--user", default=USER, help="account name whose paths are removed from the logs (default %(default)s)")
    ap.add_argument("--report", help="JSON report (default <output>.scrub_report.json)")
    ap.add_argument("--force", action="store_true", help="overwrite an existing output")
    args = ap.parse_args(argv)
    if Path(args.output).exists() and not args.force:
        ap.error(f"{args.output} exists (use --force)")
    report = scrub_file(args.input, args.output, args.user, args.force)
    atomic_write_json(args.report or f"{args.output}.scrub_report.json", report)
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
