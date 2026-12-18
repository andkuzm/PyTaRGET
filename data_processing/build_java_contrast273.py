"""
The remote-model version of the Java contrast subset: contrast300 without the cases of LGPL-licensed projects (the cases are sent to hosted models, so the licence of the
code in the prompt matters).
The licence of every project is read from the GitHub API (`license.spdx_id`); the result is written to <out>/subset_meta.json next to the case list (`index300` = position in contrast300).

  GITHUB_TOKEN=$(gh auth token) python -m data_processing.build_java_contrast273 --src ~/eval_results_java_llm/contrast300 --out ~/eval_results_java_llm/contrast273

Needs the network (one API request per project). Licences can change on GitHub; the file used in the thesis keeps the values of its time.
"""
import argparse
import json
import os
from pathlib import Path

import requests


def licence_of(repository, token=None, session=requests):
    """SPDX id of a repository's licence ('NOASSERTION' when GitHub names none; None when the request fails)."""
    headers = {"Accept": "application/vnd.github+json", **({"Authorization": f"Bearer {token}"} if token else {})}
    response = session.get(f"https://api.github.com/repos/{repository}", headers=headers, timeout=(10, 60))
    if response.status_code != 200:
        return None
    return ((response.json().get("license") or {}).get("spdx_id")) or "NOASSERTION"


def build(src_meta, rows, licences, excluded="LGPL"):
    """(new rows, new meta) without the cases whose project licence contains `excluded`; licences = {repository: spdx id}."""
    cases, kept_rows = {}, []
    for index in sorted(src_meta["cases"], key=int):
        case = src_meta["cases"][index]
        spdx = licences.get(case["repo"])
        if spdx is None:
            raise RuntimeError(f"no licence for {case['repo']}: the case cannot be judged, run again")
        if excluded in spdx:
            continue
        cases[str(len(cases))] = {**case, "index300": int(index), "license": spdx}
        kept_rows.append(rows[int(index)])
    meta = {"population": src_meta["population"], "source": f"contrast300 without the cases of {excluded}-licensed projects (remote runs only)",
            "excluded_licence": excluded, "cases": cases}
    return kept_rows, meta


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--src", required=True, help="the contrast300 directory (subset_meta.json, splits/test.json)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--exclude", default="LGPL", help="licences containing this text are left out")
    args = ap.parse_args(argv)
    src = Path(args.src)
    meta = json.load(open(src / "subset_meta.json"))
    rows = json.load(open(src / "splits" / "test.json"))
    token = os.environ.get("GITHUB_TOKEN", "").strip() or None
    licences = {repo: licence_of(repo, token) for repo in sorted({c["repo"] for c in meta["cases"].values()})}
    kept_rows, new_meta = build(meta, rows, licences, args.exclude)
    out = Path(args.out)
    (out / "splits").mkdir(parents=True, exist_ok=True)
    with open(out / "splits" / "test.json", "w", encoding="utf-8") as f:
        f.write("[\n" + ",\n".join(json.dumps(r, ensure_ascii=False) for r in kept_rows) + "\n]\n")
    json.dump(new_meta, open(out / "subset_meta.json", "w"), indent=1)
    print(f"{len(kept_rows)} of {len(meta['cases'])} cases kept")


if __name__ == "__main__":
    main()
