"""
Search GitHub band by band of repository sizes and mine every repository (how the v2 dataset was collected).

GitHub returns at most 1000 repositories per query, so the search walks up the repository size in bands (`size:A..B` in KB): every band is searched to its end before
the next one starts, and the band the run is in is written to `band_<run>.txt` in the working directory. Start the same command again after any interruption (Ctrl-C, a
time limit, a crash): it continues in the band where it stopped, repositories that are already processed are skipped and unfinished ones continue first (see the README).
A clean stop is SIGINT (Ctrl-C, or `kill -INT <pid>`, or `timeout -s INT <seconds> ...`): workers finish their commit pair and save their state.

  export GITHUB_TOKEN=$(gh auth token)           # a token with public read access; never write it into a file of the repository
  export PYTARGET_VERSION=v2                      # run name: files are annotated_cases_<name>_<revision>.csv, processed_repositories_<name>_<revision>.txt, repos_<name>_<revision>/
  PYTARGET_REQUIRE_SOURCE_CHANGE=1 PYTARGET_ENV_FAILURE_LIMIT=10 PYTARGET_FILE_FAILURE_LIMIT=3 PYTARGET_MAX_PAIRS=100 \\
      python repository_search/run_bands.py --workers 4 --size-start 1000 --size-step 2000 --size-max 100000

Replay instead of search: `--replay data/mining_start_points.txt` skips the GitHub search and processes exactly the repositories of that file (`owner/name|<commit>` per line), each from the
commit it was started from in the thesis run. The history walk of a repository is deterministic, so this removes the part of the mining that changes with time (which repositories the search
returns, and where their history ends today). It does NOT make the run identical: dependencies are installed as they are today, tests can be flaky, and projects that were deleted or had their
history rewritten cannot be replayed.

Run it from the directory where the outputs should be written (the repository's parent directory is a good choice), on a compute node, never on a login node.
"""
import argparse
import os
import signal
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from repository_search import GitHubSearch as search_module                      # noqa: E402
from repository_search.GitHubSearch import PIPELINE_FIX_REVISION                  # noqa: E402


def band_file(directory, version):
    return Path(directory) / f"band_{version}_{PIPELINE_FIX_REVISION}.txt"


def first_band(directory, version, size_start):
    """Where to start: an explicit --size-start wins, then the band of the previous run, then 0."""
    if size_start is not None:
        return size_start
    path = band_file(directory, version)
    return int(path.read_text().strip() or 0) if path.exists() else 0


def seed_replay(processed_file, lines):
    """Put `owner/name|<commit>` lines into the processed file as unfinished repositories (the miner then starts their history at that commit); a repository that is already in the file (finished or not) is left alone.
    Returns the number of repositories added."""
    from repository_search import processed_log
    known = set(processed_log.read_entries(processed_file))        # finished and unfinished alike: a replay that is started again must not redo them
    added = 0
    for line in lines:
        entry = processed_log.parse_line(line)
        if entry is None or not entry.head or line.lstrip().startswith("#") or entry.name in known:
            continue
        processed_log.mark_started(processed_file, entry.name, entry.head)
        known.add(entry.name)
        added += 1
    return added


def run(searcher, directory, version, lo, step, size_max, stars):
    """Search band after band; returns the first size that was NOT searched (size_max when everything is done)."""
    path = band_file(directory, version)
    while lo < size_max:
        print(f"=== size band {lo}-{lo + step} KB ===", flush=True)
        path.write_text(str(lo))                                   # an interrupted band is searched again next time (processed repositories are skipped)
        searcher.find_and_process_repositories(stars=stars, size_start=lo, size_end=lo + step)
        lo += step
        path.write_text(str(lo))                                   # only reached when the band was searched to its end
    print(f"=== all bands up to {size_max} KB done ===", flush=True)
    return lo


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--version", default=os.environ.get("PYTARGET_VERSION"), help="run name (default $PYTARGET_VERSION)")
    ap.add_argument("--workers", type=int, default=int(os.environ.get("PYTARGET_WORKERS", "1")), help="repositories processed at the same time (default $PYTARGET_WORKERS or 1)")
    ap.add_argument("--max-repos", type=int, default=None, help="stop after this many repositories (trial runs)")
    ap.add_argument("--stars", type=int, default=int(os.environ.get("PYTARGET_STARS", "10")), help="minimum stars (default 10)")
    ap.add_argument("--size-start", type=int, default=None, help="first band starts here, in KB (default: the band of the previous run, else 0)")
    ap.add_argument("--size-step", type=int, default=2000, help="width of one band in KB")
    ap.add_argument("--size-max", type=int, default=100000, help="the last band ends here, in KB")
    ap.add_argument("--replay", default=None, help="file of `owner/name|commit` lines: process exactly these repositories from these commits, without searching GitHub")
    args = ap.parse_args(argv)
    token = os.environ.get("GITHUB_TOKEN", "").strip()
    if not token or not args.version:
        ap.error("set GITHUB_TOKEN and give --version (or PYTARGET_VERSION)")
    signal.signal(signal.SIGINT, signal.default_int_handler)       # a background job of a non-interactive shell starts with SIGINT ignored; the clean stop needs it
    directory = Path.cwd()
    searcher = search_module.GitHubSearch(github_token=token, version=args.version, cwd=str(directory), workers=args.workers, max_repositories=args.max_repos)
    Path(searcher.repository_path).mkdir(parents=True, exist_ok=True)
    if args.replay:
        added = seed_replay(searcher.processed_file, Path(args.replay).read_text(encoding="utf-8").splitlines())
        print(f"Replay: {added} repositories added to {searcher.processed_file}; the unfinished ones are processed from their recorded commit.", flush=True)
        searcher.find_and_process_repositories(stars=args.stars, search=False)
        return
    run(searcher, directory, args.version, first_band(directory, args.version, args.size_start), args.size_step, args.size_max, args.stars)


if __name__ == "__main__":
    main()
