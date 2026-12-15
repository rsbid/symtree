#!/usr/bin/env python3
"""Run the golden parity suite against every supported CatBoost version.

Each version is trained from scratch by `scripts/gen_corpus.py` into a scratch
directory, then the Rust golden and cross-format tests score that corpus with
`SYMTREE_CORPUS` pointing at it. The committed corpora are never touched.

The version list lives in `ci/version-matrix/versions.toml`. Adding a release
is appending its number there after a green run; until then the crate does not
claim it.

Usage:
    python3 scripts/version_matrix.py
    python3 scripts/version_matrix.py --versions 1.2.10
    python3 scripts/version_matrix.py --venv /path/to/venv --no-install
"""

from __future__ import annotations

import argparse
import datetime
import json
import os
import platform
import re
import shutil
import socket
import subprocess
import sys
import tomllib
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_VERSIONS = ROOT / "ci" / "version-matrix" / "versions.toml"
DEFAULT_RESULTS = ROOT / "ci" / "version-matrix" / "results"
DEFAULT_SCRATCH = ROOT / "target" / "version-matrix"
DEFAULT_VENV = DEFAULT_SCRATCH / "venv"
CORPORA = (ROOT / "corpus" / "v1", ROOT / "corpus" / "v2")
GENERATOR = ROOT / "scripts" / "gen_corpus.py"

TSV_COLUMNS = (
    "version",
    "case",
    "catboost",
    "python",
    "numpy",
    "generation",
    "golden",
    "cross_format",
    "detail",
)


@dataclass(frozen=True)
class Run:
    """One subprocess result, flattened for a TSV cell."""

    ok: bool
    detail: str = ""

    @classmethod
    def from_completed(cls, completed: subprocess.CompletedProcess[str]) -> "Run":
        if completed.returncode == 0:
            return cls(ok=True)
        output = (completed.stderr or completed.stdout).strip().splitlines()
        detail = output[-1] if output else f"exit {completed.returncode}"
        return cls(ok=False, detail=" ".join(detail.split()))


def run(command: list[str], *, env: dict[str, str] | None = None) -> Run:
    return Run.from_completed(
        subprocess.run(
            command,
            cwd=ROOT,
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
    )


def output(command: list[str]) -> str:
    completed = subprocess.run(
        command,
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=True,
    )
    return completed.stdout.strip()


def load_versions(path: Path) -> tuple[list[str], str]:
    document = tomllib.loads(path.read_text(encoding="utf-8"))
    versions = list(document["versions"])
    baseline = str(document["baseline"])
    if not versions:
        raise SystemExit(f"{path}: the version list is empty")
    if baseline not in versions:
        raise SystemExit(f"{path}: the baseline {baseline} is not in the version list")
    return versions, baseline


def catboost_version(python: Path) -> str:
    try:
        return output([str(python), "-c", "import catboost; print(catboost.__version__)"])
    except subprocess.CalledProcessError:
        return ""


def ensure_venv(base_python: str, venv: Path) -> Path:
    python = venv / "bin" / "python"
    if python.exists():
        return python
    print(f"creating venv at {venv}", file=sys.stderr)
    completed = subprocess.run(
        [base_python, "-m", "venv", str(venv)],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    if completed.returncode != 0 or not python.exists():
        message = (completed.stderr or completed.stdout).strip()
        raise SystemExit(f"cannot create a venv with {base_python}: {message}")
    return python


def ensure_catboost(python: Path, version: str, *, install: bool) -> None:
    found = catboost_version(python)
    if found == version:
        return
    if not install:
        raise SystemExit(
            f"the venv has catboost {found or 'missing'}, expected {version}; "
            "drop --no-install or install it yourself"
        )
    print(f"installing catboost=={version} into {python.parent.parent}", file=sys.stderr)
    # A venv that already has CatBoost has its dependencies; reinstalling them
    # for every supported release would dominate the run.
    extra = ["--no-deps"] if found else []
    completed = subprocess.run(
        [
            str(python),
            "-m",
            "pip",
            "install",
            "--quiet",
            "--force-reinstall",
            *extra,
            f"catboost=={version}",
        ],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    if completed.returncode != 0:
        message = (completed.stderr or completed.stdout).strip()
        raise SystemExit(f"cannot install catboost=={version}: {message}")
    found = catboost_version(python)
    if found != version:
        raise SystemExit(f"pip reported success but the venv has catboost {found}")


def manifest_version(case_dir: Path) -> str:
    text = (case_dir / "manifest.toml").read_text(encoding="utf-8")
    match = re.search(r'^catboost_version = "([^"]+)"$', text, re.MULTILINE)
    return match.group(1) if match else ""


def corpus_cases() -> dict[str, Path]:
    cases = {}
    for corpus in CORPORA:
        for path in sorted(corpus.iterdir()):
            if path.is_dir():
                if path.name in cases:
                    raise SystemExit(f"duplicate corpus case: {path.name}")
                cases[path.name] = path
    if not cases:
        raise SystemExit("no corpus cases")
    return cases


def check_baseline(baseline: str) -> None:
    mismatched = [name for name, path in corpus_cases().items() if manifest_version(path) != baseline]
    if mismatched:
        raise SystemExit(
            f"the committed corpus does not match CatBoost {baseline}; regenerate it or fix "
            f"ci/version-matrix/versions.toml (cases: {', '.join(mismatched)})"
        )


def cargo_test(scratch: Path, version: str, case: str, test: str, target: str) -> Run:
    environment = dict(os.environ)
    environment["SYMTREE_CORPUS"] = str(scratch / version)
    environment["SYMTREE_CASE"] = case
    return Run.from_completed(
        subprocess.run(
            ["cargo", "test", "-p", "symtree", "--test", target, "--locked", "--quiet", test],
            cwd=ROOT,
            env=environment,
            capture_output=True,
            text=True,
            check=False,
        )
    )


def generate(python: Path, scratch: Path, version: str, baseline: str, case: str) -> Run:
    command = [
        str(python),
        str(GENERATOR),
        "--output",
        str(scratch / version),
        "--case",
        case,
    ]
    if version != baseline:
        command.append("--force-version")
    result = run(command)
    if not result.ok:
        return result
    found = manifest_version(scratch / version / case)
    if found != version:
        return Run(ok=False, detail=f"manifest records catboost {found}, expected {version}")
    return Run(ok=True)


def names_check(scratch: Path, version: str) -> Run:
    environment = dict(os.environ)
    environment["SYMTREE_CORPUS"] = str(scratch / version)
    environment.pop("SYMTREE_CASE", None)
    return Run.from_completed(
        subprocess.run(
            [
                "cargo",
                "test",
                "-p",
                "symtree",
                "--test",
                "golden",
                "--locked",
                "--quiet",
                "feature_names_are_read_from_a_real_container",
            ],
            cwd=ROOT,
            env=environment,
            capture_output=True,
            text=True,
            check=False,
        )
    )


def mark(run_result: Run) -> str:
    return "ok" if run_result.ok else "FAIL"


def write_tsv(path: Path, rows: list[dict[str, str]]) -> None:
    lines = ["\t".join(TSV_COLUMNS)]
    for row in rows:
        lines.append("\t".join(row[column] for column in TSV_COLUMNS))
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_environment(path: Path, *, versions: list[str], baseline: str, python: Path) -> None:
    cpu = platform.processor()
    try:
        for line in Path("/proc/cpuinfo").read_text(encoding="utf-8").splitlines():
            if line.startswith("model name"):
                cpu = line.split(":", 1)[1].strip()
                break
    except OSError:
        pass
    lines = [
        "# Generated by scripts/version_matrix.py. Do not edit.",
        "[run]",
        f'date = "{datetime.datetime.now(datetime.UTC).strftime("%Y-%m-%dT%H:%M:%SZ")}"',
        f"host = {json.dumps(socket.gethostname())}",
        f"kernel = {json.dumps(platform.release())}",
        f"baseline = {json.dumps(baseline)}",
        f"versions = {json.dumps(versions)}",
        "",
        "[python]",
        f"version = {json.dumps(output([str(python), '-c', 'import platform; print(platform.python_version())']))}",
        f"numpy = {json.dumps(output([str(python), '-c', 'import numpy; print(numpy.__version__)']))}",
        "",
        "[machine]",
        f"cpu = {json.dumps(cpu)}",
        "",
    ]
    path.write_text("\n".join(lines), encoding="utf-8")


def print_markdown(versions: list[str], rows: list[dict[str, str]]) -> None:
    cells: dict[tuple[str, str], str] = {}
    for row in rows:
        ok = (
            row["generation"] == "ok"
            and row["golden"] == "ok"
            and row["cross_format"] != "FAIL"
        )
        cells[(row["version"], row["case"])] = "✓" if ok else "✗"
    cases = sorted({row["case"] for row in rows})
    print("| case | " + " | ".join(versions) + " |")
    print("|---|" + "|".join(":---:" for _ in versions) + "|")
    for case in cases:
        marks = " | ".join(cells.get((version, case), "") for version in versions)
        print(f"| `{case}` | {marks} |")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--versions",
        nargs="+",
        metavar="VERSION",
        help="override the list in ci/version-matrix/versions.toml",
    )
    parser.add_argument(
        "--python",
        default=sys.executable or "python3",
        help="interpreter used to create the venv (default: this interpreter)",
    )
    parser.add_argument(
        "--venv",
        type=Path,
        default=DEFAULT_VENV,
        help=f"venv with CatBoost (default: {DEFAULT_VENV})",
    )
    parser.add_argument(
        "--no-install",
        action="store_true",
        help="do not run pip; fail if the venv has the wrong CatBoost",
    )
    parser.add_argument(
        "--scratch",
        type=Path,
        default=DEFAULT_SCRATCH,
        help=f"scratch corpus root (default: {DEFAULT_SCRATCH})",
    )
    parser.add_argument(
        "--results",
        type=Path,
        default=DEFAULT_RESULTS,
        help=f"results directory (default: {DEFAULT_RESULTS})",
    )
    arguments = parser.parse_args()

    versions, baseline = load_versions(DEFAULT_VERSIONS)
    if arguments.versions:
        versions = arguments.versions
        if baseline not in versions:
            raise SystemExit(f"the baseline {baseline} is missing from --versions")
    check_baseline(baseline)

    python = ensure_venv(arguments.python, arguments.venv)
    arguments.results.mkdir(parents=True, exist_ok=True)

    rows: list[dict[str, str]] = []
    names: dict[str, Run] = {}
    failed = False
    for version in versions:
        # The version directory is reused; stale cases must not leak.
        shutil.rmtree(arguments.scratch / version, ignore_errors=True)
        ensure_catboost(python, version, install=not arguments.no_install)
        python_version = output(
            [str(python), "-c", "import platform; print(platform.python_version())"]
        )
        numpy = output([str(python), "-c", "import numpy; print(numpy.__version__)"])
        print(f"== catboost {version}", file=sys.stderr)
        for case in sorted(corpus_cases()):
            generation = generate(python, arguments.scratch, version, baseline, case)
            has_json = (arguments.scratch / version / case / "model.json").exists()
            if generation.ok:
                golden = cargo_test(
                    arguments.scratch,
                    version,
                    case,
                    "golden_corpus_matches_the_reference",
                    "golden",
                )
                cross = (
                    cargo_test(
                        arguments.scratch,
                        version,
                        case,
                        "cbm_matches_json_on_the_corpus",
                        "cross_format",
                    )
                    if has_json
                    else Run(ok=True, detail="cbm-only")
                )
            else:
                golden = Run(ok=False, detail="not run after generation")
                cross = Run(ok=False, detail="not run after generation")
            case_ok = generation.ok and golden.ok and cross.ok
            failed = failed or not case_ok
            detail = generation.detail or golden.detail or ("" if cross.ok else cross.detail)
            rows.append(
                {
                    "version": version,
                    "case": case,
                    "catboost": version,
                    "python": python_version,
                    "numpy": numpy,
                    "generation": mark(generation),
                    "golden": mark(golden),
                    "cross_format": mark(cross) if has_json else "n/a",
                    "detail": detail,
                }
            )
            print(f"  {case}: {'ok' if case_ok else 'FAIL'}", file=sys.stderr)
        names[version] = names_check(arguments.scratch, version)
        failed = failed or not names[version].ok

    date = datetime.datetime.now(datetime.UTC).strftime("%Y-%m-%d")
    stem = f"{date}-{socket.gethostname()}"
    tsv_path = arguments.results / f"{stem}.tsv"
    environment_path = arguments.results / f"{stem}.toml"
    write_tsv(tsv_path, rows)
    write_environment(environment_path, versions=versions, baseline=baseline, python=python)

    print()
    print_markdown(versions, rows)
    print()
    for version in versions:
        version_rows = [row for row in rows if row["version"] == version]
        golden_ok = sum(row["golden"] == "ok" for row in version_rows)
        json_rows = [row for row in version_rows if row["cross_format"] != "n/a"]
        cross_ok = sum(row["cross_format"] == "ok" for row in json_rows)
        print(
            f"{version}: golden {golden_ok}/{len(version_rows)}, "
            f"cross-format {cross_ok}/{len(json_rows)}, "
            f"names {'ok' if names[version].ok else 'FAIL'}"
        )
    print()
    print(f"raw: {tsv_path}")
    print(f"env: {environment_path}")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
