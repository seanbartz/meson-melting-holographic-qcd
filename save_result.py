#!/usr/bin/env python3
"""
Copy finished outputs into results/ with a record of how they were made.

Generated data (mu_g_*/ caches, scan folders, plots) is ignored by git because the
code can regenerate it. Results that a paper, talk or later comparison relies on
are copied here instead, into results/<YYYY-MM-DD>_<name>/, together with
provenance.json: the git commit, whether the working tree had uncommitted
changes (and the diff, saved as uncommitted.patch), the time, the command line
and the original paths. See results/README.md.

Usage:
    python save_result.py NAME SOURCE [SOURCE ...] [--note TEXT] [--force]

Example:
    python save_result.py axial_T_scan_mu0 \\
        mu_g_440/axial_temperature_scan/axial_temperature_scan_summary.csv \\
        mu_g_440/axial_temperature_scan/axial_peak_positions_vs_temperature.png \\
        mu_g_440/axial_temperature_scan/scan_parameters.txt \\
        --note "default scan after the FWHM fix (PR #14)"
"""
import argparse
import datetime
import json
import os
import re
import shlex
import shutil
import subprocess
import sys
import tempfile

REPO_ROOT = os.path.dirname(os.path.abspath(__file__))
RESULTS_DIR = os.path.join(REPO_ROOT, 'results')
# Files above this size are refused unless --force: large data belongs in a
# GitHub release or Zenodo, not in git history.
MAX_FILE_BYTES = 5 * 1024 * 1024
# Names save_result writes itself; a source with one of them would be overwritten.
RESERVED_NAMES = ('provenance.json', 'uncommitted.patch')


def _git(*args, cwd=REPO_ROOT, strip=True):
    """Output of a git command in the repository, or None if git is unavailable.

    Diffs must be read with strip=False: stripping removes a trailing blank context
    line and leaves a patch that git apply rejects as corrupt.
    """
    try:
        out = subprocess.run(['git', *args], cwd=cwd, capture_output=True, text=True,
                             check=True).stdout
    except (OSError, subprocess.CalledProcessError):
        return None
    return out.strip() if strip else out


def git_state(cwd=REPO_ROOT):
    """
    Commit, branch and uncommitted state of the repository: the diff of tracked files
    (binary-safe, so git apply can restore it) and the untracked, non-ignored files
    outside results/, which a checkout of the commit would not contain.
    """
    diff = _git('diff', '--binary', 'HEAD', cwd=cwd, strip=False) or ''
    status = _git('status', '--porcelain', '--untracked-files=all', cwd=cwd, strip=False) or ''
    untracked = sorted(line[3:] for line in status.splitlines()
                       if line.startswith('?? ') and not line[3:].startswith('results/'))
    return {
        'commit': _git('rev-parse', 'HEAD', cwd=cwd),
        'branch': _git('rev-parse', '--abbrev-ref', 'HEAD', cwd=cwd),
        'dirty': bool(diff) or bool(untracked),
        'diff': diff,
        'untracked': untracked,
    }


def _files_under(path):
    """Every file under path (path itself if it is a file)."""
    if os.path.isfile(path):
        return [path]
    # followlinks: copytree copies the contents of symlinked directories, so check them too
    return [os.path.join(d, f) for d, _, files in os.walk(path, followlinks=True) for f in files]


def save_result(name, sources, note=None, force=False, results_dir=RESULTS_DIR,
                date=None, repo_root=REPO_ROOT):
    """
    Copy sources (files or directories) into results_dir/<date>_<name>/ and write
    provenance.json there. Returns the destination directory.

    Refuses to overwrite an existing destination, a missing source, two sources with
    the same base name, or a file over MAX_FILE_BYTES, unless force is set (force
    never allows a missing source or a name clash).
    """
    if not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9._-]*', name):
        raise ValueError(f"name {name!r}: use letters, digits, '.', '_' and '-' only")
    if not sources:
        raise ValueError("no sources given")
    for src in sources:
        if not os.path.exists(src):
            raise FileNotFoundError(src)
    basenames = [os.path.basename(os.path.normpath(s)) for s in sources]
    if len(set(basenames)) != len(basenames):
        raise ValueError(f"two sources share a base name: {basenames}")
    reserved = [b for b in basenames if b in RESERVED_NAMES]
    if reserved:
        raise ValueError(f"source names {reserved} are written by save_result itself; rename them first")
    if not force:
        big = [f for s in sources for f in _files_under(s) if os.path.getsize(f) > MAX_FILE_BYTES]
        if big:
            raise ValueError(f"files over {MAX_FILE_BYTES // 2**20} MB: {big}; large data belongs in a "
                             "release or Zenodo (or pass --force)")

    date = date or datetime.date.today().isoformat()
    dest = os.path.join(results_dir, f"{date}_{name}")
    if os.path.exists(dest) and not force:
        raise FileExistsError(f"{dest} exists (choose another name or pass --force)")

    # Build the result in a temporary sibling and move it into place only when it is
    # complete: a failed save leaves nothing behind, and --force can take sources from
    # the result it replaces.
    os.makedirs(results_dir, exist_ok=True)
    staging = tempfile.mkdtemp(prefix=f".{date}_{name}.", dir=results_dir)
    try:
        _write_result(staging, name, sources, basenames, note, repo_root)
        if os.path.exists(dest):
            old = staging + '.old'
            os.rename(dest, old)
            os.rename(staging, dest)
            shutil.rmtree(old)
        else:
            os.rename(staging, dest)
    except BaseException:
        shutil.rmtree(staging, ignore_errors=True)
        raise
    return dest


def _write_result(dest, name, sources, basenames, note, repo_root):
    """Copy the sources into dest and write provenance.json (and uncommitted.patch)."""
    for src, base in zip(sources, basenames):
        target = os.path.join(dest, base)
        if os.path.isdir(src):
            shutil.copytree(src, target)
        else:
            shutil.copy2(src, target)

    git = git_state(repo_root)
    if git['diff']:
        with open(os.path.join(dest, 'uncommitted.patch'), 'w') as fh:
            fh.write(git['diff'])
    provenance = {
        'name': name,
        'saved_at': datetime.datetime.now().astimezone().isoformat(timespec='seconds'),
        'git_commit': git['commit'],
        'git_branch': git['branch'],
        'uncommitted_changes': git['dirty'],
        'untracked_files': git['untracked'],
        'command': shlex.join([os.path.basename(sys.executable)] + sys.argv),
        'sources': {base: os.path.relpath(os.path.abspath(src), repo_root)
                    for src, base in zip(sources, basenames)},
        'note': note,
    }
    with open(os.path.join(dest, 'provenance.json'), 'w') as fh:
        json.dump(provenance, fh, indent=2)
        fh.write('\n')


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('name', help="short name, e.g. axial_T_scan_mu0 (the date is prepended)")
    parser.add_argument('sources', nargs='+', help="files or directories to copy")
    parser.add_argument('--note', help="what this result is and why it was saved")
    parser.add_argument('--force', action='store_true',
                        help=f"overwrite an existing result and allow files over {MAX_FILE_BYTES // 2**20} MB")
    args = parser.parse_args(argv)
    try:
        dest = save_result(args.name, args.sources, note=args.note, force=args.force)
    except (ValueError, FileNotFoundError, FileExistsError) as err:
        parser.error(str(err))
    if git_state()['dirty']:
        print("Warning: the working tree has uncommitted changes. Tracked edits are saved in "
              "uncommitted.patch; untracked files are only listed in provenance.json.")
    print(f"Saved to {os.path.relpath(dest, os.getcwd())}")
    print(f"Commit it with: git add {os.path.relpath(dest, os.getcwd())}")


if __name__ == '__main__':
    main()
