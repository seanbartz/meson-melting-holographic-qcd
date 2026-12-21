"""results/ is tracked by git and save_result.py records provenance."""
import json
import os
import subprocess

import pytest

import save_result as S

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


@pytest.mark.parametrize('path', ['results/x/summary.csv', 'results/x/plot.png', 'results/x/plots/a.pdf',
                                  'results/x/data/b.csv'])
def test_results_folder_is_not_ignored(path):
    r = subprocess.run(['git', 'check-ignore', '-q', '--no-index', path], cwd=REPO)
    assert r.returncode == 1, f"{path} is ignored by .gitignore"


@pytest.mark.parametrize('path', ['mu_g_440/axial_data/a.csv', 'scan.png', 'plots/a.pdf'])
def test_generated_output_is_still_ignored(path):
    r = subprocess.run(['git', 'check-ignore', '-q', '--no-index', path], cwd=REPO)
    assert r.returncode == 0, f"{path} is no longer ignored"


def test_save_result_copies_files_and_writes_provenance(tmp_path):
    src = tmp_path / 'scan'
    src.mkdir()
    (src / 'summary.csv').write_text('T,omega\n10,1717\n')
    (src / 'spectra').mkdir()
    (src / 'spectra' / 'T10.png').write_bytes(b'png')
    dest = S.save_result('demo', [str(src / 'summary.csv'), str(src / 'spectra')], note='test',
                         results_dir=str(tmp_path / 'results'), date='2026-01-02')
    assert os.path.basename(dest) == '2026-01-02_demo'
    assert (tmp_path / 'results' / '2026-01-02_demo' / 'summary.csv').read_text().startswith('T,omega')
    assert (tmp_path / 'results' / '2026-01-02_demo' / 'spectra' / 'T10.png').exists()
    prov = json.loads((tmp_path / 'results' / '2026-01-02_demo' / 'provenance.json').read_text())
    assert prov['note'] == 'test'
    assert set(prov['sources']) == {'summary.csv', 'spectra'}
    assert len(prov['git_commit']) == 40
    assert isinstance(prov['uncommitted_changes'], bool)


def test_save_result_refuses_unsafe_requests(tmp_path, monkeypatch):
    f = tmp_path / 'a.csv'
    f.write_text('x')
    kw = dict(results_dir=str(tmp_path / 'results'), date='2026-01-02')
    S.save_result('demo', [str(f)], **kw)
    with pytest.raises(FileExistsError):
        S.save_result('demo', [str(f)], **kw)
    S.save_result('demo', [str(f)], force=True, **kw)          # deliberate replacement
    with pytest.raises(FileNotFoundError):
        S.save_result('other', [str(tmp_path / 'missing.csv')], **kw)
    with pytest.raises(ValueError):
        S.save_result('../escape', [str(f)], **kw)
    (tmp_path / 'sub').mkdir()
    (tmp_path / 'sub' / 'a.csv').write_text('y')
    with pytest.raises(ValueError):
        S.save_result('clash', [str(f), str(tmp_path / 'sub' / 'a.csv')], **kw)
    monkeypatch.setattr(S, 'MAX_FILE_BYTES', 0)
    with pytest.raises(ValueError):
        S.save_result('big', [str(f)], **kw)


def _repo(tmp_path):
    """A small git repository whose tracked file ends in a blank line."""
    repo = tmp_path / 'repo'
    repo.mkdir()
    run = lambda *a: subprocess.run(['git', *a], cwd=repo, check=True, capture_output=True)
    run('init', '-q')
    run('config', 'user.email', 't@example.com')
    run('config', 'user.name', 't')
    (repo / 'model.py').write_text('a = 1\nb = 2\n\n')
    (repo / 'blob.bin').write_bytes(bytes(range(256)))
    run('add', '.')
    run('commit', '-qm', 'init')
    return repo, run


def test_uncommitted_patch_applies_and_untracked_files_are_listed(tmp_path):
    repo, run = _repo(tmp_path)
    (repo / 'model.py').write_text('a = 3\nb = 2\n\n')          # change above a trailing blank line
    (repo / 'blob.bin').write_bytes(bytes(range(255, -1, -1)))  # binary change
    (repo / 'new_scan.py').write_text('print(1)\n')            # untracked script
    out = tmp_path / 'out.csv'
    out.write_text('x\n')
    dest = S.save_result('r', [str(out)], results_dir=str(repo / 'results'), repo_root=str(repo))
    prov = json.load(open(os.path.join(dest, 'provenance.json')))
    assert prov['uncommitted_changes'] is True
    assert prov['untracked_files'] == ['new_scan.py']
    patch = os.path.join(dest, 'uncommitted.patch')
    run('stash', '-q')                                           # back to the commit
    run('apply', '--check', patch)
    run('apply', patch)
    assert (repo / 'model.py').read_text() == 'a = 3\nb = 2\n\n'
    assert (repo / 'blob.bin').read_bytes() == bytes(range(255, -1, -1))


def test_untracked_only_marks_result_dirty(tmp_path):
    repo, _ = _repo(tmp_path)
    (repo / 'new_scan.py').write_text('print(1)\n')
    out = tmp_path / 'out.csv'
    out.write_text('x\n')
    dest = S.save_result('r', [str(out)], results_dir=str(repo / 'results'), repo_root=str(repo))
    prov = json.load(open(os.path.join(dest, 'provenance.json')))
    assert prov['uncommitted_changes'] is True and not os.path.exists(os.path.join(dest, 'uncommitted.patch'))


def test_force_can_resave_from_the_result_it_replaces(tmp_path):
    f = tmp_path / 'a.csv'
    f.write_text('data')
    kw = dict(results_dir=str(tmp_path / 'results'), date='2026-01-02')
    dest = S.save_result('demo', [str(f)], **kw)
    S.save_result('demo', [os.path.join(dest, 'a.csv')], force=True, note='again', **kw)
    assert open(os.path.join(dest, 'a.csv')).read() == 'data'
    assert json.load(open(os.path.join(dest, 'provenance.json')))['note'] == 'again'
    assert os.listdir(tmp_path / 'results') == ['2026-01-02_demo']


def test_failed_save_leaves_nothing_behind(tmp_path, monkeypatch):
    f = tmp_path / 'a.csv'
    f.write_text('data')
    kw = dict(results_dir=str(tmp_path / 'results'), date='2026-01-02')
    dest = S.save_result('demo', [str(f)], **kw)

    def boom(*a, **k):
        raise PermissionError('unreadable')
    monkeypatch.setattr(S.shutil, 'copy2', boom)
    with pytest.raises(PermissionError):
        S.save_result('other', [str(f)], **kw)
    with pytest.raises(PermissionError):
        S.save_result('demo', [str(f)], force=True, **kw)      # the old result survives
    assert os.listdir(tmp_path / 'results') == ['2026-01-02_demo']
    assert open(os.path.join(dest, 'a.csv')).read() == 'data'


def test_staging_folders_are_ignored():
    r = subprocess.run(['git', 'check-ignore', '-q', '--no-index', 'results/.2026-01-02_demo.abc/a.csv'], cwd=REPO)
    assert r.returncode == 0


def test_reserved_names_are_refused(tmp_path):
    for reserved in S.RESERVED_NAMES:
        f = tmp_path / reserved
        f.write_text('mine')
        with pytest.raises(ValueError):
            S.save_result('r', [str(f)], results_dir=str(tmp_path / 'results'), force=True)
    assert not (tmp_path / 'results').exists()   # refused before anything is written


def test_size_limit_covers_symlinked_directories(tmp_path, monkeypatch):
    big = tmp_path / 'elsewhere'
    big.mkdir()
    (big / 'huge.csv').write_text('x' * 100)
    src = tmp_path / 'scan'
    src.mkdir()
    (src / 'small.csv').write_text('x')
    os.symlink(big, src / 'linked')
    monkeypatch.setattr(S, 'MAX_FILE_BYTES', 10)
    with pytest.raises(ValueError, match='huge.csv'):
        S.save_result('r', [str(src)], results_dir=str(tmp_path / 'results'))
