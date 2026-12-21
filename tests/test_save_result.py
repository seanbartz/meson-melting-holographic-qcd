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
