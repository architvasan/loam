"""What the provenance recorder must guarantee: it records what RAN, before it ran, and it
never costs a round."""
from __future__ import annotations

import json
import subprocess
from pathlib import Path

import pytest

from loam import provenance
from loam.provenance import Provenance, for_campaign, redact, withheld


def _repo(tmp_path: Path) -> Path:
    repo = tmp_path / 'prov'
    repo.mkdir()
    for args in (('init', '-q', '-b', 'main'), ('config', 'user.email', 't@example.invalid'),
                 ('config', 'user.name', 'T')):
        subprocess.run(('git', *args), cwd=repo, check=True, capture_output=True)
    (repo / 'README.md').write_text('seed\n')
    subprocess.run(('git', 'add', '-A'), cwd=repo, check=True, capture_output=True)
    subprocess.run(('git', 'commit', '-qm', 'seed'), cwd=repo, check=True, capture_output=True)
    return repo


def _prov(tmp_path: Path) -> Provenance:
    repo = _repo(tmp_path)
    tree = tmp_path / 'tree'
    subprocess.run(('git', 'worktree', 'add', '-q', '-b', 'campaign/c1', str(tree)),
                   cwd=repo, check=True, capture_output=True)
    return Provenance(worktree=tree, branch='campaign/c1', campaign='c1', push_enabled=False)


def test_an_unconfigured_campaign_records_nothing(tmp_path):
    """The inert guarantee: no provenance block, no recorder, no behaviour change at all."""
    class Cfg:
        provenance = None
    assert for_campaign(Cfg()) is None


def test_the_payload_that_will_run_is_stored_and_committed(tmp_path):
    p = _prov(tmp_path)
    p.capture('run_code', {'payload': 'print(1)\n'}, 'hyp-abcdef12', 'r001-01', 1)
    stored = p.worktree / 'hyp-abcdef12' / 'r001-01' / '001-run_code.py'
    assert stored.read_text() == 'print(1)\n'
    log = subprocess.run(('git', 'log', '--oneline'), cwd=p.worktree,
                         capture_output=True, text=True, check=True).stdout
    assert 'r001-01 call 001' in log, 'the capture must be committed, not merely written'


def test_the_commit_lands_before_the_call_is_forwarded(tmp_path):
    """The ordering guarantee. A record written after a result could be written to match it;
    this proves the code is in git while the tool call has not yet happened."""
    p = _prov(tmp_path)
    seen = {}

    def forward():                     # stands in for super().call_tool
        seen['committed_first'] = 'call 001' in subprocess.run(
            ('git', 'log', '--oneline'), cwd=p.worktree,
            capture_output=True, text=True, check=True).stdout

    p.capture('run_code', {'payload': 'x = 1\n'}, 'hyp-1', 'r001-01', 1)
    forward()
    assert seen['committed_first'] is True


def test_a_home_path_is_rewritten_and_the_code_is_kept(tmp_path):
    """Measured on the first local run: withholding every /Users match cost 10 of 13 snippets,
    because a laptop campaign's skills and workdir live under /Users. The path is the machine's,
    the command is the science, so the path is rewritten and the command survives."""
    p = _prov(tmp_path)
    p.capture('run_shell', {'command': 'python3 /Users/someone/skills/neuron/morris_lecar.py --set class_i\n'},
              'hyp-1', 'r001-01', 1)
    out = p.worktree / 'hyp-1' / 'r001-01'
    stored = (out / '001-run_shell.sh').read_text()
    assert '/Users/someone' not in stored, 'the home path must not be stored'
    assert '$HOME/skills/neuron/morris_lecar.py --set class_i' in stored, 'the command must survive'
    doc = json.loads((out / 'manifest.json').read_text())
    assert doc['calls'][0]['redacted'], 'the manifest must say the capture was rewritten'
    assert not doc['calls'][0]['withheld']


def test_a_credential_is_still_withheld_and_said_to_be(tmp_path):
    """Held back, never dropped silently: a record with an invisible hole is worse than none.
    A credential cannot be rewritten into something safe, and its presence is itself the signal."""
    p = _prov(tmp_path)
    p.capture('run_code', {'payload': 'TOKEN = "' + 'gh' + 'p_' + 'x' * 36 + '"\n'},
              'hyp-1', 'r001-01', 1)
    out = p.worktree / 'hyp-1' / 'r001-01'
    assert not (out / '001-run_code.py').exists(), 'the matching text must not be stored'
    doc = json.loads((out / 'manifest.json').read_text())
    assert doc['calls'][0]['withheld'], 'the manifest must say the capture was withheld'
    assert doc['calls'][0]['sha256'] == {}


def test_capture_never_raises_into_a_round(tmp_path, monkeypatch):
    """Provenance never costs a round: a broken recorder is logged and dropped."""
    p = _prov(tmp_path)

    def boom(*a, **k):
        raise OSError('disk gone')
    monkeypatch.setattr(provenance, '_git', boom)
    p.capture('run_code', {'payload': 'print(1)\n'}, 'hyp-1', 'r001-01', 1)   # must not raise


def test_a_tool_that_carries_no_code_is_not_recorded(tmp_path):
    p = _prov(tmp_path)
    p.capture('inspect_filesystem', {'path': '/x'}, 'hyp-1', 'r001-01', 1)
    assert not (p.worktree / 'hyp-1').exists()


def test_a_batch_records_the_script_it_was_told_to_run(tmp_path):
    """run_batch names a script an earlier write_files already captured, so the path is the record."""
    p = _prov(tmp_path)
    p.capture('run_batch', {'script_path': '/work/outputs/r001-01/fold.py'}, 'hyp-1', 'r001-01', 1)
    assert '/work/outputs/r001-01/fold.py' in (
        p.worktree / 'hyp-1' / 'r001-01' / '001-run_batch.txt').read_text()


def test_every_file_written_in_one_call_is_captured(tmp_path):
    p = _prov(tmp_path)
    p.capture('write_files', {'files': {'a/fold.py': 'import x\n', 'b/run.sh': 'echo hi\n'}},
              'hyp-1', 'r001-01', 1)
    out = p.worktree / 'hyp-1' / 'r001-01' / '001-write_files'
    assert (out / 'fold.py').read_text() == 'import x\n'
    assert (out / 'run.sh').read_text() == 'echo hi\n'


def test_successive_calls_in_one_run_do_not_overwrite_each_other(tmp_path):
    p = _prov(tmp_path)
    for i in range(3):
        p.capture('run_code', {'payload': f'step {i}\n'}, 'hyp-1', 'r001-01', 1)
    out = p.worktree / 'hyp-1' / 'r001-01'
    assert sorted(f.name for f in out.glob('*-run_code.py')) == [
        '001-run_code.py', '002-run_code.py', '003-run_code.py']
    assert len(json.loads((out / 'manifest.json').read_text())['calls']) == 3


@pytest.mark.parametrize('text,flagged', [
    ('someone@example.invalid', True),
    ('gh' + 'p_' + 'x' * 36, True),          # built, not written: a literal token trips push protection
    ('import numpy as np\nfold("ABCDEF")', False),
    ('/flare/PROJECT/user/work', False),     # a cluster path is not personal data
    ('/Users/someone/x', False),             # rewritten, not withheld -- see redact()
])
def test_only_what_cannot_be_rewritten_is_withheld(text, flagged):
    assert bool(withheld(text)) is flagged


@pytest.mark.parametrize('text,expected', [
    ('/Users/someone/skills/x.py', '$HOME/skills/x.py'),
    ('/home/someone/work/y.py', '$HOME/work/y.py'),
    ('/flare/PROJECT/user/work', '/flare/PROJECT/user/work'),   # untouched: not a home path
])
def test_redaction_rewrites_the_machine_and_leaves_the_rest(text, expected):
    out, _ = redact(text)
    assert out == expected


def test_a_local_shell_command_is_captured_too(tmp_path):
    """Local mode has no MCP server and no run_code: run_shell is the executor, so it is the
    thing that ran and is recorded on the same terms."""
    p = _prov(tmp_path)
    p.capture('run_shell', {'command': 'python3 sweep.py --n 400\n'}, 'hyp-1', 'r001-01', 1)
    assert 'sweep.py --n 400' in (
        p.worktree / 'hyp-1' / 'r001-01' / '001-run_shell.sh').read_text()


def test_the_local_wrapper_records_without_changing_the_call(tmp_path):
    """Captured only records. If it rewrote an argument or vetoed a call, provenance would be
    changing the science it is supposed to be evidence of."""
    import asyncio
    from dataclasses import dataclass

    from loam.execution import Captured

    p = _prov(tmp_path)
    forwarded = {}

    @dataclass
    class _Inner:
        async def call_tool(self, name, tool_args, ctx, tool):
            forwarded['args'] = tool_args
            return 'ok'

    class _WS:
        hypothesis_id = 'hyp-1'

    @dataclass
    class _Deps:
        ws = _WS()
        run_dir = '/work/hyp-1/outputs/r001-01'
        round = 1

    class _Ctx:
        deps = _Deps()

    cap = Captured(_Inner(), prov=p)
    sent = {'command': 'python3 sweep.py'}
    out = asyncio.run(cap.call_tool('run_shell', sent, _Ctx(), None))
    assert out == 'ok'
    assert forwarded['args'] == sent, 'the wrapper must forward the call unchanged'
    assert (p.worktree / 'hyp-1' / 'r001-01' / '001-run_shell.sh').exists()
