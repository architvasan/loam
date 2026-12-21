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


# --- durability: the push half, which was dead code through two whole campaigns ----------------

def _recorder(tmp_path: Path) -> Provenance:
    """Like _prov, but with pushing ENABLED: these tests are about the push."""
    prov = _prov(tmp_path)
    prov.push_enabled = True
    return prov


def _settle(seconds: float = 5.0) -> None:
    """Join the daemon push thread so an assertion does not race it."""
    import threading
    for t in threading.enumerate():
        if t.name == 'provenance-push':
            t.join(timeout=seconds)


def test_the_interval_push_actually_fires(tmp_path, monkeypatch):
    """Two campaigns finished with every snippet committed locally and nothing on the remote,
    because nothing ever called push(). The capture tests all read the worktree, so none noticed."""
    prov = _recorder(tmp_path)
    calls = []
    monkeypatch.setattr(prov, 'push', lambda: calls.append(1) or True)
    prov.push_interval = 0.0                       # every capture is past the interval
    prov.capture('run_shell', {'command': 'echo one'}, 'h1', 'r001', 1)
    _settle()
    assert calls, 'a capture past the interval must push'


def test_a_push_is_not_repeated_inside_the_interval(tmp_path, monkeypatch):
    prov = _recorder(tmp_path)
    calls = []
    monkeypatch.setattr(prov, 'push', lambda: calls.append(1) or True)
    prov.push_interval = 3600.0
    for i in range(3):
        prov.capture('run_shell', {'command': f'echo {i}'}, 'h1', 'r001', 1)
    _settle()
    assert len(calls) <= 1, f'pushed {len(calls)} times inside one interval'


def test_a_push_never_blocks_the_round(tmp_path, monkeypatch):
    """The push runs in a daemon thread: a hung network must not hold up a capture."""
    import threading
    started = threading.Event()
    release = threading.Event()

    def _slow():
        started.set()
        release.wait(timeout=10)
        return True

    prov = _recorder(tmp_path)
    monkeypatch.setattr(prov, 'push', _slow)
    prov.push_interval = 0.0
    prov.capture('run_shell', {'command': 'echo one'}, 'h1', 'r001', 1)
    assert started.wait(timeout=5), 'the push should have started'
    # capture() has already returned while the push is still blocked:
    prov.capture('run_shell', {'command': 'echo two'}, 'h1', 'r001', 1)
    release.set()
    _settle()
    assert (prov.worktree / 'h1' / 'r001' / '002-run_shell.sh').is_file()


def test_a_failing_push_costs_nothing_and_leaves_the_commits(tmp_path, monkeypatch):
    prov = _recorder(tmp_path)
    monkeypatch.setattr(prov, 'push', lambda: (_ for _ in ()).throw(RuntimeError('no network')))
    prov.push_interval = 0.0
    prov.capture('run_shell', {'command': 'echo one'}, 'h1', 'r001', 1)
    _settle()
    assert (prov.worktree / 'h1' / 'r001' / '001-run_shell.sh').is_file()


def test_push_disabled_never_pushes(tmp_path, monkeypatch):
    prov = _recorder(tmp_path)
    prov.push_enabled = False
    calls = []
    monkeypatch.setattr(prov, 'push', lambda: calls.append(1) or True)
    prov.push_interval = 0.0
    prov.capture('run_shell', {'command': 'echo one'}, 'h1', 'r001', 1)
    _settle()
    assert calls == []


def test_close_pushes_once_more(tmp_path, monkeypatch):
    """The final push. Nothing owns the recorder, so for_campaign registers this with atexit."""
    prov = _recorder(tmp_path)
    calls = []
    monkeypatch.setattr(prov, 'push', lambda: calls.append(1) or True)
    prov.close()
    assert calls == [1]


def test_for_campaign_registers_the_final_push_with_atexit(tmp_path, monkeypatch):
    """The link that makes close() reachable at all. Nothing else holds the recorder: build(cfg)
    creates it and returns the agents, so without this registration close() has no caller -- which
    is exactly the state two finished campaigns were in."""
    import atexit as atexit_mod

    registered = []
    monkeypatch.setattr(atexit_mod, 'register', lambda fn, *a, **k: registered.append(fn) or fn)
    monkeypatch.setattr(provenance, 'atexit', atexit_mod)

    repo = _repo(tmp_path)

    from types import SimpleNamespace
    cfg = SimpleNamespace(provenance=SimpleNamespace(
        repo=str(repo), campaign='c-atexit', branch_prefix='campaign/',
        remote='origin', push=True, push_interval=42.0))

    prov = for_campaign(cfg)
    assert prov is not None
    assert prov.push_interval == 42.0, 'the configured interval must reach the recorder'
    assert any(getattr(fn, '__self__', None) is prov for fn in registered), \
        'for_campaign must register this recorder close() with atexit'
