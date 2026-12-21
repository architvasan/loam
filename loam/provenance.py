"""Capture generated code to a git branch BEFORE it executes.

Why not loam's own run record: `CodeResult.code` is the model's self-report, written after the
fact -- the code-generator runs the code inside its own agent turn and then narrates what it did.
A narration is not evidence. Every MCP call passes through `OwnedMCP.call_tool`, which sees the
arguments before they are forwarded, so what is stored here is what ran.

Two guarantees, kept apart on purpose. ORDERING: the commit is local and synchronous, made before
the call is forwarded, so the code provably existed -- hashed and timestamped -- before it ran.
DURABILITY: the push happens on an interval, off the critical path, because a synchronous push
would put a network round-trip in front of every execution and make a GitHub outage a campaign
failure.

Failure policy, copied from lesson memory: nothing here raises into a round. A capture that fails
is logged and dropped, and the round finishes exactly as it would have without provenance.
Provenance never costs a round.

One git WORKTREE per campaign, not one clone: campaigns share an object store but never a working
tree or a ref, so two running at once cannot fight over either.
"""
from __future__ import annotations

import atexit
import hashlib
import json
import logging
import re
import subprocess
import threading
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath

logger = logging.getLogger('loam')

# Two different problems, so two different answers. Measured on the first local run: withholding
# everything that matched cost 10 of 13 snippets, because a laptop campaign's own workdir and
# skills live under /Users -- the record kept the science out and the paths were all it was
# protecting against. A home path is the MACHINE's, not the science's, so it is rewritten and the
# code is kept. A credential cannot be rewritten into something safe, and its mere presence is the
# signal, so that still holds the file back.
REDACT = (
    (r'/Users/[^/\s"\']+', '$HOME'),
    (r'/home/[^/\s"\']+', '$HOME'),
)
WITHHOLD = (
    r'-----BEGIN [A-Z ]*PRIVATE KEY-----',
    r'\b(?:gh[pousr]|github_pat)_[A-Za-z0-9_]{20,}\b',
    r'\bAKIA[0-9A-Z]{16}\b',
    r'\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b',
)
SCRUB = WITHHOLD        # kept: callers that only ask "is this safe to store as-is"

# Arguments that carry code, by tool. run_batch names a script written by an earlier write_files,
# so its path is recorded rather than its bytes -- the bytes are already captured.
# `run_shell` is local mode's executor: a shell command rather than a python payload, but just as
# much the thing that ran, so it is captured on the same terms.
CODE_ARGS = {'run_code': 'payload', 'write_files': 'files', 'run_batch': 'script_path',
             'run_shell': 'command'}


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec='seconds')


def _sha(text: str) -> str:
    return hashlib.sha256(text.encode('utf-8', 'replace')).hexdigest()


def withheld(text: str) -> list[str]:
    """Which WITHHOLD patterns this text matches. Empty means it may be stored."""
    return [p for p in WITHHOLD if re.search(p, text)]


def redact(text: str) -> tuple[str, list[str]]:
    """Rewrite what identifies the machine, and say what was rewritten.

    Returns the text to store and the patterns applied. Redaction keeps the code -- the adapter
    invoked and its arguments -- which is the part a provenance record exists to hold."""
    applied = []
    for pattern, replacement in REDACT:
        text, n = re.subn(pattern, replacement, text)
        if n:
            applied.append(pattern)
    return text, applied


def _git(repo: Path, *args: str, check: bool = True) -> subprocess.CompletedProcess:
    return subprocess.run(('git', *args), cwd=repo, capture_output=True, text=True,
                          timeout=120, check=check)


@dataclass
class Provenance:
    """One campaign's branch. Build it with `for_campaign`; never construct it in a round."""

    worktree: Path
    branch: str
    campaign: str
    remote: str = 'origin'
    push_enabled: bool = True
    push_interval: float = 300.0
    _seq: dict[str, int] = field(default_factory=dict)
    _last_push: float = field(default=0.0)
    _pushing: threading.Lock = field(default_factory=threading.Lock)

    # --- capture ------------------------------------------------------------------------------

    def capture(self, name: str, args: dict, hypothesis_id: str, run_id: str,
                round_no: int, instruction: str = '') -> None:
        """Record the code this call is about to run. Never raises."""
        try:
            if name not in CODE_ARGS or not args.get(CODE_ARGS[name]):
                return
            key = f'{hypothesis_id}/{run_id}'
            self._seq[key] = n = self._seq.get(key, 0) + 1
            out = self.worktree / hypothesis_id / run_id
            out.mkdir(parents=True, exist_ok=True)

            files, held = {}, {}
            if name == 'run_code':
                files[f'{n:03d}-run_code.py'] = str(args['payload'])
            elif name == 'write_files':
                for path, text in (args.get('files') or {}).items():
                    safe = PurePosixPath(str(path)).name or 'file'
                    files[f'{n:03d}-write_files/{safe}'] = str(text)
            elif name == 'run_shell':
                files[f'{n:03d}-run_shell.sh'] = str(args['command'])
            elif name == 'run_batch':
                files[f'{n:03d}-run_batch.txt'] = f"script_path: {args['script_path']}\n"

            written, cleaned = {}, {}
            for rel, text in files.items():
                hits = withheld(text)
                if hits:
                    held[rel] = hits
                    continue
                text, applied = redact(text)
                if applied:
                    cleaned[rel] = applied
                target = out / rel
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_text(text)
                written[rel] = _sha(text)

            self._manifest(out, name, n, hypothesis_id, run_id, round_no,
                           instruction, written, held, cleaned)
            self._commit(f'{self.campaign}: {hypothesis_id[:8]} {run_id} call {n:03d} ({name})')
            self.maybe_push()
        except Exception as exc:                                  # never costs a round
            logger.warning('provenance capture failed (%s); continuing: %r', name, exc)

    def _manifest(self, out: Path, name: str, n: int, hypothesis_id: str, run_id: str,
                  round_no: int, instruction: str, written: dict, held: dict,
                  cleaned: dict | None = None) -> None:
        path = out / 'manifest.json'
        doc = json.loads(path.read_text()) if path.is_file() else {
            'campaign': self.campaign, 'hypothesis_id': hypothesis_id, 'run_id': run_id,
            'round': round_no, 'instruction': instruction, 'calls': []}
        doc['calls'].append({'n': n, 'tool': name, 'captured_at': _now(),
                             'sha256': written, 'withheld': held, 'redacted': cleaned or {}})
        path.write_text(json.dumps(doc, indent=2, sort_keys=True) + '\n')

    def _commit(self, message: str) -> None:
        _git(self.worktree, 'add', '-A')
        if not _git(self.worktree, 'diff', '--cached', '--quiet', check=False).returncode:
            return                                                # nothing changed
        _git(self.worktree, 'commit', '-q', '-m', message)

    # --- durability ---------------------------------------------------------------------------

    def maybe_push(self) -> None:
        """Push on the interval, off the critical path, never twice at once.

        Captured code that only exists on this laptop is not a record of anything. The push is the
        durability half and it was written, validated in config, and never called: two campaigns
        completed with 12 and 70 local commits and nothing on the remote, which no test caught
        because the capture tests only ever read the worktree.

        It runs in a daemon thread because a round must never wait on a network, and under a
        non-blocking lock because the interval can elapse again while a slow push is still going.
        A failure is logged and retried at the next interval; the local commits are already safe."""
        if not self.push_enabled:
            return
        now = time.monotonic()
        if now - self._last_push < self.push_interval:
            return
        if not self._pushing.acquire(blocking=False):
            return                                                # one already in flight
        self._last_push = now

        def _run():
            # push() already swallows its own failures, but the thread catches too: "never costs
            # a round" must not depend on another method keeping that promise for it.
            try:
                self.push()
            except Exception as exc:
                logger.warning('provenance push thread failed; will retry: %r', exc)
            finally:
                self._pushing.release()

        threading.Thread(target=_run, name='provenance-push', daemon=True).start()

    def push(self) -> bool:
        """Push the branch. Never raises; False means it did not land and will be retried."""
        if not self.push_enabled:
            return False
        try:
            done = _git(self.worktree, 'push', '-q', self.remote,
                        f'HEAD:refs/heads/{self.branch}', check=False)
            if done.returncode:
                logger.warning('provenance push failed; will retry: %s', done.stderr.strip()[:200])
            return not done.returncode
        except Exception as exc:
            logger.warning('provenance push failed; will retry: %r', exc)
            return False

    def close(self) -> None:
        """The last push. Registered with atexit by `for_campaign`, because nothing else owns this
        object: `build(cfg)` creates it and returns the agents, so there is no campaign-end hook
        to hang it on. atexit cannot cost a round -- it runs after the campaign is over."""
        self.push()


def for_campaign(cfg) -> Provenance | None:
    """None when unconfigured, so a campaign without a `provenance:` block is unchanged."""
    pc = getattr(cfg, 'provenance', None)
    if pc is None:
        return None
    repo, campaign = Path(pc.repo), pc.campaign
    branch = f'{pc.branch_prefix}{campaign}'
    tree = repo.parent / f'{repo.name}-{campaign}'
    try:
        if not (tree / '.git').exists():
            exists = not _git(repo, 'show-ref', '--verify', '--quiet',
                              f'refs/heads/{branch}', check=False).returncode
            _git(repo, 'worktree', 'add', *(() if exists else ('-b', branch)),
                 str(tree), *((branch,) if exists else ()))
        prov = Provenance(worktree=tree, branch=branch, campaign=campaign,
                          remote=pc.remote, push_enabled=pc.push,
                          push_interval=pc.push_interval)
        atexit.register(prov.close)
        return prov
    except Exception as exc:
        logger.warning('provenance unavailable (%r); the campaign runs without it', exc)
        return None
