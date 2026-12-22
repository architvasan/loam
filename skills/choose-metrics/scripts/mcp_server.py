#!/usr/bin/env python3
"""MCP server for choose-metrics: the engine, as tools an agent can call.

Two tools, not one. A single `identify_metrics(hypothesis)` would do the reasoning inside the
server, where it cannot be attributed to the agent that is supposed to be doing it -- and the
whole point of requiring a derivation is that the AGENT must produce one. Decomposing forces it
through the stages and makes its own reasoning the thing that gets checked.

  search_literature  what has been measured about this, and by whom. Only when a library is
                     configured -- a tool that cannot work is not declared.
  check_derivation   what is wrong with these proposals, before any of them is scored.
  rank_metrics       the set, written as an artifact so it can be cited.

`rank_metrics` writes a file because a ranking that exists only as text in a model's context
cannot be cited, and a claim that cites nothing cannot be accepted by a reviewer. The path is
NOT taken on trust: whatever a caller passes is confined under the server's artifact root, so a
model that invents a path writes inside the sandbox or not at all.

The server's instructions are generated from SKILL.md rather than written here. Two copies of
the same guidance diverge within a month and the drift is invisible because nothing compares
them. Worth stating plainly: those instructions are ADVISORY. What an agent can do is decided
by which tools exist, never by how firmly a prompt asks -- so anything that must not happen must
not be a tool.

    python3 mcp_server.py                 # stdio
    CM_MCP_TRANSPORT=http CM_MCP_PORT=8100 python3 mcp_server.py

Needs fastmcp with server support. The engine itself needs nothing.
"""

from __future__ import annotations

import importlib.util
import inspect as _inspect
import json
import os
import subprocess
import sys
from pathlib import Path

from fastmcp import FastMCP
from fastmcp.exceptions import ToolError
from fastmcp.tools import Tool as _Tool

_HERE = Path(__file__).resolve().parent
_SKILL = _HERE.parent


def _load(name: str, relpath: str):
    spec = importlib.util.spec_from_file_location(name, _HERE / relpath)
    mod = importlib.util.module_from_spec(spec)
    sys.modules.setdefault(name, mod)
    spec.loader.exec_module(mod)
    return mod


records = _load('records', 'core/records.py')
selection = _load('selection', 'core/selection.py')
contract = _load('contract', 'core/contract.py')
ledger = _load('ledger', 'core/ledger.py')


def _instructions() -> str:
    """The server's guidance, taken from SKILL.md so there is exactly one copy of it."""
    text = (_SKILL / 'SKILL.md').read_text()
    if text.startswith('---'):
        # Drop the YAML frontmatter; the body is the guidance.
        parts = text.split('---', 2)
        text = parts[2] if len(parts) > 2 else text
    return text.strip()


def _confined(root: Path, candidate: str) -> Path:
    """Resolve `candidate` under `root`, refusing anything that escapes.

    The model may pass a path and must not be able to choose where bytes land. Mirrors the
    confinement loam's OwnedMCP applies to the HPC server's writing tools -- which does nothing
    for a server it does not recognise, so a writing tool has to confine itself.
    """
    root = root.resolve()
    target = (root / candidate).resolve() if candidate else root
    if not (target == root or root in target.parents):
        raise ToolError(f'{candidate!r} resolves outside the artifact root')
    return target


def _add_tolerant(server: FastMCP, fn) -> None:
    """Register fn as a tool that drops unknown kwargs instead of rejecting the whole call.

    Same reasoning as the hpc-deployment server: a weak model hallucinates an extra argument and
    `additionalProperties: false` would reject everything. A call left short a REQUIRED argument
    is answered with the accepted argument names rather than a bare TypeError, so the model can
    correct itself instead of retrying the same mistake.
    """
    tool = _Tool.from_function(fn)
    if isinstance(getattr(tool, 'parameters', None), dict):
        tool.parameters['additionalProperties'] = True
    sig = _inspect.signature(fn)
    valid = set(sig.parameters)
    needed = [n for n, p in sig.parameters.items()
              if p.default is _inspect.Parameter.empty
              and p.kind not in (p.VAR_POSITIONAL, p.VAR_KEYWORD)]
    orig = tool.fn

    async def _tolerant(**kwargs):
        dropped = sorted(set(kwargs) - valid)
        kept = {k: v for k, v in kwargs.items() if k in valid}
        missing = [n for n in needed if n not in kept]
        if missing:
            raise ToolError(
                f'{fn.__name__} needs {", ".join(missing)}. Accepted arguments: '
                f'{", ".join(sorted(valid))}.'
                + (f' Ignored: {", ".join(dropped)}.' if dropped else ''))
        result = orig(**kept)
        if _inspect.isawaitable(result):
            result = await result
        if dropped and isinstance(result, dict):
            result['_ignored_arguments'] = dropped
        return result

    tool.fn = _tolerant
    server.add_tool(tool)


def _library_reader(library_root: str | Path | None) -> Path | None:
    """The library agent's read-only entry point, if a library is configured and really there."""
    root = library_root or os.environ.get('CM_LIBRARY_ROOT')
    if not root:
        return None
    reader = Path(root).expanduser() / 'src' / 'campaign_reader.py'
    return reader if reader.is_file() else None


ROLES = ('chooser', 'validator')


def create_server(artifact_root: str | Path | None = None,
                  library_root: str | Path | None = None,
                  role: str = 'chooser') -> FastMCP:
    """Build the server. A factory, so a test can hold one in memory with no socket.

    `role` decides which tools exist, and that is the whole of the enforcement. A contract's
    digest makes an edit detectable; it cannot stop one, because anything that can write the
    file can recompute the digest. What actually prevents a validator from choosing its own
    reward is that the validator's server never registers the tool that writes contracts, so
    there is no call it can make. A role passed as an argument to a shared tool would not do:
    the agent supplies the argument.

      chooser    search_literature, check_derivation, rank_metrics -- selects the metric set
                 and puts a contract in force.
      validator  read_contract only. It can see exactly what it is being judged against and
                 cannot author or alter it.
    """
    if role not in ROLES:
        raise ValueError(f'role must be one of {", ".join(ROLES)}, not {role!r}')
    root = Path(artifact_root or os.environ.get('CM_ARTIFACT_ROOT') or Path.cwd())
    root.mkdir(parents=True, exist_ok=True)
    reader = _library_reader(library_root)

    def search_literature(hypothesis: str, max_results: int = 15) -> dict:
        """Find published work bearing on this hypothesis, and report HOW it was found.

        A model writes the search query from the hypothesis, and the query comes back with the
        reason it was phrased that way. Read that before trusting the result: a query that missed
        the point explains an empty answer better than a conclusion that nothing has been
        measured.

        Read-only. It proposes papers; filing any of them into the library stays a human step.
        Candidates are tagged `web-new` (not in the library), `web-have` (already there) or
        `corpus` (an existing entry that matches).
        """
        if not hypothesis or not hypothesis.strip():
            raise ToolError('search_literature needs a hypothesis')
        # A subprocess, so this server never imports the library agent: its model config, its
        # credentials and its dependencies stay its own, and nothing here can write to the corpus.
        done = subprocess.run(
            [sys.executable, str(reader), hypothesis, '--max', str(max_results)],
            capture_output=True, text=True, check=False, timeout=600)
        if done.returncode != 0:
            raise ToolError(f'the literature search failed: {(done.stderr or done.stdout)[:600]}')
        try:
            return json.loads(done.stdout)
        except json.JSONDecodeError:
            raise ToolError(
                f'the literature search returned no JSON: {done.stdout[:400]}') from None

    def check_derivation(hypothesis: str, candidates: list) -> dict:
        """Report what is structurally wrong with each proposed metric, before scoring any.

        Checks only that evidence EXISTS -- a citation that is not a placeholder, a stated basis
        on every criterion, and a verbatim quoted span of the hypothesis. It does not grade the
        reasoning. Call this first: a proposal refused here is one that `rank_metrics` would
        exclude anyway, and the reasons say what to fix.
        """
        if not isinstance(candidates, list):
            raise ToolError('candidates must be a list of candidate metric records')
        out, ok = {}, []
        for i, cand in enumerate(candidates):
            if not isinstance(cand, dict):
                out[f'candidate[{i}]'] = ['not an object']
                continue
            problems = records.structural_problems(cand, hypothesis)
            cid = cand.get('id') or f'candidate[{i}]'
            if problems:
                out[cid] = problems
            else:
                ok.append(cid)
        return {'admitted': sorted(ok), 'problems': out,
                'required_fields': list(records.REQUIRED),
                'criteria': {'decide_rank': list(records.PRIMARY),
                             'breaks_ties_only': list(records.WITHIN_LAYER)},
                'evidence_kinds': list(records.AGAINST)}

    def rank_metrics(hypothesis: str, candidates: list, necessary: list | None = None,
                     source_cost: dict | None = None, run_dir: str = '') -> dict:
        """Select the metric SET for this hypothesis and write it where it can be cited.

        Returns the report and the path of the artifact holding it. A metric marked necessary is
        in the set whatever it scores, and a set missing one is reported incomplete rather than
        ranked. Metrics declaring the same `computed_from` are charged once and counted once.
        """
        if not isinstance(candidates, list) or not candidates:
            raise ToolError('candidates must be a non-empty list of candidate metric records')
        try:
            report, rc = selection.analyse(hypothesis, candidates, source_cost or {},
                                           list(necessary or []))
        except (KeyError, TypeError, ValueError, AttributeError) as exc:
            # AttributeError belongs here because a malformed record reaches `.get` on something
            # that is not a mapping. Leaving it out let one escape as a traceback and take the
            # thread with it, which tells the agent nothing it can act on.
            raise ToolError(f'cannot rank these candidates: {type(exc).__name__}: {exc}') from exc

        target_dir = _confined(root, run_dir)
        target_dir.mkdir(parents=True, exist_ok=True)
        n = len(list(target_dir.glob('choose-metrics-*.json')))
        path = target_dir / f'choose-metrics-{n:03d}.json'
        path.write_text(json.dumps({'hypothesis': hypothesis, **report}, indent=2) + '\n')

        return {'artifact': str(path), 'complete': report['complete'], 'exit_code': rc,
                'selected': [c['id'] for c in report['selected']],
                'excluded': {e['id']: e['problems'] for e in report['excluded']},
                'set': report['set'], 'caveats': report['caveats'],
                'cite_this_path_in_any_claim_about_these_metrics': str(path)}

    def read_contract(path: str) -> dict:
        """Read the reward this workflow is being judged against. READ ONLY, by construction.

        Returns the contract, whether it still matches the selection it descends from, and the
        history of every reward that has been in force. A contract that does not verify is
        returned WITH its problems rather than withheld: a validator that cannot see the broken
        contract cannot report that it is broken.
        """
        target = _confined(root, path)
        if not target.exists():
            raise ToolError(f'no contract at {path}')
        try:
            doc = json.loads(target.read_text())
        except json.JSONDecodeError as exc:
            raise ToolError(f'{path} is not readable JSON: {exc}') from None
        artifact = (doc.get('derived_from') or {}).get('artifact')
        problems = contract.verify(doc, artifact if artifact and Path(artifact).exists()
                                   else None)
        chain = root / 'contract-ledger.jsonl'
        return {'contract': doc, 'verified': not problems, 'problems': problems,
                'objective': doc.get('objective'), 'prior': doc.get('prior'),
                'budget': doc.get('budget'),
                'metrics': [m.get('id') for m in doc.get('metrics') or []
                            if isinstance(m, dict)],
                'history': ledger.switches(chain) if chain.exists() else [],
                'chain_intact': not ledger.verify(chain) if chain.exists() else None,
                'you_cannot_change_this': 'this server exposes no tool that writes a contract'}

    server = FastMCP(name=f'choose-metrics-{role}', instructions=_instructions(),
                     on_duplicate='replace')
    if role == 'validator':
        tools = [read_contract]
    else:
        # search_literature only when a library is really there. Declaring a tool that always
        # fails costs a weak model a whole round to discover, and teaches it to distrust the
        # others.
        # read_contract is deliberately NOT here. The chooser writes contracts; separation of
        # duties is cheapest to reason about when neither side holds the other's tool.
        tools = ([search_literature] if reader else []) + [check_derivation, rank_metrics]
    for fn in tools:
        _add_tolerant(server, fn)
    return server


def main() -> int:
    transport = os.environ.get('CM_MCP_TRANSPORT', 'stdio')
    # The role is read from the ENVIRONMENT, not from a request, because the point of the split
    # is that the agent cannot choose it. Two processes, two values, two toolsets; a campaign
    # that wants the separation launches both and hands each agent one address. Default
    # 'chooser', so an existing single-server deployment is unchanged.
    role = os.environ.get('CM_MCP_ROLE', 'chooser')
    server = create_server(role=role)
    options = {}
    if transport != 'stdio':
        options = {'host': os.environ.get('CM_MCP_HOST', '127.0.0.1'),
                   'port': int(os.environ.get('CM_MCP_PORT', '8100'))}
    server.run(transport=transport, **options)
    return 0


if __name__ == '__main__':
    sys.exit(main())
