#!/usr/bin/env python3
"""What the agent that CHOOSES the metrics hands to the agent that is optimized against them.

The problem this exists for. In a campaign where one agent both picks the measurement and runs
it, the measurement's target is whatever the agent currently finds easy to hit. Nothing is wrong
with any single step: the metric set is defensible, the workflow is competent, the artifact is
real. But the reward was authored by the thing being rewarded, so a disappointing result can be
answered by reselecting the metric -- and no record distinguishes that from having measured
better. A metric set is only a reward if the optimized agent INHERITS it.

So the chooser emits a contract and the validator consumes one. The contract names:

  objective   a NAME, never a formula -- `separability` or `eig_per_cost` or one a field
              registers itself. The core must not know how any of them are computed, or the
              choice of objective becomes a property of this file instead of the campaign.
  prior       what the agent is taken to already know. Measured reason it is here: ranking
              measurement plans by information gain reverses under the prior. Given onset is
              near 40 and 89, a targeted window wins by 19x; under genuine ignorance a coarse
              scan across the range wins, and the targeted window places fourth. BOTH are
              correct. Scoring a plan made in ignorance against an informed prior is therefore
              not a harsh reward, it is a measurement error -- and a reward with no notion of a
              prior at all commits that error silently, every time.
  budget      the denominator. Information gain alone is monotone in sample count: measuring
              everything attains the ceiling. An objective that spends is scored per unit spent.

What `hash` is, and what it is not. It is an IDENTITY, not a seal. A claim that cites a contract
hash says exactly which contract it was optimized against, and `verify` will say when a contract
no longer matches the selection artifact it claims to descend from. It does NOT stop a validator
that can write the file from editing it and recomputing the digest. Nothing in a shared
filesystem can. The enforcement is the process boundary -- the validator is not given the tool
that writes contracts -- and this file is what makes a substitution nameable once it happens.

    python3 contract.py build --artifact choose-metrics-000.json --objective separability \
        --claim "class_i<class_ii" --region region.json --out contract.json
    python3 contract.py verify --contract contract.json --artifact choose-metrics-000.json

Exit 0 when the contract is coherent, 3 when it is not. Stdlib only.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from pathlib import Path

CONTRACT_VERSION = 1

# Field-agnostic on purpose: an entry says what an objective NEEDS, not what it computes. A field
# adds its own with `register`; nothing here imports an objective or knows its formula.
OBJECTIVES: dict[str, dict] = {
    'separability': {
        'requires': ('claim', 'region'),
        'note': ('three ordinal gates -- covered, separated, oriented -- on the claim\'s '
                 'statistic. Carries no prior and spends no budget, so it cannot price a plan.'),
    },
    'eig_per_cost': {
        'requires': ('claim', 'region', 'budget', 'prior'),
        'note': ('expected information gain on the query, per sample. Raw EIG is deliberately '
                 'not an objective here: it rises with sample count, so an exhaustive scan '
                 'attains the ceiling and the reward pays its own worst plan the most.'),
    },
}

# Fields that make up a contract's identity. `hash` is excluded because it is the digest of them.
_SIGNED = ('contract_version', 'hypothesis', 'objective', 'metrics', 'claim', 'region',
           'budget', 'prior', 'prior_note', 'derived_from')


def register(name: str, requires=(), note: str = '') -> None:
    """Let a field declare an objective of its own. Re-registering the same name is refused:
    silently rebinding `eig_per_cost` would change what every existing contract meant."""
    if name in OBJECTIVES and OBJECTIVES[name]['requires'] != tuple(requires):
        raise ValueError(f'objective {name!r} is already registered with different requirements')
    OBJECTIVES[name] = {'requires': tuple(requires), 'note': note}


def digest(payload) -> str:
    """A stable sha256 over a JSON value. Key order and whitespace must not change it, or two
    readers of the same contract disagree about its identity."""
    canonical = json.dumps(payload, sort_keys=True, separators=(',', ':'), ensure_ascii=False)
    return hashlib.sha256(canonical.encode('utf-8')).hexdigest()


def file_digest(path: str | Path) -> str:
    """The digest of a selection artifact as PARSED, not as stored. Reformatting the JSON must
    not read as tampering; changing a value must."""
    return digest(json.loads(Path(path).read_text()))


def _metrics_from(report: dict) -> list[dict]:
    out = []
    for c in report.get('selected') or []:
        src = c.get('computed_from')
        out.append({'id': c.get('id'),
                    'computed_from': src if isinstance(src, str) else sorted(src or []),
                    'admitted_as': c.get('admitted_as')})
    return out


def build(artifact: str | Path, objective: str, *, claim=None, region=None, budget=None,
          prior=None, prior_note: str = '') -> dict:
    """Derive a contract from a selection artifact written by `rank_metrics`.

    An incomplete selection is refused rather than carried: a set reported as missing a metric
    its own records called necessary is not a reward, and a contract would launder it into one.
    """
    path = Path(artifact)
    report = json.loads(path.read_text())
    if not report.get('complete', False):
        missing = (report.get('necessary') or {}).get('missing') or []
        raise ValueError('refusing to build a contract from an incomplete selection'
                         + (f'; missing necessary metrics: {", ".join(missing)}' if missing
                            else ''))
    metrics = _metrics_from(report)
    if not metrics:
        raise ValueError('that selection artifact names no selected metrics')

    body = {
        'contract_version': CONTRACT_VERSION,
        'hypothesis': report.get('hypothesis'),
        'objective': objective,
        'metrics': metrics,
        'claim': claim,
        'region': region,
        'budget': budget,
        # Opaque by design. A numeric field hands a distribution; a sequence field may hand a
        # set of admissible answers. The objective interprets it; the core only carries it.
        'prior': prior,
        'prior_note': prior_note,
        'derived_from': {'artifact': str(path), 'hash': digest(report),
                         'selected': sorted(m['id'] for m in metrics if m['id'])},
    }
    return {**body, 'hash': digest({k: body[k] for k in _SIGNED})}


def verify(contract: dict, artifact: str | Path | None = None) -> list[str]:
    """Everything wrong with this contract, in plain words. Empty means coherent."""
    problems: list[str] = []
    if not isinstance(contract, dict):
        return [f'a contract must be an object, not {type(contract).__name__}']

    version = contract.get('contract_version')
    if version != CONTRACT_VERSION:
        problems.append(f'contract_version is {version!r}, and this reader understands '
                        f'{CONTRACT_VERSION}')

    name = contract.get('objective')
    if name not in OBJECTIVES:
        problems.append(f'objective {name!r} is not registered; known: '
                        f'{", ".join(sorted(OBJECTIVES))}')
    else:
        for field in OBJECTIVES[name]['requires']:
            if contract.get(field) in (None, '', {}, []):
                problems.append(f'objective {name!r} needs {field!r}, and the contract has none')

    if contract.get('prior') is not None and not str(contract.get('prior_note') or '').strip():
        problems.append('a prior without a prior_note: the record has to say where it came from, '
                        'because the same plan scores differently under a different prior')

    budget = contract.get('budget')
    if budget is not None and (not isinstance(budget, (int, float))
                               or isinstance(budget, bool)
                               # nan slips past `<= 0` -- every comparison with it is False --
                               # and would divide a real score into nan without a word. inf is
                               # the mirror of it: every plan scores zero and all ties.
                               or not math.isfinite(budget) or budget <= 0):
        problems.append(f'budget must be a positive, finite number, not {budget!r}')

    metrics = contract.get('metrics')
    if not isinstance(metrics, list) or not metrics:
        problems.append('a contract with no metrics rewards nothing')
    else:
        ids = [m.get('id') for m in metrics if isinstance(m, dict)]
        if len(ids) != len(metrics):
            problems.append('every metric must be an object with an id')
        if len(set(ids)) != len(ids):
            problems.append('the same metric id appears twice')

    signed = {k: contract.get(k) for k in _SIGNED}
    if contract.get('hash') != digest(signed):
        problems.append('the hash does not match the contract body: it was edited after it was '
                        'written, or written by something that did not sign it')

    if artifact is not None:
        src = contract.get('derived_from') or {}
        try:
            actual = file_digest(artifact)
        except (OSError, json.JSONDecodeError) as exc:
            problems.append(f'cannot read the selection artifact to check against: {exc}')
        else:
            if src.get('hash') != actual:
                problems.append('this contract does not descend from that selection artifact: '
                                'the artifact has changed, or the contract names another one')
            report = json.loads(Path(artifact).read_text())
            chose = sorted(c.get('id') for c in (report.get('selected') or []))
            if isinstance(metrics, list) and chose != sorted(m.get('id') for m in metrics
                                                             if isinstance(m, dict)):
                problems.append('the contract\'s metrics are not the set that was selected: '
                                f'selected {chose}, contract '
                                f'{sorted(m.get("id") for m in metrics if isinstance(m, dict))}')
    return problems


def differences(old: dict, new: dict) -> dict[str, dict]:
    """Which signed fields two contracts disagree about. A rewrite is detected by `verify`;
    this is what makes it reportable -- 'the objective changed' rather than 'hash mismatch'."""
    out = {}
    for k in _SIGNED:
        if old.get(k) != new.get(k):
            out[k] = {'was': old.get(k), 'now': new.get(k)}
    return out


def write(contract: dict, path: str | Path) -> Path:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(contract, indent=2, sort_keys=True) + '\n')
    return p


def read(path: str | Path) -> dict:
    return json.loads(Path(path).read_text())


def render(contract: dict, problems: list[str]) -> str:
    name = contract.get('objective')
    lines = [f"objective  {name}", f"hash       {str(contract.get('hash'))[:16]}",
             f"metrics    {', '.join(str(m.get('id')) for m in contract.get('metrics') or [])}"]
    if name in OBJECTIVES:
        lines.append(f"            {OBJECTIVES[name]['note']}")
    lines.append(f"prior      {'absent' if contract.get('prior') is None else 'present'}"
                 + (f" -- {contract['prior_note']}" if contract.get('prior_note') else ''))
    lines.append(f"budget     {contract.get('budget')}")
    lines.append('')
    lines += (['coherent'] if not problems else ['PROBLEMS:'] + [f'  - {p}' for p in problems])
    return '\n'.join(lines)


def _load_json_arg(value: str | None):
    """A JSON value given inline or as a file path. A region is small enough to type; a prior
    usually is not."""
    if value is None:
        return None
    p = Path(value)
    if p.exists():
        return json.loads(p.read_text())
    return json.loads(value)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest='cmd', required=True)

    b = sub.add_parser('build', help='derive a contract from a selection artifact')
    b.add_argument('--artifact', required=True)
    b.add_argument('--objective', required=True)
    b.add_argument('--claim')
    b.add_argument('--region', help='JSON, inline or a path')
    b.add_argument('--budget', type=float)
    b.add_argument('--prior', help='JSON, inline or a path')
    b.add_argument('--prior-note', default='')
    b.add_argument('--out', required=True)

    v = sub.add_parser('verify', help='check a contract, optionally against its artifact')
    v.add_argument('--contract', required=True)
    v.add_argument('--artifact')

    args = ap.parse_args(argv)
    if args.cmd == 'build':
        try:
            contract = build(args.artifact, args.objective, claim=args.claim,
                             region=_load_json_arg(args.region), budget=args.budget,
                             prior=_load_json_arg(args.prior), prior_note=args.prior_note)
        except (OSError, ValueError, json.JSONDecodeError) as exc:
            print(f'cannot build a contract: {exc}', file=sys.stderr)
            return 3
        problems = verify(contract, args.artifact)
        print(render(contract, problems))
        if problems:
            # Deliberately not written. An incoherent contract on disk is one a validator can
            # pick up and optimize against; the problems above are the output that matters.
            print(f'\nnot written: fix the above, or {args.out} would name a reward nobody '
                  'can evaluate', file=sys.stderr)
            return 3
        write(contract, args.out)
        print(f'\nwrote {args.out}')
        return 0

    contract = read(args.contract)
    problems = verify(contract, args.artifact)
    print(render(contract, problems))
    return 0 if not problems else 3


if __name__ == '__main__':
    raise SystemExit(main())
