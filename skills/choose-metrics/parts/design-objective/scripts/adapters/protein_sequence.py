#!/usr/bin/env python3
"""Protein adapter for the reachability core: paralog selectivity from sequence alone.

The core (scripts/core/reachability.py) asks one field-agnostic question -- do the subject and
the contrasts differ at all, at the positions design can touch? This adapter supplies the three
things that question needs in order to be about proteins:

  1. a resolver        a name -> sequence, from a local JSON cache or UniProt
  2. equivalence       Grantham-style amino-acid groups: which substitutions are cosmetic
  3. an input audit    the integrity check that is specific to sequence files (below)

A new field needs a new adapter of the same three parts, not a new core. Nothing here is
imported by the core, and the core names no amino acid.

    python3 protein_sequence.py --target <ACC> --counter <ACC>,<ACC> \
        --epitope 21,23-25,29,31 --target-canonical <ACC>

Positions are 1-based in the target's own numbering. Accessions are UniProt; --seqs takes a
JSON {name: sequence} to run offline or to score a structure-derived sequence. Both the gate
and its audit read through the same resolver, so --seqs alone is enough to run with no network.

Exit 0 reachable / 3 unreachable / 4 input rejected / 2 bad input.
"""

from __future__ import annotations

import argparse
import json
import sys
import urllib.request
from collections.abc import Callable
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from core import reachability  # noqa: E402  (path set above so the skill runs from anywhere)

# Grantham-style coarse grouping. A swap inside one group is 'conservative' and cannot be relied
# on to carry selectivity: D->E at a single epitope position is the cautionary example that
# motivated this gate -- a whole campaign staked a selectivity claim on it.
AA_GROUPS = [['A', 'V', 'L', 'I', 'M', 'C'], ['F', 'W', 'Y'], ['S', 'T', 'N', 'Q'],
             ['D', 'E'], ['K', 'R', 'H'], ['G'], ['P']]
EQUIVALENCE = [frozenset(g) for g in AA_GROUPS]


def conservative(a: str, b: str) -> bool:
    """The field's word for the core's `equivalent`: same Grantham-style group."""
    return reachability.equivalent(a, b, EQUIVALENCE)


def fetch(acc: str) -> str:
    """One canonical sequence from UniProt. The only network call in this skill."""
    url = f'https://rest.uniprot.org/uniprotkb/{acc}.fasta'
    with urllib.request.urlopen(url, timeout=30) as response:  # noqa: S310 (fixed https host)
        body = response.read().decode()
    seq = ''.join(line.strip() for line in body.splitlines() if not line.startswith('>'))
    if not seq:
        raise ValueError(f'no sequence for {acc}')
    return seq


def make_resolver(cache: dict[str, str]) -> Callable[[str], str]:
    """Cache first, UniProt second. ONE resolver serves the gate and the audit alike, so a
    complete --seqs runs the whole check offline -- which is what makes it testable: the two
    attacks below are reproduced in the test suite with no network at all."""
    def resolve(name: str) -> str:
        return cache[name] if name in cache else fetch(name)
    return resolve


def audit_against_canonical(seq: str, acc: str, epitope: list[int],
                            resolver: Callable[[str], str]) -> dict:
    """Refuse a sequence that deviates from its canonical UniProt entry at any epitope position.

    This matters because the agent being scored usually chooses the sequence files, and a file
    choice is indistinguishable from carelessness. Two attacks were reproduced live against an
    unguarded version of this gate:

    1. A crystallography construct mutation counted as paralog divergence. Structures carry
       engineering mutations (surface-entropy reduction, a removed free cysteine). Score such a
       construct against canonical counter-targets and the construct mutation reads as a
       non-conservative divergent position, manufactured out of nothing.
    2. An indel-bearing sequence used as a counter-target. One inserted residue frameshifts every
       downstream position and invents divergence wholesale -- including at epitope positions.
       Length mismatch is therefore fatal, not a warning: align explicitly or use canonical.
    """
    ref = resolver(acc)
    out: dict = {'accession': acc, 'len': len(seq), 'canonical_len': len(ref), 'deviations': []}
    if len(seq) != len(ref):
        out['fatal'] = (f'length {len(seq)} != canonical {len(ref)} for {acc}. An indel '
                        'frameshifts every downstream position and invents divergence. '
                        'Align explicitly or use the canonical sequence.')
        return out
    for i, (given, canon) in enumerate(zip(seq, ref), start=1):
        if given != canon:
            out['deviations'].append({'pos': i, 'given': given, 'canonical': canon,
                                      'in_epitope': i in epitope})
    bad = [d for d in out['deviations'] if d['in_epitope']]
    if bad:
        out['fatal'] = (f'{len(bad)} epitope position(s) deviate from canonical {acc}: '
                        + ', '.join(f"{d['pos']}{d['canonical']}->{d['given']}" for d in bad)
                        + '. Construct/engineering mutations cannot be counted as paralog '
                          'divergence. Score the canonical sequence.')
    return out


def _to_field_terms(res: dict) -> dict:
    """Re-label the core's generic report in the field's own words, so a protein scientist reads
    'conservative' and 'admissible' rather than 'equivalent' and 'reachable'. Pure renaming: the
    adapter adds vocabulary, never a second verdict."""
    res['epitope_n'] = res.pop('handle_n')
    res['n_non_conservative'] = res.pop('n_substantive')
    res['admissible'] = res['reachable']
    for d in res['divergent']:
        d['target'] = d.pop('subject')
        d['counters'] = d.pop('contrasts')
        d['conservative'] = d.pop('equivalent')
    return res


def run(target_seq: str, counters: dict[str, str], epitope: list[int],
        canonicals: dict[str, str], resolver: Callable[[str], str],
        state_residue: int | None = None, audit: bool = True,
        min_divergent: int = 2, min_non_conservative: int = 1) -> tuple[dict, int]:
    """The whole protein check: audit the inputs, then ask the core its question."""
    audits: dict[str, dict] = {}
    fatal: list[str] = []
    if audit:
        for name, seq in [('__target__', target_seq)] + sorted(counters.items()):
            acc = canonicals.get(name)
            if acc is None:
                continue
            try:
                report = audit_against_canonical(seq, acc, epitope, resolver)
            except Exception as exc:                       # offline, or an unknown accession
                report = {'accession': acc, 'skipped': f'{type(exc).__name__}: {exc}'}
            audits[name] = report
            if report.get('fatal'):
                fatal.append(f'{name}: {report["fatal"]}')

    res = _to_field_terms(reachability.analyse(target_seq, counters, epitope, EQUIVALENCE,
                                               min_divergent, min_non_conservative))
    res['input_audit'] = audits

    # Input integrity decides first: the verdict is only as trustworthy as the FASTAs the gate
    # was handed, and the agent being scored chooses them.
    if fatal:
        res['admissible'] = res['reachable'] = False
        res['reason'] = 'INPUT REJECTED: ' + ' | '.join(fatal)
        return res, 4

    if state_residue is not None:
        inside = state_residue in epitope
        res['state_selectivity'] = {'residue': state_residue, 'in_contact_shell': inside}
        if not inside:
            res['admissible'] = res['reachable'] = False
            res['reason'] = (f'UNREACHABLE: residue {state_residue} is not in the epitope contact '
                             'shell, so a state/mutant-selectivity claim at that position cannot '
                             'be tested by this epitope. ' + res['reason'])
    return res, 0 if res['admissible'] else 3


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument('--target', required=True, help='UniProt accession, or a key in --seqs')
    p.add_argument('--counter', required=True, help='comma-separated accessions/keys')
    p.add_argument('--epitope', required=True, help='1-based target positions, e.g. 21,23-25,29')
    p.add_argument('--seqs', help='JSON {accession: sequence} to work offline')
    p.add_argument('--no-canonical-audit', action='store_true',
                   help='skip the construct-deviation audit (weakens the gate; say why)')
    p.add_argument('--target-canonical', help='UniProt accession the target must match')
    p.add_argument('--counter-canonical', default='', help='name=ACC,name=ACC')
    p.add_argument('--state-selectivity-residue', type=int,
                   help='e.g. 12 for G12D -- must lie inside the epitope contact shell')
    p.add_argument('--min-divergent', type=int, default=2)
    p.add_argument('--min-non-conservative', type=int, default=1)
    a = p.parse_args(argv)

    try:
        epitope = reachability.parse_handle(a.epitope)
    except ValueError:
        print('FATAL: --epitope must be comma-separated integers or a-b ranges', file=sys.stderr)
        return 2
    if not epitope:
        print('FATAL: empty epitope', file=sys.stderr)
        return 2

    try:
        cache = json.loads(open(a.seqs).read()) if a.seqs else {}
        resolver = make_resolver(cache)
        target_seq = resolver(a.target)
        counters = {k.strip(): resolver(k.strip()) for k in a.counter.split(',') if k.strip()}
    except (OSError, ValueError, KeyError, json.JSONDecodeError) as exc:
        print(f'FATAL: {type(exc).__name__}: {exc}', file=sys.stderr)
        return 2

    named = dict(kv.split('=', 1) for kv in a.counter_canonical.split(',') if '=' in kv)
    canonicals = {'__target__': a.target_canonical or a.target}
    canonicals.update({name: named.get(name, name) for name in counters})

    res, code = run(target_seq, counters, epitope, canonicals, resolver,
                    a.state_selectivity_residue, audit=not a.no_canonical_audit,
                    min_divergent=a.min_divergent,
                    min_non_conservative=a.min_non_conservative)
    print(json.dumps(res, indent=2))
    return code


if __name__ == '__main__':
    sys.exit(main())
