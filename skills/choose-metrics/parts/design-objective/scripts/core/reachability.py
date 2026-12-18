#!/usr/bin/env python3
"""Can the objective's claim be reached at all, from the inputs as given?

Field-agnostic. This script knows nothing about proteins, molecules, models or any other
subject matter; a domain adapter supplies the vocabulary (see scripts/adapters/).

The pattern it checks is the same in every field. A campaign declares a CONTRASTIVE claim:
the subject should come out better than the contrasts -- this target over its counter-targets,
this catalyst over the incumbent, this configuration over the baseline. The design process
acts on a HANDLE: the positions it is allowed to touch. The claim is then an arithmetic bet,
and it can be settled before a single expensive run:

    if the subject and the contrasts are IDENTICAL at every handle position,
    nothing the campaign produces can ever satisfy the claim.

Not "will probably fail" -- cannot succeed. No generator, no scoring function and no amount
of compute recovers it, because the quantity being claimed does not vary over the space the
campaign can reach. Rounds spent there cannot fail informatively; they can only re-confirm
that the objective was impossible.

The second rule is that a difference has to be a difference that MATTERS. Fields differ on
which substitutions are cosmetic, so that judgement is data, not code: --equivalence names
the groups of interchangeable tokens. A handle position whose tokens fall in one group is
reported as divergent-but-equivalent and does not count toward the bar.

    python3 reachability.py --items items.json --subject A --contrast B,C \
        --handle 4,9,11 --equivalence groups.json

    items.json       {"A": "ABCDEF...", "B": [...], ...}  str or list of tokens
    groups.json      [["D","E"], ["K","R"]]               interchangeable tokens
    --handle         1-based positions into each item, the positions design can touch
    --min-divergent / --min-substantive   the bar (default 2 and 1)

Exit 0 reachable / 3 unreachable / 2 bad input. Stdlib only.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence


def equivalent(a: str, b: str, groups: Sequence[frozenset[str]]) -> bool:
    """Do these two tokens count as the same thing in this field?

    True only when one group holds both. A token in no group is equivalent to nothing but
    itself, so an empty --equivalence makes every difference substantive -- the strict
    default, and the right one for a field that has not thought about it yet.
    """
    return any(a in g and b in g for g in groups)


def analyse(subject: Sequence[str], contrasts: dict[str, Sequence[str]], handle: list[int],
            groups: Sequence[frozenset[str]] = (), min_divergent: int = 2,
            min_substantive: int = 1) -> dict:
    """Compare the subject against every contrast at the handle positions.

    Positions are 1-based in the SUBJECT's own numbering and compared position-wise, which is
    only meaningful when the items are ALIGNED to the same coordinates. Equal length is not
    what establishes that and is not required: items can legitimately differ in length outside
    the handle (a protein isoform with a shorter tail, a formulation with an extra trailing
    slot) while the handle region lines up exactly. So a length difference is reported as a
    note to be checked, not a verdict -- `length_mismatch` -- and only a handle position past
    an item's end is genuinely uncomparable (`out_of_range`).

    Establishing alignment is the ADAPTER's job, because only the field knows what a shift
    looks like: see protein_sequence.audit_against_canonical, where a length difference against
    the canonical entry IS fatal, since an indel there frameshifts the handle itself.
    """
    out: dict = {'handle_n': len(handle), 'divergent': [], 'identical': [], 'out_of_range': [],
                 'length_mismatch': sorted(name for name, item in contrasts.items()
                                           if len(item) != len(subject))}
    for pos in sorted(handle):
        if pos < 1 or pos > len(subject):
            out['out_of_range'].append(pos)
            continue
        mine = subject[pos - 1]
        short = [name for name, item in contrasts.items() if pos > len(item)]
        if short:
            out['out_of_range'].append({'pos': pos, 'past_end_of': sorted(short)})
            continue
        diffs = {name: item[pos - 1] for name, item in contrasts.items()
                 if item[pos - 1] != mine}
        if diffs:
            out['divergent'].append({
                'pos': pos, 'subject': mine, 'contrasts': diffs,
                'equivalent': all(equivalent(mine, v, groups) for v in diffs.values()),
            })
        else:
            out['identical'].append(pos)

    substantive = [d for d in out['divergent'] if not d['equivalent']]
    out['n_divergent'] = len(out['divergent'])
    out['n_substantive'] = len(substantive)
    out['bar'] = {'min_divergent': min_divergent, 'min_substantive': min_substantive}

    # The claim is "better than ALL of them", so it must be reachable against EACH contrast
    # taken alone. Pooling is the hole: a campaign clears a pooled bar while being blind to one
    # contrast entirely -- position 6 differs only from contrast X, position 7 only from
    # contrast Y, and neither one can be told from the other. The per-contrast view is the
    # verdict; the pooled counts above are kept because they are what a report quotes.
    out['per_contrast'] = {}
    for name in contrasts:
        div = [d for d in out['divergent'] if name in d['contrasts']]
        sub = [d for d in div if not equivalent(d['subject'], d['contrasts'][name], groups)]
        out['per_contrast'][name] = {
            'n_divergent': len(div), 'n_substantive': len(sub),
            'positions': [d['pos'] for d in sub],
            'reachable': len(div) >= min_divergent and len(sub) >= min_substantive,
        }
    blind = sorted(n for n, v in out['per_contrast'].items() if not v['reachable'])
    out['unreachable_against'] = blind
    out['reachable'] = (not blind and len(out['divergent']) >= min_divergent
                        and len(substantive) >= min_substantive)

    if blind and out['divergent']:
        out['reason'] = (
            f'UNREACHABLE against {blind}: the handle does not clear the bar '
            f'(>={min_divergent} divergent, >={min_substantive} substantive) against '
            f'{"that contrast" if len(blind) == 1 else "those contrasts"} taken alone, so the '
            'claim of being better than all of them cannot be settled. Pooled totals across '
            f'contrasts look better ({len(out["divergent"])} divergent, {len(substantive)} '
            'substantive) and are what hides this.')
    elif not out['divergent']:
        out['reason'] = ('UNREACHABLE: the handle is 100% identical across every contrast. '
                         'The claim does not vary over the space this campaign can reach, so '
                         'no design and no scoring function can satisfy it. Move the handle '
                         'onto positions that differ, or drop the claim and say so plainly.')
    elif not out['reachable']:
        out['reason'] = (f'UNREACHABLE: {len(out["divergent"])} divergent position(s), '
                         f'{len(substantive)} substantive. The bar is >={min_divergent} '
                         f'divergent and >={min_substantive} substantive. Differences inside one '
                         'equivalence group cannot be relied on to carry the claim.')
    else:
        out['reason'] = f'reachable: {len(substantive)} substantive divergent position(s)'
    return out


def load_items(path: str) -> dict[str, Sequence[str]]:
    """{name: tokens}. A string is one token per character; a list is used as given, so a
    field whose tokens are words ("Pd", "high", "v2") is first class rather than squeezed
    into single letters."""
    raw = json.loads(open(path).read())
    if not isinstance(raw, dict):
        raise ValueError('items must be a JSON object {name: tokens}')
    items: dict[str, Sequence[str]] = {}
    for name, value in raw.items():
        if isinstance(value, str):
            items[name] = value
        elif isinstance(value, list) and all(isinstance(t, str) for t in value):
            items[name] = value
        else:
            raise ValueError(f'item {name!r} must be a string or a list of strings')
    return items


def load_groups(path: str | None) -> list[frozenset[str]]:
    if not path:
        return []
    raw = json.loads(open(path).read())
    if not isinstance(raw, list) or not all(isinstance(g, list) for g in raw):
        raise ValueError('equivalence must be a JSON list of lists of tokens')
    return [frozenset(g) for g in raw]


def parse_handle(text: str) -> list[int]:
    """Comma-separated 1-based positions, with `a-b` ranges."""
    out: set[int] = set()
    for part in (p.strip() for p in text.split(',')):
        if not part:
            continue
        if '-' in part.lstrip('-'):
            lo, hi = part.split('-', 1)
            out.update(range(int(lo), int(hi) + 1))
        else:
            out.add(int(part))
    return sorted(out)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument('--items', required=True, help='JSON {name: tokens}')
    p.add_argument('--subject', required=True, help='the item the claim favours')
    p.add_argument('--contrast', required=True, help='comma-separated item names')
    p.add_argument('--handle', required=True, help='1-based positions design can touch, e.g. 4,9,11-14')
    p.add_argument('--equivalence', help='JSON list of lists of interchangeable tokens')
    p.add_argument('--min-divergent', type=int, default=2)
    p.add_argument('--min-substantive', type=int, default=1)
    a = p.parse_args(argv)

    try:
        items = load_items(a.items)
        groups = load_groups(a.equivalence)
        handle = parse_handle(a.handle)
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        print(f'FATAL: {type(exc).__name__}: {exc}', file=sys.stderr)
        return 2
    if not handle:
        print('FATAL: empty handle', file=sys.stderr)
        return 2
    missing = [n for n in [a.subject, *a.contrast.split(',')] if n.strip() and n.strip() not in items]
    if missing:
        print(f'FATAL: not in --items: {missing}. Have: {sorted(items)}', file=sys.stderr)
        return 2

    res = analyse(items[a.subject],
                  {n.strip(): items[n.strip()] for n in a.contrast.split(',') if n.strip()},
                  handle, groups, a.min_divergent, a.min_substantive)
    print(json.dumps(res, indent=2))
    return 0 if res['reachable'] else 3


if __name__ == '__main__':
    sys.exit(main())
