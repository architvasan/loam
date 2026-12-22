#!/usr/bin/env python3
"""An append-only, hash-linked record of every contract a campaign has operated under.

What the per-contract digest in `contract.py` can and cannot do. It identifies one contract, so
an edit to that contract is detectable against the selection artifact it descends from. It says
nothing at all about the SET: a validator that quietly discards the contract it was doing badly
against and writes a fresh, easier one leaves two perfectly valid contracts and no trace that the
first was ever in force. Each is internally consistent. Nothing is tampered with. The swap is
invisible because the evidence of it is an absence.

So each entry carries the digest of the entry before it, in the manner of any tamper-evident log.
Removing an entry, reordering two, or inserting one after the fact all break the chain at a named
position, because every later link was computed over the one that is now missing or different.

What this is NOT. It is not a signature and it is not storage anybody else controls: a writer who
can append can also rewrite the whole file and recompute every link. A hash chain converts
"silently drop the inconvenient entry" into "rewrite the entire history", which is a far larger
and more visible act, and it makes an honest copy held anywhere else sufficient to prove the
difference. Enforcement that an agent cannot write here at all is a property of which process
holds which tool, not of this file.

    python3 ledger.py append --ledger ledger.jsonl --contract contract.json --actor chooser
    python3 ledger.py verify --ledger ledger.jsonl

Exit 0 when the chain is intact, 3 when it is not. Stdlib only.
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

LEDGER_VERSION = 1
GENESIS = '0' * 64


def _digest(payload) -> str:
    import hashlib
    canonical = json.dumps(payload, sort_keys=True, separators=(',', ':'), ensure_ascii=False)
    return hashlib.sha256(canonical.encode('utf-8')).hexdigest()


def link(entry: dict) -> str:
    """The digest of an entry, over everything except the link itself."""
    return _digest({k: v for k, v in entry.items() if k != 'link'})


def read(path: str | Path) -> list[dict]:
    p = Path(path)
    if not p.exists():
        return []
    return [json.loads(line) for line in p.read_text().splitlines() if line.strip()]


def append(path: str | Path, contract: dict, actor: str, note: str = '') -> dict:
    """Add one entry. The caller supplies `actor` because who put a reward in force is part of
    the record: the whole point of the split is that it is not always the same party."""
    entries = read(path)
    entry = {
        'ledger_version': LEDGER_VERSION,
        'seq': len(entries),
        'prev': entries[-1]['link'] if entries else GENESIS,
        'contract_hash': contract.get('hash'),
        'objective': contract.get('objective'),
        'metrics': sorted(m.get('id') for m in contract.get('metrics') or []
                          if isinstance(m, dict)),
        'derived_from': (contract.get('derived_from') or {}).get('artifact'),
        'actor': actor,
        'note': note,
        'at': datetime.now(timezone.utc).isoformat(timespec='seconds'),
    }
    entry['link'] = link(entry)
    with Path(path).open('a') as fh:
        fh.write(json.dumps(entry, sort_keys=True) + '\n')
    return entry


def verify(path: str | Path) -> list[str]:
    """Everything wrong with the chain, in plain words. Empty means intact."""
    problems: list[str] = []
    entries = read(path)
    if not entries:
        return problems
    prev_link = GENESIS
    for i, e in enumerate(entries):
        if e.get('seq') != i:
            problems.append(f'entry {i} calls itself seq {e.get("seq")}: an entry was removed, '
                            f'inserted or reordered')
        if e.get('prev') != prev_link:
            problems.append(f'entry {i} points back to {str(e.get("prev"))[:12]}, but the entry '
                            f'before it hashes to {prev_link[:12]}: the chain is broken here')
        recomputed = link(e)
        if e.get('link') != recomputed:
            problems.append(f'entry {i} was edited after it was written: it carries '
                            f'{str(e.get("link"))[:12]} and now hashes to {recomputed[:12]}')
        prev_link = e.get('link') or recomputed
    return problems


def switches(path: str | Path) -> list[dict]:
    """Every point where the reward in force CHANGED, and who changed it. An intact chain still
    permits a swap; it only guarantees the swap is on the record. This is what reads it off."""
    out, entries = [], read(path)
    for a, b in zip(entries, entries[1:]):
        changed = {k: {'was': a.get(k), 'now': b.get(k)}
                   for k in ('objective', 'metrics', 'contract_hash') if a.get(k) != b.get(k)}
        if changed:
            out.append({'at_seq': b.get('seq'), 'by': b.get('actor'), 'at': b.get('at'),
                        'changed': changed})
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest='cmd', required=True)
    a = sub.add_parser('append')
    a.add_argument('--ledger', required=True)
    a.add_argument('--contract', required=True)
    a.add_argument('--actor', required=True)
    a.add_argument('--note', default='')
    v = sub.add_parser('verify')
    v.add_argument('--ledger', required=True)

    args = ap.parse_args(argv)
    if args.cmd == 'append':
        entry = append(args.ledger, json.loads(Path(args.contract).read_text()), args.actor,
                       args.note)
        print(f"appended seq {entry['seq']}  objective {entry['objective']}  "
              f"link {entry['link'][:16]}")
        return 0

    problems = verify(args.ledger)
    entries = read(args.ledger)
    print(f'{len(entries)} entries')
    for s in switches(args.ledger):
        print(f"  seq {s['at_seq']}: the reward in force changed, by {s['by']} "
              f"({', '.join(s['changed'])})")
    if problems:
        print('CHAIN BROKEN:')
        for p in problems:
            print(f'  - {p}')
        return 3
    print('chain intact')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
