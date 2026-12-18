#!/usr/bin/env python3
"""Binder-design adapter: turn a registry of binder cases into the axes the core compares.

The core knows nothing about proteins. It needs, per candidate axis, a distance between every
pair of cases. Supplying those distances is field knowledge, and for binder design and binder
VERIFICATION the candidate axes are the ones people actually reach for when they assume a
metric will keep working on a new target:

  target_sequence     1 - fractional identity between the two targets' sequences.
  target_family       same annotated family or not. The coarse "it's another kinase" move.
  epitope_overlap     Jaccard distance between epitope residue sets. ONLY defined within one
                      target -- residue numbering does not carry across proteins, so across
                      targets this pair is reported as unknown rather than as far. Guessing
                      here would be the single easiest way to fake a governing axis.
  epitope_character   distance between the two epitopes' physicochemical composition
                      (hydrophobic / charged / aromatic fraction, mean residue volume). This
                      one IS comparable across targets, which is what makes it the interesting
                      axis: it is the only epitope-level axis that can license cross-target
                      transfer at all.
  modality            same binder class (DARPin, monobody, antibody, de novo miniprotein).
  assay               same measurement regime. A verifier checked against a co-crystal and one
                      checked against SPR affinity were not checked for the same thing.

Why `epitope_overlap` exists even though it is within-target only: it is the axis that catches
the failure the whole skill was built for. Two binders against the SAME protein -- identical on
sequence, family, fold and function, zero distance on every target-level axis -- can disagree
completely about whether a selectivity verifier works, because they engage different surfaces.
Any axis set without an epitope term will call those two cases interchangeable, hand the
verifier a clean bill of health, and be wrong.

    python3 binder_target.py --registry cases.json [--query ID] [--verifier NAME]

Registry JSON:

    {"targets": {"<name>": {"sequence": "...", "family": "...", "uniprot": "..."}},
     "cases":   [{"id": "...", "target": "<name>", "epitope": ["25-40", 95, ...],
                  "modality": "...", "assay": "...",
                  "outcome": "<label>" | "performance": {"<verifier>": 0.0..1.0},
                  "citation": "..."}],
     "near":    {"<axis>": 0.15}}

Exit code is the core's. Stdlib only, no network: every number comes from the registry.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from core import transfer  # noqa: E402

# Kyte-Doolittle hydropathy, formal charge at pH 7, aromaticity, and van der Waals volume (A^3).
# Only used to describe an epitope's CHARACTER, never to predict binding -- these four numbers
# are a coarse summary of what a binder has to complement, which is the level the axis needs.
HYDROPATHY = {
    'A': 1.8, 'R': -4.5, 'N': -3.5, 'D': -3.5, 'C': 2.5, 'Q': -3.5, 'E': -3.5, 'G': -0.4,
    'H': -3.2, 'I': 4.5, 'L': 3.8, 'K': -3.9, 'M': 1.9, 'F': 2.8, 'P': -1.6, 'S': -0.8,
    'T': -0.7, 'W': -0.9, 'Y': -1.3, 'V': 4.2,
}
CHARGE = {'D': -1.0, 'E': -1.0, 'K': 1.0, 'R': 1.0, 'H': 0.1}
AROMATIC = set('FWYH')
VOLUME = {
    'A': 88.6, 'R': 173.4, 'N': 114.1, 'D': 111.1, 'C': 108.5, 'Q': 143.8, 'E': 138.4,
    'G': 60.1, 'H': 153.2, 'I': 166.7, 'L': 166.7, 'K': 168.6, 'M': 162.9, 'F': 189.9,
    'P': 112.7, 'S': 89.0, 'T': 116.1, 'W': 227.8, 'Y': 193.6, 'V': 140.0,
}

# Default near-thresholds per axis. Each is the distance below which a practitioner would say
# "same situation" without hesitating -- which is exactly the assumption under test, so these
# are deliberately generous. A generous threshold makes `does_not_govern` harder to dodge.
NEAR = {
    'target_sequence': 0.15,
    'target_family': 0.5,
    'epitope_overlap': 0.50,
    'epitope_character': 0.20,
    'modality': 0.5,
    'assay': 0.5,
}


def parse_epitope(spec):
    """Residue numbers from a list of ints and 'a-b' range strings."""
    out = set()
    for item in spec or ():
        if isinstance(item, int):
            out.add(item)
            continue
        text = str(item).strip()
        if '-' in text:
            lo, hi = text.split('-', 1)
            out.update(range(int(lo), int(hi) + 1))
        else:
            out.add(int(text))
    return out


def sequence_distance(a, b):
    """1 - fractional identity, positionwise over the shared length.

    Deliberately alignment-free: these are paralogs and orthologs supplied already in register,
    and silently aligning them here would hide a registry that is not. Length difference is
    charged as mismatch so an unaligned pair cannot score as identical.
    """
    if not a or not b:
        return None
    n = min(len(a), len(b))
    same = sum(1 for i in range(n) if a[i] == b[i])
    return round(1.0 - same / max(len(a), len(b)), 4)


def epitope_descriptor(sequence, residues):
    """Four normalised numbers describing what a binder at this epitope must complement."""
    aas = [sequence[r - 1] for r in sorted(residues)
           if 1 <= r <= len(sequence) and sequence[r - 1] in VOLUME]
    if not aas:
        return None
    n = len(aas)
    return {
        # Hydropathy spans -4.5..4.5; map onto 0..1 so no one descriptor dominates the metric.
        'hydropathy': (sum(HYDROPATHY[a] for a in aas) / n + 4.5) / 9.0,
        'charge': (sum(CHARGE.get(a, 0.0) for a in aas) / n + 1.0) / 2.0,
        'aromatic': sum(1 for a in aas if a in AROMATIC) / n,
        'volume': (sum(VOLUME[a] for a in aas) / n - 60.1) / (227.8 - 60.1),
        'n_residues': n,
    }


def descriptor_distance(d_a, d_b):
    """Euclidean distance over the four descriptors, scaled so the max is 1."""
    if d_a is None or d_b is None:
        return None
    keys = ('hydropathy', 'charge', 'aromatic', 'volume')
    sq = sum((d_a[k] - d_b[k]) ** 2 for k in keys)
    return round(math.sqrt(sq) / math.sqrt(len(keys)), 4)


def build_axes(registry):
    """Compute every pairwise distance the core will compare, and say what was left unknown."""
    targets, cases = registry['targets'], registry['cases']
    near = dict(NEAR)
    near.update(registry.get('near') or {})

    info = {}
    for c in cases:
        tgt = targets[c['target']]
        res = parse_epitope(c.get('epitope'))
        info[c['id']] = {
            'target': c['target'], 'sequence': tgt.get('sequence', ''),
            'family': tgt.get('family'), 'residues': res,
            'descriptor': epitope_descriptor(tgt.get('sequence', ''), res),
            'modality': c.get('modality'), 'assay': c.get('assay'),
        }

    axes = {name: {'near': near[name], 'distances': {}} for name in NEAR}
    notes = []
    ids = [c['id'] for c in cases]
    for i, a in enumerate(ids):
        for b in ids[i + 1:]:
            ia, ib, key = info[a], info[b], f'{a}|{b}'

            d = sequence_distance(ia['sequence'], ib['sequence'])
            if d is not None:
                axes['target_sequence']['distances'][key] = d

            if ia['family'] and ib['family']:
                axes['target_family']['distances'][key] = 0.0 if ia['family'] == ib['family'] else 1.0

            # Residue numbering is only comparable within one target. Across targets this is
            # left out entirely; see the module docstring.
            if ia['target'] == ib['target'] and (ia['residues'] or ib['residues']):
                union = ia['residues'] | ib['residues']
                inter = ia['residues'] & ib['residues']
                axes['epitope_overlap']['distances'][key] = round(1.0 - len(inter) / len(union), 4)
            elif ia['target'] != ib['target']:
                notes.append(f'{key}: epitope_overlap undefined across targets '
                             f"({ia['target']} vs {ib['target']})")

            dd = descriptor_distance(ia['descriptor'], ib['descriptor'])
            if dd is not None:
                axes['epitope_character']['distances'][key] = dd

            for axis, field in (('modality', 'modality'), ('assay', 'assay')):
                if ia[field] and ib[field]:
                    axes[axis]['distances'][key] = 0.0 if ia[field] == ib[field] else 1.0

    return axes, notes, info


def _to_field_terms(res, info):
    """Rename the core's generic language into the terms a binder campaign uses."""
    res['n_binder_cases'] = res.pop('n_cases')
    t = res.get('transfer')
    if t:
        t['case'] = t.pop('query')
        t['reference_binders'] = t.pop('neighbours', [])
        if t['reference_binders']:
            t['reference_epitopes'] = {
                n: f"{info[n]['target']} "
                   f"{min(info[n]['residues'])}-{max(info[n]['residues'])}"
                if info[n]['residues'] else info[n]['target']
                for n in t['reference_binders']
            }
    return res


def run(registry_path, query=None, verifier=None, near_max=transfer.NEAR_MAX_DIVERGENCE,
        min_sep=transfer.MIN_SEPARATION, min_pairs=transfer.MIN_PAIRS,
        min_refs=transfer.MIN_REFERENCES):
    with open(registry_path) as fh:
        registry = json.load(fh)
    axes, notes, info = build_axes(registry)
    spec = {'axes': axes, 'cases': registry['cases']}
    res = transfer.analyse(spec, verifier, query, near_max, min_sep, min_pairs, min_refs)
    res['undefined_pairs'] = notes
    res = _to_field_terms(res, info)
    rc = 0
    if not res['governing_axes']:
        rc = 3
    elif res.get('transfer') and res['transfer']['band'] != 'licensed':
        rc = 3
    return res, rc


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    p.add_argument('--registry', required=True)
    p.add_argument('--query', help='case id to decide transfer for')
    p.add_argument('--verifier', help='numeric performance key; omit to use `outcome`')
    p.add_argument('--near-max-divergence', type=float, default=transfer.NEAR_MAX_DIVERGENCE)
    p.add_argument('--min-separation', type=float, default=transfer.MIN_SEPARATION)
    p.add_argument('--min-pairs', type=int, default=transfer.MIN_PAIRS)
    p.add_argument('--min-references', type=int, default=transfer.MIN_REFERENCES)
    p.add_argument('--json', action='store_true')
    a = p.parse_args(argv)

    try:
        res, rc = run(a.registry, a.query, a.verifier, a.near_max_divergence,
                      a.min_separation, a.min_pairs, a.min_references)
    except (OSError, ValueError, KeyError) as exc:
        print(f'cannot read {a.registry}: {exc}', file=sys.stderr)
        return 2

    if a.json:
        print(json.dumps(res, indent=2))
    else:
        print(transfer.render({**res, 'n_cases': res['n_binder_cases']}))
        if res['misleading_axes']:
            print('\nMISLEADING -- near cases disagree: ' + ', '.join(res['misleading_axes']))
    return rc


if __name__ == '__main__':
    sys.exit(main())
