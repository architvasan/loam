"""The neuron-dynamics skill's examples must be able to answer the question they demonstrate.

An example is copied more often than a table is read. The first version of SKILL.md documented
`--set class_i --current 45`, five pA above class I's onset of ~40, and in the first campaign run
against it two of three code-generators probed class_i at 45 while the one that read the onset
table used 40. At 45 the lowest available rate is 10.07 Hz -- above class II's 9.09 Hz onset rate
-- so those runs put Class I ABOVE Class II and inverted the claim under test, with exit 0 and a
plausible JSON artifact the whole way.

So the examples are pinned: every current an example names must sit within, or span, the onset of
the set it names.
"""
import re
from pathlib import Path

SKILL = Path(__file__).resolve().parent.parent / 'skills' / 'neuron-dynamics' / 'SKILL.md'

# The onsets SKILL.md itself documents, and how far below one an example may legitimately start.
ONSET = {'class_i': 40.0, 'class_ii': 89.0}
TOLERANCE = 3.0        # an example may begin a little below onset; it may not begin above it


def _examples():
    """Every adapter invocation in the skill, as (param_set, currents it probes)."""
    found = []
    for line in SKILL.read_text().splitlines():
        if 'morris_lecar.py' not in line or line.lstrip().startswith('#'):
            continue
        m = re.search(r'--set\s+(\S+)', line)
        if not m:
            continue
        pset = m.group(1)
        single = re.search(r'--current\s+([0-9.]+)', line)
        sweep = re.search(r'--fi-sweep\s+([0-9.]+):([0-9.]+):([0-9.]+)', line)
        if single:
            found.append((line.strip(), pset, [float(single.group(1))]))
        elif sweep:
            lo, hi, _ = (float(g) for g in sweep.groups())
            found.append((line.strip(), pset, [lo, hi]))
    return found


def test_the_skill_actually_shows_some_examples():
    assert _examples(), 'no adapter examples parsed from SKILL.md: this guard would pass vacuously'


def test_no_example_probes_only_above_onset():
    """The exact defect that misled two of three agents, pinned so it cannot come back."""
    offending = []
    for raw, pset, currents in _examples():
        onset = ONSET.get(pset)
        if onset is None:
            continue
        if min(currents) > onset + TOLERANCE:
            offending.append(f'{pset}: starts at {min(currents)}, onset is {onset} -- {raw}')
    assert offending == [], 'examples that cannot see onset:\n' + '\n'.join(offending)


def test_a_sweep_example_spans_its_onset():
    for raw, pset, currents in _examples():
        onset = ONSET.get(pset)
        if onset is None or len(currents) != 2:
            continue
        lo, hi = currents
        assert lo <= onset <= hi, f'{pset} sweep {lo}:{hi} does not span onset {onset} -- {raw}'


def test_the_documented_onsets_match_the_table_in_the_file():
    """If the table is ever corrected, this test's own constants must be corrected with
    it -- which is how the 2026-12-22 correction was caught rather than half-applied.

    The RATES are pinned alongside the onsets now, because the onsets were never the part
    that was wrong. The table said class_i first reaches 1.06 Hz, a figure obtained by
    dividing spikes by the window: at onset that is two spikes in two seconds, which is a
    latency and not a rate, and the tool does not report it as a sustained rate at all.
    A documented value no agent can observe is a false premise, and three other files
    had copied it.
    """
    text = SKILL.read_text()
    assert 'onset at I=41' in text, 'class_i onset no longer documented as 41'
    assert 'onset at I=89' in text, 'class_ii onset no longer documented as 89'
    assert '**5.11 Hz**' in text, 'class_i lowest sustained rate no longer documented'
    assert '**9.23 Hz**' in text, 'class_ii lowest sustained rate no longer documented'
    assert '1.06 Hz** |' not in text, 'the unobservable figure is back in the table'
