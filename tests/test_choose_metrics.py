"""Choosing a metric SET: what a proposal must carry, and what the set is actually worth.

The property under test throughout is that an agent cannot get a metric into a set by saying
good things about it. It can only record evidence, and admission and rank follow. Every test
below is an attempt to get a metric admitted, ranked, or credited on evidence that does not
support it.
"""

import importlib.util
import json
import re
from pathlib import Path

import pytest

SKILL = Path(__file__).resolve().parent.parent / 'skills' / 'choose-metrics'


def _load(name, relpath):
    spec = importlib.util.spec_from_file_location(name, SKILL / relpath)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


pareto = _load('pareto', 'scripts/core/pareto.py')
records = _load('records', 'scripts/core/records.py')
selection = _load('selection', 'scripts/core/selection.py')

HYPOTHESIS = (SKILL / 'examples' / 'hypothesis.txt').read_text()
CANDIDATES = json.loads((SKILL / 'examples' / 'candidates.json').read_text())['candidates']
COST = json.loads((SKILL / 'examples' / 'source-cost.json').read_text())


def sc(mu, sigma=0.05, basis='stated'):
    return {'mu': mu, 'sigma': sigma, 'basis': basis}


def good(cid='m', span='long-context retrieval accuracy', **over):
    base = {
        'id': cid, 'citation': 'doi:10.0000/x', 'against': 'experiment',
        'property': 'a property', 'computed_from': 'run_a', 'hypothesis_span': span,
        'scores': {a: sc(0.7) for a in records.AXES},
    }
    base.update(over)
    return base


def _by_id(seq, cid):
    return next(c for c in seq if c['id'] == cid)


# --- the front -------------------------------------------------------------------------------

def test_a_candidate_better_on_every_axis_dominates():
    a = good('a', scores={x: sc(0.9) for x in records.AXES})
    b = good('b', scores={x: sc(0.5) for x in records.AXES})
    assert pareto.dominates(a, b, records.PRIMARY)
    assert not pareto.dominates(b, a, records.PRIMARY)


def test_a_tie_on_every_axis_is_not_domination():
    a, b = good('a'), good('b')
    assert not pareto.dominates(a, b, records.PRIMARY)


def test_the_demoted_axis_can_break_a_tie_but_never_decides_a_layer():
    """Feasibility must never outvote the axes that count. This is the whole reason it is
    excluded from dominance rather than given a small weight."""
    cheap = good('cheap', scores={**{x: sc(0.4) for x in records.PRIMARY},
                                  'feasibility': sc(1.0)})
    good_one = good('good', scores={**{x: sc(0.9) for x in records.PRIMARY},
                                    'feasibility': sc(0.0)})
    ranked = pareto.rank([cheap, good_one], records.PRIMARY,
                         within_layer=records.WITHIN_LAYER)

    assert _by_id(ranked, 'good')['layer'] == 0
    assert _by_id(ranked, 'cheap')['layer'] == 1
    assert ranked[0]['id'] == 'good'


def test_feasibility_orders_within_one_layer():
    a = good('a', scores={**{x: sc(0.5) for x in records.PRIMARY}, 'feasibility': sc(0.2)})
    b = good('b', scores={**{x: sc(0.5) for x in records.PRIMARY}, 'feasibility': sc(0.9)})
    ranked = pareto.rank([a, b], records.PRIMARY, within_layer=records.WITHIN_LAYER)

    assert {c['layer'] for c in ranked} == {0}
    assert ranked[0]['id'] == 'b'


def test_confidence_collapses_when_the_scores_are_guesses():
    """A front computed from guesses looks as crisp as one from measurements. The probability
    is the only thing that distinguishes them, so it must actually move."""
    tight = [good('a', scores={x: sc(0.9, 0.01) for x in records.AXES}),
             good('b', scores={x: sc(0.4, 0.01) for x in records.AXES})]
    loose = [good('a', scores={x: sc(0.9, 0.40) for x in records.AXES}),
             good('b', scores={x: sc(0.4, 0.40) for x in records.AXES})]

    assert pareto.p_non_dominated(tight, records.PRIMARY)['a'] > 0.99
    assert pareto.p_non_dominated(loose, records.PRIMARY)['b'] > 0.2


def test_zero_uncertainty_falls_back_to_the_deterministic_comparison():
    a = good('a', scores={x: sc(0.9, 0.0) for x in records.AXES})
    b = good('b', scores={x: sc(0.4, 0.0) for x in records.AXES})
    assert pareto.p_dominates(a, b, records.PRIMARY) == 1.0
    assert pareto.p_dominates(b, a, records.PRIMARY) == 0.0


def test_a_missing_axis_is_an_error_not_a_zero():
    """Scoring a missing axis as zero would silently demote a candidate nobody scored."""
    broken = good('x', scores={'relevance': sc(0.5)})
    with pytest.raises(KeyError):
        pareto.layers([broken, good('y')], records.PRIMARY)


# --- what a record must carry ------------------------------------------------------------

def test_a_complete_record_is_admitted():
    assert records.structural_problems(good(), HYPOTHESIS) == []


@pytest.mark.parametrize('citation', ['', 'TBD', 'n/a', 'none', 'unknown', '???', '--',
                                      'placeholder', 'doi:'])
def test_a_placeholder_citation_is_not_a_reference(citation):
    """Asked for a citation, an agent supplies one of these before it supplies nothing."""
    problems = records.structural_problems(good(citation=citation), HYPOTHESIS)
    assert any('placeholder' in p or 'missing required' in p for p in problems)


def test_a_metric_that_cannot_quote_the_hypothesis_is_refused():
    """The cheap trick that makes specificity checkable without a schema: a generically good
    metric has no clause to point at, because there isn't one."""
    problems = records.structural_problems(
        good(span='improves performance on the benchmark'), HYPOTHESIS)
    assert any('not a verbatim quote' in p for p in problems)


def test_a_quote_that_was_rewrapped_still_matches():
    """The hypothesis file wraps lines; a model quoting it will not reproduce the newline."""
    span = 'long-context retrieval accuracy\n   more than it degrades'
    assert records.structural_problems(good(span=span), HYPOTHESIS) == []


def test_a_two_word_quote_identifies_nothing():
    problems = records.structural_problems(good(span='4 bits'), HYPOTHESIS)
    assert any('too short' in p for p in problems)


def test_a_score_without_a_basis_is_a_number_the_agent_chose():
    cand = good()
    cand['scores']['relevance'] = {'mu': 0.9, 'sigma': 0.05, 'basis': '   '}
    assert any("states no basis" in p for p in
               records.structural_problems(cand, HYPOTHESIS))


@pytest.mark.parametrize('mu', [-0.1, 1.5, 2.0])
def test_a_score_outside_the_scale_is_refused(mu):
    cand = good()
    cand['scores']['discrimination'] = sc(mu)
    assert any('outside 0..1' in p for p in records.structural_problems(cand, HYPOTHESIS))


def test_an_unknown_evidence_kind_is_refused():
    problems = records.structural_problems(good(against='vibes'), HYPOTHESIS)
    assert any('is not one of' in p for p in problems)


def test_every_problem_is_reported_not_just_the_first():
    """An agent fixing problems one round-trip at a time is an agent burning rounds."""
    cand = good(citation='TBD', against='vibes', span='nope not in there')
    assert len(records.structural_problems(cand, HYPOTHESIS)) >= 3


# --- evidence tiers ------------------------------------------------------------------------

def test_experiment_backed_discrimination_stands_unchanged():
    out = records.weigh_evidence(good(against='experiment'))
    assert out['scores']['discrimination']['mu'] == pytest.approx(0.7)


def test_same_family_agreement_is_pulled_toward_no_information_and_widened():
    """Two models of one family share their blind spots, so their agreement measures common
    ancestry. A large reported separation must not survive as a large score."""
    cand = good(against='same_family_model')
    cand['scores']['discrimination'] = sc(0.95, 0.02)
    out = records.weigh_evidence(cand)
    d = out['scores']['discrimination']

    assert d['mu'] < 0.7
    assert d['sigma'] > 0.02
    assert d['reported_mu'] == 0.95


def test_shrinkage_is_monotone_in_the_strength_of_the_evidence():
    mus = []
    for against in ('experiment', 'orthogonal_computation', 'same_family_model', 'none'):
        cand = good(against=against)
        cand['scores']['discrimination'] = sc(0.9)
        mus.append(records.weigh_evidence(cand)['scores']['discrimination']['mu'])
    assert mus == sorted(mus, reverse=True)


def test_only_discrimination_is_tiered():
    """The other three axes are judgements made now, not figures imported from a paper, so
    there is no external check to tier them by."""
    out = records.weigh_evidence(good(against='none'))
    for axis in ('relevance', 'subject_similarity', 'feasibility'):
        assert out['scores'][axis]['mu'] == pytest.approx(0.7)


def test_weighing_does_not_mutate_the_record_it_was_given():
    cand = good(against='none')
    records.weigh_evidence(cand)
    assert cand['scores']['discrimination']['mu'] == 0.7
    assert 'reported_mu' not in cand['scores']['discrimination']


# --- shared computation ----------------------------------------------------------------------

def test_shared_upstream_computation_groups_transitively():
    cands = [good('a', computed_from='r1'), good('b', computed_from=['r1', 'r2']),
             good('c', computed_from='r2'), good('d', computed_from='r3')]
    groups = records.source_groups(cands)

    assert sorted(next(v for v in groups.values() if 'a' in v)) == ['a', 'b', 'c']
    assert ['d'] in groups.values()


def test_an_undeclared_source_claims_no_corroboration():
    """Guessing that two undeclared metrics are independent is the generous reading, and the
    generous reading is what lets a set look like a consensus it is not."""
    cands = [good('a', computed_from=[]), good('b', computed_from=[])]
    cands[0].pop('computed_from')
    cands[1].pop('computed_from')
    groups = records.source_groups(cands)
    assert len(groups) == 2


# --- the set ---------------------------------------------------------------------------------

def test_the_shipped_example_selects_a_complete_set():
    report, rc = selection.analyse(HYPOTHESIS, CANDIDATES, COST)

    assert rc == 0 and report['complete']
    assert report['n_admitted'] == 5
    assert {e['id'] for e in report['excluded']} == {
        'invented_metric', 'generically_good_metric', 'unjustified_scores'}


def test_shared_sources_are_charged_once():
    """Two metrics off one run cost one run. Summing makes a cheap set look expensive and
    pushes the answer toward thin sets."""
    report, _ = selection.analyse(HYPOTHESIS, CANDIDATES, COST)

    assert report['set']['sources'] == ['eval_run_longctx', 'eval_run_shortctx']
    assert report['set']['cost'] == pytest.approx(5.0)


def test_readings_of_one_computation_are_admitted_but_counted_once():
    """Nothing is excluded for redundancy -- a second reading of a run you already pay for is
    free. It simply must not look like a second confirmation."""
    cands = [good('a', computed_from='one_run'), good('b', computed_from='one_run'),
             good('c', computed_from='one_run')]
    report, _ = selection.analyse(HYPOTHESIS, cands)

    assert report['set']['n_metrics'] == 3
    assert report['set']['independent_evidence'] == 1
    assert any('shared ancestry' in c for c in report['caveats'])


def test_a_necessary_metric_is_admitted_whatever_its_scores():
    """Necessity is a constraint, not an objective. On an axis, a high score elsewhere could
    trade it away -- which is what 'necessary' denies."""
    weak = good('must_have', necessary=True,
                scores={x: sc(0.01) for x in records.AXES})
    strong = good('nice_to_have', scores={x: sc(0.99) for x in records.AXES})
    report, rc = selection.analyse(HYPOTHESIS, [weak, strong])

    assert rc == 0
    assert _by_id(report['selected'], 'must_have')['admitted_as'] == 'necessary'


def test_a_set_missing_a_necessary_metric_is_incomplete_not_ranked():
    report, rc = selection.analyse(HYPOTHESIS, [good('present')], necessary=['absent'])

    assert rc == 3
    assert report['complete'] is False
    assert report['necessary']['missing'] == ['absent']


def test_a_necessary_metric_still_faces_the_structural_check():
    """Necessity buys a place in the set, not an exemption from having evidence."""
    bad = good('must_have', necessary=True, citation='TBD')
    report, rc = selection.analyse(HYPOTHESIS, [bad])

    assert rc == 3
    assert report['excluded'][0]['necessary'] is True
    assert report['necessary']['missing'] == ['must_have']


def test_everything_excluded_is_not_a_passing_run():
    report, rc = selection.analyse(HYPOTHESIS, [good('x', citation='TBD')])
    assert rc == 3
    assert report['selected'] == []


def test_an_excluded_metric_is_reported_with_its_reason_not_silently_dropped():
    report, _ = selection.analyse(HYPOTHESIS, CANDIDATES, COST)
    reasons = {e['id']: e['problems'] for e in report['excluded']}

    assert any('placeholder' in p for p in reasons['invented_metric'])
    assert any('verbatim' in p for p in reasons['generically_good_metric'])


def test_cli_exit_codes(tmp_path):
    h = tmp_path / 'h.txt'
    h.write_text(HYPOTHESIS)
    ok = tmp_path / 'ok.json'
    ok.write_text(json.dumps([good('a')]))

    assert selection.main(['--hypothesis-file', str(h), '--candidates', str(ok)]) == 0
    assert selection.main(['--hypothesis-file', str(h), '--candidates', str(ok),
                           '--necessary', 'absent']) == 3

    bad = tmp_path / 'bad.json'
    bad.write_text('{not json')
    assert selection.main(['--hypothesis-file', str(h), '--candidates', str(bad)]) == 2


def test_no_discipline_vocabulary_leaks_into_the_engine():
    """The engine must carry no field's terms. This is a guard, not a style check: a domain
    word in the core is a sign the field logic has leaked out of an adapter."""
    # Whole words only: "consequence" is not "sequence", and a guard that cannot tell them
    # apart would be rewritten around rather than obeyed.
    banned = ('protein', 'binder', 'epitope', 'paralog', 'residue', 'molecule', 'docking',
              'folding', 'iptm', 'ipsae', 'dockq', 'plddt', 'rmsd', 'ligand', 'genome')
    for name in ('pareto.py', 'records.py', 'selection.py'):
        text = (SKILL / 'scripts' / 'core' / name).read_text().lower()
        hits = [w for w in banned if re.search(rf'\b{w}', text)]
        assert not hits, f'{name} mentions field term(s): {hits}'
