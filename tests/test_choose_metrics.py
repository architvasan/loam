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


# --- the spiking adapter: the testbed where the answer is known -----------------------------

spike = _load('spike_dynamics', 'scripts/adapters/spike_dynamics.py')
SPIKING_HYPOTHESIS = (SKILL / 'examples' / 'spiking-hypothesis.txt').read_text()
# Short runs and two replicates: enough to exercise every branch, fast enough for CI.
FAST = {'replicates': 2, 't_end': 700.0}


def test_the_adapters_candidates_survive_the_core_structural_check():
    """An adapter that emits records the core refuses is an adapter that does not work."""
    for cand in spike.candidates():
        assert records.structural_problems(cand, SPIKING_HYPOTHESIS) == [], cand['id']


def test_the_quantity_the_class_is_defined_by_is_marked_necessary():
    necessary = [c['id'] for c in spike.candidates() if c.get('necessary')]
    assert necessary == ['min_sustained_rate']


def test_every_candidate_declares_the_one_sweep_they_all_share():
    """They cost one sweep between them, and their agreement is one sweep agreeing with itself."""
    assert {c['computed_from'] for c in spike.candidates()} == {spike.SWEEP}

    report, _ = selection.analyse(SPIKING_HYPOTHESIS, spike.candidates())
    assert report['set']['independent_evidence'] == 1
    assert report['set']['cost'] == pytest.approx(1.0)
    assert any('shared ancestry' in c for c in report['caveats'])


def test_a_metric_below_its_floor_of_meaning_is_reported_constant_not_scored():
    """isi_cv sits around 5e-7 on a deterministic orbit: not numerically degenerate, so the
    core's noise-floor guard correctly declines to fire, yet 5e-7 is semantically zero for a
    dimensionless coefficient of variation. Left alone it scored a between/within ratio of
    2.06 -- enough to clear a --min-ratio of 2.0 and be ranked on. The floor is FIELD
    knowledge and belongs here, not in the core.
    """
    out = spike.measure(['isi_cv'], **FAST)
    entry = out['metrics']['isi_cv']

    assert entry['ratio'] is None
    assert 'CONSTANT' in entry['reason']


def test_discrimination_is_re_measured_by_running_the_system():
    """The thing the binder problem could never do: compute the separation ourselves rather
    than importing whatever a paper reported."""
    out = spike.measure(['min_sustained_rate', 'mean_rate'], **FAST)

    assert out['axis'] == 'excitability_class'
    assert out['true_class'] == {'class_i': 'I', 'class_ii': 'II'}
    assert out['metrics']['min_sustained_rate']['ratio'] is not None


def test_the_measured_separation_replaces_the_reported_one_and_both_stay_visible():
    measured = spike.measure(['min_sustained_rate'], **FAST)
    cand = next(c for c in spike.candidates(measured) if c['id'] == 'min_sustained_rate')
    basis = cand['scores']['discrimination']['basis']

    assert basis.startswith('MEASURED')
    assert 'reported was' in basis


def test_without_a_measurement_the_record_says_the_figure_is_a_placeholder():
    cand = next(c for c in spike.candidates() if c['id'] == 'min_sustained_rate')
    assert 'placeholder' in cand['scores']['discrimination']['basis']


def test_a_metric_undefined_on_most_runs_is_not_silently_scored_zero():
    """Returning None where a metric cannot be computed, rather than 0.0, is what stops an
    undefined run from manufacturing a difference between the groups."""
    empty = spike.fi_slope_near_onset([{'current': 40, 'repetitive': False,
                                        'steady_rate_hz': None, 'isi': []}])
    assert empty is None


def test_the_adapter_names_a_floor_for_every_metric_it_offers():
    """A metric with no declared floor is one whose round-off nobody has thought about."""
    assert set(spike.FLOOR) == set(spike.METRICS)


def test_unknown_metric_names_are_refused_by_the_cli():
    assert spike.main(['--measure', '--metrics', 'not_a_metric']) == 2


# --- the measurement artifact, and what refinement can and cannot fix -----------------------

def test_onset_is_found_by_bisection_within_tolerance():
    found = spike.find_onset('class_i', t_end=3000.0, dt=0.05, tol=0.5,
                             bracket=(30.0, 60.0))
    assert found['onset'] == pytest.approx(40.0, abs=1.5)


def test_a_bracket_that_misses_the_onset_is_reported_not_guessed():
    """Returning a number from a bracket that does not contain a threshold would put a
    fabricated onset into every metric anchored to it."""
    too_low = spike.find_onset('class_i', t_end=1500.0, dt=0.05, bracket=(10.0, 20.0))
    too_high = spike.find_onset('class_i', t_end=1500.0, dt=0.05, bracket=(50.0, 60.0))

    assert too_low['onset'] is None and 'not firing' in too_low['reason']
    assert too_high['onset'] is None and 'already firing' in too_high['reason']


def test_the_observable_rate_floor_is_reported_with_the_onset():
    """Three spikes are needed to call firing repetitive, so a run of length T cannot observe a
    rate below 3/T. Class I's defining property is that arbitrarily low rates exist, so near
    onset the measured threshold is partly a statement about run length -- which has to be on
    the record, not inferred by whoever reads the number.
    """
    found = spike.find_onset('class_i', t_end=4000.0, dt=0.05, tol=1.0)
    assert found['observable_rate_floor_hz'] == pytest.approx(0.75)


def test_anchoring_the_sweep_to_each_runs_own_onset_is_recorded_as_such():
    out = spike.measure(['rheobase'], replicates=2, t_end=1200.0, refine=True)

    assert out['current_grid'] == "anchored to each run's own onset"
    assert set(out['onsets']) == {'class_i', 'class_ii'}


# --- one catalog entry, three parts behind it ------------------------------------------------

PARTS = ('design-objective', 'verifier-provenance', 'warrant-transfer')


def test_the_family_has_exactly_one_catalog_entry():
    """An agent choosing between four overlapping names picks by the wording of a description
    rather than by what it needs, and the wrong pick here is silent -- it reads a skill that
    answers a different question and never learns it asked the wrong one."""
    from loam import skills

    found = skills.discover([SKILL.parent])

    assert 'choose-metrics' in found
    for part in PARTS:
        assert part not in found, f'{part} is still a separate catalog entry'


def test_no_part_ships_a_skill_md_which_would_put_it_back_in_the_catalog():
    """discover() rglobs SKILL.md, so a part that regains one silently undoes this."""
    assert list((SKILL / 'parts').rglob('SKILL.md')) == []
    for part in PARTS:
        assert (SKILL / 'parts' / part / 'GUIDE.md').is_file()


def test_every_part_is_reachable_by_the_path_the_catalog_entry_advertises():
    """read_skill confines `file` under the skill root, so a part is reachable only because it
    lives INSIDE this skill. A part left outside would be named in SKILL.md and unreadable."""
    from loam import skills

    found = skills.discover([SKILL.parent])
    for part in PARTS:
        text = skills.read(found, 'choose-metrics', f'parts/{part}/GUIDE.md')
        assert not text.startswith('No file'), text[:120]
        assert 'part of the **choose-metrics** skill' in text


def test_a_parts_scripts_and_examples_are_reachable_too():
    """A part is a runnable check, so its scripts have to arrive with its instructions."""
    from loam import skills

    found = skills.discover([SKILL.parent])
    for path in ('parts/design-objective/scripts/core/discrimination.py',
                 'parts/warrant-transfer/examples/governing-axis-control.json',
                 'parts/verifier-provenance/examples/warranted-control.json'):
        assert not skills.read(found, 'choose-metrics', path).startswith('No file'), path


def test_every_read_skill_path_the_instructions_name_really_exists():
    """Drift between what SKILL.md tells an agent to read and what is on disk costs a round and
    teaches the agent the paths are unreliable."""
    import re

    text = (SKILL / 'SKILL.md').read_text()
    cited = re.findall(r"read_skill\('choose-metrics',\s*'([^']+)'\)", text)

    assert len(cited) == len(PARTS), cited
    for path in cited:
        assert (SKILL / path).is_file(), f'SKILL.md names {path}, which does not exist'


def test_the_adapter_finds_a_part_relative_to_the_skill_not_the_repo():
    """The parts moved once; anchoring on the repo root is what broke when they did."""
    assert spike._SKILL.name == 'choose-metrics'
    assert spike.discrimination.analyse_metric is not None


# --- a record arrives from a MODEL, so any level of it can be the wrong shape -----------------
# A campaign thread died inside check_derivation with `AttributeError: 'str' object has no
# attribute 'get'`: the tool whose purpose is telling an agent what to fix about its record
# crashed on the record instead. These pin the shapes that reached it.

@pytest.mark.parametrize('scores', ['high', 0.7, ['relevance'], True])
def test_scores_that_are_not_an_object_are_reported_not_raised(scores):
    problems = records.structural_problems(good(scores=scores), HYPOTHESIS)
    assert any('not an object keyed by axis' in p for p in problems), problems
    assert any('no score on axis' in p for p in problems), 'the axes are still missing'


@pytest.mark.parametrize('bad', ['0.9', 0.9, ['mu'], None])
def test_one_axis_scored_with_the_wrong_shape_is_reported_by_axis(bad):
    """A bare number for an axis is the plausible mistake: it looks like a score and carries no
    basis, so it cannot be audited. It must name the axis, not abort the record."""
    cand = good(scores={**{a: sc(0.7) for a in records.AXES}, 'relevance': bad})
    problems = records.structural_problems(cand, HYPOTHESIS)
    assert any("'relevance'" in p for p in problems), problems
    assert all("'discrimination'" not in p for p in problems), 'the sound axes stay sound'


def test_a_string_score_is_not_read_as_containing_mu_by_substring():
    """`'mu' not in s` is a SUBSTRING test when s is a string, so 'mu=0.9' would have passed the
    check and then failed on indexing. The shape guard has to come first."""
    cand = good(scores={**{a: sc(0.7) for a in records.AXES}, 'relevance': 'mu=0.9'})
    problems = records.structural_problems(cand, HYPOTHESIS)
    assert any('not an object with mu' in p for p in problems), problems


def test_every_malformed_shape_still_returns_a_list_of_sentences():
    """The contract check_derivation relies on: problems are reportable text, always."""
    for scores in ('high', {'relevance': 'x'}, {'relevance': None}, []):
        problems = records.structural_problems(good(scores=scores), HYPOTHESIS)
        assert isinstance(problems, list) and problems
        assert all(isinstance(p, str) and p for p in problems)


def test_a_bare_metric_name_where_a_record_belongs_is_excluded_not_raised():
    """Measured: a model returned a metric NAME where a record belonged, and `analyse` died on
    `.get` one line before the function whose whole job is to say what is wrong with a record.
    The agent saw an AttributeError about str, which names nothing it can act on."""
    cands = [{'id': 'real', 'citation': 'doi:10.0000/x', 'against': 'experiment',
              'property': 'the thing measured', 'hypothesis_span': 'a hypothesis',
              'computed_from': 'sim',
              'scores': {ax: {'mu': 0.8, 'basis': 'stated'} for ax in records.AXES}},
             'just_the_name', 42, None]
    report, _ = selection.analyse('a hypothesis', cands, {}, [])
    excluded = {e['id']: e['problems'] for e in report['excluded']}
    assert 'candidate[1]' in excluded
    assert any('str' in p for p in excluded['candidate[1]'])
    assert any('int' in p for p in excluded['candidate[2]'])
    assert any('NoneType' in p for p in excluded['candidate[3]'])


def test_a_malformed_candidate_does_not_stop_the_well_formed_ones_being_ranked():
    """The failure mode worth naming: one bad record in a list of ten costing the whole round."""
    good = {'id': 'real', 'citation': 'doi:10.0000/x', 'against': 'experiment',
            'property': 'the thing measured', 'hypothesis_span': 'a hypothesis',
            'computed_from': 'sim',
            'scores': {ax: {'mu': 0.8, 'basis': 'stated'} for ax in records.AXES}}
    report, _ = selection.analyse('a hypothesis', ['garbage', good], {}, [])
    assert [c['id'] for c in report['selected']] == ['real']
