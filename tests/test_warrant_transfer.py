"""The warrant-transfer gate: similarity licenses nothing until it is shown to predict.

The property under test throughout is that an agent cannot get a verifier trusted on a new case
by pointing at a resemblance. It can only record outcomes, and the governing axis -- if there is
one -- follows from them. Every test below is an attempt to obtain a licence that the recorded
outcomes do not support.
"""

import importlib.util
import json
from pathlib import Path

import pytest

# A PART of the choose-metrics skill, not a skill of its own: the campaign catalog
# carries one entry for the family, and an agent reaches this through
# read_skill('choose-metrics', 'parts/warrant-transfer/GUIDE.md').
SKILL = (Path(__file__).resolve().parent.parent / 'skills' / 'choose-metrics'
         / 'parts' / 'warrant-transfer')


def _load(name, relpath):
    spec = importlib.util.spec_from_file_location(name, SKILL / relpath)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


transfer = _load('transfer', 'scripts/core/transfer.py')
binder_target = _load('binder_target', 'scripts/adapters/binder_target.py')

RAS = SKILL / 'examples' / 'ras-selectivity-cases.json'
CONTROL = SKILL / 'examples' / 'governing-axis-control.json'


def _axis(res, name):
    return next(a for a in res['axes'] if a['axis'] == name)


# --- the core's central judgement ------------------------------------------------------------

def test_positive_control_finds_the_constructed_axis():
    """A gate that cannot pass anything is useless. The synthetic control must pass."""
    spec = json.loads(CONTROL.read_text())
    res = transfer.analyse(spec, verifier='demo_auc', query='q')
    assert res['governing_axes'] == ['real']
    assert res['transfer']['band'] == 'licensed'
    assert res['transfer']['neighbours'] == ['a1', 'a2', 'a3']


def test_decoy_axis_with_distances_unrelated_to_performance_does_not_govern():
    spec = json.loads(CONTROL.read_text())
    res = transfer.analyse(spec, verifier='demo_auc')
    assert _axis(res, 'decoy')['verdict'] == 'does_not_govern'


def test_axis_that_calls_everything_near_cannot_separate():
    """The commonest fake: one threshold so loose that every case is a neighbour."""
    spec = json.loads(CONTROL.read_text())
    res = transfer.analyse(spec, verifier='demo_auc')
    assert _axis(res, 'flat')['verdict'] == 'does_not_govern'
    assert _axis(res, 'flat')['n_far'] == 0


def test_an_axis_on_which_everything_agrees_is_uninformative_not_governing():
    """If near and far agree alike, the axis has explained nothing and licenses nothing."""
    spec = {
        'axes': {'ax': {'near': 0.3, 'distances': {
            'a|b': 0.1, 'a|c': 0.1, 'b|c': 0.1,
            'a|d': 0.9, 'b|d': 0.9, 'c|d': 0.9,
            'a|e': 0.9, 'b|e': 0.9, 'c|e': 0.9, 'd|e': 0.1,
        }}},
        'cases': [{'id': i, 'outcome': 'same'} for i in 'abcde'],
    }
    res = transfer.analyse(spec, min_pairs=3)
    assert _axis(res, 'ax')['verdict'] == 'uninformative'
    assert res['governing_axes'] == []


def test_disagreeing_near_group_is_conclusive_without_any_far_group():
    """Every case at distance zero, outcomes split: the axis is misleading, not under-sampled.

    This ordering is the whole point. Judging sample size first would report
    `insufficient_pairs` for exactly the registries that most need the verdict -- the ones
    where a single target supplies every case.
    """
    spec = {
        'axes': {'ax': {'near': 0.3, 'distances': {
            'a|b': 0.0, 'a|c': 0.0, 'a|d': 0.0,
            'b|c': 0.0, 'b|d': 0.0, 'c|d': 0.0,
        }}},
        'cases': [{'id': 'a', 'outcome': 'x'}, {'id': 'b', 'outcome': 'y'},
                  {'id': 'c', 'outcome': 'x'}, {'id': 'd', 'outcome': 'y'}],
    }
    res = transfer.analyse(spec, min_pairs=3)
    ax = _axis(res, 'ax')
    assert ax['verdict'] == 'does_not_govern'
    assert ax['n_far'] == 0
    assert res['misleading_axes'] == ['ax']


def test_unmeasured_pair_is_unknown_and_never_counted_as_agreement():
    """Omitting a distance must not quietly enlarge the near group."""
    spec = {
        'axes': {'ax': {'near': 0.3, 'distances': {'a|b': 0.1}}},
        'cases': [{'id': 'a', 'outcome': 'x'}, {'id': 'b', 'outcome': 'x'},
                  {'id': 'c', 'outcome': 'y'}],
    }
    res = transfer.analyse(spec, min_pairs=1)
    ax = _axis(res, 'ax')
    assert ax['n_near'] == 1 and ax['n_far'] == 0
    assert ax['pairs_without_distance'] == 2


def test_case_with_no_recorded_outcome_is_excluded_not_treated_as_agreeing():
    spec = {
        'axes': {'ax': {'near': 0.3, 'distances': {'a|b': 0.1, 'a|c': 0.1, 'b|c': 0.1}}},
        'cases': [{'id': 'a', 'outcome': 'x'}, {'id': 'b', 'outcome': 'x'}, {'id': 'c'}],
    }
    res = transfer.analyse(spec, min_pairs=1)
    assert _axis(res, 'ax')['pairs_without_measurement'] == 2


def test_pair_key_is_read_in_either_order():
    spec = {
        'axes': {'ax': {'near': 0.3, 'distances': {'b|a': 0.1}}},
        'cases': [{'id': 'a', 'outcome': 'x'}, {'id': 'b', 'outcome': 'x'}],
    }
    assert _axis(transfer.analyse(spec, min_pairs=1), 'ax')['n_near'] == 1


# --- what the query is allowed to claim ------------------------------------------------------

def test_no_governing_axis_means_no_transfer_whatever_the_similarity():
    spec = json.loads(CONTROL.read_text())
    del spec['axes']['real']
    res = transfer.analyse(spec, verifier='demo_auc', query='q')
    assert res['transfer']['band'] == 'no_governing_axis'
    assert res['transfer']['permitted_role'] == 'report_only'


def test_two_concordant_references_are_an_extrapolation_not_a_licence():
    spec = json.loads(CONTROL.read_text())
    spec['cases'] = [c for c in spec['cases'] if c['id'] != 'a3']
    res = transfer.analyse(spec, verifier='demo_auc', query='q', min_pairs=2)
    assert res['transfer']['band'] == 'extrapolated'
    assert res['transfer']['permitted_role'] == 'rank_within_tier'


def test_query_with_no_neighbour_on_a_governing_axis_gets_no_reference():
    spec = json.loads(CONTROL.read_text())
    for pair in ('q|a1', 'q|a2', 'q|a3'):
        spec['axes']['real']['distances'][pair] = 0.95
    res = transfer.analyse(spec, verifier='demo_auc', query='q')
    assert res['transfer']['band'] == 'no_reference'
    assert res['transfer']['neighbours'] == []


def test_neighbourhood_that_disagrees_with_itself_is_contested():
    spec = json.loads(CONTROL.read_text())
    # Drag one far case into the query's neighbourhood without changing its performance.
    for pair in ('q|b1', 'a1|b1', 'a2|b1', 'a3|b1'):
        spec['axes']['real']['distances'][pair] = 0.05
    res = transfer.analyse(spec, verifier='demo_auc', query='q')
    assert res['transfer']['band'] == 'contested_neighbourhood'
    assert res['transfer']['permitted_role'] == 'tiebreak_only'


def test_several_governing_axes_require_nearness_on_every_one():
    """A case near on one axis and far on another is not a neighbour. The strictest reading."""
    spec = json.loads(CONTROL.read_text())
    spec['axes']['second'] = {'near': 0.25, 'distances': dict(spec['axes']['real']['distances'])}
    spec['axes']['second']['distances']['q|a1'] = 0.9
    spec['axes']['second']['distances']['q|a2'] = 0.9
    res = transfer.analyse(spec, verifier='demo_auc', query='q')
    assert set(res['governing_axes']) == {'real', 'second'}
    assert res['transfer']['neighbours'] == ['a3']
    assert res['transfer']['band'] == 'extrapolated'


def test_unknown_query_is_refused():
    spec = json.loads(CONTROL.read_text())
    res = transfer.analyse(spec, verifier='demo_auc', query='nope')
    assert res['transfer']['band'] == 'no_reference'


def test_missing_near_threshold_is_not_treated_as_zero():
    spec = {'axes': {'ax': {'distances': {'a|b': 0.1}}},
            'cases': [{'id': 'a', 'outcome': 'x'}, {'id': 'b', 'outcome': 'x'}]}
    assert _axis(transfer.analyse(spec), 'ax')['verdict'] == 'insufficient_pairs'


# --- the binder adapter ----------------------------------------------------------------------

def test_published_ras_binders_show_target_identity_does_not_govern():
    """The finding the skill exists for.

    K27 and K13/K19 bind the SAME protein and disagree about selectivity, so every
    target-level axis -- sequence, family -- has a near group that contradicts itself.
    """
    res, _ = binder_target.run(RAS, query='campaign_switchI_denovo', min_pairs=2)
    assert 'target_sequence' in res['misleading_axes']
    assert 'target_family' in res['misleading_axes']
    assert res['governing_axes'] == ['epitope_overlap']
    pairs = _axis(res, 'target_sequence')['disagreeing_near_pairs']
    assert 'K27_switch|K13_allosteric' in pairs


def test_epitope_composition_alone_does_not_govern_on_the_ras_registry():
    """Negative result, kept because it is a result: switch I/II and the allosteric lobe have
    similar physicochemical character and opposite outcomes, so composition is not enough."""
    res, _ = binder_target.run(RAS, min_pairs=2)
    assert _axis(res, 'epitope_character')['verdict'] == 'does_not_govern'


def test_prospective_switch_epitope_inherits_the_pan_ras_outcome():
    res, rc = binder_target.run(RAS, query='campaign_switchI_denovo', min_pairs=2)
    t = res['transfer']
    assert t['reference_binders'] == ['K27_switch', 'KappDARPin_switch']
    assert t['band'] == 'extrapolated'
    assert rc == 3


def test_epitope_overlap_is_undefined_across_targets_not_assumed_far():
    """Residue numbering does not carry between proteins. Guessing here is the easiest way to
    manufacture a governing axis, so the adapter must decline instead."""
    reg = json.loads(RAS.read_text())
    reg['targets']['HRAS'] = {'sequence': reg['targets']['KRAS4B']['sequence'][:189],
                              'family': 'RAS GTPase'}
    reg['cases'].append({'id': 'other_target', 'target': 'HRAS', 'epitope': ['25-40'],
                         'modality': 'DARPin', 'outcome': 'pan_ras'})
    axes, notes, _ = binder_target.build_axes(reg)
    assert 'K27_switch|other_target' not in axes['epitope_overlap']['distances']
    assert any('other_target' in n for n in notes)


def test_sequence_distance_charges_length_difference_as_mismatch():
    """An unaligned pair must not score as identical just because the prefix matches."""
    assert binder_target.sequence_distance('ABCDE', 'ABCDE') == 0.0
    assert binder_target.sequence_distance('ABCDE', 'ABCDEFGHIJ') == 0.5


def test_epitope_descriptor_ignores_residues_outside_the_sequence():
    seq = 'ACDEFGHIKL'
    d = binder_target.epitope_descriptor(seq, {1, 2, 999})
    assert d['n_residues'] == 2


def test_epitope_descriptor_is_none_when_nothing_resolves():
    assert binder_target.epitope_descriptor('ACDE', {99, 100}) is None


@pytest.mark.parametrize('spec,expected', [
    (['25-27'], {25, 26, 27}),
    ([95], {95}),
    (['95'], {95}),
    (['1-2', 5], {1, 2, 5}),
])
def test_epitope_ranges_and_bare_numbers_both_parse(spec, expected):
    assert binder_target.parse_epitope(spec) == expected


def test_adapter_renames_core_terms_into_field_language():
    res, _ = binder_target.run(RAS, query='campaign_switchI_denovo', min_pairs=2)
    assert 'n_binder_cases' in res and 'n_cases' not in res
    assert 'case' in res['transfer'] and 'query' not in res['transfer']
    assert 'reference_epitopes' in res['transfer']


def test_cli_exit_codes(tmp_path, capsys):
    assert transfer.main(['--cases', str(CONTROL), '--verifier', 'demo_auc',
                          '--query', 'q']) == 0
    assert transfer.main(['--cases', str(CONTROL), '--verifier', 'nonexistent_metric']) == 3
    bad = tmp_path / 'bad.json'
    bad.write_text('{not json')
    assert transfer.main(['--cases', str(bad)]) == 2
