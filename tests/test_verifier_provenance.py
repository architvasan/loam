"""The verifier-provenance gate: a trust band is derived from evidence, never asserted.

The property under test throughout is that an agent filling these records cannot promote a
verifier by saying so. It can only record what was compared, and the band follows. Every test
below is a way of trying to get a metric a higher role than its evidence supports.
"""

import importlib.util
import json
from pathlib import Path

import pytest

# A PART of the choose-metrics skill, not a skill of its own: the campaign catalog
# carries one entry for the family, and an agent reaches this through
# read_skill('choose-metrics', 'parts/verifier-provenance/GUIDE.md').
SKILL = (Path(__file__).resolve().parent.parent / 'skills' / 'choose-metrics'
         / 'parts' / 'verifier-provenance')
_spec = importlib.util.spec_from_file_location('provenance', SKILL / 'scripts' / 'core' / 'provenance.py')
provenance = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(provenance)

CHECK = {
    'against': 'experiment',
    'property': 'whether the design works',
    'property_matches_objective': True,
    'regime': 'cases like ours',
    'regime_includes_use_case': True,
    # Listed coverage, so the band is derived rather than taken on the agent's word. A check
    # without this can no longer reach `corroborated`; see the capping tests at the end.
    'regime_cases': ['ours', 'another', 'a third'],
    'n': 100,
    'statistic': 'spearman',
    'value': 0.8,
    'near_chance': False,
    'citation': 'doi:10.0000/example',
    'peer_reviewed': True,
}


def band(*checks, min_n=30, **verifier):
    verifier.setdefault('use_case', 'ours')
    return provenance.assess('v', {'measures': 'x', 'checks': list(checks), **verifier}, min_n)


def test_a_check_against_experiment_on_our_own_question_corroborates():
    assert band(CHECK)['band'] == 'corroborated'


def test_the_band_maps_to_a_permitted_role_and_corroborated_is_the_only_reward():
    assert provenance.ROLE['corroborated'] == 'reward_or_veto'
    assert [b for b, role in provenance.ROLE.items() if role == 'reward_or_veto'] == ['corroborated']


@pytest.mark.parametrize('against', ['same_family_model', 'none'])
def test_agreement_with_another_model_of_the_same_kind_is_not_evidence(against):
    """Two models trained on one distribution share their blind spots, so their agreement
    measures common ancestry rather than correctness."""
    out = band({**CHECK, 'against': against, 'value': 0.95})

    assert out['band'] == 'unchecked'
    assert 'same failure modes' in out['basis'][0]


def test_a_check_of_a_different_property_cannot_corroborate_however_strong():
    """The expensive confusion: validated against structural agreement with a known answer, then
    used as a proxy for whether the thing works."""
    out = band({**CHECK, 'property_matches_objective': False,
                'property': 'structural agreement with a solved complex', 'value': 0.95})

    assert out['band'] == 'corroborated_elsewhere'
    assert out['permitted_role'] if 'permitted_role' in out else True
    assert 'not the objective property' in out['basis'][0]


def test_a_check_outside_our_regime_cannot_corroborate():
    # Out-of-regime is now expressed by the case list, which is the evidence, rather than
    # by the boolean, which is only the claim.
    out = band({**CHECK, 'regime_includes_use_case': False, 'regime': 'natural complexes',
                'regime_cases': ['natural_complex_1', 'natural_complex_2']})

    assert out['band'] == 'corroborated_elsewhere'
    assert 'excludes our use case' in out['basis'][0]


def test_a_metric_nobody_checked_is_unchecked_no_matter_how_widely_used():
    out = band()

    assert out['band'] == 'unchecked'
    assert out['basis'] == ['no external check recorded']


@pytest.mark.parametrize('statistic, value', [('auc', 0.51), ('spearman', 0.2), ('pearson', -0.1),
                                              ('r2', 0.05)])
def test_a_coin_flip_cannot_be_recorded_as_a_validation(statistic, value):
    """The script judges magnitude itself for the statistics it knows, so `near_chance: False`
    on a chance-level result does not get the metric promoted."""
    out = band({**CHECK, 'statistic': statistic, 'value': value, 'near_chance': False})

    assert out['band'] == 'refuted_here'


def test_for_an_unknown_statistic_the_agent_must_say_whether_it_is_near_chance():
    strong = band({**CHECK, 'statistic': 'enrichment', 'value': 4.0, 'near_chance': False})
    weak = band({**CHECK, 'statistic': 'enrichment', 'value': 1.0, 'near_chance': True})

    assert strong['band'] == 'corroborated'
    assert weak['band'] == 'refuted_here'


def test_an_adverse_result_must_be_peer_reviewed_to_refute_on_its_own():
    """An unreviewed near-chance result on our exact use case is a warning, not a verdict."""
    out = band({**CHECK, 'value': 0.1, 'near_chance': True, 'peer_reviewed': False})

    assert out['band'] == 'contested'
    assert 'not peer reviewed' in out['basis'][0]


def test_support_and_an_adverse_result_on_the_same_question_is_contested_not_corroborated():
    out = band(CHECK, {**CHECK, 'value': 0.05, 'near_chance': True,
                       'citation': 'doi:10.0000/disagrees'})

    assert out['band'] == 'contested'
    assert any('CONTRADICTED BY' in b for b in out['basis'])


def test_a_sample_size_below_the_floor_does_not_corroborate():
    out = band({**CHECK, 'n': 5}, min_n=30)

    assert out['band'] == 'corroborated_elsewhere'
    assert 'below the floor of 30' in out['basis'][0]


def test_an_unreported_sample_size_cannot_clear_the_floor_or_look_as_if_it_did():
    """A paper reporting a correlation without its n is common and must not read as `n=0`."""
    out = band({**CHECK, 'n': None})

    assert out['band'] == 'corroborated_elsewhere'
    assert 'n not reported' in out['basis'][0]


def test_a_check_missing_a_required_field_is_rejected_rather_than_scored():
    out = band({k: v for k, v in CHECK.items() if k != 'regime_includes_use_case'})

    assert out['band'] == 'invalid'
    assert "missing ['regime_includes_use_case']" in out['problems'][0]


# --- the real records this skill shipped with ---------------------------------------------

def _run(filename, argv_extra=()):
    path = SKILL / 'examples' / filename
    doc = json.loads(path.read_text())
    return {name: dict(provenance.assess(name, v, 30),
                       **{'role': provenance.ROLE[provenance.assess(name, v, 30)['band']]})
            for name, v in doc['verifiers'].items()}


def test_no_interface_metric_the_campaign_used_is_warranted_as_a_reward():
    """The finding the skill was built to produce. Six metrics, real citations, and the reward
    the campaign was about to build is warranted by none of them."""
    report = _run('binder-interface-metrics.json')

    assert [n for n, v in report.items() if v['role'] == 'reward_or_veto'] == []
    assert report['iptm']['band'] == 'contested'
    assert report['pdockq']['band'] == 'corroborated_elsewhere'
    assert report['mmgbsa_dg']['band'] == 'unchecked', 'the proposed held-out anchor'


def test_the_gate_passes_something_so_it_is_not_merely_a_refusal():
    report = _run('warranted-control.json')

    assert report['experimental_ddg_replicate']['band'] == 'corroborated'
    assert report['experimental_ddg_replicate']['role'] == 'reward_or_veto'


def test_every_shipped_check_records_a_citation():
    for filename in ('binder-interface-metrics.json', 'warranted-control.json'):
        doc = json.loads((SKILL / 'examples' / filename).read_text())
        for name, verifier in doc['verifiers'].items():
            for i, check in enumerate(verifier.get('checks', [])):
                assert check['citation'].strip(), f'{filename}:{name} check[{i}] has no citation'


# --- warrant is a property of the metric AND the case, not of the metric ----------------------

def test_coverage_asserted_without_a_case_list_cannot_reach_a_reward():
    """The field an agent being graded could previously just assert.

    Dropping `regime_cases` leaves 'our regime' as the claim of the party being graded. The
    check is still good evidence -- it simply may not promote the metric to the one band that
    permits a reward.
    """
    out = band({k: v for k, v in CHECK.items() if k != 'regime_cases'})

    assert out['band'] == 'corroborated_elsewhere'
    assert provenance.ROLE[out['band']] != 'reward_or_veto'
    assert 'asserted, not listed' in out['capped']


def test_coverage_is_derived_from_the_case_list_not_taken_on_trust():
    """A check whose case list excludes our case is off-point however it labels itself."""
    out = band({**CHECK, 'regime_cases': ['something', 'else']}, use_case='ours')

    assert out['band'] == 'corroborated_elsewhere'
    assert any('excludes our use case' in b for b in out['basis'])


def test_a_listed_case_set_supersedes_the_asserted_boolean():
    """The list is the evidence; the boolean is only the claim.

    One published check gets reused across many use cases, so a single boolean cannot be right
    for all of them. A mismatch is correct reuse, not a contradiction to punish.
    """
    out = band({**CHECK, 'regime_includes_use_case': False}, use_case='ours')

    assert out['band'] == 'corroborated'
    assert out['derived_coverage'] == ["check[0] covers 'ours': True"]


def test_the_same_metric_can_hold_different_bands_for_different_cases():
    """The user objection that forced this change: a reward that works for one target and fails
    for the next. One verifier record, two use cases, two bands -- which is only expressible
    because coverage is now indexed by case."""
    check = {**CHECK, 'regime_cases': ['EGFR_denovo']}

    assert band(check, use_case='EGFR_denovo')['band'] == 'corroborated'
    assert band(check, use_case='KRAS_switchI')['band'] == 'corroborated_elsewhere'


def test_the_control_still_passes_with_listed_coverage():
    """A gate that can no longer pass anything would be a regression, not a tightening."""
    control = json.loads((SKILL / 'examples' / 'warranted-control.json').read_text())
    v = control['verifiers']['experimental_ddg_replicate']
    out = provenance.assess('experimental_ddg_replicate', v, 30)

    assert out['band'] == 'corroborated'
    assert 'capped' not in out
