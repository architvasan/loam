"""The contract: what the metric-chooser hands the agent that gets optimized against it.

The point under test is not that a dict round-trips. It is that a contract cannot quietly become
a DIFFERENT reward than the one the chooser selected -- so most of these tests are about what
`verify` refuses, and the artifact-derived ones run against a real `rank_metrics` report rather
than a hand-written stub, because a stub would agree with whatever the core happens to expect."""
from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import pytest

SKILL = Path(__file__).resolve().parent.parent / 'skills' / 'choose-metrics'
CORE = SKILL / 'scripts' / 'core'


def _load(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


sys.path.insert(0, str(CORE))
contract = _load(CORE / 'contract.py', 'contract_core')
selection = _load(CORE / 'selection.py', 'selection_core')

REGION = {'long_context': [4000, 8000], 'short_context': [0, 2000]}
CLAIM = 'long_context<short_context'
PRIOR = {'long_window': [0.0, 1.0], 'short_window': [0.0, 1.0]}


@pytest.fixture
def artifact(tmp_path):
    """A real selection artifact, produced the way the server produces one."""
    cands = json.loads((SKILL / 'examples' / 'candidates.json').read_text())['candidates']
    hypothesis = (SKILL / 'examples' / 'hypothesis.txt').read_text().strip()
    report, _ = selection.analyse(hypothesis, cands, {}, [])
    path = tmp_path / 'choose-metrics-000.json'
    path.write_text(json.dumps({'hypothesis': hypothesis, **report}, indent=2) + '\n')
    return path


@pytest.fixture
def good(artifact):
    return contract.build(artifact, 'separability', claim=CLAIM, region=REGION)


# ------------------------------------------------------------------ deriving from a selection

def test_a_contract_carries_exactly_the_metrics_that_were_selected(artifact, good):
    report = json.loads(artifact.read_text())
    assert [m['id'] for m in good['metrics']] == [c['id'] for c in report['selected']]
    assert good['hypothesis'] == report['hypothesis']


def test_an_incomplete_selection_cannot_become_a_contract(artifact):
    """A set reported as missing a metric its own records called necessary is not a reward."""
    report = json.loads(artifact.read_text())
    report['complete'] = False
    report['necessary'] = {'required': ['a'], 'present': [], 'missing': ['a']}
    artifact.write_text(json.dumps(report))
    with pytest.raises(ValueError, match='incomplete selection'):
        contract.build(artifact, 'separability', claim=CLAIM, region=REGION)
    # and the reason names what is missing, so the chooser knows what to go and find
    try:
        contract.build(artifact, 'separability', claim=CLAIM, region=REGION)
    except ValueError as exc:
        assert 'a' in str(exc)


def test_a_selection_that_chose_nothing_cannot_become_a_contract(artifact):
    report = json.loads(artifact.read_text())
    report['selected'] = []
    artifact.write_text(json.dumps(report))
    with pytest.raises(ValueError, match='no selected metrics'):
        contract.build(artifact, 'separability', claim=CLAIM, region=REGION)


def test_a_shipped_selection_artifact_produces_a_coherent_contract(artifact, good):
    assert contract.verify(good, artifact) == []


# ------------------------------------------------------------------------- the objective name

def test_the_core_knows_objective_names_and_not_objective_formulas():
    """If this file ever learns how an objective is computed, the choice of objective has become
    a property of the core instead of the campaign."""
    source = (CORE / 'contract.py').read_text()
    for formula in ('log2', 'math.log', 'entropy(', 'def eig', 'def separability'):
        assert formula not in source


def test_raw_eig_is_not_a_registered_objective():
    """Measured: information gain rises with sample count, so an exhaustive scan attains the
    ceiling. Registering it would pay the reward's own worst plan the most."""
    assert 'eig' not in contract.OBJECTIVES
    assert 'eig_per_cost' in contract.OBJECTIVES


def test_an_unregistered_objective_is_refused_and_the_known_ones_are_named(good):
    good['objective'] = 'whatever_i_feel_like'
    problems = contract.verify(good)
    assert any('not registered' in p and 'separability' in p for p in problems)


def test_a_field_can_register_its_own_objective_without_editing_the_core():
    contract.register('pose_stability_per_gpu_hour', requires=('claim', 'budget'),
                      note='synthetic, for the test suite')
    try:
        assert contract.OBJECTIVES['pose_stability_per_gpu_hour']['requires'] == ('claim',
                                                                                 'budget')
    finally:
        del contract.OBJECTIVES['pose_stability_per_gpu_hour']


def test_rebinding_an_objective_name_to_different_requirements_is_refused():
    """Silently rebinding `eig_per_cost` would change what every contract already written with
    that name meant."""
    with pytest.raises(ValueError, match='already registered'):
        contract.register('eig_per_cost', requires=('claim',))


# ------------------------------------------------------------- the prior, and why it must ride

@pytest.mark.parametrize('objective,field', [
    ('eig_per_cost', 'prior'),
    ('eig_per_cost', 'budget'),
    ('separability', 'region'),
    ('separability', 'claim'),
])
def test_an_objective_without_what_it_needs_is_refused(artifact, objective, field):
    kw = {'claim': CLAIM, 'region': REGION, 'budget': 40, 'prior': PRIOR,
          'prior_note': 'synthetic'}
    kw[field] = None
    built = contract.build(artifact, objective, **kw)
    assert any(f'needs {field!r}' in p for p in contract.verify(built))


def test_a_prior_without_a_note_is_refused(artifact):
    """Ranking plans by information gain REVERSES under the prior: given onset near 40 and 89 a
    targeted window wins by 19x, under ignorance a coarse scan wins. Both are correct, so a
    prior whose provenance is unrecorded makes the score unreadable rather than merely terse."""
    built = contract.build(artifact, 'eig_per_cost', claim=CLAIM, region=REGION, budget=40,
                           prior=PRIOR, prior_note='')
    assert any('prior_note' in p for p in contract.verify(built))


def test_a_prior_may_be_any_json_shape_the_objective_understands(artifact):
    """Opaque on purpose: a numeric field hands a distribution, a sequence field may hand a set
    of admissible answers. A core that validated its shape would pick a field."""
    for prior in ({'onset': [38, 42]}, ['ACDEF', 'ACDEG'], 'uniform over the admissible set', 7):
        built = contract.build(artifact, 'eig_per_cost', claim=CLAIM, region=REGION, budget=40,
                               prior=prior, prior_note='synthetic')
        assert contract.verify(built) == []


@pytest.mark.parametrize('budget', [0, -1, 'forty', True, float('nan'), float('inf')])
def test_a_budget_that_cannot_divide_is_refused(artifact, budget):
    """nan is the one worth naming: every comparison with it is False, so it slips past a bare
    `<= 0` and then divides a real score into nan without a word. inf is its mirror -- every
    plan scores zero and all of them tie, which a group-relative loop cannot learn from."""
    built = contract.build(artifact, 'separability', claim=CLAIM, region=REGION)
    built['budget'] = budget
    built['hash'] = contract.digest({k: built.get(k) for k in contract._SIGNED})
    assert any('budget must be a positive, finite number' in p
               for p in contract.verify(built)), f'{budget!r} was accepted as a denominator'


# ------------------------------------------------------- what the hash does, and what it cannot

def test_editing_a_signed_field_without_resigning_is_caught(good):
    good['objective'] = 'eig_per_cost'
    assert any('hash does not match' in p for p in contract.verify(good))


def test_the_digest_ignores_key_order_and_whitespace():
    """Two readers of the same contract must agree about its identity."""
    a = {'b': 1, 'a': [1, 2], 'c': {'x': 'y'}}
    b = json.loads(json.dumps({'c': {'x': 'y'}, 'a': [1, 2], 'b': 1}, indent=4))
    assert contract.digest(a) == contract.digest(b)


def test_reformatting_the_selection_artifact_does_not_read_as_tampering(artifact, good):
    report = json.loads(artifact.read_text())
    artifact.write_text(json.dumps(report, indent=7, sort_keys=True))
    assert contract.verify(good, artifact) == []


def test_changing_a_value_in_the_selection_artifact_does_read_as_tampering(artifact, good):
    report = json.loads(artifact.read_text())
    report['set']['cost'] = 999.0
    artifact.write_text(json.dumps(report, indent=2))
    assert any('does not descend from that selection artifact' in p
               for p in contract.verify(good, artifact))


def test_a_contract_whose_metrics_are_not_the_selected_set_is_caught(artifact, good):
    """The failure this is for: the metric set quietly becomes an easier one between being
    chosen and being optimized against."""
    good['metrics'] = good['metrics'][:1]
    good['hash'] = contract.digest({k: good.get(k) for k in contract._SIGNED})
    problems = contract.verify(good, artifact)
    assert any('not the set that was selected' in p for p in problems)


def test_a_resigned_edit_passes_the_hash_and_this_is_stated_in_the_file():
    """The hash is an identity, not a seal. Anything that can write the file can recompute it,
    so the enforcement has to be the process boundary -- and the module must SAY so rather than
    imply a guarantee it cannot keep."""
    doc = contract.__doc__
    assert 'IDENTITY, not a seal' in doc
    assert 'process boundary' in doc


def test_a_resigned_edit_is_invisible_to_verify_alone_but_not_against_the_artifact(artifact,
                                                                                   good):
    good['metrics'] = [{'id': 'something_easier', 'computed_from': 'cheap', 'admitted_as': None}]
    good['hash'] = contract.digest({k: good.get(k) for k in contract._SIGNED})
    assert contract.verify(good) == []                     # the seal it never claimed to be
    assert contract.verify(good, artifact) != []           # the check that does bite


# --------------------------------------------------------------------- reporting a replacement

def test_differences_names_the_field_that_changed_rather_than_the_hash(artifact, good):
    other = contract.build(artifact, 'eig_per_cost', claim=CLAIM, region=REGION, budget=40,
                           prior=PRIOR, prior_note='informed: onset measured near 40 and 89')
    diff = contract.differences(good, other)
    assert diff['objective'] == {'was': 'separability', 'now': 'eig_per_cost'}
    assert 'prior' in diff and 'budget' in diff
    assert 'metrics' not in diff                           # same selection, different reward


# ------------------------------------------------------------------------- malformed contracts

@pytest.mark.parametrize('bad', ['a string', 42, None, ['a', 'list']])
def test_something_that_is_not_an_object_is_refused_by_name(bad):
    problems = contract.verify(bad)
    assert len(problems) == 1 and 'must be an object' in problems[0]


def test_a_contract_from_a_future_version_is_refused_rather_than_guessed_at(good):
    good['contract_version'] = contract.CONTRACT_VERSION + 1
    assert any('this reader understands' in p for p in contract.verify(good))


def test_a_duplicated_metric_id_is_caught(good):
    good['metrics'] = good['metrics'] + [good['metrics'][0]]
    good['hash'] = contract.digest({k: good.get(k) for k in contract._SIGNED})
    assert any('appears twice' in p for p in contract.verify(good))


def test_a_metric_that_is_not_an_object_is_caught(good):
    good['metrics'] = ['just_the_name']
    good['hash'] = contract.digest({k: good.get(k) for k in contract._SIGNED})
    assert any('must be an object with an id' in p for p in contract.verify(good))


def test_an_unreadable_artifact_is_reported_not_raised(good, tmp_path):
    problems = contract.verify(good, tmp_path / 'does-not-exist.json')
    assert any('cannot read the selection artifact' in p for p in problems)


# ------------------------------------------------------------------------------- the CLI

def test_the_cli_refuses_to_write_a_contract_that_does_not_verify(artifact, tmp_path, capsys):
    """An incoherent contract on disk is one a validator can pick up and optimize against."""
    out = tmp_path / 'contract.json'
    rc = contract.main(['build', '--artifact', str(artifact), '--objective', 'eig_per_cost',
                        '--claim', CLAIM, '--budget', '40', '--out', str(out)])
    assert rc == 3
    assert not out.exists()
    assert 'needs' in capsys.readouterr().out


def test_the_cli_writes_and_then_verifies_a_good_contract(artifact, tmp_path):
    out = tmp_path / 'contract.json'
    assert contract.main(['build', '--artifact', str(artifact), '--objective', 'separability',
                          '--claim', CLAIM, '--region', json.dumps(REGION),
                          '--out', str(out)]) == 0
    assert contract.main(['verify', '--contract', str(out), '--artifact', str(artifact)]) == 0


def test_the_cli_reads_a_prior_from_a_file_as_well_as_inline(artifact, tmp_path):
    prior_file = tmp_path / 'prior.json'
    prior_file.write_text(json.dumps(PRIOR))
    out = tmp_path / 'c.json'
    assert contract.main(['build', '--artifact', str(artifact), '--objective', 'eig_per_cost',
                          '--claim', CLAIM, '--region', json.dumps(REGION), '--budget', '40',
                          '--prior', str(prior_file), '--prior-note', 'informed',
                          '--out', str(out)]) == 0
    assert contract.read(out)['prior'] == PRIOR


def test_the_cli_reports_a_missing_artifact_as_a_message_not_a_traceback(tmp_path, capsys):
    rc = contract.main(['build', '--artifact', str(tmp_path / 'nope.json'),
                        '--objective', 'separability', '--out', str(tmp_path / 'c.json')])
    assert rc == 3
    assert 'cannot build a contract' in capsys.readouterr().err


def test_the_rendered_report_states_what_the_objective_does_not_carry(good):
    rendered = contract.render(good, [])
    assert 'prior      absent' in rendered
    assert 'cannot price a plan' in rendered                # separability's own stated limit
