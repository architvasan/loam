"""The rollout harness: does a question produce a GROUP a relative loop can learn from?

Nothing here touches the network. The model is stubbed, because what needs testing is the scoring
and the contract between core and adapter, not the endpoint."""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest

SKILL = (Path(__file__).resolve().parent.parent / 'skills' / 'choose-metrics' / 'parts'
         / 'design-objective')
CORE = SKILL / 'scripts' / 'core'
ADAPTERS = SKILL / 'scripts' / 'adapters'


def _load(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


rollout = _load(CORE / 'rollout.py', 'rollout_core')


# ---------------------------------------------------------------- parsing a plan out of prose

@pytest.mark.parametrize('text, expected', [
    ('{"a": 1}', {'a': 1}),
    ('```json\n{"a": 1}\n```', {'a': 1}),
    ('Sure, here is the plan:\n{"a": 1}\nHope that helps.', {'a': 1}),
    ('{"a": {"b": 2}}', {'a': {'b': 2}}),
    ('', None),
    ('no json here at all', None),
    ('{"a": ', None),
])
def test_parse_plan_pulls_json_out_of_whatever_the_model_wrapped_it_in(text, expected):
    assert rollout.parse_plan(text) == expected


def test_an_empty_completion_parses_to_nothing_rather_than_raising():
    """A reasoning model can spend its whole budget on the chain and return empty content. That is
    a budget failure to be scored zero, not an exception that loses the rest of the group."""
    assert rollout.parse_plan('') is None


# ---------------------------------------------------------------- the core/adapter contract

class _Stub:
    CLAIM = 'lo_group<hi_group'
    REGION = {'lo_group': (0.0, 10.0), 'hi_group': (0.0, 10.0)}
    BUDGET = 10
    PROMPT = 'plan it'
    rows: list | None = None

    @staticmethod
    def n_samples(plan):
        return int(plan['n'])

    @classmethod
    def run_plan(cls, plan):
        return cls.rows


def test_a_module_missing_part_of_the_contract_is_refused_by_name(tmp_path):
    bad = tmp_path / 'bad_runner.py'
    bad.write_text('PROMPT = "x"\nCLAIM = "a<b"\n')
    with pytest.raises(SystemExit) as exc:
        rollout.load_runner(str(bad))
    for attr in ('REGION', 'BUDGET', 'run_plan', 'n_samples'):
        assert attr in str(exc.value)


def test_a_runner_that_does_not_exist_is_refused(tmp_path):
    with pytest.raises(SystemExit):
        rollout.load_runner(str(tmp_path / 'absent.py'))


def test_the_shipped_neuron_adapter_satisfies_the_contract():
    runner = rollout.load_runner(str(ADAPTERS / 'neuron_excitability.py'))
    assert runner.SIMULATOR.exists(), 'the adapter points at a simulator that is not there'
    assert set(runner.REGION) == {'class_i', 'class_ii'}


# ---------------------------------------------------------------- scoring one plan

def test_a_plan_whose_run_returns_nothing_scores_zero_without_crashing(monkeypatch):
    _Stub.rows = None
    monkeypatch.setattr(rollout, 'complete', lambda *a, **k: '{"n": 4}')
    recs = rollout.rollout(_Stub, 'http://unused', 'm', 1, 1.0, 64)
    assert recs[0]['verdict'] == 'unrunnable'
    assert recs[0]['reward'] == 0.0


def test_a_plan_the_adapter_rejects_is_the_models_error_not_a_crash(monkeypatch):
    """n_samples raises on a malformed sweep. That must cost the sample, not the run."""
    class _Raises(_Stub):
        @staticmethod
        def n_samples(plan):
            raise ValueError('not a sweep')

    monkeypatch.setattr(rollout, 'complete', lambda *a, **k: '{"n": 4}')
    recs = rollout.rollout(_Raises, 'http://unused', 'm', 1, 1.0, 64)
    assert recs[0]['verdict'] == 'unrunnable'
    assert 'not a sweep' in recs[0]['error']


def test_a_measurement_that_reached_the_contrast_scores_the_full_reward(monkeypatch):
    _Stub.rows = ([{'group': 'lo_group', 'coord': c, 'value': 1.0 + c} for c in (1.0, 2.0)]
                  + [{'group': 'hi_group', 'coord': c, 'value': 9.0 + c} for c in (1.0, 2.0)])
    monkeypatch.setattr(rollout, 'complete', lambda *a, **k: '{"n": 10}')
    recs = rollout.rollout(_Stub, 'http://unused', 'm', 1, 1.0, 64)
    assert recs[0]['verdict'] == 'answerable'
    assert recs[0]['reward'] == 1.0
    assert recs[0]['covered'] and recs[0]['separated'] and recs[0]['oriented']


def test_overspending_is_discounted_against_the_adapters_budget(monkeypatch):
    """Same measurement, same verdict, four times the samples: the reward has to notice."""
    _Stub.rows = ([{'group': 'lo_group', 'coord': c, 'value': 1.0 + c} for c in (1.0, 2.0)]
                  + [{'group': 'hi_group', 'coord': c, 'value': 9.0 + c} for c in (1.0, 2.0)])
    monkeypatch.setattr(rollout, 'complete', lambda *a, **k: '{"n": 40}')
    recs = rollout.rollout(_Stub, 'http://unused', 'm', 1, 1.0, 64)
    assert recs[0]['verdict'] == 'answerable'
    assert recs[0]['reward_verdict_only'] == 1.0
    assert recs[0]['reward'] == pytest.approx(0.25)


# ---------------------------------------------------------------- is the group trainable at all

def test_a_group_whose_members_all_score_the_same_is_reported_untrainable():
    """The measured baseline: 6 of 6 plans correct, zero spread. This is the check that was
    missing when a GRPO run looked reasonable."""
    recs = [{'i': i, 'plan': {}, 'verdict': 'answerable', 'reward': 1.0,
             'reward_verdict_only': 1.0} for i in range(6)]
    s = rollout.summarise(recs)
    assert s['spread'] == 0.0
    assert s['distinct_rewards'] == 1
    assert s['trainable'] is False


def test_a_group_with_differing_costs_is_reported_trainable():
    recs = [{'i': i, 'plan': {}, 'verdict': 'answerable', 'reward': r,
             'reward_verdict_only': 1.0} for i, r in enumerate([1.0, 0.952, 0.488, 0.1])]
    s = rollout.summarise(recs)
    assert s['trainable'] is True
    assert s['distinct_rewards'] == 4
    assert s['spread'] == pytest.approx(0.9)
    assert s['spread_verdict_only'] == 0.0, 'the verdict alone must show no spread at all'


def test_unparseable_completions_are_counted_separately_from_wrong_plans():
    recs = [{'i': 0, 'plan': None, 'verdict': 'unparseable', 'reward': 0.0},
            {'i': 1, 'plan': {}, 'verdict': 'answerable', 'reward': 1.0}]
    s = rollout.summarise(recs)
    assert s['parsed'] == 1 and s['answerable'] == 1 and s['k'] == 2


# ---------------------------------------------------------------- the ablation must stay ablated

def test_the_ablated_prompt_does_not_leak_the_onsets_it_withholds():
    """The whole point of the ablation is that the policy must locate the contrast itself. If the
    numbers reappear in the prompt the group goes back to zero variance and the run means nothing."""
    runner = rollout.load_runner(str(ADAPTERS / 'neuron_excitability.py'))
    ablated = runner.PROMPT_ABLATED
    assert '40' not in ablated and '89' not in ablated
    assert '1.06' not in ablated and '9.30' not in ablated
    assert 'NOT given' in ablated


def test_the_given_prompt_does_carry_the_onsets():
    """Its counterpart: the control has to actually be a control.

    The figures are pinned, not only the onsets. A prompt stating a rate the agent CANNOT
    observe with the tool it is handed is a false premise rather than a hint. This said
    1.06 Hz for class I until 2026-12-22 -- spikes divided by the window over a 2000 ms
    run, which at onset is two spikes in two seconds: a latency, not a rate. Every plan
    built on it was reasoning about a quantity that does not exist.
    """
    runner = rollout.load_runner(str(ADAPTERS / 'neuron_excitability.py'))
    assert 'I=41' in runner.PROMPT and 'I=89' in runner.PROMPT
    assert '5.11 Hz' in runner.PROMPT and '9.23 Hz' in runner.PROMPT
    assert '1.06' not in runner.PROMPT, 'the unobservable figure is back'


def test_the_neuron_adapter_counts_a_sweep_the_way_the_simulator_runs_it():
    runner = rollout.load_runner(str(ADAPTERS / 'neuron_excitability.py'))
    plan = {'class_i': {'lo': 38, 'hi': 46, 'step': 1},
            'class_ii': {'lo': 87, 'hi': 95, 'step': 1}}
    assert runner.n_samples(plan) == 18          # 9 currents per class, inclusive of both ends
    brute = {'class_i': {'lo': 0, 'hi': 200, 'step': 1},
             'class_ii': {'lo': 0, 'hi': 200, 'step': 1}}
    assert runner.n_samples(brute) == 402
    assert runner.n_samples(brute) > 20 * runner.n_samples(plan) / 2


@pytest.mark.parametrize('bad', [{'lo': 10, 'hi': 0, 'step': 1}, {'lo': 0, 'hi': 10, 'step': 0},
                                 {'lo': 0, 'hi': 10, 'step': -2}])
def test_the_neuron_adapter_refuses_a_sweep_that_is_not_one(bad):
    runner = rollout.load_runner(str(ADAPTERS / 'neuron_excitability.py'))
    with pytest.raises(ValueError):
        runner.n_samples({'class_i': bad, 'class_ii': bad})
