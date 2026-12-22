"""The design-objective skill's two gates: reachability and metric discrimination.

Both are plain stdlib scripts a campaign runs before spending compute, so they are tested as
scripts: imported from the skill directory and called directly. Nothing here touches the network
-- the protein adapter's canonical audit reads through an injected resolver, which is the whole
reason that resolver exists. The two input attacks it refuses were reproduced live against an
unguarded version of the gate, and are pinned here so they stay refused.
"""

import importlib.util
import json
import sys
from pathlib import Path

import pytest

# A PART of the choose-metrics skill, not a skill of its own: the campaign catalog
# carries one entry for the family, and an agent reaches this through
# read_skill('choose-metrics', 'parts/design-objective/GUIDE.md').
SKILL = (Path(__file__).resolve().parent.parent / 'skills' / 'choose-metrics'
         / 'parts' / 'design-objective')


def _load(relative: str):
    """Import one of the skill's scripts. `scripts/` goes on the path first, because the adapter
    imports the core the same way an agent running it from a campaign workspace would."""
    sys.path.insert(0, str(SKILL / 'scripts'))
    spec = importlib.util.spec_from_file_location(Path(relative).stem, SKILL / 'scripts' / relative)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


reachability = _load('core/reachability.py')
discrimination = _load('core/discrimination.py')
protein = _load('adapters/protein_sequence.py')

SEQS = json.loads((SKILL / 'examples' / 'protein-sequences.json').read_text())
KRAS, HRAS, NRAS = SEQS['P01116-2'], SEQS['P01112'], SEQS['P01111']
PARALOGS = {'P01112': HRAS, 'P01111': NRAS}
CANONICAL = {'__target__': 'P01116-2', 'P01112': 'P01112', 'P01111': 'P01111'}


def offline(name):
    """A resolver that is only ever a cache: any accession it does not hold is a test bug, not a
    network call, so it raises rather than reaching UniProt."""
    if name not in SEQS:
        raise KeyError(f'{name} is not in the offline fixture')
    return SEQS[name]


# --- the core knows no field ------------------------------------------------------------------

def test_an_identical_handle_is_unreachable_whatever_the_tokens_are():
    res = reachability.analyse('ABCDE', {'other': 'ABCDE'}, [1, 3, 5])

    assert res['reachable'] is False
    assert res['n_divergent'] == 0
    assert 'UNREACHABLE' in res['reason']


def test_a_difference_inside_an_equivalence_group_does_not_carry_the_claim():
    groups = [frozenset('DE')]
    res = reachability.analyse('ADC', {'other': 'AEC'}, [1, 2, 3], groups)

    assert res['n_divergent'] == 1 and res['n_substantive'] == 0
    assert res['reachable'] is False


def test_without_an_equivalence_file_every_difference_counts():
    res = reachability.analyse('ADC', {'other': 'AEG'}, [1, 2, 3])

    assert res['n_substantive'] == 2 and res['reachable'] is True


def test_tokens_may_be_words_not_only_letters():
    """A field whose positions hold words must not have to squeeze them into single characters."""
    subject = ['Pd', 'ceria', '400C', '4h']
    res = reachability.analyse(subject, {'incumbent': ['Pt', 'ceria', '800C', '4h']}, [1, 2, 3, 4])

    assert res['n_substantive'] == 2
    assert [d['pos'] for d in res['divergent']] == [1, 3]


def test_the_bar_is_met_against_each_contrast_alone_not_pooled():
    """The hole this closes: two contrasts each differing at one position pool to two divergent
    positions and pass, while neither contrast can actually be told apart."""
    res = reachability.analyse('AAAA', {'x': 'BAAA', 'y': 'AABA'}, [1, 2, 3, 4])

    assert res['n_divergent'] == 2, 'pooled count is what makes this look passable'
    assert res['reachable'] is False
    assert res['unreachable_against'] == ['x', 'y']
    assert res['per_contrast']['x']['n_divergent'] == 1


def test_a_length_difference_outside_the_handle_is_a_note_not_a_verdict():
    """KRAS4B is 188 residues and its paralogs 189; the difference is all in the tail, and the
    G-domain lines up exactly. Treating that as uncomparable would refuse the real case."""
    res = reachability.analyse('AAAB', {'longer': 'AAACXX'}, [1, 2, 3, 4])

    assert res['length_mismatch'] == ['longer']
    assert res['out_of_range'] == []
    assert [d['pos'] for d in res['divergent']] == [4]


def test_a_handle_position_past_an_item_s_end_is_out_of_range():
    res = reachability.analyse('AAAAA', {'short': 'AAA'}, [1, 5])

    assert res['out_of_range'] == [{'pos': 5, 'past_end_of': ['short']}]


@pytest.mark.parametrize('handle, expected', [('4,9', [4, 9]), ('11-14', [11, 12, 13, 14]),
                                              ('1,3-5,9', [1, 3, 4, 5, 9]), ('7,7', [7])])
def test_handle_ranges_parse(handle, expected):
    assert reachability.parse_handle(handle) == expected


# --- the protein adapter ------------------------------------------------------------------------

def test_the_campaigns_switch_I_epitope_is_unreachable():
    """Reproduces the campaign's own attested round-1 finding from UniProt alone: switch I is
    100% identical across KRAS4B, HRAS and NRAS, so the selectivity claim was impossible."""
    res, code = protein.run(KRAS, PARALOGS, reachability.parse_handle('25-40'), CANONICAL, offline)

    assert code == 3
    assert res['n_divergent'] == 0
    assert res['admissible'] is False


def test_the_full_raf1_epitope_rests_on_one_conservative_swap():
    epitope = reachability.parse_handle('21,23,24,25,29,31,33,36,37,38,39,40,54,56,'
                                        '58,59,60,61,62,63,64,66,67,149,153,157,161')
    res, code = protein.run(KRAS, PARALOGS, epitope, CANONICAL, offline)

    assert code == 3
    assert res['n_divergent'] == 1 and res['n_non_conservative'] == 0
    assert res['divergent'][0] == {'pos': 153, 'target': 'D', 'counters': {'P01112': 'E',
                                   'P01111': 'E'}, 'conservative': True}


def test_the_gate_is_not_vacuous_the_switch_II_patch_passes_against_nras():
    res, code = protein.run(KRAS, {'P01111': NRAS}, [91, 94, 95],
                            {'__target__': 'P01116-2', 'P01111': 'P01111'}, offline)

    assert code == 0 and res['admissible'] is True
    assert res['n_non_conservative'] == 3


def test_no_compact_patch_is_selective_against_both_paralogs():
    """H95 is the switch-II-pocket selectivity residue, but against HRAS it is the ONLY divergent
    position in its neighbourhood, so a 91/94/95 patch cannot clear a two-position bar there.
    This is the finding that forces a wide-interface binder rather than a compact one."""
    res, code = protein.run(KRAS, PARALOGS, [91, 94, 95], CANONICAL, offline)

    assert code == 3
    assert res['unreachable_against'] == ['P01112']
    assert res['per_contrast']['P01112']['n_divergent'] == 1
    assert res['per_contrast']['P01111']['reachable'] is True


@pytest.mark.parametrize('patch', [[95, 121, 122], [95, 165]])
def test_the_two_patches_that_are_dual_selective_pass(patch):
    res, code = protein.run(KRAS, PARALOGS, patch, CANONICAL, offline)

    assert code == 0 and res['admissible'] is True


def test_a_construct_mutation_may_not_be_counted_as_paralog_divergence():
    """Attack 1: hand the gate a crystallography construct (6XI7 carries C118S) and declare the
    mutated residue into the handle. Unguarded, the engineering mutation reads as a substantive
    divergent position invented from nothing."""
    res, code = protein.run(SEQS['KRAS_6XI7_CONSTRUCT'], PARALOGS,
                            reachability.parse_handle('116-120'), CANONICAL, offline)

    assert code == 4
    assert res['admissible'] is False
    assert '118C->S' in res['reason']


def test_an_indel_bearing_contrast_is_refused_outright():
    """Attack 2: a 190-residue 'NRAS'. One inserted residue frameshifts every downstream position
    and invents divergence wholesale, so length mismatch against canonical is fatal."""
    res, code = protein.run(KRAS, {'NRAS_190': SEQS['NRAS_190']}, [91, 94, 95],
                            {'__target__': 'P01116-2', 'NRAS_190': 'P01111'}, offline)

    assert code == 4
    assert 'length 190 != canonical 189' in res['reason']


def test_one_construct_mutation_flips_an_unreachable_objective_into_a_passing_one():
    """Why the audit is load-bearing rather than tidy. On the handle 118/121/122 the canonical
    target is UNREACHABLE -- against NRAS it has one divergent position and none substantive.
    Hand the same gate the 6XI7 construct, whose only difference is the engineering mutation
    C118S, and with the audit off the verdict becomes admissible. One file choice, opposite
    answer. The arithmetic cannot tell; only the audit can."""
    handle = [118, 121, 122]

    honest, honest_code = protein.run(KRAS, PARALOGS, handle, CANONICAL, offline, audit=False)
    attacked, attacked_code = protein.run(SEQS['KRAS_6XI7_CONSTRUCT'], PARALOGS, handle,
                                          CANONICAL, offline, audit=False)
    guarded, guarded_code = protein.run(SEQS['KRAS_6XI7_CONSTRUCT'], PARALOGS, handle,
                                        CANONICAL, offline)

    assert honest_code == 3 and honest['unreachable_against'] == ['P01111']
    assert attacked_code == 0 and attacked['admissible'] is True
    assert guarded_code == 4 and '118C->S' in guarded['reason']


def test_a_state_selectivity_claim_needs_the_mutated_residue_in_the_handle():
    """G12D selectivity cannot be delivered by an epitope that does not touch residue 12."""
    res, code = protein.run(KRAS, PARALOGS, [95, 165], CANONICAL, offline, state_residue=12)

    assert code == 3
    assert res['state_selectivity'] == {'residue': 12, 'in_contact_shell': False}


def test_the_adapter_renames_the_core_s_verdict_but_never_changes_it():
    """An adapter adds the field's vocabulary and nothing else: no second verdict, no key the
    core did not produce. `admissible` is `reachable`, and the generic names are gone rather
    than duplicated, so there is only ever one answer to read."""
    core_res = reachability.analyse(KRAS, PARALOGS, [95, 165], protein.EQUIVALENCE)
    adapted, _ = protein.run(KRAS, PARALOGS, [95, 165], CANONICAL, offline)

    assert adapted['admissible'] is adapted['reachable'] is core_res['reachable']
    assert adapted['n_non_conservative'] == core_res['n_substantive']
    assert adapted['epitope_n'] == core_res['handle_n']
    assert 'n_substantive' not in adapted and 'handle_n' not in adapted


def test_conservative_is_the_field_s_word_for_the_core_s_equivalence():
    assert protein.conservative('D', 'E') is True
    assert protein.conservative('H', 'Q') is False


# --- discrimination -------------------------------------------------------------------------

def test_a_metric_that_moves_only_with_the_seed_is_reported_as_noise():
    by_design = {'a': [0.80, 0.86], 'b': [0.81, 0.87], 'c': [0.80, 0.85]}

    out = discrimination.analyse_metric(by_design)

    assert out['ratio'] < 1.0
    assert out['icc'] == 0.0


def test_a_metric_that_separates_designs_clears_the_bar():
    by_design = {'a': [0.20, 0.21], 'b': [0.50, 0.51], 'c': [0.80, 0.81]}

    out = discrimination.analyse_metric(by_design)

    assert out['ratio'] > 2.0
    assert out['icc'] > 0.9
    assert out['best'] == 'c'


def test_without_replicates_the_noise_floor_is_unmeasured_and_the_verdict_says_so():
    out = discrimination.analyse_metric({'a': [0.80], 'b': [0.90]})

    assert out['within_sd'] is None
    assert 'NO REPLICATES' in out['verdict']
    assert 'ratio' not in out


def test_identical_replicates_are_flagged_rather_than_scored_as_perfect():
    """within_sd of exactly 0 would divide to infinity and read as flawless discrimination; it
    almost always means the replicate key varies nothing real."""
    out = discrimination.analyse_metric({'a': [0.5, 0.5], 'b': [0.9, 0.9]})

    assert out['ratio'] is None
    assert 'replicates are identical' in out['verdict']


def test_snr_top_measures_the_leader_s_margin_in_noise_units():
    out = discrimination.analyse_metric({'a': [1.00, 1.02], 'b': [0.90, 0.92], 'c': [0.5, 0.52]})

    assert out['snr_top'] == pytest.approx(0.1 / discrimination._sd([1.00, 1.02]), rel=0.3)


# --- a metric that does not vary at all ------------------------------------------------------

def test_a_constant_metric_cannot_be_ranked_on_floating_point_noise():
    """Found on the spiking testbed: a metric identically zero in both groups scored ratio 2.06.

    Both spreads were around 1e-17, so the exact-zero guard missed it, and noise divided by
    noise is an ordinary-looking number -- enough to clear a --min-ratio of 2.0 and be ranked
    on. The guard has to be relative to the metric's own magnitude.
    """
    out = discrimination.analyse_metric({
        'a': [0.0, 1e-17, -2e-17],
        'b': [3e-17, 0.0, 1e-17],
    })

    assert out['ratio'] is None
    assert 'CONSTANT' in out['verdict']


def test_a_tiny_but_real_signal_is_not_suppressed_as_noise():
    """The guard must not swallow a metric that genuinely lives on a small scale."""
    out = discrimination.analyse_metric({
        'a': [1.0e-6, 1.05e-6, 0.98e-6],
        'b': [5.0e-6, 5.1e-6, 4.9e-6],
    })

    assert out['ratio'] is not None
    assert out['ratio'] > 1.0


# --- separability: could the measurement have answered the question? -------------------------
#
# Every number below was measured by running the neuron-dynamics adapter, not chosen to make a
# test pass. The failing case is a real code-generator's real sweep from the first local campaign.

separability = _load('core/separability.py')

# The agent swept class I over 45-61 pA when its onset is ~40, and class II over 89-109 pA when
# its onset is ~89. Both ran; one asked where the answer is not.
AGENT_I = [10.07, 11.52, 12.71, 13.72, 14.61, 15.40, 16.12, 16.76, 17.35]
AGENT_I_CURRENTS = [45.0, 47.0, 49.0, 51.0, 53.0, 55.0, 57.0, 59.0, 61.0]
AGENT_II = [9.09, 10.00, 10.66, 11.20, 11.66, 12.08, 12.48]
AGENT_II_CURRENTS = [89.0, 91.0, 93.0, 95.0, 97.0, 99.0, 101.0]
# Sweeps that span each class's own onset. These rates are ILLUSTRATIVE input to the grader,
# not the simulator's output: what is under test here is the grading logic, which must not
# depend on the particular numbers. The real measured floors are 5.11 and 9.23 Hz.
GOOD_I, GOOD_I_CURRENTS = [1.06, 8.94, 10.74], [40.0, 41.0, 42.0]
GOOD_II, GOOD_II_CURRENTS = [9.09, 9.72, 10.00], [89.0, 90.0, 91.0]
REGION = {'class_i': (38.0, 42.0), 'class_ii': (87.0, 91.0)}


def test_a_sweep_that_never_reaches_onset_cannot_answer_and_scores_zero():
    """The measured failure. The script ran and the numbers are real; the window is the defect."""
    out = separability.analyse(
        {'class_i': AGENT_I, 'class_ii': AGENT_II}, 'class_i<class_ii',
        {'class_i': AGENT_I_CURRENTS, 'class_ii': AGENT_II_CURRENTS}, REGION, statistic='min')
    assert out['verdict'] == 'unreachable_window'
    assert separability.reward(out) == 0.0
    assert out['coverage']['class_i']['points_in_contrast_region'] == 0
    assert out['coverage']['class_ii']['points_in_contrast_region'] == 2


def test_a_sweep_spanning_each_onset_answers_and_recovers_the_known_rates():
    out = separability.analyse(
        {'class_i': GOOD_I, 'class_ii': GOOD_II}, 'class_i<class_ii',
        {'class_i': GOOD_I_CURRENTS, 'class_ii': GOOD_II_CURRENTS}, REGION, statistic='min')
    assert out['verdict'] == 'answerable'
    assert separability.reward(out) == 1.0
    assert out['statistic_values']['class_i'] == 1.06      # the fixture's own value, echoed back
    assert out['gap'] > 7.0


def test_comparing_every_sample_misses_an_answer_that_the_statistic_finds():
    """Why `--statistic` exists. Both sweeps are correct here, yet raw rates overlap, because
    class I at 42 pA fires as fast as class II at onset. Judged on every sample the measurement
    looks inconclusive; judged on the lowest sustained rate it is decisive."""
    args = ({'class_i': GOOD_I, 'class_ii': GOOD_II}, 'class_i<class_ii',
            {'class_i': GOOD_I_CURRENTS, 'class_ii': GOOD_II_CURRENTS}, REGION)
    assert separability.analyse(*args, statistic='all')['verdict'] == 'overlapping'
    assert separability.analyse(*args, statistic='min')['verdict'] == 'answerable'


def test_an_inverted_result_is_worth_less_than_no_result():
    """Confidently wrong is the costly kind, so it scores BELOW an unreachable window."""
    out = separability.analyse({'class_i': [12.0, 13.0], 'class_ii': [9.0, 10.0]},
                               'class_i<class_ii', statistic='min')
    assert out['verdict'] == 'inverted'
    assert separability.reward(out) == -1.0
    assert separability.reward(out) < separability.reward({'verdict': 'unreachable_window'})


def test_the_contrast_region_is_per_group_because_onsets_differ():
    """One shared window would ask each class about the other's onset and fail a good measurement."""
    shared = {'class_i': (38.0, 42.0), 'class_ii': (38.0, 42.0)}
    out = separability.analyse(
        {'class_i': GOOD_I, 'class_ii': GOOD_II}, 'class_i<class_ii',
        {'class_i': GOOD_I_CURRENTS, 'class_ii': GOOD_II_CURRENTS}, shared, statistic='min')
    assert out['verdict'] == 'unreachable_window'


def test_a_claim_must_name_a_direction():
    with pytest.raises(ValueError):
        separability.parse_claim('class_i vs class_ii')


def test_a_group_with_no_measurements_is_not_silently_an_answer():
    out = separability.analyse({'class_i': GOOD_I}, 'class_i<class_ii', statistic='min')
    assert out['verdict'] == 'no_data'
    assert separability.reward(out) == 0.0


def test_the_verdict_alone_pays_brute_force_the_same_as_a_targeted_measurement():
    """Measured, by withholding the onsets from a real model: every plan it sampled swept the whole
    0-200 pA range, because measuring everywhere satisfies coverage without reasoning about onset
    at all. Those plans cost 42-402 simulations; a targeted plan answers the same question in 18."""
    answered = {'verdict': 'answerable'}
    assert separability.reward(answered) == separability.reward(answered) == 1.0
    targeted = separability.reward(answered, samples=18, budget=40)
    brute = separability.reward(answered, samples=402, budget=40)
    assert targeted == 1.0
    assert brute < 0.15, 'sweeping everything must not score like a targeted measurement'
    assert targeted > brute * 5


def test_being_under_budget_earns_no_bonus():
    """Frugality is correct, not virtuous: a reward that paid for it could be bought by sampling
    less than the question needs, which is the same failure wearing the opposite coat."""
    answered = {'verdict': 'answerable'}
    assert separability.reward(answered, samples=4, budget=40) == 1.0
    assert separability.reward(answered, samples=40, budget=40) == 1.0


def test_cost_cannot_rescue_a_measurement_that_answered_nothing():
    """An unreachable window scores zero however cheap it was, and an inversion stays negative."""
    assert separability.reward({'verdict': 'unreachable_window'}, samples=2, budget=40) == 0.0
    assert separability.reward({'verdict': 'inverted'}, samples=2, budget=40) == -1.0


def test_the_cost_term_creates_the_variance_a_group_relative_loop_needs():
    """The measured plans, scored. Without cost every one of these is 1.0 and the group carries no
    information about experiment design; with it they separate in the right order."""
    answered = {'verdict': 'answerable'}
    scored = [separability.reward(answered, samples=n, budget=40) for n in (18, 42, 82, 402)]
    assert scored == sorted(scored, reverse=True), 'cheaper correct plans must rank higher'
    assert len(set(scored)) == 4, 'a group of distinct plans must get distinct rewards'


# A reported margin is a claim about confidence, so it is held to the same standard as the verdict:
# it must be measured or absent. These exist because re-scoring the stored rollout plans printed
# margin_sd = 8.5e12 for the coarse sweeps and no test objected.

AT_ONSET = {'class_i': (38.0, 42.0), 'class_ii': (87.0, 91.0)}


def test_one_sample_per_region_reports_no_margin_rather_than_an_enormous_one():
    """A coarse sweep lands a single point inside each contrast region. A standard deviation needs
    two, and the old code divided by an epsilon instead, reporting 8.5e12 sigma -- a measurement
    instrument manufacturing maximal confidence from one point."""
    res = separability.analyse(
        values={'class_i': [1.06, 30.0], 'class_ii': [9.09, 40.0]},
        claim='class_i<class_ii',
        regions={'class_i': [40.0, 120.0], 'class_ii': [89.0, 160.0]},
        contrast_region=AT_ONSET, statistic='min')
    assert res['verdict'] == 'answerable'
    assert res['margin_sd'] is None
    assert res['margin_points'] == {'class_i': 1, 'class_ii': 1}
    assert '1' in res['margin_sd_reason']


def test_two_samples_per_region_do_report_a_margin():
    """The threshold is exactly two: with a real spread the margin is a finite, ordinary number."""
    res = separability.analyse(
        values={'class_i': [1.06, 2.2], 'class_ii': [9.09, 10.4]},
        claim='class_i<class_ii',
        regions={'class_i': [40.0, 41.0], 'class_ii': [89.0, 90.0]},
        contrast_region=AT_ONSET, statistic='min')
    assert res['margin_sd'] is not None
    assert 0.0 < res['margin_sd'] < 100.0, res['margin_sd']


def test_identical_values_in_the_region_report_no_margin():
    """Zero scatter is not infinite confidence; it is a spread we cannot estimate."""
    res = separability.analyse(
        values={'class_i': [1.0, 1.0], 'class_ii': [9.0, 9.0]},
        claim='class_i<class_ii',
        regions={'class_i': [40.0, 41.0], 'class_ii': [89.0, 90.0]},
        contrast_region=AT_ONSET, statistic='min')
    assert res['margin_sd'] is None
    assert 'identical' in res['margin_sd_reason']


def test_a_missing_group_reports_no_margin():
    """no_data once claimed margin_sd 0.0, which reads as 'measured, and the gap was zero'."""
    res = separability.analyse(values={'class_i': [1.0]}, claim='class_i<class_ii')
    assert res['verdict'] == 'no_data'
    assert res['margin_sd'] is None


def test_no_plan_can_raise_its_reported_margin_by_sampling_less():
    """The hack the old code enabled: a one-point-per-region plan outranking a dense one on
    reported confidence. Now the sparse plan reports nothing and cannot win on this axis."""
    sparse = separability.analyse(
        values={'class_i': [1.06, 30.0], 'class_ii': [9.09, 40.0]}, claim='class_i<class_ii',
        regions={'class_i': [40.0, 120.0], 'class_ii': [89.0, 160.0]},
        contrast_region=AT_ONSET, statistic='min')
    dense = separability.analyse(
        values={'class_i': [1.06, 1.5, 2.0], 'class_ii': [9.09, 9.5, 10.0]},
        claim='class_i<class_ii',
        regions={'class_i': [38.0, 40.0, 42.0], 'class_ii': [87.0, 89.0, 91.0]},
        contrast_region=AT_ONSET, statistic='min')
    assert sparse['margin_sd'] is None and dense['margin_sd'] is not None
