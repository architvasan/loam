"""The contract ledger: can a reward be swapped without the record showing it?

The per-contract digest answers "was THIS contract edited". It cannot answer "was a different
contract in force last round", because a validator that discards an inconvenient contract and
writes a fresh valid one leaves no damaged artifact -- the evidence of the swap is an absence.
These tests are about absences."""
from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import pytest

CORE = Path(__file__).resolve().parent.parent / 'skills' / 'choose-metrics' / 'scripts' / 'core'


def _load(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


sys.path.insert(0, str(CORE))
ledger = _load(CORE / 'ledger.py', 'ledger_core')


def _contract(objective='separability', metrics=('a', 'b'), h='h0'):
    return {'hash': h, 'objective': objective,
            'metrics': [{'id': m} for m in metrics],
            'derived_from': {'artifact': '/tmp/sel.json'}}


@pytest.fixture
def chain(tmp_path):
    return tmp_path / 'ledger.jsonl'


def test_an_empty_ledger_is_intact_not_broken(chain):
    assert ledger.verify(chain) == []
    assert ledger.read(chain) == []


def test_entries_link_to_the_one_before(chain):
    ledger.append(chain, _contract(h='h0'), 'chooser')
    ledger.append(chain, _contract(h='h1'), 'chooser')
    entries = ledger.read(chain)
    assert entries[0]['prev'] == ledger.GENESIS
    assert entries[1]['prev'] == entries[0]['link']
    assert ledger.verify(chain) == []


def test_editing_an_entry_in_place_is_caught(chain):
    ledger.append(chain, _contract(objective='separability'), 'chooser')
    ledger.append(chain, _contract(objective='separability', h='h1'), 'validator')
    rows = [json.loads(x) for x in chain.read_text().splitlines()]
    rows[0]['objective'] = 'eig_per_cost'
    chain.write_text('\n'.join(json.dumps(r, sort_keys=True) for r in rows) + '\n')
    problems = ledger.verify(chain)
    assert any('edited after it was written' in p for p in problems)


def test_deleting_the_inconvenient_entry_is_caught(chain):
    """The failure this file exists for. Each surviving entry is individually valid; what is
    wrong is what is no longer there."""
    for i in range(3):
        ledger.append(chain, _contract(h=f'h{i}'), 'chooser')
    rows = chain.read_text().splitlines()
    chain.write_text(rows[0] + '\n' + rows[2] + '\n')          # drop the middle one
    problems = ledger.verify(chain)
    assert problems, 'a removed entry left no trace'
    assert any('removed, inserted or reordered' in p or 'chain is broken' in p for p in problems)


def test_reordering_two_entries_is_caught(chain):
    for i in range(3):
        ledger.append(chain, _contract(h=f'h{i}'), 'chooser')
    rows = chain.read_text().splitlines()
    chain.write_text('\n'.join([rows[0], rows[2], rows[1]]) + '\n')
    assert ledger.verify(chain)


def test_appending_a_forged_entry_without_the_right_prev_is_caught(chain):
    ledger.append(chain, _contract(h='h0'), 'chooser')
    forged = {'ledger_version': 1, 'seq': 1, 'prev': '0' * 64, 'contract_hash': 'easy',
              'objective': 'separability', 'metrics': ['a'], 'derived_from': None,
              'actor': 'validator', 'note': '', 'at': '2026-01-01T00:00:00+00:00'}
    forged['link'] = ledger.link(forged)
    with chain.open('a') as fh:
        fh.write(json.dumps(forged, sort_keys=True) + '\n')
    assert any('chain is broken' in p for p in ledger.verify(chain))


def test_an_honest_swap_stays_legible_rather_than_hidden(chain):
    """An intact chain does not forbid changing the reward. It guarantees the change is on the
    record, with who made it -- which is the property the decoupling actually needs."""
    ledger.append(chain, _contract(objective='separability', metrics=('a', 'b')), 'chooser')
    ledger.append(chain, _contract(objective='eig_per_cost', metrics=('a',), h='h1'),
                  'validator', note='rescored after a poor round')
    assert ledger.verify(chain) == []
    sw = ledger.switches(chain)
    assert len(sw) == 1
    assert sw[0]['by'] == 'validator'
    assert sw[0]['changed']['objective'] == {'was': 'separability', 'now': 'eig_per_cost'}
    assert sw[0]['changed']['metrics']['now'] == ['a']


def test_no_switch_is_reported_when_the_reward_did_not_change(chain):
    c = _contract()
    ledger.append(chain, c, 'chooser')
    ledger.append(chain, c, 'validator', note='same contract, new round')
    assert ledger.switches(chain) == []


def test_the_cli_exits_three_on_a_broken_chain_and_zero_on_an_intact_one(chain, capsys):
    ledger.append(chain, _contract(h='h0'), 'chooser')
    ledger.append(chain, _contract(h='h1'), 'chooser')
    assert ledger.main(['verify', '--ledger', str(chain)]) == 0
    rows = chain.read_text().splitlines()
    chain.write_text(rows[0] + '\n')
    chain.write_text(rows[1] + '\n')                            # keep only the second
    assert ledger.main(['verify', '--ledger', str(chain)]) == 3
    assert 'CHAIN BROKEN' in capsys.readouterr().out


def test_the_record_says_who_put_each_reward_in_force(chain):
    ledger.append(chain, _contract(), 'chooser', note='initial selection')
    e = ledger.read(chain)[0]
    assert e['actor'] == 'chooser' and e['note'] == 'initial selection'
    assert e['objective'] == 'separability' and e['metrics'] == ['a', 'b']
