#!/usr/bin/env python3
"""Sample K measurement plans for one question, run each, score each. A group for a relative loop.

GRPO and its relatives need a GROUP of attempts at the same question with DIFFERENT scores: the
advantage is each attempt's score against its group's mean, so a group whose members all score the
same teaches nothing. That is not hypothetical here. Asked to design a measurement with the onsets
supplied, this policy produced 6 parseable plans out of 6 and every one was correct -- zero
variance, nothing to learn. The variance only appears when the question is one the policy must
reason about rather than look up, and even then the reward has to notice what a plan COST, or the
group collapses again onto "measure everywhere".

So this script is the instrument for asking, before any training run: does this question produce a
spread of scores at all? If it does not, no amount of GPU time will help, and the honest next move
is to change the question or the reward rather than to train.

Field-agnostic. Everything specific to a domain lives in an adapter module named with --runner,
which must expose:

    PROMPT       str, the question put to the model; must ask for a JSON plan
    CLAIM        str, 'group_a<group_b' -- what the measurement is supposed to establish
    REGION       dict, group -> (lo, hi): per group, where the claim lives
    BUDGET       int, the sample count a competent plan needs; overspend is discounted
    run_plan     (plan) -> list of {'group','coord','value'} rows, or None if the plan failed
    n_samples    (plan) -> int, what the plan costs BEFORE running it

and may expose `parse_plan(text) -> dict | None` to override the default JSON extraction.

    python3 rollout.py --runner ../adapters/neuron_excitability.py -k 8 --out group.jsonl

Scores come from separability.py next to this file. Stdlib only; the endpoint is OpenAI-shaped.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import re
import statistics
import sys
import urllib.error
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
_spec = importlib.util.spec_from_file_location('separability', HERE / 'separability.py')
separability = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(separability)


def load_runner(path: str):
    """Import an adapter by path and check it honours the contract, loudly and up front."""
    p = Path(path).expanduser().resolve()
    if not p.exists():
        raise SystemExit(f'no such runner: {p}')
    spec = importlib.util.spec_from_file_location(f'runner_{p.stem}', p)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    missing = [a for a in ('PROMPT', 'CLAIM', 'REGION', 'BUDGET', 'run_plan', 'n_samples')
               if not hasattr(mod, a)]
    if missing:
        raise SystemExit(f'{p.name} is not a rollout runner: missing {", ".join(missing)}')
    return mod


def parse_plan(text: str) -> dict | None:
    """Pull the first JSON object out of a completion. Models wrap it in prose and fences."""
    if not text:
        return None
    fenced = re.search(r'```(?:json)?\s*(.+?)```', text, re.S)
    if fenced:
        text = fenced.group(1)
    depth, start = 0, None
    for i, ch in enumerate(text):
        if ch == '{':
            if depth == 0:
                start = i
            depth += 1
        elif ch == '}' and depth:
            depth -= 1
            if depth == 0:
                try:
                    return json.loads(text[start:i + 1])
                except json.JSONDecodeError:
                    start = None
    return None


def complete(url: str, model: str, prompt: str, max_tokens: int, temperature: float,
             seed: int, timeout: float = 150.0) -> str:
    """One completion. Returns '' on any failure: a dead socket is a sample that scores zero, not
    a crash that loses the other K-1. The timeout is deliberate -- an earlier run with a 600s
    budget turned one dropped connection into a five-minute silent stall."""
    body = json.dumps({'model': model, 'messages': [{'role': 'user', 'content': prompt}],
                       'max_tokens': max_tokens, 'temperature': temperature,
                       'seed': seed}).encode()
    req = urllib.request.Request(f'{url.rstrip("/")}/chat/completions', data=body,
                                 headers={'Content-Type': 'application/json'})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            msg = json.loads(r.read())['choices'][0]['message']
    except (urllib.error.URLError, OSError, KeyError, IndexError, json.JSONDecodeError) as exc:
        print(f'  [completion failed: {exc!r}]', file=sys.stderr)
        return ''
    # A reasoning model puts its chain in a separate field and can spend the whole budget there,
    # returning empty content. That is a BUDGET failure, not a refusal: report it as unparseable
    # and let raw_len say which it was.
    return msg.get('content') or ''


def score_plan(runner, plan: dict) -> tuple[dict, int] | tuple[None, int]:
    """Run one plan and judge whether it could have answered the question."""
    cost = runner.n_samples(plan)
    rows = runner.run_plan(plan)
    if not rows:
        return None, cost
    groups = sorted(runner.REGION)
    values = {g: [r['value'] for r in rows if r['group'] == g] for g in groups}
    coords = {g: [r['coord'] for r in rows if r['group'] == g] for g in groups}
    statistic = getattr(runner, 'STATISTIC', 'min')
    return separability.analyse(values, runner.CLAIM, coords,
                                {g: tuple(v) for g, v in runner.REGION.items()},
                                statistic=statistic), cost


def rollout(runner, url, model, k, temperature, max_tokens, prompt=None) -> list[dict]:
    prompt = prompt or runner.PROMPT
    out = []
    for i in range(k):
        raw = complete(url, model, prompt, max_tokens, temperature, seed=1000 + i)
        plan = (getattr(runner, 'parse_plan', None) or parse_plan)(raw)
        rec = {'i': i, 'raw_len': len(raw), 'plan': plan}
        if plan is None:
            rec.update(verdict='unparseable', reward=0.0, samples=None)
        else:
            try:
                res, cost = score_plan(runner, plan)
            except Exception as exc:                       # a malformed plan is the model's error
                rec.update(verdict='unrunnable', reward=0.0, samples=None, error=repr(exc))
                out.append(rec)
                print(_line(rec))
                continue
            if res is None:
                rec.update(verdict='unrunnable', reward=0.0, samples=cost)
            else:
                rec.update(verdict=res['verdict'], samples=cost,
                           covered=res['covered'], separated=res['separated'],
                           oriented=res['oriented'], gap=res.get('gap'),
                           margin_sd=res.get('margin_sd'),
                           margin_points=res.get('margin_points'),
                           reward_verdict_only=separability.reward(res),
                           reward=separability.reward(res, samples=cost, budget=runner.BUDGET))
        out.append(rec)
        print(_line(rec))
    return out


def _line(rec: dict) -> str:
    m = rec.get('margin_sd')
    return (f"  [{rec['i']:2d}] {rec['verdict']:<18} n={rec.get('samples') or '-':>5} "
            f"R={rec.get('reward', 0.0):+.3f} (verdict alone {rec.get('reward_verdict_only', 0.0):+.3f}) "
            f"margin={'n/a' if m is None else format(m, '.2f')} raw={rec['raw_len']}")


def summarise(recs: list[dict]) -> dict:
    """What the group is worth to a relative loop: spread, not mean."""
    rewards = [r.get('reward', 0.0) for r in recs]
    verdict_only = [r.get('reward_verdict_only', 0.0) for r in recs]
    return {'k': len(recs),
            'parsed': sum(1 for r in recs if r.get('plan') is not None),
            'answerable': sum(1 for r in recs if r.get('verdict') == 'answerable'),
            'mean_reward': round(statistics.fmean(rewards), 4) if rewards else 0.0,
            'spread': round(max(rewards) - min(rewards), 4) if rewards else 0.0,
            'spread_verdict_only': (round(max(verdict_only) - min(verdict_only), 4)
                                    if verdict_only else 0.0),
            'distinct_rewards': len({round(x, 6) for x in rewards}),
            'trainable': len({round(x, 6) for x in rewards}) > 1}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument('--runner', required=True, help='adapter module holding the field specifics')
    ap.add_argument('--url', default='http://127.0.0.1:8100/v1')
    ap.add_argument('--model', default='nemotron-lightning')
    ap.add_argument('-k', type=int, default=8, help='completions in the group')
    ap.add_argument('--temperature', type=float, default=1.0)
    ap.add_argument('--max-tokens', type=int, default=4096,
                    help='a tight budget makes a reasoning model emit nothing at all')
    ap.add_argument('--prompt-attr', default='PROMPT',
                    help='which prompt on the runner to use, e.g. an ablated variant')
    ap.add_argument('--out', default=None)
    args = ap.parse_args(argv)

    runner = load_runner(args.runner)
    prompt = getattr(runner, args.prompt_attr, None)
    if not prompt:
        raise SystemExit(f'{Path(args.runner).name} has no {args.prompt_attr}')

    recs = rollout(runner, args.url, args.model, args.k, args.temperature, args.max_tokens, prompt)
    summary = summarise(recs)
    print('\n' + json.dumps(summary, indent=2))
    if not summary['trainable']:
        print('\nEvery plan in this group scored the same. A group-relative loop cannot learn from '
              'it: change the question or the reward, not the optimiser.', file=sys.stderr)
    if args.out:
        Path(args.out).write_text('\n'.join(json.dumps(r) for r in recs) + '\n')
        print(f'wrote {args.out}')
    return 0


if __name__ == '__main__':
    sys.exit(main())
