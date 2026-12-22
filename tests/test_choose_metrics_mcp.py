"""The MCP surface: the engine as tools, with the safety the framework will not supply.

loam's OwnedMCP confines paths by hardcoded tool NAME and does nothing for a server it does not
recognise, so a writing tool on a new server has to confine itself. These tests are mostly about
that, and about a weak model's calls not failing in ways it cannot recover from.

Server-side tests follow the house pattern: a real server object driven by fastmcp's in-memory
client, no sockets, nothing faked but what is outside.
"""

import importlib.util
import json
from pathlib import Path

import pytest

fastmcp = pytest.importorskip('fastmcp')
pytest.importorskip('fastmcp.tools')

SKILL = Path(__file__).resolve().parent.parent / 'skills' / 'choose-metrics'

_spec = importlib.util.spec_from_file_location(
    'cm_mcp_server', SKILL / 'scripts' / 'mcp_server.py')
server_mod = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(server_mod)

HYPOTHESIS = (SKILL / 'examples' / 'hypothesis.txt').read_text()
CANDIDATES = json.loads((SKILL / 'examples' / 'candidates.json').read_text())['candidates']


@pytest.fixture
def root(tmp_path):
    return tmp_path / 'artifacts'


@pytest.fixture
def server(root):
    return server_mod.create_server(root)


async def _call(server, name, args):
    async with fastmcp.Client(server) as client:
        return (await client.call_tool(name, args)).structured_content


# --- the tool surface ------------------------------------------------------------------------

@pytest.mark.anyio
async def test_the_server_offers_exactly_the_two_decomposed_tools(server):
    """No single-call wrapper: a one-shot tool would do the reasoning inside the server, where
    it cannot be attributed to the agent that is meant to be doing it."""
    async with fastmcp.Client(server) as client:
        assert {t.name for t in await client.list_tools()} == {
            'check_derivation', 'rank_metrics'}


def test_the_instructions_come_from_skill_md_so_there_is_one_copy(server):
    """Two copies of the same guidance diverge within a month, invisibly."""
    body = (SKILL / 'SKILL.md').read_text().split('---', 2)[2].strip()
    assert server_mod._instructions() == body
    assert 'Necessity is a constraint' in server_mod._instructions()


# --- check_derivation ------------------------------------------------------------------------

@pytest.mark.anyio
async def test_check_derivation_names_what_is_wrong_with_each_proposal(server):
    out = await _call(server, 'check_derivation',
                      {'hypothesis': HYPOTHESIS, 'candidates': CANDIDATES})

    assert set(out['problems']) == {'invented_metric', 'generically_good_metric',
                                    'unjustified_scores'}
    assert 'perplexity' in out['admitted']
    assert any('placeholder' in p for p in out['problems']['invented_metric'])


@pytest.mark.anyio
async def test_check_derivation_tells_the_caller_what_the_criteria_are(server):
    """A tool that refuses a record without saying what a good one looks like costs a round."""
    out = await _call(server, 'check_derivation',
                      {'hypothesis': HYPOTHESIS, 'candidates': []})

    assert out['criteria']['decide_rank'] == ['relevance', 'subject_similarity',
                                              'discrimination']
    assert out['criteria']['breaks_ties_only'] == ['feasibility']
    assert 'citation' in out['required_fields']


# --- rank_metrics writes something citable ---------------------------------------------------

@pytest.mark.anyio
async def test_the_ranking_is_written_where_a_claim_can_cite_it(server, root):
    """A ranking that lives only in a model's context cannot be cited, and a claim citing
    nothing cannot be accepted by a reviewer."""
    out = await _call(server, 'rank_metrics',
                      {'hypothesis': HYPOTHESIS, 'candidates': CANDIDATES})

    written = Path(out['artifact'])
    assert written.exists() and written.parent == root.resolve()
    saved = json.loads(written.read_text())
    assert saved['hypothesis'] == HYPOTHESIS
    assert [c['id'] for c in saved['selected']] == out['selected']


@pytest.mark.anyio
async def test_successive_rankings_do_not_overwrite_each_other(server):
    a = await _call(server, 'rank_metrics',
                    {'hypothesis': HYPOTHESIS, 'candidates': CANDIDATES})
    b = await _call(server, 'rank_metrics',
                    {'hypothesis': HYPOTHESIS, 'candidates': CANDIDATES})
    assert a['artifact'] != b['artifact']


@pytest.mark.anyio
async def test_the_report_carries_the_set_and_its_real_support(server):
    out = await _call(server, 'rank_metrics',
                      {'hypothesis': HYPOTHESIS, 'candidates': CANDIDATES})

    assert out['complete'] is True
    assert out['set']['independent_evidence'] <= out['set']['n_metrics']
    assert out['caveats']


@pytest.mark.anyio
async def test_a_missing_necessary_metric_is_reported_not_hidden(server):
    out = await _call(server, 'rank_metrics',
                      {'hypothesis': HYPOTHESIS, 'candidates': CANDIDATES,
                       'necessary': ['a_metric_nobody_proposed']})

    assert out['complete'] is False
    assert out['exit_code'] == 3


# --- the path is not taken on trust ------------------------------------------------------

@pytest.mark.anyio
@pytest.mark.parametrize('escape', ['../outside', '../../etc', '/tmp/elsewhere',
                                    'ok/../../../outside'])
async def test_a_path_that_escapes_the_artifact_root_is_refused(server, escape):
    """The model must not be able to choose where bytes land. OwnedMCP confines by hardcoded
    tool name and does nothing for a server it does not recognise, so this has to confine
    itself."""
    with pytest.raises(Exception, match='outside the artifact root'):
        await _call(server, 'rank_metrics',
                    {'hypothesis': HYPOTHESIS, 'candidates': CANDIDATES,
                     'run_dir': escape})


@pytest.mark.anyio
async def test_a_subdirectory_inside_the_root_is_allowed(server, root):
    out = await _call(server, 'rank_metrics',
                      {'hypothesis': HYPOTHESIS, 'candidates': CANDIDATES,
                       'run_dir': 'hypothesis-7/run-2'})
    assert Path(out['artifact']).is_relative_to(root.resolve())


def test_confinement_is_enforced_by_resolution_not_by_string_matching(root):
    """A check on the spelling of a path is defeated by a symlink or a '..'; resolving first is
    what makes it a check."""
    root.mkdir(parents=True)
    assert server_mod._confined(root, 'a/b') == (root.resolve() / 'a' / 'b')
    with pytest.raises(server_mod.ToolError):
        server_mod._confined(root, 'a/../../b')


# --- a weak model's mistakes must be recoverable ---------------------------------------------

@pytest.mark.anyio
async def test_a_hallucinated_argument_is_dropped_rather_than_failing_the_call(server):
    out = await _call(server, 'rank_metrics',
                      {'hypothesis': HYPOTHESIS, 'candidates': CANDIDATES,
                       'temperature': 0.7, 'max_tokens': 100})

    assert out['complete'] is True
    assert out['_ignored_arguments'] == ['max_tokens', 'temperature']


@pytest.mark.anyio
async def test_a_call_short_an_argument_is_answered_with_the_argument_names(server):
    """A bare TypeError tells a model nothing, so it retries the same mistake."""
    with pytest.raises(Exception, match='Accepted arguments'):
        await _call(server, 'rank_metrics', {'candidates': CANDIDATES})


@pytest.mark.anyio
async def test_empty_or_malformed_candidates_are_refused_with_a_readable_message(server):
    with pytest.raises(Exception, match='non-empty list'):
        await _call(server, 'rank_metrics', {'hypothesis': HYPOTHESIS, 'candidates': []})
    with pytest.raises(Exception, match='must be a list'):
        await _call(server, 'check_derivation',
                    {'hypothesis': HYPOTHESIS, 'candidates': 'not a list'})


@pytest.mark.anyio
async def test_a_candidate_that_is_not_an_object_does_not_crash_the_tool(server):
    out = await _call(server, 'check_derivation',
                      {'hypothesis': HYPOTHESIS, 'candidates': ['oops', 42]})
    assert set(out['problems']) == {'candidate[0]', 'candidate[1]'}


# ------------------------------------------------- role-scoped toolsets: prevention, not detection

@pytest.mark.anyio
async def test_a_validator_server_has_no_tool_that_writes_a_contract(tmp_path):
    """The whole enforcement. A digest makes an edit detectable; it cannot stop one, because
    anything that can write the file can recompute the digest. What stops a validator choosing
    its own reward is that the tool does not exist on its server."""
    server = server_mod.create_server(artifact_root=tmp_path, role='validator')
    async with fastmcp.Client(server) as client:
        names = {t.name for t in await client.list_tools()}
    assert 'read_contract' in names
    for forbidden in ('rank_metrics', 'check_derivation', 'search_literature'):
        assert forbidden not in names, f'the validator can still call {forbidden}'


@pytest.mark.anyio
async def test_the_chooser_server_keeps_every_tool_it_had(tmp_path):
    server = server_mod.create_server(artifact_root=tmp_path, role='chooser')
    async with fastmcp.Client(server) as client:
        names = {t.name for t in await client.list_tools()}
    assert {'rank_metrics', 'check_derivation'} <= names
    assert 'read_contract' not in names


@pytest.mark.anyio
async def test_the_default_role_is_the_chooser_so_existing_configs_do_not_change_behaviour(
        tmp_path):
    async with fastmcp.Client(server_mod.create_server(artifact_root=tmp_path)) as c:
        a = {t.name for t in await c.list_tools()}
    async with fastmcp.Client(
            server_mod.create_server(artifact_root=tmp_path, role='chooser')) as c:
        b = {t.name for t in await c.list_tools()}
    assert a == b


def test_an_unknown_role_is_refused_by_name(tmp_path):
    with pytest.raises(ValueError, match='role must be one of'):
        server_mod.create_server(artifact_root=tmp_path, role='reasoner')


@pytest.mark.anyio
async def test_read_contract_returns_a_broken_contract_with_its_problems_not_an_error(tmp_path):
    """A validator that cannot see the broken contract cannot report that it is broken."""
    (tmp_path / 'c.json').write_text(json.dumps(
        {'contract_version': 1, 'objective': 'separability', 'metrics': [{'id': 'a'}],
         'hash': 'wrong'}))
    server = server_mod.create_server(artifact_root=tmp_path, role='validator')
    data = await _call(server, 'read_contract', {'path': 'c.json'})
    assert data['verified'] is False
    assert any('hash does not match' in p for p in data['problems'])
    assert 'no tool that writes a contract' in data['you_cannot_change_this']


def test_the_role_comes_from_the_environment_not_from_a_request(monkeypatch):
    """The agent must not be able to choose its own role. Reading it from the environment means
    the decision is made by whoever launches the process, which is the party the separation is
    meant to protect."""
    seen = {}
    monkeypatch.setattr(server_mod, 'create_server',
                        lambda **kw: seen.update(kw) or _Stub())
    monkeypatch.setenv('CM_MCP_ROLE', 'validator')
    server_mod.main()
    assert seen['role'] == 'validator'
    monkeypatch.delenv('CM_MCP_ROLE')
    server_mod.main()
    assert seen['role'] == 'chooser', 'the default must stay the chooser'


class _Stub:
    def run(self, **kw):
        return None
