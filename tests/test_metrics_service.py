"""The choose-metrics server's plumbing into loam.

Configured and launched INDEPENDENTLY of execution.mode, because it is a reasoning aid rather
than compute: it is just as useful on a laptop with no cluster, which is where most of the
thinking about what to measure actually happens.
"""

from pathlib import Path
from types import SimpleNamespace

import pytest

from loam.config import Config, MetricsService
from loam.execution import (METRICS_TOOLS, METRICS_WRITES, MCP_FULL, OwnedMetrics,
                            check_metrics_tools, metrics_tools)

SKILLS = Path(__file__).resolve().parent.parent / 'skills'
SERVER = SKILLS / 'choose-metrics' / 'scripts' / 'mcp_server.py'


def make_cfg(tmp_path, metrics=None, mode='local') -> Config:
    test = {'model': 'test'}
    execution = {'mode': mode, 'workdir': str(tmp_path / 'work')}
    return Config(goal='does the metric set evaluate the hypothesis?',
                  state_dir=tmp_path / 'state', skills_dirs=[SKILLS],
                  models=dict.fromkeys(
                      ['validator', 'code_generator', 'reviewer', 'reasoner'], test),
                  execution=execution, metrics=metrics,
                  tournament={'jnana_root': tmp_path, 'generation': test, 'ranking': test})


# --- configuration -------------------------------------------------------------------------

def test_a_server_needs_exactly_one_address():
    """Two sources for the same address is how a campaign ends up talking to a server nobody is
    watching while believing it started one."""
    with pytest.raises(ValueError, match='exactly one of url or server_script'):
        MetricsService()
    with pytest.raises(ValueError, match='exactly one of url or server_script'):
        MetricsService(url='http://127.0.0.1:8100/mcp', server_script=SERVER)


def test_a_url_must_be_http():
    with pytest.raises(ValueError, match='must be an HTTP'):
        MetricsService(url='not-a-url')


def test_a_missing_server_script_is_caught_when_the_config_loads(tmp_path):
    """Not by the model validator: that runs BEFORE `load` resolves relative paths against the
    config file's directory, so checking existence there rejects a correct config whenever loam
    is run from anywhere but that directory. The shipped example caught this."""
    from loam.config import load

    assert MetricsService(server_script=Path('/nonexistent/server.py')).server_script  # accepted

    config = tmp_path / 'campaign.yaml'
    config.write_text(
        'goal: find it\nstate_dir: state\n'
        'metrics:\n  server_script: nope/server.py\n'
        'execution:\n  mode: local\n'
        'models:\n' + ''.join(
            f'  {role}:\n    model: test\n'
            for role in ('validator', 'code_generator', 'reviewer', 'reasoner'))
        + 'tournament:\n  jnana_root: j\n  generation:\n    model: test\n'
          '  ranking:\n    model: test\n')

    with pytest.raises(ValueError, match='metrics.server_script does not exist'):
        load(config)


def test_a_relative_server_script_resolves_against_the_config_not_the_cwd(tmp_path, monkeypatch):
    from loam.config import load

    monkeypatch.chdir(tmp_path)   # the bug this guards: correct config, wrong working directory
    cfg = load(Path(__file__).resolve().parent.parent / 'examples' / 'excitability-class.yaml')
    assert cfg.metrics.server_script.is_file()


@pytest.mark.parametrize('host,expected', [
    ('127.0.0.1', 'http://127.0.0.1:9100/mcp'),
    ('0.0.0.0', 'http://127.0.0.1:9100/mcp'),      # wildcard bind: reach it on the loopback
    ('::', 'http://127.0.0.1:9100/mcp'),
    ('::1', 'http://[::1]:9100/mcp'),               # a literal v6 address needs its brackets
])
def test_the_client_url_is_derived_from_how_the_server_was_bound(host, expected):
    assert MetricsService(server_script=SERVER, host=host, port=9100).client_url() == expected


def test_a_given_url_is_used_verbatim():
    url = 'https://metrics.example.invalid/mcp'
    assert MetricsService(url=url).client_url() == url


# --- the allowlist is separate from the execution server's ---------------------------------

def test_the_metrics_allowlist_is_pinned_and_does_not_touch_the_execution_one():
    """check_mcp_tools asserts the EXECUTION server advertises every name in MCP_FULL, so adding
    these there would demand one server expose both sets and break every deployment."""
    assert METRICS_TOOLS == {'check_derivation', 'rank_metrics'}
    assert not METRICS_TOOLS & MCP_FULL
    assert METRICS_WRITES == {'rank_metrics'}
    assert METRICS_WRITES <= METRICS_TOOLS


@pytest.mark.anyio
async def test_the_allowlist_matches_what_the_server_actually_offers(tmp_path):
    """An allowlist is a client-side filter, so a name missing from it makes a real tool
    INVISIBLE and a name misspelt in it makes a tool that never resolves. Neither raises, which
    is why the two lists have to be compared somewhere.
    """
    fastmcp = pytest.importorskip('fastmcp')
    import importlib.util
    spec = importlib.util.spec_from_file_location('cm_srv_check', SERVER)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    async with fastmcp.Client(mod.create_server(tmp_path)) as client:
        assert {t.name for t in await client.list_tools()} == METRICS_TOOLS


# --- it exists in local mode, which is the whole point ---------------------------------------

@pytest.mark.parametrize('mode', ['local', 'mcp', 'hpc'])
def test_there_are_no_metrics_tools_when_none_is_configured(tmp_path, mode):
    cfg = make_cfg(tmp_path)
    assert cfg.metrics is None
    assert metrics_tools(cfg) is None


def test_the_tools_are_available_in_local_mode(tmp_path):
    """Unlike the execution tools, which collapse to local functions with no MCP at all."""
    cfg = make_cfg(tmp_path, metrics={'url': 'http://127.0.0.1:8100/mcp'})
    assert cfg.execution.mode == 'local'
    assert metrics_tools(cfg) is not None


@pytest.mark.anyio
async def test_the_startup_check_is_a_no_op_when_nothing_is_configured(tmp_path):
    await check_metrics_tools(make_cfg(tmp_path))


# --- loam names the run, not the model ------------------------------------------------------

@pytest.mark.anyio
@pytest.mark.parametrize('sent', [None, 'somebody-elses-hypothesis/run-1', '../../escape',
                                  'everything'])
async def test_the_run_directory_the_model_sends_is_overwritten(monkeypatch, sent):
    """The server confines whatever path it is given, so a model cannot escape with one -- but it
    could still write into ANOTHER hypothesis's record, or name one directory for every call and
    make the rankings unattributable. The run is a fact loam already knows."""
    captured = {}

    async def fake_super(self, name, tool_args, ctx, tool):
        captured['name'], captured['args'] = name, dict(tool_args)
        return {}

    monkeypatch.setattr('pydantic_ai.toolsets.WrapperToolset.call_tool', fake_super)
    owned = OwnedMetrics.__new__(OwnedMetrics)
    deps = SimpleNamespace(run_dir='/work/hyp-abc/run-7',
                           ws=SimpleNamespace(hypothesis_id='hyp-abc'))
    args = {'hypothesis': 'h', 'candidates': []}
    if sent is not None:
        args['run_dir'] = sent

    await owned.call_tool('rank_metrics', args, SimpleNamespace(deps=deps), None)

    assert captured['args']['run_dir'] == 'hyp-abc/run-7'
    assert captured['args']['hypothesis'] == 'h'


@pytest.mark.anyio
async def test_a_reading_tool_is_passed_through_untouched(monkeypatch):
    captured = {}

    async def fake_super(self, name, tool_args, ctx, tool):
        captured['args'] = dict(tool_args)
        return {}

    monkeypatch.setattr('pydantic_ai.toolsets.WrapperToolset.call_tool', fake_super)
    owned = OwnedMetrics.__new__(OwnedMetrics)
    deps = SimpleNamespace(run_dir='/work/hyp-abc/run-7',
                           ws=SimpleNamespace(hypothesis_id='hyp-abc'))

    await owned.call_tool('check_derivation', {'hypothesis': 'h', 'candidates': []},
                          SimpleNamespace(deps=deps), None)

    assert 'run_dir' not in captured['args']


@pytest.mark.anyio
async def test_a_call_before_a_run_is_opened_still_gets_a_name(monkeypatch):
    """Rather than an empty path, which the server would resolve to its artifact root and so mix
    one hypothesis's rankings into the top level."""
    captured = {}

    async def fake_super(self, name, tool_args, ctx, tool):
        captured['args'] = dict(tool_args)
        return {}

    monkeypatch.setattr('pydantic_ai.toolsets.WrapperToolset.call_tool', fake_super)
    owned = OwnedMetrics.__new__(OwnedMetrics)
    deps = SimpleNamespace(run_dir=None, ws=SimpleNamespace(hypothesis_id='hyp-abc'))

    await owned.call_tool('rank_metrics', {'hypothesis': 'h', 'candidates': []},
                          SimpleNamespace(deps=deps), None)

    assert captured['args']['run_dir'] == 'hyp-abc/no-run'


# --- which roles get them --------------------------------------------------------------------

def test_only_the_roles_that_choose_what_to_measure_get_the_tools(tmp_path):
    """The reviewer judges a finished claim and the reasoner has no toolset at all, so neither is
    in a position to use them. Capability comes from the toolset, never the prompt."""
    from loam.agents import build

    cfg = make_cfg(tmp_path, metrics={'url': 'http://127.0.0.1:8100/mcp'})
    agents = build(cfg)

    def has_metrics(agent):
        return any(isinstance(getattr(t, 'wrapped', None), OwnedMetrics)
                   or isinstance(t, OwnedMetrics) for t in agent.toolsets)

    assert has_metrics(agents.validator)
    assert has_metrics(agents.code_generator)
    assert not has_metrics(agents.reviewer)
    assert not has_metrics(agents.reasoner)


def test_no_metrics_toolset_is_attached_when_none_is_configured(tmp_path):
    from loam.agents import build

    agents = build(make_cfg(tmp_path))
    for agent in (agents.validator, agents.code_generator):
        assert not any(isinstance(getattr(t, 'wrapped', None), OwnedMetrics)
                       for t in agent.toolsets)


# --- the lifecycle, against a real server ----------------------------------------------------

def _free_port() -> int:
    import socket
    with socket.socket() as sock:
        sock.bind(('127.0.0.1', 0))
        return sock.getsockname()[1]


@pytest.mark.anyio
async def test_nothing_is_launched_when_somebody_else_runs_the_server(tmp_path):
    """A `url` means the server is not ours; starting a second one on the same port would fail,
    and killing it on the way out would take down something we never started."""
    from loam.launcher import managed_metrics_server

    cfg = make_cfg(tmp_path, metrics={'url': 'http://127.0.0.1:1/mcp'})
    async with managed_metrics_server(cfg):   # no connection attempted, no process spawned
        pass


@pytest.mark.anyio
async def test_nothing_is_launched_when_no_metrics_server_is_configured(tmp_path):
    from loam.launcher import managed_metrics_server

    async with managed_metrics_server(make_cfg(tmp_path)):
        pass


@pytest.mark.anyio
async def test_loam_starts_the_real_server_and_can_reach_its_tools(tmp_path):
    """End to end over HTTP, through loam's own launcher: the config block, the subprocess, the
    readiness wait, the startup check and the allowlist, with nothing stubbed.

    Everything above this test would pass with a server that never starts.
    """
    pytest.importorskip('fastmcp')
    from pydantic_ai.mcp import MCPToolset

    from loam.launcher import managed_metrics_server

    artifacts = tmp_path / 'metric-artifacts'
    cfg = make_cfg(tmp_path, metrics={'server_script': SERVER, 'port': _free_port(),
                                      'artifact_root': artifacts, 'startup_timeout': 60.0})

    async with managed_metrics_server(cfg):
        await check_metrics_tools(cfg)                      # the startup check loam runs
        async with MCPToolset(cfg.metrics.client_url()) as server:
            names = {tool.name for tool in await server.list_tools()}
    assert names == METRICS_TOOLS
    assert artifacts.is_dir()      # created before launch, so the server has somewhere to write


@pytest.mark.anyio
async def test_a_server_that_never_becomes_ready_fails_the_campaign_at_startup(tmp_path):
    """Rather than mid-round, where the failure arrives as tool-call text the model has to
    interpret and the campaign quietly proceeds without ever choosing its metrics."""
    from loam.launcher import managed_metrics_server

    not_a_server = tmp_path / 'exits-immediately.py'
    not_a_server.write_text('raise SystemExit(3)\n')
    cfg = make_cfg(tmp_path, metrics={'server_script': not_a_server, 'port': _free_port(),
                                      'startup_timeout': 10.0})

    with pytest.raises(RuntimeError, match='metrics server exited with status 3'):
        async with managed_metrics_server(cfg):
            pass


# --- the shipped example ---------------------------------------------------------------------

def test_the_testbed_campaign_config_loads_and_wires_the_metrics_server():
    """An example that no longer parses is worse than no example: it is read as working wiring.
    This also pins that a local-mode campaign gets the metrics server, which is the point of the
    separate config block."""
    from loam.config import load

    cfg = load(Path(__file__).resolve().parent.parent / 'examples' / 'excitability-class.yaml')

    assert cfg.execution.mode == 'local'
    assert cfg.metrics is not None
    assert cfg.metrics.server_script.resolve() == SERVER.resolve()
    assert metrics_tools(cfg) is not None


def test_the_testbed_campaigns_goal_names_the_confound_the_ranking_will_find():
    """The goal file states the known wrong answer, so a campaign that reports it as a finding is
    not reporting something the objective pretended not to know."""
    goal = (Path(__file__).resolve().parent.parent / 'examples' / 'campaigns'
            / 'excitability-class.md').read_text()

    assert 'rheobase' in goal
    assert 'INDEPENDENT' in goal


def test_the_immune_regulation_campaign_config_loads_from_a_bare_clone():
    """The second shipped campaign. Its library_root is commented out on purpose: enabling it
    needs a checkout beside this repo, and loam refuses a library_root with no reader under it,
    so a config shipped with one set would fail for everyone who cloned only this repo."""
    from loam.config import load

    cfg = load(Path(__file__).resolve().parent.parent / 'examples' / 'immune-regulation.yaml')

    assert cfg.execution.mode == 'local'
    assert cfg.metrics is not None
    assert cfg.metrics.library_root is None, 'a shipped example must load from a bare clone'
    assert metrics_tools(cfg) is not None


@pytest.mark.parametrize('example', ['immune-regulation.yaml', 'excitability-class.yaml'])
def test_a_shipped_example_never_points_jnana_root_at_its_own_state(example):
    """jnana_root goes on sys.path: it is a Jnana CHECKOUT, while the hypothesis pool is written
    under state_dir as jnana.json. Both of these examples first shipped naming a path under
    state_dir, which loads fine and then dies at round 1 with `No module named 'jnana'` -- after
    the metrics server has started, so it reads as a metrics failure. Nothing else catches it:
    loading does not import Jnana, and no test here runs a tournament."""
    import yaml

    raw = yaml.safe_load(
        (Path(__file__).resolve().parent.parent / 'examples' / example).read_text())
    root, state = str(raw['tournament']['jnana_root']), str(raw['state_dir'])

    assert not root.startswith(state), f'jnana_root is under state_dir: {root}'
    assert 'jnana.json' not in root, 'jnana_root is a directory, not the pool file'


def test_the_immune_regulation_goal_names_its_confound_and_demands_a_direction():
    """Two things the objective has to say for the campaign to be checkable: which metric will
    look like the answer without being it, and that 'immune regulation' is directionally
    ambiguous -- agonising a suppressive receptor is the opposite of the goal, not a weak form
    of it."""
    goal = (Path(__file__).resolve().parent.parent / 'examples' / 'campaigns'
            / 'immune-regulation.md').read_text()

    assert 'ipTM' in goal, 'the confound must be named, as rheobase is in the testbed'
    assert 'DIRECTION' in goal
    assert 'INDEPENDENT' in goal
    # Agonism of a clustering receptor is not readable off a one-to-one complex; a goal that
    # does not say so invites a metric set that ranks agonists and antagonists together.
    assert 'CLUSTERING' in goal


# --- the optional literature tool -----------------------------------------------------------

def test_the_literature_tool_is_optional_and_not_a_startup_requirement():
    """Demanding it would stop every campaign that has no paper library, and a campaign can
    reason about metrics without one."""
    from loam.execution import METRICS_OPTIONAL

    assert METRICS_OPTIONAL == {'search_literature'}
    assert not METRICS_OPTIONAL & METRICS_TOOLS
    assert not METRICS_OPTIONAL & MCP_FULL


def test_the_literature_tool_is_named_to_the_agent_only_when_it_exists():
    """Naming a tool the agent has not been given is worse than saying nothing: the model tries
    to call it, the call fails, and the turn is spent. The guidance follows the toolset."""
    from types import SimpleNamespace

    from loam.agents import metrics_guidance

    without = metrics_guidance(SimpleNamespace(library_root=None))
    with_lib = metrics_guidance(SimpleNamespace(library_root=Path('/somewhere')))

    assert 'search_literature' not in without
    assert 'search_literature' in with_lib
    # The always-present pair is named either way, and stays advisory.
    for text in (without, with_lib):
        assert 'check_derivation' in text and 'rank_metrics' in text
        assert 'advisory' in text and 'do not veto' in text


def test_the_literature_tool_is_described_as_a_lead_not_a_citation():
    """A paper the agent has not read is a candidate to check. Describing the return as a
    citation invites a CLAIM that cites something nobody opened."""
    from types import SimpleNamespace

    from loam.agents import metrics_guidance

    text = metrics_guidance(SimpleNamespace(library_root=Path('/somewhere')))

    assert 'not a citation you have read' in text


@pytest.mark.anyio
async def test_a_tool_that_cannot_work_is_not_declared(tmp_path):
    """A declared tool that always fails costs a weak model a whole round to discover, and
    teaches it to distrust the others."""
    pytest.importorskip('fastmcp')
    import fastmcp
    import importlib.util

    spec = importlib.util.spec_from_file_location('cm_srv_opt', SERVER)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    async with fastmcp.Client(mod.create_server(tmp_path)) as client:
        assert {t.name for t in await client.list_tools()} == METRICS_TOOLS

    fake_library = tmp_path / 'library'
    (fake_library / 'src').mkdir(parents=True)
    (fake_library / 'src' / 'campaign_reader.py').write_text('')
    async with fastmcp.Client(
            mod.create_server(tmp_path, library_root=fake_library)) as client:
        assert {t.name for t in await client.list_tools()} == METRICS_TOOLS | {'search_literature'}


@pytest.mark.anyio
async def test_a_library_root_pointing_at_nothing_is_ignored_not_half_offered(tmp_path):
    pytest.importorskip('fastmcp')
    import fastmcp
    import importlib.util

    spec = importlib.util.spec_from_file_location('cm_srv_bad', SERVER)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    async with fastmcp.Client(
            mod.create_server(tmp_path, library_root=tmp_path / 'nope')) as client:
        assert 'search_literature' not in {t.name for t in await client.list_tools()}


def test_a_misconfigured_library_root_is_caught_when_the_config_loads(tmp_path):
    """Silently dropping the tool would leave a campaign reasoning from the model's own recall
    while its config says it is reading papers."""
    from loam.config import load

    config = tmp_path / 'campaign.yaml'
    config.write_text(
        'goal: find it\nstate_dir: state\n'
        f'metrics:\n  url: http://127.0.0.1:8100/mcp\n  library_root: {tmp_path / "absent"}\n'
        'execution:\n  mode: local\n'
        'models:\n' + ''.join(
            f'  {role}:\n    model: test\n'
            for role in ('validator', 'code_generator', 'reviewer', 'reasoner'))
        + 'tournament:\n  jnana_root: j\n  generation:\n    model: test\n'
          '  ranking:\n    model: test\n')

    with pytest.raises(ValueError, match='no src/campaign_reader.py'):
        load(config)
