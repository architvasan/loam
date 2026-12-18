"""Lifecycle for the YAML-configured local servers: managed HPC, and the metrics service."""

from __future__ import annotations

import asyncio
import os
import signal
import sys
from contextlib import asynccontextmanager

from .config import Config
from .execution import check_metrics_tools, check_mcp_tools


@asynccontextmanager
async def managed_hpc_server(cfg: Config):
    """Start the configured server, wait for its tools, and shut it down cleanly."""
    deployment = cfg.execution.hpc
    if cfg.execution.mode != 'hpc' or deployment is None:
        yield
        return

    url_host = f'[{deployment.host}]' if ':' in deployment.host else deployment.host
    client_host = '127.0.0.1' if deployment.host in {'0.0.0.0', '::'} else url_host
    cfg.execution.mcp_url = f'http://{client_host}:{deployment.port}/mcp'
    env = os.environ.copy()
    env.update(deployment.environment())
    script_dir = str(deployment.server_script.parent)
    current_pythonpath = env.get('PYTHONPATH')
    env['PYTHONPATH'] = os.pathsep.join(
        part for part in (script_dir, current_pythonpath) if part
    )
    process = await asyncio.create_subprocess_exec(
        sys.executable, str(deployment.server_script), env=env,
    )
    deadline = asyncio.get_running_loop().time() + deployment.startup_timeout
    last_error: Exception | None = None
    try:
        while True:
            if process.returncode is not None:
                raise RuntimeError(
                    f'managed HPC MCP server exited with status {process.returncode} during startup'
                )
            remaining = deadline - asyncio.get_running_loop().time()
            if remaining <= 0:
                raise RuntimeError(
                    f'managed HPC MCP server was not ready at {cfg.execution.mcp_url} '
                    f'within {deployment.startup_timeout:g} seconds: {last_error}'
                ) from last_error
            try:
                await asyncio.wait_for(check_mcp_tools(cfg), timeout=min(1.0, remaining))
                break
            except Exception as exc:
                last_error = exc
            try:
                await asyncio.wait_for(process.wait(), timeout=min(0.5, remaining))
            except TimeoutError:
                pass
        yield
    finally:
        if process.returncode is None:
            process.send_signal(signal.SIGINT)
        await process.wait()


@asynccontextmanager
async def managed_metrics_server(cfg: Config):
    """Start the choose-metrics server if loam owns it, wait for its tools, shut it down cleanly.

    Independent of execution.mode, so a laptop campaign with no cluster still gets the tools --
    that is the point of configuring it separately. Does nothing when `metrics` is unset, or when
    a `url` says somebody else is running it.
    """
    metrics = cfg.metrics
    if metrics is None or metrics.server_script is None:
        yield
        return

    env = os.environ.copy()
    env['CM_MCP_TRANSPORT'] = 'http'
    env['CM_MCP_HOST'] = metrics.host
    env['CM_MCP_PORT'] = str(metrics.port)
    if metrics.library_root is not None:
        env['CM_LIBRARY_ROOT'] = str(metrics.library_root.resolve())
    if metrics.artifact_root is not None:
        root = metrics.artifact_root
        root.mkdir(parents=True, exist_ok=True)
        env['CM_ARTIFACT_ROOT'] = str(root.resolve())
    process = await asyncio.create_subprocess_exec(
        sys.executable, str(metrics.server_script), env=env,
    )
    loop = asyncio.get_running_loop()
    deadline = loop.time() + metrics.startup_timeout
    last_error: Exception | None = None
    try:
        while True:
            if process.returncode is not None:
                raise RuntimeError(
                    f'metrics server exited with status {process.returncode} during startup')
            remaining = deadline - loop.time()
            if remaining <= 0:
                raise RuntimeError(
                    f'metrics server was not ready at {metrics.client_url()} within '
                    f'{metrics.startup_timeout:g} seconds: {last_error}') from last_error
            try:
                await asyncio.wait_for(check_metrics_tools(cfg), timeout=min(1.0, remaining))
                break
            except Exception as exc:
                last_error = exc
            try:
                await asyncio.wait_for(process.wait(), timeout=min(0.5, remaining))
            except TimeoutError:
                pass
        yield
    finally:
        # SIGINT, not SIGKILL: the same reason the HPC server gets one -- a killed server leaves
        # whatever it was holding un-released.
        if process.returncode is None:
            process.send_signal(signal.SIGINT)
        await process.wait()
