# ruff: noqa: E402
from hailtop.hail_logging import configure_logging

# configure logging before importing anything else
configure_logging()

import asyncio

from gear.profiling import install_profiler_if_requested

from .driver import async_main

install_profiler_if_requested('auth-driver')

loop = asyncio.new_event_loop()
asyncio.set_event_loop(loop)
loop.run_until_complete(async_main())
