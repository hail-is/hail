import asyncio
import copy
import json
import logging
import os
import re
import signal
import traceback
import warnings
from collections import Counter, defaultdict, namedtuple
from contextlib import AsyncExitStack
from functools import wraps
from typing import Any, Awaitable, Callable, Dict, NoReturn, Optional, Set, Tuple

import aiohttp_session
import dictdiffer
import kubernetes_asyncio.client
import kubernetes_asyncio.config
import pandas as pd
import plotly
import plotly.graph_objects as go
import prometheus_client as pc  # type: ignore
from aiohttp import web
from plotly.subplots import make_subplots
from prometheus_async.aio.web import server_stats

from gear import (
    CommonAiohttpAppKeys,
    Database,
    K8sCache,
    SystemPermission,
    Transaction,
    check_csrf_token,
    get_authenticator,
    json_request,
    json_response,
    monitor_endpoints_middleware,
    setup_aiohttp_session,
    transaction,
    version_response,
)
from gear.auth import AIOHTTPHandler, UserData
from gear.clients import get_cloud_async_fs
from gear.profiling import install_profiler_if_requested
from hailtop import __version__, aiotools, httpx, uvloopx
from hailtop.batch_client.globals import ROOT_JOB_GROUP_ID
from hailtop.config import get_deploy_config
from hailtop.hail_logging import AccessLogger
from hailtop.utils import (
    AsyncWorkerPool,
    Notice,
    cost_str,
    dump_all_stacktraces,
    flatten,
    periodically_call,
    time_msecs,
)
from web_common import (
    render_template,
    set_message,
    setup_aiohttp_jinja2,
    setup_common_static_routes,
    web_security_headers,
    web_security_headers_inline_styles,
    web_security_headers_swagger,
)

from ..batch import cancel_job_group_in_db
from ..batch_configuration import (
    BATCH_STORAGE_URI,
    CLOUD,
    DEFAULT_NAMESPACE,
    MACHINE_NAME_PREFIX,
    REFRESH_INTERVAL_IN_SECONDS,
)
from ..billing_reporting import query_billing_projects_with_cost
from ..cloud.driver import get_cloud_driver
from ..cloud.resource_utils import local_ssd_size, possible_cores_from_worker_type, unreserved_worker_data_disk_size_gib
from ..exceptions import BatchUserError
from ..file_store import FileStore
from ..globals import HTTP_CLIENT_MAX_SIZE
from ..inst_coll_config import InstanceCollectionConfigs, PoolConfig
from ..utils import (
    add_metadata_to_request,
    authorization_token,
    json_to_value,
)
from .canceller import Canceller
from .driver import CloudDriver
from .instance import Instance
from .instance_collection import InstanceCollectionManager, JobPrivateInstanceManager, Pool
from .job import LazyHailCredentials, mark_job_complete, mark_job_started

uvloopx.install()

log = logging.getLogger('batch')

log.info(f'REFRESH_INTERVAL_IN_SECONDS {REFRESH_INTERVAL_IN_SECONDS}')

DRIVER_ROOT = os.path.dirname(os.path.abspath(__file__))

routes = web.RouteTableDef()

deploy_config = get_deploy_config()

auth = get_authenticator()

warnings.filterwarnings(
    'ignore',
    ".*Warning: Field or reference 'batch\\..*' of SELECT #. was resolved in SELECT #.",
    module='aiomysql.*',
)


def instance_name_from_request(request):
    instance_name = request.headers.get('X-Hail-Instance-Name')
    if instance_name is None:
        raise ValueError(f'request is missing required header X-Hail-Instance-Name: {request}')
    return instance_name


def instance_from_request(request):
    instance_name = instance_name_from_request(request)
    inst_coll_manager: InstanceCollectionManager = request.app['driver'].inst_coll_manager
    return inst_coll_manager.get_instance(instance_name)


# Old workers use the Authorization header for their identity token
# but that can conflict with bearer tokens used when the driver is behind another
# auth mechanism
def instance_token(request):
    return request.headers.get('X-Hail-Instance-Token') or authorization_token(request)


def batch_only(fun: AIOHTTPHandler):
    @wraps(fun)
    @auth.authenticated_users_only()
    async def wrapped(request: web.Request, userdata: UserData):
        if userdata['username'] != 'batch':
            raise web.HTTPUnauthorized()
        return await fun(request)

    return wrapped


def activating_instances_only(fun: Callable[[web.Request, Instance], Awaitable[web.StreamResponse]]) -> AIOHTTPHandler:
    @wraps(fun)
    async def wrapped(request):
        instance = instance_from_request(request)
        if not instance:
            instance_name = instance_name_from_request(request)
            log.info(f'instance {instance_name} not found')
            raise web.HTTPUnauthorized()

        if instance.state != 'pending':
            log.info(f'instance {instance.name} not pending')
            raise web.HTTPUnauthorized()

        activation_token = instance_token(request)
        if not activation_token:
            log.info(f'activation token not found for instance {instance.name}')
            raise web.HTTPUnauthorized()

        db = request.app['db']
        record = await db.select_and_fetchone(
            'SELECT state FROM instances WHERE name = %s AND activation_token = %s;', (instance.name, activation_token)
        )
        if not record:
            log.info(f'instance {instance.name}, activation token not found in database')
            raise web.HTTPUnauthorized()

        return await fun(request, instance)

    return wrapped


def active_instances_only(fun: Callable[[web.Request, Instance], Awaitable[web.StreamResponse]]) -> AIOHTTPHandler:
    @wraps(fun)
    async def wrapped(request):
        instance = instance_from_request(request)
        if not instance:
            instance_name = instance_name_from_request(request)
            log.info(f'instance not found {instance_name}')
            raise web.HTTPUnauthorized()

        if instance.state != 'active':
            log.info(f'instance not active {instance.name}')
            raise web.HTTPUnauthorized()

        token = instance_token(request)
        if not token:
            log.info(f'token not found for instance {instance.name}')
            raise web.HTTPUnauthorized()

        inst_coll_manager: InstanceCollectionManager = request.app['driver'].inst_coll_manager
        retrieved_token: str = await inst_coll_manager.name_token_cache.lookup(instance.name)
        if token != retrieved_token:
            log.info('authorization token does not match')
            raise web.HTTPUnauthorized()

        await instance.mark_healthy()

        return await fun(request, instance)

    return wrapped


_Pagination = namedtuple('_Pagination', ['offset', 'limit'])


def _parse_pagination(request: web.Request) -> _Pagination:
    try:
        offset = int(request.rel_url.query.get('offset', 0))
        if offset < 0:
            raise ValueError
    except ValueError as exc:
        raise web.HTTPBadRequest(reason='offset must be a non-negative integer') from exc
    limit_str = request.rel_url.query.get('limit')
    if limit_str is not None:
        try:
            limit = int(limit_str)
            if limit <= 0:
                raise ValueError
        except ValueError as exc:
            raise web.HTTPBadRequest(reason='limit must be a positive integer') from exc
    else:
        limit = None
    return _Pagination(offset=offset, limit=limit)


def _apply_pagination(items: list, offset: int, limit: Optional[int]) -> dict:
    total = len(items)
    page = items[offset : offset + limit] if limit is not None else items[offset:]
    more = limit is not None and offset + limit < total
    return {'items': page, 'total_count': total, 'current_offset': offset, 'more': more}


def _log_config_changes(who: str, target: str, before: dict, after: dict) -> None:
    all_keys = before.keys() | after.keys()
    changes = [(k, before.get(k), after.get(k)) for k in all_keys if before.get(k) != after.get(k)]
    if changes:
        changes_str = ', '.join(f'{k}: {old!r} -> {new!r}' for k, old, new in sorted(changes))
        log.info(f'{who} updated {target}: {changes_str}')
    else:
        log.info(f'{who} updated {target}: no changes')


def _validate_pool_config_dict(config: dict, cloud: str, worker_type: str) -> None:
    boot = config['boot_disk_size_gb']
    if not isinstance(boot, int) or boot < 10:
        raise web.HTTPBadRequest(reason='boot_disk_size_gb must be an integer >= 10')
    if cloud == 'azure' and boot != 30:
        raise web.HTTPBadRequest(reason='boot_disk_size_gb must be 30 on Azure')

    local_ssd = config['worker_local_ssd_data_disk']
    if not isinstance(local_ssd, bool):
        raise web.HTTPBadRequest(reason='worker_local_ssd_data_disk must be a boolean')
    ext_ssd = config['worker_external_ssd_data_disk_size_gb']
    if not isinstance(ext_ssd, int) or ext_ssd < 0:
        raise web.HTTPBadRequest(reason='worker_external_ssd_data_disk_size_gb must be a non-negative integer')
    if not local_ssd and ext_ssd == 0:
        raise web.HTTPBadRequest(
            reason='worker must use a local SSD or worker_external_ssd_data_disk_size_gb must be non-zero'
        )
    if local_ssd and ext_ssd > 0:
        raise web.HTTPBadRequest(
            reason='worker cannot both use local SSD and have a non-zero worker_external_ssd_data_disk_size_gb'
        )

    possible_cores = []
    for cores in possible_cores_from_worker_type(cloud, worker_type):
        if not local_ssd:
            possible_cores.append(cores)
        elif unreserved_worker_data_disk_size_gib(local_ssd_size(cloud, worker_type, cores), cores) >= 0:
            possible_cores.append(cores)

    worker_cores = config['worker_cores']
    if worker_cores not in possible_cores:
        raise web.HTTPBadRequest(reason=f'worker_cores must be one of {possible_cores}')
    standing_worker_cores = config['standing_worker_cores']
    if standing_worker_cores not in possible_cores:
        raise web.HTTPBadRequest(reason=f'standing_worker_cores must be one of {possible_cores}')

    if not local_ssd:
        if unreserved_worker_data_disk_size_gib(ext_ssd, worker_cores) < 0:
            min_disk = ext_ssd - unreserved_worker_data_disk_size_gib(ext_ssd, worker_cores)
            raise web.HTTPBadRequest(reason=f'worker_external_ssd_data_disk_size_gb must be at least {min_disk} GB')

    max_i = config['max_instances']
    max_live = config['max_live_instances']
    min_i = config['min_instances']
    if not isinstance(max_i, int) or max_i < 0:
        raise web.HTTPBadRequest(reason='max_instances must be a non-negative integer')
    if not isinstance(max_live, int) or not 0 <= max_live <= max_i:
        raise web.HTTPBadRequest(reason=f'max_live_instances must be a non-negative integer <= max_instances ({max_i})')
    if not isinstance(min_i, int) or not 0 <= min_i <= max_live:
        raise web.HTTPBadRequest(
            reason=f'min_instances must be a non-negative integer <= max_live_instances ({max_live})'
        )

    for field in (
        'max_new_instances_per_autoscaler_loop',
        'autoscaler_loop_period_secs',
        'worker_max_idle_time_secs',
        'standing_worker_max_idle_time_secs',
        'job_queue_scheduling_window_secs',
    ):
        v = config[field]
        if not isinstance(v, int) or v <= 0:
            raise web.HTTPBadRequest(reason=f'{field} must be a positive integer')


def _validate_jpim_config_dict(config: dict, cloud: str) -> None:
    boot = config['boot_disk_size_gb']
    if not isinstance(boot, int) or boot < 10:
        raise web.HTTPBadRequest(reason='boot_disk_size_gb must be an integer >= 10')
    if cloud == 'azure' and boot != 30:
        raise web.HTTPBadRequest(reason='boot_disk_size_gb must be 30 on Azure')
    for field in (
        'max_instances',
        'max_live_instances',
        'max_new_instances_per_autoscaler_loop',
        'autoscaler_loop_period_secs',
        'worker_max_idle_time_secs',
    ):
        v = config[field]
        if not isinstance(v, int) or v <= 0:
            raise web.HTTPBadRequest(reason=f'{field} must be a positive integer')
    if config['max_live_instances'] > config['max_instances']:
        raise web.HTTPBadRequest(reason='max_live_instances must be <= max_instances')


def _inst_coll_summary(ic) -> dict:
    stats = ic.current_worker_version_stats
    return {
        'name': ic.name,
        'all_versions_instances_by_state': dict(ic.all_versions_instances_by_state),
        'all_versions_cores_mcpu_by_state': dict(ic.all_versions_cores_mcpu_by_state),
        'max_live_instances': ic.max_live_instances,
        'max_instances': ic.max_instances,
        'schedulable_free_cores_mcpu': stats.active_schedulable_free_cores_mcpu,
        'schedulable_cores_mcpu': stats.cores_mcpu_by_state['active'],
        'instances_by_machine_type': dict(Counter(i.machine_type for i in ic.name_instance.values())),
        'instances_by_location': dict(Counter(i.location for i in ic.name_instance.values())),
    }


def _instance_to_dict(instance: 'Instance') -> dict:
    return {
        'name': instance.name,
        'inst_coll_name': instance.inst_coll.name,
        'location': instance.location,
        'version': instance.version,
        'state': instance.state,
        'machine_type': instance.machine_type,
        'free_cores_mcpu': instance.free_cores_mcpu,
        'cores_mcpu': instance.cores_mcpu,
        'failed_request_count': instance.failed_request_count,
        'time_created_ms': instance.time_created,
        'last_updated_ms': instance.last_updated,
    }


async def _set_frozen(app: web.Application, db: Database, freeze: bool) -> dict:
    await db.execute_update('UPDATE globals SET frozen = %s;', (1 if freeze else 0,))
    app['frozen'] = freeze
    return {'frozen': freeze}


async def _update_feature_flags(app: web.Application, db: Database, updates: dict) -> dict:
    await db.execute_update(
        '''
UPDATE feature_flags
SET compact_billing_tables = COALESCE(%s, compact_billing_tables),
    oms_agent = COALESCE(%s, oms_agent),
    dockerhub_proxy = COALESCE(%s, dockerhub_proxy);
''',
        (updates.get('compact_billing_tables'), updates.get('oms_agent'), updates.get('dockerhub_proxy')),
    )
    row = await db.select_and_fetchone('SELECT * FROM feature_flags')
    app['feature_flags'] = row
    return dict(row)


@routes.get('/healthcheck')
async def get_healthcheck(_) -> web.Response:
    return web.Response()


@routes.get('/api/v1alpha/version')
@auth.maybe_authenticated_user
async def get_version(_, userdata: Optional[UserData]) -> web.Response:
    return version_response(userdata)


@routes.get('/swagger')
@web_security_headers_swagger
async def get_swagger(request: web.Request) -> web.Response:
    page_context = {'service': 'batch-driver', 'base_path': deploy_config.base_path('batch-driver')}
    return await render_template('batch-driver', request, None, 'swagger/index.html', page_context)


@routes.get('/openapi.yaml')
@web_security_headers
async def get_openapi(request: web.Request) -> web.Response:
    page_context = {'base_path': deploy_config.base_path('batch-driver'), 'spec_version': __version__}
    return await render_template('batch-driver', request, None, 'openapi.yaml', page_context)


@routes.get('/check_invariants')
@auth.authenticated_users_with_permission(SystemPermission.READ_DEPLOYED_SYSTEM_STATE)
async def get_check_invariants(request: web.Request, _) -> web.Response:
    db: Database = request.app['db']
    incremental_result, resource_agg_result = await asyncio.gather(
        check_incremental(db), check_resource_aggregation(db), return_exceptions=True
    )
    return json_response({
        'check_incremental_error': '\n'.join(
            traceback.format_exception(None, incremental_result, incremental_result.__traceback__)
        )
        if incremental_result
        else None,
        'check_resource_aggregation_error': '\n'.join(
            traceback.format_exception(None, resource_agg_result, resource_agg_result.__traceback__)
        )
        if resource_agg_result
        else None,
    })


@routes.get('/api/v1alpha/driver')
@auth.authenticated_users_with_permission(SystemPermission.READ_DEPLOYED_SYSTEM_STATE)
async def api_get_driver(request: web.Request, _) -> web.Response:
    app = request.app
    db: Database = app['db']
    inst_coll_manager: InstanceCollectionManager = app['driver'].inst_coll_manager
    jpim: JobPrivateInstanceManager = app['driver'].job_private_inst_manager

    ready_cores = await db.select_and_fetchone("""
SELECT CAST(COALESCE(SUM(ready_cores_mcpu), 0) AS SIGNED) AS ready_cores_mcpu
FROM user_inst_coll_resources;
""")

    return json_response({
        'instance_id': app['instance_id'],
        'frozen': app['frozen'],
        'ready_cores_mcpu': ready_cores['ready_cores_mcpu'],
        'feature_flags': dict(app['feature_flags']),
        'pools': [_inst_coll_summary(p) for p in inst_coll_manager.pools.values()],
        'jpim': _inst_coll_summary(jpim),
        'global_stats': {
            'n_instances_by_state': dict(inst_coll_manager.global_n_instances_by_state),
            'cores_mcpu_by_state': dict(inst_coll_manager.global_cores_mcpu_by_state),
            'schedulable_free_cores_mcpu': inst_coll_manager.global_schedulable_free_cores_mcpu,
            'schedulable_cores_mcpu': inst_coll_manager.global_schedulable_cores_mcpu,
        },
    })


@routes.patch('/api/v1alpha/driver')
@auth.authenticated_users_with_permission(SystemPermission.UPDATE_DEPLOYED_SYSTEM_STATE)
async def api_patch_driver(request: web.Request, userdata: UserData) -> web.Response:
    body = await request.json()
    if not isinstance(body, dict):
        raise web.HTTPBadRequest(reason='request body must be a JSON object')
    unknown = set(body) - {'frozen'}
    if unknown:
        raise web.HTTPBadRequest(reason=f'unknown or read-only fields: {sorted(unknown)}')
    if 'frozen' in body:
        if not isinstance(body['frozen'], bool):
            raise web.HTTPBadRequest(reason='frozen must be a boolean')
        before = request.app['frozen']
        result = await _set_frozen(request.app, request.app['db'], body['frozen'])
        _log_config_changes(userdata['username'], 'driver', {'frozen': before}, result)
    return json_response({'frozen': request.app['frozen']})


@routes.get('/api/v1alpha/feature_flags')
@auth.authenticated_users_with_permission(SystemPermission.READ_DEPLOYED_SYSTEM_STATE)
async def api_get_feature_flags(request: web.Request, _) -> web.Response:
    return json_response(dict(request.app['feature_flags']))


@routes.patch('/api/v1alpha/feature_flags')
@auth.authenticated_users_with_permission(SystemPermission.UPDATE_DEPLOYED_SYSTEM_STATE)
async def api_patch_feature_flags(request: web.Request, userdata: UserData) -> web.Response:
    body = await request.json()
    if not isinstance(body, dict):
        raise web.HTTPBadRequest(reason='request body must be a JSON object')
    known_flags = {'compact_billing_tables', 'oms_agent', 'dockerhub_proxy'}
    for k, v in body.items():
        if k in known_flags and not isinstance(v, bool):
            raise web.HTTPBadRequest(reason=f'{k} must be a boolean')
        if k not in known_flags:
            raise web.HTTPBadRequest(reason=f'unknown feature flag: {k}')
    updates = {k: v for k, v in body.items() if k in known_flags}
    before = dict(request.app['feature_flags'])
    result = await _update_feature_flags(request.app, request.app['db'], updates)
    _log_config_changes(userdata['username'], 'feature_flags', before, result)
    return json_response(result)


@routes.get('/api/v1alpha/inst_coll/pool/{pool}')
@auth.authenticated_users_with_permission(SystemPermission.READ_DEPLOYED_SYSTEM_STATE)
async def api_get_pool(request: web.Request, _) -> web.Response:
    inst_coll_manager: InstanceCollectionManager = request.app['driver'].inst_coll_manager
    pool_name = request.match_info['pool']
    pool = inst_coll_manager.get_inst_coll(pool_name)
    if not isinstance(pool, Pool):
        raise web.HTTPNotFound()
    return json_response(await _pool_json(pool))


@routes.get('/api/v1alpha/inst_coll/pool/{pool}/instances')
@auth.authenticated_users_with_permission(SystemPermission.READ_DEPLOYED_SYSTEM_STATE)
async def api_get_pool_instances(request: web.Request, _) -> web.Response:
    inst_coll_manager: InstanceCollectionManager = request.app['driver'].inst_coll_manager
    pool_name = request.match_info['pool']
    pool = inst_coll_manager.get_inst_coll(pool_name)
    if not isinstance(pool, Pool):
        raise web.HTTPNotFound()
    offset, limit = _parse_pagination(request)
    all_instances = [_instance_to_dict(i) for i in pool.name_instance.values()]
    return json_response(_apply_pagination(all_instances, offset, limit))


@routes.get('/api/v1alpha/inst_coll/jpim')
@auth.authenticated_users_with_permission(SystemPermission.READ_DEPLOYED_SYSTEM_STATE)
async def api_get_jpim(request: web.Request, _) -> web.Response:
    jpim: JobPrivateInstanceManager = request.app['driver'].job_private_inst_manager
    return json_response(await _jpim_json(jpim))


@routes.get('/api/v1alpha/inst_coll/jpim/instances')
@auth.authenticated_users_with_permission(SystemPermission.READ_DEPLOYED_SYSTEM_STATE)
async def api_get_jpim_instances(request: web.Request, _) -> web.Response:
    jpim: JobPrivateInstanceManager = request.app['driver'].job_private_inst_manager
    offset, limit = _parse_pagination(request)
    all_instances = [_instance_to_dict(i) for i in jpim.name_instance.values()]
    return json_response(_apply_pagination(all_instances, offset, limit))


@routes.get('/api/v1alpha/user_resources')
@auth.authenticated_users_with_permission(SystemPermission.READ_DEPLOYED_SYSTEM_STATE)
async def api_get_user_resources(request: web.Request, _) -> web.Response:
    return json_response(await _fetch_global_user_resources(request.app['db']))


@routes.patch('/api/v1alpha/inst_coll/pool/{pool}')
@auth.authenticated_users_with_permission(SystemPermission.UPDATE_DEPLOYED_SYSTEM_STATE)
async def api_patch_pool(request: web.Request, userdata: UserData) -> web.Response:
    inst_coll_manager: InstanceCollectionManager = request.app['driver'].inst_coll_manager
    pool_name = request.match_info['pool']
    pool = inst_coll_manager.get_inst_coll(pool_name)
    if not isinstance(pool, Pool):
        raise web.HTTPNotFound()

    body = await request.json()
    if not isinstance(body, dict):
        raise web.HTTPBadRequest(reason='request body must be a JSON object')
    writable = {
        'boot_disk_size_gb',
        'worker_local_ssd_data_disk',
        'worker_external_ssd_data_disk_size_gb',
        'worker_cores',
        'standing_worker_cores',
        'min_instances',
        'max_instances',
        'max_live_instances',
        'max_new_instances_per_autoscaler_loop',
        'autoscaler_loop_period_secs',
        'worker_max_idle_time_secs',
        'standing_worker_max_idle_time_secs',
        'job_queue_scheduling_window_secs',
    }
    unknown = set(body) - writable
    if unknown:
        raise web.HTTPBadRequest(reason=f'unknown or read-only fields: {sorted(unknown)}')

    before = pool.config()
    merged = {**before, **{k: v for k, v in body.items() if k in writable}}

    _validate_pool_config_dict(merged, pool.cloud, pool.worker_type)

    proposed = PoolConfig(
        name=pool_name,
        cloud=pool.cloud,
        worker_type=pool.worker_type,
        worker_cores=merged['worker_cores'],
        worker_local_ssd_data_disk=merged['worker_local_ssd_data_disk'],
        worker_external_ssd_data_disk_size_gb=merged['worker_external_ssd_data_disk_size_gb'],
        standing_worker_cores=merged['standing_worker_cores'],
        boot_disk_size_gb=merged['boot_disk_size_gb'],
        min_instances=merged['min_instances'],
        max_instances=merged['max_instances'],
        max_live_instances=merged['max_live_instances'],
        preemptible=pool.preemptible,
        max_new_instances_per_autoscaler_loop=merged['max_new_instances_per_autoscaler_loop'],
        autoscaler_loop_period_secs=merged['autoscaler_loop_period_secs'],
        worker_max_idle_time_secs=merged['worker_max_idle_time_secs'],
        standing_worker_max_idle_time_secs=merged['standing_worker_max_idle_time_secs'],
        job_queue_scheduling_window_secs=merged['job_queue_scheduling_window_secs'],
    )
    await proposed.update_database(request.app['db'])
    pool.configure(proposed)

    after = pool.config()
    _log_config_changes(userdata['username'], f'pool/{pool_name}', before, after)
    return json_response(await _pool_json(pool))


@routes.patch('/api/v1alpha/inst_coll/jpim')
@auth.authenticated_users_with_permission(SystemPermission.UPDATE_DEPLOYED_SYSTEM_STATE)
async def api_patch_jpim(request: web.Request, userdata: UserData) -> web.Response:
    jpim: JobPrivateInstanceManager = request.app['driver'].job_private_inst_manager
    body = await request.json()
    if not isinstance(body, dict):
        raise web.HTTPBadRequest(reason='request body must be a JSON object')
    writable = {
        'boot_disk_size_gb',
        'max_instances',
        'max_live_instances',
        'max_new_instances_per_autoscaler_loop',
        'autoscaler_loop_period_secs',
        'worker_max_idle_time_secs',
    }
    unknown = set(body) - writable
    if unknown:
        raise web.HTTPBadRequest(reason=f'unknown or read-only fields: {sorted(unknown)}')

    before = jpim.config()
    merged = {**before, **{k: v for k, v in body.items() if k in writable}}

    _validate_jpim_config_dict(merged, jpim.cloud)

    await jpim.configure(
        boot_disk_size_gb=merged['boot_disk_size_gb'],
        max_instances=merged['max_instances'],
        max_live_instances=merged['max_live_instances'],
        max_new_instances_per_autoscaler_loop=merged['max_new_instances_per_autoscaler_loop'],
        autoscaler_loop_period_secs=merged['autoscaler_loop_period_secs'],
        worker_max_idle_time_secs=merged['worker_max_idle_time_secs'],
    )

    _log_config_changes(userdata['username'], 'jpim', before, jpim.config())
    return json_response(await _jpim_json(jpim))


@routes.patch('/api/v1alpha/batches/{user}/{batch_id}/update')
@batch_only
@add_metadata_to_request
async def update_batch(request):
    db = request.app['db']

    user = request.match_info['user']
    batch_id = int(request.match_info['batch_id'])

    record = await db.select_and_fetchone(
        """
SELECT state FROM batches WHERE user = %s AND id = %s;
""",
        (user, batch_id),
    )
    if not record:
        raise web.HTTPNotFound()

    request.app['scheduler_state_changed'].notify()

    return web.Response()


def set_cancel_state_changed(app):
    app['cancel_running_state_changed'].set()
    app['cancel_creating_state_changed'].set()
    app['cancel_ready_state_changed'].set()


@routes.post('/api/v1alpha/batches/cancel')
@batch_only
async def cancel_batch(request):
    set_cancel_state_changed(request.app)
    return web.Response()


@routes.post('/api/v1alpha/batches/delete')
@batch_only
async def delete_batch(request):
    set_cancel_state_changed(request.app)
    return web.Response()


async def activate_instance_1(request, instance):
    body = await json_request(request)
    ip_address = body['ip_address']

    log.info(f'activating {instance}')
    timestamp = time_msecs()
    token = await instance.activate(ip_address, timestamp)
    await instance.mark_healthy()

    return json_response({'token': token})


@routes.post('/api/v1alpha/instances/activate')
@activating_instances_only
@add_metadata_to_request
async def activate_instance(request, instance):
    return await asyncio.shield(activate_instance_1(request, instance))


async def deactivate_instance_1(instance):
    log.info(f'deactivating {instance}')
    await instance.deactivate('deactivated')
    await instance.mark_healthy()


@routes.post('/api/v1alpha/instances/deactivate')
@active_instances_only
@add_metadata_to_request
async def deactivate_instance(_, instance: Instance) -> web.Response:
    await asyncio.shield(deactivate_instance_1(instance))
    return web.Response()


@routes.get('/api/v1alpha/gcp_quotas')
@auth.authenticated_users_with_permission(SystemPermission.READ_DEPLOYED_SYSTEM_STATE)
async def api_get_gcp_quotas(request: web.Request, _) -> web.Response:
    if CLOUD != 'gcp':
        raise web.HTTPNotFound(reason='quotas are only available on GCP')
    data = request.app['driver'].get_quotas()
    if not data:
        raise web.HTTPServiceUnavailable(reason='quota data not yet available')
    return json_response({
        region: {q['metric']: {'limit': q['limit'], 'usage': q['usage']} for q in info['quotas']}
        for region, info in data.items()
    })


@routes.get('/api/v1alpha/instances/{instance_name}')
@auth.authenticated_users_with_permission(SystemPermission.READ_DEPLOYED_SYSTEM_STATE)
async def api_get_instance(request: web.Request, _) -> web.Response:
    instance_name = request.match_info['instance_name']
    inst_coll_manager: InstanceCollectionManager = request.app['driver'].inst_coll_manager
    instance = inst_coll_manager.get_instance(instance_name)
    if instance is None:
        raise web.HTTPNotFound()
    return json_response(_instance_to_dict(instance))


@routes.delete('/api/v1alpha/instances/{instance_name}')
@auth.authenticated_users_with_permission(SystemPermission.UPDATE_DEPLOYED_SYSTEM_STATE)
async def api_delete_instance(request: web.Request, _) -> web.Response:
    instance_name = request.match_info['instance_name']
    inst_coll_manager: InstanceCollectionManager = request.app['driver'].inst_coll_manager
    instance = inst_coll_manager.get_instance(instance_name)
    if instance is None:
        raise web.HTTPNotFound()
    if instance.state != 'active':
        raise web.HTTPConflict(reason=f'instance is {instance.state}, not active')
    await asyncio.shield(instance.kill())
    return web.Response()


@routes.post('/instances/{instance_name}/kill')
@auth.authenticated_users_with_permission(SystemPermission.UPDATE_DEPLOYED_SYSTEM_STATE)
async def kill_instance(request: web.Request, _) -> NoReturn:
    instance_name = request.match_info['instance_name']

    inst_coll_manager: InstanceCollectionManager = request.app['driver'].inst_coll_manager
    instance = inst_coll_manager.get_instance(instance_name)

    if instance is None:
        raise web.HTTPNotFound()

    session = await aiohttp_session.get_session(request)
    if instance.state == 'active':
        await asyncio.shield(instance.kill())
        set_message(session, f'Killed instance {instance_name}', 'info')
    else:
        set_message(session, 'Cannot kill a non-active instance', 'error')

    pool_name = instance.inst_coll.name
    pool_url_path = f'/inst_coll/pool/{pool_name}'
    raise web.HTTPFound(deploy_config.external_url('batch-driver', pool_url_path))


async def job_complete_1(request, instance):
    body = await json_request(request)
    job_status = body['status']
    marked_job_started = body.get('marked_job_started', False)

    batch_id = job_status['batch_id']
    job_id = job_status['job_id']
    attempt_id = job_status['attempt_id']
    job_group_id = job_status.get('job_group_id', ROOT_JOB_GROUP_ID)

    request['batch_telemetry']['batch_id'] = str(batch_id)
    request['batch_telemetry']['job_id'] = str(job_id)

    state = job_status['state']
    if state == 'succeeded':
        new_state = 'Success'
    elif state == 'error':
        new_state = 'Error'
    else:
        assert state == 'failed', state
        new_state = 'Failed'

    start_time = job_status['start_time']
    end_time = job_status['end_time']
    status = job_status['status']
    resources = job_status.get('resources')

    await mark_job_complete(
        request.app,
        batch_id,
        job_id,
        attempt_id,
        job_group_id,
        instance.name,
        new_state,
        status,
        start_time,
        end_time,
        'completed',
        resources,
        marked_job_started=marked_job_started,
    )

    await instance.mark_healthy()

    return web.Response()


@routes.post('/api/v1alpha/instances/job_complete')
@active_instances_only
@add_metadata_to_request
async def job_complete(request, instance):
    return await asyncio.shield(job_complete_1(request, instance))


async def job_started_1(request, instance):
    body = await json_request(request)
    job_status = body['status']

    batch_id = job_status['batch_id']
    job_id = job_status['job_id']
    attempt_id = job_status['attempt_id']
    start_time = job_status['start_time']
    resources = job_status.get('resources')

    request['batch_telemetry']['batch_id'] = str(batch_id)
    request['batch_telemetry']['job_id'] = str(job_id)

    await mark_job_started(request.app, batch_id, job_id, attempt_id, instance, start_time, resources)

    await instance.mark_healthy()

    return web.Response()


@routes.post('/api/v1alpha/instances/job_started')
@active_instances_only
@add_metadata_to_request
async def job_started(request, instance):
    return await asyncio.shield(job_started_1(request, instance))


async def billing_update_1(request, instance):
    db: Database = request.app['db']

    body = await json_request(request)
    update_timestamp = body['timestamp']
    running_attempts = body['attempts']

    if running_attempts:
        where_attempt_query = []
        where_attempt_args = []
        for attempt in running_attempts:
            where_attempt_query.append('(batch_id = %s AND job_id = %s AND attempt_id = %s)')
            where_attempt_args.append([attempt['batch_id'], attempt['job_id'], attempt['attempt_id']])

        where_query = f'WHERE {" OR ".join(where_attempt_query)}'
        where_args = [update_timestamp, *flatten(where_attempt_args)]

        await db.execute_update(
            f"""
UPDATE attempts
SET rollup_time = %s
{where_query};
""",
            where_args,
        )

    await instance.mark_healthy()

    return web.Response()


@routes.post('/api/v1alpha/billing_update')
@active_instances_only
@add_metadata_to_request
async def billing_update(request, instance):
    return await asyncio.shield(billing_update_1(request, instance))


async def _pool_json(pool: Pool) -> dict:
    user_resources = await pool.scheduler.compute_fair_share()
    sorted_user_resources = sorted(
        user_resources.values(),
        key=lambda r: r['ready_cores_mcpu'] + r['running_cores_mcpu'],
        reverse=True,
    )
    return {
        **pool.config(),
        'status': _inst_coll_summary(pool),
        'user_resources': sorted_user_resources,
        'scheduler': {
            'exceeded_shares_rate': pool.scheduler.exceeded_shares_counter.rate(),
        },
        'autoscaler': {
            'healthy_instance_count': len(pool.healthy_instances_by_free_cores),
            'live_free_cores_mcpu_by_region': dict(pool.current_worker_version_stats.live_free_cores_mcpu_by_region),
        },
    }


async def _jpim_json(jpim: JobPrivateInstanceManager) -> dict:
    user_resources = await jpim.compute_fair_share()
    sorted_user_resources = sorted(
        user_resources.values(),
        key=lambda r: r['n_ready_jobs'] + r['n_creating_jobs'] + r['n_running_jobs'],
        reverse=True,
    )
    return {
        **jpim.config(),
        'status': _inst_coll_summary(jpim),
        'user_resources': sorted_user_resources,
    }


async def _fetch_global_user_resources(db: Database) -> list:
    records = db.execute_and_fetchall("""
SELECT user,
  CAST(COALESCE(SUM(n_ready_jobs), 0) AS SIGNED) AS n_ready_jobs,
  CAST(COALESCE(SUM(ready_cores_mcpu), 0) AS SIGNED) AS ready_cores_mcpu,
  CAST(COALESCE(SUM(n_running_jobs), 0) AS SIGNED) AS n_running_jobs,
  CAST(COALESCE(SUM(running_cores_mcpu), 0) AS SIGNED) AS running_cores_mcpu
FROM user_inst_coll_resources
GROUP BY user
HAVING n_ready_jobs + n_running_jobs > 0;
""")
    return sorted(
        [record async for record in records],
        key=lambda r: r['ready_cores_mcpu'] + r['running_cores_mcpu'],
        reverse=True,
    )


@routes.get('/')
@routes.get('')
@web_security_headers_inline_styles
@auth.authenticated_users_with_permission(SystemPermission.READ_DEPLOYED_SYSTEM_STATE)
async def get_index(request, userdata):
    if request.cookies.get('hail_react_ui_trial') == '1':
        return await render_template(
            'batch-driver',
            request,
            userdata,
            'index_react.html',
            {'use_tailwind': True},
        )

    app = request.app
    db: Database = app['db']
    inst_coll_manager: InstanceCollectionManager = app['driver'].inst_coll_manager
    jpim: JobPrivateInstanceManager = app['driver'].job_private_inst_manager

    ready_cores = await db.select_and_fetchone("""
SELECT CAST(COALESCE(SUM(ready_cores_mcpu), 0) AS SIGNED) AS ready_cores_mcpu
FROM user_inst_coll_resources;
""")
    ready_cores_mcpu = ready_cores['ready_cores_mcpu']

    page_context = {
        'pools': inst_coll_manager.pools.values(),
        'jpim': jpim,
        'instance_id': app['instance_id'],
        'global_total_n_instances': inst_coll_manager.global_total_n_instances,
        'global_total_cores_mcpu': inst_coll_manager.global_total_cores_mcpu,
        'global_live_n_instances': inst_coll_manager.global_live_n_instances,
        'global_live_cores_mcpu': inst_coll_manager.global_live_cores_mcpu,
        'global_n_instances_by_state': inst_coll_manager.global_n_instances_by_state,
        'global_cores_mcpu_by_state': inst_coll_manager.global_cores_mcpu_by_state,
        'global_schedulable_n_instances': inst_coll_manager.global_schedulable_n_instances,
        'global_schedulable_cores_mcpu': inst_coll_manager.global_schedulable_cores_mcpu,
        'global_schedulable_free_cores_mcpu': inst_coll_manager.global_schedulable_free_cores_mcpu,
        'instances': inst_coll_manager.name_instance.values(),
        'ready_cores_mcpu': ready_cores_mcpu,
        'frozen': app['frozen'],
        'feature_flags': app['feature_flags'],
    }
    return await render_template('batch-driver', request, userdata, 'index.html', page_context)


@routes.get('/quotas')
@web_security_headers_inline_styles
@auth.authenticated_users_with_permission(SystemPermission.READ_DEPLOYED_SYSTEM_STATE)
async def get_quotas(request, userdata):
    if CLOUD != 'gcp':
        return await render_template('batch-driver', request, userdata, 'quotas.html', {"plot_json": None})

    data = request.app['driver'].get_quotas()

    regions = list(data.keys())
    new_data = []
    for region in regions:
        region_data = {'region': region}
        quotas_region_data = data[region]['quotas']
        for quota in quotas_region_data:
            if quota['metric'] in ['PREEMPTIBLE_CPUS', 'CPUS', 'SSD_TOTAL_GB', 'LOCAL_SSD_TOTAL_GB', 'DISKS_TOTAL_GB']:
                region_data.update({quota['metric']: {'limit': quota['limit'], 'usage': quota['usage']}})
        new_data.append(region_data)

    df = pd.DataFrame(new_data).set_index("region")

    fig = make_subplots(
        rows=len(df),
        cols=len(df.columns),
        specs=[[{"type": "indicator"} for _ in df.columns] for _ in df.index],
    )
    for r, (region, row) in enumerate(df.iterrows()):
        for c, measure in enumerate(row):
            fig.add_trace(
                go.Indicator(
                    mode="gauge+number",
                    value=measure['usage'],
                    title={"text": f"{region}--{df.columns[c]}"},
                    title_font_size=15,
                    gauge={
                        'axis': {
                            'range': [None, measure['limit']],
                            'tickwidth': 1,
                            'tickcolor': "darkblue",
                        },
                        'bar': {'color': "darkblue"},
                        'bgcolor': "white",
                        'borderwidth': 2,
                        'bordercolor': "gray",
                        'threshold': {
                            'line': {'color': "red", 'width': 4},
                            'thickness': 0.75,
                            'value': measure['limit'],
                        },
                    },
                ),
                row=r + 1,
                col=c + 1,
            )

    fig.update_layout(
        paper_bgcolor="lavender",
        font={'color': "darkblue", 'family': "Arial"},
        margin={"l": 0, "r": 0, "t": 50, "b": 20},
        height=1150,
        width=2200,
        autosize=True,
        title_font_size=40,
        title_x=0.5,
    )

    plot_json = json.dumps(fig, cls=plotly.utils.PlotlyJSONEncoder)
    return await render_template('batch-driver', request, userdata, 'quotas.html', {"plot_json": plot_json})


class ConfigError(Exception):
    pass


def validate(session, name, value, predicate, description):
    if not predicate(value):
        set_message(session, f'{name} invalid: {value}.  Must be {description}.', 'error')
        raise ConfigError()
    return value


def validate_int(session, name, value, predicate, description):
    try:
        i = int(value)
    except ValueError as e:
        set_message(session, f'{name} invalid: {value}.  Must be an integer.', 'error')
        raise ConfigError() from e
    return validate(session, name, i, predicate, description)


@routes.post('/configure-feature-flags')
@auth.authenticated_users_with_permission(SystemPermission.UPDATE_DEPLOYED_SYSTEM_STATE)
async def configure_feature_flags(request: web.Request, userdata: UserData) -> NoReturn:
    post = await request.post()
    before = dict(request.app['feature_flags'])
    updates = {
        'compact_billing_tables': 'compact_billing_tables' in post,
        'oms_agent': 'oms_agent' in post,
        'dockerhub_proxy': 'dockerhub_proxy' in post,
    }
    result = await _update_feature_flags(request.app, request.app['db'], updates)
    _log_config_changes(userdata['username'], 'feature_flags', before, result)
    raise web.HTTPFound(deploy_config.external_url('batch-driver', '/'))


@routes.post('/config-update/pool/{pool}')
@auth.authenticated_users_with_permission(SystemPermission.UPDATE_DEPLOYED_SYSTEM_STATE)
async def pool_config_update(request: web.Request, userdata: UserData) -> NoReturn:
    app = request.app
    db: Database = app['db']
    inst_coll_manager: InstanceCollectionManager = app['driver'].inst_coll_manager

    session = await aiohttp_session.get_session(request)

    pool_name = request.match_info['pool']
    pool = inst_coll_manager.get_inst_coll(pool_name)
    pool_url_path = f'/inst_coll/pool/{pool_name}'

    try:
        if not isinstance(pool, Pool):
            set_message(session, f'Unknown pool {pool_name}.', 'error')
            raise ConfigError()

        post = await request.post()

        worker_type = pool.worker_type

        boot_disk_size_gb = validate_int(
            session,
            'Worker boot disk size',
            post['boot_disk_size_gb'],
            lambda v: v >= 10,
            'a positive integer greater than or equal to 10',
        )

        if pool.cloud == 'azure' and boot_disk_size_gb != 30:
            set_message(session, 'The boot disk size (GB) must be 30 in azure.', 'error')
            raise ConfigError()

        worker_local_ssd_data_disk = 'worker_local_ssd_data_disk' in post

        worker_external_ssd_data_disk_size_gb = validate_int(
            session,
            'Worker external SSD data disk size (in GB)',
            post['worker_external_ssd_data_disk_size_gb'],
            lambda v: v >= 0,
            'a nonnegative integer',
        )

        if not worker_local_ssd_data_disk and worker_external_ssd_data_disk_size_gb == 0:
            set_message(
                session,
                'Either the worker must use a local SSD or the external SSD data disk must be non-zero.',
                'error',
            )
            raise ConfigError()

        if worker_local_ssd_data_disk and worker_external_ssd_data_disk_size_gb > 0:
            set_message(
                session, 'Worker cannot both use local SSD and have a non-zero external SSD data disk.', 'error'
            )
            raise ConfigError()

        max_instances = validate_int(
            session, 'Max instances', post['max_instances'], lambda v: v >= 0, 'a non-negative integer'
        )

        max_live_instances = validate_int(
            session,
            'Max live instances',
            post['max_live_instances'],
            lambda v: 0 <= v <= max_instances,
            'a non-negative integer',
        )

        min_instances = validate_int(
            session,
            'Min instances',
            post['min_instances'],
            lambda v: 0 <= v <= max_live_instances,
            f'a non-negative integer less than or equal to max_live_instances {max_live_instances}',
        )

        possible_worker_cores = []
        for cores in possible_cores_from_worker_type(pool.cloud, worker_type):
            if not worker_local_ssd_data_disk:
                possible_worker_cores.append(cores)
                continue

            # disk storage for local ssd is proportional to the number of cores in azure
            data_disk_size_gb = local_ssd_size(pool.cloud, worker_type, cores)
            unreserved_disk_storage_gb = unreserved_worker_data_disk_size_gib(data_disk_size_gb, cores)
            if unreserved_disk_storage_gb >= 0:
                possible_worker_cores.append(cores)

        worker_cores = validate_int(
            session,
            f'{worker_type} worker cores',
            post['worker_cores'],
            lambda c: c in possible_worker_cores,
            f'one of {", ".join(str(c) for c in possible_worker_cores)}',
        )

        standing_worker_cores = validate_int(
            session,
            f'{worker_type} standing worker cores',
            post['standing_worker_cores'],
            lambda c: c in possible_worker_cores,
            f'one of {", ".join(str(c) for c in possible_worker_cores)}',
        )

        if not worker_local_ssd_data_disk:
            unreserved_disk_storage_gb = unreserved_worker_data_disk_size_gib(
                worker_external_ssd_data_disk_size_gb, worker_cores
            )
            if unreserved_disk_storage_gb < 0:
                min_disk_storage = worker_external_ssd_data_disk_size_gb - unreserved_disk_storage_gb
                set_message(session, f'External SSD must be at least {min_disk_storage} GB', 'error')
                raise ConfigError()

        max_new_instances_per_autoscaler_loop = validate_int(
            session,
            'Max instances per autoscaler loop',
            post['max_new_instances_per_autoscaler_loop'],
            lambda v: v > 0,
            'a positive integer',
        )

        autoscaler_loop_period_secs = validate_int(
            session,
            'Autoscaler loop period in seconds',
            post['autoscaler_loop_period_secs'],
            lambda v: v > 0,
            'a positive integer',
        )

        worker_max_idle_time_secs = validate_int(
            session,
            'Worker max idle time in seconds',
            post['worker_max_idle_time_secs'],
            lambda v: v > 0,
            'a positive integer',
        )

        standing_worker_max_idle_time_secs = validate_int(
            session,
            'Standing worker max idle time in seconds',
            post['standing_worker_max_idle_time_secs'],
            lambda v: v > 0,
            'a positive integer',
        )

        job_queue_scheduling_window_secs = validate_int(
            session,
            'Job queue scheduling window in seconds',
            post['job_queue_scheduling_window_secs'],
            lambda v: v > 0,
            'a positive integer',
        )

        proposed_pool_config = PoolConfig(
            name=pool_name,
            cloud=pool.cloud,
            worker_type=worker_type,
            worker_cores=worker_cores,
            worker_local_ssd_data_disk=worker_local_ssd_data_disk,
            worker_external_ssd_data_disk_size_gb=worker_external_ssd_data_disk_size_gb,
            standing_worker_cores=standing_worker_cores,
            boot_disk_size_gb=boot_disk_size_gb,
            min_instances=min_instances,
            max_instances=max_instances,
            max_live_instances=max_live_instances,
            preemptible=pool.preemptible,
            max_new_instances_per_autoscaler_loop=max_new_instances_per_autoscaler_loop,
            autoscaler_loop_period_secs=autoscaler_loop_period_secs,
            worker_max_idle_time_secs=worker_max_idle_time_secs,
            standing_worker_max_idle_time_secs=standing_worker_max_idle_time_secs,
            job_queue_scheduling_window_secs=job_queue_scheduling_window_secs,
        )

        current_client_pool_config = json.loads(str(post['_pool_config_json']))
        current_server_pool_config = pool.config()

        client_items = current_client_pool_config.items()
        server_items = current_server_pool_config.items()

        match = client_items == server_items
        if not match:
            set_message(
                session,
                'The pool config was stale; please re-enter config updates and try again',
                'error',
            )
            raise ConfigError()

        before = pool.config()
        await proposed_pool_config.update_database(db)
        pool.configure(proposed_pool_config)
        _log_config_changes(userdata['username'], f'pool/{pool_name}', before, pool.config())

        set_message(session, f'Updated configuration for {pool}.', 'info')
    except ConfigError:
        pass
    except asyncio.CancelledError:
        raise
    except Exception:
        log.exception(f'error while updating pool configuration for {pool}')
        raise

    raise web.HTTPFound(deploy_config.external_url('batch-driver', pool_url_path))


@routes.post('/config-update/jpim')
@auth.authenticated_users_with_permission(SystemPermission.UPDATE_DEPLOYED_SYSTEM_STATE)
async def job_private_config_update(request: web.Request, userdata: UserData) -> NoReturn:
    app = request.app
    jpim: JobPrivateInstanceManager = app['driver'].job_private_inst_manager

    session = await aiohttp_session.get_session(request)

    url_path = '/inst_coll/jpim'

    post = await request.post()

    try:
        boot_disk_size_gb = validate_int(
            session,
            'Worker boot disk size',
            post['boot_disk_size_gb'],
            lambda v: v >= 10,
            'a positive integer greater than or equal to 10',
        )

        if jpim.cloud == 'azure' and boot_disk_size_gb != 30:
            set_message(session, 'The boot disk size (GB) must be 30 in azure.', 'error')
            raise ConfigError()

        max_instances = validate_int(
            session, 'Max instances', post['max_instances'], lambda v: v > 0, 'a positive integer'
        )

        max_live_instances = validate_int(
            session, 'Max live instances', post['max_live_instances'], lambda v: v > 0, 'a positive integer'
        )

        max_new_instances_per_autoscaler_loop = validate_int(
            session,
            'Max instances per autoscaler loop',
            post['max_new_instances_per_autoscaler_loop'],
            lambda v: v > 0,
            'a positive integer',
        )

        autoscaler_loop_period_secs = validate_int(
            session,
            'Autoscaler loop period in seconds',
            post['autoscaler_loop_period_secs'],
            lambda v: v > 0,
            'a positive integer',
        )

        worker_max_idle_time_secs = validate_int(
            session,
            'Worker max idle time in seconds',
            post['worker_max_idle_time_secs'],
            lambda v: v > 0,
            'a positive integer',
        )

        before = jpim.config()
        await jpim.configure(
            boot_disk_size_gb=boot_disk_size_gb,
            max_instances=max_instances,
            max_live_instances=max_live_instances,
            max_new_instances_per_autoscaler_loop=max_new_instances_per_autoscaler_loop,
            autoscaler_loop_period_secs=autoscaler_loop_period_secs,
            worker_max_idle_time_secs=worker_max_idle_time_secs,
        )
        _log_config_changes(userdata['username'], 'jpim', before, jpim.config())

        set_message(session, f'Updated configuration for {jpim}.', 'info')
    except ConfigError:
        pass
    except asyncio.CancelledError:
        raise
    except Exception:
        log.exception(f'error while updating pool configuration for {jpim}')
        raise

    raise web.HTTPFound(deploy_config.external_url('batch-driver', url_path))


@routes.get('/inst_coll/pool/{pool}')
@web_security_headers
@auth.authenticated_users_with_permission(SystemPermission.READ_DEPLOYED_SYSTEM_STATE)
async def get_pool(request, userdata):
    app = request.app
    inst_coll_manager: InstanceCollectionManager = app['driver'].inst_coll_manager

    session = await aiohttp_session.get_session(request)

    pool_name = request.match_info['pool']
    pool = inst_coll_manager.get_inst_coll(pool_name)

    if not isinstance(pool, Pool):
        set_message(session, f'Unknown pool {pool_name}.', 'error')
        raise web.HTTPFound(deploy_config.external_url('batch-driver', '/'))

    data = await _pool_json(pool)

    page_context = {
        'pool': pool,
        'pool_config_json': json.dumps(pool.config()),
        'instances': pool.name_instance.values(),
        'user_resources': data['user_resources'],
        'ready_cores_mcpu': sum(r['ready_cores_mcpu'] for r in data['user_resources']),
    }

    return await render_template('batch-driver', request, userdata, 'pool.html', page_context)


@routes.get('/inst_coll/jpim')
@web_security_headers
@auth.authenticated_users_with_permission(SystemPermission.READ_DEPLOYED_SYSTEM_STATE)
async def get_job_private_inst_manager(request, userdata):
    app = request.app
    jpim: JobPrivateInstanceManager = app['driver'].job_private_inst_manager

    data = await _jpim_json(jpim)

    page_context = {
        'jpim': jpim,
        'instances': jpim.name_instance.values(),
        'user_resources': data['user_resources'],
        'n_ready_jobs': sum(r['n_ready_jobs'] for r in data['user_resources']),
        'n_creating_jobs': sum(r['n_creating_jobs'] for r in data['user_resources']),
        'n_running_jobs': sum(r['n_running_jobs'] for r in data['user_resources']),
    }

    return await render_template('batch-driver', request, userdata, 'job_private.html', page_context)


@routes.post('/freeze')
@auth.authenticated_users_with_permission(SystemPermission.UPDATE_DEPLOYED_SYSTEM_STATE)
async def freeze_batch(request: web.Request, _) -> NoReturn:
    app = request.app
    session = await aiohttp_session.get_session(request)
    if app['frozen']:
        set_message(session, 'Batch is already frozen.', 'info')
    else:
        await _set_frozen(app, app['db'], True)
        set_message(session, 'Froze all instance collections and batch submissions.', 'info')
    raise web.HTTPFound(deploy_config.external_url('batch-driver', '/'))


@routes.post('/unfreeze')
@auth.authenticated_users_with_permission(SystemPermission.UPDATE_DEPLOYED_SYSTEM_STATE)
async def unfreeze_batch(request: web.Request, _) -> NoReturn:
    app = request.app
    session = await aiohttp_session.get_session(request)
    if not app['frozen']:
        set_message(session, 'Batch is already unfrozen.', 'info')
    else:
        await _set_frozen(app, app['db'], False)
        set_message(session, 'Unfroze all instance collections and batch submissions.', 'info')
    raise web.HTTPFound(deploy_config.external_url('batch-driver', '/'))


@routes.get('/user_resources')
@web_security_headers
@auth.authenticated_users_with_permission(SystemPermission.READ_DEPLOYED_SYSTEM_STATE)
async def get_user_resources(request, userdata):
    app = request.app
    db: Database = app['db']

    user_resources = await _fetch_global_user_resources(db)
    page_context = {'user_resources': user_resources}
    return await render_template('batch-driver', request, userdata, 'user_resources.html', page_context)


async def check_incremental(db):
    @transaction(db, read_only=True)
    async def check(tx):
        user_inst_coll_with_broken_resources = tx.execute_and_fetchall("""
SELECT
  t.*,
  u.*
FROM
(
  SELECT user, inst_coll,
    CAST(COALESCE(SUM(state = 'Ready' AND runnable), 0) AS SIGNED) AS actual_n_ready_jobs,
    CAST(COALESCE(SUM(cores_mcpu * (state = 'Ready' AND runnable)), 0) AS SIGNED) AS actual_ready_cores_mcpu,
    CAST(COALESCE(SUM(state = 'Running' AND (NOT cancelled)), 0) AS SIGNED) AS actual_n_running_jobs,
    CAST(COALESCE(SUM(cores_mcpu * (state = 'Running' AND (NOT cancelled))), 0) AS SIGNED) AS actual_running_cores_mcpu,
    CAST(COALESCE(SUM(state = 'Creating' AND (NOT cancelled)), 0) AS SIGNED) AS actual_n_creating_jobs,
    CAST(COALESCE(SUM(state = 'Ready' AND cancelled), 0) AS SIGNED) AS actual_n_cancelled_ready_jobs,
    CAST(COALESCE(SUM(state = 'Running' AND cancelled), 0) AS SIGNED) AS actual_n_cancelled_running_jobs,
    CAST(COALESCE(SUM(state = 'Creating' AND cancelled), 0) AS SIGNED) AS actual_n_cancelled_creating_jobs
  FROM
  (
    SELECT job_groups.user, jobs.state, jobs.cores_mcpu, jobs.inst_coll,
      (jobs.always_run OR NOT (jobs.cancelled OR t.cancelled IS NOT NULL)) AS runnable,
      (NOT jobs.always_run AND (jobs.cancelled OR t.cancelled IS NOT NULL)) AS cancelled
    FROM job_groups
    LEFT JOIN jobs ON job_groups.batch_id = jobs.batch_id AND job_groups.job_group_id = jobs.job_group_id
    LEFT JOIN LATERAL (
      SELECT 1 AS cancelled
      FROM job_group_self_and_ancestors
      INNER JOIN job_groups_cancelled
        ON job_group_self_and_ancestors.batch_id = job_groups_cancelled.id AND
           job_group_self_and_ancestors.ancestor_id = job_groups_cancelled.job_group_id
      WHERE job_groups.batch_id = job_group_self_and_ancestors.batch_id AND
            job_groups.job_group_id = job_group_self_and_ancestors.job_group_id
    ) AS t ON TRUE
    WHERE job_groups.`state` = 'running'
  ) as v
  GROUP BY user, inst_coll
) as t
INNER JOIN
(
  SELECT user, inst_coll,
    CAST(COALESCE(SUM(n_ready_jobs), 0) AS SIGNED) AS expected_n_ready_jobs,
    CAST(COALESCE(SUM(ready_cores_mcpu), 0) AS SIGNED) AS expected_ready_cores_mcpu,
    CAST(COALESCE(SUM(n_running_jobs), 0) AS SIGNED) AS expected_n_running_jobs,
    CAST(COALESCE(SUM(running_cores_mcpu), 0) AS SIGNED) AS expected_running_cores_mcpu,
    CAST(COALESCE(SUM(n_creating_jobs), 0) AS SIGNED) AS expected_n_creating_jobs,
    CAST(COALESCE(SUM(n_cancelled_ready_jobs), 0) AS SIGNED) AS expected_n_cancelled_ready_jobs,
    CAST(COALESCE(SUM(n_cancelled_running_jobs), 0) AS SIGNED) AS expected_n_cancelled_running_jobs,
    CAST(COALESCE(SUM(n_cancelled_creating_jobs), 0) AS SIGNED) AS expected_n_cancelled_creating_jobs
  FROM user_inst_coll_resources
  GROUP BY user, inst_coll
) AS u
ON t.user = u.user AND t.inst_coll = u.inst_coll
WHERE actual_n_ready_jobs != expected_n_ready_jobs
   OR actual_ready_cores_mcpu != expected_ready_cores_mcpu
   OR actual_n_running_jobs != expected_n_running_jobs
   OR actual_running_cores_mcpu != expected_running_cores_mcpu
   OR actual_n_creating_jobs != expected_n_creating_jobs
   OR actual_n_cancelled_ready_jobs != expected_n_cancelled_ready_jobs
   OR actual_n_cancelled_running_jobs != expected_n_cancelled_running_jobs
   OR actual_n_cancelled_creating_jobs != expected_n_cancelled_creating_jobs
   OR expected_n_ready_jobs != 0
   OR expected_ready_cores_mcpu != 0
   OR expected_n_running_jobs != 0
   OR expected_running_cores_mcpu != 0
   OR expected_n_creating_jobs != 0
   OR expected_n_cancelled_ready_jobs != 0
   OR expected_n_cancelled_running_jobs != 0
   OR expected_n_cancelled_creating_jobs != 0
LOCK IN SHARE MODE;
""")

        failures = [record async for record in user_inst_coll_with_broken_resources]
        if len(failures) > 0:
            raise ValueError(json.dumps(failures))

    await check()


async def check_resource_aggregation(db):
    def merge(r1, r2):
        if r1 is None:
            r1 = {}
        if r2 is None:
            r2 = {}

        result = {}

        def add_items(d):
            for k, v in d.items():
                if k not in result:
                    result[k] = v
                else:
                    result[k] += v

        add_items(r1)
        add_items(r2)
        return result

    def seqop(result, k, v):
        if k not in result:
            result[k] = v
        else:
            result[k] = merge(result[k], v)

    def fold(d, key_f):
        if d is None:
            d = {}
        d = copy.deepcopy(d)
        result: Dict[str, Any] = {}
        for k, v in d.items():
            seqop(result, key_f(k), v)
        return result

    @transaction(db, read_only=True)
    async def check(tx):
        attempt_resources = tx.execute_and_fetchall("""
SELECT attempt_resources.batch_id, attempt_resources.job_id, attempt_resources.attempt_id,
  JSON_OBJECTAGG(resources.resource, quantity * GREATEST(COALESCE(rollup_time - start_time, 0), 0)) as resources
FROM attempt_resources
INNER JOIN attempts
ON attempts.batch_id = attempt_resources.batch_id AND
  attempts.job_id = attempt_resources.job_id AND
  attempts.attempt_id = attempt_resources.attempt_id
LEFT JOIN resources ON attempt_resources.resource_id = resources.resource_id
WHERE GREATEST(COALESCE(rollup_time - start_time, 0), 0) != 0
GROUP BY batch_id, job_id, attempt_id
LOCK IN SHARE MODE;
""")

        attempt_by_job_group_resources = tx.execute_and_fetchall("""
SELECT batch_id, ancestor_id, JSON_OBJECTAGG(resource, `usage`) as resources
FROM (
  SELECT job_group_self_and_ancestors.batch_id, job_group_self_and_ancestors.ancestor_id, resource,
  CAST(COALESCE(SUM(quantity * GREATEST(COALESCE(rollup_time - start_time, 0), 0)), 0) AS SIGNED) as `usage`
  FROM attempt_resources
  INNER JOIN attempts
    ON attempts.batch_id = attempt_resources.batch_id AND
       attempts.job_id = attempt_resources.job_id AND
       attempts.attempt_id = attempt_resources.attempt_id
  LEFT JOIN resources ON attempt_resources.resource_id = resources.resource_id
  LEFT JOIN jobs ON attempts.batch_id = jobs.batch_id AND attempts.job_id = jobs.job_id
  LEFT JOIN job_group_self_and_ancestors ON jobs.batch_id = job_group_self_and_ancestors.batch_id AND
    jobs.job_group_id = job_group_self_and_ancestors.job_group_id
  WHERE GREATEST(COALESCE(rollup_time - start_time, 0), 0) != 0
  GROUP BY job_group_self_and_ancestors.batch_id, job_group_self_and_ancestors.ancestor_id, resource
  LOCK IN SHARE MODE
) AS t
GROUP BY t.batch_id, t.ancestor_id;
""")

        agg_job_resources = tx.execute_and_fetchall("""
SELECT batch_id, job_id, JSON_OBJECTAGG(resource, `usage`) as resources
FROM (
  SELECT batch_id, job_id, resource_id, CAST(COALESCE(SUM(`usage`), 0) AS SIGNED) AS `usage`
  FROM aggregated_job_resources_v3
  GROUP BY batch_id, job_id, resource_id
) AS t
LEFT JOIN resources ON t.resource_id = resources.resource_id
GROUP BY batch_id, job_id
LOCK IN SHARE MODE;
""")

        agg_job_group_resources = tx.execute_and_fetchall("""
SELECT batch_id, job_group_id, JSON_OBJECTAGG(resource, `usage`) as resources
FROM (
  SELECT batch_id, job_group_id, resource_id, CAST(COALESCE(SUM(`usage`), 0) AS SIGNED) AS `usage`
  FROM aggregated_job_group_resources_v3
  GROUP BY batch_id, job_group_id, resource_id
) AS t
LEFT JOIN resources ON t.resource_id = resources.resource_id
GROUP BY batch_id, job_group_id
LOCK IN SHARE MODE;
""")

        agg_batch_resources = tx.execute_and_fetchall("""
SELECT batch_id, billing_project, JSON_OBJECTAGG(resource, `usage`) as resources
FROM (
  SELECT batch_id, resource_id, CAST(COALESCE(SUM(`usage`), 0) AS SIGNED) AS `usage`
  FROM aggregated_job_group_resources_v3
  WHERE job_group_id = 0
  GROUP BY batch_id, resource_id
) AS t
LEFT JOIN resources ON t.resource_id = resources.resource_id
JOIN batches ON batches.id = t.batch_id
GROUP BY t.batch_id, billing_project
LOCK IN SHARE MODE;
""")

        agg_billing_project_resources = tx.execute_and_fetchall("""
SELECT billing_project, JSON_OBJECTAGG(resource, `usage`) as resources
FROM (
  SELECT billing_project, resource_id, CAST(COALESCE(SUM(`usage`), 0) AS SIGNED) AS `usage`
  FROM aggregated_billing_project_user_resources_v3
  GROUP BY billing_project, resource_id) AS t
LEFT JOIN resources ON t.resource_id = resources.resource_id
GROUP BY t.billing_project
LOCK IN SHARE MODE;
""")

        attempt_resources = {
            (record['batch_id'], record['job_id'], record['attempt_id']): json_to_value(record['resources'])
            async for record in attempt_resources
        }

        attempt_by_job_group_resources = {
            (record['batch_id'], record['ancestor_id']): json_to_value(record['resources'])
            async for record in attempt_by_job_group_resources
        }

        agg_job_resources = {
            (record['batch_id'], record['job_id']): json_to_value(record['resources'])
            async for record in agg_job_resources
        }

        agg_job_group_resources = {
            (record['batch_id'], record['job_group_id']): json_to_value(record['resources'])
            async for record in agg_job_group_resources
        }

        agg_batch_resources = {
            (record['batch_id'], record['billing_project']): json_to_value(record['resources'])
            async for record in agg_batch_resources
        }

        agg_billing_project_resources = {
            record['billing_project']: json_to_value(record['resources'])
            async for record in agg_billing_project_resources
        }

        attempt_by_batch_resources = fold(attempt_resources, lambda k: k[0])
        attempt_by_job_resources = fold(attempt_resources, lambda k: (k[0], k[1]))
        attempt_by_job_group_resources = fold(attempt_by_job_group_resources, lambda k: (k[0], k[1]))
        job_by_batch_resources = fold(agg_job_resources, lambda k: k[0])
        batch_by_billing_project_resources = fold(agg_batch_resources, lambda k: k[1])

        agg_batch_resources_2 = {batch_id: resources for (batch_id, _), resources in agg_batch_resources.items()}

        assert attempt_by_batch_resources == agg_batch_resources_2, (
            dictdiffer.diff(attempt_by_batch_resources, agg_batch_resources_2),
            attempt_by_batch_resources,
            agg_batch_resources_2,
        )
        assert attempt_by_job_resources == agg_job_resources, (
            dictdiffer.diff(attempt_by_job_resources, agg_job_resources),
            attempt_by_job_resources,
            agg_job_resources,
        )
        assert job_by_batch_resources == agg_batch_resources_2, (
            dictdiffer.diff(job_by_batch_resources, agg_batch_resources_2),
            job_by_batch_resources,
            agg_batch_resources_2,
        )
        assert batch_by_billing_project_resources == agg_billing_project_resources, (
            dictdiffer.diff(batch_by_billing_project_resources, agg_billing_project_resources),
            batch_by_billing_project_resources,
            agg_billing_project_resources,
        )

        assert attempt_by_job_group_resources == agg_job_group_resources, (
            dictdiffer.diff(attempt_by_job_group_resources, agg_job_group_resources),
            attempt_by_job_group_resources,
            agg_job_group_resources,
        )

    await check()


async def _cancel_job_group(app, batch_id, job_group_id):
    try:
        await cancel_job_group_in_db(app['db'], batch_id, job_group_id)
    except BatchUserError as exc:
        log.info(f'cannot cancel job group because {exc.message}')
        return
    set_cancel_state_changed(app)


async def monitor_billing_limits(app):
    db: Database = app['db']

    records = await query_billing_projects_with_cost(db)
    for record in records:
        limit = record['limit']
        accrued_cost = record['accrued_cost']
        if limit is not None and accrued_cost >= limit:
            log.warning(
                f'billing project {record["billing_project"]} has exceeded its limit; '
                f'accrued={cost_str(accrued_cost)} limit={cost_str(limit)}; cancelling running batches'
            )
            running_batches = db.execute_and_fetchall(
                """
SELECT id
FROM batches
WHERE billing_project = %s AND state = 'running';
""",
                (record['billing_project'],),
            )
            async for batch in running_batches:
                log.warning(f'cancelling running batch {batch["id"]}. Project out of money.')
                await _cancel_job_group(app, batch['id'], ROOT_JOB_GROUP_ID)


async def cancel_fast_failing_job_groups(app):
    db: Database = app['db']
    records = db.select_and_fetchall(
        """
SELECT job_groups.batch_id, job_groups.job_group_id, job_groups_n_jobs_in_complete_states.n_failed
FROM job_groups
LEFT JOIN LATERAL (
  SELECT 1 AS cancelled
  FROM job_group_self_and_ancestors
  INNER JOIN job_groups_cancelled
    ON job_group_self_and_ancestors.batch_id = job_groups_cancelled.id AND
      job_group_self_and_ancestors.ancestor_id = job_groups_cancelled.job_group_id
  WHERE job_groups.batch_id = job_group_self_and_ancestors.batch_id AND
    job_groups.job_group_id = job_group_self_and_ancestors.job_group_id
) AS t_cancelled ON TRUE
LEFT JOIN job_groups_n_jobs_in_complete_states
  ON job_groups.batch_id = job_groups_n_jobs_in_complete_states.id AND
     job_groups.job_group_id = job_groups_n_jobs_in_complete_states.job_group_id
WHERE t_cancelled.cancelled IS NULL AND state = 'running' AND cancel_after_n_failures IS NOT NULL AND n_failed >= cancel_after_n_failures;
""",
    )
    async for job_group in records:
        await _cancel_job_group(app, job_group['batch_id'], job_group['job_group_id'])


USER_CORES = pc.Gauge('batch_user_cores', 'Batch user cores (i.e. total in-use cores)', ['state', 'user', 'inst_coll'])
USER_JOBS = pc.Gauge('batch_user_jobs', 'Batch user jobs', ['state', 'user', 'inst_coll'])
ACTIVE_USER_INST_COLL_PAIRS: Set[Tuple[str, str]] = set()

FREE_CORES = pc.Gauge('batch_free_cores', 'Batch total free cores', ['inst_coll'])
FREE_SCHEDULABLE_CORES = pc.Gauge('batch_free_schedulable_cores', 'Batch total free cores', ['inst_coll'])
TOTAL_CORES = pc.Gauge('batch_total_cores', 'Batch total cores', ['inst_coll'])
COST_PER_HOUR = pc.Gauge('batch_cost_per_hour', 'Batch cost ($/hr)', ['measure', 'inst_coll'])
INSTANCES = pc.Gauge('batch_instances', 'Batch instances', ['inst_coll', 'state'])
INSTANCE_CORE_UTILIZATION = pc.Histogram(
    'batch_instance_core_utilization',
    'Batch per-instance percentage of revenue generating cores',
    ['inst_coll'],
    # Buckets were chosen to distinguish instances with:
    # - no jobs (<= 1/8 core in use)
    # - 1 1/4 core job
    # - 1 1/2 core job
    # - 1 core in use
    # - 2 cores in use,
    # - etc.
    #
    # NB: we conflate some utilizations, for example, using 1.25 cores and using 2 cores.
    buckets=[c / 16 for c in [1 / 8, 1 / 4, 1 / 2, 1, 2, 3, 4, 6, 8, 10, 12, 14, 16]],
)


async def monitor_user_resources(app):
    global ACTIVE_USER_INST_COLL_PAIRS
    db: Database = app['db']

    records = db.select_and_fetchall("""
SELECT user, inst_coll,
  CAST(COALESCE(SUM(ready_cores_mcpu), 0) AS SIGNED) AS ready_cores_mcpu,
  CAST(COALESCE(SUM(running_cores_mcpu), 0) AS SIGNED) AS running_cores_mcpu,
  CAST(COALESCE(SUM(n_ready_jobs), 0) AS SIGNED) AS n_ready_jobs,
  CAST(COALESCE(SUM(n_running_jobs), 0) AS SIGNED) AS n_running_jobs,
  CAST(COALESCE(SUM(n_creating_jobs), 0) AS SIGNED) AS n_creating_jobs
FROM user_inst_coll_resources
GROUP BY user, inst_coll;
""")

    current_user_inst_coll_pairs: Set[Tuple[str, str]] = set()

    async for record in records:
        user = record['user']
        inst_coll = record['inst_coll']

        current_user_inst_coll_pairs.add((user, inst_coll))
        labels = {'user': user, 'inst_coll': inst_coll}

        USER_CORES.labels(state='ready', **labels).set(record['ready_cores_mcpu'] / 1000)
        USER_CORES.labels(state='running', **labels).set(record['running_cores_mcpu'] / 1000)
        USER_JOBS.labels(state='ready', **labels).set(record['n_ready_jobs'])
        USER_JOBS.labels(state='running', **labels).set(record['n_running_jobs'])
        USER_JOBS.labels(state='creating', **labels).set(record['n_creating_jobs'])

    for user, inst_coll in ACTIVE_USER_INST_COLL_PAIRS - current_user_inst_coll_pairs:
        USER_CORES.remove('ready', user, inst_coll)
        USER_CORES.remove('running', user, inst_coll)
        USER_JOBS.remove('ready', user, inst_coll)
        USER_JOBS.remove('running', user, inst_coll)
        USER_JOBS.remove('creating', user, inst_coll)

    ACTIVE_USER_INST_COLL_PAIRS = current_user_inst_coll_pairs


def monitor_instances(app) -> None:
    driver: CloudDriver = app['driver']
    inst_coll_manager = driver.inst_coll_manager
    resource_rates = driver.billing_manager.resource_rates

    for inst_coll in inst_coll_manager.name_inst_coll.values():
        total_free_schedulable_cores = 0.0
        total_free_cores = 0.0
        total_cores = 0.0
        total_cost_per_hour = 0.0
        total_revenue_per_hour = 0.0
        instances_by_state: Dict[str, int] = defaultdict(int)

        for instance in inst_coll.name_instance.values():
            if instance.state == 'active':
                total_free_schedulable_cores += instance.free_cores_mcpu_nonnegative / 1000
            if instance.state != 'deleted':
                total_free_cores += instance.free_cores_mcpu_nonnegative / 1000
                total_cores += instance.cores_mcpu / 1000
                total_cost_per_hour += instance.cost_per_hour(resource_rates)
                total_revenue_per_hour += instance.revenue_per_hour(resource_rates)
                INSTANCE_CORE_UTILIZATION.labels(inst_coll=inst_coll.name).observe(instance.percent_cores_used)

            instances_by_state[instance.state] += 1

        FREE_CORES.labels(inst_coll=inst_coll.name).set(total_free_cores)
        FREE_SCHEDULABLE_CORES.labels(inst_coll=inst_coll.name).set(total_free_schedulable_cores)
        TOTAL_CORES.labels(inst_coll=inst_coll.name).set(total_cores)
        COST_PER_HOUR.labels(inst_coll=inst_coll.name, measure='actual').set(total_cost_per_hour)
        COST_PER_HOUR.labels(inst_coll=inst_coll.name, measure='billed').set(total_revenue_per_hour)
        for state, count in instances_by_state.items():
            INSTANCES.labels(inst_coll=inst_coll.name, state=state).set(count)


async def monitor_system(app):
    await monitor_user_resources(app)
    monitor_instances(app)


async def delete_committed_job_groups_inst_coll_staging_records(db: Database):
    targets = db.execute_and_fetchall(
        """
SELECT job_groups_inst_coll_staging.batch_id,
  job_groups_inst_coll_staging.update_id,
  job_groups_inst_coll_staging.job_group_id
FROM job_groups_inst_coll_staging
INNER JOIN batch_updates ON batch_updates.batch_id = job_groups_inst_coll_staging.batch_id AND
  batch_updates.update_id = job_groups_inst_coll_staging.update_id
WHERE committed
GROUP BY job_groups_inst_coll_staging.batch_id, job_groups_inst_coll_staging.update_id, job_groups_inst_coll_staging.job_group_id
LIMIT 1000;
""",
        query_name='find_staging_records_to_delete',
    )

    async for target in targets:
        await db.just_execute(
            """
DELETE FROM job_groups_inst_coll_staging
WHERE batch_id = %s AND update_id = %s AND job_group_id = %s;
""",
            (target['batch_id'], target['update_id'], target['job_group_id']),
        )


async def delete_prev_cancelled_job_group_cancellable_resources_records(db: Database):
    targets = db.execute_and_fetchall(
        """
SELECT DISTINCT
  group_resources.batch_id,
  group_resources.update_id,
  group_resources.job_group_id
FROM job_group_inst_coll_cancellable_resources AS group_resources
INNER JOIN LATERAL (
  SELECT
    1
  FROM job_group_self_and_ancestors AS descendant
  INNER JOIN job_groups_cancelled AS cancelled
     ON descendant.batch_id = cancelled.id
    AND descendant.ancestor_id = cancelled.job_group_id
  WHERE descendant.batch_id = group_resources.batch_id
    AND descendant.job_group_id = group_resources.job_group_id
) AS t ON TRUE
ORDER BY group_resources.batch_id desc, group_resources.update_id desc, group_resources.job_group_id desc
LIMIT 1000;
""",
        query_name='find_cancelled_cancellable_resources_records_to_delete',
    )

    async for target in targets:
        await db.just_execute(
            """
DELETE FROM job_group_inst_coll_cancellable_resources
WHERE batch_id = %s AND update_id = %s AND job_group_id = %s;
""",
            (target['batch_id'], target['update_id'], target['job_group_id']),
        )


async def compact_job_group_cancellable_resources_records(db: Database):
    keyfields = [
        'batch_id',
        'update_id',
        'job_group_id',
        'inst_coll',
    ]

    rowfields = [
        *keyfields,
        'token',
        'n_creating_cancellable_jobs',
        'n_ready_cancellable_jobs',
        'n_running_cancellable_jobs',
        'ready_cancellable_cores_mcpu',
        'running_cancellable_cores_mcpu',
    ]

    @transaction(db)
    async def compact(tx: Transaction, record: dict):
        await tx.just_execute(
            f"""\
DELETE FROM job_group_inst_coll_cancellable_resources
WHERE {' AND '.join([f'{k} = %s' for k in keyfields])};
""",
            [record[k] for k in keyfields],
        )

        await tx.execute_insertone(
            f"""\
INSERT INTO job_group_inst_coll_cancellable_resources ({','.join(rowfields)})
VALUES ({','.join(['%s' for _ in rowfields])});
""",
            [record[k] for k in rowfields],
        )

    keys = ','.join([f'R.{k}' for k in keyfields])
    targets = db.execute_and_fetchall(
        f"""\
SELECT R.*
FROM job_groups AS G
LEFT JOIN LATERAL (
    SELECT C.id FROM job_groups_cancelled AS C
    INNER JOIN job_group_self_and_ancestors AS D
       ON C.id           = D.batch_id
      AND C.job_group_id = D.ancestor_id
    WHERE D.batch_id     = G.batch_id
      AND D.job_group_id = G.job_group_id
) AS C ON TRUE
INNER JOIN LATERAL (
    SELECT {keys}
         , SUM(R.n_creating_cancellable_jobs)    AS n_creating_cancellable_jobs
         , SUM(R.n_ready_cancellable_jobs)       AS n_ready_cancellable_jobs
         , SUM(R.n_running_cancellable_jobs)     AS n_running_cancellable_jobs
         , SUM(R.ready_cancellable_cores_mcpu)   AS ready_cancellable_cores_mcpu
         , SUM(R.running_cancellable_cores_mcpu) AS running_cancellable_cores_mcpu
    FROM job_group_inst_coll_cancellable_resources AS R
    WHERE R.batch_id     = G.batch_id
      AND R.job_group_id = G.job_group_id
    GROUP BY {keys}
    HAVING COUNT(*) > 1
) AS R ON TRUE
WHERE G.time_completed IS NOT NULL
  AND C.id IS NULL
LIMIT 1000;
""",
        query_name='find_finished_cancellable_resources_records_to_compact',
    )

    async for target in targets:
        await compact({**target, 'token': 0})


async def delete_dead_job_group_cancellable_resources_records(db: Database):
    keyfields = [
        'batch_id',
        'update_id',
        'job_group_id',
        'inst_coll',
    ]

    keys = ','.join([f'R.{k}' for k in keyfields])
    targets = db.execute_and_fetchall(
        f"""\
SELECT {keys}
FROM job_groups AS G
LEFT JOIN LATERAL (
    SELECT C.id FROM job_groups_cancelled AS C
    INNER JOIN job_group_self_and_ancestors AS D
       ON C.id           = D.batch_id
      AND C.job_group_id = D.ancestor_id
    WHERE D.batch_id     = G.batch_id
      AND D.job_group_id = G.job_group_id
) AS C ON TRUE
INNER JOIN LATERAL (
    SELECT {keys}
    FROM job_group_inst_coll_cancellable_resources AS R
    WHERE R.batch_id     = G.batch_id
      AND R.job_group_id = G.job_group_id
    GROUP BY {keys}
    HAVING COUNT(*)                              = 1
       AND MAX(R.n_creating_cancellable_jobs)    = 0
       AND MAX(R.n_ready_cancellable_jobs)       = 0
       AND MAX(R.n_running_cancellable_jobs)     = 0
       AND MAX(R.ready_cancellable_cores_mcpu)   = 0
       AND MAX(R.running_cancellable_cores_mcpu) = 0
) AS R ON TRUE
WHERE G.time_completed IS NOT NULL
  AND C.id IS NULL
LIMIT 1000;
""",
        query_name='find_dead_cancellable_resources_records_to_delete',
    )

    async for target in targets:
        await db.just_execute(
            f"""\
DELETE FROM job_group_inst_coll_cancellable_resources
WHERE {' AND '.join([f'{k} = %s' for k in keyfields])};
""",
            [target[k] for k in keyfields],
        )


async def compact_agg_billing_project_users_table(app, db: Database):
    if not app['feature_flags']['compact_billing_tables']:
        return

    @transaction(db)
    async def compact(tx: Transaction, target: dict):
        original_usage = await tx.execute_and_fetchone(
            """
SELECT CAST(COALESCE(SUM(`usage`), 0) AS SIGNED) AS `usage`
FROM aggregated_billing_project_user_resources_v3
WHERE billing_project = %s AND `user` = %s AND resource_id = %s
FOR UPDATE;
""",
            (target['billing_project'], target['user'], target['resource_id']),
        )

        await tx.just_execute(
            """
DELETE FROM aggregated_billing_project_user_resources_v3
WHERE billing_project = %s AND `user` = %s AND resource_id = %s;
""",
            (target['billing_project'], target['user'], target['resource_id']),
        )

        await tx.execute_update(
            """
INSERT INTO aggregated_billing_project_user_resources_v3 (billing_project, `user`, resource_id, token, `usage`)
VALUES (%s, %s, %s, %s, %s);
""",
            (
                target['billing_project'],
                target['user'],
                target['resource_id'],
                0,
                original_usage['usage'],
            ),
        )

        new_usage = await tx.execute_and_fetchone(
            """
SELECT CAST(COALESCE(SUM(`usage`), 0) AS SIGNED) AS `usage`
FROM aggregated_billing_project_user_resources_v3
WHERE billing_project = %s AND `user` = %s AND resource_id = %s
GROUP BY billing_project, `user`, resource_id;
""",
            (target['billing_project'], target['user'], target['resource_id']),
        )

        if new_usage['usage'] != original_usage['usage']:
            raise ValueError(
                f'problem in audit for {target}. original usage = {original_usage} but new usage is {new_usage}. aborting'
            )

    targets = db.execute_and_fetchall(
        """
SELECT billing_project, `user`, resource_id, COUNT(*) AS n_tokens
FROM aggregated_billing_project_user_resources_v3
WHERE token != 0
GROUP BY billing_project, `user`, resource_id
ORDER BY n_tokens DESC
LIMIT 10000;
""",
        query_name='find_agg_billing_project_user_resource_to_compact',
    )

    targets = [target async for target in targets]

    for target in targets:
        await compact(target)


async def compact_agg_billing_project_users_by_date_table(app, db: Database):
    if not app['feature_flags']['compact_billing_tables']:
        return

    @transaction(db)
    async def compact(tx: Transaction, target: dict):
        original_usage = await tx.execute_and_fetchone(
            """
SELECT CAST(COALESCE(SUM(`usage`), 0) AS SIGNED) AS `usage`
FROM aggregated_billing_project_user_resources_by_date_v3
WHERE billing_date = %s AND billing_project = %s AND `user` = %s AND resource_id = %s
FOR UPDATE;
""",
            (target['billing_date'], target['billing_project'], target['user'], target['resource_id']),
        )

        await tx.just_execute(
            """
DELETE FROM aggregated_billing_project_user_resources_by_date_v3
WHERE billing_date = %s AND billing_project = %s AND `user` = %s AND resource_id = %s;
""",
            (target['billing_date'], target['billing_project'], target['user'], target['resource_id']),
        )

        await tx.execute_update(
            """
INSERT INTO aggregated_billing_project_user_resources_by_date_v3 (billing_date, billing_project, `user`, resource_id, token, `usage`)
VALUES (%s, %s, %s, %s, %s, %s);
""",
            (
                target['billing_date'],
                target['billing_project'],
                target['user'],
                target['resource_id'],
                0,
                original_usage['usage'],
            ),
        )

        new_usage = await tx.execute_and_fetchone(
            """
SELECT CAST(COALESCE(SUM(`usage`), 0) AS SIGNED) AS `usage`
FROM aggregated_billing_project_user_resources_by_date_v3
WHERE billing_date = %s AND billing_project = %s AND `user` = %s AND resource_id = %s
GROUP BY billing_date, billing_project, `user`, resource_id;
""",
            (target['billing_date'], target['billing_project'], target['user'], target['resource_id']),
        )

        if new_usage['usage'] != original_usage['usage']:
            raise ValueError(
                f'problem in audit for {target}. original usage = {original_usage} but new usage is {new_usage}. aborting'
            )

    targets = db.execute_and_fetchall(
        """
SELECT billing_date, billing_project, `user`, resource_id, COUNT(*) AS n_tokens
FROM aggregated_billing_project_user_resources_by_date_v3
WHERE token != 0
GROUP BY billing_date, billing_project, `user`, resource_id
ORDER BY n_tokens DESC
LIMIT 10000;
""",
        query_name='find_agg_billing_project_user_resource_by_date_to_compact',
    )

    targets = [target async for target in targets]

    for target in targets:
        await compact(target)


async def scheduling_cancelling_bump(app):
    log.info('scheduling cancelling bump loop')
    app['scheduler_state_changed'].notify()
    app['cancel_ready_state_changed'].set()
    app['cancel_creating_state_changed'].set()
    app['cancel_running_state_changed'].set()


Resource = namedtuple('Resource', ['resource_id', 'deduped_resource_id'])


async def refresh_globals_from_db(app, db):
    # Rows in resources are only ever added, so the full table is re-read only when (row count, max id)
    # changes. The count catches a row whose auto-increment id is below the max already seen because its
    # inserting transaction committed late.
    if 'resource_name_to_id' in app:
        row = await db.select_and_fetchone("""
SELECT COUNT(*) AS n_resources, MAX(resource_id) AS max_resource_id FROM resources;
""")
        if (row['n_resources'], row['max_resource_id']) == app['resources_fingerprint']:
            return

    resource_ids = {
        record['resource']: Resource(record['resource_id'], record['deduped_resource_id'])
        async for record in db.select_and_fetchall("""
SELECT resource, resource_id, deduped_resource_id FROM resources;
""")
    }

    app['resource_name_to_id'] = resource_ids
    app['resources_fingerprint'] = (
        len(resource_ids),
        max((r.resource_id for r in resource_ids.values()), default=None),
    )


class BatchDriverAccessLogger(AccessLogger):
    def __init__(self, logger: logging.Logger, log_format: str):
        super().__init__(logger, log_format)
        if DEFAULT_NAMESPACE == 'default':
            self.exclude = [
                (endpoint[0], re.compile(deploy_config.base_path('batch-driver') + endpoint[1]))
                for endpoint in [
                    ('POST', '/api/v1alpha/instances/billing_update'),
                    ('POST', '/api/v1alpha/instances/job_complete'),
                    ('POST', '/api/v1alpha/instances/job_started'),
                    ('PATCH', '/api/v1alpha/batches/.*/.*/close'),
                    ('POST', '/api/v1alpha/batches/cancel'),
                    ('PATCH', '/api/v1alpha/batches/.*/.*/update'),
                    ('GET', '/metrics'),
                ]
            ]
        else:
            self.exclude = []

    def log(self, request, response, time):
        for method, path_expr in self.exclude:
            if path_expr.fullmatch(request.path) and method == request.method:
                return

        super().log(request, response, time)


async def on_startup(app):
    asyncio.get_running_loop().add_signal_handler(signal.SIGUSR1, dump_all_stacktraces)

    exit_stack = AsyncExitStack()
    app['exit_stack'] = exit_stack

    kubernetes_asyncio.config.load_incluster_config()
    app['k8s_client'] = kubernetes_asyncio.client.CoreV1Api()
    app['k8s_cache'] = K8sCache(app['k8s_client'])

    async def close_and_wait():
        # - Following warning mitigation described here: https://github.com/aio-libs/aiohttp/pull/2045
        # - Fixed in aiohttp 4.0.0: https://github.com/aio-libs/aiohttp/issues/1925
        await app['k8s_client'].api_client.close()
        await asyncio.sleep(0.250)

    exit_stack.push_async_callback(close_and_wait)

    db = Database()
    await db.async_init(maxsize=50)
    app['db'] = db
    exit_stack.push_async_callback(app['db'].async_close)

    row = await db.select_and_fetchone("""
SELECT instance_id, frozen FROM globals;
""")
    instance_id = row['instance_id']
    log.info(f'instance_id {instance_id}')
    app['instance_id'] = instance_id
    app['frozen'] = bool(row['frozen'])

    row = await db.select_and_fetchone('SELECT * FROM feature_flags')
    app['feature_flags'] = row

    await refresh_globals_from_db(app, db)

    app['scheduler_state_changed'] = Notice()
    app['cancel_ready_state_changed'] = asyncio.Event()
    app['cancel_creating_state_changed'] = asyncio.Event()
    app['cancel_running_state_changed'] = asyncio.Event()

    app['async_worker_pool'] = AsyncWorkerPool(100, queue_size=100)
    exit_stack.push_async_callback(app['async_worker_pool'].shutdown_and_wait)

    fs = get_cloud_async_fs()
    app['file_store'] = FileStore(fs, BATCH_STORAGE_URI, instance_id)
    exit_stack.push_async_callback(app['file_store'].close)

    inst_coll_configs = await InstanceCollectionConfigs.create(db)

    app[CommonAiohttpAppKeys.CLIENT_SESSION] = httpx.client_session()
    exit_stack.push_async_callback(app[CommonAiohttpAppKeys.CLIENT_SESSION].close)

    app['hail_credentials'] = LazyHailCredentials()
    exit_stack.push_async_callback(app['hail_credentials'].close)

    app['driver'] = await get_cloud_driver(app, db, MACHINE_NAME_PREFIX, DEFAULT_NAMESPACE, inst_coll_configs)
    exit_stack.push_async_callback(app['driver'].shutdown)

    app['canceller'] = await Canceller.create(app)
    exit_stack.push_async_callback(app['canceller'].shutdown_and_wait)

    task_manager = aiotools.BackgroundTaskManager()
    app['task_manager'] = task_manager
    exit_stack.push_async_callback(app['task_manager'].shutdown_and_wait)

    task_manager.ensure_future(periodically_call(10, monitor_billing_limits, app))
    task_manager.ensure_future(periodically_call(10, cancel_fast_failing_job_groups, app))
    task_manager.ensure_future(periodically_call(60, scheduling_cancelling_bump, app))
    task_manager.ensure_future(periodically_call(15, monitor_system, app))
    task_manager.ensure_future(periodically_call(5, refresh_globals_from_db, app, db))
    task_manager.ensure_future(periodically_call(60, compact_agg_billing_project_users_table, app, db))
    task_manager.ensure_future(periodically_call(60, compact_agg_billing_project_users_by_date_table, app, db))
    task_manager.ensure_future(periodically_call(60, delete_committed_job_groups_inst_coll_staging_records, db))
    task_manager.ensure_future(periodically_call(60, delete_prev_cancelled_job_group_cancellable_resources_records, db))
    task_manager.ensure_future(periodically_call(60, compact_job_group_cancellable_resources_records, db))
    task_manager.ensure_future(periodically_call(60, delete_dead_job_group_cancellable_resources_records, db))


async def on_cleanup(app):
    try:
        await app['exit_stack'].aclose()
    finally:
        await asyncio.gather(*(t for t in asyncio.all_tasks() if t is not asyncio.current_task()))


def run():
    install_profiler_if_requested('batch-driver')

    app = web.Application(
        client_max_size=HTTP_CLIENT_MAX_SIZE,
        middlewares=[
            check_csrf_token,
            monitor_endpoints_middleware,
        ],
    )
    setup_aiohttp_session(app)

    setup_aiohttp_jinja2(app, 'batch.driver')
    setup_common_static_routes(routes)
    routes.static('/batch_driver/static/js', f'{DRIVER_ROOT}/static/js')
    os.makedirs(f'{DRIVER_ROOT}/static/compiled-js', exist_ok=True)
    routes.static('/batch-driver/static/compiled-js', f'{DRIVER_ROOT}/static/compiled-js')
    routes.static('/batch/static/compiled-js', f'{DRIVER_ROOT}/static/compiled-js')
    app.add_routes(routes)
    app.router.add_get("/metrics", server_stats)

    app.on_startup.append(on_startup)
    app.on_cleanup.append(on_cleanup)

    web.run_app(
        deploy_config.prefix_application(app, 'batch-driver', client_max_size=HTTP_CLIENT_MAX_SIZE),
        host='0.0.0.0',
        port=int(os.environ['PORT']),
        access_log_class=BatchDriverAccessLogger,
    )
