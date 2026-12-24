import asyncio
import os
import re

import aiohttp_jinja2
import jinja2
from hailtop import httpx
from hailtop.config import get_deploy_config
from hailtop.auth import hail_credentials
from hailtop.aiocloud.common import Session
from gear import new_csrf_token, SystemPermission

from web_common import (
    base_context,
    setup_common_static_routes,
    web_security_headers,
    web_security_headers_inline_styles,
    web_security_headers_swagger,
)
from web_common.web_common import WEB_COMMON_ROOT, TAILWIND_SERVICES

from aiohttp import web
import aiohttp_session
from aiohttp_session.cookie_storage import EncryptedCookieStorage

deploy_config = get_deploy_config()

# All services the devserver can proxy to
ALL_SERVICES: frozenset[str] = frozenset(['batch', 'batch-driver', 'ci', 'monitoring', 'auth'])

# Service name → Python module for template loading (only services that differ)
MODULES: dict[str, str] = {'batch': 'batch.front_end', 'batch-driver': 'batch.driver'}

# Per-service jinja2 app keys — needed to avoid template-name conflicts between services
_SERVICE_APP_KEYS: dict[str, web.AppKey] = {svc: web.AppKey(f'jinja_{svc}', jinja2.Environment) for svc in ALL_SERVICES}

routes = web.RouteTableDef()
setup_common_static_routes(routes)

# With base_path = '/<service>', templates generate '/<service>/<svc-name>/static/...'
# so static routes must carry both the service prefix and the hardcoded service path.
_ALL_STATIC_DIRS: list[tuple[str, str]] = [
    ('/batch/batch/static/compiled-js', 'batch/batch/front_end/static/compiled-js'),
    ('/batch/batch/static/js', 'batch/batch/front_end/static/js'),
    ('/batch-driver/batch/static/compiled-js', 'batch/batch/driver/static/compiled-js'),
    ('/batch-driver/batch-driver/static/compiled-js', 'batch/batch/driver/static/compiled-js'),
    ('/batch-driver/batch_driver/static/js', 'batch/batch/driver/static/js'),
    ('/ci/ci/static/compiled-js', 'ci/ci/static/compiled-js'),
    ('/monitoring/monitoring/static/compiled-js', 'monitoring/monitoring/static/compiled-js'),
    ('/auth/auth/static/compiled-js', 'auth/auth/static/compiled-js'),
    ('/auth/auth/static/js', 'auth/auth/static/js'),
]
for _path, _directory in _ALL_STATIC_DIRS:
    routes.static(_path, _directory)

# Serve the shared swagger bundle directly from the esbuild output dir so that
# ui-js-watch-swagger live-reloads without needing to copy files across services.
_SWAGGER_JS = 'services/ui/dist/shared/swagger.js'
_SWAGGER_CSS = 'services/ui/dist/shared/swagger.css'
_SWAGGER_SVCPATHS = [
    ('batch', 'batch'),
    ('batch-driver', 'batch-driver'),
    ('ci', 'ci'),
    ('monitoring', 'monitoring'),
    ('auth', 'auth'),
]
for _svc, _svc_path in _SWAGGER_SVCPATHS:

    async def _swagger_js_handler(_req: web.Request, f: str = _SWAGGER_JS) -> web.Response:
        return web.FileResponse(f)

    async def _swagger_css_handler(_req: web.Request, f: str = _SWAGGER_CSS) -> web.Response:
        return web.FileResponse(f)

    routes.get(f'/{_svc}/{_svc_path}/static/compiled-js/swagger.js')(_swagger_js_handler)
    routes.get(f'/{_svc}/{_svc_path}/static/compiled-js/swagger.css')(_swagger_css_handler)


# common_static must also be service-prefixed
_WEB_COMMON_STATIC = f'{WEB_COMMON_ROOT}/static'
for _svc in ALL_SERVICES:
    routes.static(f'/{_svc}/common_static', _WEB_COMMON_STATIC)

_IS_DEVELOPER_ENV = os.getenv('IS_DEVELOPER')
IS_DEVELOPER: bool | None = (
    None if _IS_DEVELOPER_ENV is None else _IS_DEVELOPER_ENV.lower() not in ('0', 'false', 'no', '')
)

_FAKE_DEV_USERDATA = {'username': 'dev', 'system_permissions': {p.value: True for p in SystemPermission}}

BC = web.AppKey('backend_client', Session)

# ci's PR retry endpoint is not idempotent (each call invalidates the PR's current batch and
# kicks off a new one) and can legitimately take far longer than the client's default timeout,
# since it blocks on the whole build-submission pipeline. The default Session retries any
# transient error (including a client-side timeout) for every method, so without this override a
# slow-but-successful retry gets silently resubmitted once the default timeout elapses, and the
# resubmission fails because the first call already cleared the PR's batch.
_NON_IDEMPOTENT_LONG_TIMEOUT_ROUTES = ((re.compile(r'^/ci/api/v1alpha/watched_branches/[^/]+/prs/\d+/retry$'), 'POST'),)


def _service_from_path(path: str) -> str | None:
    first_segment = path.lstrip('/').split('/')[0]
    return first_segment if first_segment in ALL_SERVICES else None


def _backend_url(service: str, raw_path: str) -> str:
    """Strip the /<service> prefix from the devserver path before forwarding."""
    prefix = f'/{service}'
    stripped = raw_path[len(prefix) :] if raw_path.startswith(prefix) else raw_path
    if stripped and not stripped.startswith('/'):
        stripped = '/' + stripped
    return deploy_config.external_url(service, stripped or '/')


# Pages served from local templates (React shell with client-side data fetching).
# Paths include the service prefix that matches the new URL model. Any {placeholder}
# in the path is pulled from the URL via match_info and merged into extra_page_context.
# Tuple: (service, verb, path, template, extra_page_context)
_LOCAL_REACT_ROUTES: list[tuple[str, str, str, str, dict]] = [
    ('monitoring', 'GET', '/monitoring/cost-analysis', 'cost_analysis.html', {}),
    ('auth', 'GET', '/auth/helloreact', 'hello_react.html', {}),
    # classic page_context holds `jpim`/`pools`/`instances` (manager/model objects, not dicts) — not JSON-serializable
    ('batch-driver', 'GET', '/batch-driver/', 'index_react.html', {}),
    ('batch-driver', 'GET', '/batch-driver', 'index_react.html', {}),
    ('batch-driver', 'GET', '/batch-driver/swagger', 'swagger/index.html', {}),
    ('ci', 'GET', '/ci/flaky_tests', 'flaky_tests.html', {}),
    ('ci', 'GET', '/ci/watched_branches/{watched_branch_index}/prs', 'prs.html', {}),
    # classic page_context holds `pr`/`wb` directly (a PR/WatchedBranch instance, not a dict) — not JSON-serializable
    ('ci', 'GET', '/ci/watched_branches/{watched_branch_index}/pr/{pr_number}', 'pr_react.html', {}),
    ('batch', 'GET', '/batch/swagger', 'swagger/index.html', {}),
    ('ci', 'GET', '/ci/swagger', 'swagger/index.html', {}),
    ('monitoring', 'GET', '/monitoring/swagger', 'swagger/index.html', {}),
    ('auth', 'GET', '/auth/swagger', 'swagger/index.html', {}),
    # TODO: remove these two once the deployed batch backend has the /batches React branch (and
    # stop forcing hail_react_ui_trial in _proxy). Until then the backend's `/` redirect lands on the
    # classic /batches context, which the opt-in cookie can't override.
    ('batch', 'GET', '/batch', 'batches_react.html', {}),
    ('batch', 'GET', '/batch/', 'batches_react.html', {}),
    ('batch', 'GET', '/batch/batches', 'batches_react.html', {}),
    ('batch', 'GET', '/batch/batches/{batch_id}', 'batch_react.html', {}),
    ('batch', 'GET', '/batch/batches/{batch_id}/jobs/{job_id}', 'job_react.html', {}),
    ('batch', 'GET', '/batch/billing', 'billing_react.html', {}),
    ('batch', 'GET', '/batch/billing_projects', 'billing_projects_react.html', {}),
]

for _service, _verb, _path, _template, _extra_ctx in _LOCAL_REACT_ROUTES:

    async def _local_handler(  # pylint: disable=dangerous-default-value
        request: web.Request,
        _s: str = _service,
        _t: str = _template,
        _ctx: dict = _extra_ctx,
    ) -> web.Response:
        page_context = {'use_tailwind': True, **_ctx, **request.match_info}
        return await _render_html(request, _s, _FAKE_DEV_USERDATA, _t, page_context)

    if _template.startswith('swagger/'):
        _decorator = web_security_headers_swagger
    elif _template in ('index_react.html', 'cost_analysis.html', 'pr_react.html', 'job_react.html'):
        _decorator = web_security_headers_inline_styles
    else:
        _decorator = web_security_headers
    routes.route(_verb, _path)(_decorator(_local_handler))


@routes.get('/batch/billing/quotes')
@web_security_headers
async def dev_quotes(request: web.Request) -> web.Response:
    return await _render_html(request, 'batch', _FAKE_DEV_USERDATA, 'quotes_react.html', {'can_create': True})


@routes.get('/batch/billing_projects/{name}')
@web_security_headers
async def dev_billing_project(request: web.Request) -> web.Response:
    bp_name = request.match_info['name']
    return await _render_html(
        request,
        'batch',
        _FAKE_DEV_USERDATA,
        'billing_project_react.html',
        {
            'bp_name': bp_name,
            'billing_role': 'global_bm',
        },
    )


@routes.get('/batch/billing/quotes/{name}')
@web_security_headers
async def dev_quote(request: web.Request) -> web.Response:
    quote_name = request.match_info['name']
    return await _render_html(
        request,
        'batch',
        _FAKE_DEV_USERDATA,
        'quote_react.html',
        {
            'quote_name': quote_name,
            'billing_role': 'global_bm',
        },
    )


# The real /ci/prs redirects to the only watched branch's list, or lists the branches when there
# are several. Redirect locally so the browser lands on the local branch URL without needing the
# route deployed upstream; assumes the single-branch case.
@routes.get('/ci/prs')
async def ci_prs_redirect(_request: web.Request) -> web.Response:
    raise web.HTTPFound('/ci/watched_branches/0/prs')


# Like the real CI index, serve the React dashboard only when the opt-in cookie is set.
@routes.get('/ci')
@routes.get('/ci/')
@web_security_headers
async def ci_index(request: web.Request) -> web.Response:
    if request.cookies.get('hail_react_ui_trial') == '1':
        return await _render_html(request, 'ci', _FAKE_DEV_USERDATA, 'dashboard.html', {'use_tailwind': True})
    return await _render_html(request, 'ci', **await _proxy(request, 'ci'))


@routes.view('/{service:[^/]+}/api/{route:.*}')
@web_security_headers
async def default_proxied_api_route(request: web.Request) -> web.Response:
    service = request.match_info['service']
    if service not in ALL_SERVICES:
        raise web.HTTPNotFound()
    backend_client = request.app[BC]
    backend_route = _backend_url(service, request.raw_path)
    request_kwargs = {}
    for pattern, method in _NON_IDEMPOTENT_LONG_TIMEOUT_ROUTES:
        if request.method == method and pattern.match(request.path):
            request_kwargs = {'retry': False, 'timeout': 120}
            break
    _SKIP = {'host', 'content-length', 'cookie', 'authorization', 'transfer-encoding'}
    forward_headers = {k: v for k, v in request.headers.items() if k.lower() not in _SKIP}
    try:
        async with await backend_client.request(
            request.method,
            backend_route,
            headers=forward_headers,
            # Buffered so the upstream request carries a Content-Length; a stream is sent chunked, which the
            # backend treats as a body even when empty.
            data=await request.read(),
            **request_kwargs,
        ) as resp:
            body = await resp.read()
            content_type = resp.content_type
    except httpx.ClientResponseError as e:
        return web.Response(status=e.status, text=e.body, content_type='text/plain')
    return web.Response(body=body, content_type=content_type)


@routes.get('/{service:[^/]+}/openapi.yaml')
async def openapi_yaml_route(request: web.Request) -> web.Response:
    service = request.match_info['service']
    if service not in ALL_SERVICES:
        raise web.HTTPNotFound()
    backend_client = request.app[BC]
    backend_route = _backend_url(service, request.raw_path)
    try:
        async with await backend_client.request(request.method, backend_route) as resp:
            body = await resp.read()
    except httpx.ClientResponseError as e:
        if e.status == 404:
            raise web.HTTPNotFound()
        raise
    # Force text/yaml so adev's livereload injector (which targets text/html) leaves it alone.
    return web.Response(body=body, content_type='text/yaml')


@routes.get('/{service:[^/]+}/batches/{batch_id}/jobs/{job_id}/jvm_profile')
async def jvm_profile_passthrough(request: web.Request) -> web.Response:
    service = request.match_info['service']
    if service not in ALL_SERVICES:
        raise web.HTTPNotFound()
    backend_client = request.app[BC]
    backend_route = _backend_url(service, request.raw_path)
    headers = {}
    if request.cookies:
        headers['Cookie'] = '; '.join(f'{k}={v}' for k, v in request.cookies.items())
    try:
        async with await backend_client.request(request.method, backend_route, headers=headers) as resp:
            body = await resp.read()
            content_disposition = resp.headers.get('Content-Disposition', '')
    except httpx.ClientResponseError as e:
        if e.status == 404:
            raise web.HTTPNotFound()
        raise
    return web.Response(body=body, content_type='text/html', headers={'Content-Disposition': content_disposition})


@routes.view('/{route:.*}')
@web_security_headers
async def default_proxied_web_route(request: web.Request) -> web.Response:
    service = _service_from_path(request.path)
    if service is None:
        raise web.HTTPNotFound()
    return await _render_html(request, service, **await _proxy(request, service))


async def _proxy(request: web.Request, service: str) -> dict:
    backend_client = request.app[BC]
    backend_route = _backend_url(service, request.raw_path)
    headers = {'x-hail-return-jinja-context': '1'}
    # TODO: remove once the React UI is the default; until then the devserver
    # always asks the backend for the React version of pages that have one.
    cookies = {**request.cookies, 'hail_react_ui_trial': '1'}
    headers['Cookie'] = '; '.join(f'{k}={v}' for k, v in cookies.items())
    try:
        async with await backend_client.request(request.method, backend_route, headers=headers) as resp:
            return await resp.json()
    except httpx.ClientResponseError as e:
        if e.status == 404:
            raise web.HTTPNotFound()
        raise


async def _render_html(
    request: web.Request,
    service: str,
    userdata,
    file: str,
    page_context: dict,
    status_code: int = 200,
) -> web.Response:
    page_context['base_path'] = f'/{service}'
    page_context.setdefault('service', service)
    if IS_DEVELOPER is not None:
        all_permissions = {p.value: IS_DEVELOPER for p in SystemPermission}
        page_context['system_permissions'] = all_permissions
        if userdata:
            userdata = dict(userdata)
            userdata['system_permissions'] = all_permissions

    if '_csrf' in request.cookies:
        csrf_token = request.cookies['_csrf']
    else:
        csrf_token = new_csrf_token()

    session = await aiohttp_session.get_session(request)
    context = base_context(session, userdata, service)
    context.update({
        'base_url': f'/{service}',
        'auth_base_url': '/auth',
        'batch_base_url': '/batch',
        'batch_driver_base_url': '/batch-driver',
        'ci_base_url': '/ci',
        'monitoring_base_url': '/monitoring',
    })
    context.update(page_context)
    context['use_tailwind'] = page_context.get('use_tailwind', service in TAILWIND_SERVICES)
    context['csrf_token'] = csrf_token

    response = aiohttp_jinja2.render_template(
        file, request, context, app_key=_SERVICE_APP_KEYS[service], status=status_code
    )
    response.set_cookie('_csrf', csrf_token, secure=True, httponly=True, samesite='strict')
    return response


async def on_startup(app: web.Application) -> None:
    app[BC] = Session(credentials=hail_credentials())

    # Local React pages derive user-scoped defaults from the rendered username (e.g. /batches'
    # `user = <me>` query), so it has to match whoever the proxied API calls authenticate as.
    async def _fetch_username() -> str:
        async with await app[BC].get(deploy_config.external_url('auth', '/api/v1alpha/userinfo')) as resp:
            return (await resp.json())['username']

    try:
        _FAKE_DEV_USERDATA['username'] = await asyncio.wait_for(_fetch_username(), timeout=10)
    except Exception as e:  # pylint: disable=broad-exception-caught
        print(f'dev_proxy: could not look up username, falling back to {_FAKE_DEV_USERDATA["username"]!r}: {e}')


async def on_cleanup(app: web.Application) -> None:
    await app[BC].close()


@web.middleware
async def dev_csp_middleware(request: web.Request, handler):
    response = await handler(request)
    csp = response.headers.get('Content-Security-Policy', '')
    if csp:
        csp = csp.replace('script-src ', 'script-src http://localhost:8001 ')
        csp = csp.replace('connect-src ', 'connect-src ws://localhost:8001 ')
        response.headers['Content-Security-Policy'] = csp
    return response


app = web.Application(middlewares=[dev_csp_middleware])

# Set up a separate jinja2 env per service to avoid template-name conflicts
for _svc in ALL_SERVICES:
    _module = MODULES.get(_svc, _svc)
    _env = aiohttp_jinja2.setup(
        app,
        loader=jinja2.ChoiceLoader([jinja2.PackageLoader('web_common'), jinja2.PackageLoader(_module)]),
        app_key=_SERVICE_APP_KEYS[_svc],
    )
    _env.add_extension('jinja2.ext.do')

app.add_routes(routes)
app.on_startup.append(on_startup)
app.on_cleanup.append(on_cleanup)
aiohttp_session.setup(app, EncryptedCookieStorage(b'Thirty  two  length  bytes  key.'))

if __name__ == '__main__':
    web.run_app(app)
