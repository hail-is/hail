import asyncio
import json
import logging
import os
import re
import typing
from contextlib import AsyncExitStack
from typing import Any, Dict, List, NoReturn, Optional, Union
from urllib.parse import urlparse

import aiohttp_session
import jinja2
import kubernetes_asyncio.client
import kubernetes_asyncio.client.rest
import kubernetes_asyncio.config
from aiohttp import web
from prometheus_async.aio.web import server_stats  # type: ignore

from gear import (
    Authenticator,
    Database,
    K8sCache,
    SystemPermission,
    Transaction,
    UserData,
    check_csrf_token,
    create_session,
    json_request,
    json_response,
    maybe_parse_bearer_header,
    monitor_endpoints_middleware,
    setup_aiohttp_session,
    transaction,
    version_response,
)
from gear.auth import AIOHTTPHandler, get_session_id
from gear.cloud_config import get_global_config
from gear.profiling import install_profiler_if_requested
from hailtop import __version__, httpx, uvloopx
from hailtop.auth import AzureFlow, Flow, GoogleFlow, IdentityProvider
from hailtop.config import get_deploy_config
from hailtop.hail_logging import AccessLogger
from hailtop.utils import secret_alnum_string
from web_common import (
    render_template,
    set_message,
    setup_aiohttp_jinja2,
    setup_common_static_routes,
    web_security_headers,
    web_security_headers_inline_styles,
    web_security_headers_login_page,
    web_security_headers_swagger,
)

from .auth_utils import is_valid_username, validate_credentials_secret_name_input
from .exceptions import (
    AuthUserError,
    DuplicateLoginID,
    DuplicateUsername,
    EmptyLoginID,
    InvalidRole,
    InvalidType,
    InvalidUsername,
    MultipleExistingUsers,
    MultipleUserTypes,
    NotInactiveUser,
    PreviouslyDeletedUser,
    UnknownUser,
)

log = logging.getLogger('auth')

CLOUD = get_global_config()['cloud']
DEFAULT_NAMESPACE = os.environ['HAIL_DEFAULT_NAMESPACE']
INACTIVE_USER_TIMEOUT_DAYS = int(os.environ.get('INACTIVE_USER_TIMEOUT_DAYS', '60'))
AUTH_ROOT = os.path.dirname(os.path.abspath(__file__))

is_test_deployment = DEFAULT_NAMESPACE != 'default'

deploy_config = get_deploy_config()

# Shared by every service's host like the session cookie (gear/session.py), so opting in here
# applies to batch and ci too. Set and cleared in the browser; both must use the same attributes.
REACT_UI_TRIAL_COOKIE_ATTRS = (
    f'Domain={deploy_config._domain}; Path={deploy_config._base_path or "/"}; SameSite=Lax; Secure'
)

routes = web.RouteTableDef()


async def get_internal_auth_token(request: web.Request) -> Optional[str]:
    if 'X-Hail-Internal-Authorization' in request.headers and DEFAULT_NAMESPACE == 'default':
        return maybe_parse_bearer_header(request.headers['X-Hail-Internal-Authorization'])
    return None


class LocalAuthenticator(Authenticator):
    async def _fetch_userdata(self, request: web.Request) -> Optional[UserData]:
        session_id = await get_internal_auth_token(request) or await get_session_id(request)
        if not session_id:
            return None
        return await get_userinfo(request, session_id)

    async def _check_system_permission(self, request: web.Request, permission: SystemPermission) -> bool:
        userinfo = await self._fetch_userdata(request)
        if not userinfo:
            return False

        return await check_system_permission_from_userinfo(request.app[AppKeys.DB], userinfo, permission)


auth = LocalAuthenticator()


async def user_from_login_id(db: Database, login_id: str) -> Optional[UserData]:
    users = [x async for x in db.select_and_fetchall("SELECT * FROM users WHERE login_id = %s;", login_id)]
    if len(users) == 1:
        return typing.cast(UserData, users[0])
    assert len(users) == 0, users
    return None


async def users_with_username_or_login_id(tx: Transaction, username: str, login_id: Optional[str]) -> List[dict]:
    where_conditions = ['username = %s']
    where_args = [username]

    if login_id is not None:
        where_conditions.append('login_id = %s')
        where_args.append(login_id)

    existing_users = [
        x
        async for x in tx.execute_and_fetchall(
            f"SELECT * FROM users WHERE {' OR '.join(where_conditions)} LOCK IN SHARE MODE;", where_args
        )
    ]

    return existing_users


async def check_valid_roles(tx: Transaction, roles: List[str]) -> None:
    for role in roles:
        if not isinstance(role, str):
            raise InvalidType('role', role, 'str')
        if not await tx.execute_and_fetchone("SELECT 1 FROM system_roles WHERE name = %s", (role,)):
            raise InvalidRole(role)


async def check_valid_new_user(tx: Transaction, username, login_id, roles, is_service_account) -> Optional[dict]:
    if not isinstance(username, str):
        raise InvalidType('username', username, 'str')
    if login_id is not None and not isinstance(login_id, str):
        raise InvalidType('login_id', login_id, 'str')
    if not isinstance(roles, list):
        raise InvalidType('roles', roles, 'list')
    await check_valid_roles(tx, roles)
    if not isinstance(is_service_account, bool):
        raise InvalidType('is_service_account', is_service_account, 'bool')
    if len(roles) > 0 and is_service_account:
        raise MultipleUserTypes(username)
    if not is_service_account and not login_id:
        raise EmptyLoginID(username)
    if not is_valid_username(username):
        raise InvalidUsername(username)

    existing_users = await users_with_username_or_login_id(tx, username, login_id)

    if len(existing_users) > 1:
        raise MultipleExistingUsers(username, login_id)

    if len(existing_users) == 1:
        existing_user = existing_users[0]
        expected_username = existing_user['username']
        expected_login_id = existing_user['login_id']
        if username != expected_username:
            raise DuplicateLoginID(expected_username, login_id)
        if login_id != expected_login_id:
            raise DuplicateUsername(username, expected_login_id)
        if existing_user['state'] in ('deleting', 'deleted'):
            raise PreviouslyDeletedUser(username)
        return existing_user

    return None


async def insert_new_user(
    db: Database,
    username: str,
    login_id: Optional[str],
    system_roles: list[str],
    is_service_account: bool,
    *,
    hail_identity: Optional[str] = None,
    hail_credentials_secret_name: Optional[str] = None,
) -> bool:
    @transaction(db)
    async def _insert(tx):
        existing_user = await check_valid_new_user(tx, username, login_id, system_roles, is_service_account)
        if existing_user is not None:
            return False

        await tx.execute_insertone(
            """
INSERT INTO users (state, username, login_id, is_service_account, hail_identity, hail_credentials_secret_name)
VALUES (%s, %s, %s, %s, %s, %s);
""",
            (
                'creating',
                username,
                login_id,
                is_service_account,
                hail_identity,
                hail_credentials_secret_name,
            ),
        )

        for role in system_roles:
            await tx.execute_insertone(
                """
INSERT INTO users_system_roles (user_id, role_id)
VALUES
((SELECT id FROM users WHERE username = %s), (SELECT id FROM system_roles WHERE name = %s));
""",
                (username, role),
            )

    validate_credentials_secret_name_input(hail_credentials_secret_name)
    await _insert()
    return True


def cleanup_session(session):
    def _delete(key):
        if key in session:
            del session[key]

    _delete('pending')
    _delete('login_id')
    _delete('next')
    _delete('caller')
    _delete('session_id')
    _delete('flow')


def validate_next_page_url(next_page):
    if not next_page:
        raise web.HTTPBadRequest(text='Invalid next page: empty')
    valid_next_services = ['batch', 'auth', 'ci', 'monitoring']
    valid_next_domains = [urlparse(deploy_config.external_url(s, '/')).netloc for s in valid_next_services]
    actual_next_page_domain = urlparse(next_page).netloc

    if actual_next_page_domain not in valid_next_domains:
        raise web.HTTPBadRequest(text='Invalid next page.')


@routes.get('/healthcheck')
async def get_healthcheck(_) -> web.Response:
    return web.Response()


@routes.get('/helloreact')
@web_security_headers_inline_styles
@auth.maybe_authenticated_user
async def hello_react(request: web.Request, userdata) -> web.Response:
    return await render_template('auth', request, userdata, 'hello_react.html', {'use_tailwind': True})


@routes.get('/swagger')
@web_security_headers_swagger
async def swagger(request):
    page_context = {'service': 'auth', 'base_path': deploy_config.base_path('auth')}
    return await render_template('auth', request, None, 'swagger/index.html', page_context)


@routes.get('/openapi.yaml')
@web_security_headers
async def openapi(request):
    page_context = {'base_path': deploy_config.base_path('auth'), 'spec_version': __version__}
    return await render_template('auth', request, None, 'openapi.yaml', page_context)


@routes.get('/auth/static/js/{filename}')
@web_security_headers
async def fetch_js_file(request):
    filename = request.match_info['filename']
    if filename.endswith('.js'):
        page_context = {'base_path': deploy_config.base_path('auth')}
        try:
            response = await render_template('auth', request, None, f'js/{filename}', page_context)
            response.content_type = 'application/javascript'
            return response
        except jinja2.exceptions.TemplateNotFound as error:
            raise web.HTTPNotFound() from error
    else:
        raise web.HTTPNotFound()


@routes.get('')
@routes.get('/')
@web_security_headers
@auth.maybe_authenticated_user
async def get_index(request: web.Request, userdata: Optional[UserData]) -> web.Response:
    return await render_template('auth', request, userdata, 'index.html', {})


@routes.get('/creating')
@web_security_headers
@auth.maybe_authenticated_user
async def creating_account(request: web.Request, userdata: Optional[UserData]) -> web.Response:
    db = request.app[AppKeys.DB]
    session = await aiohttp_session.get_session(request)
    if 'pending' in session:
        login_id = session['login_id']
        user = await user_from_login_id(db, login_id)

        next_url = deploy_config.external_url('auth', '/user')
        next_page = session.pop('next', next_url)
        validate_next_page_url(next_page)

        cleanup_session(session)

        if user is None:
            set_message(session, f'Account does not exist for login id {login_id}.', 'error')
            raise web.HTTPFound(deploy_config.external_url('auth', ''))

        page_context = {
            'username': user['username'],
            'state': user['state'],
            'login_id': user['login_id'],
            'inactive_timeout_days': INACTIVE_USER_TIMEOUT_DAYS,
        }

        if user['state'] in ('deleting', 'deleted'):
            return await render_template('auth', request, userdata, 'account-error.html', page_context)

        if user['state'] == 'active':
            session_id = await create_session(db, user['id'])
            session['session_id'] = session_id
            set_message(session, f'Account has been created for {user["username"]}.', 'info')
            raise web.HTTPFound(next_page)

        assert user['state'] == 'creating'
        session['pending'] = True
        session['login_id'] = login_id
        session['next'] = next_page
        return await render_template('auth', request, userdata, 'account-creating.html', page_context)

    raise web.HTTPUnauthorized()


@routes.get('/creating/wait')
@web_security_headers
async def creating_account_wait(request):
    session = await aiohttp_session.get_session(request)
    if 'pending' not in session:
        raise web.HTTPUnauthorized()
    return await _wait_websocket(request, session['login_id'])


async def _wait_websocket(request, login_id):
    app = request.app
    db = app[AppKeys.DB]

    user = await user_from_login_id(db, login_id)
    if not user:
        raise web.HTTPNotFound()

    ws = web.WebSocketResponse()
    await ws.prepare(request)

    try:
        count = 0
        user = await user_from_login_id(db, login_id)
        assert user
        while count < 10 and user['state'] == 'creating':
            user = await user_from_login_id(db, login_id)
            assert user
            await asyncio.sleep(1)
            count += 1

        if count >= 10:
            log.info(f"user {user['username']} is still in state creating")

        ready = user['state'] == 'active'

        await ws.send_str(str(int(ready)))
        return ws
    finally:
        await ws.close()


@routes.get('/signup')
@web_security_headers
async def signup(request) -> NoReturn:
    next_page = request.query.get('next', deploy_config.external_url('auth', '/user'))
    validate_next_page_url(next_page)

    flow_data = request.app[AppKeys.FLOW_CLIENT].initiate_flow(deploy_config.external_url('auth', '/oauth2callback'))

    session = await aiohttp_session.new_session(request)
    cleanup_session(session)
    session['next'] = next_page
    session['caller'] = 'signup'
    session['flow'] = flow_data

    raise web.HTTPFound(flow_data['authorization_url'])


@routes.get('/login')
@web_security_headers
async def login(request) -> NoReturn:
    next_page = request.query.get('next', deploy_config.external_url('auth', '/user'))
    validate_next_page_url(next_page)

    flow_data = request.app[AppKeys.FLOW_CLIENT].initiate_flow(deploy_config.external_url('auth', '/oauth2callback'))

    session = await aiohttp_session.new_session(request)
    cleanup_session(session)
    session['next'] = next_page
    session['caller'] = 'login'
    session['flow'] = flow_data

    raise web.HTTPFound(flow_data['authorization_url'])


@routes.get('/oauth2callback')
@web_security_headers
async def callback(request) -> web.Response:
    session = await aiohttp_session.get_session(request)
    if 'flow' not in session:
        raise web.HTTPUnauthorized()

    next_url = deploy_config.external_url('auth', '/user')
    creating_url = deploy_config.external_url('auth', '/creating')

    caller = session['caller']
    next_page = session.pop('next', next_url)
    validate_next_page_url(next_page)
    flow_dict = session['flow']
    flow_dict['callback_uri'] = deploy_config.external_url('auth', '/oauth2callback')
    cleanup_session(session)

    try:
        flow_client = request.app[AppKeys.FLOW_CLIENT]
        flow_result = flow_client.receive_callback(request, flow_dict)
        login_id = flow_result.login_id
    except asyncio.CancelledError:
        raise
    except Exception as e:
        log.exception('oauth2 callback: could not fetch and verify token')
        raise web.HTTPUnauthorized() from e

    db = request.app[AppKeys.DB]

    user = await user_from_login_id(db, login_id)

    if user is None:
        if caller == 'login':
            set_message(session, f'Account does not exist for login id {login_id}', 'error')
            raise web.HTTPFound(deploy_config.external_url('auth', ''))

        assert caller == 'signup'

        username, _ = flow_result.unverified_email.split('@')
        username = ''.join(c for c in username if c.isalnum())

        assert flow_client.organization_id() is not None
        if flow_result.organization_id != flow_client.organization_id():
            raise web.HTTPUnauthorized()

        try:
            await insert_new_user(db, username, login_id, system_roles=[], is_service_account=False)
        except AuthUserError as e:
            set_message(session, e.message, 'error')
            raise web.HTTPFound(deploy_config.external_url('auth', ''))

        session['pending'] = True
        session['login_id'] = login_id

        raise web.HTTPFound(creating_url)

    if user['state'] in ('deleting', 'deleted', 'inactive'):
        page_context = {
            'username': user['username'],
            'state': user['state'],
            'login_id': user['login_id'],
            'inactive_timeout_days': INACTIVE_USER_TIMEOUT_DAYS,
        }
        userdata = dict(user)
        userdata['system_permissions'] = {}
        userdata = typing.cast(UserData, userdata)
        return await render_template(
            'auth', request, userdata, 'account-error.html', page_context, status_code=web.HTTPUnauthorized.status_code
        )

    if user['state'] == 'creating':
        if caller == 'signup':
            set_message(session, f'Account is already creating for login id {login_id}', 'error')
        if caller == 'login':
            set_message(session, f'Account for login id {login_id} is still being created.', 'error')
        session['pending'] = True
        session['login_id'] = user['login_id']
        raise web.HTTPFound(creating_url)

    assert user['state'] == 'active'
    if caller == 'signup':
        set_message(session, f'Account has already been created for {user["username"]}.', 'info')
    session_id = await create_session(db, user['id'])
    session['session_id'] = session_id
    raise web.HTTPFound(next_page)


@routes.post('/api/v1alpha/users/{user}/create')
@auth.authenticated_users_with_permission(SystemPermission.CREATE_USERS, redirect=False)
async def create_user(request: web.Request, _) -> web.Response:
    db = request.app[AppKeys.DB]
    username = request.match_info['user']

    body = await json_request(request)
    login_id = body['login_id']
    system_roles = body['system_roles'] if 'system_roles' in body else []
    is_service_account = body['is_service_account']

    hail_identity = body.get('hail_identity')
    hail_credentials_secret_name = body.get('hail_credentials_secret_name')
    if (hail_identity or hail_credentials_secret_name) and not is_test_deployment:
        raise web.HTTPBadRequest(text='Cannot specify an existing hail identity for a new user')

    if 'is_developer' in body:
        raise web.HTTPBadRequest(text='is_developer is no longer supported. Use roles instead.')

    try:
        await insert_new_user(
            db,
            username,
            login_id,
            system_roles,
            is_service_account,
            hail_identity=hail_identity,
            hail_credentials_secret_name=hail_credentials_secret_name,
        )
    except AuthUserError as e:
        raise e.http_response()

    return web.json_response()


@routes.get('/user')
@web_security_headers_login_page
@auth.maybe_authenticated_user
async def user_page(request: web.Request, userdata: Optional[UserData]) -> web.Response:
    if userdata and request.cookies.get('hail_react_ui_trial') == '1':
        # display_name/trial_bp_name aren't declared on UserData, but are present on the underlying
        # DB row (see users.html/user.html, which read them the same way via Jinja).
        raw_userdata = typing.cast(Dict[str, Any], userdata)
        page_context = {
            'username': userdata['username'],
            'gsa_display_name': raw_userdata['display_name'],
            'trial_bp_name': raw_userdata['trial_bp_name'],
            'react_ui_cookie_attrs': REACT_UI_TRIAL_COOKIE_ATTRS,
        }
        return await render_template('auth', request, userdata, 'user_react.html', page_context)

    context_dict = {
        'cloud': CLOUD,
        'react_ui_cookie_attrs': REACT_UI_TRIAL_COOKIE_ATTRS,
        **({'next_page': request.query['next']} if 'next' in request.query else {}),
    }

    return await render_template('auth', request, userdata, 'user.html', context_dict)


async def create_copy_paste_token(db, session_id, max_age_secs=300):
    copy_paste_token = secret_alnum_string()
    await db.just_execute(
        "INSERT INTO copy_paste_tokens (id, session_id, max_age_secs) VALUES(%s, %s, %s);",
        (copy_paste_token, session_id, max_age_secs),
    )
    return copy_paste_token


@routes.post('/copy-paste-token')
@web_security_headers
@auth.authenticated_users_only()
async def get_copy_paste_token(request: web.Request, userdata: UserData) -> web.Response:
    session = await aiohttp_session.get_session(request)
    session_id = session['session_id']
    db = request.app[AppKeys.DB]
    copy_paste_token = await create_copy_paste_token(db, session_id)
    page_context = {'copy_paste_token': copy_paste_token}
    return await render_template('auth', request, userdata, 'copy-paste-token.html', page_context)


@routes.post('/api/v1alpha/copy-paste-token')
@auth.authenticated_users_only()
async def get_copy_paste_token_api(request: web.Request, _) -> web.Response:
    session_id = await get_session_id(request)
    db = request.app[AppKeys.DB]
    copy_paste_token = await create_copy_paste_token(db, session_id)
    return web.Response(body=copy_paste_token)


@routes.post('/logout')
@web_security_headers
@auth.maybe_authenticated_user
async def logout(request: web.Request, userdata: Optional[UserData]) -> NoReturn:
    if not userdata:
        raise web.HTTPFound(deploy_config.external_url('auth', ''))

    db = request.app[AppKeys.DB]
    session_id = await get_session_id(request)
    await db.just_execute('DELETE FROM sessions WHERE session_id = %s;', session_id)

    session = await aiohttp_session.get_session(request)
    cleanup_session(session)

    raise web.HTTPFound(deploy_config.external_url('auth', ''))


@routes.get('/api/v1alpha/login')
async def rest_login(request: web.Request) -> web.Response:
    callback_port = request.query['callback_port']
    callback_uri = f'http://127.0.0.1:{callback_port}/oauth2callback'
    flow_data = request.app[AppKeys.FLOW_CLIENT].initiate_flow(callback_uri)
    flow_data['callback_uri'] = callback_uri

    # keeping authorization_url and state for backwards compatibility
    return json_response({
        'flow': flow_data,
        'authorization_url': flow_data['authorization_url'],
        'state': flow_data['state'],
    })


@routes.get('/api/v1alpha/version')
@auth.maybe_authenticated_user
async def get_version(_, userdata: Optional[UserData]) -> web.Response:
    return version_response(userdata)


@routes.get('/api/v1alpha/oauth2-client')
async def hailctl_oauth_client(request):  # pylint: disable=unused-argument
    idp = IdentityProvider.GOOGLE if CLOUD in {'gcp', 'aws'} else IdentityProvider.MICROSOFT
    return json_response({'idp': idp.value, 'oauth2_client': request.app[AppKeys.HAILCTL_CLIENT_CONFIG]})


@routes.get('/api/v1alpha/support')
async def get_support(request):  # pylint: disable=unused-argument
    try:
        global_config = get_global_config()
        support_email = global_config.get('support_email', '')
    except (FileNotFoundError, OSError):
        support_email = ''
    return json_response({
        'cloud': CLOUD,
        'inactive_user_timeout_days': INACTIVE_USER_TIMEOUT_DAYS,
        'support_email': support_email,
    })


@routes.get('/roles')
@web_security_headers
@auth.authenticated_users_with_permission(SystemPermission.READ_SYSTEM_ROLES)
async def get_roles(request: web.Request, userdata: UserData) -> web.Response:
    all_system_role_assignments = await _get_system_role_assignments(request, user_id_filter=None)

    page_context = {'all_system_role_assignments': all_system_role_assignments}
    return await render_template('auth', request, userdata, 'roles.html', page_context)


@routes.post('/roles')
@web_security_headers
@auth.authenticated_users_with_permission(SystemPermission.ASSIGN_SYSTEM_ROLES)
async def post_create_role(request: web.Request, _) -> NoReturn:
    raise web.HTTPNotFound(
        text='The old unused role system has been replaced. Custom system roles are not yet implemented.'
    )


async def _get_users(db: Database, username: Optional[str] = None) -> List[dict]:
    _query = """
SELECT users.id AS user_id, username, login_id, state, is_service_account, hail_identity, last_activated, system_permissions.name AS permission_name
FROM users
LEFT JOIN users_system_roles ON users.id = users_system_roles.user_id
LEFT JOIN system_role_permissions ON users_system_roles.role_id = system_role_permissions.role_id
LEFT JOIN system_permissions ON system_role_permissions.permission_id = system_permissions.id
"""
    if username is not None:
        _query += "WHERE users.username = %s"
    _query += " ORDER BY users.id;"
    params = (username,) if username is not None else ()
    resp = [x async for x in db.select_and_fetchall(_query, params)]
    users = {}
    for user in resp:
        if user['user_id'] not in users:
            users[user['user_id']] = {
                'id': user['user_id'],
                'username': user['username'],
                'login_id': user['login_id'],
                'state': user['state'],
                'is_service_account': user['is_service_account'],
                'hail_identity': user['hail_identity'],
                'last_activated': user['last_activated'],
                'system_permissions': {user['permission_name']: True} if user['permission_name'] else {},
            }
        elif user['permission_name']:
            users[user['user_id']]['system_permissions'][user['permission_name']] = True
    result = list(users.values())
    result.sort(key=lambda x: x['id'])
    return result


@routes.get('/users')
@web_security_headers
@auth.authenticated_users_with_permission(SystemPermission.READ_USERS)
async def get_users(request: web.Request, userdata: UserData) -> web.Response:
    db = request.app[AppKeys.DB]
    users = await _get_users(db)
    system_roles = [x['name'] async for x in db.select_and_fetchall('SELECT name FROM system_roles ORDER BY name;')]
    page_context = {'users': users, 'system_roles': system_roles}
    return await render_template('auth', request, userdata, 'users.html', page_context)


@routes.post('/users')
@web_security_headers
@auth.authenticated_users_with_permission(SystemPermission.CREATE_USERS)
async def post_create_user(request: web.Request, _) -> NoReturn:
    session = await aiohttp_session.get_session(request)
    db = request.app[AppKeys.DB]
    post = await request.post()
    username = str(post['username'])
    login_id = str(post['login_id']) if 'login_id' in post else None
    system_roles_raw = post.getall('system_roles[]', [])
    system_roles = [str(role) for role in system_roles_raw]
    is_service_account = post.get('is_service_account') == '1'

    if 'is_developer' in post:
        raise web.HTTPBadRequest(text='is_developer is no longer supported. Use roles instead.')

    try:
        created_user = await insert_new_user(db, username, login_id, system_roles, is_service_account)
    except AuthUserError as e:
        set_message(session, e.message, 'error')
        raise web.HTTPFound(deploy_config.external_url('auth', '/users'))

    if created_user:
        set_message(session, f'Created user {username} {login_id}.', 'info')
    else:
        set_message(session, f'User {username} {login_id} already exists.', 'info')

    raise web.HTTPFound(deploy_config.external_url('auth', '/users'))


@routes.get('/api/v1alpha/users')
@auth.authenticated_users_with_permission(SystemPermission.READ_USERS, redirect=False)
async def rest_get_users(request: web.Request, _: UserData) -> web.Response:
    db = request.app[AppKeys.DB]
    users = await _get_users(db)

    return json_response(users)


@routes.get('/api/v1alpha/users/{user}')
@auth.authenticated_users_with_permission(SystemPermission.READ_USERS, redirect=False)
async def rest_get_user(request: web.Request, _) -> web.Response:
    db = request.app[AppKeys.DB]
    username = request.match_info['user']

    if username is None:
        raise web.HTTPBadRequest(text='Username is required')

    users = await _get_users(db, username)
    user = next((u for u in users if u['username'] == username), None)
    if user is None:
        raise web.HTTPNotFound()
    return json_response(user)


async def _delete_user(db: Database, username: str, id: Optional[str]):
    where_conditions = ['state != "deleted"', 'username = %s']
    where_args = [username]

    if id is not None:
        where_conditions.append('id = %s')
        where_args.append(id)

    n_rows = await db.execute_update(
        f"""
UPDATE users
SET state = 'deleting'
WHERE {' AND '.join(where_conditions)};
""",
        where_args,
    )

    if n_rows == 0:
        raise UnknownUser(username)


async def _invalidate_all_sessions(db: Database):
    await db.just_execute(
        'DELETE s FROM sessions s JOIN users u ON s.user_id = u.id WHERE u.is_service_account = FALSE;'
    )


@routes.post('/users/delete')
@web_security_headers
@auth.authenticated_users_with_permission(SystemPermission.DELETE_USERS)
async def delete_user(request: web.Request, _) -> NoReturn:
    session = await aiohttp_session.get_session(request)
    db = request.app[AppKeys.DB]
    post = await request.post()
    id = str(post['id'])
    username = str(post['username'])

    try:
        await _delete_user(db, username, id)
        set_message(session, f'Deleted user {id} {username}.', 'info')
    except UnknownUser:
        set_message(session, f'Delete failed, no such user {id} {username}.', 'error')

    raise web.HTTPFound(deploy_config.external_url('auth', '/users'))


@routes.delete('/api/v1alpha/users/{user}')
@auth.authenticated_users_with_permission(SystemPermission.DELETE_USERS, redirect=False)
async def rest_delete_user(request: web.Request, _) -> web.Response:
    db = request.app[AppKeys.DB]
    username = request.match_info['user']

    try:
        await _delete_user(db, username, None)
    except UnknownUser as e:
        raise e.http_response()

    return web.json_response()


async def _activate_user(db: Database, username: str, id: Optional[str]):
    where_conditions = ['state = "inactive"', 'username = %s']
    where_args = [username]

    if id is not None:
        where_conditions.append('id = %s')
        where_args.append(id)

    n_rows = await db.execute_update(
        f"""
UPDATE users
SET state = 'active', last_activated = CURRENT_TIMESTAMP(3)
WHERE {' AND '.join(where_conditions)};
""",
        where_args,
    )

    if n_rows == 0:
        raise NotInactiveUser(username)


@routes.post('/users/activate')
@web_security_headers
@auth.authenticated_users_with_permission(SystemPermission.UPDATE_USERS)
async def activate_user(request: web.Request, _) -> NoReturn:
    session = await aiohttp_session.get_session(request)
    db = request.app[AppKeys.DB]
    post = await request.post()
    id = str(post['id'])
    username = str(post['username'])

    try:
        await _activate_user(db, username, id)
        set_message(session, f'Reactivated user {id} {username}.', 'info')
    except NotInactiveUser:
        set_message(session, f'Reactivation failed, user {id} {username} is not inactive.', 'error')

    raise web.HTTPFound(deploy_config.external_url('auth', '/users'))


@routes.get('/api/v1alpha/oauth2callback')
async def rest_callback(request):
    flow_json = request.query.get('flow')
    if flow_json is None:
        # backwards compatibility with older versions of hailctl
        callback_port = request.query['callback_port']
        flow_dict = {
            'state': request.query['state'],
            'callback_uri': f'http://127.0.0.1:{callback_port}/oauth2callback',
        }
    else:
        flow_dict = json.loads(request.query['flow'])

    try:
        flow_result = request.app[AppKeys.FLOW_CLIENT].receive_callback(request, flow_dict)
    except asyncio.CancelledError:
        raise
    except Exception as e:
        log.exception('fetching and decoding token')
        raise web.HTTPUnauthorized() from e

    db = request.app[AppKeys.DB]
    users = [
        x
        async for x in db.select_and_fetchall(
            "SELECT * FROM users WHERE login_id = %s AND state = 'active';", flow_result.login_id
        )
    ]

    if len(users) != 1:
        raise web.HTTPUnauthorized()
    user = users[0]

    session_id = await create_session(db, user['id'], max_age_secs=None)

    return json_response({'token': session_id, 'username': user['username']})


@routes.post('/api/v1alpha/copy-paste-login')
async def rest_copy_paste_login(request):
    copy_paste_token = request.query['copy_paste_token']
    db = request.app[AppKeys.DB]

    @transaction(db)
    async def maybe_pop_token(tx):
        session = await tx.execute_and_fetchone(
            """
SELECT sessions.session_id AS session_id, users.username AS username FROM copy_paste_tokens
INNER JOIN sessions ON sessions.session_id = copy_paste_tokens.session_id
INNER JOIN users ON users.id = sessions.user_id
WHERE copy_paste_tokens.id = %s
  AND NOW() < TIMESTAMPADD(SECOND, copy_paste_tokens.max_age_secs, copy_paste_tokens.created)
  AND users.state = 'active';""",
            copy_paste_token,
        )
        if session is None:
            raise web.HTTPUnauthorized()
        await tx.just_execute("DELETE FROM copy_paste_tokens WHERE id = %s;", copy_paste_token)
        return session

    session = await maybe_pop_token()
    return json_response({'token': session['session_id'], 'username': session['username']})


@routes.post('/api/v1alpha/invalidate_all_sessions')
@auth.authenticated_users_with_permission(SystemPermission.UPDATE_USERS, redirect=False)
async def rest_invalidate_all_sessions(request: web.Request, _) -> web.Response:
    db = request.app[AppKeys.DB]
    await _invalidate_all_sessions(db)
    return web.Response(status=200)


@routes.post('/users/invalidate_all_sessions')
@web_security_headers
@auth.authenticated_users_with_permission(SystemPermission.UPDATE_USERS)
async def invalidate_all_sessions(request: web.Request, _) -> NoReturn:
    db = request.app[AppKeys.DB]
    await _invalidate_all_sessions(db)
    # Redirect to the user page. The session of the user calling this will have just been deleted, so this will
    # allow the user to log back in.
    raise web.HTTPFound(deploy_config.external_url('auth', '/user'))


@routes.post('/api/v1alpha/logout')
@auth.authenticated_users_only()
async def rest_logout(request: web.Request, _) -> web.Response:
    session_id = await get_session_id(request)
    db = request.app[AppKeys.DB]
    await db.just_execute('DELETE FROM sessions WHERE session_id = %s;', session_id)

    return web.Response(status=200)


async def check_inactive_user_from_login_id_or_hail_identity_id(
    db: Database, login_id_or_hail_identity_uid: str
) -> Optional[UserData]:
    users = [
        x
        async for x in db.select_and_fetchall(
            "SELECT * FROM users WHERE (login_id = %s OR hail_identity_uid = %s) AND state = 'inactive';",
            (login_id_or_hail_identity_uid, login_id_or_hail_identity_uid),
        )
    ]
    if len(users) != 1:
        return None
    userdata = dict(users[0])
    userdata['system_permissions'] = {}
    return typing.cast(UserData, userdata)


async def check_inactive_user_from_hail_session_id(db: Database, session_id: str) -> Optional[UserData]:
    users = [
        x
        async for x in db.select_and_fetchall(
            """
SELECT users.*
FROM users
INNER JOIN sessions ON users.id = sessions.user_id
WHERE users.state = 'inactive' AND sessions.session_id = %s
  AND (ISNULL(sessions.max_age_secs) OR (NOW() < TIMESTAMPADD(SECOND, sessions.max_age_secs, sessions.created)));
""",
            session_id,
        )
    ]
    if len(users) != 1:
        return None
    userdata = dict(users[0])
    userdata['system_permissions'] = {}
    return typing.cast(UserData, userdata)


async def get_userinfo(request: web.Request, auth_token: str) -> UserData:
    flow_client = request.app[AppKeys.FLOW_CLIENT]
    client_session = request.app[AppKeys.CLIENT_SESSION]

    db = request.app[AppKeys.DB]
    userdata = await get_userinfo_from_hail_session_id(request, auth_token)
    if userdata:
        await db.just_execute("UPDATE sessions SET created = NOW() WHERE session_id = %s", (auth_token,))
    else:
        hailctl_oauth_client = request.app[AppKeys.HAILCTL_CLIENT_CONFIG]
        uid = await flow_client.get_identity_uid_from_access_token(
            client_session, auth_token, oauth2_client=hailctl_oauth_client
        )
        if uid:
            userdata = await get_userinfo_from_login_id_or_hail_identity_id(request, uid)

    if userdata:
        current_uid = userdata['id']
        await db.execute_update(
            """
UPDATE users
SET last_activated = CURRENT_TIMESTAMP(3)
WHERE id = %s;
""",
            current_uid,
        )
        return userdata

    raise web.HTTPUnauthorized()


async def get_userinfo_from_login_id_or_hail_identity_id(
    request: web.Request, login_id_or_hail_identity_uid: str
) -> UserData:
    db = request.app[AppKeys.DB]

    inactive_user = await check_inactive_user_from_login_id_or_hail_identity_id(db, login_id_or_hail_identity_uid)
    if inactive_user is not None:
        log.info(
            f'Inactive user {inactive_user["username"]} found for login id or Hail identity id {login_id_or_hail_identity_uid}.'
        )
        raise web.HTTPForbidden(
            text='Your Hail account is inactive. Please contact a Hail administrator to reactivate.',
            headers={'X-Hail-Auth-Reason': 'inactive-account'},
        )

    users = [
        x
        async for x in db.select_and_fetchall(
            """
SELECT users.*
FROM users
WHERE (users.login_id = %s OR users.hail_identity_uid = %s) AND users.state = 'active'
""",
            (login_id_or_hail_identity_uid, login_id_or_hail_identity_uid),
        )
    ]

    if len(users) != 1:
        log.info('Unknown login id or hail identity')
        raise web.HTTPUnauthorized()

    user = users[0]

    # Fetch user's system permissions
    permissions = [
        x['name']
        async for x in db.select_and_fetchall(
            """
SELECT sp.name
FROM users_system_roles usr
JOIN system_roles sr ON usr.role_id = sr.id
JOIN system_role_permissions srp ON srp.role_id = sr.id
JOIN system_permissions sp ON sp.id = srp.permission_id
WHERE usr.user_id = %s
""",
            user['id'],
        )
    ]

    # Convert to UserData format with system permissions
    userdata = dict(user)
    userdata['system_permissions'] = {perm: True for perm in permissions}

    return typing.cast(UserData, userdata)


async def get_userinfo_from_hail_session_id(request: web.Request, session_id: str) -> Optional[UserData]:
    # b64 encoding of 32-byte session ID is 44 bytes
    if len(session_id) != 44:
        return None

    db = request.app[AppKeys.DB]
    inactive_user = await check_inactive_user_from_hail_session_id(db, session_id)
    if inactive_user is not None:
        log.info(f'Inactive user {inactive_user["username"]} found for Hail session.')
        raise web.HTTPForbidden(
            text='Your Hail account is inactive. Please contact a Hail administrator to reactivate.',
            headers={'X-Hail-Auth-Reason': 'inactive-account'},
        )

    users = [
        x
        async for x in db.select_and_fetchall(
            """
SELECT users.*
FROM users
INNER JOIN sessions ON users.id = sessions.user_id
WHERE users.state = 'active' AND sessions.session_id = %s AND (ISNULL(sessions.max_age_secs) OR (NOW() < TIMESTAMPADD(SECOND, sessions.max_age_secs, sessions.created)));
""",
            session_id,
            'get_userinfo',
        )
    ]

    if len(users) != 1:
        return None

    user = users[0]

    # Fetch user's system permissions
    permissions = [
        x['name']
        async for x in db.select_and_fetchall(
            """
SELECT sp.name
FROM users_system_roles usr
JOIN system_roles sr ON usr.role_id = sr.id
JOIN system_role_permissions srp ON srp.role_id = sr.id
JOIN system_permissions sp ON sp.id = srp.permission_id
WHERE usr.user_id = %s
""",
            user['id'],
        )
    ]

    # Convert to UserData format with system permissions
    userdata = dict(user)
    userdata['system_permissions'] = {perm: True for perm in permissions}

    return typing.cast(UserData, userdata)


@routes.get('/api/v1alpha/userinfo')
@auth.authenticated_users_only()
async def userinfo(_, userdata: UserData) -> web.Response:
    return json_response(userdata)


@routes.get('/api/v1alpha/check_system_permission', name='check_system_permission')
@auth.authenticated_users_only()
async def check_system_permission(request: web.Request, userdata: UserData) -> web.Response:
    permission_name = request.query.get('permission')
    if not permission_name:
        raise web.HTTPBadRequest(text='Missing required query parameter: permission')

    try:
        permission = SystemPermission.from_string(permission_name)
    except ValueError as exc:
        raise web.HTTPBadRequest(text='Unknown system permission') from exc

    db = request.app[AppKeys.DB]

    has_permission = await check_system_permission_from_userinfo(db, userdata, permission)

    return json_response({'has_permission': has_permission})


@routes.route('*', '/api/v1alpha/verify_system_permission', name='verify_system_permission')
@auth.authenticated_users_only()
async def verify_system_permission(request: web.Request, userdata: UserData) -> web.Response:
    permission_name = request.query.get('permission')
    if not permission_name:
        raise web.HTTPBadRequest(text='Missing required query parameter: permission')

    try:
        permission = SystemPermission.from_string(permission_name)
    except ValueError as exc:
        raise web.HTTPBadRequest(text='Unknown system permission') from exc

    db = request.app[AppKeys.DB]

    has_permission = await check_system_permission_from_userinfo(db, userdata, permission)

    if not has_permission:
        raise web.HTTPUnauthorized()

    return web.Response(status=200)


async def check_system_permission_from_userinfo(db: Database, userinfo: UserData, permission: SystemPermission) -> bool:
    """Check if a user has a specific system permission based on their userinfo."""

    # Get user's system roles from the users_system_roles table
    user_permissions = [
        x['permission_name']
        async for x in db.select_and_fetchall(
            """
SELECT sp.name AS permission_name
FROM users_system_roles usr
JOIN system_roles sr ON usr.role_id = sr.id
JOIN system_role_permissions srp ON srp.role_id = sr.id
JOIN system_permissions sp ON sp.id = srp.permission_id
WHERE usr.user_id = %s
""",
            userinfo['id'],
        )
    ]

    # Check if user has the requested permission through any of their roles
    for user_permission in user_permissions:
        if user_permission == permission.value:
            return True

    return False


@routes.get('/api/v1alpha/system_roles/me')
@auth.authenticated_users_only()
async def get_system_roles_for_me(request: web.Request, userdata: UserData) -> web.Response:
    user_roles_permissions = await _get_system_role_assignments(request, user_id_filter=userdata['id'])
    return json_response(user_roles_permissions)


@routes.get('/api/v1alpha/system_roles/{user_id}')
@auth.authenticated_users_with_permission(SystemPermission.READ_SYSTEM_ROLES, redirect=False)
async def get_system_roles_for_user(request: web.Request, _) -> web.Response:
    user_id = request.match_info['user_id']

    user_roles_permissions = await _get_system_role_assignments(request, user_id)
    return json_response(user_roles_permissions)


@routes.patch('/api/v1alpha/system_roles/{user_id}')
@auth.authenticated_users_with_permission(SystemPermission.ASSIGN_SYSTEM_ROLES, redirect=False)
async def patch_system_roles_for_user(request: web.Request, _) -> web.Response:
    user_id = request.match_info['user_id']
    body = await json_request(request)

    # Validate request body
    if 'role_addition' not in body and 'role_removal' not in body:
        raise web.HTTPBadRequest(text='Request body must contain either "role_addition" or "role_removal" field')

    if 'role_addition' in body and 'role_removal' in body:
        raise web.HTTPBadRequest(text='Request body cannot contain both "role_addition" and "role_removal" fields')

    db = request.app[AppKeys.DB]

    # Verify user exists - and get a user record - from either ID or unique username:
    if isinstance(user_id, int):
        user = await db.select_and_fetchone("SELECT id, username, state FROM users WHERE id = %s", (user_id,))
    else:
        user = await db.select_and_fetchone("SELECT id, username, state FROM users WHERE username = %s", (user_id,))

    if not user:
        raise web.HTTPNotFound(text='User not found')

    @transaction(db)
    async def modify_roles(tx):
        if 'role_addition' in body:
            if user['state'] != 'active':
                raise web.HTTPBadRequest(text=f'Cannot add roles to user {user["username"]} with state {user["state"]}')
            role_name = body['role_addition']

            # Check if user already has this role
            existing_role = await tx.execute_and_fetchone(
                """
SELECT 1 FROM users_system_roles usr
JOIN system_roles sr ON usr.role_id = sr.id
WHERE usr.user_id = %s AND sr.name = %s
""",
                (user['id'], role_name),
            )

            if existing_role:
                raise web.HTTPConflict(text=f'User {user["username"]} already has role {role_name}')

            # Get role ID and add the role
            role_record = await tx.execute_and_fetchone("SELECT id FROM system_roles WHERE name = %s", (role_name,))
            if not role_record:
                raise web.HTTPInternalServerError(text=f'System role {role_name} not found in database')

            await tx.execute_insertone(
                "INSERT INTO users_system_roles (user_id, role_id) VALUES (%s, %s)", (user['id'], role_record['id'])
            )

            return {'action': 'added', 'role': role_name, 'user': user['username']}

        elif 'role_removal' in body:
            role_name = body['role_removal']

            # Check if user has this role
            existing_role = await tx.execute_and_fetchone(
                """
SELECT 1 FROM users_system_roles usr
JOIN system_roles sr ON usr.role_id = sr.id
WHERE usr.user_id = %s AND sr.name = %s
""",
                (user['id'], role_name),
            )

            if not existing_role:
                raise web.HTTPConflict(text=f'User {user["username"]} does not have role {role_name}')

            # Remove the role
            await tx.execute_update(
                """
DELETE usr FROM users_system_roles usr
JOIN system_roles sr ON usr.role_id = sr.id
WHERE usr.user_id = %s AND sr.name = %s
""",
                (user['id'], role_name),
            )

            return {'action': 'removed', 'role': role_name, 'user': user['username']}

    result = await modify_roles()
    return json_response(result)


@routes.get('/api/v1alpha/system_roles/all')
@auth.authenticated_users_with_permission(SystemPermission.READ_SYSTEM_ROLES, redirect=False)
async def get_all_system_role_assignments(request: web.Request, _userdata: UserData) -> web.Response:
    # Note: userdata provided by authenticating wrapper, but is otherwise unused in function.
    system_roles_for_everyone = await _get_system_role_assignments(request, user_id_filter=None)
    return json_response(system_roles_for_everyone)


async def _get_system_role_assignments(request: web.Request, user_id_filter: Optional[Union[str, int]] = None) -> dict:
    db = request.app[AppKeys.DB]

    query = """
SELECT sr.name AS role_name, users.username, sp.name AS permission_name
FROM users
JOIN users_system_roles usr ON usr.user_id = users.id
JOIN system_roles sr ON usr.role_id = sr.id
JOIN system_role_permissions srp ON srp.role_id = sr.id
JOIN system_permissions sp ON sp.id = srp.permission_id
"""

    params = ()
    if user_id_filter is not None:
        if isinstance(user_id_filter, str):
            # Technically unnecessary, but unpack the optional to satisfy pyright:
            filter_str = str(user_id_filter)
            try:
                user_id_filter = int(filter_str)
                query += " WHERE users.id = %s"
                params = (user_id_filter,)
            except ValueError:
                query += " WHERE users.username = %s"
                params = (filter_str,)
        elif isinstance(user_id_filter, int):
            query += " WHERE users.id = %s"
            params = (user_id_filter,)
        else:
            raise web.HTTPBadRequest(text='Invalid user_id_filter')

    # Get all system roles
    system_role_entries = [x async for x in db.select_and_fetchall(query, params)]

    result = {}
    for role in system_role_entries:
        role_name = role['role_name']
        permission_name = role['permission_name']
        username = role['username']

        if role_name not in result:
            result[role_name] = {}
            result[role_name]['users'] = []
            result[role_name]['permissions'] = []

        if username not in result[role_name]['users']:
            result[role_name]['users'].append(username)

        if permission_name not in result[role_name]['permissions']:
            result[role_name]['permissions'].append(permission_name)

    return result


class AppKeys:
    DB = web.AppKey('db', Database)
    CLIENT_SESSION = web.AppKey('client_session', httpx.ClientSession)
    FLOW_CLIENT = web.AppKey('flow_client', Flow)
    HAILCTL_CLIENT_CONFIG = web.AppKey('hailctl_client_config', dict)
    K8S_CLIENT = web.AppKey('k8s_client', kubernetes_asyncio.client.CoreV1Api)
    K8S_CACHE = web.AppKey('k8s_cache', K8sCache)
    EXIT_STACK = web.AppKey('exit_stack', AsyncExitStack)


async def on_startup(app):
    exit_stack = AsyncExitStack()
    app[AppKeys.EXIT_STACK] = exit_stack

    db = Database()
    await db.async_init(maxsize=50)
    exit_stack.push_async_callback(db.async_close)
    app[AppKeys.DB] = db

    app[AppKeys.CLIENT_SESSION] = httpx.client_session()
    exit_stack.push_async_callback(app[AppKeys.CLIENT_SESSION].close)

    credentials_file = '/auth-oauth2-client-secret/client_secret.json'
    if CLOUD == 'gcp':
        app[AppKeys.FLOW_CLIENT] = GoogleFlow(credentials_file)
    else:
        assert CLOUD == 'azure'
        app[AppKeys.FLOW_CLIENT] = AzureFlow(credentials_file)

    with open('/auth-oauth2-client-secret/hailctl_client_secret.json', 'r', encoding='utf-8') as f:
        app[AppKeys.HAILCTL_CLIENT_CONFIG] = json.loads(f.read())

    kubernetes_asyncio.config.load_incluster_config()
    app[AppKeys.K8S_CLIENT] = kubernetes_asyncio.client.CoreV1Api()
    exit_stack.push_async_callback(app[AppKeys.K8S_CLIENT].api_client.rest_client.pool_manager.close)

    app[AppKeys.K8S_CACHE] = K8sCache(app[AppKeys.K8S_CLIENT])


async def on_cleanup(app):
    await app[AppKeys.EXIT_STACK].aclose()


class AuthAccessLogger(AccessLogger):
    def __init__(self, logger: logging.Logger, log_format: str):
        super().__init__(logger, log_format)
        self.exclude = [
            (endpoint[0], re.compile(deploy_config.base_path('auth') + endpoint[1]))
            for endpoint in [
                ('GET', '/api/v1alpha/userinfo'),
            ]
        ]

    def log(self, request, response, time):
        for method, path_expr in self.exclude:
            if path_expr.fullmatch(request.path) and method == request.method:
                return

        super().log(request, response, time)


@web.middleware
async def auth_check_csrf_token(request: web.Request, handler: AIOHTTPHandler):
    # The below are used by gateway / Envoy reverse proxies for auth checks, but
    # Envoy calls those auth endpoints with the same HTTP method as the original
    # user's request. In the case where a user is trying to POST to a protected
    # service, that will additionally trigger a CSRF check on the auth endpoint
    # which cannot always be conducted if, for example, the backend service is
    # Grafana which conducts its own CSRF mitigations separate from our own.
    # These auth endpoints are not CSRF-vulnerable so we opt out of CSRF-token
    # validation.
    # See: https://github.com/envoyproxy/envoy/issues/5357
    envoy_auth_endpoints = {
        request.app.router[name].canonical for name in ('check_system_permission', 'verify_system_permission')
    }
    if request.path in envoy_auth_endpoints:
        return await handler(request)

    return await check_csrf_token(request, handler)


def run():
    uvloopx.install()

    install_profiler_if_requested('auth')

    app = web.Application(
        middlewares=[
            auth_check_csrf_token,
            monitor_endpoints_middleware,
        ]
    )

    setup_aiohttp_jinja2(app, 'auth', jinja2.FileSystemLoader(f'{AUTH_ROOT}/static/'))
    setup_aiohttp_session(app)

    setup_common_static_routes(routes)
    os.makedirs(f'{AUTH_ROOT}/static/compiled-js', exist_ok=True)
    routes.static('/auth/static/compiled-js', f'{AUTH_ROOT}/static/compiled-js')
    app.add_routes(routes)
    app.router.add_get("/metrics", server_stats)

    app.on_startup.append(on_startup)
    app.on_cleanup.append(on_cleanup)

    web.run_app(
        deploy_config.prefix_application(app, 'auth'),
        host='0.0.0.0',
        port=443,
        access_log_class=AuthAccessLogger,
        ssl_context=deploy_config.server_ssl_context(),
    )
