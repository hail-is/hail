from unittest.mock import AsyncMock, MagicMock

import pytest

from hailtop.batch_client.aioclient import BatchClient

NAME = 'Smith lab #2 / a?b%'
ENCODED = 'Smith%20lab%20%232%20%2F%20a%3Fb%25'


@pytest.fixture
def client():
    c = BatchClient('', 'http://batch', session=MagicMock(), headers={})
    c._request = AsyncMock()  # type: ignore[method-assign]
    return c


@pytest.mark.parametrize(
    'call, method, path',
    [
        (lambda c: c.create_quote(NAME, 'co', 1.0), 'post', f'/api/v1alpha/quotes/{ENCODED}'),
        (lambda c: c.get_quote(NAME), 'get', f'/api/v1alpha/quotes/{ENCODED}'),
        (lambda c: c.edit_quote(NAME, pi_name='x'), 'patch', f'/api/v1alpha/quotes/{ENCODED}'),
        (lambda c: c.add_quote_manager(NAME, 'u'), 'post', f'/api/v1alpha/quotes/{ENCODED}/managers'),
        (
            lambda c: c.remove_quote_manager(NAME, 'u/v'),
            'delete',
            f'/api/v1alpha/quotes/{ENCODED}/managers/u%2Fv',
        ),
        (lambda c: c.get_quote_events(NAME), 'get', f'/api/v1alpha/quotes/{ENCODED}/events'),
        (lambda c: c.close_quote(NAME), 'post', f'/api/v1alpha/quotes/{ENCODED}/close'),
        (lambda c: c.reopen_quote(NAME), 'post', f'/api/v1alpha/quotes/{ENCODED}/reopen'),
    ],
)
async def test_quote_names_are_encoded_as_one_path_segment(client, call, method, path):
    await call(client)
    assert client._request.await_args.args == (method, path)
