from typing import List
from unittest.mock import patch

from typer.testing import CliRunner

from hailtop.hailctl.batch import cli

runner = CliRunner()


def invoke_quotes(args: List[str]):
    with patch('hailtop.batch_client.client.BatchClient') as MockClient:
        client = MockClient.return_value.__enter__.return_value
        client.create_quote.return_value = {'name': 'q'}
        client.edit_quote.return_value = {'name': 'q'}
        result = runner.invoke(cli.app, ['billing', 'quotes', *args])
    return result, client


def test_create_forwards_description_and_quote_number():
    result, client = invoke_quotes([
        'create',
        'q',
        '--cost-object',
        'co',
        '--authorized-amount',
        '100',
        '--description',
        'desc',
        '--quote-number',
        'Q-1',
    ])
    assert result.exit_code == 0, result.output
    client.create_quote.assert_called_once_with(
        'q', 'co', 100.0, None, None, comment=None, description='desc', quote_number='Q-1'
    )


def test_edit_empty_string_clears_optional_fields():
    result, client = invoke_quotes([
        'edit',
        'q',
        '--pi-name',
        '',
        '--pm-designee',
        '',
        '--description',
        '',
        '--quote-number',
        '',
    ])
    assert result.exit_code == 0, result.output
    client.edit_quote.assert_called_once_with(
        'q', comment=None, pi_name=None, pm_designee=None, description=None, quote_number=None
    )


def test_edit_parses_authorized_amount():
    result, client = invoke_quotes(['edit', 'q', '--authorized-amount', '250.5'])
    assert result.exit_code == 0, result.output
    client.edit_quote.assert_called_once_with('q', comment=None, authorized_amount=250.5)


def test_edit_unlimited_authorized_amount_sends_none():
    result, client = invoke_quotes(['edit', 'q', '--authorized-amount', 'unlimited'])
    assert result.exit_code == 0, result.output
    client.edit_quote.assert_called_once_with('q', comment=None, authorized_amount=None)


def test_edit_rejects_non_numeric_authorized_amount():
    result, client = invoke_quotes(['edit', 'q', '--authorized-amount', 'lots'])
    assert result.exit_code != 0
    assert 'expected a number or "unlimited"' in result.output
    client.edit_quote.assert_not_called()
