from typing import Any, Dict, Optional

import typer

from ...batch_cli_utils import StructuredFormat, StructuredFormatOption, make_formatter

app = typer.Typer(
    name='quotes',
    no_args_is_help=True,
    help='Manage billing quotes.',
    pretty_exceptions_show_locals=False,
)


@app.command()
def list(output: StructuredFormatOption = StructuredFormat.YAML):
    """List quotes visible to the current user."""
    from hailtop.batch_client.client import BatchClient  # pylint: disable=import-outside-toplevel

    with BatchClient('') as client:
        quotes = client.list_quotes()
        print(make_formatter(output.value)(quotes))


@app.command()
def create(
    name: str,
    cost_object: str = typer.Option(..., help='Cost object identifier.'),
    authorized_amount: float = typer.Option(..., help='Authorized spending amount in dollars.'),
    pi_name: Optional[str] = typer.Option(None, help='Principal investigator name.'),
    pm_designee: Optional[str] = typer.Option(None, help='Program manager designee.'),
    description: Optional[str] = typer.Option(None, help='Description of the quote.'),
    quote_number: Optional[str] = typer.Option(None, help='Quote number.'),
    comment: Optional[str] = typer.Option(None, help='Short comment to record with this event.'),
    output: StructuredFormatOption = StructuredFormat.YAML,
):
    """Create a new billing quote named NAME."""
    from hailtop.batch_client.client import BatchClient  # pylint: disable=import-outside-toplevel

    with BatchClient('') as client:
        result = client.create_quote(
            name,
            cost_object,
            authorized_amount,
            pi_name,
            pm_designee,
            comment=comment,
            description=description,
            quote_number=quote_number,
        )
        print(make_formatter(output.value)(result))


@app.command()
def describe(name: str, output: StructuredFormatOption = StructuredFormat.YAML):
    """Show details for quote NAME."""
    from hailtop.batch_client.client import BatchClient  # pylint: disable=import-outside-toplevel

    with BatchClient('') as client:
        quote = client.get_quote(name)
        print(make_formatter(output.value)(quote))


@app.command()
def edit(
    name: str,
    cost_object: Optional[str] = typer.Option(None),
    authorized_amount: Optional[str] = typer.Option(
        None, help='New authorized amount in dollars. Only the INTERNAL quote may be set to "unlimited".'
    ),
    pi_name: Optional[str] = typer.Option(None, help='New principal investigator name. Pass "" to clear.'),
    pm_designee: Optional[str] = typer.Option(None, help='New program manager designee. Pass "" to clear.'),
    description: Optional[str] = typer.Option(None, help='New description. Pass "" to clear.'),
    quote_number: Optional[str] = typer.Option(None, help='New quote number. Pass "" to clear.'),
    comment: Optional[str] = typer.Option(None, help='Short comment to record with this event.'),
    output: StructuredFormatOption = StructuredFormat.YAML,
):
    """Edit fields on quote NAME."""
    from hailtop.batch_client.client import BatchClient  # pylint: disable=import-outside-toplevel

    updates: Dict[str, Any] = {}
    if cost_object is not None:
        updates['cost_object'] = cost_object
    if authorized_amount is not None:
        if authorized_amount == 'unlimited':
            updates['authorized_amount'] = None
        else:
            try:
                updates['authorized_amount'] = float(authorized_amount)
            except ValueError as e:
                raise typer.BadParameter(
                    f'expected a number or "unlimited", got {authorized_amount!r}', param_hint='--authorized-amount'
                ) from e
    for field, value in (
        ('pi_name', pi_name),
        ('pm_designee', pm_designee),
        ('description', description),
        ('quote_number', quote_number),
    ):
        if value is not None:
            updates[field] = value or None

    if not updates:
        typer.echo('No fields to update.', err=True)
        raise typer.Exit(1)

    with BatchClient('') as client:
        result = client.edit_quote(name, comment=comment, **updates)
        print(make_formatter(output.value)(result))


@app.command()
def add_manager(
    name: str,
    user: str,
    role: str = typer.Option('manager', help='Role: "owner" or "manager".'),
    comment: Optional[str] = typer.Option(None, help='Short comment to record with this event.'),
    output: StructuredFormatOption = StructuredFormat.YAML,
):
    """Add USER as a manager of quote NAME."""
    from hailtop.batch_client.client import BatchClient  # pylint: disable=import-outside-toplevel

    with BatchClient('') as client:
        result = client.add_quote_manager(name, user, role, comment=comment)
        print(make_formatter(output.value)(result))


@app.command()
def remove_manager(
    name: str,
    user: str,
    comment: Optional[str] = typer.Option(None, help='Short comment to record with this event.'),
    output: StructuredFormatOption = StructuredFormat.YAML,
):
    """Remove USER as a manager of quote NAME."""
    from hailtop.batch_client.client import BatchClient  # pylint: disable=import-outside-toplevel

    with BatchClient('') as client:
        result = client.remove_quote_manager(name, user, comment=comment)
        print(make_formatter(output.value)(result))


@app.command()
def events(name: str, output: StructuredFormatOption = StructuredFormat.YAML):
    """Show audit events for quote NAME."""
    from hailtop.batch_client.client import BatchClient  # pylint: disable=import-outside-toplevel

    with BatchClient('') as client:
        result = client.get_quote_events(name)
        print(make_formatter(output.value)(result))


@app.command()
def close(
    name: str,
    comment: Optional[str] = typer.Option(None, help='Short comment to record with this event.'),
    output: StructuredFormatOption = StructuredFormat.YAML,
):
    """Close quote NAME. All billing projects must be closed or migrated away first."""
    from hailtop.batch_client.client import BatchClient  # pylint: disable=import-outside-toplevel

    with BatchClient('') as client:
        result = client.close_quote(name, comment=comment)
        print(make_formatter(output.value)(result))


@app.command()
def reopen(
    name: str,
    comment: Optional[str] = typer.Option(None, help='Short comment to record with this event.'),
    output: StructuredFormatOption = StructuredFormat.YAML,
):
    """Reopen a closed quote NAME."""
    from hailtop.batch_client.client import BatchClient  # pylint: disable=import-outside-toplevel

    with BatchClient('') as client:
        result = client.reopen_quote(name, comment=comment)
        print(make_formatter(output.value)(result))
