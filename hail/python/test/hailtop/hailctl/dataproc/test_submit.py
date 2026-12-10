from typer.testing import CliRunner

from hailtop.hailctl.dataproc import cli

runner = CliRunner()


def test_submit(gcloud_run):
    runner.invoke(cli.app, ['submit', 'test-cluster', 'a-script.py'])
    gcloud_args = gcloud_run.call_args[0][0]
    assert gcloud_args[:5] == ["dataproc", "jobs", "submit", "pyspark", "a-script.py"]
    assert "--cluster=test-cluster" in gcloud_args


def test_cluster_and_script_required(gcloud_run):
    res = runner.invoke(cli.app, ['submit'])
    assert res.exit_code == 2
    assert gcloud_run.call_count == 0

    res = runner.invoke(cli.app, ['submit', 'test-cluster'])
    assert res.exit_code == 2
    assert gcloud_run.call_count == 0


def test_dry_run(gcloud_run):
    res = runner.invoke(cli.app, ['submit', 'test-cluster', 'a-script.py', '--dry-run'])
    assert res.exit_code == 0
    assert gcloud_run.call_count == 0


def test_script_args(gcloud_run):
    runner.invoke(cli.app, ['submit', 'test-cluster', 'a-script.py', '--foo', 'bar'])
    gcloud_args = gcloud_run.call_args[0][0]
    job_args = gcloud_args[gcloud_args.index("--") + 1 :]
    assert job_args == ["--foo", "bar"]


def test_files(gcloud_run):
    runner.invoke(cli.app, ['submit', 'test-cluster', 'a-script.py', '--files=some-file.txt'])
    assert "--" not in gcloud_run.call_args[0][0]  # make sure arg is passed to gcloud and not job
    assert "--files=some-file.txt" in gcloud_run.call_args[0][0]


def test_properties(gcloud_run):
    runner.invoke(cli.app, ['submit', 'test-cluster', 'a-script.py', '--properties=spark:spark.task.maxFailures=3'])
    assert "--" not in gcloud_run.call_args[0][0]  # make sure arg is passed to gcloud and not job
    assert "--properties=spark:spark.task.maxFailures=3" in gcloud_run.call_args[0][0]


def test_gcloud_configuration(gcloud_run):
    runner.invoke(cli.app, ['submit', 'test-cluster', 'a-script.py', '--gcloud_configuration=some-config'])
    assert "--" not in gcloud_run.call_args[0][0]  # make sure arg is passed to gcloud and not job
    assert "--configuration=some-config" in gcloud_run.call_args[0][0]


def test_job_labels_do_not_change_script_arguments(gcloud_run):
    result = runner.invoke(
        cli.app, ["submit", "test-cluster", "a-script.py", "--labels=team=research,env=test", "--", "--labels=script"]
    )
    assert result.exit_code == 0, result.output
    command = gcloud_run.call_args.args[0]
    separator = command.index("--")
    assert "--labels=team=research,env=test" in command[:separator]
    assert command[separator + 1 :] == ["--labels=script"]


def test_job_labels_without_script_arguments(gcloud_run):
    result = runner.invoke(cli.app, ["submit", "test-cluster", "a-script.py", "--labels=team=research"])
    assert result.exit_code == 0, result.output
    command = gcloud_run.call_args.args[0]
    assert "--labels=team=research" in command
    assert "--" not in command
