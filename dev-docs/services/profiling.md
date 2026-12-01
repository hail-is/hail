# Profiling a Service in Production

Some services can run the [Google Cloud Profiler](https://cloud.google.com/profiler/docs/profiling-python) agent. It is
**off by default** and enabled per deployment by setting the `HAIL_SHOULD_PROFILE` environment variable (any value).
The wiring lives in `gear/gear/profiling.py` (`install_profiler_if_requested`), which only acts when `CLOUD == gcp`.

> **Warning:** the Cloud Profiler CPU sampler is known to cause segfaults (exit code 139) in our Python 3.12 services.
> Expect intermittent container restarts while it is enabled; under load, batch-driver saw several per hour. Only
> enable it for a bounded window (e.g. 15–30 minutes), ideally at a quieter time, and always turn it back off.

## Supported services

| Profiler service name | Deployment | Container | Rollout strategy |
|---|---|---|---|
| `batch-driver` | `batch-driver` | `batch-driver` | Recreate |
| `batch` | `batch` | `batch` | RollingUpdate |
| `auth` | `auth` | `auth` | RollingUpdate |
| `ci` | `ci` | `ci` | RollingUpdate |

`auth-driver` does not call the profiler hook, so setting the variable there does nothing.

## Enable

```bash
kubectl -n default set env deploy/<deployment> -c <container> HAIL_SHOULD_PROFILE=1
```

This changes the pod template, so it triggers a rollout. batch-driver uses `Recreate`, so it is briefly down while the
new pod starts; the `RollingUpdate` services briefly run old and new pods side by side. Always pass `-c`: batch-driver's
pod also has an `envoy` sidecar.

## View

Open the [Cloud Profiler console for hail-vdc](https://console.cloud.google.com/profiler?project=hail-vdc).

- **Service**: the profiler service name from the table above.
- **Version**: `default-<first 12 characters of the deployed SHA>` in the default namespace (dev namespaces use just
  the namespace name).
- **Profile type**: CPU time, wall time, or heap.

Give it a few minutes after the rollout before profiles appear.

## Disable

```bash
kubectl -n default set env deploy/<deployment> -c <container> HAIL_SHOULD_PROFILE-
```

The next CI deploy of the service also resets it, since the deployment yaml does not set the variable.

## Tip: catching segfault stacks

Setting `PYTHONFAULTHANDLER=1` the same way makes a segfault print the Python stack of every thread to stderr. In Cloud
Logging, look for log name `stderr` and `textPayload:"Fatal Python error"`. Remove it with `PYTHONFAULTHANDLER-` when
done.

## Lower-risk alternative: py-spy

[py-spy](https://github.com/benfred/py-spy) samples a running Python process from outside, without loading anything
into it, so it does not carry the segfault risk. It is not installed in any of our service images; using it would
mean attaching an ephemeral debug container that has py-spy to the pod (`kubectl debug --target=<container> ...`) and
running `py-spy dump` or `py-spy record` against the service's PID. This needs `SYS_PTRACE` and has not been
tried against our clusters, so treat it as a starting point rather than a recipe.
