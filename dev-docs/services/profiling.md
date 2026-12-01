# Profiling a Service in Production

Some services can run the [Google Cloud Profiler](https://cloud.google.com/profiler/docs/profiling-python) agent. It is
**off by default**: each deployment yaml sets `HAIL_SHOULD_PROFILE` to `"0"`, and the profiler only starts when it is
`"1"`.
The wiring lives in `gear/gear/profiling.py` (`install_profiler_if_requested`), which only acts when `CLOUD == gcp`.

> **Warning:** the Cloud Profiler CPU sampler is known to cause segfaults (exit code 139) in our Python 3.12 services.
> Expect intermittent container restarts while it is enabled; under load, batch-driver saw several per hour. Only
> enable it for a bounded window (e.g. 15–30 minutes), ideally at a quieter time, and always turn it back off yourself.
> The next deploy resets it, but deploys can be days apart.

## Supported services

| Profiler service name | Deployment | Container | Rollout strategy |
|---|---|---|---|
| `batch-driver` | `batch-driver` | `batch-driver` | Recreate |
| `batch` | `batch` | `batch` | RollingUpdate |
| `auth` | `auth` | `auth` | RollingUpdate |
| `auth-driver` | `auth-driver` | `auth-driver` | Recreate |
| `ci` | `ci` | `ci` | RollingUpdate |

`auth` currently produces no profiles: the agent starts but its uploads fail with `403 PERMISSION_DENIED`. The agent
authenticates via Application Default Credentials, and unlike the other deployments, `auth` does not set
`GOOGLE_APPLICATION_CREDENTIALS`, so the agent uses the pod's ambient identity, which lacks `roles/cloudprofiler.agent`.
Making it work means granting that role to the ambient identity (or pointing ADC at auth's GSA key, which gives the
whole process ADC access to that key).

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
kubectl -n default set env deploy/<deployment> -c <container> HAIL_SHOULD_PROFILE=0
```

Set it to `0` rather than removing it (`HAIL_SHOULD_PROFILE-`). Because the deployment yaml sets the variable, the next CI
deploy also resets it to `0`; a variable that exists only on the live deployment would survive deploys, since
`kubectl apply` only removes fields recorded in its last-applied configuration.

## Tip: catching segfault stacks

Setting `PYTHONFAULTHANDLER=1` the same way makes a segfault print the Python stack of every thread to stderr. In Cloud
Logging, look for log name `stderr` and `textPayload:"Fatal Python error"`. The yaml doesn't set this variable, so
deploys won't remove it; remove it with `PYTHONFAULTHANDLER-` when done.

## Lower-risk alternative: py-spy

[py-spy](https://github.com/benfred/py-spy) samples a running Python process from outside, without loading anything
into it, so it does not carry the segfault risk. It is not installed in any of our service images; using it would
mean attaching an ephemeral debug container that has py-spy to the pod (`kubectl debug --target=<container> ...`) and
running `py-spy dump` or `py-spy record` against the service's PID. This needs `SYS_PTRACE` and has not been
tried against our clusters, so treat it as a starting point rather than a recipe.
