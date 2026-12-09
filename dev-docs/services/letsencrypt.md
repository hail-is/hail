# Let's Encrypt

Hail uses Let's Encrypt certificates for the gateway pod.


## Context: Description of the Let's Encrypt Job

All Hail services under the hail.is domain share a single SSL certificate with multiple Subject Alternative Names (SANs).
Certificates are obtained from Let's Encrypt. A Kubernetes CronJob named `letsencrypt` in the `default` namespace
checks the certificate every day and renews it when it is due [ref](https://github.com/hail-is/hail/blob/main/letsencrypt/cronjob.yaml):

- The job runs a Docker image based on certbot/certbot [ref](https://github.com/hail-is/hail/blob/main/letsencrypt/Dockerfile)
- The job requests a single certificate covering:
  - The main domain (hail.is)
  - An internal subdomain (internal.hail.is)
  - Service-specific subdomains (batch.hail.is, batch-driver.hail.is, ci.hail.is, etc.)
  - As defined in the subdomains configuration [ref](https://github.com/hail-is/hail/blob/main/letsencrypt/subdomains.txt) and processed by the Makefile [ref](https://github.com/hail-is/hail/blob/main/letsencrypt/Makefile)
- Certbot runs in standalone mode to prove domain control with an HTTP-01 challenge [ref](https://github.com/hail-is/hail/blob/main/letsencrypt/letsencrypt.sh).
  The gateway forwards requests for `/.well-known/acme-challenge` on port 80 to the job's pod through the `letsencrypt` Service,
  so renewal needs a running gateway and public DNS records that point every name at it.
- Certbot keeps its ACME account and the certificate on a persistent volume, the `letsencrypt` PersistentVolumeClaim mounted at `/etc/letsencrypt`.
  It requests a new certificate only when less than a third of the current certificate's lifetime remains, or when the list of names has changed.
- On every run, after certbot, the job writes the certificate (fullchain.pem) and private key (privkey.pem) to a Kubernetes Secret named letsencrypt-config,
  and sets the `hail.is/letsencrypt-cert-sha256` annotation on the pod template of `gateway-deployment`.
  A new annotation value replaces the gateway pods, which load the certificate when they start.
  Neither step changes anything when the cluster already has the current certificate, so a run that fails part way is repaired by the next one.
- The gateway mounts the letsencrypt-config Secret to access the certificate
- The certificates are provisioned with Let's Encrypt. ECDSA certificates are issued by an intermediate such as YE1 or
  YE2, which chains to ISRG Root YE, which is cross-signed by ISRG Root X2 and in turn by ISRG Root X1, so they are
  widely trusted.
- The certificate key is ECDSA P-384 (`--key-type ecdsa --elliptic-curve secp384r1` in `letsencrypt.sh`).
- TLS policy is enforced by the gateway's Envoy listener (`tls_params` in `gateway/envoy.yaml`):
  - TLS 1.3 only
  - Key exchange: `X25519MLKEM768` (hybrid post-quantum) preferred, `P-384` as the classical fallback
- Reference Let's Encrypt Certificate Compatibility for further detail.

Nothing alerts when a run fails. The CronJob keeps its last three successful and last three failed jobs:

```
kubectl -n default get jobs
kubectl -n default logs job/<JOB_NAME>
```


## Deploying the Job

The job must be deployed once per cluster, and again whenever `letsencrypt/subdomains.txt` or anything else in `letsencrypt/` changes.

### Setting the `kubectl` Context

Why?

1. We will be using the letsencrypt image to create a CronJob in kubernetes.
2. The job updates a secret and restarts the gateway pods.

See [Setting the `kubectl` Context](setting_the_kubectl_context.md).

### Connect or fetch credentials to the container registry

See [Connecting Docker to Container Registry Credentials](connecting_docker_to_container_registry_creds.md).

### Deploying to One Cluster

After setting the `kubectl` context to the appropriate cluster, clean the
`letsencrypt-image` and `pushed-private-letsencrypt-image` files left by make. The image is rebuilt
automatically when files in `letsencrypt/` change, but cleaning forces a rebuild, which pulls the latest
`certbot/certbot` base image.

```
make clean-image-targets
```

Build the image and apply the CronJob. It runs every day at 08:17 UTC:

```
NAMESPACE=default make -C letsencrypt deploy
```

### Running the Job by Hand

To run the job now instead of waiting for the schedule:

```
NAMESPACE=default make -C letsencrypt run
```

This deploys the CronJob, starts one job from it, waits for the job and prints its logs. Like a scheduled run, it requests
a certificate only when one is due. The first run on a cluster always requests one, because the volume starts empty.
It refuses to start while another `letsencrypt` pod is running, because both pods would receive the challenge
requests. Do not run it near 08:17 UTC either: it cannot stop the scheduled job from starting.

To see which certificate the secret holds, print its serial, dates and curve. After a renewal, expect a
`Not After` about 90 days out and `NIST CURVE: P-384`:

```
kubectl -n default get secret letsencrypt-config -o jsonpath='{.data.fullchain\.pem}' \
  | base64 -d | openssl x509 -noout -serial -dates -text | grep -E 'serial|Not (Before|After)|NIST CURVE'
```

To test the challenge, run the job against the Let's Encrypt staging server. This also deploys the CronJob, like
`run`, so it changes the image and the names the next scheduled run uses. The job itself saves no certificate and
leaves the secret and the gateway alone:

```
NAMESPACE=default make -C letsencrypt dry-run
```

## Revoking Certificates

Do not revoke while a `letsencrypt` job is running, which happens every day at 08:17 UTC. The revoke pod and
the job's pod both receive challenge requests through the `letsencrypt` Service, so each would see only some
of them.

First, gather a list of the crt.sh IDs for the certificates you want to revoke from
https://crt.sh/?q=YOUR_DOMAIN_HERE . You will notice there is always a precertificate and a leaf
certificate. Both have the same serial number so revoking one revokes the other. In the next step,
the command will fail if you specify an already revoked certificate, so you should only specify one
of each precertificate and leaf certificate pair.

To get list of IDs run the following:

```
$ CERT_IDS_TO_REVOKE=$(curl https://crt.sh/?q=YOUR_DOMAIN_HERE | pup 'td.outer a json{}' | jq '.[].text' | egrep -o '[0-9]{10}')
$ CERT_IDS_TO_REVOKE=$(echo \'$CERT_IDS_TO_REVOKE\')
$ echo $CERT_IDS_TO_REVOKE
'6503198927 6503193970 6128196502'
```

```
make -C letsencrypt revoke CERT_IDS_TO_REVOKE='6503198927 6503193970 6128196502'
```
