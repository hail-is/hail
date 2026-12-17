# Let's Encrypt

Hail uses Let's Encrypt certificates for the gateway pod.


## Context: Description of the Let's Encrypt Job

All Hail services under the hail.is domain share a single SSL certificate with multiple Subject Alternative Names (SANs).
Certificates are obtained from Let's Encrypt. Every ninety (90) days, the following process is triggered when you execute make -C letsencrypt as described in the next section:

- A Docker container based on certbot/certbot is built and deployed as a Kubernetes pod [ref](https://github.com/hail-is/hail/blob/main/letsencrypt/Dockerfile)
- The process generates a single certificate request covering:
  - The main domain (hail.is)
  - An internal subdomain (internal.hail.is)
  - Service-specific subdomains (batch.hail.is, batch-driver.hail.is, ci.hail.is, etc.)
  - As defined in the subdomains configuration [ref](https://github.com/hail-is/hail/blob/main/letsencrypt/subdomains.txt) and processed by the Makefile [ref](https://github.com/hail-is/hail/blob/main/letsencrypt/Makefile)
- Certbot runs in standalone mode to prove domain control and acquire a Let's Encrypt SSL certificate [ref](https://github.com/hail-is/hail/blob/main/letsencrypt/letsencrypt.sh)
- The certificate (fullchain.pem), private key (privkey.pem), and NGINX SSL configuration files are stored in a shared Kubernetes Secret named letsencrypt-config [ref](https://github.com/hail-is/hail/blob/main/letsencrypt/letsencrypt.sh#L14-L21)
- All Hail services reference this same letsencrypt-config Secret to access the certificate and configuration
- The process is repeated every 90 days via the make script, automatically rotating the shared certificate for all services
- The certificates are provisioned with Let's Encrypt. ECDSA certificates are issued by an intermediate such as YE1 or
  YE2, which chains to ISRG Root YE, which is cross-signed by ISRG Root X2 and in turn by ISRG Root X1, so they are
  widely trusted.
- The certificate key is ECDSA P-384 (`--key-type ecdsa --elliptic-curve secp384r1` in `letsencrypt.sh`).
- TLS policy is enforced by the gateway's Envoy listener (`tls_params` in `gateway/envoy.yaml`), not by
  `options-ssl-nginx.conf` (which is still written to the secret but nothing reads it):
  - TLS 1.3 only
  - Key exchange: `X25519MLKEM768` (hybrid post-quantum) preferred, `P-384` as the classical fallback
- Reference Let's Encrypt Certificate Compatibility for further detail.


## Refreshing Certificates

Certificates must be updated once per cluster.

### Setting the `kubectl` Context

Why?

1. We will be using the letsencrypt image to create a job instance in kubernetes.
2. The job updates the `letsencrypt-config` secret, which the gateway pods read.

See [Setting the `kubectl` Context](setting_the_kubectl_context.md).

### Connect or fetch credentials to the container registry

See [Connecting Docker to Container Registry Credentials](connecting_docker_to_container_registry_creds.md).

### Rotating One Cluster's Certificates

After setting the `kubectl` context to the appropriate cluster, clean the
`letsencrypt-image` and `pushed-private-letsencrypt-image` files left by make. The image is rebuilt
automatically when files in `letsencrypt/` change, but cleaning forces a rebuild, which pulls the latest
`certbot/certbot` base image.

```
make clean-image-targets
```

Note the serial of the current certificate:

```
kubectl -n default get secret letsencrypt-config -o jsonpath='{.data.fullchain\.pem}' \
  | base64 -d | openssl x509 -noout -serial
```

Update the `letsencrypt-config` secret:

```
NAMESPACE=default make -C letsencrypt run
```

Check the new certificate in the secret. Expect a different serial from the one you noted, a `Not After`
about 90 days out, and `NIST CURVE: P-384`:

```
kubectl -n default get secret letsencrypt-config -o jsonpath='{.data.fullchain\.pem}' \
  | base64 -d | openssl x509 -noout -serial -dates -text | grep -E 'serial|Not (Before|After)|NIST CURVE'
```

The gateway reloads the certificate without a restart, but only in pods that started with the SDS listener in
`gateway/envoy.yaml`. A pod that started before `make -C gateway deploy` rolled it out reads the certificate once at
startup and never again, even after the `gateway-envoy-config` ConfigMap has the SDS listener. A connection through
the load balancer reaches only one pod, so check each pod directly. This forwards local ports to each pod in turn
and prints the serial it serves, and whether it loads the certificate over SDS:

```sh
DOMAIN=$(kubectl get secret -n default global-config --template='{{.data.domain}}' | base64 -d)
for pod in $(kubectl -n default get pods -l app=gateway -o name); do
  kubectl -n default port-forward "$pod" 18443:8443 18001:8001 >/dev/null &
  sleep 2
  serial=$(openssl s_client -connect localhost:18443 -servername "$DOMAIN" </dev/null 2>/dev/null \
    | openssl x509 -noout -serial)
  if curl -s 'localhost:18001/stats?filter=^sds\.letsencrypt\.update_success$' | grep -q .; then sds=yes; else sds=no; fi
  echo "$pod $serial sds=$sds"
  kill $!
done
```

If any pod prints `sds=no`, restart the gateway. The new pods load the SDS listener and the new certificate:

```
kubectl -n default rollout restart deployment gateway-deployment
```

Otherwise, the kubelet updates the mounted secret within a minute or two, and each pod's Envoy then reloads the
certificate on its own. Run the loop again until every pod serves the new serial.

The rotation is done when every pod serves the new serial. A pod that still serves the old serial after a few
minutes could not load the new certificate and key, and keeps serving the old ones until they expire. Its log
(`kubectl -n default logs <pod>`) says `Failed to reload certificates`, and the
`sds.letsencrypt.key_rotation_failed` counter on its admin port (8001) goes up.

## Revoking Certificates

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
