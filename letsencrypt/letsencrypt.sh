#!/bin/sh
# Obtains or renews the certificate named $DOMAIN for the comma-separated names in $DOMAINS,
# then makes sure the gateway is serving it.
#
# The letsencrypt CronJob runs this every day with /etc/letsencrypt on a persistent volume,
# which holds the ACME account and the certificate. Certbot does nothing unless the
# certificate is due for renewal or the list of names has changed.
set -ex

if [ -n "${DRY_RUN+x}" ]
then
    # Run the challenge against the Let's Encrypt staging server. Certbot saves no
    # certificate.
    CERTBOT_FLAGS="$CERTBOT_FLAGS --dry-run"
fi

# The gateway reaches this pod through the letsencrypt Service. Give the new endpoint time
# to propagate before certbot asks Let's Encrypt to validate.
sleep 20


[ -n "${FORCE+x}" ] && renew_arg=--force-renewal || renew_arg=--keep-until-expiring

certbot certonly --standalone $CERTBOT_FLAGS \
        -n \
        --agree-tos \
        -m hail-team@broadinstitute.org \
        --cert-name $DOMAIN \
        -d $DOMAINS \
        $renew_arg \
        --renew-with-new-domains \
        --key-type ecdsa \
        --elliptic-curve secp384r1

if [ -n "${DRY_RUN+x}" ]
then
    echo finished dry run.
    exit 0
fi

# Deploy the certificate on every run, not from a certbot deploy hook: certbot exits
# successfully when a hook fails, and it would not run the hook again until the next
# renewal. Both steps below change nothing when the cluster already has this certificate,
# so a run that fails part way is repaired by the next one.

LIVE=/etc/letsencrypt/live/$DOMAIN

# The letsencrypt service account may only get and patch this secret, so it must already
# exist. `make -C letsencrypt deploy` creates it.
kubectl -n default create secret generic letsencrypt-config \
        --from-file=fullchain.pem=$LIVE/fullchain.pem \
        --from-file=privkey.pem=$LIVE/privkey.pem \
        --dry-run=client \
        -o yaml \
    | kubectl -n default apply -f -

# Envoy reads the certificate only when it starts. Changing an annotation on the pod
# template replaces the gateway pods, as `kubectl rollout restart` does. Setting it to the
# value it already has does nothing.
CERT_SHA256=$(sha256sum $LIVE/fullchain.pem | cut -d ' ' -f 1)
kubectl -n default patch deployment gateway-deployment \
        -p '{"spec":{"template":{"metadata":{"annotations":{"hail.is/letsencrypt-cert-sha256":"'$CERT_SHA256'"}}}}}'

echo finished updating cert.
