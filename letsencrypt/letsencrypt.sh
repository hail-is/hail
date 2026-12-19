#!/bin/sh
# Makes sure the letsencrypt-config secret holds a certificate named $DOMAIN for the
# comma-separated names in $DOMAINS that is not yet due for renewal, and requests a new one
# when it is.
#
# The letsencrypt CronJob runs this every day. Nothing is kept between runs: the
# certificate in the secret is the only state. check-cert.py decides whether it is due,
# and certbot, when it runs, registers a new ACME account in the container's own
# filesystem. The gateway reloads the certificate when the secret changes.
#
# With FORCE set, request a certificate even when the current one is not due. With DRY_RUN
# set, always run the challenge, against the Let's Encrypt staging server, and change
# nothing.
set -ex -o pipefail

CURRENT=$(mktemp -d)
# A missing secret key leaves an empty file, which check-cert.py reports as unreadable.
kubectl -n default get secret letsencrypt-config -o 'jsonpath={.data.fullchain\.pem}' \
    | base64 -d > $CURRENT/fullchain.pem
kubectl -n default get secret letsencrypt-config -o 'jsonpath={.data.privkey\.pem}' \
    | base64 -d > $CURRENT/privkey.pem

if [ -n "${DRY_RUN+x}" ]
then
    # Run the challenge against the Let's Encrypt staging server. Certbot saves no
    # certificate.
    CERTBOT_FLAGS="$CERTBOT_FLAGS --dry-run"
elif [ -n "${FORCE+x}" ]
then
    echo "FORCE is set; requesting a new certificate."
elif python3 -I /check-cert.py $CURRENT/fullchain.pem $CURRENT/privkey.pem "$DOMAINS"
then
    echo "The certificate in letsencrypt-config is not due for renewal."
    exit 0
fi

# The gateway reaches this pod through the letsencrypt Service. Give the new endpoint time
# to propagate before certbot asks Let's Encrypt to validate.
sleep 20

certbot certonly --standalone $CERTBOT_FLAGS \
        -n \
        --agree-tos \
        -m hail-team@broadinstitute.org \
        --cert-name $DOMAIN \
        -d $DOMAINS \
        --key-type ecdsa \
        --elliptic-curve secp384r1

if [ -n "${DRY_RUN+x}" ]
then
    echo finished dry run.
    exit 0
fi

LIVE=/etc/letsencrypt/live/$DOMAIN

# Refuse to publish a certificate the gateway should not serve. Envoy keeps the old
# certificate when the new one does not match its key, but it would serve one that is
# missing names or does not chain to a trusted root.
python3 -I /check-cert.py $LIVE/fullchain.pem $LIVE/privkey.pem "$DOMAINS"

# The letsencrypt service account may only get and patch this secret, so it must already
# exist. `make -C letsencrypt deploy` creates it.
kubectl -n default create secret generic letsencrypt-config \
        --from-file=fullchain.pem=$LIVE/fullchain.pem \
        --from-file=privkey.pem=$LIVE/privkey.pem \
        --dry-run=client \
        -o yaml \
    | kubectl -n default apply -f -

echo finished updating cert.
