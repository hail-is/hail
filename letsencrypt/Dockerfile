FROM certbot/certbot:v5.10.0

ARG KUBECTL_VERSION=v1.35.11
RUN wget -O /usr/local/bin/kubectl https://dl.k8s.io/release/${KUBECTL_VERSION}/bin/linux/amd64/kubectl && \
    echo "$(wget -qO- https://dl.k8s.io/release/${KUBECTL_VERSION}/bin/linux/amd64/kubectl.sha256)  /usr/local/bin/kubectl" | sha256sum -c && \
    chmod +x /usr/local/bin/kubectl
ADD letsencrypt.sh revoke-certs.sh /
