FROM certbot/certbot:v5.10.0@sha256:c5698da859429ccee0fcc299a8000368198222d1f9e789ab6e388b491e8ce06d

RUN wget -O "/usr/local/bin/kubectl" "https://dl.k8s.io/release/v1.35.11/bin/linux/amd64/kubectl" && \
    echo "eeddea383a302f9a633a292af1d886054c7cf152fb407f827f12bfe286dc46d6  /usr/local/bin/kubectl" | sha256sum -c && \
    chmod +x /usr/local/bin/kubectl
COPY letsencrypt.sh check-cert.py revoke-certs.sh /
