include ../config.mk

.PHONY: build deploy run dry-run revoke clean

build:
	$(MAKE) -C .. pushed-private-letsencrypt-image

# Applies the CronJob that checks the certificate every day and renews it when it is due.
deploy: build
	echo $(DOMAIN) > domains.txt.out
	echo internal.$(DOMAIN) >> domains.txt.out
	sed 's/$$/.$(DOMAIN)/g' subdomains.txt >> domains.txt.out
	python3 ../ci/jinja2_render.py '{"letsencrypt_image":{"image":"$(shell cat ../pushed-private-letsencrypt-image)"},"domain":"$(DOMAIN)","domains":"'$$(paste -s -d, domains.txt.out)'"}' cronjob.yaml cronjob.yaml.out
	kubectl -n default apply -f service.yaml
# https://hail.zulipchat.com/#narrow/stream/300487-Hail-Batch-Dev/topic/azure.20deploy.20error/near/286124602
# You cannot mix the create verb with a resourceName. Therefore the only options are:
#
# 1. the letsencrypt pod has permission to create secrets with any name
#
# 2. the letsencrypt-config secret already exists
#
# We choose option two. We create an empty secret if it does not exist.
	kubectl -n default create secret generic letsencrypt-config || kubectl -n default get secret letsencrypt-config
	kubectl -n default apply -f cronjob.yaml.out

# Runs the job now instead of waiting for the schedule.
run: deploy
	/bin/bash run-job.sh

# Applies the CronJob, as deploy does, then runs the job now against the Let's Encrypt
# staging server. The job leaves the secret and the gateway alone.
dry-run: deploy
	DRY_RUN=1 /bin/bash run-job.sh

revoke: build
	! [ -z "$(CERT_IDS_TO_REVOKE)" ]  # call this like: make deploy CERT_IDS_TO_REVOKE='abc123 def567'
	python3 ../ci/jinja2_render.py '{"letsencrypt_image":{"image":"$(shell cat ../pushed-private-letsencrypt-image)"},"cert_ids_to_revoke":"$(CERT_IDS_TO_REVOKE)"}' revoke-certs-pod.yaml revoke-certs-pod.yaml.out
	/bin/bash run-letsencrypt.sh revoke-certs-pod.yaml.out

clean:
	rm -rf $(STATIC_CONFIG)
