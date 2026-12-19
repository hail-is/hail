#!/bin/bash
# Starts one job from the letsencrypt CronJob, waits for it to finish and prints its logs.
# With FORCE set, the job requests a certificate even when the current one is not due. With
# DRY_RUN set, the job runs the challenge against the Let's Encrypt staging server and
# changes nothing.
set -ex

# The letsencrypt Service sends challenge requests to every pod labeled app=letsencrypt, so
# a second pod makes both fail validation. This does not stop the schedule from starting a
# job while this one runs.
ACTIVE=$(kubectl -n default get pods -l app=letsencrypt \
    --field-selector=status.phase!=Succeeded,status.phase!=Failed -o name)
if [[ -n $ACTIVE ]]; then
    echo "Wait for these letsencrypt pods to finish: $ACTIVE" >&2
    exit 1
fi

JOB=letsencrypt-manual-$(date +%s)

declare -a extra_env
if [[ -n "${DRY_RUN+x}" ]]
then
    extra_env+=("DRY_RUN=1")
fi
if [[ -n "${FORCE+x}" ]]
then
    extra_env+=("FORCE=1")
fi

if [[ ${#extra_env[@]} -eq 0 ]];
then
    kubectl -n default create job $JOB --from=cronjob/letsencrypt
else
    kubectl -n default create job $JOB --from=cronjob/letsencrypt --dry-run=client -o yaml \
        | kubectl set env --local -f - "${extra_env[@]}" -o yaml \
        | kubectl -n default create -f -
fi

echo "Waiting for $JOB to complete..."
STATUS=""
while [[ $STATUS != *Complete* && $STATUS != *Failed* ]]; do
    sleep 5
    STATUS=$(kubectl -n default get job $JOB -o 'jsonpath={.status.conditions[?(@.status=="True")].type}')
    echo STATUS=$STATUS
done
kubectl -n default logs --prefix --tail=-1 -l job-name=$JOB

# The CronJob's history limits clean up the job.
[[ $STATUS == *Complete* ]]
