#!/usr/bin/env bash
# Registers the ProteinDex1 environment and submits the data pipeline as an Azure ML job.
# Usage: bash submit_azureml.sh
set -euo pipefail

WORKSPACE="ml-ws-marcos-esteban-fernandez"
RESOURCE_GROUP="rg-ceu-doc-proyectos2-marcos-estaban-fernandez-calzada-ne"
cd "$(dirname "$0")"

if ! command -v az >/dev/null 2>&1; then
    echo "== Installing Azure CLI"
    curl -sL https://aka.ms/InstallAzureCLIDeb | sudo bash
fi
az extension show -n ml >/dev/null 2>&1 || az extension add -n ml -y
az account show >/dev/null 2>&1 || az login --use-device-code

echo "== Registering environment (builds the CUDA image in Azure)"
az ml environment create -f azureml/env/env.yml -w "$WORKSPACE" -g "$RESOURCE_GROUP"

echo "== Submitting data pipeline job"
az ml job create -f azureml/job.yml -w "$WORKSPACE" -g "$RESOURCE_GROUP" --query studio_url -o tsv
echo "Follow the job in the link above. It runs for many hours."
