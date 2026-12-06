# Deploying Nucleo to Azure Container Apps

Live app: https://nucleo.icyplant-b71bcaff.francecentral.azurecontainerapps.io

The image is built on your PC with Docker Desktop and uploaded to Azure. Cloud builds
(`az containerapp up --source .`, ACR Tasks) are blocked on this subscription
(`TasksOperationsNotAllowed`), so don't use them.

All commands are PowerShell (type `powershell` first in a Command Prompt), run from the
project root (the folder that holds `Dockerfile`), with Docker Desktop running.

## One-time setup (already done)

```powershell
winget install -e --id Microsoft.AzureCLI
winget install -e --id Docker.DockerDesktop
az login
az extension add --name containerapp --upgrade
```

Resources: resource group `nucleo-rg`, registry `ca5ab1c50ad9acr` (admin login enabled),
environment `nucleo-env`, app `nucleo`.

## Updating after a code change

Use a new tag each time (v2, v3, …):

```powershell
az acr login --name ca5ab1c50ad9acr
docker build -t ca5ab1c50ad9acr.azurecr.io/nucleo:v2 .
docker push ca5ab1c50ad9acr.azurecr.io/nucleo:v2
az containerapp update --name nucleo --resource-group nucleo-rg --image ca5ab1c50ad9acr.azurecr.io/nucleo:v2
```

## Recreating the app from scratch

`az containerapp up --image ...` fails on express environments
(`ExpressRegistrySystemIdentityNotSupported`); use `create` with the registry password instead:

```powershell
$pw = az acr credential show --name ca5ab1c50ad9acr --query "passwords[0].value" -o tsv
az containerapp create --name nucleo --resource-group nucleo-rg --environment nucleo-env --image ca5ab1c50ad9acr.azurecr.io/nucleo:v1 --registry-server ca5ab1c50ad9acr.azurecr.io --registry-username ca5ab1c50ad9acr --registry-password $pw --ingress external --target-port 8000
```

## Size

The default size (0.25 CPU, 0.5 GiB) is enough: prediction, SHAP (~1 s) and LIME all work.
The app sleeps when unused; the first visit afterwards takes ~10 s.

## Logs if something fails

```powershell
az containerapp logs show --name nucleo --resource-group nucleo-rg --follow
```

## Cost and clean-up

- Container Apps: a monthly free allowance covers a demo that sleeps when unused.
- The container registry (Basic) costs about 5 USD per month while it exists.

Delete everything when the project is over:

```powershell
az group delete --name nucleo-rg
```
