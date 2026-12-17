# N2 — NiFi Docker Setup

Run all commands from `C:\Users\User\Downloads\TLCN_1\TLCN`.
This Compose project manages only NiFi. Do not use the main Compose file for these commands.

## Configuration

- Image: `apache/nifi:2.13.0`; project/container: `tlcn-nifi`.
- UI: <https://localhost:8443/nifi/> (also <https://127.0.0.1:8443/nifi/>).
- HTTPS uses a local self-signed certificate. Accept the browser exception only for this local NiFi instance.
- Single User Authentication; credentials and persistent sensitive properties key are in `.env.nifi` (Git ignored).
- JVM: 512 MiB initial / 1 GiB maximum heap; container: 2 GiB RAM / 2 CPUs.
- Restart policy: `no`; start manually after Docker restarts.
- Existing external network: `tlcn_default`. No Kafka/MinIO credentials or flows are configured.

## Start / stop only NiFi

```powershell
docker compose --env-file .env.nifi -p tlcn-nifi -f docker-compose.nifi.yml config --quiet
docker compose --env-file .env.nifi -p tlcn-nifi -f docker-compose.nifi.yml up -d --no-deps nifi
```

Check available host/Docker RAM before starting other services alongside NiFi.

```powershell
docker compose --env-file .env.nifi -p tlcn-nifi -f docker-compose.nifi.yml stop nifi
```

Do not use `down -v` or prune. Preserve `.env.nifi` and the NiFi volumes together.
The sensitive properties key must remain unchanged for encrypted flow configuration.

## Login

Open the ignored local file privately:

```powershell
notepad .env.nifi
```

Use `SINGLE_USER_CREDENTIALS_USERNAME` and `SINGLE_USER_CREDENTIALS_PASSWORD`.
Do not paste credentials into chat, screenshots, Git, or documentation. Do not print full Compose configuration or container environment.
`.env.nifi.example` contains placeholders only; copying it alone does not create usable credentials.

## RAM and startup diagnosis

```powershell
docker stats --no-stream tlcn-nifi
Get-CimInstance Win32_OperatingSystem | Select-Object TotalVisibleMemorySize,FreePhysicalMemory
docker inspect tlcn-nifi --format 'Status={{.State.Status}} OOMKilled={{.State.OOMKilled}} Exit={{.State.ExitCode}} MemoryLimit={{.HostConfig.Memory}}'
docker logs --tail 100 tlcn-nifi
```

Inspect logs locally; redact any sensitive values before sharing. Initial startup may take several minutes.
Docker stdout/stderr rotates at 10 MB × 3 files; application logs use the image's Logback configuration.
If startup fails, inspect the cause before attempting another start. Do not restart other services to compensate.

## Persistence and scope

Six project-specific named volumes mount under `/opt/nifi/nifi-current/`:
`conf`, `state`, `database_repository`, `flowfile_repository`, `content_repository`, `provenance_repository`.
Docker initializes empty named volumes from the image directories (copy-up enabled), preserving configuration ownership and seed files.
The image also declares volumes for logs and extension directories; Docker may create anonymous volumes for these.

N2 verifies installation, local authentication and component discovery only. No processors/FlowFiles are created;
no Open-Meteo request, Kafka topic/message operation or MinIO write is performed.
Kafka/MinIO integration remains unverified until a separately approved step.

## Installation verification

Installed version: 2.13.0. Actual image ID and RepoDigest recorded by Docker:
`sha256:bc4f695c6ae29c51b68062a16463fb4f6c93ccac8609e774d5097af0be034672`.

HTTPS UI returned 200; local token request returned 201; authenticated current-user request confirmed `admin`.
Component discovery confirmed these types, all from version 2.13.0 bundles:

- `org.apache.nifi.processors.standard.InvokeHTTP`
- `org.apache.nifi.processors.attributes.UpdateAttribute`
- `org.apache.nifi.kafka.processors.PublishKafka`
- `org.apache.nifi.kafka.processors.ConsumeKafka`
- `org.apache.nifi.processors.aws.s3.PutS3Object`
- `org.apache.nifi.kafka.service.Kafka3ConnectionService`
- `org.apache.nifi.processors.aws.credentials.provider.service.AWSCredentialsProviderControllerService`

Root flow had zero processors, process groups and connections. JVM settings were confirmed as `-Xms512m -Xmx1g`;
Docker limit was 2147483648 bytes and 2 CPUs; all six named mounts were present on `tlcn_default`.
The five previously running containers retained their IDs, status, start times and restart counts.
Persistence was checked through mount/configuration presence; no restart or data-writing persistence test was performed.

Image behavior references:
- https://hub.docker.com/r/apache/nifi
- https://github.com/apache/nifi/blob/rel/nifi-2.13.0/nifi-docker/dockerhub/sh/start.sh
- https://github.com/apache/nifi/blob/rel/nifi-2.13.0/nifi-docker/dockerhub/Dockerfile
