FROM python:3.11-slim

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY scripts/ /app/scripts/

# No CMD/ENTRYPOINT: k8s manifests set `command` and `workingDir`
# explicitly per workload (training Job vs TensorBoard Deployment).
