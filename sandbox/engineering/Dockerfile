# Sandbox image for repository-engineering test runs.
# The same digest-pinned base as the acceptance sandbox, plus a test runner (pytest), git
# (repository fixtures in tests) and this platform's own runtime dependencies, so a target
# repository's existing test suite can run with no network.
# Build (network is used at build time only; containers run with --network none):
#   docker build -t pipeline-eng-sandbox:1 sandbox/engineering
FROM python@sha256:aa943ce411423c7582288f18707ff66eddcbaeb510502d747a72aeb34f30d159
RUN apt-get update \
 && apt-get install -y --no-install-recommends git \
 && rm -rf /var/lib/apt/lists/*
RUN pip install --no-cache-dir --disable-pip-version-check \
    pytest==9.2.0 apsw==3.54.1.0 psutil==7.2.2 pydantic==2.13.5 numpy==2.5.4
