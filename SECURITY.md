# Security policy

## Supported versions

Only the latest release on `main` receives security fixes while the project is pre-1.0.

## Reporting a vulnerability

Please report suspected vulnerabilities privately, using GitHub's
"Report a vulnerability" (private security advisory) on this repository. Do not open a public
issue for a vulnerability.

Include what you found, how to reproduce it, and its impact. You will receive an acknowledgement
within 7 days. Please allow time for a fix before public disclosure.

In scope: sandbox escapes through Pipeline's container configuration, model output reaching the
host (execution, writes outside run state), hidden-test leaks, loopback/API-key bypasses of
platform-owned inference servers, and integrity bypasses of the integrator or the gate.

Out of scope: vulnerabilities in Docker, the kernel, llama.cpp or model weights themselves, and
the behaviour of external endpoints or an external operator agent you configure.

See [docs/SECURITY.md](docs/SECURITY.md) for the security model.
