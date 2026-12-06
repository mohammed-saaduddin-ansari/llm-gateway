# Security policy

## Reporting a vulnerability

Please report security issues privately through GitHub: open the **Security** tab of this repository and choose **Report a vulnerability**. Please do not open a public issue for a suspected vulnerability.

You can expect an acknowledgement within a few days. Fixes are made on the `main` branch, which is the only supported version.

## Scope notes

The gateway holds provider API keys and sees every prompt, so issues in authentication, budget enforcement, redaction or log handling are in scope. The repository uses fake providers and fake keys only. If you find a real credential anywhere in the history, please report it the same way.
