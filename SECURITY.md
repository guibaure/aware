# Security policy

## Supported versions

AWARE is in alpha. Until a first release, only the latest commit of `main` is supported. Fixes
reach it through `dev`.

## Report a vulnerability

Do not open a public issue. Report it privately:

1. Go to the repository's **Security** tab.
2. Choose **Report a vulnerability**, or open
   <https://github.com/guibaure/aware/security/advisories/new>.
3. Describe the problem, the affected version or commit, and steps to reproduce it.

GitHub offers this form for public repositories only. If you cannot open it, write to
<guibaure@pm.me>.

The maintainer will acknowledge the report, work with you on a fix, and agree on a
disclosure date with you.

## What counts as a vulnerability

These behaviours break the guarantees that AWARE documents:

- A tool runs although its policy is `FORBIDDEN`, or an `APPROVAL` tool runs without
  approval.
- An external effect runs a second time after a crash, without an explicit resolution.
- A stored run or benchmark campaign is silently altered, mixed with another run, or
  resumed under a different identity.
- A store method is open to SQL injection.

## Out of scope

- Behaviour of the tools, drivers, predictors and codecs that you supply. AWARE trusts
  them; a codec that deserialises untrusted data unsafely is a defect in that codec.
- Access to the SQLite files by someone who already has file-system access.
