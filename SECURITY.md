# Security

## Supported versions

Only the latest `main`.

## Report a problem

Please don't open a public issue for a security problem. Use the repository's
**Security** tab, then **Report a vulnerability**. That report is private.

## What this demo is not

This is demo code for a webinar, not a production service.

- `users.acl` and `.env.example` hold local-only demo passwords. Change all of them
  before FalkorDB runs anywhere reachable from outside (README, "Cloud machine").
- `docker-compose.yml` opens ports 6379 and 3000 on your machine. Don't run it on a
  public host as is.
- Your model key lives in `.env`, which git ignores. Never commit it.
