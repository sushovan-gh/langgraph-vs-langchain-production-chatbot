# API Rate Limits

## Limits per plan
The REST API allows 60 requests per minute on Free, 600 requests per minute on Pro and 3,000 requests per minute on Business. Limits are applied per API token.

## When you exceed the limit
Requests over the limit receive HTTP 429 with a Retry-After header that says how many seconds to wait. Use exponential backoff instead of retrying immediately.

## Bulk endpoints
Bulk endpoints accept up to 100 items per request and count as a single request against the limit.
