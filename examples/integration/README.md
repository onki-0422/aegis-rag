# Minimal integration example

The actual executable example is `src/aegisrag/gateway.py`. It uses standard-library HTTP to call the independent backend. Start it with the README commands. The packaged `web/` assets are an example website; neither model inference nor service credentials run in that browser.

Your website submits `{ "question": "..." }` to your own authenticated `/chat` route. The gateway authenticates the operator-provisioned account, obtains a server-owned random session and forwards a real turn. `/reset` can reset only that account. This provides a small reference for replacing HTTP Basic with your platform's authenticated principal; never derive the principal from an arbitrary browser header or accept another user's session ID.

For backend-only integration without the educational debug wrapper, call `/v1/chat/turn` and reset using the same server-owned session mapping. The optional debug routes are required only by this educational example and should not be public. An existing independent CLI client lives in `examples/synthetic-shop/platform_client.py`; use it only with trusted server-side session IDs.
