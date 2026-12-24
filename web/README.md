# chromadose web app

A browser front-end over the `chromadose` film-dosimetry library, aimed at
researchers and clinical physics departments who want the pipeline without the
CLI. The library and CLI stay the source of truth; this is an additional surface.

```
web/
├── backend/     FastAPI service wrapping the chromadose Python package (implemented)
└── frontend/    Single-page UI (first pass, no build step), served by the backend at /
```

- **backend/** — HTTP API mapping 1:1 to the library functions (calibrate, solve,
  gamma, plan-geometry, export RT Dose / SR, PDF report). See `backend/README.md`.
- **frontend/** — a first-pass UI covering calibrate → dose → gamma → export, plus
  an RT Plan geometry tool. The backend serves it at `/`, so one process runs the
  whole app. See `frontend/README.md`. It stands in until the Claude Design mock
  is imported.

## Who it is for, and data handling

A public copy is a demonstration: no login, anonymised data only. The app has no
accounts of its own, by choice.

- Uploads are used for the request they came with. Temporary files are deleted
  when it finishes; there is no database and nothing is stored in the browser.
- The server's access log has the network address, time, path and status of each
  request, not file names, file contents or case IDs.
- The same statement is shown to users in the page footer. If you change what the
  app stores or logs, change it there too.

## Run your own copy

A clinic or department should run its own copy, on its own network, and keep
everyone else out with its own login:

```bash
docker build -f web/backend/Dockerfile -t chromadose-web .   # from the repo root
docker run -d --restart unless-stopped -p 127.0.0.1:8000:8000 chromadose-web
```

`127.0.0.1` keeps the app reachable from that machine only. Put a reverse proxy in
front of it that provides HTTPS and your organisation's sign-in. You remain
responsible for your own data-protection and governance approvals; until you have
them, use anonymised data. Settings (upload size, concurrent requests) are in
`backend/README.md`.

> **RESEARCH USE ONLY — NOT A MEDICAL DEVICE.** See the chromadose `DISCLAIMER.md`.
