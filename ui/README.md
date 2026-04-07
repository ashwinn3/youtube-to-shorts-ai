# UI

Local frontend for the YouTube to Shorts AI app. This package is a plain Vite app that talks to the FastAPI backend at `http://127.0.0.1:8000` during development.

The root [`README.md`](../README.md) is the best starting point for the full project overview and local setup. Use this file when you only need frontend-specific commands.

## Prerequisites

- Node.js 18+
- npm 10+

## Install

```bash
cd ui
npm install
```

## Run

```bash
npm run dev
```

The UI will be available at `http://127.0.0.1:5173`.

## Validate

```bash
npm test
npm run lint
npm run format:check
```

`npm test` is currently a production-build smoke test rather than a dedicated browser test suite.
