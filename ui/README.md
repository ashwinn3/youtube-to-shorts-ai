# UI

Local frontend for the BoK app. This package is a plain Vite app that proxies API requests to `http://127.0.0.1:8000` during development.

## Prerequisites

- Node.js 18+
- npm 10+

## Install

From the `ui` directory:

```bash
npm install
```

## Run the app

Start the Vite dev server:

```bash
npm run dev
```

The app will be available at `http://127.0.0.1:5173`.

## Test the app

There is no dedicated browser or unit test suite in this package yet. For now, the test command is a production-build smoke test:

```bash
npm test
```

You can also run the underlying build directly:

```bash
npm run build
```

To preview the production build locally:

```bash
npm run preview
```

## Lint the app

Run Biome lint checks across the UI files:

```bash
npm run lint
```

## Format the app

Check formatting without changing files:

```bash
npm run format:check
```

Rewrite files to the default Biome format:

```bash
npm run format
```

## Note on lint and format commands

The lint and format scripts use `npx` to fetch Biome on first run because the UI package does not currently vendor a formatter/linter dependency. If you want those tools fully pinned in the project, add `@biomejs/biome` as a dev dependency later.
