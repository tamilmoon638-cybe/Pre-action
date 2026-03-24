# Workspace

## Overview

pnpm workspace monorepo using TypeScript. Each package manages its own dependencies.

## Stack

- **Monorepo tool**: pnpm workspaces
- **Node.js version**: 24
- **Package manager**: pnpm
- **TypeScript version**: 5.9
- **API framework**: Express 5
- **Database**: PostgreSQL + Drizzle ORM
- **Validation**: Zod (`zod/v4`), `drizzle-zod`
- **API codegen**: Orval (from OpenAPI spec)
- **Build**: esbuild (CJS bundle)

## Structure

```text
artifacts-monorepo/
├── artifacts/              # Deployable applications
│   ├── api-server/         # Express API server
│   └── preaction-detector/ # Pre-Action Detection System (React + Vite)
├── lib/                    # Shared libraries
│   ├── api-spec/           # OpenAPI spec + Orval codegen config
│   ├── api-client-react/   # Generated React Query hooks
│   ├── api-zod/            # Generated Zod schemas from OpenAPI
│   └── db/                 # Drizzle ORM schema + DB connection
├── scripts/                # Utility scripts
├── pnpm-workspace.yaml
├── tsconfig.base.json
├── tsconfig.json
└── package.json
```

## Applications

### Pre-Action Detection System (`artifacts/preaction-detector`)

A real-time AI-powered web app using live webcam feed + MediaPipe to predict the next action a person will take from 118 distinct action categories.

**Key features:**
- Live webcam feed with skeleton overlay
- Real-time pose detection via `@mediapipe/tasks-vision` (GPU → CPU fallback)
- Heuristic inference engine scoring 118 actions across 10 categories
- Top-5 predictions with confidence bars
- Session management with prediction history saved to PostgreSQL
- Dark futuristic UI with animated data readouts

**Action categories (118 total):**
1. Locomotion & Movement (15)
2. Posture Changes (12)
3. Upper Body Actions (20)
4. Hand & Finger Actions (15)
5. Lower Body Actions (10)
6. Head & Facial Actions (12)
7. Social & Interaction Actions (10)
8. Sports & Exercise Actions (8)
9. Daily Activities (10)
10. Emergency & Safety Actions (6)

**Frontend packages:** `@mediapipe/tasks-vision`, `framer-motion`, `recharts`, `lucide-react`, `clsx`, `tailwind-merge`

### API Server (`artifacts/api-server`)

Express 5 API server with session and prediction management routes.

**Routes:**
- `GET /api/healthz` — Health check
- `POST /api/sessions` — Create detection session
- `GET /api/sessions` — List all sessions
- `GET /api/sessions/:id` — Get session by ID
- `DELETE /api/sessions/:id` — Delete session
- `POST /api/sessions/:id/predictions` — Save a prediction
- `GET /api/sessions/:id/predictions` — List predictions for session

## Database Schema

- `sessions` — Detection sessions (id, name, created_at)
- `predictions` — Action prediction events (id, session_id, action_name, category, confidence, top_predictions JSON, detected_at)

## TypeScript & Composite Projects

Every package extends `tsconfig.base.json` which sets `composite: true`. The root `tsconfig.json` lists all packages as project references.

- **Always typecheck from the root** — run `pnpm run typecheck`
- **`emitDeclarationOnly`** — we only emit `.d.ts` files during typecheck
- **Project references** — when package A depends on package B, A's `tsconfig.json` must list B in its `references` array

## Root Scripts

- `pnpm run build` — runs `typecheck` first, then recursively runs `build` in all packages that define it
- `pnpm run typecheck` — runs `tsc --build --emitDeclarationOnly` using project references
- `pnpm --filter @workspace/api-spec run codegen` — regenerate API client and Zod schemas from OpenAPI spec

## Packages

### `lib/api-spec` — OpenAPI + Codegen

Run codegen: `pnpm --filter @workspace/api-spec run codegen`

### `lib/db` — Database

Push schema: `pnpm --filter @workspace/db run push`
