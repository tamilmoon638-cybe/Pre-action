import { Router, type IRouter } from "express";
import { db } from "@workspace/db";
import { sessionsTable, predictionsTable } from "@workspace/db";
import { eq, count, desc } from "drizzle-orm";
import {
  CreateSessionBody,
  SavePredictionBody,
  GetSessionParams,
  DeleteSessionParams,
  SavePredictionParams,
  ListPredictionsParams,
} from "@workspace/api-zod";

const router: IRouter = Router();

router.post("/sessions", async (req, res) => {
  const body = CreateSessionBody.safeParse(req.body);
  const name = body.success ? body.data.name : undefined;

  const [session] = await db.insert(sessionsTable).values({ name }).returning();

  const predictionCount = await db
    .select({ value: count() })
    .from(predictionsTable)
    .where(eq(predictionsTable.sessionId, session.id));

  res.status(201).json({
    ...session,
    predictionCount: predictionCount[0]?.value ?? 0,
  });
});

router.get("/sessions", async (_req, res) => {
  const sessions = await db.select().from(sessionsTable).orderBy(desc(sessionsTable.createdAt));

  const result = await Promise.all(
    sessions.map(async (session) => {
      const [{ value }] = await db
        .select({ value: count() })
        .from(predictionsTable)
        .where(eq(predictionsTable.sessionId, session.id));
      return { ...session, predictionCount: Number(value) };
    })
  );

  res.json(result);
});

router.get("/sessions/:sessionId", async (req, res) => {
  const params = GetSessionParams.safeParse({ sessionId: req.params.sessionId });
  if (!params.success) {
    res.status(400).json({ error: "Invalid session ID" });
    return;
  }

  const [session] = await db
    .select()
    .from(sessionsTable)
    .where(eq(sessionsTable.id, params.data.sessionId));

  if (!session) {
    res.status(404).json({ error: "Session not found" });
    return;
  }

  const [{ value }] = await db
    .select({ value: count() })
    .from(predictionsTable)
    .where(eq(predictionsTable.sessionId, session.id));

  res.json({ ...session, predictionCount: Number(value) });
});

router.delete("/sessions/:sessionId", async (req, res) => {
  const params = DeleteSessionParams.safeParse({ sessionId: req.params.sessionId });
  if (!params.success) {
    res.status(400).json({ error: "Invalid session ID" });
    return;
  }

  await db.delete(sessionsTable).where(eq(sessionsTable.id, params.data.sessionId));
  res.status(204).send();
});

router.post("/sessions/:sessionId/predictions", async (req, res) => {
  const params = SavePredictionParams.safeParse({ sessionId: req.params.sessionId });
  if (!params.success) {
    res.status(400).json({ error: "Invalid session ID" });
    return;
  }

  const body = SavePredictionBody.safeParse(req.body);
  if (!body.success) {
    res.status(400).json({ error: "Invalid prediction data", details: body.error.issues });
    return;
  }

  const [prediction] = await db
    .insert(predictionsTable)
    .values({
      sessionId: params.data.sessionId,
      actionName: body.data.actionName,
      category: body.data.category,
      confidence: String(body.data.confidence),
      topPredictions: JSON.stringify(body.data.topPredictions),
    })
    .returning();

  res.status(201).json({
    ...prediction,
    confidence: parseFloat(prediction.confidence),
    topPredictions: JSON.parse(prediction.topPredictions),
  });
});

router.get("/sessions/:sessionId/predictions", async (req, res) => {
  const params = ListPredictionsParams.safeParse({ sessionId: req.params.sessionId });
  if (!params.success) {
    res.status(400).json({ error: "Invalid session ID" });
    return;
  }

  const predictions = await db
    .select()
    .from(predictionsTable)
    .where(eq(predictionsTable.sessionId, params.data.sessionId))
    .orderBy(desc(predictionsTable.detectedAt));

  res.json(
    predictions.map((p) => ({
      ...p,
      confidence: parseFloat(p.confidence),
      topPredictions: JSON.parse(p.topPredictions),
    }))
  );
});

export default router;
