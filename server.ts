import { execFile } from "node:child_process";
import crypto from "node:crypto";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { promisify } from "node:util";
import express from "express";

const execFileAsync = promisify(execFile);
const PORT = 3000;
const VALID_ACTIONS = new Set([
  "RETRIEVE_LOCAL_MEMORY",
  "SEARCH_WEB_AND_STORE",
  "VERIFY_ACROSS_SOURCES",
]);

async function runPythonAgent(args: string[]): Promise<unknown> {
  const { stdout, stderr } = await execFileAsync("python3", ["agent.py", ...args, "--json"], {
    cwd: process.cwd(),
    timeout: 30_000,
    maxBuffer: 4 * 1024 * 1024,
  });

  if (stderr && stderr.trim() && !stdout.trim()) {
    throw new Error(stderr.trim());
  }
  return JSON.parse(stdout);
}

async function startServer(): Promise<void> {
  const app = express();
  app.use(express.json({ limit: "25mb" }));

  app.get("/api/state", async (_req, res) => {
    try {
      const data = await runPythonAgent(["--state"]);
      res.json(data);
    } catch (err) {
      res.status(500).json({ error: err instanceof Error ? err.message : "Failed to load agent state" });
    }
  });

  app.post("/api/ask", async (req, res) => {
    try {
      const query = typeof req.body?.query === "string" ? req.body.query.trim() : "";
      if (!query || query.length > 500) {
        res.status(400).json({ error: "Query must be a non-empty string under 500 characters." });
        return;
      }

      const args = ["--query", query];
      const action = typeof req.body?.action === "string" ? req.body.action : "";
      if (action && VALID_ACTIONS.has(action)) {
        args.push("--action", action);
      }
      if (req.body?.explore === false) {
        args.push("--no-explore");
      }
      if (req.body?.offline === true) {
        args.push("--offline");
      }
      if (typeof req.body?.alpha === "number" && Number.isFinite(req.body.alpha) && req.body.alpha >= 0 && req.body.alpha <= 2) {
        args.push("--alpha", String(req.body.alpha));
      }

      const episode = await runPythonAgent(args);
      res.json(episode);
    } catch (err) {
      res.status(500).json({ error: err instanceof Error ? err.message : "Agent execution failed" });
    }
  });

  app.post("/api/feedback", async (req, res) => {
    try {
      const episodeId = Number(req.body?.episode_id);
      const rating = Number(req.body?.rating);
      if (!Number.isInteger(episodeId) || episodeId <= 0) {
        res.status(400).json({ error: "Valid positive integer episode_id is required." });
        return;
      }
      if (rating !== 1 && rating !== -1) {
        res.status(400).json({ error: "Rating must be 1 or -1." });
        return;
      }

      const result = await runPythonAgent(["--feedback", String(episodeId), String(rating)]);
      res.json(result);
    } catch (err) {
      res.status(500).json({ error: err instanceof Error ? err.message : "Feedback update failed" });
    }
  });

  app.post("/api/demo", async (req, res) => {
    try {
      const reset = req.body?.reset !== false;
      const args = ["--demo"];
      if (!reset) {
        args.push("--no-reset");
      }
      const result = await runPythonAgent(args);
      res.json(result);
    } catch (err) {
      res.status(500).json({ error: err instanceof Error ? err.message : "Learning demo failed" });
    }
  });

  app.post("/api/reset", async (_req, res) => {
    try {
      const result = await runPythonAgent(["--reset"]);
      res.json(result);
    } catch (err) {
      res.status(500).json({ error: err instanceof Error ? err.message : "Reset failed" });
    }
  });

  app.post("/api/analyze", async (req, res) => {
    const rawName = typeof req.body?.filename === "string" ? req.body.filename : "upload.bin";
    const safeName = path.basename(rawName).replace(/[^a-zA-Z0-9._-]/g, "_") || "upload.bin";
    const contentBase64 = typeof req.body?.contentBase64 === "string" ? req.body.contentBase64 : "";
    const question = typeof req.body?.question === "string" ? req.body.question.trim().slice(0, 400) : "";
    const ingest = req.body?.ingest !== false;

    if (!contentBase64) {
      res.status(400).json({ error: "No file payload provided." });
      return;
    }

    const buffer = Buffer.from(contentBase64, "base64");
    if (buffer.length === 0 || buffer.length > 15 * 1024 * 1024) {
      res.status(400).json({ error: "File size must be between 1 byte and 15 MB." });
      return;
    }

    const tmpDir = path.join(os.tmpdir(), "rl_agent_uploads");
    fs.mkdirSync(tmpDir, { recursive: true });
    const tmpPath = path.join(tmpDir, `${crypto.randomUUID()}_${safeName}`);

    try {
      fs.writeFileSync(tmpPath, buffer);
      const args = ["--analyze", tmpPath, "--filename", safeName];
      if (question) {
        args.push("--question", question);
      }
      if (!ingest) {
        args.push("--no-ingest");
      }
      const result = await runPythonAgent(args);
      res.json(result);
    } catch (err) {
      res.status(500).json({ error: err instanceof Error ? err.message : "File analysis failed" });
    } finally {
      fs.rmSync(tmpPath, { force: true });
    }
  });

  if (process.env.NODE_ENV !== "production") {
    const { createServer: createViteServer } = await import("vite");
    const vite = await createViteServer({
      server: { middlewareMode: true },
      appType: "spa",
    });
    app.use(vite.middlewares);
  } else {
    const distDir = path.resolve(process.cwd(), "dist");
    app.use(express.static(distDir));
    app.get("*", (_req, res) => {
      const indexHtml = path.join(distDir, "index.html");
      if (fs.existsSync(indexHtml)) {
        res.sendFile(indexHtml);
      } else {
        res.status(404).send("Build artifacts not found.");
      }
    });
  }

  app.listen(PORT, "0.0.0.0", () => {
    console.log(`RL Web Agent server listening on http://0.0.0.0:${PORT}`);
  });
}

startServer().catch((err) => {
  console.error("Server failed to start:", err);
  process.exit(1);
});
