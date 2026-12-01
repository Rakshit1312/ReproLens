import assert from "node:assert/strict";
import test from "node:test";

import { applyStep, formatDuration, plannedSteps, readNdjson } from "./analysisStream.js";

function responseOf(chunks) {
  const encoder = new TextEncoder();
  return {
    body: new ReadableStream({
      start(controller) {
        for (const chunk of chunks) controller.enqueue(encoder.encode(chunk));
        controller.close();
      },
    }),
  };
}

test("NDJSON lines are read even when split across chunks", async () => {
  const lines = [];
  await readNdjson(
    responseOf(['{"type":"step","id":"res', 'olve"}\n{"type":"res', 'ult","report":{"a":1}}\n']),
    (line) => lines.push(line)
  );
  assert.deepEqual(lines, [
    { type: "step", id: "resolve" },
    { type: "result", report: { a: 1 } },
  ]);
});

test("a step's running record is replaced in place by its result", () => {
  let steps = applyStep([], { id: "resolve", status: "running" });
  steps = applyStep(steps, { id: "dev_fingerprint", status: "running" });
  steps = applyStep(steps, { id: "resolve", status: "done", ms: 3 });
  assert.deepEqual(steps.map((s) => `${s.id}:${s.status}`), ["resolve:done", "dev_fingerprint:running"]);
});

test("the local step is planned only when requested", () => {
  assert.ok(!plannedSteps({ local: false }).some((s) => s.id === "local"));
  assert.ok(plannedSteps({ local: true }).some((s) => s.id === "local"));
  assert.equal(formatDuration(240), "240 ms");
  assert.equal(formatDuration(2450), "2.5 s");
});
