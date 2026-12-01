import assert from "node:assert/strict";
import test from "node:test";

import {
  apiErrorMessage,
  buildAnalyzeBody,
  describeViolation,
  friendlyError,
  isGithubUrl,
  repositoryLabel,
} from "./analysisTarget.js";

test("request body trims input and defaults to the API's own folder", () => {
  assert.deepEqual(
    buildAnalyzeBody({ repository: "  ", question: "  ", sourcegraph: 1 }, 0),
    { repository: ".", question: null, top_k: 5, sourcegraph: true, llm: false, local: false }
  );
  assert.equal(
    buildAnalyzeBody({ repository: " https://github.com/a/b ", question: " Why? " }, true).question,
    "Why?"
  );
});

test("GitHub URLs are recognised", () => {
  assert.ok(isGithubUrl("https://github.com/pallets/flask"));
  assert.ok(isGithubUrl("github.com/psf/requests/"));
  assert.ok(!isGithubUrl("E:/Projects/x"));
  assert.ok(!isGithubUrl("https://github.com/pallets"));
});

test("repository label prefers the GitHub name", () => {
  assert.equal(
    repositoryLabel({ repository_url: "https://github.com/pallets/flask", repository: "C:/tmp/x" }),
    "pallets/flask"
  );
  assert.equal(repositoryLabel({ repository: "E:\\Projects\\demo" }), "demo");
  assert.equal(repositoryLabel(null), "repository");
  assert.equal(
    repositoryLabel({ requested_repository: "demo:node-engine-mismatch", repository: "C:/x/node-engine-mismatch" }),
    "demo · node-engine-mismatch"
  );
});

test("API error detail is shown when present", async () => {
  const withDetail = { status: 422, json: async () => ({ detail: "Could not clone." }) };
  assert.equal(await apiErrorMessage(withDetail, "Analysis"), "Analysis: Could not clone.");
  const withoutBody = { status: 500, json: async () => { throw new Error("x"); } };
  assert.equal(await apiErrorMessage(withoutBody, "Analysis"), "Analysis returned HTTP 500");
});

test("network failures explain how to start the API", () => {
  assert.match(friendlyError(new TypeError("Failed to fetch")), /start-api\.ps1/);
  assert.equal(friendlyError(new Error("boom")), "boom");
});

test("violations read as one sentence", () => {
  assert.equal(
    describeViolation({
      runtime: "python",
      requirement: ">=3.11",
      requirement_source: "pyproject.toml:project.requires-python",
      violating: ["3.9 (.github/workflows/ci.yml:setup-python)"],
    }),
    "Python requirement >=3.11 (pyproject.toml:project.requires-python) is violated by CI 3.9 (.github/workflows/ci.yml:setup-python)"
  );
});

test("analysis targets round-trip through the page URL", async () => {
  const { searchFromTarget, targetFromSearch } = await import("./analysisTarget.js");
  for (const target of [
    { repository: "https://github.com/pallets/flask", question: "Why?", sourcegraph: true, local: false },
    { repository: ".", question: "", sourcegraph: false, local: true },
  ]) {
    assert.deepEqual(targetFromSearch(searchFromTarget(target)), target);
  }
  // The default (the failing demo, Sourcegraph on) is a clean URL.
  assert.equal(
    searchFromTarget({
      repository: "demo:python-version-mismatch",
      question: "Does the CI Python version satisfy requires-python?",
      sourcegraph: true,
      local: false,
    }),
    ""
  );
  assert.deepEqual(targetFromSearch(""), {
    repository: "demo:python-version-mismatch",
    question: "Does the CI Python version satisfy requires-python?",
    sourcegraph: true,
    local: false,
  });
});

test("development facts are listed with their source", async () => {
  const { developmentFacts, hasNoCi } = await import("./analysisTarget.js");
  const facts = developmentFacts({
    platform: { docker_base_image: { value: "python:3.10-slim", evidence: [{ source: "Dockerfile:FROM" }] } },
    dependencies: { dependency_count: { value: 19, evidence: [{ source: "requirements.txt" }] } },
    requirements: { python: { value: ">=3.11", evidence: [{ source: "pyproject.toml" }] } },
  });
  assert.deepEqual(facts.map((f) => `${f.label}=${f.value}@${f.source}`), [
    "Python (requirement)=>=3.11@pyproject.toml",
    "Docker base image=python:3.10-slim@Dockerfile:FROM",
    "Dependencies=19@requirements.txt",
  ]);
  assert.ok(hasNoCi({ ci_workflow_files: [] }));
  assert.ok(!hasNoCi({ ci_workflow_files: [".github/workflows/ci.yml"] }));
  assert.ok(!hasNoCi({}));
});
