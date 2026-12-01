// Uses Array.prototype.toSorted (Node 20+). On Node 16 this throws a TypeError.
export function topScores(scores) {
  return scores.toSorted((a, b) => b - a).slice(0, 3);
}
