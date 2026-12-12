import type { GroundingResult } from "./types";

export function evidenceCheckLabel(g: GroundingResult): string {
  if (g.checked_statements != null && g.supported_statements != null)
    return g.checked_statements > 0
      ? `${g.supported_statements}/${g.checked_statements} passed`
      : "No statements checked";
  return g.score === 1 && !g.unsupported.length && !g.contradictions.length
    ? "No flags recorded" : "Review flags";
}
