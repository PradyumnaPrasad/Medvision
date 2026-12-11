import { useEffect, useState } from "react";
import { accountRequest } from "../api";
import type { Review } from "../api";

const fields = [
  ["study_reference", "Study reference", 100],
  ["clinical_context", "Clinical context", 300],
  ["technique", "Technique", 200],
  ["comparison", "Comparison", 200],
  ["findings", "Findings", 1200],
  ["impression", "Impression", 700],
] as const;

export function ReviewEditor({
  analysisId,
  studyDirty = false,
}: {
  analysisId: string;
  studyDirty?: boolean;
}) {
  const [doc, setDoc] = useState<Review | null>(null);
  const [reviewed, setReviewed] = useState(false);
  const [dirty, setDirty] = useState(false);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");
  const [open, setOpen] = useState(false);
  const [notice, setNotice] = useState("");
  useEffect(() => {
    let active = true;
    accountRequest<Review>(`/analyses/${analysisId}/review`)
      .then((d) => {
        if (active) {
          setDoc(d);
          setReviewed(!!d.reviewed_at);
        }
      })
      .catch((e) => {
        if (active) setError(String(e.message));
      });
    return () => {
      active = false;
    };
  }, [analysisId]);
  async function save() {
    if (studyDirty) {
      setError("Save patient / study details first, then review the report.");
      return;
    }
    if (!doc) return;
    setBusy(true);
    setError("");
    setNotice("");
    try {
      const saved = await accountRequest<Review>(
        `/analyses/${analysisId}/review`,
        "PUT",
        {
          ...Object.fromEntries(fields.map(([key]) => [key, doc[key]])),
          reviewed,
        },
      );
      setDoc(saved);
      setDirty(false);
      setNotice(
        reviewed ? "Review recorded. Concise PDF is ready." : "Draft saved.",
      );
    } catch (e) {
      setError(e instanceof Error ? e.message : "Could not save report.");
    } finally {
      setBusy(false);
    }
  }
  return (
    <section className="mv-card review-editor">
      <div className="review-editor-heading">
        <div>
          <span className="eyebrow">REPORT PREPARATION</span>
          <h3>Make the draft your own.</h3>
          <p>
            A concise handover summary, with your review recorded. The detailed
            reference PDF remains available above.
          </p>
        </div>
        <button
          type="button"
          className="action"
          aria-expanded={open}
          onClick={() => setOpen(!open)}
        >
          {open ? "Close editor" : "Prepare concise report"}
        </button>
      </div>
      {error && (
        <p className="form-error" role="alert">
          {error}
        </p>
      )}
      {open &&
        (doc ? (
          <div>
            <div className="review-fields">
              {fields.map(([key, label, max]) => (
                <label key={key}>
                  {label}
                  <textarea
                    value={doc[key]}
                    maxLength={max}
                    rows={key === "findings" || key === "impression" ? 4 : 2}
                    onChange={(e) => {
                      setDoc({
                        ...doc,
                        [key]: e.target.value,
                        reviewed_at: null,
                      });
                      setDirty(true);
                      setReviewed(false);
                      setNotice("");
                    }}
                  />
                  <small>
                    {doc[key].length}/{max}
                  </small>
                </label>
              ))}
            </div>
            <p className="review-help">
              Use a de-identified study reference. Add only information you
              know; missing context remains “Not supplied”. Editing clears the
              review acknowledgment.
            </p>
            <label className="review-check">
              <input
                type="checkbox"
                checked={reviewed}
                onChange={(e) => {
                  setReviewed(e.target.checked);
                  setDirty(true);
                }}
              />
              I have checked the image and reviewed these findings and
              impression. This remains a research draft.
            </label>
            <div className="review-actions">
              <button className="action" disabled={busy} onClick={save}>
                {busy
                  ? "Saving…"
                  : reviewed
                    ? "Save reviewed draft"
                    : "Save draft"}
              </button>
              {doc.reviewed_at && !dirty && !studyDirty && (
                <a
                  className="text-link"
                  href={`/api/v1/analyses/${analysisId}/concise.pdf`}
                  download
                >
                  Download concise PDF ↗
                </a>
              )}
              <span>
                {dirty
                  ? "Unsaved changes"
                  : doc.reviewed_at
                    ? `Reviewed by ${doc.reviewer_name}`
                    : "Review pending"}
              </span>
            </div>
            {notice && <p role="status">{notice}</p>}
          </div>
        ) : (
          <p role="status">Loading report…</p>
        ))}
    </section>
  );
}
