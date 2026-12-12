import { useEffect, useState } from "react";
import { accountRequest } from "../api";
import type { Review, StudyInput } from "../api";

const fields = [
  ["clinical_context", "Clinical information", 300],
  ["technique", "Technique", 200],
  ["comparison", "Comparison / priors", 200],
  ["findings", "Findings", 1200],
  ["impression", "Impression", 700],
] as const;

export function ReviewEditor({ analysisId, studyDirty = false, study, onDirtyChange }: {
  analysisId: string;
  studyDirty?: boolean;
  study: StudyInput;
  onDirtyChange?: (dirty: boolean) => void;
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
    accountRequest<Review>(`/analyses/${analysisId}/review`).then(d => {
      if (active) { setDoc(d); setReviewed(!!d.reviewed_at); }
    }).catch(e => { if (active) setError(e.message); });
    return () => { active = false; };
  }, [analysisId]);
  useEffect(() => {
    onDirtyChange?.(dirty);
    const guard = (event: BeforeUnloadEvent) => {
      if (dirty) { event.preventDefault(); event.returnValue = ""; }
    };
    window.addEventListener("beforeunload", guard);
    return () => { window.removeEventListener("beforeunload", guard); onDirtyChange?.(false); };
  }, [dirty, onDirtyChange]);
  function edit(key: keyof Review, value: string) {
    if (!doc) return;
    setDoc({ ...doc, [key]: value, reviewed_at: null });
    setDirty(true); setReviewed(false); setNotice("");
  }
  async function save() {
    if (!doc || studyDirty) return;
    setBusy(true); setError(""); setNotice("");
    try {
      const saved = await accountRequest<Review>(`/analyses/${analysisId}/review`, "PUT", {
        ...Object.fromEntries(fields.map(([key]) => [key, doc[key]])),
        study_reference: doc.study_reference, reviewed,
      });
      setDoc(saved); setDirty(false);
      setNotice(reviewed ? "Review recorded. Your one-page PDF is ready." : "Draft saved. Review it before exporting.");
    } catch (e) { setError(e instanceof Error ? e.message : "Could not save report."); }
    finally { setBusy(false); }
  }
  const overlong = doc && fields.some(([key, , max]) => doc[key].length > max);
  const ready = !!doc?.reviewed_at && !dirty && !studyDirty;
  const status = ready ? "Review recorded" : dirty ? "Unsaved changes" : "Draft · review pending";
  const field = (key: typeof fields[number][0]) => {
    const spec = fields.find(f => f[0] === key)!;
    return doc && <label className={`report-field report-field-${key}`} key={key}>
      <span>{spec[1]}</span>
      <textarea value={doc[key]} maxLength={spec[2]}
        rows={key === "findings" || key === "impression" ? 4 : 2}
        onChange={e => edit(key, e.target.value)}
        placeholder="Not supplied. Enter only information known for this examination." />
      <small>{doc[key].length}/{spec[2]}</small>
    </label>;
  };
  return <section className="mv-card review-editor">
    <div className="review-editor-heading">
      <div><span className="eyebrow">REPORT PREPARATION</span>
        <h3>Concise review summary</h3>
        <p>Prepare a clear, one-page handover. Patient details follow the study; report wording stays editable.</p>
      </div>
      <button type="button" className="action" aria-expanded={open} onClick={() => setOpen(!open)}>
        {open ? "Close editor" : "Prepare concise report"}
      </button>
    </div>
    {error && <p className="form-error" role="alert">{error}</p>}
    {open && (doc ? <div className="report-composer">
      <div className="report-paper">
        <div className="report-paper-masthead"><b>MEDVISION</b><span>{status}</span></div>
        <h2>Chest X-ray review summary</h2>
        <dl className="report-patient-grid">
          <div><dt>Patient</dt><dd>{study.patient_name || "Not supplied"}</dd></div>
          <div><dt>Study reference</dt><dd>{study.patient_reference || doc.study_reference}</dd></div>
          <div><dt>Age / sex</dt><dd>{study.age ?? "Not supplied"} / {study.sex}</dd></div>
          <div><dt>Study date</dt><dd>{study.study_date || "Not supplied"}</dd></div>
          <div><dt>Referring clinician</dt><dd>{study.referring_clinician || "Not supplied"}</dd></div>
          <div><dt>Examination</dt><dd>Chest radiograph</dd></div>
        </dl>
        <fieldset disabled={busy || studyDirty} className="report-inputs">
          <div className="report-context-heading"><h4>Examination context</h4>
            <button type="button" className="text-link" onClick={() => edit("clinical_context", study.clinical_context.trim() || "Clinical information not supplied.")}>
              Use current study context
            </button>
          </div>
          {field("clinical_context")}
          <div className="report-two-columns">{field("technique")}{field("comparison")}</div>
          <h4>Report narrative</h4>
          {field("findings")}
          <div className="report-impression">{field("impression")}</div>
        </fieldset>
        <p className="report-paper-footnote">Clinical history, acquisition details and prior comparisons must come from the reviewer. Missing information is not inferred from the image.</p>
      </div>
      <aside className="report-review-rail">
        <span className="eyebrow">READY FOR HANDOVER</span><h4>Review before export</h4>
        <p>Confirm the patient reference, examination context and report wording.</p>
        {studyDirty && <p className="form-error" role="alert">Save Patient & study details first. This editor will refresh with the saved context.</p>}
        {overlong && <p className="form-error">Some report text exceeds its limit. Shorten the marked sections before saving.</p>}
        <label className="review-check"><input type="checkbox" checked={reviewed} disabled={busy || studyDirty}
          onChange={e => { setReviewed(e.target.checked); setDirty(true); setNotice(""); }} />
          I have checked the image, patient details, findings and impression. This remains a research draft.
        </label>
        <button className="action full" disabled={busy || studyDirty || !!overlong} onClick={save}>
          {busy ? "Saving…" : reviewed ? "Save reviewed draft" : "Save draft"}
        </button>
        {ready && <a className="action report-download" href={`/api/v1/analyses/${analysisId}/concise.pdf`} download>Download concise PDF ↗</a>}
        <p className="report-save-state" role="status">{notice || status}</p>
        {ready && <p className="review-help">Review recorded by {doc.reviewer_name}.</p>}
        <div className="report-format-note"><b>Two formats, one study</b><p>The concise PDF includes patient details, all five report sections and the review record. The detailed reference PDF keeps model evidence, images and technical checks.</p></div>
      </aside>
    </div> : <p role="status">Loading report…</p>)}
  </section>;
}
