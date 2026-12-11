import type { StudyInput } from "../api";

export function StudyPanel({
  value,
  onChange,
  existing,
  busy,
  onSave,
}: {
  value: StudyInput;
  onChange: (study: StudyInput) => void;
  existing: boolean;
  busy: boolean;
  onSave: () => void;
}) {
  return (
    <section className="study-panel mv-card">
      <div className="study-heading">
        <div>
          <span className="eyebrow">
            {existing ? "STUDY CONTEXT" : "01 / START A STUDY"}
          </span>
          <h2>
            {existing ? "Patient & study details" : "Who is this study for?"}
          </h2>
          <p>
            Enter a reference before uploading. Names are optional; use
            synthetic or de-identified details for testing.
          </p>
        </div>
        {existing && (
          <button className="action" disabled={busy} onClick={onSave}>
            Save study details
          </button>
        )}
      </div>
      <fieldset disabled={busy} className="study-fields">
        <label>
          Patient / study reference <span aria-hidden>*</span>
          <input
            required
            aria-required="true"
            value={value.patient_reference}
            maxLength={80}
            placeholder="e.g. DEMO-001"
            onChange={(e) =>
              onChange({ ...value, patient_reference: e.target.value })
            }
          />
        </label>
        <label>
          Patient name <span className="optional">optional</span>
          <input
            value={value.patient_name}
            maxLength={100}
            autoComplete="off"
            placeholder="Name or de-identified label"
            onChange={(e) =>
              onChange({ ...value, patient_name: e.target.value })
            }
          />
        </label>
        <label>
          Age in years <span className="optional">optional</span>
          <input
            type="number"
            min={0}
            max={130}
            step={1}
            value={value.age ?? ""}
            placeholder="Not supplied"
            onChange={(e) =>
              onChange({
                ...value,
                age: e.target.value === "" ? null : Number(e.target.value),
              })
            }
          />
        </label>
        <label>
          Sex
          <select
            value={value.sex}
            onChange={(e) =>
              onChange({ ...value, sex: e.target.value as StudyInput["sex"] })
            }
          >
            {["Not specified", "Female", "Male", "Other"].map((v) => (
              <option key={v}>{v}</option>
            ))}
          </select>
        </label>
        <label>
          Study date
          <input
            type="date"
            max={new Date().toLocaleDateString("en-CA")}
            value={value.study_date ?? ""}
            onChange={(e) =>
              onChange({ ...value, study_date: e.target.value || null })
            }
          />
        </label>
        <label>
          Referring clinician <span className="optional">optional</span>
          <input
            value={value.referring_clinician}
            maxLength={100}
            placeholder="Not supplied"
            onChange={(e) =>
              onChange({ ...value, referring_clinician: e.target.value })
            }
          />
        </label>
        <label className="study-context">
          Clinical context / reason for examination{" "}
          <span className="optional">optional</span>
          <textarea
            value={value.clinical_context}
            maxLength={300}
            rows={2}
            placeholder="Only information provided for this study. Do not infer a history from the X-ray."
            onChange={(e) =>
              onChange({ ...value, clinical_context: e.target.value })
            }
          />
        </label>
      </fieldset>
      <p className="study-note">
        {existing
          ? "Saving changes clears the report review status. Review it again before exporting a concise PDF."
          : "02 / Upload a frontal chest X-ray below. Details stay in your private workspace and are not sent to the AI model."}
      </p>
    </section>
  );
}
