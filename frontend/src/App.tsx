import { useEffect, useRef, useState } from "react";
import {
  analyzeImage,
  accountRequest,
  getAnalysis,
  getFeedback,
  getHealth,
  listAnalyses,
  submitFeedback,
  emptyStudy,
} from "./api";
import { DifferentialsPanel } from "./components/DifferentialsPanel";
import { FindingsTable } from "./components/FindingsTable";
import { HistorySidebar } from "./components/HistorySidebar";
import { AlertIcon, LogoMarkIcon } from "./components/icons";
import { ImageViewer } from "./components/ImageViewer";
import { QualityWarningBanner } from "./components/QualityWarningBanner";
import { ReportPanel } from "./components/ReportPanel";
import { RetrievalPanel } from "./components/RetrievalPanel";
import { SummaryCard } from "./components/SummaryCard";
import { SystemFooter } from "./components/SystemFooter";
import { UploadPanel } from "./components/UploadPanel";
import type {
  AnalysisResult,
  AnalysisSummary,
  FeedbackVerdict,
  HealthOut,
} from "./types";
import { StudyPanel } from "./components/StudyPanel";
import type { StudyInput } from "./api";
import { ReviewEditor } from "./components/ReviewEditor";

export function Workspace() {
  const [study, setStudy] = useState<StudyInput>(emptyStudy);
  const [studyDirty, setStudyDirty] = useState(false);
  const [reviewVersion, setReviewVersion] = useState(0);
  const [reviewDirty, setReviewDirty] = useState(false);
  const [studyNotice, setStudyNotice] = useState("");
  const [health, setHealth] = useState<HealthOut | null>(null);
  const [result, setResult] = useState<AnalysisResult | null>(null);
  const [selectedNodeId, setSelectedNodeId] = useState<string | null>(null);
  const [history, setHistory] = useState<AnalysisSummary[]>([]);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [feedback, setFeedback] = useState<Record<string, FeedbackVerdict>>({});
  const [feedbackError, setFeedbackError] = useState<string | null>(null);
  const currentId = useRef<string | null>(null);

  const refreshHistory = () => {
    listAnalyses()
      .then(setHistory)
      .catch(() => {});
  };

  useEffect(() => {
    getHealth()
      .then(setHealth)
      .catch(() =>
        setError("Could not reach the MEDVISION API. Is the backend running?"),
      );
    refreshHistory();
  }, []);

  const validateStudy = () => {
    if (!study.patient_reference.trim()) {
      setError("Enter a patient / study reference before uploading.");
      return false;
    }
    if (
      study.age !== null &&
      (!Number.isInteger(study.age) || study.age < 0 || study.age > 130)
    ) {
      setError("Age must be a whole number between 0 and 130.");
      return false;
    }
    if (
      study.study_date &&
      study.study_date > new Date().toLocaleDateString("en-CA")
    ) {
      setError("Study date cannot be in the future.");
      return false;
    }
    return true;
  };
  const saveStudy = async () => {
    if (!result || !validateStudy()) return;
    if (reviewDirty && !window.confirm("Save study details and discard unsaved report edits?")) return;
    setLoading(true);
    setError(null);
    setStudyNotice("");
    try {
      const saved = await accountRequest<StudyInput>(
        `/analyses/${result.id}/study`,
        "PUT",
        study,
      );
      setStudy(saved);
      setStudyDirty(false);
      setReviewVersion((v) => v + 1);
      refreshHistory();
      setStudyNotice(
        "Study details saved. Review acknowledgment has been cleared.",
      );
    } catch (e) {
      setError(
        e instanceof Error ? e.message : "Could not save study details.",
      );
    } finally {
      setLoading(false);
    }
  };
  const startNew = () => {
    if ((studyDirty || reviewDirty) && !window.confirm("Discard unsaved study or report changes?")) return;
    currentId.current = null;
    setResult(null);
    setStudy(emptyStudy());
    setStudyDirty(false);
    setReviewDirty(false);
    setStudyNotice("");
    setError(null);
  };
  const handleFile = async (file: File) => {
    if (result || !validateStudy()) return;
    setLoading(true);
    setError(null);
    try {
      const analysis = await analyzeImage(file, study);
      const savedStudy = await accountRequest<StudyInput>(`/analyses/${analysis.id}/study`);
      applyResult(analysis, savedStudy);
      refreshHistory();
    } catch (e) {
      setError(e instanceof Error ? e.message : "Analysis failed");
    } finally {
      setLoading(false);
    }
  };

  const applyResult = (analysis: AnalysisResult, savedStudy: StudyInput) => {
    currentId.current = analysis.id;
    setResult(analysis);
    setFeedback({});
    setStudyDirty(false);
    setStudyNotice("");
    setStudy(savedStudy);
    setFeedbackError(null);
    const topShown = analysis.findings.find((f) => f.status !== "absent");
    setSelectedNodeId(topShown?.node_id ?? null);
    getFeedback(analysis.id)
      .then((items) => {
        if (currentId.current !== analysis.id) return; // user already moved on
        setFeedback(
          Object.fromEntries(items.map((f) => [f.node_id, f.verdict])),
        );
      })
      .catch(() => {});
  };

  const handleFeedback = async (nodeId: string, verdict: FeedbackVerdict) => {
    if (!result) return;
    const analysisId = result.id;
    const previous = feedback[nodeId];
    if (previous === verdict) return;
    setFeedbackError(null);
    setFeedback((prev) => ({ ...prev, [nodeId]: verdict }));
    try {
      await submitFeedback(analysisId, nodeId, verdict);
    } catch (e) {
      if (currentId.current !== analysisId) return;
      setFeedback((prev) => {
        const next = { ...prev };
        if (previous) next[nodeId] = previous;
        else delete next[nodeId];
        return next;
      });
      setFeedbackError(
        e instanceof Error
          ? `Feedback not saved: ${e.message}`
          : "Feedback not saved",
      );
    }
  };

  const handleHistorySelect = async (id: string) => {
    if ((studyDirty || reviewDirty) && !window.confirm("Discard unsaved study or report changes?")) return;
    setLoading(true);
    setError(null);
    try {
      const [analysis, savedStudy] = await Promise.all([
        getAnalysis(id), accountRequest<StudyInput>(`/analyses/${id}/study`),
      ]);
      applyResult(analysis, savedStudy);
    } catch (e) {
      setError(e instanceof Error ? e.message : "Could not load that analysis");
    } finally {
      setLoading(false);
    }
  };

  const selectedFinding =
    result?.findings.find((f) => f.node_id === selectedNodeId) ?? null;

  return (
    <div className="min-h-screen flex flex-col">
      <main className="max-w-7xl mx-auto px-4 py-6 w-full flex-1 space-y-4">
        <div className="workspace-toolbar">
          <div>
            <span className="eyebrow">CHEST X-RAY REVIEW</span>
            <h1>
              {result ? study.patient_reference || "Legacy study" : "New study"}
            </h1>
          </div>
          <button className="action" onClick={startNew} disabled={loading}>
            + New study
          </button>
        </div>
        <StudyPanel
          value={study}
          onChange={(value) => {
            setStudy(value);
            setStudyDirty(true);
            setStudyNotice("");
          }}
          existing={!!result}
          busy={loading}
          onSave={saveStudy}
        />
        {studyNotice && (
          <p className="portal-notice" role="status">
            {studyNotice}
          </p>
        )}
        {!error && result && (
          <>
            <SummaryCard result={result} />
            <ReviewEditor
              key={`${result.id}-${reviewVersion}`}
              analysisId={result.id}
              studyDirty={studyDirty}
              study={study}
              onDirtyChange={setReviewDirty}
            />
            {feedbackError && (
              <div
                role="alert"
                className="mv-card bg-rose-50/60 dark:bg-rose-500/10 border-rose-200 dark:border-rose-500/20 text-rose-700 dark:text-rose-300 px-4 py-2.5 text-sm flex items-center gap-2"
              >
                <AlertIcon className="w-4 h-4 shrink-0" />
                <span>{feedbackError}</span>
              </div>
            )}
          </>
        )}

        <div className="grid grid-cols-1 lg:grid-cols-[260px_1fr_1fr] gap-4 items-start">
          <aside className="space-y-4">
            <UploadPanel
              onFileSelected={handleFile}
              loading={loading}
              disabled={!!result}
            />
            <HistorySidebar
              analyses={history}
              activeId={result?.id ?? null}
              onSelect={handleHistorySelect}
            />
          </aside>

          {error && (
            <div className="lg:col-span-2 mv-card mv-fade-in bg-rose-50/60 dark:bg-rose-500/10 border-rose-200 dark:border-rose-500/20 text-rose-700 dark:text-rose-300 px-4 py-3.5 text-sm flex items-start gap-2.5">
              <AlertIcon className="w-4 h-4 mt-0.5 shrink-0" />
              <span>{error}</span>
            </div>
          )}

          {!error && !result && !loading && (
            <div className="lg:col-span-2 flex flex-col items-center justify-center gap-3 text-center text-slate-400 text-sm border-2 border-dashed border-slate-200 dark:border-white/10 rounded-2xl min-h-[280px] px-8">
              <LogoMarkIcon className="w-10 h-10 opacity-40" />
              <p className="max-w-xs">
                Upload a chest X-ray to see explainable findings, a differential
                diagnosis, and a cited draft report.
              </p>
            </div>
          )}

          {!error && result && (
            <>
              <div className="space-y-4 mv-fade-in">
                {result.quality_warnings.length > 0 && (
                  <QualityWarningBanner warnings={result.quality_warnings} />
                )}
                <ImageViewer
                  analysisId={result.id}
                  selectedNodeId={selectedNodeId}
                  selectedLabel={selectedFinding?.name ?? null}
                />
                <FindingsTable
                  findings={result.findings}
                  feedback={feedback}
                  onFeedback={handleFeedback}
                  selectedNodeId={selectedNodeId}
                  onSelect={setSelectedNodeId}
                />
              </div>
              <div className="space-y-4 mv-fade-in">
                <DifferentialsPanel
                  rankingMethod={result.ranking_method}
                  differentials={result.differentials}
                  feedback={feedback}
                  onFeedback={handleFeedback}
                />
                <RetrievalPanel retrieval={result.retrieval} />
                <ReportPanel
                  report={result.report}
                  report_source={result.report_source}
                  grounding={result.grounding}
                  evidence={result.evidence}
                  timings_ms={result.timings_ms}
                />
              </div>
            </>
          )}
        </div>
      </main>

      <SystemFooter health={health} />
    </div>
  );
}
