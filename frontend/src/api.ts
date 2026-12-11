import type {
  AnalysisResult,
  AnalysisSummary,
  FeedbackOut,
  FeedbackVerdict,
  HealthOut,
} from "./types";

const BASE = "/api/v1";
export const requestHeaders = { "X-Medvision-Request": "1" };

async function handleResponse<T>(response: Response): Promise<T> {
  if (!response.ok) {
    if (response.status === 401 && !response.url.includes("/auth/"))
      window.dispatchEvent(new Event("medvision-expired"));
    let detail = response.statusText;
    try {
      const body = await response.json();
      detail =
        typeof body.detail === "string"
          ? body.detail
          : "Please check the form fields and try again.";
    } catch {
      // response body wasn't JSON; fall back to statusText
    }
    throw new Error(detail);
  }
  return response.json() as Promise<T>;
}

export async function getHealth(): Promise<HealthOut> {
  const response = await fetch(`${BASE}/health`);
  return handleResponse(response);
}

export async function analyzeImage(
  file: File,
  study?: StudyInput,
): Promise<AnalysisResult> {
  const formData = new FormData();
  formData.append("file", file);
  if (study) formData.append("study_json", JSON.stringify(study));
  const response = await fetch(`${BASE}/analyze`, {
    method: "POST",
    body: formData,
    headers: requestHeaders,
  });
  return handleResponse(response);
}

export async function listAnalyses(limit = 20): Promise<AnalysisSummary[]> {
  const response = await fetch(`${BASE}/analyses?limit=${limit}`);
  return handleResponse(response);
}

export async function getAnalysis(id: string): Promise<AnalysisResult> {
  const response = await fetch(`${BASE}/analyses/${id}`);
  return handleResponse(response);
}

export function heatmapUrl(analysisId: string, nodeId: string): string {
  return `${BASE}/analyses/${analysisId}/heatmap/${nodeId}.png`;
}

export function originalImageUrl(analysisId: string): string {
  return `${BASE}/analyses/${analysisId}/original.png`;
}

export async function submitFeedback(
  analysisId: string,
  nodeId: string,
  verdict: FeedbackVerdict,
  comment?: string,
): Promise<FeedbackOut> {
  const response = await fetch(`${BASE}/analyses/${analysisId}/feedback`, {
    method: "POST",
    headers: { ...requestHeaders, "Content-Type": "application/json" },
    body: JSON.stringify({ node_id: nodeId, verdict, comment }),
  });
  return handleResponse(response);
}

export async function getFeedback(analysisId: string): Promise<FeedbackOut[]> {
  const response = await fetch(`${BASE}/analyses/${analysisId}/feedback`);
  return handleResponse(response);
}

export function reportPdfUrl(analysisId: string): string {
  return `${BASE}/analyses/${analysisId}/report.pdf`;
}

export interface Account {
  id: string;
  username: string;
  display_name: string;
  institution: string;
  professional_title: string;
}
export async function accountRequest<T>(
  path: string,
  method = "GET",
  body?: unknown,
): Promise<T> {
  const response = await fetch(`${BASE}${path}`, {
    method,
    headers: { ...requestHeaders, "Content-Type": "application/json" },
    body: body === undefined ? undefined : JSON.stringify(body),
  });
  if (response.status === 204) return undefined as T;
  return handleResponse<T>(response);
}
export interface Review {
  analysis_id: string;
  study_reference: string;
  clinical_context: string;
  technique: string;
  comparison: string;
  findings: string;
  impression: string;
  reviewed_at: number | null;
  reviewer_name: string;
  updated_at: number;
}

export interface StudyInput {
  patient_reference: string;
  patient_name: string;
  age: number | null;
  sex: "Not specified" | "Female" | "Male" | "Other";
  study_date: string | null;
  referring_clinician: string;
  clinical_context: string;
}
export const emptyStudy = (): StudyInput => ({
  patient_reference: "",
  patient_name: "",
  age: null,
  sex: "Not specified",
  study_date: new Date().toLocaleDateString("en-CA"),
  referring_clinician: "",
  clinical_context: "",
});
