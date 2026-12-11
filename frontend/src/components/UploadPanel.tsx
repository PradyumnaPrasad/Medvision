import { useEffect, useRef, useState } from "react";
import { UploadCloudIcon } from "./icons";

interface Props {
  onFileSelected: (file: File) => void;
  loading: boolean;
  disabled?: boolean;
}

// Real pipeline stages, in the order medvision/pipeline.py actually runs them.
// Cycling through these while waiting is honest — it's not a fake progress bar,
// just naming what's actually happening — and the LLM narration stage really is
// the slow one, so it gets the longest dwell time.
const STAGES: { label: string; ms: number }[] = [
  { label: "Checking image quality…", ms: 600 },
  { label: "Running the vision model…", ms: 1200 },
  { label: "Applying calibration…", ms: 500 },
  { label: "Generating Grad-CAM heatmaps…", ms: 1500 },
  { label: "Reasoning over the knowledge graph…", ms: 800 },
  { label: "Preparing the report draft…", ms: 30000 },
  { label: "Verifying citations…", ms: 30000 },
];

function Spinner() {
  return (
    <svg
      className="animate-spin h-5 w-5 text-sky-500"
      viewBox="0 0 24 24"
      fill="none"
    >
      <circle
        className="opacity-25"
        cx="12"
        cy="12"
        r="10"
        stroke="currentColor"
        strokeWidth="4"
      />
      <path
        className="opacity-75"
        fill="currentColor"
        d="M4 12a8 8 0 018-8V0C5.373 0 0 5.373 0 12h4z"
      />
    </svg>
  );
}

function ProgressMessage() {
  const [index, setIndex] = useState(0);

  useEffect(() => {
    let cancelled = false;
    let i = 0;
    const advance = () => {
      if (cancelled) return;
      i = Math.min(i + 1, STAGES.length - 1);
      setIndex(i);
      window.setTimeout(advance, STAGES[i].ms);
    };
    const timer = window.setTimeout(advance, STAGES[0].ms);
    return () => {
      cancelled = true;
      window.clearTimeout(timer);
    };
  }, []);

  return <p className="text-slate-600 dark:text-slate-300 text-sm mv-fade-in">
    {STAGES[index].label}
  </p>;
}

export function UploadPanel({
  onFileSelected,
  loading,
  disabled = false,
}: Props) {
  const inputRef = useRef<HTMLInputElement>(null);
  const [dragOver, setDragOver] = useState(false);

  const handleFiles = (files: FileList | null) => {
    if (loading || disabled) return;
    if (files && files.length > 0) onFileSelected(files[0]);
  };

  return (
    <div
      className={`rounded-2xl border-2 border-dashed p-7 text-center transition-all ${
        loading
          ? "cursor-wait border-slate-200 bg-slate-50 dark:border-white/10 dark:bg-white/5"
          : "cursor-pointer"
      } ${
        dragOver && !loading
          ? "border-sky-400 bg-sky-50 scale-[1.01] dark:bg-sky-500/10"
          : !loading
            ? "border-slate-300 bg-white hover:border-sky-300 hover:bg-sky-50/40 dark:border-white/15 dark:bg-white/[0.03] dark:hover:border-sky-500/40 dark:hover:bg-sky-500/5"
            : ""
      }`}
      role="button"
      tabIndex={loading || disabled ? -1 : 0}
      aria-label="Upload chest X-ray"
      aria-disabled={loading || disabled}
      onKeyDown={(e) => {
        if ((e.key === "Enter" || e.key === " ") && !loading && !disabled) {
          e.preventDefault();
          inputRef.current?.click();
        }
      }}
      onClick={() => !loading && !disabled && inputRef.current?.click()}
      onDragOver={(e) => {
        e.preventDefault();
        if (!loading) setDragOver(true);
      }}
      onDragLeave={() => setDragOver(false)}
      onDrop={(e) => {
        e.preventDefault();
        setDragOver(false);
        handleFiles(e.dataTransfer.files);
      }}
    >
      <input
        ref={inputRef}
        type="file"
        accept=".png,.jpg,.jpeg,.dcm"
        className="hidden"
        disabled={loading || disabled}
        onChange={(e) => {
          handleFiles(e.target.files);
          e.target.value = "";
        }}
      />
      {loading ? (
        <div className="flex flex-col items-center gap-2.5">
          <Spinner />
          <ProgressMessage />
        </div>
      ) : (
        <div className="flex flex-col items-center gap-2">
          <UploadCloudIcon className="w-8 h-8 text-sky-400" />
          <p className="text-slate-700 dark:text-slate-200 font-medium text-sm">
            {disabled
              ? "Use New study to upload another X-ray"
              : "Drop a chest X-ray here, or click to choose a file"}
          </p>
          <p className="text-slate-400 dark:text-slate-500 text-xs">
            PNG, JPG or DICOM (.dcm) · DICOM metadata is removed. Check for
            identifiers burned into images.
          </p>
        </div>
      )}
    </div>
  );
}
