"""Live synthetic-data workflow check (creates a QA study and a second QA account).

python -m scripts.smoke_test --base http://127.0.0.1:5173 --username YOUR_USER
Credentials are entered without echo and never written to a file.
"""

import argparse
import getpass
import io
import json
import secrets
from datetime import date
from pathlib import Path

import httpx
from pypdf import PdfReader


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base", required=True)
    parser.add_argument("--username", required=True)
    parser.add_argument("--create-first", action="store_true")
    parser.add_argument("--require-llm", action="store_true")
    parser.add_argument("--require-retrieval", action="store_true")
    parser.add_argument("--image", default="tests/fixtures/sample_cxr.png")
    args = parser.parse_args()
    password = getpass.getpass("Account password: ")
    headers = {"X-Medvision-Request": "1", "Origin": args.base.rstrip("/")}
    with httpx.Client(base_url=args.base, headers=headers, timeout=300) as a:
        if args.create_first:
            response = a.post(
                "/api/v1/auth/signup",
                json={"username": args.username, "password": password, "display_name": "Dhruva D"},
            )
        else:
            response = a.post(
                "/api/v1/auth/login", json={"username": args.username, "password": password}
            )
        response.raise_for_status()
        assert a.get("/api/v1/auth/me").json()["username"] == args.username.lower()
        print("PASS authentication", flush=True)
        reference = "QA-" + secrets.token_hex(4).upper()
        study = {
            "patient_reference": reference,
            "patient_name": "Synthetic QA Patient",
            "age": 32,
            "sex": "Female",
            "study_date": date.today().isoformat(),
            "referring_clinician": "Demo Referrer",
            "clinical_context": "Synthetic software verification only; not a clinical case.",
        }
        with Path(args.image).open("rb") as image:
            response = a.post(
                "/api/v1/analyze",
                files={"file": ("qa.png", image, "image/png")},
                data={"study_json": json.dumps(study)},
            )
        response.raise_for_status()
        result = response.json()
        aid = result["id"]
        base = f"/api/v1/analyses/{aid}"
        assert result["findings"] and result["report"]
        assert result["ranking_method"] == "positive_evidence_share"
        assert sum(d["score"] for d in result["differentials"]) <= 1.000001
        assert result["grounding"]["checked_statements"] > 0
        if args.require_llm:
            assert result["report_source"] == "llm", "Narration fell back to a template"
            assert result["report_provider"].startswith("Local Llama"), "Nonlocal narration"
        if args.require_retrieval:
            assert (result.get("retrieval") or {}).get("similar_cases"), "Missing similar cases"
            assert result["retrieval"]["node_hints"], "Missing aligned node hints"
            assert result["evidence"]["cases"], "Reference cases missing from narration evidence"
        print(
            f"Report source: {result['report_source']}; "
            f"retrieval: {bool(result.get('retrieval'))}; "
            f"grounding: {result['grounding']['score']:.2f}",
            flush=True,
        )
        assert a.get(base + "/original.png").status_code == 200
        heatmap = next((f["node_id"] for f in result["findings"] if f.get("heatmap_path")), None)
        if heatmap:
            assert a.get(base + f"/heatmap/{heatmap}.png").status_code == 200
        assert a.get(base + "/study").json()["patient_reference"] == reference
        assert any(
            x.get("patient_reference") == reference for x in a.get("/api/v1/analyses").json()
        )
        print("PASS image inference, study metadata, original/heatmap and history", flush=True)
        response = a.post(
            base + "/feedback",
            json={
                "node_id": result["findings"][0]["node_id"],
                "verdict": "agree",
                "comment": "Synthetic software test of the feedback control only.",
            },
        )
        response.raise_for_status()
        doc = a.get(base + "/review").json()
        assert doc["clinical_context"] == study["clinical_context"]
        assert doc["technique"] and doc["comparison"]
        review = {
            k: doc[k]
            for k in (
                "study_reference",
                "clinical_context",
                "technique",
                "comparison",
                "findings",
                "impression",
            )
        }
        review.update(
            technique="Single uploaded chest radiograph; acquisition details not supplied.",
            comparison="No prior imaging supplied within this workspace.",
            findings="Synthetic QA workflow record only. No clinical interpretation made.",
            impression=(
                "Software verification only. "
                "A qualified reviewer must assess any clinical findings."
            ),
            reviewed=True,
        )
        a.put(base + "/review", json=review).raise_for_status()
        for suffix in ("/concise.pdf", "/report.pdf"):
            response = a.get(base + suffix)
            response.raise_for_status()
            pdf = PdfReader(io.BytesIO(response.content))
            assert "Synthetic QA Patient" in "\n".join(p.extract_text() for p in pdf.pages)
            if suffix == "/concise.pdf":
                assert len(pdf.pages) == 1
                text = pdf.pages[0].extract_text()
                for field in ("clinical_context", "technique", "comparison"):
                    assert " ".join(review[field].split()) in " ".join(text.split()), field
            destination = Path("data/preview") / (
                ("remote" if "127.0.0.1" not in args.base else "local") + suffix.replace("/", "-")
            )
            destination.parent.mkdir(exist_ok=True, parents=True)
            destination.write_bytes(response.content)
        print("PASS feedback, reviewed concise PDF and detailed PDF", flush=True)
        with httpx.Client(base_url=args.base, headers=headers, timeout=30) as b:
            b.post(
                "/api/v1/auth/signup",
                json={
                    "username": "qa" + secrets.token_hex(6),
                    "display_name": "Synthetic Isolation Check",
                    "password": secrets.token_urlsafe(24),
                },
            ).raise_for_status()
            for suffix in (
                "",
                "/study",
                "/review",
                "/original.png",
                "/report.pdf",
                "/concise.pdf",
                "/feedback",
            ):
                assert b.get(base + suffix).status_code == 404, suffix
            b.post("/api/v1/auth/logout").raise_for_status()
        print("PASS cross-account isolation", flush=True)
        a.put(
            base + "/study", json={**study, "clinical_context": "Updated synthetic context."}
        ).raise_for_status()
        assert a.get(base + "/concise.pdf").status_code == 409
        a.put(base + "/review", json=review).raise_for_status()
        a.post("/api/v1/auth/logout").raise_for_status()
        assert a.get(base).status_code == 401
        print(f"PASS review invalidation and logout. QA study: {aid}", flush=True)


if __name__ == "__main__":
    main()
