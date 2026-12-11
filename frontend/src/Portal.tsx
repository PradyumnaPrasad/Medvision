import { useEffect, useState } from "react";
import type { FormEvent } from "react";
import { Workspace } from "./App";
import { accountRequest } from "./api";
import type { Account } from "./api";
import { LogoMarkIcon } from "./components/icons";
import { ThemeToggle } from "./components/ThemeToggle";
import { useTheme } from "./useTheme";
import "./portal.css";

function go(path: string) {
  window.history.pushState({}, "", path);
  window.dispatchEvent(new PopStateEvent("popstate"));
  window.scrollTo(0, 0);
}
const message = (e: unknown) =>
  e instanceof Error ? e.message : "Something went wrong. Please try again.";

export default function Portal() {
  const [theme, toggleTheme] = useTheme();
  const [path, setPath] = useState(window.location.pathname);
  const [user, setUser] = useState<Account | null>(null);
  const [ready, setReady] = useState(false);
  const [connectionError, setConnectionError] = useState("");
  useEffect(() => {
    const route = () => setPath(window.location.pathname);
    window.addEventListener("popstate", route);
    accountRequest<Account>("/auth/me")
      .then(setUser)
      .catch((e: unknown) => {
        if (!(e instanceof Error) || !e.message.includes("sign in"))
          setConnectionError(message(e));
      })
      .finally(() => setReady(true));
    const expired = () => {
      setUser(null);
      go("/login");
    };
    window.addEventListener("medvision-expired", expired);
    return () => {
      window.removeEventListener("popstate", route);
      window.removeEventListener("medvision-expired", expired);
    };
  }, []);
  const signout = async () => {
    try {
      await accountRequest("/auth/logout", "POST");
      setUser(null);
      go("/");
    } catch (e) {
      setConnectionError(message(e));
    }
  };
  const authenticated = (account: Account) => {
    setUser(account);
    go("/workspace");
  };
  return (
    <div className="portal">
      <div className="prototype-strip">
        RESEARCH PROTOTYPE{" "}
        <span>AI-assisted chest X-ray review. Not for clinical use.</span>
      </div>
      <header className="portal-nav">
        <button
          className="brand"
          onClick={() => go("/")}
          aria-label="Medvision home"
        >
          <span className="brand-mark">
            <LogoMarkIcon />
          </span>
          MEDVISION<span className="brand-dot">.</span>
        </button>
        <nav aria-label="Main navigation">
          {user ? (
            <>
              <button
                onClick={() => go("/workspace")}
                className={path === "/workspace" ? "nav-active" : ""}
              >
                Workspace
              </button>
              <button onClick={() => go("/profile")}>Profile</button>
              <ThemeToggle theme={theme} onToggle={toggleTheme} />
              <button onClick={signout}>Sign out</button>
            </>
          ) : (
            <>
              <ThemeToggle theme={theme} onToggle={toggleTheme} />
              <button onClick={() => go("/login")}>Sign in</button>
              <button className="action" onClick={() => go("/signup")}>
                Create account <span aria-hidden>↗</span>
              </button>
            </>
          )}
        </nav>
      </header>
      {connectionError && (
        <div className="portal-notice" role="alert">
          Connection issue: {connectionError}{" "}
          <button onClick={() => window.location.reload()}>Retry</button>
        </div>
      )}
      {!ready ? (
        <main className="auth-wrap">
          <p role="status">Opening your workspace…</p>
        </main>
      ) : path === "/" ? (
        <Landing onStart={() => go(user ? "/workspace" : "/signup")} />
      ) : path === "/profile" && user ? (
        <Profile
          user={user}
          onSave={setUser}
          onPasswordChanged={() => {
            setUser(null);
            go("/login");
          }}
        />
      ) : path === "/workspace" && user ? (
        <>
          <div className="workspace-welcome">
            <span className="eyebrow">YOUR PRIVATE WORKSPACE</span>
            <h2>Welcome back, {user.display_name.split(" ")[0]}.</h2>
            <p>
              Review the image. Check the evidence. Make the report your own.
            </p>
          </div>
          <div className="workspace-shell">
            <Workspace />
          </div>
        </>
      ) : (
        <AuthForm
          key={path}
          signup={path === "/signup"}
          onAuthenticated={authenticated}
        />
      )}
      <footer className="portal-footer">
        <span>
          MEDVISION <span className="muted">/ A clearer review workflow.</span>
        </span>
        <span>Research & education · Human review required</span>
      </footer>
    </div>
  );
}

function Landing({ onStart }: { onStart: () => void }) {
  return (
    <main>
      <section className="hero">
        <div className="hero-copy">
          <span className="eyebrow">
            <i /> BUILT AROUND THE RADIOLOGIST
          </span>
          <h1>
            More clarity.
            <br />
            Less <em>busywork.</em>
          </h1>
          <p className="hero-description">
            A focused workspace for chest X-ray review. Bring image findings,
            visual evidence and report drafting together—while keeping your
            judgment at the center.
          </p>
          <div className="hero-actions">
            <button className="action large" onClick={onStart}>
              Open your workspace <span aria-hidden>↗</span>
            </button>
            <a href="#workflow" className="text-link">
              Explore the workflow ↓
            </a>
          </div>
          <div className="hero-proof">
            <span>01 &nbsp; Upload</span>
            <span>02 &nbsp; Review</span>
            <span>03 &nbsp; Refine & export</span>
          </div>
        </div>
        <div
          className="hero-visual"
          aria-label="Illustration of the review workspace; not an actual medical image"
        >
          <div className="preview-top">
            <span>
              <i /> REVIEW WORKSPACE
            </span>
            <span>Illustrative preview</span>
          </div>
          <div className="scan-preview">
            <svg
              viewBox="0 0 360 310"
              role="img"
              aria-label="Stylized lung illustration"
            >
              <defs>
                <radialGradient id="scan">
                  <stop stopColor="#284b5c" />
                  <stop offset="1" stopColor="#102734" />
                </radialGradient>
              </defs>
              <rect width="360" height="310" fill="url(#scan)" />
              <path
                d="M174 46 C161 46 147 69 127 81 C88 102 72 151 74 205 C75 243 114 255 151 238 C168 226 163 186 168 143 Z M186 46 C199 46 213 69 233 81 C272 102 288 151 286 205 C285 243 246 255 209 238 C192 226 197 186 192 143 Z"
                fill="#3e6f7b"
                opacity=".65"
              />
              <path
                d="M180 34V137 M180 98L142 131 M180 98L218 131"
                stroke="#9ab6bd"
                strokeWidth="7"
                fill="none"
                opacity=".7"
              />
              {[95, 121, 147, 173, 199, 225].map((y) => (
                <path
                  key={y}
                  d={`M62 ${y} Q120 ${y + 27} 162 ${y + 3} M198 ${y + 3} Q240 ${y + 27} 298 ${y}`}
                  fill="none"
                  stroke="#b2c9cd"
                  opacity=".21"
                  strokeWidth="3"
                />
              ))}
              <circle cx="246" cy="192" r="35" fill="#e5aa6a" opacity=".17" />
              <circle
                cx="246"
                cy="192"
                r="24"
                fill="none"
                stroke="#edbc89"
                strokeDasharray="4 5"
              />
              <text x="25" y="30" fill="#bed2d7" fontSize="12">
                R
              </text>
              <text x="323" y="30" fill="#bed2d7" fontSize="12">
                L
              </text>
            </svg>
            <div className="scan-label">IMAGE + VISUAL EVIDENCE</div>
          </div>
          <div className="preview-report">
            <div>
              <span className="eyebrow">YOUR REVIEW, CONNECTED</span>
              <h3>From findings to a clear draft.</h3>
            </div>
            <div className="preview-line long" />
            <div className="preview-line" />
            <div className="preview-line short" />
            <div className="preview-bottom">
              <span>Evidence-led reporting</span>
              <span>Human review →</span>
            </div>
          </div>
          <div className="floating-note">
            <span>✦</span>
            <div>
              <b>Context within reach</b>
              <small>Findings, reasoning & visual overlays</small>
            </div>
          </div>
        </div>
      </section>
      <section className="capability-band">
        <span>CHEST X-RAY FOCUSED</span>
        <span>EXPLAINABLE FINDINGS</span>
        <span>PRIVATE STUDY HISTORY</span>
        <span>TWO REPORT FORMATS</span>
      </section>
      <section className="workflow" id="workflow">
        <div className="section-intro">
          <span className="eyebrow">A WORKFLOW THAT MAKES SENSE</span>
          <h2>One study. A clearer path forward.</h2>
          <p>
            Designed to keep supporting information close to the image, from
            first look to report review.
          </p>
        </div>
        <div className="workflow-grid">
          {[
            [
              "01",
              "Bring in the image",
              "Upload a frontal chest X-ray in PNG, JPEG or supported DICOM format. Quality checks flag inputs that may not be suitable.",
            ],
            [
              "02",
              "Examine the evidence",
              "Explore model findings, Grad-CAM overlays and knowledge-graph reasoning. Inspect supporting context before deciding what belongs in the report.",
            ],
            [
              "03",
              "Put your review into words",
              "Edit findings and impression, add study context and record your review. Export a concise summary or the detailed evidence reference.",
            ],
          ].map(([n, title, copy]) => (
            <article key={n}>
              <span className="step-number">{n}</span>
              <h3>{title}</h3>
              <p>{copy}</p>
            </article>
          ))}
        </div>
      </section>
      <section className="closing-cta">
        <div>
          <span className="eyebrow">ASSISTANCE WITH ACCOUNTABILITY</span>
          <h2>
            Your expertise.
            <br />A more organized workspace.
          </h2>
          <p>
            AI suggests. You inspect, edit and review. Every concise report
            keeps its research status visible.
          </p>
        </div>
        <button className="action large" onClick={onStart}>
          Get started <span aria-hidden>↗</span>
        </button>
      </section>
    </main>
  );
}

function AuthForm({
  signup,
  onAuthenticated,
}: {
  signup: boolean;
  onAuthenticated: (u: Account) => void;
}) {
  const [error, setError] = useState("");
  const [busy, setBusy] = useState(false);
  const [showPassword, setShowPassword] = useState(false);
  async function submit(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    const data = new FormData(event.currentTarget);
    setBusy(true);
    setError("");
    try {
      onAuthenticated(
        await accountRequest<Account>(
          `/auth/${signup ? "signup" : "login"}`,
          "POST",
          {
            username: data.get("username"),
            password: data.get("password"),
            ...(signup ? { display_name: data.get("display_name") } : {}),
          },
        ),
      );
    } catch (e) {
      setError(message(e));
    } finally {
      setBusy(false);
    }
  }
  return (
    <main className="auth-wrap">
      <div className="auth-aside">
        <span className="eyebrow">YOUR REVIEW STARTS HERE</span>
        <h1>
          A little less friction.
          <br />
          <em>A little more focus.</em>
        </h1>
        <p>
          One place to inspect chest X-ray findings, organize your studies and
          prepare reviewed report drafts.
        </p>
        <div className="auth-aside-note">
          Private by account.
          <br />
          Designed for thoughtful human review.
        </div>
      </div>
      <section className="auth-card" key={String(signup)}>
        <span className="eyebrow">MEDVISION ACCOUNT</span>
        <h2>{signup ? "Create your workspace" : "Good to see you again"}</h2>
        <p>
          {signup
            ? "Start with a name, username and password."
            : "Sign in to return to your studies and reports."}
        </p>
        <form onSubmit={submit}>
          {signup && (
            <label>
              Full name
              <input
                name="display_name"
                autoComplete="name"
                required
                maxLength={100}
                placeholder="Your full name"
              />
            </label>
          )}
          <label>
            Username
            <input
              name="username"
              autoComplete="username"
              required
              minLength={3}
              maxLength={40}
              pattern="[a-zA-Z0-9][a-zA-Z0-9_.\-]{2,39}"
              placeholder="e.g. dhruvaD575"
            />
          </label>
          {signup && (
            <small>
              3–40 letters, numbers, dots, underscores or hyphens. Usernames are
              case-insensitive.
            </small>
          )}
          <label>
            Password
            <div className="password-field">
              <input
                aria-label="Password"
                name="password"
                type={showPassword ? "text" : "password"}
                autoComplete={signup ? "new-password" : "current-password"}
                required
                minLength={8}
                maxLength={128}
                placeholder="At least 8 characters"
              />
              <button
                type="button"
                aria-label={showPassword ? "Hide password" : "Show password"}
                onClick={() => setShowPassword(!showPassword)}
              >
                {showPassword ? "Hide" : "Show"}
              </button>
            </div>
          </label>
          {error && (
            <p className="form-error" role="alert">
              {error}
            </p>
          )}
          <button className="action full" disabled={busy}>
            {busy ? "Please wait…" : signup ? "Create account" : "Sign in"}{" "}
            <span aria-hidden>↗</span>
          </button>
        </form>
        <p className="auth-switch">
          {signup ? "Already have an account?" : "New to Medvision?"}{" "}
          <button onClick={() => go(signup ? "/login" : "/signup")}>
            {signup ? "Sign in" : "Create an account"}
          </button>
        </p>
        <small>
          Accounts are self-registered. Professional credentials are not
          verified. For password recovery, contact the server administrator.
        </small>
      </section>
    </main>
  );
}

function Profile({
  user,
  onSave,
  onPasswordChanged,
}: {
  user: Account;
  onSave: (u: Account) => void;
  onPasswordChanged: () => void;
}) {
  const [notice, setNotice] = useState("");
  const [error, setError] = useState("");
  const [busy, setBusy] = useState(false);
  async function save(e: FormEvent<HTMLFormElement>) {
    e.preventDefault();
    const data = Object.fromEntries(new FormData(e.currentTarget));
    setBusy(true);
    setError("");
    setNotice("");
    try {
      onSave(await accountRequest<Account>("/auth/profile", "PATCH", data));
      setNotice("Profile saved.");
    } catch (e) {
      setError(message(e));
    } finally {
      setBusy(false);
    }
  }
  async function password(e: FormEvent<HTMLFormElement>) {
    e.preventDefault();
    const data = Object.fromEntries(new FormData(e.currentTarget));
    setBusy(true);
    setError("");
    try {
      await accountRequest("/auth/password", "POST", data);
      onPasswordChanged();
    } catch (e) {
      setError(message(e));
    } finally {
      setBusy(false);
    }
  }
  return (
    <main className="profile-wrap">
      <span className="eyebrow">ACCOUNT SETTINGS</span>
      <h1>Your profile</h1>
      <p>These details identify you as the reviewer on future report drafts.</p>
      <div className="profile-grid">
        <section className="auth-card">
          <h2>Professional details</h2>
          <p>
            Username: <b>{user.username}</b> · Self-declared profile
          </p>
          <form onSubmit={save}>
            <label>
              Full name
              <input
                name="display_name"
                defaultValue={user.display_name}
                required
                maxLength={100}
              />
            </label>
            <label>
              Institution
              <input
                name="institution"
                defaultValue={user.institution}
                maxLength={150}
              />
            </label>
            <label>
              Professional title
              <input
                name="professional_title"
                defaultValue={user.professional_title}
                maxLength={100}
                placeholder="e.g. Radiologist / Research student"
              />
            </label>
            <button className="action" disabled={busy}>
              Save profile
            </button>
          </form>
        </section>
        <section className="auth-card">
          <h2>Change password</h2>
          <p>Changing your password signs out all active sessions.</p>
          <form onSubmit={password}>
            <label>
              Current password
              <input
                type="password"
                name="current_password"
                required
                maxLength={128}
                autoComplete="current-password"
              />
            </label>
            <label>
              New password
              <input
                type="password"
                name="new_password"
                required
                minLength={8}
                maxLength={128}
                autoComplete="new-password"
              />
            </label>
            <button className="action" disabled={busy}>
              Update password & sign out
            </button>
          </form>
        </section>
      </div>
      {notice && (
        <p role="status" className="portal-notice">
          {notice}
        </p>
      )}
      {error && (
        <p role="alert" className="form-error">
          {error}
        </p>
      )}
    </main>
  );
}
