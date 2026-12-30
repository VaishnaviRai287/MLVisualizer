import { useState, useEffect } from "react";
import { Link, useNavigate } from "react-router-dom";
import axios from "axios";

const API_URL = import.meta.env.VITE_API_URL || "http://localhost:8000";


const MODEL_COLORS = {
  mlp: { color: "#a5b4fc", label: "Neural Net", badge: "violet" },
  svm: { color: "#818cf8", label: "SVM", badge: "blue" },
  knn: { color: "#fcd34d", label: "KNN", badge: "orange" },
  logreg: { color: "#6ee7b7", label: "LogReg", badge: "green" },
  rf: { color: "#7dd3fc", label: "Rand. Forest", badge: "cyan" },
};

function AccuracyBar({ value }) {
  const pct = (value * 100).toFixed(1);
  const color = value > 0.9 ? "#10b981" : value > 0.7 ? "#6366f1" : value > 0.55 ? "#f59e0b" : "#ef4444";
  return (
    <div>
      <div style={{ display: "flex", justifyContent: "space-between", fontSize: "0.75rem", marginBottom: "5px" }}>
        <span style={{ color: "var(--text-muted)" }}>Accuracy</span>
        <span style={{ fontFamily: "var(--font-mono)", color, fontWeight: 600 }}>{pct}%</span>
      </div>
      <div className="accuracy-bar-outer">
        <div className="accuracy-bar-inner" style={{ width: `${pct}%`, background: color }} />
      </div>
    </div>
  );
}

export default function Dashboard() {
  const [experiments, setExperiments] = useState([]);
  const [sortBy, setSortBy] = useState("date");
  const navigate = useNavigate();

  useEffect(() => {
    const token = localStorage.getItem("access_token");
    if (!token) { navigate("/"); return; }
    axios.get(`${API_URL}/api/experiments/`, {
      headers: { Authorization: `Bearer ${token}` }
    })
    .then(res => setExperiments(res.data))
    .catch(err => {
      if (err.response?.status === 401) { localStorage.clear(); navigate("/"); }
    });
  }, [navigate]);

  const sorted = [...experiments].sort((a, b) =>
    sortBy === "accuracy"
      ? b.accuracy - a.accuracy
      : new Date(b.run_date) - new Date(a.run_date)
  );

  const bestAccuracy = experiments.length > 0 ? Math.max(...experiments.map(e => e.accuracy)) : null;
  const avgAccuracy = experiments.length > 0 ? experiments.reduce((s, e) => s + e.accuracy, 0) / experiments.length : null;
  const modelCounts = experiments.reduce((acc, e) => { acc[e.model_type] = (acc[e.model_type] || 0) + 1; return acc; }, {});

  return (
    <div className="app-container">
      {/* Hero */}
      <div className="page-hero">
        <h1 className="page-hero-title">Experiment History</h1>
        <p className="page-hero-sub">All your saved runs. Compare models, track progress, and see which algorithms work best on which datasets.</p>
      </div>

      {/* Stats row */}
      {experiments.length > 0 && (
        <div style={{ display: "grid", gridTemplateColumns: "repeat(auto-fit, minmax(160px, 1fr))", gap: "12px", marginBottom: "28px" }}>
          {[
            { label: "Total Runs", value: experiments.length },
            { label: "Best Accuracy", value: bestAccuracy ? `${(bestAccuracy * 100).toFixed(1)}%` : "--" },
            { label: "Avg Accuracy", value: avgAccuracy ? `${(avgAccuracy * 100).toFixed(1)}%` : "--" },
            { label: "Models Tried", value: Object.keys(modelCounts).length },
          ].map((s, i) => (
            <div key={i} className="glass-panel" style={{ padding: "16px 18px" }}>
              <div style={{ fontFamily: "var(--font-mono)", fontSize: "1.25rem", fontWeight: 650, color: "#ededef", marginBottom: "4px" }}>{s.value}</div>
              <div style={{ fontSize: "0.72rem", color: "var(--text-muted)", fontFamily: "var(--font-display)", textTransform: "uppercase", letterSpacing: "0.06em" }}>{s.label}</div>
            </div>
          ))}
        </div>
      )}

      {/* Model usage breakdown */}
      {Object.keys(modelCounts).length > 0 && (
        <div className="glass-panel" style={{ padding: "18px 20px", marginBottom: "24px" }}>
          <div style={{ fontSize: "0.72rem", color: "var(--text-muted)", fontFamily: "var(--font-display)", textTransform: "uppercase", letterSpacing: "0.06em", marginBottom: "12px" }}>
            Model Usage
          </div>
          <div style={{ display: "flex", gap: "8px", flexWrap: "wrap" }}>
            {Object.entries(modelCounts).map(([m, count]) => {
              const meta = MODEL_COLORS[m] || { color: "#8b8b9e", label: m.toUpperCase(), badge: "blue" };
              return (
                <div key={m} style={{ display: "flex", alignItems: "center", gap: "8px", background: "rgba(255,255,255,0.025)", padding: "6px 12px", borderRadius: "8px", border: "1px solid var(--border-glass)" }}>
                  <span className={`alpha-badge ${meta.badge}`}>{meta.label}</span>
                  <span style={{ fontFamily: "var(--font-mono)", fontSize: "0.85rem", color: "#ededef", fontWeight: 600 }}>{count}</span>
                  <span style={{ fontSize: "0.72rem", color: "var(--text-muted)" }}>run{count > 1 ? "s" : ""}</span>
                </div>
              );
            })}
          </div>
        </div>
      )}

      {/* Sort controls */}
      {experiments.length > 0 && (
        <div style={{ display: "flex", justifyContent: "flex-end", marginBottom: "16px", gap: "6px" }}>
          <span style={{ fontSize: "0.78rem", color: "var(--text-muted)", alignSelf: "center", marginRight: "4px" }}>Sort by:</span>
          {["date", "accuracy"].map(s => (
            <button
              key={s}
              onClick={() => setSortBy(s)}
              style={{
                background: sortBy === s ? "#f4f4f6" : "rgba(255,255,255,0.03)",
                border: `1px solid ${sortBy === s ? "rgba(255,255,255,0.2)" : "rgba(255,255,255,0.08)"}`,
                color: sortBy === s ? "#0c0d10" : "var(--text-muted)",
                padding: "4px 12px",
                borderRadius: "6px",
                fontSize: "0.78rem",
                cursor: "pointer",
                fontFamily: "var(--font-display)",
                fontWeight: sortBy === s ? 550 : 450,
                transition: "all 0.15s",
                textTransform: "capitalize",
              }}
            >
              {s === "date" ? "Recent First" : "Best Accuracy"}
            </button>
          ))}
        </div>
      )}

      {/* Experiment cards */}
      {experiments.length === 0 ? (
        <div className="glass-panel" style={{ padding: "50px 32px", textAlign: "center" }}>
          <h3 style={{ fontFamily: "var(--font-display)", color: "#ededef", margin: "0 0 8px", fontSize: "1.1rem" }}>No experiments yet</h3>
          <p style={{ color: "var(--text-muted)", fontSize: "0.85rem", margin: "0 0 20px", lineHeight: 1.6 }}>
            Head to the Lab, train a model, and click <strong style={{ color: "#ededef" }}>Save</strong> to record it here.
          </p>
          <Link to="/lab">
            <button className="btn-train">Open Lab</button>
          </Link>
        </div>
      ) : (
        <div className="panels-grid">
          {sorted.map(exp => {
            const meta = MODEL_COLORS[exp.model_type] || { color: "#8b8b9e", label: exp.model_type.toUpperCase(), badge: "blue" };
            const isBest = exp.accuracy === bestAccuracy;
            return (
              <div key={exp.id} className="glass-panel exp-card" style={{ borderColor: isBest ? "rgba(16,185,129,0.25)" : undefined }}>
                <div style={{ display: "flex", justifyContent: "space-between", alignItems: "flex-start" }}>
                  <div style={{ display: "flex", alignItems: "center", gap: "10px" }}>
                    <div style={{
                      width: "32px", height: "32px", borderRadius: "8px",
                      background: "rgba(255,255,255,0.03)",
                      border: "1px solid var(--border-glass)",
                      display: "flex", alignItems: "center", justifyContent: "center",
                      fontFamily: "var(--font-mono)", fontSize: "10px", fontWeight: 600,
                      color: meta.color,
                    }}>
                      {exp.model_type.toUpperCase().slice(0, 3)}
                    </div>
                    <div>
                      <h3 style={{ margin: 0, fontFamily: "var(--font-display)", fontSize: "0.92rem", fontWeight: 600, color: "#ededef" }}>
                        {exp.dataset_name}
                      </h3>
                      <div style={{ fontSize: "0.72rem", color: "var(--text-muted)", marginTop: "2px" }}>
                        {new Date(exp.run_date).toLocaleDateString("en-US", { month: "short", day: "numeric", year: "numeric" })}
                      </div>
                    </div>
                  </div>
                  <div style={{ display: "flex", flexDirection: "column", alignItems: "flex-end", gap: "4px" }}>
                    <span className={`alpha-badge ${meta.badge}`}>{meta.label}</span>
                    {isBest && <span className="alpha-badge green">Best</span>}
                  </div>
                </div>

                <AccuracyBar value={exp.accuracy} />

                <div style={{ fontSize: "0.75rem", color: "var(--text-muted)", lineHeight: 1.55, background: "rgba(255,255,255,0.025)", borderRadius: "6px", padding: "8px 10px", border: "1px solid var(--border-subtle)" }}>
                  {exp.model_type === "mlp" && `Neural net learned a non-linear boundary over 50 epochs on ${exp.dataset_name}.`}
                  {exp.model_type === "svm" && `SVM found the maximum-margin hyperplane on ${exp.dataset_name}.`}
                  {exp.model_type === "knn" && `KNN classified by majority vote of nearest neighbors on ${exp.dataset_name}.`}
                  {exp.model_type === "logreg" && `Logistic Regression fit a linear decision boundary on ${exp.dataset_name}.`}
                  {exp.model_type === "rf" && `Random Forest ensemble of trees voted on ${exp.dataset_name}.`}
                </div>
              </div>
            );
          })}
        </div>
      )}

      {experiments.length > 0 && (
        <div style={{ marginTop: "28px", padding: "14px 18px", background: "rgba(255,255,255,0.02)", border: "1px solid var(--border-glass)", borderRadius: "8px", fontSize: "0.8rem", color: "var(--text-muted)", lineHeight: 1.55 }}>
          <strong style={{ color: "#ededef" }}>Tip:</strong> Try the same dataset with LogReg vs MLP to see how boundary complexity affects accuracy. On linearly-separable data (Blobs), LogReg often matches or beats more complex models.
        </div>
      )}
    </div>
  );
}
