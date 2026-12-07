import React from "react";
import { Download, AlertTriangle, FileText } from "lucide-react";
import type { AlloyCasePayload } from "../types";

interface Props {
  alloy: AlloyCasePayload;
}

function downloadBlob(content: string, filename: string, mime: string) {
  const blob = new Blob([content], { type: mime });
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  a.download = filename;
  a.click();
  URL.revokeObjectURL(url);
}

export const ProtocolView: React.FC<Props> = ({ alloy }) => {
  const { data: proto, markdown } = alloy.test_protocol;
  const safeName = alloy.alloy_name.replace(/[^a-zA-Z0-9_-]+/g, "_");

  return (
    <div style={{ display: "flex", flexDirection: "column", gap: "1rem" }}>
      <div className="disclaimer-banner">
        <AlertTriangle size={18} style={{ flexShrink: 0, marginTop: "2px", color: "var(--warn)" }} />
        <div>
          <strong>ASTM E139 / ISO 204 Draft Protocol Notice:</strong> {proto.lab_verification_warning}
        </div>
      </div>

      <div className="panel">
        <div className="panel-header">
          <div>
            <h3 className="panel-title">
              <FileText size={17} color="var(--accent)" />
              Experimental Verification Plan — {proto.alloy.name}
            </h3>
            <p className="panel-subtitle">
              90% conformal spread: ±{proto.design_basis.conformal_90pct_factor}× · Pure repeat scatter SD: {proto.design_basis.repeat_scatter_sd_log10} log10 h · OOD:{" "}
              <strong>{proto.alloy.ood_status.is_ood ? "FLAGGED (3 replicates)" : "In-Distribution (2 replicates)"}</strong>
            </p>
          </div>
          <div style={{ display: "flex", gap: "0.5rem" }}>
            <button
              type="button"
              className="tab-btn active"
              onClick={() => downloadBlob(markdown, `${safeName}_test_protocol.md`, "text/markdown")}
            >
              <Download size={14} /> Download .md
            </button>
            <button
              type="button"
              className="tab-btn"
              onClick={() => downloadBlob(JSON.stringify(proto, null, 2), `${safeName}_test_protocol.json`, "application/json")}
            >
              <Download size={14} /> Download .json
            </button>
          </div>
        </div>

        <table className="data-table">
          <thead>
            <tr>
              <th>Condition ID</th>
              <th>Temp (°C)</th>
              <th>Stress (MPa)</th>
              <th>Predicted Life (h)</th>
              <th>90% Conformal Window (h)</th>
              <th>Replicates</th>
              <th>Rationale</th>
            </tr>
          </thead>
          <tbody>
            {proto.test_matrix.map((row) => (
              <tr key={row.condition_id}>
                <td><strong>{row.condition_id}</strong></td>
                <td>{row.temperature_C}</td>
                <td>{row.stress_MPa}</td>
                <td>{row.predicted_life_h !== null ? `${row.predicted_life_h} h` : "Empirical slope check"}</td>
                <td>
                  {row.conformal_90pct_window_h
                    ? `${row.conformal_90pct_window_h[0]} – ${row.conformal_90pct_window_h[1]} h`
                    : "—"}
                </td>
                <td><strong>{row.recommended_replicates}</strong></td>
                <td>{row.rationale}</td>
              </tr>
            ))}
          </tbody>
        </table>

        <div className="grid-equal">
          <div>
            <h4 style={{ margin: "0.25rem 0 0.45rem", fontSize: "0.86rem" }}>Model Blind Spots Requiring Lab Control</h4>
            <ul style={{ margin: 0, paddingLeft: "1.2rem", fontSize: "0.8rem", display: "flex", flexDirection: "column", gap: "0.3rem" }}>
              {proto.model_blind_spots.map((b, i) => (
                <li key={i}>{b}</li>
              ))}
            </ul>
          </div>
          <div>
            <h4 style={{ margin: "0.25rem 0 0.45rem", fontSize: "0.86rem" }}>Exportable Markdown Preview</h4>
            <pre className="code-pre">{markdown}</pre>
          </div>
        </div>
      </div>
    </div>
  );
};
