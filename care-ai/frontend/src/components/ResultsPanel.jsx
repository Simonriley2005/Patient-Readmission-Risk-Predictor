import { useEffect, useState } from 'react'

const TIER_COLOR = { LOW: '#00e676', MODERATE: '#ffab40', HIGH: '#ff5252' }

function SemiGauge({ probability, tierColor }) {
  const [filled, setFilled] = useState(0)

  useEffect(() => {
    setFilled(0)
    const t = setTimeout(() => setFilled(probability), 80)
    return () => clearTimeout(t)
  }, [probability])

  const cx = 110, cy = 108, r = 88
  const startX = cx - r   // 22
  const endX = cx + r     // 198
  const totalLen = Math.PI * r  // ≈ 276.5
  const fillLen = totalLen * filled

  // Positions for threshold tick dots (at 30% and 55% along the arc)
  const ptAt = f => {
    const angle = (1 - f) * Math.PI   // radians; 0→right, π→left, sweeps top
    return {
      x: cx + r * Math.cos(angle),
      y: cy - r * Math.sin(angle),
    }
  }
  const p30 = ptAt(0.30)
  const p55 = ptAt(0.55)

  return (
    <div className="gauge-container">
      <svg className="gauge-svg" viewBox="0 0 220 118" xmlns="http://www.w3.org/2000/svg">
        {/* Track arc */}
        <path
          d={`M ${startX},${cy} A ${r},${r} 0 0,1 ${endX},${cy}`}
          fill="none"
          stroke="rgba(255,255,255,0.06)"
          strokeWidth="13"
          strokeLinecap="round"
        />
        {/* Filled arc — animates via CSS transition on stroke-dasharray */}
        <path
          d={`M ${startX},${cy} A ${r},${r} 0 0,1 ${endX},${cy}`}
          fill="none"
          stroke={tierColor}
          strokeWidth="13"
          strokeLinecap="round"
          strokeDasharray={`${fillLen.toFixed(2)} ${totalLen.toFixed(2)}`}
          style={{
            transition: 'stroke-dasharray 1.1s cubic-bezier(0.34, 1.2, 0.64, 1)',
            filter: `drop-shadow(0 0 8px ${tierColor}99)`,
          }}
        />
        {/* Threshold marker — 30% (LOW→MODERATE) */}
        <circle cx={p30.x} cy={p30.y} r="4.5" fill="#ffab40" opacity="0.75" />
        {/* Threshold marker — 55% (MODERATE→HIGH) */}
        <circle cx={p55.x} cy={p55.y} r="4.5" fill="#ff5252" opacity="0.75" />

        {/* Probability label */}
        <text
          x={cx} y={cy - 22}
          textAnchor="middle"
          fontSize="40" fontWeight="800"
          fill={tierColor}
          style={{
            fontFamily: 'Inter, system-ui, sans-serif',
            filter: `drop-shadow(0 0 14px ${tierColor}66)`,
          }}
        >
          {Math.round(probability * 100)}%
        </text>
        <text
          x={cx} y={cy - 4}
          textAnchor="middle"
          fontSize="10"
          fill="rgba(221,238,255,0.4)"
          style={{ fontFamily: 'Inter, system-ui, sans-serif' }}
        >
          30-day readmission probability
        </text>
      </svg>

      <div className="gauge-thresholds">
        <span>0%</span>
        <span style={{ color: '#ffab40' }}>▲ 30% Moderate</span>
        <span style={{ color: '#ff5252' }}>▲ 55% High</span>
        <span>100%</span>
      </div>
    </div>
  )
}

function SHAPBars({ factors, color, maxAbs }) {
  return factors.map((f, i) => {
    const pct = Math.min(100, (Math.abs(f.shap_value) / maxAbs) * 100)
    const label = f.feature
      .replace(/_/g, ' ')
      .replace(/-/g, ' ')
      .replace(/\b\w/g, c => c.toUpperCase())
    return (
      <div className="shap-bar-row" key={i}>
        <span className="shap-bar-label" title={f.feature}>{label}</span>
        <div className="shap-bar-track">
          <div
            className="shap-bar-fill"
            style={{
              width: `${pct}%`,
              background: color,
              boxShadow: `0 0 8px ${color}55`,
            }}
          />
        </div>
        <span className="shap-bar-val">
          {f.shap_value > 0 ? '+' : ''}{f.shap_value.toFixed(3)}
        </span>
      </div>
    )
  })
}

export default function ResultsPanel({ result, loading, error }) {
  if (loading) {
    return (
      <div className="glass-card">
        <div className="glass-card-body spinner-wrap">
          <div className="spinner" />
          <div className="spinner-text">Running AI prediction pipeline…</div>
        </div>
      </div>
    )
  }

  if (error) {
    return (
      <div className="glass-card">
        <div className="glass-card-body">
          <div className="error-box"><strong>Error:</strong> {error}</div>
        </div>
      </div>
    )
  }

  if (!result) {
    return (
      <div className="glass-card">
        <div className="glass-card-body results-empty">
          <div className="results-empty-icon">🏥</div>
          <div className="results-empty-text">
            Complete the patient form and click<br />
            <strong style={{ color: 'var(--primary)' }}>Run Prediction</strong> to view results
          </div>
        </div>
      </div>
    )
  }

  const {
    readmission_probability,
    risk_tier,
    top_risk_factors,
    top_protective_factors,
    recommendation,
    estimated_days_to_readmission,
    clinical_summary,
  } = result

  const tierColor = TIER_COLOR[risk_tier] || '#718096'
  const allVals = [...top_risk_factors, ...top_protective_factors].map(f => Math.abs(f.shap_value))
  const maxAbs = allVals.length ? Math.max(...allVals) : 1

  return (
    <div className="results-stack">
      {/* Risk gauge card */}
      <div className="glass-card result-enter">
        <div className="glass-card-header">
          <span className="glass-card-title">Readmission Risk Score</span>
          <span className={`tier-badge tier-${risk_tier}`}>{risk_tier}</span>
        </div>
        <div className="glass-card-body">
          <SemiGauge probability={readmission_probability} tierColor={tierColor} />
        </div>
      </div>

      {/* Summary stat cards */}
      {estimated_days_to_readmission != null && (
        <div className="stat-row result-enter">
          <div className="stat-card">
            <div className="stat-label">Est. Days to Readmission</div>
            <div className="stat-value" style={{ color: tierColor }}>
              {estimated_days_to_readmission.toFixed(0)}
              <span className="stat-unit">days</span>
            </div>
          </div>
          <div className="stat-card">
            <div className="stat-label">Risk Classification</div>
            <div className="stat-value" style={{ color: tierColor }}>{risk_tier}</div>
          </div>
        </div>
      )}

      {/* SHAP feature attribution */}
      <div className="glass-card result-enter">
        <div className="glass-card-header">
          <span className="glass-card-title">Feature Attribution (SHAP)</span>
        </div>
        <div className="glass-card-body">
          {top_risk_factors.length > 0 && (
            <div className="shap-section">
              <div className="shap-title">
                <span className="shap-dot" style={{ background: '#ff5252' }} />
                Risk-Increasing Factors
              </div>
              <SHAPBars factors={top_risk_factors} color="#ff5252" maxAbs={maxAbs} />
            </div>
          )}
          {top_protective_factors.length > 0 && (
            <div className="shap-section">
              <div className="shap-title">
                <span className="shap-dot" style={{ background: '#00e676' }} />
                Protective Factors
              </div>
              <SHAPBars factors={top_protective_factors} color="#00e676" maxAbs={maxAbs} />
            </div>
          )}
          {!top_risk_factors.length && !top_protective_factors.length && (
            <p style={{ color: 'var(--text-muted)', fontSize: 13 }}>No SHAP factors returned.</p>
          )}
        </div>
      </div>

      {/* Clinical recommendation */}
      <div className="glass-card result-enter">
        <div className="glass-card-header">
          <span className="glass-card-title">Clinical Recommendation</span>
        </div>
        <div className="glass-card-body">
          <div className="rec-box">
            <div className="rec-label">Recommended Action</div>
            {recommendation}
          </div>
        </div>
      </div>

      {/* AI narrative */}
      {clinical_summary && (
        <div className="glass-card result-enter">
          <div className="glass-card-header">
            <span className="glass-card-title">AI Clinical Summary</span>
          </div>
          <div className="glass-card-body">
            <div className="narrative-box">
              <div className="narrative-label">Generated by Groq / Llama-3.3-70B</div>
              {clinical_summary}
            </div>
          </div>
        </div>
      )}
    </div>
  )
}
