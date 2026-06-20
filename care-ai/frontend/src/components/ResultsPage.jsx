import { useEffect, useState } from 'react'
import {
  AreaChart, Area, XAxis, YAxis, CartesianGrid,
  Tooltip, ReferenceLine, ResponsiveContainer, Label,
} from 'recharts'

const TIER_COLOR  = { LOW: '#00e676', MODERATE: '#ffab40', HIGH: '#ff5252' }
const TIER_DIM    = { LOW: 'rgba(0,230,118,0.12)', MODERATE: 'rgba(255,171,64,0.12)', HIGH: 'rgba(255,82,82,0.12)' }

/* ── Animated semicircle gauge (same as ResultsPanel) ── */
function SemiGauge({ probability, tierColor }) {
  const [filled, setFilled] = useState(0)
  useEffect(() => {
    setFilled(0)
    const t = setTimeout(() => setFilled(probability), 80)
    return () => clearTimeout(t)
  }, [probability])

  const cx = 110, cy = 105, r = 84
  const total = Math.PI * r
  const fillLen = total * filled
  const ptAt = f => ({
    x: cx + r * Math.cos((1 - f) * Math.PI),
    y: cy - r * Math.sin((1 - f) * Math.PI),
  })
  const p30 = ptAt(0.30), p55 = ptAt(0.55)

  return (
    <svg viewBox="0 0 220 112" style={{ width: '100%', maxWidth: 240, overflow: 'visible' }}>
      <path d={`M ${cx-r},${cy} A ${r},${r} 0 0,1 ${cx+r},${cy}`}
        fill="none" stroke="rgba(255,255,255,0.06)" strokeWidth="13" strokeLinecap="round" />
      <path d={`M ${cx-r},${cy} A ${r},${r} 0 0,1 ${cx+r},${cy}`}
        fill="none" stroke={tierColor} strokeWidth="13" strokeLinecap="round"
        strokeDasharray={`${fillLen.toFixed(2)} ${total.toFixed(2)}`}
        style={{ transition: 'stroke-dasharray 1.1s cubic-bezier(0.34,1.2,0.64,1)', filter: `drop-shadow(0 0 8px ${tierColor}99)` }} />
      <circle cx={p30.x} cy={p30.y} r="4" fill="#ffab40" opacity="0.75" />
      <circle cx={p55.x} cy={p55.y} r="4" fill="#ff5252" opacity="0.75" />
      <text x={cx} y={cy - 18} textAnchor="middle" fontSize="36" fontWeight="800" fill={tierColor}
        style={{ fontFamily: 'Inter,system-ui,sans-serif', filter: `drop-shadow(0 0 12px ${tierColor}66)` }}>
        {Math.round(probability * 100)}%
      </text>
      <text x={cx} y={cy - 3} textAnchor="middle" fontSize="9.5" fill="rgba(221,238,255,0.4)"
        style={{ fontFamily: 'Inter,system-ui,sans-serif' }}>
        30-day readmission risk
      </text>
    </svg>
  )
}

/* ── Survival / Readmission Risk Timeline chart ── */
function SurvivalChart({ curve, medianDays, peakHazardDay, tierColor }) {
  const [animate, setAnimate] = useState(false)
  useEffect(() => { const t = setTimeout(() => setAnimate(true), 200); return () => clearTimeout(t) }, [])

  if (!curve || curve.length === 0) return (
    <div style={{ color: 'var(--text-muted)', fontSize: 13, padding: '40px 0', textAlign: 'center' }}>
      Survival data unavailable for this risk tier.
    </div>
  )

  const data = curve.map(pt => ({
    day: pt.time,
    risk: parseFloat((pt.cumulative_incidence * 100).toFixed(1)),
  }))

  const maxRisk = Math.max(...data.map(d => d.risk))
  const gradId = `grad-${tierColor.replace('#', '')}`

  const CustomTooltip = ({ active, payload, label }) => {
    if (!active || !payload?.length) return null
    return (
      <div style={{
        background: '#0d1f35', border: '1px solid rgba(255,255,255,0.1)',
        borderRadius: 8, padding: '8px 12px', fontSize: 12,
      }}>
        <div style={{ color: 'var(--text-muted)', marginBottom: 4 }}>Day {label}</div>
        <div style={{ color: tierColor, fontWeight: 700 }}>
          {payload[0].value}% readmission risk
        </div>
        <div style={{ color: 'var(--text-muted)', fontSize: 11 }}>
          {(100 - payload[0].value).toFixed(1)}% survival probability
        </div>
      </div>
    )
  }

  return (
    <ResponsiveContainer width="100%" height={210}>
      <AreaChart data={data} margin={{ top: 12, right: 16, left: -8, bottom: 20 }}>
        <defs>
          <linearGradient id={gradId} x1="0" y1="0" x2="0" y2="1">
            <stop offset="5%"  stopColor={tierColor} stopOpacity={0.35} />
            <stop offset="95%" stopColor={tierColor} stopOpacity={0.03} />
          </linearGradient>
        </defs>
        <CartesianGrid strokeDasharray="3 3" stroke="rgba(255,255,255,0.05)" />
        <XAxis dataKey="day" stroke="rgba(221,238,255,0.25)" tick={{ fontSize: 10, fill: 'rgba(221,238,255,0.4)' }}>
          <Label value="Days post-discharge" offset={-12} position="insideBottom" style={{ fill: 'rgba(221,238,255,0.35)', fontSize: 10 }} />
        </XAxis>
        <YAxis stroke="rgba(221,238,255,0.25)" tick={{ fontSize: 10, fill: 'rgba(221,238,255,0.4)' }}
          tickFormatter={v => `${v}%`} domain={[0, Math.min(100, Math.ceil(maxRisk / 10) * 10 + 10)]} />
        <Tooltip content={<CustomTooltip />} />

        {/* Median readmission day */}
        {medianDays && medianDays < 60 && (
          <ReferenceLine x={Math.round(medianDays)} stroke={tierColor} strokeDasharray="5 3" strokeWidth={1.5}
            label={{ value: `Median: Day ${Math.round(medianDays)}`, fill: tierColor, fontSize: 10, position: 'insideTopRight', dy: -4 }} />
        )}

        {/* Peak hazard day */}
        {peakHazardDay && peakHazardDay !== Math.round(medianDays) && (
          <ReferenceLine x={peakHazardDay} stroke="rgba(255,255,255,0.25)" strokeDasharray="3 3" strokeWidth={1}
            label={{ value: `Peak risk: Day ${peakHazardDay}`, fill: 'rgba(221,238,255,0.5)', fontSize: 9, position: 'insideTopLeft', dy: 14 }} />
        )}

        {/* 50% reference */}
        <ReferenceLine y={50} stroke="rgba(255,255,255,0.12)" strokeDasharray="3 3" />

        <Area type="monotone" dataKey="risk" stroke={tierColor} fill={`url(#${gradId})`}
          strokeWidth={2} dot={false} isAnimationActive={animate} animationDuration={1200}
          style={{ filter: `drop-shadow(0 0 4px ${tierColor}55)` }} />
      </AreaChart>
    </ResponsiveContainer>
  )
}

/* ── SHAP bars ── */
function SHAPBars({ factors, color, maxAbs }) {
  return factors.map((f, i) => {
    const pct = Math.min(100, (Math.abs(f.shap_value) / maxAbs) * 100)
    const label = f.feature.replace(/_/g, ' ').replace(/-/g, ' ').replace(/\b\w/g, c => c.toUpperCase())
    return (
      <div className="shap-bar-row" key={i}>
        <span className="shap-bar-label" title={f.feature}>{label}</span>
        <div className="shap-bar-track">
          <div className="shap-bar-fill" style={{ width: `${pct}%`, background: color, boxShadow: `0 0 6px ${color}55` }} />
        </div>
        <span className="shap-bar-val">{f.shap_value > 0 ? '+' : ''}{f.shap_value.toFixed(3)}</span>
      </div>
    )
  })
}

/* ── Main results page ── */
export default function ResultsPage({ result, onBack }) {
  const {
    readmission_probability, risk_tier,
    top_risk_factors, top_protective_factors,
    recommendation, estimated_days_to_readmission,
    survival_curve, peak_hazard_day,
    clinical_summary,
  } = result

  const tierColor = TIER_COLOR[risk_tier] || '#718096'
  const tierDim   = TIER_DIM[risk_tier]   || 'rgba(113,128,150,0.12)'
  const allVals   = [...top_risk_factors, ...top_protective_factors].map(f => Math.abs(f.shap_value))
  const maxAbs    = allVals.length ? Math.max(...allVals) : 1

  return (
    <div className="rpage">
      {/* ── Results page header ── */}
      <div className="rpage-header">
        <div className="rpage-header-inner">
          <button className="rpage-back-btn" onClick={onBack}>← New Prediction</button>
          <div className="rpage-brand">
            <span className="brand-name" style={{ fontSize: 16 }}>CARE<span className="brand-accent">·AI</span></span>
            <span style={{ color: 'var(--text-muted)', fontSize: 12, marginLeft: 8 }}>Prediction Results</span>
          </div>
          <div className="rpage-tier-summary">
            <span className={`tier-badge tier-${risk_tier}`}>{risk_tier}</span>
            <span style={{ color: tierColor, fontWeight: 700, fontSize: 15, marginLeft: 8 }}>
              {Math.round(readmission_probability * 100)}% risk
            </span>
            {estimated_days_to_readmission != null && (
              <span style={{ color: 'var(--text-muted)', fontSize: 12, marginLeft: 12 }}>
                · Est. readmission: Day {Math.round(estimated_days_to_readmission)}
              </span>
            )}
          </div>
        </div>
      </div>

      {/* ── Main grid ── */}
      <div className="rpage-body">
        <div className="rpage-grid">

          {/* ── Left column ── */}
          <div className="rpage-left">

            {/* Risk gauge */}
            <div className="glass-card rpage-enter">
              <div className="glass-card-header">
                <span className="glass-card-title">Readmission Risk Score</span>
                <span className={`tier-badge tier-${risk_tier}`}>{risk_tier}</span>
              </div>
              <div className="glass-card-body" style={{ display: 'flex', flexDirection: 'column', alignItems: 'center', padding: '14px 16px 10px' }}>
                <SemiGauge probability={readmission_probability} tierColor={tierColor} />
                <div style={{ display: 'flex', justifyContent: 'space-between', width: '100%', maxWidth: 240, fontSize: 9, color: 'var(--text-muted)', marginTop: 2, padding: '0 4px' }}>
                  <span>0%</span><span style={{ color: '#ffab40' }}>30%</span><span style={{ color: '#ff5252' }}>55%</span><span>100%</span>
                </div>
              </div>
            </div>

            {/* Stat cards */}
            {estimated_days_to_readmission != null && (
              <div className="stat-row rpage-enter">
                <div className="stat-card">
                  <div className="stat-label">Est. Days to Readmit</div>
                  <div className="stat-value" style={{ color: tierColor }}>
                    {Math.round(estimated_days_to_readmission)}<span className="stat-unit">d</span>
                  </div>
                </div>
                <div className="stat-card">
                  <div className="stat-label">Peak Hazard</div>
                  <div className="stat-value" style={{ color: tierColor }}>
                    {peak_hazard_day ?? '—'}<span className="stat-unit">{peak_hazard_day ? 'd' : ''}</span>
                  </div>
                </div>
              </div>
            )}

            {/* SHAP attribution */}
            <div className="glass-card rpage-enter" style={{ flex: 1 }}>
              <div className="glass-card-header">
                <span className="glass-card-title">Feature Attribution (SHAP)</span>
              </div>
              <div className="glass-card-body">
                {top_risk_factors.length > 0 && (
                  <div className="shap-section">
                    <div className="shap-title">
                      <span className="shap-dot" style={{ background: '#ff5252' }} />
                      Risk-Increasing
                    </div>
                    <SHAPBars factors={top_risk_factors} color="#ff5252" maxAbs={maxAbs} />
                  </div>
                )}
                {top_protective_factors.length > 0 && (
                  <div className="shap-section">
                    <div className="shap-title">
                      <span className="shap-dot" style={{ background: '#00e676' }} />
                      Protective
                    </div>
                    <SHAPBars factors={top_protective_factors} color="#00e676" maxAbs={maxAbs} />
                  </div>
                )}
              </div>
            </div>
          </div>

          {/* ── Right column ── */}
          <div className="rpage-right">

            {/* Survival / readmission timeline chart */}
            <div className="glass-card rpage-enter">
              <div className="glass-card-header">
                <span className="glass-card-title">Readmission Risk Timeline</span>
                {peak_hazard_day && (
                  <span style={{ fontSize: 11, color: tierColor, fontWeight: 600 }}>
                    Peak hazard: Day {peak_hazard_day}
                  </span>
                )}
              </div>
              <div className="glass-card-body" style={{ paddingBottom: 8 }}>
                {survival_curve ? (
                  <>
                    <SurvivalChart
                      curve={survival_curve}
                      medianDays={estimated_days_to_readmission}
                      peakHazardDay={peak_hazard_day}
                      tierColor={tierColor}
                    />
                    <div style={{ display: 'flex', gap: 16, marginTop: 6, fontSize: 11, color: 'var(--text-muted)', flexWrap: 'wrap' }}>
                      <span style={{ display: 'flex', alignItems: 'center', gap: 5 }}>
                        <span style={{ display: 'inline-block', width: 20, height: 2, background: tierColor, borderRadius: 1 }} />
                        Cumulative readmission probability
                      </span>
                      <span style={{ display: 'flex', alignItems: 'center', gap: 5 }}>
                        <span style={{ display: 'inline-block', width: 20, height: 2, background: tierColor, borderRadius: 1, opacity: 0.5, borderTop: `1px dashed ${tierColor}` }} />
                        Median (50% mark)
                      </span>
                    </div>
                  </>
                ) : (
                  <div className="surv-na">
                    <div className="surv-na-icon">📊</div>
                    <div>Survival analysis is generated for<br /><strong>MODERATE</strong> and <strong>HIGH</strong> risk patients only.</div>
                  </div>
                )}
              </div>
            </div>

            {/* Recommendation */}
            <div className="glass-card rpage-enter">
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

            {/* AI Narrative */}
            {clinical_summary && (
              <div className="glass-card rpage-enter">
                <div className="glass-card-header">
                  <span className="glass-card-title">AI Clinical Summary</span>
                  <span style={{ fontSize: 10, color: '#a78bfa' }}>Groq / Llama-3.3-70B</span>
                </div>
                <div className="glass-card-body">
                  <div className="narrative-box">
                    <div className="narrative-label">Generated Narrative</div>
                    {clinical_summary}
                  </div>
                </div>
              </div>
            )}
          </div>
        </div>
      </div>
    </div>
  )
}
