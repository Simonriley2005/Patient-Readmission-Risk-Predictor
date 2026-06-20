import { useState } from 'react'
import './App.css'
import PatientForm from './components/PatientForm'
import ResultsPage from './components/ResultsPage'

export default function App() {
  const [result, setResult] = useState(null)
  const [loading, setLoading] = useState(false)
  const [error, setError] = useState(null)
  const [view, setView] = useState('form')   // 'form' | 'results'

  async function handleSubmit(formData) {
    setLoading(true)
    setError(null)
    setResult(null)
    try {
      const base = import.meta.env.VITE_API_URL || ''
      const res = await fetch(`${base}/api/v1/predict`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(formData),
      })
      if (!res.ok) {
        const err = await res.json()
        throw new Error(err.detail || `HTTP ${res.status}`)
      }
      setResult(await res.json())
    } catch (e) {
      setError(e.message)
    } finally {
      setLoading(false)
    }
  }

  if (view === 'results' && result) {
    return <ResultsPage result={result} onBack={() => setView('form')} />
  }

  const TIER_COLOR = { LOW: '#00e676', MODERATE: '#ffab40', HIGH: '#ff5252' }
  const tierColor = result ? (TIER_COLOR[result.risk_tier] || '#718096') : null

  return (
    <div className="app">
      <header className="header">
        <div className="header-inner">
          <div className="header-brand">
            <div className="brand-icon">⚕</div>
            <div>
              <div className="brand-name">CARE<span className="brand-accent">·AI</span></div>
              <div className="brand-tagline">Clinical Readmission Risk Engine</div>
            </div>
          </div>
          <div className="header-status">
            <span className="status-dot" />
            <span>Model Active</span>
          </div>
        </div>
      </header>

      <div className="hero">
        <div className="hero-inner">
          <h1 className="hero-title">30-Day Hospital Readmission Prediction</h1>
          <div className="hero-chips">
            <span className="hero-chip">XGBoost + SHAP Explainability</span>
            <span className="hero-chip">Cox Proportional Hazards</span>
            <span className="hero-chip">Groq / Llama-3.3-70B Narrative</span>
            <span className="hero-chip">UCI Diabetes Dataset</span>
          </div>
        </div>
      </div>

      <main className="form-main">
        <div className="form-card-wrap">
          <div className="panel-label">
            <span className="panel-num">01</span>
            Patient Data Input
          </div>
          <PatientForm onSubmit={handleSubmit} loading={loading} />

          {/* Post-prediction status banner */}
          {loading && (
            <div className="pred-status pred-status--loading">
              <div className="pred-status-spinner" />
              <span>Running AI prediction pipeline…</span>
            </div>
          )}

          {error && !loading && (
            <div className="pred-status pred-status--error">
              <span className="pred-status-icon">⚠</span>
              <span>{error}</span>
            </div>
          )}

          {result && !loading && (
            <div className="pred-status pred-status--done">
              <div className="pred-status-left">
                <span className={`tier-badge tier-${result.risk_tier}`}>{result.risk_tier}</span>
                <span className="pred-status-prob" style={{ color: tierColor }}>
                  {Math.round(result.readmission_probability * 100)}% readmission risk
                </span>
              </div>
              <button
                className="view-results-btn"
                onClick={() => setView('results')}
              >
                View Full Results →
              </button>
            </div>
          )}
        </div>
      </main>
    </div>
  )
}
