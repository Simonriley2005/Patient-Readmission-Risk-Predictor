import React, { useState } from 'react'

const AGE_BRACKETS = [
  '[0-10)', '[10-20)', '[20-30)', '[30-40)', '[40-50)',
  '[50-60)', '[60-70)', '[70-80)', '[80-90)', '[90-100)',
]
const MED_OPTIONS = ['No', 'Steady', 'Up', 'Down']
const YES_NO = ['Yes', 'No']
const CHANGE_OPTIONS = ['No', 'Ch']
const GLU_OPTIONS = ['None', 'Norm', '>200', '>300']
const A1C_OPTIONS = ['None', 'Norm', '>7', '>8']

const DEFAULTS = {
  race: 'Caucasian',
  gender: 'Female',
  age: '[70-80)',
  admission_type_id: 1,
  discharge_disposition_id: 1,
  admission_source_id: 7,
  time_in_hospital: 5,
  num_lab_procedures: 44,
  num_procedures: 1,
  num_medications: 16,
  number_outpatient: 0,
  number_emergency: 0,
  number_inpatient: 0,
  diag_1: '250.01',
  diag_2: '272',
  diag_3: '401',
  number_diagnoses: 9,
  max_glu_serum: 'None',
  A1Cresult: 'None',
  metformin: 'No',
  repaglinide: 'No',
  nateglinide: 'No',
  chlorpropamide: 'No',
  glimepiride: 'No',
  acetohexamide: 'No',
  glipizide: 'No',
  glyburide: 'No',
  tolbutamide: 'No',
  pioglitazone: 'No',
  rosiglitazone: 'No',
  acarbose: 'No',
  miglitol: 'No',
  troglitazone: 'No',
  tolazamide: 'No',
  insulin: 'No',
  'glyburide-metformin': 'No',
  'glipizide-metformin': 'No',
  'glimepiride-pioglitazone': 'No',
  'metformin-rosiglitazone': 'No',
  'metformin-pioglitazone': 'No',
  change: 'No',
  diabetesMed: 'Yes',
}

const STEPS = ['Patient Profile', 'Admission', 'History', 'Medications']

function Field({ label, children }) {
  return (
    <div className="field">
      <label>{label}</label>
      {children}
    </div>
  )
}

function Sel({ label, name, value, onChange, options }) {
  return (
    <Field label={label}>
      <select name={name} value={value} onChange={onChange}>
        {options.map(o => <option key={o} value={o}>{o}</option>)}
      </select>
    </Field>
  )
}

function Num({ label, name, value, onChange, min = 0, max = 999 }) {
  return (
    <Field label={label}>
      <input type="number" name={name} value={value} min={min} max={max} onChange={onChange} />
    </Field>
  )
}

export default function PatientForm({ onSubmit, loading }) {
  const [form, setForm] = useState(DEFAULTS)
  const [step, setStep] = useState(0)
  const [animKey, setAnimKey] = useState(0)

  const handle = e => {
    const { name, value, type } = e.target
    setForm(f => ({ ...f, [name]: type === 'number' ? Number(value) : value }))
  }

  const goTo = next => {
    setStep(next)
    setAnimKey(k => k + 1)
  }

  const submit = e => {
    e.preventDefault()
    onSubmit(form)
  }

  return (
    <div className="glass-card">
      <div className="glass-card-body">
        {/* Step progress indicator */}
        <div className="step-progress">
          {STEPS.map((label, i) => (
            <React.Fragment key={i}>
              <div className="step-item-wrap">
                <div
                  className={`step-circle ${i < step ? 'done' : i === step ? 'active' : ''}`}
                  onClick={() => i < step && goTo(i)}
                >
                  {i < step ? '✓' : i + 1}
                </div>
                <div className="step-label">{label}</div>
              </div>
              {i < STEPS.length - 1 && (
                <div className={`step-connector ${i < step ? 'done' : ''}`} />
              )}
            </React.Fragment>
          ))}
        </div>

        <form onSubmit={submit}>
          <div className="step-content" key={animKey}>

            {/* Step 0 — Patient Profile */}
            {step === 0 && (
              <>
                <div className="form-section">
                  <div className="form-section-title">Demographics</div>
                  <div className="form-grid">
                    <Sel label="Race" name="race" value={form.race} onChange={handle}
                      options={['Caucasian','AfricanAmerican','Hispanic','Asian','Other','Unknown']} />
                    <Sel label="Gender" name="gender" value={form.gender} onChange={handle}
                      options={['Female','Male','Unknown/Invalid']} />
                  </div>
                  <div className="form-grid cols-1" style={{ marginTop: 10 }}>
                    <Sel label="Age Bracket" name="age" value={form.age} onChange={handle}
                      options={AGE_BRACKETS} />
                  </div>
                </div>
                <div className="form-section">
                  <div className="form-section-title">Lab Results</div>
                  <div className="form-grid">
                    <Sel label="Max Glucose Serum" name="max_glu_serum" value={form.max_glu_serum}
                      onChange={handle} options={GLU_OPTIONS} />
                    <Sel label="HbA1c Result" name="A1Cresult" value={form.A1Cresult}
                      onChange={handle} options={A1C_OPTIONS} />
                  </div>
                </div>
              </>
            )}

            {/* Step 1 — Admission */}
            {step === 1 && (
              <>
                <div className="form-section">
                  <div className="form-section-title">Admission Info</div>
                  <div className="form-grid cols-3">
                    <Num label="Admission Type" name="admission_type_id"
                      value={form.admission_type_id} onChange={handle} min={1} max={8} />
                    <Num label="Discharge Code" name="discharge_disposition_id"
                      value={form.discharge_disposition_id} onChange={handle} min={1} max={28} />
                    <Num label="Admission Source" name="admission_source_id"
                      value={form.admission_source_id} onChange={handle} min={1} max={25} />
                  </div>
                </div>
                <div className="form-section">
                  <div className="form-section-title">Hospital Stay</div>
                  <div className="form-grid">
                    <Num label="Days in Hospital" name="time_in_hospital"
                      value={form.time_in_hospital} onChange={handle} min={1} max={14} />
                    <Num label="Lab Procedures" name="num_lab_procedures"
                      value={form.num_lab_procedures} onChange={handle} />
                    <Num label="Other Procedures" name="num_procedures"
                      value={form.num_procedures} onChange={handle} />
                    <Num label="Medications Count" name="num_medications"
                      value={form.num_medications} onChange={handle} />
                  </div>
                </div>
              </>
            )}

            {/* Step 2 — History */}
            {step === 2 && (
              <>
                <div className="form-section">
                  <div className="form-section-title">Prior Year Visits</div>
                  <div className="form-grid cols-3">
                    <Num label="Outpatient" name="number_outpatient"
                      value={form.number_outpatient} onChange={handle} />
                    <Num label="Emergency" name="number_emergency"
                      value={form.number_emergency} onChange={handle} />
                    <Num label="Inpatient" name="number_inpatient"
                      value={form.number_inpatient} onChange={handle} />
                  </div>
                </div>
                <div className="form-section">
                  <div className="form-section-title">Diagnoses (ICD-9)</div>
                  <div className="form-grid">
                    <Field label="Primary Dx">
                      <input name="diag_1" value={form.diag_1} onChange={handle}
                        placeholder="e.g. 250.01" />
                    </Field>
                    <Field label="Secondary Dx">
                      <input name="diag_2" value={form.diag_2} onChange={handle}
                        placeholder="e.g. 272" />
                    </Field>
                    <Field label="Tertiary Dx">
                      <input name="diag_3" value={form.diag_3} onChange={handle}
                        placeholder="e.g. 401" />
                    </Field>
                    <Num label="# Diagnoses" name="number_diagnoses"
                      value={form.number_diagnoses} onChange={handle} min={1} max={16} />
                  </div>
                </div>
              </>
            )}

            {/* Step 3 — Medications */}
            {step === 3 && (
              <>
                <div className="form-section">
                  <div className="form-section-title">Key Medications</div>
                  <div className="form-grid">
                    <Sel label="Insulin" name="insulin" value={form.insulin}
                      onChange={handle} options={MED_OPTIONS} />
                    <Sel label="Metformin" name="metformin" value={form.metformin}
                      onChange={handle} options={MED_OPTIONS} />
                    <Sel label="Glipizide" name="glipizide" value={form.glipizide}
                      onChange={handle} options={MED_OPTIONS} />
                    <Sel label="Glyburide" name="glyburide" value={form.glyburide}
                      onChange={handle} options={MED_OPTIONS} />
                    <Sel label="Pioglitazone" name="pioglitazone" value={form.pioglitazone}
                      onChange={handle} options={MED_OPTIONS} />
                    <Sel label="Rosiglitazone" name="rosiglitazone" value={form.rosiglitazone}
                      onChange={handle} options={MED_OPTIONS} />
                  </div>
                </div>
                <div className="form-section">
                  <div className="form-section-title">Treatment</div>
                  <div className="form-grid">
                    <Sel label="Diabetes Med Prescribed" name="diabetesMed"
                      value={form.diabetesMed} onChange={handle} options={YES_NO} />
                    <Sel label="Medication Changed" name="change"
                      value={form.change} onChange={handle} options={CHANGE_OPTIONS} />
                  </div>
                </div>
              </>
            )}
          </div>

          <div className="step-nav">
            {step > 0 ? (
              <button type="button" className="step-back-btn" onClick={() => goTo(step - 1)}>
                ← Back
              </button>
            ) : <div />}

            {step < STEPS.length - 1 ? (
              <button type="button" className="step-next-btn" onClick={() => goTo(step + 1)}>
                Next →
              </button>
            ) : (
              <button type="submit" className="submit-btn" disabled={loading}>
                {loading ? 'Analyzing…' : '⚡ Run Prediction'}
              </button>
            )}
          </div>
        </form>
      </div>
    </div>
  )
}
