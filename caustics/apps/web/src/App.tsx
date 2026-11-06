import { useEffect, useRef, useState } from 'react'
import './App.css'
import GlassViewer from './GlassViewer'
import ProjectionViewer from './ProjectionViewer'

type TextReplacement = {
  box: number[]
  text: string
  text_color: 'dark' | 'bright' | 'auto'
}
type Settings = {
  floor: number; width_mm: number; height_mm: number
  fit: 'contain' | 'cover' | 'stretch'; invert: boolean; auto_crop: boolean
  brightness: number; contrast: number; gamma: number
  tone_map: 'none' | 'autocontrast' | 'equalize'
  sharpen: number; sharpen_radius_mm: number
  line_art_preserve: boolean; line_art_strength: number; line_art_radius_mm: number
  ink: 'dark' | 'bright'
  adaptive_stroke_mm: number | null
  simplify_min_feature_mm: number | null
  text_replacements: TextReplacement[]
}
type Project = { project_id: string; original_url: string; name?: string; created_at?: string }
type Target = {
  target_id: string; preview_url: string; density_url: string
  name: string; created_at: string; settings: Settings
}
type Candidate = {
  id: string; box: number[]; text: string; confidence: number
  source: string
}
type Run = {
  id: string; run_id?: string; target_id: string
  status: 'queued' | 'running' | 'complete' | 'failed' | 'cancelled' | 'interrupted'
  stage: string; log: string; error?: string
  columns: number; rows: number; rays: number; distance_m?: number; created_at: string
  updated_at?: string
  projection_status?: 'pending' | 'rendering' | 'ready' | 'failed'
  projection_error?: string
}
type RefinementQuality = {
  version: string
  classification: string
  reason: string
  weights: { edge: number; raw: number; highpass: number; capture: number }
  high_ray_count?: number
  high_ray_seed_count: number
  minimum_high_ray_seeds: number
  comparison: null | {
    original_mean_index: number
    candidate_mean_index: number
    mean_delta_points: number
    sample_sd_points: number | null
    standard_error_points: number | null
    approximate_95pct_t_interval_points: [number, number] | null
    mean_contributions_points: { edge: number; raw: number; highpass: number; capture: number }
    mean_raw_deltas: { edge: number; raw: number; highpass: number; capture: number }
    by_ray_count: Array<{ rays: number; seed_count: number; mean_delta_points: number }>
    warnings: string[]
  }
}
type Refinement = {
  status: 'not_started' | 'queued' | 'running' | 'complete' | 'failed' | 'interrupted' | 'cancelled'
  accepted?: boolean
  progress_percent?: number
  error?: string | null
  log?: string
  report?: {
    original: { edge_correlation: number; highpass_correlation: number; corr_0_5: number }
    candidate: { edge_correlation: number; highpass_correlation: number; corr_0_5: number }
    status: string
    quality?: RefinementQuality
    training_evaluation_alignment?: { directions_agree: boolean | null; training_loss_improved: boolean; independent_index_delta_points: number | null; note: string }
    convergence?: { initial_loss: number; best_loss: number; relative_improvement: number; correction_parameters: number; max_absolute_correction_um: number; stopping_reason?: string; accepted_steps?: number; declined_steps?: number; attempted_iterations?: number }
    validation?: { mean_high_detail_improvement: number; min_high_detail_improvement: number; checks: Array<{
      rays: number; seed: number; delta: { detail: number; edge: number; highpass: number; raw: number; coarse: number; capture: number }
    }> }
  }
}
type SurfaceVariant = {
  id: string; is_latest: boolean; created_at?: string; refinement_number?: number
  status: string; accepted_historical: boolean
  has_geometry: boolean; has_projection: boolean
  projection_rays?: number | null
  render_status: string; render_error?: string | null
  report?: Refinement['report']
}
type VariantCatalog = { preferred_variant: string; variants: SurfaceVariant[] }
type Stage = 'prepare' | 'design' | 'inspect' 

const DEFAULTS: Settings = {
  floor: 0.06, width_mm: 63.5, height_mm: 88.9,
  fit: 'contain', invert: false, auto_crop: false,
  brightness: 1, contrast: 1, gamma: 1, tone_map: 'none',
  sharpen: 0, sharpen_radius_mm: 0.2,
  line_art_preserve: false, line_art_strength: 0.5, line_art_radius_mm: 1,
  ink: 'dark', adaptive_stroke_mm: null, simplify_min_feature_mm: null,
  text_replacements: [],
}

// OCR is preserved in the source/API for future development, but hidden from Rune Studio for now.
// Flip this to true when we're ready to restore the experimental text editor.
const ENABLE_OCR_UI = false

async function jsonOrError<T>(response: Response): Promise<T> {
  if (!response.ok) {
    let message = `Request failed (${response.status})`
    try { const body = await response.json(); if (typeof body.detail === 'string') message = body.detail
      else if (Array.isArray(body.detail)) message = JSON.stringify(body.detail) }
    catch { /* ignore parse errors */ }
    throw new Error(message)
  }
  return response.json() as Promise<T>
}

function QualitySummary({ quality, historicalAccepted }: { quality?: RefinementQuality; historicalAccepted?: boolean }) {
  if (!quality) return null
  const result = quality.comparison
  if (!result) return <p className="microcopy">Optical-quality score: not independently evaluated. Geometry and training diagnostics may still be saved.</p>
  const signed = (v: number, digits = 4) => `${v >= 0 ? '+' : ''}${v.toFixed(digits)}`
  const limited = quality.high_ray_seed_count < quality.minimum_high_ray_seeds
  const label = quality.classification.replaceAll('_', ' ').toUpperCase()
  const rows: Array<{ key: keyof RefinementQuality['weights']; name: string; unit?: string }> = [
    { key: 'edge', name: 'Edge correlation' },
    { key: 'raw', name: 'Overall raw correlation' },
    { key: 'highpass', name: 'High-pass detail' },
    { key: 'capture', name: 'Light capture' }
  ]
  return <div style={{ border: '1px solid rgba(109,194,166,.5)', borderRadius: 8, padding: 14, marginTop: 10 }}>
    <div className="group-label">OPTICAL QUALITY · EDGE-FIRST COMPARISON</div>
    <p className="microcopy" style={{ marginTop: 6 }}><strong>{label}</strong> · {quality.high_ray_seed_count} paired {((quality.high_ray_count ?? 0)/1e6).toFixed(0)}M-ray seeds</p>
    <div style={{ display: 'flex', gap: 18, flexWrap: 'wrap', marginBottom: 10 }}>
      <div><span className="microcopy">Original index</span><div><strong>{result.original_mean_index.toFixed(3)}</strong></div></div>
      <div><span className="microcopy">Refined index</span><div><strong>{result.candidate_mean_index.toFixed(3)}</strong></div></div>
      <div><span className="microcopy">Measured change</span><div><strong>{signed(result.mean_delta_points,3)} points</strong></div></div>
    </div>
    <table style={{ width: '100%', fontSize: 12, borderCollapse: 'collapse', marginBottom: 8 }}>
      <thead><tr><th style={{ textAlign: 'left' }}>Component</th><th>Weight</th><th>Raw change</th><th>Index contribution</th></tr></thead>
      <tbody>{rows.map(row => <tr key={row.key}>
        <td style={{ padding: '5px 0' }}>{row.name}</td>
        <td style={{ textAlign: 'center' }}>{(100*quality.weights[row.key]).toFixed(0)}%</td>
        <td style={{ textAlign: 'center' }}>{row.key === 'capture' ? `${signed(result.mean_raw_deltas[row.key]*100,4)} pp` : signed(result.mean_raw_deltas[row.key])}</td>
        <td style={{ textAlign: 'right' }}>{signed(result.mean_contributions_points[row.key],3)} pts</td>
      </tr>)}</tbody>
    </table>
    {result.approximate_95pct_t_interval_points && <p className="microcopy">Approximate paired 95% t interval: {signed(result.approximate_95pct_t_interval_points[0],3)} to {signed(result.approximate_95pct_t_interval_points[1],3)} points.</p>}
    {limited && <p className="microcopy">Evidence qualification: this run has only {quality.high_ray_seed_count} independent high-ray seeds. The new index requires at least {quality.minimum_high_ray_seeds} for its confidence classification. {historicalAccepted ? 'It was accepted using the earlier, two-seed validation rule.' : ''}</p>}
    <p className="microcopy">{quality.reason} The index uses range-normalized correlations, weighted 45% edges, 30% overall, 15% high-pass and 10% capture. This is a provisional comparison index, not a calibrated readability or physical-sunlight score.</p>
    {result.warnings?.map((warning,i) => <p className="field-warning" key={i}>{warning}</p>)}
  </div>
}

function Slider({ label, value, min, max, step, unit = '', onChange }: {
  label: string; value: number; min: number; max: number; step: number
  unit?: string; onChange: (value: number) => void
}) {
  return <label className="control slider-control">
    <span className="control-row"><span>{label}</span><output>{value.toFixed(step < 0.1 ? 2 : 1)}{unit}</output></span>
    <input type="range" min={min} max={max} step={step} value={value}
      onChange={e => onChange(Number(e.target.value))} />
  </label>
}
function Toggle({ label, checked, onChange }: {
  label: string; checked: boolean; onChange: (value: boolean) => void
}) {
  return <label className="control toggle-control"><span>{label}</span>
    <input type="checkbox" checked={checked} onChange={e => onChange(e.target.checked)} />
  </label>
}
function overlap(a: number[], b: number[]) {
  return Math.min(a[2], b[2]) > Math.max(a[0], b[0]) && Math.min(a[3], b[3]) > Math.max(a[1], b[1])
}
function color(confidence: number) {
  // HSL hue 0 = red; hue 38 = orange; hue 120 = green.
  return `hsl(${Math.round(Math.max(0, Math.min(100, confidence)) * 1.2)} 87% 54%)`
}
function dateLabel(timestamp: string) {
  const date = new Date(timestamp)
  return Number.isNaN(date.getTime()) ? timestamp : date.toLocaleString()
}

export default function App() {
  const fileRef = useRef<HTMLInputElement>(null)
  const [connected, setConnected] = useState(false)
  const [project, setProject] = useState<Project | null>(null)
  const [filename, setFilename] = useState('')
  const [stage, setStage] = useState<Stage>('prepare')
  const [settings, setSettings] = useState<Settings>({ ...DEFAULTS })
  const [previewUrl, setPreviewUrl] = useState<string | null>(null)
  const [previewBusy, setPreviewBusy] = useState(false)
  const [uploadBusy, setUploadBusy] = useState(false)
  const [saveBusy, setSaveBusy] = useState(false)
  const [error, setError] = useState('')
  const [targetName, setTargetName] = useState('Prepared target')
  const [targets, setTargets] = useState<Target[]>([])
  const [selectedTargetId, setSelectedTargetId] = useState<string | null>(null)

  const [showOCR, setShowOCR] = useState(false)
  const [ocrBusy, setOcrBusy] = useState(false)
  const [ocrCandidates, setOcrCandidates] = useState<Candidate[]>([])
  const [ocrPreviewUrl, setOcrPreviewUrl] = useState<string | null>(null)
  const [selectedBoxes, setSelectedBoxes] = useState<string[]>([])
  const [transcripts, setTranscripts] = useState<Record<string, string>>({})
  const [confidenceThreshold, setConfidenceThreshold] = useState(80)
  const [ocrMessage, setOcrMessage] = useState('')

  // Draft strings permit an empty number input while the user is editing.
  // Validate and convert to numbers only when starting an optimization.
  const [columns, setColumns] = useState('128')
  const [rows, setRows] = useState('176')
  const [rays, setRays] = useState('10000000')
  const [distance, setDistance] = useState('1.5')
  const [run, setRun] = useState<Run | null>(null)
  const [runBusy, setRunBusy] = useState(false)
  const [runs, setRuns] = useState<Run[]>([])
  const [showProjection, setShowProjection] = useState(false)
  const [refinement, setRefinement] = useState<Refinement>({ status: 'not_started' })
  const [refineBusy, setRefineBusy] = useState(false)
  const [correctionMode, setCorrectionMode] = useState<'coarse' | 'fine' | 'full'>('fine')
  const [refinementSamples, setRefinementSamples] = useState<4 | 9 | 16>(9)
  const [refinementMaxUm, setRefinementMaxUm] = useState('10')
  const [refinementEdgeWeight, setRefinementEdgeWeight] = useState('1')
  const [refinementIterations, setRefinementIterations] = useState('160')
  const [refinementStartRate, setRefinementStartRate] = useState('0.01')
  const [refinementPatience, setRefinementPatience] = useState('16')
  const [refinementMinStepUm, setRefinementMinStepUm] = useState('0.001')
  const [meshVariant, setMeshVariant] = useState('original')
  const [variantCatalog, setVariantCatalog] = useState<VariantCatalog>({preferred_variant:'original',variants:[]})
  const [variantBusy, setVariantBusy] = useState(false)
  const [variantRefresh, setVariantRefresh] = useState(0)
  const [compareVariant, setCompareVariant] = useState(false)
  const selectedVariant = variantCatalog.variants.find(v => v.id === meshVariant)
  const preferredVariant = variantCatalog.variants.find(v => v.id === variantCatalog.preferred_variant)
  const refinementName = (v: SurfaceVariant) => `Refinement #${String(v.refinement_number ?? '?').padStart(3,'0')}`
  const selectedHasGeometry = !!selectedVariant?.has_geometry
  const selectedImageAvailable = !!selectedVariant?.has_projection


  const selectedTarget = targets.find(t => t.target_id === selectedTargetId) ?? null
  // Inspect must use the target attached to THIS run, regardless of what
  // happens to be selected in Design or what is being edited in Prepare.
  const runTarget = targets.find(t => t.target_id === run?.target_id) ?? null
  const validInteger = (value: string, min: number, max: number) =>
    /^\d+$/.test(value) && Number.isSafeInteger(Number(value)) &&
    Number(value) >= min && Number(value) <= max
  const validDistance = distance.trim() !== '' && Number.isFinite(Number(distance)) &&
    Number(distance) >= 0.25 && Number(distance) <= 10
  const validDesignInputs = validInteger(columns, 16, 1024) &&
    validInteger(rows, 16, 1024) && validInteger(rays, 10000000, 1000000000) && validDistance

  // Opening a different run never automatically shows its ray-trace plot.
  useEffect(() => {
    setShowProjection(false); setCompareVariant(false); setMeshVariant('original')
    setVariantCatalog({preferred_variant:'original',variants:[]})
  }, [project?.project_id, run?.id])

  useEffect(() => {
    if (!project || !run || run.status !== 'complete') return
    let live = true
    const url = `/api/projects/${project.project_id}/runs/${run.id}/variants`
    async function loadVariants() {
      try {
        const catalog = await jsonOrError<VariantCatalog>(await fetch(url))
        if (live) setVariantCatalog(catalog)
      } catch (err) { if (live) setError(err instanceof Error ? err.message : 'Variants unavailable') }
    }
    void loadVariants()
    return () => { live = false }
  }, [project?.project_id, run?.id, run?.status, variantRefresh, refinement.status, refinement.accepted])

  useEffect(() => {
    if (!selectedVariant || selectedVariant.render_status !== 'running') return
    const timer = window.setInterval(() => setVariantRefresh(n => n + 1), 3000)
    return () => window.clearInterval(timer)
  }, [selectedVariant?.id, selectedVariant?.render_status])


  async function loadProjects() {
    return jsonOrError<Project[]>(await fetch('/api/projects'))
  }
  async function switchProject(id: string) {
    const p = await jsonOrError<Project>(await fetch(`/api/projects/${id}`))
    setProject(p)
    setFilename(p.name || 'Uploaded image')
    setSettings({ ...DEFAULTS, text_replacements: [] })
    setPreviewUrl(null)
    setSelectedTargetId(null)
    setStage('prepare')
    setShowOCR(false)
    setOcrCandidates([])
    setSelectedBoxes([])
    setRun(null)
    setTargets(await jsonOrError<Target[]>(await fetch(`/api/projects/${id}/targets`)))
    const recentRuns = await jsonOrError<Run[]>(await fetch(`/api/projects/${id}/runs`))
    setRuns(recentRuns)
    if (recentRuns.length) setRun(recentRuns[0])
    localStorage.setItem('rune:lastProject', id)
  }

  useEffect(() => {
    let active = true
    async function initialize() {
      try {
        const health = await jsonOrError<{ status: string }>(await fetch('/api/health'))
        if (!active) return
        setConnected(health.status === 'ok')
        const list = await loadProjects()
        const remembered = localStorage.getItem('rune:lastProject')
        if (active && remembered && list.some(p => p.project_id === remembered)) await switchProject(remembered)
      } catch { if (active) setConnected(false) }
    }
    void initialize()
    return () => { active = false }
  }, [])

  function change<K extends keyof Settings>(key: K, value: Settings[K]) {
    setSettings(s => ({ ...s, [key]: value }))
    // A changed composition could invalidate OCR box positions; require a fresh scan.
    setShowOCR(false)
    setOcrCandidates([])
    setSelectedBoxes([])
    setOcrMessage('')
  }

  function resetPrepareSettings() {
    // Reset all live preprocessing controls without changing the image, project,
    // saved target versions, selected target, or optimization run history.
    setSettings({ ...DEFAULTS, text_replacements: [] })
    setPreviewUrl(null) // the existing live-preview effect will regenerate the image
    setShowOCR(false)
    setOcrCandidates([])
    setSelectedBoxes([])
    setTranscripts({})
    setOcrPreviewUrl(null)
    setOcrMessage('')
    setError('')
  }

  async function upload(file?: File) {
    if (!file) return
    setUploadBusy(true); setError(''); setPreviewUrl(null)
    const body = new FormData(); body.append('file', file)
    try {
      const data = await jsonOrError<Project>(await fetch('/api/projects', { method: 'POST', body }))
      await switchProject(data.project_id)
      setFilename(file.name)
      setTargetName(file.name.replace(/\.[^.]+$/, '') + ' — prepared')
    } catch (err) { setError(err instanceof Error ? err.message : 'Upload failed') }
    finally { setUploadBusy(false) }
  }

  // Live preview. Debounce avoids launching a Python process per slider tick.
  useEffect(() => {
    if (!project) return
    const controller = new AbortController()
    setPreviewBusy(true)
    const timer = window.setTimeout(async () => {
      try {
        const result = await jsonOrError<{ preview_url: string }>(await fetch(
          `/api/projects/${project.project_id}/preview`, {
            method: 'POST', headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify(settings), signal: controller.signal,
          }))
        if (!controller.signal.aborted) { setPreviewUrl(result.preview_url); setError('') }
      } catch (err) {
        if (!controller.signal.aborted) setError(err instanceof Error ? err.message : 'Preview failed')
      } finally { if (!controller.signal.aborted) setPreviewBusy(false) }
    }, 550)
    return () => { window.clearTimeout(timer); controller.abort() }
  }, [project, settings])

  async function saveTarget() {
    if (!project) return
    setSaveBusy(true); setError('')
    try {
      const result = await jsonOrError<Target>(await fetch(
        `/api/projects/${project.project_id}/targets`, {
          method: 'POST', headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ name: targetName, settings }),
        }))
      // Save endpoint returns URLs/id; list endpoint additionally returns name/settings.
      setTargets(await jsonOrError<Target[]>(await fetch(`/api/projects/${project.project_id}/targets`)))
      setSelectedTargetId(result.target_id)
    } catch (err) { setError(err instanceof Error ? err.message : 'Save failed') }
    finally { setSaveBusy(false) }
  }

  async function detectOCR() {
    if (!project) return
    setShowOCR(true); setOcrBusy(true); setError(''); setOcrMessage('')
    setOcrCandidates([]); setSelectedBoxes([]); setOcrPreviewUrl(null)
    try {
      const result = await jsonOrError<{ preview_url: string; candidates: Candidate[] }>(await fetch(
        `/api/projects/${project.project_id}/detect-text`, {
          method: 'POST', headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ settings, mode: 'both', language: 'eng', scale: 1 }),
        }))
      setOcrCandidates(result.candidates)
      setOcrPreviewUrl(result.preview_url)
      setTranscripts(Object.fromEntries(result.candidates.map(c => [c.id, c.text])))
      setOcrMessage(`${result.candidates.length} candidate regions found. Select boxes to replace.`)
    } catch (err) {
      setShowOCR(false)
      setError(err instanceof Error ? err.message : 'OCR failed')
    } finally { setOcrBusy(false) }
  }

  function toggleCandidate(candidate: Candidate) {
    setSelectedBoxes(prev => prev.includes(candidate.id)
      ? prev.filter(id => id !== candidate.id)
      : [...prev.filter(id => !ocrCandidates.some(c => c.id === id && overlap(c.box, candidate.box))), candidate.id])
  }
  function selectConfident() {
    const eligible = [...ocrCandidates].filter(c => c.text.trim() && c.confidence >= confidenceThreshold)
      .sort((a, b) => b.confidence - a.confidence)
    const chosen: Candidate[] = []
    for (const c of eligible) if (!chosen.some(other => overlap(other.box, c.box))) chosen.push(c)
    setSelectedBoxes(chosen.map(c => c.id))
  }
  function applySelectedText() {
    const chosen = ocrCandidates.filter(c => selectedBoxes.includes(c.id))
    const replacements: TextReplacement[] = chosen.map(c => ({
      box: c.box,
      text: (transcripts[c.id] ?? '').trim(),
      text_color: settings.ink,
    }))
    if (!replacements.length) { setError('Select at least one text region'); return }
    if (replacements.some(r => !r.text)) {
      setError('Enter a transcription for each selected region before applying.'); return
    }
    setSettings(s => ({ ...s, text_replacements: replacements }))
    setShowOCR(false); setOcrCandidates([]); setSelectedBoxes([])
    setOcrMessage(`${replacements.length} replacement(s) applied to the live target. Save to preserve this version.`)
    setError('')
    setStage('prepare')
  }

  async function startOptimization() {
    if (!project || !selectedTargetId) return
    if (!validDesignInputs) {
      setError('Enter valid surface dimensions, ray samples, and screen distance (0.25–10 m).')
      return
    }
    setError(''); setRunBusy(true)
    try {
      const data = await jsonOrError<{ run_id: string }>(await fetch(
        `/api/projects/${project.project_id}/runs`, {
          method: 'POST', headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({
            target_id: selectedTargetId,
            columns: Number(columns), rows: Number(rows), rays: Number(rays),
            distance_m: Number(distance),
          }),
        }))
      const result = await jsonOrError<Run>(await fetch(`/api/projects/${project.project_id}/runs/${data.run_id}`))
      setRun(result)
      setStage('design')
    } catch (err) { setError(err instanceof Error ? err.message : 'Unable to start run') }
    finally { setRunBusy(false) }
  }

  useEffect(() => {
    if (!project || !run || !['queued', 'running'].includes(run.status)) return
    const timer = window.setInterval(async () => {
      try {
        const next = await jsonOrError<Run>(await fetch(`/api/projects/${project.project_id}/runs/${run.id}`))
        setRun(next)
        if (!['queued', 'running'].includes(next.status)) {
          setRuns(await jsonOrError<Run[]>(await fetch(`/api/projects/${project.project_id}/runs`)))
        }
      } catch (err) { setError(err instanceof Error ? err.message : 'Run status failed') }
    }, 1800)
    return () => window.clearInterval(timer)
  }, [project, run?.id, run?.status])

  // A previously optimized mesh can be re-raytraced to produce clean Update C
  // images, without another C++ optimization run.
  async function renderExistingProjection() {
    if (!project || !run || run.status !== 'complete') return
    setError('')
    try {
      await jsonOrError<{ projection_status: string }>(await fetch(
        `/api/projects/${project.project_id}/runs/${run.id}/render-projection`,
        { method: 'POST' }
      ))
      setRun(current => current?.id === run.id
        ? { ...current, projection_status: 'rendering', projection_error: undefined }
        : current)
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Unable to render projection')
    }
  }

  useEffect(() => {
    if (!project || !run || run.projection_status !== 'rendering') return
    const timer = window.setInterval(async () => {
      try {
        const next = await jsonOrError<Run>(await fetch(
          `/api/projects/${project.project_id}/runs/${run.id}`))
        setRun(next)
      } catch (err) {
        setError(err instanceof Error ? err.message : 'Projection status unavailable')
      }
    }, 1800)
    return () => window.clearInterval(timer)
  }, [project?.project_id, run?.id, run?.projection_status])

  // Experimental second stage: it creates a separate candidate mesh and
  // accepts it only after independent ray-trace quality validation.
  useEffect(() => {
    if (!project || !run || run.status !== 'complete') {
      setRefinement({ status: 'not_started' })
      return
    }
    let active = true
    let timer: ReturnType<typeof setTimeout> | undefined
    const base = `/api/projects/${project.project_id}/runs/${run.id}/refinement`
    async function poll() {
      try {
        const state = await jsonOrError<Refinement>(await fetch(base))
        if (!active) return
        setRefinement(state)
        if (state.status === 'queued' || state.status === 'running') {
          timer = setTimeout(() => void poll(), 2000)
        }
      } catch (err) {
        if (active) setError(err instanceof Error ? err.message : String(err))
      }
    }
    void poll()
    return () => { active = false; if (timer) clearTimeout(timer) }
  }, [project?.project_id, run?.id, run?.status, refineBusy])

  async function refineSurface() {
    if (!project || !run || run.status !== 'complete' || refineBusy) return
    setRefineBusy(true)
    setError('')
    try {
      await jsonOrError(await fetch(
        `/api/projects/${project.project_id}/runs/${run.id}/refinement`, {
          method: 'POST', headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({
            iterations: Number(refinementIterations),
            learning_rate: Number(refinementStartRate),
            early_stop_patience: Number(refinementPatience),
            min_height_step_um: Number(refinementMinStepUm),
            max_delta_um: Number(refinementMaxUm),
            correction_mode: correctionMode,
            samples_per_face: refinementSamples,
            face_samples: 0,
            detector_pixels: 256,
            edge_weight: Number(refinementEdgeWeight),
            training_sigma: 0,
          }),
        }))
      setRefinement({ status: 'queued', progress_percent: 0 })
      setMeshVariant('original')
      setVariantRefresh(n => n+1)
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Unable to start refinement')
    } finally { setRefineBusy(false) }
  }

  async function cancelRefinement() {
    if (!project || !run) return
    try {
      await jsonOrError(await fetch(
        `/api/projects/${project.project_id}/runs/${run.id}/refinement/cancel`, { method: 'POST' }))
    } catch (err) { setError(err instanceof Error ? err.message : 'Unable to cancel refinement') }
  }

  async function cancelOptimization() {
    if (!project || !run) return
    try {
      await jsonOrError<{ cancel_requested: boolean }>(await fetch(
        `/api/projects/${project.project_id}/runs/${run.id}/cancel`, { method: 'POST' }))
    } catch (err) { setError(err instanceof Error ? err.message : 'Cancel failed') }
  }

  const assetUrl = (name: string) => project && run
    ? `/api/projects/${project.project_id}/runs/${run.id}/assets/${name}` : '#'

  const variantAssetUrl = (vid: string, name: string) => project && run
    ? `/api/projects/${project.project_id}/runs/${run.id}/variants/${vid}/assets/${name}` : '#'

  async function preferVariant(vid: string) {
    if (!project || !run) return
    setVariantBusy(true)
    try {
      await jsonOrError(await fetch(`/api/projects/${project.project_id}/runs/${run.id}/preferred-variant`, {
        method:'POST', headers:{'Content-Type':'application/json'},body:JSON.stringify({variant_id:vid})
      }))
      setVariantRefresh(n => n+1)
    } catch(err) {setError(err instanceof Error ? err.message : 'Unable to save preferred variant')}
    finally {setVariantBusy(false)}
  }

  async function renderCandidate(vid: string) {
    if (!project || !run || variantBusy) return
    setVariantBusy(true)
    try {
      await jsonOrError(await fetch(`/api/projects/${project.project_id}/runs/${run.id}/variants/${vid}/render`, {method:'POST'}))
      setVariantRefresh(n => n+1)
    } catch(err) {setError(err instanceof Error ? err.message : 'Unable to render candidate')}
    finally {setVariantBusy(false)}
  }


  return <div className="shell">
    <header className="topbar">
      <div className="brand"><span className="brand-mark">✦</span><span>RUNE STUDIO</span><small>v0.5 / LOCAL</small></div>
      <span className={`status ${connected ? 'online' : ''}`}><span className="status-dot" /> API {connected ? 'ONLINE' : 'OFFLINE'}</span>
    </header>
    <nav className="steps" aria-label="Workflow">
      {(['prepare', 'design', 'inspect'] as const).map(name =>
        <button key={name} type="button" className={`step step-button ${stage === name ? 'active' : ''}`}
          onClick={() => setStage(name)}>{name.toUpperCase()}</button>)}
    </nav>
    <div className={`workspace ${stage === 'prepare' ? '' : 'workspace-full'}`}>
      {stage === 'prepare' && <aside className="sidebar">
        <div className="panel-heading"><span>SOURCE IMAGE</span><span className="muted">PNG · JPG · WEBP</span></div>
        <input ref={fileRef} className="hidden-file" type="file" accept="image/png,image/jpeg,image/webp"
          onChange={e => { void upload(e.target.files?.[0]); e.target.value = '' }} />
        <button className="upload-button" disabled={uploadBusy} onClick={() => fileRef.current?.click()}>
          {uploadBusy ? 'UPLOADING…' : project ? '↺ NEW IMAGE / PROJECT' : '+ UPLOAD IMAGE'}
        </button>
        {filename && <p className="filename" title={filename}>{filename}</p>}
          <div className="panel-heading section-heading">
            <span>PREPROCESS</span>
            <div className="prepare-heading-actions">
              <span className="muted">LIVE</span>
              <button type="button" className="reset-prep-button" onClick={resetPrepareSettings}
                title="Restore all preprocessing controls to their defaults (saved targets are unchanged)">
                ↺ RESET
              </button>
            </div>
          </div>
          <div className="controls">
            <div className="group-label">COMPOSITION</div>
            <label className="select-control"><span>Fit mode</span><select value={settings.fit}
              onChange={e => change('fit', e.target.value as Settings['fit'])}>
              <option value="contain">Contain (original aspect)</option>
              <option value="cover">Cover (crop edges)</option>
              <option value="stretch">Stretch</option>
            </select></label>
            <Toggle label="Auto crop" checked={settings.auto_crop} onChange={v => change('auto_crop', v)} />
            <Toggle label="Invert image" checked={settings.invert} onChange={v => change('invert', v)} />
            <div className="group-label">TONE & DETAIL</div>
            <Slider label="Contrast" value={settings.contrast} min={0.5} max={2.5} step={0.05} unit="×" onChange={v => change('contrast', v)} />
            <Slider label="Brightness" value={settings.brightness} min={0.5} max={2} step={0.05} unit="×" onChange={v => change('brightness', v)} />
            <Slider label="Gamma" value={settings.gamma} min={0.5} max={2.5} step={0.05} onChange={v => change('gamma', v)} />
            <label className="select-control"><span>Tone mapping</span><select value={settings.tone_map}
              onChange={e => change('tone_map', e.target.value as Settings['tone_map'])}>
              <option value="none">Off</option><option value="autocontrast">Autocontrast</option><option value="equalize">Equalize</option>
            </select></label>
            <Slider label="Sharpen" value={settings.sharpen} min={0} max={1.5} step={0.05} onChange={v => change('sharpen', v)} />
            <div className="group-label">LINE-ART PROTECTION</div>
            <Toggle label="Preserve line art" checked={settings.line_art_preserve} onChange={v => change('line_art_preserve', v)} />
            {settings.line_art_preserve && <>
              <Slider label="Cleaning strength" value={settings.line_art_strength} min={0} max={1} step={0.05} onChange={v => change('line_art_strength', v)} />
              <Slider label="Paper radius" value={settings.line_art_radius_mm} min={0.5} max={3} step={0.1} unit=" mm" onChange={v => change('line_art_radius_mm', v)} />
            </>}
            <div className="group-label">FEATURE GEOMETRY</div>
            <Toggle label="Adaptive stroke thickening" checked={settings.adaptive_stroke_mm !== null}
              onChange={v => change('adaptive_stroke_mm', v ? 0.4 : null)} />
            {settings.adaptive_stroke_mm !== null && <Slider label="Minimum stroke" value={settings.adaptive_stroke_mm}
              min={0.1} max={2} step={0.1} unit=" mm" onChange={v => change('adaptive_stroke_mm', v)} />}
            <Toggle label="Remove tiny marks" checked={settings.simplify_min_feature_mm !== null}
              onChange={v => change('simplify_min_feature_mm', v ? 0.5 : null)} />
            {settings.simplify_min_feature_mm !== null && <Slider label="Minimum feature" value={settings.simplify_min_feature_mm}
              min={0.1} max={2} step={0.1} unit=" mm" onChange={v => change('simplify_min_feature_mm', v)} />}
            <label className="select-control"><span>Ink polarity</span><select value={settings.ink}
              onChange={e => change('ink', e.target.value as Settings['ink'])}>
              <option value="dark">Dark strokes</option><option value="bright">Bright strokes</option>
            </select></label>
            {ENABLE_OCR_UI && <>
              <div className="group-label">TEXT RECOGNITION</div>
              <Toggle label="Show OCR candidates" checked={showOCR} onChange={v => {
                if (v) void detectOCR(); else setShowOCR(false)
              }} />
              <div className="microcopy">OCR only runs when toggled on. The image remains unchanged until you apply selections.</div>
            </>}
          </div>
      </aside>}

      <main className="mainpanel">
        {stage === 'prepare' && <>
          <div className="panel-heading"><span>TARGET LAB // LIVE PREVIEW</span><span className="muted">512 × 512 DENSITY</span></div>
          {!project ? <div className="empty-state" onDragOver={e => e.preventDefault()}
            onDrop={e => { e.preventDefault(); void upload(e.dataTransfer.files?.[0]) }}>
            <div className="empty-glyph">◇</div><h2>INSERT SOURCE IMAGE</h2>
            <p>Drop an image here or use the upload control.</p>
            <p className="subtle">Your original is retained. Every enhancement is optional.</p>
          </div> : <>
            <div className="preview-grid">
              <section className="image-card"><div className="image-label">ORIGINAL</div>
                <div className="image-stage"><img src={project.original_url} alt="Original uploaded image" /></div>
              </section>
              <section className="image-card"><div className="image-label">PROCESSED TARGET
                {(previewBusy || (ENABLE_OCR_UI && ocrBusy)) && <span className="loading">UPDATING…</span>}
              </div>
                <div className="image-stage">
                  <div className="preview-frame">
                    {(ENABLE_OCR_UI && showOCR ? ocrPreviewUrl : previewUrl)
                      ? <img src={(ENABLE_OCR_UI && showOCR ? ocrPreviewUrl : previewUrl) ?? ''} alt="Live target preview" />
                      : <div className="frame-placeholder">GENERATING PREVIEW…</div>}
                    {ENABLE_OCR_UI && showOCR && !ocrBusy && <div className="ocr-overlay">
                      {ocrCandidates.map(c => <button key={c.id} type="button"
                        className={`ocr-box ${selectedBoxes.includes(c.id) ? 'selected' : ''} ${c.source === 'heuristic' ? 'unreadable' : ''}`}
                        aria-label={`Select region ${c.text || 'unreadable'}, confidence ${c.confidence.toFixed(0)}%`}
                        title={`${c.text || 'Text-like region: transcription needed'} — ${c.confidence.toFixed(1)}%`}
                        style={{ left: `${c.box[0] * 100}%`, top: `${c.box[1] * 100}%`,
                          width: `${(c.box[2] - c.box[0]) * 100}%`, height: `${(c.box[3] - c.box[1]) * 100}%`,
                          borderColor: color(c.confidence), zIndex: c.source === 'ocr' ? 3 : 2 }}
                        onClick={() => toggleCandidate(c)} />)}
                    </div>}
                  </div>
                </div>
              </section>
            </div>
            {ENABLE_OCR_UI && showOCR && <section className="ocr-panel">
              <div className="panel-heading"><span>OCR // SELECT REGIONS</span><span className="muted">{ocrCandidates.length} candidates</span></div>
              <p className="microcopy">Click rectangles to include them. Colors reflect OCR confidence, not guaranteed accuracy. Unreadable boxes require a typed transcription.</p>
              <div className="confidence-legend"><span>0% LOW</span><div className="confidence-bar" /><span>100% HIGH</span></div>
              <Slider label="Quick-select confidence" value={confidenceThreshold} min={0} max={100} step={5} unit="%" onChange={setConfidenceThreshold} />
              <div className="tool-row">
                <button className="mini-button" disabled={!ocrCandidates.length} onClick={selectConfident}>SELECT ≥ {confidenceThreshold}%</button>
                <button className="mini-button" onClick={() => setSelectedBoxes([])}>CLEAR</button>
                <span className="microcopy">{selectedBoxes.length} selected</span>
              </div>
              {ocrMessage && <p className="microcopy">{ocrMessage}</p>}
              <div className="ocr-regions">
                {ocrCandidates.filter(c => selectedBoxes.includes(c.id)).map(c =>
                  <div key={c.id} className="ocr-transcription">
                    <span style={{ color: color(c.confidence) }}>● {c.confidence.toFixed(0)}% · {c.source.toUpperCase()}</span>
                    <input aria-label={`Text for region ${c.id}`} value={transcripts[c.id] ?? ''}
                      placeholder="Type verified transcription…" onChange={e => setTranscripts(t => ({ ...t, [c.id]: e.target.value }))} />
                    <button className="mini-button" onClick={() => toggleCandidate(c)} type="button">REMOVE</button>
                  </div>)}
              </div>
              <button className="primary" disabled={!selectedBoxes.length || ocrBusy} onClick={applySelectedText}>
                APPLY SELECTED TEXT ({selectedBoxes.length})
              </button>
            </section>}
            {ENABLE_OCR_UI && !!settings.text_replacements.length && <div className="saved-message">
              {settings.text_replacements.length} replacement(s) in current target.
              <button className="mini-button" onClick={() => change('text_replacements', [])}>REMOVE ALL REPLACEMENTS</button>
            </div>}
            {ENABLE_OCR_UI && !showOCR && ocrMessage && <div className="saved-message">{ocrMessage}</div>}
            <div className="hint">Pixel-inspired controls, sharp image previews. All enhancements are optional; the original image and saved versions are retained.</div>
          </>}
          <section className="save-panel">
            <div><div className="group-label">SAVE PREPARED TARGET</div>
              <p>Save your processed PNG, preprocessing settings, and density grid.</p></div>
            <div className="save-actions">
              <input aria-label="Saved target name" placeholder="Target version name" value={targetName}
                maxLength={100} onChange={e => setTargetName(e.target.value)} />
              <button className="primary" disabled={!project || saveBusy || !targetName.trim()} onClick={() => void saveTarget()}>
                {saveBusy ? 'SAVING…' : 'SAVE TARGET VERSION'}
              </button>
            </div>
          </section>
          {selectedTarget && <div className="saved-message"><strong>✓ TARGET SELECTED</strong>
            <span>{selectedTarget.name}</span>
            <button className="mini-button" onClick={() => setStage('design')}>GO TO DESIGN →</button>
          </div>}
          <section className="history-section">
            <div className="panel-heading"><span>SAVED TARGET VERSIONS</span><span className="muted">{targets.length} stored</span></div>
            {!targets.length && <p className="microcopy">Saved versions of this project's image will appear here.</p>}
            <div className="history-grid">{targets.map(t => <article className="history-card" key={t.target_id}>
              <img src={t.preview_url} alt={t.name} />
              <div className="history-details"><strong>{t.name}</strong><small>{dateLabel(t.created_at)}</small>
                <div className="tool-row">
                  <button className="mini-button" onClick={() => {
                    // Preserve saved OCR versions but do not reapply hidden text edits
                    // while the experimental OCR UI is disabled.
                    setSettings({ ...DEFAULTS, ...t.settings,
                      text_replacements: ENABLE_OCR_UI ? (t.settings.text_replacements ?? []) : [] })
                    setShowOCR(false)
                    setOcrCandidates([])
                    setSelectedBoxes([])
                    setTargetName(t.name + ' — revision')
                  }}>
                    RESTORE SETTINGS
                  </button>
                  <button className="mini-button" onClick={() => { setSelectedTargetId(t.target_id); setStage('design') }}>
                    DESIGN →
                  </button>
                </div>
              </div>
            </article>)}</div>
          </section>
        </>}

        {stage === 'design' && <>
          <div className="panel-heading"><span>DESIGN // OPTICAL SOLVER</span><span className="muted">C++ / CERES / OT</span></div>
          <div className="design-grid">
            <section className="design-panel"><div className="group-label">SAVED TARGET</div>
              {!targets.length && <p>Save a prepared target in the Prepare stage first.</p>}
              <select value={selectedTargetId ?? ''} onChange={e => setSelectedTargetId(e.target.value || null)}>
                <option value="">SELECT SAVED TARGET</option>
                {targets.map(t => <option key={t.target_id} value={t.target_id}>{t.name} — {dateLabel(t.created_at)}</option>)}
              </select>
              {selectedTarget && <img className="design-target-preview" src={selectedTarget.preview_url} alt={selectedTarget.name} />}
              <p className="microcopy">The optimizer reads this saved version's density.txt—not unsaved slider changes.</p>
            </section>
            <section className="design-panel"><div className="group-label">RESOLUTION & RAY TRACE</div>
              <label className="number-control">Surface columns<input type="number" min={16} max={1024}
                value={columns} aria-invalid={!validInteger(columns, 16, 1024)}
                onChange={e => setColumns(e.target.value)}
                onBlur={() => { if (validInteger(columns, 16, 1024)) setColumns(String(Number(columns))) }} /></label>
              <label className="number-control">Surface rows<input type="number" min={16} max={1024}
                value={rows} aria-invalid={!validInteger(rows, 16, 1024)}
                onChange={e => setRows(e.target.value)}
                onBlur={() => { if (validInteger(rows, 16, 1024)) setRows(String(Number(rows))) }} /></label>
              <label className="number-control">Ray samples (baseline ≥10M)<input type="number" min={10000000} max={1000000000} step={1}
                value={rays} aria-invalid={!validInteger(rays, 10000000, 1000000000)}
                onChange={e => setRays(e.target.value)}
                onBlur={() => { if (validInteger(rays, 10000000, 1000000000)) setRays(String(Number(rays))) }} /></label>
              <label className="number-control">Screen distance (m)<input type="number" min={0.25} max={10} step={0.05}
                value={distance} aria-invalid={!validDistance}
                onChange={e => setDistance(e.target.value)}
                onBlur={() => { if (validDistance) setDistance(String(Number(distance))) }} /></label>
              <p className="microcopy">Measured from the flat glass entrance face to the projection screen. Changing this creates a <strong>new optimized surface</strong>; it is not a visual zoom.</p>
              {!validDesignInputs && <p className="field-warning">Enter valid surface dimensions, ray count and screen distance (0.25–10 m).</p>}
              <p className="microcopy">The existing image optimizer uses 10 Ceres passes, fused silica, and a 3 mm backing. 128 × 176 is a quick draft; 256 × 352 is a tested higher-detail option. Resolutions up to 1024 × 1024 can require substantial memory and computation. Ray samples control the render, not the surface optimization. The baseline uses at least 10 million rays and no Gaussian smoothing.</p>
              {(Number(columns) * Number(rows) > 350000 || Number(rays) >= 100000000) && <p className="field-warning">HIGH-COST CONFIGURATION: large surface meshes may need substantial RAM; 100M–1B ray renders can run for a long time. Start with a smaller test before increasing.</p>}
              <button className="primary" disabled={!selectedTargetId || !validDesignInputs || runBusy || ['queued','running'].includes(run?.status ?? '')}
                onClick={() => void startOptimization()}>
                {runBusy ? 'LAUNCHING…' : '▶ GENERATE SURFACE'}
              </button>
            </section>
          </div>
          <section className="run-panel">
            <div className="panel-heading"><span>RUN STATUS</span><span className="muted">{run?.status.toUpperCase() ?? 'IDLE'}</span></div>
            {run && <>
              <p className="microcopy">{run.stage}</p>
              {run.error && <p className="error">{run.error}</p>}
              <pre className="run-log">{run.log || 'Waiting for the numerical engine…'}</pre>
              {['queued','running'].includes(run.status) && <button className="mini-button" onClick={() => void cancelOptimization()}>CANCEL RUN</button>}
              {run.status === 'complete' && <div className="tool-row">
                <button className="primary" onClick={() => { setMeshVariant('original'); setStage('inspect') }}>INSPECT ORIGINAL RESULT →</button>
                {refinement.status === 'complete' && variantCatalog.variants.some(v => v.id === 'latest' && v.has_geometry) && <button className="primary"
                  onClick={() => { setMeshVariant('latest'); setStage('inspect') }}>INSPECT LATEST REFINEMENT →</button>}
              </div>}
              {run.status === 'complete' && <section className="design-panel" style={{ marginTop: 16 }}>
                <div className="group-label">RENDERING-GUIDED REFINEMENT / EXPERIMENTAL</div>
                <p className="microcopy">Optional second stage. A 256×256 detector, zero training Gaussian blur, and all surface triangles refine the projected image. Full-vertex corrections are available. Adaptive steps with backtracking adjust learning rate to find measurable improvement, stopping on sustained low progress. Independent 1M → 5M → 10M ray comparisons now assess an edge-first optical quality index, with five independent 10M-ray seed pairs. Your original surface is never overwritten.</p>
                {['not_started','complete','failed','cancelled','interrupted'].includes(refinement.status) && <>
                  <div className="tool-row" style={{ alignItems: 'end', flexWrap: 'wrap', gap: 12 }}>
                    <label className="number-control">Correction detail
                      <select value={correctionMode} onChange={e => setCorrectionMode(e.target.value as 'coarse' | 'fine' | 'full')}>
                        <option value="coarse">COARSE (32×44)</option>
                        <option value="fine">FINE (HALF VERTEX GRID)</option>
                        <option value="full">FULL (EACH VERTEX)</option>
                      </select>
                    </label>
                    <label className="number-control">Samples per triangle
                      <select value={refinementSamples} onChange={e => setRefinementSamples(Number(e.target.value) as 4 | 9 | 16)}>
                        <option value={4}>4</option><option value={9}>9</option><option value={16}>16</option>
                      </select>
                    </label>
                    <label className="number-control">Max height correction (µm)
                      <input type="number" min="0.25" max="30" step="0.5" value={refinementMaxUm}
                        onChange={e => setRefinementMaxUm(e.target.value)}/>
                    </label>
                    <label className="number-control">Edge weight
                      <input type="number" min="0" max="10" step="0.1" value={refinementEdgeWeight}
                        onChange={e => setRefinementEdgeWeight(e.target.value)}/>
                    </label>
                    <label className="number-control">Max iterations
                      <input type="number" min="5" max="500" step="1" value={refinementIterations}
                        onChange={e => setRefinementIterations(e.target.value)}/>
                    </label>
                    <label className="number-control">Initial learning rate
                      <input type="number" min="0.0000001" max="0.5" step="any" value={refinementStartRate}
                        onChange={e => setRefinementStartRate(e.target.value)}/>
                    </label>
                    <label className="number-control">Early-stop patience
                      <input type="number" min="1" max="100" step="1" value={refinementPatience}
                        onChange={e => setRefinementPatience(e.target.value)}/>
                    </label>
                    <label className="number-control">Min height step (µm)
                      <input type="number" min="0" max="1" step="any" value={refinementMinStepUm}
                        onChange={e => setRefinementMinStepUm(e.target.value)}/>
                    </label>
                  </div>
                  <p className="microcopy">The learning rate is an initial proposal, not a fixed step: the solver tries smaller steps when needed. It stops after the patience limit of negligible loss/height improvement or when the iteration budget is reached. Higher budgets can take substantially longer.</p>
                  <p className="microcopy">Starting another refinement archives the previous experiment under refinement_history; original OT/Ceres files stay untouched.</p>
                  <p className="microcopy">ALL TRIANGLES · 256×256 TRAINING DETECTOR · 0 PX GAUSSIAN BLUR · 10 µm DEFAULT LIMIT · EDGE WEIGHT 1.0. Four-pixel bilinear splatting is a differentiable numerical detector estimate, not physical blur. The finer modes and 9–16 samples/triangle can require significant CPU time and memory.</p>
                  {2 * (run.columns - 1) * (run.rows - 1) * refinementSamples > 3000000 &&
                    <p className="field-warning">This mesh and ray density would exceed the 3M training-sample safety cap. Try 4 samples per triangle or a smaller surface.</p>}
                  <button type="button" className="mini-button" disabled={refineBusy || run.columns * run.rows > 400000 ||
                      2 * (run.columns-1)*(run.rows-1)*refinementSamples > 3000000 ||
                      !/^\d+$/.test(refinementIterations) || Number(refinementIterations) < 5 || Number(refinementIterations) > 500 ||
                      !Number.isFinite(Number(refinementMaxUm)) || Number(refinementMaxUm)<0.25 || Number(refinementMaxUm)>30 ||
                      !Number.isFinite(Number(refinementEdgeWeight)) || Number(refinementEdgeWeight)<0 || Number(refinementEdgeWeight)>10 ||
                      !Number.isFinite(Number(refinementStartRate)) || Number(refinementStartRate)<0.0000001 || Number(refinementStartRate)>0.5 ||
                      !/^\d+$/.test(refinementPatience) || Number(refinementPatience)<1 || Number(refinementPatience)>100 ||
                      !Number.isFinite(Number(refinementMinStepUm)) || Number(refinementMinStepUm)<0 || Number(refinementMinStepUm)>1}
                    onClick={() => void refineSurface()}>{refineBusy ? 'STARTING…' : (refinement.status === 'not_started' ? 'REFINE SURFACE (EXPERIMENTAL)' : 'RUN NEW REFINEMENT EXPERIMENT')}</button>
                </>}
                {run.columns * run.rows > 400000 && <p className="field-warning">Experimental refinement currently supports up to 400,000 surface vertices. The original Ceres optimizer still supports 1,024 × 1,024.</p>}
                {['queued','running'].includes(refinement.status) && <>
                  <p className="microcopy">REFINEMENT: {refinement.status.toUpperCase()} · {(refinement.progress_percent ?? 0).toFixed(1)}%</p>
                  <button type="button" className="mini-button" onClick={() => void cancelRefinement()}>CANCEL REFINEMENT</button>
                  <pre className="run-log">{refinement.log?.slice(-2000) || 'Preparing differentiable rendering…'}</pre>
                </>}
                {refinement.status === 'complete' && <>
                  <p className="microcopy">Refinement completed: <strong>{refinement.accepted ? 'CONFIRMED UNDER CURRENT / HISTORICAL VALIDATION' : refinement.report?.validation?.checks.length ? 'MEASURED · VIEWABLE IN INSPECT' : 'TRAINING STALLED · CANDIDATE SAVED'}</strong>. The original OT/Ceres geometry is never overwritten. The full candidate-history viewer is scheduled for Update 3.</p>
                  {refinement.accepted && <p className="microcopy"><strong>A refined surface is available.</strong> Use INSPECT REFINED RESULT above, or switch to RENDERING-GUIDED SURFACE inside Inspect. INSPECT ORIGINAL RESULT always shows the first OT/Ceres surface.</p>}
                  <QualitySummary quality={refinement.report?.quality} historicalAccepted={refinement.accepted} />
                  {refinement.report?.training_evaluation_alignment && <p className="microcopy">Training-vs-validation direction: {refinement.report.training_evaluation_alignment.directions_agree == null ? 'not evaluated' : refinement.report.training_evaluation_alignment.directions_agree ? 'AGREED' : 'DISAGREED'}. Training and evaluation objectives are related but intentionally not identical.</p>}
                  {refinement.report?.convergence && <p className="microcopy">
                    Training loss: {refinement.report.convergence.initial_loss.toPrecision(8)} → {refinement.report.convergence.best_loss.toPrecision(8)};
                    correction variables: {refinement.report.convergence.correction_parameters.toLocaleString()};
                    largest final height shift: {refinement.report.convergence.max_absolute_correction_um.toFixed(4)} µm.
                  </p>}
                  {refinement.report?.convergence?.stopping_reason && <p className="microcopy">
                    Stopped: {refinement.report.convergence.stopping_reason.replaceAll('_', ' ')};
                    accepted steps: {refinement.report.convergence.accepted_steps};
                    declined steps: {refinement.report.convergence.declined_steps};
                    attempted iterations: {refinement.report.convergence.attempted_iterations}.
                  </p>}
                  {refinement.report?.validation && <>
                    <div className="group-label">INDEPENDENT CONVERGENCE / UNSMOOTHED</div>
                    <pre className="run-log">{refinement.report.validation.checks.map(check =>
                      `${(check.rays / 1_000_000).toLocaleString()}M rays · seed ${check.seed} · detail Δ ${check.delta.detail >= 0 ? '+' : ''}${check.delta.detail.toFixed(5)} · raw Δ ${check.delta.raw >= 0 ? '+' : ''}${check.delta.raw.toFixed(5)} · capture Δ ${(100 * check.delta.capture).toFixed(2)} pp`
                    ).join('\n')}</pre>
                    <p className="microcopy">Evaluation compares matched original/refined ray samples at 1M and 5M, then five independent paired 10M-ray seeds. The provisional 45/30/15/10 index separates measured effect from confidence. The final images are rendered separately at 10M unsmoothed rays.</p>
                  </>}
                </>}
                {refinement.error && <p className="field-warning">{refinement.error}</p>}
              </section>}
            </>}
          </section>
          {runs.length > 0 && <section className="history-section"><div className="panel-heading"><span>PAST OPTIMIZATION RUNS</span></div>
            <div className="run-list">{runs.map(r => <button key={r.id} className="mini-button"
              onClick={() => setRun(r)}>{dateLabel(r.created_at)} · {r.columns}×{r.rows} · {(r.distance_m ?? 1.5).toFixed(2)}m · {r.status.toUpperCase()}</button>)}</div>
          </section>}
        </>}

        {stage === 'inspect' && <>
          <div className="panel-heading"><span>INSPECT // OPTICAL GEOMETRY</span><span className="muted">3D MESH VIEWER</span></div>
          {run?.status === 'complete' ? <div className="inspect-panel">
            <section className="variant-panel" aria-label="Surface variants">
              <div className="group-label">SURFACE VARIANTS · {variantCatalog.variants.length} RECORDED REFINEMENT ATTEMPTS</div>
              <label className="number-control">Viewing surface
                <select value={meshVariant} onChange={e => {setMeshVariant(e.target.value);setCompareVariant(false)}}>
                  <option value="original">Original OT/Ceres surface</option>
                  {variantCatalog.variants.filter(v => v.has_geometry).map(v =>
                    <option key={v.id} value={v.id}>
                      {refinementName(v)} · {v.created_at ? dateLabel(v.created_at) : v.id.slice(0,8)} · {v.is_latest ? 'Latest' : 'Archived'} · {v.report?.quality?.classification?.replaceAll('_',' ') ?? 'Not evaluated'}
                    </option>)}
                </select>
              </label>
              <strong>VIEWING: {meshVariant === 'original' ? 'ORIGINAL OT/CERES SURFACE' : selectedVariant ? `${refinementName(selectedVariant).toUpperCase()} · ${selectedVariant.is_latest ? 'LATEST' : 'ARCHIVED'}${selectedVariant.created_at ? ` · ${dateLabel(selectedVariant.created_at)}` : ''}` : 'LOADING REFINEMENT'}</strong>
              {selectedVariant && <>
                <p className="microcopy">Optical assessment: <strong>{selectedVariant.report?.quality?.classification?.replaceAll('_',' ').toUpperCase() ?? 'NOT EVALUATED'}</strong>. This is a numerical assessment, not a verdict on visual readability. {selectedVariant.accepted_historical ? 'This experiment passed its original validation criteria.' : 'This experiment remains inspectable regardless of its score.'}</p>
                <QualitySummary quality={selectedVariant.report?.quality} historicalAccepted={selectedVariant.accepted_historical}/>
                {selectedVariant.report?.convergence && <p className="microcopy">Training loss {selectedVariant.report.convergence.initial_loss.toPrecision(5)} → {selectedVariant.report.convergence.best_loss.toPrecision(5)} · maximum height correction {selectedVariant.report.convergence.max_absolute_correction_um.toFixed(4)} µm</p>}
              </>}
              <p className="microcopy">Preferred surface: <strong>{variantCatalog.preferred_variant === 'original' ? 'ORIGINAL OT/CERES' : preferredVariant ? `${refinementName(preferredVariant).toUpperCase()} · ${preferredVariant.is_latest ? 'LATEST' : 'ARCHIVED'}` : 'LOADING REFINEMENT'}</strong>. Changing the viewed surface does not change the preferred selection.</p>
              <div className="tool-row">
                <button type="button" className="mini-button" disabled={variantBusy || variantCatalog.preferred_variant === meshVariant} onClick={() => void preferVariant(meshVariant)}>SET AS PREFERRED</button>
                <button type="button" className="mini-button" onClick={() => setMeshVariant(variantCatalog.preferred_variant)}>VIEW PREFERRED</button>
                <button type="button" className="mini-button" onClick={() => setVariantRefresh(n => n+1)}>REFRESH HISTORY</button>
              </div>
              <p className="microcopy">The original mesh is never overwritten. All completed candidate meshes remain selectable even when training stalled or optical measurements regressed.</p>
              {variantCatalog.variants.some(v => !v.has_geometry) && <p className="microcopy">Recorded attempts without complete mesh files: {variantCatalog.variants.filter(v => !v.has_geometry).map(v => `${refinementName(v)} · ${v.created_at ? dateLabel(v.created_at) : v.id.slice(0,8)} (${v.status})`).join('; ')}. These remain recorded but cannot be viewed as 3D geometry.</p>}
            </section>
            <GlassViewer key={`${project?.project_id}-${run.id}-${meshVariant}`}
              plateUrl={selectedHasGeometry ? variantAssetUrl(meshVariant, 'refined_plate.obj') : assetUrl('optimized_plate.obj')}
              surfaceUrl={selectedHasGeometry ? variantAssetUrl(meshVariant, 'refined_surface.obj') : assetUrl('optimized_surface.obj')} />
            <div className="inspect-actions">
              <div>
                <div className="group-label">PROJECTION</div>
                <p className="microcopy">Inspect the exact saved target alongside a clean ray-traced image and optical diagnostics.</p>
                <button type="button" className="primary" aria-expanded={showProjection}
                  onClick={() => setShowProjection(current => !current)}>
                  {showProjection ? 'HIDE PROJECTED IMAGE' : 'INSPECT PROJECTED IMAGE'}
                </button>
              </div>
              <div>
                <div className="group-label">EXPORT GEOMETRY</div>
                <div className="tool-row">
                  <a className="mini-button" href={selectedHasGeometry ? variantAssetUrl(meshVariant,'refined_plate.stl') : assetUrl('optimized_plate.stl')} download>PLATE STL</a>
                  <a className="mini-button" href={selectedHasGeometry ? variantAssetUrl(meshVariant,'refined_plate.obj') : assetUrl('optimized_plate.obj')} download>PLATE OBJ</a>
                  <a className="mini-button" href={selectedHasGeometry ? variantAssetUrl(meshVariant,'refined_surface.obj') : assetUrl('optimized_surface.obj')} download>SURFACE OBJ</a>
                </div>
              </div>
            </div>
            {showProjection && selectedHasGeometry && <section className="projection-viewer" aria-label="Candidate projection comparison">
              <div className="panel-heading"><span>ORIGINAL VS. SELECTED CANDIDATE</span><span className="muted">INDEPENDENT IDEAL RAY TRACE</span></div>
              {selectedImageAvailable ? <>
                <div className="tool-row"><button type="button" className="mini-button" onClick={() => setCompareVariant(v => !v)}>{compareVariant ? 'SIDE BY SIDE' : 'LARGE CANDIDATE VIEW'}</button>
                  <button type="button" className="mini-button" disabled={variantBusy || selectedVariant?.render_status === 'running'} onClick={() => void renderCandidate(meshVariant)}>RERENDER CANDIDATE · 10M RAYS · 0 PX</button></div>
                <div className="projection-images">
                  {!compareVariant && <div className="projection-image-card"><div className="projection-image-title">PREPARED TARGET</div><img src={`/api/projects/${project?.project_id}/targets/${run.target_id}/preview`} alt="Saved target for this optimization" /></div>}
                  {!compareVariant && <div className="projection-image-card"><div className="projection-image-title">ORIGINAL BASELINE</div><img src={assetUrl('projection.png')} alt="Original OT/Ceres projected image" /></div>}
                  <div className="projection-image-card"><div className="projection-image-title">SELECTED CANDIDATE · {selectedVariant?.projection_rays ? `${(selectedVariant.projection_rays/1e6).toLocaleString()}M RAYS` : 'SAVED IMAGE'}</div><img key={`${meshVariant}-${variantRefresh}`} src={variantAssetUrl(meshVariant,'projection.png')} alt="Selected candidate projection" /></div>
                </div>
                <p className="microcopy">The original and candidate images may have different ray counts or seeds; compare visible structure, not fine-grain noise. RERENDER CANDIDATE creates a new 10M-ray, zero-Gaussian image without altering geometry.</p>
              </> : <p className="microcopy">This experiment has a saved mesh but no published projection image. Render one now without repeating surface optimization.</p>}
              {selectedVariant?.render_status === 'running' && <p className="microcopy">Rendering selected candidate… The mesh remains available.</p>}
              {selectedVariant?.render_error && <p className="field-warning">{selectedVariant.render_error}</p>}
              {!selectedImageAvailable && <button type="button" className="mini-button" disabled={variantBusy || selectedVariant?.render_status === 'running'} onClick={() => void renderCandidate(meshVariant)}>GENERATE CANDIDATE PROJECTION · 10M RAYS</button>}
            </section>}
            {showProjection && meshVariant === 'original' && project && <ProjectionViewer
              key={`${project.project_id}-${run.id}`}
              targetUrl={`/api/projects/${project.project_id}/targets/${run.target_id}/preview`}
              targetName={runTarget?.name ?? 'Saved target'}
              assetBaseUrl={`/api/projects/${project.project_id}/runs/${run.id}/assets`}
              projectionStatus={run.projection_status ?? 'pending'}
              projectionError={run.projection_error}
              updatedAt={run.updated_at}
              onRenderExisting={() => void renderExistingProjection()}
              diagnosticsBaseUrl={`/api/projects/${project.project_id}/runs/${run.id}/diagnostics`}
              distanceM={run.distance_m ?? 1.5}
            />}
          </div> : <div className="empty-state"><h2>NO COMPLETED SURFACE YET</h2>
            <p>Save a target, generate a surface, then inspect the resulting optical geometry.</p>
            <button className="primary" onClick={() => setStage('design')}>GO TO DESIGN →</button>
          </div>}
        </>}
        {error && <div className="error" role="alert">{error}</div>}
      </main>
    </div>
    <footer>RUNE STUDIO // IMAGE → LIGHT → GLASS · LOCAL DEVELOPMENT BUILD</footer>
  </div>
}
