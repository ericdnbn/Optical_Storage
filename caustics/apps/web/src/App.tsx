import { useEffect, useId, useRef, useState } from 'react'
import './App.css'
import GlassViewer from './GlassViewer'
import WorkspaceObjectViewer from './WorkspaceObjectViewer'
import SimpleProjectionPanel from './SimpleProjectionPanel'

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
type Project = {
  project_id: string; original_url: string | null; has_source: boolean; source_name?: string | null
  name?: string; created_at?: string; template_id: string
  object: {
    id: string; name: string; type: string
    dimensions_mm: { width: number; height: number; thickness: number }
    material: { id: string; name: string; grade?: string | null }
    faces: Array<{ id: string; name: string; role: string }>
  }
}
type Target = {
  target_id: string; preview_url: string; density_url: string
  name: string; created_at: string; settings: Settings
}
type Candidate = {
  id: string; box: number[]; text: string; confidence: number
  source: string
}
type NativeOptical = {requested_fraction: number; effective_fraction: number | null; gap_fraction: number | null; useful_power_incident_fraction: number; captured_incident_fraction: number; fit_total_variation: number | null; raw_correlation: number | null; effective_pp_per_hour?: number | null}
type NativeCompletion = {trial: number | string; requested: number; updates: number; seconds: number; next_step: number; decision: string; reason: string; optical: NativeOptical}
type Run = {
  native_progress?: {event:string;trial?:number|string;update?:number;budget?:number;requested?:number;applied_rms_um?:number;stats?:{interior_rms:number;min_det_central:number;min_map_jacobian:number;max_boundary_error_m:number};elapsed_seconds?:number}; engine?: 'nonlinear_conservation'; native_optical?: NativeOptical; native_latest?: NativeCompletion; native_preview_ready?: boolean; native_stage?: string; can_resume?: boolean; stop_requested?: boolean; geometry_ready?: boolean; termination?: string
  id: string; run_id?: string; target_id: string
  status: 'queued' | 'running' | 'complete' | 'failed' | 'cancelled' | 'interrupted'
  stage: string; log: string; error?: string
  columns: number; rows: number; rays: number; distance_m?: number; created_at: string
  updated_at?: string
  projection_status?: 'pending' | 'rendering' | 'ready' | 'failed'
  projection_error?: string
  projection_rays?: number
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
  source_variant_id?: string
  source_description?: string
  accepted?: boolean
  progress_percent?: number
  error?: string | null
  log?: string
  report?: {
    original: { edge_correlation: number; highpass_correlation: number; corr_0_5: number }
    candidate: { edge_correlation: number; highpass_correlation: number; corr_0_5: number }
    status: string
    quality?: RefinementQuality
    renderer_alignment?: { training_detector_pixels: number; independent_detector_pixels: number; training_raw_delta: number; training_edge_delta: number; independent_raw_delta: number | null; independent_edge_delta: number | null; difference_in_predicted_delta: number | null; note: string }
    target_resampling?: { method: string; master_pixels: number[]; training_pixels: number; validation_pixels: number }
    training_evaluation_alignment?: { directions_agree: boolean | null; training_loss_improved: boolean; independent_index_delta_points: number | null; note: string }
    convergence?: { initial_loss: number; best_loss: number; relative_improvement: number; correction_parameters: number; max_absolute_correction_um: number; stopping_reason?: string; accepted_steps?: number; declined_steps?: number; attempted_iterations?: number }
    source_variant_id?: string
    continuation_validation?: { accepted: boolean; reason: string; quality?: RefinementQuality; checks: Array<{rays: number; seed: number; delta: { raw: number; detail: number; capture: number }}> } | null
    validation?: { diagnostic_edge_deltas?: { desired_edge_precision?: number; desired_edge_recall?: number; spurious_edge_fraction?: number }; mean_high_detail_improvement: number; min_high_detail_improvement: number; checks: Array<{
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
type MetricPair = { original: Record<string, number | null>; refined: Record<string, number | null>; delta: Record<string, number | null> }
type VariantPerformance = {
  status: 'ready' | 'running' | 'not_started' | 'failed' | 'unavailable'
  error?: string | null
  source_variant_id?: string
  metrics: null | {
    training: { initial_loss: number | null; best_loss: number | null; stopping_reason?: string | null; attempted_iterations?: number | null; accepted_steps?: number | null }
    deterministic_flux_1b: (MetricPair & { pixels: number; quality_index?: FluxQualityIndex | null }) | null
    ray_tracing_verification?: { status: string; classification?: string | null;
      reason?: string | null; parent_status?: string | null; parent_classification?: string | null;
      acceptance_gate: boolean };
    independent_monte_carlo: (MetricPair & { rays_per_surface_per_seed: number; seeds: number[];
      quality_index: { classification?: string; original: number | null; refined: number | null;
        delta_points: number | null; approximate_95pct_t_interval_points: [number, number] | null;
        contributions_points?: Record<string,number> | null; weights?: Record<string,number> } }) | null
  }
}
type FluxQualityIndex = {
  original: number | null; refined: number | null; delta_points: number | null
  contributions_points: Record<string, number> | null
  weights: Record<string, number>; version: string
}
type OriginalFlux = { status: 'ready'|'running'|'failed'|'not_started';
  score: Record<string,number|null> | null; quality_index: FluxQualityIndex|null;
  error?: string|null; pixels?: number|null }
type Stage = 'workspace' | 'prepare' | 'design' 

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

/** Use identical mathematical index definitions with model-specific results. */
function FluxIndex({ index }: { index: FluxQualityIndex | null | undefined }) {
  if (!index || index.original === null || index.refined === null) return <p className="microcopy">Optical index unavailable for a spatially uniform or invalid image.</p>
  const fmt = (v: number | null | undefined) => v === null || v === undefined || !Number.isFinite(v) ? '—' : v.toFixed(3)
  const items: Array<[string,string]> = [
    ['edge','Edge correlation'], ['raw','Raw image correlation'],
    ['highpass','High-pass detail correlation'], ['capture','Light capture']
  ]
  const explanations: Record<string,string> = {
    edge:'Pearson correlation between unsmoothed pixel gradients in the projection and prepared target. Higher is better.',
    raw:'Pearson correlation of unsmoothed projected and target pixel values. Higher is better.',
    highpass:'Correlation of unsmoothed high-frequency residual images after subtracting a 3-pixel Gaussian background. The Gaussian filter is used ONLY to extract a numerical feature metric; the physical projection image is not blurred.',
    capture:'Fraction of incident source light reaching the detector. Higher is better.'
  }
  return <div className="refinement-index">
    <HelpLabel label="Edge-first optical index (points)" help="Same 0–100 provisional formula for either forward model: edge 45%, raw correlation 30%, high-pass detail 15%, capture 10%. Correlations are mapped from −1…1 to 0…1; capture stays a fraction. A flux index and a ray index are different measurements, not interchangeable values or percent image accuracy." />
    <strong>{fmt(index.original)} → {fmt(index.refined)}</strong>
    <span>{index.delta_points === null ? '—' : `${index.delta_points >= 0 ? '+' : ''}${fmt(index.delta_points)} points`}</span>
    {index.contributions_points && <table className="refinement-performance-table" aria-label="Flux index contributions"><thead><tr><th>Component</th><th>Weight</th><th>Contribution</th></tr></thead><tbody>{items.map(([key,label]) => <tr key={key}><td><HelpLabel label={label} help={explanations[key]} /></td><td>{((index.weights[key] ?? 0)*100).toFixed(0)}%</td><td>{fmt(index.contributions_points?.[key])} pts</td></tr>)}</tbody></table>}
  </div>
}

function NativeMetrics({completion:c}:{completion:NativeCompletion}) {
  const m=c.optical
  const pct=(v:number|null|undefined)=>v==null?'—':`${(100*v).toFixed(3)}%`
  return <div className="refinement-performance"><table className="refinement-performance-table"><tbody>
    <tr><td>Requested density</td><td>{pct(c.requested)}</td></tr><tr><td>Effective density</td><td>{pct(m.effective_fraction)}</td></tr><tr><td>Density gap</td><td>{m.gap_fraction==null?'—':`${(100*m.gap_fraction).toFixed(3)} pp`}</td></tr><tr><td>Useful incident power</td><td>{pct(m.useful_power_incident_fraction)}</td></tr><tr><td>Captured power</td><td>{pct(m.captured_incident_fraction)}</td></tr><tr><td>Mixture fit TV</td><td>{pct(m.fit_total_variation)}</td></tr><tr><td>Effective density / hour</td><td>{m.effective_pp_per_hour==null?'—':`${m.effective_pp_per_hour.toFixed(4)} pp/h`}</td></tr><tr><td>Newton updates</td><td>{c.updates}</td></tr><tr><td>Trial duration</td><td>{c.seconds.toFixed(1)} s</td></tr><tr><td>Next increment</td><td>{(100*c.next_step).toFixed(3)} pp</td></tr></tbody></table><p className="microcopy">Trial {c.trial} · {c.reason} · {c.decision}</p></div>
}

function OriginalFluxPanel({data,loading,onRetry}: {data: OriginalFlux|null;loading:boolean;onRetry:()=>void}) {
  if (!data || loading || data.status==='running' || data.status==='not_started') return <p role="status" className="microcopy">Computing independent deterministic flux baseline…</p>
  if (data.status==='failed') return <p className="field-warning">Flux baseline failed: {data.error ?? 'unknown error'} <button className="mini-button" type="button" onClick={onRetry}>RETRY</button></p>
  const sc=data.score
  if (!sc) return <p className="microcopy">No baseline score available.</p>
  const field=(label:string,k:string,help:string,digits=4) => <tr key={k}><td><HelpLabel label={label} help={help}/></td><td>{sc[k] == null ? '—' : Number(sc[k]).toFixed(digits)}</td></tr>
  return <div className="refinement-performance">
    <div className="group-label">DETERMINISTIC FLUX · ORIGINAL OT/CERES</div>
    <p className="microcopy">Independent, forward-only ideal parallel-light prediction. No Monte Carlo sampling; incident-flux normalization and unsmoothed detector pixels.</p>
    <div className="refinement-index"><HelpLabel label="Original edge-first index" help="Provisional 0–100 index: 45% unsmoothed edge correlation, 30% raw image correlation, 15% high-pass detail and 10% light capture; not percent image accuracy." /> <strong>{sc.index == null ? '—' : Number(sc.index).toFixed(3)}</strong></div>
    <table className="refinement-performance-table" aria-label="Original deterministic flux metrics"><thead><tr><th>Metric</th><th>Original</th></tr></thead><tbody>
      {field('Raw correlation','raw','Pixel-level Pearson correlation with the target. Higher is better.')}
      {field('Edge correlation','edge','Unsmoothed gradient correlation. Higher is better.')}
      {field('High-pass detail','highpass','High-spatial-frequency correlation computed by subtracting a broad background; displayed flux is not smoothed.')}
      {field('Captured fraction','capture','Incident-light fraction reaching the detector; 1 means all light is captured.')}
      {field('TV distance','tv_distance','Half the sum of absolute differences between incident-normalized and target-normalized pixel distributions. Lower is better.')}
      {field('Pixel MSE','mse','Incident-normalized mean squared intensity difference. Smaller is better.',12)}
      {field('Background excess','background_excess_incident_fraction','Incident-light fraction in excess of target flux in classified dark pixels. Lower is better.')}
    </tbody></table>
  </div>
}

function RefinementPerformance({ report, loading, onRetry, accepted, model, onModelChange }: {
  report: VariantPerformance | null; loading: boolean; onRetry: () => void; accepted: boolean;
  model:'flux'|'ray';onModelChange:(model:'flux'|'ray')=>void
}) {
  const fmt = (value: number | null | undefined, digits = 4) =>
    value == null || !Number.isFinite(value) ? '—' : value.toFixed(digits)
  const row = (name: string, help: string, pair: MetricPair, key: string,
               scale = 1, digits = 4) => {
    const o = pair.original?.[key], r = pair.refined?.[key], d = pair.delta?.[key]
    return <tr key={key}>
      <td><HelpLabel label={name} help={help} /></td>
      <td>{fmt(o == null ? null : o * scale, digits)}</td>
      <td>{fmt(r == null ? null : r * scale, digits)}</td>
      <td>{d == null || !Number.isFinite(d) ? '—' : `${d >= 0 ? '+' : ''}${fmt(d * scale, digits)}`}</td>
    </tr>
  }
  const table = (caption: string, pairs: MetricPair, rows: Array<[string,string,string,number?,number?]>) =>
    <table className="refinement-performance-table" aria-label={caption}>
      <thead><tr><th>Metric</th><th>Original</th><th>Selected</th><th>Change</th></tr></thead>
      <tbody>{rows.map(([key,name,help,scale,digits]) => row(name,help,pairs,key,scale,digits))}</tbody>
    </table>
  const ray = report?.metrics?.independent_monte_carlo
  const flux = report?.metrics?.deterministic_flux_1b
  const verification = report?.metrics?.ray_tracing_verification
  const confirmed = (verification?.classification ?? ray?.quality_index.classification) === 'confirmed_improvement'
  return <div className="refinement-performance" aria-label="Selected refinement performance">
    <p className="microcopy">{accepted ? 'Surface saved and available. Ray tracing verifies performance but does not decide whether you may use this refinement.' : 'Saved geometry not yet available.'}</p>
    <div className="forward-model-toggle" role="group" aria-label="Performance forward model">
      <button type="button" className={model==='flux'?'mini-button active':'mini-button'} aria-pressed={model==='flux'} onClick={()=>onModelChange('flux')}>FLUX MODEL · PRIMARY</button>
      <button type="button" className={model==='ray'?'mini-button active':'mini-button'} aria-pressed={model==='ray'} onClick={()=>onModelChange('ray')}>RAY TRACING · VERIFICATION</button>
    </div>
    {model==='flux' ? <>
      <div className="group-label">INDEPENDENT DETERMINISTIC FLUX · PRIMARY SCORE</div>
      <p className="microcopy">Original and selected surfaces are evaluated with the same ideal parallel-light model, 256×256 detector, target and source-normalized exposure. This uses the separate forward-only flux renderer, not the training implementation.</p>
      {flux ? <>
        <FluxIndex index={flux.quality_index}/>
        {table('Deterministic flux model accuracy',flux,[
          ['edge','Edge correlation','Unsmoothed image-gradient correlation to the target; higher is better.'],
          ['raw','Raw correlation','Correlation of unsmoothed detector and target pixel irradiance; higher is better.'],
          ['highpass','High-pass detail','Correlation of high-spatial-frequency content after subtracting a broad background; higher is better.'],
          ['captured_fraction','Captured light (%)','Fraction of incident light reaching detector bounds; higher is better.',100,4],
          ['tv_distance','Flux TV distance','Half the sum of absolute target/prediction differences for incident-normalized flux; lower is better.'],
          ['mse','Pixel MSE','Incident-normalized pixel mean squared irradiance error; lower is better.',1,12],
          ['background_excess_incident_fraction','Background excess (%)','Incident-light fraction in excess of target intensity within dark classified regions; lower is better.',100,3],
        ])}
      </> : <p role="status" className="microcopy">{loading || report?.status==='running' || report?.status==='not_started' ? 'Computing independent flux comparison…' :
        report?.status==='failed' ? `Flux evaluation failed: ${report.error ?? 'unknown error'}` : 'Flux comparison is not available.'}
        {report?.status==='failed' && <button type="button" className="mini-button" onClick={onRetry}>RETRY FLUX SCORE</button>}</p>}
      <p className="microcopy"><HelpLabel label="Independent ray-trace verification" help="Paired Monte Carlo results may confirm improvement, disagree, be inconclusive or fail to run. Verification never prevents saving or inspecting the candidate." />: {confirmed ? `PASSED — ${ray?.seeds.length ?? 0} paired high-ray seeds confirmed improvement.` : verification?.status === 'error' ? 'UNAVAILABLE — verification could not run; surface remains saved.' : verification?.status === 'not_run' ? 'NOT RUN — surface remains saved.' : ray ? `${(verification?.classification ?? ray.quality_index.classification ?? 'Measured').replaceAll('_',' ')}; open Ray Tracing for details.` : 'Not available; surface remains saved.'}</p>
    </> : <>
      <div className="group-label">MONTE CARLO RAY TRACING · SECONDARY VERIFICATION</div>
      {ray ? <>
        <p className="microcopy">Paired unsmoothed independent traces at {(ray.rays_per_surface_per_seed/1e6).toFixed(0)}M rays per surface, {ray.seeds.length} high-ray seeds. No digital smoothing in reported raw/edge/high-pass correlations.</p>
        {table('Ray-traced validation metrics',ray,[
          ['edge','Edge correlation','Correlation of unsmoothed ray-traced and target intensity gradients; higher is better.'],
          ['raw','Raw image correlation','Correlation of unsmoothed ray-trace and target irradiance; higher is better.'],
          ['highpass','High-pass detail','Correlation of high-frequency detail between unsmoothed ray-traced and target distributions; higher is better.'],
          ['capture','Captured light (%)','Share of launched rays hitting detector bounds; higher is better.',100,4],
        ])}
        <div className="refinement-index">
          <HelpLabel label="Ray-traced edge-first index (points)" help="Separate Monte Carlo 0–100 provisional composite: 45% edge, 30% raw correlation, 15% high-pass, 10% capture; not percent image accuracy. Derived from independent paired ray samples, NOT deterministic flux." />
          <strong>{fmt(ray.quality_index.original,3)} → {fmt(ray.quality_index.refined,3)}</strong>
          <span>({ray.quality_index.delta_points == null ? '—' : `${ray.quality_index.delta_points>=0?'+':''}${fmt(ray.quality_index.delta_points,3)}`} points)</span>
        </div>
        {ray.quality_index.contributions_points && <table className="refinement-performance-table" aria-label="Ray-traced index component contributions"><thead><tr><th>Component</th><th>Weight</th><th>Contribution</th></tr></thead><tbody>{(['edge','raw','highpass','capture'] as const).map(k=><tr key={k}><td><HelpLabel label={k==='highpass'?'High-pass detail':k==='capture'?'Light capture':k==='raw'?'Raw correlation':'Edge correlation'} help="Contribution to the independent ray-traced index change, weighted and normalized using the same formula as the flux index."/></td><td>{(ray.quality_index.weights?.[k] ?? 0)*100}%</td><td>{fmt(ray.quality_index.contributions_points?.[k],3)} pts</td></tr>)}</tbody></table>}
        {ray.quality_index.approximate_95pct_t_interval_points && <p className="microcopy"><HelpLabel label="95% paired interval" help="Approximate Student-t interval across paired highest-ray seeds, describing Monte Carlo repeatability—not physical-sunlight or perception uncertainty." />: {ray.quality_index.approximate_95pct_t_interval_points.map(x=>fmt(x,3)).join(' to ')} points.</p>}
      </> : <p className="microcopy">No independent Monte Carlo verification was saved for this candidate.</p>}
    </>}
    {report?.metrics && <p className="microcopy"><HelpLabel label="Differentiable training loss" help="Weighted optimization objective (image error, gradients and geometry penalties). This is not a flux optical index or a ray-tracing score; compare only runs with matched weights and settings." />: {fmt(report.metrics.training.initial_loss,6)} → {fmt(report.metrics.training.best_loss,6)} · <HelpLabel label="Optimization steps" help="Count of adaptive optimization steps accepted and attempted. Reaching an iteration limit does not prove convergence." />: {report.metrics.training.accepted_steps ?? '—'} / {report.metrics.training.attempted_iterations ?? '—'}.</p>}
  </div>
}

function FieldHelp({ text }: { text: string }) {
  const [open, setOpen] = useState(false)
  const id = useId()
  const container = useRef<HTMLSpanElement>(null)
  useEffect(() => {
    if (!open) return
    const pointer = (event: PointerEvent) => {
      if (!container.current?.contains(event.target as Node)) setOpen(false)
    }
    const keyboard = (event: KeyboardEvent) => {
      if (event.key === 'Escape') setOpen(false)
    }
    document.addEventListener('pointerdown', pointer)
    document.addEventListener('keydown', keyboard)
    return () => {
      document.removeEventListener('pointerdown', pointer)
      document.removeEventListener('keydown', keyboard)
    }
  }, [open])
  return <span className="rune-help-anchor" ref={container}>
    <button type="button" className="rune-help-button" aria-label="Parameter information"
      aria-controls={id} aria-describedby={open ? id : undefined} aria-expanded={open} onClick={() => setOpen(v => !v)}>?</button>
    {open && <span className="rune-help-popover" id={id} role="tooltip">{text}</span>}
  </span>
}

function HelpLabel({ label, help }: { label: string; help: string }) {
  return <span className="rune-field-label"><span>{label}</span><FieldHelp text={help} /></span>
}

function Slider({ label, help, value, min, max, step, unit = '', onChange }: {
  label: string; help: string; value: number; min: number; max: number; step: number
  unit?: string; onChange: (value: number) => void
}) {
  return <div className="control slider-control">
    <div className="control-row"><HelpLabel label={label} help={help} /><output>{value.toFixed(step < 0.01 ? 3 : step < 0.1 ? 2 : 1)}{unit}</output></div>
    <input aria-label={label} type="range" min={min} max={max} step={step} value={value}
      onChange={e => onChange(Number(e.target.value))} />
  </div>
}
function Toggle({ label, help, checked, onChange }: {
  label: string; help: string; checked: boolean; onChange: (value: boolean) => void
}) {
  return <div className="control toggle-control"><HelpLabel label={label} help={help} />
    <input type="checkbox" aria-label={label} checked={checked} onChange={e => onChange(e.target.checked)} />
  </div>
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
  const [stage, setStage] = useState<Stage>('workspace')
  const [browserMode, setBrowserMode] = useState<'templates' | 'recent' | null>(null)
  const [actionsOpen, setActionsOpen] = useState(false)
  const actionsDockRef = useRef<HTMLDivElement | null>(null)
  const dialogCloseRef = useRef<HTMLButtonElement | null>(null)
  const [recentProjects, setRecentProjects] = useState<Project[]>([])
  const [newProjectName, setNewProjectName] = useState('Untitled Fused-Silica Card')
  const [projectBusy, setProjectBusy] = useState(false)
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
  const [columns, setColumns] = useState('736')
  const [rows, setRows] = useState('1012')
  const PREVIEW_RAYS = 50_000_000
  const [distance, setDistance] = useState('0.3')
  const [nativeOptions, setNativeOptions] = useState({detector_columns:'736',detector_rows:'1030',n_glass:'1.4585',backing_mm:'3',max_thickness_mm:'15',min_radius_mm:'2',allocation:'65',margin_percent:'5',goal:'100',initial_step:'1',min_step:'0.5',max_step:'2',steps_per_trial:'60',linear_maxiter:'500',max_trials:'150',predictor_maxiter:'80',reuse_updates:'4',reuse_drift:'15',warn_gap:'5',stop_gap:'10',patience:'3',min_gain:'0.1'})
  const [nativeMethod,setNativeMethod] = useState<'dct'|'multigrid'>('dct')
  const [nativeInexact,setNativeInexact] = useState(false)
  const [nativeTangent,setNativeTangent] = useState(false)
  const [nativeStop,setNativeStop] = useState(true)
  const [nativeKeep,setNativeKeep] = useState(false)
  const [nativeDetector,setNativeDetector] = useState<File|null>(null)
  const [run, setRun] = useState<Run | null>(null)
  const isNative = run?.engine === 'nonlinear_conservation'
  const [runBusy, setRunBusy] = useState(false)
  const [runs, setRuns] = useState<Run[]>([])
  const [showProjection, setShowProjection] = useState(false)
  const [inspectModel, setInspectModel] = useState<'flux'|'ray'>('flux')
  const [scoreModel, setScoreModel] = useState<'flux'|'ray'>('flux')
  const [originalFlux, setOriginalFlux] = useState<OriginalFlux|null>(null)
  const [refinement, setRefinement] = useState<Refinement>({ status: 'not_started' })
  const [refinementFullLog, setRefinementFullLog] = useState('')
  const refinementLogOffset = useRef(0)
  const refinementLogRef = useRef<HTMLPreElement>(null)
  const refinementLogFollowTail = useRef(true)
  const [meshVariant, setMeshVariant] = useState('original')
  const [variantCatalog, setVariantCatalog] = useState<VariantCatalog>({preferred_variant:'original',variants:[]})
  const [variantBusy, setVariantBusy] = useState(false)
  const [variantPerformance, setVariantPerformance] = useState<VariantPerformance | null>(null)
  const [variantPerformanceLoading, setVariantPerformanceLoading] = useState(false)
  const [metricRefresh, setMetricRefresh] = useState(0)
  const lastAutoSelectedRefinement = useRef<string | null>(null)
  const [variantRefresh, setVariantRefresh] = useState(0)
  const selectedVariant = variantCatalog.variants.find(v => v.id === meshVariant)
  const preferredVariant = variantCatalog.variants.find(v => v.id === variantCatalog.preferred_variant)
  const refinementName = (v: SurfaceVariant) => `Refinement #${String(v.refinement_number ?? '?').padStart(3,'0')}`
  const selectedHasGeometry = !!selectedVariant?.has_geometry
  const selectedImageAvailable = !!selectedVariant?.has_projection && selectedVariant.projection_rays === PREVIEW_RAYS

  const selectedTarget = targets.find(t => t.target_id === selectedTargetId) ?? null
  const hasUnsavedImageEdits = !!selectedTarget &&
    (Object.keys(DEFAULTS) as Array<keyof Settings>).some(key =>
      (ENABLE_OCR_UI || key !== 'text_replacements') && JSON.stringify(settings[key]) !== JSON.stringify(selectedTarget.settings[key] ?? DEFAULTS[key]))
  // Inspect must use the target attached to THIS run, regardless of what
  // happens to be selected in Design or what is being edited in Prepare.
  const validInteger = (value: string, min: number, max: number) =>
    /^\d+$/.test(value) && Number.isSafeInteger(Number(value)) &&
    Number(value) >= min && Number(value) <= max
  const validDistance = distance.trim() !== '' && Number.isFinite(Number(distance)) &&
    Number(distance) >= 0.20 && Number(distance) <= 10
  const opt = (k:keyof typeof nativeOptions) => Number(nativeOptions[k])
  const integerOptions: Array<keyof typeof nativeOptions> = ['detector_columns','detector_rows','steps_per_trial','linear_maxiter','max_trials','predictor_maxiter','reuse_updates','patience']
  const validDesignInputs = validInteger(columns, 16, 2048) && validInteger(rows, 16, 2048) && validDistance &&
    Object.values(nativeOptions).every(x => x.trim() !== '' && Number.isFinite(Number(x))) &&
    integerOptions.every(k=>validInteger(nativeOptions[k], k.startsWith('detector')?16:1,k.startsWith('detector')?2048:k==='steps_per_trial'?1000:k==='reuse_updates'||k==='patience'?100:10000)) &&
    opt('n_glass')>1 && opt('n_glass')<=3 && opt('backing_mm')>0 && opt('backing_mm')<=50 && opt('max_thickness_mm')>opt('backing_mm')+.25 && opt('max_thickness_mm')<=100 && opt('max_thickness_mm')<Number(distance)*1000 && opt('min_radius_mm')>0 && opt('min_radius_mm')<=100 && opt('allocation')>=0 && opt('allocation')<=100 && opt('margin_percent')>=0 && opt('margin_percent')<=50 && opt('goal')>0 && opt('goal')<=100 && opt('min_step')>0 && opt('min_step')<=opt('initial_step') && opt('initial_step')<=opt('max_step') && opt('max_step')<=100 && opt('warn_gap')>=0 && opt('warn_gap')<=opt('stop_gap') && opt('stop_gap')<=100 && opt('min_gain')>=0 && opt('min_gain')<=100 && opt('reuse_drift')>=0 && opt('reuse_drift')<=100
  function nativeField(k:keyof typeof nativeOptions,label:string,help:string,step='any') {
    return <div className="number-control" key={k}><HelpLabel label={label} help={help}/><input aria-label={label} type="number" step={step} value={nativeOptions[k]} onChange={e=>setNativeOptions(o=>({...o,[k]:e.target.value}))}/></div>
  }

  // Opening a different run never automatically shows its ray-trace plot.
  useEffect(() => {
    setShowProjection(false); setMeshVariant('original')
    setVariantCatalog({preferred_variant:'original',variants:[]})
    lastAutoSelectedRefinement.current = null
    setVariantPerformance(null)
    setOriginalFlux(null);setInspectModel('flux');setScoreModel('flux')
  }, [project?.project_id, run?.id])

  useEffect(() => {
    if (!project || !run || run.status !== 'complete' || run.engine === 'nonlinear_conservation') return
    let live = true
    const projectId = project.project_id
    const runId = run.id
    const url = `/api/projects/${projectId}/runs/${runId}/variants`
    async function loadVariants() {
      try {
        const catalog = await jsonOrError<VariantCatalog>(await fetch(url))
        if (live) {
          setVariantCatalog(catalog)
          const newest = catalog.variants.find(v => v.is_latest && v.has_geometry && v.status === 'complete')
          if (newest) {
            const key = `${projectId}:${runId}:${newest.created_at ?? newest.id}`
            if (lastAutoSelectedRefinement.current !== key) {
              lastAutoSelectedRefinement.current = key
              setMeshVariant('latest')  // Both Design statistics and Inspect geometry.
              setScoreModel('flux');setInspectModel('flux')
            }
          }
        }
      } catch (err) { if (live) setError(err instanceof Error ? err.message : 'Variants unavailable') }
    }
    void loadVariants()
    return () => { live = false }
  }, [project?.project_id, run?.id, run?.status, variantRefresh, refinement.status, refinement.accepted])

  // All completed OT/Ceres surfaces receive an independent deterministic
  // baseline, including historical runs generated before the flux-first update.
  useEffect(() => {
    if (!project || !run || run.status !== 'complete' || run.engine === 'nonlinear_conservation') return
    let active=true
    let timer:ReturnType<typeof setTimeout> | undefined
    const url=`/api/projects/${project.project_id}/runs/${run.id}/flux`
    async function refresh() {
      try {
        const response=await jsonOrError<OriginalFlux>(await fetch(url))
        if (!active)return
        setOriginalFlux(response)
        if (response.status==='not_started') {
          await jsonOrError(await fetch(url,{method:'POST'}))
          if(active)timer=setTimeout(()=>void refresh(),800)
        } else if(response.status==='running')timer=setTimeout(()=>void refresh(),2500)
      } catch(err) {
        if(active)setOriginalFlux({status:'failed',score:null,quality_index:null,error:err instanceof Error?err.message:String(err)})
      }
    }
    void refresh()
    return ()=>{active=false;if(timer)clearTimeout(timer)}
  },[project?.project_id,run?.id,run?.status,metricRefresh])

  useEffect(() => {
    if (!project || !run || meshVariant === 'original' || !selectedVariant?.has_geometry) {
      setVariantPerformance(null)
      setVariantPerformanceLoading(false)
      return
    }
    let active = true
    let timer: ReturnType<typeof setTimeout> | undefined
    const url = `/api/projects/${project.project_id}/runs/${run.id}/variants/${meshVariant}/performance`
    setVariantPerformance(null)
    setVariantPerformanceLoading(true)
    async function refresh() {
      try {
        const data = await jsonOrError<VariantPerformance>(await fetch(url))
        if (!active) return
        setVariantPerformance(data)
        setVariantPerformanceLoading(false)
        if (data.status === 'not_started') {
          await jsonOrError(await fetch(url, {method:'POST'}))
          if (!active) return
          timer = setTimeout(() => void refresh(), 800)
        } else if (data.status === 'running') {
          timer = setTimeout(() => void refresh(), 3000)
        }
      } catch (err) {
        if (!active) return
        setVariantPerformanceLoading(false)
        setVariantPerformance({status:'failed',error:err instanceof Error ? err.message : String(err),metrics:null})
      }
    }
    void refresh()
    return () => { active = false; if (timer) clearTimeout(timer) }
  }, [project?.project_id, run?.id, meshVariant, selectedVariant?.has_geometry, metricRefresh])

  useEffect(() => {
    if (!selectedVariant || selectedVariant.render_status !== 'running') return
    const timer = window.setInterval(() => setVariantRefresh(n => n + 1), 3000)
    return () => window.clearInterval(timer)
  }, [selectedVariant?.id, selectedVariant?.render_status])


  async function loadProjects() {
    return jsonOrError<Project[]>(await fetch('/api/projects'))
  }
  async function switchProject(id: string, destination: Stage = 'workspace') {
    const p = await jsonOrError<Project>(await fetch(`/api/projects/${id}`))
    setProject(p)
    setFilename(p.has_source ? (p.source_name || p.name || 'Uploaded image') : '')
    setSettings({ ...DEFAULTS, text_replacements: [] })
    setPreviewUrl(null)
    setSelectedTargetId(null)
    setStage(destination)
    setBrowserMode(null)
    setShowOCR(false)
    setOcrCandidates([])
    setSelectedBoxes([])
    setRun(null)
    const savedTargets = await jsonOrError<Target[]>(await fetch(`/api/projects/${id}/targets`))
    setTargets(savedTargets)
    setSelectedTargetId(savedTargets[0]?.target_id ?? null)
    // Reopening a project starts from its latest saved target settings,
    // rather than showing an erroneous unsaved-edits warning for default values.
    if (savedTargets.length) setSettings({
      ...DEFAULTS, ...savedTargets[0].settings,
      text_replacements: ENABLE_OCR_UI ? (savedTargets[0].settings.text_replacements ?? []) : [],
    })
    const recentRuns = await jsonOrError<Run[]>(await fetch(`/api/projects/${id}/runs`))
    setRuns(recentRuns)
    // Prefer a completed mesh for the object-first view. Active jobs remain in Design.
    const activeRun = recentRuns.find(r => ['queued','running'].includes(r.status))
    const displayRun = activeRun ?? recentRuns.find(r => r.status === 'complete') ?? recentRuns[0]
    if (activeRun) setStage('design')
    if (displayRun) setRun(displayRun)
    setRecentProjects(await loadProjects())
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
        // Always start in the welcome viewport. Previous projects are one click away.
        if (active) setRecentProjects(list)
      } catch { if (active) setConnected(false) }
    }
    void initialize()
    return () => { active = false }
  }, [])

  async function createCardProject() {
    if (projectBusy) return
    setProjectBusy(true)
    setError('')
    try {
      const newProject = await jsonOrError<Project>(await fetch('/api/projects/from-template', {
        method: 'POST', headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ template_id: 'fused_silica_card', name: newProjectName.trim() || 'Untitled Fused-Silica Card' }),
      }))
      await switchProject(newProject.project_id)
    } catch (err) { setError(err instanceof Error ? err.message : 'Unable to create object') }
    finally { setProjectBusy(false) }
  }

  async function openExistingProject(id: string) {
    setProjectBusy(true); setError('')
    try { await switchProject(id) }
    catch (err) { setError(err instanceof Error ? err.message : 'Unable to open project') }
    finally { setProjectBusy(false) }
  }

  function returnToWelcome() {
    setProject(null)
    setStage('workspace')
    setRun(null)
    setRuns([])
    setTargets([])
    setSelectedTargetId(null)
    setBrowserMode(null)
    setError('')
  }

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
    if (project?.has_source && !window.confirm(
      'This object already has an image. Uploading another creates a separate project. Saved work remains available, but unsaved image edits will be lost. Continue?'
    )) return
    setUploadBusy(true); setError(''); setPreviewUrl(null)
    const body = new FormData(); body.append('file', file)
    try {
      // First image belongs to the blank object; never silently create a second project.
      // Existing image-centric projects retain their non-destructive legacy upload behavior.
      const endpoint = project && !project.has_source
        ? `/api/projects/${project.project_id}/source` : '/api/projects'
      const data = await jsonOrError<Project>(await fetch(endpoint, { method: 'POST', body }))
      await switchProject(data.project_id, 'prepare')
      setFilename(file.name)
      setTargetName(file.name.replace(/\.[^.]+$/, '') + ' — prepared')
    } catch (err) { setError(err instanceof Error ? err.message : 'Upload failed') }
    finally { setUploadBusy(false) }
  }

  // Live preview. Debounce avoids launching a Python process per slider tick.
  useEffect(() => {
    if (!project?.has_source || stage !== 'prepare') return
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
  }, [project?.project_id, project?.has_source, settings, stage])

  async function saveTarget() {
    if (!project?.has_source) return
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

  useEffect(()=>{setNativeDetector(null)},[project?.project_id,selectedTargetId])

  async function startOptimization() {
    if (!project || !selectedTargetId) return
    if (!validDesignInputs) {
      setError('Check nonlinear solver settings: grid dimensions, physical limits and ordered continuation increments.')
      return
    }
    setError(''); setRunBusy(true)
    try {
      let detectorId: string | undefined
      if (nativeDetector) {
        const form = new FormData(); form.append('file',nativeDetector)
        const detector=await jsonOrError<{detector_id:string;columns:number;rows:number}>(await fetch(`/api/projects/${project.project_id}/targets/${selectedTargetId}/native-detector`,{method:'POST',body:form}))
        if (detector.columns!==opt('detector_columns') || detector.rows!==opt('detector_rows')) throw new Error(`Exact detector is ${detector.columns} × ${detector.rows}; update detector dimensions to match.`)
        detectorId=detector.detector_id
      }
      const data = await jsonOrError<{ run_id: string }>(await fetch(
        `/api/projects/${project.project_id}/runs`, {
          method: 'POST', headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({
            target_id: selectedTargetId,
            object_id: project.object.id, face_id: 'front',
            columns: Number(columns), rows: Number(rows), distance_m: Number(distance),
            ...Object.fromEntries(Object.entries(nativeOptions).map(([k,v])=>[k,Number(v)/(['allocation','goal','initial_step','min_step','max_step','reuse_drift','warn_gap','stop_gap','min_gain'].includes(k)?100:1)])),
            method:nativeMethod,inexact:nativeInexact,tangent_predictor:nativeTangent,optical_stop:nativeStop,keep_irradiance:nativeKeep,detector_id:detectorId,
          }),
        }))
      const result = await jsonOrError<Run>(await fetch(`/api/projects/${project.project_id}/runs/${data.run_id}`))
      setRun(result)
      setRuns(previous=>[result,...previous.filter(r=>r.id!==result.id)])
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
    if (!project || !run || run.status !== 'complete' || run.engine === 'nonlinear_conservation') return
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

  // Keep the displayed console independent from the abbreviated job-status log.
  // Each request reads only unseen bytes of the complete on-disk log.
  useEffect(() => {
    refinementLogOffset.current = 0
    setRefinementFullLog('')
    refinementLogFollowTail.current = true
  }, [project?.project_id, run?.id])
  useEffect(() => {
    if (!refinementLogFollowTail.current || !refinementLogRef.current) return
    const element = refinementLogRef.current
    element.scrollTop = element.scrollHeight
  }, [refinementFullLog])

  // The original/refined geometry stays separate, as does independent ray validation.
  useEffect(() => {
    if (!project || !run || run.status !== 'complete' || run.engine === 'nonlinear_conservation') {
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
        // Catch up on the complete console in bounded chunks. This also works
        // when reopening a completed run after the browser was closed.
        for (let read = 0; read < 16 && active; read++) {
          const offset = refinementLogOffset.current
          const response = await jsonOrError<{text:string;next_offset:number;total_bytes:number}>(
            await fetch(`${base}/log?offset=${offset}`))
          if (!active) return
          if (response.next_offset < offset) {
            refinementLogOffset.current = 0
            setRefinementFullLog('')
            continue
          }
          if (response.text) setRefinementFullLog(log => log + response.text)
          refinementLogOffset.current = response.next_offset
          if (response.next_offset >= response.total_bytes || response.next_offset === offset) break
        }
        if (state.status === 'queued' || state.status === 'running') {
          timer = setTimeout(() => void poll(), 2000)
        }
      } catch (err) {
        if (active) setError(err instanceof Error ? err.message : String(err))
      }
    }
    void poll()
    return () => { active = false; if (timer) clearTimeout(timer) }
  }, [project?.project_id, run?.id, run?.status])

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
      if (isNative) setRun(current=>current?{...current,stop_requested:true}:current)
    } catch (err) { setError(err instanceof Error ? err.message : 'Cancel failed') }
  }
  async function resumeOptimization() {
    if (!project || !run || !run.can_resume) return
    setRunBusy(true);setError('')
    try {
      await jsonOrError(await fetch(`/api/projects/${project.project_id}/runs/${run.id}/resume`,{method:'POST'}))
      setRun(await jsonOrError<Run>(await fetch(`/api/projects/${project.project_id}/runs/${run.id}`)))
    } catch(err){setError(err instanceof Error?err.message:String(err))} finally {setRunBusy(false)}
  }
  const nativeAssetUrl=(name:string)=>project&&run?`/api/projects/${project.project_id}/runs/${run.id}/native-assets/${name}`:'#'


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


  // The viewport is the navigation home. All saved projects remain on disk when
  // the user opens or creates another one; there is no destructive replacement.
  useEffect(() => {
    if (browserMode) {
      setActionsOpen(false)
      const frame = window.requestAnimationFrame(() => dialogCloseRef.current?.focus())
      return () => window.cancelAnimationFrame(frame)
    }
  }, [browserMode])

  useEffect(() => { setActionsOpen(false) }, [stage, project?.project_id])

  useEffect(() => {
    const onKeyDown = (event: KeyboardEvent) => {
      if (event.key === 'Escape') {
        if (browserMode) setBrowserMode(null)
        else setActionsOpen(false)
      }
    }
    const onPointerDown = (event: PointerEvent) => {
      if (actionsOpen && actionsDockRef.current && !actionsDockRef.current.contains(event.target as Node)) {
        setActionsOpen(false)
      }
    }
    document.addEventListener('keydown', onKeyDown)
    document.addEventListener('pointerdown', onPointerDown)
    return () => {
      document.removeEventListener('keydown', onKeyDown)
      document.removeEventListener('pointerdown', onPointerDown)
    }
  }, [browserMode, actionsOpen])

  type WorkspaceAction = 'edit' | 'design' | 'projection' | 'variants' | 'export' | 'projects' | 'close'
  const workspaceActions: Array<{ id: WorkspaceAction; icon: string; label: string }> = project
    ? [
        { id: 'edit', icon: '▧', label: project.has_source ? 'Edit Image' : 'Upload Image' },
        ...(targets.length ? [{ id: 'design' as const, icon: '◇', label: 'Generate Surface' }] : []),
        ...(run?.status === 'complete' ? [
          { id: 'projection' as const, icon: '◉', label: 'Projection' },
          { id: 'variants' as const, icon: '▤', label: 'Surface Variants' },
          { id: 'export' as const, icon: '↓', label: 'Export Geometry' },
        ] : []),
        { id: 'projects', icon: '▦', label: 'Open Project' },
        { id: 'close', icon: '×', label: 'Close Project' },
      ]
    : [{ id: 'projects', icon: '▦', label: 'Open Saved Project' }]

  function openWorkspaceAction(action: WorkspaceAction) {
    setActionsOpen(false)
    switch (action) {
      case 'edit': setStage('prepare'); return
      case 'design': setStage('design'); return
      case 'projection':
        setShowProjection(true)
        window.requestAnimationFrame(() => document.getElementById('rune-projection')?.scrollIntoView({ behavior: 'smooth', block: 'start' }))
        return
      case 'variants':
        document.getElementById('rune-variants')?.scrollIntoView({ behavior: 'smooth', block: 'start' })
        return
      case 'export':
        document.getElementById('rune-export')?.scrollIntoView({ behavior: 'smooth', block: 'start' })
        return
      case 'projects': setBrowserMode('recent'); return
      case 'close': returnToWelcome(); return
    }
  }

  // This same control layer is composed with the welcome, blank-card and
  // optimized-surface viewers so overlays are anchored to the actual viewport.
  const viewportChrome = <div className="rune-viewport-chrome">
    <button className="rune-template-trigger" type="button"
      aria-haspopup="dialog" aria-expanded={browserMode === 'templates'}
      onClick={() => {setActionsOpen(false);setBrowserMode('templates')}}>
      <span aria-hidden="true">◇</span> Object Templates
    </button>
    <div className="rune-actions-dock" ref={actionsDockRef}>
      {actionsOpen && <div className="rune-actions-popover" id="rune-actions-menu" aria-label="Project actions">
        {workspaceActions.map(action => <button key={action.id} type="button"
          className="rune-action-item" onClick={() => openWorkspaceAction(action.id)}>
          <span className="rune-action-icon" aria-hidden="true">{action.icon}</span>
          <span>{action.label}</span>
        </button>)}
      </div>}
      <button type="button" className="rune-actions-trigger" aria-controls="rune-actions-menu"
        aria-expanded={actionsOpen} onClick={() => {setBrowserMode(null); setActionsOpen(value => !value)}}>
        <span aria-hidden="true">{actionsOpen ? '×' : '+'}</span> Actions
      </button>
    </div>
    {browserMode && <div className="rune-viewport-modal-layer" onMouseDown={event => {
      if (event.target === event.currentTarget) setBrowserMode(null)
    }}>
      <section className="rune-object-browser" role="dialog" aria-modal="true" aria-labelledby="rune-browser-title"
        onKeyDown={event => {
          // Keep keyboard navigation inside the open dialog.
          if (event.key !== 'Tab') return
          const dialog = event.currentTarget as HTMLElement
          const elements = Array.from(dialog.querySelectorAll<HTMLElement>(
            'button:not([disabled]), input:not([disabled]), select:not([disabled]), a[href], [tabindex]:not([tabindex="-1"])'
          ))
          if (!elements.length) return
          const first = elements[0], last = elements[elements.length-1]
          if (event.shiftKey && document.activeElement === first) { event.preventDefault(); last.focus() }
          else if (!event.shiftKey && document.activeElement === last) { event.preventDefault(); first.focus() }
        }}>
        <div className="rune-browser-header">
          <div><div className="group-label">OBJECT LIBRARY</div><strong id="rune-browser-title">{browserMode === 'templates' ? 'Choose an object' : 'Open a project'}</strong></div>
          <button className="mini-button" ref={dialogCloseRef} type="button" onClick={() => setBrowserMode(null)} aria-label="Close object library">CLOSE ×</button>
        </div>
        <div className="tool-row rune-browser-tabs">
          <button className={`mini-button ${browserMode === 'templates' ? 'selected-browser-tab' : ''}`} type="button" onClick={() => setBrowserMode('templates')}>TEMPLATES</button>
          <button className={`mini-button ${browserMode === 'recent' ? 'selected-browser-tab' : ''}`} type="button" onClick={() => setBrowserMode('recent')}>RECENT PROJECTS ({recentProjects.length})</button>
        </div>
        {browserMode === 'templates' ? <div className="rune-template-grid">
          <article className="rune-template-card">
            <div className="rune-template-symbol">◇</div>
            <h3>FUSED-SILICA CARD</h3>
            <p>63.5 × 88.9 × 3 mm</p>
            <label className="number-control">Project name
              <input maxLength={120} value={newProjectName} onChange={e => setNewProjectName(e.target.value)} />
            </label>
            <button className="primary" type="button" disabled={!connected || projectBusy || !newProjectName.trim()} onClick={() => void createCardProject()}>{projectBusy ? 'CREATING…' : 'CREATE PROJECT'}</button>
          </article>
          <article className="rune-template-card future-template"><div className="rune-template-symbol">◌</div><h3>RING / PENDANT</h3><span className="muted">COMING LATER</span></article>
          <article className="rune-template-card future-template"><div className="rune-template-symbol">⬡</div><h3>CUSTOM OBJECT</h3><span className="muted">COMING LATER</span></article>
        </div> : <div className="rune-recent-list">
          {!recentProjects.length && <p className="microcopy">No saved projects yet.</p>}
          {recentProjects.map(p => <button key={p.project_id} type="button" className="rune-recent-item" disabled={projectBusy} onClick={() => void openExistingProject(p.project_id)}>
            <strong>{p.name || 'Untitled project'}</strong>
            <span>{p.has_source ? 'IMAGE ATTACHED' : 'BLANK CARD'} · {p.created_at ? dateLabel(p.created_at) : ''}</span>
          </button>)}
        </div>}
        {project && browserMode === 'templates' && <p className="rune-browser-note">Creating another object starts a new project. Saved work stays in Recent Projects; unsaved image edits are not retained.</p>}
        {error && <p className="field-warning" role="alert">{error}</p>}
      </section>
    </div>}
  </div>


  return <div className="shell">
    <header className="topbar">
      <div className="brand"><span className="brand-mark">✦</span><span>RUNE STUDIO</span></div>
      <div className="topbar-actions">
        <span className="active-project-name" title={project?.name ?? 'No project open'}>{project?.name ?? 'NO PROJECT OPEN'}</span>
        <span className={`status ${connected ? 'online' : ''}`}><span className="status-dot" /> API {connected ? 'ONLINE' : 'OFFLINE'}</span>
      </div>
    </header>
    <div className={`workspace ${stage === 'prepare' ? '' : 'workspace-full'}`}>
      {stage === 'prepare' && <aside className="sidebar">
        <div className="panel-heading"><span>SOURCE IMAGE</span><span className="muted">PNG · JPG · WEBP</span></div>
        <input ref={fileRef} className="hidden-file" type="file" accept="image/png,image/jpeg,image/webp"
          onChange={e => { void upload(e.target.files?.[0]); e.target.value = '' }} />
        <button className="upload-button" disabled={uploadBusy} onClick={() => fileRef.current?.click()}>
          {uploadBusy ? 'UPLOADING…' : 'UPLOAD IMAGE'}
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
            <div className="select-control"><HelpLabel label="Fit mode" help="Controls how the source image occupies the card-shaped target: contain preserves the whole image with margins, cover crops edges, and stretch changes aspect ratio." /><select aria-label="Fit mode" value={settings.fit}
              onChange={e => change('fit', e.target.value as Settings['fit'])}>
              <option value="contain">Contain (original aspect)</option>
              <option value="cover">Cover (crop edges)</option>
              <option value="stretch">Stretch</option>
            </select></div>
            <Toggle label="Auto crop" help="Automatically trims surrounding blank space before fitting the image to the target." checked={settings.auto_crop} onChange={v => change('auto_crop', v)} />
            <Toggle label="Invert image" help="Swaps bright and dark values in the prepared image." checked={settings.invert} onChange={v => change('invert', v)} />
            <Slider label="Density floor" help="Minimum target light intensity, including dark background after inversion. Lower values direct less light to dark areas, potentially improving contrast but making optical transport harder to solve. Must remain positive. Saved targets retain their chosen floor." value={settings.floor} min={0.001} max={0.2} step={0.001} onChange={v => change('floor', v)} />
            <div className="group-label">TONE & DETAIL</div>
            <Slider label="Contrast" help="Increases or reduces the separation between light and dark regions. High contrast may hide faint details." value={settings.contrast} min={0.5} max={2.5} step={0.05} unit="×" onChange={v => change('contrast', v)} />
            <Slider label="Brightness" help="Adjusts image intensity before producing the saved target." value={settings.brightness} min={0.5} max={2} step={0.05} unit="×" onChange={v => change('brightness', v)} />
            <Slider label="Gamma" help="Changes midtone brightness nonlinearly while maintaining the general light and dark endpoints." value={settings.gamma} min={0.5} max={2.5} step={0.05} onChange={v => change('gamma', v)} />
            <div className="select-control"><HelpLabel label="Tone mapping" help="Off preserves original tonal mapping; autocontrast expands useful tonal range; equalize redistributes tonal levels." /><select aria-label="Tone mapping" value={settings.tone_map}
              onChange={e => change('tone_map', e.target.value as Settings['tone_map'])}>
              <option value="none">Off</option><option value="autocontrast">Autocontrast</option><option value="equalize">Equalize</option>
            </select></div>
            <Slider label="Sharpen" help="Boosts local image contrast to emphasize edges. Strong settings may also emphasize noise." value={settings.sharpen} min={0} max={1.5} step={0.05} onChange={v => change('sharpen', v)} />
            <div className="group-label">LINE-ART PROTECTION</div>
            <Toggle label="Preserve line art" help="Enables special treatment intended to retain drawn strokes and line work during cleanup." checked={settings.line_art_preserve} onChange={v => change('line_art_preserve', v)} />
            {settings.line_art_preserve && <>
              <Slider label="Cleaning strength" help="Controls how strongly line-art-preserving cleanup is applied." value={settings.line_art_strength} min={0} max={1} step={0.05} onChange={v => change('line_art_strength', v)} />
              <Slider label="Paper radius" help="Physical scale used when estimating the background surrounding line work." value={settings.line_art_radius_mm} min={0.5} max={3} step={0.1} unit=" mm" onChange={v => change('line_art_radius_mm', v)} />
            </>}
            <div className="group-label">FEATURE GEOMETRY</div>
            <Toggle label="Adaptive stroke thickening" help="Thickens strokes that may be too narrow to survive optical projection." checked={settings.adaptive_stroke_mm !== null}
              onChange={v => change('adaptive_stroke_mm', v ? 0.4 : null)} />
            {settings.adaptive_stroke_mm !== null && <Slider label="Minimum stroke" help="Target minimum stroke width after adaptive thickening, in millimeters on the card." value={settings.adaptive_stroke_mm}
              min={0.1} max={2} step={0.1} unit=" mm" onChange={v => change('adaptive_stroke_mm', v)} />}
            <Toggle label="Remove tiny marks" help="Suppresses small connected marks below a selected physical feature scale; may remove legitimate details." checked={settings.simplify_min_feature_mm !== null}
              onChange={v => change('simplify_min_feature_mm', v ? 0.5 : null)} />
            {settings.simplify_min_feature_mm !== null && <Slider label="Minimum feature" help="Smallest feature size to preserve in the simplification pass, in millimeters on the card." value={settings.simplify_min_feature_mm}
              min={0.1} max={2} step={0.1} unit=" mm" onChange={v => change('simplify_min_feature_mm', v)} />}
            <div className="select-control"><HelpLabel label="Ink polarity" help="Identifies whether the meaningful line work is darker or brighter than its background." /><select aria-label="Ink polarity" value={settings.ink}
              onChange={e => change('ink', e.target.value as Settings['ink'])}>
              <option value="dark">Dark strokes</option><option value="bright">Bright strokes</option>
            </select></div>
            {ENABLE_OCR_UI && <>
              <div className="group-label">TEXT RECOGNITION</div>
              <Toggle label="Show OCR candidates" help="Show experimental text-region detections, without applying text replacements until explicitly selected." checked={showOCR} onChange={v => {
                if (v) void detectOCR(); else setShowOCR(false)
              }} />
              <div className="microcopy">OCR only runs when toggled on. The image remains unchanged until you apply selections.</div>
            </>}
          </div>
      </aside>}

      <main className="mainpanel">
        {stage !== 'workspace' && <div className="rune-focused-tool-header">
          <button type="button" className="mini-button" onClick={() => setStage('workspace')}>← WORKSPACE</button>
          <span>{stage === 'prepare' ? 'IMAGE EDITOR' : 'SURFACE DESIGN'}</span>
        </div>}
        {stage === 'prepare' && <>
          {!project?.has_source ? <div className="empty-state" onDragOver={e => e.preventDefault()}
            onDrop={e => { e.preventDefault(); void upload(e.dataTransfer.files?.[0]) }}>
            <div className="empty-glyph">◇</div><h2>UPLOAD IMAGE</h2>
            <p>Drop an image here or select Upload Image.</p>
            
          </div> : <>
            <div className="preview-grid">
              <section className="image-card"><div className="image-label">ORIGINAL</div>
                <div className="image-stage"><img src={project.original_url ?? undefined} alt="Original uploaded image" /></div>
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
              <Slider label="Quick-select confidence" help="Minimum recognition confidence for automatically selecting candidate OCR regions." value={confidenceThreshold} min={0} max={100} step={5} unit="%" onChange={setConfidenceThreshold} />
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
          </>}
          <section className="save-panel">
            <div><div className="group-label">SAVE PREPARED TARGET</div></div>
            <div className="save-actions">
              <input aria-label="Saved target name" placeholder="Target version name" value={targetName}
                maxLength={100} onChange={e => setTargetName(e.target.value)} />
              <button className="primary" disabled={!project?.has_source || saveBusy || !targetName.trim()} onClick={() => void saveTarget()}>
                {saveBusy ? 'SAVING…' : 'SAVE TARGET VERSION'}
              </button>
            </div>
          </section>
          {selectedTarget && <div className="saved-message"><strong>✓ SAVED TARGET SELECTED</strong>
            <span>{selectedTarget.name}</span>
            {hasUnsavedImageEdits && <span className="rune-unsaved-note">Live edits differ from this saved target. Save a new target to use them for surface generation.</span>}
            <button className="mini-button" onClick={() => setStage('design')}>GENERATE SURFACE →</button>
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
                    GENERATE SURFACE →
                  </button>
                </div>
              </div>
            </article>)}</div>
          </section>
        </>}

        {stage === 'design' && <>
          <div className="design-grid">
            <section className="design-panel"><div className="rune-design-target-header">
              <div className="group-label">SAVED TARGET</div>
              <button type="button" className="mini-button" onClick={() => setStage('prepare')}>← TARGET IMAGE</button>
            </div>
              {!targets.length && <p>Save a prepared target in the Prepare stage first.</p>}
              <select value={selectedTargetId ?? ''} onChange={e => setSelectedTargetId(e.target.value || null)}>
                <option value="">SELECT SAVED TARGET</option>
                {targets.map(t => <option key={t.target_id} value={t.target_id}>{t.name} — {dateLabel(t.created_at)}</option>)}
              </select>
              {selectedTarget && <img className="design-target-preview" src={selectedTarget.preview_url} alt={selectedTarget.name} />}
              <p className="microcopy">Only the saved target is used for surface generation.</p>
            </section>
            <section className="design-panel"><div className="group-label">MESH RESOLUTION & OPTICAL DESIGN</div>
              <div className="number-control"><HelpLabel label="Surface columns" help="Number of horizontal mesh vertices used to reconstruct the physical optical surface. Increasing this can represent finer geometry but costs memory and optimization time. Independent of detector resolution. The nonlinear mesh stays fixed for the entire run." /><input aria-label="Surface columns" type="number" min={16} max={2048}
                value={columns} aria-invalid={!validInteger(columns, 16, 2048)}
                onChange={e => setColumns(e.target.value)}
                onBlur={() => { if (validInteger(columns, 16, 2048)) setColumns(String(Number(columns))) }} /></div>
              <div className="number-control"><HelpLabel label="Surface rows" help="Number of vertical mesh vertices used for the physical glass surface. More rows increase geometric detail and computation." /><input aria-label="Surface rows" type="number" min={16} max={2048}
                value={rows} aria-invalid={!validInteger(rows, 16, 2048)}
                onChange={e => setRows(e.target.value)}
                onBlur={() => { if (validInteger(rows, 16, 2048)) setRows(String(Number(rows))) }} /></div>
              <div className="number-control"><HelpLabel label="Screen distance (m)" help="Distance from the flat entrance face of the glass to the detector plane. Changing this means solving a different optical surface, not zooming." /><input aria-label="Screen distance (m)" type="number" min={0.20} max={10} step={0.05}
                value={distance} aria-invalid={!validDistance}
                onChange={e => setDistance(e.target.value)}
                onBlur={() => { if (validDistance) setDistance(String(Number(distance))) }} /></div>
              <p className="microcopy">Measured from the flat glass entrance face to the projection screen. Changing this creates a <strong>new optimized surface</strong>; it is not a visual zoom.</p>
              {nativeField('detector_columns','Detector columns','Independent detector width in pixels.','1')}
              {nativeField('detector_rows','Detector rows','Independent detector height in pixels.','1')}
              {nativeField('n_glass','Refractive index','Homogeneous optical material index. Default fused silica.')}
              {nativeField('backing_mm','Minimum backing (mm)','Physical minimum height above flat entrance.')}
              {nativeField('max_thickness_mm','Maximum blank thickness (mm)','Includes 0.25 mm top clearance.')}
              {nativeField('min_radius_mm','Minimum curvature radius (mm)','Physical principal curvature limit.')}
              <div className="group-label">NONLINEAR CONSERVATION</div>
              {nativeField('goal','Target density (%)','Requested contrast mixture; not guaranteed achieved density.')}
              {nativeField('min_step','Minimum density increment (pp)','Smallest continuation increment before numerical termination.')}
              <div className="number-control"><HelpLabel label="Linear preconditioner" help="DCT is the validated baseline. Variable-coefficient multigrid operates inside the linear solve only; no nonlinear remeshing."/><select value={nativeMethod} onChange={e=>setNativeMethod(e.target.value as 'dct'|'multigrid')}><option value="dct">DCT · BASELINE</option><option value="multigrid">VARIABLE-COEFFICIENT MULTIGRID · EXPERIMENTAL</option></select></div>
              <label><input type="checkbox" checked={nativeInexact} onChange={e=>setNativeInexact(e.target.checked)}/> Adaptive inexact Newton</label>
              <label><input type="checkbox" checked={nativeTangent} onChange={e=>setNativeTangent(e.target.checked)}/> Implicit-tangent predictor</label>
              <label><input type="checkbox" checked={nativeStop} onChange={e=>setNativeStop(e.target.checked)}/> Stop outer continuation on sustained effective-density stagnation</label>
              <details><summary>Advanced nonlinear settings</summary>
                {nativeField('allocation','Downward headroom (%)','Initial allocation, remainder upward.')}
                {nativeField('margin_percent','Detector margin per side (%)','Physical detector expansion around aperture.')}
                {nativeField('initial_step','Initial increment (pp)','Initial density step.')}
                {nativeField('max_step','Maximum increment (pp)','Upper continuation increment.')}
                {nativeField('steps_per_trial','Newton updates per trial','Numerical budget, not an image acceptance criterion.','1')}
                {nativeField('linear_maxiter','LSMR iterations','Maximum iterations per linear solve.','1')}
                {nativeField('max_trials','Continuation trial budget','Maximum trial count.','1')}
                {nativeField('predictor_maxiter','Tangent predictor LSMR budget','Used when implicit tangent is enabled.','1')}
                {nativeMethod==='multigrid' && <>{nativeField('reuse_updates','Multigrid reuse count','Maximum uses before rebuilding.','1')}{nativeField('reuse_drift','Multigrid coefficient drift (%)','Rebuild on coefficient change.')}</>}
                {nativeStop && <>{nativeField('warn_gap','Density gap warning (pp)','Informational warning.')}{nativeField('stop_gap','Density gap stop (pp)','Outer continuation only.')}{nativeField('patience','Consecutive stagnant trials','Required before outer termination.','1')}{nativeField('min_gain','Stagnant gain (pp)','Maximum gain counted as stagnant.')}</>}
                <label><input type="checkbox" checked={nativeKeep} onChange={e=>setNativeKeep(e.target.checked)}/> Retain raw irradiance arrays</label>
                <div className="number-control"><HelpLabel label="Exact detector array (.npy, optional)" help="For controlled research, use a finite bottom-up detector array at the specified dimensions. Overrides the saved target density only for this run."/><input type="file" accept=".npy" key={selectedTargetId??'none'} onChange={e=>setNativeDetector(e.target.files?.[0]??null)}/></div>
              </details>
              {!validDesignInputs && <p className="field-warning">Check physical limits, detector dimensions and continuation settings.</p>}
              <p className="microcopy">Direct nonlinear Snell conservation, corner-aware Newton directions and independent optical evaluation. No OT/Ceres, Adam or coarse-to-fine surface optimization. Multigrid, inexact solves and tangent prediction are experimental efficiency options; DCT remains the reference.</p>
              {(Number(columns) * Number(rows) > 350000) && <p className="field-warning">HIGH-COST CONFIGURATION: large meshes can require substantial RAM, computation and 3D viewer memory.</p>}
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
              {isNative && run.native_progress && <div className="microcopy" role="status"><strong>{run.native_progress.event.replaceAll('_',' ').toUpperCase()}</strong>{run.native_progress.trial!=null?` · Trial ${run.native_progress.trial}`:''}{run.native_progress.update!=null?` · Newton ${run.native_progress.update}${run.native_progress.budget?` / ${run.native_progress.budget}`:''}`:''}{run.native_progress.requested!=null?` · Requested ${(100*run.native_progress.requested).toFixed(3)}%`:''}{run.native_progress.applied_rms_um!=null?` · Applied RMS ${run.native_progress.applied_rms_um.toPrecision(4)} µm`:''}{run.native_progress.elapsed_seconds!=null?` · Session ${(run.native_progress.elapsed_seconds/60).toFixed(1)} min`:''}{run.native_progress.stats && <div>Interior RMS {(100*run.native_progress.stats.interior_rms).toFixed(5)}% · analytical det {run.native_progress.stats.min_det_central.toExponential(4)} · discrete det {run.native_progress.stats.min_map_jacobian.toExponential(4)} · boundary {(1e6*run.native_progress.stats.max_boundary_error_m).toFixed(2)} µm</div>}</div>}
              <pre className="run-log">{run.log || 'Waiting for the numerical engine…'}</pre>
              {['queued','running'].includes(run.status) && <button className="mini-button" disabled={run.stop_requested} onClick={() => void cancelOptimization()}>{isNative ? (run.stop_requested?'STOP REQUESTED · FINISHING TRIAL':'STOP AFTER CURRENT TRIAL'):'CANCEL RUN'}</button>}
              {isNative && run.can_resume && <button className="mini-button" disabled={runBusy} onClick={()=>void resumeOptimization()}>RESUME SAVED CHECKPOINT</button>}
              {isNative && run.native_latest && <section className="design-panel" style={{marginTop:16}}>
                <div className="group-label">LATEST COMMITTED CONTINUATION</div>
                <NativeMetrics completion={run.native_latest}/>
                <div className="projection-images"><div className="projection-image-card"><div className="projection-image-title">SOLVER TARGET</div><img src={nativeAssetUrl('target.png')} alt="Exact solver target"/></div><div className="projection-image-card"><div className="projection-image-title">LATEST COMMITTED PROJECTION</div><img src={`${nativeAssetUrl('projection.png')}?stage=${run.native_stage}`} alt="Latest independent projection"/></div></div>
                <div className="tool-row"><a className="mini-button" href={nativeAssetUrl('console.log')} download>FULL CONSOLE</a><a className="mini-button" href={nativeAssetUrl('events.jsonl')} download>STRUCTURED EVENTS</a><a className="mini-button" href={nativeAssetUrl('determinants.npz')} download>DETERMINANT FIELDS</a><a className="mini-button" href={nativeAssetUrl('surface.npz')} download>SURFACE CHECKPOINT</a></div>
              </section>}
              {run.status === 'complete' && <div className="tool-row">
                <button className="primary" onClick={() => { setMeshVariant('original'); setStage('workspace') }}>{isNative?'INSPECT NONLINEAR RESULT →':'INSPECT ORIGINAL RESULT →'}</button>
                {!isNative && refinement.status === 'complete' && variantCatalog.variants.some(v => v.id === 'latest' && v.has_geometry) && <button className="primary"
                  onClick={() => { setMeshVariant('latest'); setStage('workspace') }}>INSPECT LATEST REFINEMENT →</button>}
              </div>}
              {!isNative && run.status === 'complete' && <section className="design-panel" aria-label="Refinement results" style={{ marginTop: 16 }}>
                <div className="group-label">SAVED REFINEMENT RESULTS</div>
                <div className="number-control">
                  <HelpLabel label="Refinement result" help="Choose any completed refinement to review its own training and independent optical measurements. This also selects the surface initially shown in Inspect. New completed refinements are selected automatically; this does not change the preferred saved surface." />
                  <select aria-label="Refinement result" value={meshVariant} onChange={e => {setMeshVariant(e.target.value);setScoreModel('flux');setInspectModel('flux')}}>
                    <option value="original">Original OT/Ceres (no refinement)</option>
                    {variantCatalog.variants.filter(v => v.has_geometry && v.status === 'complete').map(v => <option key={v.id} value={v.id}>
                      {refinementName(v)} · {v.is_latest ? 'Latest' : 'Archived'} · {v.created_at ? dateLabel(v.created_at) : v.id.slice(0,8)}
                    </option>)}
                  </select>
                </div>
                {meshVariant === 'original' ? <OriginalFluxPanel data={originalFlux} loading={originalFlux?.status==='running'} onRetry={() => {
                      if (!project || !run) return
                      void fetch(`/api/projects/${project.project_id}/runs/${run.id}/flux`,{method:'POST'}).then(()=>setMetricRefresh(v=>v+1))
                    }} />
                  : <RefinementPerformance report={variantPerformance} loading={variantPerformanceLoading}
                    model={scoreModel} onModelChange={setScoreModel} accepted={!!selectedVariant?.has_geometry}
                    onRetry={() => {
                      if (!project || !run) return
                      void fetch(`/api/projects/${project.project_id}/runs/${run.id}/variants/${meshVariant}/performance`,
                        {method:'POST'}).then(() => setMetricRefresh(v => v+1)).catch(() => setMetricRefresh(v => v+1))
                    }} />}
                <div className="tool-row"><button type="button" className="mini-button"
                  onClick={() => setStage('workspace')}>INSPECT SELECTED SURFACE</button></div>
              </section>}
              {!isNative && run.status === 'complete' && <section className="design-panel" style={{ marginTop: 16 }}>
                <div className="group-label">HISTORICAL REFINEMENT RECORD</div>
                <p className="microcopy">Previous results and their full logs remain available. New optimization uses nonlinear conservation in Generate Surface above.</p>
                {['queued','running'].includes(refinement.status) && <>
                  <p className="microcopy">REFINEMENT: {refinement.status.toUpperCase()} · {(refinement.progress_percent ?? 0).toFixed(1)}%</p>
                  <button type="button" className="mini-button" onClick={() => void cancelRefinement()}>CANCEL REFINEMENT</button>

                </>}
                {refinement.status !== 'not_started' && <div className="refinement-log-panel">
                  <div className="group-label">REFINEMENT LOG · COMPLETE HISTORY</div>
                  <p className="microcopy">Optimization statistics are recorded every five steps. Scroll inside the log to review earlier steps; the full history remains saved with this refinement.</p>
                  <pre className="run-log refinement-full-log" role="log" aria-label="Refinement step history" tabIndex={0}
                    ref={refinementLogRef} onScroll={event => {
                      const element = event.currentTarget
                      refinementLogFollowTail.current = element.scrollHeight - element.scrollTop - element.clientHeight < 32
                    }}>{refinementFullLog || refinement.log || 'Preparing differentiable rendering…'}</pre>
                </div>}
                {refinement.status === 'complete' && <>
                  <p className="microcopy">Refinement completed: <strong>SURFACE SAVED · AVAILABLE FOR INSPECTION</strong>. Original OT/Ceres geometry is preserved. Compare this candidate with other refinements.</p>
                  <p className="microcopy"><strong>Independent ray verification (informational):</strong> {refinement.report?.quality?.classification?.replaceAll('_',' ') ?? 'Not evaluated'}. Verification does not restrict selection, continuation or export.</p>
                  <p className="microcopy"><strong>Started from:</strong> {refinement.report?.source_variant_id && refinement.report.source_variant_id !== 'original'
                    ? `saved refinement ${refinement.report.source_variant_id}` : 'original OT/Ceres surface'}. The main quality index compares against original OT/Ceres.</p>
                  <p className="microcopy">Select a saved result above for its deterministic flux score; switch to ray-tracing verification for independent Monte Carlo statistics.</p>
                  <p className="microcopy">Each saved result retains its training history and independent ray-trace verification.</p>
                  {/* Per-seed diagnostic ray renders are retained in the experiment JSON, not the normal UI. */}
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

        {stage === 'workspace' && <>
          {!project || run?.status !== 'complete' ? <div className={project ? 'studio-blank-project' : 'studio-welcome'}>
            {project && <div className="rune-object-heading">
              <div><strong>{project.name || 'Untitled Fused-Silica Card'}</strong></div>
            </div>}
            <div className="rune-viewport-frame">
              <WorkspaceObjectViewer mode={project ? 'blank-card' : 'welcome'} dimensions={project?.object.dimensions_mm} overlay={viewportChrome} />
              {projectBusy && <div className="rune-object-loading" role="status" aria-live="polite">
                <span className="rune-object-spinner" aria-hidden="true" />
                <span>{project ? 'Loading object…' : 'Creating object…'}</span>
              </div>}
            </div>
          </div> : <div className="inspect-panel">
            <div className="rune-object-heading">
              <div><strong>{project.name || 'Untitled Card'}</strong></div>
            </div>
            <div className="rune-viewport-frame">
              <GlassViewer key={`${project?.project_id}-${run.id}-${meshVariant}-${run.native_stage??''}`}
                legacyCollar={!isNative}
                plateUrl={selectedHasGeometry ? variantAssetUrl(meshVariant, 'refined_plate.obj') : assetUrl('optimized_plate.obj')}
                surfaceUrl={selectedHasGeometry ? variantAssetUrl(meshVariant, 'refined_surface.obj') : assetUrl('optimized_surface.obj')} overlay={viewportChrome} />
            </div>

            {isNative ? <section className="variant-panel" id="rune-variants" aria-label="Nonlinear surface"><div className="group-label">NONLINEAR CONSERVATION · SAVED SURFACE</div>{run.native_latest && <NativeMetrics completion={run.native_latest}/>}<p className="microcopy">The 3D mesh and export preserve the optimized physical heights and flat entrance face. No post-optimization translation or remeshing.</p>{run.can_resume && <button className="mini-button" onClick={()=>{setStage('design');void resumeOptimization()}}>RESUME SAVED CHECKPOINT</button>}</section> : <section className="variant-panel" id="rune-variants" aria-label="Surface variants">
              <div className="group-label">SURFACE VARIANTS · {variantCatalog.variants.length} RECORDED REFINEMENT ATTEMPTS</div>
              <label className="number-control">Viewing surface
                <select value={meshVariant} onChange={e => {setMeshVariant(e.target.value);setShowProjection(false)}}>
                  <option value="original">Original OT/Ceres surface</option>
                  {variantCatalog.variants.filter(v => v.has_geometry).map(v =>
                    <option key={v.id} value={v.id}>
                      {refinementName(v)} · {v.created_at ? dateLabel(v.created_at) : v.id.slice(0,8)} · {v.is_latest ? 'Latest' : 'Archived'} · {v.report?.quality?.classification?.replaceAll('_',' ') ?? 'Not evaluated'}
                    </option>)}
                </select>
              </label>
              <strong>VIEWING: {meshVariant === 'original' ? 'ORIGINAL OT/CERES SURFACE' : selectedVariant ? `${refinementName(selectedVariant).toUpperCase()} · ${selectedVariant.is_latest ? 'LATEST' : 'ARCHIVED'}${selectedVariant.created_at ? ` · ${dateLabel(selectedVariant.created_at)}` : ''}` : 'LOADING REFINEMENT'}</strong>
              {selectedVariant && <>
                <p className="microcopy">Saved refinement selected. Review deterministic flux accuracy and independent ray-trace verification in Design.</p>
                <RefinementPerformance report={variantPerformance} loading={variantPerformanceLoading}
                  onRetry={() => {
                      if (!project || !run) return
                      void fetch(`/api/projects/${project.project_id}/runs/${run.id}/variants/${meshVariant}/performance`,
                        {method:'POST'}).then(() => setMetricRefresh(v => v+1)).catch(() => setMetricRefresh(v => v+1))
                    }} accepted={!!selectedVariant?.has_geometry}
                    model={scoreModel} onModelChange={setScoreModel} />
                {selectedVariant.report?.convergence && <p className="microcopy">Training loss {selectedVariant.report.convergence.initial_loss.toPrecision(5)} → {selectedVariant.report.convergence.best_loss.toPrecision(5)} · maximum height correction {selectedVariant.report.convergence.max_absolute_correction_um.toFixed(4)} µm</p>}
              </>}
              <p className="microcopy">Preferred surface: <strong>{variantCatalog.preferred_variant === 'original' ? 'ORIGINAL OT/CERES' : preferredVariant ? `${refinementName(preferredVariant).toUpperCase()} · ${preferredVariant.is_latest ? 'LATEST' : 'ARCHIVED'}` : 'LOADING REFINEMENT'}</strong>. Changing the viewed surface does not change the preferred selection.</p>
              <div className="tool-row">
                <button type="button" className="mini-button" disabled={variantBusy || variantCatalog.preferred_variant === meshVariant} onClick={() => void preferVariant(meshVariant)}>SET AS PREFERRED</button>
                <button type="button" className="mini-button" onClick={() => setMeshVariant(variantCatalog.preferred_variant)}>VIEW PREFERRED</button>
                <button type="button" className="mini-button" onClick={() => setVariantRefresh(n => n+1)}>REFRESH HISTORY</button>
              </div>
              <p className="microcopy">All saved candidates remain selectable, including those that did not improve optical quality.</p>
              {variantCatalog.variants.some(v => !v.has_geometry) && <p className="microcopy">Recorded attempts without complete mesh files: {variantCatalog.variants.filter(v => !v.has_geometry).map(v => `${refinementName(v)} · ${v.created_at ? dateLabel(v.created_at) : v.id.slice(0,8)} (${v.status})`).join('; ')}. These remain recorded but cannot be viewed as 3D geometry.</p>}
            </section>}
            <div className="inspect-actions" id="rune-projection">
              <div>
                <div className="group-label">PROJECTION</div>
                <p className="microcopy">Inspect the prepared target beside a deterministic flux projection, or switch to an optional 50-million-ray Monte Carlo image.</p>
                <button type="button" className="primary" aria-expanded={showProjection}
                  onClick={() => setShowProjection(current => !current)}>
                  {showProjection ? 'HIDE PROJECTED IMAGE' : 'INSPECT PROJECTED IMAGE'}
                </button>
              </div>
              <div>
                <div className="group-label" id="rune-export">EXPORT GEOMETRY</div>
                <div className="tool-row">
                  <a className="mini-button" href={selectedHasGeometry ? variantAssetUrl(meshVariant,'refined_plate.stl') : assetUrl('optimized_plate.stl')} download>PLATE STL</a>
                  <a className="mini-button" href={selectedHasGeometry ? variantAssetUrl(meshVariant,'refined_plate.obj') : assetUrl('optimized_plate.obj')} download>PLATE OBJ</a>
                  <a className="mini-button" href={selectedHasGeometry ? variantAssetUrl(meshVariant,'refined_surface.obj') : assetUrl('optimized_surface.obj')} download>SURFACE OBJ</a>
                </div>
              </div>
            </div>
            {showProjection && project && <SimpleProjectionPanel
              key={`${project.project_id}-${run.id}-${meshVariant}`}
              model={inspectModel} onModelChange={setInspectModel}
              targetUrl={isNative?nativeAssetUrl('target.png'):`/api/projects/${project.project_id}/targets/${run.target_id}/preview`}
              projectionUrl={inspectModel==='flux'
                ? (meshVariant==='original'
                  ? `/api/projects/${project.project_id}/runs/${run.id}/flux/projection.png`
                  : variantAssetUrl(meshVariant, 'flux_projection.png'))
                : (meshVariant === 'original' ? assetUrl('projection.png') : variantAssetUrl(meshVariant, 'projection.png'))}
              label={isNative?'NONLINEAR CONSERVATION':meshVariant === 'original' ? 'ORIGINAL OT/CERES' : (selectedVariant ? refinementName(selectedVariant) : 'SELECTED SURFACE')}
              ready={inspectModel==='flux'
                ? (meshVariant==='original' ? (isNative?!!run.native_preview_ready:originalFlux?.status==='ready')
                  : variantPerformance?.status==='ready' && !!variantPerformance?.metrics?.deterministic_flux_1b)
                : (meshVariant === 'original'
                    ? run.projection_status === 'ready' && run.projection_rays === PREVIEW_RAYS
                    : selectedImageAvailable)}
              busy={inspectModel==='flux'
                ? (meshVariant==='original' ? originalFlux?.status==='running'
                  : variantPerformanceLoading || variantPerformance?.status==='running')
                : (meshVariant === 'original' ? run.projection_status === 'rendering' : selectedVariant?.render_status === 'running')}
              error={inspectModel==='flux'
                ? (meshVariant==='original' ? originalFlux?.error : variantPerformance?.error)
                : (meshVariant === 'original' ? run.projection_error : selectedVariant?.render_error)}
              onRender={() => {
                if (inspectModel==='ray') {
                  if (meshVariant==='original') void renderExistingProjection()
                  else void renderCandidate(meshVariant)
                } else if (meshVariant==='original') {
                  void fetch(`/api/projects/${project.project_id}/runs/${run.id}/flux`,{method:'POST'}).then(()=>setMetricRefresh(v=>v+1))
                } else {
                  void fetch(`/api/projects/${project.project_id}/runs/${run.id}/variants/${meshVariant}/performance`,{method:'POST'}).then(()=>setMetricRefresh(v=>v+1))
                }
              }}
              version={`${meshVariant}-${inspectModel}-${run.updated_at ?? ''}-${variantRefresh}-${metricRefresh}-${variantPerformance?.status ?? ''}`}
            />}
          </div>}
        </>}
        {error && <div className="error" role="alert">{error}</div>}
      </main>
    </div>
    <footer>RUNE STUDIO · LOCAL</footer>
  </div>
}
