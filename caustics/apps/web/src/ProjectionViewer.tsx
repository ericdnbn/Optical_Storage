import { useEffect, useState } from 'react'

type Metrics = {
  correlation: number | null
  total_variation_distance: number
  valid_ray_fraction: number
  screen_ray_fraction: number
  rays: number
  metric_pixels: number
  display_pixels: number
  metric_smoothing_px: number
  display_smoothing_px?: number
  projection_distance_m?: number
  density_sha256: string
  surface_obj_sha256: string
  multiscale_correlation?: Record<string, number | null>
  highpass_correlation?: number | null
  edge_correlation?: number | null
  quality_note?: string
  note: string
}

type Diagnostic = {
  id: string
  status: 'queued' | 'running' | 'ready' | 'failed' | 'interrupted'
  rays: number
  smooth_px: number
  image_pixels: number
  seed: number
  distance_m: number
  created_at: string
  updated_at: string
  error?: string | null
  progress_percent?: number
}

type Props = {
  targetUrl: string
  targetName: string
  assetBaseUrl: string
  diagnosticsBaseUrl: string
  distanceM: number
  projectionStatus: string
  projectionError?: string
  updatedAt?: string
  onRenderExisting: () => void
}

type ViewMode = 'projection' | 'irradiance' | 'difference'
const PANELS: Record<ViewMode, { title: string; file: string; description: string }> = {
  projection: { title: 'RAY-TRACED PROJECTION', file: 'projection.png', description: 'Light landing on the projection plane' },
  irradiance: { title: 'EXPECTED IRRADIANCE', file: 'target_irradiance.png', description: 'Floor-adjusted target density, displayed at a shared exposure' },
  difference: { title: 'ABSOLUTE ERROR', file: 'difference.png', description: 'Difference map with boosted contrast, not an absolute brightness scale' },
}
const number = (v: number | null | undefined, digits = 3) =>
  typeof v === 'number' && Number.isFinite(v) ? v.toFixed(digits) : '—'
const percent = (v: number | null | undefined) =>
  typeof v === 'number' && Number.isFinite(v) ? `${(v * 100).toFixed(1)}%` : '—'

async function getJson<T>(url: string, options?: RequestInit): Promise<T> {
  const response = await fetch(url, options)
  if (!response.ok) {
    const body = await response.json().catch(() => ({})) as { detail?: unknown }
    throw new Error(typeof body.detail === 'string' ? body.detail : `HTTP ${response.status}`)
  }
  return response.json() as Promise<T>
}

export default function ProjectionViewer({ targetUrl, targetName, assetBaseUrl,
  diagnosticsBaseUrl, distanceM, projectionStatus, projectionError, updatedAt,
  onRenderExisting }: Props) {
  const [mode, setMode] = useState<ViewMode>('projection')
  const [metrics, setMetrics] = useState<Metrics | null>(null)
  const [diagMetrics, setDiagMetrics] = useState<Metrics | null>(null)
  const [metricsError, setMetricsError] = useState('')
  const [diagnostics, setDiagnostics] = useState<Diagnostic[]>([])
  const [chosenId, setChosenId] = useState('')
  const [rays, setRays] = useState('1000000')
  const [smooth, setSmooth] = useState('0.5')
  const [renderBusy, setRenderBusy] = useState(false)
  const [diagnosticError, setDiagnosticError] = useState('')
  const ready = projectionStatus === 'ready'
  const version = encodeURIComponent(updatedAt ?? '')
  const asset = (file: string) => `${assetBaseUrl}/${file}?v=${version}`
  const selected = diagnostics.find(d => d.id === chosenId && d.status === 'ready')
  const diagAsset = (file: string) => selected
    ? `${diagnosticsBaseUrl}/${selected.id}/assets/${file}?v=${encodeURIComponent(selected.updated_at)}` : ''
  const validRays = /^\d+$/.test(rays) && Number(rays) >= 10000 && Number.isSafeInteger(Number(rays)) && Number(rays) <= 1000000000
  const validSmoothing = smooth.trim() !== '' && Number.isFinite(Number(smooth)) && Number(smooth) >= 0 && Number(smooth) <= 5
  const activelyRendering = diagnostics.some(d => d.status === 'running' || d.status === 'queued')
  const activeDiagnostic = diagnostics.find(d => d.status === 'running' || d.status === 'queued')

  useEffect(() => {
    setMode('projection'); setChosenId(''); setDiagnostics([]); setDiagMetrics(null)
  }, [diagnosticsBaseUrl])

  useEffect(() => {
    const controller = new AbortController()
    setMetrics(null); setMetricsError('')
    if (ready) {
      fetch(asset('metrics.json'), { signal: controller.signal })
        .then(async response => {
          if (!response.ok) throw new Error(`Metrics unavailable (${response.status})`)
          return response.json() as Promise<Metrics>
        })
        .then(data => { if (!controller.signal.aborted) setMetrics(data) })
        .catch(err => { if (!controller.signal.aborted) setMetricsError(String(err)) })
    }
    return () => controller.abort()
    // asset() is derived from these three props; no need to rerun for local edits
  // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [assetBaseUrl, ready, updatedAt])

  // Poll only while a diagnostic is queued/running. Past variants are saved
  // alongside this completed optimization and survive page reloads.
  useEffect(() => {
    let active = true
    let timer: ReturnType<typeof setTimeout> | undefined
    async function refresh() {
      try {
        const list = await getJson<Diagnostic[]>(diagnosticsBaseUrl)
        if (!active) return
        setDiagnostics(list)
        if (list.some(d => d.status === 'queued' || d.status === 'running')) {
          timer = setTimeout(() => { void refresh() }, 1800)
        }
      } catch (err) {
        if (active) setDiagnosticError(err instanceof Error ? err.message : String(err))
      }
    }
    void refresh()
    return () => { active = false; if (timer) clearTimeout(timer) }
  }, [diagnosticsBaseUrl, renderBusy])

  useEffect(() => {
    const controller = new AbortController()
    setDiagMetrics(null)
    if (selected) {
      fetch(diagAsset('metrics.json'), { signal: controller.signal })
        .then(response => { if (!response.ok) throw new Error('Diagnostic metrics unavailable'); return response.json() as Promise<Metrics> })
        .then(data => { if (!controller.signal.aborted) setDiagMetrics(data) })
        .catch(err => { if (!controller.signal.aborted) setDiagnosticError(String(err)) })
    }
    return () => controller.abort()
  // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [diagnosticsBaseUrl, selected?.id, selected?.updated_at])

  async function renderDiagnostic() {
    if (!validRays || !validSmoothing || renderBusy) return
    setRenderBusy(true); setDiagnosticError('')
    try {
      const response = await getJson<{ diagnostic_id: string }>(diagnosticsBaseUrl, {
        method: 'POST', headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ rays: Number(rays), smooth_px: Number(smooth), image_pixels: 512 }),
      })
      // Immediately list it so polling continues until complete.
      const list = await getJson<Diagnostic[]>(diagnosticsBaseUrl)
      setDiagnostics(list)
      setChosenId(response.diagnostic_id)
    } catch (err) {
      setDiagnosticError(err instanceof Error ? err.message : String(err))
    } finally { setRenderBusy(false) }
  }

  async function cancelDiagnostic() {
    if (!activeDiagnostic) return
    try {
      await getJson<{ cancel_requested: boolean }>(`${diagnosticsBaseUrl}/${activeDiagnostic.id}/cancel`, { method: 'POST' })
    } catch (err) {
      setDiagnosticError(err instanceof Error ? err.message : String(err))
    }
  }

  const pane = PANELS[mode]
  const viewingDiagnostic = Boolean(selected)
  const rightAsset = viewingDiagnostic ? diagAsset(pane.file) : asset(pane.file)
  const shownMetrics = viewingDiagnostic ? diagMetrics : metrics

  return <section className="projection-viewer" aria-label="Projection quality">
    <div className="panel-heading"><span>PROJECTED IMAGE / QUALITY LAB</span><span className="muted">IDEAL PARALLEL-LIGHT MODEL</span></div>
    {!ready ? <div className="projection-empty">
      {projectionStatus === 'rendering' ? <><strong>RENDERING BASELINE PROJECTION…</strong>
        <p>The existing surface is being ray-traced. No reoptimization is required.</p></> : <>
        <strong>{projectionStatus === 'failed' ? 'IMAGE RENDER FAILED' : 'BASELINE NOT RENDERED'}</strong>
        <p>{projectionError || 'Generate clean images for this saved run.'}</p>
        <button type="button" className="primary" onClick={onRenderExisting}>GENERATE PROJECTION IMAGES</button>
      </>}
    </div> : <>
      {metrics && (metrics.rays < 10000000 || metrics.metric_smoothing_px !== 0) &&
        <p className="field-warning">This is a legacy projection ({metrics.rays.toLocaleString()} rays, {metrics.metric_smoothing_px} px smoothing).
          The new baseline is at least 10,000,000 rays with 0 px smoothing.
          <button type="button" className="mini-button" onClick={onRenderExisting}>RENDER NEW BASELINE</button>
        </p>}
      <div className="projection-tabs" role="group" aria-label="Image type">
        {(['projection', 'irradiance', 'difference'] as const).map(id =>
          <button key={id} type="button" className={`viewer-mode ${mode === id ? 'active' : ''}`}
            aria-pressed={mode === id} onClick={() => setMode(id)}>
            {id === 'projection' ? 'PROJECTION' : id === 'irradiance' ? 'EXPECTED LIGHT' : 'ERROR MAP'}
          </button>)}
      </div>
      <div className="diagnostic-controls">
        <div className="group-label">RENDERING DIAGNOSTICS · SAME GLASS SURFACE</div>
        <div className="diagnostic-form">
          <label>Ray samples<input type="number" min={10000} max={1000000000} step={1}
            value={rays} aria-invalid={!validRays}
            onChange={e => setRays(e.target.value)}
            onBlur={() => { if (validRays) setRays(String(Number(rays))) }} /></label>
          <label>Smoothing at 256px<select value={smooth} onChange={e => setSmooth(e.target.value)}>
            <option value="0">0 px — raw rays</option><option value="0.25">0.25 px</option>
            <option value="0.5">0.5 px — fine detail</option><option value="1">1.0 px</option>
            <option value="1.5">1.5 px — strong smoothing</option><option value="3">3.0 px — coarse</option>
          </select></label>
          <button type="button" className="primary" disabled={!validRays || !validSmoothing || renderBusy || activelyRendering}
            onClick={() => void renderDiagnostic()}>{renderBusy || activelyRendering ? 'RENDERING…' : '▶ RENDER DIAGNOSTIC'}</button>
        </div>
        {activeDiagnostic && <p className="microcopy" role="status">
          RENDERING: {(activeDiagnostic.progress_percent ?? 0).toFixed(1)}% of {activeDiagnostic.rays.toLocaleString()} rays
          {' '}<button type="button" className="mini-button" onClick={() => void cancelDiagnostic()}>CANCEL RENDER</button>
        </p>}
        <p className="microcopy">A diagnostic never alters the optimized surface or the original run. Each render uses the same fixed random seed (7), so ray-count and smoothing experiments are reproducible. More rays reduce Monte Carlo noise, not optical blur. Runs with tens or hundreds of millions of rays may take a long time; tracing uses bounded-memory batches.</p>
        {diagnostics.length > 0 && <label className="diagnostic-variant">View result
          <select value={chosenId} onChange={e => setChosenId(e.target.value)}>
            <option value="">Original baseline ({metrics?.rays.toLocaleString() ?? "—"} rays · {metrics?.metric_smoothing_px ?? "—"} px)</option>
            {diagnostics.map(d => <option key={d.id} value={d.id} disabled={d.status !== 'ready'}>
              {new Date(d.created_at).toLocaleString()} · {d.rays.toLocaleString()} rays · {d.smooth_px} px · {d.status}
            </option>)}
          </select>
        </label>}
        {diagnostics.filter(d => d.status === 'failed' || d.status === 'interrupted').slice(0, 1).map(d =>
          <p className="field-warning" key={d.id}>Diagnostic {d.status}: {d.error || 'See API logs'}</p>)}
        {diagnosticError && <p className="error" role="alert">{diagnosticError}</p>}
      </div>
      <div className={`projection-images ${viewingDiagnostic ? 'projection-images-three' : ''}`}>
        <div className="projection-image-card">
          <div className="projection-image-title">SAVED PREPARED TARGET</div>
          <a href={targetUrl} target="_blank" rel="noreferrer" title="Open original prepared target">
            <img src={targetUrl} alt={`Saved prepared target: ${targetName}`} />
          </a>
          <p className="microcopy">Unmodified PNG from Prepare</p>
        </div>
        {viewingDiagnostic && <div className="projection-image-card">
          <div className="projection-image-title">ORIGINAL BASELINE</div>
          <a href={asset(pane.file)} target="_blank" rel="noreferrer">
            <img src={asset(pane.file)} alt={`Original baseline ${pane.title}`} />
          </a>
          <p className="microcopy">{metrics?.rays.toLocaleString() ?? "—"} rays · {metrics?.metric_smoothing_px ?? "—"} px smoothing · {number(metrics?.correlation)} global correlation</p>
        </div>}
        <div className="projection-image-card">
          <div className="projection-image-title">{viewingDiagnostic ? 'DIAGNOSTIC / ' : ''}{pane.title}</div>
          <a href={rightAsset} target="_blank" rel="noreferrer" title="Open full-resolution projection">
            <img src={rightAsset} alt={pane.description} />
          </a>
          <p className="microcopy">{viewingDiagnostic ? `${selected?.rays.toLocaleString()} rays · ${selected?.smooth_px} px smoothing` : pane.description}</p>
        </div>
      </div>
      <p className="projection-note">The prepared target is shown exactly as saved. Ray-traced images are histograms of photon landing positions, optionally smoothed. The simulation assumes collimated illumination, a single refractive index, and a faceted exit surface—real sunlight can reduce fine detail further.</p>
      <div className="projection-metrics">
        <div><span>GLOBAL CORRELATION</span><strong>{number(shownMetrics?.correlation)}</strong></div>
        <div><span>HIGH-PASS DETAIL</span><strong>{number(shownMetrics?.highpass_correlation)}</strong></div>
        <div><span>EDGE CORRELATION</span><strong>{number(shownMetrics?.edge_correlation)}</strong></div>
        <div><span>TOTAL VARIATION</span><strong>{number(shownMetrics?.total_variation_distance)}</strong></div>
        <div><span>ON SCREEN</span><strong>{percent(shownMetrics?.screen_ray_fraction)}</strong></div>
        <div><span>SCREEN DISTANCE</span><strong>{number(shownMetrics?.projection_distance_m ?? distanceM, 2)} m</strong></div>
      </div>
      <div className="diagnostic-multiscale">
        <div className="group-label">SCALE-SENSITIVE DETAIL · CORRELATION AT 256 PIXELS</div>
        <div className="scale-grid">{['0.0', '0.5', '1.5', '3.0'].map(sigma =>
          <div key={sigma}><span>{sigma === '0.0' ? 'RAW' : `σ ${sigma} px`}</span>
            <strong>{number(shownMetrics?.multiscale_correlation?.[sigma])}</strong></div>)}
        </div>
        <p className="microcopy">Fine-scale scores can be dominated by sample noise. Compare runs with the same ray count and change only smoothing first; then increase rays to test the noise floor. High-pass and edge scores are diagnostics, not guarantees of readable lettering.</p>
      </div>
      {metricsError && <p className="error">{metricsError}</p>}
      {shownMetrics && <details className="projection-details">
        <summary>SIMULATION DETAILS &amp; FILE PROVENANCE</summary>
        <p>Metric raster: {shownMetrics.metric_pixels} × {shownMetrics.metric_pixels}; Gaussian σ={shownMetrics.metric_smoothing_px} px. Display raster: {shownMetrics.display_pixels} px, smoothing σ={number(shownMetrics.display_smoothing_px)} px.</p>
        <p>Rays: {shownMetrics.rays.toLocaleString()} · valid: {percent(shownMetrics.valid_ray_fraction)} · on-screen: {percent(shownMetrics.screen_ray_fraction)}</p>
        <p>Density SHA-256: <code>{shownMetrics.density_sha256}</code></p>
        <p>Surface SHA-256: <code>{shownMetrics.surface_obj_sha256}</code></p>
        <p>{shownMetrics.quality_note || shownMetrics.note}</p>
      </details>}
    </>}
  </section>
}
