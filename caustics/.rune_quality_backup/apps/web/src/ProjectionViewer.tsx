import { useEffect, useState } from 'react'

type Metrics = {
  correlation: number
  total_variation_distance: number
  valid_ray_fraction: number
  screen_ray_fraction: number
  rays: number
  metric_pixels: number
  display_pixels: number
  metric_smoothing_px: number
  density_sha256: string
  surface_obj_sha256: string
  note: string
}

type ProjectionViewerProps = {
  targetUrl: string
  targetName: string
  assetBaseUrl: string
  projectionStatus: string
  projectionError?: string
  updatedAt?: string
  onRenderExisting: () => void
}

type ViewMode = 'projection' | 'irradiance' | 'difference'

const panels: Record<ViewMode, { title: string; file: string; description: string }> = {
  projection: {
    title: 'RAY-TRACED PROJECTION', file: 'projection.png',
    description: 'Simulated light landing on the projection plane',
  },
  irradiance: {
    title: 'EXPECTED IRRADIANCE', file: 'target_irradiance.png',
    description: 'Density including the illumination floor; shown with the same exposure as the projection',
  },
  difference: {
    title: 'ABSOLUTE ERROR', file: 'difference.png',
    description: 'Locally amplified display of pixel differences; use the quantitative metrics for actual error',
  },
}

function metricNumber(value: number | undefined, digits = 3) {
  return typeof value === 'number' && Number.isFinite(value) ? value.toFixed(digits) : '—'
}

function percentage(value: number | undefined) {
  return typeof value === 'number' && Number.isFinite(value)
    ? `${(100 * value).toFixed(1)}%` : '—'
}

export default function ProjectionViewer({
  targetUrl, targetName, assetBaseUrl, projectionStatus, projectionError,
  updatedAt, onRenderExisting,
}: ProjectionViewerProps) {
  const [mode, setMode] = useState<ViewMode>('projection')
  const [metrics, setMetrics] = useState<Metrics | null>(null)
  const [metricsError, setMetricsError] = useState('')
  const ready = projectionStatus === 'ready'
  const rev = encodeURIComponent(updatedAt ?? '')
  const asset = (file: string) => `${assetBaseUrl}/${file}?v=${rev}`

  useEffect(() => {
    setMode('projection')
  }, [assetBaseUrl])

  useEffect(() => {
    const controller = new AbortController()
    setMetrics(null)
    setMetricsError('')
    if (!ready) return () => controller.abort()
    fetch(asset('metrics.json'), { signal: controller.signal })
      .then(async response => {
        if (!response.ok) throw new Error(`Metrics unavailable (${response.status})`)
        return response.json() as Promise<Metrics>
      })
      .then(data => { if (!controller.signal.aborted) setMetrics(data) })
      .catch(error => {
        if (!controller.signal.aborted) setMetricsError(
          error instanceof Error ? error.message : 'Unable to load metrics'
        )
      })
    return () => controller.abort()
  // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [assetBaseUrl, ready, updatedAt])

  if (!ready) return <section className="projection-viewer" aria-label="Ray-traced projection">
    <div className="panel-heading"><span>PROJECTED IMAGE</span><span className="muted">RENDER ASSETS</span></div>
    <div className="projection-empty">
      {projectionStatus === 'rendering' ? <>
        <strong>GENERATING HIGH-RESOLUTION IMAGES…</strong>
        <p>The ray tracer is rendering clean images using the existing optimized surface. The glass is not being re-optimized.</p>
      </> : <>
        <strong>{projectionStatus === 'failed' ? 'IMAGE GENERATION FAILED' : 'CLEAN PREVIEW NOT GENERATED'}</strong>
        <p>{projectionError || 'This surface was generated before Rune Studio added standalone projection images.'}</p>
        <button className="primary" type="button" onClick={onRenderExisting}>
          GENERATE PROJECTION IMAGES
        </button>
        <p className="microcopy">Uses this run’s saved geometry and original ray-sample count. No C++ optimization is required.</p>
      </>}
    </div>
  </section>

  const pane = panels[mode]
  return <section className="projection-viewer" aria-label="Ray-traced projection">
    <div className="panel-heading"><span>PROJECTED IMAGE</span><span className="muted">CLEAN SIMULATION VIEW</span></div>
    <div className="projection-tabs" role="group" aria-label="Projection view">
      {(['projection', 'irradiance', 'difference'] as const).map(id =>
        <button type="button" key={id}
          className={`viewer-mode ${mode === id ? 'active' : ''}`}
          aria-pressed={mode === id} onClick={() => setMode(id)}>
          {id === 'projection' ? 'PROJECTION' : id === 'irradiance' ? 'EXPECTED LIGHT' : 'ERROR MAP'}
        </button>
      )}
    </div>
    <div className="projection-images">
      <div className="projection-image-card">
        <div className="projection-image-title">SAVED PREPARED TARGET</div>
        <a href={targetUrl} target="_blank" rel="noreferrer" title="Open original prepared target at full resolution">
          <img src={targetUrl} alt={`Saved prepared target: ${targetName}`} />
        </a>
        <p className="microcopy">Exact PNG saved in Prepare · {targetName}</p>
      </div>
      <div className="projection-image-card">
        <div className="projection-image-title">{pane.title}</div>
        <a href={asset(pane.file)} target="_blank" rel="noreferrer" title="Open image at its full resolution">
          <img src={asset(pane.file)} alt={pane.description} />
        </a>
        <p className="microcopy">{pane.description}</p>
      </div>
    </div>
    <p className="projection-note">The left image is your saved preparation, not a re-created Matplotlib target. The projection is a ray-count image, smoothed for display; changing its appearance never modifies your optimized glass. Click either image to view the original PNG.</p>
    <div className="projection-metrics">
      <div><span>2D CORRELATION</span><strong>{metricNumber(metrics?.correlation)}</strong></div>
      <div><span>TOTAL VARIATION</span><strong>{metricNumber(metrics?.total_variation_distance)}</strong></div>
      <div><span>VALID RAYS</span><strong>{percentage(metrics?.valid_ray_fraction)}</strong></div>
      <div><span>ON SCREEN</span><strong>{percentage(metrics?.screen_ray_fraction)}</strong></div>
      <div><span>RAY SAMPLES</span><strong>{metrics?.rays.toLocaleString() ?? '—'}</strong></div>
      <div><span>IMAGE RASTER</span><strong>{metrics?.display_pixels ?? '—'} px</strong></div>
    </div>
    {metricsError && <p className="error">{metricsError}</p>}
    {metrics && <details className="projection-details">
      <summary>SIMULATION DETAILS &amp; ASSET VALIDATION</summary>
      <p>Metrics compare ray density against the floor-adjusted irradiance reference at {metrics.metric_pixels} × {metrics.metric_pixels} with {metrics.metric_smoothing_px}px smoothing. The comparison used the saved target density and the current run’s optimized mesh.</p>
      <p>Density SHA-256: <code>{metrics.density_sha256}</code></p>
      <p>Surface SHA-256: <code>{metrics.surface_obj_sha256}</code></p>
      <p>{metrics.note}</p>
    </details>}
  </section>
}
