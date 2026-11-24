type Props = {
  targetUrl: string
  projectionUrl: string
  label: string
  model: 'flux' | 'ray'
  onModelChange: (model:'flux'|'ray') => void
  ready: boolean
  busy?: boolean
  error?: string | null
  version?: string
  onRender: () => void
}

/** Selectable ideal-light forward view; neither model adds display smoothing. */
export default function SimpleProjectionPanel({targetUrl,projectionUrl,label,model,onModelChange,ready,busy,error,version,onRender}:Props) {
  const src=`${projectionUrl}${projectionUrl.includes('?')?'&':'?'}v=${encodeURIComponent(version??'')}`
  return <section className="projection-viewer" aria-label="Prepared target and projected image">
    <div className="panel-heading"><span>PROJECTION COMPARISON</span><span className="muted">IDEAL PARALLEL LIGHT · NO DIGITAL BLUR</span></div>
    <div className="forward-model-toggle" role="group" aria-label="Inspect forward model">
      <button type="button" className={model==='flux'?'mini-button active':'mini-button'} aria-pressed={model==='flux'} onClick={()=>onModelChange('flux')}>DETERMINISTIC FLUX · PRIMARY</button>
      <button type="button" className={model==='ray'?'mini-button active':'mini-button'} aria-pressed={model==='ray'} onClick={()=>onModelChange('ray')}>50M-RAY TRACE · OPTIONAL</button>
    </div>
    <div className="projection-images">
      <div className="projection-image-card"><div className="projection-image-title">PREPARED TARGET</div><img src={targetUrl} alt="Saved prepared target image" /></div>
      <div className="projection-image-card"><div className="projection-image-title">{label} · {model==='flux'?'FLUX PROJECTION':'RAY-TRACED PROJECTION'}</div>
        {ready ? <img src={src} alt={`${model==='flux'?'Deterministic flux':'50-million-ray unsmoothed'} projection of ${label}`} />
          : <div className="projection-empty">
              <strong>{busy ? 'CALCULATING PROJECTION…' : 'PROJECTION NOT YET AVAILABLE'}</strong>
              <p>{model==='flux'
                ? 'The independent forward-only flux renderer integrates projected facets without random ray sampling.'
                : 'The optional Monte Carlo image uses 50 million independent ray samples without Gaussian smoothing.'}</p>
              {!busy && <button type="button" className="primary" onClick={onRender}>{model==='flux'?'COMPUTE FLUX PROJECTION':'RENDER 50M-RAY PROJECTION'}</button>}
              {error && <p className="field-warning" role="alert">{error}</p>}
            </div>}
      </div>
    </div>
  </section>
}
