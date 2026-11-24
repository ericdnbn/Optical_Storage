import { useEffect, useRef, useState, type ReactNode } from 'react'
import * as THREE from 'three'
import { OrbitControls } from 'three/addons/controls/OrbitControls.js'

type Dimensions = { width: number; height: number; thickness: number }
type Props = {
  mode: 'welcome' | 'blank-card'
  dimensions?: Dimensions
  overlay?: ReactNode
}

type LiveScene = {
  canvas: HTMLCanvasElement
  cardMesh: THREE.Mesh
  cardOutline: THREE.LineSegments
  cardGlass: THREE.MeshPhysicalMaterial
  welcomeGlass: THREE.MeshPhysicalMaterial
  cardOutlineMaterial: THREE.LineBasicMaterial
  reset: () => void
  extent: { current: number }
}

/**
 * Welcome and blank-card share ONE WebGL renderer, scene, and OrbitControls.
 * Switching a template changes object visibility in the render loop instead of
 * destroying the canvas (which previously caused a blank flash and camera reset).
 * The welcome emblem is a showcase, not a saved project or an optical surface.
 */
export default function WorkspaceObjectViewer({ mode, dimensions, overlay }: Props) {
  const mountRef = useRef<HTMLDivElement | null>(null)
  const liveRef = useRef<LiveScene | null>(null)
  const modeRef = useRef(mode)
  modeRef.current = mode
  const [wireframe, setWireframe] = useState(false)
  const [unavailable, setUnavailable] = useState(false)
  const [swapping, setSwapping] = useState(false)
  const previousModeRef = useRef(mode)
  const width = dimensions?.width ?? 63.5
  const height = dimensions?.height ?? 88.9
  const thickness = dimensions?.thickness ?? 3.0

  useEffect(() => {
    const mount = mountRef.current
    if (!mount) return
    let renderer: THREE.WebGLRenderer
    try {
      renderer = new THREE.WebGLRenderer({ alpha: true, antialias: true, powerPreference: 'high-performance' })
    } catch {
      setUnavailable(true)
      return
    }
    setUnavailable(false)
    let disposed = false
    let frame = 0
    renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2))
    renderer.outputColorSpace = THREE.SRGBColorSpace
    renderer.toneMapping = THREE.ACESFilmicToneMapping
    renderer.toneMappingExposure = 1.45
    renderer.domElement.className = 'glass-viewer-canvas'
    mount.appendChild(renderer.domElement)

    const scene = new THREE.Scene()
    const camera = new THREE.PerspectiveCamera(38, 1, .1, 2000)
    const controls = new OrbitControls(camera, renderer.domElement)
    controls.enableDamping = true
    controls.dampingFactor = 0.075
    controls.screenSpacePanning = true
    controls.enablePan = true
    scene.add(new THREE.HemisphereLight(0xe4fbff, 0x102d3c, 2.2))
    const key = new THREE.DirectionalLight(0xffffff, 3.8)
    key.position.set(-75, 100, 110)
    scene.add(key)
    const rim = new THREE.DirectionalLight(0x77dccc, 3)
    rim.position.set(65, -45, -90)
    scene.add(rim)

    const makeGlass = () => new THREE.MeshPhysicalMaterial({
      color: 0xa6dbeb, transparent: true, opacity: 0.79, roughness: 0.12,
      metalness: 0, clearcoat: 0.9, clearcoatRoughness: 0.06,
      wireframe: false, side: THREE.DoubleSide, depthWrite: false,
    })
    const welcomeGlass = makeGlass()
    const cardGlass = makeGlass()
    const outlineMaterial = new THREE.LineBasicMaterial({ color: 0xb9f0f2, transparent: true, opacity: 0.65, depthWrite: false })
    const ringMaterial = new THREE.MeshBasicMaterial({ color: 0x78c8d1, transparent: true, opacity: 0.28, depthWrite: false })

    const geometries: THREE.BufferGeometry[] = []
    const welcome = new THREE.Group()
    const stroke = (x: number, y: number, z: number, sx: number, sy: number, sz: number, angle = 0) => {
      const geometry = new THREE.BoxGeometry(sx, sy, sz)
      geometries.push(geometry)
      const mesh = new THREE.Mesh(geometry, welcomeGlass)
      mesh.position.set(x, y, z)
      mesh.rotation.z = angle
      welcome.add(mesh)
    }
    stroke(-14, 0, 0, 8, 68, 8)
    stroke(4, 29, 0, 38, 8, 8)
    stroke(19, 14, 0, 8, 31, 8)
    stroke(5, -3, 0, 35, 8, 8)
    stroke(7, -19, 0, 8, 39, 8, -0.7)
    const ringGeometry = new THREE.TorusGeometry(42, 0.9, 5, 96)
    geometries.push(ringGeometry)
    welcome.add(new THREE.Mesh(ringGeometry, ringMaterial))
    scene.add(welcome)

    const card = new THREE.Group()
    const cardGeometry = new THREE.BoxGeometry(width, height, thickness)
    const outlineGeometry = new THREE.EdgesGeometry(cardGeometry)
    const cardMesh = new THREE.Mesh(cardGeometry, cardGlass)
    const cardOutline = new THREE.LineSegments(outlineGeometry, outlineMaterial)
    card.add(cardMesh, cardOutline)
    scene.add(card)
    const extent = { current: Math.max(width, height, 60) }
    const reset = () => {
      const distance = extent.current * 1.8
      camera.position.set(distance * 0.25, -distance * 0.10, distance)
      controls.target.set(0, 0, 0)
      controls.update()
    }
    reset()
    controls.minDistance = extent.current * 0.4
    controls.maxDistance = extent.current * 16
    liveRef.current = { canvas: renderer.domElement, cardMesh, cardOutline, cardGlass, welcomeGlass, cardOutlineMaterial: outlineMaterial, reset, extent }

    const resize = () => {
      if (disposed) return
      const w = Math.max(1, mount.clientWidth)
      const h = Math.max(1, mount.clientHeight)
      camera.aspect = w / h
      camera.updateProjectionMatrix()
      renderer.setSize(w, h, false)
    }
    const observer = new ResizeObserver(resize)
    observer.observe(mount)
    resize()

    // Both objects exist from the first frame. Fade the geometries rather than
    // replacing the renderer, resetting OrbitControls, or blanking the viewport.
    let welcomeAmount = modeRef.current === 'welcome' ? 1 : 0
    let lastTime: number | null = null
    const animate = (time: number) => {
      if (disposed) return
      const elapsed = lastTime === null ? 0 : Math.min(0.05, (time - lastTime) / 1000)
      lastTime = time
      const target = modeRef.current === 'welcome' ? 1 : 0
      welcomeAmount += (target - welcomeAmount) * Math.min(1, elapsed * 8)
      if (Math.abs(target - welcomeAmount) < 0.002) welcomeAmount = target
      const cardAmount = 1 - welcomeAmount
      welcome.visible = welcomeAmount > 0.002
      card.visible = cardAmount > 0.002
      welcomeGlass.opacity = 0.79 * welcomeAmount
      ringMaterial.opacity = 0.28 * welcomeAmount
      cardGlass.opacity = 0.79 * cardAmount
      outlineMaterial.opacity = 0.65 * cardAmount
      controls.update()
      renderer.render(scene, camera)
      frame = requestAnimationFrame(animate)
    }
    frame = requestAnimationFrame(animate)

    return () => {
      disposed = true
      cancelAnimationFrame(frame)
      observer.disconnect()
      controls.dispose()
      liveRef.current = null
      geometries.forEach(geometry => geometry.dispose())
      cardMesh.geometry.dispose()
      cardOutline.geometry.dispose()
      welcomeGlass.dispose()
      cardGlass.dispose()
      outlineMaterial.dispose()
      ringMaterial.dispose()
      scene.clear()
      renderer.dispose()
      renderer.domElement.remove()
    }
    // Deliberately initialize the renderer only once, even if mode/dimensions change.
  }, [])

  useEffect(() => {
    const live = liveRef.current
    if (!live) return
    // Update only the card's geometry, not the WebGL renderer or camera.
    const geometry = new THREE.BoxGeometry(width, height, thickness)
    const outline = new THREE.EdgesGeometry(geometry)
    live.cardMesh.geometry.dispose()
    live.cardOutline.geometry.dispose()
    live.cardMesh.geometry = geometry
    live.cardOutline.geometry = outline
    live.extent.current = Math.max(width, height, 60)
  }, [width, height, thickness])

  useEffect(() => {
    const live = liveRef.current
    if (!live) return
    live.cardGlass.wireframe = wireframe
    live.welcomeGlass.wireframe = wireframe
  }, [wireframe])

  useEffect(() => {
    if (previousModeRef.current === mode) return
    previousModeRef.current = mode
    setSwapping(true)
    const timer = window.setTimeout(() => setSwapping(false), 470)
    return () => window.clearTimeout(timer)
  }, [mode])

  useEffect(() => {
    liveRef.current?.canvas.setAttribute('aria-label', mode === 'welcome'
      ? 'Rotatable Rune Studio placeholder emblem'
      : 'Rotatable blank fused silica card')
  }, [mode])

  return <section className="glass-viewer object-first-viewer" aria-label="Rune Studio object workspace viewport">
    <div className="glass-viewer-toolbar">
      <strong>{mode === 'welcome' ? 'RUNE STUDIO / SHOWCASE' : 'FUSED-SILICA CARD / BASE GEOMETRY'}</strong>
      <div className="viewer-mode-group">
        <button type="button" className={`viewer-mode ${wireframe ? 'active' : ''}`}
          aria-pressed={wireframe} onClick={() => setWireframe(value => !value)}>WIREFRAME</button>
        <button type="button" className="viewer-mode" onClick={() => liveRef.current?.reset()}>RESET VIEW</button>
      </div>
    </div>
    <div className="glass-viewer-stage object-first-stage" ref={mountRef}>
      {overlay}
      <div className="viewer-corner viewer-corner-top">{mode === 'welcome' ? 'DEMO OBJECT / NO PROJECT' : 'UNMODIFIED / NO OPTICAL SURFACE'}</div>
      {swapping && <div className="rune-viewer-buffer" role="status" aria-live="polite">
        <span className="rune-object-spinner" aria-hidden="true" /> Loading object…
      </div>}
      {unavailable && <div className="viewer-message viewer-error">3D acceleration is unavailable. The template can still be created.</div>}
    </div>
    <div className={`glass-viewer-footer${mode === 'welcome' ? ' rune-welcome-footer' : ''}`}>
      <span className="viewer-mesh-stats">{mode === 'welcome' ? 'RUNE STUDIO · SHOWCASE' : `${width.toFixed(1)} × ${height.toFixed(1)} × ${thickness.toFixed(1)} MM · NOMINAL BASE`}</span>
      {mode === 'welcome' && <span className="rune-welcome-footer-hint">Choose object template to begin.</span>}
      <span className="viewer-mesh-stats">DRAG · ZOOM</span>
    </div>
  </section>
}
