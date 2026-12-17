import { useEffect, useRef, useState, type ReactNode } from 'react'
import * as THREE from 'three'
import { OrbitControls } from 'three/addons/controls/OrbitControls.js'
import { OBJLoader } from 'three/addons/loaders/OBJLoader.js'
import { exposedLegacyCollarPreview } from './plateViewportGeometry'

type GeometryView = 'plate' | 'surface'
type DisplayMode = 'shaded' | 'wireframe'

type MeshDetails = {
  width: number
  height: number
  depth: number
  triangles: number
}

type Session = {
  resetCamera: () => void
  frontCamera: () => void
  group: THREE.Group
  material: THREE.MeshPhysicalMaterial
  centerZ: number
}

type GlassViewerProps = {
  plateUrl: string
  surfaceUrl: string
  overlay?: ReactNode
  legacyCollar?: boolean
}

/**
 * Inspect-only OBJ viewer. No geometry is altered on disk.
 * The meshes exported by our optimizer use millimeters and lie in XY,
 * with the optical relief along Z.
 */
export default function GlassViewer({ plateUrl, surfaceUrl, overlay, legacyCollar = true }: GlassViewerProps) {
  const containerRef = useRef<HTMLDivElement | null>(null)
  const sessionRef = useRef<Session | null>(null)
  const [geometryView, setGeometryView] = useState<GeometryView>('plate')
  const [displayMode, setDisplayMode] = useState<DisplayMode>('shaded')
  const [reliefFactor, setReliefFactor] = useState(1)
  const [details, setDetails] = useState<MeshDetails | null>(null)
  const [loading, setLoading] = useState(true)
  const [error, setError] = useState<string | null>(null)

  const meshUrl = geometryView === 'plate' ? plateUrl : surfaceUrl

  useEffect(() => {
    const mount = containerRef.current
    if (!mount) return

    let active = true
    let frame = 0
    let model: THREE.Group | null = null
    let renderer: THREE.WebGLRenderer | null = null
    let controls: OrbitControls | null = null
    let resizeObserver: ResizeObserver | null = null
    const controller = new AbortController()
    const scene = new THREE.Scene()
    const camera = new THREE.PerspectiveCamera(40, 1, 0.05, 100000)
    camera.up.set(0, 1, 0)
    sessionRef.current = null
    setLoading(true)
    setError(null)
    setDetails(null)

    const disposeModel = (root: THREE.Group) => {
      const geometries = new Set<THREE.BufferGeometry>()
      const materials = new Set<THREE.Material>()
      root.traverse(object => {
        if (object instanceof THREE.Mesh) {
          geometries.add(object.geometry)
          const meshMaterials = Array.isArray(object.material) ? object.material : [object.material]
          meshMaterials.forEach(material => { if (material) materials.add(material) })
        }
      })
      geometries.forEach(geometry => geometry.dispose())
      materials.forEach(material => material.dispose())
    }

    try {
      renderer = new THREE.WebGLRenderer({ antialias: true, alpha: true, powerPreference: 'high-performance' })
      renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2))
      renderer.outputColorSpace = THREE.SRGBColorSpace
      renderer.toneMapping = THREE.ACESFilmicToneMapping
      renderer.toneMappingExposure = 1.35
      renderer.domElement.className = 'glass-viewer-canvas'
      renderer.domElement.setAttribute('aria-label', 'Interactive three-dimensional optical mesh')
      mount.appendChild(renderer.domElement)
    } catch {
      setLoading(false)
      setError('WebGL is unavailable. Enable hardware acceleration in your browser to inspect this mesh.')
      scene.clear()
      return
    }

    const activeRenderer = renderer
    controls = new OrbitControls(camera, activeRenderer.domElement)
    const activeControls = controls
    activeControls.enableDamping = true
    activeControls.dampingFactor = 0.08
    activeControls.screenSpacePanning = true
    activeControls.enablePan = true
    activeControls.enableZoom = true

    scene.add(new THREE.HemisphereLight(0xe1f3ff, 0x183849, 2.3))
    const key = new THREE.DirectionalLight(0xffffff, 3.0)
    key.position.set(-50, 40, 120)
    scene.add(key)
    const rim = new THREE.DirectionalLight(0x67c8f0, 2.0)
    rim.position.set(60, -45, -70)
    scene.add(rim)

    function resize() {
      if (!active) return
      const width = Math.max(1, mount!.clientWidth)
      const height = Math.max(1, mount!.clientHeight)
      camera.aspect = width / height
      camera.updateProjectionMatrix()
      activeRenderer.setSize(width, height, false)
    }
    resize()
    resizeObserver = new ResizeObserver(resize)
    resizeObserver.observe(mount)

    const animate = () => {
      if (!active) return
      activeControls.update()
      activeRenderer.render(scene, camera)
      frame = window.requestAnimationFrame(animate)
    }
    animate()

    async function loadMesh() {
      let loaded: THREE.Group | null = null
      try {
        const response = await fetch(meshUrl, { signal: controller.signal })
        if (!response.ok) throw new Error(`Unable to load saved geometry (HTTP ${response.status}).`)
        let data = await response.text()
        if (!active) return
        if (geometryView === 'plate' && legacyCollar) {
          // A legacy rim is corrected for visual inspection only; never mutate
          // historical OBJ/STL exports or their numerical/provenance records.
          const surfaceResponse = await fetch(surfaceUrl, { signal: controller.signal })
          if (surfaceResponse.ok) {
            const preview = exposedLegacyCollarPreview(data, await surfaceResponse.text())
            data = preview.obj
          }
        }
        loaded = new OBJLoader().parse(data)
        if (!active) { disposeModel(loaded); return }

        let triangles = 0
        let meshCount = 0
        const material = new THREE.MeshPhysicalMaterial({
          color: 0x9acfe5,
          roughness: 0.24,
          metalness: 0.07,
          clearcoat: 0.9,
          clearcoatRoughness: 0.12,
          side: THREE.FrontSide,
          flatShading: true,
          wireframe: displayMode === 'wireframe',
        })

        loaded.traverse(object => {
          if (object instanceof THREE.Mesh) {
            meshCount += 1
            const old = Array.isArray(object.material) ? object.material : [object.material]
            old.forEach(m => m?.dispose())
            object.material = material
            const position = object.geometry.getAttribute('position')
            if (position) {
              triangles += object.geometry.index
                ? object.geometry.index.count / 3
                : position.count / 3
            }
          }
        })
        if (!meshCount) throw new Error('OBJ contains no renderable triangle geometry.')

        const bounds = new THREE.Box3().setFromObject(loaded)
        if (bounds.isEmpty()) throw new Error('OBJ mesh has no finite dimensions.')
        const size = bounds.getSize(new THREE.Vector3())
        const center = bounds.getCenter(new THREE.Vector3())
        if (![size.x, size.y, size.z].every(Number.isFinite)) throw new Error('OBJ mesh has invalid vertex coordinates.')

        // Center the loaded geometry. Scaling optical relief is visual-only,
        // and must be centered around the ORIGINAL surface's midpoint.
        const relief = geometryView === 'surface' ? reliefFactor : 1
        loaded.scale.z = relief
        loaded.position.set(-center.x, -center.y, -center.z * relief)
        scene.add(loaded)
        model = loaded

        const longest = Math.max(size.length(), 1)
        const field = THREE.MathUtils.degToRad(camera.fov)
        const distance = (longest / (2 * Math.tan(field / 2))) * Math.max(1.25, 1.15 / camera.aspect)
        const startPosition = new THREE.Vector3(distance * 0.25, -distance * 0.18, distance * 0.95)
        const resetCamera = () => {
          camera.position.copy(startPosition)
          activeControls.target.set(0, 0, 0)
          camera.lookAt(0, 0, 0)
          activeControls.update()
        }
        const frontCamera = () => {
          camera.position.set(0, 0, distance)
          activeControls.target.set(0, 0, 0)
          camera.lookAt(0, 0, 0)
          activeControls.update()
        }
        activeControls.minDistance = Math.max(0.25, longest * 0.04)
        activeControls.maxDistance = longest * 25
        activeControls.enableDamping = true
        resetCamera()
        sessionRef.current = { resetCamera, frontCamera, group: loaded, material, centerZ: center.z }
        setDetails({ width: size.x, height: size.y, depth: size.z, triangles: Math.round(triangles) })
        setLoading(false)
      } catch (err) {
        if (loaded && loaded !== model) disposeModel(loaded)
        if (!active || controller.signal.aborted) return
        setLoading(false)
        setError(err instanceof Error ? err.message : 'Could not load mesh')
      }
    }
    void loadMesh()

    return () => {
      active = false
      controller.abort()
      window.cancelAnimationFrame(frame)
      resizeObserver?.disconnect()
      activeControls.dispose()
      if (sessionRef.current?.group === model) sessionRef.current = null
      if (model) { scene.remove(model); disposeModel(model) }
      scene.clear()
      activeRenderer.dispose()
      activeRenderer.domElement.remove()
    }
  // Changing the mesh file creates a fresh camera and GPU scene.
  // Material and relief controls update the loaded scene without refetching.
  // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [meshUrl, surfaceUrl, geometryView, legacyCollar])

  useEffect(() => {
    if (sessionRef.current) sessionRef.current.material.wireframe = displayMode === 'wireframe'
  }, [displayMode, details])

  useEffect(() => {
    if (sessionRef.current) {
      const relief = geometryView === 'surface' ? reliefFactor : 1
      sessionRef.current.group.scale.z = relief
      sessionRef.current.group.position.z = -sessionRef.current.centerZ * relief
    }
  }, [reliefFactor, geometryView, details])

  return <section className="glass-viewer" aria-label="Three-dimensional glass viewer">
    <div className="glass-viewer-toolbar">
      <div className="viewer-mode-group" role="group" aria-label="Geometry mode">
        <button type="button" className={`viewer-mode ${geometryView === 'plate' ? 'active' : ''}`}
          aria-pressed={geometryView === 'plate'} onClick={() => setGeometryView('plate')}>COMPLETE PLATE</button>
        <button type="button" className={`viewer-mode ${geometryView === 'surface' ? 'active' : ''}`}
          aria-pressed={geometryView === 'surface'} onClick={() => setGeometryView('surface')}>OPTICAL SURFACE</button>
      </div>
      <div className="viewer-mode-group" role="group" aria-label="Rendering mode">
        <button type="button" className={`viewer-mode ${displayMode === 'shaded' ? 'active' : ''}`}
          aria-pressed={displayMode === 'shaded'} onClick={() => setDisplayMode('shaded')}>SHADED</button>
        <button type="button" className={`viewer-mode ${displayMode === 'wireframe' ? 'active' : ''}`}
          aria-pressed={displayMode === 'wireframe'} onClick={() => setDisplayMode('wireframe')}>WIREFRAME</button>
      </div>
    </div>

    <div className="glass-viewer-stage" ref={containerRef}>
      <div className="viewer-corner viewer-corner-top">RUNE // MESH INSPECTOR</div>
      {overlay}
      <div className="viewer-corner viewer-corner-bottom">XY PLATE · Z RELIEF · UNITS: MM</div>
      {loading && !error && <div className="viewer-message" role="status">LOADING 3D GEOMETRY…</div>}
      {error && <div className="viewer-message viewer-error" role="alert">{error}</div>}
    </div>

    <div className="glass-viewer-footer">
      <div className="viewer-camera-controls" role="group" aria-label="Camera controls">
        <button className="mini-button" type="button" disabled={!details}
          onClick={() => sessionRef.current?.resetCamera()}>RESET VIEW</button>
        <button className="mini-button" type="button" disabled={!details}
          onClick={() => sessionRef.current?.frontCamera()}>FRONT VIEW</button>
      </div>
      <div className="viewer-mesh-stats">
        {details ? <>
          <span>{details.width.toFixed(2)} × {details.height.toFixed(2)} × {details.depth.toFixed(3)} MM</span>
          <span>{details.triangles.toLocaleString()} TRIANGLES</span>
        </> : <span>AWAITING MODEL</span>}
      </div>
    </div>

    {geometryView === 'surface' && <label className="viewer-relief-control">
      <span>RELIEF EXAGGERATION — VISUAL ONLY</span>
      <input type="range" min={1} max={30} step={1} value={reliefFactor}
        onChange={event => setReliefFactor(Number(event.target.value))} />
      <output>{reliefFactor}×</output>
    </label>}
  </section>
}
