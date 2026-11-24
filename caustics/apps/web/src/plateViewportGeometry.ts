/**
 * Normalize the rim in the VIEWER ONLY for older Rune Studio exports.
 * Before the exposed-relief hotfix, the perimeter collar was placed at
 * maximum optical height. This made the designed exit surface appear sunk
 * into the flat frame. The corrected exporter places the collar at minimum
 * optical height. Historical OBJ/STL files and their hashes stay untouched.
 *
 * The OBJ format of the Ceres/1C exported solids is deliberately checked:
 * optical vertices, backing vertices, perimeter top vertices, perimeter
 * bottom vertices. An unrecognized mesh is left unchanged.
 */
export function exposedLegacyCollarPreview(plateObj: string, surfaceObj: string): { obj: string; corrected: boolean } {
  const lines = plateObj.split(/\r?\n/)
  const vertexLines: number[] = []
  for (let i = 0; i < lines.length; i++) if (/^v\s/.test(lines[i])) vertexLines.push(i)
  const opticalCount = surfaceObj.split(/\r?\n/).filter(line => /^v\s/.test(line)).length
  const extra = vertexLines.length - 2 * opticalCount
  if (opticalCount < 3 || extra <= 0 || extra % 2 !== 0) return { obj: plateObj, corrected: false }
  const perimeter = extra / 2
  const verts = vertexLines.map(index => lines[index].trim().split(/\s+/).slice(1, 4).map(Number))
  if (verts.some(v => v.length !== 3 || v.some(x => !Number.isFinite(x)))) return { obj: plateObj, corrected: false }
  const optical = verts.slice(0, opticalCount)
  // Avoid spreading large meshes (90k+ vertices) into function arguments.
  let zLow = Infinity, zHigh = -Infinity
  let xLow = Infinity, xHigh = -Infinity, yLow = Infinity, yHigh = -Infinity
  for (const v of optical) {
    zLow = Math.min(zLow, v[2]); zHigh = Math.max(zHigh, v[2])
    xLow = Math.min(xLow, v[0]); xHigh = Math.max(xHigh, v[0])
    yLow = Math.min(yLow, v[1]); yHigh = Math.max(yHigh, v[1])
  }
  if (zHigh - zLow <= 1e-8) return { obj: plateObj, corrected: false }
  const tol = Math.max(1e-8, (zHigh - zLow) * 1e-5)
  const rim = verts.slice(2 * opticalCount, 2 * opticalCount + perimeter)
  const alreadyExposed = rim.every(v => Math.abs(v[2] - zLow) <= tol)
  if (alreadyExposed || !rim.every(v => Math.abs(v[2] - zHigh) <= tol)) return { obj: plateObj, corrected: false }
  if (!rim.some(v => v[0] < xLow - tol || v[0] > xHigh + tol || v[1] < yLow - tol || v[1] > yHigh + tol)) {
    return { obj: plateObj, corrected: false }
  }
  for (let i = 2 * opticalCount; i < 2 * opticalCount + perimeter; i++) {
    const index = vertexLines[i]
    lines[index] = `v ${verts[i][0]} ${verts[i][1]} ${zLow}`
  }
  return { obj: lines.join('\n'), corrected: true }
}
