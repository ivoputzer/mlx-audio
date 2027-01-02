import { execFileSync } from 'node:child_process'
import fs from 'node:fs'
import path from 'node:path'
import { fileURLToPath } from 'node:url'

const __dirname = path.dirname(fileURLToPath(import.meta.url))
const ROOT = path.resolve(__dirname, '..')

export const CANONICAL_AUTHOR = 'Ivo von Putzer Reibegg <ivo.putzer@gmail.com> (https://github.com/ivoputzer)'
export const CANONICAL_LICENSE = 'MIT'
export const CANONICAL_COPYRIGHT = 'Copyright (c) 2026 Ivo von Putzer Reibegg <ivo.putzer@gmail.com>'
export const CANONICAL_REPO_URL = 'git+https://github.com/ivoputzer/mlx-audio.git'
export const CANONICAL_HOMEPAGE = 'https://github.com/ivoputzer/mlx-audio#readme'
export const CANONICAL_BUGS_URL = 'https://github.com/ivoputzer/mlx-audio/issues'
export const SEMVER_RE = /^\d+\.\d+\.\d+(?:-[0-9A-Za-z.-]+)?$/

const DEP_FIELDS = ['dependencies', 'peerDependencies', 'optionalDependencies']

function readJson (absPath) {
  return JSON.parse(fs.readFileSync(absPath, 'utf8'))
}

function writeJson (absPath, data) {
  fs.writeFileSync(absPath, `${JSON.stringify(data, null, 2)}\n`, 'utf8')
}

function buildCanonicalLicenseText () {
  return `MIT License

${CANONICAL_COPYRIGHT}

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
`
}

export function discoverWorkspaces (rootDir = ROOT) {
  const rootPkg = readJson(path.join(rootDir, 'package.json'))
  const patterns = Array.isArray(rootPkg.workspaces) ? rootPkg.workspaces : []
  const discovered = []

  for (let g = 0; g < patterns.length; g++) {
    const pattern = patterns[g]
    if (pattern.endsWith('/*')) {
      const parentRel = pattern.slice(0, -2)
      const parentAbs = path.join(rootDir, parentRel)
      if (!fs.existsSync(parentAbs)) continue
      const children = fs.readdirSync(parentAbs, { withFileTypes: true })
        .filter(d => d.isDirectory())
        .map(d => d.name)
        .sort()
      for (const child of children) {
        const relDir = `${parentRel}/${child}`
        const pkgPath = path.join(rootDir, relDir, 'package.json')
        if (fs.existsSync(pkgPath)) {
          discovered.push({
            dir: relDir,
            group: g,
            pkgPath,
            pkg: readJson(pkgPath)
          })
        }
      }
    } else {
      const pkgPath = path.join(rootDir, pattern, 'package.json')
      if (fs.existsSync(pkgPath)) {
        discovered.push({
          dir: pattern,
          group: g,
          pkgPath,
          pkg: readJson(pkgPath)
        })
      }
    }
  }

  return discovered
}

export function topologicalSortWorkspaces (workspaces) {
  const byName = new Map()
  for (let i = 0; i < workspaces.length; i++) {
    const ws = workspaces[i]
    byName.set(ws.pkg.name, { ...ws, index: i })
  }

  const inDegree = new Map()
  const dependents = new Map()
  for (const name of byName.keys()) {
    inDegree.set(name, 0)
    dependents.set(name, [])
  }

  for (const [name, node] of byName.entries()) {
    const seenInternal = new Set()
    for (const field of DEP_FIELDS) {
      const deps = node.pkg[field]
      if (!deps || typeof deps !== 'object') continue
      for (const depName of Object.keys(deps)) {
        if (byName.has(depName) && depName !== name && !seenInternal.has(depName)) {
          seenInternal.add(depName)
          inDegree.set(name, inDegree.get(name) + 1)
          dependents.get(depName).push(name)
        }
      }
    }
  }

  const compareReady = (aName, bName) => {
    const a = byName.get(aName)
    const b = byName.get(bName)
    if (a.group !== b.group) return a.group - b.group
    return a.index - b.index
  }

  const ready = Array.from(byName.keys())
    .filter(name => inDegree.get(name) === 0)
    .sort(compareReady)

  const sorted = []
  while (ready.length > 0) {
    const currentName = ready.shift()
    sorted.push(byName.get(currentName))
    for (const depOfCurrent of dependents.get(currentName)) {
      const nextDeg = inDegree.get(depOfCurrent) - 1
      inDegree.set(depOfCurrent, nextDeg)
      if (nextDeg === 0) {
        ready.push(depOfCurrent)
        ready.sort(compareReady)
      }
    }
  }

  if (sorted.length !== workspaces.length) {
    const stuck = Array.from(inDegree.entries())
      .filter(([, deg]) => deg > 0)
      .map(([name]) => name)
    throw new Error(`Workspace dependency cycle detected among: ${stuck.join(', ')}`)
  }

  return sorted
}

function applyCanonicalMetadata (pkg, relDir = null) {
  pkg.license = CANONICAL_LICENSE
  pkg.author = CANONICAL_AUTHOR
  pkg.type = 'module'
  pkg.os = ['darwin']
  pkg.cpu = ['arm64']
  pkg.engines = { ...(pkg.engines ?? {}), node: '>=24.0.0' }
  pkg.repository = relDir === null
    ? { type: 'git', url: CANONICAL_REPO_URL }
    : { type: 'git', url: CANONICAL_REPO_URL, directory: relDir }
  pkg.homepage = CANONICAL_HOMEPAGE
  pkg.bugs = { url: CANONICAL_BUGS_URL }
}

function checkCanonicalMetadata (pkg, label, relDir, errors) {
  if (pkg.author !== CANONICAL_AUTHOR) {
    errors.push(`${label}: author mismatch ("${pkg.author}" !== "${CANONICAL_AUTHOR}")`)
  }
  if (pkg.license !== CANONICAL_LICENSE) {
    errors.push(`${label}: license must be "${CANONICAL_LICENSE}", got "${pkg.license}"`)
  }
  if (pkg.type !== 'module') {
    errors.push(`${label}: type must be "module", got "${pkg.type}"`)
  }
  if (!Array.isArray(pkg.os) || pkg.os.length !== 1 || pkg.os[0] !== 'darwin') {
    errors.push(`${label}: os must be ["darwin"]`)
  }
  if (!Array.isArray(pkg.cpu) || pkg.cpu.length !== 1 || pkg.cpu[0] !== 'arm64') {
    errors.push(`${label}: cpu must be ["arm64"]`)
  }
  if (pkg.engines?.node !== '>=24.0.0') {
    errors.push(`${label}: engines.node must be ">=24.0.0"`)
  }
  if (pkg.homepage !== CANONICAL_HOMEPAGE) {
    errors.push(`${label}: homepage must be "${CANONICAL_HOMEPAGE}"`)
  }
  if (pkg.bugs?.url !== CANONICAL_BUGS_URL) {
    errors.push(`${label}: bugs.url must be "${CANONICAL_BUGS_URL}"`)
  }
  if (
    pkg.repository?.type !== 'git' ||
    pkg.repository?.url !== CANONICAL_REPO_URL ||
    (relDir !== null && pkg.repository?.directory !== relDir) ||
    (relDir === null && pkg.repository?.directory !== undefined)
  ) {
    errors.push(`${label}: repository metadata mismatch`)
  }
}

export function checkWorkspaceSync (rootDir = ROOT) {
  const errors = []
  const rootPkg = readJson(path.join(rootDir, 'package.json'))
  const targetVersion = rootPkg.version
  if (!SEMVER_RE.test(targetVersion)) {
    errors.push(`root package.json: invalid semver "${targetVersion}"`)
  }

  checkCanonicalMetadata(rootPkg, 'package.json', null, errors)

  const workspaces = topologicalSortWorkspaces(discoverWorkspaces(rootDir))
  const internalNames = new Set(workspaces.map(w => w.pkg.name))
  const expectedRange = `^${targetVersion}`

  const rootLicensePath = path.join(rootDir, 'LICENSE')
  const expectedLicense = buildCanonicalLicenseText()
  const rootLicense = fs.existsSync(rootLicensePath)
    ? fs.readFileSync(rootLicensePath, 'utf8')
    : ''
  if (rootLicense.trim() !== expectedLicense.trim()) {
    errors.push('LICENSE: root LICENSE does not match canonical MIT copyright text')
  }

  for (const ws of workspaces) {
    const label = `${ws.dir}/package.json`
    if (ws.pkg.version !== targetVersion) {
      errors.push(`${label}: version "${ws.pkg.version}" !== root "${targetVersion}"`)
    }
    checkCanonicalMetadata(ws.pkg, label, ws.dir, errors)

    for (const field of DEP_FIELDS) {
      const deps = ws.pkg[field]
      if (!deps || typeof deps !== 'object') continue
      for (const [depName, range] of Object.entries(deps)) {
        if (internalNames.has(depName) && range !== expectedRange) {
          errors.push(`${label}: ${field}.${depName} ("${range}") !== "${expectedRange}"`)
        }
      }
    }

    const wsLicPath = path.join(rootDir, ws.dir, 'LICENSE')
    if (!fs.existsSync(wsLicPath)) {
      errors.push(`${ws.dir}/LICENSE: missing LICENSE file`)
    } else if (fs.readFileSync(wsLicPath, 'utf8').trim() !== expectedLicense.trim()) {
      errors.push(`${ws.dir}/LICENSE: out of sync with root LICENSE`)
    }
  }

  const lockPath = path.join(rootDir, 'package-lock.json')
  if (fs.existsSync(lockPath)) {
    const lock = readJson(lockPath)
    if (lock.version !== targetVersion) {
      errors.push(`package-lock.json: version "${lock.version}" !== "${targetVersion}"`)
    }
    if (lock.packages?.['']?.version !== targetVersion) {
      errors.push(`package-lock.json: packages[""].version "${lock.packages?.['']?.version}" !== "${targetVersion}"`)
    }
    for (const ws of workspaces) {
      const lockEntry = lock.packages?.[ws.dir]
      if (!lockEntry) {
        errors.push(`package-lock.json: missing packages["${ws.dir}"]`)
        continue
      }
      if (lockEntry.version !== targetVersion) {
        errors.push(`package-lock.json: packages["${ws.dir}"].version "${lockEntry.version}" !== "${targetVersion}"`)
      }
      for (const field of DEP_FIELDS) {
        const deps = lockEntry[field]
        if (!deps || typeof deps !== 'object') continue
        for (const [depName, range] of Object.entries(deps)) {
          if (internalNames.has(depName) && range !== expectedRange) {
            errors.push(`package-lock.json: packages["${ws.dir}"].${field}.${depName} ("${range}") !== "${expectedRange}"`)
          }
        }
      }
    }
  }

  return { ok: errors.length === 0, errors, version: targetVersion, workspaces }
}

export function syncWorkspaceVersion (targetVersionArg = null, rootDir = ROOT) {
  const rootPkgPath = path.join(rootDir, 'package.json')
  const rootPkg = readJson(rootPkgPath)
  const rawVer = (targetVersionArg ?? process.env.npm_new_version ?? rootPkg.version)
    .trim()
    .replace(/^v/, '')

  if (!SEMVER_RE.test(rawVer)) {
    throw new Error(`Invalid target semver version "${rawVer}"`)
  }

  const workspaces = topologicalSortWorkspaces(discoverWorkspaces(rootDir))
  const internalNames = new Set(workspaces.map(w => w.pkg.name))
  const expectedRange = `^${rawVer}`
  const canonicalLicense = buildCanonicalLicenseText()

  rootPkg.version = rawVer
  applyCanonicalMetadata(rootPkg, null)
  writeJson(rootPkgPath, rootPkg)

  const rootLicensePath = path.join(rootDir, 'LICENSE')
  fs.writeFileSync(rootLicensePath, canonicalLicense, 'utf8')

  const staged = ['package.json', 'LICENSE']

  const bumpEntry = entry => {
    entry.version = rawVer
    entry.license = CANONICAL_LICENSE
    for (const field of DEP_FIELDS) {
      if (!entry[field] || typeof entry[field] !== 'object') continue
      for (const depName of Object.keys(entry[field])) {
        if (internalNames.has(depName)) {
          entry[field][depName] = expectedRange
        }
      }
    }
  }

  const lockPath = path.join(rootDir, 'package-lock.json')
  const lock = fs.existsSync(lockPath) ? readJson(lockPath) : null
  if (lock !== null) {
    lock.name = rootPkg.name
    lock.version = rawVer
    if (lock.packages?.['']) {
      lock.packages[''].name = rootPkg.name
      lock.packages[''].version = rawVer
      lock.packages[''].license = CANONICAL_LICENSE
    }
  }

  for (const ws of workspaces) {
    bumpEntry(ws.pkg)
    applyCanonicalMetadata(ws.pkg, ws.dir)
    writeJson(ws.pkgPath, ws.pkg)
    staged.push(`${ws.dir}/package.json`)

    const wsLicensePath = path.join(rootDir, ws.dir, 'LICENSE')
    fs.writeFileSync(wsLicensePath, canonicalLicense, 'utf8')
    staged.push(`${ws.dir}/LICENSE`)

    if (lock?.packages?.[ws.dir]) {
      bumpEntry(lock.packages[ws.dir])
    }
  }

  if (lock !== null) {
    writeJson(lockPath, lock)
    staged.push('package-lock.json')
  }

  if (
    process.env.npm_lifecycle_event === 'version' &&
    process.env.npm_config_git_tag_version !== 'false'
  ) {
    execFileSync('git', ['add', ...staged], { cwd: rootDir })
  }

  return { version: rawVer, workspaces }
}

const isMain = process.argv[1] && path.resolve(process.argv[1]) === fileURLToPath(import.meta.url)
if (isMain) {
  const args = process.argv.slice(2)
  if (args.includes('--topo')) {
    const sorted = topologicalSortWorkspaces(discoverWorkspaces(ROOT))
    for (const ws of sorted) {
      process.stdout.write(`${ws.dir}\n`)
    }
  } else if (args.includes('--check')) {
    const res = checkWorkspaceSync(ROOT)
    if (!res.ok) {
      for (const msg of res.errors) {
        process.stderr.write(`[version:check] ${msg}\n`)
      }
      process.exitCode = 1
    } else {
      process.stdout.write(`[version:check] OK — ${res.workspaces.length} workspaces synchronized at v${res.version}\n`)
    }
  } else {
    const versionArg = args.find(a => !a.startsWith('-')) ?? null
    const synced = syncWorkspaceVersion(versionArg, ROOT)
    process.stdout.write(`[version] Synchronized root + ${synced.workspaces.length} workspaces to v${synced.version}\n`)
  }
}
