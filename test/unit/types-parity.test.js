import assert from 'node:assert/strict'
import { execFileSync } from 'node:child_process'
import fs from 'node:fs'
import os from 'node:os'
import path from 'node:path'
import { describe, it } from 'node:test'
import { fileURLToPath } from 'node:url'

import {
  CANONICAL_AUTHOR,
  checkWorkspaceSync,
  syncWorkspaceVersion,
  topologicalSortWorkspaces
} from '../../scripts/version.js'

const __dirname = path.dirname(fileURLToPath(import.meta.url))
const ROOT = path.resolve(__dirname, '../..')
const ROOT_PKG = JSON.parse(fs.readFileSync(path.join(ROOT, 'package.json'), 'utf8'))
const SEMVER_RE = /^\d+\.\d+\.\d+(?:-[0-9A-Za-z.-]+)?(?:\+[0-9A-Za-z.-]+)?$/
const SEMVER_RANGE_RE = /^\^?\d+\.\d+\.\d+(?:-[0-9A-Za-z.-]+)?$/

const WORKSPACES = [
  {
    dir: 'packages/audio',
    name: 'mlx-audio',
    entrypoints: [
      ['mlx-audio', 'index.d.ts'],
      ['mlx-audio/wav', 'lib/wav.d.ts'],
      ['mlx-audio/dsp', 'lib/dsp.d.ts'],
      ['mlx-audio/mel', 'lib/mel.d.ts'],
      ['mlx-audio/macos', 'lib/macos.d.ts']
    ],
    privatePath: 'mlx-audio/lib/_internal.js'
  },
  {
    dir: 'packages/vad',
    name: 'mlx-vad',
    entrypoints: [
      ['mlx-vad', 'index.d.ts'],
      ['mlx-vad/silero', 'lib/silero.d.ts']
    ],
    privatePath: 'mlx-vad/lib/vad.js'
  },
  {
    dir: 'packages/stt',
    name: 'mlx-stt',
    entrypoints: [
      ['mlx-stt', 'index.d.ts'],
      ['mlx-stt/whisper', 'lib/whisper.d.ts'],
      ['mlx-stt/moonshine', 'lib/moonshine.d.ts'],
      ['mlx-stt/align', 'lib/align.d.ts'],
      ['mlx-stt/tokenizer', 'lib/tokenizer.d.ts'],
      ['mlx-stt/format', 'lib/format.d.ts']
    ],
    privatePath: 'mlx-stt/lib/cli.js',
    bin: ['mlx-stt', 'packages/stt/bin/mlx-stt.js']
  },
  {
    dir: 'packages/tts',
    name: 'mlx-tts',
    entrypoints: [
      ['mlx-tts', 'index.d.ts'],
      ['mlx-tts/layers', 'lib/layers.d.ts'],
      ['mlx-tts/tokenizer', 'lib/tokenizer.d.ts'],
      ['mlx-tts/phonemize', 'lib/phonemize.d.ts'],
      ['mlx-tts/kokoro', 'lib/kokoro.d.ts'],
      ['mlx-tts/synthesize', 'lib/synthesize.d.ts'],
      ['mlx-tts/cli', 'lib/cli.d.ts']
    ],
    privatePath: 'mlx-tts/lib/kokoro.js',
    bin: ['mlx-tts', 'packages/tts/bin/mlx-tts.js']
  },
  {
    dir: 'packages/voice',
    name: 'mlx-voice',
    entrypoints: [
      ['mlx-voice', 'index.d.ts'],
      ['mlx-voice/session', 'lib/session.d.ts'],
      ['mlx-voice/cli', 'lib/cli.d.ts']
    ],
    privatePath: 'mlx-voice/lib/session.js',
    bin: ['mlx-voice', 'packages/voice/bin/mlx-voice.js']
  },
  {
    dir: 'seo/whisper',
    name: 'mlx-whisper',
    entrypoints: [
      ['mlx-whisper', 'index.d.ts']
    ],
    bin: ['mlx-whisper', 'seo/whisper/bin/mlx-whisper.js']
  },
  {
    dir: 'seo/moonshine',
    name: 'mlx-moonshine',
    entrypoints: [
      ['mlx-moonshine', 'index.d.ts']
    ],
    bin: ['mlx-moonshine', 'seo/moonshine/bin/mlx-moonshine.js']
  },
  {
    dir: 'seo/transcribe',
    name: 'mlx-transcribe',
    entrypoints: [
      ['mlx-transcribe', 'index.d.ts']
    ],
    bin: ['mlx-transcribe', 'seo/transcribe/bin/mlx-transcribe.js']
  },
  {
    dir: 'seo/metal-stt',
    name: 'metal-stt',
    entrypoints: [
      ['metal-stt', 'index.d.ts']
    ],
    bin: ['metal-stt', 'seo/metal-stt/bin/metal-stt.js']
  },
  {
    dir: 'seo/kokoro',
    name: 'mlx-kokoro',
    entrypoints: [
      ['mlx-kokoro', 'index.d.ts']
    ],
    bin: ['mlx-kokoro', 'seo/kokoro/bin/mlx-kokoro.js']
  },
  {
    dir: 'seo/say',
    name: 'mlx-say',
    entrypoints: [
      ['mlx-say', 'index.d.ts']
    ],
    bin: ['mlx-say', 'seo/say/bin/mlx-say.js']
  },
  {
    dir: 'seo/metal-tts',
    name: 'metal-tts',
    entrypoints: [
      ['metal-tts', 'index.d.ts']
    ],
    bin: ['metal-tts', 'seo/metal-tts/bin/metal-tts.js']
  }
]

const INTERNAL_WORKSPACE_NAMES = new Set(WORKSPACES.map(ws => ws.name))

describe('Monorepo Package Metadata, Subpath Encapsulation, Tarball Assets, CLI Bins & .d.ts Parity (All 12 Workspaces)', () => {
  it('enforces semver validity, author, MIT license, OIDC repository.directory, files whitelist, and darwin-arm64 engines across all 12 workspaces', () => {
    assert.equal(WORKSPACES.length, 12)
    assert.match(ROOT_PKG.version, SEMVER_RE)

    for (const ws of WORKSPACES) {
      const wsRoot = path.join(ROOT, ws.dir)
      const pkgPath = path.join(wsRoot, 'package.json')
      const pkg = JSON.parse(fs.readFileSync(pkgPath, 'utf8'))

      assert.equal(pkg.name, ws.name)
      assert.match(pkg.version, SEMVER_RE, `${ws.name} version (${pkg.version}) must be valid semver`)
      assert.ok(
        typeof pkg.author === 'string' && pkg.author.startsWith('Ivo von Putzer Reibegg'),
        `${ws.name} author must start with "Ivo von Putzer Reibegg"`
      )
      assert.equal(pkg.license, 'MIT')
      assert.equal(pkg.type, 'module')
      assert.deepEqual(pkg.os, ['darwin'])
      assert.deepEqual(pkg.cpu, ['arm64'])
      assert.equal(pkg.engines?.node, '>=24.0.0')
      assert.deepEqual(pkg.repository, {
        type: 'git',
        url: 'git+https://github.com/ivoputzer/mlx-audio.git',
        directory: ws.dir
      })

      for (const [depName, depRange] of Object.entries(pkg.dependencies ?? {})) {
        if (INTERNAL_WORKSPACE_NAMES.has(depName)) {
          assert.match(
            depRange,
            SEMVER_RANGE_RE,
            `${ws.name} internal dependency "${depName}" (${depRange}) must be a valid semver range`
          )
        }
      }

      assert.ok(Array.isArray(pkg.files) && pkg.files.length >= 4, `${ws.name} must define a files whitelist`)
      for (const entry of pkg.files) {
        assert.equal(/test|\.github|coverage/.test(entry), false, `Forbidden entry "${entry}" in ${ws.name} files`)
        assert.equal(fs.existsSync(path.join(wsRoot, entry)), true, `Missing whitelisted file "${entry}" in ${ws.dir}`)
      }

      const licText = fs.readFileSync(path.join(wsRoot, 'LICENSE'), 'utf8')
      assert.ok(licText.includes('Ivo von Putzer Reibegg'))
    }

    // Verify `npm pack --dry-run --json` packages embedded Brotli assets & NOTICE in `mlx-stt` and `mlx-tts`
    const packCache = fs.mkdtempSync(path.join(os.tmpdir(), 'mlx-audio-pack-parity-'))
    try {
      const packRaw = execFileSync(
        'npm',
        ['pack', '--dry-run', '--json', '--workspace=packages/stt', '--cache', packCache],
        { cwd: ROOT, encoding: 'utf8' }
      )
      const packJson = JSON.parse(packRaw)
      const packedPaths = new Set((packJson[0]?.files ?? []).map(f => f.path))
      assert.equal(packedPaths.has('assets/tiktoken.bin.br'), true)
      assert.equal(packedPaths.has('index.js'), true)
      assert.equal(packedPaths.has('index.d.ts'), true)
      assert.equal(packedPaths.has('LICENSE'), true)

      const ttsPackRaw = execFileSync(
        'npm',
        ['pack', '--dry-run', '--json', '--workspace=packages/tts', '--cache', packCache],
        { cwd: ROOT, encoding: 'utf8' }
      )
      const ttsPackJson = JSON.parse(ttsPackRaw)
      const ttsFiles = ttsPackJson[0]?.files ?? []
      const ttsPackedPaths = new Set(ttsFiles.map(f => f.path))
      assert.equal(ttsPackedPaths.has('assets/en_lexicon.bin.br'), true)
      assert.equal(ttsPackedPaths.has('NOTICE'), true)
      assert.equal(ttsPackedPaths.has('index.js'), true)
      assert.equal(ttsPackedPaths.has('index.d.ts'), true)
      assert.equal(ttsPackedPaths.has('LICENSE'), true)
      assert.equal(ttsFiles.some(f => f.path.includes('build-en-lexicon')), false)

      const noticeText = fs.readFileSync(path.join(ROOT, 'packages/tts/NOTICE'), 'utf8')
      assert.ok(noticeText.includes('hexgrad/misaki'))
      assert.ok(noticeText.includes('Apache License, Version 2.0'))
    } finally {
      fs.rmSync(packCache, { recursive: true, force: true })
    }
  })

  it('verifies runtime exports match .d.ts declarations and blocks unexported internal paths across all 12 workspaces', async () => {
    const sttDts = fs.readFileSync(path.join(ROOT, 'packages/stt/index.d.ts'), 'utf8')
    const moonshineDts = fs.readFileSync(path.join(ROOT, 'packages/stt/lib/moonshine.d.ts'), 'utf8')
    const ttsDts = fs.readFileSync(path.join(ROOT, 'packages/tts/index.d.ts'), 'utf8')
    const kokoroDts = fs.readFileSync(path.join(ROOT, 'packages/tts/lib/kokoro.d.ts'), 'utf8')

    for (const ws of WORKSPACES) {
      const wsPkg = JSON.parse(fs.readFileSync(path.join(ROOT, ws.dir, 'package.json'), 'utf8'))
      if (ws.privatePath) {
        await assert.rejects(
          () => import(ws.privatePath),
          err => err.code === 'ERR_PACKAGE_PATH_NOT_EXPORTED'
        )
      }

      for (const [specifier, relDts] of ws.entrypoints) {
        const mod = await import(specifier)
        if (relDts === 'index.d.ts') {
          assert.equal(mod.version, wsPkg.version, `Runtime version export of "${specifier}" must match own package.json`)
        }
        const dtsPath = path.join(ROOT, ws.dir, relDts)
        const rawDts = fs.readFileSync(dtsPath, 'utf8')

        let effectiveDts = rawDts
        if (rawDts.includes("export * from 'mlx-stt'")) {
          effectiveDts += `\n${sttDts}`
        }
        if (rawDts.includes("export * from 'mlx-stt/moonshine'")) {
          effectiveDts += `\n${moonshineDts}`
        }
        if (rawDts.includes("export * from 'mlx-tts'")) {
          effectiveDts += `\n${ttsDts}`
        }
        if (rawDts.includes("export * from 'mlx-tts/kokoro'")) {
          effectiveDts += `\n${kokoroDts}`
        }

        for (const key of Object.keys(mod)) {
          assert.ok(
            effectiveDts.includes(key),
            `Export "${key}" of "${specifier}" must be declared in ${ws.dir}/${relDts}`
          )
        }
      }
    }

    const sttMod = await import('mlx-stt')
    const whisperMod = await import('mlx-whisper')
    const moonshineMod = await import('mlx-moonshine')
    const transcribeMod = await import('mlx-transcribe')
    const metalSttMod = await import('metal-stt')
    const ttsMod = await import('mlx-tts')
    const kokoroMod = await import('mlx-kokoro')
    const sayMod = await import('mlx-say')
    const metalTtsMod = await import('metal-tts')

    assert.equal(whisperMod.Whisper, sttMod.Whisper)
    assert.equal(moonshineMod.Moonshine, sttMod.Moonshine)
    assert.equal(moonshineMod.transcribeMoonshine, sttMod.transcribeMoonshine)
    assert.equal(moonshineMod.transcribe, sttMod.transcribe)
    assert.equal(transcribeMod.transcribe, sttMod.transcribe)
    assert.equal(metalSttMod.transcribe, sttMod.transcribe)
    assert.equal(kokoroMod.synthesizeKokoro, ttsMod.synthesizeKokoro)
    assert.equal(sayMod.synthesize, ttsMod.synthesize)
    assert.equal(metalTtsMod.synthesize, ttsMod.synthesize)
  })

  it('verifies scripts/version.js --topo topological order and cd.yml dynamic verification & OIDC gates', () => {
    const topoOut = execFileSync(
      process.execPath,
      [path.join(ROOT, 'scripts/version.js'), '--topo'],
      { cwd: ROOT, encoding: 'utf8' }
    )
    const topoDirs = topoOut.trim().split('\n')
    assert.equal(topoDirs.length, WORKSPACES.length)
    assert.deepEqual(new Set(topoDirs), new Set(WORKSPACES.map(w => w.dir)))

    const indexByName = new Map()
    const pkgsByDir = new Map()
    for (let i = 0; i < topoDirs.length; i++) {
      const dir = topoDirs[i]
      const pkg = JSON.parse(fs.readFileSync(path.join(ROOT, dir, 'package.json'), 'utf8'))
      indexByName.set(pkg.name, i)
      pkgsByDir.set(dir, pkg)
    }
    for (const [dir, pkg] of pkgsByDir.entries()) {
      const selfIdx = indexByName.get(pkg.name)
      for (const depName of Object.keys(pkg.dependencies ?? {})) {
        if (indexByName.has(depName)) {
          assert.ok(
            indexByName.get(depName) < selfIdx,
            `Topological order violation: "${depName}" must precede "${pkg.name}" (${dir})`
          )
        }
      }
    }

    const cdYml = fs.readFileSync(path.join(ROOT, '.github/workflows/cd.yml'), 'utf8')
    assert.ok(cdYml.includes('runs-on: macos-15'), 'cd.yml must target macos-15')
    assert.ok(cdYml.includes('node-version: 24'), 'cd.yml must target Node.js 24')
    assert.ok(cdYml.includes('npm run test:coverage'), 'cd.yml must run npm run test:coverage')
    assert.ok(cdYml.includes('node scripts/version.js --check'), 'cd.yml must verify workspace metadata sync')
    assert.ok(cdYml.includes('node scripts/version.js --topo'), 'cd.yml must source publish order from scripts/version.js --topo')
    assert.ok(cdYml.includes('[[ "$VER" == "0.0.0" ]]'), 'cd.yml must skip placeholder 0.0.0 versions')
    assert.ok(cdYml.includes('--tag draft --provenance --access public'), 'cd.yml must publish prerelease drafts under --tag draft')
  })

  it('executes all 10 CLI bin wrappers (--version and invalid flag non-zero exit)', () => {
    let binCount = 0
    for (const ws of WORKSPACES) {
      if (!ws.bin) continue
      binCount++
      const [binName, relBin] = ws.bin
      const wsPkg = JSON.parse(fs.readFileSync(path.join(ROOT, ws.dir, 'package.json'), 'utf8'))
      const absBin = path.join(ROOT, relBin)
      const out = execFileSync(process.execPath, [absBin, '--version'], { encoding: 'utf8' })
      assert.equal(out, `${binName} v${wsPkg.version}\n`)

      assert.throws(
        () => execFileSync(process.execPath, [absBin, '--bad-flag'], { encoding: 'utf8', stdio: 'pipe' }),
        err => err.status === 1
      )
    }
    assert.equal(binCount, 10)
  })

  it('exercises scripts/version.js sync, --check drift detection, prerelease versions, and cycle detection on an isolated fixture', () => {
    assert.throws(
      () => topologicalSortWorkspaces([
        { dir: 'packages/a', group: 0, pkg: { name: 'pkg-a', dependencies: { 'pkg-b': '^0.1.0' } } },
        { dir: 'packages/b', group: 0, pkg: { name: 'pkg-b', dependencies: { 'pkg-a': '^0.1.0' } } }
      ]),
      /cycle/i
    )

    const tmpRoot = fs.mkdtempSync(path.join(os.tmpdir(), 'mlx-version-sync-'))
    try {
      fs.mkdirSync(path.join(tmpRoot, 'packages/alpha'), { recursive: true })
      fs.mkdirSync(path.join(tmpRoot, 'packages/beta'), { recursive: true })
      fs.writeFileSync(path.join(tmpRoot, 'package.json'), JSON.stringify({
        name: 'fixture-root',
        version: '0.1.0',
        private: true,
        workspaces: ['packages/*']
      }))
      fs.writeFileSync(path.join(tmpRoot, 'packages/alpha/package.json'), JSON.stringify({
        name: 'fixture-alpha',
        version: '0.0.1'
      }))
      fs.writeFileSync(path.join(tmpRoot, 'packages/beta/package.json'), JSON.stringify({
        name: 'fixture-beta',
        version: '0.0.1',
        dependencies: { 'fixture-alpha': '^0.0.1' }
      }))
      fs.writeFileSync(path.join(tmpRoot, 'package-lock.json'), JSON.stringify({
        name: 'fixture-root',
        version: '0.0.1',
        packages: {
          '': { name: 'fixture-root', version: '0.0.1' },
          'packages/alpha': { version: '0.0.1' },
          'packages/beta': { version: '0.0.1', dependencies: { 'fixture-alpha': '^0.0.1' } }
        }
      }))

      // Before sync, checkWorkspaceSync detects drift
      const drifted = checkWorkspaceSync(tmpRoot)
      assert.equal(drifted.ok, false)
      assert.ok(drifted.errors.length >= 3)

      // Sync to prerelease draft version and verify checkWorkspaceSync passes
      const synced = syncWorkspaceVersion('v0.4.0-draft.1', tmpRoot)
      assert.equal(synced.version, '0.4.0-draft.1')
      const clean = checkWorkspaceSync(tmpRoot)
      assert.equal(clean.ok, true)
      const betaPkg = JSON.parse(fs.readFileSync(path.join(tmpRoot, 'packages/beta/package.json'), 'utf8'))
      assert.equal(betaPkg.version, '0.4.0-draft.1')
      assert.equal(betaPkg.dependencies['fixture-alpha'], '^0.4.0-draft.1')
      assert.equal(betaPkg.author, CANONICAL_AUTHOR)
      assert.throws(() => syncWorkspaceVersion('not-semver', tmpRoot), /Invalid target semver/)
    } finally {
      fs.rmSync(tmpRoot, { recursive: true, force: true })
    }
  })
})
