import assert from 'node:assert/strict'
import { execFileSync } from 'node:child_process'
import fs from 'node:fs'
import path from 'node:path'
import { describe, it } from 'node:test'
import { fileURLToPath } from 'node:url'

const __dirname = path.dirname(fileURLToPath(import.meta.url))
const ROOT = path.resolve(__dirname, '../..')

const WORKSPACES = [
  {
    dir: 'packages/audio',
    name: 'mlx-audio',
    version: '0.1.0',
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
    version: '0.1.0',
    entrypoints: [
      ['mlx-vad', 'index.d.ts'],
      ['mlx-vad/silero', 'lib/silero.d.ts']
    ],
    privatePath: 'mlx-vad/lib/vad.js'
  },
  {
    dir: 'packages/stt',
    name: 'mlx-stt',
    version: '0.1.0',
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
    version: '0.1.0',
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
    version: '0.1.0',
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
    version: '0.1.0',
    entrypoints: [
      ['mlx-whisper', 'index.d.ts']
    ],
    bin: ['mlx-whisper', 'seo/whisper/bin/mlx-whisper.js']
  },
  {
    dir: 'seo/moonshine',
    name: 'mlx-moonshine',
    version: '0.1.0',
    entrypoints: [
      ['mlx-moonshine', 'index.d.ts']
    ],
    bin: ['mlx-moonshine', 'seo/moonshine/bin/mlx-moonshine.js']
  },
  {
    dir: 'seo/transcribe',
    name: 'mlx-transcribe',
    version: '0.1.0',
    entrypoints: [
      ['mlx-transcribe', 'index.d.ts']
    ],
    bin: ['mlx-transcribe', 'seo/transcribe/bin/mlx-transcribe.js']
  },
  {
    dir: 'seo/metal-stt',
    name: 'metal-stt',
    version: '0.1.0',
    entrypoints: [
      ['metal-stt', 'index.d.ts']
    ],
    bin: ['metal-stt', 'seo/metal-stt/bin/metal-stt.js']
  },
  {
    dir: 'seo/kokoro',
    name: 'mlx-kokoro',
    version: '0.1.0',
    entrypoints: [
      ['mlx-kokoro', 'index.d.ts']
    ],
    bin: ['mlx-kokoro', 'seo/kokoro/bin/mlx-kokoro.js']
  },
  {
    dir: 'seo/say',
    name: 'mlx-say',
    version: '0.1.0',
    entrypoints: [
      ['mlx-say', 'index.d.ts']
    ],
    bin: ['mlx-say', 'seo/say/bin/mlx-say.js']
  },
  {
    dir: 'seo/metal-tts',
    name: 'metal-tts',
    version: '0.1.0',
    entrypoints: [
      ['metal-tts', 'index.d.ts']
    ],
    bin: ['metal-tts', 'seo/metal-tts/bin/metal-tts.js']
  }
]

describe('Monorepo Package Metadata, Subpath Encapsulation, CLI Bins & .d.ts Parity (All 12 Workspaces)', () => {
  it('enforces author, MIT license, OIDC repository.directory, files whitelist, and darwin-arm64 engines across all 12 workspaces', () => {
    assert.equal(WORKSPACES.length, 12)

    for (const ws of WORKSPACES) {
      const wsRoot = path.join(ROOT, ws.dir)
      const pkgPath = path.join(wsRoot, 'package.json')
      const pkg = JSON.parse(fs.readFileSync(pkgPath, 'utf8'))

      assert.equal(pkg.name, ws.name)
      assert.equal(pkg.version, ws.version)
      assert.equal(pkg.author, 'Ivo von Putzer Reibegg')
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

      assert.ok(Array.isArray(pkg.files) && pkg.files.length >= 4, `${ws.name} must define a files whitelist`)
      for (const entry of pkg.files) {
        assert.equal(/test|\.github|coverage/.test(entry), false, `Forbidden entry "${entry}" in ${ws.name} files`)
        assert.equal(fs.existsSync(path.join(wsRoot, entry)), true, `Missing whitelisted file "${entry}" in ${ws.dir}`)
      }

      const licText = fs.readFileSync(path.join(wsRoot, 'LICENSE'), 'utf8')
      assert.ok(licText.includes('Ivo von Putzer Reibegg'))
    }
  })

  it('verifies runtime exports match .d.ts declarations and blocks unexported internal paths across all 12 workspaces', async () => {
    const sttDts = fs.readFileSync(path.join(ROOT, 'packages/stt/index.d.ts'), 'utf8')
    const moonshineDts = fs.readFileSync(path.join(ROOT, 'packages/stt/lib/moonshine.d.ts'), 'utf8')
    const ttsDts = fs.readFileSync(path.join(ROOT, 'packages/tts/index.d.ts'), 'utf8')
    const kokoroDts = fs.readFileSync(path.join(ROOT, 'packages/tts/lib/kokoro.d.ts'), 'utf8')

    for (const ws of WORKSPACES) {
      if (ws.privatePath) {
        await assert.rejects(
          () => import(ws.privatePath),
          err => err.code === 'ERR_PACKAGE_PATH_NOT_EXPORTED'
        )
      }

      for (const [specifier, relDts] of ws.entrypoints) {
        const mod = await import(specifier)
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

  it('verifies cd.yml topological publish list matches all 12 workspaces in dependency order', () => {
    const cdYml = fs.readFileSync(path.join(ROOT, '.github/workflows/cd.yml'), 'utf8')
    const expectedOrder = [
      'packages/audio',
      'packages/vad',
      'packages/stt',
      'packages/tts',
      'packages/voice',
      'seo/whisper',
      'seo/moonshine',
      'seo/transcribe',
      'seo/metal-stt',
      'seo/kokoro',
      'seo/say',
      'seo/metal-tts'
    ]
    let lastIdx = -1
    for (const dir of expectedOrder) {
      const idx = cdYml.indexOf(`"${dir}"`)
      assert.ok(idx > lastIdx, `Expected "${dir}" in topological order inside .github/workflows/cd.yml`)
      lastIdx = idx
    }
    assert.ok(cdYml.includes('[[ "$VER" == "0.0.0" ]]'), 'cd.yml must skip placeholder 0.0.0 versions')
    assert.ok(cdYml.includes('--tag draft --provenance --access public'), 'cd.yml must publish prerelease drafts under --tag draft')
  })

  it('executes all 10 CLI bin wrappers (--version and invalid flag non-zero exit)', () => {
    let binCount = 0
    for (const ws of WORKSPACES) {
      if (!ws.bin) continue
      binCount++
      const [binName, relBin] = ws.bin
      const absBin = path.join(ROOT, relBin)
      const out = execFileSync(process.execPath, [absBin, '--version'], { encoding: 'utf8' })
      assert.equal(out, `${binName} v${ws.version}\n`)

      assert.throws(
        () => execFileSync(process.execPath, [absBin, '--bad-flag'], { encoding: 'utf8', stdio: 'pipe' }),
        err => err.status === 1
      )
    }
    assert.equal(binCount, 10)
  })
})
