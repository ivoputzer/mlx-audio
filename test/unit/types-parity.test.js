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
      ['mlx-vad', 'index.d.ts']
    ],
    privatePath: 'mlx-vad/lib/vad.js'
  },
  {
    dir: 'packages/stt',
    name: 'mlx-stt',
    entrypoints: [
      ['mlx-stt', 'index.d.ts'],
      ['mlx-stt/whisper', 'lib/whisper.d.ts'],
      ['mlx-stt/tokenizer', 'lib/tokenizer.d.ts'],
      ['mlx-stt/format', 'lib/format.d.ts']
    ],
    privatePath: 'mlx-stt/lib/cli.js',
    bin: ['mlx-stt', 'packages/stt/bin/mlx-stt.js']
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
  }
]

describe('Monorepo Package Metadata, Subpath Encapsulation, CLI Bins & .d.ts Parity', () => {
  it('enforces author, MIT license, OIDC repository.directory, and darwin-arm64 engines across all 6 workspaces', () => {
    for (const ws of WORKSPACES) {
      const pkgPath = path.join(ROOT, ws.dir, 'package.json')
      const pkg = JSON.parse(fs.readFileSync(pkgPath, 'utf8'))
      assert.equal(pkg.name, ws.name)
      assert.equal(pkg.version, '0.1.0')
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
      const licText = fs.readFileSync(path.join(ROOT, ws.dir, 'LICENSE'), 'utf8')
      assert.ok(licText.includes('Ivo von Putzer Reibegg'))
    }
  })

  it('verifies runtime exports match .d.ts declarations and blocks unexported internal paths', async () => {
    const sttDts = fs.readFileSync(path.join(ROOT, 'packages/stt/index.d.ts'), 'utf8')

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
        const effectiveDts = rawDts.includes("export * from 'mlx-stt'")
          ? `${rawDts}\n${sttDts}`
          : rawDts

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
    const transcribeMod = await import('mlx-transcribe')
    const metalSttMod = await import('metal-stt')

    assert.equal(whisperMod.version, '0.1.0')
    assert.equal(whisperMod.Whisper, sttMod.Whisper)
    assert.equal(whisperMod.transcribe, sttMod.transcribe)
    assert.equal(transcribeMod.transcribe, sttMod.transcribe)
    assert.equal(metalSttMod.transcribe, sttMod.transcribe)
  })

  it('executes all 4 CLI bin wrappers (--version and invalid flag non-zero exit)', () => {
    for (const ws of WORKSPACES) {
      if (!ws.bin) continue
      const [binName, relBin] = ws.bin
      const absBin = path.join(ROOT, relBin)
      const out = execFileSync(process.execPath, [absBin, '--version'], { encoding: 'utf8' })
      assert.equal(out, `${binName} v0.1.0\n`)

      assert.throws(
        () => execFileSync(process.execPath, [absBin, '--bad-flag'], { encoding: 'utf8', stdio: 'pipe' }),
        err => err.status === 1
      )
    }
  })
})
