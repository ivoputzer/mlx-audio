import type { ChildProcess, ExecFileException, SpawnOptions } from 'node:child_process'
import type { DecodedWav } from './wav.js'

export type ExecFileImpl = (
  file: string,
  args: readonly string[],
  options: { shell: false; windowsHide?: boolean },
  callback: (error: ExecFileException | null, stdout: string, stderr: string) => void
) => unknown

export type SpawnImpl = (
  command: string,
  args: readonly string[],
  options: SpawnOptions
) => ChildProcess

export interface LoadAudioOptions {
  /** Target output sample rate in Hz (`16000` default — Whisper standard). */
  sampleRate?: number
  /** Mix multi-channel inputs down to 1-channel mono (`true` default). */
  mono?: boolean
  /** Windowed-sinc resampler filter taps (`32` default). */
  taps?: number
  /** Source sample rate in Hz when passing raw `Float32Array` samples (`sampleRate` default). */
  inputSampleRate?: number
  /** Optional `AbortSignal` to cancel active `/usr/bin/afconvert` transcoding. */
  signal?: AbortSignal | null
  /** Injectable `child_process.execFile` override for deterministic testing. */
  execFileImpl?: ExecFileImpl
}

export interface PlayAudioOptions {
  /** Sample rate in Hz when playing raw `Float32Array` audio (`24000` default). */
  sampleRate?: number
  /** Interleaved channel count when playing raw `Float32Array` audio (`1` default). */
  channels?: number
  /** Optional `AbortSignal` to cancel active `/usr/bin/afplay` playback. */
  signal?: AbortSignal | null
  /** Injectable `child_process.spawn` override for deterministic testing. */
  spawnImpl?: SpawnImpl
}

/**
 * Loads audio from a `Float32Array`, WAV byte buffer, `.wav` path (pure JS), or compressed macOS media path
 * (`.m4a`, `.mp3`, `.aac`, `.flac`, `.caf` via `/usr/bin/afconvert`), resampling to `sampleRate`.
 */
export declare function loadAudio (
  input: string | Float32Array | Uint8Array | ArrayBuffer | ArrayBufferView,
  options?: LoadAudioOptions
): Promise<DecodedWav>

/**
 * Plays an audio file path or `Float32Array` PCM buffer through macOS `/usr/bin/afplay` with `AbortSignal` support.
 */
export declare function playAudio (
  input: string | Float32Array,
  options?: PlayAudioOptions
): Promise<void>
