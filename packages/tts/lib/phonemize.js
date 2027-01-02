import { ERR_CODES, MLXError } from 'mlx-core'
import { KOKORO_DEFAULT_VOCAB } from './tokenizer.js'

const DANGEROUS_KEYS = new Set(['__proto__', 'constructor', 'prototype'])

const ONES = [
  'zero', 'one', 'two', 'three', 'four', 'five', 'six', 'seven', 'eight', 'nine',
  'ten', 'eleven', 'twelve', 'thirteen', 'fourteen', 'fifteen', 'sixteen',
  'seventeen', 'eighteen', 'nineteen'
]

const TENS = [
  '', '', 'twenty', 'thirty', 'forty', 'fifty', 'sixty', 'seventy', 'eighty', 'ninety'
]

const ORDINAL_IRREGULARS = Object.freeze({
  one: 'first',
  two: 'second',
  three: 'third',
  five: 'fifth',
  eight: 'eighth',
  nine: 'ninth',
  twelve: 'twelfth'
})

const ABBREVIATIONS = [
  [/\bMrs\./gi, 'Missus'],
  [/\bMr\./gi, 'Mister'],
  [/\bMs\./gi, 'Miss'],
  [/\bDr\./gi, 'Doctor'],
  [/\bProf\./gi, 'Professor'],
  [/\bJr\./gi, 'Junior'],
  [/\bSr\./gi, 'Senior'],
  [/\bSt\./gi, 'Saint'],
  [/\bvs\./gi, 'versus'],
  [/\betc\./gi, 'et cetera'],
  [/\be\.g\./gi, 'for example'],
  [/\bi\.e\./gi, 'that is'],
  [/\bkHz\b/g, 'kilohertz'],
  [/\bHz\b/g, 'hertz']
]

export const ENGLISH_LEXICON = Object.freeze({
  a: 'ə',
  about: 'əbˈaʊt',
  above: 'əbˈʌv',
  across: 'əkɹˈɔs',
  after: 'ˈæftɚ',
  again: 'əɡˈɛn',
  against: 'əɡˈɛnst',
  air: 'ˈɛɹ',
  all: 'ˈɔl',
  almost: 'ˈɔlmoʊst',
  along: 'əlˈɔŋ',
  already: 'ɔlɹˈɛdi',
  also: 'ˈɔlsoʊ',
  although: 'ɔlðˈoʊ',
  always: 'ˈɔlweɪz',
  am: 'æm',
  among: 'əmˈʌŋ',
  an: 'æn',
  and: 'ænd',
  another: 'ənˈʌðɚ',
  answer: 'ˈænsɚ',
  any: 'ˈɛni',
  anything: 'ˈɛniθˌɪŋ',
  apple: 'ˈæpəl',
  are: 'ɑɹ',
  aren: 'ˈɑɹən',
  around: 'əɹˈaʊnd',
  as: 'æz',
  ask: 'ˈæsk',
  at: 'æt',
  attach: 'ətˈæʧ',
  audio: 'ˈɔdioʊ',
  away: 'əwˈeɪ',
  back: 'bˈæk',
  barge: 'bˈɑɹʤ',
  base: 'bˈeɪs',
  be: 'bi',
  because: 'bɪkˈɔz',
  become: 'bɪkˈʌm',
  been: 'bˈɪn',
  before: 'bɪfˈɔɹ',
  began: 'bɪɡˈæn',
  begin: 'bɪɡˈɪn',
  behind: 'bɪhˈaɪnd',
  being: 'bˈiɪŋ',
  believe: 'bɪlˈiv',
  below: 'bɪlˈoʊ',
  best: 'bˈɛst',
  better: 'bˈɛɾɚ',
  between: 'bɪtwˈin',
  billion: 'bˈɪljən',
  book: 'bˈʊk',
  both: 'bˈoʊθ',
  build: 'bˈɪld',
  built: 'bˈɪlt',
  business: 'bˈɪznəs',
  but: 'bʌt',
  buy: 'bˈaɪ',
  by: 'baɪ',
  call: 'kˈɔl',
  came: 'kˈeɪm',
  can: 'kæn',
  cannot: 'kˈænɑt',
  cent: 'sˈɛnt',
  cents: 'sˈɛnts',
  change: 'ʧˈeɪnʤ',
  child: 'ʧˈaɪld',
  children: 'ʧˈɪldɹən',
  choir: 'kwˈaɪɚ',
  city: 'sˈɪɾi',
  close: 'klˈoʊz',
  code: 'kˈoʊd',
  codebase: 'kˈoʊdbˌeɪs',
  come: 'kˈʌm',
  computer: 'kəmpjˈuɾɚ',
  could: 'kʊd',
  cough: 'kˈɔf',
  country: 'kˈʌntɹi',
  course: 'kˈɔɹs',
  create: 'kɹiˈeɪt',
  cycle: 'sˈaɪkəl',
  data: 'dˈeɪɾə',
  day: 'dˈeɪ',
  did: 'dɪd',
  different: 'dˈɪfɹənt',
  do: 'du',
  doctor: 'dˈɑktɚ',
  does: 'dʌz',
  dollar: 'dˈɑlɚ',
  dollars: 'dˈɑlɚz',
  done: 'dˈʌn',
  door: 'dˈɔɹ',
  down: 'dˈaʊn',
  duplex: 'dˈuplˌɛks',
  during: 'dˈʊɹɪŋ',
  each: 'ˈiʧ',
  early: 'ˈɜɹli',
  earth: 'ˈɜɹθ',
  eight: 'ˈeɪt',
  eighteen: 'ˌeɪtˈin',
  eighth: 'ˈeɪtθ',
  eighty: 'ˈeɪɾi',
  eleven: 'ɪlˈɛvən',
  end: 'ˈɛnd',
  engine: 'ˈɛnʤən',
  english: 'ˈɪŋɡlɪʃ',
  enough: 'ɪnˈʌf',
  even: 'ˈivən',
  ever: 'ˈɛvɚ',
  every: 'ˈɛvɹi',
  example: 'ɪɡzˈæmpəl',
  eye: 'ˈaɪ',
  eyes: 'ˈaɪz',
  family: 'fˈæməli',
  far: 'fˈɑɹ',
  fast: 'fˈæst',
  father: 'fˈɑðɚ',
  few: 'fjˈu',
  fifteen: 'fˌɪftˈin',
  fifth: 'fˈɪfθ',
  fifty: 'fˈɪfti',
  file: 'fˈaɪl',
  filename: 'fˈaɪlnˌeɪm',
  find: 'fˈaɪnd',
  first: 'fˈɜɹst',
  five: 'fˈaɪv',
  follow: 'fˈɑloʊ',
  for: 'fɔɹ',
  forty: 'fˈɔɹɾi',
  found: 'fˈaʊnd',
  four: 'fˈɔɹ',
  fourteen: 'fˌɔɹtˈin',
  frame: 'fɹˈeɪm',
  friend: 'fɹˈɛnd',
  from: 'fɹʌm',
  full: 'fˈʊl',
  get: 'ɡˈɛt',
  give: 'ɡˈɪv',
  go: 'ɡˈoʊ',
  good: 'ɡˈʊd',
  government: 'ɡˈʌvɚnmənt',
  great: 'ɡɹˈeɪt',
  group: 'ɡɹˈup',
  guard: 'ɡˈɑɹd',
  guide: 'ɡˈaɪd',
  had: 'hæd',
  half: 'hˈæf',
  hand: 'hˈænd',
  has: 'hæz',
  have: 'hæv',
  he: 'hi',
  head: 'hˈɛd',
  hear: 'hˈɪɹ',
  heard: 'hˈɜɹd',
  heart: 'hˈɑɹt',
  hello: 'həlˈoʊ',
  help: 'hˈɛlp',
  her: 'hɜɹ',
  here: 'hˈɪɹ',
  hertz: 'hˈɜɹts',
  hi: 'hˈaɪ',
  high: 'hˈaɪ',
  him: 'hɪm',
  his: 'hɪz',
  hold: 'hˈoʊld',
  holder: 'hˈoʊldɚ',
  home: 'hˈoʊm',
  hour: 'ˈaʊɚ',
  house: 'hˈaʊs',
  how: 'hˈaʊ',
  hundred: 'hˈʌndɹəd',
  i: 'aɪ',
  idea: 'aɪdˈiə',
  if: 'ɪf',
  important: 'ɪmpˈɔɹtənt',
  in: 'ɪn',
  into: 'ˈɪntu',
  is: 'ɪz',
  island: 'ˈaɪlənd',
  it: 'ɪt',
  its: 'ɪts',
  junior: 'ʤˈunjɚ',
  just: 'ʤˈʌst',
  keep: 'kˈip',
  kilohertz: 'kˈɪləhˌɜɹts',
  kind: 'kˈaɪnd',
  knight: 'nˈaɪt',
  know: 'nˈoʊ',
  known: 'nˈoʊn',
  kokoro: 'kˈoʊkəɹoʊ',
  language: 'lˈæŋɡwɪʤ',
  large: 'lˈɑɹʤ',
  last: 'lˈæst',
  latency: 'lˈeɪtənsi',
  laugh: 'lˈæf',
  learn: 'lˈɜɹn',
  leave: 'lˈiv',
  left: 'lˈɛft',
  let: 'lˈɛt',
  life: 'lˈaɪf',
  light: 'lˈaɪt',
  like: 'lˈaɪk',
  line: 'lˈaɪn',
  listen: 'lˈɪsən',
  little: 'lˈɪɾəl',
  live: 'lˈɪv',
  local: 'lˈoʊkəl',
  long: 'lˈɔŋ',
  look: 'lˈʊk',
  love: 'lˈʌv',
  machine: 'məʃˈin',
  macos: 'mˈækˌoʊˈɛs',
  made: 'mˈeɪd',
  make: 'mˈeɪk',
  maker: 'mˈeɪkɚ',
  man: 'mˈæn',
  many: 'mˈɛni',
  may: 'mˈeɪ',
  me: 'mi',
  mean: 'mˈin',
  memory: 'mˈɛməɹi',
  men: 'mˈɛn',
  metal: 'mˈɛɾəl',
  might: 'mˈaɪt',
  million: 'mˈɪljən',
  minus: 'mˈaɪnəs',
  minute: 'mˈɪnət',
  miss: 'mˈɪs',
  missus: 'mˈɪsəz',
  mister: 'mˈɪstɚ',
  mlx: 'ˌɛmˌɛlˈɛks',
  model: 'mˈɑdəl',
  money: 'mˈʌni',
  moonshine: 'mˈunʃˌaɪn',
  more: 'mˈɔɹ',
  morning: 'mˈɔɹnɪŋ',
  most: 'mˈoʊst',
  mother: 'mˈʌðɚ',
  move: 'mˈuv',
  much: 'mˈʌʧ',
  must: 'mˈʌst',
  my: 'maɪ',
  name: 'nˈeɪm',
  near: 'nˈɪɹ',
  need: 'nˈid',
  neural: 'nˈʊɹəl',
  never: 'nˈɛvɚ',
  new: 'nˈu',
  next: 'nˈɛkst',
  night: 'nˈaɪt',
  nine: 'nˈaɪn',
  nineteen: 'nˌaɪntˈin',
  ninety: 'nˈaɪnti',
  ninth: 'nˈaɪnθ',
  no: 'nˈoʊ',
  not: 'nɑt',
  nothing: 'nˈʌθɪŋ',
  now: 'nˈaʊ',
  number: 'nˈʌmbɚ',
  of: 'ʌv',
  off: 'ˈɔf',
  often: 'ˈɔfən',
  oh: 'ˈoʊ',
  old: 'ˈoʊld',
  on: 'ɑn',
  once: 'wˈʌns',
  one: 'wˈʌn',
  only: 'ˈoʊnli',
  open: 'ˈoʊpən',
  or: 'ɔɹ',
  other: 'ˈʌðɚ',
  our: 'ˈaʊɚ',
  out: 'ˈaʊt',
  over: 'ˈoʊvɚ',
  own: 'ˈoʊn',
  part: 'pˈɑɹt',
  people: 'pˈipəl',
  percent: 'pɚsˈɛnt',
  person: 'pˈɜɹsən',
  phoneme: 'fˈoʊnim',
  pipe: 'pˈaɪp',
  pipeline: 'pˈaɪplˌaɪn',
  place: 'plˈeɪs',
  plate: 'plˈeɪt',
  play: 'plˈeɪ',
  point: 'pˈɔɪnt',
  port: 'pˈɔɹt',
  power: 'pˈaʊɚ',
  professor: 'pɹəfˈɛsɚ',
  put: 'pˈʊt',
  python: 'pˈaɪθɑn',
  quantize: 'kwˈɑntˌaɪz',
  quantized: 'kwˈɑntˌaɪzd',
  question: 'kwˈɛsʧən',
  queue: 'kjˈu',
  quick: 'kwˈɪk',
  read: 'ɹˈid',
  ready: 'ɹˈɛdi',
  real: 'ɹˈiəl',
  really: 'ɹˈɪli',
  right: 'ɹˈaɪt',
  room: 'ɹˈum',
  run: 'ɹˈʌn',
  runtime: 'ɹˈʌntˌaɪm',
  safe: 'sˈeɪf',
  safetensor: 'sˈeɪftˌɛnsɚ',
  safetensors: 'sˈeɪftˌɛnsɚz',
  said: 'sˈɛd',
  saint: 'sˈeɪnt',
  same: 'sˈeɪm',
  saw: 'sˈɔ',
  say: 'sˈeɪ',
  school: 'skˈul',
  science: 'sˈaɪəns',
  second: 'sˈɛkənd',
  see: 'sˈi',
  seem: 'sˈim',
  senior: 'sˈinjɚ',
  seven: 'sˈɛvən',
  seventeen: 'sˌɛvəntˈin',
  seventy: 'sˈɛvənti',
  she: 'ʃi',
  should: 'ʃʊd',
  show: 'ʃˈoʊ',
  side: 'sˈaɪd',
  silicon: 'sˈɪlɪkən',
  since: 'sˈɪns',
  six: 'sˈɪks',
  sixteen: 'sˌɪkstˈin',
  sixty: 'sˈɪksti',
  small: 'smˈɔl',
  so: 'soʊ',
  some: 'sˈʌm',
  something: 'sˈʌmθɪŋ',
  sound: 'sˈaʊnd',
  space: 'spˈeɪs',
  speak: 'spˈik',
  speech: 'spˈiʧ',
  start: 'stˈɑɹt',
  state: 'stˈeɪt',
  still: 'stˈɪl',
  stop: 'stˈɑp',
  story: 'stˈɔɹi',
  stream: 'stɹˈim',
  streaming: 'stɹˈimɪŋ',
  study: 'stˈʌdi',
  style: 'stˈaɪl',
  such: 'sˈʌʧ',
  sure: 'ʃˈʊɹ',
  synthesis: 'sˈɪnθəsɪs',
  system: 'sˈɪstəm',
  take: 'tˈeɪk',
  talk: 'tˈɔk',
  tell: 'tˈɛl',
  ten: 'tˈɛn',
  text: 'tˈɛkst',
  than: 'ðæn',
  thank: 'θˈæŋk',
  that: 'ðæt',
  the: 'ðə',
  their: 'ðɛɹ',
  them: 'ðɛm',
  then: 'ðɛn',
  there: 'ðˈɛɹ',
  these: 'ðˈiz',
  they: 'ðeɪ',
  thing: 'θˈɪŋ',
  think: 'θˈɪŋk',
  third: 'θˈɜɹd',
  thirteen: 'θˌɜɹtˈin',
  thirty: 'θˈɜɹɾi',
  this: 'ðɪs',
  those: 'ðˈoʊz',
  though: 'ðˈoʊ',
  thought: 'θˈɔt',
  thousand: 'θˈaʊzənd',
  three: 'θɹˈi',
  through: 'θɹˈu',
  time: 'tˈaɪm',
  to: 'tu',
  today: 'tədˈeɪ',
  together: 'təɡˈɛðɚ',
  too: 'tˈu',
  turn: 'tˈɜɹn',
  twelfth: 'twˈɛlfθ',
  twelve: 'twˈɛlv',
  twenty: 'twˈɛnti',
  two: 'tˈu',
  under: 'ˈʌndɚ',
  unified: 'jˈunɪfˌaɪd',
  until: 'əntˈɪl',
  up: 'ˈʌp',
  us: 'ʌs',
  use: 'jˈuz',
  versus: 'vˈɜɹsəs',
  very: 'vˈɛɹi',
  vocoder: 'vˈoʊkˌoʊdɚ',
  voice: 'vˈɔɪs',
  walk: 'wˈɔk',
  want: 'wˈɑnt',
  ware: 'wˈɛɹ',
  warm: 'wˈɔɹm',
  was: 'wʌz',
  water: 'wˈɔɾɚ',
  way: 'wˈeɪ',
  we: 'wi',
  welcome: 'wˈɛlkəm',
  well: 'wˈɛl',
  went: 'wˈɛnt',
  were: 'wɜɹ',
  what: 'wˈʌt',
  when: 'wˈɛn',
  where: 'wˈɛɹ',
  which: 'wˈɪʧ',
  while: 'wˈaɪl',
  whisper: 'wˈɪspɚ',
  white: 'wˈaɪt',
  who: 'hˈu',
  why: 'wˈaɪ',
  will: 'wɪl',
  with: 'wɪð',
  without: 'wɪðˈaʊt',
  woman: 'wˈʊmən',
  women: 'wˈɪmən',
  word: 'wˈɜɹd',
  words: 'wˈɜɹdz',
  work: 'wˈɜɹk',
  world: 'wˈɜɹld',
  would: 'wʊd',
  write: 'ɹˈaɪt',
  year: 'jˈɪɹ',
  years: 'jˈɪɹz',
  yes: 'jˈɛs',
  yet: 'jˈɛt',
  you: 'ju',
  young: 'jˈʌŋ',
  your: 'jɔɹ',
  zero: 'zˈɪɹoʊ'
})

const CONTRACTIONS = Object.freeze({
  "can't": 'kˈænt',
  "won't": 'wˈoʊnt',
  "don't": 'dˈoʊnt',
  "doesn't": 'dˈʌzənt',
  "didn't": 'dˈɪdənt',
  "isn't": 'ˈɪzənt',
  "aren't": 'ˈɑɹənt',
  "wasn't": 'wˈʌzənt',
  "weren't": 'wˈɜɹənt',
  "haven't": 'hˈævənt',
  "hasn't": 'hˈæzənt',
  "hadn't": 'hˈædənt',
  "couldn't": 'kˈʊdənt',
  "wouldn't": 'wˈʊdənt',
  "shouldn't": 'ʃˈʊdənt',
  "i'm": 'aɪm',
  "i've": 'aɪv',
  "i'll": 'aɪl',
  "i'd": 'aɪd',
  "you're": 'jʊɹ',
  "you've": 'jˈuv',
  "you'll": 'jˈul',
  "we're": 'wˈɪɹ',
  "we've": 'wˈiv',
  "we'll": 'wˈil',
  "they're": 'ðˈɛɹ',
  "they've": 'ðˈeɪv',
  "they'll": 'ðˈeɪl',
  "it's": 'ɪts',
  "that's": 'ðˈæts',
  "what's": 'wˈʌts',
  "there's": 'ðˈɛɹz',
  "here's": 'hˈɪɹz',
  "let's": 'lˈɛts'
})

function isPlainObject (value) {
  if (value === null || typeof value !== 'object' || Array.isArray(value)) {
    return false
  }
  const proto = Object.getPrototypeOf(value)
  return proto === Object.prototype || proto === null
}

function assertValidText (text, fnName) {
  if (typeof text !== 'string' || text.includes('\0')) {
    throw new MLXError(
      ERR_CODES.INVALID_ARG,
      `${fnName}() text must be a string without NUL bytes`
    )
  }
}

function validateCustomLexicon (lexicon, fnName) {
  if (lexicon === undefined || lexicon === null) {
    return null
  }
  if (!isPlainObject(lexicon)) {
    throw new MLXError(ERR_CODES.INVALID_ARG, `${fnName}() lexicon must be a plain object`)
  }
  const map = Object.create(null)
  const keys = Object.keys(lexicon)
  for (let i = 0; i < keys.length; i++) {
    const k = keys[i]
    if (DANGEROUS_KEYS.has(k) || k.includes('\0')) {
      throw new MLXError(ERR_CODES.INVALID_ARG, `${fnName}() invalid lexicon key "${k}"`)
    }
    const v = lexicon[k]
    if (typeof v !== 'string' || v.includes('\0')) {
      throw new MLXError(ERR_CODES.INVALID_ARG, `${fnName}() lexicon value for "${k}" must be a string`)
    }
    map[k.toLowerCase()] = v
  }
  return map
}

function intBelowThousandToWords (n) {
  const parts = []
  const hundreds = Math.floor(n / 100)
  const rem = n % 100
  if (hundreds > 0) {
    parts.push(ONES[hundreds], 'hundred')
  }
  if (rem > 0) {
    if (rem < 20) {
      parts.push(ONES[rem])
    } else {
      const t = TENS[Math.floor(rem / 10)]
      const o = rem % 10
      parts.push(o > 0 ? `${t} ${ONES[o]}` : t)
    }
  }
  return parts.join(' ')
}

export function numberToWords (num) {
  if (typeof num !== 'number' || !Number.isFinite(num) || !Number.isInteger(num)) {
    throw new MLXError(ERR_CODES.INVALID_ARG, 'numberToWords() expects a finite integer')
  }
  if (num === 0) return 'zero'
  if (num < 0) return `minus ${numberToWords(-num)}`

  const scales = [
    [1_000_000_000, 'billion'],
    [1_000_000, 'million'],
    [1_000, 'thousand']
  ]

  let rem = num
  const chunks = []
  for (let i = 0; i < scales.length; i++) {
    const [divVal, label] = scales[i]
    if (rem >= divVal) {
      const count = Math.floor(rem / divVal)
      rem %= divVal
      chunks.push(`${numberToWords(count)} ${label}`)
    }
  }
  if (rem > 0) {
    chunks.push(intBelowThousandToWords(rem))
  }
  return chunks.join(' ')
}

function ordinalToWords (num) {
  const cardinal = numberToWords(num)
  const words = cardinal.split(' ')
  const last = words[words.length - 1]
  if (Object.hasOwn(ORDINAL_IRREGULARS, last)) {
    words[words.length - 1] = ORDINAL_IRREGULARS[last]
  } else if (last.endsWith('y')) {
    words[words.length - 1] = `${last.slice(0, -1)}ieth`
  } else {
    words[words.length - 1] = `${last}th`
  }
  return words.join(' ')
}

function digitsToSpoken (digitsStr) {
  return Array.from(digitsStr, d => ONES[Number(d)]).join(' ')
}

function expandNumericToken (rawDigits) {
  if (rawDigits.length > 12) {
    return digitsToSpoken(rawDigits)
  }
  const val = Number(rawDigits)
  // 4-digit years like 1999 -> nineteen ninety nine, 2026 -> twenty twenty six
  if (rawDigits.length === 4 && val >= 1100 && val <= 2099) {
    const hi = Math.floor(val / 100)
    const lo = val % 100
    if (val >= 2000 && val <= 2009) {
      return lo === 0 ? 'two thousand' : `two thousand ${ONES[lo]}`
    }
    if (lo === 0) {
      return `${intBelowThousandToWords(hi)} hundred`
    }
    if (lo < 10) {
      return `${intBelowThousandToWords(hi)} oh ${ONES[lo]}`
    }
    return `${intBelowThousandToWords(hi)} ${intBelowThousandToWords(lo)}`
  }
  return numberToWords(val)
}

export function normalizeText (text) {
  assertValidText(text, 'normalizeText')

  let s = text
    .replace(/[\u2018\u2019]/g, "'")
    .replace(/[\u2013]|--+/g, '—')
    .replace(/\.\.\./g, '…')
    .replace(/\u00A0/g, ' ')

  for (let i = 0; i < ABBREVIATIONS.length; i++) {
    const [pattern, replacement] = ABBREVIATIONS[i]
    s = s.replace(pattern, replacement)
  }

  // Currency: $12.50, $1, $42.05
  s = s.replace(/\$(\d{1,12})(?:\.(\d{1,2}))?\b/g, (_m, dollarsRaw, centsRaw) => {
    const d = Number(dollarsRaw)
    const dWords = `${numberToWords(d)} ${d === 1 ? 'dollar' : 'dollars'}`
    if (centsRaw === undefined) return dWords
    const padded = centsRaw.length === 1 ? `${centsRaw}0` : centsRaw
    const c = Number(padded)
    if (c === 0) return dWords
    return `${dWords} and ${numberToWords(c)} ${c === 1 ? 'cent' : 'cents'}`
  })

  // Percentages: 99.5% or 100%
  s = s.replace(/\b(\d{1,9})(?:\.(\d+))?%/g, (_m, intPart, fracPart) => {
    const base = numberToWords(Number(intPart))
    return fracPart !== undefined
      ? `${base} point ${digitsToSpoken(fracPart)} percent`
      : `${base} percent`
  })

  // Ordinals: 1st, 2nd, 3rd, 21st, 100th
  s = s.replace(/\b(\d{1,9})(st|nd|rd|th)\b/gi, (_m, digits) => ordinalToWords(Number(digits)))

  // Decimals: 3.14 -> three point one four
  s = s.replace(/(^|\s)-(\d+)\.(\d+)\b/g, (_m, lead, intPart, fracPart) =>
    `${lead}minus ${numberToWords(Number(intPart))} point ${digitsToSpoken(fracPart)}`
  )
  s = s.replace(/\b(\d+)\.(\d+)\b/g, (_m, intPart, fracPart) =>
    `${numberToWords(Number(intPart))} point ${digitsToSpoken(fracPart)}`
  )

  // Comma-grouped integers: 24,000 -> 24000
  s = s.replace(/\b\d{1,3}(?:,\d{3})+\b/g, m => m.replace(/,/g, ''))

  // Negative integers: -42 -> minus forty two
  s = s.replace(/(^|\s)-(\d{1,12})\b/g, (_m, lead, digits) => `${lead}minus ${expandNumericToken(digits)}`)

  // Plain integers / years
  s = s.replace(/\b(\d+)\b/g, (_m, digits) => expandNumericToken(digits))

  return s.replace(/[ \t]+/g, ' ').trim()
}

const VOICELESS_ENDINGS = new Set(['p', 't', 'k', 'f', 'θ'])
const VOICELESS_PAST_ENDINGS = new Set(['p', 'k', 'f', 'θ', 's', 'ʃ', 'ʧ'])
const SIBILANT_ENDINGS = new Set(['s', 'z', 'ʃ', 'ʒ', 'ʧ', 'ʤ'])
const IPA_VOWELS = new Set(['ɑ', 'æ', 'ʌ', 'ɔ', 'ə', 'ɚ', 'ɛ', 'ɜ', 'ɪ', 'i', 'ʊ', 'u', 'e', 'a', 'o'])

function lastPhonemeChar (ipa) {
  for (let i = ipa.length - 1; i >= 0; i--) {
    const ch = ipa[i]
    if (ch !== 'ˈ' && ch !== 'ˌ' && ch !== 'ː') return ch
  }
  return ''
}

function appendPluralIpa (stemIpa) {
  const last = lastPhonemeChar(stemIpa)
  if (SIBILANT_ENDINGS.has(last)) return `${stemIpa}ɪz`
  if (VOICELESS_ENDINGS.has(last)) return `${stemIpa}s`
  return `${stemIpa}z`
}

function appendPastIpa (stemIpa) {
  const last = lastPhonemeChar(stemIpa)
  if (last === 't' || last === 'd') return `${stemIpa}ɪd`
  if (VOICELESS_PAST_ENDINGS.has(last)) return `${stemIpa}t`
  return `${stemIpa}d`
}

function isVowelLetter (ch) {
  return ch === 'a' || ch === 'e' || ch === 'i' || ch === 'o' || ch === 'u' || ch === 'y'
}

const LONG_VOWEL_MAP = Object.freeze({
  a: 'eɪ',
  e: 'i',
  i: 'aɪ',
  o: 'oʊ',
  u: 'ju',
  y: 'aɪ'
})

const SHORT_VOWEL_MAP = Object.freeze({
  a: 'æ',
  e: 'ɛ',
  i: 'ɪ',
  o: 'ɑ',
  u: 'ʌ',
  y: 'ɪ'
})

const COMPOUND_SUFFIXES = Object.freeze([
  'holder',
  'maker',
  'stream',
  'cycle',
  'style',
  'space',
  'frame',
  'guard',
  'plate',
  'line',
  'base',
  'time',
  'name',
  'port',
  'ware',
  'work',
  'book'
])

function hasSilentFinalEPattern (w) {
  return (
    w.length >= 4 &&
    w.endsWith('e') &&
    !w.endsWith('ee') &&
    !w.endsWith('le') &&
    !isVowelLetter(w[w.length - 2]) &&
    isVowelLetter(w[w.length - 3])
  )
}

function applyStressMark (ipa, mark) {
  for (let i = 0; i < ipa.length; i++) {
    if (IPA_VOWELS.has(ipa[i])) {
      return `${ipa.slice(0, i)}${mark}${ipa.slice(i)}`
    }
  }
  return ipa
}

function ensurePrimaryStress (ipa) {
  if (ipa.includes('ˈ')) return ipa
  if (ipa.includes('ˌ')) return ipa.replace('ˌ', 'ˈ')
  return applyStressMark(ipa, 'ˈ')
}

function toSecondaryStress (ipa) {
  if (ipa.includes('ˈ')) return ipa.replaceAll('ˈ', 'ˌ')
  if (ipa.includes('ˌ')) return ipa
  return applyStressMark(ipa, 'ˌ')
}

export function phonemizeWordByRules (rawWord) {
  const w = rawWord.toLowerCase()
  if (w.length === 0) return ''

  for (let s = 0; s < COMPOUND_SUFFIXES.length; s++) {
    const suffix = COMPOUND_SUFFIXES[s]
    if (w.length > suffix.length + 2 && w.endsWith(suffix)) {
      const prefix = w.slice(0, w.length - suffix.length)
      if (hasSilentFinalEPattern(prefix)) {
        return `${ensurePrimaryStress(phonemizeWordByRules(prefix))}${toSecondaryStress(phonemizeWord(suffix, null))}`
      }
    }
  }

  // Detect magic silent final -e (CVCe pattern like "rate", "mode", "line", "tube")
  const hasSilentFinalE = hasSilentFinalEPattern(w)
  const limit = hasSilentFinalE ? w.length - 1 : w.length

  const tokens = []
  let firstVowelIdx = -1
  let i = 0

  if (w.startsWith('kn') || w.startsWith('gn') || w.startsWith('wr') || w.startsWith('ps')) {
    i = 1
  } else if (w.startsWith('wh')) {
    tokens.push('w')
    i = 2
  }

  const pushVowel = ipa => {
    if (firstVowelIdx === -1) firstVowelIdx = tokens.length
    tokens.push(ipa)
  }

  while (i < limit) {
    const rem4 = w.slice(i, i + 4)
    if (rem4 === 'tion') {
      pushVowel('ʃən')
      i += 4
      continue
    }
    if (rem4 === 'sion') {
      pushVowel(i > 0 && isVowelLetter(w[i - 1]) ? 'ʒən' : 'ʃən')
      i += 4
      continue
    }
    if (rem4 === 'ture') {
      pushVowel('ʧɚ')
      i += 4
      continue
    }
    if (rem4 === 'ough') {
      pushVowel('oʊ')
      i += 4
      continue
    }

    const rem3 = w.slice(i, i + 3)
    if (rem3 === 'igh') {
      pushVowel('aɪ')
      i += 3
      continue
    }
    if (rem3 === 'tch') {
      tokens.push('ʧ')
      i += 3
      continue
    }
    if (rem3 === 'dge') {
      tokens.push('ʤ')
      i += 3
      continue
    }
    if (rem3 === 'ing' && i + 3 === w.length) {
      pushVowel('ɪŋ')
      i += 3
      continue
    }

    const rem2 = w.slice(i, i + 2)
    if (rem2 === 'qu') { tokens.push('kw'); i += 2; continue }
    if (rem2 === 'ph') { tokens.push('f'); i += 2; continue }
    if (rem2 === 'sh') { tokens.push('ʃ'); i += 2; continue }
    if (rem2 === 'ch') { tokens.push('ʧ'); i += 2; continue }
    if (rem2 === 'th') { tokens.push('θ'); i += 2; continue }
    if (rem2 === 'ng') { tokens.push('ŋ'); i += 2; continue }
    if (rem2 === 'ck') { tokens.push('k'); i += 2; continue }

    if (rem2 === 'ee' || rem2 === 'ea') { pushVowel('i'); i += 2; continue }
    if (rem2 === 'oo') { pushVowel('u'); i += 2; continue }
    if (rem2 === 'ou' || rem2 === 'ow') { pushVowel('aʊ'); i += 2; continue }
    if (rem2 === 'oi' || rem2 === 'oy') { pushVowel('ɔɪ'); i += 2; continue }
    if (rem2 === 'ai' || rem2 === 'ay') { pushVowel('eɪ'); i += 2; continue }
    if (rem2 === 'oa') { pushVowel('oʊ'); i += 2; continue }
    if (rem2 === 'au' || rem2 === 'aw') { pushVowel('ɔ'); i += 2; continue }
    if (rem2 === 'er' || rem2 === 'ir' || rem2 === 'ur') {
      pushVowel(i + 2 === w.length ? 'ɚ' : 'ɜɹ')
      i += 2
      continue
    }
    if (rem2 === 'ar') { pushVowel('ɑɹ'); i += 2; continue }
    if (rem2 === 'or') { pushVowel('ɔɹ'); i += 2; continue }
    if (rem2 === 'le' && i + 2 === w.length && i > 0 && !isVowelLetter(w[i - 1])) {
      pushVowel('əl')
      i += 2
      continue
    }

    const ch = w[i]
    const next = i + 1 < w.length ? w[i + 1] : ''
    // Geminate consonant collapse (e.g. "tt", "ll", "ss")
    if (!isVowelLetter(ch) && ch === next) {
      i++
      continue
    }

    if (isVowelLetter(ch)) {
      if (ch === 'y' && i === 0) {
        tokens.push('j')
      } else if (ch === 'y' && i === limit - 1) {
        pushVowel(limit <= 3 ? 'aɪ' : 'i')
      } else if (hasSilentFinalE && i === limit - 2) {
        pushVowel(LONG_VOWEL_MAP[ch])
      } else {
        pushVowel(SHORT_VOWEL_MAP[ch])
      }
      i++
      continue
    }

    switch (ch) {
      case 'c':
        tokens.push(next === 'e' || next === 'i' || next === 'y' ? 's' : 'k')
        break
      case 'g':
        tokens.push(next === 'e' || next === 'i' || next === 'y' ? 'ʤ' : 'ɡ')
        break
      case 'j':
        tokens.push('ʤ')
        break
      case 'q':
        tokens.push('k')
        break
      case 'r':
        tokens.push('ɹ')
        break
      case 'x':
        tokens.push('ks')
        break
      default:
        if (Object.hasOwn(KOKORO_DEFAULT_VOCAB, ch)) {
          tokens.push(ch)
        }
        break
    }
    i++
  }

  if (firstVowelIdx !== -1) {
    const v = tokens[firstVowelIdx]
    if (IPA_VOWELS.has(v[0])) {
      tokens[firstVowelIdx] = `ˈ${v}`
    }
  }
  return tokens.join('')
}

function lookupLexiconWord (lower, customLex) {
  if (customLex !== null && Object.hasOwn(customLex, lower)) {
    return customLex[lower]
  }
  if (Object.hasOwn(CONTRACTIONS, lower)) {
    return CONTRACTIONS[lower]
  }
  if (Object.hasOwn(ENGLISH_LEXICON, lower)) {
    return ENGLISH_LEXICON[lower]
  }
  return null
}

function splitCompoundWord (lower, customLex) {
  for (let i = 0; i < COMPOUND_SUFFIXES.length; i++) {
    const suffix = COMPOUND_SUFFIXES[i]
    if (lower.length <= suffix.length + 2 || !lower.endsWith(suffix)) {
      continue
    }
    const prefix = lower.slice(0, lower.length - suffix.length)
    const isVceStem = hasSilentFinalEPattern(prefix)
    const lexPrefix = lookupLexiconWord(prefix, customLex)
    if (!isVceStem && lexPrefix === null) {
      continue
    }
    const useVceLive = prefix === 'live' && (customLex === null || !Object.hasOwn(customLex, 'live'))
    const prefixIpa = useVceLive ? 'lˈaɪv' : (lexPrefix ?? phonemizeWord(prefix, customLex))
    const suffixIpa = phonemizeWord(suffix, customLex)
    return `${ensurePrimaryStress(prefixIpa)}${toSecondaryStress(suffixIpa)}`
  }
  return null
}

function resolveStemWord (stem, customLex) {
  return lookupLexiconWord(stem, customLex) ?? splitCompoundWord(stem, customLex)
}

function phonemizeWord (word, customLex) {
  const lower = word.toLowerCase()
  const direct = lookupLexiconWord(lower, customLex)
  if (direct !== null) return direct

  // Possessive 's
  if (lower.endsWith("'s") && lower.length > 2) {
    const stem = phonemizeWord(lower.slice(0, -2), customLex)
    return appendPluralIpa(stem)
  }

  // Morphological stem lookups (-ing, -ed, -es, -s, -ly)
  if (lower.endsWith('ing') && lower.length > 4) {
    const stem = lower.slice(0, -3)
    const hit = resolveStemWord(stem, customLex) ?? resolveStemWord(`${stem}e`, customLex)
    if (hit !== null) return `${hit}ɪŋ`
  }
  if (lower.endsWith('ed') && lower.length > 3) {
    const stem = lower.slice(0, -2)
    const hit = resolveStemWord(stem, customLex) ?? resolveStemWord(lower.slice(0, -1), customLex)
    if (hit !== null) return appendPastIpa(hit)
  }
  if (lower.endsWith('es') && lower.length > 3) {
    const hit = resolveStemWord(lower.slice(0, -2), customLex) ?? resolveStemWord(lower.slice(0, -1), customLex)
    if (hit !== null) return appendPluralIpa(hit)
  }
  if (lower.endsWith('s') && !lower.endsWith('ss') && lower.length > 2) {
    const hit = resolveStemWord(lower.slice(0, -1), customLex)
    if (hit !== null) return appendPluralIpa(hit)
  }
  if (lower.endsWith('ly') && lower.length > 4) {
    const hit = resolveStemWord(lower.slice(0, -2), customLex)
    if (hit !== null) return `${hit}li`
  }

  const compound = splitCompoundWord(lower, customLex)
  if (compound !== null) return compound

  return phonemizeWordByRules(lower)
}

const TOKEN_RE = /\/([^/\n]+)\/|[A-Za-z]+(?:'[A-Za-z]+)*|[;:,.!?¡¿—…"«»\u201C\u201D]/g
const PLAIN_ALPHA_KEY_RE = /^[a-z]+(?:'[a-z]+)*$/
const ATTACH_LEFT_PUNCT = new Set([';', ':', ',', '.', '!', '?', '…', '»', '\u201D'])
const ATTACH_RIGHT_PUNCT = new Set(['¡', '¿', '«', '\u201C'])

function applySpecialLexiconEntries (text, customLex) {
  if (customLex === null) {
    return text
  }
  const specialKeys = Object.keys(customLex)
    .filter(k => k.length > 0 && !PLAIN_ALPHA_KEY_RE.test(k))
    .sort((a, b) => b.length - a.length)
  if (specialKeys.length === 0) {
    return text
  }
  const escaped = specialKeys.map(k => RegExp.escape(k)).join('|')
  const re = new RegExp(`(?<![A-Za-z0-9])(?:${escaped})(?![A-Za-z0-9])`, 'gi')
  return text.replace(re, match => `/${customLex[match.toLowerCase()]}/`)
}

export function phonemize (text, options = {}) {
  assertValidText(text, 'phonemize')
  if (!isPlainObject(options)) {
    throw new MLXError(ERR_CODES.INVALID_ARG, 'phonemize() options must be a plain object')
  }

  if (options.phonemes === true) {
    return text.trim()
  }

  const customLex = validateCustomLexicon(options.lexicon, 'phonemize')
  const preLexed = applySpecialLexiconEntries(text, customLex)
  const shouldNormalize = options.normalize === undefined ? true : Boolean(options.normalize)
  const normalized = shouldNormalize ? normalizeText(preLexed) : preLexed.trim()
  if (normalized.length === 0) {
    return ''
  }

  const pieces = []
  let attachNext = false
  let match
  TOKEN_RE.lastIndex = 0

  while ((match = TOKEN_RE.exec(normalized)) !== null) {
    const [fullToken, rawIpa] = match
    if (rawIpa !== undefined) {
      const cleanIpa = rawIpa.trim()
      if (cleanIpa.length > 0) {
        if (attachNext && pieces.length > 0) {
          pieces[pieces.length - 1] += cleanIpa
          attachNext = false
        } else {
          pieces.push(cleanIpa)
        }
      }
      continue
    }

    if (fullToken.length === 1 && !/[A-Za-z]/.test(fullToken)) {
      if (ATTACH_LEFT_PUNCT.has(fullToken) && pieces.length > 0) {
        pieces[pieces.length - 1] += fullToken
      } else if (ATTACH_RIGHT_PUNCT.has(fullToken)) {
        pieces.push(fullToken)
        attachNext = true
      } else if (fullToken === '—') {
        pieces.push('—')
      } else if (pieces.length > 0) {
        pieces[pieces.length - 1] += fullToken
      } else {
        pieces.push(fullToken)
      }
      continue
    }

    const ipa = phonemizeWord(fullToken, customLex)
    if (ipa.length > 0) {
      if (attachNext && pieces.length > 0) {
        pieces[pieces.length - 1] += ipa
        attachNext = false
      } else {
        pieces.push(ipa)
      }
    }
  }

  return pieces.join(' ')
}

function countKokoroSymbols (ipa) {
  let count = 0
  for (const ch of ipa) {
    if (Object.hasOwn(KOKORO_DEFAULT_VOCAB, ch) && KOKORO_DEFAULT_VOCAB[ch] !== 0) {
      count++
    }
  }
  return count
}

function splitUnitsByBoundary (text, regex) {
  const units = []
  let last = 0
  let m
  regex.lastIndex = 0
  while ((m = regex.exec(text)) !== null) {
    const end = m.index + m[0].length
    const piece = text.slice(last, end).trim()
    if (piece.length > 0) units.push(piece)
    last = end
  }
  const tail = text.slice(last).trim()
  if (tail.length > 0) units.push(tail)
  return units
}

function sliceRawPhonemeChunk (rawIpa, maxPhonemes) {
  const chunks = []
  const chars = Array.from(rawIpa.trim())
  let cur = ''
  let curCount = 0
  for (let i = 0; i < chars.length; i++) {
    const ch = chars[i]
    const valid = Object.hasOwn(KOKORO_DEFAULT_VOCAB, ch) && KOKORO_DEFAULT_VOCAB[ch] !== 0
    if (valid && curCount + 1 > maxPhonemes) {
      const trimmed = cur.trim()
      if (trimmed.length > 0) {
        chunks.push({ text: trimmed, phonemes: trimmed })
      }
      cur = ch
      curCount = 1
    } else {
      cur += ch
      if (valid) curCount++
    }
  }
  const tail = cur.trim()
  if (tail.length > 0 && countKokoroSymbols(tail) > 0) {
    chunks.push({ text: tail, phonemes: tail })
  }
  return chunks
}

export function splitTextIntoChunks (text, options = {}) {
  assertValidText(text, 'splitTextIntoChunks')
  if (!isPlainObject(options)) {
    throw new MLXError(ERR_CODES.INVALID_ARG, 'splitTextIntoChunks() options must be a plain object')
  }

  const maxPhonemes = options.maxPhonemes === undefined ? 450 : options.maxPhonemes
  if (typeof maxPhonemes !== 'number' || !Number.isInteger(maxPhonemes) || maxPhonemes < 8 || maxPhonemes > 510) {
    throw new MLXError(
      ERR_CODES.INVALID_ARG,
      `splitTextIntoChunks() maxPhonemes must be an integer in [8, 510], received ${String(maxPhonemes)}`
    )
  }

  const isRawPhonemes = options.phonemes === true
  const customLex = validateCustomLexicon(options.lexicon, 'splitTextIntoChunks')
  const trimmed = text.trim()
  if (trimmed.length === 0) {
    return []
  }

  if (isRawPhonemes) {
    return sliceRawPhonemeChunk(trimmed, maxPhonemes)
  }

  const toPhonemes = segment => phonemize(segment, { lexicon: customLex })

  // 1. Split into sentence units first, then split oversized sentences on clause/word boundaries
  const sentenceUnits = splitUnitsByBoundary(trimmed, /[.!?…]+(?:\s+|$)|\n+/g)
  const atomicPieces = []

  for (let i = 0; i < sentenceUnits.length; i++) {
    const sent = sentenceUnits[i]
    const sentIpa = toPhonemes(sent)
    const sentLen = countKokoroSymbols(sentIpa)
    if (sentLen === 0) continue
    if (sentLen <= maxPhonemes) {
      atomicPieces.push({ text: sent, phonemes: sentIpa, len: sentLen })
      continue
    }

    const clauses = splitUnitsByBoundary(sent, /[;:,—]+(?:\s+|$)/g)
    for (let c = 0; c < clauses.length; c++) {
      const clause = clauses[c]
      const clauseIpa = toPhonemes(clause)
      const clauseLen = countKokoroSymbols(clauseIpa)
      if (clauseLen === 0) continue
      if (clauseLen <= maxPhonemes) {
        atomicPieces.push({ text: clause, phonemes: clauseIpa, len: clauseLen })
        continue
      }

      const words = clause.split(/\s+/).filter(Boolean)
      for (let w = 0; w < words.length; w++) {
        const word = words[w]
        const wordIpa = toPhonemes(word)
        const wordLen = countKokoroSymbols(wordIpa)
        if (wordLen === 0) continue
        if (wordLen <= maxPhonemes) {
          atomicPieces.push({ text: word, phonemes: wordIpa, len: wordLen })
        } else {
          const sliced = sliceRawPhonemeChunk(wordIpa, maxPhonemes)
          for (let s = 0; s < sliced.length; s++) {
            atomicPieces.push({
              text: sliced[s].text,
              phonemes: sliced[s].phonemes,
              len: countKokoroSymbols(sliced[s].phonemes)
            })
          }
        }
      }
    }
  }

  // 2. Coalesce adjacent sentence/clause pieces up to maxPhonemes when streaming sentence-by-sentence isn't forced
  const coalesce = options.coalesce === undefined ? false : Boolean(options.coalesce)
  if (!coalesce) {
    return atomicPieces.map(({ text: t, phonemes: p }) => ({ text: t, phonemes: p }))
  }

  const merged = []
  let curText = ''
  let curIpa = ''
  let curLen = 0

  for (let i = 0; i < atomicPieces.length; i++) {
    const item = atomicPieces[i]
    const joinOverhead = curLen > 0 ? 1 : 0
    if (curLen > 0 && curLen + joinOverhead + item.len <= maxPhonemes) {
      curText = `${curText} ${item.text}`
      curIpa = `${curIpa} ${item.phonemes}`
      curLen += joinOverhead + item.len
    } else {
      if (curLen > 0) {
        merged.push({ text: curText, phonemes: curIpa })
      }
      curText = item.text
      curIpa = item.phonemes
      curLen = item.len
    }
  }
  if (curLen > 0) {
    merged.push({ text: curText, phonemes: curIpa })
  }
  return merged
}
