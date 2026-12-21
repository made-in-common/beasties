/**
 * Zero-dependency runtime for beasties.
 *
 * Consumes plans produced by `beasties/compiler` and evaluates them against
 * rendered HTML using a single-pass token scanner (no DOM, no CSS parser).
 * Selectors compiled to structural programs are matched exactly during the
 * same pass, using the open-element stack for ancestor/sibling context.
 * Suitable for per-request use in a server runtime (Nitro, workers, etc.).
 */

import type { AttrTest, CompiledRule, CompiledSheet, CompoundTest, SelectorMatch, StructuralProgram } from './compiler'
import type { CompactPlan } from './plan'
import { addTextCodepoints, createTextCodepoints, decodeEntities, normalizeFontFamily, toCodepointSet, unicodeRangeUsed } from './fonts'
import { isSafeMediaValue } from './media'
import { isCompactPlan } from './plan'
import { decodePlan } from './plan-decode'

export type { CompactPlan }
export { decodePlan }

export interface DocumentTokens {
  tags: Set<string>
  classes: Set<string>
  ids: Set<string>
  attrs: Set<string>
  /**
   * Codepoints of the document's rendered text, used to skip `@font-face`
   * rules whose `unicode-range` covers no character in the document. Absent
   * when the text could not be read exactly, which disables that check.
   */
  chars?: Set<number>
  /** Exact results for structural programs evaluated during the scan */
  matchedPrograms?: Map<StructuralProgram, boolean>
}

const VOID_ELEMENTS = new Set([
  'area',
  'base',
  'br',
  'col',
  'embed',
  'hr',
  'img',
  'input',
  'link',
  'meta',
  'param',
  'source',
  'track',
  'wbr',
])

const RAW_TEXT_ELEMENTS = new Set(['script', 'style', 'textarea', 'title', 'xmp'])

/** Raw text elements whose contents are still rendered as page text */
const RENDERED_RAW_TEXT_ELEMENTS = new Set(['textarea', 'xmp'])

/** Attributes whose value can be rendered as text */
const RENDERED_ATTRS = new Set(['alt', 'label', 'placeholder', 'title', 'value'])

const TAG_START_RE = /[a-z]/
const TAG_NAME_END_RE = /[\s/>]/
const ATTR_NAME_END_RE = /[\s=/>]/
const WHITESPACE_RE = /\s/
const CLASS_SPLIT_RE = /\s+/

function createTokens(): DocumentTokens {
  return {
    tags: new Set(),
    classes: new Set(),
    ids: new Set(),
    attrs: new Set(),
  }
}

interface ScannedElement {
  tag: string
  id: string | null
  classes: string[]
  attrs: Array<[name: string, value: string | null]>
}

/**
 * Flattened structural programs, prepared for evaluation. Positions are
 * indices into `flat`; a program matches when its final compound matches.
 *
 * In avail/candidate lists, positions are encoded as `position << 1 | flag`,
 * where the flag records whether every element matched so far sits strictly
 * inside a beasties container (classic css-select bounds the whole selector,
 * ancestors included, to the container subtree).
 */
interface PreparedPrograms {
  programs: StructuralProgram[]
  flat: Array<{ test: CompoundTest, edge: ' ' | '>' | '+' | '~' | null, last: boolean, program: number }>
  /** anchor indices: start positions looked up by a token of their first compound */
  byClass: Map<string, number[]>
  byId: Map<string, number[]>
  byTag: Map<string, number[]>
  byAttr: Map<string, number[]>
  universal: number[]
}

function preparePrograms(programs: StructuralProgram[]): PreparedPrograms {
  const prepared: PreparedPrograms = {
    programs,
    flat: [],
    byClass: new Map(),
    byId: new Map(),
    byTag: new Map(),
    byAttr: new Map(),
    universal: [],
  }

  for (let p = 0; p < programs.length; p++) {
    const { compounds, combinators } = programs[p]!
    const start = prepared.flat.length
    for (let c = 0; c < compounds.length; c++) {
      prepared.flat.push({
        test: compounds[c]!,
        edge: combinators[c] ?? null,
        last: c === compounds.length - 1,
        program: p,
      })
    }
    const first = compounds[0]!
    if (first.classes?.length) {
      pushIndex(prepared.byClass, first.classes[0]!, start)
    }
    else if (first.ids?.length) {
      pushIndex(prepared.byId, first.ids[0]!, start)
    }
    else if (first.tag) {
      pushIndex(prepared.byTag, first.tag, start)
    }
    else if (first.attrs?.length) {
      pushIndex(prepared.byAttr, first.attrs[0]!.name, start)
    }
    else {
      prepared.universal.push(start)
    }
  }

  return prepared
}

function pushIndex(map: Map<string, number[]>, key: string, position: number) {
  const list = map.get(key)
  if (list) {
    list.push(position)
  }
  else {
    map.set(key, [position])
  }
}

function getAttrValue(element: ScannedElement, name: string): string | undefined {
  for (const [attrName, value] of element.attrs) {
    if (attrName === name) {
      return value ?? ''
    }
  }
  return undefined
}

function matchesAttr(test: AttrTest, element: ScannedElement): boolean {
  let value = getAttrValue(element, test.name)
  if (value === undefined) {
    return false
  }
  if (test.action === 'exists') {
    return true
  }
  let expected = test.value ?? ''
  if (test.ignoreCase) {
    value = value.toLowerCase()
    expected = expected.toLowerCase()
  }
  switch (test.action) {
    case 'equals':
      return value === expected
    case 'element':
      return expected.length > 0 && value.split(CLASS_SPLIT_RE).includes(expected)
    case 'start':
      return expected.length > 0 && value.startsWith(expected)
    case 'end':
      return expected.length > 0 && value.endsWith(expected)
    case 'any':
      return expected.length > 0 && value.includes(expected)
    case 'hyphen':
      return value === expected || value.startsWith(`${expected}-`)
  }
  return false
}

function matchesCompound(test: CompoundTest, element: ScannedElement): boolean {
  if (test.tag && test.tag !== element.tag) {
    return false
  }
  if (test.ids) {
    for (const id of test.ids) {
      if (element.id !== id) {
        return false
      }
    }
  }
  if (test.classes) {
    for (const cls of test.classes) {
      if (!element.classes.includes(cls)) {
        return false
      }
    }
  }
  if (test.attrs) {
    for (const attr of test.attrs) {
      if (!matchesAttr(attr, element)) {
        return false
      }
    }
  }
  return true
}

/**
 * Per-open-element matcher state, holding the program positions available to
 * this element's children and later siblings.
 *
 * Descendant positions live on a stack shared by every open frame rather than
 * in a list of their own: they only grow as the stack deepens, and a frame
 * that copied its parent's list would keep one progressively larger copy per
 * open element - `O(positions x depth^2)` entries for deeply nested input,
 * nearly all of them duplicates that the candidate set discards on read.
 */
interface ScanFrame {
  /** this element is (or is inside) a beasties container */
  container: boolean
  /** how much of the shared descendant stack is reachable from this frame */
  descLength: number
  /** positions reachable only by direct children (child edges) */
  child: number[]
  /** positions reachable only by the immediately-next child element */
  adjacent: number[]
  /**
   * positions reachable by any later child element (general sibling edges):
   * the first contributing child's list, deduplicated into a set once a later
   * child re-derives them
   */
  sibling: number[] | Set<number> | null
}

function createFrame(container: boolean, descLength: number, child: number[]): ScanFrame {
  return { container, descLength, child, adjacent: [], sibling: null }
}

/**
 * Scan HTML in a single pass, collecting the tag names, class names, ids and
 * attribute names present in the document, and evaluating any structural
 * programs against it. If `data-beasties-container` elements are present,
 * only tokens (and program completions) within those subtrees count.
 */
export interface ScanOptions {
  /**
   * Collect the codepoints of the document's text, which `@font-face` rules
   * with a `unicode-range` are matched against. Skipping the walk is worth it
   * when no compiled sheet has such a rule.
   * @default true
   */
  chars?: boolean
}

export function scanHtml(html: string, programs?: StructuralProgram[], options: ScanOptions = {}): DocumentTokens {
  const collectText = options.chars !== false
  const lower = html.toLowerCase()
  const all = createTokens()
  const contained = createTokens()

  // an entity we can't decode means the document's text is not fully known, so
  // `unicode-range` filtering has to be skipped rather than guess
  const text = createTextCodepoints()
  const collectChars = collectText
    ? (run: string) => addTextCodepoints(run, text)
    : () => {}

  const prepared = programs && programs.length > 0 ? preparePrograms(programs) : undefined
  const matchedAll = prepared ? Array.from<boolean>({ length: prepared.programs.length }).fill(false) : []
  const matchedContained = prepared ? Array.from<boolean>({ length: prepared.programs.length }).fill(false) : []
  const candidateSet = new Set<number>()
  // descendant positions reachable by the open frames, held once and without
  // duplicates: appended as the stack deepens, dropped again as it unwinds
  const descStack: number[] = []
  // encoded positions stay below `2 * flat.length`, so membership is a flag
  // per position rather than a set lookup on every push and pop
  const descMembers = new Uint8Array(prepared ? prepared.flat.length * 2 : 0)

  let containerFound = false
  const frames: ScanFrame[] = [createFrame(false, 0, [])]

  let i = 0
  const length = html.length

  while (i < length) {
    const textStart = i
    i = lower.indexOf('<', i)
    if (i === -1) {
      collectChars(html.slice(textStart))
      break
    }
    if (i > textStart) {
      collectChars(html.slice(textStart, i))
    }

    const next = lower[i + 1]

    if (next === '/') {
      const end = lower.indexOf('>', i)
      if (end === -1) {
        break
      }
      if (frames.length > 1) {
        frames.pop()
        const { descLength } = frames[frames.length - 1]!
        while (descStack.length > descLength) {
          descMembers[descStack.pop()!] = 0
        }
      }
      i = end + 1
      continue
    }

    if (next === '!') {
      if (lower.startsWith('<!--', i)) {
        const end = lower.indexOf('-->', i + 4)
        i = end === -1 ? length : end + 3
      }
      else {
        const end = lower.indexOf('>', i)
        i = end === -1 ? length : end + 1
      }
      continue
    }

    if (next === '?') {
      const end = lower.indexOf('>', i)
      i = end === -1 ? length : end + 1
      continue
    }

    if (!next || !TAG_START_RE.test(next)) {
      i++
      continue
    }

    // parse tag name
    let pos = i + 1
    while (pos < length && !TAG_NAME_END_RE.test(lower[pos]!)) {
      pos++
    }
    const tagName = lower.slice(i + 1, pos)

    const element: ScannedElement = { tag: tagName, id: null, classes: [], attrs: [] }
    let isContainer = false
    let selfClosing = false

    // parse attributes
    while (pos < length) {
      while (pos < length && WHITESPACE_RE.test(lower[pos]!)) {
        pos++
      }
      if (lower[pos] === '/') {
        selfClosing = true
        pos++
        continue
      }
      if (lower[pos] === '>' || pos >= length) {
        break
      }
      selfClosing = false

      const nameStart = pos
      while (pos < length && !ATTR_NAME_END_RE.test(lower[pos]!)) {
        pos++
      }
      const attrName = lower.slice(nameStart, pos)
      let value: string | null = null

      while (pos < length && WHITESPACE_RE.test(lower[pos]!)) {
        pos++
      }
      if (lower[pos] === '=') {
        pos++
        while (pos < length && WHITESPACE_RE.test(lower[pos]!)) {
          pos++
        }
        const quote = lower[pos]
        if (quote === '"' || quote === '\'') {
          const valueEnd = lower.indexOf(quote, pos + 1)
          value = html.slice(pos + 1, valueEnd === -1 ? length : valueEnd)
          pos = valueEnd === -1 ? length : valueEnd + 1
        }
        else {
          const valueStart = pos
          while (pos < length && !WHITESPACE_RE.test(lower[pos]!) && lower[pos] !== '>') {
            pos++
          }
          value = html.slice(valueStart, pos)
        }
      }

      if (attrName) {
        if (value !== null && RENDERED_ATTRS.has(attrName)) {
          collectChars(value)
        }
        value &&= decodeEntities(value)
        element.attrs.push([attrName, value])
        if (attrName === 'data-beasties-container') {
          isContainer = true
          containerFound = true
        }
        else if (attrName === 'class' && value !== null) {
          for (const cls of value.trim().split(CLASS_SPLIT_RE)) {
            if (cls) {
              element.classes.push(cls)
            }
          }
        }
        else if (attrName === 'id' && value !== null) {
          element.id = value.trim() || null
        }
      }
    }

    const frame = frames[frames.length - 1]!
    const insideContainer = frame.container || isContainer

    collectElement(all, element)
    if (insideContainer) {
      collectElement(contained, element)
    }

    let descOut: number[] | undefined
    let childOut: number[] | undefined

    if (prepared) {
      // the container element itself doesn't participate in structural matching
      const strictlyInside = frame.container

      candidateSet.clear()
      for (let k = 0; k < frame.descLength; k++) {
        candidateSet.add(descStack[k]!)
      }
      for (const list of [frame.child, frame.adjacent]) {
        for (const encoded of list) {
          candidateSet.add(encoded)
        }
      }
      if (frame.sibling) {
        for (const encoded of frame.sibling) {
          candidateSet.add(encoded)
        }
      }
      addAnchoredStarts(candidateSet, prepared, element)

      const adjacentOut: number[] = []
      frame.adjacent = adjacentOut
      let siblingOut: number[] | undefined

      for (const encoded of candidateSet) {
        const position = encoded >> 1
        const compound = prepared.flat[position]!
        if (!matchesCompound(compound.test, element)) {
          continue
        }
        const chainContained = (encoded & 1) === 1 && strictlyInside
        if (compound.last) {
          matchedAll[compound.program] = true
          if (chainContained) {
            matchedContained[compound.program] = true
          }
          continue
        }
        const nextEncoded = ((position + 1) << 1) | (chainContained ? 1 : 0)
        switch (compound.edge) {
          case ' ':
            (descOut ??= []).push(nextEncoded)
            break
          case '>':
            (childOut ??= []).push(nextEncoded)
            break
          case '+':
            adjacentOut.push(nextEncoded)
            break
          case '~':
            (siblingOut ??= []).push(nextEncoded)
            break
        }
      }

      if (siblingOut) {
        if (!frame.sibling) {
          frame.sibling = siblingOut
        }
        else {
          // later children re-derive the positions earlier ones added, so from
          // the second contributing child on they are kept in a set
          if (Array.isArray(frame.sibling)) {
            frame.sibling = new Set(frame.sibling)
          }
          for (const encoded of siblingOut) {
            frame.sibling.add(encoded)
          }
        }
      }
    }
    else {
      frame.adjacent = []
    }

    const isVoid = VOID_ELEMENTS.has(tagName) || selfClosing
    const isRawText = RAW_TEXT_ELEMENTS.has(tagName)

    if (!isVoid && !isRawText) {
      if (descOut) {
        // a position already reachable from this frame is re-derived by every
        // matching descendant; storing it again can never change a match
        for (const encoded of descOut) {
          if (!descMembers[encoded]) {
            descMembers[encoded] = 1
            descStack.push(encoded)
          }
        }
      }
      frames.push(createFrame(insideContainer, descStack.length, childOut ?? []))
    }

    i = lower[pos] === '>' ? pos + 1 : pos

    if (!isVoid && isRawText) {
      const close = lower.indexOf(`</${tagName}`, i)
      if (close === -1) {
        break
      }
      if (RENDERED_RAW_TEXT_ELEMENTS.has(tagName)) {
        collectChars(html.slice(i, close))
      }
      const end = lower.indexOf('>', close)
      i = end === -1 ? length : end + 1
    }
  }

  const tokens = containerFound ? contained : all
  if (collectText) {
    tokens.chars = toCodepointSet(text)
  }
  if (prepared) {
    const matched = containerFound ? matchedContained : matchedAll
    tokens.matchedPrograms = new Map()
    for (let p = 0; p < prepared.programs.length; p++) {
      tokens.matchedPrograms.set(prepared.programs[p]!, matched[p]!)
    }
  }
  return tokens
}

function collectElement(tokens: DocumentTokens, element: ScannedElement) {
  tokens.tags.add(element.tag)
  if (element.id) {
    tokens.ids.add(element.id)
  }
  for (const cls of element.classes) {
    tokens.classes.add(cls)
  }
  for (const [name] of element.attrs) {
    tokens.attrs.add(name)
  }
}

// start positions are encoded with an optimistic contained flag; each element
// in the chain (this one included) then ANDs its own containment into it
function addAnchoredStarts(candidates: Set<number>, prepared: PreparedPrograms, element: ScannedElement) {
  for (const cls of element.classes) {
    const starts = prepared.byClass.get(cls)
    if (starts) {
      for (const position of starts) {
        candidates.add((position << 1) | 1)
      }
    }
  }
  if (element.id) {
    const starts = prepared.byId.get(element.id)
    if (starts) {
      for (const position of starts) {
        candidates.add((position << 1) | 1)
      }
    }
  }
  const tagStarts = prepared.byTag.get(element.tag)
  if (tagStarts) {
    for (const position of tagStarts) {
      candidates.add((position << 1) | 1)
    }
  }
  for (const [name] of element.attrs) {
    const starts = prepared.byAttr.get(name)
    if (starts) {
      for (const position of starts) {
        candidates.add((position << 1) | 1)
      }
    }
  }
  for (const position of prepared.universal) {
    candidates.add((position << 1) | 1)
  }
}

function matchesCondition(condition: SelectorMatch, tokens: DocumentTokens): boolean {
  if (condition === true) {
    return true
  }
  if (condition.program) {
    const exact = tokens.matchedPrograms?.get(condition.program)
    if (exact !== undefined) {
      return exact
    }
    // fall through to token checks when this program wasn't evaluated
  }
  if (condition.classes) {
    for (const cls of condition.classes) {
      if (!tokens.classes.has(cls)) {
        return false
      }
    }
  }
  if (condition.ids) {
    for (const id of condition.ids) {
      if (!tokens.ids.has(id)) {
        return false
      }
    }
  }
  if (condition.tags) {
    for (const tag of condition.tags) {
      if (!tokens.tags.has(tag)) {
        return false
      }
    }
  }
  if (condition.attrs) {
    for (const attr of condition.attrs) {
      if (!tokens.attrs.has(attr)) {
        return false
      }
    }
  }
  return true
}

/** Collect structural programs referenced by the compiled sheets */
export function collectPrograms(sheets: CompiledSheet[]): StructuralProgram[] {
  const programs: StructuralProgram[] = []
  for (const sheet of sheets) {
    for (const rule of sheet.rules) {
      if (!rule.match) {
        continue
      }
      for (const condition of rule.match) {
        if (condition !== true && condition.program) {
          programs.push(condition.program)
        }
      }
    }
  }
  return programs
}

export interface RuntimeOptions {
  /**
   * Controls which keyframes rules are inlined _(default: `'critical'`)_
   */
  keyframes?: 'critical' | 'all' | 'none' | boolean
  /**
   * Inline critical font-face rules _(default: `false`; `true` when `fonts` is `true`)_
   */
  inlineFonts?: boolean
  /**
   * Preload critical fonts _(default: `false`; `true` when `fonts` is `true`)_
   *
   * Only faces whose family is declared by the critical CSS are preloaded, and
   * a face with a `unicode-range` only when the document's text needs it.
   */
  preloadFonts?: boolean
  /**
   * Shorthand for setting `inlineFonts` + `preloadFonts`. `true` enables both,
   * unless `inlineFonts` or `preloadFonts` is `false`; `false` disables both.
   */
  fonts?: boolean
}

export interface CriticalResult {
  css: string
  /** Font URLs that should be preloaded */
  fontPreloads: string[]
  /**
   * The rules *not* inlined, i.e. what the external stylesheet still needs to
   * provide. Only populated when `inverse` is requested.
   */
  inverseCss?: string
}

/**
 * Evaluate a compiled sheet against scanned document tokens, producing the
 * critical CSS subset.
 */
export function renderCriticalCss(sheet: CompiledSheet, tokens: DocumentTokens, options: RuntimeOptions & { inverse?: boolean } = {}): CriticalResult {
  let keyframesMode = options.keyframes ?? 'critical'
  if (keyframesMode === true) {
    keyframesMode = 'all'
  }
  if (keyframesMode === false) {
    keyframesMode = 'none'
  }
  const shouldPreloadFonts = options.fonts !== false && (options.preloadFonts ?? options.fonts) === true
  const shouldInlineFonts = options.fonts !== false && (options.inlineFonts ?? options.fonts) === true

  const rules = sheet.rules
  const texts: (string | null)[] = Array.from<string | null>({ length: rules.length }).fill(null)
  const inverseTexts: (string | null)[] | undefined = options.inverse
    ? Array.from<string | null>({ length: rules.length }).fill(null)
    : undefined

  const criticalFonts = new Set<string>()
  const criticalKeyframeNames = new Set<string>()
  const fontPreloads: string[] = []
  const preloadedFonts = new Set<string>()

  // first pass: style rules
  for (let i = 0; i < rules.length; i++) {
    const rule = rules[i]!
    if (rule.fontFace) {
      continue
    }
    if (rule.keyframes !== undefined) {
      continue
    }

    const text = ruleText(rule, tokens)
    if (inverseTexts) {
      inverseTexts[i] = ruleText(rule, tokens, true)
    }
    if (text === null) {
      continue
    }
    texts[i] = text

    if (rule.fontsUsed) {
      for (const family of rule.fontsUsed) {
        criticalFonts.add(normalizeFontFamily(family))
      }
    }
    if (rule.keyframesUsed) {
      for (const name of rule.keyframesUsed) {
        criticalKeyframeNames.add(name)
      }
    }
  }

  // second pass: @font-face and @keyframes, using usage data from the first
  for (let i = 0; i < rules.length; i++) {
    const rule = rules[i]!
    if (rule.keyframes !== undefined) {
      const keep = keyframesMode !== 'none' && (keyframesMode === 'all' || criticalKeyframeNames.has(rule.keyframes))
      if (keep) {
        texts[i] = rule.css ?? ''
      }
      else if (inverseTexts) {
        inverseTexts[i] = rule.css ?? ''
      }
      continue
    }
    if (rule.fontFace) {
      const { family, src, ranges } = rule.fontFace
      const used = !!family
        && criticalFonts.has(normalizeFontFamily(family))
        && unicodeRangeUsed(ranges, tokens.chars)
      if (used && src && shouldPreloadFonts && !preloadedFonts.has(src)) {
        preloadedFonts.add(src)
        fontPreloads.push(src.trim())
      }
      if (shouldInlineFonts && used) {
        texts[i] = rule.css ?? ''
      }
      else if (inverseTexts) {
        inverseTexts[i] = rule.css ?? ''
      }
    }
  }

  const result: CriticalResult = { css: assemble(texts, rules), fontPreloads }
  if (inverseTexts) {
    result.inverseCss = assemble(inverseTexts, rules)
  }
  return result
}

/** Emit every rule in the sheet, as when a stylesheet is inlined in full */
export function renderFullCss(sheet: CompiledSheet): string {
  return assemble(sheet.rules.map(wholeRuleText), sheet.rules)
}

function wholeRuleText(rule: CompiledRule): string {
  if (rule.css !== undefined) {
    return rule.css
  }
  return rule.selectors ? rule.selectors.join(',') + rule.body! : ''
}

/** Join rule texts, opening and closing at-rule wrappers as needed */
function assemble(texts: (string | null)[], rules: CompiledRule[]): string {
  const out: string[] = []
  let openWrap: string[] = []
  for (let i = 0; i < texts.length; i++) {
    const text = texts[i]
    if (text == null) {
      continue
    }
    const wrap = rules[i]!.wrap ?? []
    let common = 0
    while (common < openWrap.length && common < wrap.length && openWrap[common] === wrap[common]) {
      common++
    }
    for (let j = openWrap.length; j > common; j--) {
      out.push('}')
    }
    for (let j = common; j < wrap.length; j++) {
      out.push(wrap[j]!)
    }
    openWrap = wrap
    out.push(text)
  }
  for (let j = openWrap.length; j > 0; j--) {
    out.push('}')
  }
  return out.join('')
}

/**
 * The rule's text as inlined, or `null` when it isn't. With `invert`, returns
 * the complement instead: what the external stylesheet still has to provide.
 */
function ruleText(rule: CompiledRule, tokens: DocumentTokens, invert = false): string | null {
  if (rule.always) {
    return invert ? null : wholeRuleText(rule)
  }
  if (!rule.match) {
    return invert ? null : rule.css ?? null
  }
  const body = rule.body
  if (rule.selectors && body !== undefined) {
    const kept = rule.selectors.filter((_, index) => matchesCondition(rule.match![index]!, tokens) !== invert)
    if (kept.length === 0) {
      return null
    }
    return kept.join(',') + body
  }
  if (rule.match.some(condition => matchesCondition(condition, tokens)) !== invert) {
    return rule.css ?? ''
  }
  return null
}

/**
 * The mechanism to use for lazy-loading stylesheets, mirroring the classic
 * beasties `preload` option.
 */
export type PreloadStrategy = 'body' | 'media' | 'media-script' | 'swap' | 'swap-high' | 'swap-low' | 'js' | 'js-lazy'

export interface ProcessorOptions extends RuntimeOptions {
  /**
   * Which preload strategy to use for the original stylesheet links.
   * _(default: move stylesheet links to the end of the document and insert preload links in their place)_
   */
  preload?: PreloadStrategy | false
  /**
   * Add `<noscript>` fallback to JS-based strategies _(default: `true`)_
   */
  noscriptFallback?: boolean
  /**
   * CSP nonce to set on every `<style>` and `<script>` element beasties
   * injects. A processor is typically long-lived and a nonce must be unique
   * per response, so pass it to `process()` instead unless it is genuinely
   * constant for the lifetime of the processor.
   */
  nonce?: string
  /**
   * Cache rendered critical CSS keyed by the set of tokens found in the
   * document, so pages with the same shape don't re-evaluate the compiled
   * sheets _(default: `true`, keeping up to 100 entries)_
   */
  cache?: boolean | { maxSize?: number }
  /**
   * Inline stylesheets smaller than this many bytes in full, dropping their
   * `<link>` entirely _(default: `0`, disabled)_
   */
  inlineThreshold?: number
  /**
   * If the rules left for the external stylesheet to provide would be below
   * this many bytes, inline the stylesheet in full instead and drop its
   * `<link>` _(default: `0`, disabled)_
   */
  minimumExternalSize?: number
  /**
   * Receives warnings, e.g. for `<link rel="stylesheet">` tags with no
   * matching compiled sheet _(default: no warnings are emitted)_
   */
  logger?: { warn?: (message: string) => void }
}

const DEFAULT_CACHE_SIZE = 100

/**
 * Fingerprint the scanned tokens. Token sets iterate in insertion order,
 * which is deterministic for a given document shape; a differently-ordered
 * but equal set only costs a cache miss, never a wrong hit.
 */
function fingerprintTokens(tokens: DocumentTokens): string {
  const parts: string[] = []
  for (const set of [tokens.tags, tokens.classes, tokens.ids, tokens.attrs]) {
    for (const token of set) {
      parts.push(token)
    }
    parts.push('\n')
  }
  if (tokens.chars) {
    parts.push(Array.from(tokens.chars).join(','))
  }
  parts.push('\n')
  if (tokens.matchedPrograms) {
    for (const matched of tokens.matchedPrograms.values()) {
      parts.push(matched ? '1' : '0')
    }
  }
  return parts.join(' ')
}

const CSS_HREF_RE = /\.css(?:[?#]|$)/i

const CSS_LOADER_PREAMBLE = 'function $loadcss(u,m,l){(l=document.createElement(\'link\')).rel=\'stylesheet\';l.href=u;document.head.appendChild(l)}'
const CSS_LOADER_LAZY_PREAMBLE = CSS_LOADER_PREAMBLE.replace(
  'l.href',
  'l.media=\'print\';l.onload=function(){l.media=m};l.href',
)
const CSS_LOADER_INVOKE = '$loadcss(document.currentScript.dataset.href,document.currentScript.dataset.media)'

const DEFERRED_MEDIA_ATTR = 'data-beasties-media'
const DEFERRED_MEDIA_SCRIPT = `document.querySelectorAll('link[${DEFERRED_MEDIA_ATTR}]').forEach(function(l){l.media=l.getAttribute('${DEFERRED_MEDIA_ATTR}');l.removeAttribute('${DEFERRED_MEDIA_ATTR}')})`

function escapeAttr(value: string): string {
  return value.replace(/"/g, '&quot;')
}

/** An attribute as the HTML tokenizer reads it, with its value left raw (not entity-decoded) */
interface TagAttr {
  /** ASCII-lowercased, as a browser stores it */
  name: string
  /** As written in the document */
  rawName: string
  /** `null` for an attribute written without a value */
  value: string | null
}

interface ScannedTag {
  /** ASCII-lowercased */
  name: string
  /** Index just past the tag's closing `>` */
  end: number
  attrs: TagAttr[]
  selfClosing: boolean
}

interface LinkTag {
  start: number
  end: number
  attrs: TagAttr[]
  selfClosing: boolean
}

interface HeadScan {
  /** `<link>` start tags that a browser parses as elements of the head */
  links: LinkTag[]
  /** Index of the `</head>` end tag that closes the head, or -1 */
  headClose: number
}

/** Elements that a browser keeps in the head, rather than taking them to start the body */
const HEAD_ELEMENTS = new Set(['html', 'head', 'base', 'basefont', 'bgsound', 'link', 'meta', 'title', 'noscript', 'noframes', 'style', 'script', 'template'])

/**
 * Elements whose contents are raw text or RCDATA, so they hold no tags or
 * comments until their end tag. `<noscript>` is one only with scripting
 * enabled, which is how the browsers that run the injected loaders read it.
 */
const TEXT_ELEMENTS = new Set(['title', 'noscript', 'noframes', 'style', 'iframe', 'noembed', 'textarea', 'xmp'])

/**
 * Elements in template contents after which only a tree builder can tell
 * where the template ends: foreign content, `<col>` (which can leave the
 * template ignoring the start tags after it), `<select>` (whose contents
 * browsers no longer parse alike) and `<plaintext>`, which never ends
 */
const TEMPLATE_STOP_ELEMENTS = new Set(['col', 'math', 'plaintext', 'select', 'svg'])

/**
 * A character reference that decodes to whitespace, which a browser reads in
 * the head like the whitespace itself: `&Tab;`, `&NewLine;` or a numeric one,
 * whose `;` is optional
 */
const SPACE_REFERENCE_RE = /&(?:#(?:0*(?:9|1[023]|32)(?!\d)|[xX]0*(?:[9AaCcDd]|20)(?![\dA-Fa-f]));?|Tab;|NewLine;)/y

const ASCII_UPPER_RE = /[A-Z]/g
const ATTR_ESCAPE_RE = /["<>]/g
const ATTR_ESCAPES: Record<string, string> = { '"': '&quot;', '<': '&lt;', '>': '&gt;' }

/** The HTML tokenizer's whitespace, which is narrower than `\s` */
function isHtmlSpace(code: number): boolean {
  return code === 0x09 || code === 0x0A || code === 0x0C || code === 0x0D || code === 0x20
}

function isAsciiAlpha(code: number): boolean {
  return (code >= 0x41 && code <= 0x5A) || (code >= 0x61 && code <= 0x7A)
}

function asciiLowercase(value: string): string {
  return value.replace(ASCII_UPPER_RE, char => char.toLowerCase())
}

function skipHtmlSpace(html: string, pos: number): number {
  while (pos < html.length && isHtmlSpace(html.charCodeAt(pos))) {
    pos++
  }
  return pos
}

/** Like `skipHtmlSpace`, also skipping character references to whitespace */
function skipHeadSpace(html: string, pos: number): number {
  pos = skipHtmlSpace(html, pos)
  while (html.charCodeAt(pos) === 0x26) {
    SPACE_REFERENCE_RE.lastIndex = pos
    if (!SPACE_REFERENCE_RE.test(html)) {
      break
    }
    pos = skipHtmlSpace(html, SPACE_REFERENCE_RE.lastIndex)
  }
  return pos
}

/**
 * Whether `name` (lowercase ASCII letters) is at `pos`, compared ASCII
 * case-insensitively, followed by whitespace, `/` or `>` as an end tag that
 * closes raw text must be.
 */
function tagNameAt(html: string, pos: number, name: string): boolean {
  for (let j = 0; j < name.length; j++) {
    // for a lowercase letter, `| 0x20` only maps its uppercase form onto it
    if ((html.charCodeAt(pos + j) | 0x20) !== name.charCodeAt(j)) {
      return false
    }
  }
  const code = html.charCodeAt(pos + name.length)
  return isHtmlSpace(code) || code === 0x2F || code === 0x3E
}

/**
 * Read the tag whose name starts at `pos`, just past `<` or `</`, through the
 * tokenizer's tag name, attribute name and attribute value states, so a `>`
 * inside a quoted value does not end it. Returns `undefined` when the document
 * ends inside the tag, which a browser then drops.
 */
function readTag(html: string, pos: number): ScannedTag | undefined {
  const length = html.length
  const nameStart = pos
  while (pos < length) {
    const code = html.charCodeAt(pos)
    if (isHtmlSpace(code) || code === 0x2F || code === 0x3E) {
      break
    }
    pos++
  }
  const name = asciiLowercase(html.slice(nameStart, pos))
  const attrs: TagAttr[] = []
  let selfClosing = false
  while (pos < length) {
    const code = html.charCodeAt(pos)
    if (isHtmlSpace(code)) {
      pos++
      continue
    }
    if (code === 0x2F) {
      // only a `/` directly before `>` makes the tag self-closing
      pos++
      selfClosing = html.charCodeAt(pos) === 0x3E
      continue
    }
    if (code === 0x3E) {
      return { name, end: pos + 1, attrs, selfClosing }
    }
    // a name runs to whitespace, `/`, `>` or `=`, but its first character
    // can be anything else, `=` included
    const attrStart = pos++
    while (pos < length) {
      const next = html.charCodeAt(pos)
      if (isHtmlSpace(next) || next === 0x2F || next === 0x3E || next === 0x3D) {
        break
      }
      pos++
    }
    const rawName = html.slice(attrStart, pos)
    let value: string | null = null
    pos = skipHtmlSpace(html, pos)
    if (html.charCodeAt(pos) === 0x3D) {
      pos = skipHtmlSpace(html, pos + 1)
      const quote = html.charCodeAt(pos)
      if (quote === 0x22 || quote === 0x27) {
        const close = html.indexOf(quote === 0x22 ? '"' : '\'', pos + 1)
        if (close === -1) {
          return undefined
        }
        value = html.slice(pos + 1, close)
        pos = close + 1
      }
      else {
        // unquoted, or empty when `>` follows the `=`
        const valueStart = pos
        while (pos < length) {
          const next = html.charCodeAt(pos)
          if (isHtmlSpace(next) || next === 0x3E) {
            break
          }
          pos++
        }
        value = html.slice(valueStart, pos)
      }
    }
    attrs.push({ name: asciiLowercase(rawName), rawName, value })
  }
  return undefined
}

/** Index just past the comment that `<!--` opens at `start`, wherever the tokenizer ends it */
function commentEnd(html: string, start: number): number {
  const pos = start + 4
  // `<!-->` and `<!--->` close at once
  if (html.charCodeAt(pos) === 0x3E) {
    return pos + 1
  }
  if (html.charCodeAt(pos) === 0x2D && html.charCodeAt(pos + 1) === 0x3E) {
    return pos + 2
  }
  // then `-->` or `--!>`, after any number of dashes
  for (let dash = html.indexOf('--', pos); dash !== -1; dash = html.indexOf('--', dash + 1)) {
    let close = dash + 2
    if (html.charCodeAt(close) === 0x21) {
      close++
    }
    if (html.charCodeAt(close) === 0x3E) {
      return close + 1
    }
  }
  return html.length
}

/** Index just past a DOCTYPE or bogus comment opened at `start`, which the first `>` ends */
function bogusCommentEnd(html: string, start: number): number {
  const end = html.indexOf('>', start + 2)
  return end === -1 ? html.length : end + 1
}

/** Index of the `</name` end tag that closes raw text or RCDATA from `pos`, or -1 */
function rawTextEnd(html: string, pos: number, name: string): number {
  for (let close = html.indexOf('</', pos); close !== -1; close = html.indexOf('</', close + 2)) {
    if (tagNameAt(html, close + 2, name)) {
      return close
    }
  }
  return -1
}

/**
 * Index of the `</script` end tag that closes script data from `pos`, or -1.
 * Follows the escaped and double-escaped states, in which `<!--` and a nested
 * `<script>` keep a `</script>` from closing the element.
 */
function scriptDataEnd(html: string, pos: number): number {
  const DATA = 0
  const ESCAPED = 1
  const DOUBLE_ESCAPED = 2
  let state = DATA
  for (let k = pos; k < html.length; k++) {
    const code = html.charCodeAt(k)
    if (code === 0x3C) {
      if (html.charCodeAt(k + 1) === 0x2F) {
        if (tagNameAt(html, k + 2, 'script')) {
          if (state !== DOUBLE_ESCAPED) {
            return k
          }
          state = ESCAPED
        }
      }
      else if (state === DATA) {
        if (html.startsWith('<!--', k)) {
          state = ESCAPED
          // step onto the dashes only, so `<!-->` and `<!--->` leave it again
          k++
        }
      }
      else if (state === ESCAPED && tagNameAt(html, k + 1, 'script')) {
        state = DOUBLE_ESCAPED
      }
    }
    else if (code === 0x2D && state !== DATA && html.startsWith('-->', k)) {
      state = DATA
      k += 2
    }
  }
  return -1
}

/**
 * Tokenize the document head as a browser with scripting enabled does, up to
 * whatever ends it: text, an element that belongs in the body, `</head>`,
 * `</body>` or `</html>`. A head holds no foreign content, and the only
 * tokenizer states its elements switch to are the raw text, RCDATA and script
 * data handled here, so every `<link>` this returns is one a browser parses as
 * a tag, and never text inside a comment, raw text or another tag's attribute
 * value. The links in a `<template>`'s contents are inert and skipped, and an
 * element there that only a tree builder can read past, like `<svg>`, ends
 * the scan early, leaving the links after it alone.
 */
function scanHead(html: string): HeadScan {
  const links: LinkTag[] = []
  const length = html.length
  // open `<template>` elements, whose contents are parsed by other rules
  let templates = 0
  // a byte order mark is not document content
  let i = html.charCodeAt(0) === 0xFEFF ? 1 : 0
  while (i < length) {
    const lt = html.indexOf('<', i)
    if (templates === 0 && skipHeadSpace(html, i) < (lt === -1 ? length : lt)) {
      // text other than whitespace starts the body
      return { links, headClose: -1 }
    }
    if (lt === -1) {
      break
    }
    i = lt

    const next = html.charCodeAt(i + 1)
    if (next === 0x21) {
      // `<!DOCTYPE` and other markup declarations outside foreign content end at the first `>`
      i = html.startsWith('<!--', i) ? commentEnd(html, i) : bogusCommentEnd(html, i)
      continue
    }
    if (next === 0x3F) {
      i = bogusCommentEnd(html, i)
      continue
    }
    if (next === 0x2F) {
      const first = html.charCodeAt(i + 2)
      if (!isAsciiAlpha(first)) {
        // `</>` is dropped, and anything else that opens no tag name is a bogus comment
        i = first === 0x3E ? i + 3 : bogusCommentEnd(html, i)
        continue
      }
      const tag = readTag(html, i + 2)
      if (!tag) {
        break
      }
      if (templates > 0) {
        if (tag.name === 'template') {
          templates--
        }
      }
      else if (tag.name === 'head') {
        return { links, headClose: i }
      }
      else if (tag.name === 'body' || tag.name === 'html' || tag.name === 'br') {
        break
      }
      // any other end tag is ignored, in the head and in template contents alike
      i = tag.end
      continue
    }
    if (!isAsciiAlpha(next)) {
      // a `<` that opens no tag is text
      if (templates === 0) {
        break
      }
      i++
      continue
    }

    const tag = readTag(html, i + 1)
    if (!tag || (templates === 0 ? !HEAD_ELEMENTS.has(tag.name) : TEMPLATE_STOP_ELEMENTS.has(tag.name))) {
      break
    }
    if (tag.name === 'template') {
      templates++
    }
    else if (tag.name === 'link' && templates === 0) {
      links.push({ start: i, end: tag.end, attrs: tag.attrs, selfClosing: tag.selfClosing })
    }
    i = tag.end
    if (tag.name === 'script' || TEXT_ELEMENTS.has(tag.name)) {
      const close = tag.name === 'script' ? scriptDataEnd(html, i) : rawTextEnd(html, i, tag.name)
      if (close === -1) {
        break
      }
      i = close
    }
  }
  return { links, headClose: -1 }
}

/** The raw value of the first attribute named `name` (as a browser keeps the first of duplicates), `''` if it has none, or `null` if absent */
function attrValue(attrs: TagAttr[], name: string): string | null {
  const attr = attrs.find(attr => attr.name === name)
  return attr ? attr.value ?? '' : null
}

/** Whether an attribute value is `keyword`, compared ASCII case-insensitively */
function isKeyword(value: string | null, keyword: string): boolean {
  return value !== null && asciiLowercase(value) === keyword
}

/** Set an attribute, replacing the first of that name in place or adding it at the end */
function withAttr(attrs: TagAttr[], name: string, value: string): TagAttr[] {
  const index = attrs.findIndex(attr => attr.name === name)
  if (index === -1) {
    return [...attrs, { name, rawName: name, value }]
  }
  const next = attrs.slice()
  next[index] = { ...attrs[index]!, value }
  return next
}

function withoutAttr(attrs: TagAttr[], name: string): TagAttr[] {
  return attrs.filter(attr => attr.name !== name)
}

function toPreload(attrs: TagAttr[]): TagAttr[] {
  return withAttr(withAttr(attrs, 'rel', 'preload'), 'as', 'style')
}

/**
 * Write a `<link>` tag from parsed attributes. Every value is double-quoted
 * with `"`, `<` and `>` escaped, which leaves what it decodes to unchanged,
 * so the tag parses back to the same attributes wherever it is placed, and
 * its only `<` and `>` are its own: it can't close an enclosing `<noscript>`.
 * Duplicates, which a browser ignores, are dropped, and so are names that
 * only malformed markup produces: those holding `<`, and those starting with
 * `=`, which would otherwise read as the value of a preceding attribute
 * written without one.
 */
function serializeLink(attrs: TagAttr[], selfClosing: boolean): string {
  let out = '<link'
  const seen = new Set<string>()
  for (const attr of attrs) {
    if (seen.has(attr.name) || attr.rawName[0] === '=' || attr.rawName.includes('<')) {
      continue
    }
    seen.add(attr.name)
    out += ` ${attr.rawName}`
    if (attr.value !== null) {
      out += `="${attr.value.replace(ATTR_ESCAPE_RE, char => ATTR_ESCAPES[char]!)}"`
    }
  }
  return out + (selfClosing ? '/>' : '>')
}

/**
 * Where to append to the body: before a `</body>` that only whitespace and
 * `</html>` follow, and otherwise at the end of the document, which a browser
 * also appends to the body. A `</body>` further back may be text inside a
 * comment, script or attribute value, so it is never taken for the end of the
 * body. A comment or tag that the end of the document cuts off would take in
 * anything appended after it, and is not counted as following the `</body>`.
 */
function bodyAppendIndex(html: string): number {
  // after the last `>`, a `<` can only open a comment or tag that never ends
  const closed = html.lastIndexOf('>') + 1
  const cutOff = html.charCodeAt(skipHtmlSpace(html, closed)) === 0x3C
  let end = skipHtmlSpaceBackward(html, cutOff ? closed : html.length)
  const htmlClose = endTagBefore(html, end, 'html')
  if (htmlClose !== -1) {
    end = skipHtmlSpaceBackward(html, htmlClose)
  }
  const bodyClose = endTagBefore(html, end, 'body')
  return bodyClose === -1 ? html.length : bodyClose
}

function skipHtmlSpaceBackward(html: string, end: number): number {
  while (end > 0 && isHtmlSpace(html.charCodeAt(end - 1))) {
    end--
  }
  return end
}

/** Start of a `</name>` end tag, whitespace allowed before its `>`, that ends right at `end`, or -1 */
function endTagBefore(html: string, end: number, name: string): number {
  if (html.charCodeAt(end - 1) !== 0x3E) {
    return -1
  }
  const start = skipHtmlSpaceBackward(html, end - 1) - name.length - 2
  if (start < 0 || html.charCodeAt(start) !== 0x3C || html.charCodeAt(start + 1) !== 0x2F) {
    return -1
  }
  for (let j = 0; j < name.length; j++) {
    if ((html.charCodeAt(start + 2 + j) | 0x20) !== name.charCodeAt(j)) {
      return -1
    }
  }
  return start
}

// scanned rather than matched, since `/[?#].*$/` backtracks quadratically on a
// href with many `?`/`#` characters
function normalizeHref(href: string): string {
  const query = href.indexOf('?')
  const hash = href.indexOf('#')
  let end = href.length
  if (query !== -1) {
    end = query
  }
  if (hash !== -1 && hash < end) {
    end = hash
  }
  let start = 0
  if (href[0] === '.' && href[1] === '/') {
    start = 2
  }
  else if (href[0] === '/') {
    start = 1
  }
  return href.slice(start, end)
}

function sheetForHref(sheets: CompiledSheet[], href: string): CompiledSheet | undefined {
  const normalized = normalizeHref(href)
  return sheets.find((sheet) => {
    if (!sheet.href) {
      return false
    }
    const sheetHref = normalizeHref(sheet.href)
    return normalized === sheetHref || normalized.endsWith(`/${sheetHref}`)
  })
}

interface Edit {
  start: number
  end: number
  text: string
}

function applyEdits(html: string, edits: Edit[]): string {
  edits.sort((a, b) => a.start - b.start || a.end - b.end)
  let out = ''
  let cursor = 0
  for (const edit of edits) {
    if (edit.start < cursor) {
      continue
    }
    out += html.slice(cursor, edit.start) + edit.text
    cursor = edit.end
  }
  return out + html.slice(cursor)
}

/**
 * Create a `process(html)` function which inlines critical CSS from the
 * compiled sheets into rendered HTML.
 */
export interface ProcessOptions {
  /**
   * CSP nonce to set on every `<style>` and `<script>` element injected into
   * this document, overriding any nonce given to `createProcessor`.
   */
  nonce?: string
}

export function createProcessor(plans: Array<CompiledSheet | CompactPlan>, options: ProcessorOptions = {}): {
  process: (html: string, processOptions?: ProcessOptions) => string
  extract: (html: string) => CriticalResult
} {
  const sheets = plans.map(plan => (isCompactPlan(plan) ? decodePlan(plan) : plan))
  const programs = collectPrograms(sheets)
  const scanOptions: ScanOptions = {
    chars: sheets.some(sheet => sheet.rules.some(rule => rule.fontFace?.ranges)),
  }

  const cacheSize = options.cache === false ? 0 : (typeof options.cache === 'object' ? options.cache.maxSize ?? DEFAULT_CACHE_SIZE : DEFAULT_CACHE_SIZE)
  const cache = cacheSize > 0 ? new Map<string, Map<CompiledSheet, CriticalResult>>() : undefined

  // the inverse is only needed to compare against `minimumExternalSize`
  const renderOptions = { ...options, inverse: !!options.minimumExternalSize }
  const fullCssCache = new Map<CompiledSheet, string>()

  function fullCss(sheet: CompiledSheet): string {
    let css = fullCssCache.get(sheet)
    if (css === undefined) {
      css = renderFullCss(sheet)
      fullCssCache.set(sheet, css)
    }
    return css
  }

  /**
   * Whether the whole stylesheet should be inlined, making its `<link>`
   * unnecessary: either it is small enough outright, or what would be left for
   * it to serve is small enough that the request isn't worth saving.
   */
  function inlineInFull(sheet: CompiledSheet, critical: CriticalResult): boolean {
    if (options.inlineThreshold && sheet.size < options.inlineThreshold) {
      return true
    }
    if (options.minimumExternalSize && critical.inverseCss !== undefined) {
      return critical.inverseCss.length < options.minimumExternalSize
    }
    return false
  }

  function renderSheet(sheet: CompiledSheet, tokens: DocumentTokens, key: string | undefined): CriticalResult {
    if (!cache || key === undefined) {
      return renderCriticalCss(sheet, tokens, renderOptions)
    }
    let bySheet = cache.get(key)
    if (bySheet) {
      // refresh recency
      cache.delete(key)
      cache.set(key, bySheet)
    }
    else {
      bySheet = new Map()
      cache.set(key, bySheet)
      if (cache.size > cacheSize) {
        cache.delete(cache.keys().next().value!)
      }
    }
    let result = bySheet.get(sheet)
    if (!result) {
      result = renderCriticalCss(sheet, tokens, renderOptions)
      bySheet.set(sheet, result)
    }
    return result
  }

  function skippedSheets(html: string): Set<CompiledSheet> | undefined {
    let skipped: Set<CompiledSheet> | undefined
    for (const { attrs } of scanHead(html).links) {
      if (!isKeyword(attrValue(attrs, 'rel'), 'stylesheet') || attrValue(attrs, 'data-beasties-skip') === null) {
        continue
      }
      const href = attrValue(attrs, 'href')
      const sheet = href ? sheetForHref(sheets, href) : undefined
      if (sheet) {
        (skipped ??= new Set()).add(sheet)
      }
    }
    return skipped
  }

  function extract(html: string): CriticalResult {
    const tokens = scanHtml(html, programs, scanOptions)
    const key = cache ? fingerprintTokens(tokens) : undefined
    const skipped = skippedSheets(html)
    const css: string[] = []
    const fontPreloads: string[] = []
    for (const sheet of sheets) {
      if (skipped?.has(sheet)) {
        continue
      }
      const result = renderSheet(sheet, tokens, key)
      css.push(inlineInFull(sheet, result) ? fullCss(sheet) : result.css)
      fontPreloads.push(...result.fontPreloads)
    }
    return { css: css.join(''), fontPreloads }
  }

  function process(html: string, processOptions?: ProcessOptions): string {
    const tokens = scanHtml(html, programs, scanOptions)
    const key = cache ? fingerprintTokens(tokens) : undefined
    const strategy = options.preload
    const nonce = processOptions?.nonce ?? options.nonce
    const nonceAttr = nonce ? ` nonce="${escapeAttr(nonce)}"` : ''

    let firstLinkIndex = -1
    const edits: Edit[] = []
    const bodyAppends: string[] = []
    let deferredMedia = false
    const criticalParts: string[] = []
    const fontPreloads = new Set<string>()
    const existingFontPreloads = new Set<string>()
    let isFirstSheet = true
    const head = scanHead(html)

    for (const { start, end, attrs, selfClosing } of head.links) {
      const rel = attrValue(attrs, 'rel')
      if (!isKeyword(rel, 'stylesheet')) {
        if (isKeyword(rel, 'preload') && isKeyword(attrValue(attrs, 'as'), 'font')) {
          const preloaded = attrValue(attrs, 'href')
          if (preloaded) {
            existingFontPreloads.add(preloaded)
          }
        }
        continue
      }
      if (attrValue(attrs, 'data-beasties-skip') !== null) {
        continue
      }
      const href = attrValue(attrs, 'href')
      if (!href) {
        continue
      }
      const sheet = sheetForHref(sheets, href)
      if (!sheet) {
        if (CSS_HREF_RE.test(href)) {
          options.logger?.warn?.(`Unable to locate stylesheet: ${href}`)
        }
        continue
      }

      const result = renderSheet(sheet, tokens, key)
      const wholeSheet = inlineInFull(sheet, result)
      criticalParts.push(wholeSheet ? fullCss(sheet) : result.css)
      for (const preload of result.fontPreloads) {
        fontPreloads.add(preload)
      }

      const tag = html.slice(start, end)
      if (firstLinkIndex === -1) {
        firstLinkIndex = start
      }

      if (wholeSheet) {
        // nothing left to load, so the link (and any loader for it) goes away
        edits.push({ start, end, text: '' })
        continue
      }

      if (strategy === false) {
        continue
      }

      const rawMedia = attrValue(attrs, 'media')
      const media = rawMedia && isSafeMediaValue(rawMedia) ? rawMedia : undefined
      // edited, copied and moved tags are written from the parsed attributes,
      // so a value that merely contains attribute-like text is never edited
      const write = (edited: TagAttr[]) => serializeLink(edited, selfClosing)
      let newTag = tag
      let noscriptFallback = false
      let scriptAfter: string | undefined

      if (strategy === 'body') {
        // written again like the copies: the end of the document may be inside
        // a comment or script, which a `-->` or `</script>` in a value would end
        bodyAppends.push(write(attrs))
        newTag = ''
      }
      else if (strategy === 'media-script') {
        newTag = write(withAttr(withAttr(attrs, 'media', 'print'), DEFERRED_MEDIA_ATTR, media || 'all'))
        deferredMedia = true
        noscriptFallback = true
      }
      else if (strategy === 'media') {
        newTag = write(withAttr(withAttr(attrs, 'media', 'print'), 'onload', `this.media='${media || 'all'}'`))
        noscriptFallback = true
      }
      else if (strategy === 'swap') {
        newTag = write(toPreload(withAttr(attrs, 'onload', 'this.rel=\'stylesheet\'')))
        noscriptFallback = true
      }
      else if (strategy === 'swap-high') {
        newTag = write(withAttr(withAttr(withAttr(withAttr(attrs, 'rel', 'alternate stylesheet preload'), 'title', 'styles'), 'as', 'style'), 'onload', 'this.title=\'\';this.rel=\'stylesheet\''))
        noscriptFallback = true
      }
      else if (strategy === 'swap-low') {
        newTag = write(withAttr(withAttr(withAttr(attrs, 'rel', 'alternate stylesheet'), 'title', 'styles'), 'onload', 'this.title=\'\';this.rel=\'stylesheet\''))
        noscriptFallback = true
      }
      else if (strategy === 'js' || strategy === 'js-lazy') {
        const preamble = isFirstSheet ? (strategy === 'js-lazy' ? CSS_LOADER_LAZY_PREAMBLE : CSS_LOADER_PREAMBLE) : ''
        scriptAfter = `<script${nonceAttr} data-href="${escapeAttr(href)}" data-media="${escapeAttr(media || 'all')}">${preamble}${CSS_LOADER_INVOKE}</script>`
        newTag = write(toPreload(attrs))
        noscriptFallback = true
      }
      else {
        // default: preload link in place, stylesheet link moved to end of body
        bodyAppends.push(write(withoutAttr(attrs, 'id')))
        newTag = write(toPreload(attrs))
      }

      if (options.noscriptFallback !== false && noscriptFallback) {
        // a written tag's only `<` is its own, so it can't close the <noscript> early
        edits.push({ start: end, end, text: `<noscript>${write(withoutAttr(attrs, 'id'))}</noscript>` })
      }

      if (scriptAfter) {
        edits.push({ start: end, end, text: scriptAfter })
      }

      if (newTag !== tag) {
        edits.push({ start, end, text: newTag })
      }

      isFirstSheet = false
    }

    for (const preloaded of existingFontPreloads) {
      fontPreloads.delete(preloaded)
    }

    const critical = criticalParts.join('')
    if (!critical && fontPreloads.size === 0 && edits.length === 0 && bodyAppends.length === 0) {
      return html
    }

    const headInsertions: string[] = []
    for (const preload of fontPreloads) {
      headInsertions.push(`<link rel="preload" as="font" crossorigin="anonymous" href="${escapeAttr(preload)}">`)
    }
    if (critical) {
      headInsertions.push(`<style${nonceAttr}>${critical}</style>`)
    }

    if (deferredMedia) {
      bodyAppends.push(`<script${nonceAttr}>${DEFERRED_MEDIA_SCRIPT}</script>`)
    }

    if (headInsertions.length > 0) {
      let insertAt = firstLinkIndex
      if (insertAt === -1) {
        insertAt = head.headClose === -1 ? 0 : head.headClose
      }
      edits.push({ start: insertAt, end: insertAt, text: headInsertions.join('') })
    }

    if (bodyAppends.length > 0) {
      const insertAt = bodyAppendIndex(html)
      edits.push({ start: insertAt, end: insertAt, text: bodyAppends.join('') })
    }

    return applyEdits(html, edits)
  }

  return { process, extract }
}
