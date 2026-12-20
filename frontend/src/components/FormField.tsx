import { useId } from 'react'
import { Check } from 'lucide-react'
import { Combobox } from './Combobox'
import { FIELD_HELP, formatBrand, valueLabel } from '../lib/labels'
import { num, sanitizeNumberInput } from '../lib/validation'
import type { FeatureMeta, MetaResponse } from '../types/api'

const POPULAR_PROVINCES = ['ha-noi', 'tp-ho-chi-minh', 'da-nang', 'hai-phong', 'binh-duong']

interface Props {
  feature: FeatureMeta
  meta: MetaResponse
  value: string
  error?: string
  disabled?: boolean
  brand: string
  model?: string
  onChange: (name: string, value: string) => void
}

const normKey = (s: string) => s.normalize('NFKD').replace(/[\u0300-\u036f]/g, '').toLowerCase().replace(/[^a-z0-9]+/g, '')

function resolveVariantOptions(meta: MetaResponse, brand: string, model: string, fallback: string[]): string[] {
  if (!brand) return fallback
  const brandVarMap = meta.valuation_model_variants?.[brand]
  if (!brandVarMap) return []
  const modelKey = model.trim().toLowerCase()
  if (!modelKey) {
    const out: string[] = []
    const seen = new Set<string>()
    for (const list of Object.values(brandVarMap)) {
      for (const v of list) {
        if (!seen.has(v)) {
          seen.add(v)
          out.push(v)
          if (out.length >= 120) return out
        }
      }
    }
    return out
  }
  if (brandVarMap[modelKey]?.length) return brandVarMap[modelKey]
  const nk = normKey(modelKey)
  if (!nk) return []
  for (const [k, list] of Object.entries(brandVarMap)) {
    if (normKey(k) === nk) return list
  }
  return []
}

export function FormField({ feature: f, meta, value, error, disabled, brand, model = '', onChange }: Props) {
  const uid = useId()
  const id = `f-${f.name}`
  const help = FIELD_HELP[f.name]
  const hasHint = Boolean(help?.hint) || (f.type === 'number' && f.min != null && f.max != null)
  const describedBy = `${hasHint ? `${uid}-hint` : ''}${error ? ` ${uid}-err` : ''}`.trim() || undefined
  const common = { id, name: f.name, disabled, 'aria-invalid': error ? (true as const) : undefined, 'aria-describedby': describedBy, 'aria-required': f.required || undefined }
  const brandModels = meta.valuation_brand_models ?? meta.brand_models

  let control
  const isOrigin = f.name === 'origin' && f.type === 'category' && f.options.length > 0 && f.options.length <= 3
  if (f.type === 'number') {
    control = (
      <div className="relative">
        <input
          {...common} type="text" inputMode={f.integer ? 'numeric' : 'decimal'} autoComplete="off" className={`input ${help?.unit ? 'pr-12' : ''}`}
          placeholder={help?.placeholder} value={value}
          onChange={(e) => { const next = sanitizeNumberInput(e.target.value, f.integer); if (next !== null) onChange(f.name, next) }}
        />
        {help?.unit && <span className="pointer-events-none absolute inset-y-0 right-3 grid place-items-center text-sm text-mute">{help.unit}</span>}
      </div>
    )
  } else if (f.name === 'model' || f.free_text) {
    const listId = `${id}-list`
    const options = f.name === 'model'
      ? (brand ? (brandModels[brand] ?? []) : [])
      : resolveVariantOptions(meta, brand, model, f.options)
    const ph = f.name === 'model' && brand && options.length === 0
      ? `Chưa có dòng xe từ ${meta.catalog_max_year ?? 2025} trở về trước`
      : help?.placeholder
    control = (
      <>
        <input {...common} type="text" autoComplete="off" maxLength={60} list={listId} className="input" placeholder={ph} value={value}
          onChange={(e) => onChange(f.name, e.target.value)} />
        <datalist id={listId}>{options.slice(0, 200).map((o) => <option key={o} value={o} />)}</datalist>
      </>
    )
  } else if (isOrigin) {
    const opts = f.options
      .map((o) => ({ value: o, label: valueLabel('origin', o) }))
      .sort((a, b) => a.label.localeCompare(b.label, 'vi'))
    control = (
      <div role="group" aria-labelledby={`${uid}-lbl`} aria-describedby={describedBy} className="grid grid-cols-2 gap-2">
        {opts.map((o) => {
          const active = value === o.value
          return (
            <button
              key={o.value}
              type="button"
              disabled={disabled}
              aria-pressed={active}
              onClick={() => onChange(f.name, active ? '' : o.value)}
              className={`flex min-h-11 items-center justify-center gap-1.5 rounded-lg border px-3 py-2 text-sm transition-colors disabled:bg-haze disabled:text-mute ${
                active
                  ? 'border-navy bg-azure-soft font-semibold text-navy shadow-[0_0_0_1px_var(--color-navy)]'
                  : 'border-line bg-white text-ink-soft hover:border-navy/40 hover:bg-haze/60'
              }`}
            >
              {active && <Check className="size-4 shrink-0 text-navy" aria-hidden />}
              <span>{o.label}</span>
            </button>
          )
        })}
      </div>
    )
  } else {
    const opts = f.options.map((o) => {
      const count = f.name === 'brand' ? (brandModels[o] ?? []).length : 0
      return {
        value: o,
        label: f.name === 'brand' ? formatBrand(o) : valueLabel(f.name, o),
        hint: f.name === 'brand' && count > 0 ? `${count} dòng xe` : undefined,
      }
    })
    opts.sort((a, b) => a.label.localeCompare(b.label, 'vi'))
    const ph = f.name === 'brand'
      ? 'Chọn hoặc gõ tên hãng'
      : f.name === 'province'
        ? 'Gõ hoặc chọn tỉnh/thành'
        : f.required
          ? `Chọn ${f.label.toLowerCase()}`
          : 'Không chọn'
    const quickProvinces = f.name === 'province' ? POPULAR_PROVINCES.filter((p) => f.options.includes(p)) : []
    control = (
      <>
        <Combobox id={id} options={opts} value={value} onChange={(v) => onChange(f.name, v)} placeholder={ph} emptyLabel={f.required ? undefined : 'Không chọn'}
          disabled={disabled} invalid={Boolean(error)} describedBy={describedBy} required={f.required} noResults="Không có lựa chọn nào khớp" />
        {quickProvinces.length > 0 && (
          <div className="mt-2 flex flex-wrap gap-1.5" aria-label="Chọn nhanh tỉnh/thành phổ biến">
            {quickProvinces.map((p) => {
              const active = value === p
              return (
                <button
                  key={p}
                  type="button"
                  disabled={disabled}
                  aria-pressed={active}
                  onClick={() => onChange(f.name, active ? '' : p)}
                  className={`rounded-full border px-2.5 py-1 text-xs font-medium transition-colors disabled:opacity-50 ${
                    active
                      ? 'border-navy bg-azure-soft text-navy'
                      : 'border-line bg-white text-ink-soft hover:border-navy hover:bg-azure-soft hover:text-navy'
                  }`}
                >
                  {valueLabel('province', p)}
                </button>
              )
            })}
          </div>
        )}
      </>
    )
  }

  const range = f.type === 'number' && f.min != null && f.max != null ? ` (${num(f, f.min)} – ${num(f, f.max)})` : ''
  return (
    <div>
      {isOrigin ? (
        <span id={`${uid}-lbl`} className="label">
          {f.label}
          {f.required ? <span className="ml-0.5 text-bad" aria-hidden> *</span> : <span className="ml-1.5 text-xs font-normal text-mute">tùy chọn</span>}
        </span>
      ) : (
        <label htmlFor={id} className="label">
          {f.label}
          {f.required ? <span className="ml-0.5 text-bad" aria-hidden> *</span> : <span className="ml-1.5 text-xs font-normal text-mute">tùy chọn</span>}
        </label>
      )}
      {control}
      {hasHint && <p id={`${uid}-hint`} className="mt-1 text-xs leading-snug text-mute">{help?.hint}{range}</p>}
      {error && <p id={`${uid}-err`} role="alert" className="mt-1 text-sm font-medium text-bad">{error}</p>}
    </div>
  )
}
