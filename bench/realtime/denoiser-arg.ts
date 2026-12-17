/**
 * The `dn=` page argument: SVGF options of the chain's `DiffuseSpecularDenoiser`, `key:value` pairs joined with `;`. A plain key applies to both signals
 * (`fireflyClamp:0`), a `diffuse.` / `specular.` prefix to one of them (`diffuse.fireflyClamp:32`). Numbers are parsed, anything else stays a string.
 */
export function parseDenoiserArg(arg: string | undefined): Record<string, unknown> | undefined {
  if (!arg) return undefined;
  const out: Record<string, unknown> = {};
  for (const kv of arg.split(';').filter(Boolean)) {
    const i = kv.indexOf(':');
    if (i < 0) throw new Error(`dn=${arg}: "${kv}" is not key:value`);
    const key = kv.slice(0, i);
    const raw = kv.slice(i + 1);
    const value = raw === 'true' ? true : raw === 'false' ? false : Number.isNaN(Number(raw)) ? raw : Number(raw);
    const dot = key.indexOf('.');
    if (dot > 0) {
      const sig = key.slice(0, dot);
      if (sig !== 'diffuse' && sig !== 'specular') throw new Error(`dn=${arg}: unknown signal "${sig}" (diffuse, specular)`);
      const sub = (out[sig] ??= {}) as Record<string, unknown>;
      sub[key.slice(dot + 1)] = value;
    } else out[key] = value;
  }
  return out;
}
