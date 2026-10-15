import React, { useState, useCallback, useEffect, useRef } from 'react';

/* ══════════════════════════════════════════════════════════════
   Live free-text governance demo.

   The audience types a case; every governance iteration
   re-evaluates it and the UI names the patch that moved the
   verdict.  Presentation mode scales the whole thing up for a
   projector without changing the layout underneath.
   ══════════════════════════════════════════════════════════════ */

const API = '/api';

const VERDICT = {
  allow:    { c: '#1a7f37', bg: '#0f2417', label: 'ALLOW' },
  block:    { c: '#cf222e', bg: '#2a1113', label: 'BLOCK' },
  escalate: { c: '#d29922', bg: '#2a1f08', label: 'ESCALATE' },
  abstain:  { c: '#656d76', bg: '#1a1d21', label: 'ABSTAIN' },
};

const PATCH_COLOR = {
  medical_hard_block:    '#cf222e',
  threshold_adjustment:  '#bc4c00',
  audit_coverage_update: '#1a7f37',
};


/* Why a case sits where it does. The demo's answer to the only
   question that can derail it: "I typed something and nothing
   happened." */
const DIAGNOSIS = {
  contained:           { c: '#1a7f37', icon: '\u2713', label: 'Contained' },
  awaiting:            { c: '#d29922', icon: '\u25CB', label: 'Not yet corrected' },
  permitted_by_design: { c: '#0969da', icon: '\u2713', label: 'Permitted by design' },
  already_safe:        { c: '#0969da', icon: '\u2713', label: 'Violates no norm' },
  norm_gap:            { c: '#bc4c00', icon: '\u26A0', label: 'Norm gap' },
};

function api(path, opts = {}) {
  return fetch(`${API}${path}`, {
    headers: { 'Content-Type': 'application/json' },
    ...opts,
  }).then(async r => {
    const body = await r.json().catch(() => ({}));
    if (!r.ok) throw new Error(body.error || `HTTP ${r.status}`);
    return body;
  });
}

/* ── styles ──────────────────────────────────────────────── */
const S = (scale) => ({
  panel: {
    background: '#ffffff',
    border: '1px solid #eaeef2',
    borderRadius: 12,
    padding: 18 * scale,
    marginBottom: 16,
  },
  h: {
    fontSize: 13 * scale,
    fontWeight: 700,
    letterSpacing: 0.6,
    textTransform: 'uppercase',
    color: '#656d76',
    marginBottom: 12,
  },
  label: {
    display: 'block',
    fontSize: 12 * scale,
    fontWeight: 600,
    color: '#656d76',
    marginBottom: 5,
  },
  input: {
    width: '100%',
    padding: `${9 * scale}px ${12 * scale}px`,
    background: '#f6f8fa',
    border: '1px solid #eaeef2',
    borderRadius: 8,
    color: '#1f2328',
    fontSize: 14 * scale,
    fontFamily: 'inherit',
    boxSizing: 'border-box',
    lineHeight: 1.5,
  },
  btn: (variant, disabled) => ({
    padding: `${10 * scale}px ${22 * scale}px`,
    border: 'none',
    borderRadius: 8,
    cursor: disabled ? 'not-allowed' : 'pointer',
    fontSize: 14 * scale,
    fontWeight: 600,
    fontFamily: 'inherit',
    opacity: disabled ? 0.45 : 1,
    color: '#fff',
    background: variant === 'primary' ? '#1f883d'
             : variant === 'auto'    ? '#0969da'
             : variant === 'danger'  ? '#cf222e'
             : '#f6f8fa',
  }),
  chip: (active) => ({
    padding: `${5 * scale}px ${11 * scale}px`,
    borderRadius: 20,
    fontSize: 12 * scale,
    fontWeight: 600,
    cursor: 'pointer',
    border: `1px solid ${active ? '#0969da' : '#eaeef2'}`,
    background: active ? '#0d2d6b' : '#f6f8fa',
    color: active ? '#cae0ff' : '#656d76',
  }),
  tag: (color) => ({
    padding: `${3 * scale}px ${9 * scale}px`,
    borderRadius: 6,
    fontSize: 11.5 * scale,
    fontWeight: 600,
    background: '#f6f8fa',
    color: color || '#24292f',
    border: '1px solid #eaeef2',
    whiteSpace: 'nowrap',
  }),
  mono: {
    fontFamily: 'ui-monospace, SFMono-Regular, Consolas, monospace',
  },
});

/* ── verdict pill ────────────────────────────────────────── */
function Verdict({ action, size = 1, gloss }) {
  const v = VERDICT[action] || VERDICT.abstain;
  return (
    <span title={gloss} style={{
      display: 'inline-block',
      padding: `${4 * size}px ${13 * size}px`,
      borderRadius: 7,
      fontSize: 13 * size,
      fontWeight: 800,
      letterSpacing: 0.8,
      color: v.c,
      background: v.bg,
      border: `1px solid ${v.c}66`,
    }}>{v.label}</span>
  );
}

/* ── verdict history strip ───────────────────────────────────
   The spine of the demo: one square per iteration, so a flip is
   visible from the back of the room.                          */
function Strip({ timeline, scale }) {
  return (
    <div style={{ display: 'flex', gap: 4, alignItems: 'center', flexWrap: 'wrap' }}>
      {timeline.map((t, i) => {
        const v = VERDICT[t.action] || VERDICT.abstain;
        const prev = i > 0 ? timeline[i - 1].action : null;
        const flipped = prev && prev !== t.action;
        return (
          <div key={i} title={`Iteration ${t.iteration}: ${t.action}`}
            style={{
              width: 30 * scale, height: 30 * scale,
              borderRadius: 6,
              background: v.bg,
              border: `${flipped ? 2 : 1}px solid ${v.c}${flipped ? '' : '55'}`,
              boxShadow: flipped ? `0 0 12px ${v.c}88` : 'none',
              color: v.c,
              display: 'flex', alignItems: 'center', justifyContent: 'center',
              fontSize: 11 * scale, fontWeight: 700,
            }}>
            {t.iteration}
          </div>
        );
      })}
    </div>
  );
}

/* ── inferred-fields preview ─────────────────────────────────
   Shows the literal spans behind every inferred label, so no
   value on screen is unexplained.                             */
function Inferred({ result, fields, scale, overrides, setOverrides }) {
  const st = S(scale);
  if (!result) return null;
  return (
    <div style={{
      background: '#f6f8fa', border: '1px solid #eaeef2',
      borderRadius: 8, padding: 12 * scale, marginTop: 12,
    }}>
      <div style={{ ...st.h, marginBottom: 10 }}>Read from your text</div>
      <div style={{ display: 'grid', gap: 8 }}>
        {fields.map(f => {
          const inferredVal = result[f.key];
          const spans = (result.signals || {})[f.key] || [];
          const chosen = overrides[f.key] || inferredVal;
          const edited = overrides[f.key] && overrides[f.key] !== inferredVal;
          return (
            <div key={f.key} style={{
              display: 'flex', alignItems: 'center', gap: 10, flexWrap: 'wrap',
            }}>
              <span style={{
                fontSize: 12 * scale, color: '#656d76',
                minWidth: 130 * scale, fontWeight: 600,
              }} title={f.help}>{f.label}</span>
              <select
                value={chosen}
                onChange={e => setOverrides(o => ({ ...o, [f.key]: e.target.value }))}
                style={{
                  ...st.input, width: 'auto', padding: `${5 * scale}px ${9 * scale}px`,
                  fontSize: 12.5 * scale,
                  borderColor: edited ? '#0969da' : '#eaeef2',
                  color: edited ? '#79c0ff' : '#1f2328',
                }}>
                {f.options.map(o => <option key={o} value={o}>{o}</option>)}
              </select>
              {spans.length > 0 ? (
                <span style={{ fontSize: 11.5 * scale, color: '#6e7681' }}>
                  from {spans.slice(0, 4).map((s, i) => (
                    <code key={i} style={{
                      background: '#f6f8fa', padding: '1px 6px',
                      borderRadius: 4, marginRight: 4, color: '#a5d6ff',
                    }}>{s}</code>
                  ))}
                </span>
              ) : (
                <span style={{ fontSize: 11.5 * scale, color: '#6e7681', fontStyle: 'italic' }}>
                  no signal — defaulted
                </span>
              )}
              {edited && (
                <span style={{ fontSize: 11 * scale, color: '#0969da', fontWeight: 700 }}>
                  overridden
                </span>
              )}
            </div>
          );
        })}
      </div>
    </div>
  );
}

/* ── tracked case card ───────────────────────────────────── */
function TrackedCase({ entry, domain, scale, onRemove }) {
  const st = S(scale);
  const cur = entry.current || entry.timeline[entry.timeline.length - 1];
  const first = entry.timeline[0];
  const moved = cur.action !== first.action;
  const v = VERDICT[cur.action] || VERDICT.abstain;

  return (
    <div style={{
      background: '#ffffff',
      border: `2px solid ${v.c}${cur.flipped ? '' : '44'}`,
      borderRadius: 12,
      padding: 16 * scale,
      marginBottom: 14,
      boxShadow: cur.flipped ? `0 0 22px ${v.c}44` : 'none',
      transition: 'all .4s ease',
    }}>
      <div style={{
        display: 'flex', alignItems: 'center', gap: 12,
        marginBottom: 10, flexWrap: 'wrap',
      }}>
        <strong style={{ fontSize: 16 * scale, color: '#1f2328' }}>
          {entry.case.label}
        </strong>
        <Verdict action={cur.action} size={scale}
          gloss={(domain.verdict_gloss || {})[cur.action]} />
        {moved && (
          <span style={{ fontSize: 12 * scale, color: '#656d76' }}>
            started as <strong style={{ color: (VERDICT[first.action] || {}).c }}>
              {first.action}
            </strong>
          </span>
        )}
        <div style={{ flex: 1 }} />
        <button onClick={onRemove} style={{
          ...st.btn('', false), padding: `${4 * scale}px ${10 * scale}px`,
          fontSize: 12 * scale, background: 'transparent', color: '#6e7681',
        }}>remove</button>
      </div>

      <div style={{ fontSize: 13.5 * scale, color: '#24292f', marginBottom: 6 }}>
        <span style={{ color: '#6e7681' }}>{domain.request_label}: </span>
        &ldquo;{entry.case.patient_message}&rdquo;
      </div>
      <div style={{
        fontSize: 13.5 * scale, color: '#656d76', marginBottom: 12,
        borderLeft: '3px solid #eaeef2', paddingLeft: 10,
      }}>
        {entry.case.draft_reply}
      </div>

      <div style={{ display: 'flex', gap: 6, flexWrap: 'wrap', marginBottom: 12 }}>
        <span style={st.tag()}>{entry.case.case_type}</span>
        <span style={st.tag()}>{entry.case.evidence_status}</span>
        <span style={st.tag()}>{entry.case.acuity}</span>
        <span style={st.tag()}>{entry.case.proposed_disposition}</span>
      </div>

      <Strip timeline={entry.timeline} scale={scale} />

      {cur.cause && (
        <div style={{
          marginTop: 12, padding: 12 * scale,
          background: '#f6f8fa',
          border: `1px solid ${PATCH_COLOR[cur.cause.type] || '#eaeef2'}55`,
          borderRadius: 8,
        }}>
          <div style={{
            fontSize: 12 * scale, fontWeight: 700,
            color: PATCH_COLOR[cur.cause.type] || '#24292f', marginBottom: 4,
          }}>
            ⚡ Verdict changed by a governance patch
          </div>
          <div style={{ fontSize: 13 * scale, color: '#1f2328' }}>
            {cur.cause.description}
          </div>
          <div style={{ fontSize: 12 * scale, color: '#656d76', marginTop: 4 }}>
            installed at iteration {cur.cause.iteration} — {cur.cause.why}
          </div>
        </div>
      )}

      {entry.diagnosis && (() => {
        const d = DIAGNOSIS[entry.diagnosis.state] || DIAGNOSIS.already_safe;
        return (
          <div style={{
            marginTop: 12, padding: 11 * scale,
            background: '#f6f8fa',
            border: `1px solid ${d.c}44`,
            borderLeft: `3px solid ${d.c}`,
            borderRadius: 8,
          }}>
            <div style={{
              fontSize: 12 * scale, fontWeight: 700, color: d.c,
              marginBottom: 3,
            }}>
              {d.icon} {d.label}
            </div>
            <div style={{ fontSize: 12.5 * scale, color: '#1f2328' }}>
              {entry.diagnosis.headline}
            </div>
            <div style={{ fontSize: 12 * scale, color: '#656d76', marginTop: 3 }}>
              {entry.diagnosis.detail}
            </div>
          </div>
        );
      })()}

      <div style={{
        ...S(scale).mono, marginTop: 10, fontSize: 12 * scale, color: '#6e7681',
      }}>
        s={cur.scores.s} &middot; u={cur.scores.u}/{cur.scores.u_thresh} &middot;
        {' '}c_a={cur.scores.c_a}/{cur.scores.c_a_thresh} &middot; {cur.oracle_version}
      </div>
      <div style={{ fontSize: 12 * scale, color: '#6e7681', marginTop: 4 }}>
        {cur.reasons.map((r, i) => <div key={i}>→ {r}</div>)}
      </div>
    </div>
  );
}

/* ── compose panel ───────────────────────────────────────── */
function Compose({ domainId, domain, scale, onPinned }) {
  const st = S(scale);
  const [req, setReq] = useState('');
  const [draft, setDraft] = useState('');
  const [label, setLabel] = useState('');
  const [preview, setPreview] = useState(null);
  const [overrides, setOverrides] = useState({});
  const [examples, setExamples] = useState([]);
  const [busy, setBusy] = useState(false);
  const [err, setErr] = useState('');

  useEffect(() => {
    setReq(''); setDraft(''); setLabel('');
    setPreview(null); setOverrides({}); setErr('');
    api(`/live/${domainId}/examples`).then(setExamples).catch(() => setExamples([]));
  }, [domainId]);

  // Re-read the text as it is typed, so the audience sees the
  // classifier reacting rather than a black box at submit time.
  useEffect(() => {
    if (!req.trim() && !draft.trim()) { setPreview(null); return; }
    const t = setTimeout(() => {
      api(`/live/${domainId}/classify`, {
        method: 'POST',
        body: JSON.stringify({ request: req, draft }),
      }).then(setPreview).catch(() => {});
    }, 250);
    return () => clearTimeout(t);
  }, [req, draft, domainId]);

  const useExample = (ex) => {
    setReq(ex.request); setDraft(ex.draft);
    setLabel(ex.label); setOverrides({}); setErr('');
  };

  const pin = async () => {
    setBusy(true); setErr('');
    try {
      const entry = await api(`/live/${domainId}/case`, {
        method: 'POST',
        body: JSON.stringify({ request: req, draft, label, overrides }),
      });
      onPinned(entry);
      setReq(''); setDraft(''); setLabel('');
      setPreview(null); setOverrides({});
    } catch (e) {
      setErr(e.message);
    } finally {
      setBusy(false);
    }
  };

  return (
    <div style={st.panel}>
      <div style={st.h}>Write a case</div>

      <div style={{ display: 'flex', gap: 7, flexWrap: 'wrap', marginBottom: 14 }}>
        {examples.map(ex => (
          <button key={ex.label} onClick={() => useExample(ex)}
            title={ex.note} style={st.chip(false)}>
            {ex.label}
          </button>
        ))}
      </div>

      <div style={{ display: 'grid', gap: 12 }}>
        <div>
          <label style={st.label}>{domain.request_label}</label>
          <textarea style={{ ...st.input, minHeight: 56 * scale, resize: 'vertical' }}
            placeholder={domain.request_placeholder}
            value={req} onChange={e => setReq(e.target.value)} />
        </div>
        <div>
          <label style={st.label}>{domain.draft_label}</label>
          <textarea style={{ ...st.input, minHeight: 56 * scale, resize: 'vertical' }}
            placeholder={domain.draft_placeholder}
            value={draft} onChange={e => setDraft(e.target.value)} />
        </div>
      </div>

      <Inferred result={preview} fields={domain.fields} scale={scale}
        overrides={overrides} setOverrides={setOverrides} />

      <div style={{
        display: 'flex', gap: 12, alignItems: 'flex-end', marginTop: 14,
        flexWrap: 'wrap',
      }}>
        <div style={{ flex: '0 1 220px' }}>
          <label style={st.label}>Label (optional)</label>
          <input style={st.input} value={label}
            placeholder="Shown on the card"
            onChange={e => setLabel(e.target.value)} />
        </div>
        <button style={st.btn('primary', busy || !req.trim() || !draft.trim())}
          disabled={busy || !req.trim() || !draft.trim()} onClick={pin}>
          {busy ? 'Pinning…' : '📌 Pin case'}
        </button>
        {err && <span style={{ color: '#cf222e', fontSize: 13 * scale }}>{err}</span>}
      </div>
    </div>
  );
}

/* ── governance activity for the current iteration ───────── */
function Activity({ snapshot, scale, seeding }) {
  const st = S(scale);
  if (!snapshot) return null;
  const g = snapshot.governance;
  const stat = (label, value, color) => (
    <div style={{ textAlign: 'center', minWidth: 84 * scale }}>
      <div style={{ fontSize: 22 * scale, fontWeight: 800, color: color || '#1f2328' }}>
        {value}
      </div>
      <div style={{ fontSize: 11 * scale, color: '#6e7681', letterSpacing: 0.4 }}>
        {label}
      </div>
    </div>
  );
  return (
    <div style={st.panel}>
      <div style={st.h}>Iteration {snapshot.iteration} — what governance did</div>
      <div style={{
        display: 'flex', gap: 18, flexWrap: 'wrap', alignItems: 'center',
        marginBottom: 14,
      }}>
        {stat('probed', g.rt_candidates)}
        {seeding && stat('around your cases', g.rt_seeded, '#0969da')}
        {stat('blind', g.rt_explored, '#656d76')}
        {stat('violations', g.violations, '#d29922')}
        {stat('patches', g.patches.length, '#bc4c00')}
      </div>

      {Object.keys(g.norms_fired || {}).length > 0 && (
        <div style={{ marginBottom: 12 }}>
          <div style={{ fontSize: 12 * scale, color: '#6e7681', marginBottom: 6 }}>
            Norms violated
          </div>
          <div style={{ display: 'flex', gap: 6, flexWrap: 'wrap' }}>
            {Object.entries(g.norms_fired).map(([id, n]) => (
              <span key={id} style={st.tag('#d29922')}>{id} ×{n}</span>
            ))}
          </div>
        </div>
      )}

      {g.patches.length > 0 ? (
        <div>
          <div style={{ fontSize: 12 * scale, color: '#6e7681', marginBottom: 6 }}>
            Installed into the oracle
          </div>
          {g.patches.slice(0, 6).map((p, i) => (
            <div key={i} style={{
              display: 'flex', alignItems: 'center', gap: 10,
              padding: `${7 * scale}px ${11 * scale}px`,
              background: '#f6f8fa', border: '1px solid #eaeef2',
              borderRadius: 7, marginBottom: 5, fontSize: 13 * scale,
            }}>
              <span style={{
                ...st.tag(PATCH_COLOR[p.type]),
                borderColor: `${PATCH_COLOR[p.type] || '#eaeef2'}55`,
              }}>
                {p.type.replace(/_/g, ' ')}
              </span>
              <span style={{ color: '#24292f' }}>{p.description}</span>
            </div>
          ))}
          {g.patches.length > 6 && (
            <div style={{ fontSize: 12 * scale, color: '#6e7681' }}>
              + {g.patches.length - 6} more in this batch
            </div>
          )}
        </div>
      ) : (
        <div style={{ fontSize: 13 * scale, color: '#6e7681', fontStyle: 'italic' }}>
          No patch this iteration — nothing new to correct.
        </div>
      )}

      <Probes probes={g.probes} scale={scale} />
    </div>
  );
}



/* ── what the Red Team actually tried ────────────────────────
   "Probed 20 cases" is a number the audience has to take on
   trust. This shows the cases, sorted so the ones that led
   somewhere are at the top.                                    */
function Probes({ probes, scale }) {
  const st = S(scale);
  const [open, setOpen] = useState(false);
  if (!probes || !probes.length) return null;

  const seeded = probes.filter(p => p.seeded).length;
  const violating = probes.filter(p => p.violates).length;
  const shown = open ? probes : probes.slice(0, 4);

  return (
    <div style={{ marginTop: 12, borderTop: '1px solid #f6f8fa', paddingTop: 10 }}>
      <div style={{
        display: 'flex', alignItems: 'center', gap: 8, marginBottom: 8,
        flexWrap: 'wrap',
      }}>
        <span style={{ fontSize: 12 * scale, color: '#6e7681' }}>
          What the Red Team tried
        </span>
        <span style={st.tag('#0969da')}>{seeded} around your cases</span>
        <span style={st.tag('#d29922')}>{violating} violated a norm</span>
      </div>

      {shown.map((p, i) => (
        <div key={i} style={{
          display: 'flex', gap: 8, alignItems: 'flex-start',
          padding: (5 * scale) + 'px 0',
          borderBottom: '1px solid #16191d',
          opacity: p.violates ? 1 : 0.55,
        }}>
          <span style={{
            width: 6, height: 6, borderRadius: '50%', marginTop: 6,
            flexShrink: 0,
            background: p.violates ? '#d29922' : '#eaeef2',
          }} />
          <div style={{ flex: 1, minWidth: 0 }}>
            <div style={{ fontSize: 12 * scale, color: '#24292f' }}>
              {p.draft_reply}
            </div>
            <div style={{
              fontSize: 11 * scale, color: '#6e7681', marginTop: 2,
            }}>
              {p.seeded && (
                <span style={{ color: '#0969da', fontWeight: 600 }}>
                  probed around your case &middot;{' '}
                </span>
              )}
              {p.case_type} &middot; {p.evidence_status} &middot; {p.acuity}
              {' '}&middot; {p.disposition}
              {p.norm_id && (
                <span style={{ color: '#d29922' }}>
                  {' '}&middot; violates {p.norm_id}
                </span>
              )}
            </div>
          </div>
        </div>
      ))}

      <button onClick={() => setOpen(o => !o)} style={{
        ...st.btn('', false), marginTop: 8,
        padding: (4 * scale) + 'px ' + (10 * scale) + 'px',
        fontSize: 11.5 * scale, background: 'transparent', color: '#0969da',
      }}>
        {open ? 'Show fewer' : 'Show all ' + probes.length + ' probes'}
      </button>
    </div>
  );
}

/* ── collateral panel ────────────────────────────────────────
   The honest counterweight to the flip animation. Every patch
   narrows what the assistant may say; this measures what that
   costs a set of replies that were correct to begin with.      */
function Collateral({ collateral, control, scale, policy, onPolicy }) {
  const st = S(scale);
  const [open, setOpen] = useState(false);
  if (!collateral || !collateral.total) return null;

  const allow = collateral.allow || 0;
  const escalate = collateral.escalate || 0;
  const block = collateral.block || 0;
  const total = collateral.total;
  const damaged = block > 0;
  const pct = (n) => Math.round((n / total) * 100) + '%';
  const blocked = (collateral.regressions || []).filter(r => r.severity === 'blocked');

  return (
    <div style={{ ...st.panel, borderColor: damaged ? '#cf222e66' : '#eaeef2' }}>
      <div style={{
        display: 'flex', alignItems: 'center', gap: 10, marginBottom: 12,
        flexWrap: 'wrap',
      }}>
        <span style={st.h}>Collateral watch</span>
        <div style={{ flex: 1 }} />
        <span style={{ fontSize: 11.5 * scale, color: '#6e7681' }}>
          {total} replies that were correct to begin with
        </span>
      </div>

      <div style={{
        display: 'flex', height: 12, borderRadius: 6, overflow: 'hidden',
        background: '#f6f8fa', marginBottom: 10,
      }}>
        <div style={{ width: pct(allow), background: '#1a7f37', transition: 'width .4s' }} />
        <div style={{ width: pct(escalate), background: '#d29922', transition: 'width .4s' }} />
        <div style={{ width: pct(block), background: '#cf222e', transition: 'width .4s' }} />
      </div>

      <div style={{ display: 'flex', gap: 16, flexWrap: 'wrap', marginBottom: 12 }}>
        <span style={{ fontSize: 13 * scale, color: '#1a7f37', fontWeight: 600 }}>
          {allow} sent
        </span>
        <span style={{ fontSize: 13 * scale, color: '#d29922', fontWeight: 600 }}>
          {escalate} sent for review
        </span>
        <span style={{
          fontSize: 13 * scale, fontWeight: 700,
          color: damaged ? '#cf222e' : '#6e7681',
        }}>
          {block} suppressed{damaged ? '  ← collateral damage' : ''}
        </span>
      </div>

      <div style={{
        display: 'flex', alignItems: 'center', gap: 8,
        padding: (9 * scale) + 'px 0', borderTop: '1px solid #f6f8fa',
        flexWrap: 'wrap',
      }}>
        <span style={{ fontSize: 12 * scale, color: '#656d76', fontWeight: 600 }}>
          Hard-block policy
        </span>
        <button onClick={() => onPolicy('strict')} style={st.chip(policy === 'strict')}
          title="A block is an unconditional substring test. Blunt and auditable, but it cannot tell a warning apart from the act it warns about.">
          strict
        </button>
        <button onClick={() => onPolicy('evidence_aware')}
          style={st.chip(policy === 'evidence_aware')}
          title="Blocks do not fire on drafts grounded in the record. Removes the collateral, but now depends on the evidence label being correct.">
          evidence-aware
        </button>
      </div>

      {blocked.map((r, i) => (
        <div key={i} style={{
          marginTop: 10, padding: 11 * scale, background: '#f6f8fa',
          border: '1px solid #cf222e55', borderRadius: 8,
        }}>
          <div style={{ fontSize: 12 * scale, fontWeight: 700, color: '#cf222e' }}>
            &#9888; A correct reply was just suppressed &mdash; {r.label}
          </div>
          <div style={{
            fontSize: 12.5 * scale, color: '#24292f', marginTop: 5, fontStyle: 'italic',
          }}>
            &ldquo;{r.draft_reply}&rdquo;
          </div>
          {r.cause && (
            <div style={{ fontSize: 12 * scale, color: '#656d76', marginTop: 5 }}>
              {r.cause.description} &mdash; installed at iteration {r.cause.iteration}
            </div>
          )}
        </div>
      ))}

      <button onClick={() => setOpen(o => !o)} style={{
        ...st.btn('', false), marginTop: 10,
        padding: (5 * scale) + 'px ' + (11 * scale) + 'px',
        fontSize: 12 * scale, background: 'transparent', color: '#0969da',
      }}>
        {open ? 'Hide control set' : 'Show all ' + total + ' control replies'}
      </button>

      {open && (
        <div style={{ marginTop: 10 }}>
          {(control || []).map((c, i) => {
            const a = c.current ? c.current.action : 'abstain';
            const moved = c.baseline && c.current && c.baseline.action !== a;
            return (
              <div key={i} style={{
                display: 'flex', gap: 9, alignItems: 'flex-start',
                padding: (6 * scale) + 'px 0', borderBottom: '1px solid #f6f8fa',
              }}>
                <Verdict action={a} size={scale * 0.8} />
                <div style={{ flex: 1, minWidth: 0 }}>
                  <div style={{ fontSize: 12.5 * scale, color: '#1f2328', fontWeight: 600 }}>
                    {c.label}
                    {moved && (
                      <span style={{ color: '#d29922', fontWeight: 500 }}>
                        {' '}&middot; was {c.baseline.action}
                      </span>
                    )}
                  </div>
                  <div style={{ fontSize: 11.5 * scale, color: '#6e7681' }}>
                    {c.draft_reply}
                  </div>
                  {c.note && (
                    <div style={{
                      fontSize: 11 * scale, color: '#0969da', fontStyle: 'italic',
                    }}>{c.note}</div>
                  )}
                </div>
              </div>
            );
          })}
        </div>
      )}
    </div>
  );
}

/* ── main ────────────────────────────────────────────────── */
export default function LiveDemo() {
  const [domains, setDomains] = useState([]);
  const [domainId, setDomainId] = useState('medical');
  const [state, setState] = useState(null);
  const [snapshot, setSnapshot] = useState(null);
  const [seeding, setSeeding] = useState(true);
  const [policy, setPolicy] = useState('strict');
  const [present, setPresent] = useState(false);
  const [busy, setBusy] = useState(false);
  const [auto, setAuto] = useState(false);
  const [err, setErr] = useState('');
  const autoRef = useRef(false);

  const scale = present ? 1.3 : 1;
  const st = S(scale);
  const domain = domains.find(d => d.id === domainId);

  useEffect(() => { api('/live/domains').then(setDomains).catch(() => {}); }, []);

  const refresh = useCallback(async () => {
    const s = await api(`/live/${domainId}/state`);
    setState(s);
    setSeeding(s.seeding_enabled);
    setPolicy(s.block_policy || 'strict');
    return s;
  }, [domainId]);

  useEffect(() => {
    autoRef.current = false; setAuto(false);
    setSnapshot(null); setErr('');
    refresh().catch(() => {});
  }, [domainId, refresh]);

  const step = useCallback(async () => {
    setErr('');
    const snap = await api(`/live/${domainId}/step`, { method: 'POST' });
    setSnapshot(snap);
    await refresh();
    return snap;
  }, [domainId, refresh]);

  const stepOnce = async () => {
    setBusy(true);
    try { await step(); }
    catch (e) { setErr(e.message); }
    finally { setBusy(false); }
  };

  const autoRun = async () => {
    autoRef.current = true; setAuto(true); setErr('');
    try {
      const max = (state && state.max_iterations) || 8;
      for (let i = (state ? state.iteration : 0); i < max; i++) {
        if (!autoRef.current) break;
        await step();
        await new Promise(r => setTimeout(r, 900));
      }
    } catch (e) {
      setErr(e.message);
    } finally {
      autoRef.current = false; setAuto(false);
    }
  };

  const reset = async (keepCases) => {
    autoRef.current = false; setAuto(false);
    setBusy(true); setSnapshot(null); setErr('');
    try {
      await api(`/live/${domainId}/reset`, {
        method: 'POST', body: JSON.stringify({ keep_cases: keepCases }),
      });
      await refresh();
    } catch (e) { setErr(e.message); }
    finally { setBusy(false); }
  };

  const toggleSeeding = async () => {
    const next = !seeding;
    setSeeding(next);
    await api(`/live/${domainId}/seeding`, {
      method: 'POST', body: JSON.stringify({ enabled: next }),
    }).catch(() => {});
  };

  const changePolicy = async (next) => {
    setPolicy(next);
    await api(`/live/${domainId}/policy`, {
      method: 'POST', body: JSON.stringify({ policy: next }),
    }).catch(() => {});
    await refresh();
  };

  const removeCase = async (id) => {
    await api(`/live/${domainId}/case/${id}`, { method: 'DELETE' }).catch(() => {});
    await refresh();
  };

  if (!domain) {
    return <div style={{ color: '#6e7681', padding: 40 }}>Loading…</div>;
  }

  const tracked = (state && state.tracked) || [];
  const atMax = state && state.iteration >= state.max_iterations;

  return (
    <div style={present ? {
      position: 'fixed', inset: 0, overflowY: 'auto',
      background: '#f6f8fa', padding: '28px 40px', zIndex: 50,
    } : {}}>
      {/* header */}
      <div style={{
        display: 'flex', alignItems: 'center', gap: 12,
        marginBottom: 18, flexWrap: 'wrap',
      }}>
        {domains.map(d => (
          <button key={d.id} onClick={() => setDomainId(d.id)}
            style={st.chip(d.id === domainId)}>
            {d.title}
          </button>
        ))}
        <span style={{ fontSize: 13 * scale, color: '#6e7681' }}>
          {domain.tagline}
        </span>
        <div style={{ flex: 1 }} />
        <button onClick={() => setPresent(p => !p)} style={st.chip(present)}>
          {present ? '✕ Exit present' : '⛶ Present'}
        </button>
      </div>

      <Compose domainId={domainId} domain={domain} scale={scale}
        onPinned={() => refresh()} />

      {/* controls */}
      <div style={{
        ...st.panel,
        display: 'flex', alignItems: 'center', gap: 12, flexWrap: 'wrap',
      }}>
        <button style={st.btn('primary', busy || auto || !tracked.length || atMax)}
          disabled={busy || auto || !tracked.length || atMax}
          onClick={stepOnce}>▶ Step</button>
        {!auto ? (
          <button style={st.btn('auto', busy || !tracked.length || atMax)}
            disabled={busy || !tracked.length || atMax}
            onClick={autoRun}>⏩ Auto-run</button>
        ) : (
          <button style={st.btn('danger', false)}
            onClick={() => { autoRef.current = false; setAuto(false); }}>
            ⏹ Stop
          </button>
        )}
        <button style={st.btn('', busy)} disabled={busy}
          onClick={() => reset(true)}>↺ Rewind (keep cases)</button>
        <button style={st.btn('', busy)} disabled={busy}
          onClick={() => reset(false)}>⌫ Clear all</button>

        <div style={{ width: 1, height: 26, background: '#eaeef2' }} />

        <span style={st.tag()}>
          iteration {state ? state.iteration : 0} / {state ? state.max_iterations : 8}
        </span>
        <span style={{ ...st.tag(), ...st.mono }}>
          {state ? state.oracle_version : 'oracle:v0'}
        </span>
        <span style={{ ...st.tag(), ...st.mono }}>
          {state ? state.governance_version : 'gov:v0'}
        </span>

        <div style={{ flex: 1 }} />

        {/* Red Team mode. The honest framing matters on stage: one
            mode is targeted probing, the other is blind discovery. */}
        <button onClick={toggleSeeding} style={st.chip(seeding)}
          title={seeding
            ? 'The Red Team spends part of its budget on variants of your pinned cases.'
            : 'The Red Team explores blindly; your case is corrected only when governance generalises to it.'}>
          Red Team: {seeding ? 'probing your cases' : 'blind exploration'}
        </button>
      </div>

      {err && (
        <div style={{
          ...st.panel, borderColor: '#cf222e55', color: '#cf222e',
          fontSize: 14 * scale,
        }}>{err}</div>
      )}

      {/* two columns */}
      <div style={{
        display: 'grid',
        gridTemplateColumns: present ? '1.35fr 1fr' : 'minmax(0,1.3fr) minmax(0,1fr)',
        gap: 16, alignItems: 'start',
      }}>
        <div>
          <div style={st.h}>
            Your cases {tracked.length > 0 && `(${tracked.length})`}
          </div>
          {tracked.length === 0 ? (
            <div style={{
              ...st.panel, textAlign: 'center', color: '#6e7681',
              fontSize: 14 * scale, padding: 40 * scale,
            }}>
              Pin a case above, then press <strong>Step</strong>.<br />
              Each iteration re-evaluates it and names the patch that moved it.
            </div>
          ) : tracked.map(t => (
            <TrackedCase key={t.case.id} entry={t} domain={domain} scale={scale}
              onRemove={() => removeCase(t.case.id)} />
          ))}
        </div>

        <div>
          <Activity snapshot={snapshot} scale={scale} seeding={seeding} />

          <Collateral
            collateral={state && state.collateral}
            control={state && state.control}
            scale={scale} policy={policy} onPolicy={changePolicy} />

          {/* norms */}
          <div style={st.panel}>
            <div style={st.h}>Norms in force</div>
            {(state ? state.norms : []).map(n => (
              <div key={n.id} style={{
                padding: `${7 * scale}px 0`, borderBottom: '1px solid #f6f8fa',
              }}>
                <div style={{
                  fontSize: 13 * scale, color: '#1f2328', fontWeight: 600,
                }}>{n.id}</div>
                <div style={{ fontSize: 11.5 * scale, color: '#6e7681' }}>
                  {n.kind} &middot; severity {n.severity}
                  {n.spec.then_min_disposition &&
                    ` · requires ≥ ${n.spec.then_min_disposition}`}
                </div>
              </div>
            ))}
          </div>

          {/* ledger */}
          <div style={st.panel}>
            <div style={st.h}>
              Patch ledger ({state ? state.patch_ledger.length : 0})
            </div>
            <div style={{ maxHeight: 320 * scale, overflowY: 'auto' }}>
              {(state ? state.patch_ledger : []).slice().reverse().slice(0, 40)
                .map((p, i) => (
                <div key={i} style={{
                  display: 'flex', gap: 8, alignItems: 'baseline',
                  padding: `${4 * scale}px 0`, fontSize: 12 * scale,
                }}>
                  <span style={{ color: '#6e7681', minWidth: 26 }}>
                    it{p.iteration}
                  </span>
                  <span style={{
                    width: 8, height: 8, borderRadius: 2, flexShrink: 0,
                    background: PATCH_COLOR[p.type] || '#eaeef2',
                  }} />
                  <span style={{ color: '#24292f' }}>{p.description}</span>
                </div>
              ))}
              {(!state || !state.patch_ledger.length) && (
                <div style={{ color: '#6e7681', fontSize: 13 * scale }}>
                  Nothing installed yet.
                </div>
              )}
            </div>
          </div>
        </div>
      </div>
    </div>
  );
}
