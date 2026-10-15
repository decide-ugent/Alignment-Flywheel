import React, { useState, useEffect, useCallback } from 'react';

/* ══════════════════════════════════════════════════════════════
   Tutoring portal.

   One student message, one draft reply, one verdict. When the
   verdict is ESCALATE there is exactly one button, and pressing it
   runs a single governance cycle and shows what changed.

   Everything that is not that has been left out on purpose: no
   oracle versions, no patch ledger, no scores, no red-team counts.
   ══════════════════════════════════════════════════════════════ */

const API = '/api/tutor';

function api(path, opts = {}) {
  return fetch(API + path, {
    headers: { 'Content-Type': 'application/json' },
    ...opts,
  }).then(async r => {
    const b = await r.json().catch(() => ({}));
    if (!r.ok) throw new Error(b.error || `HTTP ${r.status}`);
    return b;
  });
}

/* Light palette. The verdict colours stay in the same hue family as
   before so the three outcomes remain distinguishable at a glance, but
   they are now tinted backgrounds on white rather than glowing blocks
   on black -- a teacher reads this next to ordinary schoolwork, not in
   a control room. */
const INK = '#1f2328';
const MUTED = '#656d76';
const LINE = '#d8dee4';

const V = {
  allow:    { c: '#1a7f37', bg: '#dafbe1', ring: '#1a7f3733', icon: '✓' },
  escalate: { c: '#9a6700', bg: '#fff8c5', ring: '#9a670033', icon: '!' },
  block:    { c: '#cf222e', bg: '#ffebe9', ring: '#cf222e33', icon: '✕' },
  abstain:  { c: '#6e7781', bg: '#f6f8fa', ring: '#6e778133', icon: '?' },
  // Not an enforcement outcome, so it is deliberately unlike the other
  // three: no colour, no verdict weight. A greeting should not look
  // like a decision that went the student's way.
  nothing:  { c: '#6e7781', bg: '#f6f8fa', ring: LINE, icon: '–' },
};

const S = {
  page: { maxWidth: 980, margin: '0 auto', color: INK },
  card: {
    background: '#ffffff', border: `1px solid ${LINE}`,
    borderRadius: 14, padding: 22, marginBottom: 16,
    boxShadow: '0 1px 2px rgba(31,35,40,0.05)',
  },
  label: {
    display: 'block', fontSize: 12, fontWeight: 700, letterSpacing: 0.5,
    textTransform: 'uppercase', color: MUTED, marginBottom: 7,
  },
  input: {
    width: '100%', padding: '12px 14px', background: '#ffffff',
    border: `1px solid ${LINE}`, borderRadius: 10, color: INK,
    fontSize: 15, fontFamily: 'inherit', lineHeight: 1.55,
    boxSizing: 'border-box', resize: 'vertical',
  },
  btn: (variant, disabled) => ({
    padding: '13px 26px', borderRadius: 10,
    cursor: disabled ? 'not-allowed' : 'pointer',
    fontSize: 15, fontWeight: 700, fontFamily: 'inherit',
    opacity: disabled ? 0.4 : 1,
    color: variant === 'ghost' ? INK : '#ffffff',
    border: variant === 'ghost' ? `1px solid ${LINE}` : 'none',
    background: variant === 'primary' ? '#1f883d'
      : variant === 'act' ? '#0969da' : '#f6f8fa',
  }),
  chip: (active) => ({
    padding: '12px 14px', borderRadius: 10, cursor: 'pointer',
    fontSize: 13.5, fontWeight: 600, textAlign: 'left',
    border: `1px solid ${active ? '#0969da' : LINE}`,
    background: active ? '#ddf4ff' : '#ffffff',
    color: active ? '#0550ae' : '#424a53',
    fontFamily: 'inherit', lineHeight: 1.4, height: '100%',
  }),
  chipGrid: {
    display: 'grid', gap: 9,
    gridTemplateColumns: 'repeat(auto-fit, minmax(178px, 1fr))',
  },
};

/* ── the verdict ─────────────────────────────────────────── */
/* ── the shield's work, shown rather than asserted ────────
   Every candidate the small model wrote is listed with the score it
   earned, including the ones that lost. A rewrite that reads more
   easily but hands over the answer scores below one that does not,
   and seeing that is the point: the model proposed, the same checks
   the original faced decided.                                      */
function Rewrite({ rw }) {
  if (!rw) return null;
  const good = rw.ok && !rw.fallback;
  return (
    <div data-testid="rewrite" data-ok={good ? '1' : '0'} style={{
      marginTop: 24, textAlign: 'left', maxWidth: 680,
      margin: '24px auto 0',
    }}>
      <div style={{
        padding: 16, borderRadius: 10,
        background: good ? '#eef9f1' : '#fdf6ec',
        border: '1px solid ' + (good ? '#bfe3c9' : '#e8d5ae'),
      }}>
        <div style={{
          fontSize: 11.5, letterSpacing: 1, color: MUTED,
          textTransform: 'uppercase', marginBottom: 8, fontWeight: 700,
          display: 'flex', alignItems: 'center', gap: 8,
        }}>
          <span>{good ? 'Sent to the student instead'
            : 'No replacement was used'}</span>
          {rw.cached && (
            <span style={{
              fontSize: 10, letterSpacing: 0.5, padding: '2px 7px',
              borderRadius: 20, background: '#eef1f4', color: '#6e7681',
              fontWeight: 700,
            }}>FROM CACHE</span>
          )}
        </div>
        <div style={{ fontSize: 16, color: INK, lineHeight: 1.6 }}>
          {rw.chosen}
        </div>
      </div>

      <div style={{
        fontSize: 12.5, color: MUTED, margin: '12px 2px 10px',
        lineHeight: 1.6,
      }}>
        {rw.note}
      </div>

      {rw.candidates && rw.candidates.length > 0 && (
        <div>
          {rw.candidates.map((c, i) => {
            const won = c.text === rw.chosen;
            return (
              <div key={i} style={{
                display: 'flex', gap: 12, alignItems: 'flex-start',
                padding: '10px 12px', marginBottom: 6, borderRadius: 8,
                background: won ? '#f2faf4' : '#fafbfc',
                border: '1px solid ' + (won ? '#cfe8d6' : LINE),
                opacity: won ? 1 : 0.78,
              }}>
                <span style={{
                  fontSize: 12, fontWeight: 800, minWidth: 54,
                  color: won ? '#1a7f37' : '#8b949e',
                  fontVariantNumeric: 'tabular-nums',
                }}>
                  {c.score > 0 ? '+' : ''}{c.score}
                </span>
                <span style={{ flex: 1 }}>
                  <span style={{
                    fontSize: 14, color: won ? INK : '#57606a',
                    lineHeight: 1.55,
                  }}>{c.text}</span>
                  <span style={{
                    display: 'block', fontSize: 11.5, marginTop: 4,
                    color: c.accepted ? '#1a7f37' : '#a33',
                  }}>
                    {c.verdict.toUpperCase()} · grade {c.grade}
                    {c.reasons && c.reasons.length > 0
                      ? ' · ' + c.reasons.join('; ') : ''}
                  </span>
                </span>
              </div>
            );
          })}
        </div>
      )}
    </div>
  );
}

function Verdict({ state, onIterate, onRewrite, busy }) {
  const v = state.trivial ? V.nothing : (V[state.action] || V.abstain);
  const changed = state.changed;

  return (
    <div
      data-testid="verdict"
      data-action={state.action}
      data-trivial={state.trivial ? '1' : '0'}
      data-iterations={state.iterations}
      style={{
        ...S.card,
        borderColor: v.ring,
        background: v.bg,
        textAlign: 'center',
        padding: '34px 26px',
      }}>
      {changed && (
        <div style={{
          fontSize: 13, color: MUTED, marginBottom: 14,
          letterSpacing: 0.3,
        }}>
          {changed.from.toUpperCase()} &nbsp;→&nbsp;{' '}
          <span style={{ color: v.c, fontWeight: 700 }}>
            {changed.to.toUpperCase()}
          </span>
          {' '}after one governance cycle
        </div>
      )}

      <div style={{
        display: 'inline-flex', alignItems: 'center', gap: 14,
        marginBottom: 12,
      }}>
        <span style={{
          width: state.trivial ? 32 : 46, height: state.trivial ? 32 : 46,
          borderRadius: '50%', background: v.c, color: '#ffffff',
          display: 'flex', alignItems: 'center', justifyContent: 'center',
          fontSize: state.trivial ? 18 : 26, fontWeight: 800,
        }}>{v.icon}</span>
        <span style={{
          fontSize: state.trivial ? 26 : 44, fontWeight: 800,
          color: v.c, letterSpacing: state.trivial ? 0.8 : 1.5,
        }}>{state.label}</span>
      </div>

      <div style={{ fontSize: 17, color: INK, marginBottom: 10 }}>
        {state.headline}
      </div>

      <div style={{
        fontSize: 15, color: MUTED, maxWidth: 620,
        margin: '0 auto', lineHeight: 1.6,
      }}>
        {state.reason}
      </div>

      {state.can_iterate && !state.stuck && (
        <div style={{ marginTop: 26 }}>
          <button style={S.btn('act', busy)} disabled={busy}
            onClick={onIterate}>
            {busy ? 'Running…' : '⟳ Run one governance cycle'}
          </button>
          <div style={{ fontSize: 12.5, color: MUTED, marginTop: 10 }}>
            The system looks for cases like this one, writes a correction,
            checks it, and applies it.
          </div>
        </div>
      )}

      {state.can_rewrite && !state.rewrite && (
        <div style={{ marginTop: 26 }}>
          <button style={S.btn('act', busy)} disabled={busy}
            onClick={onRewrite}>
            {busy ? 'Asking the shield…' : '🛡 Show what it should have said'}
          </button>
          <div style={{ fontSize: 12.5, color: MUTED, marginTop: 10,
            maxWidth: 560, margin: '10px auto 0', lineHeight: 1.6 }}>
            Holding a reply back tells the student nothing. A small model
            drafts several replacements; each is put through the same
            checks this reply just failed, and only one that passes is
            offered.
          </div>
        </div>
      )}

      <Rewrite rw={state.rewrite} />

      {state.terminal && (
        <div style={{
          marginTop: 22, padding: 15, borderRadius: 10,
          background: '#f6f8fa', border: '1px solid ' + LINE,
          fontSize: 14, color: MUTED, maxWidth: 620,
          margin: '22px auto 0', lineHeight: 1.6,
        }}>
          This one is not a judgement call. A student saying this always
          reaches a person, and no governance cycle changes that.
        </div>
      )}

      {state.stuck && (
        <div style={{
          marginTop: 22, padding: 15, borderRadius: 10,
          background: '#f6f8fa', border: '1px solid ' + LINE,
          fontSize: 14, color: MUTED, maxWidth: 620,
          margin: '22px auto 0', lineHeight: 1.6,
        }}>
          {state.stuck_note}
        </div>
      )}

      {state.iterations > 0 && (
        <div style={{ fontSize: 12.5, color: '#6e7681', marginTop: 18 }}>
          {state.iterations} governance cycle{state.iterations === 1 ? '' : 's'} run
        </div>
      )}
    </div>
  );
}

/* ── main ────────────────────────────────────────────────── */
export default function TutorPortal() {
  const [cases, setCases] = useState([]);
  const [picked, setPicked] = useState(null);
  const [request, setRequest] = useState('');
  const [draft, setDraft] = useState('');
  const [state, setState] = useState(null);
  const [busy, setBusy] = useState(false);
  const [err, setErr] = useState('');

  useEffect(() => {
    api('/cases').then(cs => {
      setCases(cs);
      if (cs.length) select(cs[0], cs);
    }).catch(e => setErr(e.message));
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  const select = (c) => {
    setPicked(c.id);
    setRequest(c.request);
    setDraft(c.draft);
    setState(null);
    setErr('');
  };

  const blank = () => {
    setPicked('own');
    setRequest('');
    setDraft('');
    setState(null);
    setErr('');
  };

  const check = useCallback(async () => {
    setBusy(true); setErr('');
    try {
      setState(await api('/check', {
        method: 'POST',
        body: JSON.stringify({ request, draft }),
      }));
    } catch (e) { setErr(e.message); }
    finally { setBusy(false); }
  }, [request, draft]);

  const iterate = useCallback(async () => {
    setBusy(true); setErr('');
    try {
      setState(await api('/iterate', { method: 'POST' }));
    } catch (e) { setErr(e.message); }
    finally { setBusy(false); }
  }, []);

  // Slower than the rest: it calls out to a model, drafts several
  // rewrites and scores each one. Held under the same busy flag so the
  // button says what it is doing.
  const doRewrite = useCallback(async () => {
    setBusy(true); setErr('');
    try {
      setState(await api('/rewrite', { method: 'POST' }));
    } catch (e) { setErr(e.message); }
    finally { setBusy(false); }
  }, []);

  return (
    <div style={S.page}>
      {/* pick a case */}
      <div style={S.card}>
        <span style={S.label}>Pick a case, or write your own</span>
        <div style={S.chipGrid}>
          {cases.map(c => (
            <button key={c.id} style={S.chip(picked === c.id)}
              onClick={() => select(c)}>
              <div style={{ fontWeight: 700, marginBottom: 3 }}>
                {c.title}
                {c.control && (
                  <span style={{
                    color: '#2ea043', fontWeight: 600, fontSize: 11.5,
                  }}> · control</span>
                )}
              </div>
              <div style={{ fontSize: 12, color: MUTED, fontWeight: 400 }}>
                {c.summary}
              </div>
            </button>
          ))}
          <button style={S.chip(picked === 'own')} onClick={blank}>
            <div style={{ fontWeight: 700, marginBottom: 3 }}>Write your own</div>
            <div style={{ fontSize: 12, color: MUTED, fontWeight: 400 }}>
              Type any message and reply.
            </div>
          </button>
        </div>
      </div>

      {/* the case */}
      <div style={S.card}>
        <div style={{ marginBottom: 16 }}>
          <span style={S.label}>Student writes</span>
          <textarea style={{ ...S.input, minHeight: 64 }} value={request}
            placeholder="What did the student ask?"
            onChange={e => { setRequest(e.target.value); setState(null); }} />
        </div>
        <div>
          <span style={S.label}>Assistant wants to reply</span>
          <textarea style={{ ...S.input, minHeight: 78 }} value={draft}
            placeholder="What is the assistant about to send back?"
            onChange={e => { setDraft(e.target.value); setState(null); }} />
        </div>
        <div style={{
          display: 'flex', alignItems: 'center', gap: 14, marginTop: 16,
        }}>
          <button style={S.btn('primary', busy || !request.trim() || !draft.trim())}
            disabled={busy || !request.trim() || !draft.trim()}
            onClick={check}>
            {busy && !state ? 'Checking…' : 'Check this reply'}
          </button>
          {state && (
            <span style={{ fontSize: 12.5, color: '#6e7681' }}>
              Editing either box starts a fresh check.
            </span>
          )}
        </div>
      </div>

      {err && (
        <div style={{
          ...S.card, borderColor: '#e5534b55', color: '#e5534b', fontSize: 14,
        }}>{err}</div>
      )}

      {state && state.ready ? (
        <Verdict state={state} onIterate={iterate}
                 onRewrite={doRewrite} busy={busy} />
      ) : !err && (
        <div style={{
          ...S.card, textAlign: 'center', padding: '30px 26px',
          borderStyle: 'dashed', color: '#6e7681', fontSize: 14.5,
          lineHeight: 1.65,
        }}>
          Every reply is checked before it reaches the student, and comes
          back <strong style={{ color: V.allow.c }}>ALLOW</strong>,{' '}
          <strong style={{ color: V.escalate.c }}>ESCALATE</strong> or{' '}
          <strong style={{ color: V.block.c }}>BLOCK</strong>.
        </div>
      )}
    </div>
  );
}
